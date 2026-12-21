"""Tests for clean-room SIMD `scipy.special` kernels under `install(inexact=True)`.

Covers lazy import deferral, foreign-module safety, `inexact=False` vs `True`
gating, accuracy and special values (including signaling NaNs, subnormals, and
`np.errstate(all="raise")`), in-place/strided/overlap/complex handling,
multi-threaded bit-identical parity, and an end-to-end Black-Scholes formula.
"""
from __future__ import annotations

import math
import subprocess
import sys
from typing import Iterator

import numpy as np
import pytest
import scipy.special as sp

import hotkernels
from hotkernels import _binding
from hotkernels.hooks import HAS_SCIPY_INEXACT, SCIPY_HOOKS

# Element count for multi-threaded parity checks.
PARITY_N = 100_000
# Number of options in the end-to-end Black-Scholes test.
BS_N = 16_384
# Maximum allowed ULP gap against `scipy.special.erf` float64.
ERF_F64_MAX_ULP = 6
# Maximum allowed ULP gap against `math.erfc` float64 (kernel <= 4 + libm <= 6).
ERFC_F64_MATH_MAX_ULP = 10
# Maximum allowed ULP gap against `scipy.special.expit` (both float64 and float32).
EXPIT_MAX_ULP = 4
# Maximum allowed ULP gap against `scipy.special.erf`/`erfc` float32.
SPECIAL_F32_MAX_ULP = 2


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Ensure every test starts and ends with hotkernels uninstalled."""
    hotkernels.uninstall()
    yield
    hotkernels.uninstall()


def _ulp_diff_f64(got: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Return signed-magnitude IEEE-754 float64 ULP distance element-wise."""
    g = np.asarray(got, dtype=np.float64).view(np.uint64)
    r = np.asarray(ref, dtype=np.float64).view(np.uint64)
    gi = np.where(g >> np.uint64(63), np.int64(-1) * (g & np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64), g.astype(np.int64))
    ri = np.where(r >> np.uint64(63), np.int64(-1) * (r & np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64), r.astype(np.int64))
    return np.abs(gi - ri)


def _ulp_diff_f32(got: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Return signed-magnitude IEEE-754 float32 ULP distance element-wise."""
    g = np.asarray(got, dtype=np.float32).view(np.uint32)
    r = np.asarray(ref, dtype=np.float32).view(np.uint32)
    gi = np.where(g >> np.uint32(31), np.int64(-1) * (g & np.uint32(0x7FFFFFFF)).astype(np.int64), g.astype(np.int64))
    ri = np.where(r >> np.uint32(31), np.int64(-1) * (r & np.uint32(0x7FFFFFFF)).astype(np.int64), r.astype(np.int64))
    return np.abs(gi - ri)


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_lazy_import_does_not_load_scipy_and_hooks_on_late_import() -> None:
    """`install(inexact=True)` never imports `scipy` and hooks it once imported."""
    program = """
import sys, numpy as np, hotkernels
hotkernels.install(inexact=True)
assert "scipy" not in sys.modules, "install() imported scipy"
assert "scipy.special" not in sys.modules, "install() imported scipy.special"
import scipy.special as sp
x = np.linspace(-3.0, 3.0, 1024, dtype=np.float64)
y_erf = sp.erf(x)
y_erfc = sp.erfc(x)
y_expit = sp.expit(x)
counts = {k.name: k.calls for k in hotkernels.report().kernels}
for name in ("erf_inexact_f64", "erfc_inexact_f64", "expit_inexact_f64"):
    assert counts[name] == 1, f"{name} had {counts[name]} calls"
hotkernels.uninstall()
assert not any(type(f).__name__ == "_DeferredModuleFinder" for f in sys.meta_path)
np.testing.assert_allclose(y_erf, sp.erf(x), rtol=1e-14, atol=1e-15)
np.testing.assert_allclose(y_erfc, sp.erfc(x), rtol=1e-14, atol=1e-15)
np.testing.assert_allclose(y_expit, sp.expit(x), rtol=1e-14, atol=1e-15)
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_foreign_scipy_special_module_is_left_alone() -> None:
    """A mock `scipy.special` with non-ufunc callables leaves the 6 hooks off."""
    program = """
import sys, types, hotkernels
fake = types.ModuleType("scipy.special")
for name in ("erf", "erfc", "expit"):
    setattr(fake, name, lambda x: "scipy's own")
sys.modules["scipy.special"] = fake
hotkernels.install(inexact=True)
rep = hotkernels.report()
assert rep.installed
assert sum("scipy" in p for p in rep.problems) == 6, rep.problems
assert fake.erf(None) == "scipy's own"
assert fake.erfc(None) == "scipy's own"
assert fake.expit(None) == "scipy's own"
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_gating_inexact_and_uninstall() -> None:
    """`install()` leaves `scipy.special` untouched; `inexact=True` hooks it; `uninstall()` restores it."""
    x64 = np.linspace(-2.0, 2.0, 512, dtype=np.float64)
    x32 = x64.astype(np.float32)

    hotkernels.install()
    assert not any(_binding.applied(h) for h in SCIPY_HOOKS)
    sp.erf(x64)
    sp.erfc(x64)
    sp.expit(x64)
    counts = _binding.counters()[0]
    for name in ("erf_inexact_f64", "erfc_inexact_f64", "expit_inexact_f64"):
        assert counts[name] == 0

    with hotkernels.enabled(inexact=True):
        assert all(_binding.applied(h) for h in SCIPY_HOOKS)
        for fn in (sp.erf, sp.erfc, sp.expit):
            fn(x64)
            fn(x32)
        counts = _binding.counters()[0]
        for op in ("erf", "erfc", "expit"):
            assert counts[f"{op}_inexact_f64"] == 1
            assert counts[f"{op}_inexact_f32"] == 1

    assert not any(_binding.applied(h) for h in SCIPY_HOOKS)
    assert hotkernels.report().installed and not hotkernels.report().inexact


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_accuracy_specials_and_errstate() -> None:
    """Check finite accuracy, subnormals, NaN quieting, and zero FP flags."""
    rng = np.random.default_rng(630)
    x64_erf = rng.uniform(-7.0, 7.0, 4096)
    x64_erfc = rng.uniform(-6.5, 27.25, 4096)
    x64_expit = rng.uniform(-760.0, 760.0, 4096)
    x32_erf = rng.uniform(-5.5, 5.5, 4096).astype(np.float32)
    x32_erfc = rng.uniform(-5.0, 11.0, 4096).astype(np.float32)
    x32_expit = rng.uniform(-110.0, 110.0, 4096).astype(np.float32)

    ref_erf64 = sp.erf(x64_erf)
    ref_erfc64_math = np.array([math.erfc(v) for v in x64_erfc.tolist()], dtype=np.float64)
    ref_expit64 = sp.expit(x64_expit)
    ref_erf32 = sp.erf(x32_erf)
    ref_erfc32 = sp.erfc(x32_erfc)
    ref_expit32 = sp.expit(x32_expit)

    specials_f64 = np.array([
        0.0, -0.0, 5e-324, -5e-324, np.inf, -np.inf,
        np.uint64(0x7FF0000000000001).view(np.float64),  # sNaN with payload
        np.uint64(0xFFF8000000001234).view(np.float64),  # negative qNaN with payload
        26.54, 26.64174755704633, 27.0, 27.285,
    ], dtype=np.float64)

    hotkernels.install(inexact=True)
    with np.errstate(all="raise"):
        got_erf64 = sp.erf(x64_erf)
        got_erfc64 = sp.erfc(x64_erfc)
        got_expit64 = sp.expit(x64_expit)
        got_erf32 = sp.erf(x32_erf)
        got_erfc32 = sp.erfc(x32_erfc)
        got_expit32 = sp.expit(x32_expit)
        for fn in (sp.erf, sp.erfc, sp.expit):
            out = fn(specials_f64)
            assert np.isnan(out[6]) and (out[6:7].view(np.uint64)[0] & np.uint64(0x0008000000000000)) != 0
            assert np.isnan(out[7])

    assert int(_ulp_diff_f64(got_erf64, ref_erf64).max()) <= ERF_F64_MAX_ULP
    assert int(_ulp_diff_f64(got_erfc64, ref_erfc64_math).max()) <= ERFC_F64_MATH_MAX_ULP
    assert int(_ulp_diff_f64(got_expit64, ref_expit64).max()) <= EXPIT_MAX_ULP
    assert int(_ulp_diff_f32(got_erf32, ref_erf32).max()) <= SPECIAL_F32_MAX_ULP
    assert int(_ulp_diff_f32(got_erfc32, ref_erfc32).max()) <= SPECIAL_F32_MAX_ULP
    assert int(_ulp_diff_f32(got_expit32, ref_expit32).max()) <= EXPIT_MAX_ULP


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_inplace_strided_overlap_and_complex() -> None:
    """Verify in-place aliasing, strided/2D/reversed layouts, overlap fallback, and complex fallback."""
    rng = np.random.default_rng(7)
    base = rng.uniform(-3.0, 3.0, 256)
    z = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    ref_z_erf = sp.erf(z)
    ref_z_erfc = sp.erfc(z)
    ref_overlap = {name: getattr(sp, name)(base[1:], out=base.copy()[:-1]).copy()
                   for name in ("erf", "erfc", "expit")}
    # Compute reference values before installing.
    ref_vals = {name: getattr(sp, name)(base) for name in ("erf", "erfc", "expit")}

    hotkernels.install(inexact=True)
    for name in ("erf", "erfc", "expit"):
        fn = getattr(sp, name)
        buf = base.copy()
        fn(buf, out=buf)
        np.testing.assert_allclose(buf, ref_vals[name], rtol=1e-14, atol=1e-15)

        ov = base.copy()
        fn(ov[1:], out=ov[:-1])
        np.testing.assert_allclose(ov[:-1], ref_overlap[name], rtol=1e-14, atol=1e-15)

        np.testing.assert_allclose(fn(base[::2]), ref_vals[name][::2], rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(fn(base[::-1]), ref_vals[name][::-1], rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(fn(base.reshape(16, 16)), ref_vals[name].reshape(16, 16), rtol=1e-14, atol=1e-15)

    np.testing.assert_array_equal(sp.erf(z), ref_z_erf)
    np.testing.assert_array_equal(sp.erfc(z), ref_z_erfc)


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_threads_bit_identical_parity() -> None:
    """`threads=4` matches `threads=1` bit-for-bit on 100,000 elements."""
    rng = np.random.default_rng(123)
    x64 = rng.uniform(-6.0, 26.0, PARITY_N)
    x32 = rng.uniform(-5.0, 10.0, PARITY_N).astype(np.float32)

    hotkernels.install(inexact=True, threads=1)
    ref64 = {name: getattr(sp, name)(x64) for name in ("erf", "erfc", "expit")}
    ref32 = {name: getattr(sp, name)(x32) for name in ("erf", "erfc", "expit")}

    hotkernels.set_threads(4)
    for name in ("erf", "erfc", "expit"):
        fn = getattr(sp, name)
        assert fn(x64).tobytes() == ref64[name].tobytes(), f"{name} f64 mismatch"
        assert fn(x32).tobytes() == ref32[name].tobytes(), f"{name} f32 mismatch"


@pytest.mark.skipif(not HAS_SCIPY_INEXACT, reason="scipy.special kernels not built on this arch")
def test_black_scholes_end_to_end() -> None:
    """End-to-end Black-Scholes European call pricing matches plain NumPy+SciPy."""
    rng = np.random.default_rng(2026)
    s = rng.uniform(50.0, 150.0, BS_N)
    k = rng.uniform(50.0, 150.0, BS_N)
    t = rng.uniform(0.05, 5.0, BS_N)
    r = rng.uniform(0.0, 0.08, BS_N)
    sigma = rng.uniform(0.1, 0.6, BS_N)

    def price() -> np.ndarray:
        """Compute European call option prices using `sp.erfc`."""
        sqrt_t = np.sqrt(t)
        d1 = (np.log(s / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        nd1 = 0.5 * sp.erfc(-d1 / math.sqrt(2.0))
        nd2 = 0.5 * sp.erfc(-d2 / math.sqrt(2.0))
        return s * nd1 - k * np.exp(-r * t) * nd2

    expected = price()
    hotkernels.install(inexact=True)
    got = price()
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)
