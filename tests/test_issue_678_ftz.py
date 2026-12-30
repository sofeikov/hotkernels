"""Regression tests for Bug 4 of GitHub issue #678: FTZ/DAZ subnormal handling.

When a thread enables flush-to-zero / denormals-are-zero mode (MXCSR.FTZ bit 15
or MXCSR.DAZ bit 6 on x86-64; FPCR.FZ bit 24 on ARM64), NumPy's floating-point
operations treat subnormal numbers as zero. Hooks and helpers that inspect
float bits with integer instructions, rely on exact -0.0 bit checks, or convert
subnormal float32 bounds must fall back to NumPy so results and warnings match.

Every FTZ/DAZ check runs inside a child Python process that loads a small
session-compiled C shared library to toggle the hardware control register, so
non-IEEE mode never leaks into the pytest process or other test modules.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import hotkernels

# Machine names reported by platform.machine() on supported architectures.
ARM64_MACHINES = ("arm64", "aarch64")
X86_64_MACHINES = ("x86_64", "AMD64")

# Modes passed to the C helper `set_ftz`:
# - On ARM64: 1 sets FPCR.FZ (bit 24).
# - On x86-64: 1 sets MXCSR.FTZ (0x8000), 2 sets MXCSR.DAZ (0x0040),
#   3 sets both FTZ and DAZ (0x8040).
ARM64_FTZ_MODES = (1,)
X86_64_FTZ_MODES = (1, 2, 3)

# Normal-mode smoke-test array parameters (large enough to exceed kernel min_n).
NORMAL_SEED = 678
NORMAL_MAT_SHAPE = (64, 6)
NORMAL_VEC_LEN = 512
NORMAL_REMAINDER_DIVISOR = 2.5

# C source compiled once per test session into a temporary shared library to
# toggle FTZ/DAZ on the calling thread.
FTZ_HELPER_C = r"""
#if defined(__x86_64__)
#include <xmmintrin.h>
void set_ftz(int mode) {
    unsigned int csr = _mm_getcsr();
    csr &= ~0x8040u;
    if (mode & 1) csr |= 0x8000u;
    if (mode & 2) csr |= 0x0040u;
    _mm_setcsr(csr);
}
#elif defined(__aarch64__)
void set_ftz(int mode) {
    unsigned long fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (mode) fpcr |= (1ul << 24);
    else fpcr &= ~(1ul << 24);
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr));
}
#endif
"""

# Child process script invoked with argv: [libpath, mode, use_hk, case_name].
CHILD_RUNNER_SCRIPT = r"""
import ctypes
import json
import sys
import warnings

import numpy as np


def _describe(val):
    if isinstance(val, np.ndarray):
        return ["arr", val.dtype.str, list(val.shape), np.ascontiguousarray(val).tobytes().hex()]
    if isinstance(val, np.generic):
        return ["scalar", val.dtype.str, val.tobytes().hex()]
    if isinstance(val, tuple):
        return ["tuple", [_describe(x) for x in val]]
    if isinstance(val, list):
        return ["list", [_describe(x) for x in val]]
    if isinstance(val, float):
        return ["float", np.float64(val).tobytes().hex()]
    return ["obj", type(val).__name__, repr(val)]


def _mixed_shuffled(dtype, n, scale, seed):
    rng = np.random.default_rng(seed)
    half = n // 2
    lo = rng.uniform(-100.0, -1.0, half // 2).astype(dtype)
    hi = rng.uniform(1.0, 100.0, half - half // 2).astype(dtype)
    subs = np.array([(i - (n - half) // 2) * scale for i in range(n - half)], dtype=dtype)
    arr = np.concatenate([lo, hi, subs])
    rng.shuffle(arr)
    return arr


def _build_cases(name):
    sub64 = np.array(
        [3e-310, 1e-310, 0.0, -0.0, -1e-310, -3e-310, 2e-310, 5e-324, -5e-324],
        dtype=np.float64,
    )
    sub64_pos = np.array([3e-310, 1e-310, 2e-310, 5e-324, 0.0], dtype=np.float64)
    sub64_signed = np.array(
        [-2e-310, 1e-310, -3e-310, 2e-310, 1e-310, -2e-310, -1e-310, -3e-310],
        dtype=np.float64,
    )
    sub32 = np.array(
        [3e-40, 1e-40, 0.0, -0.0, -1e-40, -3e-40, 2e-40, 1.4e-45, -1.4e-45],
        dtype=np.float32,
    )
    sub32_signed = np.array(
        [-2e-40, 1e-40, -3e-40, 2e-40, 1e-40, -2e-40, -1e-40, -3e-40],
        dtype=np.float32,
    )

    if name == "issue_678_repro":
        m = np.array([[3e-310, 1e-310, 0.0, 2e-310]] * 64, dtype=np.float64)
        z = np.zeros(4, dtype=np.float64)
        f = np.full(4, 1e-307, dtype=np.float64)
        return [
            ("argsort_rows", lambda: np.argsort(m, axis=1)[0]),
            ("zeros_mod_sub", lambda: (z % 1e-310)[0]),
            ("small_mod_neg_small", lambda: (f % -3e-308)[0]),
        ]

    if name == "sort_rows":
        m_with0 = np.tile(
            np.array([3e-310, 1e-310, 0.0, 2e-310, -1e-310, -3e-310], dtype=np.float64),
            (64, 1),
        ).copy()
        m_no0 = np.tile(
            np.array([3e-310, 1e-310, 2e-310, -1e-310, -3e-310, 5e-324], dtype=np.float64),
            (64, 1),
        ).copy()

        def _sort_inplace(arr, **kw):
            buf = arr.copy()
            buf.sort(**kw)
            return buf

        return [
            ("sort_with0", lambda: np.sort(m_with0, axis=1)),
            ("sort_stable_with0", lambda: np.sort(m_with0, axis=1, kind="stable")),
            ("sort_inplace_with0", lambda: _sort_inplace(m_with0, axis=1)),
            ("argsort_with0", lambda: np.argsort(m_with0, axis=1)),
            ("argsort_stable_with0", lambda: np.argsort(m_with0, axis=1, kind="stable")),
            ("sort_no0", lambda: np.sort(m_no0, axis=1)),
            ("sort_stable_no0", lambda: np.sort(m_no0, axis=1, kind="stable")),
            ("sort_inplace_no0", lambda: _sort_inplace(m_no0, axis=1)),
            ("argsort_no0", lambda: np.argsort(m_no0, axis=1)),
            ("argsort_stable_no0", lambda: np.argsort(m_no0, axis=1, kind="stable")),
        ]

    if name == "sort_stable_and_lexsort":
        d64 = _mixed_shuffled(np.float64, 512, 1e-312, 11)
        d32 = _mixed_shuffled(np.float32, 512, 1e-42, 12)
        idx = np.arange(512, dtype=np.int64)

        def _sort_inplace_stable(arr):
            buf = arr.copy()
            buf.sort(kind="stable")
            return buf

        return [
            ("sort_stable_f64", lambda: np.sort(d64, kind="stable")),
            ("sort_inplace_stable_f64", lambda: _sort_inplace_stable(d64)),
            ("lexsort_single_f64", lambda: np.lexsort((d64,))),
            ("lexsort_pair_f64", lambda: np.lexsort((idx, d64))),
            ("sort_stable_f32", lambda: np.sort(d32, kind="stable")),
            ("sort_inplace_stable_f32", lambda: _sort_inplace_stable(d32)),
            ("lexsort_single_f32", lambda: np.lexsort((d32,))),
            ("lexsort_pair_f32", lambda: np.lexsort((idx, d32))),
        ]

    if name == "argsort_1d":
        d64 = _mixed_shuffled(np.float64, 512, 1e-312, 21)
        d32 = _mixed_shuffled(np.float32, 512, 1e-42, 22)
        s64 = np.array([(i - 256) * 5e-324 for i in range(512)], dtype=np.float64)
        np.random.default_rng(23).shuffle(s64)
        s32 = np.array([(i - 256) * 1.4e-45 for i in range(512)], dtype=np.float32)
        np.random.default_rng(24).shuffle(s32)
        return [
            ("argsort_stable_f64", lambda: np.argsort(d64, kind="stable")),
            ("argsort_default_f64", lambda: np.argsort(d64)),
            ("argsort_default_subonly_f64", lambda: np.argsort(s64)),
            ("argsort_stable_f32", lambda: np.argsort(d32, kind="stable")),
            ("argsort_default_f32", lambda: np.argsort(d32)),
            ("argsort_default_subonly_f32", lambda: np.argsort(s32)),
        ]

    if name == "remainder":
        a64 = np.resize(sub64, 64).copy()
        z64 = np.zeros(32, dtype=np.float64)
        small_pos = np.full(32, 1e-307, dtype=np.float64)
        small_neg = np.full(32, -1e-307, dtype=np.float64)
        pow2_min = float(np.ldexp(1.0, -1022))

        def _rem_inplace(arr, c):
            buf = arr.copy()
            buf %= c
            return buf

        return [
            ("zeros_mod_sub", lambda: z64 % 1e-310),
            ("sub_mod_sub", lambda: a64 % 1e-310),
            ("sub_mod_one", lambda: a64 % 1.0),
            ("sub_mod_neg_one", lambda: a64 % -1.0),
            ("small_mod_neg_small", lambda: small_pos % -3e-308),
            ("small_mod_pos_small", lambda: small_pos % 3e-308),
            ("neg_small_mod_pos_small", lambda: small_neg % 3e-308),
            ("small_mod_sub", lambda: small_pos % 1e-310),
            ("sub_mod_pow2_min", lambda: a64 % pow2_min),
            ("inplace_small_mod_neg_small", lambda: _rem_inplace(small_pos, -3e-308)),
            ("np_remainder_zeros_sub", lambda: np.remainder(z64, 1e-310)),
            ("np_mod_small_neg_small", lambda: np.mod(small_pos, -3e-308)),
        ]

    if name == "count_nonzero":
        a64 = np.resize(sub64, 1000).copy()
        a64_s = np.resize(sub64, 16).copy()
        only64 = np.resize(np.array([3e-310, 1e-310, -2e-310, 5e-324], dtype=np.float64), 1000).copy()
        return [
            ("cnz_f64_16", lambda: np.count_nonzero(a64_s)),
            ("cnz_f64_1000", lambda: np.count_nonzero(a64)),
            ("cnz_f64_only", lambda: np.count_nonzero(only64)),
        ]

    if name == "accumulate":
        pos16 = np.resize(sub64_pos, 16).copy()
        pos1000 = np.resize(sub64_pos, 1000).copy()
        rising = np.array([1e-310 + i * 5e-324 for i in range(1000)], dtype=np.float64)
        flat = np.full(1000, 3e-310, dtype=np.float64)
        mat = np.resize(sub64_pos, 32 * 40).reshape(32, 40).copy()
        return [
            ("max_acc_pos16", lambda: np.maximum.accumulate(pos16)),
            ("fmax_acc_pos16", lambda: np.fmax.accumulate(pos16)),
            ("max_acc_pos1000", lambda: np.maximum.accumulate(pos1000)),
            ("fmax_acc_pos1000", lambda: np.fmax.accumulate(pos1000)),
            ("max_acc_rising", lambda: np.maximum.accumulate(rising)),
            ("fmax_acc_rising", lambda: np.fmax.accumulate(rising)),
            ("max_acc_flat", lambda: np.maximum.accumulate(flat)),
            ("fmax_acc_flat", lambda: np.fmax.accumulate(flat)),
            ("max_acc_axis0", lambda: np.maximum.accumulate(mat, axis=0)),
            ("fmax_acc_axis0", lambda: np.fmax.accumulate(mat, axis=0)),
        ]

    if name == "reduceat":
        a64 = np.tile(sub64_signed, 32).copy()
        a32 = np.tile(sub32_signed, 32).copy()
        idx2 = np.arange(0, 256, 2, dtype=np.intp)
        idx16 = np.arange(0, 256, 16, dtype=np.intp)
        return [
            ("max_red_f64_2", lambda: np.maximum.reduceat(a64, idx2)),
            ("min_red_f64_2", lambda: np.minimum.reduceat(a64, idx2)),
            ("fmax_red_f64_2", lambda: np.fmax.reduceat(a64, idx2)),
            ("fmin_red_f64_2", lambda: np.fmin.reduceat(a64, idx2)),
            ("max_red_f64_16", lambda: np.maximum.reduceat(a64, idx16)),
            ("min_red_f64_16", lambda: np.minimum.reduceat(a64, idx16)),
            ("fmax_red_f64_16", lambda: np.fmax.reduceat(a64, idx16)),
            ("fmin_red_f64_16", lambda: np.fmin.reduceat(a64, idx16)),
            ("fmax_red_f32_2", lambda: np.fmax.reduceat(a32, idx2)),
            ("fmin_red_f32_2", lambda: np.fmin.reduceat(a32, idx2)),
            ("fmax_red_f32_16", lambda: np.fmax.reduceat(a32, idx16)),
            ("fmin_red_f32_16", lambda: np.fmin.reduceat(a32, idx16)),
        ]

    if name == "median_quantile":
        a11 = np.array(
            [9e-310, 1e-310, 5e-324, 8e-310, 2e-310, 7e-310, 3e-310, 6e-310, 4e-310, 5e-310, 1e-309],
            dtype=np.float64,
        )
        p64 = np.array([(i + 1) * 5e-324 for i in range(511)], dtype=np.float64)
        np.random.default_rng(31).shuffle(p64)
        p32 = np.array([(i + 1) * 1.4e-45 for i in range(511)], dtype=np.float32)
        np.random.default_rng(32).shuffle(p32)
        return [
            ("median_11", lambda: np.median(a11)),
            ("median_f64_511", lambda: np.median(p64)),
            ("median_f32_511", lambda: np.median(p32)),
            ("quantile_0_11", lambda: np.quantile(a11, 0)),
            ("quantile_05_511", lambda: np.quantile(p64, 0.5)),
            ("quantile_0_f32_511", lambda: np.quantile(p32, 0)),
            ("percentile_0_11", lambda: np.percentile(a11, 0)),
            ("percentile_50_511", lambda: np.percentile(p64, 50)),
        ]

    if name == "clip":
        a32 = np.resize(sub32, 64).copy()
        a64 = np.resize(sub64, 64).copy()
        lo32, hi32 = np.float32(1e-40), np.float32(2e-40)
        mlo32 = np.float32(-2e-40)
        lo64, hi64 = 1e-310, 2e-310

        def _clip_inplace(arr, lo, hi):
            buf = arr.copy()
            np.clip(buf, lo, hi, out=buf)
            return buf

        return [
            ("np_clip_f32_sub", lambda: np.clip(a32, lo32, hi32)),
            ("m_clip_f32_sub", lambda: a32.clip(lo32, hi32)),
            ("np_clip_f32_msub", lambda: np.clip(a32, mlo32, hi32)),
            ("inplace_clip_f32_sub", lambda: _clip_inplace(a32, lo32, hi32)),
            ("np_clip_f64_sub", lambda: np.clip(a64, lo64, hi64)),
            ("m_clip_f64_sub", lambda: a64.clip(lo64, hi64)),
            ("inplace_clip_f64_sub", lambda: _clip_inplace(a64, lo64, hi64)),
        ]

    if name == "bottleneck_nanmedian":
        import bottleneck as bn
        p64 = np.array([(i + 1) * 5e-324 for i in range(511)], dtype=np.float64)
        np.random.default_rng(41).shuffle(p64)
        return [
            ("bn_nanmedian_pos", lambda: bn.nanmedian(p64)),
        ]

    raise ValueError(f"unknown case {name!r}")


def main():
    libpath = sys.argv[1]
    mode = int(sys.argv[2])
    use_hk = sys.argv[3] == "1"
    case_name = sys.argv[4]

    if case_name == "bottleneck_nanmedian":
        import bottleneck  # import before hotkernels.install() so bottleneck hooks apply
    cases = _build_cases(case_name)
    if use_hk:
        import hotkernels
        hotkernels.install()

    lib = ctypes.CDLL(libpath)
    lib.set_ftz.argtypes = [ctypes.c_int]
    out = {}
    lib.set_ftz(mode)
    try:
        for label, fn in cases:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = fn()
            out[label] = [_describe(res), sorted(str(m.message) for m in caught)]
    finally:
        lib.set_ftz(0)
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main()
"""


def _ftz_modes() -> tuple[int, ...]:
    """Return the hardware FTZ/DAZ modes supported on this CPU architecture.

    Returns:
        A tuple of integer mode flags accepted by ``FTZ_HELPER_C.set_ftz``, or
        an empty tuple on unsupported architectures.
    """
    machine = platform.machine()
    if machine in ARM64_MACHINES:
        return ARM64_FTZ_MODES
    if machine in X86_64_MACHINES:
        return X86_64_FTZ_MODES
    return ()


@pytest.fixture(scope="session")
def ftz_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the tiny C FTZ/DAZ helper shared library once per test session.

    Args:
        tmp_path_factory: Pytest session temporary directory factory.

    Returns:
        Path to the compiled shared library.
    """
    if not _ftz_modes():
        pytest.skip(f"FTZ/DAZ test helper not defined for {platform.machine()}")
    if shutil.which("cc") is None:
        pytest.skip("C compiler 'cc' not available")
    libpath = tmp_path_factory.mktemp("ftz_helper") / "ftz.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(libpath)],
        input=FTZ_HELPER_C,
        text=True,
        check=True,
    )
    return libpath


def _run_case_subprocess(libpath: Path, case_name: str, mode: int, use_hk: bool) -> dict[str, Any]:
    """Run one FTZ/DAZ test group inside a fresh child Python process.

    Args:
        libpath: Path to the compiled FTZ/DAZ helper shared library.
        case_name: Name of the case group inside ``CHILD_RUNNER_SCRIPT``.
        mode: Hardware FTZ/DAZ mode flag passed to ``set_ftz``.
        use_hk: Whether to call ``hotkernels.install()`` before running.

    Returns:
        Mapping from sub-case label to ``[described_value, warning_messages]``.
    """
    proc = subprocess.run(
        [sys.executable, "-c", CHILD_RUNNER_SCRIPT, str(libpath), str(mode), "1" if use_hk else "0", case_name],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _assert_matches_numpy_under_ftz(libpath: Path, case_name: str) -> None:
    """Assert every sub-case in ``case_name`` matches plain NumPy under all FTZ/DAZ modes.

    Args:
        libpath: Path to the compiled FTZ/DAZ helper shared library.
        case_name: Name of the case group inside ``CHILD_RUNNER_SCRIPT``.
    """
    for mode in _ftz_modes():
        plain = _run_case_subprocess(libpath, case_name, mode, use_hk=False)
        hk = _run_case_subprocess(libpath, case_name, mode, use_hk=True)
        diffs = {
            label: (plain[label], hk[label])
            for label in plain
            if plain[label] != hk[label]
        }
        assert not diffs, f"FTZ/DAZ mismatch for {case_name} (mode={mode}): {diffs}"


def test_issue_678_bug4_repro(ftz_lib_path: Path) -> None:
    """Exact Bug 4 reproduction from GitHub issue #678 matches plain NumPy.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "issue_678_repro")


def test_sort_rows_ftz(ftz_lib_path: Path) -> None:
    """2-D short-row sort and argsort match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "sort_rows")


def test_sort_stable_and_lexsort_ftz(ftz_lib_path: Path) -> None:
    """1-D stable sort, in-place stable sort, and lexsort match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "sort_stable_and_lexsort")


def test_argsort_1d_ftz(ftz_lib_path: Path) -> None:
    """1-D stable and default argsort on float64 and float32 match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "argsort_1d")


def test_remainder_ftz(ftz_lib_path: Path) -> None:
    """Float64 remainder (`x % c`, `np.remainder`, `np.mod`, `%=`) matches plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "remainder")


def test_count_nonzero_ftz(ftz_lib_path: Path) -> None:
    """`np.count_nonzero` on float64 subnormals matches plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "count_nonzero")


def test_accumulate_ftz(ftz_lib_path: Path) -> None:
    """1-D and axis=0 `maximum.accumulate` and `fmax.accumulate` match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "accumulate")


def test_reduceat_ftz(ftz_lib_path: Path) -> None:
    """Float64/float32 `maximum`/`minimum`/`fmax`/`fmin.reduceat` match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "reduceat")


def test_median_quantile_percentile_ftz(ftz_lib_path: Path) -> None:
    """`np.median`, `np.quantile`, and `np.percentile` match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "median_quantile")


def test_clip_ftz(ftz_lib_path: Path) -> None:
    """`np.clip`, `x.clip`, and in-place `np.clip(..., out=x)` match plain NumPy under FTZ/DAZ.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    _assert_matches_numpy_under_ftz(ftz_lib_path, "clip")


def test_bottleneck_nanmedian_ftz(ftz_lib_path: Path) -> None:
    """`bottleneck.nanmedian` matches plain bottleneck under FTZ/DAZ when installed.

    Args:
        ftz_lib_path: Path to the compiled FTZ/DAZ helper shared library.
    """
    pytest.importorskip("bottleneck")
    _assert_matches_numpy_under_ftz(ftz_lib_path, "bottleneck_nanmedian")


def _kernel_calls() -> dict[str, int]:
    """Return a map from kernel name to its current call count in ``hotkernels.report()``.

    Returns:
        Dictionary mapping each kernel's name to its recorded ``calls`` count.
    """
    return {entry.name: entry.calls for entry in hotkernels.report().kernels}


def test_normal_mode_still_takes_kernels() -> None:
    """With FTZ/DAZ disabled (default IEEE mode), guarded kernels still run as expected."""
    hotkernels.uninstall()
    hotkernels.install()
    try:
        rng = np.random.default_rng(NORMAL_SEED)
        m = rng.standard_normal(NORMAL_MAT_SHAPE)
        a = rng.standard_normal(NORMAL_VEC_LEN)
        b = rng.standard_normal(NORMAL_VEC_LEN)

        before = _kernel_calls()
        _ = np.sort(m, axis=1)
        _ = np.argsort(m, axis=1)
        _ = np.sort(a, kind="stable")
        _ = np.argsort(a, kind="stable")
        _ = np.lexsort((a,))
        _ = b % NORMAL_REMAINDER_DIVISOR
        after = _kernel_calls()

        delta = {name: after[name] - before[name] for name in after}
        assert delta["sort_rows_f64"] > 0
        assert delta["argsort_rows_f64"] > 0
        assert delta["sort_stable_f64"] > 0
        assert delta["argsort_f64"] > 0
        assert delta["lexsort_f64"] > 0
        assert delta["remainder_f64"] > 0
    finally:
        hotkernels.uninstall()
