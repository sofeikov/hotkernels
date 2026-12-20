"""Tests for opt-in multi-core execution of compute-bound eager hotkernels calls.

Exercises the shared `hotkernels._pool` worker pool, all four parallelized eager
families (inexact math ufuncs, 2D bottleneck and axis reductions, parallel radix
`argsort`/`sort`/`lexsort`/`unique`, batched FFT, `searchsorted`/`digitize`,
and `interp`), hardware FP exception flag OR-reduction, rollback parity,
coexistence with `hotkernels.fuse`, Python thread concurrency, `os.fork()`
safety, public APIs, `HOTKERNELS_THREADS`, BLAS/OpenMP caps, and the CLI.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import warnings
from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import _binding, _fused, _pool

# Low threshold so modest deterministic test arrays always split across workers.
TEST_THRESHOLD = 128
# Thread counts verified across correctness tests.
THREAD_COUNTS = (1, 2, 4)


def _assert_bits_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays or scalars match in shape, dtype, and raw byte pattern."""
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    assert a.tobytes() == e.tobytes()


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Restore clean hotkernels, threshold, and fusion state around each test."""
    hotkernels.uninstall()
    hotkernels.fuse.disable()
    _binding.set_parallel_threshold(0)
    yield
    _binding.set_parallel_threshold(0)
    hotkernels.fuse.disable()
    hotkernels.uninstall()


def test_shared_pool_capsule_and_coexistence() -> None:
    """`_binding` and `_fused` share the single `_pool` worker set."""
    hotkernels.install(inexact=True, threads=4)
    assert hotkernels.fuse.enable(install=False, threads=4)
    rng = np.random.default_rng(1)
    x = rng.uniform(-2.0, 2.0, 65_536)
    got_eager = np.tanh(x)
    assert _pool.worker_count() >= 3
    workers_after_eager = _pool.worker_count()

    lnp = hotkernels.get_lazy()
    lx = lnp.asarray(np.linspace(0.0, 1.0, 200_000))
    got_fused = (lx * 2.5 + 1.0).gather()
    assert _pool.worker_count() == workers_after_eager
    _assert_bits_equal(got_fused, np.linspace(0.0, 1.0, 200_000) * 2.5 + 1.0)
    np.testing.assert_allclose(got_eager, np.tanh(x), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("n", [129, 255, 256, 257, 1023, 2048, 4099])
@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_math_ufuncs_bit_identical_f64_and_f32(n: int, threads: int) -> None:
    """Inexact math ufuncs match `threads=1` bit-for-bit across threads and odd sizes."""
    rng = np.random.default_rng(10 + n)
    x64 = rng.uniform(0.1, 3.0, n)
    y64 = rng.uniform(0.1, 3.0, n)
    x32 = x64.astype(np.float32)
    y32 = y64.astype(np.float32)

    unary_f64 = (np.cos, np.sin, np.exp, np.cbrt, np.tanh, np.log, np.log1p, np.tan)
    unary_f32 = (np.cos, np.sin, np.exp, np.log, np.tanh)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=1)
    ref_u64 = [fn(x64) for fn in unary_f64]
    ref_b64 = [np.arctan2(x64, y64), np.hypot(x64, y64), np.power(x64, 3), np.power(x64, 2.3), np.power(x64, y64)]
    ref_u32 = [fn(x32) for fn in unary_f32]
    ref_b32 = np.arctan2(x32, y32)
    ref_strided = np.tanh(x64[::2])
    ref_bcast = np.arctan2(x64, 1.5)
    inplace_ref = x64.copy()
    np.cos(inplace_ref, out=inplace_ref)

    hotkernels.set_threads(threads)
    for fn, ref in zip(unary_f64, ref_u64):
        _assert_bits_equal(fn(x64), ref)
    for got, ref in zip(
        (np.arctan2(x64, y64), np.hypot(x64, y64), np.power(x64, 3), np.power(x64, 2.3), np.power(x64, y64)),
        ref_b64,
    ):
        _assert_bits_equal(got, ref)
    for fn, ref in zip(unary_f32, ref_u32):
        _assert_bits_equal(fn(x32), ref)
    _assert_bits_equal(np.arctan2(x32, y32), ref_b32)
    _assert_bits_equal(np.tanh(x64[::2]), ref_strided)
    _assert_bits_equal(np.arctan2(x64, 1.5), ref_bcast)
    inp = x64.copy()
    np.cos(inp, out=inp)
    _assert_bits_equal(inp, inplace_ref)


def test_math_fp_exception_flags_or_reduced_from_worker() -> None:
    """Exceptions raised strictly in a worker chunk (`tid > 0`) still fire under `np.errstate`."""
    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=4)
    n = 2048

    # log(-1.0) in tail -> invalid
    x_inv = np.ones(n, dtype=np.float64)
    x_inv[-5] = -1.0
    with np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError):
            np.log(x_inv)

    # log(0.0) in tail -> divide by zero
    x_div = np.ones(n, dtype=np.float64)
    x_div[-3] = 0.0
    with np.errstate(divide="raise"):
        with pytest.raises(FloatingPointError):
            np.log(x_div)

    # exp(1000.0) in tail -> overflow
    x_over = np.zeros(n, dtype=np.float64)
    x_over[-2] = 1000.0
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError):
            np.exp(x_over)

    # exp(-1000.0) in tail -> underflow
    x_under = np.zeros(n, dtype=np.float64)
    x_under[-1] = -1000.0
    with np.errstate(under="raise"):
        with pytest.raises(FloatingPointError):
            np.exp(x_under)

    # Warning mode must emit a RuntimeWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(divide="warn"):
            out = np.log(x_div)
        assert np.isneginf(out[-3])
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_bottleneck_and_axis_reductions_bit_exact_and_rollback() -> None:
    """2D bottleneck reductions and axis sum/mean/var/std match NumPy/bottleneck bit-for-bit."""
    bn = pytest.importorskip("bottleneck")
    rng = np.random.default_rng(7)
    a = rng.standard_normal((120, 73))
    a[rng.random(a.shape) < 0.05] = np.nan

    bn_fns = (bn.nanmean, bn.nanstd, bn.nanmin, bn.nanmax)
    ref_cols = [fn(a, axis=0) for fn in bn_fns]
    ref_rows = [fn(a, axis=1) for fn in bn_fns]
    ref_std_ddof = bn.nanstd(a, axis=0, ddof=1)

    b = rng.standard_normal((90, 41))
    b32 = b.astype(np.float32)
    b1d = rng.standard_normal(4096)
    ref_axes = [
        np.sum(b, axis=0), np.sum(b, axis=1), np.sum(b1d),
        np.mean(b, axis=0), np.mean(b, axis=1), np.mean(b1d),
        np.var(b, axis=0), np.var(b, axis=1), np.var(b1d),
        np.std(b, axis=0), np.std(b, axis=1), np.std(b1d),
        np.sum(b32, axis=0), np.mean(b32, axis=1), np.std(b32, axis=0),
    ]

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(threads=4)
    for fn, ref in zip(bn_fns, ref_cols):
        _assert_bits_equal(fn(a, axis=0), ref)
    for fn, ref in zip(bn_fns, ref_rows):
        _assert_bits_equal(fn(a, axis=1), ref)
    _assert_bits_equal(bn.nanstd(a, axis=0, ddof=1), ref_std_ddof)

    got_axes = [
        np.sum(b, axis=0), np.sum(b, axis=1), np.sum(b1d),
        np.mean(b, axis=0), np.mean(b, axis=1), np.mean(b1d),
        np.var(b, axis=0), np.var(b, axis=1), np.var(b1d),
        np.std(b, axis=0), np.std(b, axis=1), np.std(b1d),
        np.sum(b32, axis=0), np.mean(b32, axis=1), np.std(b32, axis=0),
    ]
    for got, ref in zip(got_axes, ref_axes):
        _assert_bits_equal(got, ref)

    # Rollback parity: NaN strictly in a late worker chunk must fall back cleanly to NumPy.
    dirty = rng.standard_normal((120, 41))
    dirty[-1, -1] = np.nan
    dirty_sum = rng.standard_normal((120, 41))
    dirty_sum[-1, -1] = 1e308
    dirty_sum[-2, -1] = 1e308
    hotkernels.uninstall()
    ref_dirty_mean = np.mean(dirty, axis=1)
    hotkernels.install(threads=4)
    _assert_bits_equal(np.mean(dirty, axis=1), ref_dirty_mean)
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError):
            np.sum(dirty_sum, axis=0)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_parallel_radix_argsort_sort_lexsort_unique(threads: int) -> None:
    """Parallel radix sort matches NumPy bit-for-bit across all 6 key types, ties, NaNs, and -0.0."""
    rng = np.random.default_rng(99)
    n = 4097
    f64 = rng.standard_normal(n)
    f64[10] = -0.0
    f64[2000] = 0.0
    f64[1500] = np.nan
    f64[3900] = -np.nan
    f64[50] = f64[3000]
    arrays = [
        f64,
        rng.integers(-10**9, 10**9, size=n, dtype=np.int64),
        rng.integers(0, 2**63 - 1, size=n, dtype=np.uint64),
        rng.standard_normal(n).astype(np.float32),
        rng.integers(-100_000, 100_000, size=n, dtype=np.int32),
        rng.integers(0, 1_000_000, size=n, dtype=np.uint32),
        np.full(n, 42, dtype=np.int64),
    ]
    # Also exercise default (no-ties) argsort path.
    distinct_f64 = rng.permutation(np.arange(n, dtype=np.float64))
    key_a = rng.integers(0, 50, size=n, dtype=np.int64)
    key_b = rng.standard_normal(n)
    uniq_i64 = rng.integers(0, 500, size=n, dtype=np.int64)

    ref_as_stable = [np.argsort(a, kind="stable") for a in arrays]
    ref_s_stable = [np.sort(a, kind="stable") for a in arrays]
    ref_as_default = np.argsort(distinct_f64)
    ref_lex = np.lexsort((key_b, key_a))
    ref_uniq = np.unique(uniq_i64, return_index=True, return_inverse=True, return_counts=True)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(threads=threads)
    for a, ref_idx, ref_val in zip(arrays, ref_as_stable, ref_s_stable):
        _assert_bits_equal(np.argsort(a, kind="stable"), ref_idx)
        _assert_bits_equal(np.sort(a, kind="stable"), ref_val)
        copy = a.copy()
        copy.sort(kind="stable")
        _assert_bits_equal(copy, ref_val)
    _assert_bits_equal(np.argsort(distinct_f64), ref_as_default)
    _assert_bits_equal(np.lexsort((key_b, key_a)), ref_lex)
    got_uniq = np.unique(uniq_i64, return_index=True, return_inverse=True, return_counts=True)
    for g, r in zip(got_uniq, ref_uniq):
        _assert_bits_equal(g, r)


def test_batched_fft_searchsorted_and_interp() -> None:
    """Batched FFT/rfft/irfft, searchsorted/digitize, and interp match `threads=1` bit-for-bit."""
    rng = np.random.default_rng(17)
    x_c128 = rng.standard_normal((16, 128)) + 1j * rng.standard_normal((16, 128))
    x_f64 = rng.standard_normal((16, 128))
    x_f32 = x_f64.astype(np.float32)
    x_spec = np.fft.rfft(x_f64, axis=-1)

    edges = np.sort(rng.standard_normal(256))
    needles_f64 = rng.standard_normal(2049)
    needles_f32 = needles_f64.astype(np.float32)
    xp = np.linspace(-5.0, 5.0, 256)
    fp = np.sin(xp)
    xq = rng.uniform(-6.0, 6.0, 2049)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=1)
    ref_fft = np.fft.fft(x_c128, axis=-1)
    ref_ifft = np.fft.ifft(ref_fft, axis=-1)
    ref_rfft = np.fft.rfft(x_f64, axis=-1)
    ref_irfft = np.fft.irfft(x_spec, axis=-1)
    ref_rfft32 = np.fft.rfft(x_f32, axis=-1)
    ref_ss = np.searchsorted(edges, needles_f64)
    ref_ss_f32 = np.searchsorted(edges, needles_f32)
    ref_dig = np.digitize(needles_f64, edges)
    ref_interp = np.interp(xq, xp, fp)

    hotkernels.set_threads(4)
    _assert_bits_equal(np.fft.fft(x_c128, axis=-1), ref_fft)
    _assert_bits_equal(np.fft.ifft(ref_fft, axis=-1), ref_ifft)
    _assert_bits_equal(np.fft.rfft(x_f64, axis=-1), ref_rfft)
    _assert_bits_equal(np.fft.irfft(x_spec, axis=-1), ref_irfft)
    _assert_bits_equal(np.fft.rfft(x_f32, axis=-1), ref_rfft32)
    _assert_bits_equal(np.searchsorted(edges, needles_f64), ref_ss)
    _assert_bits_equal(np.searchsorted(edges, needles_f32), ref_ss_f32)
    _assert_bits_equal(np.digitize(needles_f64, edges), ref_dig)
    _assert_bits_equal(np.interp(xq, xp, fp), ref_interp)

    # Signalling NaN in float32 needle tail must decline cleanly to NumPy.
    snan_bits = np.array([0x7F800001], dtype=np.uint32).view(np.float32)[0]
    needles_snan = needles_f32.copy()
    needles_snan[-1] = snan_bits
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np.searchsorted(edges, needles_snan)
        assert caught


def test_concurrent_python_threads_and_fork_safety() -> None:
    """Multiple Python threads calling hooked kernels concurrently and `os.fork()` stay safe."""
    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=4)
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, 2048)
    expected_tanh = np.tanh(x)
    expected_sort = np.argsort(x, kind="stable")
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(10):
                _assert_bits_equal(np.tanh(x), expected_tanh)
                _assert_bits_equal(np.argsort(x, kind="stable"), expected_sort)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors

    if not hasattr(os, "fork"):
        return
    pid = os.fork()
    if pid == 0:
        try:
            _assert_bits_equal(np.tanh(x), expected_tanh)
            _assert_bits_equal(np.argsort(x, kind="stable"), expected_sort)
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_api_env_vars_report_and_cli(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """`install(threads=...)`, `HOTKERNELS_THREADS`, BLAS caps, `report()`, and `--threads` CLI work."""
    hotkernels.install(threads=3)
    assert hotkernels.get_threads() == 3
    rep = hotkernels.report()
    assert rep.threads == 3
    assert "3 threads" in str(rep)
    # Changing only threads keeps counters intact.
    before_calls = sum(k.calls for k in hotkernels.report().kernels)
    np.argmax(np.arange(100, dtype=np.float64))
    hotkernels.install(threads=2)
    assert hotkernels.get_threads() == 2
    assert sum(k.calls for k in hotkernels.report().kernels) > before_calls
    hotkernels.uninstall()
    assert hotkernels.get_threads() == 1

    # Default report header is unchanged at threads=1.
    hotkernels.install(threads=1)
    assert "threads" not in str(hotkernels.report()).splitlines()[0]
    hotkernels.uninstall()

    monkeypatch.setenv("HOTKERNELS_THREADS", "3")
    hotkernels.install()
    assert hotkernels.get_threads() == 3
    hotkernels.uninstall()

    monkeypatch.setenv("HOTKERNELS_THREADS", "auto")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    hotkernels.install()
    assert hotkernels.get_threads() == 2
    hotkernels.uninstall()

    with pytest.raises(ValueError):
        hotkernels.install(threads=-1)
    with pytest.raises(ValueError):
        hotkernels.install(threads=True)  # type: ignore[arg-type]

    # CLI `--threads` option.
    script = tmp_path / "check_threads.py"
    script.write_text("import hotkernels\nassert hotkernels.get_threads() == 2\n")
    proc = subprocess.run(
        [sys.executable, "-m", "hotkernels", "--threads", "2", "--inexact", str(script)],
        capture_output=True, text=True, check=True,
    )
    help_proc = subprocess.run(
        [sys.executable, "-m", "hotkernels", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--threads N" in help_proc.stdout or "--threads N" in help_proc.stderr
    del proc
