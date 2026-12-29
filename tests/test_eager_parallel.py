"""Tests for opt-in multi-core execution of compute-bound eager hotkernels calls.

Exercises the shared `hotkernels._pool` worker pool, the parallelized eager
families (inexact math ufuncs, 2D bottleneck and axis reductions, parallel radix
`argsort`/`sort`/`lexsort`/`unique`, batched FFT, `searchsorted`/`digitize`,
`interp`, and the PCG64 draws of `Generator.random` and `Generator.uniform`),
hardware FP exception flag OR-reduction, rollback parity,
coexistence with `hotkernels.fuse`, Python thread concurrency, `os.fork()`
safety, public APIs, `HOTKERNELS_THREADS`, BLAS/OpenMP caps, and the CLI.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import _binding, _fused, _pool

# Low threshold so modest deterministic test arrays always split across workers.
TEST_THRESHOLD = 128
# Thread counts verified across correctness tests.
THREAD_COUNTS = (1, 2, 4)
# PCG64 words from which `rng.random` and `rng.uniform` are cut over threads
# (HK_PAR_MIN_RANDOM in binding.h): one per float64, one per two float32.
RANDOM_PAR_MIN_WORDS = 262_144
# Element counts of draws under TEST_THRESHOLD and just above it, with blocks of
# every small length and a last block that is cut short.
RANDOM_SIZES = (*range(126, 134), *range(255, 264), 511, 1023, 1024, 4099, 33_333)
# The half word a Generator that starts with one has in its cache.
CACHED_UINTEGER = 0xDEADBEEF
# Real-threshold sizes for 1-D reductions / stable sorts (HK_PAR_MIN_* = 262,144)
# and math ufuncs (HK_PAR_MIN_MATH_* = 16,384 / 32,768).
REAL_REDUCE_SORT_SIZE = 300_000
REAL_MATH_SIZE = 100_000
# Virtual memory and stack limits (KB) that make pthread_create fail on Linux
# while leaving enough space for the test arrays (issue #682).
LINUX_STACK_LIMIT_KB = 1_000_000
LINUX_VMEM_LIMIT_KB = 2_000_000
# Script run under Linux process/memory limits to verify pthread_create failure handling.
OS_LIMIT_SCRIPT = f"""
import numpy as np, hotkernels
from hotkernels import _pool

rng = np.random.default_rng(0)
n = {REAL_REDUCE_SORT_SIZE}
x64 = rng.random(n)
x32 = x64.astype(np.float32)
keys_i64 = rng.integers(-10**9, 10**9, size=n, dtype=np.int64)
sec_f64 = rng.random(n)

want_64 = (np.std(x64), np.var(x64), np.mean(x64), np.sum(x64))
want_32 = (np.std(x32), np.var(x32), np.mean(x32), np.sum(x32))
want_argsort = np.argsort(x64, kind="stable")
want_sort = np.sort(x64, kind="stable")
want_lex = np.lexsort((sec_f64, keys_i64))

hotkernels.install(threads=4)
for got, want in zip((np.std(x64), np.var(x64), np.mean(x64), np.sum(x64)), want_64):
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes(), (got, want)
for got, want in zip((np.std(x32), np.var(x32), np.mean(x32), np.sum(x32)), want_32):
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes(), (got, want)
assert np.argsort(x64, kind="stable").tobytes() == want_argsort.tobytes()
assert np.sort(x64, kind="stable").tobytes() == want_sort.tobytes()
assert np.lexsort((sec_f64, keys_i64)).tobytes() == want_lex.tobytes()
assert _pool.worker_count() < 3, f"expected fewer than 3 workers, got {{_pool.worker_count()}}"
"""
# Script run in a fresh process to verify sub-interpreters do not crash parallel hooks (issue #682).
SUBINTERP_SCRIPT = f"""
import sys
import numpy as np
import hotkernels
from hotkernels import _binding

rng = np.random.default_rng(42)
n_math = {REAL_MATH_SIZE}
n_sort = {REAL_REDUCE_SORT_SIZE}
x64 = np.linspace(0.01, 2.0, n_math)
y64 = np.linspace(0.5, 3.0, n_math)
x32 = x64.astype(np.float32)
y32 = y64.astype(np.float32)
s64 = rng.standard_normal(n_sort)
k_i64 = rng.integers(-10**9, 10**9, size=n_sort, dtype=np.int64)
edges = np.sort(rng.standard_normal(256))
needles = rng.standard_normal(n_math)
xp = np.linspace(-5.0, 5.0, 256)
fp = np.sin(xp)
xq = rng.uniform(-6.0, 6.0, n_math)
fft_in = rng.standard_normal((16, 128)) + 1j * rng.standard_normal((16, 128))

# Baseline with inexact=True, threads=1 before any sub-interpreter exists.
hotkernels.install(inexact=True, threads=1)
ref_exp = np.exp(x64)
ref_pow_s = np.power(x64, 2.3)
ref_pow_i = np.power(x64, 3)
ref_pow_a = np.power(x64, y64)
ref_cos = np.cos(x64)
ref_atan2 = np.arctan2(x64, y64)
ref_exp32 = np.exp(x32)
ref_atan2_32 = np.arctan2(x32, y32)
ref_as = np.argsort(s64, kind="stable")
ref_s = np.sort(s64, kind="stable")
ref_lex = np.lexsort((s64, k_i64))
ref_uniq = np.unique(k_i64, return_index=True, return_inverse=True, return_counts=True)
ref_red = (np.std(s64), np.var(s64), np.mean(s64), np.sum(s64))
ref_fft = np.fft.fft(fft_in, axis=-1)
ref_ss = np.searchsorted(edges, needles)
ref_interp = np.interp(xq, xp, fp)

def check_all() -> None:
    assert np.exp(x64).tobytes() == ref_exp.tobytes()
    assert np.power(x64, 2.3).tobytes() == ref_pow_s.tobytes()
    assert np.power(x64, 3).tobytes() == ref_pow_i.tobytes()
    assert np.power(x64, y64).tobytes() == ref_pow_a.tobytes()
    assert np.cos(x64).tobytes() == ref_cos.tobytes()
    assert np.arctan2(x64, y64).tobytes() == ref_atan2.tobytes()
    assert np.exp(x32).tobytes() == ref_exp32.tobytes()
    assert np.arctan2(x32, y32).tobytes() == ref_atan2_32.tobytes()
    assert np.argsort(s64, kind="stable").tobytes() == ref_as.tobytes()
    assert np.sort(s64, kind="stable").tobytes() == ref_s.tobytes()
    assert np.lexsort((s64, k_i64)).tobytes() == ref_lex.tobytes()
    got_uniq = np.unique(k_i64, return_index=True, return_inverse=True, return_counts=True)
    for g, r in zip(got_uniq, ref_uniq):
        assert g.tobytes() == r.tobytes()
    for g, r in zip((np.std(s64), np.var(s64), np.mean(s64), np.sum(s64)), ref_red):
        assert np.asarray(g).tobytes() == np.asarray(r).tobytes()
    assert np.fft.fft(fft_in, axis=-1).tobytes() == ref_fft.tobytes()
    assert np.searchsorted(edges, needles).tobytes() == ref_ss.tobytes()
    assert np.interp(xq, xp, fp).tobytes() == ref_interp.tobytes()

hotkernels.install(inexact=True, threads=4)

if sys.version_info >= (3, 14):
    from concurrent.futures import InterpreterPoolExecutor
    with InterpreterPoolExecutor(2) as ex:
        assert sum(ex.map(int, ["1", "2", "3"])) == 6
    check_all()
else:
    try:
        import _interpreters as interps
    except ImportError:
        import _xxsubinterpreters as interps
    interp_id = interps.create()
    try:
        # Exercise while a sub-interpreter is open.
        check_all()
    finally:
        interps.destroy(interp_id)
    # Exercise after the sub-interpreter has been closed.
    check_all()

# Also exercise the GIL-held branch after a sub-interpreter has existed.
_binding.set_parallel_threshold({TEST_THRESHOLD})
assert np.exp(x64[:512]).tobytes() == ref_exp[:512].tobytes()
check_all()
"""


def _assert_bits_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays or scalars match in shape, dtype, and raw byte pattern."""
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    assert a.tobytes() == e.tobytes()


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Restore clean hotkernels, threshold, worker limit, and fusion state around each test."""
    hotkernels.uninstall()
    hotkernels.fuse.disable()
    _binding.set_parallel_threshold(0)
    _pool.set_worker_limit(-1)
    yield
    _pool.set_worker_limit(-1)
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


# A draw of `n` elements from a Generator.
Draw = Callable[[np.random.Generator, int], np.ndarray]


def _out_draw(dtype: type, order: str) -> Draw:
    """Return a draw of `random` into a matrix of the caller's.

    Args:
        dtype: `np.float64` or `np.float32`.
        order: "C" or "F", the order of the matrix. It has three columns.
    """
    return lambda rng, n: rng.random(dtype=dtype, out=np.zeros((n // 3, 3), dtype=dtype, order=order))


# The draws that are cut over threads, by name. The bounds of `uniform` make its
# affine step round.
RANDOM_DRAWS: dict[str, Draw] = {
    "random_f64": lambda rng, n: rng.random(n),
    "random_f32": lambda rng, n: rng.random(n, dtype=np.float32),
    "uniform": lambda rng, n: rng.uniform(-2.718281828459045, 3.141592653589793, n),
    "random_f64_out_c": _out_draw(np.float64, "C"),
    "random_f64_out_f": _out_draw(np.float64, "F"),
    "random_f32_out_c": _out_draw(np.float32, "C"),
    "random_f32_out_f": _out_draw(np.float32, "F"),
}


def _generator(seed: int, cached: bool) -> np.random.Generator:
    """Return a Generator on PCG64.

    Args:
        seed: Seed passed to `np.random.default_rng`.
        cached: Whether it starts with half a word cached.
    """
    rng = np.random.default_rng(seed)
    if cached:
        rng.bit_generator.state = {**rng.bit_generator.state, "has_uint32": 1, "uinteger": CACHED_UINTEGER}
    return rng


def _chain(draw: Draw, sizes: tuple[int, ...], cached: bool) -> list[tuple[np.ndarray, dict]]:
    """Draw every size in turn from one Generator.

    Args:
        draw: The draw.
        sizes: Element counts.
        cached: Whether the Generator starts with half a word cached.

    Returns:
        Each result, with the `bit_generator.state` it left.
    """
    rng = _generator(644, cached)
    return [(draw(rng, n), rng.bit_generator.state) for n in sizes]


def _assert_chains_equal(actual: list[tuple[np.ndarray, dict]], expected: list[tuple[np.ndarray, dict]]) -> None:
    """Assert that two results of `_chain` have the same bits, layouts and states."""
    assert len(actual) == len(expected)
    for (got, got_state), (ref, ref_state) in zip(actual, expected):
        _assert_bits_equal(got, ref)
        assert got.strides == ref.strides
        assert got_state == ref_state


@pytest.mark.parametrize("cached", (False, True))
@pytest.mark.parametrize("name", RANDOM_DRAWS)
def test_random_draws_do_not_depend_on_threads(name: str, cached: bool) -> None:
    """PCG64 draws match NumPy's bits and post-call state at every thread count, chained."""
    draw = RANDOM_DRAWS[name]
    expected = _chain(draw, RANDOM_SIZES, cached)
    _binding.set_parallel_threshold(TEST_THRESHOLD)
    for threads in (1, 2, 3, 4, 8):
        hotkernels.install(threads=threads)
        _assert_chains_equal(_chain(draw, RANDOM_SIZES, cached), expected)


@pytest.mark.parametrize("name", RANDOM_DRAWS)
def test_random_draws_at_the_real_threshold(name: str) -> None:
    """PCG64 draws around and far above the size where threads start match NumPy, state included."""
    per_word = 2 if "f32" in name else 1
    sizes = tuple(per_word * words + odd for words in (RANDOM_PAR_MIN_WORDS - 1, RANDOM_PAR_MIN_WORDS, 3_000_001)
                  for odd in range(per_word + 1))
    expected = _chain(RANDOM_DRAWS[name], sizes, cached=False)
    for threads in (2, 4):
        hotkernels.install(threads=threads)
        _assert_chains_equal(_chain(RANDOM_DRAWS[name], sizes, cached=False), expected)


# Prints the pool's worker count after draws just below and at the threshold, then
# after a Ziggurat draw and at one thread, in a process whose pool nothing used.
WORKERS_SCRIPT = f"""
import numpy as np, hotkernels
from hotkernels import _pool
rng = np.random.default_rng(1)
n = {RANDOM_PAR_MIN_WORDS}
hotkernels.install(threads=1)
rng.random(4 * n)
hotkernels.set_threads(4)
rng.standard_normal(2 * n), rng.integers(0, 10, 2 * n), rng.standard_exponential(2 * n)
rng.random(n - 1), rng.uniform(size=n - 1), rng.random(2 * n - 1, dtype=np.float32)
print(_pool.worker_count())
DRAW
print(_pool.worker_count())
"""


@pytest.mark.parametrize("draw", ("rng.random(n)", "rng.uniform(size=n)", "rng.random(2 * n + 1, dtype=np.float32)"))
def test_random_draws_use_the_pool_from_the_threshold(draw: str) -> None:
    """The pool's workers start for a draw of RANDOM_PAR_MIN_WORDS words, and for nothing below or beside it.

    The float32 draw before it leaves half a word cached, which gives the first
    of its elements.

    Args:
        draw: The statement that must start them.
    """
    result = subprocess.run([sys.executable, "-c", WORKERS_SCRIPT.replace("DRAW", draw)],
                            capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["0", "3"]


def test_python_threads_draw_while_the_pool_is_on() -> None:
    """Python threads that share a Generator each get one unbroken piece of its stream; others get their own stream."""
    draws, workers, n = 12, 6, 5001
    whole = np.random.default_rng(7)
    pieces = {whole.random(n).tobytes() for _ in range(draws * workers)}
    end_state = whole.bit_generator.state
    own_expected = [_chain(RANDOM_DRAWS["random_f32"], (n,) * draws, cached) for cached in (False, True)]
    x = np.linspace(-1.0, 1.0, 4096)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=4)
    tanh = np.tanh(x)
    shared = np.random.default_rng(7)

    def worker(index: int) -> list[bytes]:
        """Draw from the shared Generator and from one of its own, with other calls on the pool between."""
        got = []
        own = _generator(644, bool(index % 2))
        for step in range(draws):
            got.append(shared.random(n).tobytes())
            mine = own.random(n, dtype=np.float32)
            expected, state = own_expected[index % 2][step]
            _assert_bits_equal(mine, expected)
            assert own.bit_generator.state == state
            _assert_bits_equal(np.tanh(x), tanh)
        return got

    with ThreadPoolExecutor(workers) as executor:
        got = [piece for part in executor.map(worker, range(workers)) for piece in part]
    assert len(pieces) == len(got) and set(got) == pieces
    assert shared.bit_generator.state == end_state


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
            _assert_bits_equal(np.random.default_rng(5).uniform(-1.0, 1.0, 2048), x)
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


@pytest.mark.parametrize("worker_limit", (0, 1, 2))
@pytest.mark.parametrize("threads", (4, 8))
def test_worker_pool_fewer_threads_than_requested(worker_limit: int, threads: int) -> None:
    """Every parallel family stays bit-exact when fewer worker threads start than requested."""
    rng = np.random.default_rng(123 + worker_limit * 10 + threads)
    n_real = REAL_REDUCE_SORT_SIZE
    x64_real = rng.standard_normal(n_real)
    x32_real = x64_real.astype(np.float32)
    sort_arrays = [
        x64_real,
        rng.integers(-10**9, 10**9, size=n_real, dtype=np.int64),
        rng.integers(0, 2**63 - 1, size=n_real, dtype=np.uint64),
        x32_real,
        rng.integers(-100_000, 100_000, size=n_real, dtype=np.int32),
        rng.integers(0, 1_000_000, size=n_real, dtype=np.uint32),
        np.full(n_real, 7, dtype=np.int64),
    ]
    x64_nan = x64_real.copy()
    x64_nan[17] = -0.0
    x64_nan[100_000] = 0.0
    x64_nan[200_000] = np.nan
    x64_nan[250_000] = -np.nan
    x64_nan[500] = x64_nan[150_000]
    sort_arrays.append(x64_nan)
    key_a = rng.integers(0, 100, size=n_real, dtype=np.int64)
    key_b = rng.standard_normal(n_real)
    uniq_i64 = rng.integers(0, 500, size=n_real, dtype=np.int64)

    # NumPy baselines for 1-D reductions and stable sorts.
    ref_red64 = (np.std(x64_real), np.var(x64_real), np.mean(x64_real), np.sum(x64_real))
    ref_red32 = (np.std(x32_real), np.var(x32_real), np.mean(x32_real), np.sum(x32_real))
    ref_as = [np.argsort(a, kind="stable") for a in sort_arrays]
    ref_s = [np.sort(a, kind="stable") for a in sort_arrays]
    ref_lex = np.lexsort((key_b, key_a))
    ref_uniq = np.unique(uniq_i64, return_index=True, return_inverse=True, return_counts=True)

    # Single-threaded hotkernels baselines for the remaining parallel families.
    x_math = rng.uniform(0.1, 2.5, 4096)
    m2d = rng.standard_normal((128, 64))
    fft_in = rng.standard_normal((16, 128)) + 1j * rng.standard_normal((16, 128))
    edges = np.sort(rng.standard_normal(256))
    needles = rng.standard_normal(2049)
    xp = np.linspace(-5.0, 5.0, 256)
    fp = np.sin(xp)
    xq = rng.uniform(-6.0, 6.0, 2049)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    hotkernels.install(inexact=True, threads=1)
    ref_exp = np.exp(x_math)
    ref_pow = np.power(x_math, 2.3)
    ref_std2d = np.std(m2d, axis=0)
    ref_fft = np.fft.fft(fft_in, axis=-1)
    ref_ss = np.searchsorted(edges, needles)
    ref_interp = np.interp(xq, xp, fp)
    ref_rng = np.random.default_rng(77).random(4096)
    ref_red_small = (np.std(x64_real[:4096]), np.var(x64_real[:4096]), np.mean(x32_real[:4096]))

    # Cap pool workers and run at real thresholds first, then at TEST_THRESHOLD.
    _pool.set_worker_limit(worker_limit)
    _binding.set_parallel_threshold(0)
    hotkernels.install(inexact=True, threads=threads)

    for got, ref in zip((np.std(x64_real), np.var(x64_real), np.mean(x64_real), np.sum(x64_real)), ref_red64):
        _assert_bits_equal(got, ref)
    for got, ref in zip((np.std(x32_real), np.var(x32_real), np.mean(x32_real), np.sum(x32_real)), ref_red32):
        _assert_bits_equal(got, ref)
    for a, r_as, r_s in zip(sort_arrays, ref_as, ref_s):
        _assert_bits_equal(np.argsort(a, kind="stable"), r_as)
        _assert_bits_equal(np.sort(a, kind="stable"), r_s)
        copy = a.copy()
        copy.sort(kind="stable")
        _assert_bits_equal(copy, r_s)
    _assert_bits_equal(np.lexsort((key_b, key_a)), ref_lex)
    got_uniq = np.unique(uniq_i64, return_index=True, return_inverse=True, return_counts=True)
    for g, r in zip(got_uniq, ref_uniq):
        _assert_bits_equal(g, r)

    _binding.set_parallel_threshold(TEST_THRESHOLD)
    _assert_bits_equal(np.exp(x_math), ref_exp)
    _assert_bits_equal(np.power(x_math, 2.3), ref_pow)
    _assert_bits_equal(np.std(m2d, axis=0), ref_std2d)
    _assert_bits_equal(np.fft.fft(fft_in, axis=-1), ref_fft)
    _assert_bits_equal(np.searchsorted(edges, needles), ref_ss)
    _assert_bits_equal(np.interp(xq, xp, fp), ref_interp)
    _assert_bits_equal(np.random.default_rng(77).random(4096), ref_rng)
    for got, ref in zip((np.std(x64_real[:4096]), np.var(x64_real[:4096]), np.mean(x32_real[:4096])),
                        ref_red_small):
        _assert_bits_equal(got, ref)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ulimit -s / -v pthread_create failure repro")
def test_worker_pool_os_thread_limit_linux() -> None:
    """1-D reductions and stable sorts stay exact when OS limits prevent starting workers."""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = [
        "bash",
        "-c",
        f"ulimit -s {LINUX_STACK_LIMIT_KB}; ulimit -v {LINUX_VMEM_LIMIT_KB}; "
        f'exec "$1" -c "$2"',
        "bash",
        sys.executable,
        OS_LIMIT_SCRIPT,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_subinterpreter_does_not_crash_parallel_hooks() -> None:
    """Parallel ufuncs and sorts stay safe after a sub-interpreter has been created."""
    proc = subprocess.run([sys.executable, "-c", SUBINTERP_SCRIPT], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
