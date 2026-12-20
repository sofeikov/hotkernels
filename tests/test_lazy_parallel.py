"""Tests for multi-core data-parallel execution of fused groups at gather time.

Exercises every parallel code path in `prototypes/lazy/_fused.c` with a low
parallel threshold (`set_parallel_threshold(64)`) so small deterministic arrays
split across multiple workers, verifying bit-exactness against eager NumPy and
`threads=1`, floating-point flag OR-reduction, `np.errstate` rollback, Python
thread concurrency, `os.fork()` safety, opt-in configuration APIs, and corpus
workloads.
"""
from __future__ import annotations

import os
import threading
import warnings
from typing import Iterator

import numpy as np
import pytest

from prototypes.lazy import _fused, fuse, get_lazy
from prototypes.lazy.programs import corpus

# Threshold used inside unit tests so modest array shapes exercise multi-threaded splits.
TEST_THRESHOLD = 64
# Default block size used by `fuse.py` for `_fused.program` and `_fused.run_compiled`.
BLOCK = 4096
# Thread counts exercised across parameterized correctness tests.
THREAD_COUNTS = (1, 2, 4)
# Edge element counts spanning tails, block boundaries, and odd lengths.
EDGE_SIZES = (1, 7, 8, 9, 15, 63, 64, 65, 4095, 4096, 4097, 10_000)
# Representative corpus workloads verified end-to-end at small size with `threads=4`.
CORPUS_WORKLOADS = (
    "veros_eos",
    "hdiff",
    "black_scholes",
    "cavity_flow",
    "veros_isoneutral",
    "perlin_noise",
    "wave",
    "gray_scott",
)


def _kernel_index(name: str) -> int:
    """Look up a fused kernel's index by name.

    Args:
        name: Kernel symbol name as registered in `_fused.kernels()`.

    Returns:
        Integer table index for the kernel.
    """
    for idx, row in enumerate(_fused.kernels()):
        if row[0] == name:
            return idx
    raise KeyError(f"fused kernel not found: {name}")


def _assert_bit_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two float64 arrays have identical dtype, shape, and raw bits.

    Args:
        actual: Output array from parallel execution.
        expected: Reference output array from NumPy or single-threaded execution.
    """
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _same_values(first: list, second: list) -> bool:
    """Compare two lists of result arrays or scalars bit for bit.

    Args:
        first: First result sequence.
        second: Second result sequence.

    Returns:
        True when every item matches in dtype, shape, and raw bytes.
    """
    if len(first) != len(second):
        return False
    for left, right in zip(first, second):
        a, b = np.asarray(left), np.asarray(right)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return False
    return True


def _gather_all(result: object) -> list:
    """Materialize every lazy array nested in tuples or lists.

    Args:
        result: Return value of a corpus program run.

    Returns:
        Flat list of concrete arrays and scalars.
    """
    from prototypes.lazy import array

    items: list = []

    def collect(value: object) -> None:
        """Append leaf values recursively."""
        if isinstance(value, (tuple, list)):
            for part in value:
                collect(part)
        else:
            items.append(value)

    collect(result)
    return list(array.gather(*items))


@pytest.fixture
def low_threshold() -> Iterator[None]:
    """Temporarily lower `_fused`'s parallel threshold and restore thread settings."""
    prev_threads = _fused.get_threads()
    prev_threshold = _fused.get_parallel_threshold()
    _fused.set_parallel_threshold(TEST_THRESHOLD)
    try:
        yield
    finally:
        _fused.set_threads(prev_threads)
        _fused.set_parallel_threshold(prev_threshold)


@pytest.mark.parametrize("n", EDGE_SIZES)
@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_contiguous_single_and_multi_step_bit_exact(low_threshold: None, n: int, threads: int) -> None:
    """Contiguous `outer == 0` 1-step and multi-step programs match NumPy bit-for-bit."""
    rng = np.random.default_rng(100 + n)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    if n >= 8:
        a[0] = -0.0
        b[n // 2] = -0.0
        c[-1] = np.nan

    k_mul = _kernel_index("fuse_mul_v_v_f64")
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    k_mul_diff = _kernel_index("fuse_mul_difference_f64")

    # 1-step path (`split_by_block = 0`).
    out1 = np.empty(n)
    exp1 = a * b
    _fused.set_threads(threads)
    flags1 = _fused.program(((k_mul, -1, 0, 1),), 2, (a, b), out1, BLOCK, 0)
    assert flags1 != _fused.DECLINED
    _assert_bit_equal(out1, exp1)

    # Multi-step path (`split_by_block = 1`).
    steps = ((k_mul_diff, 3, 0, 1, 2), (k_add_scaled, -1, 0, 3, 0))
    cp = _fused.compile_program(steps, 3, 1)
    out2 = np.empty(n)
    exp2 = a + 0.75 * (a * (b - c))
    flags2 = _fused.run_compiled(cp, (a, b, c, 0.75), out2, BLOCK, 0)
    if n < 16:
        assert flags2 == _fused.DECLINED
    else:
        assert flags2 != _fused.DECLINED
        _assert_bit_equal(out2, exp2)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_contiguous_periodic_broadcast_and_in_place(low_threshold: None, threads: int) -> None:
    """Periodic broadcast (`period > 0`) and unguarded `in_place=1` match NumPy bit-for-bit."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((128, 32))
    b = rng.standard_normal((128, 32))
    row = rng.standard_normal((1, 32))

    k_add = _kernel_index("fuse_add_v_v_f64")
    k_mul_s = _kernel_index("fuse_mul_s_v_f64")
    steps = ((k_add, 3, 0, 2), (k_mul_s, -1, 3, 0))
    cp = _fused.compile_program(steps, 3, 1)

    expected = 1.5 * (a + row)
    out = np.empty_like(a)
    _fused.set_threads(threads)
    flags = _fused.run_compiled(cp, (a, b, row, 1.5), out, BLOCK, 0)
    assert flags != _fused.DECLINED
    _assert_bit_equal(out, expected)

    # In-place with watched=0 on a non-block-multiple size.
    n = 4101
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    exp_ip = x + 0.25 * y
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    cp_ip = _fused.compile_program(((k_add_scaled, -1, 0, 1, 0),), 2, 1)
    flags_ip = _fused.run_compiled(cp_ip, (x, y, 0.25), x, BLOCK, 0)
    assert flags_ip != _fused.DECLINED
    _assert_bit_equal(x, exp_ip)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_multi_run_and_program_runs_paths(low_threshold: None, threads: int) -> None:
    """Multi-run (`outer > 0`) and `program_runs` (short runs, `block >= run`) match NumPy."""
    rng = np.random.default_rng(19)
    full_a = rng.standard_normal((64, 48))
    full_b = rng.standard_normal((64, 48))
    full_c = rng.standard_normal((64, 48))

    # `run = 40` < BLOCK hits `program_runs` with `outer = 1`, `outer_count = 64`.
    a = full_a[:, :40]
    b = full_b[:, :40]
    c = full_c[:, :40]
    out_buf = np.empty((64, 48))
    out = out_buf[:, :40]
    k_mul_diff = _kernel_index("fuse_mul_difference_f64")
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    steps = ((k_mul_diff, 3, 0, 1, 2), (k_add_scaled, -1, 0, 3, 0))
    cp = _fused.compile_program(steps, 3, 1)
    expected = a + 2.0 * (a * (b - c))

    _fused.set_threads(threads)
    flags = _fused.run_compiled(cp, (a, b, c, 2.0), out, BLOCK, 0)
    assert flags != _fused.DECLINED
    _assert_bit_equal(out, expected)

    # Longer inner run (`run = 5000 > block`) with `outer > 0` hits general `outer_count >= 2` path.
    big_a = rng.standard_normal((8, 5020))[:, :5000]
    big_b = rng.standard_normal((8, 5020))[:, :5000]
    big_c = rng.standard_normal((8, 5020))[:, :5000]
    big_out = np.empty((8, 5020))[:, :5000]
    exp_big = big_a + 0.5 * (big_a * (big_b - big_c))
    flags_big = _fused.run_compiled(cp, (big_a, big_b, big_c, 0.5), big_out, BLOCK, 0)
    assert flags_big != _fused.DECLINED
    _assert_bit_equal(big_out, exp_big)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_program_spanned_split_first_and_outer(low_threshold: None, threads: int) -> None:
    """`program_spanned` matches NumPy for both `split_first=1` and `outer_count >= T`."""
    rng = np.random.default_rng(23)
    k_mul_diff = _kernel_index("fuse_mul_difference_f64")
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    steps = ((k_mul_diff, 3, 0, 1, 2), (k_add_scaled, -1, 0, 3, 0))
    cp = _fused.compile_program(steps, 3, 1)

    # `first == 0` -> `split_first = 1`, rows of length 25 with pitch 26.
    base_a = rng.standard_normal((64, 26))
    base_b = rng.standard_normal((64, 26))
    base_c = rng.standard_normal((64, 26))
    a, b, c = base_a[:, :25], base_b[:, :25], base_c[:, :25]
    out = np.empty((64, 25))
    expected = a + 1.25 * (a * (b - c))

    _fused.set_threads(threads)
    flags = _fused.run_compiled(cp, (a, b, c, 1.25), out, BLOCK, 0)
    assert flags != _fused.DECLINED
    _assert_bit_equal(out, expected)

    # Periodic broadcast inside `program_spanned` (`split_first = 1`).
    row = rng.standard_normal((1, 25))
    out_p = np.empty((64, 25))
    exp_p = a + 1.25 * (a * (b - row))
    flags_p = _fused.run_compiled(cp, (a, b, row, 1.25), out_p, BLOCK, 0)
    assert flags_p != _fused.DECLINED
    _assert_bit_equal(out_p, exp_p)

    # `first > 0` with `outer_count >= 4` (shape `(8, 16, 25)` sliced from `(8, 16, 26)`).
    arr3_a = rng.standard_normal((8, 16, 26))
    arr3_b = rng.standard_normal((8, 16, 26))
    arr3_c = rng.standard_normal((8, 16, 26))
    s_a, s_b, s_c = arr3_a[:, :, :25], arr3_b[:, :, :25], arr3_c[:, :, :25]
    s_out = np.empty((8, 16, 25))
    exp_s = s_a + 0.5 * (s_a * (s_b - s_c))
    flags_s = _fused.run_compiled(cp, (s_a, s_b, s_c, 0.5), s_out, BLOCK, 0)
    assert flags_s != _fused.DECLINED
    _assert_bit_equal(s_out, exp_s)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_program_flat_and_program_stored(low_threshold: None, threads: int) -> None:
    """`program_flat` (stepped inputs/outputs) and `program_stored` match NumPy bit-for-bit."""
    rng = np.random.default_rng(31)
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    k_mul_diff = _kernel_index("fuse_mul_difference_f64")
    k_prod3 = _kernel_index("fuse_product3_f64")

    # Stepped input (`::2` along inner axis) triggers `program_flat`.
    raw_a = rng.standard_normal((40, 80))
    raw_b = rng.standard_normal((40, 80))
    raw_c = rng.standard_normal((40, 80))
    a, b, c = raw_a[:, ::2], raw_b[:, ::2], raw_c[:, ::2]
    out_raw = np.empty((40, 80))
    out = out_raw[:, ::2]
    steps_flat = ((k_mul_diff, 3, 0, 1, 2), (k_add_scaled, -1, 0, 3, 0))
    cp_flat = _fused.compile_program(steps_flat, 3, 1)
    expected_flat = a + 0.3 * (a * (b - c))

    _fused.set_threads(threads)
    flags_flat = _fused.run_compiled(cp_flat, (a, b, c, 0.3), out, BLOCK, 0)
    assert flags_flat != _fused.DECLINED
    _assert_bit_equal(out, expected_flat)

    # `program_stored`: `fuse_product3_f64` into stepped output with short contiguous input rows (`width = 25`).
    pa = rng.standard_normal((16, 16, 25))
    pb = rng.standard_normal((16, 16, 25))
    pc = rng.standard_normal((16, 16, 25))
    target_buf = np.empty((16, 16, 25, 4))
    target = target_buf[:, :, :, 1]
    cp_stored = _fused.compile_program(((k_prod3, -1, 0, 1, 2),), 3, 0)
    expected_stored = pa * (pb * pc)
    flags_stored = _fused.run_compiled(cp_stored, (pa, pb, pc), target, BLOCK, 0)
    assert flags_stored != _fused.DECLINED
    _assert_bit_equal(target, expected_stored)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_elementwise_row_sums_and_stacked_row_sums(low_threshold: None, threads: int) -> None:
    """`elementwise`, `row_sums`, and `stacked_row_sums` match NumPy bit-for-bit."""
    rng = np.random.default_rng(42)
    _fused.set_threads(threads)

    # `fused_elementwise`: contiguous (`outer == 0`) and strided (`outer > 0`).
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    x = rng.standard_normal(5000)
    y = rng.standard_normal(5000)
    out = np.empty_like(x)
    flags = _fused.elementwise(k_add_scaled, (x, y, 1.75), out)
    assert flags != _fused.DECLINED
    _assert_bit_equal(out, x + 1.75 * y)

    x2 = rng.standard_normal((32, 64))[:, :60]
    y2 = rng.standard_normal((32, 64))[:, :60]
    out2 = np.empty((32, 60))
    flags2 = _fused.elementwise(k_add_scaled, (x2, y2, -0.5), out2)
    assert flags2 != _fused.DECLINED
    _assert_bit_equal(out2, x2 + (-0.5) * y2)

    # `fused_row_sums`: 2D and 3D, plain and product, sum and mean.
    a2 = rng.standard_normal((200, 3))
    b2 = rng.standard_normal((200, 3))
    rs2 = np.empty(200)
    assert _fused.row_sums(rs2, a2, b2, 0) != _fused.DECLINED
    _assert_bit_equal(rs2, np.sum(a2 * b2, axis=-1))

    a3 = rng.standard_normal((8, 60, 4))
    rs3 = np.empty((8, 60))
    assert _fused.row_sums(rs3, a3, None, 4) != _fused.DECLINED
    _assert_bit_equal(rs3, np.mean(a3, axis=-1))

    # `fused_stacked_row_sums`: with and without addends, and with NaN rows.
    c0 = rng.standard_normal((64, 32))
    c1 = rng.standard_normal((64, 32))
    c0[5, 3] = np.nan
    c1[40, 10] = -0.0
    other = rng.standard_normal((64, 32, 2))
    st_out = np.empty((64, 32))
    assert _fused.stacked_row_sums(st_out, (c0, c1), other, 1, 0, None) != _fused.DECLINED
    _assert_bit_equal(st_out, np.sum(np.dstack((c0, c1)) * other, axis=2))

    st_add = np.empty((64, 32))
    assert _fused.stacked_row_sums(st_add, (c0, c1), other, 1, 2, (-1.0, None)) != _fused.DECLINED
    _assert_bit_equal(st_add, np.sum(np.dstack((c0 - 1.0, c1)) * other, axis=2) / 2.0)


@pytest.mark.parametrize("fault_pos", ("first", "middle", "last"))
def test_fp_flags_or_reduced_across_workers(low_threshold: None, fault_pos: str) -> None:
    """Hardware FP flags raised by any worker are OR-reduced and returned."""
    n = 4096 * 4
    a = np.ones(n)
    b = np.full(n, 2.0)
    idx = {"first": 5, "middle": n // 2 + 3, "last": n - 5}[fault_pos]
    b[idx] = 0.0

    k_div = _kernel_index("fuse_div_v_v_f64")
    cp = _fused.compile_program(((k_div, -1, 0, 1),), 2, 0)
    out = np.empty(n)
    _fused.set_threads(4)
    flags = _fused.run_compiled(cp, (a, b), out, BLOCK, 0)
    assert flags != _fused.DECLINED
    assert (flags & _fused.DIVIDE) != 0

    # `invalid` flag via 0/0.
    a[idx] = 0.0
    flags_inv = _fused.run_compiled(cp, (a, b), out, BLOCK, 0)
    assert (flags_inv & _fused.INVALID) != 0

    # `overflow` flag via huge multiplication.
    k_mul = _kernel_index("fuse_mul_v_v_f64")
    cp_mul = _fused.compile_program(((k_mul, -1, 0, 1),), 2, 0)
    x = np.ones(n)
    y = np.ones(n)
    x[idx] = 1e200
    y[idx] = 1e200
    flags_ov = _fused.run_compiled(cp_mul, (x, y), out, BLOCK, 0)
    assert (flags_ov & _fused.OVER) != 0


def test_errstate_warn_and_raise_rollback(low_threshold: None) -> None:
    """`np.errstate` warn/raise semantics and input rollback match NumPy under `threads=4`."""
    lazy_np = get_lazy()
    fuse.enable(install=False, threads=4)
    try:
        n = 4096 * 12
        for pos in (3, n // 2 + 1, n - 3):
            a_np = np.ones(n)
            b_np = np.full(n, 2.0)
            b_np[pos] = 0.0

            # warn mode on fresh expression.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with np.errstate(divide="warn"):
                    a = lazy_np.asarray(a_np.copy())
                    b = lazy_np.asarray(b_np.copy())
                    res = (a / b + 1.0).gather()
            assert any("divide by zero" in str(w.message) for w in caught)
            with np.errstate(divide="ignore"):
                expected_warn = a_np / b_np + 1.0
            _assert_bit_equal(res, expected_warn)

            # raise mode on a fused in-place write (`a -= 1.0 / b`) must leave `backing` untouched.
            backing = a_np.copy()
            saved = backing.copy()
            with np.errstate(divide="raise"):
                a = lazy_np.asarray(backing)
                b = lazy_np.asarray(b_np.copy())
                with pytest.raises(FloatingPointError):
                    a -= 1.0 / b
                    a.gather()
            _assert_bit_equal(backing, saved)
    finally:
        fuse.disable()


def test_python_threading_concurrency(low_threshold: None) -> None:
    """Multiple Python threads invoking parallel fused ops concurrently succeed bit-exact."""
    _fused.set_threads(4)
    k_add_scaled = _kernel_index("fuse_add_scaled_f64")
    k_mul_diff = _kernel_index("fuse_mul_difference_f64")
    steps = ((k_mul_diff, 3, 0, 1, 2), (k_add_scaled, -1, 0, 3, 0))
    cp = _fused.compile_program(steps, 3, 1)

    rng = np.random.default_rng(99)
    n = 4096 * 3
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    expected = a + 0.5 * (a * (b - c))
    errors: list[BaseException] = []

    def worker() -> None:
        """Run repeated parallel fused calls from a Python worker thread."""
        try:
            out = np.empty(n)
            for _ in range(25):
                flags = _fused.run_compiled(cp, (a, b, c, 0.5), out, BLOCK, 0)
                assert flags == 0
                _assert_bit_equal(out, expected)
        except BaseException as exc:  # pragma: no cover - surfaced in main thread assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"concurrent threads failed: {errors!r}"


def test_fork_safety(low_threshold: None) -> None:
    """A forked child can run parallel fused operations cleanly without deadlocking."""
    if not hasattr(os, "fork"):
        pytest.skip("os.fork not available on this platform")
    _fused.set_threads(4)
    k_mul = _kernel_index("fuse_mul_v_v_f64")
    cp = _fused.compile_program(((k_mul, -1, 0, 1),), 2, 0)
    rng = np.random.default_rng(123)
    a = rng.standard_normal(8192)
    b = rng.standard_normal(8192)
    out = np.empty_like(a)
    assert _fused.run_compiled(cp, (a, b), out, BLOCK, 0) == 0
    _assert_bit_equal(out, a * b)

    pid = os.fork()
    if pid == 0:
        try:
            child_out = np.empty_like(a)
            assert _fused.run_compiled(cp, (a, b), child_out, BLOCK, 0) == 0
            assert np.array_equal(child_out.view(np.uint64), (a * b).view(np.uint64))
            os._exit(0)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_configuration_api_and_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fuse.enable(threads=...)`, `HOTKERNELS_THREADS`, and BLAS env caps work as documented."""
    try:
        assert fuse.enable(install=False, threads=3)
        assert fuse.get_threads() == 3
        assert fuse.set_threads(2) == 2
        assert fuse.get_threads() == 2
        fuse.disable()
        assert fuse.get_threads() == 1

        monkeypatch.setenv(fuse.THREADS_ENV, "3")
        assert fuse.enable(install=False)
        assert fuse.get_threads() == 3
        fuse.disable()

        monkeypatch.setenv(fuse.THREADS_ENV, "auto")
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
        assert fuse.enable(install=False)
        assert fuse.get_threads() == 2
        fuse.disable()

        with pytest.raises(ValueError):
            fuse.set_threads(-1)
    finally:
        fuse.disable()


def test_corpus_small_bit_exact_parallel(low_threshold: None) -> None:
    """All eight benchmark corpus workloads stay bit-exact at `threads=4`."""
    lazy_np = get_lazy()
    for prog in corpus.by_name(list(CORPUS_WORKLOADS)):
        if not prog.available:
            continue
        inputs = prog.make("small")
        expected = _gather_all(prog.run(np, inputs))
        fuse.enable(install=False, threads=4)
        _fused.set_parallel_threshold(TEST_THRESHOLD)
        try:
            got = _gather_all(prog.run(lazy_np, inputs))
        finally:
            fuse.disable()
        assert _same_values(expected, got), f"bit mismatch on {prog.name}"


@pytest.mark.parametrize("threads", [2, 3, 4])
@pytest.mark.parametrize("size", [200_000, 262_145, 500_003])
def test_parallel_reductions_bit_identical(low_threshold: None, threads: int, size: int) -> None:
    """Sync multi-core `fused_reduce` and `fused_reduce_program` match NumPy bits and FP flags."""
    rng = np.random.default_rng(size + threads)
    a = rng.standard_normal(size)
    b = rng.standard_normal(size)
    c = rng.standard_normal(size)
    a[size // 3] = -0.0
    a[size // 5] = np.nan

    lazy_np = get_lazy()
    fuse.enable(install=False, threads=threads)
    _fused.set_parallel_threshold(TEST_THRESHOLD)
    try:
        la, lb, lc = lazy_np.asarray(a), lazy_np.asarray(b), lazy_np.asarray(c)
        got_sq = lazy_np.sum(la * la).gather()
        got_prog = lazy_np.sum(la * lb + lc * 2.0).gather()
        got_mean = lazy_np.mean(la * lb + lc * 2.0).gather()
    finally:
        fuse.disable()

    ref_sq = np.sum(a * a)
    ref_prog = np.sum(a * b + c * 2.0)
    ref_mean = np.mean(a * b + c * 2.0)
    for got, ref in ((got_sq, ref_sq), (got_prog, ref_prog), (got_mean, ref_mean)):
        assert np.array_equal(np.asarray(got).view(np.uint64), np.asarray(ref).view(np.uint64), equal_nan=True)

    # Check finite values under `np.errstate(over='raise')` and `invalid='warn'`.
    big = np.full(200_000, 1e200, dtype=np.float64)
    fuse.enable(install=False, threads=threads)
    _fused.set_parallel_threshold(TEST_THRESHOLD)
    try:
        with pytest.raises(FloatingPointError):
            with np.errstate(over="raise"):
                lazy_np.sum(lazy_np.asarray(big) * lazy_np.asarray(big)).gather()
    finally:
        fuse.disable()
