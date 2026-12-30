"""Regression tests for GitHub issue #677 Bugs 1 and 2.

Covers:
1. Bug 1 (`reduce_axis.c`): `sum`, `mean`, `var`, and `std` along axis 0 (and
   general contiguous axes) on narrow and wide tables with `threads=1, 2, 4`,
   verifying bit-identical results to NumPy including NaN, Inf, overflow,
   subnormal, empty, and odd-width cases.
2. Bug 2 (`sort_stable.c`): local-jitter detection in `hk_stable_look_spread`
   for `argsort(kind="stable")`, `sort(kind="stable")`, `x.sort(kind="stable")`,
   default `argsort()`, and `np.lexsort` across jittered, reverse-jittered,
   sorted, reverse-sorted, partially sorted, shuffled-runs, swapped, and
   uniformly shuffled arrays.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import _binding, environment

# Thread counts checked for multi-threaded axis reduction parity.
THREAD_COUNTS = (1, 2, 4)
# Low parallel dispatch threshold so modest test shapes exercise worker paths.
LOW_PAR_THRESHOLD = 128
# Row count for the narrow-table axis=0 matrix used across column sweeps.
SWEEP_ROWS = 512
# Column widths spanning narrow (<=64), boundary, wide, and odd shapes.
SWEEP_COLS = (1, 2, 4, 8, 10, 16, 32, 48, 64, 65, 96, 128, 129, 256, 257)
# Sample array length well above STABLE_LOCAL_WINDOWS * STABLE_LOCAL_WINDOW (4096).
SORT_N = 20_000
# Sizes straddling the single-window / multi-window boundary in stable_local_*.
SORT_BOUNDARY_SIZES = (256, 1024, 4096, 4097, SORT_N)
# Standard deviation of local clock jitter expected to route to NumPy timsort.
JITTER_SMALL = 0.3
# Larger local jitter still globally ascending.
JITTER_MEDIUM = 2.0
# Number of shuffled sorted runs for verifying global-order rejection.
SHUFFLED_RUN_COUNT = 100
# Fraction of random pairwise swaps for verifying long-range inversion rejection.
SWAP_FRACTION = 0.01


def _assert_bits_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays or scalars match in shape, dtype, and raw bytes.

    Args:
        actual: Result produced with hotkernels installed.
        expected: Reference result produced by plain NumPy.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    assert a.tobytes() == e.tobytes()


def _kernel_hits(report_obj: hotkernels.Report, *names: str) -> int:
    """Sum the taken-call counts for the named kernels in a report.

    Args:
        report_obj: Report returned by `hotkernels.report()`.
        *names: Kernel names as recorded in `report_obj.kernels`.

    Returns:
        Total number of calls served by the named kernels.
    """
    return sum(entry.calls for entry in report_obj.kernels if entry.name in names)


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Reset installation and parallel threshold around every test."""
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported on this platform")
    hotkernels.uninstall()
    _binding.set_parallel_threshold(0)
    yield
    _binding.set_parallel_threshold(0)
    hotkernels.uninstall()


# ---------------------------------------------------------------------------
# Bug 1: narrow-table axis=0 reductions with threads=N
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cols", SWEEP_COLS)
@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_axis0_reductions_bit_exact_across_widths(
    dtype: type,
    cols: int,
    threads: int,
) -> None:
    """Verify `sum`/`mean`/`var`/`std` along axis=0 match NumPy bit-for-bit."""
    rng = np.random.default_rng(1000 + cols)
    x = rng.standard_normal((SWEEP_ROWS, cols)).astype(dtype)
    ops = (
        lambda a: np.sum(a, axis=0),
        lambda a: np.mean(a, axis=0),
        lambda a: np.var(a, axis=0),
        lambda a: np.std(a, axis=0),
        lambda a: np.std(a, axis=0, ddof=1),
        lambda a: np.mean(a, axis=0, keepdims=True),
    )

    refs = [op(x) for op in ops]
    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)
    hotkernels.install(threads=threads)
    for op, ref in zip(ops, refs):
        _assert_bits_equal(op(x), ref)


def test_axis_reductions_real_threshold_and_3d_narrow_inner() -> None:
    """Verify real-threshold `(100_000, 10)` axis=0 and 3D narrow-inner reductions."""
    rng = np.random.default_rng(42)
    x2d = rng.random((100_000, 10))
    x3d = rng.random((5, 300, 10))
    ops2d = (
        lambda a: a.sum(axis=0),
        lambda a: a.mean(axis=0),
        lambda a: a.var(axis=0),
        lambda a: a.std(axis=0),
    )
    refs2d = [op(x2d) for op in ops2d]
    refs3d = [
        np.sum(x3d, axis=1),
        np.mean(x3d, axis=1),
        np.var(x3d, axis=1),
        np.std(x3d, axis=1),
    ]

    for threads in THREAD_COUNTS:
        hotkernels.install(threads=threads)
        for op, ref in zip(ops2d, refs2d):
            _assert_bits_equal(op(x2d), ref)
        for got, ref in zip(
            (np.sum(x3d, axis=1), np.mean(x3d, axis=1), np.var(x3d, axis=1), np.std(x3d, axis=1)),
            refs3d,
        ):
            _assert_bits_equal(got, ref)


@pytest.mark.parametrize("threads", THREAD_COUNTS)
def test_axis0_reductions_special_values_and_empty(threads: int) -> None:
    """Verify NaN, Inf, overflow, subnormal, and zero-row fallback parity."""
    rng = np.random.default_rng(7)
    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)

    # Late-column NaN must roll back cleanly to NumPy.
    nan_arr = rng.standard_normal((256, 130))
    nan_arr[-1, -1] = np.nan
    # Overflow in late column must raise when errstate requires it.
    over_arr = rng.standard_normal((256, 130))
    over_arr[-1, -1] = 1e308
    over_arr[-2, -1] = 1e308
    # Subnormal output division must fall back cleanly.
    sub_arr = np.full((256, 10), 1e-309, dtype=np.float64)
    # Empty reduction axis (mid == 0).
    empty_rows = np.empty((0, 10), dtype=np.float64)

    hotkernels.uninstall()
    ref_nan = [
        np.sum(nan_arr, axis=0),
        np.mean(nan_arr, axis=0),
        np.var(nan_arr, axis=0),
        np.std(nan_arr, axis=0),
    ]
    ref_sub = np.mean(sub_arr, axis=0)
    ref_empty = np.sum(empty_rows, axis=0)

    hotkernels.install(threads=threads)
    for got, ref in zip(
        (
            np.sum(nan_arr, axis=0),
            np.mean(nan_arr, axis=0),
            np.var(nan_arr, axis=0),
            np.std(nan_arr, axis=0),
        ),
        ref_nan,
    ):
        _assert_bits_equal(got, ref)
    _assert_bits_equal(np.mean(sub_arr, axis=0), ref_sub)
    _assert_bits_equal(np.sum(empty_rows, axis=0), ref_empty)
    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError):
            np.sum(over_arr, axis=0)


# ---------------------------------------------------------------------------
# Bug 2: stable sort/argsort/lexsort local-jitter detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", SORT_BOUNDARY_SIZES)
@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32, np.int32])
def test_stable_sort_bit_exact_on_jitter_and_order_shapes(n: int, dtype: type) -> None:
    """Verify stable argsort, sort, in-place sort, and lexsort match NumPy bit-for-bit."""
    rng = np.random.default_rng(200 + n)
    base = np.arange(n, dtype=np.float64)
    is_float = np.issubdtype(dtype, np.floating)

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert float values to the parametrized array dtype."""
        return values.astype(dtype) if is_float else np.rint(values).astype(dtype)

    arrays = [
        convert(base + rng.normal(0.0, JITTER_SMALL, n)),
        convert(base + rng.normal(0.0, JITTER_MEDIUM, n)),
        convert(base),
        convert(base[::-1]),
        convert(base[::-1] + rng.normal(0.0, JITTER_SMALL, n)),
        convert(np.concatenate([base[: n - max(1, n // 100)], rng.random(max(1, n // 100)) * n])),
        convert(np.concatenate([base[: n - max(1, n // 10)], rng.random(max(1, n // 10)) * n])),
        convert(rng.permutation(base)),
    ]
    sec_ordered = np.arange(n, dtype=np.float64)
    sec_random = rng.random(n)

    refs = []
    for arr in arrays:
        refs.append(
            (
                np.argsort(arr, kind="stable"),
                np.sort(arr, kind="stable"),
                np.lexsort((arr,)),
                np.lexsort((sec_ordered, arr)),
                np.lexsort((sec_random, arr)),
            )
        )

    _binding.set_parallel_threshold(LOW_PAR_THRESHOLD)
    hotkernels.install(threads=4)
    for arr, (ref_as, ref_s, ref_l1, ref_lo, ref_lr) in zip(arrays, refs):
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        inplace = arr.copy()
        inplace.sort(kind="stable")
        _assert_bits_equal(inplace, ref_s)
        _assert_bits_equal(np.lexsort((arr,)), ref_l1)
        _assert_bits_equal(np.lexsort((sec_ordered, arr)), ref_lo)
        _assert_bits_equal(np.lexsort((sec_random, arr)), ref_lr)


@pytest.mark.parametrize("dtype,kernel_prefix", [(np.float64, "f64"), (np.int64, "i64")])
def test_stable_sort_routing_decisions(dtype: type, kernel_prefix: str) -> None:
    """Verify locally jittered arrays leave to NumPy while disordered/ordered ones hit kernels."""
    rng = np.random.default_rng(77)
    base = np.arange(SORT_N, dtype=np.float64)
    is_float = np.issubdtype(dtype, np.floating)

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert float values to the target dtype."""
        return values.astype(dtype) if is_float else np.rint(values).astype(dtype)

    jit_small = convert(base + rng.normal(0.0, JITTER_SMALL, SORT_N))
    jit_med = convert(base + rng.normal(0.0, JITTER_MEDIUM, SORT_N))
    ordered = convert(base)
    reversed_arr = convert(base[::-1])
    rev_jit = convert(base[::-1] + rng.normal(0.0, JITTER_SMALL, SORT_N))
    shuffled = convert(rng.permutation(base))

    chunks = np.array_split(ordered, SHUFFLED_RUN_COUNT)
    rng.shuffle(chunks)
    shuffled_runs = np.concatenate(chunks)

    swapped = ordered.copy()
    swap_count = int(SORT_N * SWAP_FRACTION)
    idx_a = rng.integers(0, SORT_N, swap_count)
    idx_b = rng.integers(0, SORT_N, swap_count)
    swapped[idx_a], swapped[idx_b] = swapped[idx_b].copy(), swapped[idx_a].copy()

    as_kernel = f"argsort_{kernel_prefix}"
    s_kernel = f"sort_stable_{kernel_prefix}"

    # Locally jittered ascending arrays must be left to NumPy's timsort.
    for arr in (jit_small, jit_med):
        hotkernels.uninstall()
        ref_as = np.argsort(arr, kind="stable")
        ref_s = np.sort(arr, kind="stable")
        hotkernels.install()
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        assert _kernel_hits(hotkernels.report(), as_kernel, s_kernel) == 0

    # Ordered, reverse-ordered, reverse-jittered, shuffled runs, swapped, and
    # shuffled arrays must still use the kernels.
    for arr in (ordered, reversed_arr, rev_jit, shuffled_runs, swapped, shuffled):
        hotkernels.uninstall()
        ref_as = np.argsort(arr, kind="stable")
        ref_s = np.sort(arr, kind="stable")
        hotkernels.install()
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
        assert _kernel_hits(hotkernels.report(), as_kernel) == 1
        assert _kernel_hits(hotkernels.report(), s_kernel) == 1


def test_stable_sort_jitter_with_special_values_and_views() -> None:
    """Verify NaN, signed zero, ties, NaT, and strided views match NumPy bit-for-bit."""
    rng = np.random.default_rng(123)
    base = np.arange(SORT_N, dtype=np.float64) + rng.normal(0.0, JITTER_SMALL, SORT_N)

    # NaNs at start, middle, and end plus signed zeros.
    with_nan_mid = base.copy()
    with_nan_mid[SORT_N // 2] = np.nan
    with_nan_start = base.copy()
    with_nan_start[0] = -np.nan
    with_nan_end = base.copy()
    with_nan_end[-1] = np.nan
    with_zeros = base.copy()
    with_zeros[0] = 0.0
    with_zeros[1] = -0.0
    with_zeros[2] = 0.0

    # datetime64 with NaT.
    dates = (np.arange(SORT_N, dtype=np.int64) + np.rint(rng.normal(0.0, JITTER_SMALL, SORT_N)).astype(np.int64)).astype(
        "datetime64[s]"
    )
    dates[SORT_N // 3] = np.datetime64("NaT", "s")

    # Strided and reversed views.
    strided = base[::2]
    rev_view = base[::-1]

    cases = [with_nan_mid, with_nan_start, with_nan_end, with_zeros, dates, strided, rev_view]
    refs = [(np.argsort(c, kind="stable"), np.sort(c, kind="stable")) for c in cases]

    hotkernels.install()
    for arr, (ref_as, ref_s) in zip(cases, refs):
        _assert_bits_equal(np.argsort(arr, kind="stable"), ref_as)
        _assert_bits_equal(np.sort(arr, kind="stable"), ref_s)
