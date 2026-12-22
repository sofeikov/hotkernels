"""Times NumPy calls from Python, with and without hotkernels installed.

The judge times a kernel as a native function. This times what a user gets:
the Python statement, through NumPy's call path and the binding, to a Python
result. Two kinds of call are timed. A call a kernel takes shows the speedup
that is delivered. A call that reaches a hook and is left to NumPy shows what
the hook costs everyone else.

Timings are only meaningful on native hardware and an idle machine. The load
average is recorded with every run.
"""
from __future__ import annotations

import importlib
import math
import os
import platform
import subprocess
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

import hotkernels
from hotkernels.environment import BINDING_MODULE
from hotkernels.hooks import (
    ARGSORT_DEFAULT_MIN_N,
    ARGSORT_DEFAULT_SPREAD_MIN_N,
    ARGSORT_MIN_N,
    CAST_F64_F32_MAX_N,
    CAST_I16_I64_MAX_N,
    HAS_ATAN2_INEXACT,
    HAS_FFT_INEXACT,
    HAS_INPLACE_LOOPS,
    HAS_POWER_INEXACT,
    HAS_REMAINDER_LOOP,
    HAS_SCIPY_INEXACT,
    HAS_UNARY_INEXACT,
    LEXSORT_MIN_N,
    NONZERO_1D,
    ON_ARM64,
    REDUCEAT_ANY_RUN_MAX_N,
    SEARCH_EDGES_MAX_F32,
    SEARCH_EDGES_MAX_F64,
    SEARCH_EDGES_MAX_I64,
    SORT_STABLE_MIN_N,
    SUM_I64_MAX_N,
)

from judge import cores
from judge.cli import machine

from .check import operation_kernels

ROOT = Path(__file__).resolve().parent.parent

# Element counts timed: where the cost of the call dominates, where the data
# fits the first-level cache, and where it fits no cache.
SIZES = (16, 4096, 1_048_576)
# Alternating batches per measurement. The minimum of each side is reported.
ROUNDS = 9
# Time one batch aims for, in nanoseconds, and the limits on calls per batch.
TARGET_BATCH_NS = 10_000_000
# Untimed calls made after each switch between plain NumPy and hotkernels, as a
# share of a batch. install() runs its probes for about a millisecond, and the
# calls after any such interruption (a short sleep does the same) run slow for
# about 3 ms while the core and its caches recover: np.median at 4,096 float64
# elements lost about 0.4 ms there, which made a 10 ms batch with hotkernels
# installed 9% slower than NumPy's for a call no hook takes. Half a batch is
# past that on both sides.
WARMUP_SHARE = 0.5
MIN_CALLS = 3
MAX_CALLS = 200_000
# Seed of all timing data.
SEED = 7
# Operations whose statements are timed on a pool of arrays, each call on
# another array, rather than on one array over and over. Each runs a routine
# of NumPy's that branches on the data (a sort, a binary search, a
# selection), and on one array repeated the branch predictor learns that
# array: np.argsort of 256 float64 took NumPy 2.6 us on one array and 9.1 us
# on a pool, on the Apple M1 Pro (docs/pool-timing-design.md). A program
# rarely sorts the same array twice.
POOLED_OPERATIONS = frozenset({"argsort", "sort", "lexsort", "searchsorted", "interp", "median", "quantile",
                               "percentile", "unique"})
# Most bytes the arguments of one pool take, and most arrays in a pool: 1,024
# arrays up to 8,192 float64, fewer above, and 8 of a million. NumPy's
# argsort of 64 float64 took 1.05 us on one array, 2.07 us on a pool of 256
# and 2.17 us on pools of 1,024 and 4,096: the predictor still learns a
# little of 256 short arrays, and nothing more of more than 1,024.
POOL_BYTES = 64 << 20
POOL_MAX = 1024
# The most elements a result may have for the ufunc lane: LANE_MAX_ELEMENTS in hook_ufunc.c.
LANE_MAX_ELEMENTS = 16384
# Columns of the two-dimensional arrays timed. Every timed size is a multiple of it.
TIMED_COLUMNS = 4
# Columns of the timed boolean matrices of any(axis=1): the width its kernel
# was timed for by the judge.
ANY_COLUMNS = 22
# Columns of the timed any(axis=1) matrix at the narrow end of the width
# range: one column, where NumPy treats the reduction as a copy (issue 167).
ANY_NARROW_COLUMNS = 1
# Columns of the two wider timed any(axis=1) matrices (rows of 320 and 1,000,
# both taken at every size on both architectures).
ANY_BOUND_COLUMNS = 320
ANY_LONG_COLUMNS = 1000
# Columns of the timed boolean matrices of any(axis=0): the width of the
# masks its kernel was asked for.
ANY_COLS_COLUMNS = 31
# Rows of the boolean matrices of the workload np.nonzero on a matrix was
# asked for: 30 to 50 rows of ANY_COLUMNS columns.
NONZERO_ROWS = 40
# Share of a mask that is True in the two mask distributions.
HALF = 0.5
FEW = 0.05
# Ends (exclusive) of the values of timed uint8 and bool data.
UINT8_END = 256
BOOL_END = 2
# Share of a condition that is True in the timed np.where with a scalar.
MOSTLY = 0.95
# Bounds, bin count and range used by the timed clip and histogram calls.
LO, HI = -0.5, 0.5
BINS = 50
RANGE = (-3.0, 3.0)
# Largest value of the "narrow" isin data, and its eight test values.
ISIN_SPAN = 1000
ISIN_TEST = [1, 50, 999, 0, 7, 500, 501, 2]
# Number of distinct codes of the timed int16 and int64 bincount arrays: the
# counter count their kernels were timed for.
BINCOUNT_CODES = 64
# Distinct values of the timed np.unique arrays: binary labels and ten
# classes, the labels of the application it was written for.
UNIQUE_LABELS = (2, 10)
# Range of the np.unique array that is left to NumPy after the binding's scan:
# wider than any array timed, so the range test fails at every size.
UNIQUE_WIDE = 1 << 40
# Minimum element count for wide-range unique radix deduplication (UNIQUE_RADIX_MIN_N in hook_function.c).
UNIQUE_RADIX_MIN_N = 256
# Length of the runs of the timed np.fmax.reduceat, and the share of its
# elements that are NaN.
REDUCEAT_RUN = 16
REDUCEAT_NAN = 0.05
# Length of the long runs of a second timed np.fmax.reduceat: long enough
# that the binding leaves the call to NumPy above REDUCEAT_ANY_RUN_MAX_N
# elements, where NumPy is faster (reduceat_runs_too_long in hook_method.c;
# 2,048 elements on ARM64, 4,096 on x86-64). A shorter array is one run.
REDUCEAT_LONG_RUN = 4096
# Bounds of the timed np.clip on int64: Python ints inside the range of the
# small integers it clips, so that elements on both sides change.
INT_LO, INT_HI = 2, 7
# Largest element count each loop built into the binding for short arrays
# takes: its limit in the binding (CLIP_I64_MAX_N in hook_function.c,
# ROUND_F64_MAX_N in hook_method.c; the int64 sum's and the two casts' are
# imported from hotkernels.hooks). The median loop takes arrays of every size
# timed.
CLIP_I64_MAX_N = 4096
ROUND_F64_MAX_N = 4096
# Share of the elements of the timed np.nanmean, np.nanvar and np.nanstd that
# are NaN: missing values in a series.
NAN_TIMED_SHARE = 0.1
# Decimals of the timed np.round: the commonest in the program the second
# shortlist came from.
DECIMALS = 2
# The quantiles of the timed np.quantile, the deciles pd.qcut asks for
# without their ends, and the percentage of the timed np.percentile.
DECILES = np.linspace(0.1, 0.9, 9)
MIDDLE_PERCENT = 50
# The element count a statement on one number is timed at: it takes one
# number whatever the count, and is shown at 1.
ONE_NUMBER = (1,)
# Most rows of the timed matrices accumulated along their first axis: about a
# year of trading days, as in empyrical's rolling windows. A matrix of n
# elements has min(ROWS_WINDOW, isqrt(n)) rows: 4 x 4, 64 x 64 and 256 x 4,096.
ROWS_WINDOW = 256
# Standard deviation of the factors of the timed cumulative product, which are
# near 1 as daily returns plus one are.
ROWS_SPREAD = 0.01

# The element counts from which the argsort kernels take a stable argsort,
# the default kind, a stable sort of values and a key of np.lexsort differ by
# architecture: ARGSORT_MIN_N, ARGSORT_DEFAULT_MIN_N, SORT_STABLE_MIN_N and
# LEXSORT_MIN_N from hotkernels.hooks. So does the count from which the
# default kind takes an array nearly in order whose stray elements belong far
# away, ARGSORT_DEFAULT_SPREAD_MIN_N, None where it never does; NEVER stands
# for that as a statement's min_n.
NEVER = 1 << 62
# The counters of an argsort of the default kind that the kernels take: on
# ARM64 only. On x86-64 the binding leaves every one to NumPy, whose vector
# argsort is faster there (argsort_default_taken in hook_method.c), and the
# statements are timed as calls left to NumPy.
ARGSORT_DEFAULT_F64, ARGSORT_DEFAULT_I64, ARGSORT_DEFAULT_U64 = (
    ("argsort_default_f64", "argsort_default_i64", "argsort_default_u64") if ON_ARM64 else (None, None, None))
ARGSORT_DEFAULT_F32, ARGSORT_DEFAULT_I32, ARGSORT_DEFAULT_U32 = (
    ("argsort_default_f32", "argsort_default_i32", "argsort_default_u32") if ON_ARM64 else (None, None, None))
ARGSORT_DEFAULT_DATETIME, ARGSORT_DEFAULT_TIMEDELTA = (
    ("argsort_default_datetime", "argsort_default_timedelta") if ON_ARM64 else (None, None))
# The times of the time argsorts: a year in nanoseconds, from 2026-01-01.
TIME_SPAN = 365 * 24 * 3600 * 10**9
TIME_START = 1767225600 * 10**9
# The share of a sorted array that the "nearly sorted" timings put out of
# order at its end: few enough that the binding counts the array nearly in
# order, which the stable kinds leave to NumPy's timsort.
ARGSORT_SHUFFLED_SHARE = 100
# Length of the sorted array in the search statements that hold it fixed while
# the number of needles grows: the shape of a lookup in a small table.
SMALL_TABLE = 1000
# Length of the sorted array in the search statements over bin edges, as
# np.digitize and pd.cut search them: short enough that the binding counts
# rather than searches (docs/search-edges-design.md).
BIN_EDGES = 6


@dataclass(frozen=True)
class Timed:
    """One statement to time."""

    # Operation the statement belongs to.
    operation: str
    # The statement, as a user writes it.
    statement: str
    # Element type of the data, and anything else that defines the input.
    data: str
    # Builds the arguments for an element count.
    make: Callable[[int], tuple]
    # Runs the statement on the built arguments.
    call: Callable[..., object]
    # Kernel that must take the call, or None for a call left to NumPy.
    kernel: str | None
    # Whether the statement needs install(inexact=True).
    inexact: bool = False
    # Element count from which the kernel takes the call. Below it the
    # statement is measured as one left to NumPy.
    min_n: int = 0
    # Largest element count at which the kernel takes the call, or None for
    # no limit. The loops built into the binding for short arrays have one;
    # above it the statement is measured as one left to NumPy.
    max_n: int | None = None
    # Element counts to time the statement at, when they are not SIZES: for a
    # shape that a workload has and the usual sizes do not.
    sizes: tuple[int, ...] | None = None
    # A loop of the binding's own that takes the call in place of `kernel` up
    # to `short_max_n` elements, or None: the count over a short sorted array
    # takes a search whose sorted array is that short.
    short_kernel: str | None = None
    # Largest element count at which `short_kernel` takes the call.
    short_max_n: int = 0

    @property
    def pooled(self) -> bool:
        """Return whether the statement is timed on a pool of arrays (POOLED_OPERATIONS)."""
        return self.operation in POOLED_OPERATIONS

    def kernel_at(self, n: int) -> str | None:
        """Return the kernel that takes the call at `n` elements, or None."""
        if self.short_kernel is not None and n <= self.short_max_n:
            return self.short_kernel
        below_limit = self.max_n is None or n <= self.max_n
        return self.kernel if n >= self.min_n and below_limit else None


@dataclass(frozen=True)
class Measurement:
    """One statement at one size."""

    # Operation the statement belongs to.
    operation: str
    # The statement, as a user writes it.
    statement: str
    # Element type of the data, and anything else that defines the input.
    data: str
    # Kernel that took the call, or None for a call left to NumPy.
    kernel: str | None
    # Element count.
    n: int
    # Best time per call on plain NumPy, in nanoseconds.
    numpy_ns: float
    # Best time per call with hotkernels installed, in nanoseconds.
    hotkernels_ns: float
    # Arrays the calls were spread over, each call on the next: 1 for a
    # statement timed on one array over and over (Timed.pooled).
    pool: int = 1

    @property
    def speedup(self) -> float:
        """Return how many times faster the call is with hotkernels."""
        return self.numpy_ns / self.hotkernels_ns

    @property
    def extra_ns(self) -> float:
        """Return what hotkernels adds to the call, in nanoseconds."""
        return self.hotkernels_ns - self.numpy_ns


# Elements of a row in the gather statements on a matrix: the vertices of
# trimesh and the particles of a filter have two to four.
GATHER_COLUMNS = 4


def _gathered(dtype: type, order: str, n: int, columns: int = 1) -> tuple:
    """Build an array and an np.intp index of as many of its rows, for `a[idx]` and `np.take`.

    Args:
        dtype: Element type of the array.
        order: "sorted" or "random": the order of the index, which repeats rows.
        n: Element count asked for; the array has `n // columns` rows, at least one.
        columns: Elements per row; 1 builds a one-dimensional array.

    Returns:
        (array, index).
    """
    rows = max(n // columns, 1)
    rng = _rng(n)
    values = rng.standard_normal(rows * columns).astype(dtype)
    array = values if columns == 1 else values.reshape(rows, columns)
    index = rng.integers(0, rows, rows).astype(np.intp)
    if order == "sorted":
        index.sort()
    return array, index


# Which array of a pool is being built: 0 for the first, the array a
# statement not timed on a pool is timed on, and 1 and up for the others.
# Set by _drawn around a call of a Timed.make, which reaches it through _rng,
# so that every builder of data makes the other arrays of a pool unchanged.
_DRAW: ContextVar[int] = ContextVar("draw", default=0)


def _rng(n: int) -> np.random.Generator:
    """Return the generator for timing data of one size, and of the array of a pool being built (_DRAW)."""
    draw = _DRAW.get()
    return np.random.default_rng([SEED, n] if draw == 0 else [SEED, n, draw])


def _drawn(make: Callable[[int], tuple], n: int, draw: int) -> tuple:
    """Build the arguments of one array of a pool.

    Args:
        make: The statement's builder of arguments, Timed.make.
        n: Element count.
        draw: Which array of the pool: 0 is the one `make(n)` builds alone.

    Returns:
        The arguments, built from a seed of their own.
    """
    token = _DRAW.set(draw)
    try:
        return make(n)
    finally:
        _DRAW.reset(token)


def _floats(dtype: type, n: int) -> tuple:
    """Build normally distributed floats."""
    return (_rng(n).standard_normal(n).astype(dtype),)


def _one_float(build: Callable[[float], object], n: int) -> tuple:
    """Build one float64 number, as np.round on a single value receives it.

    Args:
        build: Makes the number from a Python float: np.float64 or np.array.
        n: Ignored; the statement takes one number. Timed at ONE_NUMBER only.

    Returns:
        (the number,).
    """
    return (build(_rng(ONE_NUMBER[0]).standard_normal()),)


def _ints(dtype: type, n: int) -> tuple:
    """Build small integers, about a tenth of them zero."""
    return (_rng(n).integers(0, 10, n).astype(dtype),)


def _unsigned(n: int, dtype: type = np.uint64) -> tuple:
    """Build unsigned integer values drawn from the whole range of `dtype`."""
    return (_rng(n).integers(0, np.iinfo(dtype).max, n, dtype=dtype, endpoint=True),)


def _sorted_floats(n: int) -> tuple:
    """Build normally distributed float64 values in ascending order."""
    return (np.sort(_rng(n).standard_normal(n)),)


def _nearly_sorted_floats(n: int) -> tuple:
    """Build sorted float64 values whose last one in ARGSORT_SHUFFLED_SHARE is replaced by random values.

    The new values belong all over the sorted part: the default kind's
    quicksort is slow on such an array, and ARM64 takes it from
    ARGSORT_DEFAULT_SPREAD_MIN_N elements.
    """
    (x,) = _sorted_floats(n)
    tail = max(n // ARGSORT_SHUFFLED_SHARE, 2)
    x[n - tail:] = _rng(n + 1).standard_normal(tail)
    return (x,)


def _tail_shuffled_floats(n: int) -> tuple:
    """Build sorted float64 values whose last one in ARGSORT_SHUFFLED_SHARE is shuffled among itself.

    Every element belongs near where it is: the default kind's quicksort is
    quick on such an array, and it is left to NumPy at every size.
    """
    (x,) = _sorted_floats(n)
    tail = max(n // ARGSORT_SHUFFLED_SHARE, 2)
    x[n - tail:] = _rng(n + 1).permutation(x[n - tail:])
    return (x,)


def _unique_ids(n: int) -> tuple:
    """Build int64 identifiers, each once, in random order: a table's keys."""
    return (_rng(n).permutation(n).astype(np.int64),)


def _times(dtype: str, n: int) -> tuple:
    """Build distinct times over a year, shuffled, one of them NaT, as a column of timestamps holds them.

    Args:
        dtype: "datetime64[ns]" or another time type with its unit.
        n: Element count.

    Returns:
        The one argument.
    """
    rng = _rng(n)
    x = (rng.permutation(n) * (TIME_SPAN // n) + TIME_START).astype(np.int64)
    x[rng.integers(n)] = np.iinfo(np.int64).min
    return (x.view(dtype),)


def _late_tie(n: int) -> tuple:
    """Build normally distributed float64 whose last element equals the one in the middle: one tie, found late."""
    (x,) = _floats(np.float64, n)
    x[-1] = x[n // 2]
    return (x,)


def _each_twice(n: int) -> tuple:
    """Build int64 values each held by two elements, in random order: ties too spread for a sample to meet."""
    return (_rng(n).permutation(np.arange(n) // 2).astype(np.int64),)


def _quicksort_argsort(x: np.ndarray) -> np.ndarray:
    """Call `x.argsort(kind='quicksort')`, as pandas sorts."""
    return x.argsort(kind="quicksort")


def _stable_argsort(x: np.ndarray) -> np.ndarray:
    """Call `np.argsort(x, kind='stable')`."""
    return np.argsort(x, kind="stable")


def _stable_sort(x: np.ndarray) -> np.ndarray:
    """Call `np.sort(x, kind='stable')`."""
    return np.sort(x, kind="stable")


def _lexsort_keys(n: int) -> tuple:
    """Build the keys of the timed two-key np.lexsort: normally distributed float64, then int64 of ten values."""
    (x,) = _floats(np.float64, n)
    (y,) = _ints(np.int64, n)
    return x, y


def _spread_ints(n: int, dtype: type = np.int64) -> tuple:
    """Build signed integer values drawn from the whole range of `dtype`."""
    info = np.iinfo(dtype)
    return (_rng(n).integers(info.min, info.max, n, dtype=dtype, endpoint=True),)


def _weighted_codes(dtype: type, n: int) -> tuple:
    """Build integer codes in [0, BINCOUNT_CODES) and float64 weights."""
    rng = _rng(n)
    return (rng.integers(0, BINCOUNT_CODES, n).astype(dtype), rng.standard_normal(n))


def _unique_ids_typed(dtype: type, n: int) -> tuple:
    """Build shuffled distinct values of `dtype` for default argsort timing."""
    return (_rng(n).permutation(n).astype(dtype),)


def _wide_low_card_i64(n: int) -> tuple:
    """Build int64 values drawn from 10 distinct values spanning UNIQUE_WIDE."""
    palette = np.arange(10, dtype=np.int64) * (UNIQUE_WIDE // 9)
    return (palette[_rng(n).integers(0, 10, n)],)


def _runs(n: int, nan: float, dtype: type = np.float64, run: int = REDUCEAT_RUN) -> tuple:
    """Build normally distributed float values and the starts of runs of `run` elements.

    Args:
        n: Element count.
        nan: Share of the elements that are NaN, all of one bit pattern.
        dtype: np.float64 or np.float32.
        run: Elements per run, at least 1; the last run may be shorter.

    Returns:
        (values, starts), the starts an int64 array beginning at 0.
    """
    rng = _rng(n)
    x = rng.standard_normal(n).astype(dtype)
    x[rng.random(n) < nan] = np.nan
    return x, np.arange(0, n, run, dtype=np.int64)


def _codes(dtype: type, n: int) -> tuple:
    """Build codes uniform in [0, BINCOUNT_CODES) of an integer type.

    Args:
        dtype: The element type, such as np.int16.
        n: Element count.

    Returns:
        (codes,).
    """
    return (_rng(n).integers(0, BINCOUNT_CODES, n).astype(dtype),)


def _labels(classes: int, n: int) -> tuple:
    """Build int64 labels uniform in [0, classes).

    Args:
        classes: Number of distinct values.
        n: Element count.

    Returns:
        (labels,).
    """
    return (_rng(n).integers(0, classes, n),)


def _bytes(n: int) -> tuple:
    """Build uniformly random bytes."""
    return (_rng(n).integers(0, 256, n, dtype=np.uint8),)


def _masked(dtype: type, share: float, n: int) -> tuple:
    """Build data and a mask that selects `share` of it."""
    rng = _rng(n)
    return (rng.standard_normal(n).astype(dtype), rng.random(n) < share)


def _masked_bytes(dtype: type, share: float, n: int) -> tuple:
    """Build uint8 or bool data, every value of the type equally likely, and a mask that selects `share` of it.

    Args:
        dtype: np.uint8 or np.bool_.
        share: Probability that a mask element is True, from 0 to 1.
        n: Element count.

    Returns:
        (x, mask).
    """
    rng = _rng(n)
    end = BOOL_END if dtype is np.bool_ else UINT8_END
    return (rng.integers(0, end, n).astype(dtype), rng.random(n) < share)


def _masked_rows(dtype: type, share: float, n: int) -> tuple:
    """Build two-dimensional data of TIMED_COLUMNS columns and a mask of its shape that selects `share` of it."""
    x, mask = _masked(dtype, share, n)
    return (x.reshape(-1, TIMED_COLUMNS), mask.reshape(-1, TIMED_COLUMNS))


def _selected(dtype: type, share: float, n: int) -> tuple:
    """Build a mask that is True for `share` of its elements and two arrays of floats to select from."""
    rng = _rng(n)
    return (rng.random(n) < share, rng.standard_normal(n).astype(dtype), rng.standard_normal(n).astype(dtype))


def _selected_codes(share: float, n: int) -> tuple:
    """Build a mask that is True for `share` of its elements and an int64 array of codes to select from.

    Args:
        share: Probability that an element of the mask is True, from 0 to 1.
        n: Element count of each array.

    Returns:
        (mask, codes): the codes are row numbers in a random order.
    """
    rng = _rng(n)
    return (rng.random(n) < share, rng.permutation(n).astype(np.int64))


def _fortran_matrix(share: float, n: int) -> tuple:
    """Build the matrix of `_matrix` in Fortran order, which the binding leaves to NumPy.

    Args:
        share: Probability that an element is True, from 0 to 1.
        n: Element count asked for, as for `_matrix`, but at least two
            rows: a matrix of one row is in C order as well.

    Returns:
        (matrix,).
    """
    (m,) = _matrix(share, max(n, 2 * ANY_COLUMNS))
    return (np.asfortranarray(m),)


def _mask(share: float, n: int) -> tuple:
    """Build a mask that is True for `share` of its elements."""
    return (_rng(n).random(n) < share,)


def _matrix(share: float, n: int, columns: int = ANY_COLUMNS) -> tuple:
    """Build a boolean matrix of `columns` columns that is True for `share` of its elements.

    Args:
        share: Probability that an element is True, from 0 to 1.
        n: Element count asked for. The matrix has `n // columns` rows, and
            one when that is none, so it holds about `n` elements, and
            `columns` at the smallest size.
        columns: Elements per row, at least 1.

    Returns:
        (matrix,), C-ordered.
    """
    rows = max(n // columns, 1)
    return (_rng(n).random((rows, columns)) < share,)


def _window(n: int, center: float = 0.0, spread: float = 1.0) -> tuple:
    """Build a C-ordered float64 matrix of about `n` normally distributed elements, for accumulations down its columns.

    Args:
        n: Element count asked for; a perfect square at or below 65,536, and
            a multiple of ROWS_WINDOW above it.
        center: Mean of the elements.
        spread: Standard deviation of the elements.

    Returns:
        (matrix,), of min(ROWS_WINDOW, isqrt(n)) rows.
    """
    rows = min(ROWS_WINDOW, math.isqrt(n))
    return (center + spread * _rng(n).standard_normal((rows, n // rows)),)


def _narrow_ints(n: int, dtype: type = np.int64) -> tuple:
    """Build integers close together, where isin's test values match often.

    Args:
        n: Element count.
        dtype: Element type, np.int64 or np.int32.

    Returns:
        (x,), `n` values of `dtype` from 0 to ISIN_SPAN - 1.
    """
    return (_rng(n).integers(0, ISIN_SPAN, n).astype(dtype),)


def _search(table: int | None, n: int) -> tuple:
    """Build a sorted array and `n` needles for `np.searchsorted`.

    Args:
        table: Length of the sorted array, or None for as many elements as needles.
        n: Number of needles.

    Returns:
        (sorted array, needles), both float64.
    """
    rng = _rng(n)
    return (np.sort(rng.standard_normal(table or n)), rng.standard_normal(n))


def _search_f32_needles(table: int | None, n: int) -> tuple:
    """Build a sorted float64 array and `n` float32 needles for `np.searchsorted`.

    Args:
        table: Length of the sorted array, or None for as many elements as needles.
        n: Number of needles.

    Returns:
        (sorted float64 array, float32 needles).
    """
    a, v = _search(table, n)
    return (a, v.astype(np.float32))


def _f32_search(table: int | None, n: int) -> tuple:
    """Build a sorted float32 array and `n` float32 needles for `np.searchsorted`.

    Args:
        table: Length of the sorted array, or None for as many elements as needles.
        n: Number of needles.

    Returns:
        (sorted array, needles), both float32.
    """
    a, v = _search(table, n)
    return (a.astype(np.float32), v.astype(np.float32))


def _int_search(table: int | None, n: int) -> tuple:
    """Build a sorted int64 array and `n` int64 needles for `np.searchsorted`.

    Args:
        table: Length of the sorted array, or None for as many elements as needles.
        n: Number of needles.

    Returns:
        (sorted array, needles), both int64 and drawn from the whole range of the type.
    """
    info = np.iinfo(np.int64)
    rng = _rng(n)
    draw = partial(rng.integers, info.min, info.max, dtype=np.int64, endpoint=True)
    return (np.sort(draw(table or n)), draw(n))


def _int_search_one(n: int) -> tuple:
    """Build a sorted int64 array of `n` elements and one needle, an `np.int64`.

    The call of a program that looks up one value at a time, as
    `np.searchsorted(frames, f)` in a loop does.

    Args:
        n: Length of the sorted array.

    Returns:
        (sorted int64 array, np.int64 needle).
    """
    table, needles = _int_search(n, 1)
    return (table, needles[0])


def _int_search_int32_needles(n: int) -> tuple:
    """Build a sorted int64 array and `n` int32 needles, which no search kernel takes.

    Args:
        n: Number of elements, and of needles.

    Returns:
        (sorted int64 array, int32 needles).
    """
    info = np.iinfo(np.int32)
    table, _ = _int_search(None, n)
    return (table, _rng(n).integers(info.min, info.max, n, dtype=np.int32, endpoint=True))


def _search_right(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Call `np.searchsorted(a, v, side='right')`.

    Args:
        a: The sorted array.
        v: The needles.

    Returns:
        The index after the last element not greater than each needle.
    """
    return np.searchsorted(a, v, side="right")


def _digitize(bins: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Call `np.digitize(x, bins)`, which takes the values first and the bins second.

    Args:
        bins: The increasing bin edges.
        x: The values to place.

    Returns:
        The bin index of each value.
    """
    return np.digitize(x, bins)


def _interp(points: int | None, n: int) -> tuple:
    """Build `n` queries and the sample points for `np.interp`.

    Args:
        points: Number of sample points, or None for as many as queries.
        n: Number of queries.

    Returns:
        (x, xp, fp), all float64, with xp sorted.
    """
    rng = _rng(n)
    count = points or n
    return (rng.standard_normal(n), np.sort(rng.standard_normal(count)), rng.standard_normal(count))


def _assign(value: object, x: np.ndarray, mask: np.ndarray) -> None:
    """Run `x[mask] = value`. Running it twice changes nothing more."""
    x[mask] = value


def _compress(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return `np.compress(mask, x)`, which takes the mask first."""
    return np.compress(mask, x)


def _extract(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return `np.extract(mask, x)`, which takes the mask first."""
    return np.extract(mask, x)


def _putmask(value: float, x: np.ndarray, mask: np.ndarray) -> None:
    """Run `np.putmask(x, mask, value)`. Running it twice changes nothing more."""
    np.putmask(x, mask, value)


def _copyto(value: float, x: np.ndarray, mask: np.ndarray) -> None:
    """Run `np.copyto(x, value, where=mask)`. Running it twice changes nothing more."""
    np.copyto(x, value, where=mask)


def _clip_in_place(x: np.ndarray) -> np.ndarray:
    """Run `np.clip(x, -0.5, 0.5, out=x)`. Running it twice changes nothing more.

    Args:
        x: The array, clipped in place.

    Returns:
        `x`, as NumPy returns it.
    """
    return np.clip(x, LO, HI, out=x)


def _clip_method_in_place(x: np.ndarray) -> np.ndarray:
    """Run `x.clip(-0.5, 0.5, out=x)`. Running it twice changes nothing more.

    Args:
        x: The array, clipped in place.

    Returns:
        `x`, as NumPy returns it.
    """
    return x.clip(LO, HI, out=x)


def _two_floats(n: int) -> tuple:
    """Build two arrays of normally distributed float64 values."""
    rng = _rng(n)
    return rng.standard_normal(n), rng.standard_normal(n)


def _two_float32s(n: int) -> tuple:
    """Build two arrays of normally distributed float32 values."""
    return tuple(a.astype(np.float32) for a in _two_floats(n))


def _float_matrix_and_row(n: int) -> tuple:
    """Build a float64 matrix of TIMED_COLUMNS columns and n elements, and a row of it."""
    rng = _rng(n)
    return rng.standard_normal((n // TIMED_COLUMNS, TIMED_COLUMNS)), rng.standard_normal(TIMED_COLUMNS)


def _maximum_in_place(x: np.ndarray, y: np.ndarray) -> None:
    """Run `np.maximum(x, y, out=x)`: an output given, the first input, whose values stay bounded however often it runs."""
    np.maximum(x, y, out=x)


def _strided_pair(n: int) -> tuple:
    """Build two float64 arrays of n elements, each every second element of an array twice as long."""
    rng = _rng(n)
    return rng.standard_normal(2 * n)[::2], rng.standard_normal(2 * n)[::2]


def _subtract_in_place(w: np.ndarray, b: np.ndarray) -> None:
    """Run `w -= b`."""
    w -= b


def _add_in_place(w: np.ndarray, b: np.ndarray) -> None:
    """Run `w += b`."""
    w += b


def _subtract_scalar(w: np.ndarray) -> None:
    """Run `w -= 0.5`, whose scalar steps by zero."""
    w -= HI


def _floats_with_nans(n: int) -> tuple:
    """Build normally distributed float64 values with a share NAN_TIMED_SHARE of them NaN, at random places."""
    rng = _rng(n)
    x = rng.standard_normal(n)
    x[rng.random(n) < NAN_TIMED_SHARE] = np.nan
    return (x,)


def _floats_and_near_one(n: int) -> tuple:
    """Build float64 values and as many factors within a millionth of one, so that `w *= b` keeps w's size."""
    rng = _rng(n)
    return rng.standard_normal(n), 1 + rng.standard_normal(n) * NEAR_ONE


def _decay(w: np.ndarray) -> None:
    """Run `w *= 0.999`, weight decay, whose scalar steps by zero."""
    w *= DECAY


def _divide_by_number(w: np.ndarray) -> None:
    """Run `w /= 1.001`."""
    w /= DIVISOR


def _multiply_out(w: np.ndarray, b: np.ndarray) -> None:
    """Run `np.multiply(w, b, out=w)`."""
    np.multiply(w, b, out=w)


def _divide_out(w: np.ndarray, b: np.ndarray) -> None:
    """Run `np.divide(w, b, out=w)`."""
    np.divide(w, b, out=w)


# The loops of the binding that take float64 and float32 adds and subtracts
# in place, where they are built: ARM64 and x86-64. Elsewhere the statements are
# timed as calls left to NumPy, and so they are below the fewest elements the
# loops take (INPLACE_MIN_N_F64 and INPLACE_MIN_N_F32 in hook_loop.c).
INPLACE_MIN_N_F64 = 131072
INPLACE_MIN_N_F32 = 65536
SUBTRACT_IN_PLACE_F64 = "subtract_inplace_f64" if HAS_INPLACE_LOOPS else None
ADD_IN_PLACE_F64 = "add_inplace_f64" if HAS_INPLACE_LOOPS else None
SUBTRACT_IN_PLACE_F32 = "subtract_inplace_f32" if HAS_INPLACE_LOOPS else None
ADD_IN_PLACE_F32 = "add_inplace_f32" if HAS_INPLACE_LOOPS else None
MULTIPLY_IN_PLACE_F64 = "multiply_inplace_f64" if HAS_INPLACE_LOOPS else None
DIVIDE_IN_PLACE_F64 = "divide_inplace_f64" if HAS_INPLACE_LOOPS else None
# The factor and the divisor of the in-place multiply and divide by a number,
# and how far from one the factors of the multiply by an array are: close
# enough to one that the values stay the same size however often a statement
# runs, and never become subnormal, which would time something else.
DECAY, DIVISOR, NEAR_ONE = 0.999, 1.001, 1e-6


# The loops of the binding that take float64 comparisons, where they are
# built: ARM64 only. Elsewhere the statements are timed as calls left to NumPy.
LESS_F64 = "less_f64" if ON_ARM64 else None
EQUAL_F64 = "equal_f64" if ON_ARM64 else None
# The counts of the binding that take a search of a short sorted array, on
# both architectures, and what they take when a statement's sorted array is
# as long as its element count: up to the element type's limit, which
# differs by architecture (docs/search-edges-design.md).
EDGES_F64 = "searchsorted_edges_f64"
EDGES_F32 = "searchsorted_edges_f32"
EDGES_I64 = "searchsorted_edges_i64"
SHORT_F64 = {"short_kernel": EDGES_F64, "short_max_n": SEARCH_EDGES_MAX_F64}
SHORT_F32 = {"short_kernel": EDGES_F32, "short_max_n": SEARCH_EDGES_MAX_F32}
SHORT_I64 = {"short_kernel": EDGES_I64, "short_max_n": SEARCH_EDGES_MAX_I64}
# The number the comparisons with a number compare with: the middle of the
# timed values' range, so that half the answers are True.
THRESHOLD = 0.0
# Element counts the comparisons are timed at: in the second-level cache, in
# the system cache, and beyond every cache. The issue that asked for them
# measured NumPy at these (docs/elementwise-arm64-findings.md).
COMPARE_SIZES = (65_536, 1_048_576, 16_777_216)


def _less_than_number(x: np.ndarray) -> np.ndarray:
    """Run `x < 0.0`."""
    return x < THRESHOLD


def _less(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Run `x < y`."""
    return x < y


def _equal(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Run `x == y`."""
    return x == y


# The binding's loop for float64 `x % c` with a number for c, where it is
# built: ARM64 and x86-64.
REMAINDER_F64 = "remainder_f64" if HAS_REMAINDER_LOOP else None
# Standard deviation of the timed dividends, as in docs/remainder-design.md:
# angles in degrees over several turns, coordinates with a fractional part.
REMAINDER_SPREAD = 1000.0
# The divisors of the timed remainders: an angle in degrees, which takes a
# division, and the fractional part, a power of two the loop multiplies by.
DEGREES, UNIT = 180.0, 1.0


def _spread_floats(n: int) -> tuple:
    """Build n normally distributed float64 values with a standard deviation of REMAINDER_SPREAD."""
    return (_rng(n).standard_normal(n) * REMAINDER_SPREAD,)


def _modulo_degrees(x: np.ndarray) -> np.ndarray:
    """Run `x % 180.0`."""
    return x % DEGREES


def _modulo_unit(x: np.ndarray) -> np.ndarray:
    """Run `x % 1.0`."""
    return x % UNIT


# The exact kernel of float64 `np.arctan2(y, x)`, on ARM64, and the clean-room
# inexact kernel on both ARM64 and x86-64 under install(inexact=True).
ATAN2_F64 = "atan2_f64" if ON_ARM64 else None
ATAN2_INEXACT_F64 = "atan2_inexact_f64" if HAS_ATAN2_INEXACT else None
COS_INEXACT_F64 = "cos_inexact_f64" if HAS_UNARY_INEXACT else None
SIN_INEXACT_F64 = "sin_inexact_f64" if HAS_UNARY_INEXACT else None
EXP_INEXACT_F64 = "exp_inexact_f64" if HAS_UNARY_INEXACT else None
CBRT_INEXACT_F64 = "cbrt_inexact_f64" if HAS_UNARY_INEXACT else None
TANH_INEXACT_F64 = "tanh_inexact_f64" if HAS_UNARY_INEXACT else None
LOG_INEXACT_F64 = "log_inexact_f64" if HAS_UNARY_INEXACT else None
LOG1P_INEXACT_F64 = "log1p_inexact_f64" if HAS_UNARY_INEXACT else None
TAN_INEXACT_F64 = "tan_inexact_f64" if HAS_UNARY_INEXACT else None
HYPOT_INEXACT_F64 = "hypot_inexact_f64" if HAS_UNARY_INEXACT else None
COS_INEXACT_F32 = "cos_inexact_f32" if HAS_UNARY_INEXACT else None
SIN_INEXACT_F32 = "sin_inexact_f32" if HAS_UNARY_INEXACT else None
EXP_INEXACT_F32 = "exp_inexact_f32" if HAS_UNARY_INEXACT else None
LOG_INEXACT_F32 = "log_inexact_f32" if HAS_UNARY_INEXACT else None
TANH_INEXACT_F32 = "tanh_inexact_f32" if HAS_UNARY_INEXACT else None
ARCTAN2_INEXACT_F32 = "arctan2_inexact_f32" if HAS_UNARY_INEXACT else None
ERF_INEXACT_F64 = "erf_inexact_f64" if HAS_SCIPY_INEXACT else None
ERFC_INEXACT_F64 = "erfc_inexact_f64" if HAS_SCIPY_INEXACT else None
EXPIT_INEXACT_F64 = "expit_inexact_f64" if HAS_SCIPY_INEXACT else None
ERF_INEXACT_F32 = "erf_inexact_f32" if HAS_SCIPY_INEXACT else None
ERFC_INEXACT_F32 = "erfc_inexact_f32" if HAS_SCIPY_INEXACT else None
EXPIT_INEXACT_F32 = "expit_inexact_f32" if HAS_SCIPY_INEXACT else None


def _scipy_erf(x: np.ndarray) -> np.ndarray:
    """Run `scipy.special.erf(x)`."""
    import scipy.special as sp

    return sp.erf(x)


def _scipy_erfc(x: np.ndarray) -> np.ndarray:
    """Run `scipy.special.erfc(x)`."""
    import scipy.special as sp

    return sp.erfc(x)


def _scipy_expit(x: np.ndarray) -> np.ndarray:
    """Run `scipy.special.expit(x)`."""
    import scipy.special as sp

    return sp.expit(x)


def _positive_f32(n: int) -> tuple[np.ndarray]:
    """Build positive float32 values in `[0.01, 100.0]` for timing `np.log`."""
    return (_rng(n).uniform(0.01, 100.0, n).astype(np.float32),)


def _log1p_floats(n: int) -> tuple[np.ndarray]:
    """Build finite float64 values in `[-0.5, 5.0]` for timing `np.log1p`."""
    return (_rng(n).uniform(-0.5, 5.0, n),)


def _two_f32(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build two standard normal float32 arrays for timing `np.arctan2`."""
    rng = _rng(n)
    return (rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32))
POW_INT_INEXACT_F64 = "pow_int_inexact_f64" if HAS_POWER_INEXACT else None
POW_INEXACT_F64 = "pow_inexact_f64" if HAS_POWER_INEXACT else None


def _positive_floats(n: int) -> tuple[np.ndarray]:
    """Build positive float64 values in `[0.05, 1.5]` for timing `x ** k` and `x ** 2.4`."""
    return (_rng(n).uniform(0.05, 1.5, n),)


def _pow_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build positive bases and fractional exponents matching astropy for timing `np.power(x, y)`."""
    rng = _rng(n)
    return (rng.uniform(0.01, 1103.0, n), rng.uniform(-2.5, 0.85, n))
FFT_INEXACT_C128 = "fft_inexact_c128" if HAS_FFT_INEXACT else None
IFFT_INEXACT_C128 = "ifft_inexact_c128" if HAS_FFT_INEXACT else None
RFFT_INEXACT_F64 = "rfft_inexact_f64" if HAS_FFT_INEXACT else None
IRFFT_INEXACT_C128 = "irfft_inexact_c128" if HAS_FFT_INEXACT else None
FFT_COLS_INEXACT_C128 = "fft_cols_inexact_c128" if HAS_FFT_INEXACT else None
FFT_SMOOTH_INEXACT_C128 = "fft_smooth_inexact_c128" if HAS_FFT_INEXACT else None
FFT_INEXACT_C64 = "fft_inexact_c64" if HAS_FFT_INEXACT else None
RFFT_INEXACT_F32 = "rfft_inexact_f32" if HAS_FFT_INEXACT else None
RFFT_COLS_INEXACT_F64 = "rfft_cols_inexact_f64" if HAS_FFT_INEXACT else None
IRFFT_COLS_INEXACT_C128 = "irfft_cols_inexact_c128" if HAS_FFT_INEXACT else None
FFT2_INEXACT_C128 = "fft2_inexact_c128" if HAS_FFT_INEXACT else None
IFFT2_INEXACT_C128 = "ifft2_inexact_c128" if HAS_FFT_INEXACT else None
RFFT2_INEXACT_F64 = "rfft2_inexact_f64" if HAS_FFT_INEXACT else None
IRFFT2_INEXACT_C128 = "irfft2_inexact_c128" if HAS_FFT_INEXACT else None
FFT2_INEXACT_C64 = "fft2_inexact_c64" if HAS_FFT_INEXACT else None
RFFT2_INEXACT_F32 = "rfft2_inexact_f32" if HAS_FFT_INEXACT else None
FFT_COLS_WIDTH = 8
# Row counts timed for cross-column `np.fft.fft(m, axis=0)`: at 131,072 rows by
# 8 columns the matrix holds 1,048,576 elements and stays within
# `HK_FFT_COLS_MAX_ROWS` (262,144).
FFT_COLS_SIZES = (16, 4096, 131072)
FFT_SMOOTH_SIZES = (60, 1000, 15000, 240000)
FFT2_SIZES = (64, 256, 1024)


def _complex128(n: int) -> tuple[np.ndarray]:
    """Return one random `complex128` array of length `n`."""
    rng = np.random.default_rng(SEED + n)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128),)


def _complex64(n: int) -> tuple[np.ndarray]:
    """Return one random `complex64` array of length `n`.

    Args:
        n: Array length.

    Returns:
        1-tuple containing the contiguous `complex64` array.
    """
    rng = np.random.default_rng(SEED + n)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64),)


def _fft_cols_c128(n: int) -> tuple[np.ndarray]:
    """Return a `(n, FFT_COLS_WIDTH)` `complex128` matrix for `axis=0` FFT timing.

    Args:
        n: Number of rows (transform length along `axis=0`).

    Returns:
        1-tuple containing the C-contiguous `complex128` matrix.
    """
    rng = np.random.default_rng(SEED + n)
    return ((rng.standard_normal((n, FFT_COLS_WIDTH)) + 1j * rng.standard_normal((n, FFT_COLS_WIDTH))).astype(np.complex128),)


def _rfft_spectrum(n: int) -> tuple[np.ndarray]:
    """Return one Hermitian `complex128` half-spectrum of length `n // 2 + 1` for `np.fft.irfft`."""
    rng = np.random.default_rng(SEED + n)
    return (np.fft.rfft(rng.standard_normal(n)),)


def _rfft_cols_f64(n: int) -> tuple[np.ndarray]:
    """Return an `(n, FFT_COLS_WIDTH)` `float64` matrix for `axis=0` `rfft` timing."""
    rng = np.random.default_rng(SEED + n)
    return (rng.standard_normal((n, FFT_COLS_WIDTH)),)


def _irfft_cols_c128(n: int) -> tuple[np.ndarray]:
    """Return an `(n // 2 + 1, FFT_COLS_WIDTH)` `complex128` half-spectrum for `axis=0` `irfft` timing."""
    rng = np.random.default_rng(SEED + n)
    return (np.fft.rfft(rng.standard_normal((n, FFT_COLS_WIDTH)), axis=0),)


def _fft2_mat(dtype: type, n: int) -> tuple[np.ndarray]:
    """Return an `(n, n)` matrix of `dtype` for 2D FFT timing."""
    rng = np.random.default_rng(SEED + n)
    if np.issubdtype(dtype, np.complexfloating):
        return ((rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(dtype),)
    return (rng.standard_normal((n, n)).astype(dtype),)


def _irfft2_spec(n: int) -> tuple[np.ndarray]:
    """Return an `(n, n // 2 + 1)` `complex128` half-spectrum for `np.fft.irfft2` timing."""
    rng = np.random.default_rng(SEED + n)
    return (np.fft.rfft2(rng.standard_normal((n, n))),)


def _gradients(n: int) -> tuple:
    """Build n pairs of gradients of an 8-bit image scaled to [0, 1], as skimage's hog takes the angle of."""
    rng = _rng(n)
    return (rng.integers(-255, 256, n) / 255.0, rng.integers(-255, 256, n) / 255.0)


# Columns of the particle matrix in a particle filter: x, y, and two velocities.
PARTICLE_COLUMNS = 4


def _particle_columns(n: int) -> tuple:
    """Build the second and first columns of an n by PARTICLE_COLUMNS float64 matrix, each a step of 32 bytes."""
    m = _rng(n).standard_normal((n, PARTICLE_COLUMNS))
    return m[:, 1], m[:, 0]


def _set_element(x: np.ndarray) -> None:
    """Run `x[3] = 1.0`."""
    x[3] = 1.0


# The kinds of index of the timed scatters: every position once, in order,
# or shuffled, as a table is filled through a permutation.
IN_ORDER, SHUFFLED = "in order", "shuffled"


def _scatter(dtype: type, order: str, n: int, last: int | None = None) -> tuple:
    """Build a target of n elements, an np.intp index of every position once, and n values.

    Args:
        dtype: Element type of the target and the values.
        order: IN_ORDER or SHUFFLED.
        n: Element count.
        last: A position to put last in the index instead of the one there,
            or None. -1 makes the call one the binding leaves to NumPy only
            after reading the whole index.

    Returns:
        (x, idx, v).
    """
    rng = _rng(n)
    index = np.arange(n, dtype=np.intp) if order == IN_ORDER else rng.permutation(n).astype(np.intp)
    if last is not None:
        index[-1] = last
    return (np.zeros(n, dtype), index, rng.standard_normal(n).astype(dtype))


def _assign_at(x: np.ndarray, index: np.ndarray, v: object) -> None:
    """Run `x[index] = v`. Running it twice changes nothing more."""
    x[index] = v


def _fill_at(x: np.ndarray, index: np.ndarray, v: np.ndarray) -> None:
    """Run `x[index] = 1.0`, ignoring the values built for it."""
    x[index] = 1.0


def _put(x: np.ndarray, index: np.ndarray, v: np.ndarray) -> None:
    """Run `np.put(x, index, v)`. Running it twice changes nothing more."""
    np.put(x, index, v)


# The sizes of the calls of issue 278, from a program that draws a football
# team's lineup, with 1,024 and 1,048,576 elements beside each: np.nanargmax
# on 2 float64, np.mean on 10, np.flatnonzero on a mask of 24, np.ix_ of a
# list of 17 (and one of IX_COLUMNS).
NANARGMAX_SIZES = (2, 1024, 1_048_576)
MEAN_SIZES = (10, 1024, 1_048_576)
FLATNONZERO_SIZES = (24, 1024, 1_048_576)
IX_SIZES = (17, 1024, 1_048_576)
IX_COLUMNS = 11


def _floats_with_nan(n: int) -> tuple:
    """Build normally distributed float64 with a NaN in the middle: np.nanargmax's call left to NumPy."""
    (x,) = _floats(np.float64, n)
    x[n // 2] = np.nan
    return (x,)


def _ix_lists(n: int) -> tuple:
    """Build the arguments of the timed np.ix_: a list of `n` Python ints and one of IX_COLUMNS."""
    return (list(range(n)), list(range(IX_COLUMNS)))


# Fewest elements for which `rng.standard_normal`, `rng.normal`, `rng.uniform`,
# `rng.standard_exponential`, `rng.exponential`, and `rng.random` take their fused
# 4-way PCG64 loops (hook_random.c).
STANDARD_NORMAL_MIN_N = 256
NORMAL_MIN_N = 256
UNIFORM_MIN_N = 256
STANDARD_EXPONENTIAL_MIN_N = 256
EXPONENTIAL_MIN_N = 256
RANDOM_MIN_N = 256
# The same for `np.random.random_sample` and `np.random.standard_normal`, which
# `np.random.rand` and `np.random.randn` call, on MT19937.
LEGACY_RANDOM_SAMPLE_MIN_N = 256
LEGACY_STANDARD_NORMAL_MIN_N = 256


# Length of the array `rng.choice` is timed on.
CHOICE_ITEMS = 1000


def _rng_size(n: int) -> tuple[np.random.Generator, int]:
    """Return a seeded PCG64 Generator and 1D element count for timing a `Generator` method."""
    return (np.random.default_rng(SEED), n)


def _rng_matrix(n: int) -> tuple[np.random.Generator, tuple[int, int]]:
    """Return a seeded PCG64 Generator and `(n // 4, 4)` shape for timing a `Generator` method."""
    return (np.random.default_rng(SEED), (max(1, n // 4), 4))


def _legacy_size(n: int) -> tuple[np.random.RandomState, int]:
    """Build the arguments of a one-dimensional draw from the legacy `RandomState`.

    Args:
        n: Element count.

    Returns:
        A seeded `RandomState`, and `n`.
    """
    return (np.random.RandomState(SEED), n)


def _legacy_matrix(n: int) -> tuple[np.random.RandomState, tuple[int, int]]:
    """Build the arguments of a two-dimensional draw from the legacy `RandomState`.

    Args:
        n: Element count.

    Returns:
        A seeded `RandomState`, and the shape `(n // 4, 4)`.
    """
    return (np.random.RandomState(SEED), (max(1, n // 4), 4))


def _rng_highs(n: int) -> tuple[np.random.Generator, np.ndarray]:
    """Build the arguments of `Generator.integers` with an array of bounds, which goes to NumPy.

    Args:
        n: Element count.

    Returns:
        A seeded PCG64 Generator and `n` open upper bounds from 1 to CHOICE_ITEMS.
    """
    return (np.random.default_rng(SEED), np.arange(n) % CHOICE_ITEMS + 1)


def _rng_choice(n: int) -> tuple[np.random.Generator, np.ndarray, int]:
    """Build the arguments of `Generator.choice` from an array.

    Args:
        n: Element count.

    Returns:
        A seeded PCG64 Generator, CHOICE_ITEMS numbers to choose from, and `n`.
    """
    return (np.random.default_rng(SEED), np.arange(CHOICE_ITEMS, dtype=np.float64), n)


def _ix_mask_list(n: int) -> tuple:
    """Build the arguments of np.ix_ left to NumPy: a list of `n` bools, a mask, and a list of IX_COLUMNS ints."""
    return ((_rng(n).random(n) < HALF).tolist(), list(range(IX_COLUMNS)))


# Statements a kernel takes: at least one per installed kernel.
TAKEN: tuple[Timed, ...] = (
    Timed("argmax", "np.argmax(x)", "float32", partial(_floats, np.float32), np.argmax, "argmax_f32"),
    Timed("argmax", "x.argmax()", "float32", partial(_floats, np.float32), lambda x: x.argmax(), "argmax_f32"),
    Timed("argmax", "np.argmax(x)", "float64", partial(_floats, np.float64), np.argmax, "argmax_f64"),
    Timed("argmin", "np.argmin(x)", "float32", partial(_floats, np.float32), np.argmin, "argmin_f32"),
    Timed("argmin", "np.argmin(x)", "float64", partial(_floats, np.float64), np.argmin, "argmin_f64"),
    Timed("clip", "np.clip(x, -0.5, 0.5)", "float32", partial(_floats, np.float32), lambda x: np.clip(x, LO, HI), "clip_f32"),
    Timed("clip", "np.clip(x, -0.5, 0.5)", "float64", partial(_floats, np.float64), lambda x: np.clip(x, LO, HI), "clip_f64"),
    Timed("clip", "np.clip(x, 0, 1)", "float64", partial(_floats, np.float64), lambda x: np.clip(x, 0, 1), "clip_f64"),
    Timed("clip", "x.clip(-0.5, 0.5)", "float32", partial(_floats, np.float32), lambda x: x.clip(LO, HI), "clip_f32"),
    Timed("clip", "np.clip(x, -0.5, 0.5, out=x)", "float64", partial(_floats, np.float64), _clip_in_place, "clip_f64"),
    Timed("clip", "x.clip(-0.5, 0.5, out=x)", "float32", partial(_floats, np.float32), _clip_method_in_place, "clip_f32"),
    Timed("clip", "np.clip(x, 2, 7)", "int64", partial(_ints, np.int64), lambda x: np.clip(x, INT_LO, INT_HI),
          "clip_i64", max_n=CLIP_I64_MAX_N),
    Timed("clip", "x.clip(2, 7)", "int64", partial(_ints, np.int64), lambda x: x.clip(INT_LO, INT_HI), "clip_i64",
          max_n=CLIP_I64_MAX_N),
    Timed("round", "np.round(x, 2)", "float64", partial(_floats, np.float64), lambda x: np.round(x, DECIMALS),
          "round_f64", max_n=ROUND_F64_MAX_N),
    Timed("round", "x.round(2)", "float64", partial(_floats, np.float64), lambda x: x.round(DECIMALS), "round_f64",
          max_n=ROUND_F64_MAX_N),
    Timed("round", "np.round(x)", "float64", partial(_floats, np.float64), np.round, "round_f64",
          max_n=ROUND_F64_MAX_N),
    Timed("round", "np.around(x, 1)", "one np.float64", partial(_one_float, np.float64), lambda x: np.around(x, 1),
          "round_f64", sizes=ONE_NUMBER),
    Timed("round", "np.around(x, 1)", "zero-dimensional float64", partial(_one_float, np.array), lambda x: np.around(x, 1),
          "round_f64", sizes=ONE_NUMBER),
    Timed("inplace", "w -= b", "float64", _two_floats, _subtract_in_place, SUBTRACT_IN_PLACE_F64,
          min_n=INPLACE_MIN_N_F64),
    Timed("inplace", "w += b", "float64", _two_floats, _add_in_place, ADD_IN_PLACE_F64, min_n=INPLACE_MIN_N_F64),
    Timed("inplace", "w -= b", "float32", _two_float32s, _subtract_in_place, SUBTRACT_IN_PLACE_F32,
          min_n=INPLACE_MIN_N_F32),
    Timed("inplace", "w += b", "float32", _two_float32s, _add_in_place, ADD_IN_PLACE_F32, min_n=INPLACE_MIN_N_F32),
    Timed("inplace", "w *= 0.999", "float64", partial(_floats, np.float64), _decay, MULTIPLY_IN_PLACE_F64,
          min_n=INPLACE_MIN_N_F64),
    Timed("inplace", "np.multiply(w, b, out=w)", "float64", _floats_and_near_one, _multiply_out,
          MULTIPLY_IN_PLACE_F64, min_n=INPLACE_MIN_N_F64),
    Timed("inplace", "w /= 1.001", "float64", partial(_floats, np.float64), _divide_by_number, DIVIDE_IN_PLACE_F64,
          min_n=INPLACE_MIN_N_F64),
    Timed("inplace", "np.divide(w, b, out=w)", "float64", _floats_and_near_one, _divide_out, DIVIDE_IN_PLACE_F64,
          min_n=INPLACE_MIN_N_F64),
    Timed("compare", "x < 0.0", "float64", partial(_floats, np.float64), _less_than_number, LESS_F64,
          sizes=COMPARE_SIZES),
    Timed("compare", "x < y", "float64", _two_floats, _less, LESS_F64, sizes=COMPARE_SIZES),
    Timed("compare", "x == y", "float64", _two_floats, _equal, EQUAL_F64, sizes=COMPARE_SIZES),
    Timed("remainder", "x % 180.0", "float64", _spread_floats, _modulo_degrees, REMAINDER_F64),
    Timed("remainder", "x % 1.0", "float64", _spread_floats, _modulo_unit, REMAINDER_F64),
    Timed("arctan2", "np.arctan2(y, x)", "float64", _two_floats, np.arctan2, ATAN2_F64),
    Timed("arctan2", "np.arctan2(y, x)", "float64, image gradients", _gradients, np.arctan2, ATAN2_F64),
    Timed("arctan2", "np.arctan2(m[:, 1], m[:, 0])", "float64, columns of a matrix", _particle_columns, np.arctan2,
          ATAN2_F64),
    Timed("arctan2", "np.arctan2(y, x)", "float64", _two_floats, np.arctan2, ATAN2_INEXACT_F64, inexact=True),
    Timed("arctan2", "np.arctan2(y, x)", "float64, image gradients", _gradients, np.arctan2, ATAN2_INEXACT_F64,
          inexact=True),
    Timed("arctan2", "np.arctan2(m[:, 1], m[:, 0])", "float64, columns of a matrix", _particle_columns, np.arctan2,
          ATAN2_INEXACT_F64, inexact=True),
    Timed("cos", "np.cos(x)", "float64", partial(_floats, np.float64), np.cos, COS_INEXACT_F64, inexact=True),
    Timed("sin", "np.sin(x)", "float64", partial(_floats, np.float64), np.sin, SIN_INEXACT_F64, inexact=True),
    Timed("exp", "np.exp(x)", "float64", partial(_floats, np.float64), np.exp, EXP_INEXACT_F64, inexact=True),
    Timed("cbrt", "np.cbrt(x)", "float64", partial(_floats, np.float64), np.cbrt, CBRT_INEXACT_F64, inexact=True),
    Timed("tanh", "np.tanh(x)", "float64", partial(_floats, np.float64), np.tanh, TANH_INEXACT_F64, inexact=True),
    Timed("log", "np.log(x)", "float64", _positive_floats, np.log, LOG_INEXACT_F64, inexact=True),
    Timed("log1p", "np.log1p(x)", "float64", _log1p_floats, np.log1p, LOG1P_INEXACT_F64, inexact=True),
    Timed("tan", "np.tan(x)", "float64", partial(_floats, np.float64), np.tan, TAN_INEXACT_F64, inexact=True),
    Timed("hypot", "np.hypot(x, y)", "float64", _two_floats, np.hypot, HYPOT_INEXACT_F64, inexact=True),
    Timed("cos", "np.cos(x)", "float32", partial(_floats, np.float32), np.cos, COS_INEXACT_F32, inexact=True),
    Timed("sin", "np.sin(x)", "float32", partial(_floats, np.float32), np.sin, SIN_INEXACT_F32, inexact=True),
    Timed("exp", "np.exp(x)", "float32", partial(_floats, np.float32), np.exp, EXP_INEXACT_F32, inexact=True),
    Timed("log", "np.log(x)", "float32", _positive_f32, np.log, LOG_INEXACT_F32, inexact=True),
    Timed("tanh", "np.tanh(x)", "float32", partial(_floats, np.float32), np.tanh, TANH_INEXACT_F32, inexact=True),
    Timed("erf", "scipy.special.erf(x)", "float64", partial(_floats, np.float64), _scipy_erf, ERF_INEXACT_F64,
          inexact=True),
    Timed("erfc", "scipy.special.erfc(x)", "float64", partial(_floats, np.float64), _scipy_erfc, ERFC_INEXACT_F64,
          inexact=True),
    Timed("expit", "scipy.special.expit(x)", "float64", partial(_floats, np.float64), _scipy_expit, EXPIT_INEXACT_F64,
          inexact=True),
    Timed("erf", "scipy.special.erf(x)", "float32", partial(_floats, np.float32), _scipy_erf, ERF_INEXACT_F32,
          inexact=True),
    Timed("erfc", "scipy.special.erfc(x)", "float32", partial(_floats, np.float32), _scipy_erfc, ERFC_INEXACT_F32,
          inexact=True),
    Timed("expit", "scipy.special.expit(x)", "float32", partial(_floats, np.float32), _scipy_expit, EXPIT_INEXACT_F32,
          inexact=True),
    Timed("arctan2", "np.arctan2(y, x)", "float32", _two_f32, np.arctan2, ARCTAN2_INEXACT_F32, inexact=True),
    Timed("power", "x ** 3", "float64", _positive_floats, lambda x: x**3, POW_INT_INEXACT_F64, inexact=True),
    Timed("power", "x ** 7", "float64", _positive_floats, lambda x: x**7, POW_INT_INEXACT_F64, inexact=True),
    Timed("power", "x ** 2.4", "float64", _positive_floats, lambda x: x**2.4, POW_INEXACT_F64, inexact=True),
    Timed("power", "np.power(x, y)", "float64", _pow_pair, np.power, POW_INEXACT_F64, inexact=True),
    Timed("fft", "np.fft.fft(x)", "complex128", _complex128, np.fft.fft, FFT_INEXACT_C128, inexact=True),
    Timed("fft", "np.fft.fft(m, axis=0)", f"complex128, {FFT_COLS_WIDTH} columns", _fft_cols_c128,
          lambda m: np.fft.fft(m, axis=0), FFT_COLS_INEXACT_C128, sizes=FFT_COLS_SIZES, inexact=True),
    Timed("fft", "np.fft.fft(x)", "complex128, smooth 2-3-5", _complex128, np.fft.fft,
          FFT_SMOOTH_INEXACT_C128, sizes=FFT_SMOOTH_SIZES, inexact=True),
    Timed("fft", "np.fft.fft(x)", "complex64", _complex64, np.fft.fft, FFT_INEXACT_C64, inexact=True),
    Timed("ifft", "np.fft.ifft(x)", "complex128", _complex128, np.fft.ifft, IFFT_INEXACT_C128, inexact=True),
    Timed("rfft", "np.fft.rfft(x)", "float64", partial(_floats, np.float64), np.fft.rfft, RFFT_INEXACT_F64,
          inexact=True),
    Timed("rfft", "np.fft.rfft(x)", "float32", partial(_floats, np.float32), np.fft.rfft, RFFT_INEXACT_F32,
          inexact=True),
    Timed("irfft", "np.fft.irfft(x)", "complex128", _rfft_spectrum, np.fft.irfft, IRFFT_INEXACT_C128, inexact=True),
    Timed("rfft", "np.fft.rfft(m, axis=0)", f"float64, {FFT_COLS_WIDTH} columns", _rfft_cols_f64,
          lambda m: np.fft.rfft(m, axis=0), RFFT_COLS_INEXACT_F64, sizes=FFT_COLS_SIZES, inexact=True),
    Timed("irfft", "np.fft.irfft(m, axis=0)", f"complex128, {FFT_COLS_WIDTH} columns", _irfft_cols_c128,
          lambda m: np.fft.irfft(m, axis=0), IRFFT_COLS_INEXACT_C128, sizes=FFT_COLS_SIZES, inexact=True),
    Timed("fft2", "np.fft.fft2(m)", "complex128", partial(_fft2_mat, np.complex128), np.fft.fft2,
          FFT2_INEXACT_C128, sizes=FFT2_SIZES, inexact=True),
    Timed("ifft2", "np.fft.ifft2(m)", "complex128", partial(_fft2_mat, np.complex128), np.fft.ifft2,
          IFFT2_INEXACT_C128, sizes=FFT2_SIZES, inexact=True),
    Timed("rfft2", "np.fft.rfft2(m)", "float64", partial(_fft2_mat, np.float64), np.fft.rfft2,
          RFFT2_INEXACT_F64, sizes=FFT2_SIZES, inexact=True),
    Timed("irfft2", "np.fft.irfft2(m)", "complex128", _irfft2_spec, np.fft.irfft2,
          IRFFT2_INEXACT_C128, sizes=FFT2_SIZES, inexact=True),
    Timed("fft2", "np.fft.fft2(m)", "complex64", partial(_fft2_mat, np.complex64), np.fft.fft2,
          FFT2_INEXACT_C64, sizes=FFT2_SIZES, inexact=True),
    Timed("rfft2", "np.fft.rfft2(m)", "float32", partial(_fft2_mat, np.float32), np.fft.rfft2,
          RFFT2_INEXACT_F32, sizes=FFT2_SIZES, inexact=True),
    Timed("median", "np.median(x)", "float64", partial(_floats, np.float64), np.median, "median_f64"),
    Timed("median", "np.median(x)", "float32", partial(_floats, np.float32), np.median, "median_f32"),
    Timed("nanargmax", "np.nanargmax(x)", "float64", partial(_floats, np.float64), np.nanargmax, "nanargmax_f64",
          sizes=NANARGMAX_SIZES),
    Timed("mean", "np.mean(x)", "float64", partial(_floats, np.float64), np.mean, "mean_f64", sizes=MEAN_SIZES),
    Timed("mean", "np.mean(x)", "float32", partial(_floats, np.float32), np.mean, "mean_f32", sizes=MEAN_SIZES),
    Timed("sum", "np.sum(m, axis=0)", "float64, 64 cols", lambda n: np.random.default_rng(0).standard_normal((max(1, n // 64), 64)),
          lambda m: np.sum(m, axis=0), "sum_rows_f64", sizes=MEAN_SIZES),
    Timed("sum", "np.sum(m, axis=-1)", "float64, 64 cols", lambda n: np.random.default_rng(0).standard_normal((max(1, n // 64), 64)),
          lambda m: np.sum(m, axis=-1), "sum_rows_f64", sizes=MEAN_SIZES),
    Timed("var", "np.var(m, axis=0)", "float64, 64 cols", lambda n: np.random.default_rng(0).standard_normal((max(1, n // 64), 64)),
          lambda m: np.var(m, axis=0), "var_f64", sizes=MEAN_SIZES),
    Timed("std", "np.std(m, axis=0)", "float64, 64 cols", lambda n: np.random.default_rng(0).standard_normal((max(1, n // 64), 64)),
          lambda m: np.std(m, axis=0), "std_f64", sizes=MEAN_SIZES),
    Timed("flatnonzero", "np.flatnonzero(m)", "bool, half True", partial(_mask, HALF), np.flatnonzero,
          "flatnonzero_bool", sizes=FLATNONZERO_SIZES),
    Timed("ix_", "np.ix_(rows, cols)", f"lists of n and {IX_COLUMNS} Python ints", _ix_lists, np.ix_, "ix_i64",
          sizes=IX_SIZES),
    Timed("standard_normal", "rng.standard_normal(n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.standard_normal(size), "standard_normal_f64", min_n=STANDARD_NORMAL_MIN_N),
    Timed("standard_normal", "rng.standard_normal((n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.standard_normal(shape), "standard_normal_f64", min_n=STANDARD_NORMAL_MIN_N),
    Timed("standard_normal", "rng.standard_normal(n, dtype=float32)", "float32, PCG64",
          _rng_size, lambda rng, size: rng.standard_normal(size, dtype=np.float32), "standard_normal_f32",
          min_n=STANDARD_NORMAL_MIN_N),
    Timed("standard_normal", "rng.standard_normal((n // 4, 4), dtype=float32)", "float32, PCG64",
          _rng_matrix, lambda rng, shape: rng.standard_normal(shape, dtype=np.float32), "standard_normal_f32",
          min_n=STANDARD_NORMAL_MIN_N),
    Timed("normal", "rng.normal(1.5, 2.5, size=n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.normal(1.5, 2.5, size=size), "normal_f64", min_n=NORMAL_MIN_N),
    Timed("normal", "rng.normal(1.5, 2.5, size=(n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.normal(1.5, 2.5, size=shape), "normal_f64", min_n=NORMAL_MIN_N),
    Timed("random", "rng.random(n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.random(size), "random_f64", min_n=RANDOM_MIN_N),
    Timed("random", "rng.random((n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.random(shape), "random_f64", min_n=RANDOM_MIN_N),
    Timed("random", "rng.random(n, dtype=float32)", "float32, PCG64",
          _rng_size, lambda rng, size: rng.random(size, dtype=np.float32), "random_f32", min_n=RANDOM_MIN_N),
    Timed("random", "rng.random((n // 4, 4), dtype=float32)", "float32, PCG64",
          _rng_matrix, lambda rng, shape: rng.random(shape, dtype=np.float32), "random_f32", min_n=RANDOM_MIN_N),
    Timed("uniform", "rng.uniform(-1.5, 2.5, size=n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.uniform(-1.5, 2.5, size=size), "uniform_f64", min_n=UNIFORM_MIN_N),
    Timed("uniform", "rng.uniform(-1.5, 2.5, size=(n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.uniform(-1.5, 2.5, size=shape), "uniform_f64", min_n=UNIFORM_MIN_N),
    Timed("standard_exponential", "rng.standard_exponential(n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.standard_exponential(size), "standard_exponential_f64",
          min_n=STANDARD_EXPONENTIAL_MIN_N),
    Timed("standard_exponential", "rng.standard_exponential((n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.standard_exponential(shape), "standard_exponential_f64",
          min_n=STANDARD_EXPONENTIAL_MIN_N),
    Timed("standard_exponential", "rng.standard_exponential(n, dtype=float32)", "float32, PCG64",
          _rng_size, lambda rng, size: rng.standard_exponential(size, dtype=np.float32), "standard_exponential_f32",
          min_n=STANDARD_EXPONENTIAL_MIN_N),
    Timed("standard_exponential", "rng.standard_exponential((n // 4, 4), dtype=float32)", "float32, PCG64",
          _rng_matrix, lambda rng, shape: rng.standard_exponential(shape, dtype=np.float32),
          "standard_exponential_f32", min_n=STANDARD_EXPONENTIAL_MIN_N),
    Timed("exponential", "rng.exponential(2.5, size=n)", "float64, PCG64",
          _rng_size, lambda rng, size: rng.exponential(2.5, size=size), "exponential_f64", min_n=EXPONENTIAL_MIN_N),
    Timed("exponential", "rng.exponential(2.5, size=(n // 4, 4))", "float64, PCG64",
          _rng_matrix, lambda rng, shape: rng.exponential(2.5, size=shape), "exponential_f64",
          min_n=EXPONENTIAL_MIN_N),
    Timed("integers", "rng.integers(0, 10, size=n)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 10, size=size), "integers_i64"),
    Timed("integers", "rng.integers(0, 10**9, size=n)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 10**9, size=size), "integers_i64"),
    Timed("integers", "rng.integers(0, 10**12, size=n)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 10**12, size=size), "integers_i64"),
    Timed("integers", "rng.integers(2**64, size=n, dtype=uint64)", "uint64, PCG64",
          _rng_size, lambda rng, size: rng.integers(2**64, size=size, dtype=np.uint64), "integers_u64"),
    Timed("integers", "rng.integers(0, 10, size=n, dtype=int32)", "int32, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 10, size=size, dtype=np.int32), "integers_i32"),
    Timed("integers", "rng.integers(2**32, size=n, dtype=uint32)", "uint32, PCG64",
          _rng_size, lambda rng, size: rng.integers(2**32, size=size, dtype=np.uint32), "integers_u32"),
    Timed("integers", "rng.integers(0, 1000, size=n, dtype=int16)", "int16, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 1000, size=size, dtype=np.int16), "integers_i16"),
    Timed("integers", "rng.integers(0, 1000, size=n, dtype=uint16)", "uint16, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 1000, size=size, dtype=np.uint16), "integers_u16"),
    Timed("integers", "rng.integers(-5, 5, size=n, dtype=int8)", "int8, PCG64",
          _rng_size, lambda rng, size: rng.integers(-5, 5, size=size, dtype=np.int8), "integers_i8"),
    Timed("integers", "rng.integers(0, 256, size=n, dtype=uint8)", "uint8, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 256, size=size, dtype=np.uint8), "integers_u8"),
    Timed("integers", "rng.integers(0, 2, size=n, dtype=bool)", "bool, PCG64",
          _rng_size, lambda rng, size: rng.integers(0, 2, size=size, dtype=np.bool_), "integers_bool"),
    Timed("integers", "rng.integers(10)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.integers(10), "integers_i64", sizes=(1,)),
    Timed("integers", "rng.choice(1000, size=n)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.choice(CHOICE_ITEMS, size=size), "integers_i64"),
    Timed("integers", "rng.choice(items, size=n)", "1,000 float64 items, PCG64",
          _rng_choice, lambda rng, items, size: rng.choice(items, size=size), "integers_i64"),
    Timed("legacy_random_sample", "np.random.rand(n)", "float64, MT19937",
          _legacy_size, lambda rs, size: rs.rand(size), "legacy_random_sample_f64", min_n=LEGACY_RANDOM_SAMPLE_MIN_N),
    Timed("legacy_random_sample", "np.random.random((n // 4, 4))", "float64, MT19937",
          _legacy_matrix, lambda rs, shape: rs.random(shape), "legacy_random_sample_f64",
          min_n=LEGACY_RANDOM_SAMPLE_MIN_N),
    Timed("legacy_standard_normal", "np.random.randn(n)", "float64, MT19937",
          _legacy_size, lambda rs, size: rs.randn(size), "legacy_standard_normal_f64",
          min_n=LEGACY_STANDARD_NORMAL_MIN_N),
    Timed("legacy_standard_normal", "np.random.standard_normal((n // 4, 4))", "float64, MT19937",
          _legacy_matrix, lambda rs, shape: rs.standard_normal(shape), "legacy_standard_normal_f64",
          min_n=LEGACY_STANDARD_NORMAL_MIN_N),
    Timed("nanmean", "np.nanmean(x)", "float64, 10% NaN", _floats_with_nans, np.nanmean, "nanmean_f64"),
    Timed("nanvar", "np.nanvar(x)", "float64, 10% NaN", _floats_with_nans, np.nanvar, "nanvar_f64"),
    Timed("nanvar", "np.nanstd(x)", "float64, 10% NaN", _floats_with_nans, np.nanstd, "nanvar_f64"),
    Timed("nanvar", "np.nanstd(x, ddof=1)", "float64, 10% NaN", _floats_with_nans,
          lambda x: np.nanstd(x, ddof=1), "nanvar_f64"),
    Timed("quantile", "np.quantile(x, deciles)", "float64", partial(_floats, np.float64),
          lambda x: np.quantile(x, DECILES), "quantile_f64"),
    Timed("quantile", "np.quantile(x, deciles)", "float32", partial(_floats, np.float32),
          lambda x: np.quantile(x, DECILES), "quantile_f32"),
    Timed("percentile", "np.percentile(x, 50)", "float64", partial(_floats, np.float64),
          lambda x: np.percentile(x, MIDDLE_PERCENT), "percentile_f64"),
    Timed("percentile", "np.percentile(x, 50)", "float32", partial(_floats, np.float32),
          lambda x: np.percentile(x, MIDDLE_PERCENT), "percentile_f32"),
    Timed("compress", "x[mask]", "float32, half selected", partial(_masked, np.float32, HALF), lambda x, m: x[m], "compress_f32"),
    Timed("compress", "x[mask]", "float64, half selected", partial(_masked, np.float64, HALF), lambda x, m: x[m], "compress_f64"),
    Timed("compress", "x[mask]", "float64, few selected", partial(_masked, np.float64, FEW), lambda x, m: x[m], "compress_f64"),
    Timed("compress", "x[mask]", "int64, half selected", partial(_masked, np.int64, HALF), lambda x, m: x[m], "compress_f64"),
    Timed("compress", "x[mask]", "int32, half selected", partial(_masked, np.int32, HALF), lambda x, m: x[m], "compress_f32"),
    Timed("compress", "x[mask]", "int32, few selected", partial(_masked, np.int32, FEW), lambda x, m: x[m], "compress_f32"),
    Timed("compress", "x[mask]", "uint8, half selected", partial(_masked_bytes, np.uint8, HALF), lambda x, m: x[m], "compress_u8"),
    Timed("compress", "x[mask]", "uint8, few selected", partial(_masked_bytes, np.uint8, FEW), lambda x, m: x[m], "compress_u8"),
    Timed("compress", "x[mask]", "bool, half selected", partial(_masked_bytes, np.bool_, HALF), lambda x, m: x[m], "compress_u8"),
    Timed("compress", "x[mask]", "int16, half selected", partial(_masked, np.int16, HALF), lambda x, m: x[m], "compress_i16"),
    Timed("compress", "x[mask]", "int16, few selected", partial(_masked, np.int16, FEW), lambda x, m: x[m], "compress_i16"),
    Timed("maskfill", "x[mask] = 0.0", "float64, half selected", partial(_masked, np.float64, HALF), partial(_assign, 0.0), "maskfill_f64"),
    Timed("maskfill", "x[mask] = 0.0", "float32, half selected", partial(_masked, np.float32, HALF), partial(_assign, 0.0), "maskfill_f32"),
    Timed("maskfill", "x[mask] = 0.0", "float32, few selected", partial(_masked, np.float32, FEW), partial(_assign, 0.0), "maskfill_f32"),
    Timed("maskfill", "x[mask] = 0", "int32, half selected", partial(_masked, np.int32, HALF), partial(_assign, 0), "maskfill_f32"),
    Timed("maskfill", "x[mask] = 0", "int64, half selected", partial(_masked, np.int64, HALF), partial(_assign, 0), "maskfill_f64"),
    Timed("compress", "np.compress(mask, x)", "float64, half selected", partial(_masked, np.float64, HALF), _compress, "compress_f64"),
    Timed("compress", "np.extract(mask, x)", "float64, half selected", partial(_masked, np.float64, HALF), _extract, "compress_f64"),
    Timed("maskfill", "x[mask] = 0.0", "float64, few selected", partial(_masked, np.float64, FEW), partial(_assign, 0.0), "maskfill_f64"),
    Timed("maskfill", "x[mask] = 0.0", "float64, two-dimensional, half selected", partial(_masked_rows, np.float64, HALF), partial(_assign, 0.0), "maskfill_f64"),
    Timed("compress", "x[mask]", "float64, two-dimensional, half selected", partial(_masked_rows, np.float64, HALF), lambda x, m: x[m], "compress_f64"),
    Timed("maskfill", "np.putmask(x, mask, 0.0)", "float64, half selected", partial(_masked, np.float64, HALF), partial(_putmask, 0.0), "maskfill_f64"),
    Timed("maskfill", "np.copyto(x, 0.0, where=mask)", "float64, half selected", partial(_masked, np.float64, HALF), partial(_copyto, 0.0), "maskfill_f64"),
    Timed("scatter", "x[idx] = v", "float64, idx in order", partial(_scatter, np.float64, IN_ORDER), _assign_at, "scatter_f64"),
    Timed("scatter", "x[idx] = v", "float64, idx shuffled", partial(_scatter, np.float64, SHUFFLED), _assign_at, "scatter_f64"),
    Timed("scatter", "x[idx] = 1.0", "float64, idx in order", partial(_scatter, np.float64, IN_ORDER), _fill_at, "scatter_f64"),
    Timed("scatter", "np.put(x, idx, v)", "float64, idx in order", partial(_scatter, np.float64, IN_ORDER), _put, "scatter_f64"),
    Timed("scatter", "x[idx] = v", "float32, idx shuffled", partial(_scatter, np.float32, SHUFFLED), _assign_at, "scatter_f32"),
    Timed("scatter", "x[idx] = v", "int64, idx in order", partial(_scatter, np.int64, IN_ORDER), _assign_at, "scatter_f64"),
    Timed("nonzero", "np.nonzero(mask)", "bool, half selected", partial(_mask, HALF), np.nonzero, NONZERO_1D),
    Timed("nonzero", "np.nonzero(mask)", "bool, few selected", partial(_mask, FEW), np.nonzero, NONZERO_1D),
    Timed("nonzero", "np.where(mask)", "bool, half selected", partial(_mask, HALF), np.where, NONZERO_1D),
    *(Timed("nonzero", "np.nonzero(m)", f"bool, {ANY_COLUMNS} columns, {name}", partial(_matrix, share), np.nonzero,
            "nonzero_2d_bool", sizes=sizes)
      for sizes in ((NONZERO_ROWS * ANY_COLUMNS,), None)
      for name, share in (("few True", FEW), ("half True", HALF))),
    Timed("nonzero", "m.nonzero()", f"bool, {ANY_COLUMNS} columns, few True", partial(_matrix, FEW),
          lambda m: m.nonzero(), "nonzero_2d_bool"),
    Timed("nonzero", "np.where(m)", f"bool, {ANY_COLUMNS} columns, few True", partial(_matrix, FEW), np.where,
          "nonzero_2d_bool"),
    Timed("nonzero", "np.argwhere(m)", f"bool, {ANY_COLUMNS} columns, few True", partial(_matrix, FEW), np.argwhere,
          "nonzero_2d_bool"),
    Timed("where", "np.where(mask, a, b)", "float64, half true", partial(_selected, np.float64, HALF), np.where, "where_f64"),
    Timed("where", "np.where(mask, a, np.nan)", "float64, mostly true", partial(_selected, np.float64, MOSTLY),
          lambda m, a, b: np.where(m, a, np.nan), "where_f64"),
    Timed("where", "np.where(mask, codes, -1)", "int64, half true", partial(_selected_codes, HALF),
          lambda m, codes: np.where(m, codes, -1), "where_f64"),
    Timed("where", "np.where(mask, a, b)", "float32, half true", partial(_selected, np.float32, HALF), np.where,
          "where_f32"),
    Timed("where", "np.where(mask, a, 0.0)", "float32, half true", partial(_selected, np.float32, HALF),
          lambda m, a, b: np.where(m, a, 0.0), "where_f32"),
    Timed("cumsum", "np.cumsum(x)", "int64", partial(_ints, np.int64), np.cumsum, "cumsum_i64"),
    Timed("accumulate", "np.maximum.accumulate(x)", "int64", _spread_ints, np.maximum.accumulate, "cummax_i64"),
    Timed("accumulate", "np.maximum.accumulate(x)", "float64", partial(_floats, np.float64), np.maximum.accumulate,
          "cummax_f64"),
    Timed("accumulate", "np.fmax.accumulate(x)", "float64", partial(_floats, np.float64), np.fmax.accumulate,
          "cumfmax_f64"),
    Timed("accumulate", "np.fmax.accumulate(a, axis=0)", "float64 matrix", _window,
          lambda a: np.fmax.accumulate(a, axis=0), "cumfmax_rows_f64"),
    Timed("accumulate", "np.maximum.accumulate(a, axis=0)", "float64 matrix", _window,
          lambda a: np.maximum.accumulate(a, axis=0), "cummax_rows_f64"),
    Timed("accumulate", "a.cumprod(axis=0)", "float64 matrix near 1", partial(_window, center=1.0, spread=ROWS_SPREAD),
          lambda a: a.cumprod(axis=0), "cumprod_rows_f64"),
    Timed("cumsum", "a.cumsum(axis=0)", "float64 matrix", _window, lambda a: a.cumsum(axis=0), "cumsum_rows_f64"),
    Timed("reduceat", "np.fmax.reduceat(x, starts)", f"float64, runs of {REDUCEAT_RUN}, {REDUCEAT_NAN:.0%} NaN",
          partial(_runs, nan=REDUCEAT_NAN), np.fmax.reduceat, "fmax_reduce_f64"),
    Timed("reduceat", "np.fmax.reduceat(x, starts)", f"float64, runs of {REDUCEAT_LONG_RUN:,}, {REDUCEAT_NAN:.0%} NaN",
          partial(_runs, nan=REDUCEAT_NAN, run=REDUCEAT_LONG_RUN), np.fmax.reduceat, "fmax_reduce_f64",
          max_n=REDUCEAT_ANY_RUN_MAX_N),
    Timed("reduceat", "np.fmin.reduceat(x, starts)", f"float64, runs of {REDUCEAT_RUN}, {REDUCEAT_NAN:.0%} NaN",
          partial(_runs, nan=REDUCEAT_NAN), np.fmin.reduceat, "fmin_reduce_f64"),
    Timed("reduceat", "np.fmax.reduceat(x, starts)", f"float32, runs of {REDUCEAT_RUN}, {REDUCEAT_NAN:.0%} NaN",
          partial(_runs, nan=REDUCEAT_NAN, dtype=np.float32), np.fmax.reduceat, "fmax_reduce_f32"),
    Timed("reduceat", "np.fmin.reduceat(x, starts)", f"float32, runs of {REDUCEAT_RUN}, {REDUCEAT_NAN:.0%} NaN",
          partial(_runs, nan=REDUCEAT_NAN, dtype=np.float32), np.fmin.reduceat, "fmin_reduce_f32"),
    Timed("reduceat", "np.maximum.reduceat(x, starts)", f"float64, runs of {REDUCEAT_RUN}",
          partial(_runs, nan=0.0), np.maximum.reduceat, "maximum_reduce_f64"),
    Timed("reduceat", "np.minimum.reduceat(x, starts)", f"float64, runs of {REDUCEAT_RUN}",
          partial(_runs, nan=0.0), np.minimum.reduceat, "minimum_reduce_f64"),
    Timed("cumsum", "np.cumsum(mask)", "bool, half selected", partial(_mask, HALF), np.cumsum, "cumsum_bool"),
    Timed("any", "m.any(axis=1)", f"bool, {ANY_COLUMNS} columns, few True", partial(_matrix, FEW),
          lambda m: m.any(axis=1), "any_rows_bool"),
    Timed("any", "np.any(m, axis=1)", f"bool, {ANY_COLUMNS} columns, few True", partial(_matrix, FEW),
          lambda m: np.any(m, axis=1), "any_rows_bool"),
    Timed("any", "m.any(axis=1)", "bool, one column, few True",
          partial(_matrix, FEW, columns=ANY_NARROW_COLUMNS), lambda m: m.any(axis=1), "any_rows_bool"),
    Timed("any", "m.any(axis=1)", f"bool, {ANY_BOUND_COLUMNS} columns, few True",
          partial(_matrix, FEW, columns=ANY_BOUND_COLUMNS), lambda m: m.any(axis=1), "any_rows_bool"),
    Timed("any", "m.any(axis=1)", f"bool, {ANY_LONG_COLUMNS:,} columns, few True",
          partial(_matrix, FEW, columns=ANY_LONG_COLUMNS), lambda m: m.any(axis=1), "any_rows_bool"),
    Timed("any", "m.any(axis=0)", f"bool, {ANY_COLS_COLUMNS} columns, few True",
          partial(_matrix, FEW, columns=ANY_COLS_COLUMNS), lambda m: m.any(axis=0), "any_cols_bool"),
    Timed("any", "np.any(m, axis=0)", f"bool, {ANY_COLS_COLUMNS} columns, few True",
          partial(_matrix, FEW, columns=ANY_COLS_COLUMNS), lambda m: np.any(m, axis=0), "any_cols_bool"),
    Timed("cumsum", "np.cumsum(x)", "float32", partial(_floats, np.float32), np.cumsum, "cumsum_f32", inexact=True),
    Timed("cumsum", "np.cumsum(x)", "float64", partial(_floats, np.float64), np.cumsum, "cumsum_f64", inexact=True),
    Timed("astype", "x.astype(np.float32)", "uint8", _bytes, lambda x: x.astype(np.float32), "cast_u8_f32"),
    Timed("astype", "x.astype(np.float32)", "float64", partial(_floats, np.float64), lambda x: x.astype(np.float32),
          "cast_f64_f32", max_n=CAST_F64_F32_MAX_N),
    Timed("astype", "x.astype(np.int64)", "int16", partial(_ints, np.int16), lambda x: x.astype(np.int64),
          "cast_i16_i64", max_n=CAST_I16_I64_MAX_N),
    Timed("sum", "np.sum(x)", "uint8", _bytes, np.sum, "sum_u8"),
    Timed("sum", "x.sum()", "uint8", _bytes, lambda x: x.sum(), "sum_u8"),
    Timed("sum", "np.sum(mask)", "bool, half selected", partial(_mask, HALF), np.sum, "sum_u8"),
    Timed("sum", "mask.sum()", "bool, half selected", partial(_mask, HALF), lambda m: m.sum(), "sum_u8"),
    Timed("sum", "np.sum(x)", "float32", partial(_floats, np.float32), np.sum, "sum_f32"),
    Timed("sum", "x.sum()", "float32", partial(_floats, np.float32), lambda x: x.sum(), "sum_f32"),
    Timed("sum", "np.sum(x)", "float64", partial(_floats, np.float64), np.sum, "sum_f64"),
    Timed("sum", "x.sum()", "float64", partial(_floats, np.float64), lambda x: x.sum(), "sum_f64"),
    Timed("sum", "np.sum(x)", "int64", partial(_ints, np.int64), np.sum, "sum_i64", max_n=SUM_I64_MAX_N),
    Timed("sum", "x.sum()", "int64", partial(_ints, np.int64), lambda x: x.sum(), "sum_i64", max_n=SUM_I64_MAX_N),
    Timed("count_nonzero", "np.count_nonzero(x)", "int64", partial(_ints, np.int64), np.count_nonzero, "count_nonzero_i64"),
    Timed("count_nonzero", "np.count_nonzero(x)", "float64", partial(_ints, np.float64), np.count_nonzero, "count_nonzero_f64"),
    Timed("histogram", "np.histogram(x, 50, (-3.0, 3.0))", "float64", partial(_floats, np.float64), lambda x: np.histogram(x, BINS, RANGE), "histogram_f64"),
    Timed("bincount", "np.bincount(x)", "uint8", _bytes, np.bincount, "bincount_u8"),
    Timed("bincount", "np.bincount(x)", f"int16, codes 0 to {BINCOUNT_CODES - 1}", partial(_codes, np.int16),
          np.bincount, "bincount_i16"),
    Timed("bincount", "np.bincount(x)", f"int64, codes 0 to {BINCOUNT_CODES - 1}", partial(_codes, np.int64),
          np.bincount, "bincount_i64"),
    *(Timed("bincount", "np.bincount(x, weights=w)", f"{np.dtype(dtype).name}, codes 0 to {BINCOUNT_CODES - 1}, float64 weights",
            partial(_weighted_codes, dtype), lambda x, w: np.bincount(x, weights=w), f"bincount_weights_{short}")
      for dtype, short in ((np.uint8, "u8"), (np.int16, "i16"), (np.int32, "i32"), (np.int64, "i64"))),
    *(Timed("unique", "np.unique(x)", f"int64, {classes} values", partial(_labels, classes), np.unique, "unique_i64")
      for classes in UNIQUE_LABELS),
    *(Timed("unique", "np.unique(x, return_counts=True)", f"int64, {classes} values", partial(_labels, classes),
            partial(np.unique, return_counts=True), "unique_counts_i64")
      for classes in UNIQUE_LABELS),
    *(Timed("unique", "np.unique(x, return_inverse=True)", f"int64, {classes} values", partial(_labels, classes),
            partial(np.unique, return_inverse=True), "unique_inverse_i64")
      for classes in UNIQUE_LABELS),
    Timed("unique", "np.unique(x)", "int32, 10 values", lambda n: (_rng(n).integers(0, 10, n, dtype=np.int32),),
          np.unique, "unique_i32"),
    Timed("unique", "np.unique(x, return_counts=True)", "int32, 10 values",
          lambda n: (_rng(n).integers(0, 10, n, dtype=np.int32),), partial(np.unique, return_counts=True),
          "unique_counts_i32"),
    Timed("unique", "np.unique(x, return_inverse=True)", "int32, 10 values",
          lambda n: (_rng(n).integers(0, 10, n, dtype=np.int32),), partial(np.unique, return_inverse=True),
          "unique_inverse_i32"),
    Timed("unique", "np.unique(x)", "int64, wide high-cardinality", partial(_spread_ints, dtype=np.int64),
          np.unique, "unique_radix_i64", min_n=UNIQUE_RADIX_MIN_N),
    Timed("unique", "np.unique(x)", "int32, wide high-cardinality", partial(_spread_ints, dtype=np.int32),
          np.unique, "unique_radix_i32", min_n=UNIQUE_RADIX_MIN_N),
    Timed("isin", "np.isin(x, eight_values)", "int64, values close together", _narrow_ints, lambda x: np.isin(x, ISIN_TEST), "isin_i64"),
    Timed("isin", "np.isin(x, eight_values)", "int32, values close together", partial(_narrow_ints, dtype=np.int32),
          lambda x: np.isin(x, ISIN_TEST), "isin_i32"),
    Timed("searchsorted", "np.searchsorted(a, v)", "float64, as many needles as elements", partial(_search, None), np.searchsorted, "searchsorted_f64", **SHORT_F64),
    Timed("searchsorted", "np.searchsorted(a, v)", "float64, 1,000 elements", partial(_search, SMALL_TABLE), np.searchsorted, "searchsorted_f64"),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", "float64, as many needles as elements", partial(_search, None), _search_right, "searchsorted_right_f64", **SHORT_F64),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", "float64, 1,000 elements", partial(_search, SMALL_TABLE), _search_right, "searchsorted_right_f64"),
    Timed("searchsorted", "np.digitize(x, bins)", "float64, 1,000 bin edges", partial(_search, SMALL_TABLE), _digitize, "searchsorted_right_f64"),
    Timed("searchsorted", "np.digitize(x, bins)", f"float64, {BIN_EDGES} bin edges", partial(_search, BIN_EDGES), _digitize, EDGES_F64),
    Timed("searchsorted", "np.searchsorted(a, v)", f"float32, {BIN_EDGES} elements", partial(_f32_search, BIN_EDGES), np.searchsorted, EDGES_F32),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", f"int64, {BIN_EDGES} elements", partial(_int_search, BIN_EDGES), _search_right, EDGES_I64),
    Timed("searchsorted", "np.searchsorted(a, v)", "float64, float32 needles, as many needles as elements",
          partial(_search_f32_needles, None), np.searchsorted, "searchsorted_f64", **SHORT_F64),
    Timed("searchsorted", "np.searchsorted(a, v)", "float64, float32 needles, 1,000 elements",
          partial(_search_f32_needles, SMALL_TABLE), np.searchsorted, "searchsorted_f64"),
    Timed("searchsorted", "np.searchsorted(a, v)", "float32, as many needles as elements", partial(_f32_search, None), np.searchsorted, "searchsorted_f32", **SHORT_F32),
    Timed("searchsorted", "np.searchsorted(a, v)", "float32, 1,000 elements", partial(_f32_search, SMALL_TABLE), np.searchsorted, "searchsorted_f32"),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", "float32, as many needles as elements", partial(_f32_search, None), _search_right, "searchsorted_right_f32", **SHORT_F32),
    Timed("searchsorted", "np.searchsorted(a, f)", "int64, one np.int64 needle", _int_search_one, np.searchsorted, "searchsorted_i64"),
    Timed("searchsorted", "np.searchsorted(a, f, side='right')", "int64, one np.int64 needle", _int_search_one, _search_right, "searchsorted_right_i64"),
    Timed("searchsorted", "np.searchsorted(a, v)", "int64, as many needles as elements", partial(_int_search, None), np.searchsorted, "searchsorted_i64", **SHORT_I64),
    Timed("searchsorted", "np.searchsorted(a, v)", "int64, 1,000 elements", partial(_int_search, SMALL_TABLE), np.searchsorted, "searchsorted_i64"),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", "int64, as many needles as elements", partial(_int_search, None), _search_right, "searchsorted_right_i64"),
    Timed("searchsorted", "np.searchsorted(a, v, side='right')", "int64, 1,000 elements", partial(_int_search, SMALL_TABLE), _search_right, "searchsorted_right_i64"),
    Timed("interp", "np.interp(x, xp, fp)", "float64, as many queries as points", partial(_interp, None), np.interp, "interp_f64"),
    Timed("interp", "np.interp(x, xp, fp)", "float64, 1,000 points", partial(_interp, SMALL_TABLE), np.interp, "interp_f64"),
    Timed("argsort", "np.argsort(x, kind='stable')", "float64", partial(_floats, np.float64), _stable_argsort,
          "argsort_f64", min_n=ARGSORT_MIN_N),
    Timed("argsort", "x.argsort(kind='mergesort')", "float64", partial(_floats, np.float64),
          lambda x: x.argsort(kind="mergesort"), "argsort_f64", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "int64, the whole range", _spread_ints, _stable_argsort,
          "argsort_i64", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "int64, ten values", partial(_ints, np.int64), _stable_argsort,
          "argsort_i64", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "uint64, the whole range", _unsigned, _stable_argsort,
          "argsort_u64", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "float32", partial(_floats, np.float32), _stable_argsort,
          "argsort_f32", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "int32, the whole range", partial(_spread_ints, dtype=np.int32),
          _stable_argsort, "argsort_i32", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "uint32, the whole range", partial(_unsigned, dtype=np.uint32),
          _stable_argsort, "argsort_u32", min_n=ARGSORT_MIN_N),
    Timed("argsort", "np.argsort(x, kind='stable')", "float64, already sorted", _sorted_floats, _stable_argsort,
          "argsort_f64", min_n=ARGSORT_MIN_N),
    # What scikit-learn's ranking metrics call on their scores.
    Timed("argsort", "np.argsort(np.flip(x), kind='stable')", "float64, a reversed view",
          partial(_floats, np.float64), lambda x: np.argsort(np.flip(x), kind="stable"), "argsort_f64",
          min_n=ARGSORT_MIN_N),
    # The default kind, where no two elements are equal: taken on ARM64, NumPy's on x86-64.
    Timed("argsort", "np.argsort(x)", "float64", partial(_floats, np.float64), np.argsort, ARGSORT_DEFAULT_F64,
          min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "int64, unique ids", _unique_ids, np.argsort, ARGSORT_DEFAULT_I64,
          min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "float32, unique ids", partial(_unique_ids_typed, np.float32), np.argsort,
          ARGSORT_DEFAULT_F32, min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "int32, unique ids", partial(_unique_ids_typed, np.int32), np.argsort,
          ARGSORT_DEFAULT_I32, min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "uint32, unique ids", partial(_unique_ids_typed, np.uint32), np.argsort,
          ARGSORT_DEFAULT_U32, min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "x.argsort(kind='quicksort')", "int64, the whole range", _spread_ints, _quicksort_argsort,
          ARGSORT_DEFAULT_I64, min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "uint64, the whole range", _unsigned, np.argsort, ARGSORT_DEFAULT_U64,
          min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "float64, already sorted", _sorted_floats, np.argsort, ARGSORT_DEFAULT_F64,
          min_n=ARGSORT_DEFAULT_MIN_N),
    # Nearly in order, with stray elements that belong far away: NumPy's
    # quicksort is slow there, and ARM64 takes it from a size.
    Timed("argsort", "np.argsort(x)", "float64, nearly sorted, the last hundredth random", _nearly_sorted_floats,
          np.argsort, ARGSORT_DEFAULT_F64, min_n=ARGSORT_DEFAULT_SPREAD_MIN_N or NEVER),
    # datetime64 and timedelta64, by the int64 kernel on keys that put NaT last.
    Timed("argsort", "np.argsort(x, kind='stable')", "datetime64[ns], one NaT", partial(_times, "datetime64[ns]"),
          _stable_argsort, "argsort_datetime", min_n=ARGSORT_MIN_N),
    Timed("argsort", "x.argsort(kind='quicksort')", "datetime64[ns], one NaT", partial(_times, "datetime64[ns]"),
          _quicksort_argsort, ARGSORT_DEFAULT_DATETIME, min_n=ARGSORT_DEFAULT_MIN_N),
    Timed("argsort", "np.argsort(x)", "timedelta64[s], one NaT", partial(_times, "timedelta64[s]"), np.argsort,
          ARGSORT_DEFAULT_TIMEDELTA, min_n=ARGSORT_DEFAULT_MIN_N),
    # The argsort kernels serving a stable sort of values and np.lexsort.
    Timed("sort", "np.sort(x, kind='stable')", "float64", partial(_floats, np.float64), _stable_sort,
          "sort_stable_f64", min_n=SORT_STABLE_MIN_N),
    Timed("sort", "np.sort(x, kind='stable')", "int64, the whole range", _spread_ints, _stable_sort,
          "sort_stable_i64", min_n=SORT_STABLE_MIN_N),
    Timed("sort", "np.sort(x, kind='stable')", "uint64, the whole range", _unsigned, _stable_sort,
          "sort_stable_u64", min_n=SORT_STABLE_MIN_N),
    Timed("sort", "np.sort(x, kind='stable')", "float32", partial(_floats, np.float32), _stable_sort,
          "sort_stable_f32", min_n=SORT_STABLE_MIN_N),
    Timed("sort", "np.sort(x, kind='stable')", "int32, the whole range", partial(_spread_ints, dtype=np.int32),
          _stable_sort, "sort_stable_i32", min_n=SORT_STABLE_MIN_N),
    Timed("sort", "np.sort(x, kind='stable')", "uint32, the whole range", partial(_unsigned, dtype=np.uint32),
          _stable_sort, "sort_stable_u32", min_n=SORT_STABLE_MIN_N),
    # In place, on a fresh copy each time: the copy is timed on both sides.
    Timed("sort", "x.copy().sort(kind='stable')", "float64", partial(_floats, np.float64),
          lambda x: x.copy().sort(kind="stable"), "sort_stable_f64", min_n=SORT_STABLE_MIN_N),
    Timed("lexsort", "np.lexsort((x,))", "float64", partial(_floats, np.float64), lambda x: np.lexsort((x,)),
          "lexsort_f64", min_n=LEXSORT_MIN_N),
    Timed("lexsort", "np.lexsort((x,))", "float32", partial(_floats, np.float32), lambda x: np.lexsort((x,)),
          "lexsort_f32", min_n=LEXSORT_MIN_N),
    Timed("lexsort", "np.lexsort((x,))", "int32, the whole range", partial(_spread_ints, dtype=np.int32),
          lambda x: np.lexsort((x,)), "lexsort_i32", min_n=LEXSORT_MIN_N),
    Timed("lexsort", "np.lexsort((x,))", "uint32, the whole range", partial(_unsigned, dtype=np.uint32),
          lambda x: np.lexsort((x,)), "lexsort_u32", min_n=LEXSORT_MIN_N),
    # The issue's example: rows ordered by a key of ten values, ties by a float.
    Timed("lexsort", "np.lexsort((x, y))", "float64, then int64 of ten values", _lexsort_keys,
          lambda x, y: np.lexsort((x, y)), "lexsort_i64", min_n=LEXSORT_MIN_N),
    # Gathering by an integer index: a loop of the binding's, at every size.
    *(Timed("take", "a[idx]", f"{np.dtype(dtype).name}, {order} index", partial(_gathered, dtype, order),
            lambda a, index: a[index], loop)
      for dtype, loop in ((np.float64, "take_64"), (np.float32, "take_32")) for order in ("sorted", "random")),
    *(Timed("take", "np.take(a, idx)", f"float64, {order} index", partial(_gathered, np.float64, order),
            np.take, "take_64")
      for order in ("sorted", "random")),
    *(Timed("take", "m[idx]", f"float64, {GATHER_COLUMNS} columns, {order} index",
            partial(_gathered, np.float64, order, columns=GATHER_COLUMNS), lambda m, index: m[index], "take_64")
      for order in ("sorted", "random")),
    Timed("take", "np.take(m, idx, axis=0)", f"float64, {GATHER_COLUMNS} columns, random index",
          partial(_gathered, np.float64, "random", columns=GATHER_COLUMNS),
          lambda m, index: np.take(m, index, axis=0), "take_64"),
    # The ufunc lane: NumPy's own loops without NumPy's call path, up to
    # LANE_MAX_ELEMENTS; above it the statements are measured as left to NumPy.
    Timed("ufunc", "a + b", "float64", _two_floats, np.add, "ufunc_lane", max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "a * 2.0", "float64", partial(_floats, np.float64), lambda a: a * 2.0, "ufunc_lane",
          max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "a > 0", "float64", partial(_floats, np.float64), lambda a: a > 0, "ufunc_lane",
          max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "np.exp(a)", "float64", partial(_floats, np.float64), np.exp, "ufunc_lane", max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "a * 2.0", "float32", partial(_floats, np.float32), lambda a: a * 2.0, "ufunc_lane",
          max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "i + 1", "int64", partial(_ints, np.int64), lambda i: i + 1, "ufunc_lane", max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "np.maximum(x, y, out=x)", "float64", _two_floats, _maximum_in_place, "ufunc_lane",
          max_n=LANE_MAX_ELEMENTS),
    Timed("ufunc", "m - row", f"float64, {TIMED_COLUMNS} columns", _float_matrix_and_row, np.subtract, "ufunc_lane",
          max_n=LANE_MAX_ELEMENTS),
)

# Statements that reach a hook and are left to NumPy: what a hook costs a
# call it does not serve.
LEFT: tuple[Timed, ...] = (
    Timed("argmax", "np.argmax(x)", "int64", partial(_ints, np.int64), np.argmax, None),
    Timed("argmax", "x.argmax()", "int64", partial(_ints, np.int64), lambda x: x.argmax(), None),
    Timed("clip", "np.clip(x[::2], -0.5, 0.5)", "float64, strided", partial(_floats, np.float64), lambda x: np.clip(x[::2], LO, HI), None),
    Timed("clip", "np.clip(x, -0.5, None)", "float64", partial(_floats, np.float64), lambda x: np.clip(x, LO, None), None),
    Timed("round", "np.round(x, 2)", "float32", partial(_floats, np.float32), lambda x: np.round(x, DECIMALS), None),
    Timed("nanmean", "np.nanmean(x)", "float32", partial(_floats, np.float32), np.nanmean, None),
    Timed("nanargmax", "np.nanargmax(x)", "float64, one NaN", _floats_with_nan, np.nanargmax, None,
          sizes=NANARGMAX_SIZES),
    Timed("mean", "np.mean(x)", "float32", partial(_floats, np.float32), np.mean, None, sizes=MEAN_SIZES),
    Timed("flatnonzero", "np.flatnonzero(x)", "int64", partial(_ints, np.int64), np.flatnonzero, None,
          sizes=FLATNONZERO_SIZES),
    Timed("ix_", "np.ix_(mask, cols)", "a list of bools", _ix_mask_list, np.ix_, None, sizes=IX_SIZES),
    Timed("nanvar", "np.nanstd(x)", "float32", partial(_floats, np.float32), np.nanstd, None),
    Timed("integers", "rng.integers(0, highs)", "int64, an array of bounds", _rng_highs,
          lambda rng, highs: rng.integers(0, highs), None),
    Timed("integers", "rng.choice(2 * n, size=n, replace=False)", "int64, PCG64",
          _rng_size, lambda rng, size: rng.choice(2 * size, size=size, replace=False), None),
    Timed("inplace", "a + b", "float64", _two_floats, np.add, None),
    Timed("inplace", "w -= 0.5", "float64", partial(_floats, np.float64), _subtract_scalar, None),
    Timed("inplace", "a + b", "float32", _two_float32s, np.add, None),
    Timed("inplace", "a * b", "float64", _two_floats, np.multiply, None),
    Timed("inplace", "a / b", "float64", _floats_and_near_one, np.divide, None),
    Timed("compare", "x[::2] < 0.0", "float64, strided", partial(_floats, np.float64),
          lambda x: x[::2] < THRESHOLD, None),
    Timed("astype", "x.astype(np.float64)", "uint8", _bytes, lambda x: x.astype(np.float64), None),
    Timed("sum", "np.sum(x)", "int32", partial(_ints, np.int32), np.sum, None),
    Timed("sum", "np.sum(x[::2])", "float32, strided", partial(_floats, np.float32), lambda x: np.sum(x[::2]), None),
    Timed("count_nonzero", "np.count_nonzero(x)", "int32", partial(_ints, np.int32), np.count_nonzero, None),
    Timed("cumsum", "np.cumsum(x)", "float64, exact kernels only", partial(_floats, np.float64), np.cumsum, None),
    Timed("accumulate", "np.add.accumulate(x)", "int64", partial(_ints, np.int64), np.add.accumulate, None),
    Timed("accumulate", "np.minimum.accumulate(x)", "float64", partial(_floats, np.float64), np.minimum.accumulate,
          None),
    Timed("any", "m.any()", "bool, one-dimensional", partial(_mask, HALF), lambda m: m.any(), None),
    Timed("any", "m.any(axis=0, keepdims=True)", f"bool, {ANY_COLUMNS} columns", partial(_matrix, FEW),
          lambda m: m.any(axis=0, keepdims=True), None),
    Timed("reduceat", "np.add.reduceat(x, starts)", f"float64, runs of {REDUCEAT_RUN}",
          partial(_runs, nan=0.0), np.add.reduceat, None),
    Timed("histogram", "np.histogram(x, 50, (-3.0, 3.0), density=False)", "float64", partial(_floats, np.float64), lambda x: np.histogram(x, BINS, RANGE, density=False), None),
    Timed("bincount", "np.bincount(x)", "int32", partial(_ints, np.int32), np.bincount, None),
    Timed("unique", "np.unique(x)", "int64, wide 10 values", _wide_low_card_i64, np.unique, None),
    Timed("isin", "np.isin(x, nine_values)", "int64", _narrow_ints, lambda x: np.isin(x, ISIN_TEST + [3]), None),
    Timed("searchsorted", "np.searchsorted(a, v)", "int64 array, int32 needles", _int_search_int32_needles, np.searchsorted, None),
    Timed("interp", "np.interp(x, xp, fp, left=0.0)", "float64", partial(_interp, None), lambda x, xp, fp: np.interp(x, xp, fp, left=0.0), None),
    Timed("nonzero", "x.nonzero()", "int64", partial(_ints, np.int64), lambda x: x.nonzero(), None),
    Timed("nonzero", "np.nonzero(m)", f"bool, {ANY_COLUMNS} columns, Fortran order", partial(_fortran_matrix, FEW),
          np.nonzero, None),
    Timed("compress", "x[3]", "float64", partial(_floats, np.float64), lambda x: x[3], None),
    Timed("compress", "x[1:5]", "float64", partial(_floats, np.float64), lambda x: x[1:5], None),
    Timed("compress", "x[mask]", "float16, half selected", partial(_masked, np.float16, HALF), lambda x, m: x[m], None),
    Timed("maskfill", "x[3] = 1.0", "float64", partial(_floats, np.float64), _set_element, None),
    Timed("maskfill", "x[mask] = 0.0", "float32, value an np.float64", partial(_masked, np.float32, HALF),
          partial(_assign, np.float64(0.0)), None),
    Timed("maskfill", "np.copyto(x, 0.0)", "float64", partial(_floats, np.float64), lambda x: np.copyto(x, 0.0), None),
    Timed("scatter", "x[idx] = v", "float64, idx in order but its last -1", partial(_scatter, np.float64, IN_ORDER, last=-1), _assign_at, None),
    Timed("scatter", "x[idx] = v", "float16, idx in order", partial(_scatter, np.float16, IN_ORDER), _assign_at, None),
    Timed("where", "np.where(mask, 1.0, 0.0)", "bool, half selected", partial(_mask, HALF), lambda m: np.where(m, 1.0, 0.0), None),
    Timed("where", "np.where(mask, a, np.float64(0.0))", "float32, half true", partial(_selected, np.float32, HALF),
          lambda m, a, b: np.where(m, a, np.float64(0.0)), None),
    # The default kind with ties: found in a sample before the sort, or in the
    # sorted order after it, which costs the sort.
    Timed("argsort", "np.argsort(x)", "int64, ten values", partial(_ints, np.int64), np.argsort, None),
    Timed("argsort", "np.argsort(x)", "int64, each value twice", _each_twice, np.argsort, None),
    Timed("argsort", "np.argsort(x)", "float64, one late tie", _late_tie, np.argsort, None),
    Timed("argsort", "np.argsort(x)", "float64, nearly sorted, the last hundredth shuffled", _tail_shuffled_floats,
          np.argsort, None),
    Timed("argsort", "np.argsort(x, kind='stable')", "float64, nearly sorted",
          _nearly_sorted_floats, _stable_argsort, None),
    Timed("sort", "np.sort(x, kind='stable')", "float64, nearly sorted", _nearly_sorted_floats, _stable_sort, None),
    Timed("sort", "np.sort(x)", "float64, the default kind", partial(_floats, np.float64), np.sort, None),
    Timed("ufunc", "a + b", "float64, strided", _strided_pair, np.add, None),
    Timed("ufunc", "a + b", "float16", lambda n: tuple(a.astype(np.float16) for a in _two_floats(n)), np.add, None),
)


def _arguments_bytes(arguments: tuple) -> int:
    """Return the bytes of the arrays among a statement's arguments; other arguments count nothing."""
    return sum(argument.nbytes for argument in arguments if isinstance(argument, np.ndarray))


def build_pool(entry: Timed, n: int) -> list[tuple]:
    """Build the arguments a statement is timed on.

    Args:
        entry: The statement.
        n: Element count.

    Returns:
        One argument tuple for a statement timed on one array. For one timed
        on a pool (Timed.pooled), as many as fit in POOL_BYTES, at most
        POOL_MAX, each of other data of the same kind: the first is the one
        the statement alone would be timed on.
    """
    first = entry.make(n)
    if not entry.pooled:
        return [first]
    count = min(POOL_MAX, max(POOL_BYTES // max(_arguments_bytes(first), 1), 1))
    return [first, *(_drawn(entry.make, n, draw) for draw in range(1, count))]


def _sequence(pool: list[tuple], calls: int) -> list[tuple]:
    """Return the arguments of `calls` calls, going round the pool: each call on the next array."""
    return [pool[index % len(pool)] for index in range(calls)]


def _batch(call: Callable, sequence: list[tuple]) -> float:
    """Make one call per argument tuple of `sequence` and return nanoseconds per call."""
    clock = time.perf_counter_ns
    start = clock()
    for arguments in sequence:
        call(*arguments)
    return (clock() - start) / len(sequence)


def _calls_per_batch(call: Callable, pool: list[tuple]) -> int:
    """Choose how many calls make a batch of about TARGET_BATCH_NS.

    Args:
        call: The statement.
        pool: Its arguments, one tuple per array (build_pool).

    Returns:
        The number of calls, from the time of one call on each array of the
        pool after one untimed call, within MIN_CALLS and MAX_CALLS.
    """
    call(*pool[0])
    once = max(_batch(call, pool), 1.0)
    return int(min(max(TARGET_BATCH_NS / once, MIN_CALLS), MAX_CALLS))


def _kernel_ran(entry: Timed, arguments: tuple, kernel: str | None) -> bool:
    """Make one call with hotkernels installed and say whether the expected thing happened.

    Args:
        entry: The statement.
        arguments: Its arguments.
        kernel: The kernel expected to take the call, or None.

    Returns:
        For a statement with a kernel, whether that kernel took the call; for
        one left to NumPy, whether none of its operation's kernels did.
    """
    binding = importlib.import_module(BINDING_MODULE)
    before = binding.counters()[0]
    entry.call(*arguments)
    after = binding.counters()[0]
    if kernel:
        return after[kernel] > before[kernel]
    return all(after[k] == before[k] for k in operation_kernels(entry.operation))


def measure(entry: Timed, n: int) -> Measurement:
    """Time one statement at one size, alternating plain NumPy and hotkernels.

    A statement of POOLED_OPERATIONS is timed on a pool of arrays, each call
    on the next (build_pool); every other one on one array over and over.

    Args:
        entry: The statement.
        n: Element count.

    Returns:
        The best time of each side over ROUNDS alternating batches.

    Raises:
        RuntimeError: If the call was not routed as the entry says, on any
            array of the pool, in which case the timing would describe
            something else.
    """
    pool = build_pool(entry, n)
    kernel = entry.kernel_at(n)
    hotkernels.uninstall()
    calls = _calls_per_batch(entry.call, pool)
    timed = _sequence(pool, calls)
    # At least one untimed call, so the first timed call never follows a switch.
    warmup = _sequence(pool, max(int(calls * WARMUP_SHARE), 1))
    plain, installed = [], []
    for round_number in range(ROUNDS):
        hotkernels.uninstall()
        _batch(entry.call, warmup)
        plain.append(_batch(entry.call, timed))
        hotkernels.install(inexact=entry.inexact)
        # Every array of the pool once, then the first in every round.
        if not all(_kernel_ran(entry, arguments, kernel) for arguments in (pool if round_number == 0 else pool[:1])):
            raise RuntimeError(f"{entry.statement} ({entry.data}, n={n}) was not routed as expected")
        _batch(entry.call, warmup)
        installed.append(_batch(entry.call, timed))
    hotkernels.uninstall()
    return Measurement(entry.operation, entry.statement, entry.data, kernel, n, min(plain), min(installed), len(pool))


def run(entries: Iterable[Timed], sizes: tuple[int, ...] = SIZES) -> list[Measurement]:
    """Time every entry at every size."""
    return [measure(entry, n) for entry in entries for n in (entry.sizes or sizes)]


def _output_of(command: list[str]) -> str:
    """Return a command's standard output, stripped, or an empty string if it fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def load_average() -> float:
    """Return the one-minute load average, to two decimals. Above 1.0 the machine is in use."""
    return round(os.getloadavg()[0], 2)


def describe_machine() -> dict:
    """Record what a run was measured on.

    Pins the calling thread first, as the judge does, where the system allows
    it: on a processor with performance and efficiency cores an unpinned run
    is not a result.

    Returns:
        Processor, operating system, NumPy and Python versions, git revision,
        the one-minute load average when the run started, and the CPU the
        timing thread is pinned to, or None where threads cannot be pinned
        (macOS). A load average well above zero means the timings were taken
        on a busy machine.
    """
    claim = cores.claim()
    return {
        "cpu": machine(),
        "pinned_cpu": claim.cpu if claim else None,
        "os": platform.platform(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "git": _output_of(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]),
        "load_average": load_average(),
    }


def as_rows(measurements: list[Measurement]) -> list[dict]:
    """Convert measurements to plain dictionaries for a JSON file."""
    return [asdict(m) for m in measurements]


def from_rows(rows: list[dict]) -> list[Measurement]:
    """Rebuild measurements from the dictionaries of a JSON file."""
    return [Measurement(**row) for row in rows]
