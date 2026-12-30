"""The calls `delivery check` makes: every hooked operation, across element
types, sizes, memory layouts, array kinds, argument spellings and values.

A case is one Python call. It says how to build fresh arguments, how to make
the call, and whether a kernel should take it. The binding decides for every
call whether a kernel's conditions hold, so a case that must fall back to
NumPy is as much a test as one that must not.

Values come from the judge's value classes (`judge/cases.py`), so the binding
sees the same NaNs, infinities, signed zeros and ties the kernels were judged
on. Scalar arguments come from each kernel's own spec.
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import functools
import importlib
import itertools
import math
import operator
import platform
import tempfile
import warnings
import weakref
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from hotkernels.hooks import (
    ARGSORT_DEFAULT_MIN_N,
    ARGSORT_DEFAULT_SPREAD_MIN_N,
    ARGSORT_MIN_N,
    ATAN2,
    CAST_F64_F32_MAX_N,
    CAST_I16_I64_MAX_N,
    CBRT,
    COS,
    ERF,
    ERFC,
    EXP,
    EXPIT,
    HAS_ATAN2_INEXACT,
    HAS_FFT_INEXACT,
    HAS_INPLACE_LOOPS,
    HAS_POWER_INEXACT,
    HAS_SCIPY_INEXACT,
    HAS_UNARY_INEXACT,
    HYPOT,
    LEXSORT_MIN_N,
    LOG,
    LOG1P,
    NONZERO_1D,
    ON_ARM64,
    ON_X86_64,
    POW_INT_MAX_ABS_K,
    POWER,
    REDUCEAT_ANY_RUN_MAX_N,
    REDUCEAT_MAX_MEAN_RUN,
    SIN,
    SORT_STABLE_MIN_N,
    SUM_I64_MAX_N,
    TAN,
    TANH,
)
from judge import cases as judge_cases
from judge.spec import DEFAULT_SCALARS, Kernel, load_spec, np_dtype

ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = ROOT / "kernels"

# Expectation meaning "a kernel may or may not take this call". NumPy
# normalises some inputs before a hook sees them (it copies a strided array
# before argmax, for example), and whether it does is NumPy's business. The
# results must match either way.
ANY = "*"

# The names platform.machine() gives x86-64 under Linux and macOS.
X86_64_MACHINES = ("x86_64", "AMD64")

# Seed of all generated data. A case builds the same arguments every time.
SEED = 1
# Maximum entries retained in each deterministic array template cache.
# Large enough to keep >99% hit rate during sequential sweeps while bounding RAM.
_ARRAY_CACHE_SIZE = 64

# Sizes for the sweep over values: every power of two a kernel changes path
# at, and its neighbours, up to a size no kernel treats as small.
VALUE_SIZES = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129,
               255, 256, 257, 511, 512, 513, 1000, 1023, 1024, 1025, 2047, 2048, 2049,
               4096, 4097, 8191, 8192, 8193, 20000, 100003)
# Sizes for the sweep over layouts and spellings: one below every threshold
# in the binding, one in the middle, and one above the size from which a hook
# releases the interpreter lock.
LAYOUT_SIZES = (16, 1000, 20000)
# A few sizes for sweeps that multiply by many scalar values.
FEW_SIZES = (1, 16, 100, 1000, 8193)
# Columns of the two-dimensional layouts.
COLUMNS = 2
# Bytes other than 1 that a boolean array can hold for True. NumPy accepts
# them; the mask kernels must never see them.
BAD_MASK_BYTES = (2, 255)
# Element count of the one-off cases that need a single ordinary size.
ORDINARY_N = 1000
# Shape of the three-dimensional layout of ORDINARY_N elements.
CUBE_SHAPE = (-1, 5, 4)
# Element count of a mask whose only bad byte is its last: more than two of
# the blocks in which the binding checks a mask before summing it.
SUM_BOOL_LATE_N = 40000
# Every how many bytes the self-overlapping mask case sets one to True.
OVERLAP_EVERY = 3

# Value classes whose sums can overflow, underflow or meet an infinity. A
# float cumsum kernel drops its output for NumPy's when that happens.
MAY_RAISE = frozenset({"denormal", "extremes", "inf_mix", "posinf_at", "neginf_at"})

# How a spelling of a call relates to its kernel.
TAKES = "takes"      # a plain array must be handled by the kernel
NEVER = "never"      # the kernel must not handle it, whatever the array
MAYBE = "maybe"      # NumPy decides; only the results are compared


@dataclass(frozen=True)
class Case:
    """One call, made once on plain NumPy and once with hotkernels installed."""

    # Operation the call belongs to: a key of the binding's pass counters.
    operation: str
    # What the call is, in enough words to find it again.
    label: str
    # Builds the arguments. Called afresh for each of the two runs and must
    # return equal arguments both times.
    make: Callable[[], tuple]
    # Makes the call on the built arguments and returns its result.
    call: Callable[..., object]
    # Name of the kernel that must take the call, None when none of the
    # operation's kernels may, or ANY.
    expect: str | None
    # Spec of the kernel when its result is compared within the spec's
    # tolerance; None for a bitwise comparison.
    tolerance: Kernel | None = None


@dataclass(frozen=True)
class Variant:
    """One way an array can be laid out or wrapped."""

    # Short name used in case labels.
    name: str
    # Builds the variant from a contiguous one-dimensional array.
    build: Callable[[np.ndarray], object]
    # Whether the result is what a kernel needs: exactly an ndarray, native
    # byte order, C-contiguous, at least one dimension.
    plain: bool
    # Number of dimensions of what `build` returns.
    dims: int = 1
    # Whether the result can be written to.
    writeable: bool = True
    # False for a wrapper whose own methods decide what reaches NumPy, so
    # that no expectation about kernels can be stated for it.
    predictable: bool = True
    # Smallest element count the variant can be built from.
    min_n: int = 0
    # False for a variant that is the same as the contiguous one when
    # elements are one byte wide.
    for_single_bytes: bool = True


@dataclass(frozen=True)
class Spelling:
    """One way of writing a call to an operation, taking the array(s) it works on."""

    # The call as text, for labels.
    text: str
    # Makes the call.
    call: Callable[..., object]
    # TAKES, NEVER or MAYBE.
    kind: str = TAKES
    # Element count from which the kernel takes the call; below it NumPy must.
    min_n: int = 0
    # True when NumPy may hand the hook a normalised copy of an array that is
    # not plain, so that such an array may still reach the kernel.
    normalises: bool = False
    # Whether a contiguous array of two or more dimensions is taken too.
    any_shape: bool = True
    # Whether the sweep over every value class at every size runs this
    # spelling. False for a spelling that reaches the same code as another
    # one after its arguments are read, which the layouts still cover.
    sweep_values: bool = True


class _Subclass(np.ndarray):
    """A do-nothing subclass of ndarray. The binding must leave it to NumPy."""


# Files behind the memory-mapped variants. Removed when the process exits.
_MEMMAP_DIR = tempfile.TemporaryDirectory(prefix="delivery-memmap-")
atexit.register(_MEMMAP_DIR.cleanup)
_memmap_counter = itertools.count()
# Idle backing files `(path, size_bytes)` returned once their memmap (and all
# views holding a reference to it) are garbage-collected.
_memmap_pool: list[tuple[Path, int]] = []


def _release_memmap(path: Path, size: int) -> None:
    """Return an unused memmap backing file to the process pool.

    Args:
        path: Path inside `_MEMMAP_DIR` that no live `np.memmap` references.
        size: Current size of the file in bytes.
    """
    _memmap_pool.append((path, size))


def _strided(a: np.ndarray) -> np.ndarray:
    """Return `a`'s values as every second element of an array twice as long."""
    out = np.empty(2 * len(a), dtype=a.dtype)
    out[::2] = a
    return out[::2]


def _reversed(a: np.ndarray) -> np.ndarray:
    """Return `a`'s values in order, stored back to front with a negative step."""
    return a[::-1].copy()[::-1]


def _misaligned(a: np.ndarray) -> np.ndarray:
    """Return a writable copy of `a` that starts one byte off any alignment."""
    buffer = bytearray(1 + a.nbytes)
    buffer[1:] = memoryview(a).cast("B") if a.flags.c_contiguous else a.tobytes()
    return np.frombuffer(buffer, dtype=a.dtype, count=len(a), offset=1)


def _readonly(a: np.ndarray) -> np.ndarray:
    """Return a copy of `a` that refuses writes."""
    b = a.copy()
    b.flags.writeable = False
    return b


def _byteswapped(a: np.ndarray) -> np.ndarray:
    """Return `a`'s values stored in the other byte order."""
    return a.astype(a.dtype.newbyteorder())


def _memmap(a: np.ndarray) -> np.ndarray:
    """Return `a`'s values in a memory-mapped file.

    Reuses an idle backing file from `_memmap_pool` when one is available and
    large enough, avoiding repeated file creation and truncation. A weakref
    finalizer ensures no two live memmaps (or views referencing one) ever share
    a file.
    """
    if _memmap_pool:
        path, file_size = _memmap_pool.pop()
    else:
        path = Path(_MEMMAP_DIR.name) / f"{next(_memmap_counter)}.bin"
        file_size = 0
    if a.nbytes > 0 and file_size >= a.nbytes:
        mode = "r+"
    else:
        mode = "w+"
        file_size = a.nbytes
    mapped = np.memmap(path, dtype=a.dtype, mode=mode, shape=a.shape)
    mapped[:] = a
    weakref.finalize(mapped, _release_memmap, path, file_size)
    return mapped


def _rows(a: np.ndarray) -> np.ndarray:
    """Return the first whole rows of `a` as a C-ordered two-dimensional array."""
    return a[: len(a) // COLUMNS * COLUMNS].reshape(-1, COLUMNS).copy()


def _fortran_rows(a: np.ndarray) -> np.ndarray:
    """Return the first whole rows of `a` as a Fortran-ordered two-dimensional array."""
    return np.array(a[: len(a) // COLUMNS * COLUMNS].reshape(-1, COLUMNS), order="F", copy=True)


VARIANTS: tuple[Variant, ...] = (
    Variant("contiguous", np.copy, plain=True),
    Variant("strided", _strided, plain=False),
    Variant("reversed", _reversed, plain=False),
    Variant("misaligned", _misaligned, plain=True),
    Variant("readonly", _readonly, plain=True, writeable=False),
    Variant("byteswapped", _byteswapped, plain=False, for_single_bytes=False),
    Variant("subclass", lambda a: a.copy().view(_Subclass), plain=False),
    Variant("masked_array", lambda a: np.ma.array(a.copy()), plain=False, predictable=False),
    Variant("memmap", _memmap, plain=False, min_n=1),
    Variant("list", lambda a: a.tolist(), plain=False),
    Variant("rows", _rows, plain=True, dims=2, min_n=2 * COLUMNS),
    Variant("fortran_rows", _fortran_rows, plain=False, dims=2, min_n=2 * COLUMNS),
    Variant("zero_d", lambda a: np.array(a[0]), plain=False, dims=0, min_n=1),
)
CONTIGUOUS = VARIANTS[0]
# The variant whose elements are not aligned to their size.
_MISALIGNED = next(variant for variant in VARIANTS if variant.name == "misaligned")


def spec(kernel: str) -> Kernel:
    """Load the spec of a kernel by name."""
    return load_spec(KERNELS_DIR / kernel)


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_base(dtype: str, n: int, arg: str) -> np.ndarray:
    """Build and cache a read-only base random array for `(dtype, n, arg)`.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        arg: Argument name.

    Returns:
        Read-only cached template array. Callers must copy before returning or
        mutating it.
    """
    arr = judge_cases.base(dtype, n, SEED, arg)
    arr.flags.writeable = False
    return arr


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_values(dtype: str, n: int, cls: str, pos: int, arg: str) -> np.ndarray:
    """Build and cache a read-only value-class array for `(dtype, n, cls, pos, arg)`.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name, such as "nan_some".
        pos: Normalized index of the interesting element for positional classes.
        arg: Argument name.

    Returns:
        Read-only cached template array. Callers must copy before returning or
        mutating it.
    """
    base = _cached_base(dtype, n, arg)
    arr = judge_cases.make(dtype, cls, pos, n, SEED, arg, base)
    if arr is base:
        arr = arr.copy()
    arr.flags.writeable = False
    return arr


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_sorted_values(dtype: str, n: int, cls: str, arg: str) -> np.ndarray:
    """Build and cache a read-only sorted array for `(dtype, n, cls, arg)`.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name.
        arg: Argument name.

    Returns:
        Read-only sorted cached template array. Callers must copy before
        returning or mutating it.
    """
    arr = np.sort(_cached_values(dtype, n, cls, 0, arg))
    arr.flags.writeable = False
    return arr


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_hit_picks(table_len: int, count: int) -> np.ndarray:
    """Build and cache read-only random hit indices into a table of length `table_len`.

    Args:
        table_len: Positive length of the source table.
        count: Number of indices to draw.

    Returns:
        Read-only cached integer index array.
    """
    picks = np.random.default_rng([SEED, table_len, count]).integers(0, table_len, count)
    picks.flags.writeable = False
    return picks


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_list(dtype: str, n: int, cls: str, pos: int, arg: str) -> tuple:
    """Build and cache an immutable Python tuple matching `_cached_values(...).tolist()`.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name, such as "random".
        pos: Normalized index of the interesting element for positional classes.
        arg: Argument name.

    Returns:
        Immutable tuple of Python scalars; callers wrap in `list(...)`.
    """
    return tuple(_cached_values(dtype, n, cls, pos, arg).tolist())


@functools.lru_cache(maxsize=_ARRAY_CACHE_SIZE)
def _cached_sorted_list(dtype: str, n: int, cls: str, arg: str) -> tuple:
    """Build and cache an immutable Python tuple matching `_cached_sorted_values(...).tolist()`.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name.
        arg: Argument name.

    Returns:
        Immutable sorted tuple of Python scalars; callers wrap in `list(...)`.
    """
    return tuple(_cached_sorted_values(dtype, n, cls, arg).tolist())


def _build_values(variant: Variant, dtype: str, n: int, cls: str = judge_cases.RANDOM,
                  position: int = 0, arg: str = "x") -> object:
    """Build a fresh variant directly from the read-only value or list template cache.

    Args:
        variant: Layout or container variant to construct.
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name.
        position: Index of the interesting element for positional classes.
        arg: Argument name.

    Returns:
        A fresh writable array, wrapper, or Python list isolated from the cache.
    """
    pos = position % n if n else 0
    if variant.name == "list":
        return list(_cached_list(dtype, n, cls, pos, arg))
    return variant.build(_cached_values(dtype, n, cls, pos, arg))


def _build_table(variant: Variant, n: int, cls: str = judge_cases.RANDOM,
                 dtype: str = "f64") -> object:
    """Build a fresh sorted-table variant directly from the read-only template cache.

    Args:
        variant: Layout or container variant to construct.
        n: Element count.
        cls: Value class name.
        dtype: Element type as a spec name.

    Returns:
        A fresh writable sorted array, wrapper, or Python list isolated from the cache.
    """
    if variant.name == "list":
        return list(_cached_sorted_list(dtype, n, cls, "a"))
    return variant.build(_cached_sorted_values(dtype, n, cls, "a"))


def values(dtype: str, n: int, cls: str = judge_cases.RANDOM, position: int = 0, arg: str = "x") -> np.ndarray:
    """Build one array from a value class of the judge.

    Returns a fresh writable copy from a bounded read-only template cache so
    guard-page allocations and caller mutations remain isolated.

    Args:
        dtype: Element type as a spec name, such as "f64".
        n: Element count.
        cls: Value class name, such as "nan_some".
        position: Index of the interesting element, for positional classes.
        arg: Argument name. Different names give different random data.

    Returns:
        A contiguous one-dimensional writable array. The same arguments always
        give the same array bits.
    """
    return _cached_values(dtype, n, cls, position % n if n else 0, arg).copy()


def value_arrays(dtype: str, sizes: tuple[int, ...] = VALUE_SIZES, arg: str = "x") -> Iterator[tuple[int, str, str, Callable[[], np.ndarray]]]:
    """Yield every value class of an element type at every size.

    Args:
        dtype: Element type as a spec name.
        sizes: Element counts to build.
        arg: Argument name, used in labels and to vary the random data.

    Yields:
        (element count, value class, label, function that builds the array).
        Positional classes are built with their element first, in the middle
        and last.
    """
    plain, positional = judge_cases.classes(dtype)
    for n in sizes:
        for cls in plain:
            yield n, cls, f"n={n} {arg}={cls}", partial(values, dtype, n, cls, 0, arg)
        for cls in positional:
            for position in sorted({0, n // 2, n - 1}):
                yield n, cls, f"n={n} {arg}={cls}@{position}", partial(values, dtype, n, cls, position, arg)


def variants_for(dtype: str, n: int) -> Iterator[Variant]:
    """Yield the variants that can be built from `n` elements of `dtype`."""
    single_bytes = np_dtype(dtype).itemsize == 1
    for variant in VARIANTS:
        if n >= variant.min_n and (variant.for_single_bytes or not single_bytes):
            yield variant


def _built(dtype: str, n: int, variant: Variant, arg: str = "x") -> tuple:
    """Build the one argument of a unary case: random values in a variant."""
    return (_build_values(variant, dtype, n, arg=arg),)


def _made(maker: Callable[[], np.ndarray]) -> tuple:
    """Build the one argument of a unary case from an array maker."""
    return (maker(),)


def expectation(kernel: str | None, spelling: Spelling, variant: Variant, n: int) -> str | None:
    """Say whether a kernel should take a call.

    Args:
        kernel: The kernel for the array's element type, or None if the
            operation has none for it.
        spelling: How the call is written.
        variant: How the array is laid out.
        n: Element count.

    Returns:
        The kernel name, None, or ANY.
    """
    # A list has no element type of its own: NumPy converts it, and the
    # result may be an array some kernel takes.
    if variant.name == "list" and spelling.normalises and spelling.kind != NEVER:
        return ANY
    if kernel is None or spelling.kind == NEVER:
        return None
    if spelling.kind == MAYBE or not variant.predictable:
        return ANY
    shape_ok = variant.dims == 1 or (variant.dims > 1 and spelling.any_shape)
    if variant.plain and shape_ok:
        return kernel if n >= spelling.min_n else None
    # NumPy flags every empty array as contiguous, whatever its strides say.
    return ANY if spelling.normalises or n == 0 else None


def unary_cases(operation: str, kernels: dict[str, str], neighbours: tuple[str, ...],
                spellings: tuple[Spelling, ...], empty_takes: bool = True,
                tolerance: bool = False) -> Iterator[Case]:
    """Yield the cases of an operation that takes one array.

    Three sweeps: every value class at every size on a plain array, for the
    spellings that take the kernel; every layout and every spelling at a few
    sizes, for the kernel's element types and their neighbours; and an empty
    array.

    Args:
        operation: Operation name.
        kernels: Element type (spec name) -> kernel name.
        neighbours: Element types the operation has no kernel for.
        spellings: The ways of writing the call.
        empty_takes: Whether the kernel takes an empty plain array.
        tolerance: Whether results are compared within the kernel's tolerance.

    Yields:
        The cases.
    """
    for dtype, kernel in kernels.items():
        within = spec(kernel) if tolerance else None
        for spelling in spellings:
            if spelling.kind != TAKES or not spelling.sweep_values:
                continue
            for n, cls, label, maker in value_arrays(dtype):
                expect = expectation(kernel, spelling, CONTIGUOUS, n)
                # A kernel compared within a tolerance hands a call back to
                # NumPy when its arithmetic raises a floating-point exception.
                if tolerance and cls in MAY_RAISE:
                    expect = ANY
                yield Case(operation, f"{spelling.text} {dtype} {label}", partial(_made, maker), spelling.call,
                           expect, within)
    for dtype in (*kernels, *neighbours):
        kernel = kernels.get(dtype)
        within = spec(kernel) if tolerance and kernel else None
        for n, spelling in itertools.product(LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                yield Case(operation, f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call,
                           expectation(kernel, spelling, variant, n), within)
        for spelling in spellings:
            expect = expectation(kernel, spelling, CONTIGUOUS, 0) if empty_takes else None
            yield Case(operation, f"{spelling.text} {dtype} n=0", partial(_built, dtype, 0, CONTIGUOUS),
                       spelling.call, expect, within)


# ------------------------------------------------------------- operations

# Bit patterns of NaNs the judge's value classes do not produce: a signalling
# NaN, and a negative quiet NaN with a payload, per element size in bytes.
# Operations that copy or compare elements must keep them bit for bit, and
# the clip kernels treat signalling NaNs on a path of their own.
_UNUSUAL_NANS = {
    4: (np.uint32, 0x7FA00001, 0xFFC00123),
    8: (np.uint64, 0x7FF4000000000001, 0xFFF8000000000123),
}
# Every how many elements each of the two patterns is placed.
_SIGNALLING_EVERY = 5
_NEGATIVE_EVERY = 7


def unusual_nans(dtype: str, n: int) -> np.ndarray:
    """Build random floats with signalling and negative NaNs spread through them.

    Args:
        dtype: "f32" or "f64".
        n: Element count.

    Returns:
        A contiguous array whose every fifth element is a signalling NaN and
        every seventh, from the third, a negative quiet NaN with a payload.
    """
    x = values(dtype, n)
    unsigned, signalling, negative = _UNUSUAL_NANS[x.dtype.itemsize]
    bits = x.view(unsigned)
    bits[::_SIGNALLING_EVERY] = signalling
    bits[2::_NEGATIVE_EVERY] = negative
    return x


def unusual_nan_cases(operation: str, kernels: dict[str, str], text: str, call: Callable,
                      min_n: int = 0) -> Iterator[Case]:
    """Yield one case per size on data that holds signalling and negative NaNs.

    Args:
        operation: Operation name.
        kernels: Element type ("f32", "f64") -> kernel name.
        text: The call as text, for labels.
        call: Makes the call on the array.
        min_n: Element count from which the kernel takes the call.

    Yields:
        The cases.
    """
    for dtype, kernel in kernels.items():
        for n in VALUE_SIZES:
            yield Case(operation, f"{text} {dtype} n={n} x=signalling and negative NaNs",
                       partial(_made, partial(unusual_nans, dtype, n)), call, kernel if n >= min_n else None)


def argext_cases(name: str) -> Iterator[Case]:
    """Yield the cases of `argmax` or `argmin`.

    Args:
        name: "argmax" or "argmin".

    Yields:
        The cases. The function hook takes `np.argmax(x)` and the method hook
        `x.argmax()` and its spellings with every argument None, on a plain
        array of any size; NumPy's wrapper sends `np.argmax(x, axis=None)`
        to the method. The type slot behind every other spelling takes runs
        of any length, and NumPy may copy an array into shape before the
        slot sees it.
    """
    function, nan_function = getattr(np, name), getattr(np, f"nan{name}")

    def method(*args, **kwargs) -> Callable[[object], object]:
        """Return a call of the method on its one argument, with these arguments.

        Args:
            *args: Positional arguments of the method call.
            **kwargs: Keyword arguments of the method call.

        Returns:
            A function of the array that makes the call.
        """
        return lambda x: getattr(x, name)(*args, **kwargs)

    spellings = (
        Spelling(f"np.{name}(x)", function, normalises=True),
        Spelling(f"x.{name}()", method(), normalises=True),
        Spelling(f"x.{name}(None)", method(None), normalises=True, sweep_values=False),
        Spelling(f"x.{name}(axis=None, out=None)", method(axis=None, out=None), normalises=True, sweep_values=False),
        Spelling(f"np.{name}(x, axis=None)", lambda x: function(x, axis=None), normalises=True, sweep_values=False),
        Spelling(f"np.{name}(a=x)", lambda x: function(a=x), normalises=True, sweep_values=False),
        Spelling(f"np.{name}(x, axis=0)", lambda x: function(x, axis=0), MAYBE),
        Spelling(f"np.{name}(x, axis=-1)", lambda x: function(x, axis=-1), MAYBE),
        Spelling(f"x.{name}(0)", method(0), MAYBE),
        Spelling(f"np.{name}(x, keepdims=True)", lambda x: function(x, keepdims=True), MAYBE),
        Spelling(f"x.{name}(keepdims=True)", method(keepdims=True), MAYBE),
        Spelling(f"x.{name}(keepdims=False)", method(keepdims=False), MAYBE),
        Spelling(f"np.{name}(x, out=o)", lambda x: function(x, out=np.empty((), np.intp)), MAYBE),
        Spelling(f"x.{name}(out=o)", lambda x: getattr(x, name)(out=np.empty((), np.intp)), MAYBE),
        Spelling(f"np.nan{name}(x)", nan_function, MAYBE),
        Spelling(f"x.{name}(bogus=1)", method(bogus=1), NEVER),
        Spelling(f"x.{name}(None, None, None, None)", method(None, None, None, None), NEVER),
    )
    kernels = {"f32": f"{name}_f32", "f64": f"{name}_f64"}
    # NumPy raises on an empty array, so no kernel takes one.
    yield from unary_cases(name, kernels, ("i64", "i32", "u8"), spellings, empty_takes=False)
    yield from unusual_nan_cases(name, kernels, f"np.{name}(x)", function)
    yield from unusual_nan_cases(name, kernels, f"x.{name}()", spellings[1].call)
    yield from argext_rows_cases(name)


# Large element counts exercised for in-place clip on both architectures
# (historically the 2 MB x86-64 buffer limit; x86-64 now runs in place directly
# at every size).
CLIP_IN_PLACE_LARGE_N = {"f64": 262144, "f32": 524288}


def _clip_in_place_expect(dtype: str, kernel: str, n: int) -> str | None:
    """Return the kernel an in-place clip of `n` elements of `dtype` should take.

    Args:
        dtype: "f32" or "f64".
        kernel: The clip kernel of that element type.
        n: Element count.

    Returns:
        `kernel` on every architecture and size.
    """
    return kernel


# Shapes of the gradients the in-place clip was asked for by: issue 186, from
# the min_char_rnn application's weights and biases.
CLIP_GRADIENT_SHAPES = ((100, 100), (100, 60), (100, 1))
# The bounds that application clips its gradients to, as Python ints and as
# Python floats.
CLIP_GRADIENT_BOUNDS = ((-5, 5), (-5.0, 5.0))
# What the judge's random values are multiplied by to make a gradient, so
# that some elements lie beyond those bounds.
CLIP_GRADIENT_SCALE = 10
# Text in a spelling of clip that marks a call writing into the array it
# clips: `out=x` and its views, or `x` passed as `out` by position.
_CLIP_IN_PLACE_MARKERS = ("out=x", ", x)")


def _clip_bounds(kernel: str) -> Iterator[tuple[str, float, float]]:
    """Yield every pair of bounds a clip kernel's spec lists, default first."""
    k = spec(kernel)
    for set_name in k.scalar_set_names:
        scalars = k.scalar_values(set_name)
        yield set_name, scalars["lo"], scalars["hi"]


def _clip_in_place(x, lo, hi):
    """Clip `x` into itself.

    Args:
        x: The array, clipped in place.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Whether NumPy returned `x` itself, as it does for `out=x`, and what
        it returned. `x` is compared afterwards as an argument.
    """
    result = np.clip(x, lo, hi, out=x)
    return result is x, result


def _clip_method_in_place(x, lo, hi):
    """Clip `x` into itself with the method.

    Args:
        x: The array, clipped in place.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Whether the method returned `x` itself, and what it returned.
    """
    result = x.clip(lo, hi, out=x)
    return result is x, result


def _clip_in_place_kw(x, lo, hi, positional: bool = False, **kwargs):
    """Clip `x` into itself, passing `out` by position or with further keywords.

    Args:
        x: The array.
        lo: Lower bound.
        hi: Upper bound.
        positional: Whether `x` is passed as `out` by position.
        **kwargs: Further keyword arguments of `np.clip`.

    Returns:
        Whether NumPy returned `x` itself, and what it returned.
    """
    result = np.clip(x, lo, hi, x, **kwargs) if positional else np.clip(x, lo, hi, out=x, **kwargs)
    return result is x, result


def _clip_in_place_lo_hi(lo, hi, x):
    """Call `np.clip(x, lo, hi, out=x)`, the bounds first so that `partial` can bind them.

    Args:
        x: The array, clipped in place.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        What _clip_in_place returns.
    """
    return _clip_in_place(x, lo, hi)


def _clip_method_in_place_lo_hi(lo, hi, x):
    """Call `x.clip(lo, hi, out=x)`, the bounds first so that `partial` can bind them.

    Args:
        x: The array, clipped in place.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        What _clip_method_in_place returns.
    """
    return _clip_method_in_place(x, lo, hi)


def _clip_shifted(x, lo, hi):
    """Clip all of `x` but its first element into all of it but its last.

    The output overlaps the input one element behind it, which the kernels
    must never see. NumPy copies the input first, so the clip loop is handed
    two separate buffers.

    Args:
        x: The array, clipped in place.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        `x`.
    """
    np.clip(x[1:], lo, hi, out=x[:-1])
    return x


def _gradient(dtype: str, shape: tuple[int, int], unusual: bool) -> tuple:
    """Build one gradient-shaped array of random values, as the one argument of a case.

    Args:
        dtype: "f32" or "f64".
        shape: Rows and columns.
        unusual: Whether to spread signalling and negative NaNs through it.

    Returns:
        A one-element tuple holding a C-contiguous array of that shape,
        scaled so that some elements lie beyond the bounds of
        CLIP_GRADIENT_BOUNDS.
    """
    x = values(dtype, shape[0] * shape[1]) * CLIP_GRADIENT_SCALE
    if unusual:
        # Placed after the scaling, which would quiet a signalling NaN.
        unsigned, signalling, negative = _UNUSUAL_NANS[x.dtype.itemsize]
        bits = x.view(unsigned)
        bits[::_SIGNALLING_EVERY] = signalling
        bits[2::_NEGATIVE_EVERY] = negative
    return (x.reshape(shape),)


def _clip_into_fresh(x, lo, hi):
    """Clip `x` into a new array passed as `out`."""
    return np.clip(x, lo, hi, out=np.empty_like(x))


def _clip_where(x, lo, hi):
    """Clip `x` into an array of zeros where `x` is positive, and return that array."""
    return np.clip(x, lo, hi, out=np.zeros_like(x), where=np.greater(x, 0))


# Bounds a float32 array cannot hold exactly, which NumPy rounds to float32.
CLIP_ROUNDED = (0.1, 0.9)
# Python ints as bounds, which NumPy converts to the array's element type.
CLIP_INTS = (-1, 1)
# A lower bound above the upper one as doubles that rounds to the same
# float32: reversed for a float64 array, equal bounds for a float32 one.
CLIP_EQUAL_IN_F32 = (0.1 + 1e-9, 0.1)
# A Python int a float32 cannot hold, one beyond what a double holds exactly,
# and one beyond the range of a float32. NumPy rounds all three, and warns
# for the last on a float32 array.
CLIP_INT_NOT_F32, CLIP_INT_NOT_F64, CLIP_INT_TOO_LARGE = 2**24 + 1, 2**60, 2**200


def _clip_bound_cases(dtype: str, kernel: str, default: tuple[str, float, float]) -> Iterator[Case]:
    """Yield the sweep over values for bounds of each kind NumPy converts.

    Args:
        dtype: "f32" or "f64".
        kernel: The array's clip kernel.
        default: The spec's default set, as (name, lo, hi).

    Yields:
        One case per value class at FEW_SIZES for each kind of bound: the
        method with the default bounds, Python floats a float32 cannot hold,
        Python ints, NumPy scalars of the array's type, and, for float32,
        bounds that are reversed as doubles and equal as float32. For float64
        the same bounds are reversed, and no kernel may take the call.
    """
    scalar = np_dtype(dtype).type
    same_type = (scalar(default[1]), scalar(default[2]))
    for _, _, label, maker in value_arrays(dtype, FEW_SIZES):
        yield Case("clip", f"x.clip(lo, hi) {dtype} {label}", partial(_made, maker),
                   partial(_clip_method, default[1], default[2]), kernel)
        for lo, hi in (CLIP_ROUNDED, CLIP_INTS, same_type):
            yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}) {dtype} {label}", partial(_made, maker),
                       partial(_clip3, np.clip, lo, hi), kernel)
        lo, hi = CLIP_EQUAL_IN_F32
        if dtype == "f32":
            yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}) {dtype} {label}", partial(_made, maker),
                       partial(_clip3, np.clip, lo, hi), kernel)
    # Reversed for float64. Built from plain random values: the makers of
    # some value classes call np.clip themselves, which a kernel takes.
    if dtype == "f64":
        lo, hi = CLIP_EQUAL_IN_F32
        for n in FEW_SIZES:
            yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}) {dtype} n={n}", partial(_built, dtype, n, CONTIGUOUS),
                       partial(_clip3, np.clip, lo, hi), None)


def clip_cases() -> Iterator[Case]:
    """Yield the cases of `clip`.

    Three hooks serve clip. The function hook on `np.clip` and the method
    hook on `x.clip` call the kernel directly for a contiguous float32 or
    float64 array with no `out` and two bounds that keep the result in the
    array's element type (Python floats and ints, NumPy scalars of the
    array's type), lo <= hi, and no `out`, or for an in-place clip `out` the
    writeable array itself. Every other call goes on to the `clip` ufunc,
    whose loop hook takes contiguous data with scalar bounds, lo <= hi, when
    the output is clear of the input or is exactly the input. An in-place
    call goes through a buffer of the binding's, in runs, so the sizes of the
    value sweep fall on both sides of a run's end; on x86-64 only up to 2 MB
    of the array (CLIP_IN_PLACE_MAX_N), so there are cases on either side. NumPy buffers arrays that
    are misaligned or in the other byte order and hands the loop contiguous
    chunks, so those may reach the kernel too. The counters do not say which of the hooks took
    a call; `installation_checks` proves the direct path on its own. int64,
    which the function and method hooks serve on short arrays with a loop of
    the binding's own, has its cases in `clip_i64_cases`.
    """
    kernels = {"f32": "clip_f32", "f64": "clip_f64"}
    for dtype, kernel in kernels.items():
        default = next(_clip_bounds(kernel))
        for set_name, lo, hi in _clip_bounds(kernel):
            sizes = VALUE_SIZES if set_name in (DEFAULT_SCALARS, "zero_lo") else FEW_SIZES
            for n, _, label, maker in value_arrays(dtype, sizes):
                yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}) {dtype} {label}", partial(_made, maker),
                           partial(_clip3, np.clip, lo, hi), kernel)
                # Bounds the function hook declines, such as a float32
                # denormal, go to the clip loop. Given `out`, NumPy hands the
                # loop a step other than the element size for one element,
                # and the loop leaves that to NumPy.
                in_place = kernel if n > 1 else ANY
                yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}, out=x) {dtype} {label}", partial(_made, maker),
                           partial(_clip_in_place_lo_hi, lo, hi), in_place)
        for _, _, label, maker in value_arrays(dtype, FEW_SIZES):
            yield Case("clip", f"x.clip(lo, hi, out=x) {dtype} {label}", partial(_made, maker),
                       partial(_clip_method_in_place_lo_hi, default[1], default[2]), kernel)
        # Either side of the in-place limit on x86-64: through the function
        # hook, the method hook, and (a float32 denormal bound, which the
        # function hook declines) the loop hook.
        for n, _, label, maker in value_arrays(dtype, (CLIP_IN_PLACE_LARGE_N[dtype], CLIP_IN_PLACE_LARGE_N[dtype] + 1)):
            expect = _clip_in_place_expect(dtype, kernel, n)
            yield Case("clip", f"np.clip(x, -0.5, 0.5, out=x) {dtype} {label}", partial(_made, maker),
                       partial(_clip_in_place_lo_hi, -0.5, 0.5), expect)
            yield Case("clip", f"x.clip(-0.5, 0.5, out=x) {dtype} {label}", partial(_made, maker),
                       partial(_clip_method_in_place_lo_hi, -0.5, 0.5), expect)
            yield Case("clip", f"np.clip(x, -1e-40, 1e-40, out=x) {dtype} {label}", partial(_made, maker),
                       partial(_clip_in_place_lo_hi, -1e-40, 1e-40), expect)
        yield from _clip_bound_cases(dtype, kernel, default)
        for shape, (lo, hi), unusual in itertools.product(CLIP_GRADIENT_SHAPES, CLIP_GRADIENT_BOUNDS, (False, True)):
            data = "signalling and negative NaNs" if unusual else "random"
            for text, call in (("np.clip", _clip_in_place_lo_hi), ("x.clip", _clip_method_in_place_lo_hi)):
                yield Case("clip", f"{text}(x, {lo!r}, {hi!r}, out=x) {dtype} shape={shape} x={data}",
                           partial(_gradient, dtype, shape, unusual), partial(call, lo, hi), kernel)
    yield from unusual_nan_cases("clip", kernels, "np.clip(x, -0.5, 0.5)", partial(_clip3, np.clip, -0.5, 0.5))
    yield from unusual_nan_cases("clip", kernels, "np.clip(x, 0.0, 1.0)", partial(_clip3, np.clip, 0.0, 1.0))
    yield from unusual_nan_cases("clip", kernels, "x.clip(-0.5, 0.5)", partial(_clip_method, -0.5, 0.5))
    yield from unusual_nan_cases("clip", kernels, "np.clip(x, -0.5, 0.5, out=x)", partial(_clip_in_place_lo_hi, -0.5, 0.5))
    yield from unusual_nan_cases("clip", kernels, "np.clip(x, 0.0, 1.0, out=x)", partial(_clip_in_place_lo_hi, 0.0, 1.0))
    yield from unusual_nan_cases("clip", kernels, "x.clip(-5, 5, out=x)", partial(_clip_method_in_place_lo_hi, -5, 5))
    lo, hi, nan = -0.5, 0.5, float("nan")
    spellings = (
        Spelling("np.clip(x, lo, hi)", partial(_clip3, np.clip, lo, hi), normalises=True),
        Spelling("x.clip(lo, hi)", partial(_clip_method, lo, hi), normalises=True),
        Spelling("np.clip(x, min=lo, max=hi)", lambda x: np.clip(x, min=lo, max=hi), normalises=True),
        Spelling("np.clip(x, max=hi, min=lo)", lambda x: np.clip(x, max=hi, min=lo), normalises=True),
        Spelling("np.clip(x, a_min=lo, a_max=hi)", lambda x: np.clip(x, a_min=lo, a_max=hi), normalises=True),
        Spelling("np.clip(a=x, a_min=lo, a_max=hi)", lambda x: np.clip(a=x, a_min=lo, a_max=hi), normalises=True),
        Spelling("np.clip(x, lo, hi, None)", lambda x: np.clip(x, lo, hi, None), normalises=True),
        Spelling("np.clip(x, lo, hi, out=None)", lambda x: np.clip(x, lo, hi, out=None), normalises=True),
        Spelling("x.clip(min=lo, max=hi)", lambda x: x.clip(min=lo, max=hi), normalises=True),
        Spelling("x.clip(lo, hi, None)", lambda x: x.clip(lo, hi, None), normalises=True),
        Spelling("x.clip(lo, hi, out=None)", lambda x: x.clip(lo, hi, out=None), normalises=True),
        Spelling("np.clip(x, -1, 1)", lambda x: np.clip(x, -1, 1), normalises=True),
        Spelling("np.clip(x, 0.1, 0.9)", lambda x: np.clip(x, 0.1, 0.9), normalises=True),
        Spelling("np.clip(x, -inf, inf)", lambda x: np.clip(x, -np.inf, np.inf), normalises=True),
        Spelling("np.clip(x, lo, inf)", lambda x: np.clip(x, lo, np.inf), normalises=True),
        Spelling("np.clip(x, -1e300, 1e300)", lambda x: np.clip(x, -1e300, 1e300), normalises=True),
        Spelling("np.clip(x, -1e-300, 1e-300)", lambda x: np.clip(x, -1e-300, 1e-300), normalises=True),
        Spelling("np.clip(x, -1e-40, 1e-40)", lambda x: np.clip(x, -1e-40, 1e-40), normalises=True),
        Spelling("np.clip(x, 2**24 + 1, 2**25 + 2)", lambda x: np.clip(x, CLIP_INT_NOT_F32, 2 * CLIP_INT_NOT_F32), normalises=True),
        Spelling("np.clip(x, -2**60, 2**60)", lambda x: np.clip(x, -CLIP_INT_NOT_F64, CLIP_INT_NOT_F64), normalises=True),
        Spelling("np.clip(x, -2**200, 2**200)", lambda x: np.clip(x, -CLIP_INT_TOO_LARGE, CLIP_INT_TOO_LARGE), normalises=True),
        Spelling("np.clip(x, False, True)", lambda x: np.clip(x, False, True), normalises=True),
        Spelling("np.clip(x, np.float32(lo), np.float32(hi))", lambda x: np.clip(x, np.float32(lo), np.float32(hi)), normalises=True),
        Spelling("np.clip(x, lo, np.float32(hi))", lambda x: np.clip(x, lo, np.float32(hi)), normalises=True),
        Spelling("x.clip(np.float32(lo), np.float32(hi))", lambda x: x.clip(np.float32(lo), np.float32(hi)), normalises=True),
        Spelling("np.clip(x, lo, hi, out=fresh)", lambda x: _clip_into_fresh(x, lo, hi), normalises=True),
        Spelling("np.clip(x, lo, hi, out=x)", lambda x: _clip_in_place(x, lo, hi), normalises=True),
        Spelling("x.clip(lo, hi, out=x)", lambda x: _clip_method_in_place(x, lo, hi), normalises=True),
        Spelling("np.clip(x, lo, hi, x)", lambda x: _clip_in_place_kw(x, lo, hi, positional=True), normalises=True),
        Spelling("x.clip(lo, hi, x)", lambda x: x.clip(lo, hi, x), normalises=True),
        Spelling("np.clip(x, min=lo, max=hi, out=x)", lambda x: np.clip(x, min=lo, max=hi, out=x), normalises=True),
        Spelling("np.clip(x, -1, 1, out=x)", lambda x: _clip_in_place(x, -1, 1), normalises=True),
        Spelling("np.clip(x, np.float32(lo), np.float32(hi), out=x)", lambda x: _clip_in_place(x, np.float32(lo), np.float32(hi)), normalises=True),
        Spelling("np.clip(x, lo, hi, out=x.view())", lambda x: np.clip(x, lo, hi, out=x.view()), normalises=True),
        Spelling("np.clip(x, lo, hi, out=x, dtype=x.dtype)", lambda x: _clip_in_place_kw(x, lo, hi, dtype=x.dtype), normalises=True),
        Spelling("np.clip(x, np.float64(lo), np.float64(hi))", lambda x: np.clip(x, np.float64(lo), np.float64(hi)), MAYBE),
        Spelling("np.clip(x, lo, np.float64(hi))", lambda x: np.clip(x, lo, np.float64(hi)), MAYBE),
        Spelling("x.clip(np.float64(lo), np.float64(hi))", lambda x: x.clip(np.float64(lo), np.float64(hi)), MAYBE),
        Spelling("np.clip(x, np.array(lo), np.array(hi))", lambda x: np.clip(x, np.array(lo), np.array(hi)), MAYBE),
        Spelling("np.clip(x, lo_array, hi_array)", lambda x: np.clip(x, np.full(np.shape(x), lo), np.full(np.shape(x), hi)), MAYBE),
        Spelling("np.clip(x, lo, hi, dtype=np.float64)", lambda x: np.clip(x, lo, hi, dtype=np.float64), MAYBE),
        Spelling("np.clip(x, lo, hi, casting='unsafe')", lambda x: np.clip(x, lo, hi, casting="unsafe"), MAYBE),
        Spelling("np.clip(x, lo, hi, out=zeros, where=x > 0)", lambda x: _clip_where(x, lo, hi), MAYBE),
        Spelling("x.clip(lo, hi, order='F')", lambda x: x.clip(lo, hi, order="F"), MAYBE),
        Spelling("np.clip(x, lo, hi, out=x, casting='unsafe')", lambda x: _clip_in_place_kw(x, lo, hi, casting="unsafe"), MAYBE),
        Spelling("np.clip(x, np.float64(lo), np.float64(hi), out=x)", lambda x: _clip_in_place(x, np.float64(lo), np.float64(hi)), MAYBE),
        Spelling("np.clip(x[1:], lo, hi, out=x[:-1]) shifted", lambda x: _clip_shifted(x, lo, hi), MAYBE),
        Spelling("np.clip(x, hi, lo, out=x) reversed", lambda x: _clip_in_place(x, hi, lo), NEVER),
        Spelling("x.clip(hi, lo, out=x) reversed", lambda x: _clip_method_in_place(x, hi, lo), NEVER),
        Spelling("np.clip(x, nan, hi, out=x)", lambda x: _clip_in_place(x, nan, hi), NEVER),
        Spelling("np.clip(x, lo, None, out=x)", lambda x: _clip_in_place(x, lo, None), NEVER),
        Spelling("np.clip(x, lo, None)", lambda x: np.clip(x, lo, None), NEVER),
        Spelling("np.clip(x, None, hi)", lambda x: np.clip(x, None, hi), NEVER),
        Spelling("np.clip(x, min=lo)", lambda x: np.clip(x, min=lo), NEVER),
        Spelling("np.clip(x, max=hi)", lambda x: np.clip(x, max=hi), NEVER),
        Spelling("np.clip(x, lo)", lambda x: np.clip(x, lo), NEVER),
        Spelling("np.clip(x, a_min=lo, max=hi)", lambda x: np.clip(x, a_min=lo, max=hi), NEVER),
        Spelling("np.clip(x, lo, hi, min=lo)", lambda x: np.clip(x, lo, hi, min=lo), NEVER),
        Spelling("np.clip(x, lo, hi, bogus=1)", lambda x: np.clip(x, lo, hi, bogus=1), NEVER),
        Spelling("np.clip(x, lo, hi, None, None)", lambda x: np.clip(x, lo, hi, None, None), NEVER),
        Spelling("x.clip(lo)", lambda x: x.clip(lo), NEVER),
        Spelling("x.clip(max=hi)", lambda x: x.clip(max=hi), NEVER),
        Spelling("x.clip()", lambda x: x.clip(), NEVER),
        Spelling("x.clip(lo, hi, None, None)", lambda x: x.clip(lo, hi, None, None), NEVER),
        Spelling("x.clip(a_min=lo, a_max=hi)", lambda x: x.clip(a_min=lo, a_max=hi), NEVER),
        Spelling("np.clip(x, hi, lo) reversed", lambda x: np.clip(x, hi, lo), NEVER),
        Spelling("x.clip(hi, lo) reversed", lambda x: x.clip(hi, lo), NEVER),
        Spelling("np.clip(x, nan, hi)", lambda x: np.clip(x, nan, hi), NEVER),
        Spelling("np.clip(x, lo, nan)", lambda x: np.clip(x, lo, nan), NEVER),
        Spelling("x.clip(nan, hi)", lambda x: x.clip(nan, hi), NEVER),
        Spelling("np.clip(x, np.float32(nan), np.float32(hi))", lambda x: np.clip(x, np.float32(nan), np.float32(hi)), NEVER),
    )
    for dtype in ("f32", "f64", "i64"):
        kernel = kernels.get(dtype)
        for n, spelling in itertools.product((0, *LAYOUT_SIZES), spellings):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                # A call that writes into a read-only array raises, in NumPy
                # and with hotkernels alike, before any loop runs.
                if any(marker in spelling.text for marker in _CLIP_IN_PLACE_MARKERS) and not variant.writeable:
                    expect = None
                # NumPy converts integers to float64 for float bounds, and the
                # float64 loop may then take the converted data.
                if dtype == "i64" and spelling.kind != NEVER:
                    expect = ANY
                # The loop is not called at all for an empty array.
                if n == 0 and expect == kernel:
                    expect = None
                yield Case("clip", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)
    yield from clip_i64_cases()


# The largest int64 array the binding's own clip loop takes: CLIP_I64_MAX_N
# in hook_function.c. Above it the call is NumPy's.
CLIP_I64_MAX_N = 4096
# Sizes of the int64 sweep over values: every size of the general sweep up to
# and beyond the limit, and one below it.
CLIP_I64_SIZES = tuple(sorted({*VALUE_SIZES, CLIP_I64_MAX_N - 1}))
# Sizes of the int64 sweep over layouts and spellings: empty, the general
# ones, and the limit and one above it.
CLIP_I64_LAYOUT_SIZES = (0, *LAYOUT_SIZES, CLIP_I64_MAX_N, CLIP_I64_MAX_N + 1)
# The extremes of int64, as Python ints.
I64_MIN, I64_MAX = -2**63, 2**63 - 1
# Bounds of the int64 sweep over values, every pair with lo <= hi, as the
# types NumPy keeps an int64 result for: Python ints and np.int64. Some cut
# off much of the judge's data and some little; the extremes cut off none.
CLIP_I64_BOUNDS = (
    (-1, 1),
    (0, 2**62),
    (-2**40, 2**40),
    (5, 5),
    (I64_MIN, I64_MAX),
    (I64_MIN, I64_MIN),
    (I64_MAX, I64_MAX),
    (np.int64(-1000), np.int64(1000)),
    (-10, np.int64(10)),
)
# The bounds swept at every size; the others are swept at FEW_SIZES and
# around the limit.
CLIP_I64_FULL_SWEEP = 2
# Element types beside int64 that the loop must leave to NumPy, whatever the
# bounds. On Linux `longlong` is a second 64-bit type with a type number of
# its own.
CLIP_I64_NEIGHBOURS = ("i32", "u64", "i16")


# Text in a spelling of an int64 clip that marks a bound given as a NumPy
# integer or array rather than a Python int.
_CLIP_NUMPY_BOUND_MARKERS = ("np.int", "np.longlong", "np.array", "_array")


def _clip_i64_expect(n: int) -> str | None:
    """Return the kernel a plain contiguous int64 clip of `n` elements with int64 bounds should take."""
    return "clip_i64" if 1 <= n <= CLIP_I64_MAX_N else None


def _longlong(n: int) -> tuple:
    """Build random int64 values as an array of `np.longlong`, which is another type number on Linux."""
    return (values("i64", n).astype(np.longlong),)


def clip_i64_cases() -> Iterator[Case]:
    """Yield the cases of `np.clip` and `x.clip` on int64.

    The function and method hooks run the binding's own loop for a plain
    contiguous int64 array of 1 to CLIP_I64_MAX_N elements, both bounds a
    Python int that fits int64 or an np.int64, lo <= hi, and no `out` or
    anything else. Every other call is NumPy's: a bound of another type
    changes the result's type or is converted by NumPy's own rules, and a
    float bound sends NumPy to its float64 loop, which the clip loop hook
    may then take, so no expectation is stated for it.
    """
    sizes_near_limit = (CLIP_I64_MAX_N - 1, CLIP_I64_MAX_N, CLIP_I64_MAX_N + 1)
    for index, (lo, hi) in enumerate(CLIP_I64_BOUNDS):
        sizes = CLIP_I64_SIZES if index < CLIP_I64_FULL_SWEEP else (*FEW_SIZES, *sizes_near_limit)
        for n, _, label, maker in value_arrays("i64", sizes):
            yield Case("clip", f"np.clip(x, {lo!r}, {hi!r}) i64 {label}", partial(_made, maker),
                       partial(_clip3, np.clip, lo, hi), _clip_i64_expect(n))
            yield Case("clip", f"x.clip({lo!r}, {hi!r}) i64 {label}", partial(_made, maker),
                       partial(_clip_method, lo, hi), _clip_i64_expect(n))
    lo, hi, low, big = -100, 100, np.int64(-100), 2**63
    spellings = (
        Spelling("np.clip(x, lo, hi)", partial(_clip3, np.clip, lo, hi)),
        Spelling("x.clip(lo, hi)", partial(_clip_method, lo, hi)),
        Spelling("np.clip(x, min=lo, max=hi)", lambda x: np.clip(x, min=lo, max=hi)),
        Spelling("np.clip(x, a_min=lo, a_max=hi)", lambda x: np.clip(x, a_min=lo, a_max=hi)),
        Spelling("np.clip(a=x, a_min=lo, a_max=hi)", lambda x: np.clip(a=x, a_min=lo, a_max=hi)),
        Spelling("np.clip(x, lo, hi, None)", lambda x: np.clip(x, lo, hi, None)),
        Spelling("np.clip(x, lo, hi, out=None)", lambda x: np.clip(x, lo, hi, out=None)),
        Spelling("x.clip(min=lo, max=hi)", lambda x: x.clip(min=lo, max=hi)),
        Spelling("x.clip(lo, hi, None)", lambda x: x.clip(lo, hi, None)),
        Spelling("x.clip(lo, hi, out=None)", lambda x: x.clip(lo, hi, out=None)),
        Spelling("np.clip(x, np.int64(lo), np.int64(hi))", lambda x: np.clip(x, low, np.int64(hi))),
        Spelling("x.clip(np.int64(lo), hi)", lambda x: x.clip(low, hi)),
        Spelling("np.clip(x, lo, lo)", lambda x: np.clip(x, lo, lo)),
        Spelling("np.clip(x, -2**63, 2**63 - 1)", lambda x: np.clip(x, I64_MIN, I64_MAX)),
        Spelling("np.clip(x, -0.5, 0.5)", lambda x: np.clip(x, -0.5, 0.5), MAYBE),
        Spelling("np.clip(x, lo, 100.0)", lambda x: np.clip(x, lo, 100.0), MAYBE),
        Spelling("np.clip(x, np.uint64(0), np.uint64(hi))", lambda x: np.clip(x, np.uint64(0), np.uint64(hi)), MAYBE),
        Spelling("np.clip(x, np.float64(lo), hi)", lambda x: np.clip(x, np.float64(lo), hi), MAYBE),
        Spelling("np.clip(x, hi, lo) reversed", lambda x: np.clip(x, hi, lo), NEVER),
        Spelling("x.clip(hi, lo) reversed", lambda x: x.clip(hi, lo), NEVER),
        Spelling("np.clip(x, 2**63, 2**63 + 1)", lambda x: np.clip(x, big, big + 1), NEVER),
        Spelling("np.clip(x, -2**63 - 1, hi)", lambda x: np.clip(x, I64_MIN - 1, hi), NEVER),
        Spelling("np.clip(x, lo, 2**64)", lambda x: np.clip(x, lo, 2**64), NEVER),
        Spelling("np.clip(x, np.int32(lo), hi)", lambda x: np.clip(x, np.int32(lo), hi), NEVER),
        Spelling("np.clip(x, np.longlong(lo), hi)", lambda x: np.clip(x, np.longlong(lo), hi), NEVER),
        Spelling("np.clip(x, False, True)", lambda x: np.clip(x, False, True), NEVER),
        Spelling("np.clip(x, np.array(lo), hi)", lambda x: np.clip(x, np.array(lo), hi), NEVER),
        Spelling("np.clip(x, lo_array, hi_array)", lambda x: np.clip(x, np.full(np.shape(x), lo), np.full(np.shape(x), hi)), NEVER),
        Spelling("np.clip(x, lo, None)", lambda x: np.clip(x, lo, None), NEVER),
        Spelling("np.clip(x, None, hi)", lambda x: np.clip(x, None, hi), NEVER),
        Spelling("x.clip(lo)", lambda x: x.clip(lo), NEVER),
        Spelling("np.clip(x, lo, hi, out=x)", lambda x: _clip_in_place(x, lo, hi), NEVER),
        Spelling("x.clip(lo, hi, out=x)", lambda x: _clip_method_in_place(x, lo, hi), NEVER),
        Spelling("np.clip(x, lo, hi, out=fresh)", lambda x: _clip_into_fresh(x, lo, hi), NEVER),
        Spelling("np.clip(x, lo, hi, dtype=np.int64)", lambda x: np.clip(x, lo, hi, dtype=np.int64), NEVER),
        Spelling("np.clip(x, lo, hi, casting='unsafe')", lambda x: np.clip(x, lo, hi, casting="unsafe"), NEVER),
        Spelling("np.clip(x, lo, hi, out=zeros, where=x > 0)", lambda x: _clip_where(x, lo, hi), NEVER),
        Spelling("np.clip(x, lo, hi, bogus=1)", lambda x: np.clip(x, lo, hi, bogus=1), NEVER),
        Spelling("x.clip(lo, hi, order='F')", lambda x: x.clip(lo, hi, order="F"), NEVER),
    )
    for dtype in ("i64", *CLIP_I64_NEIGHBOURS):
        kernel = "clip_i64" if dtype == "i64" else None
        for n, spelling in itertools.product(CLIP_I64_LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                # The two-dimensional layouts hold the whole rows of n elements.
                size = n // COLUMNS * COLUMNS if variant.dims == 2 else n
                # Above the limit and for an empty array the call is NumPy's.
                if expect == kernel and not 1 <= size <= CLIP_I64_MAX_N:
                    expect = None
                # np.clip converts a list to an array of NumPy's choosing and
                # calls its method, which the method hook serves: for int64
                # values an int64 array, for the others whatever NumPy makes
                # of them. A list has no method of its own.
                if variant.name == "list" and spelling.text.startswith("np."):
                    expect = _clip_i64_expect(n) if kernel and spelling.kind == TAKES else ANY
                # A float bound sends NumPy to the float64 clip loop, which the
                # loop hook may take. So does a NumPy integer bound beside a
                # uint64 array: NumPy promotes the pair to float64.
                numpy_bound = any(marker in spelling.text for marker in _CLIP_NUMPY_BOUND_MARKERS)
                if spelling.kind == MAYBE or (dtype == "u64" and numpy_bound):
                    expect = ANY
                yield Case("clip", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)
    for n in (1, 16, CLIP_I64_MAX_N):
        yield Case("clip", f"np.clip(x, -100, 100) longlong n={n}", partial(_longlong, n),
                   partial(_clip3, np.clip, -100, 100), None)


# ------------------------------------------------------------------ round

# The largest float64 array the binding's own round loop takes:
# ROUND_F64_MAX_N in hook_method.c. Above it the call is NumPy's.
ROUND_F64_MAX_N = 4096
# Sizes of the sweep over values: every size of the general sweep up to and
# beyond the limit, and one below it.
ROUND_SIZES = tuple(sorted({*VALUE_SIZES, ROUND_F64_MAX_N - 1}))
# Sizes of the sweep over layouts and spellings: empty, the general ones, and
# the limit and one above it.
ROUND_LAYOUT_SIZES = (0, *LAYOUT_SIZES, ROUND_F64_MAX_N, ROUND_F64_MAX_N + 1)
# Numbers of decimals the binding takes, 0 to 15. The first two are swept at
# every size, the others at FEW_SIZES and around the limit.
ROUND_DECIMALS = (0, 2, 1, 3, 5, 8, 10, 15)
ROUND_FULL_SWEEP = 2
# Value classes on which multiplying by a power of ten can overflow or
# underflow, so that NumPy warns or not depending on the values: the call is
# taken exactly when it raises no flag, which the case does not predict.
ROUND_MAY_RAISE = frozenset({"denormal", "extremes"})
# Element types beside float64 that the loop must leave to NumPy.
ROUND_NEIGHBOURS = ("f32", "i64", "i32")
# Values whose rounding a sign or a tie decides: negative values that round
# to a zero, which must give -0.0 where NumPy's does, both zeros, and ties at
# 0 and at 2 decimals, which go to the even neighbour.
ROUND_SIGNS = (-0.004, -0.3, 0.004, -0.0, 0.0, -0.5, 0.5, 1.5, 2.5, -2.5, -0.005, 0.005, 0.125, -0.125,
               0.375, 1e-17, -1e-17, 4503599627370495.5, -4503599627370495.5)
# A value whose product with 100 overflows, for which NumPy warns or raises
# as np.errstate says, and a subnormal value. A subnormal number times a
# power of ten is exact while it stays subnormal, and a whole number divided
# by one is not tiny, so rounding never underflows: that call is taken.
ROUND_OVERFLOWS = 1e307
ROUND_SUBNORMAL = 1.2345e-310


def _round_expect(n: int, decimals: int = 0, cls: str = "") -> str | None:
    """Say whether the binding's loop takes np.round on a plain float64 array.

    Args:
        n: Element count.
        decimals: The number of decimals, from 0 to 15.
        cls: The value class of the array, or "" for ordinary values.

    Returns:
        "round_f64", None, or ANY where the values decide.
    """
    if not 1 <= n <= ROUND_F64_MAX_N:
        return None
    return ANY if decimals and cls in ROUND_MAY_RAISE else "round_f64"


def _round_call(decimals, x):
    """Call `np.round(x, decimals)`."""
    return np.round(x, decimals)


def _round_method(decimals, x):
    """Call `x.round(decimals)`."""
    return x.round(decimals)


def _round_into(x, decimals, target: str):
    """Call `np.round(x, decimals, out=...)` into `x` itself or into a new array, and return the output.

    Args:
        x: The array.
        decimals: The number of decimals.
        target: "self" to round into `x`, "fresh" for a new array.

    Returns:
        The output array.
    """
    out = x if target == "self" else np.empty_like(x)
    return np.round(x, decimals, out=out)


def _round_errstate(setting: str, decimals: int, x):
    """Call `np.round(x, decimals)` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        decimals: The number of decimals.
        x: The array.

    Returns:
        The rounded array.
    """
    with np.errstate(all=setting):
        return np.round(x, decimals)


# How one number reaches np.round: (name in a case, builds it from a Python
# float, whether the binding takes it). A zero-dimensional float64 array and an
# np.float64 are taken. NumPy converts a Python float, and an np.float64 of a
# subclass, to a plain zero-dimensional float64 array and calls its method,
# which takes it. The rest are NumPy's.
ROUND_NUMBER_KINDS = (
    ("0-d float64", np.array, True),
    ("np.float64", np.float64, True),
    ("float", float, True),
    ("0-d '>f8'", lambda v: np.array(v, dtype=">f8"), False),
    ("0-d float32", lambda v: np.array(v, dtype=np.float32), False),
    ("np.float32", np.float32, False),
    ("np.longdouble", np.longdouble, False),
    ("np.float64 subclass", lambda v: _Float64Subclass(v), True),
    ("0-d float64 subclass", lambda v: np.array(v).view(_ArraySubclass), False),
)
# Values one number is rounded from: the signs and ties of the arrays, and
# every class of value: infinities, a quiet and a negative NaN, the largest
# finite value, the smallest subnormal and a subnormal rounding flags with.
ROUND_NUMBERS = (*ROUND_SIGNS, math.inf, -math.inf, math.nan, -math.nan, 1.7976931348623157e308, 5e-324,
                 ROUND_SUBNORMAL, 123.456, -98765.4321)
# The ways one number is rounded: (name in a case, the call from (x, decimals)).
# Python's round() on an np.float64 calls its round method; on a Python float
# it is Python's, which no hook sees, and is not tried.
ROUND_NUMBER_CALLS = (
    ("np.round(x, d)", lambda x, d: np.round(x, d)),
    ("np.around(x, d)", lambda x, d: np.around(x, d)),
    ("np.round(x, decimals=d)", lambda x, d: np.round(x, decimals=d)),
)
# Methods, for the kinds that have one: x.round(d) and round(x, d). Python's
# round() on a zero-dimensional array does not call its round method, and is
# NumPy's.
ROUND_NUMBER_METHODS = (
    ("x.round(d)", lambda x, d: x.round(d)),
    ("round(x, d)", lambda x, d: round(x, d)),
)


class _Float64Subclass(np.float64):
    """A subclass of np.float64, which the round hooks leave to NumPy."""


class _ArraySubclass(np.ndarray):
    """A subclass of ndarray, which the round hooks leave to NumPy."""


def _one_number(build: Callable, value: float) -> tuple:
    """Build the one argument of a round case: one number of a given kind.

    Args:
        build: Makes the number from a Python float.
        value: Its value.

    Returns:
        (the number,).
    """
    return (build(value),)


def _round_bits(bits: int) -> tuple:
    """Build the one argument of a round case: a zero-dimensional float64 array of the given bits.

    Args:
        bits: The 64 bits of the element, such as those of a signalling NaN.

    Returns:
        (a zero-dimensional float64 array,).
    """
    return (np.array(bits, dtype=np.uint64).view(np.float64),)


def _round_number_errstate(setting: str, decimals: int, x):
    """Call `np.around(x, decimals)` on one number with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        decimals: The number of decimals.
        x: The number.

    Returns:
        The rounded number.
    """
    with np.errstate(all=setting):
        return np.around(x, decimals)


def _number_label(value: float) -> str:
    """Name a float in a case: its repr, with the sign of a NaN, which repr drops.

    Args:
        value: The float.

    Returns:
        Its repr, or "-nan" for a NaN whose sign bit is set.
    """
    if math.isnan(value) and math.copysign(1.0, value) < 0:
        return "-nan"
    return repr(value)


def round_number_cases() -> Iterator[Case]:
    """Yield the cases of `np.round` and `np.around` on one number.

    A zero-dimensional float64 array, an np.float64 and, through NumPy's
    conversion, a Python float are rounded by the binding's loop and give an
    np.float64, as NumPy does, under the guards of the arrays: decimals a
    Python int from 0 to 15, no `out`, no flag NumPy reports. Other kinds of
    number, and subclasses, are NumPy's.
    """
    for (kind, build, taken), value, decimals in itertools.product(ROUND_NUMBER_KINDS, ROUND_NUMBERS, ROUND_DECIMALS):
        expect = "round_f64" if taken else None
        # Only a float64 number with an overflowing multiply raises a flag here.
        if taken and decimals and abs(value) * 10.0**decimals == math.inf and math.isfinite(value):
            expect = None
        calls = ROUND_NUMBER_CALLS + (ROUND_NUMBER_METHODS if kind != "float" else ())
        for text, call in calls:
            reached = None if text == "round(x, d)" and kind.startswith("0-d") else expect
            yield Case("round", f"{text} d={decimals} x={kind} {_number_label(value)}", partial(_one_number, build, value),
                       partial(lambda call, decimals, x: call(x, decimals), call, decimals), reached)
    for kind, build, taken in ROUND_NUMBER_KINDS[:2]:
        yield Case("round", f"np.round(x) x={kind}", partial(_one_number, build, 2.5), np.round, "round_f64")
        for text, arguments, expect in ROUND_NUMBER_SPELLINGS:
            yield Case("round", f"{text} x={kind}", partial(_one_number, build, 2.345), partial(_spelled_round, arguments),
                       expect)
        # The guards: overflow in the multiply, and a signalling NaN.
        for setting in ("raise", "warn", "ignore"):
            yield Case("round", f"np.errstate(all={setting!r}) np.around(x, 2) x={kind} {ROUND_OVERFLOWS!r}",
                       partial(_one_number, build, ROUND_OVERFLOWS), partial(_round_number_errstate, setting, 2), None)
            yield Case("round", f"np.errstate(all={setting!r}) np.around(x, 2) x={kind} {ROUND_SUBNORMAL!r}",
                       partial(_one_number, build, ROUND_SUBNORMAL), partial(_round_number_errstate, setting, 2), "round_f64")
    for bits in ROUND_SIGNALLING_NAN_BITS:
        for decimals in (0, 2):
            yield Case("round", f"np.round(x, {decimals}) x=0-d float64 signalling NaN {bits:#x}", partial(_round_bits, bits),
                       partial(_round_call, decimals), None)


# Bits of float64 signalling NaNs, positive and negative.
ROUND_SIGNALLING_NAN_BITS = (0x7FF0000000000001, 0xFFF0000000000001, 0x7FF7FFFFFFFFFFFF)
# Arguments besides the number that decide whether the call is taken: (name,
# keyword arguments of np.round, the kernel or None).
ROUND_NUMBER_SPELLINGS = (
    ("np.round(x, 2, None)", {"decimals": 2, "out": None}, "round_f64"),
    ("np.round(x, 16)", {"decimals": 16}, None),
    ("np.round(x, -1)", {"decimals": -1}, None),
    ("np.round(x, np.int64(2))", {"decimals": np.int64(2)}, None),
    ("np.round(x, 2.0)", {"decimals": 2.0}, None),
    ("np.round(x, True)", {"decimals": True}, None),
)


def _spelled_round(arguments: dict, x):
    """Call `np.round(x, **arguments)`.

    Args:
        arguments: Keyword arguments of np.round.
        x: The number.

    Returns:
        What NumPy, or the binding in its place, returns or raises.
    """
    return np.round(x, **arguments)


def _filled(value: float, n: int) -> tuple:
    """Build the one argument of a unary case: random float64 values with `value` at every third element."""
    x = values("f64", n)
    x[::3] = value
    return (x,)


def round_cases() -> Iterator[Case]:
    """Yield the cases of `np.round`, `np.around` and `x.round`.

    The function hooks of np.round and np.around and the method hook of
    x.round run the binding's own loop for a plain contiguous float64 array
    of 1 to ROUND_F64_MAX_N elements, or one number (see round_number_cases),
    decimals absent or a Python int from
    0 to 15, and no `out`. A call whose arithmetic raises a flag NumPy
    reports, overflow or underflow in the multiply or a signalling NaN, goes
    to NumPy, which warns or raises. Every other call is NumPy's.
    """
    sizes_near_limit = (ROUND_F64_MAX_N - 1, ROUND_F64_MAX_N, ROUND_F64_MAX_N + 1)
    for index, decimals in enumerate(ROUND_DECIMALS):
        sizes = ROUND_SIZES if index < ROUND_FULL_SWEEP else (*FEW_SIZES, *sizes_near_limit)
        for n, cls, label, maker in value_arrays("f64", sizes):
            expect = _round_expect(n, decimals, cls)
            yield Case("round", f"np.round(x, {decimals}) f64 {label}", partial(_made, maker),
                       partial(_round_call, decimals), expect)
            yield Case("round", f"x.round({decimals}) f64 {label}", partial(_made, maker),
                       partial(_round_method, decimals), expect)
    for decimals in ROUND_DECIMALS:
        signs = np.array(ROUND_SIGNS)
        yield Case("round", f"np.round(x, {decimals}) f64 signs and ties", partial(_made, signs.copy),
                   partial(_round_call, decimals), "round_f64")
        for n in (1, 16, ROUND_F64_MAX_N):
            yield Case("round", f"np.round(x, {decimals}) f64 n={n} x=signalling and negative NaNs",
                       partial(_made, partial(unusual_nans, "f64", n)), partial(_round_call, decimals), None)
    # The guards: a flag NumPy reports sends the call to NumPy, which warns,
    # raises or stays silent as np.errstate says.
    for n in (1, 16, ROUND_F64_MAX_N):
        for decimals, value, flagged in ((2, ROUND_OVERFLOWS, True), (2, ROUND_SUBNORMAL, False),
                                          (0, ROUND_OVERFLOWS, False), (0, ROUND_SUBNORMAL, False)):
            expect = None if flagged else "round_f64"
            make = partial(_filled, value, n)
            yield Case("round", f"np.round(x, {decimals}) f64 n={n} x={value!r} every third", make,
                       partial(_round_call, decimals), expect)
            for setting in ("raise", "warn", "ignore"):
                yield Case("round", f"np.errstate(all={setting!r}) np.round(x, {decimals}) f64 n={n} x={value!r} every third",
                           make, partial(_round_errstate, setting, decimals), expect)
    spellings = (
        Spelling("np.round(x, 2)", partial(_round_call, 2)),
        Spelling("np.round(x)", np.round),
        Spelling("np.around(x, 2)", lambda x: np.around(x, 2)),
        Spelling("np.around(x)", np.around),
        Spelling("x.round(2)", partial(_round_method, 2)),
        Spelling("x.round()", lambda x: x.round()),
        Spelling("np.round(x, decimals=2)", lambda x: np.round(x, decimals=2)),
        Spelling("np.round(a=x, decimals=2)", lambda x: np.round(a=x, decimals=2)),
        Spelling("np.round(x, 2, None)", lambda x: np.round(x, 2, None)),
        Spelling("np.round(x, 2, out=None)", lambda x: np.round(x, 2, out=None)),
        Spelling("np.round(x, 0)", partial(_round_call, 0)),
        Spelling("np.round(x, 15)", partial(_round_call, 15)),
        Spelling("x.round(decimals=2)", lambda x: x.round(decimals=2)),
        Spelling("x.round(2, None)", lambda x: x.round(2, None)),
        Spelling("x.round(2, out=None)", lambda x: x.round(2, out=None)),
        Spelling("x.round(out=None, decimals=2)", lambda x: x.round(out=None, decimals=2)),
        Spelling("np.round(x, -1)", partial(_round_call, -1), NEVER),
        Spelling("np.round(x, 16)", partial(_round_call, 16), NEVER),
        Spelling("np.round(x, 2**70)", partial(_round_call, 2**70), NEVER),
        Spelling("x.round(-2)", partial(_round_method, -2), NEVER),
        Spelling("np.round(x, np.int64(2))", partial(_round_call, np.int64(2)), NEVER),
        Spelling("x.round(np.int32(2))", partial(_round_method, np.int32(2)), NEVER),
        Spelling("np.round(x, True)", partial(_round_call, True), NEVER),
        Spelling("np.round(x, 2.0)", partial(_round_call, 2.0), NEVER),
        Spelling("np.round(x, None)", partial(_round_call, None), NEVER),
        Spelling("np.round(x, '2')", partial(_round_call, "2"), NEVER),
        Spelling("np.round(x, 2, out=x)", lambda x: _round_into(x, 2, "self"), NEVER),
        Spelling("np.round(x, 2, out=fresh)", lambda x: _round_into(x, 2, "fresh"), NEVER),
        Spelling("x.round(2, out=x)", lambda x: x.round(2, out=x), NEVER),
        Spelling("x.round(2, decimals=2)", lambda x: x.round(2, decimals=2), NEVER),
        Spelling("x.round(2, None, None)", lambda x: x.round(2, None, None), NEVER),
        Spelling("x.round(bogus=1)", lambda x: x.round(bogus=1), NEVER),
        Spelling("np.round(x, 2, bogus=1)", lambda x: np.round(x, 2, bogus=1), NEVER),
    )
    for dtype in ("f64", *ROUND_NEIGHBOURS):
        kernel = "round_f64" if dtype == "f64" else None
        for n, spelling in itertools.product(ROUND_LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                # The two-dimensional layouts hold the whole rows of n elements.
                size = n // COLUMNS * COLUMNS if variant.dims == 2 else n
                # Above the limit and for an empty array the call is NumPy's.
                if expect == kernel and not 1 <= size <= ROUND_F64_MAX_N:
                    expect = None
                # np.round converts a list to an array of NumPy's choosing and
                # calls its method, which the method hook serves: a list of
                # Python floats is a float64 array, whatever the type it was
                # built from. A list has no method of its own.
                if variant.name == "list" and spelling.text.startswith("np.") and spelling.kind == TAKES:
                    expect = ANY if dtype != "f64" else _round_expect(n)
                # A zero-dimensional float64 array holds one element, whatever n.
                if variant.name == "zero_d" and kernel is not None and spelling.kind == TAKES:
                    expect = kernel
                yield Case("round", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)
    yield from round_number_cases()


# ----------------------------------------------------------------- median

# The largest float64 array whose median the binding finds by sorting a copy:
# MEDIAN_F64_SORT_MAX_N in hook_function.c. Above it the middle elements are
# selected by their bits, up to MEDIAN_F64_MAX_N elements (the selection's
# counters are 32 bits wide), which no case reaches.
MEDIAN_F64_SORT_MAX_N = 48
MEDIAN_F64_MAX_N = 2**32 - 1
# Sizes of the sweep over values: every size of the general sweep, every size
# from 1 to 9 for the odd and even cases, and the neighbours of the size at
# which sorting gives way to selection.
MEDIAN_SIZES = tuple(sorted({*VALUE_SIZES, *range(1, 10),
                             MEDIAN_F64_SORT_MAX_N - 1, MEDIAN_F64_SORT_MAX_N, MEDIAN_F64_SORT_MAX_N + 1}))
# Sizes of the sweep over layouts and spellings: empty, a short one, the
# sorting limit and one above it, and the general ones, of which the largest
# is above the count from which the binding releases the interpreter lock.
MEDIAN_LAYOUT_SIZES = (0, 16, MEDIAN_F64_SORT_MAX_N, MEDIAN_F64_SORT_MAX_N + 1, *LAYOUT_SIZES[1:])
# Element counts of the large arrays built to probe the selection, even and
# odd: above HK_NOGIL_MIN_N, and large enough that the digit holding the
# middle needs a second count on most of the data below.
MEDIAN_LARGE_SIZES = (100_000, 100_001)
# The sizes of Astropy's images in the second applications study: a 1,024 x
# 1,024 image, and one element fewer for an odd count.
MEDIAN_IMAGE_SIZES = (1_048_576, 1_048_575)
# Columns of the two-dimensional large arrays: whole rows of the even size.
MEDIAN_LARGE_COLUMNS = 8
# The smallest positive subnormal, normal and largest float64.
_DBL_TRUE_MIN, _DBL_MIN, _DBL_MAX = 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308
# The smallest positive subnormal, normal and largest float32.
_FLT_TRUE_MIN = float(np.finfo(np.float32).smallest_subnormal)
_FLT_MIN = float(np.finfo(np.float32).tiny)
_FLT_MAX = float(np.finfo(np.float32).max)
# Share of the elements set to a special value by the large makers that mix
# one in, and of those that mix two.
MEDIAN_SPECIAL_SHARE = 0.1
MEDIAN_MAJORITY_SHARE = 0.6
# How many units in the last place apart the values of the "neighbours of
# 1e9" array range over: a few hundred, so that the keys differ only in their
# lowest bits.
MEDIAN_ULP_SPAN = 300
# Mean and standard deviation of the background of an astronomical image,
# share of its pixels that are stars and mean brightness of a star, as in
# delivery/apps/astropy_timeseries.py.
MEDIAN_SKY, MEDIAN_SKY_NOISE, MEDIAN_STAR_SHARE, MEDIAN_STAR_FLUX = 100.0, 5.0, 0.02, 500.0
# Distinct whole numbers of the arrays of many ties, and of those of few.
MEDIAN_MANY_VALUES, MEDIAN_FEW_VALUES = 1000, 10
# Scale that turns normal values into subnormals: below the smallest normal.
MEDIAN_SUBNORMAL_SCALE = 1e-310
# The arrays of -1, -0.0, 0.0 and 1 in order hold one element in this many
# of each of the first three, and 1 for the rest: a median of 1.
MEDIAN_ORDERED_ZEROS_SHARE = 8
# The bits of +inf: every magnitude below it is a finite number.
F64_INF_BITS = 0x7FF0000000000000
# Element types beside float64 and float32 that np.median must leave to NumPy.
MEDIAN_NEIGHBOURS = ("i64", "i32")
# Element types beside float64 that bn.nanmedian must leave to bottleneck.
NANMEDIAN_NEIGHBOURS = ("f32", "i64", "i32")
# Small arrays that probe each guard and the cases on either side of it, as
# (label, values, whether the loop takes it). A zero median goes to NumPy
# when a negative zero is present, wherever it is; sums that overflow or
# meet infinities of both signs, and halves that underflow, go to NumPy,
# which warns or raises; infinities of one sign are taken.
MEDIAN_GUARDS = (
    ("one -0.0", (-0.0,), False),
    ("one 0.0", (0.0,), True),
    ("-0.0 and 0.0", (-0.0, 0.0), False),
    ("two -0.0", (-0.0, -0.0), False),
    ("two 0.0", (0.0, 0.0), True),
    ("-1 and 1, a zero median without -0.0", (-1.0, 1.0), True),
    ("-1, -0.0, 0.0, 1: a zero median from both zeros", (-1.0, -0.0, 0.0, 1.0), False),
    ("-1, -0.0, 1, 2: -0.0 beside a median of 0.5", (-1.0, -0.0, 1.0, 2.0), True),
    ("-0.0 away from the middle", (-0.0, 1.0, 2.0, 3.0, 4.0), True),
    ("0.0 and -0.0 with zero in the middle", (0.0, -0.0, 0.0), False),
    ("the largest two", (_DBL_MAX, _DBL_MAX), False),
    ("the largest and its negative", (_DBL_MAX, -_DBL_MAX), True),
    ("the largest three", (_DBL_MAX, _DBL_MAX, _DBL_MAX), True),
    ("inf and -inf", (np.inf, -np.inf), False),
    ("inf and inf", (np.inf, np.inf), True),
    ("-inf, -inf, 5", (-np.inf, -np.inf, 5.0), True),
    ("inf and 1", (np.inf, 1.0), True),
    ("the smallest subnormal and 0", (_DBL_TRUE_MIN, 0.0), False),
    ("two smallest subnormals", (_DBL_TRUE_MIN, _DBL_TRUE_MIN), True),
    ("three smallest subnormals and 0: an exact half", (_DBL_TRUE_MIN, _DBL_TRUE_MIN, _DBL_TRUE_MIN, 0.0), True),
    ("two zeros and two smallest subnormals", (0.0, 0.0, _DBL_TRUE_MIN, _DBL_TRUE_MIN), False),
    ("the smallest normal and 0", (_DBL_MIN, 0.0), True),
    ("the smallest normal and the next: the sum rounds, the half is exact", (_DBL_MIN, np.nextafter(_DBL_MIN, 1.0)), True),
    ("the smallest normal and the smallest subnormal: an inexact half", (_DBL_MIN, _DBL_TRUE_MIN), False),
    ("twice the smallest normal and 0", (2 * _DBL_MIN, 0.0), True),
    ("a NaN", (1.0, np.nan, 2.0), False),
    ("only NaN", (np.nan,), False),
)


def _median_expect(x: np.ndarray) -> str | None:
    """Say whether the binding's loop takes np.median on a plain contiguous float64 or float32 array.

    Args:
        x: The array, as the call receives it.

    Returns:
        "median_f64" or "median_f32" when the array has 1 to MEDIAN_F64_MAX_N
        elements, no NaN, a mean of its middle elements that raises no
        floating-point error, and no negative zero when the median is a zero;
        else None.
    """
    n = x.size
    if not 1 <= n <= MEDIAN_F64_MAX_N or np.isnan(x).any():
        return None
    is_f32 = x.dtype == np.float32
    two = np.float32(2) if is_f32 else np.float64(2)
    middle = np.sort(x.ravel())[(n - 1) // 2:n // 2 + 1]
    try:
        with np.errstate(all="raise"):
            median = middle[0] if n % 2 else (middle[0] + middle[1]) / two
    except FloatingPointError:
        return None
    if median == 0 and np.signbit(x[x == 0]).any():
        return None
    return "median_f32" if is_f32 else "median_f64"


def _median_errstate(setting: str, x):
    """Call `np.median(x)` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        x: The array.

    Returns:
        The median.
    """
    with np.errstate(all=setting):
        return np.median(x)


def _median_out(x):
    """Call `np.median(x, out=o)` into a new zero-dimensional float64 array and return it."""
    return np.median(x, out=np.empty((), np.float64))


def _median_axis_none(x):
    """Call `np.median(x, axis=None)`, Astropy's spelling.

    Args:
        x: The array.

    Returns:
        The median.
    """
    return np.median(x, axis=None)


def _shuffled(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """Shuffle an array.

    Args:
        rng: Source of the order.
        x: The array.

    Returns:
        A new array of the elements of `x` in an order drawn from `rng`.
    """
    return rng.permutation(x)


def _mixed(rng: np.random.Generator, n: int, specials: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Build normally distributed floats with special values mixed in.

    Args:
        rng: Source of the values and of where the specials go.
        n: Element count.
        specials: (value, share of the elements) pairs; the shares add up
            to at most 1.

    Returns:
        A float64 array of `n` elements, each special value at about its share.
    """
    x = rng.standard_normal(n)
    draw = rng.random(n)
    start = 0.0
    for value, share in specials:
        x[(draw >= start) & (draw < start + share)] = value
        start += share
    return x


def _middle_pair(rng: np.random.Generator, n: int, low: float, high: float) -> np.ndarray:
    """Build an array whose two middle elements are `low` and `high`, shuffled.

    For an odd count there is one more element above them, so the middle
    element is `high`.

    Args:
        rng: Source of the order.
        n: Element count, at least 2.
        low: The lower middle element; every element below it is -1.
        high: The upper middle element; every element above it is 1.

    Returns:
        A float64 array of `n` elements.
    """
    below = (n - 2) // 2
    above = n - 2 - below
    return _shuffled(rng, np.array([-1.0] * below + [low, high] + [1.0] * above))


def _swapped(x: np.ndarray, i: int, j: int) -> np.ndarray:
    """Exchange two elements of an array, in place: an array in order but for one pair.

    Args:
        x: The array, changed.
        i: Index of one element, negative from the end.
        j: Index of the other.

    Returns:
        `x`.
    """
    x[i], x[j] = x[j], x[i]
    return x


def _ordered_zero_counts(n: int) -> list[int]:
    """Say how many of -1, -0.0, 0.0 and 1 an ordered array of `n` elements holds.

    Args:
        n: Element count.

    Returns:
        The four counts, in that order: a share of MEDIAN_ORDERED_ZEROS_SHARE
        each for the first three, the rest 1.
    """
    share = n // MEDIAN_ORDERED_ZEROS_SHARE
    return [share, share, share, n - 3 * share]


def _sky(rng: np.random.Generator, n: int) -> np.ndarray:
    """Build an astronomical image's pixels, flattened: a noisy background with a few bright stars.

    Args:
        rng: Source of the values.
        n: Element count.

    Returns:
        A float64 array of `n` elements, normal about MEDIAN_SKY, with
        MEDIAN_STAR_SHARE of them brighter by an exponential amount.
    """
    x = rng.normal(MEDIAN_SKY, MEDIAN_SKY_NOISE, n)
    stars = rng.random(n) < MEDIAN_STAR_SHARE
    x[stars] += rng.exponential(MEDIAN_STAR_FLUX, stars.sum())
    return x


def _finite_bits(rng: np.random.Generator, n: int) -> np.ndarray:
    """Build float64 values from random bit patterns over every finite magnitude, of both signs.

    Args:
        rng: Source of the bits.
        n: Element count.

    Returns:
        A float64 array of `n` elements, none of them infinite or NaN.
    """
    magnitudes = rng.integers(0, F64_INF_BITS, n, dtype=np.uint64)
    signs = rng.integers(0, 2, n, dtype=np.uint64) << np.uint64(63)
    return (magnitudes | signs).view(np.float64)


# The large arrays that probe the selection, as (label, maker). A maker takes
# a random generator and an element count. Each is built at both of
# MEDIAN_LARGE_SIZES; whether the binding takes it is _median_expect's to say.
MEDIAN_LARGE_ARRAYS: tuple[tuple[str, Callable[[np.random.Generator, int], np.ndarray]], ...] = (
    ("normal", lambda rng, n: rng.standard_normal(n)),
    ("normal(100, 5): one exponent", lambda rng, n: rng.normal(MEDIAN_SKY, MEDIAN_SKY_NOISE, n)),
    ("a sky with stars", _sky),
    ("ascending", lambda rng, n: np.sort(rng.standard_normal(n))),
    ("descending", lambda rng, n: np.sort(rng.standard_normal(n))[::-1].copy()),
    ("ascending whole numbers, with ties", lambda rng, n: np.sort(rng.integers(0, MEDIAN_MANY_VALUES, n)).astype(np.float64)),
    ("descending whole numbers, with ties", lambda rng, n: np.sort(rng.integers(0, MEDIAN_MANY_VALUES, n))[::-1].astype(np.float64)),
    ("ascending but the last two swapped", lambda rng, n: _swapped(np.sort(rng.standard_normal(n)), -2, -1)),
    ("ascending but the first element the largest", lambda rng, n: _swapped(np.sort(rng.standard_normal(n)), 0, -1)),
    ("descending but the middle two swapped", lambda rng, n: _swapped(np.sort(rng.standard_normal(n))[::-1].copy(),
                                                                      n // 2 - 1, n // 2)),
    ("-1, -0.0, 0.0 and 1 in that order, a median of 1",
     lambda rng, n: np.repeat([-1.0, -0.0, 0.0, 1.0], _ordered_zero_counts(n))),
    ("1, 0.0, -0.0 and -1 in that order, a median of 1",
     lambda rng, n: np.repeat([1.0, 0.0, -0.0, -1.0], _ordered_zero_counts(n)[::-1])),
    ("ten whole numbers", lambda rng, n: rng.integers(0, MEDIAN_FEW_VALUES, n).astype(np.float64)),
    ("1.0 and 2.0, half each: the middle in two digits",
     lambda rng, n: _shuffled(rng, np.where(np.arange(n) < n // 2, 1.0, 2.0))),
    ("all equal", lambda rng, n: np.full(n, 3.5)),
    ("all 0.0", lambda rng, n: np.zeros(n)),
    ("all -0.0", lambda rng, n: np.full(n, -0.0)),
    ("-1, -0.0, 0.0 and 1: a zero median beside -0.0",
     lambda rng, n: rng.choice(np.array([-1.0, -0.0, 0.0, 1.0]), n)),
    ("-0.0 in a tenth, away from the median", lambda rng, n: _mixed(rng, n, ((-0.0, MEDIAN_SPECIAL_SHARE),)) + 2.0),
    ("+inf in a tenth", lambda rng, n: _mixed(rng, n, ((np.inf, MEDIAN_SPECIAL_SHARE),))),
    ("-inf in a tenth", lambda rng, n: _mixed(rng, n, ((-np.inf, MEDIAN_SPECIAL_SHARE),))),
    ("+inf in most: an infinite median", lambda rng, n: _mixed(rng, n, ((np.inf, MEDIAN_MAJORITY_SHARE),))),
    ("-inf and +inf in a tenth each", lambda rng, n: _mixed(rng, n, ((-np.inf, MEDIAN_SPECIAL_SHARE),
                                                                     (np.inf, MEDIAN_SPECIAL_SHARE)))),
    ("-inf and +inf, half each", lambda rng, n: _shuffled(rng, np.where(np.arange(n) < n // 2, -np.inf, np.inf))),
    ("the largest in most: a sum that overflows", lambda rng, n: _mixed(rng, n, ((_DBL_MAX, MEDIAN_MAJORITY_SHARE),))),
    ("subnormals", lambda rng, n: rng.standard_normal(n) * MEDIAN_SUBNORMAL_SCALE),
    ("0.0 and the smallest subnormal in the middle: a half that underflows",
     lambda rng, n: _middle_pair(rng, n, 0.0, _DBL_TRUE_MIN)),
    ("the smallest subnormal twice in the middle: an exact half",
     lambda rng, n: _middle_pair(rng, n, _DBL_TRUE_MIN, _DBL_TRUE_MIN)),
    ("the smallest subnormal and the smallest normal in the middle",
     lambda rng, n: _middle_pair(rng, n, _DBL_TRUE_MIN, _DBL_MIN)),
    ("neighbours of 1e9: keys that differ in their lowest bits",
     lambda rng, n: 1e9 + rng.integers(0, MEDIAN_ULP_SPAN, n) * np.spacing(1e9)),
    ("random bits of every finite magnitude", _finite_bits),
    ("a NaN at the end", lambda rng, n: np.append(rng.standard_normal(n - 1), np.nan)),
)


def _median_large(maker: Callable[[np.random.Generator, int], np.ndarray], n: int,
                  shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Build one of MEDIAN_LARGE_ARRAYS, the same every time.

    Args:
        maker: The array's maker.
        n: Element count asked for. The middle-pair makers build the even
            count below an odd one.
        shape: Shape to give the array, or None for one dimension.

    Returns:
        A new contiguous float64 array.
    """
    x = np.ascontiguousarray(maker(np.random.default_rng(SEED), n), dtype=np.float64)
    return x.reshape(shape) if shape is not None else x


def median_large_cases() -> Iterator[Case]:
    """Yield the cases of `np.median` on large arrays, where the binding selects the middle by bits.

    Every array of MEDIAN_LARGE_ARRAYS at both of MEDIAN_LARGE_SIZES, by
    position and with axis=None by keyword, and in two dimensions at the even
    size; those whose mean of the middle may raise, also under np.errstate.
    An image of the size Astropy's are in the applications study, flat and
    as a square, and a normal array of the same sizes.
    """
    for (label, maker), n in itertools.product(MEDIAN_LARGE_ARRAYS, MEDIAN_LARGE_SIZES):
        make = partial(_median_large, maker, n)
        expect = _median_expect(make())
        built = partial(_made, make)
        yield Case("median", f"np.median(x) f64 n={n} x={label}", built, np.median, expect)
        yield Case("median", f"np.median(x, axis=None) f64 n={n} x={label}", built, _median_axis_none, expect)
        if n % MEDIAN_LARGE_COLUMNS == 0:
            rows = partial(_median_large, maker, n, (-1, MEDIAN_LARGE_COLUMNS))
            yield Case("median", f"np.median(x) f64 two dimensions n={n} x={label}", partial(_made, rows),
                       np.median, expect)
        if expect is None:
            for setting in ("raise", "warn"):
                yield Case("median", f"np.errstate(all={setting!r}) np.median(x) f64 n={n} x={label}", built,
                           partial(_median_errstate, setting), expect)
    for n in MEDIAN_IMAGE_SIZES:
        for label, maker in (("normal", MEDIAN_LARGE_ARRAYS[0][1]), ("a sky with stars", _sky)):
            make = partial(_median_large, maker, n)
            yield Case("median", f"np.median(x) f64 n={n} x={label}", partial(_made, make), np.median,
                       _median_expect(make()))
        side = math.isqrt(n)
        if side * side == n:
            square = partial(_median_large, _sky, n, (side, side))
            yield Case("median", f"np.median(x, axis=None) f64 {side} x {side} x=a sky with stars",
                       partial(_made, square), _median_axis_none, _median_expect(square()))


# Fewest elements for which the selection first tests a sample for order and,
# on data in order at its scale, selects from a band of values around the
# middle: MEDIAN_BAND_MIN_N in hook_function.c. Elements of the sample, taken
# at the middle of each of as many equal steps: MEDIAN_SAMPLE.
MEDIAN_BAND_MIN_N = 2048
MEDIAN_SAMPLE = 64
# Sizes of the arrays nearly in order: either side of MEDIAN_BAND_MIN_N, a few
# steps above it, and the large sizes, even and odd.
MEDIAN_BAND_SIZES = (MEDIAN_BAND_MIN_N - 1, MEDIAN_BAND_MIN_N, MEDIAN_BAND_MIN_N + 1, 4097, *MEDIAN_LARGE_SIZES)
# Standard deviations of the noise added to sorted normal values: one the
# sample sees as in order, one near the most disorder it accepts, and one
# beyond it.
MEDIAN_BAND_NOISES = (0.01, 0.03, 0.1)
# Share of the middle of a sorted array set to one value, so that the band
# holds more than the quarter of the array its buffer takes.
MEDIAN_BAND_FLAT_SHARE = 0.6
# The sample steps from which the "sample above the rest" array raises its
# sampled elements past every other element: the sample stays in order, and
# the band, from its middle, lies above the middle ranks.
MEDIAN_BAND_RAISED_FROM = MEDIAN_SAMPLE // 4
# NaNs the band's read must find, as (name, bits): a quiet one, a signalling
# one, which an integer test raises no flag for, and a negative one, whose
# key lies below every number's rather than above.
MEDIAN_BAND_NANS = (("a NaN", 0x7FF8000000000000), ("a signalling NaN", _UNUSUAL_NANS[8][1]),
                    ("a negative NaN", _UNUSUAL_NANS[8][2]))


def _noisy_sorted(noise: float, descending: bool, rng: np.random.Generator, n: int) -> np.ndarray:
    """Return sorted normal values with normal noise added: data nearly in order.

    Args:
        noise: Standard deviation of the noise.
        descending: Whether the values are sorted descending.
        rng: Source of the values.
        n: Element count.

    Returns:
        A float64 array of `n` elements.
    """
    x = np.sort(rng.standard_normal(n))
    return (x[::-1] if descending else x) + rng.normal(0.0, noise, n)


def _flat_middle(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return sorted noisy values whose middle MEDIAN_BAND_FLAT_SHARE is one value: a band too wide for its buffer.

    Args:
        rng: Source of the values.
        n: Element count.

    Returns:
        A float64 array of `n` elements.
    """
    x = _noisy_sorted(MEDIAN_BAND_NOISES[0], False, rng, n)
    edge = int(n * (1 - MEDIAN_BAND_FLAT_SHARE) / 2)
    x[edge:n - edge] = 0.5
    return x


def _sample_raised(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return ascending values whose sampled elements from MEDIAN_BAND_RAISED_FROM on exceed all others.

    The sample, at the middle of each of MEDIAN_SAMPLE steps as the binding
    takes it, stays in order, so the band is tried; its bounds come from the
    raised elements, so it holds neither middle rank, and the selection goes
    on to count the whole array.

    Args:
        rng: Unused; the values are fixed.
        n: Element count.

    Returns:
        A float64 array of `n` elements.
    """
    x = np.arange(n, dtype=np.float64)
    for j in range(MEDIAN_BAND_RAISED_FROM, MEDIAN_SAMPLE):
        x[(2 * j + 1) * n // (2 * MEDIAN_SAMPLE)] += n
    return x


def _with_bits_at(maker: Callable[[np.random.Generator, int], np.ndarray], index: int, bits: int,
                  rng: np.random.Generator, n: int) -> np.ndarray:
    """Return an array from `maker` with the element at `index` set to the float64 of `bits`.

    Args:
        maker: The array's maker.
        index: Where the element goes; index 1 is never in the sample.
        bits: The element's 64 bits, such as those of a signalling NaN.
        rng: Source of the values.
        n: Element count.

    Returns:
        A float64 array of `n` elements.
    """
    x = np.asarray(maker(rng, n), np.float64).copy()
    x.view(np.uint64)[index] = bits
    return x


# Arrays in order or nearly so, as (label, maker), each built at every size of
# MEDIAN_BAND_SIZES: the paths of the band (taken, in order, missed,
# overflowing) and a NaN found by its read.
MEDIAN_BAND_ARRAYS: tuple[tuple[str, Callable[[np.random.Generator, int], np.ndarray]], ...] = (
    *((f"ascending plus normal(0, {noise})", partial(_noisy_sorted, noise, False)) for noise in MEDIAN_BAND_NOISES),
    ("descending plus normal(0, 0.01)", partial(_noisy_sorted, MEDIAN_BAND_NOISES[0], True)),
    ("ascending", lambda rng, n: np.sort(rng.standard_normal(n))),
    ("descending", lambda rng, n: np.sort(rng.standard_normal(n))[::-1].copy()),
    ("ascending whole numbers, with ties", lambda rng, n: np.sort(rng.integers(0, MEDIAN_MANY_VALUES, n)).astype(np.float64)),
    ("nearly in order between -inf and +inf",
     lambda rng, n: np.concatenate(([-np.inf], _noisy_sorted(MEDIAN_BAND_NOISES[0], False, rng, n - 2), [np.inf]))),
    ("-1, -0.0, 0.0 and 1 in that order, a median of 1",
     lambda rng, n: np.repeat([-1.0, -0.0, 0.0, 1.0], _ordered_zero_counts(n))),
    ("nearly in order, the middle flat: the band overflows", _flat_middle),
    ("the sample above the rest: the band misses", _sample_raised),
    *((f"nearly in order, {name} outside the sample",
       partial(_with_bits_at, partial(_noisy_sorted, MEDIAN_BAND_NOISES[0], False), 1, bits))
      for name, bits in MEDIAN_BAND_NANS),
)


def median_band_arrays() -> Iterator[tuple[int, str, Callable[[], np.ndarray]]]:
    """Yield each array of MEDIAN_BAND_ARRAYS at each size of MEDIAN_BAND_SIZES.

    Returns:
        (element count, label, maker) triples; the maker builds the same
        array every time.
    """
    for (label, maker), n in itertools.product(MEDIAN_BAND_ARRAYS, MEDIAN_BAND_SIZES):
        yield n, label, partial(_median_large, maker, n)


def median_cases() -> Iterator[Case]:
    """Yield the cases of `np.median`.

    The function hook runs the binding's own loop for `np.median(x)` and
    `np.median(x, axis=None)`, a plain contiguous float64 array of any shape
    with at least one element and no NaN, when the mean of its middle
    elements raises nothing NumPy reports and the median is not a zero
    beside a negative zero. Every other call is NumPy's.
    """
    yield from median_large_cases()
    for n, label, make in median_band_arrays():
        yield Case("median", f"np.median(x) f64 n={n} x={label}", partial(_made, make), np.median,
                   _median_expect(make()))
    for n, _, label, maker in value_arrays("f64", MEDIAN_SIZES):
        yield Case("median", f"np.median(x) f64 {label}", partial(_made, maker), np.median, _median_expect(maker()))
        cube = n % 4 == 0 and n >= 4
        if cube:
            shaped = partial(np.reshape, maker(), (-1, 2, 2))
            yield Case("median", f"np.median(x) f64 three dimensions {label}", partial(_made, shaped), np.median,
                       _median_expect(maker()))
    for label, numbers, taken in MEDIAN_GUARDS:
        x = np.array(numbers, np.float64)
        expect = "median_f64" if taken else None
        make = partial(_made, x.copy)
        yield Case("median", f"np.median(x) f64 {label}", make, np.median, expect)
        for setting in ("raise", "warn", "ignore"):
            yield Case("median", f"np.errstate(all={setting!r}) np.median(x) f64 {label}", make,
                       partial(_median_errstate, setting), expect)
    f32_guards = (
        ("one -0.0", (-0.0,), False),
        ("one 0.0", (0.0,), True),
        ("-0.0 and 0.0", (-0.0, 0.0), False),
        ("-1 and 1", (-1.0, 1.0), True),
        ("-1, -0.0, 0.0, 1", (-1.0, -0.0, 0.0, 1.0), False),
        ("the largest two", (_FLT_MAX, _FLT_MAX), False),
        ("the largest and its negative", (_FLT_MAX, -_FLT_MAX), True),
        ("the largest three", (_FLT_MAX, _FLT_MAX, _FLT_MAX), True),
        ("inf and -inf", (np.inf, -np.inf), False),
        ("inf and 1", (np.inf, 1.0), True),
        ("the smallest subnormal and 0", (_FLT_TRUE_MIN, 0.0), False),
        ("the smallest normal and 0", (_FLT_MIN, 0.0), True),
        ("the smallest normal and subnormal", (_FLT_MIN, _FLT_TRUE_MIN), False),
        ("a NaN", (1.0, np.nan, 2.0), False),
    )
    for label, numbers, taken in f32_guards:
        x = np.array(numbers, np.float32)
        expect = "median_f32" if taken else None
        make = partial(_made, x.copy)
        yield Case("median", f"np.median(x) f32 {label}", make, np.median, expect)
        for setting in ("raise", "warn", "ignore"):
            yield Case("median", f"np.errstate(all={setting!r}) np.median(x) f32 {label}", make,
                       partial(_median_errstate, setting), expect)
    for n, _, label, maker in value_arrays("f32", MEDIAN_SIZES):
        yield Case("median", f"np.median(x) f32 {label}", partial(_made, maker), np.median, _median_expect(maker()))
    for n in MEDIAN_LARGE_SIZES:
        make = lambda n=n: np.random.default_rng(SEED).standard_normal(n).astype(np.float32)
        yield Case("median", f"np.median(x) f32 n={n} x=normal", partial(_made, make), np.median, _median_expect(make()))
        make_ord = lambda n=n: np.sort(np.random.default_rng(SEED).standard_normal(n).astype(np.float32))
        yield Case("median", f"np.median(x) f32 n={n} x=ascending", partial(_made, make_ord), np.median,
                   _median_expect(make_ord()))
    for n in (1, 2, 16, MEDIAN_F64_SORT_MAX_N, MEDIAN_F64_SORT_MAX_N + 1, *MEDIAN_LARGE_SIZES):
        yield Case("median", f"np.median(x) f64 n={n} x=signalling and negative NaNs",
                   partial(_made, partial(unusual_nans, "f64", n)), np.median, None)
        yield Case("median", f"np.median(x) f32 n={n} x=signalling and negative NaNs",
                   partial(_made, partial(unusual_nans, "f32", n)), np.median, None)
    spellings = (
        Spelling("np.median(x)", np.median),
        Spelling("np.median(a=x)", lambda x: np.median(a=x), NEVER),
        Spelling("np.median(x, None)", lambda x: np.median(x, None)),
        Spelling("np.median(x, axis=None)", _median_axis_none),
        Spelling("np.median(x, None, None)", lambda x: np.median(x, None, None), NEVER),
        Spelling("np.median(x, axis=None, keepdims=False)", lambda x: np.median(x, axis=None, keepdims=False), NEVER),
        Spelling("np.median(x, keepdims=False, axis=None)", lambda x: np.median(x, keepdims=False, axis=None), NEVER),
        Spelling("np.median(x, axis=0)", lambda x: np.median(x, axis=0), NEVER),
        Spelling("np.median(x, axis=-1)", lambda x: np.median(x, axis=-1), NEVER),
        Spelling("np.median(x, out=o)", _median_out, NEVER),
        Spelling("np.median(x, overwrite_input=True)", lambda x: np.median(x, overwrite_input=True), NEVER),
        Spelling("np.median(x, overwrite_input=False)", lambda x: np.median(x, overwrite_input=False), NEVER),
        Spelling("np.median(x, keepdims=True)", lambda x: np.median(x, keepdims=True), NEVER),
        Spelling("np.median(x, keepdims=False)", lambda x: np.median(x, keepdims=False), NEVER),
        Spelling("np.median(x, bogus=1)", lambda x: np.median(x, bogus=1), NEVER),
        Spelling("np.nanmedian(x)", np.nanmedian, NEVER),
        Spelling("np.percentile(x, 50)", lambda x: np.percentile(x, 50), NEVER),
    )
    for dtype in ("f64", "f32", *MEDIAN_NEIGHBOURS):
        kernel = "median_f64" if dtype == "f64" else "median_f32" if dtype == "f32" else None
        for n, spelling in itertools.product(MEDIAN_LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                # The two-dimensional layouts hold the whole rows of n elements.
                size = n // COLUMNS * COLUMNS if variant.dims == 2 else n
                if expect == kernel and not 1 <= size <= MEDIAN_F64_MAX_N:
                    expect = None
                yield Case("median", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)


# -------------------------------------------------- nanmean, nanvar, nanstd

# Element type (spec name) -> the kernel that serves np.nanmean, and the one
# that serves np.nanvar and np.nanstd.
NANMEAN_KERNELS = {"f64": "nanmean_f64"}
NANVAR_KERNELS = {"f64": "nanvar_f64"}
# Element types neither has a kernel for: float32, and an integer type, whose
# nan functions are np.mean, np.var and np.std.
NAN_NEIGHBOURS = ("f32", "i64")
# Sizes of the sweeps over NaN densities and over the values of ddof: either
# side of NumPy's blocks of 8 and 128 elements and of its first splits, and
# either side of the size from which the hook releases the interpreter lock.
NAN_BLOCK_SIZES = (1, 2, 7, 8, 9, 15, 16, 17, 127, 128, 129, 135, 136, 137, 255, 256, 257, 1023, 1024, 1025,
                   8191, 8192, 8193, 100003)
# Shares of NaN in the density sweep: none, a few, half, nearly all, all.
NAN_DENSITIES = (0.0, 0.01, 0.5, 0.99, 1.0)
# Values of ddof given by keyword: NumPy's default, the sample variance, more
# than one, a negative one, and the largest the binding takes, which leaves no
# degree of freedom; one beyond it, and a float, a NumPy integer and a bool,
# which are NumPy's.
NAN_DDOFS_TAKEN = (0, 1, 2, -1)
NAN_DDOF_LIMIT = 1 << 32
# Small arrays at the edges of what the kernels take, as (label, values).
NAN_EDGES = (
    ("one NaN", (np.nan,)),
    ("one -0.0", (-0.0,)),
    ("-0.0 and NaN", (-0.0, np.nan)),
    ("nine -0.0 and a NaN", (-0.0,) * 9 + (np.nan,)),
    ("-0.0 and 0.0", (-0.0, 0.0)),
    ("inf", (np.inf, 1.0, np.nan)),
    ("inf and -inf", (np.inf, -np.inf, np.nan)),
    ("the largest twice: the sum overflows", (_DBL_MAX, _DBL_MAX, np.nan)),
    ("the largest and its negative: a square overflows", (_DBL_MAX, -_DBL_MAX)),
    ("the smallest subnormal and NaN", (_DBL_TRUE_MIN, np.nan)),
    ("the smallest subnormal and 0: the mean underflows", (_DBL_TRUE_MIN, 0.0)),
    ("two smallest normals and a NaN", (_DBL_MIN, _DBL_MIN, np.nan)),
    ("1e-200 and 2e-200: the squares underflow", (1e-200, 2e-200)),
)


def _nan_spec_classes(kernel: str) -> dict[str, Callable]:
    """Return the value classes a nan kernel's spec gives its input, by name."""
    return dict(spec(kernel).args[0].classes)


def _nan_expect(kernel: str, call: Callable, x: object) -> str | None:
    """Say whether the binding takes a call of np.nanmean, np.nanvar or np.nanstd on an array it accepts.

    The binding takes the call when the kernel's result is finite and its
    arithmetic raised none of the flags NumPy reports. The kernel makes
    NumPy's operations, except that it compares a signalling NaN where NumPy's
    isnan does not, and it divides 0 by 0 for the mean of no element where
    NumPy does so under np.errstate(invalid="ignore"). So it is NumPy's own
    call, run with every floating-point error raised and every warning an
    error, that says whether the arithmetic raises.

    Args:
        kernel: The kernel that would take the call.
        call: Makes the call on the array.
        x: The array, which the binding accepts by its type and layout.

    Returns:
        `kernel`, or None when the call is NumPy's.
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    bits = a.view(np.uint64)
    signalling = np.isnan(a) & ((bits & np.uint64(1 << 51)) == 0)
    if signalling.any() or np.isnan(a).all():
        return None
    try:
        with warnings.catch_warnings(), np.errstate(all="raise"):
            warnings.simplefilter("error", RuntimeWarning)
            result = call(x)
    except (FloatingPointError, RuntimeWarning):
        return None
    return kernel if np.isfinite(result) else None


def _nan_dense(n: int, share: float) -> np.ndarray:
    """Build random float64 values with a share of them NaN, at random places.

    Args:
        n: Element count.
        share: Share of the elements that are NaN, from 0 to 1.

    Returns:
        A contiguous array; the same arguments always give the same array.
    """
    x = values("f64", n)
    x[np.random.default_rng(SEED).random(n) < share] = np.nan
    return x


def _nan_shaped(build: Callable[[np.ndarray], np.ndarray], shape: tuple[int, ...], maker: Callable[[], np.ndarray]) -> np.ndarray:
    """Return an array of a maker's values reshaped and laid out by `build`."""
    return build(maker().reshape(shape))


def _nanmean_out(x):
    """Call `np.nanmean(x, out=o)` into a new zero-dimensional float64 array and return it."""
    return np.nanmean(x, out=np.empty((), np.float64))


def _nanvar_out(function: Callable, x):
    """Call `function(x, out=o)` into a new zero-dimensional float64 array and return it."""
    return function(x, out=np.empty((), np.float64))


def _nanvar_mean(function: Callable, x):
    """Call `function(x, mean=m)` with NumPy's own mean, kept as an array of the same dimensions."""
    return function(x, mean=np.nanmean(x, keepdims=True))


def _nan_where(function: Callable, x):
    """Call `function(x, where=w)` with a mask that is True everywhere."""
    return function(x, where=np.ones(np.shape(x), bool))


def _nan_errstate(setting: str, call: Callable, x):
    """Make a call with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        call: Makes the call on the array.
        x: The array.

    Returns:
        What the call returned.
    """
    with np.errstate(all=setting):
        return call(x)


def _nan_spellings(function: Callable) -> tuple[Spelling, ...]:
    """Return the ways of writing a call of np.nanmean, np.nanvar or np.nanstd that the sweeps over layouts make.

    Args:
        function: np.nanmean, np.nanvar or np.nanstd.

    Returns:
        The spellings, those the kernel takes first.
    """
    name = f"np.{function.__name__}"
    variance = function is not np.nanmean
    spellings = [
        Spelling(f"{name}(x)", function),
        Spelling(f"{name}(a=x)", lambda x: function(a=x), sweep_values=False),
        Spelling(f"{name}(x, None)", lambda x: function(x, None), sweep_values=False),
        Spelling(f"{name}(x, axis=None)", lambda x: function(x, axis=None), sweep_values=False),
        Spelling(f"{name}(x, axis=0)", lambda x: function(x, axis=0), any_shape=False, sweep_values=False),
        Spelling(f"{name}(x, axis=-1)", lambda x: function(x, axis=-1), any_shape=False, sweep_values=False),
        Spelling(f"{name}(x, dtype=None, out=None)", lambda x: function(x, dtype=None, out=None), sweep_values=False),
        Spelling(f"{name}(x, keepdims=False)", lambda x: function(x, keepdims=False), sweep_values=False),
        Spelling(f"{name}(x, axis=1)", lambda x: function(x, axis=1), NEVER),
        Spelling(f"{name}(x, axis=np.int64(0))", lambda x: function(x, axis=np.int64(0)), NEVER),
        Spelling(f"{name}(x, axis=(0,))", lambda x: function(x, axis=(0,)), NEVER),
        Spelling(f"{name}(x, dtype=np.float64)", lambda x: function(x, dtype=np.float64), NEVER),
        Spelling(f"{name}(x, dtype=np.float32)", lambda x: function(x, dtype=np.float32), NEVER),
        Spelling(f"{name}(x, out=o)", partial(_nanvar_out, function), NEVER),
        Spelling(f"{name}(x, keepdims=True)", lambda x: function(x, keepdims=True), NEVER),
        Spelling(f"{name}(x, where=w)", partial(_nan_where, function), NEVER),
        Spelling(f"{name}(x, where=True)", lambda x: function(x, where=True), NEVER),
        Spelling(f"{name}(x, bogus=1)", lambda x: function(x, bogus=1), NEVER),
    ]
    if variance:
        spellings[1:1] = [
            Spelling(f"{name}(x, ddof=1)", lambda x: function(x, ddof=1)),
            Spelling(f"{name}(x, None, None, None, 1, False)", lambda x: function(x, None, None, None, 1, False),
                     sweep_values=False),
        ]
        spellings += [
            Spelling(f"{name}(x, ddof=1.0)", lambda x: function(x, ddof=1.0), NEVER),
            Spelling(f"{name}(x, ddof=np.int64(1))", lambda x: function(x, ddof=np.int64(1)), NEVER),
            Spelling(f"{name}(x, ddof=True)", lambda x: function(x, ddof=True), NEVER),
            Spelling(f"{name}(x, ddof={NAN_DDOF_LIMIT + 1})", lambda x: function(x, ddof=NAN_DDOF_LIMIT + 1), NEVER),
            Spelling(f"{name}(x, correction=1)", lambda x: function(x, correction=1), NEVER),
            Spelling(f"{name}(x, mean=m)", partial(_nanvar_mean, function), NEVER),
        ]
    else:
        spellings.insert(1, Spelling(f"{name}(x, None, None, None, False)", lambda x: function(x, None, None, None, False),
                                     sweep_values=False))
    return tuple(spellings)


# Layouts (VARIANTS by name) the nan hooks take: exactly an ndarray in native
# byte order, C- or F-contiguous, aligned or not, of any number of dimensions.
NAN_TAKEN_LAYOUTS = frozenset({"contiguous", "misaligned", "readonly", "rows", "fortran_rows", "zero_d"})


def _nan_layout_expect(kernel: str | None, spelling: Spelling, variant: Variant, x: object) -> str | None:
    """Say whether the binding takes a call on an array of one of VARIANTS.

    Args:
        kernel: The kernel for the array's element type, or None.
        spelling: How the call is written.
        variant: How the array is laid out.
        x: The array as built.

    Returns:
        The kernel name, None, or ANY.
    """
    if kernel is None or spelling.kind == NEVER:
        return None
    if not variant.predictable:
        return ANY
    if variant.name not in NAN_TAKEN_LAYOUTS or np.size(x) == 0:
        return None
    if variant.dims != 1 and not spelling.any_shape:
        return None
    return _nan_expect(kernel, spelling.call, x)


def nan_cases(function: Callable) -> Iterator[Case]:
    """Yield the cases of np.nanmean, or of np.nanvar or np.nanstd.

    The function hook takes a float64 ndarray in native byte order, C- or
    F-contiguous, of at least one element, with axis absent or None (or 0 or
    -1 for one dimension), dtype and out absent or None, keepdims unset or
    False, where (and for the variance mean and correction) unset, and ddof a
    Python int; when the kernel's result is finite and its arithmetic raised
    nothing NumPy reports. See hook_function.c.

    Args:
        function: np.nanmean, np.nanvar or np.nanstd. The cases of the last
            two are counted under nanvar.
    """
    mean = function is np.nanmean
    operation, kernel = ("nanmean", "nanmean_f64") if mean else ("nanvar", "nanvar_f64")
    name = f"np.{function.__name__}"
    calls = [(f"{name}(x)", function)]
    if not mean:
        calls.append((f"{name}(x, ddof=1)", lambda x: function(x, ddof=1)))
    # Every value class of the judge and of the kernel's spec, at every size.
    own = _nan_spec_classes(kernel)
    for text, call in calls:
        for n, _, label, maker in value_arrays("f64"):
            yield Case(operation, f"{text} f64 {label}", partial(_made, maker), call, _nan_expect(kernel, call, maker()))
        for n in VALUE_SIZES:
            for cls, make in own.items():
                maker = partial(make, values("f64", n))
                yield Case(operation, f"{text} f64 n={n} x={cls}", partial(_made, maker), call,
                           _nan_expect(kernel, call, maker()))
    # NaN densities at the sizes where NumPy's order changes, in one
    # dimension and as C- and F-ordered matrices and a C-ordered cube.
    for n, share in itertools.product(NAN_BLOCK_SIZES, NAN_DENSITIES):
        maker = partial(_nan_dense, n, share)
        for text, call in calls:
            yield Case(operation, f"{text} f64 n={n} NaN share {share}", partial(_made, maker), call,
                       _nan_expect(kernel, call, maker()))
        if n % 4 == 0:
            for layout, build, shape in (("C matrix", np.ascontiguousarray, (-1, 4)),
                                         ("F matrix", np.asfortranarray, (-1, 4)),
                                         ("C cube", np.ascontiguousarray, (-1, 2, 2))):
                shaped = partial(_nan_shaped, build, shape, maker)
                yield Case(operation, f"{name}(x) f64 n={n} {layout} NaN share {share}", partial(_made, shaped),
                           function, _nan_expect(kernel, function, shaped()))
    # Values of ddof, the largest taken among them.
    if not mean:
        for n, ddof in itertools.product(FEW_SIZES, (*NAN_DDOFS_TAKEN, NAN_DDOF_LIMIT, -NAN_DDOF_LIMIT)):
            call = partial(lambda d, x: function(x, ddof=d), ddof)
            maker = partial(_nan_dense, n, 0.5)
            yield Case(operation, f"{name}(x, ddof={ddof}) f64 n={n} NaN share 0.5", partial(_made, maker), call,
                       _nan_expect(kernel, call, maker()))
        # As many numbers as ddof, and one more.
        for count in (1, 2, 3):
            x = np.array([1.5] * count + [np.nan] * 3)
            for ddof in (count - 1, count):
                call = partial(lambda d, x: function(x, ddof=d), ddof)
                yield Case(operation, f"{name}(x, ddof={ddof}) f64 {count} numbers and 3 NaN", partial(_made, x.copy),
                           call, _nan_expect(kernel, call, x))
        # Every element NaN and a negative ddof: NumPy answers 0 with no
        # warning, after a mean of 0 / 0 the kernel raises invalid for.
        x = np.full(9, np.nan)
        call = partial(lambda d, x: function(x, ddof=d), -1)
        yield Case(operation, f"{name}(x, ddof=-1) f64 every element NaN", partial(_made, x.copy), call, None)
    # Signed zeros, infinities, overflow and underflow, and each under every
    # setting of np.errstate.
    for label, numbers in NAN_EDGES:
        x = np.array(numbers, np.float64)
        for text, call in calls:
            expect = _nan_expect(kernel, call, x)
            yield Case(operation, f"{text} f64 {label}", partial(_made, x.copy), call, expect)
            for setting in ("raise", "warn", "ignore"):
                yield Case(operation, f"np.errstate(all={setting!r}) {text} f64 {label}", partial(_made, x.copy),
                           partial(_nan_errstate, setting, call), expect)
    for n in (1, 2, 16, 1000, 100003):
        for text, call in calls:
            yield Case(operation, f"{text} f64 n={n} x=signalling and negative NaNs",
                       partial(_made, partial(unusual_nans, "f64", n)), call, None)
    # Every spelling on every layout, for float64 and its neighbours.
    kernels = NANMEAN_KERNELS if mean else NANVAR_KERNELS
    for dtype in (*kernels, *NAN_NEIGHBOURS):
        own_kernel = kernels.get(dtype)
        for n, spelling in itertools.product(LAYOUT_SIZES, _nan_spellings(function)):
            for variant in variants_for(dtype, n):
                maker = partial(_nan_layout_values, dtype, n, variant)
                yield Case(operation, f"{spelling.text} {dtype} n={n} layout={variant.name}", maker, spelling.call,
                           _nan_layout_expect(own_kernel, spelling, variant, maker()[0]))
        for spelling in _nan_spellings(function):
            yield Case(operation, f"{spelling.text} {dtype} n=0", partial(_built, dtype, 0, CONTIGUOUS),
                       spelling.call, None)


def _nan_layout_values(dtype: str, n: int, variant: Variant) -> tuple:
    """Build the one argument of a layout case: values with a NaN in five, from the third, for a float type, in a variant."""
    x = values(dtype, n)
    if x.dtype.kind == "f":
        x[2::5] = np.nan
    return (variant.build(x),)


def nanvar_cases() -> Iterator[Case]:
    """Yield the cases of np.nanvar and np.nanstd, which the nanvar_f64 kernel serves."""
    yield from nan_cases(np.nanvar)
    yield from nan_cases(np.nanstd)


# ------------------------------------------------- quantile and percentile

# Most quantiles one call may ask for and still be answered by the binding
# (QUANTILE_MAX_COUNT in hook_function.c).
QUANTILE_MAX_COUNT = 4096
# Sizes of the sweep over values: one and two elements, either side of a
# block of eight, of the 64 candidates that are sorted rather than counted, of
# the 4,096 elements from which the selection counts into eight sets, and of
# the count from which the binding releases the interpreter lock.
QUANTILE_SIZES = (1, 2, 3, 7, 8, 9, 16, 17, 63, 64, 65, 100, 1000, 4095, 4096, 4097, 8191, 8192, 8193, 20000)
# The quantiles of the sweep over values, as (label, q of np.quantile, q of
# np.percentile): one in the middle and one between elements, the deciles
# with both ends, a list, whole numbers (np.quantile then takes elements
# without arithmetic), both ends as floats, and a negative zero, whose
# virtual index -0.0 NumPy carries into the weight.
QUANTILE_SWEEP: tuple[tuple[str, object, object], ...] = (
    ("one", 0.5, 50),
    ("a third", 1 / 3, 100 / 3),
    ("deciles", np.linspace(0, 1, 11), np.linspace(0, 100, 11)),
    ("a list", [0.25, 0.75], [25.0, 75.0]),
    ("whole numbers", [0, 1], [0, 100]),
    ("0.0", 0.0, 0.0),
    ("1.0", 1.0, 100.0),
    ("-0.0", -0.0, -0.0),
)
# The quantiles of the large arrays, as for QUANTILE_SWEEP.
QUANTILE_LARGE: tuple[tuple[str, object, object], ...] = (
    ("one", 0.5, 50),
    ("deciles", np.linspace(0, 1, 11), np.linspace(0, 100, 11)),
    ("1% and 99%", [0.01, 0.99], [1, 99]),
)
# Element count of the array the forms of q are tried on, above
# HK_NOGIL_MIN_N, and of the short and single-element ones beside it.
QUANTILE_FORM_SIZES = (1, 16, 20000)
# Standard deviation of the noise added to sorted normal values for the
# arrays nearly in order (issue 231), and the step of the smooth curve.
QUANTILE_NEARLY_NOISE = 0.01
QUANTILE_CURVE_STEP = 0.001
# Element count of the arrays of pandas' shape, (1, n) and its transpose.
QUANTILE_PANDAS_N = 20000


# Largest integer represented exactly in float32 (HK_EXACT_FLOAT32_INT_LIMIT).
_EXACT_FLOAT32_INT_LIMIT = 1 << 24
# Smallest float64 magnitude that overflows float32 when cast.
_FLOAT32_OVERFLOW = 3.4028235677973366e38


# NumPy 2.3 casts scalar float/np.float64 q in np.quantile and weak scalar q
# in np.percentile to float32 for float32 inputs; NumPy 2.4+ uses weak-scalar
# promotion instead. Mirror prepare_quantile / prepare_percentile.
_QUANTILE_F32_CASTS_SCALAR_Q = np.quantile(np.array([1.0, 2.0], np.float32), np.float64(0.3)).dtype == np.float32
_PERCENTILE_F32_CASTS_WEAK_Q = (
    np.percentile(np.arange(49, dtype=np.float32), 30.0)
    == np.float32(np.float32(48.0) * (np.float32(30.0) / np.float32(100.0)))
)
# NumPy 2.6 computes _get_gamma as `virtual - np.floor(virtual)` instead of
# `virtual - previous_index`, flipping np.quantile([-0.0], 0.0) from -0.0 to +0.0.
# Mirror probe_quantile_gamma_uses_floor in hook_function.c.
_QUANTILE_GAMMA_USES_FLOOR = not bool(np.signbit(np.quantile(np.array([-0.0], dtype=np.float64), 0.0)))


def _quantile_q_values(q: object, percent: bool, input_f32: bool = False) -> tuple[list[float], bool, bool, bool] | None:
    """Read q as the binding reads it (quantile_read in hook_function.c).

    Args:
        q: The quantiles as the call gives them.
        percent: True for np.percentile, whose q is in hundredths.
        input_f32: True when the data array is float32.

    Returns:
        (values, whole, weak_q, q_is_f32), or None when the binding leaves
        the call to NumPy for its q.
    """
    whole_max = 100 if percent else 1
    array = type(q) is np.ndarray
    weak_q = False
    q_is_f32 = False
    if type(q) in (list, tuple):
        items = list(q)
    elif array:
        if q.ndim > 1 or not q.flags.c_contiguous or not q.dtype.isnative:
            return None
        if input_f32 and q.dtype == np.float32:
            q_is_f32 = True
            items = [np.float32(v) for v in q.ravel()]
        elif q.dtype == np.float64:
            items = [float(v) for v in q.ravel()]
        else:
            return None
    elif input_f32 and type(q) is np.float32:
        q_is_f32 = True
        items = [q]
    elif input_f32 and not percent and _QUANTILE_F32_CASTS_SCALAR_Q and type(q) in (float, np.float64):
        d = float(q)
        if d != 0.0 and (abs(d) < _FLT_MIN or abs(d) >= _FLOAT32_OVERFLOW):
            return None
        q_is_f32 = True
        items = [np.float32(d)]
    elif input_f32 and percent and _PERCENTILE_F32_CASTS_WEAK_Q and type(q) in (float, int):
        if type(q) is int and not 0 <= q <= whole_max:
            return None
        d = float(q)
        if d != 0.0 and (abs(d) < _FLT_MIN or abs(d) >= _FLOAT32_OVERFLOW):
            return None
        q_is_f32 = True
        items = [np.float32(d)]
    else:
        items = [q]
        weak_q = type(q) in (float, int)
    if not 1 <= len(items) <= QUANTILE_MAX_COUNT:
        return None
    numbers = []
    all_whole = not array and not q_is_f32
    for item in items:
        if q_is_f32:
            given_f32 = np.float32(item)
            with np.errstate(all="ignore"):
                val_f32 = np.float32(given_f32 / np.float32(100.0)) if percent else given_f32
            if np.isnan(val_f32) or not np.float32(0.0) <= val_f32 <= np.float32(1.0):
                return None
            if given_f32 != 0.0 and (abs(float(val_f32)) <= _FLT_MIN if percent else abs(float(val_f32)) < _FLT_MIN):
                return None
            numbers.append(float(val_f32))
            continue
        if type(item) in (float, np.float64):
            given, whole = float(item), False
        elif type(item) is int and 0 <= item <= whole_max:
            given, whole = float(item), True
        else:
            return None
        all_whole &= whole
        value = given / 100.0 if percent else given
        if math.isnan(value) or not 0.0 <= value <= 1.0:
            return None
        # A quotient of the smallest normal number may have been tiny before rounding.
        if given != 0.0 and (abs(value) <= _DBL_MIN if percent else abs(value) < _DBL_MIN):
            return None
        numbers.append(value)
    return numbers, all_whole and not percent, weak_q, q_is_f32


def _add_raises(a: np.float64, b: np.float64, result: np.float64) -> bool:
    """Mirror quantile_add_raises: a NaN, or an infinity from two finite numbers."""
    return bool(np.isnan(result) or (np.isinf(result) and np.isfinite(a) and np.isfinite(b)))


def _add_raises_f32(a: np.float32, b: np.float32, result: np.float32) -> bool:
    """Mirror quantile_add_raises_f32: a NaN, or an infinity from two finite float32 numbers."""
    return bool(np.isnan(result) or (np.isinf(result) and np.isfinite(a) and np.isfinite(b)))


def _multiply_raises(a: np.float64, b: np.float64, result: np.float64) -> bool:
    """Mirror quantile_multiply_raises: as _add_raises, or a tiny product of two non-zero finite factors."""
    if np.isnan(result):
        return True
    if np.isinf(result):
        return bool(np.isfinite(a) and np.isfinite(b))
    return bool(a != 0 and b != 0 and abs(result) <= _DBL_MIN)


def _multiply_raises_f32(a: np.float32, b: np.float32, result: np.float32) -> bool:
    """Mirror quantile_multiply_raises_f32: as _add_raises_f32, or a tiny product of two non-zero finite float32s."""
    if np.isnan(result):
        return True
    if np.isinf(result):
        return bool(np.isfinite(a) and np.isfinite(b))
    return bool(a != 0 and b != 0 and abs(float(result)) <= _FLT_MIN)


def _lerp_raises(a: np.float64, b: np.float64, t: np.float64) -> bool:
    """Say whether NumPy's `_lerp(a, b, t)` raises a flag the binding leaves to NumPy (quantile_lerp).

    Args:
        a: The element below.
        b: The element above.
        t: The weight.

    Returns:
        True when one of the operations NumPy makes raises, or, for a
        product, may raise, a flag NumPy reports.
    """
    with np.errstate(all="ignore"):
        difference = b - a
        if _add_raises(b, a, difference):
            return True
        low = difference * t
        if _multiply_raises(difference, t, low) or _add_raises(a, low, a + low):
            return True
        rest = np.float64(1.0) - t
        high = difference * rest
        if _multiply_raises(difference, rest, high):
            return True
        return bool(t >= 0.5 and _add_raises(b, high, b - high))


def _lerp_raises_f32(a: np.float32, b: np.float32, t: float, weak_q: bool, q_is_f32: bool) -> bool:
    """Mirror quantile_lerp_f32, quantile_lerp_f32_weak, and quantile_lerp_f32_to_f64."""
    with np.errstate(all="ignore"):
        diff_f32 = np.float32(b - a)
        if _add_raises_f32(b, a, diff_f32):
            return True
        if q_is_f32:
            tf = np.float32(t)
            low = np.float32(diff_f32 * tf)
            if _multiply_raises_f32(diff_f32, tf, low) or _add_raises_f32(a, low, np.float32(a + low)):
                return True
            rest = np.float32(np.float32(1.0) - tf)
            high = np.float32(diff_f32 * rest)
            if _multiply_raises_f32(diff_f32, rest, high):
                return True
            return bool(tf >= np.float32(0.5) and _add_raises_f32(b, high, np.float32(b - high)))
        if weak_q:
            t_mag = abs(t)
            if t != 0.0 and (t_mag < _FLT_MIN or t_mag >= _FLOAT32_OVERFLOW):
                return True
            tf = np.float32(t)
            low = np.float32(diff_f32 * tf)
            if _multiply_raises_f32(diff_f32, tf, low) or _add_raises_f32(a, low, np.float32(a + low)):
                return True
            rest_d = 1.0 - t
            rest_mag = abs(rest_d)
            if rest_d != 0.0 and (rest_mag < _FLT_MIN or rest_mag >= _FLOAT32_OVERFLOW):
                return True
            rest_f = np.float32(rest_d)
            high = np.float32(diff_f32 * rest_f)
            if _multiply_raises_f32(diff_f32, rest_f, high):
                return True
            return bool(t >= 0.5 and _add_raises_f32(b, high, np.float32(b - high)))
        diff_d = np.float64(diff_f32)
        ad, bd = np.float64(a), np.float64(b)
        td = np.float64(t)
        low = diff_d * td
        if _multiply_raises(diff_d, td, low) or _add_raises(ad, low, ad + low):
            return True
        rest = np.float64(1.0) - td
        high = diff_d * rest
        if _multiply_raises(diff_d, rest, high):
            return True
        return bool(td >= 0.5 and _add_raises(bd, high, bd - high))


def _has_both_zeros(x: np.ndarray) -> bool:
    """Say whether a float64 or float32 array holds a zero of each sign."""
    if x.dtype == np.float32:
        bits = np.ascontiguousarray(x).view(np.uint32)
        return bool((bits == 0).any() and (bits == np.uint32(1 << 31)).any())
    bits = np.ascontiguousarray(x).view(np.uint64)
    return bool((bits == 0).any() and (bits == np.uint64(1 << 63)).any())


def _quantile_expect(x: np.ndarray, q: object, percent: bool) -> str | None:
    """Say whether the binding takes np.quantile or np.percentile of a plain float64 or float32 array.

    Args:
        x: The array, exactly an ndarray, C-contiguous, as the call receives it.
        q: The quantiles as the call gives them.
        percent: True for np.percentile.

    Returns:
        "quantile_f64", "percentile_f64", "quantile_f32", or "percentile_f32"
        when the binding takes the call; else None.
    """
    n = x.size
    input_f32 = x.dtype == np.float32
    read = _quantile_q_values(q, percent, input_f32=input_f32)
    if not 1 <= n <= MEDIAN_F64_MAX_N or read is None or np.isnan(x).any():
        return None
    numbers, whole, weak_q, q_is_f32 = read
    if input_f32 and q_is_f32 and n - 1 > _EXACT_FLOAT32_INT_LIMIT:
        return None
    ordered = np.sort(x.ravel())
    last = np.float64(n - 1)
    zero = False
    with np.errstate(all="ignore"):
        for value in numbers:
            if whole:
                zero |= bool(ordered[0 if value == 0 else n - 1] == 0)
                continue
            if input_f32 and q_is_f32:
                last_f = np.float32(n - 1)
                virtual = np.float64(np.float32(last_f * np.float32(value)))
            else:
                virtual = last * np.float64(value)
            if virtual >= last:
                low = high = n - 1
                previous = np.float64(-1.0)
            else:
                low = int(np.floor(virtual))
                high = low + 1
                previous = np.float64(low)
            a, b = ordered[low], ordered[high]
            zero |= bool(a == 0 or b == 0)
            if _QUANTILE_GAMMA_USES_FLOOR:
                if input_f32 and q_is_f32:
                    vf = np.float32(virtual)
                    gamma = np.float64(np.float32(vf - np.floor(vf)))
                else:
                    gamma = virtual - np.floor(virtual)
            else:
                gamma = virtual - previous
            if input_f32:
                if _lerp_raises_f32(a, b, float(gamma), weak_q, q_is_f32):
                    return None
            elif _lerp_raises(a, b, gamma):
                return None
    if zero and _has_both_zeros(x):
        return None
    prefix = "percentile" if percent else "quantile"
    return f"{prefix}_f32" if input_f32 else f"{prefix}_f64"


def _quantile_call(percent: bool, q: object, x, **keywords):
    """Call np.percentile(x, q, **keywords) or np.quantile(x, q, **keywords).

    Args:
        percent: True for np.percentile.
        q: The quantiles.
        x: The array.
        keywords: Further arguments, by keyword.

    Returns:
        The result.
    """
    return (np.percentile if percent else np.quantile)(x, q, **keywords)


def _quantile_errstate(setting: str, percent: bool, q: object, x):
    """Call `_quantile_call(percent, q, x)` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        percent: True for np.percentile.
        q: The quantiles.
        x: The array.

    Returns:
        The result.
    """
    with np.errstate(all=setting):
        return _quantile_call(percent, q, x)


def _quantile_out(percent: bool, q: object, x):
    """Call np.quantile or np.percentile with `out`, a new float64 array of the result's shape, and return it."""
    out = np.empty(np.shape(q), np.float64)
    return (np.percentile if percent else np.quantile)(x, q, out=out)


def _nearly_ordered(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return sorted normal values with a little noise added: nearly in order, as issue 231 measured.

    Args:
        rng: Source of the values.
        n: Element count.

    Returns:
        A float64 array of `n` elements.
    """
    return np.sort(rng.standard_normal(n)) + rng.normal(0.0, QUANTILE_NEARLY_NOISE, n)


# The large arrays of the quantile cases: those of the median, and three more
# shapes, data nearly in order, a smooth curve and a skewed distribution.
QUANTILE_LARGE_ARRAYS: tuple[tuple[str, Callable[[np.random.Generator, int], np.ndarray]], ...] = (
    *MEDIAN_LARGE_ARRAYS,
    ("ascending plus normal(0, 0.01): nearly in order", _nearly_ordered),
    ("sin(0.001 i): a smooth curve", lambda rng, n: np.sin(QUANTILE_CURVE_STEP * np.arange(n))),
    ("lognormal", lambda rng, n: rng.lognormal(3.0, 1.0, n)),
)

# Small arrays and quantiles that probe each guard and the cases on either
# side of it, as (label, values, q of np.quantile, whether the binding takes
# it). A neighbour that is a zero beside zeros of both signs goes to NumPy;
# an infinite neighbour makes b - a or a product invalid or infinite, which
# NumPy warns of; a difference that overflows, a product that is tiny, and a
# quantile that is tiny but not zero go to NumPy too. Each is tried as
# np.percentile too, with q times 100.
QUANTILE_GUARDS: tuple[tuple[str, tuple[float, ...], float, bool], ...] = (
    ("-0.0 and 1 at 0.0: the weight 0.0 makes it 0.0", (-0.0, 1.0), 0.0, True),
    ("-0.0 and 1 at -0.0: the weight -0.0 keeps it -0.0", (-0.0, 1.0), -0.0, True),
    ("two -0.0 at 1.0: the end makes it 0.0", (-0.0, -0.0), 1.0, True),
    ("0.0 and -0.0 at 0.5", (0.0, -0.0), 0.5, False),
    ("-1, -0.0, 0.0, 1 at 0.5", (-1.0, -0.0, 0.0, 1.0), 0.5, False),
    ("-1, -0.0, 0.0, 1 at 1.0, away from the zeros", (-1.0, -0.0, 0.0, 1.0), 1.0, True),
    ("-0.0 away from the neighbours", (-0.0, 1.0, 2.0, 3.0, 4.0), 0.5, True),
    ("1 and inf at 1.0", (1.0, np.inf), 1.0, False),
    ("1 and inf at 0.0", (1.0, np.inf), 0.0, False),
    ("1 and inf at 0.5", (1.0, np.inf), 0.5, False),
    ("1, 2 and inf at 0.25, away from it", (1.0, 2.0, np.inf), 0.25, True),
    ("-inf, -inf and 5 at 0.0", (-np.inf, -np.inf, 5.0), 0.0, False),
    ("inf alone", (np.inf,), 0.5, False),
    ("5 alone", (5.0,), 0.5, True),
    ("5 alone at 1.0", (5.0,), 1.0, True),
    ("the largest and its negative at 0.5: b - a overflows", (-_DBL_MAX, _DBL_MAX), 0.5, False),
    ("the largest twice", (_DBL_MAX, _DBL_MAX), 0.5, True),
    ("0 and the smallest subnormal: a product that underflows", (0.0, _DBL_TRUE_MIN), 0.5, False),
    ("0 and the smallest normal: a tiny product, left to NumPy though exact", (0.0, _DBL_MIN), 0.5, False),
    ("0 and four times the smallest normal", (0.0, 4 * _DBL_MIN), 0.5, True),
    ("q the smallest subnormal", (1.0, 2.0, 3.0), _DBL_TRUE_MIN, False),
    ("q the smallest normal", (1.0, 2.0, 3.0), _DBL_MIN, True),
    ("q just below 1", (1.0, 2.0, 3.0), 1 - 2 ** -53, True),
    ("q above 1", (1.0, 2.0, 3.0), 1.5, False),
    ("q below 0", (1.0, 2.0, 3.0), -0.1, False),
    ("q a NaN", (1.0, 2.0, 3.0), math.nan, False),
    ("a NaN", (1.0, np.nan, 2.0), 0.5, False),
    ("only NaN", (np.nan,), 0.5, False),
)


def _quantile_value_cases(percent: bool) -> Iterator[Case]:
    """Yield every value class at QUANTILE_SIZES with every quantile of QUANTILE_SWEEP."""
    name = "percentile" if percent else "quantile"
    for n, _, label, maker in value_arrays("f64", QUANTILE_SIZES):
        x = maker()
        for text, q_fraction, q_percent in QUANTILE_SWEEP:
            q = q_percent if percent else q_fraction
            yield Case(name, f"np.{name}(x, {text}) f64 {label}", partial(_made, maker),
                       partial(_quantile_call, percent, q), _quantile_expect(x, q, percent))


def _quantile_large_cases(percent: bool) -> Iterator[Case]:
    """Yield the large arrays at both of MEDIAN_LARGE_SIZES, and the image sizes of the median cases."""
    name = "percentile" if percent else "quantile"
    for (label, maker), n in itertools.product(QUANTILE_LARGE_ARRAYS, MEDIAN_LARGE_SIZES):
        make = partial(_median_large, maker, n)
        x = make()
        for text, q_fraction, q_percent in QUANTILE_LARGE:
            q = q_percent if percent else q_fraction
            expect = _quantile_expect(x, q, percent)
            yield Case(name, f"np.{name}(x, {text}) f64 n={n} x={label}", partial(_made, make),
                       partial(_quantile_call, percent, q), expect)
            if expect is None:
                yield Case(name, f"np.errstate(all='raise') np.{name}(x, {text}) f64 n={n} x={label}",
                           partial(_made, make), partial(_quantile_errstate, "raise", percent, q), None)
    for n in MEDIAN_IMAGE_SIZES:
        for label, maker in (("normal", dict(MEDIAN_LARGE_ARRAYS)["normal"]), ("a sky with stars", _sky),
                             ("nearly in order", _nearly_ordered)):
            make = partial(_median_large, maker, n)
            q = QUANTILE_LARGE[1][2] if percent else QUANTILE_LARGE[1][1]
            yield Case(name, f"np.{name}(x, deciles) f64 n={n} x={label}", partial(_made, make),
                       partial(_quantile_call, percent, q), _quantile_expect(make(), q, percent))
        side = math.isqrt(n)
        if side * side == n:
            square = partial(_median_large, _sky, n, (side, side))
            q = QUANTILE_LARGE[0][2] if percent else QUANTILE_LARGE[0][1]
            yield Case(name, f"np.{name}(x, one) f64 {side} x {side} x=a sky with stars", partial(_made, square),
                       partial(_quantile_call, percent, q), _quantile_expect(square(), q, percent))


def _quantile_guard_cases(percent: bool) -> Iterator[Case]:
    """Yield QUANTILE_GUARDS, plainly and under every error setting, and NaNs of unusual bits."""
    name = "percentile" if percent else "quantile"
    kernel = f"{name}_f64"
    for label, numbers, q_fraction, taken in QUANTILE_GUARDS:
        q = q_fraction * 100 if percent else q_fraction
        x = np.array(numbers, np.float64)
        make = partial(_made, x.copy)
        # A hundredth of q times 100 need not be q again, so np.percentile's
        # expectation is worked out from the rules rather than stated.
        expect = _quantile_expect(x, q, True) if percent else kernel if taken else None
        yield Case(name, f"np.{name}(x, q) f64 {label}", make, partial(_quantile_call, percent, q), expect)
        for setting in ("raise", "warn", "ignore"):
            yield Case(name, f"np.errstate(all={setting!r}) np.{name}(x, q) f64 {label}", make,
                       partial(_quantile_errstate, setting, percent, q), expect)
    if percent:
        # A percentage that is not tiny but whose hundredth is.
        x = np.array((1.0, 2.0, 3.0))
        yield Case(name, "np.percentile(x, 1e-307) f64: a hundredth that underflows", partial(_made, x.copy),
                   partial(_quantile_call, True, 1e-307), None)
    for n in (1, 16, 1000, MEDIAN_LARGE_SIZES[0]):
        yield Case(name, f"np.{name}(x, deciles) f64 n={n} x=signalling and negative NaNs",
                   partial(_made, partial(unusual_nans, "f64", n)),
                   partial(_quantile_call, percent, QUANTILE_LARGE[1][2] if percent else QUANTILE_LARGE[1][1]), None)


def _quantile_forms(percent: bool) -> tuple[tuple[str, object, str], ...]:
    """Return the forms of q tried on one array, as (label, q, TAKES or NEVER).

    Args:
        percent: True for np.percentile, whose quantiles are in hundredths.

    Returns:
        The forms. Those the binding reads take the call whenever the values
        allow; the others are NumPy's whatever the values.
    """
    scale = 100 if percent else 1
    many = [scale * i / (QUANTILE_MAX_COUNT - 1) for i in range(QUANTILE_MAX_COUNT)]
    return (
        ("a Python float", 0.3 * scale, TAKES),
        ("a Python int", scale, TAKES),
        ("np.float64", np.float64(0.3 * scale), TAKES),
        ("a zero-dimensional float64 array", np.array(0.3 * scale), TAKES),
        ("a float64 array", np.linspace(0, scale, 11), TAKES),
        ("a float64 array of one", np.array([0.3 * scale]), TAKES),
        ("a list of floats", [0.1 * scale, 0.9 * scale], TAKES),
        ("a tuple of floats", (0.1 * scale, 0.9 * scale), TAKES),
        ("a list of ints", [0, scale], TAKES),
        ("a list of ints and a float", [0, 0.5 * scale, scale], TAKES),
        ("a list of np.float64", [np.float64(0.25 * scale), np.float64(0.75 * scale)], TAKES),
        (f"{QUANTILE_MAX_COUNT} quantiles", many, TAKES),
        (f"{QUANTILE_MAX_COUNT + 1} quantiles", [*many, scale], NEVER),
        ("an empty list", [], NEVER),
        ("an int64 array", np.array([0, scale]), NEVER),
        ("a float32 array", np.array([0.25 * scale, 0.75 * scale], np.float32), NEVER),
        ("a two-dimensional array", np.array([[0.25 * scale], [0.75 * scale]]), NEVER),
        ("a strided array", np.linspace(0, scale, 22)[::2], NEVER),
        ("a byte-swapped array", np.linspace(0, scale, 11).astype(">f8"), NEVER),
        ("a list of np.int64", [np.int64(0), np.int64(scale)], NEVER),
        ("a bool", True, NEVER),
        ("np.int64", np.int64(scale), NEVER),
        ("np.float32", np.float32(0.5 * scale), NEVER),
        ("a float above the range", 1.5 * scale, NEVER),
        ("a NaN", math.nan, NEVER),
        ("a nested list", [[0.5 * scale]], NEVER),
    )


def _quantile_form_cases(percent: bool) -> Iterator[Case]:
    """Yield every form of q on random arrays of QUANTILE_FORM_SIZES."""
    name = "percentile" if percent else "quantile"
    for n in QUANTILE_FORM_SIZES:
        maker = partial(values, "f64", n)
        for label, q, kind in _quantile_forms(percent):
            expect = _quantile_expect(maker(), q, percent) if kind == TAKES else None
            yield Case(name, f"np.{name}(x, q) f64 n={n} q={label}", partial(_made, maker),
                       partial(_quantile_call, percent, q), expect)


def _quantile_spellings(percent: bool) -> tuple[Spelling, ...]:
    """Return the ways of writing the call the layouts are tried with, for np.quantile or np.percentile.

    Args:
        percent: True for np.percentile.

    Returns:
        The spellings, each with q the deciles in its units.
    """
    function = np.percentile if percent else np.quantile
    name = function.__name__
    q = np.linspace(0, 100 if percent else 1, 11)
    return (
        Spelling(f"np.{name}(x, q)", lambda x: function(x, q), min_n=1),
        Spelling(f"np.{name}(x, q, None)", lambda x: function(x, q, None), min_n=1),
        Spelling(f"np.{name}(x, q, axis=None)", lambda x: function(x, q, axis=None), min_n=1),
        Spelling(f"np.{name}(x, q, method='linear')", lambda x: function(x, q, method="linear"), min_n=1),
        Spelling(f"np.{name}(x, q, axis=None, method='linear')",
                 lambda x: function(x, q, axis=None, method="linear"), min_n=1),
        # An axis is taken only when every other axis has length 1.
        Spelling(f"np.{name}(x, q, axis=-1)", lambda x: function(x, q, axis=-1), min_n=1, any_shape=False),
        Spelling(f"np.{name}(x, q, 0)", lambda x: function(x, q, 0), min_n=1, any_shape=False),
        Spelling(f"np.{name}(a=x, q=q)", lambda x: function(a=x, q=q), NEVER),
        Spelling(f"np.{name}(x, q=q)", lambda x: function(x, q=q), NEVER),
        Spelling(f"np.{name}(x, q, None, None)", lambda x: function(x, q, None, None), NEVER),
        Spelling(f"np.{name}(x, q, out=o)", partial(_quantile_out, percent, q), NEVER),
        Spelling(f"np.{name}(x, q, overwrite_input=False)", lambda x: function(x, q, overwrite_input=False), NEVER),
        Spelling(f"np.{name}(x, q, overwrite_input=True)", lambda x: function(x, q, overwrite_input=True), NEVER),
        Spelling(f"np.{name}(x, q, keepdims=False)", lambda x: function(x, q, keepdims=False), NEVER),
        Spelling(f"np.{name}(x, q, keepdims=True)", lambda x: function(x, q, keepdims=True), NEVER),
        Spelling(f"np.{name}(x, q, weights=None)", lambda x: function(x, q, weights=None), NEVER),
        Spelling(f"np.{name}(x, q, method='lower')", lambda x: function(x, q, method="lower"), NEVER),
        Spelling(f"np.{name}(x, q, method='nearest')", lambda x: function(x, q, method="nearest"), NEVER),
        Spelling(f"np.{name}(x, q, method='median_unbiased')", lambda x: function(x, q, method="median_unbiased"),
                 NEVER),
        Spelling(f"np.{name}(x, q, method=np.str_('linear'))", lambda x: function(x, q, method=np.str_("linear")),
                 NEVER),
        Spelling(f"np.{name}(x, q, axis=(0,))", lambda x: function(x, q, axis=(0,)), NEVER),
        Spelling(f"np.{name}(x, q, axis=np.int64(0))", lambda x: function(x, q, axis=np.int64(0)), NEVER),
        Spelling(f"np.nan{name}(x, q)", lambda x: getattr(np, f"nan{name}")(x, q), NEVER),
    )


def _quantile_layout_cases(percent: bool) -> Iterator[Case]:
    """Yield every spelling over every layout, for float64, float32, and the element types beside them."""
    name = "percentile" if percent else "quantile"
    q = np.linspace(0, 100 if percent else 1, 11)
    for dtype in ("f64", "f32", *MEDIAN_NEIGHBOURS):
        kernel = f"{name}_f64" if dtype == "f64" else f"{name}_f32" if dtype == "f32" else None
        for n, spelling in itertools.product((0, *LAYOUT_SIZES), _quantile_spellings(percent)):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                if expect == kernel and kernel is not None:
                    expect = _quantile_expect(_built(dtype, n, variant)[0], q, percent)
                yield Case(name, f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)


def _quantile_f32_cases(percent: bool) -> Iterator[Case]:
    """Yield float32-specific quantile/percentile cases covering weak_q, float64 q, and float32 q."""
    name = "percentile" if percent else "quantile"
    scale = 100 if percent else 1
    f32_qs = (
        ("weak float", 0.3 * scale),
        ("weak int", scale),
        ("np.float64", np.float64(0.3 * scale)),
        ("float64 array", np.linspace(0, scale, 11)),
        ("list of floats", [0.1 * scale, 0.5 * scale, 0.9 * scale]),
        ("list of ints", [0, scale]),
        ("np.float32", np.float32(0.3 * scale)),
        ("0d float32 array", np.array(0.3 * scale, np.float32)),
        ("1d float32 array", np.linspace(0, scale, 11, dtype=np.float32)),
    )
    for n in (1, 2, 16, 49, 1000, MEDIAN_LARGE_SIZES[0]):
        maker = lambda n=n: np.random.default_rng(SEED).standard_normal(n).astype(np.float32)
        x = maker()
        for qlabel, q in f32_qs:
            yield Case(name, f"np.{name}(x, {qlabel}) f32 n={n}", partial(_made, maker),
                       partial(_quantile_call, percent, q), _quantile_expect(x, q, percent))
    f32_guards = (
        ("diff overflows float32 with weak q", (-_FLT_MAX, _FLT_MAX), 0.5 * scale),
        ("diff overflows float32 with float64 q", (-_FLT_MAX, _FLT_MAX), np.float64(0.5 * scale)),
        ("diff overflows float32 with float32 q", (-_FLT_MAX, _FLT_MAX), np.float32(0.5 * scale)),
        ("-0.0 and 0.0", (-0.0, 0.0), 0.5 * scale),
        ("-0.0 and 1.0 at 0.0", (-0.0, 1.0), 0.0),
        ("0 and FLT_TRUE_MIN", (0.0, _FLT_TRUE_MIN), np.float32(0.5 * scale)),
        ("0 and FLT_MIN", (0.0, _FLT_MIN), np.float32(0.5 * scale)),
        ("0 and 4*FLT_MIN", (0.0, 4 * _FLT_MIN), np.float32(0.5 * scale)),
        ("inf and 1", (1.0, np.inf), 0.5 * scale),
        ("a NaN", (1.0, np.nan, 2.0), 0.5 * scale),
        ("q float32 subnormal", (1.0, 2.0, 3.0), np.float32(_FLT_TRUE_MIN * scale)),
        ("q float32 out of range", (1.0, 2.0, 3.0), np.float32(1.5 * scale)),
    )
    for label, nums, q in f32_guards:
        x = np.array(nums, np.float32)
        make = partial(_made, x.copy)
        expect = _quantile_expect(x, q, percent)
        yield Case(name, f"np.{name}(x, q) f32 {label}", make, partial(_quantile_call, percent, q), expect)
        yield Case(name, f"np.errstate(all='raise') np.{name}(x, q) f32 {label}", make,
                   partial(_quantile_errstate, "raise", percent, q), expect)
    for n, _, label, maker in value_arrays("f32", QUANTILE_SIZES):
        x = maker()
        for qlabel, q in (("0.5", 0.5 * scale), ("np.float32(0.25)", np.float32(0.25 * scale))):
            yield Case(name, f"np.{name}(x, {qlabel}) f32 {label}", partial(_made, maker),
                       partial(_quantile_call, percent, q), _quantile_expect(x, q, percent))


def _pandas_shaped(shape: tuple[int, ...]) -> np.ndarray:
    """Return random float64 values of QUANTILE_PANDAS_N elements in the given shape."""
    return values("f64", QUANTILE_PANDAS_N).reshape(shape)


def _quantile_axis_cases(percent: bool) -> Iterator[Case]:
    """Yield an axis named on arrays where every other axis has length 1, as pandas calls it, and where not.

    pandas' Series.quantile and pd.qcut call np.quantile(values, q, axis=1,
    method='linear') on a block of shape (1, n).
    """
    name = "percentile" if percent else "quantile"
    kernel = f"{name}_f64"
    n = QUANTILE_PANDAS_N
    deciles = np.linspace(0, 100 if percent else 1, 11)
    one = 50 if percent else 0.5
    shapes = (
        ((1, n), 1, True), ((1, n), -1, True), ((n, 1), 0, True), ((1, n, 1), 1, True), ((1, 1, n), 2, True),
        ((n, 1), 1, False), ((2, n // 2), 1, False), ((1, n), 0, False), ((1, n), 2, False),
    )
    for (shape, axis, taken), (text, q) in itertools.product(shapes, (("deciles", deciles), ("one", one))):
        make = partial(_pandas_shaped, shape)
        expect = kernel if taken else None
        yield Case(name, f"np.{name}(x, {text}, axis={axis}, method='linear') f64 shape={shape}",
                   partial(_made, make), partial(_quantile_call, percent, q, axis=axis, method="linear"), expect)
    if not percent:
        # Whole numbers: NumPy takes the elements, shaped as the axes say.
        for whole in ([0, 1], 1):
            yield Case(name, f"np.quantile(x, {whole}, axis=1) f64 shape=(1, {n})",
                       partial(_made, partial(_pandas_shaped, (1, n))), partial(_quantile_call, False, whole, axis=1),
                       kernel)


def quantile_cases(percent: bool = False) -> Iterator[Case]:
    """Yield the cases of `np.quantile`, or of `np.percentile` for `percent`.

    The function hook answers np.quantile(x, q) and np.percentile(x, q) by the
    default method, 'linear', on a plain contiguous float64 array of any shape
    with at least one element and no NaN, with q a number, a float64 array of
    at most one dimension or a list or tuple of numbers; axis None, or naming
    an axis when every other has length 1; method 'linear' by keyword, or
    absent. A call whose interpolation raises a flag NumPy reports, or that
    has a zero for a neighbour beside zeros of both signs, is NumPy's. So is
    every other call.

    Args:
        percent: True for np.percentile.
    """
    yield from _quantile_large_cases(percent)
    yield from _quantile_value_cases(percent)
    yield from _quantile_guard_cases(percent)
    yield from _quantile_form_cases(percent)
    yield from _quantile_layout_cases(percent)
    yield from _quantile_f32_cases(percent)
    yield from _quantile_axis_cases(percent)


# ------------------------------------------------- bottleneck's nanmedian

# NaN mixes of the large nanmedian arrays, as (label, share of the elements
# that are NaN): a few, most, and every one.
NANMEDIAN_NAN_SHARES = (("10% NaN", 0.1), ("90% NaN", 0.9), ("all NaN", 1.0))
# Small arrays that probe each guard, as (label, values, whether the
# binding takes it). A zero in the middle beside zeros of both signs is
# bottleneck's; everything else, NaNs and infinities and sums that overflow
# included, is answered, since bottleneck checks no flag.
NANMEDIAN_GUARDS: tuple[tuple[str, tuple[float, ...], bool], ...] = (
    ("one -0.0", (-0.0,), True),
    ("-0.0 and 0.0", (-0.0, 0.0), False),
    ("0.0, -0.0 and NaN", (0.0, -0.0, np.nan), False),
    ("-1, -0.0, 0.0, 1 and NaN", (-1.0, -0.0, 0.0, 1.0, np.nan), False),
    ("-0.0 away from the middle, and NaN", (-0.0, 1.0, 2.0, np.nan, 3.0), True),
    ("one NaN", (np.nan,), True),
    ("two NaN", (np.nan, np.nan), True),
    ("NaN before the numbers", (np.nan, 1.0, 2.0), True),
    ("inf and -inf", (np.inf, -np.inf), True),
    ("the largest twice: a sum that overflows", (_DBL_MAX, _DBL_MAX), True),
    ("0 and the smallest subnormal: a half that underflows", (0.0, _DBL_TRUE_MIN), True),
)


def _nanmedian_expect(x: np.ndarray) -> str | None:
    """Say whether the binding takes bn.nanmedian of a plain contiguous float64 array.

    Args:
        x: The array, as the call receives it.

    Returns:
        "nanmedian_f64" when the array has 1 to MEDIAN_F64_MAX_N elements and
        the middle numbers, NaNs left out, are not a zero beside zeros of both
        signs; else None.
    """
    if not 1 <= x.size <= MEDIAN_F64_MAX_N:
        return None
    numbers = np.sort(x.ravel()[~np.isnan(x.ravel())])
    m = numbers.size
    if m and (numbers[(m - 1) // 2] == 0 or numbers[m // 2] == 0) and _has_both_zeros(x):
        return None
    return "nanmedian_f64"


def _with_nans(maker: Callable[[np.random.Generator, int], np.ndarray], share: float,
               rng: np.random.Generator, n: int) -> np.ndarray:
    """Return a large array with a share of its elements set to NaN.

    Args:
        maker: The array's maker.
        share: Share of the elements that become NaN.
        rng: Source of the values and of where the NaNs go.
        n: Element count.

    Returns:
        A float64 array.
    """
    x = np.asarray(maker(rng, n), np.float64).copy()
    x[rng.random(n) < share] = np.nan
    return x


def _nanmedian_call(x, *args, **keywords):
    """Call bottleneck's nanmedian, looked up at call time."""
    return _bn("nanmedian")(x, *args, **keywords)


def _nanmedian_spellings() -> tuple[Spelling, ...]:
    """Return the ways of writing bn.nanmedian the layouts are tried with."""
    return (
        Spelling("bn.nanmedian(x)", _nanmedian_call, min_n=1),
        Spelling("bn.nanmedian(x, None)", lambda x: _nanmedian_call(x, None), min_n=1),
        Spelling("bn.nanmedian(x, axis=None)", lambda x: _nanmedian_call(x, axis=None), min_n=1),
        Spelling("bn.nanmedian(a=x)", lambda x: _bn("nanmedian")(a=x), min_n=1),
        Spelling("bn.nanmedian(a=x, axis=None)", lambda x: _bn("nanmedian")(a=x, axis=None), min_n=1),
        Spelling("bn.nanmedian(x, 0)", lambda x: _nanmedian_call(x, 0), NEVER),
        Spelling("bn.nanmedian(x, axis=-1)", lambda x: _nanmedian_call(x, axis=-1), NEVER),
        Spelling("bn.nanmedian(x, axis=np.int64(0))", lambda x: _nanmedian_call(x, axis=np.int64(0)), NEVER),
        Spelling("bn.nanmedian(x, None, 1)", lambda x: _nanmedian_call(x, None, 1), NEVER),
        Spelling("bn.nanmedian(x, ddof=1)", lambda x: _nanmedian_call(x, ddof=1), NEVER),
        Spelling("bn.nanmean(x)", lambda x: _bn("nanmean")(x), NEVER),
        Spelling("np.nanmedian(x)", np.nanmedian, NEVER),
    )


def nanmedian_cases() -> Iterator[Case]:
    """Yield the cases of bottleneck's nanmedian.

    The bottleneck hook answers bn.nanmedian(a) and bn.nanmedian(a, axis=None),
    `a` by position or keyword, on a plain contiguous float64 array of any
    shape with at least one element, NaNs left out as bottleneck leaves them
    out, unless the middle numbers are a zero beside zeros of both signs.
    Every other call is bottleneck's. bottleneck must be installed; it is a
    dependency of the development environment.
    """
    import bottleneck  # noqa: F401  Imported before install(), as most programs do.

    operation = "bn.nanmedian"
    for (label, maker), n in itertools.product(QUANTILE_LARGE_ARRAYS, MEDIAN_LARGE_SIZES):
        make = partial(_median_large, maker, n)
        yield Case(operation, f"bn.nanmedian(x) f64 n={n} x={label}", partial(_made, make), _nanmedian_call,
                   _nanmedian_expect(make()))
    for n, label, make in median_band_arrays():
        yield Case(operation, f"bn.nanmedian(x) f64 n={n} x={label}", partial(_made, make), _nanmedian_call,
                   _nanmedian_expect(make()))
    for (text, share), n in itertools.product(NANMEDIAN_NAN_SHARES, MEDIAN_LARGE_SIZES):
        for label in ("normal", "ascending", "ten whole numbers"):
            maker = dict(MEDIAN_LARGE_ARRAYS)[label]
            make = partial(_median_large, partial(_with_nans, maker, share), n)
            yield Case(operation, f"bn.nanmedian(x) f64 n={n} x={label}, {text}", partial(_made, make),
                       _nanmedian_call, _nanmedian_expect(make()))
    for n in MEDIAN_IMAGE_SIZES:
        normal = dict(MEDIAN_LARGE_ARRAYS)["normal"]
        for label, maker in (("a sky with stars", _sky), ("normal, 10% NaN", partial(_with_nans, normal, 0.1))):
            make = partial(_median_large, maker, n)
            yield Case(operation, f"bn.nanmedian(x) f64 n={n} x={label}", partial(_made, make), _nanmedian_call,
                       _nanmedian_expect(make()))
        side = math.isqrt(n)
        if side * side == n:
            square = partial(_median_large, _sky, n, (side, side))
            yield Case(operation, f"bn.nanmedian(x, axis=None) f64 {side} x {side} x=a sky with stars",
                       partial(_made, square), lambda x: _nanmedian_call(x, axis=None), _nanmedian_expect(square()))
    for n, _, label, maker in value_arrays("f64", QUANTILE_SIZES):
        yield Case(operation, f"bn.nanmedian(x) f64 {label}", partial(_made, maker), _nanmedian_call,
                   _nanmedian_expect(maker()))
    for label, numbers, taken in NANMEDIAN_GUARDS:
        x = np.array(numbers, np.float64)
        yield Case(operation, f"bn.nanmedian(x) f64 {label}", partial(_made, x.copy), _nanmedian_call,
                   "nanmedian_f64" if taken else None)
    for n in (1, 2, 16, 65, MEDIAN_LARGE_SIZES[0]):
        make = partial(unusual_nans, "f64", n)
        yield Case(operation, f"bn.nanmedian(x) f64 n={n} x=signalling and negative NaNs", partial(_made, make),
                   _nanmedian_call, _nanmedian_expect(make()))
    for dtype in ("f64", *NANMEDIAN_NEIGHBOURS):
        kernel = "nanmedian_f64" if dtype == "f64" else None
        for n, spelling in itertools.product((0, *LAYOUT_SIZES), _nanmedian_spellings()):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                if expect == kernel and kernel is not None:
                    expect = _nanmedian_expect(_built(dtype, n, variant)[0])
                yield Case(operation, f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)


def _clip3(function, lo, hi, x):
    """Call `function(x, lo, hi)`."""
    return function(x, lo, hi)


def _clip_method(lo, hi, x):
    """Call `x.clip(lo, hi)`."""
    return x.clip(lo, hi)


def _bad_mask(n: int, byte: int) -> np.ndarray:
    """Return a boolean array whose True elements are stored as `byte`, not 1.

    NumPy treats any non-zero byte as True. The mask kernels do not, so the
    binding must keep such a mask away from them.
    """
    raw = values("bool", n, arg="mask").astype(np.uint8) * byte
    return raw.view(np.bool_)


def _x_and_mask(dtype: str, n: int, x_variant: Variant, mask_maker: Callable[[], object]) -> tuple:
    """Build the two arguments of a mask case."""
    return (_build_values(x_variant, dtype, n), mask_maker())


def _mask_makers(n: int) -> Iterator[tuple[str, Callable[[], np.ndarray]]]:
    """Yield every boolean value class at one size, as (label, maker)."""
    for _, _, label, maker in value_arrays("bool", (n,), arg="mask"):
        yield label.split(" ", 1)[1], maker


def _compress_into(x, mask):
    """Run `np.compress(mask, x, out=o)` into an array of exactly the right size and return `o`."""
    out = np.empty(np.count_nonzero(mask), np.asarray(x).dtype)
    return np.compress(mask, x, out=out)


def _reshaped(maker: Callable[[], np.ndarray], order: str = "C") -> Callable[[], np.ndarray]:
    """Return a maker of the same values as `maker`'s, in COLUMNS columns of the given order.

    Args:
        maker: Builds a one-dimensional array whose length COLUMNS divides.
        order: "C" or "F", the memory order of the two-dimensional result.

    Returns:
        A function that builds the two-dimensional array.
    """
    return lambda: np.asarray(maker().reshape(-1, COLUMNS), order=order)


def _cube(maker: Callable[[], np.ndarray]) -> Callable[[], np.ndarray]:
    """Return a maker of the same values as `maker`'s, in three dimensions.

    Args:
        maker: Builds a one-dimensional array whose length CUBE_SHAPE's
            last two lengths divide.

    Returns:
        A function that builds the three-dimensional array, in C order.
    """
    return lambda: maker().reshape(CUBE_SHAPE).copy()


def _compress_shape_cases(dtype: str, kernel: str | None) -> Iterator[Case]:
    """Yield the cases of `np.compress` and `np.extract` with arrays of two dimensions.

    Without an axis both flatten `x` in C order, so a contiguous `x` of any
    shape is taken; `np.extract` flattens the mask too, and `np.compress`
    raises for one of two dimensions.

    Args:
        dtype: Element type of `x`, as a spec name.
        kernel: The compress kernel for that type, or None.

    Yields:
        The cases.
    """
    n = ORDINARY_N
    x_flat = partial(values, dtype, n)
    mask_flat = partial(values, "bool", n, arg="mask")
    shapes = (
        ("x two-dimensional", _reshaped(x_flat), mask_flat, kernel, kernel),
        ("x two-dimensional, Fortran order", _reshaped(x_flat, "F"), mask_flat, None, None),
        ("both two-dimensional", _reshaped(x_flat), _reshaped(mask_flat), None, kernel),
        ("mask two-dimensional, Fortran order", x_flat, _reshaped(mask_flat, "F"), None, None),
        ("x zero-dimensional", lambda: np.array(x_flat()[0]), lambda: np.array(True), None, None),
    )
    for text, x_maker, mask_maker, by_compress, by_extract in shapes:
        make = lambda x_maker=x_maker, mask_maker=mask_maker: (x_maker(), mask_maker())
        yield Case("compress", f"np.compress(mask, x) {dtype} {text}", make, _compress_call, by_compress)
        yield Case("compress", f"np.extract(mask, x) {dtype} {text}", make, _extract_call, by_extract)


def _select_shape_cases(dtype: str, kernel: str | None) -> Iterator[Case]:
    """Yield the cases of `x[mask]` with arrays of more than one dimension.

    A mask of the shape of `x` selects elements in C order, which the kernel
    takes for contiguous arrays. A mask of fewer dimensions selects rows, and
    one of the same size and another shape is an error.

    Args:
        dtype: Element type of `x`, as a spec name.
        kernel: The compress kernel for that type, or None.

    Yields:
        The cases.
    """
    n = ORDINARY_N
    x_flat = partial(values, dtype, n)
    mask_flat = partial(values, "bool", n, arg="mask")
    row_mask = partial(values, "bool", n // COLUMNS, arg="mask")
    shapes = (
        ("both two-dimensional", _reshaped(x_flat), _reshaped(mask_flat), kernel),
        ("both three-dimensional", _cube(x_flat), _cube(mask_flat), kernel),
        ("both two-dimensional, Fortran order", _reshaped(x_flat, "F"), _reshaped(mask_flat, "F"), None),
        ("x two-dimensional, mask over its rows", _reshaped(x_flat), row_mask, None),
        ("x two-dimensional, mask of the same size and one dimension", _reshaped(x_flat), mask_flat, None),
        ("both two-dimensional, shapes transposed", _reshaped(x_flat), lambda: mask_flat().reshape(COLUMNS, -1), None),
        ("both empty and two-dimensional", lambda: np.zeros((0, COLUMNS), np_dtype(dtype)),
         lambda: np.zeros((0, COLUMNS), np.bool_), kernel),
    )
    for text, x_maker, mask_maker, expect in shapes:
        make = lambda x_maker=x_maker, mask_maker=mask_maker: (x_maker(), mask_maker())
        yield Case("compress", f"x[mask] {dtype} {text}", make, lambda x, mask: x[mask], expect)


def _compress_call(x, mask):
    """Return `np.compress(mask, x)`."""
    return np.compress(mask, x)


def _extract_call(x, mask):
    """Return `np.extract(mask, x)`."""
    return np.extract(mask, x)


# Value classes of `x` in the sweep of mask selection over every size and
# mask: the ones whose bit patterns a kernel that computed on its elements
# would change.
_COMPRESS_VALUE_CLASSES = {"f32": ("random", "nan_some"), "f64": ("random", "nan_some"), "i64": ("random", "extremes"),
                           "i32": ("random", "extremes"), "u8": ("random", "extremes"), "i8": ("random", "extremes"),
                           "bool": ("random",), "i16": ("random", "extremes"), "u16": ("random", "extremes")}


# Element counts around the blocks in which the binding runs a compress or
# nonzero kernel into the result (COMPRESS_BLOCK in hook_index.c and
# NONZERO_BLOCK in hook_method.c, 2,048 elements each), and one that is not a
# whole number of the 8-byte words in which it counts the mask.
SELECTION_BLOCK_SIZES = (2047, 2048, 2049, 4095, 4096, 4097, 6143, 6145, 20003)
# Shares of a mask, from its start, that are False before the rest is True, or
# True before the rest is False: selections that fill the result from one end,
# so that the blocks that run on the stack are the first or the last ones.
SELECTION_SPLITS = (0.25, 0.5, 0.9)
# Shares of True in the random masks of the nonzero cases around the pieces:
# a few True, where each piece leaves room nearly as large as itself and the
# pieces are many, and half, where the room halves from piece to piece.
NONZERO_RANDOM_SHARES = (0.001, 0.05, 0.5)
# Scales a share to a whole number, for the seed of its random mask.
NONZERO_SHARE_SCALE = 1000


def _split_mask(n: int, share: float, first: bool) -> np.ndarray:
    """Return a mask whose first `share` of elements are `first` and the rest are not.

    Args:
        n: Element count.
        share: Fraction of the mask, from its start, that holds `first`.
        first: The value of the leading elements.

    Returns:
        The boolean array.
    """
    mask = np.full(n, not first)
    mask[: int(n * share)] = first
    return mask


def _mask_with_bad_byte(n: int, position: int) -> np.ndarray:
    """Return a random mask whose element at `position` is True, stored as the byte 2.

    Args:
        n: Element count.
        position: Index of the one byte other than 0 and 1.

    Returns:
        The boolean array.
    """
    raw = values("bool", n, arg="mask").astype(np.uint8)
    raw[position] = BAD_MASK_BYTES[0]
    return raw.view(np.bool_)


def _select(x, mask):
    """Return `x[mask]`."""
    return x[mask]


def _compress_block_cases(dtype: str, kernel: str) -> Iterator[Case]:
    """Yield the cases of `x[mask]` around the binding's blocks.

    The binding counts the mask, allocates the result at its size and runs the
    kernel block by block, straight into the result while the result has room
    for a block and on the stack after that. These masks select from one end
    only, and each element count is around a block's edge. A mask with one bad
    byte, first, last or in its middle, is NumPy's: the count must see it
    wherever it is, including in the bytes after the last whole word.

    Args:
        dtype: Element type of `x`, as a spec name.
        kernel: The compress kernel for that type.

    Yields:
        The cases.
    """
    for n in SELECTION_BLOCK_SIZES:
        for share in SELECTION_SPLITS:
            for first in (False, True):
                mask_maker = partial(_split_mask, n, share, first)
                make = partial(_values_and_mask, dtype, n, "random", mask_maker)
                yield Case("compress", f"x[mask] {dtype} n={n} first {share} of mask {first}", make, _select, kernel)
        dirty_expect = ANY if kernel in ("compress_f32", "compress_f64") else kernel
        for position in (0, n // 2, n - 1):
            mask_maker = partial(_mask_with_bad_byte, n, position)
            make = partial(_values_and_mask, dtype, n, "random", mask_maker)
            yield Case("compress", f"x[mask] {dtype} n={n} mask byte {position} is {BAD_MASK_BYTES[0]}", make, _select,
                       dirty_expect)


def compress_cases() -> Iterator[Case]:
    """Yield the cases of `x[mask]`, `np.compress(mask, x)` and `np.extract(mask, x)`.

    int64 elements are selected by the float64 kernel, which moves 64-bit
    elements without computing on them, and int32 elements by the float32 one.
    Likewise int8 and bool by compress_u8, and uint16 by compress_i16.
    """
    kernels = {"f32": "compress_f32", "f64": "compress_f64", "i64": "compress_f64", "i32": "compress_f32",
               "u8": "compress_u8", "i8": "compress_u8", "bool": "compress_u8",
               "i16": "compress_i16", "u16": "compress_i16"}
    select = Spelling("x[mask]", lambda x, mask: x[mask], any_shape=False)
    functions = (
        Spelling("np.compress(mask, x)", _compress_call),
        Spelling("np.extract(mask, x)", _extract_call),
    )
    others = (
        *functions,
        Spelling("np.compress(mask, x, axis=None, out=None)", lambda x, mask: np.compress(mask, x, axis=None, out=None)),
        Spelling("np.compress(condition=mask, a=x)", lambda x, mask: np.compress(condition=mask, a=x)),
        Spelling("np.extract(condition=mask, arr=x)", lambda x, mask: np.extract(condition=mask, arr=x)),
        Spelling("np.compress(mask, x, axis=0)", lambda x, mask: np.compress(mask, x, axis=0), NEVER),
        Spelling("np.compress(mask, x, out=o)", _compress_into, NEVER),
        Spelling("np.compress(mask.astype(int), x)", lambda x, mask: np.compress(np.asarray(mask).astype(int), x), NEVER),
        Spelling("np.extract(mask.astype(int), x)", lambda x, mask: np.extract(np.asarray(mask).astype(int), x), NEVER),
        Spelling("x[mask,]", lambda x, mask: x[mask,], NEVER),
        Spelling("x[mask][:3]", lambda x, mask: x[mask][:3], any_shape=False),
    )
    for dtype, kernel in kernels.items():
        for n in VALUE_SIZES:
            for mask_label, mask_maker in _mask_makers(n):
                for x_class in _COMPRESS_VALUE_CLASSES[dtype]:
                    make = partial(_values_and_mask, dtype, n, x_class, mask_maker)
                    yield Case("compress", f"x[mask] {dtype} n={n} x={x_class} {mask_label}", make, select.call, kernel)
                for spelling in functions:
                    make = partial(_values_and_mask, dtype, n, "random", mask_maker)
                    yield Case("compress", f"{spelling.text} {dtype} n={n} {mask_label}", make, spelling.call, kernel)
    for dtype in ("f32", "f64", "i64", "u64", "i32", "u32", "u8", "i8", "bool", "i16", "u16"):
        kernel = kernels.get(dtype)
        for n in (0, *LAYOUT_SIZES):
            plain_mask = partial(values, "bool", n, arg="mask")
            for spelling in (select, *others):
                for variant in variants_for(dtype, n):
                    if variant.dims != 1:
                        continue
                    yield Case("compress", f"{spelling.text} {dtype} n={n} x={variant.name}",
                               partial(_x_and_mask, dtype, n, variant, plain_mask), spelling.call,
                               expectation(kernel, spelling, variant, n))
                for variant in variants_for("bool", n):
                    if variant.dims != 1:
                        continue
                    mask_maker = partial(_variant_of, "bool", n, variant, "mask")
                    yield Case("compress", f"{spelling.text} {dtype} n={n} mask={variant.name}",
                               partial(_x_and_mask, dtype, n, CONTIGUOUS, mask_maker), spelling.call,
                               expectation(kernel, spelling, variant, n))
            if n:
                dirty_expect = None if kernel is None else (
                    ANY if kernel in ("compress_f32", "compress_f64") else kernel
                )
                for spelling in (select, *functions):
                    for byte in BAD_MASK_BYTES:
                        yield Case("compress", f"{spelling.text} {dtype} n={n} mask bytes are {byte}",
                                   partial(_x_and_mask, dtype, n, CONTIGUOUS, partial(_bad_mask, n, byte)),
                                   spelling.call, dirty_expect)
                    for change, text in ((-1, "one short"), (1, "one long")):
                        other = partial(values, "bool", n + change, arg="mask")
                        yield Case("compress", f"{spelling.text} {dtype} n={n} mask {text}",
                                   partial(_x_and_mask, dtype, n, CONTIGUOUS, other), spelling.call, None)
        yield from _select_shape_cases(dtype, kernel)
        yield from _compress_shape_cases(dtype, kernel)
        if kernel is not None:
            yield from _compress_block_cases(dtype, kernel)


def _values_and_mask(dtype: str, n: int, x_class: str, mask_maker: Callable[[], np.ndarray]) -> tuple:
    """Build `x` from a value class and a mask from a maker."""
    return (values(dtype, n, x_class), mask_maker())


def _variant_of(dtype: str, n: int, variant: Variant, arg: str) -> object:
    """Build random values of `dtype` in a variant."""
    return _build_values(variant, dtype, n, arg=arg)


def _assign(value, x, mask):
    """Run `x[mask] = value` and return `x`."""
    x[mask] = value
    return x


def _putmask(value, x, mask):
    """Run `np.putmask(x, mask, value)` and return `x`."""
    np.putmask(x, mask, value)
    return x


def _copyto(value, x, mask):
    """Run `np.copyto(x, value, where=mask)` and return `x`."""
    np.copyto(x, value, where=mask)
    return x


def _overlapping(n: int) -> tuple:
    """Build an array and a boolean mask that is a view of the array's own bytes."""
    x = np.zeros(n, np.float64)
    x.view(np.uint8)[:n:OVERLAP_EVERY] = 1
    return (x, x.view(np.bool_)[:n])


# Element types of the masked-assignment cases, and the kernel that takes
# each. The kernels move bits, so int64 goes to the float64 one and int32 to
# the float32 one. uint8 has none.
_MASKFILL_KERNELS = {"f64": "maskfill_f64", "f32": "maskfill_f32", "i64": "maskfill_f64", "i32": "maskfill_f32",
                     "u8": None}
# The element types that are floats and those that are integers, as the
# kinds of value each takes are written below.
_FLOATS = frozenset({"f64", "f32"})
_INTS = frozenset({"i64", "i32"})
_F64 = frozenset({"f64"})
_ALL = _FLOATS | _INTS
_NONE: frozenset = frozenset()
# A signalling NaN as a Python float: the conversion to float32 raises the
# invalid flag, so NumPy keeps it for float32.
_SIGNALLING_NAN = float(np.array(0x7FF0000000000001, np.uint64).view(np.float64))

# Values assigned through a mask, with the element types whose kernel takes
# them: float64 takes a Python float, or a Python int that converts to a
# double; float32 a Python float that is a quiet NaN, an infinity, a zero or
# rounds to a normal float32, a Python int of at most 2**24 in magnitude, and
# an np.float32; int64 and int32 a Python int in their range and their own
# NumPy scalar. Everything else is NumPy's, including its warnings and errors.
_FILL_VALUES: tuple[tuple[str, object, frozenset], ...] = (
    ("0.0", 0.0, _FLOATS), ("1.5", 1.5, _FLOATS), ("-0.0", -0.0, _FLOATS), ("nan", float("nan"), _FLOATS),
    ("-inf", float("-inf"), _FLOATS), ("5e-324", 5e-324, _F64), ("0", 0, _ALL), ("-3", -3, _ALL),
    ("2**53", 2**53, _F64 | {"i64"}), ("2**53 + 1", 2**53 + 1, _F64 | {"i64"}), ("2**70", 2**70, _F64),
    ("10**400", 10**400, _NONE), ("True", True, _NONE), ("np.float64(2.0)", np.float64(2.0), _NONE),
    ("np.float32(2.0)", np.float32(2.0), frozenset({"f32"})), ("array", np.array(7.0), _NONE),
    ("'1.5'", "1.5", _NONE), ("None", None, _NONE), ("1j", 1j, _NONE),
    # float32's rounding, overflow and underflow.
    ("0.1", 0.1, _FLOATS), ("-1e30", -1e30, _FLOATS), ("1e300", 1e300, _F64),
    ("3.4028235e38", 3.4028235e38, _FLOATS), ("3.4028235677973366e38", 3.4028235677973366e38, _F64),
    ("1.1754943508222875e-38", 1.1754943508222875e-38, _FLOATS), ("1e-40", 1e-40, _F64),
    ("1e-50", 1e-50, _F64), ("signalling nan", _SIGNALLING_NAN, _F64), ("np.float32(nan)", np.float32("nan"),
                                                                        frozenset({"f32"})),
    ("np.float16(1.5)", np.float16(1.5), _NONE), ("np.longdouble(0.1)", np.longdouble(0.1), _NONE),
    # Python ints at the edges of float32's exact integers and of int32 and int64.
    ("2**24", 2**24, _ALL), ("-2**24 - 1", -2**24 - 1, _F64 | _INTS), ("2**31 - 1", 2**31 - 1, _F64 | _INTS),
    ("-2**31", -2**31, _F64 | _INTS), ("2**31", 2**31, _F64 | {"i64"}), ("-2**31 - 1", -2**31 - 1, _F64 | {"i64"}),
    ("2**63 - 1", 2**63 - 1, _F64 | {"i64"}), ("-2**63", -2**63, _F64 | {"i64"}), ("2**63", 2**63, _F64),
    ("-2**63 - 1", -2**63 - 1, _F64),
    # NumPy integer scalars: each array's own type is taken, the others converted by NumPy.
    ("np.int64(5)", np.int64(5), frozenset({"i64"})), ("np.int64(-2**40)", np.int64(-2**40), frozenset({"i64"})),
    ("np.int32(5)", np.int32(5), frozenset({"i32"})), ("np.int32(-2**31)", np.int32(-2**31), frozenset({"i32"})),
    ("np.uint32(2**32 - 1)", np.uint32(2**32 - 1), _NONE), ("np.int8(-3)", np.int8(-3), _NONE),
    ("np.True_", np.True_, _NONE), ("2.0", 2.0, _FLOATS),
)
# An ordinary value of each element type, for the cases about layouts.
_ORDINARY_FILL = {"f64": 1.5, "f32": 1.5, "i64": 3, "i32": 3, "u8": 3}
# Values for the sweep over sizes and masks, by element type.
_SIZE_FILLS = {
    "f64": ((("0.0", 0.0), ("1.5", 1.5), ("-0.0", -0.0), ("nan", float("nan")))),
    "f32": ((("0.0", 0.0), ("1.5", 1.5), ("-0.0", -0.0), ("nan", float("nan")))),
    "i64": ((("0", 0), ("-3", -3), ("2**40", 2**40))),
    "i32": ((("0", 0), ("-3", -3), ("2**31 - 1", 2**31 - 1))),
}


def _copyto_casting(value, x, mask):
    """Run `np.copyto(x, value, casting='same_kind', where=mask)` and return `x`."""
    np.copyto(x, value, casting="same_kind", where=mask)
    return x


def _copyto_positional(value, x, mask):
    """Run `np.copyto(x, value, 'same_kind', mask)` and return `x`."""
    np.copyto(x, value, "same_kind", mask)
    return x


def _copyto_keywords(value, x, mask):
    """Run `np.copyto(dst=x, src=value, where=mask)` and return `x`."""
    np.copyto(dst=x, src=value, where=mask)
    return x


def _copyto_unmasked(value, x, mask):
    """Run `np.copyto(x, value)`, which has no mask, and return `x`."""
    np.copyto(x, value)
    return x


def _putmask_keywords(value, x, mask):
    """Run `np.putmask(x, mask=mask, values=value)` and return `x`."""
    np.putmask(x, mask=mask, values=value)
    return x


def _putmask_list(value, x, mask):
    """Run `np.putmask(x, mask, [value, value])`, which repeats a list of values, and return `x`."""
    np.putmask(x, mask, [value, value])
    return x


def _int_mask(maker: Callable[[], np.ndarray]) -> Callable[[], np.ndarray]:
    """Return a maker of the same mask as `maker`'s, stored as int64 0 and 1."""
    return lambda: maker().astype(np.int64)


# The ways to write a masked assignment of a scalar: as text, the function
# that makes it, and whether the kernel may take it. All but the first are
# function hooks.
_ASSIGNMENTS: tuple[tuple[str, Callable, bool], ...] = (
    ("x[mask] = v", _assign, True),
    ("np.putmask(x, mask, v)", _putmask, True),
    ("np.copyto(x, v, where=mask)", _copyto, True),
    ("np.putmask(x, mask=mask, values=v)", _putmask_keywords, True),
    ("np.copyto(dst=x, src=v, where=mask)", _copyto_keywords, True),
    ("np.copyto(x, v, 'same_kind', mask)", _copyto_positional, False),
    ("np.copyto(x, v, casting='same_kind', where=mask)", _copyto_casting, False),
    ("np.copyto(x, v)", _copyto_unmasked, False),
    ("np.putmask(x, mask, [v, v])", _putmask_list, False),
)
# The function forms among them that take the kernel under the same
# conditions as `x[mask] = v`.
_FUNCTION_ASSIGNMENTS = _ASSIGNMENTS[1:3]


def _maskfill_shape_cases(dtype: str, takes: str | None) -> Iterator[Case]:
    """Yield the masked assignments whose arrays have two dimensions or none.

    `np.putmask` needs only the sizes of `x` and the mask to match and reads
    both in C order. `np.copyto` broadcasts the mask against `x`, so the
    kernel takes it only for matching shapes. `x[mask] = v` is taken for a
    mask of the shape of `x`; a mask of another shape selects rows or is an
    error, and is NumPy's.

    Args:
        dtype: Element type of `x`, as a spec name.
        takes: The kernel for that type, or None.

    Yields:
        The cases.
    """
    n = ORDINARY_N
    x_flat = partial(values, dtype, n)
    mask_flat = partial(values, "bool", n, arg="mask")
    shapes = (
        # (text, x, mask, taken by x[mask] = v, by putmask, by copyto)
        ("both two-dimensional", _reshaped(x_flat), _reshaped(mask_flat), takes, takes, takes),
        ("both three-dimensional", _cube(x_flat), _cube(mask_flat), takes, takes, takes),
        ("both two-dimensional, shapes transposed", _reshaped(x_flat), lambda: mask_flat().reshape(COLUMNS, -1),
         None, takes, None),
        ("x two-dimensional, mask over its rows", _reshaped(x_flat), partial(values, "bool", n // COLUMNS, arg="mask"),
         None, None, None),
        ("x two-dimensional, mask one-dimensional", _reshaped(x_flat), mask_flat, None, takes, None),
        ("x one-dimensional, mask two-dimensional", x_flat, _reshaped(mask_flat), None, takes, None),
        ("x two-dimensional, Fortran order", _reshaped(x_flat, "F"), _reshaped(mask_flat, "F"), None, None, None),
        ("x zero-dimensional", lambda: np.array(x_flat()[0]), lambda: np.array(True), None, None, None),
        ("x empty two-dimensional", lambda: np.zeros((0, COLUMNS), np_dtype(dtype)),
         lambda: np.zeros((0, COLUMNS), np.bool_), takes, takes, takes),
    )
    for text, x_maker, mask_maker, *expects in shapes:
        make = lambda x_maker=x_maker, mask_maker=mask_maker: (x_maker(), mask_maker())
        fill = _ORDINARY_FILL[dtype]
        for (spelling, function, _), expect in zip(_ASSIGNMENTS[:3], expects):
            yield Case("maskfill", f"{spelling} with v={fill} {dtype} {text}", make, partial(function, fill), expect)


def maskfill_cases() -> Iterator[Case]:
    """Yield the cases of `x[mask] = value`, `np.putmask` and `np.copyto(..., where=mask)`."""
    for dtype, fills in _SIZE_FILLS.items():
        kernel = _MASKFILL_KERNELS[dtype]
        for n in VALUE_SIZES:
            for mask_label, mask_maker in _mask_makers(n):
                for text, value in fills:
                    yield Case("maskfill", f"x[mask] = {text} {dtype} n={n} {mask_label}",
                               partial(_values_and_mask, dtype, n, "random", mask_maker), partial(_assign, value),
                               kernel)
                fill = _ORDINARY_FILL[dtype]
                for spelling, function, _ in _FUNCTION_ASSIGNMENTS:
                    yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} {mask_label}",
                               partial(_values_and_mask, dtype, n, "random", mask_maker), partial(function, fill),
                               kernel)
    for dtype, takes in _MASKFILL_KERNELS.items():
        fill = _ORDINARY_FILL[dtype]
        for n in (0, *LAYOUT_SIZES):
            plain_mask = partial(values, "bool", n, arg="mask")
            for spelling, function, by_kernel in _ASSIGNMENTS:
                for text, value, taken in _FILL_VALUES:
                    yield Case("maskfill", f"{spelling} with v={text} {dtype} n={n}",
                               partial(_x_and_mask, dtype, n, CONTIGUOUS, plain_mask), partial(function, value),
                               takes if dtype in taken and by_kernel else None)
            for spelling, function, _ in _ASSIGNMENTS[:3]:
                for variant in variants_for(dtype, n):
                    if variant.dims != 1 or variant.name == "list":
                        continue
                    expect = takes if variant.plain and variant.writeable else None
                    if takes and (not variant.predictable or (n == 0 and not variant.plain)):
                        expect = ANY
                    yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} x={variant.name}",
                               partial(_x_and_mask, dtype, n, variant, plain_mask), partial(function, fill), expect)
                for variant in variants_for("bool", n):
                    if variant.dims != 1:
                        continue
                    expect = takes if variant.plain else (ANY if takes and n == 0 else None)
                    yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} mask={variant.name}",
                               partial(_x_and_mask, dtype, n, CONTIGUOUS, partial(_variant_of, "bool", n, variant, "mask")),
                               partial(function, fill), expect)
                yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} mask=int64",
                           partial(_x_and_mask, dtype, n, CONTIGUOUS, _int_mask(plain_mask)), partial(function, fill), None)
                if n:
                    for byte in BAD_MASK_BYTES:
                        yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} mask bytes are {byte}",
                                   partial(_x_and_mask, dtype, n, CONTIGUOUS, partial(_bad_mask, n, byte)),
                                   partial(function, fill), takes)
                    short = partial(values, "bool", n - 1, arg="mask")
                    yield Case("maskfill", f"{spelling} with v={fill} {dtype} n={n} mask one short",
                               partial(_x_and_mask, dtype, n, CONTIGUOUS, short), partial(function, fill), None)
        yield from _maskfill_shape_cases(dtype, takes)
    for spelling, function, _ in _ASSIGNMENTS[:3]:
        yield Case("maskfill", f"{spelling} with v=1.5 where mask is a view of x", partial(_overlapping, ORDINARY_N),
                   partial(function, 1.5), None)
    yield from _maskscatter_cases()


_MASKSCATTER_LOOPS = {
    "f64": "maskscatter_64", "i64": "maskscatter_64", "u64": "maskscatter_64",
    "f32": "maskscatter_32", "i32": "maskscatter_32", "u32": "maskscatter_32",
    "u8": None, "i16": None,
}


def _assign_array(x: np.ndarray, mask: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Assign `x[mask] = v` in place and return `x`."""
    x[mask] = v
    return x


def _maskscatter_make(dtype: str, shape: tuple[int, ...], mask_mode: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(x, mask, v)` for an array-valued `x[mask] = v` case."""
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    dt = np_dtype(dtype)
    if np.issubdtype(dt, np.floating):
        x = rng.standard_normal(n).astype(dt).reshape(shape)
    else:
        high = min(1000, int(np.iinfo(dt).max))
        x = rng.integers(0, high, size=n, dtype=dt).reshape(shape)
    if mask_mode == "all_false":
        mask = np.zeros(shape, dtype=np.bool_)
    elif mask_mode == "all_true":
        mask = np.ones(shape, dtype=np.bool_)
    elif mask_mode == "sparse":
        mask = (rng.random(n) < 0.05).reshape(shape)
    elif mask_mode == "dirty":
        raw = (rng.random(n) < 0.5).astype(np.uint8)
        raw[raw == 1] = rng.choice(np.array([1, 2, 127, 128, 255], dtype=np.uint8), int(raw.sum()))
        mask = raw.view(np.bool_).reshape(shape)
    else:
        mask = (rng.random(n) < 0.5).reshape(shape)
    count = int(mask.sum())
    if np.issubdtype(dt, np.floating):
        v = rng.standard_normal(count).astype(dt)
    else:
        high = min(1000, int(np.iinfo(dt).max))
        v = rng.integers(0, high, size=count, dtype=dt)
    return x, mask, v


def _maskscatter_cases() -> Iterator[Case]:
    """Yield test cases for `x[mask] = array_v`."""
    for dtype, expected in _MASKSCATTER_LOOPS.items():
        for n in (0, 1, 7, 16, 100, 8192, 8193):
            for mode in ("all_false", "all_true", "sparse", "dense", "dirty"):
                if n == 0 and mode != "dense":
                    continue
                yield Case("maskfill", f"x[mask] = array_v {dtype} n={n} {mode}",
                           partial(_maskscatter_make, dtype, (n,), mode, seed=n + len(mode)),
                           _assign_array, expected)
        yield Case("maskfill", f"x[mask] = array_v {dtype} 2D",
                   partial(_maskscatter_make, dtype, (19, 13), "dense", seed=7),
                   _assign_array, expected)
        yield Case("maskfill", f"x[mask] = array_v {dtype} 3D",
                   partial(_maskscatter_make, dtype, (5, 7, 9), "dirty", seed=11),
                   _assign_array, expected)

    # Declined cases: broadcast len(v)==1, wrong len(v), wrong dtype, 2D v,
    # overlapping views, read-only x, odd-byte offset views (taken), and
    # np.putmask / np.copyto with array v (must not hit maskscatter).
    def _bcast_one():
        x, mask, _ = _maskscatter_make("f64", (20,), "all_true", seed=1)
        return x, mask, np.array([3.5], dtype=np.float64)

    def _wrong_len():
        x, mask, v = _maskscatter_make("f64", (20,), "all_true", seed=2)
        return x, mask, v[:-1]

    def _wrong_dtype():
        x, mask, v = _maskscatter_make("f64", (20,), "dense", seed=3)
        return x, mask, v.astype(np.float32)

    def _v_2d():
        x, mask, v = _maskscatter_make("f64", (20,), "all_true", seed=4)
        return x, mask, v.reshape(1, -1)

    def _overlap_v():
        buf = np.arange(32, dtype=np.float64)
        mask = np.zeros(32, dtype=np.bool_)
        mask[:8] = True
        return buf, mask, buf[4:12]

    def _readonly_x():
        x, mask, v = _maskscatter_make("f64", (20,), "dense", seed=5)
        x.flags.writeable = False
        return x, mask, v

    def _odd_offset():
        xb = np.zeros(20 * 8 + 1, dtype=np.uint8)
        x = xb[1:].view(np.float64)
        x[:] = np.arange(20, dtype=np.float64)
        mask = (np.arange(20) % 2) == 0
        vb = np.zeros(10 * 8 + 3, dtype=np.uint8)
        v = vb[3:].view(np.float64)
        v[:] = np.arange(10, dtype=np.float64) * 10.0
        return x, mask, v

    def _putmask_array(x, mask, v):
        np.putmask(x, mask, v)
        return x

    def _copyto_array(x, mask, v):
        np.copyto(x, v, where=mask)
        return x

    yield Case("maskfill", "x[mask] = array_v len(v)==1 broadcast", _bcast_one, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v wrong len(v) raises", _wrong_len, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v wrong v dtype", _wrong_dtype, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v 2D v", _v_2d, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v overlapping x and v", _overlap_v, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v readonly x", _readonly_x, _assign_array, None)
    yield Case("maskfill", "x[mask] = array_v odd-byte offset", _odd_offset, _assign_array, "maskscatter_64")
    yield Case("maskfill", "np.putmask(x, mask, array_v) declined",
               partial(_maskscatter_make, "f64", (20,), "dense", seed=6), _putmask_array, None)
    yield Case("maskfill", "np.copyto(x, array_v, where=mask) declined",
               partial(_maskscatter_make, "f64", (20,), "all_true", seed=8), _copyto_array, None)


# Element types of the scatter cases, and the loop that takes each. The loops
# move bits, so the integer types of each width go to the float loop of that
# width. uint8 and int16 have none.
_SCATTER_LOOPS = {"f64": "scatter_f64", "f32": "scatter_f32", "i64": "scatter_f64", "i32": "scatter_f32",
                  "u64": "scatter_f64", "u32": "scatter_f32", "u8": None, "i16": None}
# The element types of the sweep over sizes, kinds of index and values.
_SCATTER_SWEPT = ("f64", "f32", "i64", "i32")
# Target sizes of that sweep: the smallest, a few small ones, and either side
# of the 8,192 positions from which the loops release the interpreter lock.
SCATTER_SIZES = (1, 2, 7, 16, 100, 1000, 8191, 8192, 8193, 20000)
# Value classes the sweep writes, by NumPy's kind letter of the element type:
# bits a loop could lose (a NaN's payload, a negative zero, a denormal) and
# integers at their extremes.
_SCATTER_CLASSES = {"f": ("random", "nan_some", "denormal", "neg_zero_at"), "i": ("random", "extremes")}
# A position beyond every target of the cases, and the most negative int64.
SCATTER_HUGE = 2**62
SCATTER_MOST_NEGATIVE = -(2**63)


def _scatter_rng(n: int, label: str) -> np.random.Generator:
    """Return a generator that gives the same positions for one size and one kind of index every time.

    Args:
        n: Size of the target.
        label: The kind of index, which varies the stream.

    Returns:
        A seeded generator.
    """
    return np.random.default_rng([SEED, n, sum(map(ord, label))])


def _drawn_positions(label: str, n: int, m: int) -> np.ndarray:
    """Return m positions from 0 to n - 1 drawn with repeats, as np.intp.

    Args:
        label: The kind of index, which varies the stream.
        n: Size of the target.
        m: Number of positions.

    Returns:
        The index.
    """
    return _scatter_rng(n, label).integers(0, n, m).astype(np.intp)


# Kinds of index whose every position is in range, as (label, maker of the
# positions for a target of n elements): in order, back to front, shuffled,
# drawn with repeats, all at one place (only the last write may stay), fewer
# and more positions than elements, and none.
_GOOD_INDICES: tuple[tuple[str, Callable[[int], np.ndarray]], ...] = (
    ("idx in order", lambda n: np.arange(n, dtype=np.intp)),
    ("idx back to front", lambda n: np.arange(n, dtype=np.intp)[::-1].copy()),
    ("idx shuffled", lambda n: _scatter_rng(n, "shuffled").permutation(n).astype(np.intp)),
    ("idx with repeats", lambda n: _drawn_positions("repeats", n, n)),
    ("idx all one position", lambda n: np.full(n, n // 2, np.intp)),
    ("idx fewer than n", lambda n: _drawn_positions("fewer", n, max(n // 3, 1))),
    ("idx more than n", lambda n: _drawn_positions("more", n, 2 * n + 1)),
    ("idx empty", lambda n: np.empty(0, np.intp)),
)


def _repeats_index(n: int) -> np.ndarray:
    """Return the ordinary index of the layout cases: n positions drawn with repeats."""
    return _drawn_positions("repeats", n, n)


def _with_position(n: int, at: int, position: int) -> np.ndarray:
    """Return the positions 0 to n - 1 in order with one of them replaced.

    Args:
        n: Size of the target and of the index.
        at: Which element of the index to replace.
        position: What to put there.

    Returns:
        The np.intp index.
    """
    index = np.arange(n, dtype=np.intp)
    index[at] = position
    return index


def _bad_indices(n: int) -> Iterator[tuple[str, Callable[[], np.ndarray], bool]]:
    """Yield the indices of n positions of which one is negative or out of range: first, in the middle and last.

    NumPy wraps a negative position and refuses one out of range, so every
    one of these is NumPy's.

    Args:
        n: Size of the target and of the index.

    Yields:
        (label, maker of the index, whether the bad position is far out of
        range). NumPy's np.put with mode='wrap' brings a position into range
        by adding or subtracting the array's length once per step, which for
        2**62 or -2**63 on a short array does not finish in any useful time,
        so such an index is not given to that spelling.
    """
    for text, position in (("-1", -1), (f"-{n}", -n), (str(n), n), ("2**62", SCATTER_HUGE),
                           ("-2**63", SCATTER_MOST_NEGATIVE)):
        far = abs(position) > n
        for at in sorted({0, n // 2, n - 1}):
            yield f"idx[{at}] = {text}", partial(_with_position, n, at, position), far


def _assign_at(x, index, value):
    """Run `x[index] = value` and return `x`."""
    x[index] = value
    return x


def _put_function(x, index, value):
    """Run `np.put(x, index, value)` and return `x`."""
    np.put(x, index, value)
    return x


def _put_method(x, index, value):
    """Run `x.put(index, value)` and return `x`."""
    x.put(index, value)
    return x


def _put_keywords(x, index, value):
    """Run `x.put(indices=index, values=value, mode='raise')` and return `x`."""
    x.put(indices=index, values=value, mode="raise")
    return x


def _put_clip(x, index, value):
    """Run `np.put(x, index, value, mode='clip')` and return `x`."""
    np.put(x, index, value, mode="clip")
    return x


def _put_wrap(x, index, value):
    """Run `np.put(x, index, value, mode='wrap')` and return `x`."""
    np.put(x, index, value, mode="wrap")
    return x


def _put_mode_number(x, index, value):
    """Run `x.put(index, value, 0)`, a mode given as a number, and return `x`."""
    x.put(index, value, 0)
    return x


# The ways to write a scatter: as text, the function that makes it, and
# whether it reads its arrays in C order whatever their shapes (np.put) or
# needs all three one-dimensional (`x[idx] = v`). In range, every mode of
# np.put writes the same.
_SCATTERS: tuple[tuple[str, Callable, bool], ...] = (
    ("x[idx] = v", _assign_at, False),
    ("np.put(x, idx, v)", _put_function, True),
    ("x.put(idx, v)", _put_method, True),
    ("x.put(indices=idx, values=v, mode='raise')", _put_keywords, True),
    ("np.put(x, idx, v, mode='clip')", _put_clip, True),
    ("np.put(x, idx, v, mode='wrap')", _put_wrap, True),
)
# The two spellings of the sweep: one through each hook.
_SWEPT_SCATTERS = _SCATTERS[:2]


def _scatter_arguments(target: Callable[[], object], index: Callable[[], object],
                       value: Callable[[int], object]) -> tuple:
    """Build a target, an index and what to write.

    Args:
        target: Builds the target.
        index: Builds the index.
        value: Builds the values for an index of the given number of
            elements, or returns a scalar.

    Returns:
        (target, index, values).
    """
    positions = index()
    return (target(), positions, value(int(np.size(positions))))


def _scatter_values(dtype: str, cls: str = judge_cases.RANDOM) -> Callable[[int], np.ndarray]:
    """Return a maker of m values of a value class, with the class's special element in the middle.

    A positional class has no place for its element in no values, so for
    m = 0 the maker builds random ones: an empty array either way.

    Args:
        dtype: Element type, as a spec name.
        cls: Value class.

    Returns:
        The maker, taking m.
    """
    return lambda m: values(dtype, m, cls if m else judge_cases.RANDOM, m // 2, arg="v")


def _scatter_sweep_cases() -> Iterator[Case]:
    """Yield `x[idx] = v` and `np.put` at every size, with every kind of index in range and every value class,
    and every spelling with one position negative or out of range."""
    for dtype in _SCATTER_SWEPT:
        loop = _SCATTER_LOOPS[dtype]
        for n in SCATTER_SIZES:
            target = partial(values, dtype, n)
            for index_label, index_maker in _GOOD_INDICES:
                for cls in _SCATTER_CLASSES[np_dtype(dtype).kind]:
                    make = partial(_scatter_arguments, target, partial(index_maker, n), _scatter_values(dtype, cls))
                    for spelling, function, _ in _SWEPT_SCATTERS:
                        yield Case("scatter", f"{spelling} {dtype} n={n} {index_label} v={cls}", make, function, loop)
            for index_label, index_maker, far in _bad_indices(n):
                make = partial(_scatter_arguments, target, index_maker, _scatter_values(dtype))
                for spelling, function, _ in _SCATTERS:
                    if far and function is _put_wrap:
                        continue
                    yield Case("scatter", f"{spelling} {dtype} n={n} {index_label}", make, function, None)


def _scatter_scalar(value: object, m: int) -> object:
    """Return `value`, whatever the number of positions `m`: the maker of a scalar to write."""
    return value


def _scatter_scalar_cases() -> Iterator[Case]:
    """Yield `x[idx] = s` and `np.put(x, idx, s)` with every scalar the masked-assignment cases write.

    The loops take the scalars the maskfill kernels take, by the same
    conversions, and none for the unsigned types.
    """
    for dtype, loop in _SCATTER_LOOPS.items():
        for n in (16, 20000):
            for text, value, taken in _FILL_VALUES:
                make = partial(_scatter_arguments, partial(values, dtype, n), partial(_repeats_index, n),
                               partial(_scatter_scalar, value))
                for spelling, function, _ in _SWEPT_SCATTERS:
                    yield Case("scatter", f"{spelling} with v={text} {dtype} n={n}", make, function,
                               loop if dtype in taken else None)


def _overlapping_values(n: int) -> tuple:
    """Build a float64 target, an index, and values that are the target's own first elements."""
    x = values("f64", n)
    return (x, np.arange(1, n // 2 + 1, dtype=np.intp), x[: n // 2])


def _overlapping_index(n: int) -> tuple:
    """Build an int64 target whose first half is the index, and values to write through it.

    Every position of the index is in range, so the call is NumPy's only for
    sharing memory with the target.
    """
    x = np.arange(n, dtype=np.int64)[::-1].copy()
    return (x, x[: n // 2], np.arange(n // 2, dtype=np.int64) + n)


def _layout_expectation(loop: str | None, variant: Variant, flat: bool, writes: bool) -> str | None:
    """Say whether a scatter loop takes a call with one array in a variant and the others plain.

    Args:
        loop: The loop for the target's element type, or None.
        variant: How the one array is laid out.
        flat: Whether the spelling is np.put's, which takes two dimensions.
        writes: Whether the array is the target, which must be writable.

    Returns:
        The loop, None, or ANY for a wrapper whose own methods decide.
    """
    if loop and not variant.predictable:
        return ANY
    takes = (variant.plain and variant.name != _MISALIGNED.name and (variant.dims == 1 or flat)
             and (variant.writeable or not writes))
    return loop if takes else None


def _scatter_type_layout_cases(dtype: str, loop: str | None) -> Iterator[Case]:
    """Yield the layout, kind, element-type and shape cases of one element type of the target.

    A function of its own so that the makers below close over this type's
    arrays, not over the last type of a loop.

    Args:
        dtype: Element type of the target, as a spec name.
        loop: The loop that takes it, or None.

    Yields:
        The cases.
    """
    n = ORDINARY_N
    rows = n // COLUMNS
    same = partial(values, dtype, n)
    plain_index = partial(_repeats_index, n)
    plain_values = _scatter_values(dtype)
    for spelling, function, flat in _SCATTERS:
        # The target in every layout and kind, written at positions in range of its rows too.
        for variant in variants_for(dtype, n):
            if variant.name == "list":
                continue
            make = partial(_scatter_arguments, partial(_variant_of, dtype, n, variant, "x"),
                           partial(_repeats_index, rows), plain_values)
            yield Case("scatter", f"{spelling} {dtype} x={variant.name}", make, function,
                       _layout_expectation(loop, variant, flat, True))
        # The index in every layout and kind.
        for variant in variants_for("i64", n):
            make = partial(_scatter_arguments, same, lambda variant=variant: variant.build(plain_index()),
                           plain_values)
            yield Case("scatter", f"{spelling} {dtype} idx={variant.name}", make, function,
                       _layout_expectation(loop, variant, flat, False))
        # The values in every layout and kind. n is a multiple of
        # COLUMNS, so the rows variant keeps every value.
        for variant in variants_for(dtype, n):
            make = partial(_scatter_arguments, same, plain_index,
                           lambda m, variant=variant: variant.build(plain_values(m)))
            yield Case("scatter", f"{spelling} {dtype} v={variant.name}", make, function,
                       _layout_expectation(loop, variant, flat, False))
        # Indices of other integer types, which NumPy converts.
        for index_dtype in ("i32", "u64", "i16", "u8"):
            make = partial(_scatter_arguments, same,
                           lambda index_dtype=index_dtype: plain_index().astype(np_dtype(index_dtype)) % 128,
                           plain_values)
            yield Case("scatter", f"{spelling} {dtype} idx={index_dtype}", make, function, None)
        # Values of another element type, which NumPy converts, and of
        # another number, which NumPy broadcasts, repeats, cuts short or
        # refuses.
        other = "f32" if dtype == "f64" else "f64"
        make = partial(_scatter_arguments, same, plain_index, _scatter_values(other))
        yield Case("scatter", f"{spelling} {dtype} v={other}", make, function, None)
        for text, count in (("one value", lambda m: 1), ("half as many values", lambda m: m // 2),
                            ("one value more", lambda m: m + 1), ("no values", lambda m: 0)):
            make = partial(_scatter_arguments, same, plain_index,
                           lambda m, count=count: plain_values(count(m)))
            yield Case("scatter", f"{spelling} {dtype} {text}", make, function, None)
        # All three two-dimensional, which np.put reads in C order.
        make = lambda: (same().reshape(-1, COLUMNS), plain_index().reshape(-1, COLUMNS),
                        plain_values(n).reshape(-1, COLUMNS))
        yield Case("scatter", f"{spelling} {dtype} all two-dimensional", make, function, loop if flat else None)
        # An empty target.
        make = lambda: (np.empty(0, np_dtype(dtype)), np.empty(0, np.intp), np.empty(0, np_dtype(dtype)))
        yield Case("scatter", f"{spelling} {dtype} x empty, idx empty", make, function, loop)
        make = lambda: (np.empty(0, np_dtype(dtype)), np.zeros(1, np.intp), plain_values(1))
        yield Case("scatter", f"{spelling} {dtype} x empty, idx [0]", make, function, None)


def _scatter_layout_cases() -> Iterator[Case]:
    """Yield the cases about the layout, kind, element type and shape of the target, the index and the values."""
    for dtype, loop in _SCATTER_LOOPS.items():
        yield from _scatter_type_layout_cases(dtype, loop)
    for spelling, function, _ in _SCATTERS:
        yield Case("scatter", f"{spelling} f64 v is a view of x", partial(_overlapping_values, ORDINARY_N), function,
                   None)
        yield Case("scatter", f"{spelling} i64 idx is a view of x", partial(_overlapping_index, ORDINARY_N), function,
                   None)
    yield Case("scatter", "x.put(idx, v, 0), the mode as a number",
               partial(_scatter_arguments, partial(values, "f64", ORDINARY_N), partial(_repeats_index, ORDINARY_N),
                       _scatter_values("f64")), _put_mode_number, None)


def scatter_cases() -> Iterator[Case]:
    """Yield the cases of `x[idx] = v`, `np.put(x, idx, v)` and `x.put(idx, v)`."""
    yield from _scatter_sweep_cases()
    yield from _scatter_scalar_cases()
    yield from _scatter_layout_cases()


# The kernel that takes np.nonzero on a C-ordered boolean matrix.
NONZERO_2D = "nonzero_2d_bool"
# Shapes of the boolean matrices of the nonzero cases: no rows or no
# columns, one of either, either side of the 8 and 16 bytes the kernel reads
# at a time, the workload's matrices of 30 to 50 rows of 22 columns, and
# wide rows.
NONZERO_2D_SHAPES = ((0, 0), (0, 1), (1, 0), (0, 22), (40, 0), (1, 1), (1, 22), (22, 1), (2, 3), (3, 2),
                     (7, 8), (8, 7), (5, 15), (9, 17), (16, 16), (30, 22), (40, 22), (50, 22), (33, 64),
                     (12, 65), (64, 100), (20, 1000))
# Shape of the matrices of the layout cases: more than 64 elements, so that
# the kernel would take its fast paths, and not square, so that a transposed
# or Fortran-ordered copy is laid out differently from the plain one.
NONZERO_2D_LAYOUT_SHAPE = (40, 22)
# Shape of the three-dimensional mask, which NumPy keeps.
NONZERO_3D_SHAPE = (4, 10, 22)


def _nonzero_structure(result: tuple) -> tuple:
    """Describe how NumPy's nonzero result for a matrix is laid out in memory.

    For a matrix NumPy fills one (count, 2) int64 array of (row, column)
    pairs and returns two views of it with a stride of 16 bytes. A caller can
    observe that, and `describe` does not compare strides or bases, so a case
    returns this beside the result.

    Args:
        result: The tuple of index arrays.

    Returns:
        Each array's strides, whether it owns its data and whether it is
        aligned; whether they share one base, and that base's shape, strides
        and flags; and how far in bytes each array starts from the first.
    """
    first, *rest = result
    base = first.base
    starts = [array.__array_interface__["data"][0] for array in result]
    return (tuple((array.strides, array.flags.owndata, array.flags.aligned) for array in result),
            all(array.base is base for array in rest),
            None if base is None else (base.shape, base.strides, base.flags.owndata, base.flags.c_contiguous),
            tuple(start - starts[0] for start in starts))


def _with_structure(function: Callable[[np.ndarray], tuple], mask: np.ndarray) -> tuple:
    """Call a nonzero spelling and return its result beside its layout in memory.

    Args:
        function: Takes the mask and returns NumPy's tuple of index arrays.
        mask: The mask.

    Returns:
        (the result, `_nonzero_structure` of it).
    """
    result = function(mask)
    return result, _nonzero_structure(result)


def _with_strides(function: Callable[[np.ndarray], np.ndarray], mask: np.ndarray) -> tuple:
    """Call a spelling that returns np.argwhere's (count, 2) array, and return it with its strides.

    Args:
        function: Takes the mask and returns an array.
        mask: The mask.

    Returns:
        (the result, its strides, whether it owns its data).
    """
    result = function(mask)
    return result, result.strides, result.flags.owndata


def _matrix(shape: tuple[int, ...], cls: str, position: int = 0, dtype: str = "bool") -> np.ndarray:
    """Build a C-ordered array of several dimensions from a judge value class.

    Args:
        shape: The array's shape.
        cls: Value class name, such as "sparse".
        position: Index of the interesting element in C order, for positional classes.
        dtype: Element type as a spec name.

    Returns:
        A new C-contiguous array of that shape.
    """
    return values(dtype, math.prod(shape), cls, position, arg="mask").reshape(shape)


def _bad_matrix(shape: tuple[int, int], byte: int) -> np.ndarray:
    """Return a boolean matrix whose True elements are stored as `byte`, not 1.

    Args:
        shape: (rows, columns).
        byte: The byte that stands for True, other than 1.

    Returns:
        A new C-contiguous boolean array of that shape.
    """
    return _bad_mask(math.prod(shape), byte).reshape(shape)


# The ways of writing np.nonzero on a matrix, each returning what a caller can
# observe: (text, call). The first three reach the binding's nonzero; the
# last two reach it through np.nonzero in NumPy's Python code.
NONZERO_2D_SPELLINGS = (
    ("mask.nonzero()", partial(_with_structure, lambda m: m.nonzero())),
    ("np.nonzero(mask)", partial(_with_structure, np.nonzero)),
    ("np.where(mask)", partial(_with_structure, np.where)),
    ("np.argwhere(mask)", partial(_with_strides, np.argwhere)),
    ("np.transpose(np.nonzero(mask))", partial(_with_strides, lambda m: np.transpose(np.nonzero(m)))),
)


def _nonzero_2d_layouts() -> Iterator[tuple[str, Callable[[], object], str | None]]:
    """Yield the masks of two or more dimensions to try every spelling on.

    Yields:
        (name, function that builds the mask, the kernel expected to take
        it). A plain C-ordered boolean matrix goes to the kernel; any other
        layout, a subclass, another element type or another number of
        dimensions stays with NumPy.
    """
    shape = NONZERO_2D_LAYOUT_SHAPE
    plain = partial(_matrix, shape, judge_cases.RANDOM)
    yield "contiguous", plain, NONZERO_2D
    yield "readonly", lambda: _readonly(plain()), NONZERO_2D
    yield "fortran", lambda: np.asfortranarray(plain()), None
    yield "transposed", lambda: plain().T, None
    yield "every second column", lambda: _matrix((shape[0], 2 * shape[1]), judge_cases.RANDOM)[:, ::2], None
    yield "every second row", lambda: _matrix((2 * shape[0], shape[1]), judge_cases.RANDOM)[::2], None
    yield "subclass", lambda: plain().view(_Subclass), None
    yield "three dimensions", partial(_matrix, NONZERO_3D_SHAPE, judge_cases.RANDOM), None
    for dtype in ("u8", "i64", "f64"):
        yield dtype, partial(_matrix, shape, judge_cases.RANDOM, dtype=dtype), None


def nonzero_2d_cases() -> Iterator[Case]:
    """Yield the cases of `nonzero` on boolean arrays of two or more dimensions.

    Every spelling is compared on its result and on how the result sits in
    memory: for np.nonzero, two views of one array of pairs, as NumPy builds
    it.

    Yields:
        The cases.
    """
    plain, positional = judge_cases.classes("bool")
    for shape in NONZERO_2D_SHAPES:
        n = math.prod(shape)
        for text, call in NONZERO_2D_SPELLINGS:
            for cls in plain:
                yield Case("nonzero", f"{text} matrix {shape} mask={cls}",
                           partial(_made, partial(_matrix, shape, cls)), call, NONZERO_2D)
            if not n:
                continue
            for cls in positional:
                for position in sorted({0, n // 2, n - 1}):
                    yield Case("nonzero", f"{text} matrix {shape} mask={cls}@{position}",
                               partial(_made, partial(_matrix, shape, cls, position)), call, NONZERO_2D)
            for byte in BAD_MASK_BYTES:
                yield Case("nonzero", f"{text} matrix {shape} mask bytes are {byte}",
                           partial(_made, partial(_bad_matrix, shape, byte)), call, ANY)
    for name, build, expect in _nonzero_2d_layouts():
        for text, call in NONZERO_2D_SPELLINGS:
            yield Case("nonzero", f"{text} matrix layout={name}", partial(_made, build), call, expect)


def nonzero_cases() -> Iterator[Case]:
    """Yield the cases of `nonzero` on booleans, of one dimension and of two."""
    spellings = (
        Spelling("mask.nonzero()", lambda m: m.nonzero(), any_shape=False),
        Spelling("np.nonzero(mask)", np.nonzero, any_shape=False, normalises=True),
        # A function hook of its own takes a clean C-contiguous mask
        # (flatnonzero_cases); NumPy's ravel and nonzero may reach this kernel.
        Spelling("np.flatnonzero(mask)", np.flatnonzero, MAYBE),
        Spelling("np.argwhere(mask)", np.argwhere, MAYBE),
        Spelling("np.where(mask)", np.where, any_shape=False),
        Spelling("np.where(mask, 1.0, 0.0)", lambda m: np.where(m, 1.0, 0.0), NEVER),
        Spelling("np.where(mask, mask, mask)", lambda m: np.where(m, m, m), NEVER),
    )
    # The spellings that would take the kernel for a clean mask.
    taking = (spellings[0], spellings[1], spellings[4])
    # Labels of the cases in which one of them meets a C-ordered boolean
    # matrix, which goes to a kernel of its own.
    matrix_labels = {f"{spelling.text} bool n={n} layout=rows" for spelling in taking for n in LAYOUT_SIZES}
    # The kernel is not called for an empty mask's sake: it takes it and returns nothing.
    for case in unary_cases("nonzero", {"bool": NONZERO_1D}, ("u8", "f64", "i64"), spellings):
        yield replace(case, expect=NONZERO_2D) if case.label in matrix_labels else case
    for n in LAYOUT_SIZES:
        for byte in BAD_MASK_BYTES:
            for spelling in taking:
                yield Case("nonzero", f"{spelling.text} n={n} mask bytes are {byte}",
                           lambda n=n, byte=byte: (_bad_mask(n, byte),), spelling.call, ANY)
    yield from _nonzero_block_cases()
    yield from nonzero_2d_cases()


def _random_share_mask(n: int, share: float) -> np.ndarray:
    """Return a random mask of `n` elements of which about `share` are True.

    Args:
        n: Element count.
        share: Probability that an element is True.

    Returns:
        The boolean array, the same on every run for the same arguments.
    """
    rng = np.random.default_rng([SEED, n, int(share * NONZERO_SHARE_SCALE)])
    return rng.random(n) < share


def _nonzero_block_cases() -> Iterator[Case]:
    """Yield the cases of `np.nonzero(mask)` around the binding's pieces.

    The binding counts the mask and gives the kernel as many of its bytes at a
    time as the result has room for, straight into the result, and pieces of
    a block through a buffer on the stack once less room is left; on x86-64
    each piece's indices are then offset by its start (NONZERO_BLOCK in
    hook_method.c). The split masks put the True elements at one end, so that
    the first piece covers a short or a long part of the mask; the random ones
    make a run of pieces that shrink as the room does. Each element count is
    around a block's edge. A mask with one bad byte, first, last or in its
    middle, is NumPy's.

    Yields:
        The cases.
    """
    for n in SELECTION_BLOCK_SIZES:
        for share in SELECTION_SPLITS:
            for first in (False, True):
                yield Case("nonzero", f"np.nonzero(mask) n={n} first {share} of mask {first}",
                           partial(_made, partial(_split_mask, n, share, first)), np.nonzero, NONZERO_1D)
        for share in NONZERO_RANDOM_SHARES:
            yield Case("nonzero", f"np.nonzero(mask) n={n} random, {share} True",
                       partial(_made, partial(_random_share_mask, n, share)), np.nonzero, NONZERO_1D)
        for position in (0, n // 2, n - 1):
            yield Case("nonzero", f"np.nonzero(mask) n={n} mask byte {position} is {BAD_MASK_BYTES[0]}",
                       partial(_made, partial(_mask_with_bad_byte, n, position)), np.nonzero, ANY)


# ------------------------------------------------------------ cumsum, out=
#
# np.cumsum(x, out=o) and x.cumsum(out=o) are taken when `o` is a plain,
# writable, contiguous one-dimensional array of the result's element type and
# x's element count that shares no byte with x, or for int64 x itself
# (cumsum_output_fits in hook_method.c). The int64 kernels compute in place;
# the judge never gives them out = x, so the cases here run it at sizes that
# reach every path of both architectures' kernels.

# Sizes on either side of the paths of the int64 kernels: from 32,768
# elements the ARM64 kernel runs its second loop, and the x86-64 kernel runs
# its narrow version up to 131,071 elements and its wide one from 131,072.
CUMSUM_PATH_SIZES = (32767, 32768, 32769, 131071, 131072, 131073)
# Elements from which the x86-64 int64 kernel stores past the caches: 24 MB of
# output, and a few more so that its last steps run too.
CUMSUM_STREAM_N = 24 * 1024 * 1024 // 8 + 5
# Bytes of the boundary the x86-64 kernel aligns its output to, one element
# at a time, before such stores.
CUMSUM_STREAM_ALIGN = 32
# How far past that boundary an output starts, in elements: each makes the
# kernel store a different number of elements before the aligned ones.
CUMSUM_STREAM_OFFSETS = (0, 1, 2, 3)
# Where `out` starts relative to x when the two overlap in part, in elements:
# one behind, one ahead, and half of ORDINARY_N ahead.
CUMSUM_OVERLAP_SHIFTS = (1, -1, ORDINARY_N // 2)


def _cumsum_result_dtype(x) -> np.dtype:
    """Return the element type an `out` of cumsum of `x` is given in these cases.

    A boolean array gives np.intp, NumPy's result type for it and the type
    `out` must have for the binding to take the call. Any other array gets
    its own type, which NumPy accepts for every type the cases use.

    Args:
        x: An array, or anything np.asarray accepts.

    Returns:
        The element type.
    """
    dtype = np.asarray(x).dtype
    return np.dtype(np.intp) if dtype == np.bool_ else dtype


def _returned_out(result, out):
    """Return `result`, which a cumsum given `out` must return as `out` itself.

    Args:
        result: What the call returned.
        out: The array passed as `out`.

    Returns:
        `result`, when it is `out`.

    Raises:
        AssertionError: When it is another object. NumPy returns `out`, so a
            run with hotkernels that raises this disagrees with NumPy's.
    """
    if result is not out:
        raise AssertionError("cumsum returned an array other than out")
    return result


def _cumsum_into_fresh(x):
    """Call `np.cumsum(x, out=o)` into a new array of zeros of the result's type and x's size."""
    out = np.zeros(np.size(x), _cumsum_result_dtype(x))
    return _returned_out(np.cumsum(x, out=out), out)


def _cumsum_method_into_fresh(x):
    """Call `x.cumsum(out=o)` into a new array of zeros of the result's type and x's size."""
    out = np.zeros(np.size(x), _cumsum_result_dtype(x))
    return _returned_out(x.cumsum(out=out), out)


def _cumsum_positional_into_fresh(x):
    """Call `x.cumsum(None, None, o)`, `out` given by position, into a new array of zeros."""
    out = np.zeros(np.size(x), _cumsum_result_dtype(x))
    return _returned_out(x.cumsum(None, None, out), out)


def _cumsum_keywords_into_fresh(x):
    """Call `np.cumsum(x, axis=None, dtype=None, out=o)` into a new array of zeros."""
    out = np.zeros(np.size(x), _cumsum_result_dtype(x))
    return _returned_out(np.cumsum(x, axis=None, dtype=None, out=out), out)


def _cumsum_typed_into_fresh(x):
    """Call `x.cumsum(dtype=x.dtype, out=o)`: a `dtype` given, which the hook leaves to NumPy."""
    out = np.zeros(np.size(x), _cumsum_result_dtype(x))
    return _returned_out(x.cumsum(dtype=np.asarray(x).dtype, out=out), out)


def _cumsum_in_place(x):
    """Call `np.cumsum(x, out=x)`. `x` is compared afterwards as an argument."""
    return _returned_out(np.cumsum(x, out=x), x)


def _cumsum_method_in_place(x):
    """Call `x.cumsum(out=x)`. `x` is compared afterwards as an argument."""
    return _returned_out(x.cumsum(out=x), x)


def _cumsum_into(x, out):
    """Call `np.cumsum(x, out=out)`. Both are compared afterwards as arguments."""
    return _returned_out(np.cumsum(x, out=out), out)


def _cumsum_into_view(x):
    """Call `np.cumsum(x, out=x.view())`: another array object over x's memory."""
    out = x.view()
    return _returned_out(np.cumsum(x, out=out), out)


def _cumsum_into_flat(x):
    """Call `np.cumsum(x, out=x.reshape(-1))` on a matrix: its own memory, in the one dimension NumPy requires."""
    out = x.reshape(-1)
    return _returned_out(np.cumsum(x, out=out), out)


def _at_offset(a: np.ndarray, offset: int) -> np.ndarray:
    """Return a copy of `a` whose data starts `offset` elements past a CUMSUM_STREAM_ALIGN boundary.

    Args:
        a: A one-dimensional array.
        offset: Elements past the boundary, fewer than fit in it.

    Returns:
        A contiguous, writable copy at that position inside a larger buffer.
    """
    per_boundary = CUMSUM_STREAM_ALIGN // a.itemsize
    buffer = np.zeros(len(a) + 2 * per_boundary, a.dtype)
    first = (-buffer.ctypes.data % CUMSUM_STREAM_ALIGN) // a.itemsize
    placed = buffer[first + offset:first + offset + len(a)]
    placed[:] = a
    return placed


def _in_one_buffer(dtype: str, n: int, shift: int) -> tuple:
    """Build x and an `out` of its type and length inside one buffer, `shift` elements apart.

    Args:
        dtype: Element type as a spec name.
        n: Element count of each.
        shift: Where `out` starts relative to x, in elements. Less than n in
            size, the two overlap in part; n or -n puts them side by side.

    Returns:
        (x, out).
    """
    buffer = np.zeros(n + abs(shift), np_dtype(dtype))
    x_start, out_start = (0, shift) if shift >= 0 else (-shift, 0)
    x = buffer[x_start:x_start + n]
    x[:] = values(dtype, n)
    return x, buffer[out_start:out_start + n]


def _bool_inside_out(n: int) -> tuple:
    """Build a mask that is the first n bytes of its own np.intp `out`, which it overlaps in part.

    Args:
        n: Element count of both.

    Returns:
        (x, out).
    """
    out = np.zeros(n, np.intp)
    x = out.view(np.bool_)[:n]
    x[:] = values("bool", n)
    return x, out


def _with_out(make_x: Callable[[], object], make_out: Callable[[object], object]) -> tuple:
    """Build x, then an `out` from it, as the two arguments of a case.

    Args:
        make_x: Builds x.
        make_out: Builds `out` from x.

    Returns:
        (x, out).
    """
    x = make_x()
    return x, make_out(x)


# `out` arrays for an int64 x of ORDINARY_N elements, by label: each built
# from x, with whether the int64 kernel takes the call. NumPy raises for
# several of those it is left. An `out` without dimensions is not among them:
# NumPy 2.3 and 2.4 crash on it in their own cumsum (2.5 raises ValueError),
# and the hook leaves it to NumPy, as it does every `out` of another shape.
_CUMSUM_I64_OUTS: tuple[tuple[str, Callable[[np.ndarray], object], bool], ...] = (
    ("misaligned", lambda x: _misaligned(np.zeros(len(x), np.int64)), True),
    ("float64", lambda x: np.zeros(len(x), np.float64), False),
    ("int32", lambda x: np.zeros(len(x), np.int32), False),
    ("uint64", lambda x: np.zeros(len(x), np.uint64), False),
    ("one short", lambda x: np.zeros(len(x) - 1, np.int64), False),
    ("one long", lambda x: np.zeros(len(x) + 1, np.int64), False),
    ("column", lambda x: np.zeros((len(x), 1), np.int64), False),
    ("strided", lambda x: np.zeros(2 * len(x), np.int64)[::2], False),
    ("reversed", lambda x: np.zeros(len(x), np.int64)[::-1], False),
    ("readonly", lambda x: _readonly(np.zeros(len(x), np.int64)), False),
    ("byteswapped", lambda x: np.zeros(len(x), np.dtype(np.int64).newbyteorder()), False),
    ("subclass", lambda x: np.zeros(len(x), np.int64).view(_Subclass), False),
    ("memmap", lambda x: _memmap(np.zeros(len(x), np.int64)), False),
    ("list", lambda x: [0] * len(x), False),
)
# Element types of an `out` for a boolean x that the bool kernel leaves to
# NumPy, by label: NumPy casts to some and raises for others.
_CUMSUM_BOOL_OTHER_OUTS = (("int32", np.int32), ("bool", np.bool_), ("float64", np.float64))


def _cumsum_stream_in_place(offset: int) -> tuple:
    """Build the one argument of an in-place case at CUMSUM_STREAM_N elements, `offset` elements past a boundary."""
    return (_at_offset(values("i64", CUMSUM_STREAM_N), offset),)


def _cumsum_stream_into(offset: int) -> tuple:
    """Build x of CUMSUM_STREAM_N elements and an `out` of zeros `offset` elements past a boundary."""
    return values("i64", CUMSUM_STREAM_N), _at_offset(np.zeros(CUMSUM_STREAM_N, np.int64), offset)


def _cumsum_out_cases() -> Iterator[Case]:
    """Yield the exact cases of an `out` given to cumsum that the general sweep does not make.

    The sweep in `cumsum_cases` gives a fresh `out` to every value class and
    layout of x. These give int64 x itself as `out`, at every value class
    and at the sizes where the kernels change path; `out` sharing x's memory
    through another array, beside x in one buffer, or overlapping it in
    part; and `out` arrays of the wrong type, length, shape or layout.
    """
    kernel = "cumsum_i64"
    for _, _, label, maker in value_arrays("i64"):
        yield Case("cumsum", f"np.cumsum(x, out=x) i64 {label}", partial(_made, maker), _cumsum_in_place, kernel)
    for _, _, label, maker in value_arrays("i64", FEW_SIZES):
        yield Case("cumsum", f"x.cumsum(out=x) i64 {label}", partial(_made, maker), _cumsum_method_in_place, kernel)
    for n in CUMSUM_PATH_SIZES:
        maker = partial(values, "i64", n)
        yield Case("cumsum", f"np.cumsum(x, out=x) i64 n={n}", partial(_made, maker), _cumsum_in_place, kernel)
        yield Case("cumsum", f"np.cumsum(x, out=o) i64 n={n}", partial(_made, maker), _cumsum_into_fresh, kernel)
        yield Case("cumsum", f"np.cumsum(x, out=o) bool n={n}", partial(_made, partial(values, "bool", n)),
                   _cumsum_into_fresh, "cumsum_bool")
    # The stores past the caches on x86-64, from every position the kernel
    # aligns its output from. On ARM64 the same calls run its second loop.
    for offset in CUMSUM_STREAM_OFFSETS:
        yield Case("cumsum", f"np.cumsum(x, out=x) i64 n={CUMSUM_STREAM_N} x {offset} elements past 32 bytes",
                   partial(_cumsum_stream_in_place, offset), _cumsum_in_place, kernel)
        yield Case("cumsum", f"np.cumsum(x, out=o) i64 n={CUMSUM_STREAM_N} o {offset} elements past 32 bytes",
                   partial(_cumsum_stream_into, offset), _cumsum_into, kernel)
    n = ORDINARY_N
    x_maker = partial(values, "i64", n)
    yield Case("cumsum", "np.cumsum(x, out=x.view()) i64", partial(_made, x_maker), _cumsum_into_view, kernel)
    yield Case("cumsum", "np.cumsum(x, out=x.reshape(-1)) i64 layout=rows",
               partial(_made, lambda: _rows(x_maker())), _cumsum_into_flat, kernel)
    yield Case("cumsum", "x.cumsum(None, None, x) i64", partial(_made, x_maker),
               lambda x: _returned_out(x.cumsum(None, None, x), x), kernel)
    yield Case("cumsum", "np.cumsum(x, axis=None, dtype=None, out=x) i64", partial(_made, x_maker),
               lambda x: _returned_out(np.cumsum(x, axis=None, dtype=None, out=x), x), kernel)
    yield Case("cumsum", "np.cumsum(x, out=x) i64 layout=readonly", partial(_made, lambda: _readonly(x_maker())),
               _cumsum_in_place, None)
    yield Case("cumsum", "x.cumsum(0, out=x) i64", partial(_made, x_maker),
               lambda x: _returned_out(x.cumsum(0, out=x), x), None)
    for shift in (n, -n):
        yield Case("cumsum", f"np.cumsum(x, out=o) i64 o {shift:+d} elements from x in one buffer",
                   partial(_in_one_buffer, "i64", n, shift), _cumsum_into, kernel)
    for shift in CUMSUM_OVERLAP_SHIFTS:
        yield Case("cumsum", f"np.cumsum(x, out=o) i64 o {shift:+d} elements from x, overlapping",
                   partial(_in_one_buffer, "i64", n, shift), _cumsum_into, None)
    yield Case("cumsum", "np.cumsum(x, out=o) bool x the first bytes of o", partial(_bool_inside_out, n),
               _cumsum_into, None)
    for label, make_out, takes in _CUMSUM_I64_OUTS:
        yield Case("cumsum", f"np.cumsum(x, out=o) i64 o={label}", partial(_with_out, x_maker, make_out),
                   _cumsum_into, kernel if takes else None)
    for label, out_type in _CUMSUM_BOOL_OTHER_OUTS:
        yield Case("cumsum", f"np.cumsum(x, out=o) bool o={label}",
                   partial(_with_out, partial(values, "bool", n), partial(_zeros_like_size, dtype=out_type)),
                   _cumsum_into, None)
    for byte in BAD_MASK_BYTES:
        yield Case("cumsum", f"np.cumsum(x, out=o) bool n={n} mask bytes are {byte}",
                   partial(_made, partial(_bad_mask, n, byte)), _cumsum_into_fresh, "cumsum_bool")


def _zeros_like_size(x, dtype) -> np.ndarray:
    """Return zeros of element type `dtype`, as many as x has elements."""
    return np.zeros(np.size(x), dtype)


def _cumsum_inexact_out_cases() -> Iterator[Case]:
    """Yield the float cases of an `out` given to cumsum that the general sweep does not make.

    A fresh `out` is taken, and is in the sweep. x itself is NumPy's: a float
    kernel's output is dropped for NumPy's when it raises a floating-point
    exception, and in place it would have overwritten the input NumPy then
    starts from. These are compared bit for bit, since NumPy computes them.
    """
    for dtype in ("f32", "f64"):
        for n in FEW_SIZES:
            maker = partial(values, dtype, n)
            yield Case("cumsum", f"np.cumsum(x, out=x) {dtype} n={n}", partial(_made, maker), _cumsum_in_place, None)
            yield Case("cumsum", f"x.cumsum(out=x) {dtype} n={n}", partial(_made, maker), _cumsum_method_in_place,
                       None)
        for cls in sorted(MAY_RAISE):
            yield Case("cumsum", f"np.cumsum(x, out=x) {dtype} n={ORDINARY_N} x={cls}",
                       partial(_made, partial(values, dtype, ORDINARY_N, cls)), _cumsum_in_place, None)
        for shift in CUMSUM_OVERLAP_SHIFTS:
            yield Case("cumsum", f"np.cumsum(x, out=o) {dtype} o {shift:+d} elements from x, overlapping",
                       partial(_in_one_buffer, dtype, ORDINARY_N, shift), _cumsum_into, None)


def cumsum_cases(inexact: bool) -> Iterator[Case]:
    """Yield the cases of `cumsum`.

    Args:
        inexact: False for the int64 and bool kernels and the float kernels' absence;
            True for the float kernels, which are compared within their
            specs' tolerance and only exist under install(inexact=True).

    Yields:
        The cases.
    """
    spellings = (
        Spelling("x.cumsum()", lambda x: x.cumsum()),
        Spelling("np.cumsum(x)", np.cumsum, normalises=True),
        Spelling("x.cumsum(None)", lambda x: x.cumsum(None)),
        Spelling("x.cumsum(axis=None, dtype=None)", lambda x: x.cumsum(axis=None, dtype=None)),
        Spelling("np.cumsum(x, axis=0)", lambda x: np.cumsum(x, axis=0), NEVER),
        Spelling("x.cumsum(0)", lambda x: x.cumsum(0), NEVER),
        Spelling("x.cumsum(dtype=np.float64)", lambda x: x.cumsum(dtype=np.float64), NEVER),
        Spelling("np.add.accumulate(x)", np.add.accumulate, NEVER),
        Spelling("np.cumsum(x, out=o)", _cumsum_into_fresh, normalises=True),
        Spelling("x.cumsum(out=o)", _cumsum_method_into_fresh, sweep_values=False),
        Spelling("x.cumsum(None, None, o)", _cumsum_positional_into_fresh, sweep_values=False),
        Spelling("np.cumsum(x, axis=None, dtype=None, out=o)", _cumsum_keywords_into_fresh, normalises=True,
                 sweep_values=False),
        Spelling("x.cumsum(dtype=x.dtype, out=o)", _cumsum_typed_into_fresh, NEVER),
        # x itself is taken for int64 alone; `_cumsum_out_cases` says which.
        Spelling("np.cumsum(x, out=x)", _cumsum_in_place, MAYBE),
        Spelling("x.cumsum(out=x)", _cumsum_method_in_place, MAYBE),
    )
    if inexact:
        for case in unary_cases("cumsum", {"f32": "cumsum_f32", "f64": "cumsum_f64"}, (), spellings,
                                empty_takes=False, tolerance=True):
            yield _with_rows_expectation(case)
        yield from _cumsum_inexact_out_cases()
    else:
        for case in unary_cases("cumsum", {"i64": "cumsum_i64", "bool": "cumsum_bool"}, ("f32", "f64", "i32", "u8"),
                                spellings, empty_takes=False):
            yield _with_rows_expectation(case)
        # x.cumsum(axis=0) on a matrix: the row loop of np.add.
        yield from (case for case in rows_accumulate_cases() if case.operation == "cumsum")
        # A mask holding a byte other than 0 or 1 counts once per element in NumPy; the kernel handles it.
        for n, byte, spelling in itertools.product(LAYOUT_SIZES, BAD_MASK_BYTES, spellings[:2]):
            yield Case("cumsum", f"{spelling.text} bool n={n} mask bytes are {byte}",
                       partial(_made, partial(_bad_mask, n, byte)), spelling.call, "cumsum_bool")
        yield from _cumsum_out_cases()


# The spellings of a cast to float32. The method hook takes the type alone,
# by position, in the four spellings that name native float32.
_ASTYPE_F32_SPELLINGS = (
    Spelling("x.astype(np.float32)", lambda x: x.astype(np.float32)),
    Spelling("x.astype('float32')", lambda x: x.astype("float32")),
    Spelling("x.astype('f4')", lambda x: x.astype("f4")),
    Spelling("x.astype(np.dtype('float32'))", lambda x: x.astype(np.dtype("float32"))),
    Spelling("x.astype(dtype=np.float32)", lambda x: x.astype(dtype=np.float32), NEVER),
    Spelling("x.astype(np.float32, copy=False)", lambda x: x.astype(np.float32, copy=False), NEVER),
    Spelling("x.astype(np.float32, order='F')", lambda x: x.astype(np.float32, order="F"), NEVER),
    Spelling("x.astype(np.float64)", lambda x: x.astype(np.float64), NEVER),
    Spelling("x.astype('>f4')", lambda x: x.astype(">f4"), NEVER),
    Spelling("x.astype(float)", lambda x: x.astype(float), NEVER),
    Spelling("np.asarray(x, dtype=np.float32)", lambda x: np.asarray(x, dtype=np.float32), NEVER),
)
# The spellings of a cast to int64: the same four, naming native int64, of
# which `np.intp` is the type itself. Python's `int` is NumPy's int64 too, but
# not by the type object the hook compares, and `np.longlong` is a type of its
# own; both stay with NumPy.
_ASTYPE_I64_SPELLINGS = (
    Spelling("x.astype(np.int64)", lambda x: x.astype(np.int64)),
    Spelling("x.astype('int64')", lambda x: x.astype("int64")),
    Spelling("x.astype('i8')", lambda x: x.astype("i8")),
    Spelling("x.astype(np.dtype('int64'))", lambda x: x.astype(np.dtype("int64"))),
    Spelling("x.astype(np.intp)", lambda x: x.astype(np.intp)),
    Spelling("x.astype(dtype=np.int64)", lambda x: x.astype(dtype=np.int64), NEVER),
    Spelling("x.astype(np.int64, copy=False)", lambda x: x.astype(np.int64, copy=False), NEVER),
    Spelling("x.astype(np.int64, order='F')", lambda x: x.astype(np.int64, order="F"), NEVER),
    Spelling("x.astype(np.int32)", lambda x: x.astype(np.int32), NEVER),
    Spelling("x.astype('>i8')", lambda x: x.astype(">i8"), NEVER),
    Spelling("x.astype(int)", lambda x: x.astype(int), NEVER),
    Spelling("x.astype(np.longlong)", lambda x: x.astype(np.longlong), NEVER),
    Spelling("x.astype(np.float32)", lambda x: x.astype(np.float32), NEVER),
    Spelling("np.asarray(x, dtype=np.int64)", lambda x: np.asarray(x, dtype=np.int64), NEVER),
)
# The largest float32, and float32's smallest normal value, as float64.
_F32_MAX = float(np.finfo(np.float32).max)
_F32_TINY = float(np.finfo(np.float32).tiny)
# Element counts of the arrays of special values of the float64 cast: a few,
# and the loop's limit and one above it.
CAST_SPECIAL_SIZES = (1, 3, 16, 100, CAST_F64_F32_MAX_N, CAST_F64_F32_MAX_N + 1)


def _flagless(cast: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> bool:
    """Say whether NumPy makes a cast without raising a flag it reports.

    Args:
        cast: Makes the cast.
        x: The array.

    Returns:
        False when NumPy's cast overflows, underflows or meets a signalling
        NaN: the binding then leaves the call to NumPy, which warns.
    """
    try:
        with np.errstate(all="raise"):
            cast(x)
    except FloatingPointError:
        return False
    return True


def _f32_midpoints(n: int) -> np.ndarray:
    """Return `n` float64 values each exactly halfway between two neighbouring float32 values.

    A cast rounds each to the one of the two whose last bit is zero.
    """
    low = values("f32", n)
    high = np.nextafter(low, np.float32(np.inf))
    return (low.astype(np.float64) + high.astype(np.float64)) / 2


# Float64 values a cast to float32 treats apart, by kind, each array repeating
# its values to its length: zeros and infinities; float32's largest value and
# values that round to it; values that round beyond it, of both signs; values
# that are float32 subnormals exactly; values too small for float32, which
# round with the underflow flag; and float64's smallest subnormal.
CAST_SPECIAL_VALUES = {
    "zeros and infinities": (0.0, -0.0, np.inf, -np.inf, 1.0),
    "largest float32": (_F32_MAX, -_F32_MAX, float(np.nextafter(_F32_MAX, np.inf)), 3.4028235e38),
    "overflows": (1.0, 3.4028236e38),
    "overflows negative": (-1e39, 2.0),
    "subnormal float32": (_F32_TINY / 2, -_F32_TINY / 4, float(np.float32(1e-45)), 0.5),
    "underflows": (_F32_TINY / 3, 1.0),
    "float64 subnormal": (5e-324, 0.25),
}
# Float64 NaNs, by kind, as bit patterns: quiet NaNs of both signs whose
# payloads have bits float32 keeps (the upper 22 of the 51) and bits it drops,
# and a signalling NaN, for which the cast raises the invalid flag.
CAST_SPECIAL_BITS = {
    "quiet NaNs with payloads": (0x7FF8000000000000, 0xFFF8000000000123, 0x7FFC0000F0000001,
                                 0xFFFFFFFFFFFFFFFF, 0x7FF8000020000000),
    "signalling NaN": (0x7FF8000000000000, 0x7FF4000000000001),
}
# The kind of float64 values that lie halfway between two float32 values
# (_f32_midpoints).
CAST_MIDPOINTS = "midpoints"


def _cast_specials(kind: str, n: int) -> np.ndarray:
    """Return `n` float64 values of one kind of interest to a cast to float32.

    Args:
        kind: A key of CAST_SPECIAL_VALUES or CAST_SPECIAL_BITS, or CAST_MIDPOINTS.
        n: Element count.

    Returns:
        A contiguous float64 array.
    """
    if kind == CAST_MIDPOINTS:
        return _f32_midpoints(n)
    if kind in CAST_SPECIAL_BITS:
        return np.resize(np.array(CAST_SPECIAL_BITS[kind], np.uint64), n).view(np.float64)
    return np.resize(np.array(CAST_SPECIAL_VALUES[kind], np.float64), n)


def _short_cast_cases(dtype: str, kernel: str, max_n: int, spellings: tuple[Spelling, ...],
                      neighbours: tuple[str, ...], cast: Callable[[np.ndarray], np.ndarray]) -> Iterator[Case]:
    """Yield the cases of a cast that a loop of the binding's own takes on short arrays.

    The method hook takes a contiguous array of `dtype` of at most `max_n`
    elements, empty included, whose cast raises no flag NumPy reports. A
    larger array, every other layout and element type, and every other
    spelling are NumPy's.

    Args:
        dtype: The element type the loop casts from, as a spec name.
        kernel: The loop's name.
        max_n: The loop's limit.
        spellings: The ways of writing the cast; the first, one the loop
            takes, is swept over every value class.
        neighbours: Element types the loop leaves to NumPy.
        cast: Makes the cast the loop takes, to state the expectation.
    """
    sizes = tuple(sorted({*VALUE_SIZES, max_n - 1, max_n, max_n + 1}))
    swept = spellings[0]
    for n, _, label, maker in value_arrays(dtype, sizes):
        expect = kernel if n <= max_n and _flagless(cast, maker()) else None
        yield Case("astype", f"{swept.text} {dtype} {label}", partial(_made, maker), swept.call, expect)
    layout_sizes = (0, *LAYOUT_SIZES, max_n, max_n + 1)
    for current in (dtype, *neighbours):
        own = kernel if current == dtype else None
        for n, spelling in itertools.product(layout_sizes, spellings):
            for variant in variants_for(current, n):
                expect = expectation(own, spelling, variant, n)
                # The two-dimensional layouts hold the whole rows of n elements.
                size = n // COLUMNS * COLUMNS if variant.dims == 2 else n
                if expect == own and own is not None and size > max_n:
                    expect = None
                yield Case("astype", f"{spelling.text} {current} n={n} layout={variant.name}",
                           partial(_built, current, n, variant), spelling.call, expect)


def astype_cases() -> Iterator[Case]:
    """Yield the cases of `astype`: uint8 to float32 by a kernel, and float64 to
    float32 and int16 to int64 by loops of the binding's own on short arrays."""
    yield from unary_cases("astype", {"u8": "cast_u8_f32"}, ("i8", "bool", "u16"), _ASTYPE_F32_SPELLINGS)
    to_f32 = _ASTYPE_F32_SPELLINGS[0].call
    yield from _short_cast_cases("f64", "cast_f64_f32", CAST_F64_F32_MAX_N, _ASTYPE_F32_SPELLINGS, ("f32",), to_f32)
    kinds = (*CAST_SPECIAL_VALUES, *CAST_SPECIAL_BITS, CAST_MIDPOINTS)
    for kind, n in itertools.product(kinds, CAST_SPECIAL_SIZES):
        maker = partial(_cast_specials, kind, n)
        expect = "cast_f64_f32" if n <= CAST_F64_F32_MAX_N and _flagless(to_f32, maker()) else None
        for spelling in _ASTYPE_F32_SPELLINGS[:2]:
            yield Case("astype", f"{spelling.text} f64 n={n} x={kind}", partial(_made, maker), spelling.call, expect)
    to_i64 = _ASTYPE_I64_SPELLINGS[0].call
    yield from _short_cast_cases("i16", "cast_i16_i64", CAST_I16_I64_MAX_N, _ASTYPE_I64_SPELLINGS,
                                 ("u16", "i8", "i32"), to_i64)


def _late_bad_mask(n: int, byte: int) -> np.ndarray:
    """Return a boolean array of zeros whose last element is stored as `byte`.

    The binding checks a mask block by block; this one is clean until its end.
    """
    raw = np.zeros(n, np.uint8)
    raw[-1] = byte
    return raw.view(np.bool_)


# The spellings of sum that no kernel takes, whatever the array: an axis given
# at all, even None or 0, and every other argument.
_SUM_LEFT_SPELLINGS = (
    Spelling("np.sum(x, axis=0)", lambda x: np.sum(x, axis=0), NEVER),
    Spelling("np.sum(x, axis=None)", lambda x: np.sum(x, axis=None), NEVER),
    Spelling("x.sum(dtype=np.uint8)", lambda x: x.sum(dtype=np.uint8), NEVER),
    Spelling("np.sum(x, initial=5)", lambda x: np.sum(x, initial=5), NEVER),
    Spelling("np.sum(x, keepdims=True)", lambda x: np.sum(x, keepdims=True), NEVER),
    Spelling("np.add.reduce(x)", np.add.reduce, NEVER),
    Spelling("np.sum(a=x)", lambda x: np.sum(a=x), NEVER),
    Spelling("x.sum(0)", lambda x: x.sum(0), NEVER),
    Spelling("np.sum(x, where=True)", lambda x: np.sum(x, where=True), NEVER),
)
# The float sum kernels, by element type.
SUM_FLOAT_KERNELS = {"f32": "sum_f32", "f64": "sum_f64"}
# Element counts at which NumPy's pairwise summation has a shape VALUE_SIZES
# do not give it: leaves of different lengths, a node of 33 or 65 to 67
# vectors (whose leaves lie at two depths), a tail of 1 to 7 elements on a
# tree of several levels, and long arrays that are not a power of two.
SUM_TREE_SIZES = (130, 136, 263, 264, 271, 520, 527, 528, 536, 544, 1032, 1039, 1088, 2056, 4104,
                  8200, 65544, 65551, 1048583)
# Element counts of the arrays of negative zeros, whose sum is +0.0.
SUM_NEGATIVE_ZERO_SIZES = (1, 7, 8, 9, 16, 129, 1024, 4096)
# Element count of a misaligned array that NumPy sums in more than two blocks
# of its buffer size (8,192 elements), each summed in NumPy's pairwise order
# and the blocks' sums added in turn.
SUM_BUFFERED_N = 20000
# Element count of the arrays whose sum overflows, and the share of the
# largest finite value each of their elements is.
SUM_OVERFLOW_N = 3
SUM_OVERFLOW_SHARE = 0.75


def _sum_expect(kernel: str, maker: Callable[[], np.ndarray]) -> str | None:
    """Say whether a float sum kernel takes an array: when its sum is finite.

    The binding passes a call on to NumPy when the kernel's sum is a NaN or an
    infinity, so that NumPy gives its own NaN and its own warning.

    Args:
        kernel: The kernel for the array's element type.
        maker: Builds the array.

    Returns:
        `kernel` when NumPy's sum of the array is finite, otherwise None.
    """
    with np.errstate(all="ignore"):
        finite = bool(np.isfinite(np.add.reduce(maker())))
    return kernel if finite else None


def _negative_zeros(dtype: str, n: int) -> np.ndarray:
    """Return `n` negative zeros of a float type."""
    return np.full(n, -0.0, np_dtype(dtype))


def _sum_overflowing(dtype: str) -> np.ndarray:
    """Return SUM_OVERFLOW_N finite values of a float type whose sum overflows."""
    return np.full(SUM_OVERFLOW_N, np.finfo(np_dtype(dtype)).max * SUM_OVERFLOW_SHARE, np_dtype(dtype))


def _sum_out(x: object) -> object:
    """Return `np.sum(x, out=o)` for a zero-dimensional `o` of the array's type."""
    return np.sum(x, out=np.empty((), np.asarray(x).dtype))


_FLOAT_SUM_AXIS_TAKING = (
    Spelling("np.sum(x, axis=0)", lambda x: np.sum(x, axis=0), any_shape=False, sweep_values=False),
    Spelling("np.sum(x, axis=None)", lambda x: np.sum(x, axis=None), sweep_values=False),
    Spelling("np.sum(x, keepdims=True)", lambda x: np.sum(x, keepdims=True), sweep_values=False),
    Spelling("np.sum(a=x)", lambda x: np.sum(a=x), sweep_values=False),
    Spelling("x.sum(0)", lambda x: x.sum(0), any_shape=False, sweep_values=False),
)
_FLOAT_SUM_AXIS_LEFT = (
    Spelling("x.sum(dtype=np.uint8)", lambda x: x.sum(dtype=np.uint8), NEVER),
    Spelling("np.sum(x, initial=5)", lambda x: np.sum(x, initial=5), NEVER),
    Spelling("np.add.reduce(x)", np.add.reduce, NEVER),
    Spelling("np.sum(x, where=True)", lambda x: np.sum(x, where=True), NEVER),
)


def _float_sum_cases() -> Iterator[Case]:
    """Yield the cases of `sum` on float32 and float64.

    Covers flat 1D `np.sum(x)`/`x.sum()` (sum_f32/sum_f64) and axis/keepdims
    spellings handled by reduce_axis.c (sum_rows_f32/sum_rows_f64 for array
    outputs, sum_f32/sum_f64 for scalar outputs).
    """
    spellings = (
        Spelling("np.sum(x)", np.sum, any_shape=False, sweep_values=False),
        Spelling("x.sum()", lambda x: x.sum(), any_shape=False, sweep_values=False),
        *_FLOAT_SUM_AXIS_TAKING,
        *_FLOAT_SUM_AXIS_LEFT,
        Spelling("np.sum(x, out=o)", _sum_out, NEVER),
    )
    neighbours = tuple(dtype for dtype in ("f32", "f64") if dtype not in SUM_FLOAT_KERNELS)
    for case in unary_cases("sum", SUM_FLOAT_KERNELS, neighbours, spellings):
        if f"layout={_MISALIGNED.name}" in case.label:
            case = replace(case, expect=None)
        elif " f32 " in case.label or " f64 " in case.label:
            dtype = "f32" if " f32 " in case.label else "f64"
            is_left = any(s in case.label for s in ("dtype=", "initial=", "np.add.reduce", "where=", " out="))
            if not is_left:
                if "keepdims=True" in case.label and "layout=zero_d" not in case.label and case.expect is not None:
                    case = replace(case, expect=SUM_ROWS_LOOPS[dtype])
                elif case.expect is None and ("layout=rows" in case.label or "layout=zero_d" in case.label):
                    if "layout=rows" in case.label and ("axis=0" in case.label or "x.sum(0)" in case.label):
                        case = replace(case, expect=SUM_ROWS_LOOPS[dtype])
                    elif "layout=zero_d" in case.label and any(
                        s in case.label for s in ("axis=None", "keepdims=True", "np.sum(a=x)")
                    ):
                        case = replace(case, expect=SUM_FLOAT_KERNELS[dtype])
                elif "layout=rows" in case.label and ("np.sum(x)" in case.label or "x.sum()" in case.label):
                    case = replace(case, expect=SUM_FLOAT_KERNELS[dtype])
                elif "layout=masked_array" in case.label and any(
                    s in case.label for s in ("axis=0", "axis=None", "keepdims=True", "np.sum(a=x)", "x.sum(0)")
                ):
                    case = replace(case, expect=ANY)
        elif "layout=masked_array" in case.label and any(
            s in case.label for s in ("axis=0", "axis=None", "keepdims=True", "np.sum(a=x)", "x.sum(0)")
        ):
            case = replace(case, expect=ANY)
        yield case
    for dtype, kernel in SUM_FLOAT_KERNELS.items():
        for spelling in spellings[:2]:
            # Every value class: those whose sum is not finite go to NumPy.
            for n, cls, label, maker in value_arrays(dtype):
                yield Case("sum", f"{spelling.text} {dtype} {label}", partial(_made, maker), spelling.call,
                           _sum_expect(kernel, maker))
            for n in SUM_TREE_SIZES:
                yield Case("sum", f"{spelling.text} {dtype} n={n} x=random",
                           partial(_made, partial(values, dtype, n)), spelling.call, kernel)
            for n in SUM_NEGATIVE_ZERO_SIZES:
                yield Case("sum", f"{spelling.text} {dtype} n={n} x=all negative zeros",
                           partial(_made, partial(_negative_zeros, dtype, n)), spelling.call, kernel)
            yield Case("sum", f"{spelling.text} {dtype} n={SUM_BUFFERED_N} layout=misaligned",
                       partial(_built, dtype, SUM_BUFFERED_N, _MISALIGNED), spelling.call, None)
            yield Case("sum", f"{spelling.text} {dtype} n={SUM_OVERFLOW_N} x=overflows",
                       partial(_made, partial(_sum_overflowing, dtype)), spelling.call, None)
            for n in FEW_SIZES:
                yield Case("sum", f"{spelling.text} {dtype} n={n} x=signalling and negative NaNs",
                           partial(_made, partial(unusual_nans, dtype, n)), spelling.call, None)
                # NumPy clears the four flags it reports and leaves the
                # inexact flag as its additions leave it: set for random
                # values, as it was before the call for equal ones.
                for cls in (judge_cases.RANDOM, "equal"):
                    yield Case("sum", f"{spelling.text} {dtype} n={n} x={cls} flags after",
                               partial(_made, partial(values, dtype, n, cls)),
                               partial(_float_flags_after, spelling.call), kernel)


# ------------------------------------------------------------ sum on int64

# Element types beside int64 that the int64 sum's loop leaves to NumPy.
SUM_I64_NEIGHBOURS = ("u64", "i32")
# Element counts of the int64 arrays whose sums wrap around: a few, and the
# loop's limit and one above it.
SUM_I64_WRAP_SIZES = (1, 2, 3, 16, 100, SUM_I64_MAX_N, SUM_I64_MAX_N + 1)
# The int64 values of the wrapping arrays, repeated to their length: the
# extremes of int64 and values near them, whose running sum passes an end of
# the range, in both directions.
SUM_I64_WRAP_PATTERNS = {
    "largest": (I64_MAX,),
    "smallest": (I64_MIN,),
    "extremes alternating": (I64_MAX, I64_MIN, I64_MAX, -1),
    "near the ends": (I64_MAX - 3, 7, I64_MIN + 2, -9, 2**62),
}


def _sum_i64_expect(n: int) -> str | None:
    """Return the loop a plain contiguous int64 sum of `n` elements should take."""
    return "sum_i64" if n <= SUM_I64_MAX_N else None


def _wrapping(pattern: tuple[int, ...], n: int) -> np.ndarray:
    """Return `n` int64 values repeating `pattern`."""
    return np.resize(np.array(pattern, np.int64), n)


def _int64_sum_cases() -> Iterator[Case]:
    """Yield the cases of `sum` on int64.

    The function and method hooks run the binding's own loop for
    `np.sum(x)` and `x.sum()` alone on a contiguous int64 array of any shape
    with at most SUM_I64_MAX_N elements, empty and misaligned included. The
    sum wraps around on overflow, silently, as NumPy's does. Every other
    spelling, layout and element type, and a larger array, are NumPy's.
    """
    spellings = (
        Spelling("np.sum(x)", np.sum),
        Spelling("x.sum()", lambda x: x.sum()),
        *_SUM_LEFT_SPELLINGS,
    )
    sizes = tuple(sorted({*VALUE_SIZES, SUM_I64_MAX_N - 1, SUM_I64_MAX_N, SUM_I64_MAX_N + 1}))
    for spelling in spellings[:2]:
        for n, _, label, maker in value_arrays("i64", sizes):
            yield Case("sum", f"{spelling.text} i64 {label}", partial(_made, maker), spelling.call, _sum_i64_expect(n))
        for (name, pattern), n in itertools.product(SUM_I64_WRAP_PATTERNS.items(), SUM_I64_WRAP_SIZES):
            yield Case("sum", f"{spelling.text} i64 n={n} x={name}", partial(_made, partial(_wrapping, pattern, n)),
                       spelling.call, _sum_i64_expect(n))
    layout_sizes = (0, *LAYOUT_SIZES, SUM_I64_MAX_N, SUM_I64_MAX_N + 1)
    for dtype in ("i64", *SUM_I64_NEIGHBOURS):
        kernel = "sum_i64" if dtype == "i64" else None
        for n, spelling in itertools.product(layout_sizes, spellings):
            for variant in variants_for(dtype, n):
                expect = expectation(kernel, spelling, variant, n)
                # The two-dimensional layouts hold the whole rows of n elements.
                size = n // COLUMNS * COLUMNS if variant.dims == 2 else n
                if expect == kernel and kernel is not None and size > SUM_I64_MAX_N:
                    expect = None
                yield Case("sum", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call, expect)
    for n in (1, 16, SUM_I64_MAX_N):
        yield Case("sum", f"np.sum(x) longlong n={n}", partial(_longlong, n), np.sum, None)


# ------------------------------------------------------ sum along short rows

# Widest last axis np.sum(x, axis=-1) is taken for: NumPy adds fewer than eight
# elements from left to right (SUM_ROWS_MAX_COLS in hook_function.c).
SUM_ROWS_MAX_COLS = 7
# The loops built into the binding for the sum along short rows, by element type.
SUM_ROWS_LOOPS = {"f64": "sum_rows_f64", "f32": "sum_rows_f32"}
# Row widths of the sweep: each width the loop takes, and the two above it,
# which NumPy adds in another order.
SUM_ROWS_COLS = tuple(range(1, SUM_ROWS_MAX_COLS + 3))
# Row counts of the sweep: either side of four float64 and eight float32
# vector lanes. A further count per width puts the matrix above the size from
# which the binding releases the interpreter lock (_any_large_rows).
SUM_ROWS_ROWS = (1, 3, 4, 5, 9)
# Shapes of the layouts and spellings sweep: rows of two, as in a noise
# generator's dot products, and of the widest width taken, and one above it.
SUM_ROWS_LAYOUT_SHAPES = ((100, 2), (9, 3), (100, SUM_ROWS_MAX_COLS), (100, SUM_ROWS_MAX_COLS + 1))
# Range of the powers of two the elements of the matrices of mixed magnitudes
# are scaled by: wide enough that an addition rounds in most rows, so that any
# other order of the additions gives other bits.
SUM_ROWS_MAGNITUDES = (-30, 30)


def _sum_rows_kernel(dtype: str, cols: int) -> str | None:
    """Return the loop that takes a sum along an axis for `dtype`, or None when NumPy must.

    Args:
        dtype: Element type as a spec name: "f64" and "f32" have a loop.
        cols: Elements per row along the reduced axis.

    Returns:
        The loop's name, or None.
    """
    return SUM_ROWS_LOOPS.get(dtype) if cols >= 1 else None


def _sum_rows_expect(dtype: str, cols: int, maker: Callable[[], np.ndarray]) -> str | None:
    """Say whether the binding's loop takes a sum along short rows: when no sum is NaN and NumPy's additions raise no flag it reports.

    An overflow, infinities of both signs and a signalling NaN raise a flag
    NumPy turns into a warning, and the binding passes such a call on so that
    the warning and the NaN are NumPy's. A call with any NaN sum is passed on
    too: which NaN an addition of two gives depends on the order of its
    operands, which the binding's C does not fix.

    Args:
        dtype: "f64" or "f32".
        cols: Elements per row.
        maker: Builds the array.

    Returns:
        The loop's name, or None.
    """
    kernel = _sum_rows_kernel(dtype, cols)
    if kernel is None:
        return None
    with np.errstate(all="raise"):
        try:
            sums = np.add.reduce(maker(), axis=-1)
        except FloatingPointError:
            return None
    return None if (~np.isfinite(sums)).any() else kernel


def _sum_rows_mixed(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return a C-ordered matrix of random elements of mixed magnitudes, whose row sums depend on the order.

    Args:
        dtype: "f64" or "f32".
        rows: Row count.
        cols: Elements per row.

    Returns:
        Normal values each scaled by a power of two from SUM_ROWS_MAGNITUDES.
    """
    rng = np.random.default_rng(SEED)
    scale = np.exp2(rng.integers(*SUM_ROWS_MAGNITUDES, size=(rows, cols)))
    return (rng.standard_normal((rows, cols)) * scale).astype(np_dtype(dtype))


def _sum_rows_cancelling(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return a matrix whose rows start with a large element and end with its negation, with ones between.

    From the left the ones are lost against the large element, which then
    cancels; summed in another order some of them survive.

    Args:
        dtype: "f64" or "f32".
        rows: Row count.
        cols: Elements per row, at least 2.

    Returns:
        The matrix.
    """
    m = _sum_rows_mixed(dtype, rows, cols)
    m[:, 0] = np.finfo(np_dtype(dtype)).eps ** -1 * 4
    m[:, 1:-1] = 1.0
    m[:, -1] = -m[:, 0]
    return m


def _sum_rows_nans(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return random rows each holding a quiet NaN and a negative quiet NaN with a payload, in moving places.

    The sum of a row is the NaN its additions meet first, so a loop that added
    in another order, or swapped an addition's operands, gives other bits.

    Args:
        dtype: "f64" or "f32".
        rows: Row count.
        cols: Elements per row; with one, the negative NaN replaces the other.

    Returns:
        The matrix.
    """
    m = values(dtype, rows * cols, arg="m").reshape(rows, cols).copy()
    unsigned, _, negative = _UNUSUAL_NANS[m.dtype.itemsize]
    bits = m.view(unsigned)
    r = np.arange(rows)
    bits[r, r % cols] = np.array(np.nan, m.dtype).view(unsigned)
    bits[r, (r + 1 + r // cols) % cols] = negative
    return m


def _sum_rows_laid_out(build: Callable[[np.ndarray], object], dtype: str, rows: int, cols: int) -> object:
    """Return a random matrix of `rows` by `cols` as `build` lays it out.

    Args:
        build: Lays out or wraps a C-ordered matrix.
        dtype: Element type as a spec name.
        rows: Row count.
        cols: Elements per row.

    Returns:
        What `build` returns.
    """
    return build(_argext_matrix(dtype, rows, cols))


def _misaligned_matrix(m: np.ndarray) -> np.ndarray:
    """Return a C-ordered copy of a matrix that starts one byte off any alignment.

    Args:
        m: A C-ordered matrix.

    Returns:
        A copy of `m` whose elements are not aligned to their size.
    """
    return _misaligned(m.ravel()).reshape(m.shape)


def _sum_rows_shaped(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return random elements as a C-ordered array of `shape`.

    Args:
        dtype: Element type as a spec name.
        shape: The array's shape, of any number of dimensions.

    Returns:
        The array, of its own memory.
    """
    return values(dtype, math.prod(shape), arg="m").reshape(shape).copy()


def _sum_rows_out(m: np.ndarray) -> np.ndarray:
    """Return `np.sum(m, axis=-1, out=o)` into a new array of the result's shape.

    Args:
        m: The array summed.

    Returns:
        `o`, as NumPy returns it.
    """
    return np.sum(m, axis=-1, out=np.empty(m.shape[:-1], m.dtype))


# The spellings of the sum along the last axis that the loop takes. The first
# two are the ones the sweep over every value runs.
_SUM_ROWS_TAKING: tuple[tuple[str, Callable], ...] = (
    ("np.sum(m, axis=-1)", lambda m: np.sum(m, axis=-1)),
    ("m.sum(axis=-1)", lambda m: m.sum(axis=-1)),
    ("np.sum(m, axis=1)", lambda m: np.sum(m, axis=1)),
    ("m.sum(axis=1)", lambda m: m.sum(axis=1)),
    ("np.sum(m, -1)", lambda m: np.sum(m, -1)),
    ("m.sum(-1)", lambda m: m.sum(-1)),
    ("np.sum(a=m, axis=-1)", lambda m: np.sum(a=m, axis=-1)),
    ("np.sum(m, -1, None, None)", lambda m: np.sum(m, -1, None, None)),
    ("np.sum(m, axis=-1, dtype=None, out=None)", lambda m: np.sum(m, axis=-1, dtype=None, out=None)),
    ("m.sum(-1, None, None)", lambda m: m.sum(-1, None, None)),
    ("m.sum(axis=1, dtype=None, out=None)", lambda m: m.sum(axis=1, dtype=None, out=None)),
)
# The spellings the loop must leave to NumPy, whatever the matrix: an argument
# the loop does not implement, even at its default, a non-Python-int axis, and
# np.add.reduce, which has no hook.
_SUM_ROWS_NEVER: tuple[tuple[str, Callable], ...] = (
    ("np.add.reduce(m, axis=-1)", lambda m: np.add.reduce(m, axis=-1)),
    ("np.add.reduce(m, -1)", lambda m: np.add.reduce(m, -1)),
    ("np.sum(m, axis=np.int64(-1))", lambda m: np.sum(m, axis=np.int64(-1))),
    ("m.sum(axis=True)", lambda m: m.sum(axis=True)),
    ("np.sum(m, axis=-1, dtype=m.dtype)", lambda m: np.sum(m, axis=-1, dtype=m.dtype)),
    ("m.sum(axis=-1, dtype=np.float64)", lambda m: m.sum(axis=-1, dtype=np.float64)),
    ("np.sum(m, axis=-1, out=o)", _sum_rows_out),
    ("np.sum(m, axis=-1, initial=0.0)", lambda m: np.sum(m, axis=-1, initial=0.0)),
    ("m.sum(axis=-1, initial=1.0)", lambda m: m.sum(axis=-1, initial=1.0)),
    ("np.sum(m, axis=-1, where=True)", lambda m: np.sum(m, axis=-1, where=True)),
    ("m.sum(axis=-1, bogus=1)", lambda m: m.sum(axis=-1, bogus=1)),
)
# Ways a matrix can be laid out or wrapped, built from a C-ordered one, and
# whether the loop takes it: True, False, or ANY for a wrapper whose own
# method decides.
_SUM_ROWS_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], object], bool | str], ...] = (
    ("contiguous", np.copy, True),
    ("readonly", _readonly, True),
    ("misaligned", _misaligned_matrix, False),
    ("fortran", np.asfortranarray, False),
    ("strided rows", lambda m: np.repeat(m, 2, axis=0)[::2], False),
    ("strided columns", lambda m: np.repeat(m, 2, axis=1)[:, ::2], False),
    ("reversed rows", lambda m: m[::-1].copy()[::-1], False),
    ("transposed", lambda m: np.ascontiguousarray(m.T).T, False),
    ("byteswapped", _byteswapped, False),
    ("subclass", lambda m: m.copy().view(_Subclass), False),
    ("memmap", _memmap, False),
    ("matrix", np.asmatrix, False),
    ("masked_array", lambda m: np.ma.array(m.copy()), ANY),
    # np.sum makes an array of a list and reduces it with np.add.reduce,
    # which has no hook; a list has no sum method and raises.
    ("list", lambda m: m.tolist(), ANY),
)
# Shapes of arrays of more than two dimensions, and the spellings of their last
# axis: the loop takes any C-ordered array along its last axis.
SUM_ROWS_CUBE_SHAPES = ((100, 1, 2), (4, 5, 3), (2, 3, 4, SUM_ROWS_MAX_COLS), (5, 4, SUM_ROWS_MAX_COLS + 1),
                        (0, 3, 2))


def _sum_rows_case(label: str, maker: Callable[[], object], call: Callable, expect: str | None) -> Case:
    """Return one case of the sum along rows, its one argument built by `maker`.

    Args:
        label: What the call is.
        maker: Builds the array.
        call: Makes the call on it.
        expect: The loop that must take the call, None, or ANY.

    Returns:
        The case.
    """
    return Case("sum", label, partial(_made, maker), call, expect)


def _sum_rows_value_cases() -> Iterator[Case]:
    """Yield every value class of both float types at every width and row count, for the two main spellings."""
    for dtype in SUM_ROWS_LOOPS:
        for cols in SUM_ROWS_COLS:
            for rows in (*SUM_ROWS_ROWS, _any_large_rows(cols)):
                makers = [(f"{label.split(' ', 1)[1]}", partial(_any_matrix, maker, cols))
                          for _, _, label, maker in value_arrays(dtype, (rows * cols,), arg="m")]
                makers += [
                    ("mixed magnitudes", partial(_sum_rows_mixed, dtype, rows, cols)),
                    ("all negative zeros", partial(np.full, (rows, cols), -0.0, np_dtype(dtype))),
                    ("two NaNs a row", partial(_sum_rows_nans, dtype, rows, cols)),
                    ("signalling and negative NaNs", partial(_any_matrix, partial(unusual_nans, dtype, rows * cols),
                                                             cols)),
                ]
                if cols >= 2:
                    makers.append(("cancelling", partial(_sum_rows_cancelling, dtype, rows, cols)))
                for label, maker in makers:
                    expect = _sum_rows_expect(dtype, cols, maker)
                    for text, call in _SUM_ROWS_TAKING[:2]:
                        yield _sum_rows_case(f"{text} {dtype} {rows}x{cols} {label}", maker, call, expect)
            for text, call in _SUM_ROWS_TAKING[:2]:
                yield _sum_rows_case(f"{text} {dtype} 0x{cols}", partial(_argext_matrix, dtype, 0, cols), call,
                                     _sum_rows_kernel(dtype, cols))
                # NumPy leaves the inexact flag as its additions leave it and
                # the four flags it reports clear.
                for cls in (judge_cases.RANDOM, "equal"):
                    maker = partial(_any_matrix, partial(values, dtype, 100 * cols, cls), cols)
                    yield _sum_rows_case(f"{text} {dtype} 100x{cols} x={cls} flags after", maker,
                                         partial(_float_flags_after, call), _sum_rows_kernel(dtype, cols))


def _sum_rows_layout_cases() -> Iterator[Case]:
    """Yield every spelling, every layout, arrays of more dimensions and other element types, at a few shapes."""
    for dtype in SUM_ROWS_LOOPS:
        for rows, cols in SUM_ROWS_LAYOUT_SHAPES:
            shape = f"{rows}x{cols}"
            expect = _sum_rows_kernel(dtype, cols)
            matrix = partial(_argext_matrix, dtype, rows, cols)
            for text, call in _SUM_ROWS_TAKING:
                yield _sum_rows_case(f"{text} {dtype} {shape}", matrix, call, expect)
            for text, call in _SUM_ROWS_NEVER:
                yield _sum_rows_case(f"{text} {dtype} {shape}", matrix, call, None)
            for layout, build, takes in _SUM_ROWS_LAYOUTS:
                laid_out = partial(_sum_rows_laid_out, build, dtype, rows, cols)
                layout_expect = expect if takes is True else (ANY if takes is ANY else None)
                for text, call in _SUM_ROWS_TAKING[:2]:
                    yield _sum_rows_case(f"{text} {dtype} {shape} layout={layout}", laid_out, call, layout_expect)
        for shape in SUM_ROWS_CUBE_SHAPES:
            cube = partial(_sum_rows_shaped, dtype, shape)
            label = "x".join(map(str, shape))
            last = len(shape) - 1
            taking = (
                *_SUM_ROWS_TAKING[:2],
                (f"np.sum(m, {last})", lambda m, axis=last: np.sum(m, axis)),
                (f"m.sum(axis={last})", lambda m, axis=last: m.sum(axis=axis)),
            )
            for text, call in taking:
                yield _sum_rows_case(f"{text} {dtype} {label}", cube, call, _sum_rows_kernel(dtype, shape[-1]))
            for text, call in (("np.sum(m, 1)", lambda m: np.sum(m, 1)), ("m.sum(axis=-2)", lambda m: m.sum(axis=-2))):
                yield _sum_rows_case(f"{text} {dtype} {label}", cube, call, SUM_ROWS_LOOPS.get(dtype))
        for text, call in _SUM_ROWS_TAKING[:2]:
            for rows, cols in ((3, 0), (0, 0)):
                yield _sum_rows_case(f"{text} {dtype} {rows}x{cols}", partial(_argext_matrix, dtype, rows, cols),
                                     call, SUM_ROWS_LOOPS.get(dtype))
    for other in ("i64", "i32", "u8", "bool"):
        for text, call in _SUM_ROWS_TAKING[:2]:
            yield _sum_rows_case(f"{text} {other} 9x3", partial(_argext_matrix, other, 9, 3), call, None)


def sum_rows_cases() -> Iterator[Case]:
    """Yield the cases of `sum` along the last axis of an array of rows of a few float elements.

    The function and method hooks take a plain, aligned, C-ordered float32 or
    float64 array of two or more dimensions whose last axis has 1 to
    SUM_ROWS_MAX_COLS elements, `axis` -1 or ndim - 1 as a Python int, and
    `dtype` and `out` absent or None; see the binding's hk_try_sum_rows. A
    call whose additions raise a flag NumPy reports is NumPy's.
    """
    yield from _sum_rows_value_cases()
    yield from _sum_rows_layout_cases()


def sum_cases() -> Iterator[Case]:
    """Yield the cases of `sum`: on uint8 and on booleans, which one kernel serves, on floats, and along short rows."""
    spellings = (
        Spelling("np.sum(x)", np.sum),
        Spelling("x.sum()", lambda x: x.sum()),
        *_SUM_LEFT_SPELLINGS,
    )
    yield from unary_cases("sum", {"u8": "sum_u8", "bool": "sum_u8"}, ("i8", "u16"), spellings)
    yield from _float_sum_cases()
    yield from _int64_sum_cases()
    yield from sum_rows_cases()
    yield from _axis_extra_cases("sum")
    # A mask holding a byte other than 0 or 1 counts once per element in NumPy; hk_mask_count_nonzero handles it.
    for n, byte, spelling in itertools.product(LAYOUT_SIZES, BAD_MASK_BYTES, spellings[:2]):
        yield Case("sum", f"{spelling.text} bool n={n} mask bytes are {byte}",
                   partial(_made, partial(_bad_mask, n, byte)), spelling.call, "sum_u8")
        yield Case("sum", f"{spelling.text} bool n={SUM_BOOL_LATE_N} last mask byte is {byte}",
                   partial(_made, partial(_late_bad_mask, SUM_BOOL_LATE_N, byte)), spelling.call, "sum_u8")


def count_nonzero_cases() -> Iterator[Case]:
    """Yield the cases of `count_nonzero`."""
    spellings = (
        Spelling("np.count_nonzero(x)", np.count_nonzero),
        Spelling("np.count_nonzero(x, axis=0)", lambda x: np.count_nonzero(x, axis=0), NEVER),
        Spelling("np.count_nonzero(x, axis=None)", lambda x: np.count_nonzero(x, axis=None), NEVER),
        Spelling("np.count_nonzero(x, keepdims=True)", lambda x: np.count_nonzero(x, keepdims=True), NEVER),
        Spelling("np.count_nonzero(a=x)", lambda x: np.count_nonzero(a=x), NEVER),
    )
    kernels = {"i64": "count_nonzero_i64", "f64": "count_nonzero_f64"}
    yield from unary_cases("count_nonzero", kernels, ("i32", "f32", "bool", "u8"), spellings)
    yield from unusual_nan_cases("count_nonzero", {"f64": "count_nonzero_f64"}, "np.count_nonzero(x)", np.count_nonzero)


def _histogram_sets() -> Iterator[tuple[str, int, float, float]]:
    """Yield every bin count and range the histogram kernel's spec lists."""
    k = spec("histogram_f64")
    for set_name in k.scalar_set_names:
        scalars = k.scalar_values(set_name)
        yield set_name, int(scalars["nbins"]), scalars["lo"], scalars["hi"]


def histogram_cases() -> Iterator[Case]:
    """Yield the cases of `histogram`.

    The kernel takes a contiguous float64 array, an integer bin count and a
    range of two plain numbers, or no range. NumPy raises for a range that is
    not finite or whose bin edges are not strictly increasing, and widens an
    empty one; all of those must be left to it.
    """
    kernel = "histogram_f64"
    for set_name, bins, lo, hi in _histogram_sets():
        sizes = VALUE_SIZES if set_name == DEFAULT_SCALARS else FEW_SIZES
        for _, _, label, maker in value_arrays("f64", sizes):
            yield Case("histogram", f"np.histogram(x, {bins}, ({lo!r}, {hi!r})) {label}", partial(_made, maker),
                       lambda x, bins=bins, lo=lo, hi=hi: np.histogram(x, bins, (lo, hi)), kernel)
    # The classes whose values are all finite: random, sorted, repeated or
    # tiny data, and whole numbers small enough that every sum is exact.
    finite = ("random", "equal", "asc", "desc", "ties", "zeros", "denormal", "exact_sum")
    for n in FEW_SIZES:
        for cls in judge_cases.classes("f64")[0]:
            # Without a range NumPy uses the data's minimum and maximum. It
            # raises if they are not finite and widens the range if they are
            # equal, so only data with two distinct finite extremes is taken.
            data = values("f64", n, cls)
            usable = cls in finite and n > 1 and np.isfinite(data).all() and data.min() < data.max()
            for text, call in (("np.histogram(x)", np.histogram), ("np.histogram(x, 7)", lambda x: np.histogram(x, 7))):
                yield Case("histogram", f"{text} n={n} x={cls}", partial(_made, partial(values, "f64", n, cls)),
                           call, kernel if usable else None)
    spellings = (
        Spelling("np.histogram(x, 50, (-3.0, 3.0))", lambda x: np.histogram(x, 50, (-3.0, 3.0))),
        Spelling("np.histogram(x, bins=50, range=(-3.0, 3.0))", lambda x: np.histogram(x, bins=50, range=(-3.0, 3.0))),
        Spelling("np.histogram(a=x, bins=5, range=(0, 1))", lambda x: np.histogram(a=x, bins=5, range=(0, 1))),
        Spelling("np.histogram(x, range=(-1, 1))", lambda x: np.histogram(x, range=(-1, 1))),
        Spelling("np.histogram(x, 50, (-3.0, 3.0), None, None)", lambda x: np.histogram(x, 50, (-3.0, 3.0), None, None)),
        Spelling("np.histogram(x, 50, [-3.0, 3.0])", lambda x: np.histogram(x, 50, [-3.0, 3.0]), NEVER),
        Spelling("np.histogram(x, 50, (np.float64(-3), 3.0))", lambda x: np.histogram(x, 50, (np.float64(-3), 3.0)), NEVER),
        Spelling("np.histogram(x, np.int64(50), (-3.0, 3.0))", lambda x: np.histogram(x, np.int64(50), (-3.0, 3.0)), NEVER),
        Spelling("np.histogram(x, 50, (-3.0, 3.0), density=True)", lambda x: np.histogram(x, 50, (-3.0, 3.0), density=True), NEVER),
        Spelling("np.histogram(x, 50, (-3.0, 3.0), density=False)", lambda x: np.histogram(x, 50, (-3.0, 3.0), density=False), NEVER),
        Spelling("np.histogram(x, 50, (-3.0, 3.0), weights=w)", lambda x: np.histogram(x, 50, (-3.0, 3.0), weights=np.ones(np.shape(x))), NEVER),
        Spelling("np.histogram(x, 'auto')", lambda x: np.histogram(x, "auto"), NEVER),
        Spelling("np.histogram(x, [-1.0, 0.0, 2.0])", lambda x: np.histogram(x, [-1.0, 0.0, 2.0]), NEVER),
        Spelling("np.histogram(x, 0, (-3.0, 3.0))", lambda x: np.histogram(x, 0, (-3.0, 3.0)), NEVER),
        Spelling("np.histogram(x, -4, (-3.0, 3.0))", lambda x: np.histogram(x, -4, (-3.0, 3.0)), NEVER),
        Spelling("np.histogram(x, True, (-3.0, 3.0))", lambda x: np.histogram(x, True, (-3.0, 3.0)), NEVER),
        Spelling("np.histogram(x, 5, (3.0, -3.0)) reversed", lambda x: np.histogram(x, 5, (3.0, -3.0)), NEVER),
        Spelling("np.histogram(x, 5, (1.0, 1.0)) empty", lambda x: np.histogram(x, 5, (1.0, 1.0)), NEVER),
        Spelling("np.histogram(x, 5, (nan, 1.0))", lambda x: np.histogram(x, 5, (float("nan"), 1.0)), NEVER),
        Spelling("np.histogram(x, 5, (0.0, inf))", lambda x: np.histogram(x, 5, (0.0, float("inf"))), NEVER),
        Spelling("np.histogram(x, 5, (0, 2**70))", lambda x: np.histogram(x, 5, (0, 2**70)), NEVER),
        Spelling("np.histogram(x, 1000, (1e16, 1e16 + 2)) too many bins", lambda x: np.histogram(x, 1000, (1e16, 1e16 + 2)), NEVER),
        Spelling("np.histogram(x, 5, (0.0, 1.0, 2.0))", lambda x: np.histogram(x, 5, (0.0, 1.0, 2.0)), NEVER),
        Spelling("np.histogram(x, bins=5, bogus=1)", lambda x: np.histogram(x, bins=5, bogus=1), NEVER),
    )
    for dtype in ("f64", "f32", "i64"):
        for n, spelling in itertools.product((0, *LAYOUT_SIZES), spellings):
            for variant in variants_for(dtype, n):
                yield Case("histogram", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call,
                           expectation(kernel if dtype == "f64" else None, spelling, variant, n))


def _bincount_spellings(sweep_extra: bool) -> tuple[Spelling, ...]:
    """Return the spellings of `np.bincount` that the uint8, int16 and int64 cases share.

    Args:
        sweep_extra: Whether the spellings with `minlength` that take a
            kernel are swept over every value class too. The uint8 cases do
            that; for int16 and int64 the sweep over code ranges has its own
            values of `minlength`.

    Returns:
        The spellings. The ones that take a kernel do so on a plain array
        whose elements are all in the range NumPy accepts.
    """
    return (
        Spelling("np.bincount(x)", np.bincount, any_shape=False),
        Spelling("np.bincount(x, minlength=0)", lambda x: np.bincount(x, minlength=0), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, minlength=10)", lambda x: np.bincount(x, minlength=10), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, minlength=256)", lambda x: np.bincount(x, minlength=256), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, minlength=300)", lambda x: np.bincount(x, minlength=300), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, None, 256)", lambda x: np.bincount(x, None, 256), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, weights=None)", lambda x: np.bincount(x, weights=None), any_shape=False,
                 sweep_values=sweep_extra),
        Spelling("np.bincount(x, weights=f32)", lambda x: np.bincount(x, weights=np.ones(np.shape(x), np.float32)),
                 NEVER),
        Spelling("np.bincount(x, minlength=-1)", lambda x: np.bincount(x, minlength=-1), NEVER),
        Spelling("np.bincount(x, minlength=None)", lambda x: np.bincount(x, minlength=None), NEVER),
        Spelling("np.bincount(x, minlength=5.0)", lambda x: np.bincount(x, minlength=5.0), NEVER),
        Spelling("np.bincount(x, minlength=True)", lambda x: np.bincount(x, minlength=True), NEVER),
        Spelling("np.bincount(x, minlength=np.int64(5))", lambda x: np.bincount(x, minlength=np.int64(5)), NEVER),
        Spelling("np.bincount(x=x)", lambda x: np.bincount(x=x), NEVER),
        Spelling("np.bincount(x, None, 0, 1)", lambda x: np.bincount(x, None, 0, 1), NEVER),
    )


# The int16 and int64 kernels of bincount, by element type.
_BINCOUNT_KERNELS = {"i16": "bincount_i16", "i64": "bincount_i64"}
# Element types np.bincount accepts or refuses that have no kernel: they stay
# with NumPy. "longlong" is a 64-bit integer type NumPy keeps apart from
# int64 on Linux, where int64 is C's long.
_BINCOUNT_NEIGHBOURS = ("i32", "u16", "u64", "i8", "bool")
# Counters the int16 and int64 kernels are always given; above it a call is
# taken only when it has no more counters than elements. The binding's
# BINCOUNT_FREE_BINS.
BINCOUNT_FREE_BINS = 65536
# Most counts a case lets NumPy's result hold: 32 MB of them.
BINCOUNT_CASE_LIMIT = 1 << 22
# A code that makes NumPy's result longer than BINCOUNT_FREE_BINS and longer
# than any array of the cases, but small enough to run.
BINCOUNT_FAR = 1_000_000
# The largest int64, for which NumPy's length overflows.
_INT64_MAX = np.iinfo(np.int64).max
# Element counts of the sweep over code ranges: the kernels change path at
# 8,192 elements, and from it the interpreter lock is released.
BINCOUNT_SIZES = (1, 2, 16, 100, 1000, 8191, 8192, 8193, 20000, 100003)
# A large code among small ones: inside the counters every call is given, and
# for int64 one past them.
BINCOUNT_LARGE = 30000
BINCOUNT_BEYOND = 70000
# The ranges of codes of the sweep: name -> the codes are drawn from
# [0, span). The kernels have a path for at most 64 counters, used from 8,192
# elements, and one for up to 1,024 where the data repeats, as "0..3" does
# with a `minlength` above 64.
_BINCOUNT_RANGES = {
    "zeros": 1,
    "0..3": 4,
    "0..63": 64,
    "0..64": 65,
    "0..999": 1000,
    "0..1023": 1024,
    "0..1024": 1025,
    "0..4999": 5000,
}


def _bincount_takes(x: np.ndarray, minlength: int = 0) -> bool:
    """Say whether the binding takes `np.bincount(x, minlength=...)` for a plain int16 or int64 x.

    It is the binding's rule written again in NumPy: at least one element,
    none negative, the largest not the largest int64, and no more counters
    than BINCOUNT_FREE_BINS or the element count, whichever is more.

    Args:
        x: The codes, contiguous and one-dimensional.
        minlength: The `minlength` given, 0 when none was.

    Returns:
        True when the kernel must take the call.
    """
    if len(x) == 0 or int(x.min()) < 0 or int(x.max()) == _INT64_MAX:
        return False
    bins = max(int(x.max()) + 1, minlength)
    return bins <= max(BINCOUNT_FREE_BINS, len(x))


def _bincount_expect(dtype: str, maker: Callable[[], np.ndarray], minlength: int = 0) -> str | None:
    """Return the kernel for a plain call on the array `maker` builds, or None when the call is NumPy's."""
    return _BINCOUNT_KERNELS[dtype] if _bincount_takes(maker(), minlength) else None


def _codes(dtype: str, n: int, span: int, large: int | None = None, last: bool = False) -> np.ndarray:
    """Build codes for np.bincount.

    Args:
        dtype: "i16" or "i64".
        n: Element count.
        span: The codes are drawn from [0, span).
        large: A code placed in the middle, or None.
        last: Whether the largest code, `span - 1`, is placed last as well,
            so that the element that sizes the result is the last read.

    Returns:
        A contiguous one-dimensional array.
    """
    x = np.random.default_rng([SEED, n, span]).integers(0, span, n).astype(np_dtype(dtype))
    if large is not None and n:
        x[n // 2] = large
    if last and n:
        x[-1] = span - 1
    return x


def _with_negative(dtype: str, n: int, position: int) -> np.ndarray:
    """Build codes in [0, 64) with -1 at `position`: NumPy raises ValueError."""
    x = _codes(dtype, n, 64)
    x[position] = -1
    return x


def _minlength_call(minlength: int | None) -> Callable[[np.ndarray], np.ndarray]:
    """Return a call of np.bincount with `minlength` given, or without it when None."""
    if minlength is None:
        return np.bincount
    return lambda x: np.bincount(x, minlength=minlength)


def _bincount_range_cases(dtype: str) -> Iterator[Case]:
    """Yield np.bincount on int16 or int64 codes in several ranges, with and without `minlength`.

    Each range is taken at every size in BINCOUNT_SIZES, plain and with
    BINCOUNT_LARGE in the middle or its largest code last, and with
    `minlength` absent, 0, below the largest code plus one and above it.

    Args:
        dtype: "i16" or "i64".

    Yields:
        The cases.
    """
    for (name, span), n in itertools.product(_BINCOUNT_RANGES.items(), BINCOUNT_SIZES):
        shapes = (("", None, False), (f" one {BINCOUNT_LARGE}", BINCOUNT_LARGE, False), (" largest last", None, True))
        for suffix, large, last in shapes:
            maker = partial(_codes, dtype, n, span, large, last)
            for minlength in (None, 0, span // 2, span + 100):
                text = "np.bincount(x)" if minlength is None else f"np.bincount(x, minlength={minlength})"
                yield Case("bincount", f"{text} {dtype} n={n} x={name}{suffix}", partial(_made, maker),
                           _minlength_call(minlength), _bincount_expect(dtype, maker, minlength or 0))


def _bincount_value_cases(dtype: str) -> Iterator[Case]:
    """Yield np.bincount on every value class of the judge, and of the kernel's spec, at every size.

    Most of the judge's integer classes hold negative values, for which NumPy
    raises; the binding must leave those calls to it, and the same error must
    come back.

    Args:
        dtype: "i16" or "i64".

    Yields:
        The cases.
    """
    for n, cls, label, maker in value_arrays(dtype):
        if _not_runnable(maker()):
            continue
        yield Case("bincount", f"np.bincount(x) {dtype} {label}", partial(_made, maker), np.bincount,
                   _bincount_expect(dtype, maker))
    own = spec(_BINCOUNT_KERNELS[dtype]).args[0].classes
    for (cls, build), n in itertools.product(own.items(), VALUE_SIZES):
        maker = partial(_spec_class, build, dtype, n)
        if _not_runnable(maker()):
            continue
        yield Case("bincount", f"np.bincount(x) {dtype} n={n} x={cls}", partial(_made, maker), np.bincount,
                   _bincount_expect(dtype, maker))


def _not_runnable(x: np.ndarray) -> bool:
    """Say whether plain NumPy's np.bincount on `x` cannot be run as a case.

    Two kinds. NumPy 2.5.5 sizes its result as the largest element plus one;
    for the largest int64, with no negative element, that overflows and NumPy
    writes outside the array it allocated, and the process aborts or crashes.
    And a result of more than BINCOUNT_CASE_LIMIT counts, which the value
    classes with large elements ask for (up to 2^62): NumPy takes it from
    memory the system zeroes only when touched, and the check, which hashes
    every byte of a result, would touch all of it. The binding leaves both to
    NumPy, unchanged; smaller results with far more counters than elements are
    among the guard cases.

    Args:
        x: The codes.

    Returns:
        True when the case must not be made.
    """
    if len(x) == 0 or int(x.min()) < 0:
        return False
    return int(x.max()) == _INT64_MAX or int(x.max()) >= BINCOUNT_CASE_LIMIT


def _spec_class(build: Callable[[np.ndarray], np.ndarray], dtype: str, n: int) -> np.ndarray:
    """Build an array from one of a spec's own value classes, which derive their values from the default array."""
    return build(_cached_base(dtype, n, "x").copy())


def _bincount_guard_cases(dtype: str) -> Iterator[Case]:
    """Yield the calls the int16 and int64 binding must leave to NumPy, and the edges of what it takes.

    A negative element first, in the middle and last; more counters than the
    binding gives (BINCOUNT_BEYOND, and a large `minlength`) with few
    elements, where NumPy's zeroed memory costs it nothing, and with more
    elements than counters, which is taken. For int64 the largest int64,
    which NumPy itself does not survive (_not_runnable), is not among them.

    Args:
        dtype: "i16" or "i64".

    Yields:
        The cases.
    """
    for n in (1, 16, 1000, 8193, 20000):
        for position in sorted({0, n // 2, n - 1}):
            maker = partial(_with_negative, dtype, n, position)
            yield Case("bincount", f"np.bincount(x) {dtype} n={n} x=-1@{position}", partial(_made, maker),
                       np.bincount, None)
    for n, minlength in ((16, BINCOUNT_FREE_BINS), (16, BINCOUNT_FREE_BINS + 1), (100003, 100003),
                         (100003, 100004)):
        maker = partial(_codes, dtype, n, 64)
        yield Case("bincount", f"np.bincount(x, minlength={minlength}) {dtype} n={n} x=0..63", partial(_made, maker),
                   _minlength_call(minlength), _bincount_expect(dtype, maker, minlength))
    if dtype != "i64":
        return
    for n, large in ((16, BINCOUNT_BEYOND), (100003, BINCOUNT_BEYOND), (16, BINCOUNT_FAR), (100003, BINCOUNT_FAR)):
        maker = partial(_codes, dtype, n, 64, large)
        yield Case("bincount", f"np.bincount(x) {dtype} n={n} x=0..63 one {large}", partial(_made, maker),
                   np.bincount, _bincount_expect(dtype, maker))


def _bincount_layout_cases() -> Iterator[Case]:
    """Yield every spelling of np.bincount in every layout, on codes in [0, 64).

    The int16 and int64 kernels and their neighbouring element types, at
    LAYOUT_SIZES and on an empty array, which is NumPy's.

    Yields:
        The cases.
    """
    spellings = _bincount_spellings(sweep_extra=False)
    for dtype in (*_BINCOUNT_KERNELS, *_BINCOUNT_NEIGHBOURS):
        kernel = _BINCOUNT_KERNELS.get(dtype)
        for n, spelling in itertools.product(LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                maker = partial(_codes, "bool" if dtype == "bool" else dtype, n, 2 if dtype == "bool" else 64)
                yield Case("bincount", f"{spelling.text} {dtype} n={n} x=0..63 layout={variant.name}",
                           partial(_variant_codes, maker, variant), spelling.call,
                           expectation(kernel, spelling, variant, n))
        for spelling in spellings:
            yield Case("bincount", f"{spelling.text} {dtype} n=0", partial(_built, dtype, 0, CONTIGUOUS),
                       spelling.call, None)
    for n in LAYOUT_SIZES:
        yield Case("bincount", f"np.bincount(x) longlong n={n} x=0..63",
                   lambda n=n: (_codes("i64", n, 64).astype(np.longlong),), np.bincount, None)


def _variant_codes(maker: Callable[[], np.ndarray], variant: Variant) -> tuple:
    """Build the one argument of a bincount layout case: codes from `maker` in a variant."""
    return (variant.build(maker()),)


def _bincount_weighted_expect(dtype: str, x: np.ndarray, w: np.ndarray, minlength: int = 0) -> str | None:
    """Return the weighted bincount loop expected for `x` and `w`, or None."""
    if x.ndim != 1 or w.ndim != 1 or x.size == 0 or w.size != x.size:
        return None
    if w.dtype != np.float64 or not w.dtype.isnative or not w.flags.c_contiguous:
        return None
    if dtype not in ("i64", "i32", "i16", "u8"):
        return None
    if dtype != "u8" and int(x.min()) < 0:
        return None
    if dtype == "i64" and int(x.max()) == _INT64_MAX:
        return None
    bins = max(int(x.max()) + 1, minlength)
    if bins > max(BINCOUNT_FREE_BINS, x.size):
        return None
    return f"bincount_weights_{dtype}"


def _bincount_weighted_cases() -> Iterator[Case]:
    """Yield weighted np.bincount cases for int64, int32, int16, and uint8 with float64 weights."""
    rng = np.random.default_rng(SEED)
    for dtype in ("i64", "i32", "i16", "u8"):
        for n in (1, 16, 1000, 8192, 20000):
            for span in (1, 10, 200):
                x = _codes(dtype, n, span)
                w = rng.standard_normal(n)
                for minlength in (0, span + 10):
                    def call_kw(arr, wt=w, ml=minlength):
                        """Call np.bincount with keyword weights and minlength."""
                        return np.bincount(arr, weights=wt, minlength=ml)
                    expect = _bincount_weighted_expect(dtype, x, w, minlength)
                    yield Case("bincount", f"np.bincount(x, weights=w, minlength={minlength}) {dtype} n={n} span={span}",
                               lambda x=x: (x.copy(),), call_kw, expect)
            # Positional weights argument.
            x = _codes(dtype, n, 16)
            w = rng.standard_normal(n)
            yield Case("bincount", f"np.bincount(x, w) {dtype} n={n} positional",
                       lambda x=x: (x.copy(),), lambda arr, wt=w: np.bincount(arr, wt),
                       _bincount_weighted_expect(dtype, x, w))
        # Exact left-to-right non-associative accumulation: 1e16 + 1.0 - 1e16 == 0.0.
        x_na = np.array([0, 0, 0, 1, 1, 1], np.dtype(np_dtype(dtype)))
        w_na = np.array([1e16, 1.0, -1e16, -0.0, 0.0, -0.0], np.float64)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} non-associative and signed zeros",
                   lambda x=x_na: (x.copy(),), lambda arr, wt=w_na: np.bincount(arr, weights=wt),
                   f"bincount_weights_{dtype}")
        # Single -0.0 weight and NaN/inf weights without raising warnings.
        x_sp = np.array([0, 1, 1, 2, 2, 3], np.dtype(np_dtype(dtype)))
        w_sp = np.array([-0.0, np.inf, -np.inf, np.nan, 1.0, np.inf], np.float64)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} nan and inf weights",
                   lambda x=x_sp: (x.copy(),), lambda arr, wt=w_sp: np.bincount(arr, weights=wt),
                   f"bincount_weights_{dtype}")
        # Odd-byte unaligned views of both x and weights.
        xb = np.empty(16 * np.dtype(np_dtype(dtype)).itemsize + 1, np.uint8)
        x_un = xb[1:].view(np_dtype(dtype))
        x_un[:] = _codes(dtype, 16, 8)
        wb = np.empty(16 * 8 + 1, np.uint8)
        w_un = wb[1:].view(np.float64)
        w_un[:] = rng.standard_normal(16)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} odd-byte unaligned",
                   lambda x=x_un: (x,), lambda arr, wt=w_un: np.bincount(arr, weights=wt),
                   f"bincount_weights_{dtype}")
        # Declined cases: empty x (returns int64 zeros in NumPy), length mismatch,
        # 2D weights, strided weights, int64 weights, subclass weights, bins too large.
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} n=0",
                   lambda d=dtype: (np.empty(0, np_dtype(d)),),
                   lambda arr: np.bincount(arr, weights=np.empty(0, np.float64)), None)
        if dtype != "u8":
            x_neg = _with_negative(dtype, 16, 8)
            yield Case("bincount", f"np.bincount(x, weights=w) {dtype} negative",
                       lambda x=x_neg: (x.copy(),),
                       lambda arr: np.bincount(arr, weights=np.ones(16, np.float64)), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} minlength > FREE_BINS",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones(16, np.float64), minlength=BINCOUNT_FREE_BINS + 1), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} weight len mismatch",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones(15, np.float64)), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} 2d weights",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones((4, 4), np.float64)), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} strided weights",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones(32, np.float64)[::2]), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} int64 weights",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones(16, np.int64)), None)
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} subclass weights",
                   lambda d=dtype: (_codes(d, 16, 4),),
                   lambda arr: np.bincount(arr, weights=np.ones(16, np.float64).view(_Subclass)), None)
    for dtype in ("u16", "i8", "bool"):
        yield Case("bincount", f"np.bincount(x, weights=w) {dtype} neighbour",
                   lambda d=dtype: (np.zeros(16, np_dtype(d)),),
                   lambda arr: np.bincount(arr, weights=np.ones(16, np.float64)), None)


def bincount_cases() -> Iterator[Case]:
    """Yield the cases of `bincount`: uint8, int16 and int64, weighted variants, and neighbouring element types.

    uint8 is taken whatever its values. int16 and int64 are taken when no
    element is negative and the result is not far longer than the array; see
    the binding's bincount_codes. Weighted np.bincount is taken for uint8,
    int16, int32 and int64 with float64 weights.
    """
    spellings = _bincount_spellings(sweep_extra=True)
    yield from unary_cases("bincount", {"u8": "bincount_u8"}, (), spellings)
    for value in (0, 1, 254, 255):
        yield Case("bincount", f"np.bincount(x) every byte is {value}", lambda value=value: (np.full(ORDINARY_N, value, np.uint8),),
                   np.bincount, "bincount_u8")
    for dtype in _BINCOUNT_KERNELS:
        yield from _bincount_value_cases(dtype)
        yield from _bincount_range_cases(dtype)
        yield from _bincount_guard_cases(dtype)
    yield from _bincount_layout_cases()
    yield from _bincount_weighted_cases()


def _isin_x(spread: str, n: int, dtype: type = np.int64) -> np.ndarray:
    """Build the array searched by an isin case.

    Args:
        spread: "narrow" for values from 0 to 1,000, where a small set of test
            values matches often; "wide" for the whole range of the type;
            "edges" for the values either side of the 16-bit range and of the
            windows `isin_i32` narrows to (_ISIN_I32_EDGES).
        n: Element count.
        dtype: Element type, np.int64 or np.int32.

    Returns:
        A contiguous array of `dtype`.
    """
    rng = np.random.default_rng([SEED, n])
    if spread == "narrow":
        return rng.integers(0, 1000, n).astype(dtype)
    if spread == "edges":
        return rng.choice(np.array(_ISIN_I32_EDGES, dtype), n)
    info = np.iinfo(dtype)
    x = rng.integers(info.min, info.max, n, endpoint=True, dtype=dtype)
    x[::3] = info.max
    x[1::7] = info.min
    return x


# Test values for isin, with whether the kernel takes them: one to eight
# int64 values, as an array or as a list or tuple of Python ints.
_INT64 = np.iinfo(np.int64)
_ISIN_TESTS: tuple[tuple[str, Callable[[], object], bool], ...] = (
    ("[5]", lambda: [5], True),
    ("[1, 2, 3]", lambda: [1, 2, 3], True),
    ("(1, 2, 3)", lambda: (1, 2, 3), True),
    ("[3, 3, 3]", lambda: [3, 3, 3], True),
    ("eight values", lambda: [1, 50, 999, 0, 7, 500, 501, 2], True),
    ("eight wide values", lambda: [_INT64.max, _INT64.min, 0, -1, 1, 2**40, -(2**40), 65535], True),
    ("[30000, 59990, 5, 100, 1000, 20000, 40000, -10]", lambda: [30000, 59990, 5, 100, 1000, 20000, 40000, -10], True),
    ("[-10, 59990, 5, 100, 1000, 20000, 40000, 30000]", lambda: [-10, 59990, 5, 100, 1000, 20000, 40000, 30000], True),
    ("array of 2", lambda: np.array([4, 999]), True),
    ("array of 8", lambda: np.arange(8) * 100, True),
    ("array of 9", lambda: np.arange(9) * 100, False),
    ("nine values", lambda: list(range(9)), False),
    ("[]", lambda: [], False),
    ("empty array", lambda: np.array([], np.int64), False),
    ("[1, 2.5]", lambda: [1, 2.5], False),
    ("[1, True]", lambda: [1, True], False),
    ("[2**63]", lambda: [2**63], False),
    ("[-2**63 - 1]", lambda: [-(2**63) - 1], False),
    ("int32 array", lambda: np.array([1, 2], np.int32), False),
    ("strided array", lambda: np.arange(16)[::4], False),
    ("two-dimensional array", lambda: np.array([[1, 2], [3, 4]]), False),
    ("scalar 5", lambda: 5, False),
    ("set", lambda: {1, 2}, False),
)


# Values of int32 elements and test values where `isin_i32` changes path:
# either side of -32,767 and 32,766, the test values that are their own 16-bit
# keys; of a window 65,533 wide, the widest it narrows; and of the ends of
# int32, where the subtraction that moves a window wraps.
_INT32 = np.iinfo(np.int32)
_ISIN_I32_EDGES = (-32769, -32768, -32767, -32766, 32765, 32766, 32767, 32768, 0, 1, -1,
                   100000, 165533, 165534, 99999, _INT32.min, _INT32.min + 1, _INT32.max - 1, _INT32.max,
                   _INT32.min + 65533, _INT32.max - 65533)

# Test values for isin on int32, with whether the kernel takes them: one to
# eight int32 values, as an int32 array or as a list or tuple of Python ints
# that fit int32. Test values of another type are left to NumPy.
_ISIN_I32_TESTS: tuple[tuple[str, Callable[[], object], bool], ...] = (
    ("[5]", lambda: [5], True),
    ("[1, 2, 3]", lambda: [1, 2, 3], True),
    ("(1, 2, 3)", lambda: (1, 2, 3), True),
    ("[3, 3, 3]", lambda: [3, 3, 3], True),
    ("eight values", lambda: [1, 50, 999, 0, 7, 500, 501, 2], True),
    ("eight wide values", lambda: [_INT32.max, _INT32.min, 0, -1, 1, 2**20, -(2**20), 65535], True),
    ("[-32767, 32766]", lambda: [-32767, 32766], True),
    ("[-32768, 32765]", lambda: [-32768, 32765], True),
    ("[-32768, 32766]", lambda: [-32768, 32766], True),
    ("[-32767, 32767]", lambda: [-32767, 32767], True),
    ("[100000, 165533, 99999]", lambda: [100000, 165533, 99999], True),
    ("[100000, 165534]", lambda: [100000, 165534], True),
    ("[int32 min, int32 min + 65533]", lambda: [_INT32.min, _INT32.min + 65533], True),
    ("[int32 max - 65533, int32 max]", lambda: [_INT32.max - 65533, _INT32.max], True),
    ("[30000, 59990, 5, 100, 1000, 20000, 40000, -10]", lambda: [30000, 59990, 5, 100, 1000, 20000, 40000, -10], True),
    ("int32 array of 2", lambda: np.array([4, 999], np.int32), True),
    ("int32 array of 8", lambda: np.arange(8, dtype=np.int32) * 100, True),
    ("int32 array of 9", lambda: np.arange(9, dtype=np.int32) * 100, False),
    ("nine values", lambda: list(range(9)), False),
    ("[]", lambda: [], False),
    ("empty int32 array", lambda: np.array([], np.int32), False),
    ("[1, 2.5]", lambda: [1, 2.5], False),
    ("[1, True]", lambda: [1, True], False),
    ("[2**31]", lambda: [2**31], False),
    ("[-2**31 - 1]", lambda: [-(2**31) - 1], False),
    ("[5, 2**40]", lambda: [5, 2**40], False),
    ("[2**63]", lambda: [2**63], False),
    ("int64 array", lambda: np.array([1, 2]), False),
    ("int16 array", lambda: np.array([1, 2], np.int16), False),
    ("uint32 array", lambda: np.array([1, 2], np.uint32), False),
    ("strided int32 array", lambda: np.arange(16, dtype=np.int32)[::4], False),
    ("two-dimensional int32 array", lambda: np.array([[1, 2], [3, 4]], np.int32), False),
    ("scalar 5", lambda: 5, False),
    ("set", lambda: {1, 2}, False),
)


def isin_cases() -> Iterator[Case]:
    """Yield the cases of `isin` on int64 and int32."""
    kernel = {"i64": "isin_i64", "i32": "isin_i32"}
    for n, spread in itertools.product(VALUE_SIZES, ("narrow", "wide")):
        for text, test, taken in _ISIN_TESTS:
            yield Case("isin", f"np.isin(x, {text}) n={n} x={spread}", lambda n=n, spread=spread, test=test: (_isin_x(spread, n), test()),
                       np.isin, kernel["i64"] if taken else None)
    for n, spread in itertools.product(VALUE_SIZES, ("narrow", "wide", "edges")):
        for text, test, taken in _ISIN_I32_TESTS:
            yield Case("isin", f"np.isin(x, {text}) int32 n={n} x={spread}",
                       lambda n=n, spread=spread, test=test: (_isin_x(spread, n, np.int32), test()),
                       np.isin, kernel["i32"] if taken else None)
    spellings = (
        Spelling("np.isin(x, [1, 2, 3])", lambda x: np.isin(x, [1, 2, 3])),
        Spelling("np.isin(x, [1, 2, 3], invert=True)", lambda x: np.isin(x, [1, 2, 3], invert=True), NEVER),
        Spelling("np.isin(x, [1, 2, 3], assume_unique=True)", lambda x: np.isin(x, [1, 2, 3], assume_unique=True), NEVER),
        Spelling("np.isin(x, [1, 2, 3], kind='sort')", lambda x: np.isin(x, [1, 2, 3], kind="sort"), NEVER),
        Spelling("np.isin(element=x, test_elements=[1, 2, 3])", lambda x: np.isin(element=x, test_elements=[1, 2, 3]), NEVER),
    )
    for dtype in ("i64", "i32", "u8", "f64"):
        for n, spelling in itertools.product((0, *LAYOUT_SIZES), spellings):
            for variant in variants_for(dtype, n):
                yield Case("isin", f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call,
                           expectation(kernel.get(dtype), spelling, variant, n))


# ---------------------------------------------------- searchsorted and interp

# Lengths of the sorted array, and numbers of needles, either side of every
# boundary at which the search kernels change path: 16, 64 and 128 needles at
# once, and one much longer array.
TABLE_SIZES = (0, 1, 2, 15, 16, 17, 63, 64, 65, 1000, 4097)
NEEDLE_COUNTS = (0, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 1000)
# Length from which `searchsorted_f64` takes its path for arrays beyond the
# cache, and a length above it.
LARGE_TABLE_N = 1_048_576
BEYOND_LARGE_TABLE_N = LARGE_TABLE_N + 3
# Numbers of needles tried against the two long arrays: one, and either side
# of the group of 128 that the path for long arrays works in.
LARGE_TABLE_NEEDLES = (1, 64, 127, 128, 129, 1000)
# (value class of the array, value class of the needles) tried against the
# two long arrays.
LARGE_TABLE_PAIRS = (("random", "nan_some"), ("random", "hits"), ("equal", "hits"))
# Number of needles in the cases that vary the spelling or the layout of a
# search: more than one group of 64, with a leftover.
SPELLING_NEEDLES = 100
# (sample points, queries) of the interp cases whose sample points hold a NaN.
NAN_POINT_SHAPES = ((1, SPELLING_NEEDLES), (2, SPELLING_NEEDLES), (ORDINARY_N, SPELLING_NEEDLES), (ORDINARY_N, ORDINARY_N))
# Value classes for the sorted array of a search: ordinary values, repeated
# values, infinities at both ends, and NaNs, which NumPy sorts last.
TABLE_CLASSES = ("random", "ties", "inf_mix", "nan_some")
# Value classes for the needles.
NEEDLE_CLASSES = ("random", "ties", "inf_mix", "nan_some", "nan_all", "extremes", "zeros")
# Value classes for the sample points of interp. A NaN is not among them:
# NumPy's answer then depends on which elements its search probes.
POINT_CLASSES = ("random", "ties", "inf_mix", "equal", "zeros")
# Value classes for the values at the sample points.
FP_CLASSES = ("random", "nan_some", "inf_mix", "extremes", "equal")
# Lengths of the sorted array for the int64 search kernels. Besides the
# float64 kernels' lengths, the ones around which their first pass changes:
# it takes one step for one element, two for a number of steps that is even
# and three for one that is odd, and the number of steps is the number of
# bits of the length.
INT_TABLE_SIZES = (*TABLE_SIZES, 3, 4, 7, 8)
# Numbers of needles for the int64 search kernels: either side of the four
# from which they search in vectors, a count that is not a multiple of four,
# and either side of the 256 they search in step.
INT_NEEDLE_COUNTS = (0, 1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 255, 256, 257, 260, 1000)
# Lengths from which the int64 search kernels change path: 262,144, where
# they take 512 needles in step, 524,288, where a pass takes one step, and a
# length well above both that is not a power of two.
INT_LARGE_TABLE_SIZES = (262_144, 524_288, BEYOND_LARGE_TABLE_N)
# Numbers of needles tried against those: one, and either side of 512.
INT_LARGE_TABLE_NEEDLES = (1, 64, 511, 512, 513, 1000)
# (value class of the array, value class of the needles) tried against them.
INT_LARGE_TABLE_PAIRS = (("random", "random"), ("random", "hits"), ("equal", "hits"), ("extremes", "hits"))
# Value classes for a sorted int64 array: ordinary values, a few values
# repeated, one value, and the type's minimum and maximum with zero between.
INT_TABLE_CLASSES = ("random", "small", "equal", "extremes")
# Value classes for int64 needles. Against an ordinary array `small` and
# `equal` are needles that fall between elements and `extremes` are needles
# below and above every element.
INT_NEEDLE_CLASSES = ("random", "small", "equal", "extremes")
# Mirrors INTERP_MAX_POINTS_PER_QUERY in the binding: with more sample points
# than this per query, np.interp is left to NumPy.
INTERP_MAX_POINTS_PER_QUERY = 64
# Mirrors SEARCH_EDGES_MAX_F64, _F32 and _I64 in the binding, which differ by
# architecture: float64, float32 and int64 up to 15, 10 and 12 elements on
# ARM64, and up to 20, 24 and 10 on x86-64.
SEARCH_EDGES_MAX = (15, 10, 12) if ON_ARM64 else (20, 24, 10)
# A search of a sorted array of at most the element type's limit is answered
# by the count over a short array named beside it, for either side, rather
# than by the kernel.
SEARCH_EDGES = {
    "searchsorted_f64": ("searchsorted_edges_f64", SEARCH_EDGES_MAX[0]),
    "searchsorted_right_f64": ("searchsorted_edges_f64", SEARCH_EDGES_MAX[0]),
    "searchsorted_f32": ("searchsorted_edges_f32", SEARCH_EDGES_MAX[1]),
    "searchsorted_right_f32": ("searchsorted_edges_f32", SEARCH_EDGES_MAX[1]),
    "searchsorted_i64": ("searchsorted_edges_i64", SEARCH_EDGES_MAX[2]),
    "searchsorted_right_i64": ("searchsorted_edges_i64", SEARCH_EDGES_MAX[2]),
}
# Lengths of the sorted array for the cases of the counts over a short array:
# every length up to 17, which passes each element type's limit on ARM64,
# either side of the x86-64 limits of 20 and 24, and longer ones up to 64,
# which the kernels take.
EDGE_TABLE_SIZES = (*range(18), 20, 21, 24, 25, 32, 48, 64)
# Numbers of needles for those cases: either side of the needles the counts
# take at once (8 for float64 and int64 and 16 for float32 on ARM64, 16 and
# 32 on x86-64), and many with some left over.
EDGE_NEEDLE_COUNTS = (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100)
# (value class of the sorted array, value class of the needles) for a float
# search over a short array. "nan_tail" is an array whose last third is NaN,
# as a sorted array with NaNs is; "hits" are needles drawn from the array, so
# ties with its elements, NaN included; "zeros" mixes -0.0 and +0.0, which
# NumPy holds equal.
EDGE_FLOAT_PAIRS = (
    ("random", "random"), ("random", "hits"), ("random", "nan_some"), ("random", "nan_all"),
    ("random", "inf_mix"), ("random", "zeros"), ("ties", "hits"), ("inf_mix", "hits"),
    ("nan_tail", "hits"), ("nan_tail", "nan_some"), ("nan_all", "random"), ("nan_all", "nan_some"),
    ("zeros", "zeros"), ("zeros", "hits"), ("equal", "hits"),
)
# The same for an int64 search: ordinary values, a few repeated values, one
# value, and the type's minimum and maximum with zero between.
EDGE_INT_PAIRS = (
    ("random", "random"), ("random", "hits"), ("small", "hits"), ("small", "small"),
    ("equal", "hits"), ("extremes", "hits"), ("extremes", "extremes"),
)
# Length of the sorted array in the cases of the counts that vary the
# spelling or the layout: short enough for every element type's count.
EDGE_SPELLING_N = 7


def _table(n: int, cls: str = judge_cases.RANDOM, dtype: str = "f64") -> np.ndarray:
    """Build a sorted array from a value class.

    Args:
        n: Element count.
        cls: Value class name.
        dtype: Element type as a spec name: "f64" or "i64".

    Returns:
        A sorted array of `n` elements; NaNs are last.
    """
    return _cached_sorted_values(dtype, n, cls, "a").copy()


def _hits(table: np.ndarray, count: int) -> np.ndarray:
    """Build `count` needles that are elements of `table`, so every search is an exact hit.

    Args:
        table: The array the needles are drawn from.
        count: Number of needles.

    Returns:
        An array of `count` elements of the table's type; zeros when the
        table is empty.
    """
    if len(table) == 0:
        return np.zeros(count, table.dtype)
    return table[_cached_hit_picks(len(table), count)]


def _search_arguments(n: int, table_class: str, count: int, needle_class: str, dtype: str = "f64") -> tuple:
    """Build the sorted array and the needles of a searchsorted case.

    Args:
        n: Length of the sorted array.
        table_class: Value class of the sorted array.
        count: Number of needles.
        needle_class: Value class of the needles, or "hits" for needles taken
            from the array itself.
        dtype: Element type of both, as a spec name: "f64" or "i64".

    Returns:
        (sorted array, needles).
    """
    table = _table(n, table_class, dtype)
    if needle_class == "hits":
        return table, _hits(table, count)
    return table, values(dtype, count, needle_class, arg="v")


def _search_layout_expectation(kernel: str, variant: Variant, n: int, any_shape: bool) -> str | None:
    """Say whether a search kernel takes a call in which one array is a variant.

    Args:
        kernel: The kernel the call would reach.
        variant: How the array in question is laid out.
        n: Its element count.
        any_shape: Whether the kernel accepts the array with two or more
            dimensions: true for needles and queries, false for the sorted
            array and the sample points.

    Returns:
        The kernel name, None, or ANY.
    """
    if not variant.predictable:
        return ANY
    if variant.plain and (variant.dims == 1 or (variant.dims > 1 and any_shape)):
        return kernel
    # NumPy flags every empty array as contiguous, whatever its strides say.
    return ANY if n == 0 else None


def _search_right(a, v):
    """Call `np.searchsorted(a, v, side='right')`.

    Args:
        a: The sorted array.
        v: The needles.

    Returns:
        What NumPy, or the kernel in its place, returns.
    """
    return np.searchsorted(a, v, side="right")


# The two sides of a search: (the call as a case names it, the call, the kernel
# that takes it). The sides differ only for a needle that equals an element
# and for a NaN needle, so the "hits" class is what tells them apart.
SEARCH_SIDES = (
    ("np.searchsorted(a, v)", np.searchsorted, "searchsorted_f64"),
    ("np.searchsorted(a, v, side='right')", _search_right, "searchsorted_right_f64"),
)


def _search_grid_cases(text: str, search: Callable, kernel: str) -> Iterator[Case]:
    """Yield the cases of one side of a search over sizes and value classes.

    Args:
        text: The call, as the cases name it.
        search: Makes the call from (sorted array, needles).
        kernel: The kernel expected to take every case.

    Returns:
        An iterator over the cases.
    """
    for n, count in itertools.product(TABLE_SIZES, NEEDLE_COUNTS):
        # Every class of needle on an ordinary array, then every class of array.
        pairs = [("random", needle_class) for needle_class in (*NEEDLE_CLASSES, "hits")]
        pairs += [(table_class, needle_class) for table_class in TABLE_CLASSES[1:] for needle_class in ("random", "hits")]
        for table_class, needle_class in pairs:
            yield Case("searchsorted", f"{text} a={table_class} n={n} v={needle_class} needles={count}",
                       partial(_search_arguments, n, table_class, count, needle_class), search,
                       _search_taker(kernel, n))
    # The long arrays get needles with NaNs among them, and needles that are
    # elements, so that the path for long arrays is seen to compare the right
    # way through the binding as well as in the judge, which draws needles
    # from the array at every size. An array of one repeated value is there for the
    # first step of the search, which only shows a wrong comparison when
    # elements equal to the needle lie on both sides of a[p - 1], p being the
    # largest power of two not above the length.
    for n in (LARGE_TABLE_N, BEYOND_LARGE_TABLE_N):
        for count, (table_class, needle_class) in itertools.product(LARGE_TABLE_NEEDLES, LARGE_TABLE_PAIRS):
            yield Case("searchsorted", f"{text} a={table_class} n={n} v={needle_class} needles={count}",
                       partial(_search_arguments, n, table_class, count, needle_class), search, kernel)


def _search_taker(kernel: str | None, n: int) -> str | None:
    """Name what takes a search that would reach `kernel`, given the length of the sorted array.

    Args:
        kernel: One of the six search kernels, another kernel, or None.
        n: Element count of the sorted array.

    Returns:
        The count over a short array (SEARCH_EDGES) when `kernel` is a
        search kernel and n is at most its limit; otherwise `kernel`.
    """
    if kernel in SEARCH_EDGES and n <= SEARCH_EDGES[kernel][1]:
        return SEARCH_EDGES[kernel][0]
    return kernel


def searchsorted_cases() -> Iterator[Case]:
    """Yield the cases of `searchsorted`: float64, float64 with float32 needles, float32 and int64, for both sides."""
    yield from searchsorted_float_cases()
    yield from searchsorted_f32_needle_cases()
    yield from searchsorted_float32_cases()
    yield from searchsorted_int_cases()
    yield from searchsorted_edge_cases()
    yield from searchsorted_index_cases()


# The module of the pandas cases, imported when a case is built rather than
# with this file, so that every other command keeps its start-up time.
PANDAS = "pandas"
# Length of the sorted array in the cases of a pandas Index as the needles
# that the search kernels take: longer than any count over a short array.
INDEX_TABLE_N = 1000
# Bins of the pd.cut cases and quantiles of the pd.qcut ones: the shapes of
# a histogram of six bins and of quartiles.
CUT_BINS = 6
QCUT_QUANTILES = 4


def _pandas():
    """Import pandas and return it; see PANDAS."""
    return importlib.import_module(PANDAS)


def _copying_array(values: np.ndarray):
    """Return an object whose `__array__` gives a fresh copy of `values` on every call.

    Args:
        values: The values it stands for.

    Returns:
        An instance of a class that is not pandas', which the binding must
        leave to NumPy whatever its `__array__` returns.
    """

    class CopyingArray:
        """Stands for an array and copies it on every conversion."""

        def __array__(self, dtype=None, copy=None):
            """Return a new copy of the values, of `dtype` if one is asked for.

            Args:
                dtype: The element type NumPy asks for, or None.
                copy: NumPy 2's request: ignored, a copy is always made.

            Returns:
                A new ndarray.
            """
            return np.array(values, dtype=dtype, copy=True)

        def __len__(self) -> int:
            """Return the number of values."""
            return len(values)

        def __repr__(self) -> str:
            """Return the values' own text: the check compares arguments by their repr, which must not hold an address."""
            return f"CopyingArray({values!r})"

    return CopyingArray()


def _index_subclass(values: np.ndarray, copying: bool):
    """Return a subclass of pandas' Index holding `values`.

    Args:
        values: Float64 values.
        copying: Whether the subclass's `__array__` returns a copy of its
            values rather than the ndarray it holds.

    Returns:
        An instance of a subclass of pandas.Index, which the binding must
        leave to NumPy: its `__array__` is not pandas' own. It is built with
        `_simple_new`, since `OwnIndex(values)` returns a plain pandas.Index.
    """
    pd = _pandas()

    class OwnIndex(pd.Index):
        """A subclass of pandas.Index, with pandas' `__array__` or one that copies."""

        def __array__(self, dtype=None, copy=None):
            """Return the values: a copy if the subclass copies, else as pandas returns them.

            Args:
                dtype: The element type NumPy asks for, or None.
                copy: NumPy 2's request, passed on to pandas.

            Returns:
                An ndarray of the values.
            """
            if copying:
                return np.array(self._data, dtype=dtype, copy=True)
            return super().__array__(dtype, copy)

    return OwnIndex._simple_new(values)


def _index_arguments(n: int, table_class: str, count: int, needle_class: str, wrap: Callable) -> tuple:
    """Build a sorted float64 array and needles wrapped as a pandas Index or another object.

    Args:
        n: Length of the sorted array.
        table_class: Value class of the sorted array.
        count: Number of needles.
        needle_class: Value class of the needles, or "hits".
        wrap: Makes the needles' object from a float64 ndarray of them.

    Returns:
        (sorted array, wrapped needles).
    """
    table, needles = _search_arguments(n, table_class, count, needle_class)
    return table, wrap(needles)


def _index_of(values: np.ndarray):
    """Return `pd.Index(values)`: a pandas Index holding a contiguous copy of the values."""
    return _pandas().Index(values)


def _index_view(values: np.ndarray):
    """Return `pd.Index(values[::2], copy=False)`: an Index over a strided view, as pd.cut makes of a strided array."""
    return _pandas().Index(values[::2], copy=False)


def _index_as(dtype: type) -> Callable:
    """Return a wrapper that makes a pandas Index of the needles converted to `dtype`."""
    return lambda values: _pandas().Index(values.astype(dtype))


def _series_of(values: np.ndarray):
    """Return `pd.Series(values)`, whose `__array__` the binding does not read."""
    return _pandas().Series(values)


def _cut(x: np.ndarray, **keywords) -> tuple:
    """Call `pd.cut(x, CUT_BINS, labels=False, retbins=True, ...)`, which searches the edges for an Index of x.

    Args:
        x: The data.
        **keywords: Further keywords of pd.cut, such as `right`.

    Returns:
        (bin numbers, edges), two ndarrays, which compare exactly.
    """
    return _pandas().cut(x, CUT_BINS, labels=False, retbins=True, **keywords)


def _qcut(x: np.ndarray) -> tuple:
    """Call `pd.qcut(x, QCUT_QUANTILES, labels=False, retbins=True)`.

    Args:
        x: The data.

    Returns:
        (quantile numbers, edges), two ndarrays, which compare exactly.
    """
    return _pandas().qcut(x, QCUT_QUANTILES, labels=False, retbins=True)


def _cut_data(count: int, cls: str, strided: bool = False) -> tuple:
    """Build the float64 data of a pd.cut or pd.qcut case.

    Args:
        count: Number of values.
        cls: Value class.
        strided: Whether to pass every other value of twice as many, a view
            pandas wraps in an Index without a copy.

    Returns:
        A one-element tuple of the data.
    """
    if strided:
        return (values("f64", 2 * count, cls, arg="x")[::2],)
    return (values("f64", count, cls, arg="x"),)


def searchsorted_index_cases() -> Iterator[Case]:
    """Yield the cases of a pandas Index as the needles of a float64 search, and of what must not be taken as one.

    A pandas Index of contiguous float64 is searched as the ndarray it
    holds, on either side and through pd.cut and pd.qcut, which pass one.
    Every other object goes to NumPy: an Index of another element type or
    over a strided view, a subclass of Index whether its `__array__` copies
    or not, an object of another library whose `__array__` copies, a
    Series, and an Index against a float32 or int64 sorted array.
    """
    sides = (
        ("a.searchsorted(pd.Index(v))", lambda a, v: a.searchsorted(v), "searchsorted_f64"),
        ("a.searchsorted(pd.Index(v), side='right')", lambda a, v: a.searchsorted(v, side="right"), "searchsorted_right_f64"),
        ("np.searchsorted(a, pd.Index(v))", np.searchsorted, "searchsorted_f64"),
    )
    pairs = (("random", "random"), ("random", "hits"), ("random", "nan_some"), ("nan_some", "hits"), ("zeros", "zeros"))
    for (text, call, kernel), n, count, (table_class, needle_class) in itertools.product(
            sides, (EDGE_SPELLING_N, INDEX_TABLE_N), (1, SPELLING_NEEDLES), pairs):
        yield Case("searchsorted", f"{text} a={table_class} n={n} v={needle_class} needles={count}",
                   partial(_index_arguments, n, table_class, count, needle_class, _index_of), call,
                   _search_taker(kernel, n))

    # What must go to NumPy, against both lengths of the sorted array.
    refused = (
        ("pd.Index(v.astype(np.float32))", _index_as(np.float32)),
        ("pd.Index(v.astype(np.int64))", _index_as(np.int64)),
        ("pd.Index(v.astype(object))", _index_as(object)),
        ("pd.Index(v[::2], copy=False)", _index_view),
        ("OwnIndex(v), a subclass", partial(_index_subclass, copying=False)),
        ("CopyingIndex(v), a subclass whose __array__ copies", partial(_index_subclass, copying=True)),
        ("CopyingArray(v), whose __array__ copies", _copying_array),
        ("pd.Series(v)", _series_of),
    )
    for (label, wrap), n in itertools.product(refused, (EDGE_SPELLING_N, INDEX_TABLE_N)):
        yield Case("searchsorted", f"a.searchsorted({label}, side='right') n={n} needles={SPELLING_NEEDLES}",
                   partial(_index_arguments, n, "random", SPELLING_NEEDLES, "random", wrap),
                   lambda a, v: a.searchsorted(v, side="right"), None)
    for name in ("f32", "i64"):
        yield Case("searchsorted", f"a.searchsorted(pd.Index(v)) a={name} n={INDEX_TABLE_N}",
                   lambda name=name: (_table(INDEX_TABLE_N, dtype=name), _index_of(values("f64", SPELLING_NEEDLES, arg="v"))),
                   lambda a, v: a.searchsorted(v), None)

    # pd.cut and pd.qcut, which search a few edges for an Index of the data.
    calls = (
        ("pd.cut(x, 6, labels=False, retbins=True)", _cut),
        ("pd.cut(x, 6, right=False, labels=False, retbins=True)", partial(_cut, right=False)),
        ("pd.qcut(x, 4, labels=False, retbins=True)", _qcut),
    )
    for (text, call), count, cls in itertools.product(calls, (1, ORDINARY_N), ("random", "nan_some", "ties")):
        # One value, or values with ties, can give pd.qcut repeated quantiles,
        # and it raises before it searches; both runs raise alike.
        raises = count == 1 or (call is _qcut and cls == "ties")
        yield Case("searchsorted", f"{text} x={cls} n={count}", partial(_cut_data, count, cls), call,
                   ANY if raises else "searchsorted_edges_f64")
    for text, call in calls:
        yield Case("searchsorted", f"{text} x=strided n={ORDINARY_N}", partial(_cut_data, ORDINARY_N, "random", True),
                   call, None)


# Element types of the searches over a short array: (name in the case
# labels, spec name of the sorted array, spec name of the needles, left
# kernel, right kernel). float64 is also searched with float32 needles, which
# the binding converts to float64.
EDGE_SEARCH_TYPES = (
    ("float64", "f64", "f64", "searchsorted_f64", "searchsorted_right_f64"),
    ("float64 v32", "f64", "f32", "searchsorted_f64", "searchsorted_right_f64"),
    ("float32", "f32", "f32", "searchsorted_f32", "searchsorted_right_f32"),
    ("int64", "i64", "i64", "searchsorted_i64", "searchsorted_right_i64"),
)


def _edge_arguments(n: int, table_class: str, count: int, needle_class: str, table_type: str,
                    needle_type: str) -> tuple:
    """Build a short sorted array and needles for a case of the counts over a short array.

    Args:
        n: Length of the sorted array.
        table_class: Value class of the sorted array, or "nan_tail" for
            random values with the last third NaN.
        count: Number of needles.
        needle_class: Value class of the needles, or "hits" for needles taken
            from the array itself.
        table_type: Spec name of the sorted array's element type.
        needle_type: Spec name of the needles' element type. float32 needles
            against a float64 array are searched in float64, so the array
            then holds float32 values, and needles taken from it equal its
            elements after NumPy converts them.

    Returns:
        (sorted array, needles).
    """
    table = _table(n, "random" if table_class == "nan_tail" else table_class, table_type)
    if table_class == "nan_tail":
        table[n - (n + 2) // 3:] = np.nan
    if needle_type != table_type:
        table = table.astype(np.float32).astype(np.float64)
    if needle_class == "hits":
        return table, _hits(table, count).astype(np_dtype(needle_type))
    return table, values(needle_type, count, needle_class, arg="v")


def _edge_spellings(table_type: str, needle_type: str, left: str | None, right: str | None) -> list[tuple]:
    """List the spellings that reach a search over a short array, with what takes each.

    Args:
        table_type: Spec name of the sorted array's element type.
        needle_type: Spec name of the needles' element type.
        left: What takes a left search of the array: a count, a kernel or None.
        right: What takes a right search of it.

    Returns:
        (the call as a case names it, the call on (sorted array, needles),
        what takes it) for each spelling.
    """
    # One number as the needle: a Python float for float64, which a float32
    # needle converts to exactly, and the array's own scalar for float32 and
    # int64.
    converted = needle_type != table_type
    one = float if table_type == "f64" else (lambda x: x)
    spellings = [
        ("a.searchsorted(v)", lambda a, v: a.searchsorted(v), left),
        ("a.searchsorted(v, 'right')", lambda a, v: a.searchsorted(v, "right"), right),
        ("np.searchsorted(a, v.reshape(4, -1), side='right')", lambda a, v: np.searchsorted(a, v.reshape(4, -1), side="right"), right),
        ("np.digitize(v, a)", lambda a, v: np.digitize(v, a), right),
        ("np.digitize(v, a, right=True)", lambda a, v: np.digitize(v, a, right=True), left),
        # Decreasing bins: digitize searches them reversed, which for bins
        # that are a reversed view is the contiguous array itself.
        ("np.digitize(v, a[::-1])", lambda a, v: np.digitize(v, a[::-1]), right),
        ("np.digitize(v, a[::-1], right=True)", lambda a, v: np.digitize(v, a[::-1], right=True), left),
        # The inner edges against one column of a C-ordered matrix, as
        # scikit-learn's KBinsDiscretizer searches: strided needles are NumPy's.
        ("np.searchsorted(a[1:-1], np.stack([v, v], axis=1)[:, 0], side='right')",
         lambda a, v: np.searchsorted(a[1:-1], np.stack([v, v], axis=1)[:, 0], side="right"), None),
        ("np.searchsorted(a, v, sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, one(v[0]))", lambda a, v: np.searchsorted(a, one(v[0])), left),
        ("np.searchsorted(a, one(v[0]), side='right')", lambda a, v: np.searchsorted(a, one(v[0]), side="right"), right),
    ]
    if not converted:
        spellings += [
            ("np.digitize(a, a)", lambda a, v: np.digitize(a, a), right),
            ("np.digitize(a, a, right=True)", lambda a, v: np.digitize(a, a, right=True), left),
        ]
    if table_type == "i64":
        spellings.append(("np.searchsorted(a, int(v[0]), side='right')", lambda a, v: np.searchsorted(a, int(v[0]), side="right"), right))
    return spellings


def _probe_digitize_accepts_nan_bins() -> bool:
    """Return whether `np.digitize` accepts a trailing NaN in `bins` (NumPy <= 2.5)."""
    try:
        np.digitize(np.array([0.0]), np.array([0.0, np.nan]))
    except ValueError:
        return False
    return True


_DIGITIZE_ACCEPTS_NAN_BINS = _probe_digitize_accepts_nan_bins()


def searchsorted_edge_cases() -> Iterator[Case]:
    """Yield the cases of the counts over a short sorted array, on every element type and both sides.

    Each length in EDGE_TABLE_SIZES, so the counts and the kernels either
    side of each limit are both seen against NumPy; then the spellings that
    reach the search, np.digitize among them, one number as the needle, and
    the layouts of a short array and of its needles.
    """
    for label, table_type, needle_type, left, right in EDGE_SEARCH_TYPES:
        pairs = EDGE_INT_PAIRS if table_type == "i64" else EDGE_FLOAT_PAIRS
        sides = (("np.searchsorted(a, v)", np.searchsorted, left), ("np.searchsorted(a, v, side='right')", _search_right, right))
        for (text, search, kernel), n, count, (table_class, needle_class) in itertools.product(
                sides, EDGE_TABLE_SIZES, EDGE_NEEDLE_COUNTS, pairs):
            yield Case("searchsorted", f"{text} {label} short a={table_class} n={n} v={needle_class} needles={count}",
                       partial(_edge_arguments, n, table_class, count, needle_class, table_type, needle_type),
                       search, _search_taker(kernel, n))

        n, count = EDGE_SPELLING_N, SPELLING_NEEDLES
        lefts, rights = _search_taker(left, n), _search_taker(right, n)
        classes = (("random", "random"), ("small", "hits") if table_type == "i64" else ("nan_tail", "nan_some"))
        for (table_class, needle_class), (text, call, expect) in itertools.product(
                classes, _edge_spellings(table_type, needle_type, lefts, rights)):
            if table_class == "nan_tail" and text.startswith("np.digitize(") and not _DIGITIZE_ACCEPTS_NAN_BINS:
                expect = None
            yield Case("searchsorted", f"{text} {label} short a={table_class} n={n} v={needle_class} needles={count}",
                       partial(_edge_arguments, n, table_class, count, needle_class, table_type, needle_type), call, expect)

        # The layouts of the short array, and of the needles against it.
        short_table = partial(_edge_arguments, n, "random", 0, "random", table_type, needle_type)
        for variant in variants_for(table_type, n):
            expect = ANY if variant.name == "list" else _search_layout_expectation(lefts, variant, n, any_shape=False)
            yield Case("searchsorted", f"np.searchsorted(a, v) {label} short n={n} needles={count} a layout={variant.name}",
                       lambda variant=variant, short_table=short_table, needle_type=needle_type: (
                           variant.build(short_table()[0]), values(needle_type, count, arg="v")),
                       np.searchsorted, expect)
        for variant in variants_for(needle_type, count):
            expect = None if variant.name == "list" else _search_layout_expectation(rights, variant, count, any_shape=True)
            yield Case("searchsorted", f"np.searchsorted(a, v, side='right') {label} short n={n} needles={count} v layout={variant.name}",
                       lambda variant=variant, short_table=short_table, needle_type=needle_type: (
                           short_table()[0], _build_values(variant, needle_type, count, arg="v")),
                       _search_right, expect)


def searchsorted_float_cases() -> Iterator[Case]:
    """Yield the cases of `searchsorted` on float64, for both sides."""
    kernel, right = "searchsorted_f64", "searchsorted_right_f64"
    for side in SEARCH_SIDES:
        yield from _search_grid_cases(*side)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    arguments = partial(_search_arguments, n, "random", count, "random")
    spellings = (
        ("a.searchsorted(v)", lambda a, v: a.searchsorted(v), kernel),
        ("np.searchsorted(a, v, 'left')", lambda a, v: np.searchsorted(a, v, "left"), kernel),
        ("np.searchsorted(a, v, side='left', sorter=None)", lambda a, v: np.searchsorted(a, v, side="left", sorter=None), kernel),
        ("a.searchsorted(v=v)", lambda a, v: a.searchsorted(v=v), kernel),
        ("np.searchsorted(a, v, side='right')", lambda a, v: np.searchsorted(a, v, side="right"), right),
        ("np.searchsorted(a, v, 'right')", lambda a, v: np.searchsorted(a, v, "right"), right),
        ("a.searchsorted(v, 'right')", lambda a, v: a.searchsorted(v, "right"), right),
        ("a.searchsorted(v=v, side='right')", lambda a, v: a.searchsorted(v=v, side="right"), right),
        ("np.searchsorted(a, v, side='right', sorter=None)", lambda a, v: np.searchsorted(a, v, side="right", sorter=None), right),
        ("np.searchsorted(a, v, sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, v, side='right', sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, side="right", sorter=np.arange(len(a))), None),
        ("np.digitize(v, a)", lambda a, v: np.digitize(v, a), right),
        ("np.digitize(v, a, right=True)", lambda a, v: np.digitize(v, a, right=True), kernel),
        # Needles that are bin edges: the two sides of digitize differ at every one.
        ("np.digitize(a, a)", lambda a, v: np.digitize(a, a), right),
        ("np.digitize(a, a, right=True)", lambda a, v: np.digitize(a, a, right=True), kernel),
        # Decreasing bins: digitize searches them reversed, which is a view
        # that is not contiguous...
        ("np.digitize(v, a[::-1].copy())", lambda a, v: np.digitize(v, a[::-1].copy()), None),
        ("np.digitize(v, a[::-1].copy(), right=True)", lambda a, v: np.digitize(v, a[::-1].copy(), right=True), None),
        # ...unless the bins were a reversed view to begin with: reversed
        # again they are the contiguous array.
        ("np.digitize(v, a[::-1])", lambda a, v: np.digitize(v, a[::-1]), right),
        ("np.digitize(v, a[::-1], right=True)", lambda a, v: np.digitize(v, a[::-1], right=True), kernel),
        ("np.searchsorted(a, 0.25, side='right')", lambda a, v: np.searchsorted(a, 0.25, side="right"), right),
        ("np.searchsorted(a, a[3], side='right')", lambda a, v: np.searchsorted(a, float(a[3]), side="right"), right),
        ("np.searchsorted(a, float('nan'), side='right')", lambda a, v: np.searchsorted(a, float("nan"), side="right"), right),
        ("np.searchsorted(a, a, side='right')", lambda a, v: np.searchsorted(a, a, side="right"), right),
        ("np.searchsorted(a, 0.25)", lambda a, v: np.searchsorted(a, 0.25), kernel),
        ("np.searchsorted(a, float('nan'))", lambda a, v: np.searchsorted(a, float("nan")), kernel),
        ("np.searchsorted(a, 1)", lambda a, v: np.searchsorted(a, 1), kernel),
        ("np.searchsorted(a, 2**60 + 1)", lambda a, v: np.searchsorted(a, 2**60 + 1), None),
        ("np.searchsorted(a, True)", lambda a, v: np.searchsorted(a, True), None),
        ("np.searchsorted(a, np.float64(0.25))", lambda a, v: np.searchsorted(a, np.float64(0.25)), None),
        ("np.searchsorted(a, np.array(0.25))", lambda a, v: np.searchsorted(a, np.array(0.25)), None),
        ("np.searchsorted(a, v.tolist())", lambda a, v: np.searchsorted(a, v.tolist()), None),
        ("np.searchsorted(a, v.astype(np.float32))", lambda a, v: np.searchsorted(a, v.astype(np.float32)), kernel),
        ("np.searchsorted(a, v.astype(np.int64))", lambda a, v: np.searchsorted(a, v.astype(np.int64)), None),
        ("np.searchsorted(a.astype(np.float32), v)", lambda a, v: np.searchsorted(a.astype(np.float32), v), None),
        ("np.searchsorted(a.astype(np.int64), v)", lambda a, v: np.searchsorted(a.astype(np.int64), v), None),
        ("np.searchsorted(a, a)", lambda a, v: np.searchsorted(a, a), kernel),
        ("np.searchsorted(a, v, side='up')", lambda a, v: np.searchsorted(a, v, side="up"), None),
        ("np.searchsorted(a, v, side=None)", lambda a, v: np.searchsorted(a, v, side=None), None),
    )
    for text, call, expect in spellings:
        yield Case("searchsorted", f"{text} n={n} needles={count}", arguments, call, expect)

    for (text, search, kernel), size in itertools.product(SEARCH_SIDES, (0, *LAYOUT_SIZES)):
        for variant in variants_for("f64", size):
            # A list has no method of its own: NumPy converts it and calls the
            # method of the array it made.
            expect = ANY if variant.name == "list" else _search_layout_expectation(_search_taker(kernel, size), variant, size, any_shape=False)
            yield Case("searchsorted", f"{text} n={size} needles={count} a layout={variant.name}",
                       lambda size=size, variant=variant: (_build_table(variant, size), values("f64", count, arg="v")),
                       search, expect)
            expect = None if variant.name == "list" else _search_layout_expectation(kernel, variant, size, any_shape=True)
            yield Case("searchsorted", f"{text} n={n} needles={size} v layout={variant.name}",
                       lambda size=size, variant=variant: (_table(n), _build_values(variant, "f64", size, arg="v")),
                       search, expect)


# Numbers of float32 needles: besides NEEDLE_COUNTS, either side of the 512
# that the binding converts to float64 at a time, and of twice that.
F32_NEEDLE_COUNTS = (*NEEDLE_COUNTS, 511, 512, 513, 1023, 1024, 1025)
# Bits of float32 signalling NaNs, positive and negative: the quiet bit clear
# and the lowest and the highest bit of the rest of the fraction set.
F32_SIGNALLING_NANS = (0x7F800001, 0x7FBFFFFF, 0xFF800001, 0xFFBFFFFF)
# Bits of float32 values next to the signalling NaNs that are not: the
# infinities, the largest finite values and the first quiet NaNs.
F32_NOT_SIGNALLING = (0x7F800000, 0x7F7FFFFF, 0x7FC00000, 0xFF800000, 0xFF7FFFFF, 0xFFC00000, 0x7FFFFFFF)
# Position of the signalling NaN among the needles in the cases that place one:
# in the first chunk the binding converts, and in a later one.
F32_SIGNALLING_POSITIONS = (0, SPELLING_NEEDLES - 1, 700)


def _f32_search_arguments(n: int, table_class: str, count: int, needle_class: str) -> tuple:
    """Build a sorted float64 array and float32 needles for a searchsorted case.

    The array's elements are float32 values held as float64, so that needles
    taken from it ("hits") equal elements after NumPy converts them.

    Args:
        n: Length of the sorted array.
        table_class: Value class of the sorted array.
        count: Number of needles.
        needle_class: Value class of the needles, or "hits" for needles taken
            from the array itself.

    Returns:
        (sorted float64 array, float32 needles).
    """
    table = _table(n, table_class).astype(np.float32).astype(np.float64)
    if needle_class == "hits":
        return table, _hits(table, count).astype(np.float32)
    return table, values("f32", count, needle_class, arg="v")


def _f32_bits_arguments(bits: tuple, position: int, count: int) -> tuple:
    """Build a sorted float64 array and float32 needles holding given bit patterns.

    Args:
        bits: Bit patterns of float32 values to place among random needles.
        position: Index of the first of them; the rest follow it.
        count: Number of needles.

    Returns:
        (sorted float64 array of ORDINARY_N elements, float32 needles).
    """
    needles = values("f32", count, arg="v")
    patterns = np.array(bits, dtype=np.uint32).view(np.float32)
    needles[position:position + len(patterns)] = patterns
    return _table(ORDINARY_N), needles


def searchsorted_f32_needle_cases() -> Iterator[Case]:
    """Yield the cases of `searchsorted` on float64 with float32 needles, for both sides."""
    for text, search, kernel in SEARCH_SIDES:
        text = text.replace("v)", "v32)")
        for n, count in itertools.product(TABLE_SIZES, F32_NEEDLE_COUNTS):
            for needle_class in (*NEEDLE_CLASSES, "hits"):
                yield Case("searchsorted", f"{text} a=random n={n} v32={needle_class} needles={count}",
                           partial(_f32_search_arguments, n, "random", count, needle_class), search,
                           _search_taker(kernel, n))
            for table_class in TABLE_CLASSES[1:]:
                yield Case("searchsorted", f"{text} a={table_class} n={n} v32=hits needles={count}",
                           partial(_f32_search_arguments, n, table_class, count, "hits"), search,
                           _search_taker(kernel, n))
        for n in (LARGE_TABLE_N, BEYOND_LARGE_TABLE_N):
            for count, (table_class, needle_class) in itertools.product(LARGE_TABLE_NEEDLES, LARGE_TABLE_PAIRS):
                yield Case("searchsorted", f"{text} a={table_class} n={n} v32={needle_class} needles={count}",
                           partial(_f32_search_arguments, n, table_class, count, needle_class), search, kernel)
        # Values next to a signalling NaN are searched; a signalling NaN
        # anywhere among the needles makes NumPy's cast warn, and is NumPy's.
        yield Case("searchsorted", f"{text} v32=infinities, largest and quiet NaNs needles={SPELLING_NEEDLES}",
                   partial(_f32_bits_arguments, F32_NOT_SIGNALLING, 1, SPELLING_NEEDLES), search, kernel)
        for bits, position in itertools.product(F32_SIGNALLING_NANS, F32_SIGNALLING_POSITIONS):
            count = max(SPELLING_NEEDLES, position + 1)
            yield Case("searchsorted", f"{text} v32=signalling NaN {bits:#x} at {position} needles={count}",
                       partial(_f32_bits_arguments, (bits,), position, count), search, None)
        for size in (0, *LAYOUT_SIZES):
            for variant in variants_for("f32", size):
                expect = None if variant.name == "list" else _search_layout_expectation(kernel, variant, size, any_shape=True)
                yield Case("searchsorted", f"{text} n={ORDINARY_N} needles={size} v32 layout={variant.name}",
                           lambda size=size, variant=variant: (_table(ORDINARY_N), _build_values(variant, "f32", size, arg="v")),
                           search, expect)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    arguments = partial(_f32_search_arguments, n, "random", count, "random")
    kernel, right = "searchsorted_f64", "searchsorted_right_f64"
    spellings = (
        ("a.searchsorted(v32)", lambda a, v: a.searchsorted(v), kernel),
        ("a.searchsorted(v32, 'right')", lambda a, v: a.searchsorted(v, "right"), right),
        ("np.digitize(v32, a)", lambda a, v: np.digitize(v, a), right),
        ("np.digitize(v32, a, right=True)", lambda a, v: np.digitize(v, a, right=True), kernel),
        ("np.searchsorted(a, v32.reshape(4, -1))", lambda a, v: np.searchsorted(a, v.reshape(4, -1)), kernel),
        ("np.searchsorted(a, v32, sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, v32[0])", lambda a, v: np.searchsorted(a, v[0]), None),
        ("np.searchsorted(a, np.array(v32[0]))", lambda a, v: np.searchsorted(a, np.array(v[0])), None),
        ("np.searchsorted(a, v32.astype(np.float16))", lambda a, v: np.searchsorted(a, v.astype(np.float16)), None),
        ("np.searchsorted(a, v32.astype('>f4'))", lambda a, v: np.searchsorted(a, v.astype(">f4")), None),
        # Both float32: the float32 kernel's, with nothing converted.
        ("np.searchsorted(a.astype(np.float32), v32)", lambda a, v: np.searchsorted(a.astype(np.float32), v), "searchsorted_f32"),
        ("np.searchsorted(a.astype(np.int64), v32)", lambda a, v: np.searchsorted(a.astype(np.int64), v), None),
    )
    for text, call, expect in spellings:
        yield Case("searchsorted", f"{text} n={n} needles={count}", arguments, call, expect)
    # A signalling NaN under np.errstate(invalid='raise'): NumPy raises.
    yield Case("searchsorted", f"np.searchsorted(a, v32) v32=signalling NaN under errstate(invalid='raise') needles={count}",
               partial(_f32_bits_arguments, F32_SIGNALLING_NANS[:1], 0, count), _search_raising_invalid, None)


def _search_raising_invalid(a, v):
    """Call `np.searchsorted(a, v)` under `np.errstate(invalid='raise')`.

    Args:
        a: The sorted array.
        v: The needles.

    Returns:
        What NumPy, or the kernel in its place, returns or raises.
    """
    with np.errstate(invalid="raise"):
        return np.searchsorted(a, v)


# The two sides of a search on float32, as SEARCH_SIDES.
F32_SEARCH_SIDES = (
    ("np.searchsorted(a, v)", np.searchsorted, "searchsorted_f32"),
    ("np.searchsorted(a, v, side='right')", _search_right, "searchsorted_right_f32"),
)
# Lengths of the sorted array for the float32 search kernels. Besides the
# float64 kernels' lengths, those either side of where their steps change:
# the first sweep takes one, two or three steps for q of 4 or less, 8, and 16
# or more (q being the largest power of two not above the length, or half
# of it for a power of two), the count at the end covers four elements below
# q = 32 and eight from it, and arrays of 2 to 4 elements take every step
# apart.
F32_TABLE_SIZES = (*TABLE_SIZES, 3, 4, 5, 7, 8, 9, 31, 32, 33, 128, 129)
# Numbers of needles for the float32 search kernels: either side of the four
# from which they search in vectors and of the blocks of 256 they sweep, and
# counts that leave one to three needles over.
F32_SEARCH_NEEDLE_COUNTS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 63, 65, 255, 256, 257, 1000)
# Lengths around 131,072, the longest array for which the float32 kernels
# take two steps in a sweep, and the long arrays of the float64 kernels.
F32_LARGE_TABLE_SIZES = (131_072, 131_073, LARGE_TABLE_N, BEYOND_LARGE_TABLE_N)
# Bits of float32 values a needle may hold that no value class makes: a
# signalling NaN, a negative quiet NaN, the smallest denormal and -0.0.
F32_ODD_NEEDLES = (0x7F800001, 0xFFC00000, 0x00000001, 0x80000000)


def _f32_table_arguments(n: int, table_class: str, count: int, needle_class: str) -> tuple:
    """Build a sorted float32 array and float32 needles for a searchsorted case.

    Args:
        n: Length of the sorted array.
        table_class: Value class of the sorted array.
        count: Number of needles.
        needle_class: Value class of the needles, or "hits" for needles taken
            from the array itself.

    Returns:
        (sorted float32 array, float32 needles).
    """
    return _search_arguments(n, table_class, count, needle_class, "f32")


def _f32_odd_needle_arguments(table_class: str) -> tuple:
    """Build a sorted float32 array and needles holding F32_ODD_NEEDLES among random ones.

    Args:
        table_class: Value class of the sorted array.

    Returns:
        (sorted float32 array of ORDINARY_N elements, SPELLING_NEEDLES float32 needles).
    """
    needles = values("f32", SPELLING_NEEDLES, arg="v")
    needles[1:1 + len(F32_ODD_NEEDLES)] = np.array(F32_ODD_NEEDLES, dtype=np.uint32).view(np.float32)
    return _table(ORDINARY_N, table_class, "f32"), needles


def searchsorted_float32_cases() -> Iterator[Case]:
    """Yield the cases of `searchsorted` on a float32 array with float32 needles, for both sides.

    The needles the kernels take are a float32 array of any shape and an
    `np.float32`. Every other kind is NumPy's: a Python float or int, or a
    float64 needle, makes NumPy convert the whole array to float64 and
    compare there, and each kind is here so that a change to what the
    binding takes shows.
    """
    kernel, right = "searchsorted_f32", "searchsorted_right_f32"
    # Every class of needle on an ordinary array, then every class of array,
    # then signed zeros against signed zeros and NaNs against NaNs.
    pairs = [("random", needle_class) for needle_class in (*NEEDLE_CLASSES, "hits")]
    pairs += [(table_class, needle_class) for table_class in (*TABLE_CLASSES[1:], "zeros", "equal")
              for needle_class in ("random", "hits")]
    pairs += [("zeros", "zeros"), ("nan_some", "nan_some"), ("nan_all", "random"), ("nan_all", "nan_some")]
    for text, search, expect in F32_SEARCH_SIDES:
        grid = itertools.product(F32_TABLE_SIZES, F32_SEARCH_NEEDLE_COUNTS, pairs)
        large = itertools.product(F32_LARGE_TABLE_SIZES, LARGE_TABLE_NEEDLES, LARGE_TABLE_PAIRS)
        for n, count, (table_class, needle_class) in itertools.chain(grid, large):
            yield Case("searchsorted", f"{text} float32 a={table_class} n={n} v={needle_class} needles={count}",
                       partial(_f32_table_arguments, n, table_class, count, needle_class), search,
                       _search_taker(expect, n))
        # A signalling NaN needle is not converted, so it is searched as
        # NumPy searches it: a NaN, after everything.
        for table_class in ("random", "nan_some"):
            yield Case("searchsorted", f"{text} float32 a={table_class} v=signalling NaN, -NaN, denormal, -0.0 "
                       f"needles={SPELLING_NEEDLES}", partial(_f32_odd_needle_arguments, table_class), search, expect)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    arguments = partial(_f32_table_arguments, n, "random", count, "random")
    spellings = (
        ("a.searchsorted(v)", lambda a, v: a.searchsorted(v), kernel),
        ("np.searchsorted(a, v, 'left')", lambda a, v: np.searchsorted(a, v, "left"), kernel),
        ("a.searchsorted(v=v, side='left')", lambda a, v: a.searchsorted(v=v, side="left"), kernel),
        ("np.searchsorted(a, v, 'right')", lambda a, v: np.searchsorted(a, v, "right"), right),
        ("a.searchsorted(v=v, side='right')", lambda a, v: a.searchsorted(v=v, side="right"), right),
        ("np.searchsorted(a, v, side='right', sorter=None)", lambda a, v: np.searchsorted(a, v, side="right", sorter=None), right),
        ("np.searchsorted(a, v.reshape(4, -1))", lambda a, v: np.searchsorted(a, v.reshape(4, -1)), kernel),
        ("np.searchsorted(a, a)", lambda a, v: np.searchsorted(a, a), kernel),
        ("np.searchsorted(a, a, side='right')", lambda a, v: np.searchsorted(a, a, side="right"), right),
        ("np.digitize(v, a)", lambda a, v: np.digitize(v, a), right),
        ("np.digitize(v, a, right=True)", lambda a, v: np.digitize(v, a, right=True), kernel),
        ("np.digitize(a, a)", lambda a, v: np.digitize(a, a), right),
        ("np.digitize(a, a, right=True)", lambda a, v: np.digitize(a, a, right=True), kernel),
        # One needle: an element of a float32 array is an np.float32.
        ("np.searchsorted(a, v[0])", lambda a, v: np.searchsorted(a, v[0]), kernel),
        ("np.searchsorted(a, v[0], side='right')", lambda a, v: np.searchsorted(a, v[0], side="right"), right),
        ("np.searchsorted(a, a[3])", lambda a, v: np.searchsorted(a, a[3]), kernel),
        ("a.searchsorted(a[3], 'right')", lambda a, v: a.searchsorted(a[3], "right"), right),
        ("np.searchsorted(a, np.float32('nan'))", lambda a, v: np.searchsorted(a, np.float32("nan")), kernel),
        ("np.searchsorted(a, np.float32('nan'), side='right')", lambda a, v: np.searchsorted(a, np.float32("nan"), side="right"), right),
        ("np.searchsorted(a, np.float32(-0.0))", lambda a, v: np.searchsorted(a, np.float32(-0.0)), kernel),
        ("np.searchsorted(a, np.float32(-0.0), side='right')", lambda a, v: np.searchsorted(a, np.float32(-0.0), side="right"), right),
        ("np.searchsorted(a, np.float32('inf'))", lambda a, v: np.searchsorted(a, np.float32("inf")), kernel),
        ("np.searchsorted(a, np.float32('-inf'), side='right')", lambda a, v: np.searchsorted(a, np.float32("-inf"), side="right"), right),
        # Needles of every other kind are NumPy's.
        ("np.searchsorted(a, v, sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, v, side='right', sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, side="right", sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, 0.25)", lambda a, v: np.searchsorted(a, 0.25), None),
        ("np.searchsorted(a, float(a[3]), side='right')", lambda a, v: np.searchsorted(a, float(a[3]), side="right"), None),
        ("np.searchsorted(a, float('nan'))", lambda a, v: np.searchsorted(a, float("nan")), None),
        ("np.searchsorted(a, -0.0)", lambda a, v: np.searchsorted(a, -0.0), None),
        ("np.searchsorted(a, 1)", lambda a, v: np.searchsorted(a, 1), None),
        ("np.searchsorted(a, True)", lambda a, v: np.searchsorted(a, True), None),
        ("np.searchsorted(a, np.float64(0.25))", lambda a, v: np.searchsorted(a, np.float64(0.25)), None),
        ("np.searchsorted(a, np.float16(0.25))", lambda a, v: np.searchsorted(a, np.float16(0.25)), None),
        ("np.searchsorted(a, np.array(v[0]))", lambda a, v: np.searchsorted(a, np.array(v[0])), None),
        ("np.searchsorted(a, v.tolist())", lambda a, v: np.searchsorted(a, v.tolist()), None),
        ("np.searchsorted(a, v.astype(np.float64))", lambda a, v: np.searchsorted(a, v.astype(np.float64)), None),
        ("np.searchsorted(a, v.astype(np.float64), side='right')", lambda a, v: np.searchsorted(a, v.astype(np.float64), side="right"), None),
        ("np.searchsorted(a, v.astype(np.float16))", lambda a, v: np.searchsorted(a, v.astype(np.float16)), None),
        ("np.searchsorted(a, v.astype('>f4'))", lambda a, v: np.searchsorted(a, v.astype(">f4")), None),
        ("np.searchsorted(a, v.astype(np.int64))", lambda a, v: np.searchsorted(a, v.astype(np.int64)), None),
        ("np.searchsorted(a, v[::2])", lambda a, v: np.searchsorted(a, v[::2]), None),
        ("np.searchsorted(a.astype('>f4'), v)", lambda a, v: np.searchsorted(a.astype(">f4"), v), None),
        ("np.searchsorted(a.astype(np.float16), v)", lambda a, v: np.searchsorted(a.astype(np.float16), v), None),
        ("np.searchsorted(a, v, side='up')", lambda a, v: np.searchsorted(a, v, side="up"), None),
        ("np.searchsorted(a, v, side=None)", lambda a, v: np.searchsorted(a, v, side=None), None),
    )
    for text, call, expect in spellings:
        yield Case("searchsorted", f"{text} float32 n={n} needles={count}", arguments, call, expect)

    # One np.float32 needle at every length of the array, from either side.
    for size in F32_TABLE_SIZES:
        arguments = partial(_f32_table_arguments, size, "random", 1, "hits")
        yield Case("searchsorted", f"np.searchsorted(a, v[0]) float32 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, v[0]), _search_taker(kernel, size))
        yield Case("searchsorted", f"np.searchsorted(a, v[0], side='right') float32 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, v[0], side="right"), _search_taker(right, size))

    for (text, search, side_kernel), size in itertools.product(F32_SEARCH_SIDES, (0, *LAYOUT_SIZES)):
        for variant in variants_for("f32", size):
            # A list has no method of its own: NumPy converts it, to float64,
            # and calls the method of the array it made, which the float64
            # kernels may take with the float32 needles converted.
            expect = ANY if variant.name == "list" else _search_layout_expectation(_search_taker(side_kernel, size), variant, size, any_shape=False)
            yield Case("searchsorted", f"{text} float32 n={size} needles={count} a layout={variant.name}",
                       lambda size=size, variant=variant: (_build_table(variant, size, dtype="f32"), values("f32", count, arg="v")),
                       search, expect)
            expect = None if variant.name == "list" else _search_layout_expectation(side_kernel, variant, size, any_shape=True)
            yield Case("searchsorted", f"{text} float32 n={n} needles={size} v layout={variant.name}",
                       lambda size=size, variant=variant: (_table(n, dtype="f32"), _build_values(variant, "f32", size, arg="v")),
                       search, expect)


# The two sides of a search on int64, as SEARCH_SIDES.
INT_SEARCH_SIDES = (
    ("np.searchsorted(a, v)", np.searchsorted, "searchsorted_i64"),
    ("np.searchsorted(a, v, side='right')", _search_right, "searchsorted_right_i64"),
)
# Python ints at the two ends of int64 and one step outside each: the first
# two are needles the int64 kernels take, the last two are NumPy's.
INT64_MIN, INT64_MAX = -2**63, 2**63 - 1
BELOW_INT64, ABOVE_INT64 = INT64_MIN - 1, INT64_MAX + 1
# A needle for the cases that pass one number: any value inside int64.
ONE_NEEDLE = 7


def _int_search_grid_cases(text: str, search: Callable, kernel: str) -> Iterator[Case]:
    """Yield the cases of one side of a search on int64 over sizes and value classes.

    Args:
        text: The call, as the cases name it.
        search: Makes the call from (sorted array, needles).
        kernel: The kernel expected to take every case.

    Returns:
        An iterator over the cases.
    """
    # Every class of needle on an ordinary array, then every class of array.
    pairs = [("random", needle_class) for needle_class in (*INT_NEEDLE_CLASSES, "hits")]
    pairs += [(table_class, needle_class) for table_class in INT_TABLE_CLASSES[1:] for needle_class in ("random", "hits")]
    grid = itertools.product(INT_TABLE_SIZES, INT_NEEDLE_COUNTS, pairs)
    large = itertools.product(INT_LARGE_TABLE_SIZES, INT_LARGE_TABLE_NEEDLES, INT_LARGE_TABLE_PAIRS)
    for n, count, (table_class, needle_class) in itertools.chain(grid, large):
        yield Case("searchsorted", f"{text} int64 a={table_class} n={n} v={needle_class} needles={count}",
                   partial(_search_arguments, n, table_class, count, needle_class, "i64"), search,
                   _search_taker(kernel, n))


def searchsorted_int_cases() -> Iterator[Case]:
    """Yield the cases of `searchsorted` on int64, for both sides.

    The needles the kernels take are an int64 array, an `np.int64` and a
    Python int that fits int64. Every other kind is NumPy's, which converts
    it and the array to a common type by its own rules, and each kind is
    here so that a change to what the binding takes shows.
    """
    kernel, right = "searchsorted_i64", "searchsorted_right_i64"
    for side in INT_SEARCH_SIDES:
        yield from _int_search_grid_cases(*side)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    arguments = partial(_search_arguments, n, "random", count, "random", "i64")
    spellings = (
        ("a.searchsorted(v)", lambda a, v: a.searchsorted(v), kernel),
        ("np.searchsorted(a, v, 'left')", lambda a, v: np.searchsorted(a, v, "left"), kernel),
        ("np.searchsorted(a, v, side='left', sorter=None)", lambda a, v: np.searchsorted(a, v, side="left", sorter=None), kernel),
        ("a.searchsorted(v=v)", lambda a, v: a.searchsorted(v=v), kernel),
        ("np.searchsorted(a, v, 'right')", lambda a, v: np.searchsorted(a, v, "right"), right),
        ("a.searchsorted(v, 'right')", lambda a, v: a.searchsorted(v, "right"), right),
        ("a.searchsorted(v=v, side='right')", lambda a, v: a.searchsorted(v=v, side="right"), right),
        ("np.searchsorted(a, v, side='right', sorter=None)", lambda a, v: np.searchsorted(a, v, side="right", sorter=None), right),
        ("np.searchsorted(a, v, sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, v, side='right', sorter=np.arange(len(a)))", lambda a, v: np.searchsorted(a, v, side="right", sorter=np.arange(len(a))), None),
        ("np.searchsorted(a, a)", lambda a, v: np.searchsorted(a, a), kernel),
        ("np.searchsorted(a, a, side='right')", lambda a, v: np.searchsorted(a, a, side="right"), right),
        ("np.digitize(v, a)", lambda a, v: np.digitize(v, a), right),
        ("np.digitize(v, a, right=True)", lambda a, v: np.digitize(v, a, right=True), kernel),
        ("np.digitize(a, a)", lambda a, v: np.digitize(a, a), right),
        ("np.digitize(a, a, right=True)", lambda a, v: np.digitize(a, a, right=True), kernel),
        # One needle. An element of an int64 array is an np.int64, and so is
        # an np.intp on the platforms the package is built for.
        ("np.searchsorted(a, v[0])", lambda a, v: np.searchsorted(a, v[0]), kernel),
        ("np.searchsorted(a, v[0], side='right')", lambda a, v: np.searchsorted(a, v[0], side="right"), right),
        ("np.searchsorted(a, a[3])", lambda a, v: np.searchsorted(a, a[3]), kernel),
        ("np.searchsorted(a, a[3], side='right')", lambda a, v: np.searchsorted(a, a[3], side="right"), right),
        ("a.searchsorted(a[3])", lambda a, v: a.searchsorted(a[3]), kernel),
        ("np.searchsorted(a, np.intp(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.intp(ONE_NEEDLE)), kernel),
        ("np.searchsorted(a, ONE_NEEDLE)", lambda a, v: np.searchsorted(a, ONE_NEEDLE), kernel),
        ("np.searchsorted(a, ONE_NEEDLE, side='right')", lambda a, v: np.searchsorted(a, ONE_NEEDLE, side="right"), right),
        ("np.searchsorted(a, int(a[3]))", lambda a, v: np.searchsorted(a, int(a[3])), kernel),
        ("np.searchsorted(a, int(a[3]), side='right')", lambda a, v: np.searchsorted(a, int(a[3]), side="right"), right),
        ("np.searchsorted(a, INT64_MIN)", lambda a, v: np.searchsorted(a, INT64_MIN), kernel),
        ("np.searchsorted(a, INT64_MAX)", lambda a, v: np.searchsorted(a, INT64_MAX), kernel),
        ("np.searchsorted(a, INT64_MIN, side='right')", lambda a, v: np.searchsorted(a, INT64_MIN, side="right"), right),
        ("np.searchsorted(a, INT64_MAX, side='right')", lambda a, v: np.searchsorted(a, INT64_MAX, side="right"), right),
        # Needles of every other kind are NumPy's.
        ("np.searchsorted(a, ABOVE_INT64)", lambda a, v: np.searchsorted(a, ABOVE_INT64), None),
        ("np.searchsorted(a, BELOW_INT64)", lambda a, v: np.searchsorted(a, BELOW_INT64), None),
        ("np.searchsorted(a, ABOVE_INT64, side='right')", lambda a, v: np.searchsorted(a, ABOVE_INT64, side="right"), None),
        ("np.searchsorted(a, True)", lambda a, v: np.searchsorted(a, True), None),
        ("np.searchsorted(a, np.True_)", lambda a, v: np.searchsorted(a, np.True_), None),
        ("np.searchsorted(a, 0.5)", lambda a, v: np.searchsorted(a, 0.5), None),
        ("np.searchsorted(a, float('nan'))", lambda a, v: np.searchsorted(a, float("nan")), None),
        ("np.searchsorted(a, np.float64(0.5))", lambda a, v: np.searchsorted(a, np.float64(0.5)), None),
        ("np.searchsorted(a, np.int32(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.int32(ONE_NEEDLE)), None),
        ("np.searchsorted(a, np.int32(ONE_NEEDLE), side='right')", lambda a, v: np.searchsorted(a, np.int32(ONE_NEEDLE), side="right"), None),
        ("np.searchsorted(a, np.int16(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.int16(ONE_NEEDLE)), None),
        ("np.searchsorted(a, np.uint64(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.uint64(ONE_NEEDLE)), None),
        ("np.searchsorted(a, np.longlong(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.longlong(ONE_NEEDLE)), None),
        ("np.searchsorted(a, np.array(ONE_NEEDLE))", lambda a, v: np.searchsorted(a, np.array(ONE_NEEDLE)), None),
        ("np.searchsorted(a, v.tolist())", lambda a, v: np.searchsorted(a, v.tolist()), None),
        ("np.searchsorted(a, v.astype(np.int32))", lambda a, v: np.searchsorted(a, v.astype(np.int32)), None),
        ("np.searchsorted(a, v.astype(np.uint64))", lambda a, v: np.searchsorted(a, v.astype(np.uint64)), None),
        ("np.searchsorted(a, v.astype(np.float64))", lambda a, v: np.searchsorted(a, v.astype(np.float64)), None),
        ("np.searchsorted(a, v.astype(np.float64), side='right')", lambda a, v: np.searchsorted(a, v.astype(np.float64), side="right"), None),
        ("np.searchsorted(a, v.astype(bool))", lambda a, v: np.searchsorted(a, v.astype(bool)), None),
        ("np.searchsorted(a.astype(np.int32), v)", lambda a, v: np.searchsorted(a.astype(np.int32), v), None),
        ("np.searchsorted(a.astype(np.uint64), v)", lambda a, v: np.searchsorted(a.astype(np.uint64), v), None),
        ("np.searchsorted(a.astype(np.int32), v[0])", lambda a, v: np.searchsorted(a.astype(np.int32), v[0]), None),
        ("np.searchsorted(a, v, side='up')", lambda a, v: np.searchsorted(a, v, side="up"), None),
        ("np.searchsorted(a, v, side=None)", lambda a, v: np.searchsorted(a, v, side=None), None),
        ("np.searchsorted(a, v[0], side='up')", lambda a, v: np.searchsorted(a, v[0], side="up"), None),
    )
    for text, call, expect in spellings:
        yield Case("searchsorted", f"{text} int64 n={n} needles={count}", arguments, call, expect)

    # One needle of each kind the kernels take, at every length of the array.
    for size in INT_TABLE_SIZES:
        arguments = partial(_search_arguments, size, "random", 1, "hits", "i64")
        left_taker, right_taker = _search_taker(kernel, size), _search_taker(right, size)
        yield Case("searchsorted", f"np.searchsorted(a, v[0]) int64 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, v[0]), left_taker)
        yield Case("searchsorted", f"np.searchsorted(a, v[0], side='right') int64 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, v[0], side="right"), right_taker)
        yield Case("searchsorted", f"np.searchsorted(a, int(v[0])) int64 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, int(v[0])), left_taker)
        yield Case("searchsorted", f"np.searchsorted(a, int(v[0]), side='right') int64 n={size}", arguments,
                   lambda a, v: np.searchsorted(a, int(v[0]), side="right"), right_taker)

    for (text, search, kernel), size in itertools.product(INT_SEARCH_SIDES, (0, *LAYOUT_SIZES)):
        for variant in variants_for("i64", size):
            # A list has no method of its own: NumPy converts it and calls the
            # method of the array it made.
            expect = ANY if variant.name == "list" else _search_layout_expectation(_search_taker(kernel, size), variant, size, any_shape=False)
            yield Case("searchsorted", f"{text} int64 n={size} needles={count} a layout={variant.name}",
                       lambda size=size, variant=variant: (_build_table(variant, size, dtype="i64"), values("i64", count, arg="v")),
                       search, expect)
            expect = None if variant.name == "list" else _search_layout_expectation(kernel, variant, size, any_shape=True)
            yield Case("searchsorted", f"{text} int64 n={n} needles={size} v layout={variant.name}",
                       lambda size=size, variant=variant: (_table(n, dtype="i64"), _build_values(variant, "i64", size, arg="v")),
                       search, expect)


def _interp_arguments(n: int, count: int, x_class: str, xp_class: str, fp_class: str) -> tuple:
    """Build the queries, sample points and values of an interp case.

    Args:
        n: Number of sample points.
        count: Number of queries.
        x_class: Value class of the queries, or "hits" for queries that are
            sample points.
        xp_class: Value class of the sample points, which are sorted.
        fp_class: Value class of the values at the sample points.

    Returns:
        (x, xp, fp).
    """
    xp = _cached_sorted_values("f64", n, xp_class, "xp").copy()
    x = _hits(xp, count) if x_class == "hits" else values("f64", count, x_class, arg="x")
    return x, xp, values("f64", n, fp_class, arg="fp")


def _interp_with_nan(n: int, count: int, position: int) -> tuple:
    """Build an interp call whose sample points hold a NaN at `position`."""
    x, xp, fp = _interp_arguments(n, count, "random", "random", "random")
    xp[position] = np.nan
    return x, xp, fp


def _interp_takes(n: int, count: int) -> bool:
    """Say whether the binding gives an interp call to the kernel by its two lengths.

    Args:
        n: Number of sample points.
        count: Number of queries.

    Returns:
        True when there are few enough sample points per query for the pass
        over them to be worth making.
    """
    return n // INTERP_MAX_POINTS_PER_QUERY <= count


def interp_cases() -> Iterator[Case]:
    """Yield the cases of `interp` on float64."""
    kernel = "interp_f64"
    for n, count in itertools.product(TABLE_SIZES[1:], NEEDLE_COUNTS):
        expect = kernel if _interp_takes(n, count) else None
        triples = [(x_class, "random", "random") for x_class in (*NEEDLE_CLASSES, "hits")]
        triples += [(x_class, xp_class, "random") for xp_class in POINT_CLASSES[1:] for x_class in ("random", "hits")]
        triples += [("random", "random", fp_class) for fp_class in FP_CLASSES[1:]]
        triples += [("hits", "ties", "inf_mix"), ("inf_mix", "inf_mix", "inf_mix"), ("nan_some", "ties", "nan_some")]
        for x_class, xp_class, fp_class in triples:
            yield Case("interp", f"np.interp(x, xp, fp) n={n} queries={count} x={x_class} xp={xp_class} fp={fp_class}",
                       partial(_interp_arguments, n, count, x_class, xp_class, fp_class), np.interp, expect)
    for n, count in NAN_POINT_SHAPES:
        for position in sorted({0, n // 2, n - 1}):
            yield Case("interp", f"np.interp(x, xp, fp) n={n} queries={count} xp has a NaN at {position}",
                       partial(_interp_with_nan, n, count, position), np.interp, None)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    arguments = partial(_interp_arguments, n, count, "random", "random", "random")
    spellings = (
        ("np.interp(x, xp, fp, None, None, None)", lambda x, xp, fp: np.interp(x, xp, fp, None, None, None), kernel),
        ("np.interp(x, xp, fp, left=None, right=None, period=None)", lambda x, xp, fp: np.interp(x, xp, fp, left=None, right=None, period=None), kernel),
        ("np.interp(x=x, xp=xp, fp=fp)", lambda x, xp, fp: np.interp(x=x, xp=xp, fp=fp), kernel),
        ("np.interp(x, xp, fp, left=0.0)", lambda x, xp, fp: np.interp(x, xp, fp, left=0.0), None),
        ("np.interp(x, xp, fp, right=0.0)", lambda x, xp, fp: np.interp(x, xp, fp, right=0.0), None),
        ("np.interp(x, xp, fp, period=1.0)", lambda x, xp, fp: np.interp(x, xp, fp, period=1.0), None),
        ("np.interp(0.25, xp, fp)", lambda x, xp, fp: np.interp(0.25, xp, fp), None),
        ("np.interp(x.tolist(), xp, fp)", lambda x, xp, fp: np.interp(x.tolist(), xp, fp), None),
        ("np.interp(x[:5], xp, fp)", lambda x, xp, fp: np.interp(x[:5], xp, fp), None),
        ("np.interp(x[:0], xp, fp)", lambda x, xp, fp: np.interp(x[:0], xp, fp), None),
        ("np.interp(x, xp, fp[:-1])", lambda x, xp, fp: np.interp(x, xp, fp[:-1]), None),
        ("np.interp(x, xp[:0], fp[:0])", lambda x, xp, fp: np.interp(x, xp[:0], fp[:0]), None),
        ("np.interp(x, xp, fp.astype(np.float32))", lambda x, xp, fp: np.interp(x, xp, fp.astype(np.float32)), kernel),
        ("np.interp(x, xp, fp.astype(np.complex128))", lambda x, xp, fp: np.interp(x, xp, fp.astype(np.complex128)), None),
        ("np.interp(x, xp.astype(np.float32), fp)", lambda x, xp, fp: np.interp(x, xp.astype(np.float32), fp), kernel),
        ("np.interp(x.astype(np.float32), xp, fp)", lambda x, xp, fp: np.interp(x.astype(np.float32), xp, fp), kernel),
        ("np.interp(x.astype(np.int64), xp, fp)", lambda x, xp, fp: np.interp(x.astype(np.int64), xp, fp), kernel),
        ("np.interp(x, xp, xp)", lambda x, xp, fp: np.interp(x, xp, xp), kernel),
        ("np.interp(xp, xp, fp)", lambda x, xp, fp: np.interp(xp, xp, fp), kernel),
    )
    for text, call, expect in spellings:
        yield Case("interp", f"{text} n={n} queries={count}", arguments, call, expect)

    for size in (0, *LAYOUT_SIZES):
        for variant in variants_for("f64", size):
            expect = None if variant.name == "list" else _search_layout_expectation(kernel, variant, size, any_shape=True)
            yield Case("interp", f"np.interp(x, xp, fp) n={n} queries={size} x layout={variant.name}",
                       lambda size=size, variant=variant: (_build_values(variant, "f64", size, arg="x"), _table(n), values("f64", n, arg="fp")),
                       np.interp, expect if _interp_takes(n, size) else None)
            if size == 0:
                continue
            for which in ("xp", "fp"):
                expect = None if variant.name == "list" else _search_layout_expectation(kernel, variant, size, any_shape=False)
                yield Case("interp", f"np.interp(x, xp, fp) n={size} queries={size} {which} layout={variant.name}",
                           lambda size=size, variant=variant, which=which: (
                               values("f64", size, arg="x"),
                               _build_table(variant, size) if which == "xp" else _table(size),
                               _build_values(variant, "f64", size, arg="fp") if which == "fp" else values("f64", size, arg="fp")),
                           np.interp, expect)

    yield from _interp_type_cases()


# Element types of np.interp's arguments that the binding converts to float64,
# as NumPy's own np.interp does, and gives to the kernel: every integer type
# and the floats narrower than float64.
INTERP_CONVERTED_TYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64,
                          np.float16, np.float32)
# Element types np.interp is left to NumPy with, for every argument: booleans,
# long doubles (on ARM64 macOS the same width as float64, still a type of its
# own) and objects. Complex values are tried as `fp` only, the one argument
# NumPy accepts them for.
INTERP_LEFT_TYPES = (np.bool_, np.longdouble, object)
# (sample points, queries) the element types are tried at: one point; two, the
# least with a segment; groups of 16 and 64 queries with a leftover; and more
# points than queries, which still has few enough per query to be taken.
INTERP_TYPE_SHAPES = ((1, 17), (2, 65), (17, 1000), (ORDINARY_N, 63), (4097, 1000))
# Largest magnitude of an integer the typed interp cases draw: the range of the
# narrowest type that holds it, so that every value of the type can appear.
INTERP_INT_SPAN = 1 << 20
# Lowest power of two from which an int64 has neighbours float64 cannot tell
# apart: from 2^53, some converted values round to the same float64.
FLOAT64_EXACT_INT_LIMIT = 1 << 53


def _interp_integers(dtype: type, count: int, arg: str, sort: bool) -> np.ndarray:
    """Draw integers of one type across as much of its range as INTERP_INT_SPAN allows.

    Args:
        dtype: An integer NumPy type.
        count: Number of integers.
        arg: Argument name, which gives each argument data of its own.
        sort: True for sample points, which are sorted.

    Returns:
        A contiguous one-dimensional array of `dtype`.
    """
    info = np.iinfo(dtype)
    low, high = max(int(info.min), -INTERP_INT_SPAN), min(int(info.max), INTERP_INT_SPAN)
    drawn = np.random.default_rng([SEED, count, sum(map(ord, arg))]).integers(low, high, count, endpoint=True)
    return (np.sort(drawn) if sort else drawn).astype(dtype)


def _interp_typed(dtype: type, arg: str, count: int, cls: str, points: np.ndarray | None) -> np.ndarray:
    """Build one argument of a typed interp case.

    Args:
        dtype: Element type of the argument: an integer type or a float type.
        arg: Which argument: "x", "xp" or "fp".
        count: Element count.
        cls: Value class of a float argument; ignored for an integer one.
        points: For "x" of the class "hits", the sample points to draw from.

    Returns:
        A contiguous one-dimensional array of `dtype`; sample points sorted.
    """
    if points is not None and cls == "hits":
        return _hits(points.astype(dtype), count)
    if np.issubdtype(dtype, np.integer):
        return _interp_integers(dtype, count, arg, sort=arg == "xp")
    # Values beyond the narrower float's range become infinities, as intended
    # for the extreme classes; the cast's warning about it is not a failure.
    with np.errstate(over="ignore"):
        made = values("f64", count, cls, arg=arg).astype(dtype)
    return np.sort(made) if arg == "xp" else made


def _interp_typed_arguments(n: int, count: int, types: tuple, classes: tuple) -> tuple:
    """Build the queries, sample points and values of an interp case with given element types.

    Args:
        n: Number of sample points.
        count: Number of queries.
        types: Element types of (x, xp, fp).
        classes: Value classes of (x, xp, fp) for the float ones; "hits" for
            queries drawn from the sample points.

    Returns:
        (x, xp, fp).
    """
    xp = _interp_typed(types[1], "xp", n, classes[1], None)
    x = _interp_typed(types[0], "x", count, classes[0], xp)
    return x, xp, _interp_typed(types[2], "fp", n, classes[2], None)


def _interp_beyond_exact(n: int, count: int, dtype: type) -> tuple:
    """Build an interp call whose integer sample points and queries are beyond 2^53.

    Consecutive integers there convert to the same float64, so the converted
    sample points have ties, and queries on them are exact hits.

    Args:
        n: Number of sample points.
        count: Number of queries.
        dtype: np.int64 or np.uint64.

    Returns:
        (x, xp, fp): x and xp of `dtype`, fp float32.
    """
    start = np.iinfo(dtype).max - 4 * n if dtype == np.uint64 else FLOAT64_EXACT_INT_LIMIT * 3
    xp = (np.arange(n, dtype=np.uint64) * 3 + np.uint64(start)).astype(dtype)
    x = _hits(xp, count)
    fp = values("f64", n, arg="fp").astype(np.float32)
    return x, xp, fp


def _interp_float_nan_points(n: int, count: int, position: int) -> tuple:
    """Build an interp call of float32 sample points with a NaN at `position`, int32 queries and float32 values."""
    x, xp, fp = _interp_typed_arguments(n, count, (np.int32, np.float32, np.float32), ("random",) * 3)
    xp[position] = np.nan
    return x, xp, fp


def _interp_type_cases() -> Iterator[Case]:
    """Yield the cases of `interp` whose arguments are not all float64.

    The binding converts integers, float16 and float32 to float64 as NumPy
    does and gives the call to the kernel; other types, and arrays it could
    not hand the kernel as they stand, go to NumPy.
    """
    kernel = "interp_f64"
    f64 = np.float64
    arguments = ("x", "xp", "fp")
    for n, count in INTERP_TYPE_SHAPES:
        expect = kernel if _interp_takes(n, count) else None
        # Each argument converted alone, the other two float64.
        for dtype in INTERP_CONVERTED_TYPES:
            for which, arg in enumerate(arguments):
                types = tuple(dtype if i == which else f64 for i in range(len(arguments)))
                yield Case("interp", f"np.interp(x, xp, fp) {arg} {np.dtype(dtype).name} n={n} queries={count}",
                           partial(_interp_typed_arguments, n, count, types, ("random",) * 3), np.interp, expect)
        # The shape of a resampling call: integer positions, float32 values,
        # queries that fall between the points or on them.
        for position_type in (np.int64, np.int32, np.uint8, np.uint32):
            for x_class in ("random", "hits"):
                types = (position_type, position_type, np.float32)
                name = np.dtype(position_type).name
                yield Case("interp", f"np.interp(x, xp, fp) x and xp {name}, fp float32 n={n} queries={count} x={x_class}",
                           partial(_interp_typed_arguments, n, count, types, (x_class, "random", "random")), np.interp, expect)
        # Float32 queries and values with NaNs and infinities, float32 points
        # with ties and infinities.
        for classes in (("nan_some", "random", "random"), ("nan_all", "random", "nan_some"), ("inf_mix", "inf_mix", "inf_mix"),
                        ("hits", "ties", "extremes"), ("zeros", "zeros", "random")):
            yield Case("interp", f"np.interp(x, xp, fp) float32 n={n} queries={count} x={classes[0]} xp={classes[1]} fp={classes[2]}",
                       partial(_interp_typed_arguments, n, count, (np.float32,) * 3, classes), np.interp, expect)
        yield Case("interp", f"np.interp(x, xp, fp) float16 n={n} queries={count} x=nan_some",
                   partial(_interp_typed_arguments, n, count, (np.float16,) * 3, ("nan_some", "random", "random")), np.interp, expect)
        for dtype in (np.int64, np.uint64):
            yield Case("interp", f"np.interp(x, xp, fp) {np.dtype(dtype).name} beyond 2^53 n={n} queries={count}",
                       partial(_interp_beyond_exact, n, count, dtype), np.interp, expect)

    n, count = ORDINARY_N, SPELLING_NEEDLES
    for position in (0, n // 2, n - 1):
        yield Case("interp", f"np.interp(x, xp, fp) float32 xp has a NaN at {position} n={n} queries={count}",
                   partial(_interp_float_nan_points, n, count, position), np.interp, None)

    # Element types, layouts and wrappers left to NumPy.
    issue_shape = partial(_interp_typed_arguments, n, count, (np.int64, np.int64, np.float32), ("random",) * 3)
    for dtype in INTERP_LEFT_TYPES:
        for which, arg in enumerate(arguments):
            def call(x, xp, fp, dtype=dtype, which=which):
                """Call np.interp with one argument converted to a type left to NumPy."""
                given = [x, xp, fp]
                given[which] = given[which].astype(dtype)
                return np.interp(*given)
            yield Case("interp", f"np.interp(x, xp, fp) {arg} {np.dtype(dtype).name}, others int64 and float32 n={n} queries={count}",
                       issue_shape, call, None)
    left = (
        ("fp.astype(np.complex64)", lambda x, xp, fp: np.interp(x, xp, fp.astype(np.complex64))),
        ("x byte-swapped", lambda x, xp, fp: np.interp(x.astype(x.dtype.newbyteorder()), xp, fp)),
        ("xp byte-swapped", lambda x, xp, fp: np.interp(x, xp.astype(xp.dtype.newbyteorder()), fp)),
        ("fp byte-swapped", lambda x, xp, fp: np.interp(x, xp, fp.astype(fp.dtype.newbyteorder()))),
        ("x[::2]", lambda x, xp, fp: np.interp(x[::2], xp, fp)),
        ("xp[::2], fp[::2]", lambda x, xp, fp: np.interp(x, xp[::2], fp[::2])),
        ("x[0], a zero-dimensional int64", lambda x, xp, fp: np.interp(x[0], xp, fp)),
        ("x as a list of ints", lambda x, xp, fp: np.interp(x.tolist(), xp, fp)),
        ("xp as a list of ints", lambda x, xp, fp: np.interp(x, xp.tolist(), fp)),
        ("left=0.0", lambda x, xp, fp: np.interp(x, xp, fp, left=0.0)),
        ("period=7", lambda x, xp, fp: np.interp(x, xp, fp, period=7)),
    )
    for text, call in left:
        yield Case("interp", f"np.interp(x, xp, fp) int64 x and xp, float32 fp, {text} n={n} queries={count}",
                   issue_shape, call, None)
    # Too many points per query: the conversion would cost more than the
    # kernel saves.
    yield Case("interp", "np.interp(x, xp, fp) int64 x and xp, float32 fp n=4097 queries=1",
               partial(_interp_typed_arguments, 4097, 1, (np.int64, np.int64, np.float32), ("random",) * 3), np.interp, None)


# ------------------------------------------------------------------- where

# Element types np.where(c, a, b) is taken for when `a` and `b` are both
# arrays of it, with the kernel that takes it: int64 elements are moved by the
# float64 kernel as bit patterns.
_WHERE_KERNELS = {"f64": "where_f64", "i64": "where_f64", "f32": "where_f32"}
# Element types of two arrays that np.where leaves to NumPy.
_WHERE_NEIGHBOURS = ("u64", "i32", "u8", "bool")
# Argument name of the condition, which gives it random data of its own.
_CONDITION = "mask"
# The bits of a negative quiet float64 NaN whose payload reaches the top of
# its fraction, so that a float32 made from it keeps some of the payload.
_HIGH_PAYLOAD_NAN_BITS = 0xFFFC000020000000
# The smallest magnitude of a Python float that NumPy's cast to float32 takes
# to an infinity, with a warning: the largest float32 plus half the gap above
# it, which rounds away from the largest float32 because its last bit is odd.
_FLOAT32_OVERFLOW = 3.4028235677973366e38


def _signalling_nan() -> np.float64:
    """Return an np.float64 holding a signalling NaN with a payload, which the result must keep bit for bit."""
    unsigned, signalling, _ = _UNUSUAL_NANS[8]
    return np.array([signalling], unsigned).view(np.float64)[0]


def _signalling_nan_f32() -> np.float32:
    """Return an np.float32 holding a signalling NaN with a payload, which the result must keep bit for bit."""
    unsigned, signalling, _ = _UNUSUAL_NANS[4]
    return np.array([signalling], unsigned).view(np.float32)[0]


def _python_float_of_bits(bits: int) -> float:
    """Return the Python float whose IEEE 754 double has the given bits.

    Args:
        bits: The 64 bits, as an unsigned integer.

    Returns:
        The Python float, which keeps a NaN's sign and payload.
    """
    return np.array([bits], np.uint64).view(np.float64)[0].item()


def _largest_below_float32_overflow() -> float:
    """Return the largest Python float that NumPy's cast to float32 rounds to the largest float32, not an infinity."""
    return math.nextafter(_FLOAT32_OVERFLOW, 0.0)


# Scalars given as `a` or `b` beside an array of each type that is taken:
# (text, maker, taken). Taken are those that leave NumPy's result of the
# array's type, under NEP 50, and whose value NumPy stores without a warning
# or an error. The rest change the result's type, or NumPy warns or raises,
# or converts them by rules of its own.
_WHERE_SCALARS: dict[str, tuple[tuple[str, Callable[[], object], bool], ...]] = {
    # Beside float64: a Python float, a Python int a double holds exactly, an
    # np.float64.
    "f64": (
        ("1.5", lambda: 1.5, True),
        ("nan", lambda: float("nan"), True),
        ("-0.0", lambda: -0.0, True),
        ("-inf", lambda: float("-inf"), True),
        ("0", lambda: 0, True),
        ("-2**53", lambda: -(2**53), True),
        ("np.float64(-0.0)", lambda: np.float64(-0.0), True),
        ("np.float64(signalling NaN)", _signalling_nan, True),
        ("2**53 + 1", lambda: 2**53 + 1, False),
        ("10**400", lambda: 10**400, False),
        ("True", lambda: True, False),
        ("np.float32(1.5)", lambda: np.float32(1.5), False),
        ("np.int64(3)", lambda: np.int64(3), False),
        ("1j", lambda: 1j, False),
        ("np.array(1.5)", lambda: np.array(1.5), False),
        ("None", lambda: None, False),
    ),
    # Beside int64: a Python int that fits int64, an np.int64. A Python int
    # outside int64 makes NumPy raise OverflowError; a bool keeps the result
    # int64 but is NumPy's to convert; a float, an np.uint64 or an np.float32
    # makes the result float64; an np.int32 is NumPy's to convert.
    "i64": (
        ("0", lambda: 0, True),
        ("-1", lambda: -1, True),
        ("2**63 - 1", lambda: 2**63 - 1, True),
        ("-2**63", lambda: -(2**63), True),
        ("np.int64(-5)", lambda: np.int64(-5), True),
        ("2**63", lambda: 2**63, False),
        ("-2**63 - 1", lambda: -(2**63) - 1, False),
        ("10**400", lambda: 10**400, False),
        ("True", lambda: True, False),
        ("1.5", lambda: 1.5, False),
        ("nan", lambda: float("nan"), False),
        ("np.int32(3)", lambda: np.int32(3), False),
        ("np.uint64(3)", lambda: np.uint64(3), False),
        ("np.float32(1.5)", lambda: np.float32(1.5), False),
        ("np.array(3)", lambda: np.array(3), False),
        ("None", lambda: None, False),
    ),
    # Beside float32: a Python float that NumPy's cast rounds to a normal
    # float32, a zero, an infinity or a quiet NaN; a Python int of at most
    # 2**24 in magnitude; an np.float32. A float that overflows makes NumPy
    # warn; one below the smallest normal float32 is NumPy's (the binding
    # would leave the underflow flag raised); an int above 2**24 is rounded by
    # NumPy's rules; a signalling NaN raises the invalid flag in the cast; an
    # np.float64 or a NumPy integer makes the result float64; a bool and an
    # np.float16 are NumPy's to convert.
    "f32": (
        ("1.5", lambda: 1.5, True),
        ("0.1", lambda: 0.1, True),
        ("-1e-30", lambda: -1e-30, True),
        ("nan", lambda: float("nan"), True),
        ("negative NaN with a payload", partial(_python_float_of_bits, _HIGH_PAYLOAD_NAN_BITS), True),
        ("-0.0", lambda: -0.0, True),
        ("-inf", lambda: float("-inf"), True),
        ("largest below the float32 overflow", _largest_below_float32_overflow, True),
        ("0", lambda: 0, True),
        ("-2**24", lambda: -(2**24), True),
        ("np.float32(-0.0)", lambda: np.float32(-0.0), True),
        ("np.float32(signalling NaN)", _signalling_nan_f32, True),
        ("float32 overflow", lambda: _FLOAT32_OVERFLOW, False),
        ("-1e300", lambda: -1e300, False),
        ("1e-40", lambda: 1e-40, False),
        ("1e-46", lambda: 1e-46, False),
        ("signalling NaN", partial(_python_float_of_bits, int(_UNUSUAL_NANS[8][1])), False),
        ("2**24 + 1", lambda: 2**24 + 1, False),
        ("10**40", lambda: 10**40, False),
        ("True", lambda: True, False),
        ("np.float64(1.5)", lambda: np.float64(1.5), False),
        ("np.float16(1.5)", lambda: np.float16(1.5), False),
        ("np.int32(3)", lambda: np.int32(3), False),
        ("np.array(1.5, np.float32)", lambda: np.array(1.5, np.float32), False),
        ("None", lambda: None, False),
    ),
}
# One scalar per element type for the cases of other shapes and of bad
# conditions: (text, value).
_WHERE_SHAPE_SCALARS = {"f64": ("nan", float("nan")), "i64": ("-1", -1), "f32": ("0.5", 0.5)}


def _where(c, a, b):
    """Return `np.where(c, a, b)`."""
    return np.where(c, a, b)


def _built_each(*makers: Callable[[], object]) -> tuple:
    """Build the arguments of a case, one maker per argument, in order."""
    return tuple(maker() for maker in makers)


def _given(value: object) -> object:
    """Return `value`: a maker of an argument that is the same object every time, such as a constant."""
    return value


def _unusual_nans_reversed(dtype: str, n: int) -> np.ndarray:
    """Return the array of `unusual_nans`, back to front, so that its NaNs fall elsewhere.

    Args:
        dtype: "f32" or "f64".
        n: Element count.

    Returns:
        A contiguous array of n elements.
    """
    return unusual_nans(dtype, n)[::-1].copy()


def _where_value_cases() -> Iterator[Case]:
    """Yield `np.where(c, a, b)` over every value class at every size, all three plain arrays.

    Both sides get the same value class (with data of their own), so the
    sweep covers each class on each side. Then every class of the condition,
    the NaNs the judge does not make, and each scalar taken, on each side.
    """
    for dtype, kernel in _WHERE_KERNELS.items():
        for n in VALUE_SIZES:
            condition = partial(values, "bool", n, arg=_CONDITION)
            sides = zip(value_arrays(dtype, (n,), "a"), value_arrays(dtype, (n,), "b"))
            for (_, _, label, a_maker), (_, _, _, b_maker) in sides:
                yield Case("where", f"np.where(c, a, b) {dtype} {label} and b alike",
                           partial(_built_each, condition, a_maker, b_maker), _where, kernel)
            a_maker = partial(values, dtype, n, arg="a")
            b_maker = partial(values, dtype, n, arg="b")
            for mask_label, mask_maker in _mask_makers(n):
                yield Case("where", f"np.where(c, a, b) {dtype} n={n} c={mask_label.split('=', 1)[1]}",
                           partial(_built_each, mask_maker, a_maker, b_maker), _where, kernel)
            if dtype != "i64":
                yield Case("where", f"np.where(c, a, b) {dtype} n={n} a and b=signalling and negative NaNs",
                           partial(_built_each, condition, partial(unusual_nans, dtype, n),
                                   partial(_unusual_nans_reversed, dtype, n)),
                           _where, kernel)
            for text, scalar, taken in _WHERE_SCALARS[dtype]:
                if not taken:
                    continue
                yield Case("where", f"np.where(c, a, {text}) {dtype} n={n}",
                           partial(_built_each, condition, a_maker, scalar), _where, kernel)
                yield Case("where", f"np.where(c, {text}, b) {dtype} n={n}",
                           partial(_built_each, condition, scalar, b_maker), _where, kernel)


def _where_layout_cases() -> Iterator[Case]:
    """Yield `np.where(c, a, b)` with each of the three arguments in every layout, the others plain.

    Only plain one-dimensional arrays are taken. A two-dimensional array beside
    one-dimensional ones is NumPy's to broadcast or refuse, and a
    zero-dimensional condition is broadcast.
    """
    spelling = Spelling("np.where(c, a, b)", _where, any_shape=False)
    for dtype in (*_WHERE_KERNELS, *_WHERE_NEIGHBOURS):
        kernel = _WHERE_KERNELS.get(dtype)
        for n in (0, *LAYOUT_SIZES):
            plain = {
                "c": partial(values, "bool", n, arg=_CONDITION),
                "a": partial(values, dtype, n, arg="a"),
                "b": partial(values, dtype, n, arg="b"),
            }
            for arg, arg_dtype, name in (("c", "bool", _CONDITION), ("a", dtype, "a"), ("b", dtype, "b")):
                for variant in variants_for(arg_dtype, n):
                    makers = {**plain, arg: partial(_variant_of, arg_dtype, n, variant, name)}
                    yield Case("where", f"np.where(c, a, b) {dtype} n={n} {arg}={variant.name}",
                               partial(_built_each, makers["c"], makers["a"], makers["b"]), _where,
                               expectation(kernel, spelling, variant, n))


def _where_shape_cases(dtype: str, kernel: str) -> Iterator[Case]:
    """Yield `np.where(c, a, b)` with arrays of more than one dimension, and shapes that broadcast.

    Arrays of one shape and C order are taken whatever their number of
    dimensions, and so is such an array beside a scalar. Shapes that differ
    are NumPy's to broadcast or refuse.

    Args:
        dtype: Element type of `a` and `b`, as a spec name.
        kernel: The kernel that takes the call for that type.

    Yields:
        The cases.
    """
    n = ORDINARY_N
    c = partial(values, "bool", n, arg=_CONDITION)
    a = partial(values, dtype, n, arg="a")
    b = partial(values, dtype, n, arg="b")
    shapes = (
        ("all two-dimensional", _reshaped(c), _reshaped(a), _reshaped(b), kernel),
        ("all three-dimensional", _cube(c), _cube(a), _cube(b), kernel),
        ("all two-dimensional, Fortran order", _reshaped(c, "F"), _reshaped(a, "F"), _reshaped(b, "F"), None),
        ("c two-dimensional, Fortran order", _reshaped(c, "F"), _reshaped(a), _reshaped(b), None),
        ("b over the rows of two-dimensional c and a", _reshaped(c), _reshaped(a), lambda: b()[:COLUMNS].copy(), None),
        ("c of one column against two-dimensional a and b", lambda: c()[: n // COLUMNS].reshape(-1, 1).copy(),
         _reshaped(a), _reshaped(b), None),
        ("c of one row against two-dimensional a and b", lambda: c()[:COLUMNS].copy(), _reshaped(a), _reshaped(b), None),
        ("a and b of one element", c, lambda: a()[:1].copy(), lambda: b()[:1].copy(), None),
        ("c two-dimensional, a and b of the same size and one dimension", _reshaped(c), a, b, None),
        ("all empty and two-dimensional", lambda: np.zeros((0, COLUMNS), np.bool_),
         lambda: np.zeros((0, COLUMNS), np_dtype(dtype)), lambda: np.zeros((0, COLUMNS), np_dtype(dtype)), kernel),
    )
    for text, c_maker, a_maker, b_maker, expect in shapes:
        yield Case("where", f"np.where(c, a, b) {dtype} {text}", partial(_built_each, c_maker, a_maker, b_maker),
                   _where, expect)
    text, scalar = _WHERE_SHAPE_SCALARS[dtype]
    given = partial(_given, scalar)
    yield Case("where", f"np.where(c, a, {text}) {dtype} c and a two-dimensional",
               partial(_built_each, _reshaped(c), _reshaped(a), given), _where, kernel)
    yield Case("where", f"np.where(c, {text}, b) {dtype} c and b three-dimensional",
               partial(_built_each, _cube(c), given, _cube(b)), _where, kernel)
    yield Case("where", f"np.where(c, a, {text}) {dtype} c two-dimensional, a of one dimension",
               partial(_built_each, _reshaped(c), a, given), _where, None)


# Calls of np.where on plain float64 arrays, written other ways: (text, call,
# the kernel that takes it or None). The call receives the condition and two
# float64 arrays, and converts them where its text says so.
_WHERE_SPELLINGS: tuple[tuple[str, Callable, str | None], ...] = (
    ("np.where(c, a, a)", lambda c, a, b: np.where(c, a, a), "where_f64"),
    ("np.where(c, b, a)", lambda c, a, b: np.where(c, b, a), "where_f64"),
    ("np.where(c, x=a, y=b)", lambda c, a, b: np.where(c, x=a, y=b), None),
    ("np.where(c, a)", lambda c, a, b: np.where(c, a), None),
    ("np.where(c, a, b, b)", lambda c, a, b: np.where(c, a, b, b), None),
    ("np.where(c.astype(int), a, b)", lambda c, a, b: np.where(c.astype(np.int64), a, b), None),
    ("np.where(c.view(np.uint8), a, b)", lambda c, a, b: np.where(c.view(np.uint8), a, b), None),
    ("np.where(c, c, c)", lambda c, a, b: np.where(c, c, c), None),
    ("np.where(c, 1.0, 0.0)", lambda c, a, b: np.where(c, 1.0, 0.0), None),
    ("np.where(c, 0, nan)", lambda c, a, b: np.where(c, 0, float("nan")), None),
    ("np.where(c, a, b.astype(np.float32))", lambda c, a, b: np.where(c, a, b.astype(np.float32)), None),
    ("np.where(c, a.astype(np.float32), b)", lambda c, a, b: np.where(c, a.astype(np.float32), b), None),
    ("np.where(c, a.astype(np.int64), b)", lambda c, a, b: np.where(c, a.astype(np.int64), b), None),
    ("np.where(c, a.astype(np.int64), 0)", lambda c, a, b: np.where(c, a.astype(np.int64), 0), "where_f64"),
    ("np.where(c, -1, b.astype(np.int64))", lambda c, a, b: np.where(c, -1, b.astype(np.int64)), "where_f64"),
    ("np.where(c, 1.5, b.astype(np.int64))", lambda c, a, b: np.where(c, 1.5, b.astype(np.int64)), None),
    ("np.where(c, a.astype(np.int64), b.astype(np.int32))",
     lambda c, a, b: np.where(c, a.astype(np.int64), b.astype(np.int32)), None),
    ("np.where(c, a.astype(np.float32), b.astype(np.float32))",
     lambda c, a, b: np.where(c, a.astype(np.float32), b.astype(np.float32)), "where_f32"),
    ("np.where(c, a.astype(np.float32), 0.5)", lambda c, a, b: np.where(c, a.astype(np.float32), 0.5), "where_f32"),
    ("np.where(c, nan, b.astype(np.float32))",
     lambda c, a, b: np.where(c, float("nan"), b.astype(np.float32)), "where_f32"),
    ("np.where(c, a.astype(np.float32), np.float64(0.5))",
     lambda c, a, b: np.where(c, a.astype(np.float32), np.float64(0.5)), None),
    ("np.where(c, a.astype(np.float32), b.astype(np.float16))",
     lambda c, a, b: np.where(c, a.astype(np.float32), b.astype(np.float16)), None),
    ("np.where(c, a, b.astype('>f8'))", lambda c, a, b: np.where(c, a, b.astype(">f8")), None),
    ("np.where(c, a.astype('>f4'), b.astype('>f4'))",
     lambda c, a, b: np.where(c, a.astype(">f4"), b.astype(">f4")), None),
    ("np.where(c, a.astype('>f4'), 0.5)", lambda c, a, b: np.where(c, a.astype(">f4"), 0.5), None),
)


def where_cases() -> Iterator[Case]:
    """Yield the cases of `np.where(c, a, b)`.

    float64, int64 and float32 pairs are taken, the int64 ones by the float64
    kernel moving bit patterns, and so are arrays of those types beside a
    scalar that keeps the result of the array's type. Everything else, and a
    condition holding a byte other than 0 or 1, is NumPy's.
    """
    yield from _where_value_cases()
    yield from _where_layout_cases()
    for dtype, kernel in _WHERE_KERNELS.items():
        yield from _where_shape_cases(dtype, kernel)
    for n in (0, *LAYOUT_SIZES):
        condition = partial(values, "bool", n, arg=_CONDITION)
        floats = partial(values, "f64", n, arg="a")
        others = partial(values, "f64", n, arg="b")
        for text, call, kernel in _WHERE_SPELLINGS:
            yield Case("where", f"{text} f64 n={n}", partial(_built_each, condition, floats, others), call, kernel)
        for dtype, kernel in _WHERE_KERNELS.items():
            array = partial(values, dtype, n, arg="a")
            for text, scalar, taken in _WHERE_SCALARS[dtype]:
                expect = kernel if taken else None
                yield Case("where", f"np.where(c, a, {text}) {dtype} n={n}",
                           partial(_built_each, condition, array, scalar), _where, expect)
                yield Case("where", f"np.where(c, {text}, b) {dtype} n={n}",
                           partial(_built_each, condition, scalar, array), _where, expect)
        if n:
            for byte in BAD_MASK_BYTES:
                bad = partial(_bad_mask, n, byte)
                # With a scalar the binding checks the condition block by
                # block; this one is clean until its last element.
                late = partial(_late_bad_mask, n, byte)
                for dtype, kernel in _WHERE_KERNELS.items():
                    array = partial(values, dtype, n, arg="a")
                    other = partial(values, dtype, n, arg="b")
                    text, scalar = _WHERE_SHAPE_SCALARS[dtype]
                    given = partial(_given, scalar)
                    yield Case("where", f"np.where(c, a, b) {dtype} n={n} c bytes are {byte}",
                               partial(_built_each, bad, array, other), _where, kernel)
                    yield Case("where", f"np.where(c, a, {text}) {dtype} n={n} c bytes are {byte}",
                               partial(_built_each, bad, array, given), _where, kernel)
                    yield Case("where", f"np.where(c, {text}, b) {dtype} n={n} c bytes are {byte} at the end only",
                               partial(_built_each, late, given, other), _where, kernel)
                    yield Case("where", f"np.where(c, a, b) {dtype} n={n} c bytes are {byte} at the end only",
                               partial(_built_each, late, array, other), _where, kernel)


# ------------------------------------------------------------- accumulate

# Bit patterns of the short float64 cases of the running maximum. NumPy
# computes an accumulation of two elements with its operands the other way
# round from a longer one, which shows only where two elements compare equal
# or are both NaN: two zeros of opposite sign, and two NaNs with different
# payloads. Each pattern is also run with a third element. Under np.fmax the
# binding leaves an array with a negative zero or NaNs of two patterns to
# NumPy, whose answer there depends on its build, so those patterns check
# that guard and the others the kernel.
_POS_ZERO = 0x0000000000000000
_NEG_ZERO = 0x8000000000000000
_QUIET_NAN = 0x7FF8000000000000
_PAYLOAD_NAN = 0xFFF8000000000123
_OTHER_NAN = 0x7FF80000000ABCDE
_ONE = 0x3FF0000000000000
_NEG_INF = 0xFFF0000000000000
# The quiet bit of a float64 NaN, the top bit of the fraction.
_QUIET_BIT = 0x0008000000000000
_SHORT_FLOATS: tuple[tuple[int, ...], ...] = (
    (_POS_ZERO, _NEG_ZERO), (_NEG_ZERO, _POS_ZERO), (_NEG_ZERO, _NEG_ZERO), (_POS_ZERO, _POS_ZERO),
    (_QUIET_NAN, _PAYLOAD_NAN), (_PAYLOAD_NAN, _QUIET_NAN), (_QUIET_NAN, _ONE), (_ONE, _QUIET_NAN),
    (_PAYLOAD_NAN, _NEG_ZERO), (_NEG_INF, _QUIET_NAN), (_ONE, _ONE),
    (_POS_ZERO, _NEG_ZERO, _POS_ZERO), (_NEG_ZERO, _POS_ZERO, _NEG_ZERO), (_NEG_ZERO, _POS_ZERO, _POS_ZERO),
    (_QUIET_NAN, _PAYLOAD_NAN, _OTHER_NAN), (_PAYLOAD_NAN, _NEG_ZERO, _POS_ZERO), (_QUIET_NAN, _ONE, _OTHER_NAN),
)
# The int64 values of the short cases: two or three elements in each order,
# with the extremes of the type.
_INT64_MIN, _INT64_MAX = int(np.iinfo(np.int64).min), int(np.iinfo(np.int64).max)
_SHORT_INTS: tuple[tuple[int, ...], ...] = (
    (5, 3), (3, 5), (5, 5), (_INT64_MIN, _INT64_MAX), (_INT64_MAX, _INT64_MIN), (-1, 0, -1), (_INT64_MAX, -1, 0),
)
# Element count of the case whose only signalling NaN is its last element:
# above the size from which the binding releases the interpreter lock.
ACCUMULATE_LATE_N = 20000


def _maximum_accumulate(x):
    """Return `np.maximum.accumulate(x)`."""
    return np.maximum.accumulate(x)


def _fmax_accumulate(x):
    """Return `np.fmax.accumulate(x)`."""
    return np.fmax.accumulate(x)


def _accumulate_spellings(ufunc: np.ufunc) -> tuple[Spelling, ...]:
    """Return the ways of writing an accumulation with `ufunc`, np.maximum or np.fmax.

    The kernels take a one-dimensional array with `axis` absent, 0 or -1 and
    no `dtype` or `out`, however the arguments are passed. A contiguous array
    of two dimensions is NumPy's, even with the default axis.

    Args:
        ufunc: `np.maximum` or `np.fmax`.

    Returns:
        The spellings, the ones that take a kernel first.
    """
    name = f"np.{ufunc.__name__}.accumulate"
    plain = _maximum_accumulate if ufunc is np.maximum else _fmax_accumulate
    return (
        Spelling(f"{name}(x)", plain, any_shape=False),
        Spelling(f"{name}(x, 0)", lambda x: ufunc.accumulate(x, 0), any_shape=False, sweep_values=False),
        Spelling(f"{name}(x, axis=-1)", lambda x: ufunc.accumulate(x, axis=-1), any_shape=False,
                 sweep_values=False),
        Spelling(f"{name}(array=x)", lambda x: ufunc.accumulate(array=x), any_shape=False, sweep_values=False),
        Spelling(f"{name}(x, 0, None, None)", lambda x: ufunc.accumulate(x, 0, None, None), any_shape=False,
                 sweep_values=False),
        Spelling(f"{name}(x, axis=0, dtype=None, out=None)",
                 lambda x: ufunc.accumulate(x, axis=0, dtype=None, out=None), any_shape=False, sweep_values=False),
        Spelling(f"{name}(x, axis=None)", lambda x: ufunc.accumulate(x, axis=None), NEVER),
        Spelling(f"{name}(x, axis=1)", lambda x: ufunc.accumulate(x, axis=1), NEVER),
        Spelling(f"{name}(x, axis=np.int64(0))", lambda x: ufunc.accumulate(x, axis=np.int64(0)), NEVER),
        Spelling(f"{name}(x, dtype=x.dtype)", lambda x: ufunc.accumulate(x, dtype=np.asarray(x).dtype), NEVER),
        Spelling(f"{name}(x, out=o)",
                 lambda x: ufunc.accumulate(x, out=np.empty(np.shape(x), np.asarray(x).dtype)), NEVER),
    )


# Accumulations through the same hook that no kernel serves.
_OTHER_ACCUMULATIONS = (
    Spelling("np.minimum.accumulate(x)", np.minimum.accumulate, NEVER),
    Spelling("np.add.accumulate(x)", np.add.accumulate, NEVER),
    Spelling("np.fmin.accumulate(x)", np.fmin.accumulate, NEVER),
)


def _from_bits(patterns: tuple[int, ...]) -> np.ndarray:
    """Return a float64 array holding exactly the given bit patterns."""
    return np.array(patterns, np.uint64).view(np.float64)


def _quiet_nans_only(n: int, dtype: str = "f64") -> np.ndarray:
    """Return the array of `unusual_nans` with each signalling NaN replaced.

    It is replaced by the negative quiet NaN with a payload that the array
    already holds, so its NaNs all have that one pattern and the kernel takes
    it.

    Args:
        n: Element count.
        dtype: "f64" or "f32".

    Returns:
        A contiguous array of `dtype`.
    """
    x = unusual_nans(dtype, n)
    unsigned, _, negative = _UNUSUAL_NANS[x.dtype.itemsize]
    bits = x.view(unsigned)
    bits[::_SIGNALLING_EVERY] = negative
    return x


def _cumfmax_takes(x: np.ndarray) -> bool:
    """Say whether the binding gives `np.fmax.accumulate(x)` to cumfmax_f64, or `np.maximum.accumulate(x)` to cummax_f64, for a plain float64 x.

    The two share one guard. It does not take x when x holds a signalling
    NaN, which NumPy answers with a quiet NaN, nor where NumPy's own answer
    depends on its build: when x holds a negative zero (the sign of a zero
    running maximum differs between NumPy's x86-64 and ARM64 builds), or NaNs
    of more than one bit pattern.

    Args:
        x: A one-dimensional contiguous float64 array.

    Returns:
        True when the kernel takes the call.
    """
    bits = np.asarray(x).view(np.uint64)
    nans = bits[np.isnan(x)]
    signalling = bool(np.any((nans & _QUIET_BIT) == 0))
    return not (signalling or np.any(bits == _NEG_ZERO) or np.unique(nans).size > 1)


def _with_cumfmax_expectation(case: Case) -> Case:
    """Return `case`, expecting NumPy instead of cumfmax_f64 or cummax_f64 where the binding leaves its array to NumPy.

    Args:
        case: A case of np.fmax.accumulate or np.maximum.accumulate; only one
            that expects cumfmax_f64 or cummax_f64 is changed, and its array
            is then plain.

    Returns:
        The case with its expectation worked out from its array.
    """
    if case.expect not in ("cumfmax_f64", "cummax_f64"):
        return case
    (x,) = case.make()
    return case if _cumfmax_takes(x) else replace(case, expect=None)


def _with_bits_at(n: int, patterns: tuple[int, ...]) -> np.ndarray:
    """Return random float64 values whose last elements have the given bit patterns.

    Args:
        n: Element count, at least len(patterns).
        patterns: Bit patterns of the last len(patterns) elements.

    Returns:
        A contiguous float64 array.
    """
    x = values("f64", n)
    x.view(np.uint64)[n - len(patterns):] = patterns
    return x


# The two float64 accumulations with a kernel: (text, call, kernel).
_FLOAT_ACCUMULATIONS = (
    ("np.fmax.accumulate(x)", _fmax_accumulate, "cumfmax_f64"),
    ("np.maximum.accumulate(x)", _maximum_accumulate, "cummax_f64"),
)


def _accumulate_guard_cases() -> Iterator[Case]:
    """Yield the cases of the two guards on np.fmax.accumulate and np.maximum.accumulate that keep build-dependent answers with NumPy.

    Each guard is shown taken and not taken: a negative zero anywhere sends
    the call to NumPy and a positive zero does not; NaNs of two patterns send
    it and NaNs of one pattern do not. The last element alone is the one that
    decides, at a size from which the binding releases the interpreter lock.
    """
    n = ACCUMULATE_LATE_N
    for name, call, kernel in _FLOAT_ACCUMULATIONS:
        for text, patterns, takes in (
            ("negative zero last only", (_NEG_ZERO,), False),
            ("positive zero last only", (_POS_ZERO,), True),
            ("zeros of both signs last", (_POS_ZERO, _NEG_ZERO), False),
            ("NaNs of two patterns last", (_QUIET_NAN, _PAYLOAD_NAN), False),
            ("NaNs of one pattern last", (_PAYLOAD_NAN, _PAYLOAD_NAN), True),
        ):
            yield Case("accumulate", f"{name} f64 n={n} x={text}",
                       partial(_made, partial(_with_bits_at, n, patterns)), call, kernel if takes else None)
        for text, patterns, takes in (
            ("all NaN of one pattern", (_PAYLOAD_NAN,) * 9, True),
            ("all NaN of two patterns", (_QUIET_NAN,) * 8 + (_OTHER_NAN,), False),
            ("zeros, all positive", (_POS_ZERO,) * 9, True),
            ("zeros, one negative", (_POS_ZERO,) * 8 + (_NEG_ZERO,), False),
            ("a number, then NaNs of one pattern", (_ONE,) + (_PAYLOAD_NAN,) * 8, True),
            ("a number, then NaNs of two patterns", (_ONE, _QUIET_NAN) + (_PAYLOAD_NAN,) * 7, False),
        ):
            yield Case("accumulate", f"{name} f64 x={text}",
                       partial(_made, partial(_from_bits, patterns)), call, kernel if takes else None)


def _late_signalling_nan(n: int) -> np.ndarray:
    """Return random float64 values whose only signalling NaN is the last element."""
    x = values("f64", n)
    x.view(np.uint64)[-1] = _UNUSUAL_NANS[8][1]
    return x


# --------------------------------------- accumulation along the first axis
#
# np.add, np.multiply, np.maximum and np.fmax accumulated along axis 0 of a
# C-ordered float64 array of two or more dimensions, and x.cumsum(axis=0),
# are taken by loops built into the binding that walk the rows
# (docs/accumulate-rows-design.md). add and multiply hand the rest of a call
# to NumPy at the first block of rows that makes a NaN or raises a
# floating-point flag; maximum and fmax are guarded as cumfmax_f64 is.

# The row loop of each ufunc, by the name its calls are written with.
_ROWS_KERNELS = {
    "np.add.accumulate": "cumsum_rows_f64",
    "np.multiply.accumulate": "cumprod_rows_f64",
    "np.maximum.accumulate": "cummax_rows_f64",
    "np.fmax.accumulate": "cumfmax_rows_f64",
}
# What follows the ufunc's name in the spellings of the one-dimensional sweeps
# that the row loops take on the two-dimensional "rows" layout: the default
# axis, axis 0, and a fresh `out`. `axis=-1` is the second axis there.
_ROWS_SPELLING_TAILS = ("(x)", "(x, 0)", "(array=x)", "(x, 0, None, None)", "(x, axis=0, dtype=None, out=None)",
                        "(x, out=o)")
# The same for the cumsum sweep, whose default flattens: only an axis of 0.
_ROWS_CUMSUM_SPELLINGS = ("np.cumsum(x, axis=0)", "x.cumsum(0)")
# Shapes of the row-loop cases: a single row, a single column, rows shorter
# and longer than the 16,384 bytes the loop takes a block of, a row of exactly
# that, empyrical's window of 253 rows, enough elements to release the
# interpreter lock, many narrow rows, and three dimensions.
ROWS_SHAPES = ((1, 1), (1, 5), (2, 1), (2, 3), (5, 1), (3, 1000), (5, 2048), (4, 2049), (253, 47), (40, 700),
               (3000, 2), (7, 3, 4))
# Shapes the sweep over value classes runs at.
ROWS_VALUE_SHAPES = ((2, 3), (253, 47), (40, 700))
# Shape of the cases that stop part way, and the element made a NaN, an
# overflow or an underflow: in the middle of a column, several blocks in.
ROWS_STOP_SHAPE = (253, 47)
ROWS_STOP_AT = (120, 30)
# np.errstate settings the cases that stop part way run under.
ROWS_ERRSTATES = ("warn", "raise", "ignore")


def _rows_expect(kernel: str, x: np.ndarray, call: Callable[[np.ndarray], object]) -> str | None:
    """Say whether a row loop runs a call to the end, for a plain C-ordered float64 x.

    add and multiply stop, and leave the rest to NumPy, exactly when NumPy's
    own result holds a NaN or NumPy raises under np.errstate(all="raise"):
    the loop computes the same values and reads the same flags. maximum and
    fmax are left to NumPy where cumfmax_f64 is.

    Args:
        kernel: The row loop the call reaches.
        x: The array, as the call receives it.
        call: Makes the call on a copy of x with plain NumPy.

    Returns:
        The kernel, or None.
    """
    if kernel in ("cummax_rows_f64", "cumfmax_rows_f64"):
        return kernel if _cumfmax_takes(x.ravel()) else None
    with np.errstate(all="raise"):
        try:
            result = call(x.copy())
        except FloatingPointError:
            return None
    return None if np.isnan(result).any() else kernel


def _with_rows_expectation(case: Case) -> Case:
    """Return a case of the one-dimensional sweeps, expecting a row loop where it takes the "rows" layout.

    Args:
        case: A case of an accumulation or of cumsum. Only a float64 one on
            the C-ordered two-dimensional layout, written with a spelling the
            row loops take, is changed.

    Returns:
        The case with its expectation worked out from its spelling and array.
    """
    if " f64 " not in case.label or not case.label.endswith("layout=rows"):
        return case
    text = case.label.split(" f64 ")[0]
    kernel = None
    if text in _ROWS_CUMSUM_SPELLINGS:
        kernel = "cumsum_rows_f64"
    for name, rows_kernel in _ROWS_KERNELS.items():
        if text.startswith(name) and text[len(name):] in _ROWS_SPELLING_TAILS:
            kernel = rows_kernel
    if kernel is None:
        return case
    (x,) = case.make()
    return replace(case, expect=_rows_expect(kernel, x, case.call))


def _rows_values(shape: tuple[int, ...], cls: str = judge_cases.RANDOM, position: int = 0) -> np.ndarray:
    """Return judge values of one class as a C-ordered float64 array of `shape`."""
    return values("f64", int(np.prod(shape)), cls, position).reshape(shape)


def _rows_out_pair(shape: tuple[int, ...]) -> tuple:
    """Build random float64 values of `shape` and a separate float64 array of that shape for the result."""
    return (_rows_values(shape), np.zeros(shape))


def _rows_overlapping_out(shape: tuple[int, ...]) -> tuple:
    """Build an array of `shape` and an `out` of its shape one row further on in the same buffer: a partial overlap."""
    cols = int(np.prod(shape[1:]))
    buffer = values("f64", int(np.prod(shape)) + cols)
    return (buffer[:-cols].reshape(shape), buffer[cols:].reshape(shape))


def _rows_readonly_out(shape: tuple[int, ...]) -> tuple:
    """Build an array of `shape` and a read-only `out` of its shape, which NumPy refuses."""
    out = np.zeros(shape)
    out.flags.writeable = False
    return (_rows_values(shape), out)


def _with_element(shape: tuple[int, ...], value: float) -> np.ndarray:
    """Return 1 plus a small random part in `shape`, with `value` at ROWS_STOP_AT.

    The values stay near 1, so that a product or a sum down a column raises
    no flag on its own; the elements put in decide whether the loop stops.
    """
    x = 1.0 + 1e-3 * _rows_values(shape)
    x[ROWS_STOP_AT] = value
    return x


def _in_errstate(setting: str, call: Callable[..., object], *arguments: object) -> object:
    """Make a call with every floating-point error set to `setting`, a value np.errstate takes."""
    with np.errstate(all=setting):
        return call(*arguments)


# The calls of the row-loop cases, each with the operation it is counted
# under, its text, the call, and the row loop that takes it. Each takes the
# array alone.
_ROWS_CALLS: tuple[tuple[str, str, Callable[[np.ndarray], object], str], ...] = (
    ("accumulate", "np.add.accumulate(x)", np.add.accumulate, "cumsum_rows_f64"),
    ("accumulate", "np.add.accumulate(x, axis=0)", lambda x: np.add.accumulate(x, axis=0), "cumsum_rows_f64"),
    ("accumulate", "np.cumulative_sum(x, axis=0)", lambda x: np.cumulative_sum(x, axis=0), "cumsum_rows_f64"),
    ("cumsum", "x.cumsum(axis=0)", lambda x: x.cumsum(axis=0), "cumsum_rows_f64"),
    ("cumsum", "np.cumsum(x, axis=0)", lambda x: np.cumsum(x, axis=0), "cumsum_rows_f64"),
    ("cumsum", "x.cumsum(-x.ndim)", lambda x: x.cumsum(-x.ndim), "cumsum_rows_f64"),
    ("cumsum", "x.cumsum(0, None, None)", lambda x: x.cumsum(0, None, None), "cumsum_rows_f64"),
    ("cumsum", "np.nancumsum(x, axis=0)", lambda x: np.nancumsum(x, axis=0), "cumsum_rows_f64"),
    ("cumsum", "x.cumsum(axis=0, out=x)", lambda x: x.cumsum(axis=0, out=x), "cumsum_rows_f64"),
    ("accumulate", "x.cumprod(axis=0)", lambda x: x.cumprod(axis=0), "cumprod_rows_f64"),
    ("accumulate", "np.cumprod(x, axis=0)", lambda x: np.cumprod(x, axis=0), "cumprod_rows_f64"),
    ("accumulate", "np.multiply.accumulate(x, 0, None)", lambda x: np.multiply.accumulate(x, 0, None),
     "cumprod_rows_f64"),
    ("accumulate", "np.cumulative_prod(x, axis=0)", lambda x: np.cumulative_prod(x, axis=0), "cumprod_rows_f64"),
    ("accumulate", "x.cumprod(axis=0, out=x)", lambda x: x.cumprod(axis=0, out=x), "cumprod_rows_f64"),
    ("accumulate", "np.multiply.accumulate(x, out=x)", lambda x: np.multiply.accumulate(x, out=x),
     "cumprod_rows_f64"),
    ("accumulate", "np.maximum.accumulate(x)", np.maximum.accumulate, "cummax_rows_f64"),
    ("accumulate", "np.maximum.accumulate(x, axis=-x.ndim)", lambda x: np.maximum.accumulate(x, axis=-x.ndim),
     "cummax_rows_f64"),
    ("accumulate", "np.maximum.accumulate(x, out=x)", lambda x: np.maximum.accumulate(x, out=x), "cummax_rows_f64"),
    ("accumulate", "np.fmax.accumulate(x, axis=0)", lambda x: np.fmax.accumulate(x, axis=0), "cumfmax_rows_f64"),
    ("accumulate", "np.fmax.accumulate(x, 0, out=x)", lambda x: np.fmax.accumulate(x, 0, out=x),
     "cumfmax_rows_f64"),
)
# The same calls with a separate `out`, taking (x, out).
_ROWS_OUT_CALLS: tuple[tuple[str, str, Callable[..., object], str], ...] = (
    ("cumsum", "x.cumsum(axis=0, out=o)", lambda x, o: x.cumsum(axis=0, out=o), "cumsum_rows_f64"),
    ("accumulate", "np.add.accumulate(x, out=o)", lambda x, o: np.add.accumulate(x, out=o), "cumsum_rows_f64"),
    ("accumulate", "x.cumprod(axis=0, out=o)", lambda x, o: x.cumprod(axis=0, out=o), "cumprod_rows_f64"),
    ("accumulate", "np.maximum.accumulate(x, 0, None, o)", lambda x, o: np.maximum.accumulate(x, 0, None, o),
     "cummax_rows_f64"),
    ("accumulate", "np.fmax.accumulate(x, out=o)", lambda x, o: np.fmax.accumulate(x, out=o), "cumfmax_rows_f64"),
)
# A float32 signalling NaN: the contents of an `out` NumPy casts, which makes
# it warn "invalid value encountered in cast" on every platform.
_SIGNALLING_F32 = 0x7FA00000
# Calls on a C-ordered float64 matrix that the row loops leave to NumPy, with
# the operation each is counted under.
_ROWS_LEFT_CALLS: tuple[tuple[str, str, Callable[[np.ndarray], object]], ...] = (
    ("accumulate", "np.add.accumulate(x, axis=1)", lambda x: np.add.accumulate(x, axis=1)),
    ("accumulate", "np.multiply.accumulate(x, axis=-1)", lambda x: np.multiply.accumulate(x, axis=-1)),
    ("accumulate", "np.maximum.accumulate(x, axis=np.int64(0))", lambda x: np.maximum.accumulate(x, axis=np.int64(0))),
    ("accumulate", "np.fmax.accumulate(x, dtype=np.float64)", lambda x: np.fmax.accumulate(x, dtype=np.float64)),
    ("accumulate", "np.minimum.accumulate(x)", np.minimum.accumulate),
    ("accumulate", "np.subtract.accumulate(x)", np.subtract.accumulate),
    # Each `out` is zeros, not np.empty: with an `out` of another element
    # type NumPy casts what `out` held, and leftover memory that reads as a
    # signalling NaN makes it warn "invalid value encountered in cast", or
    # not, depending on what the allocator hands back.
    ("accumulate", "x.cumprod(axis=0, out=(o,))", lambda x: x.cumprod(axis=0, out=(np.zeros_like(x),))),
    ("accumulate", "x.cumprod(axis=0, out=float32)", lambda x: x.cumprod(axis=0, out=np.zeros(x.shape, np.float32))),
    ("accumulate", "x.cumprod(axis=0, out=float32 of signalling NaNs)",
     lambda x: x.cumprod(axis=0, out=np.full(x.shape, _SIGNALLING_F32, np.uint32).view(np.float32))),
    ("accumulate", "x.cumprod(axis=0, out=fortran)",
     lambda x: x.cumprod(axis=0, out=np.zeros(x.shape, order="F"))),
    ("cumsum", "x.cumsum()", lambda x: x.cumsum()),
    ("cumsum", "x.cumsum(axis=1)", lambda x: x.cumsum(axis=1)),
    ("cumsum", "x.cumsum(axis=0, dtype=np.float64)", lambda x: x.cumsum(axis=0, dtype=np.float64)),
)
# Layouts of the matrix that the row loops leave to NumPy: another order, a
# view with a step, another element type and another byte order. Each builds
# from a C-ordered float64 matrix.
_ROWS_LEFT_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], np.ndarray]], ...] = (
    ("fortran", np.asfortranarray),
    ("every second column", lambda m: np.repeat(m, 2, axis=-1)[..., ::2]),
    ("float32", lambda m: m.astype(np.float32)),
    ("int64", lambda m: (m * 10).astype(np.int64)),
    ("byteswapped", lambda m: m.astype(m.dtype.newbyteorder())),
    ("subclass", lambda m: m.copy().view(_Subclass)),
)


def _rows_layout_cases() -> Iterator[Case]:
    """Yield the row loops' cases over shapes, spellings, outputs and layouts."""
    for shape, (operation, text, call, kernel) in itertools.product(ROWS_SHAPES, _ROWS_CALLS):
        maker = partial(_rows_values, shape)
        yield Case(operation, f"{text} f64 shape={shape}", partial(_made, maker), call,
                   _rows_expect(kernel, maker(), call))
    for shape, (operation, text, call, kernel) in itertools.product(ROWS_SHAPES, _ROWS_OUT_CALLS):
        expect = _rows_expect(kernel, _rows_values(shape), lambda x, call=call: call(x, np.zeros_like(x)))
        yield Case(operation, f"{text} f64 shape={shape}", partial(_rows_out_pair, shape), call, expect)
    for shape in ((2, 3), (253, 47)):
        for operation, text, call, _ in _ROWS_OUT_CALLS:
            yield Case(operation, f"{text} f64 shape={shape} out overlaps x by all but a row",
                       partial(_rows_overlapping_out, shape), call, None)
            yield Case(operation, f"{text} f64 shape={shape} out read-only", partial(_rows_readonly_out, shape),
                       call, None)
        for operation, text, call in _ROWS_LEFT_CALLS:
            yield Case(operation, f"{text} f64 shape={shape}", partial(_made, partial(_rows_values, shape)), call, None)
        for (operation, text, call, _), (layout, build) in itertools.product(_ROWS_CALLS, _ROWS_LEFT_LAYOUTS):
            # np.nancumsum copies its array first, into a layout NumPy chooses.
            expect = ANY if text.startswith("np.nancumsum") else None
            yield Case(operation, f"{text} shape={shape} layout={layout}",
                       partial(_made, lambda shape=shape, build=build: build(_rows_values(shape))), call, expect)
        for operation, text, call, _ in _ROWS_CALLS:
            maker = partial(_rows_values, shape)
            readonly = partial(_made, lambda maker=maker: _readonly(maker()))
            # A read-only array is taken unless the call writes into it.
            expect = None if "out=x" in text else _ROWS_CALLS_KERNEL[text]
            yield Case(operation, f"{text} f64 shape={shape} layout=readonly", readonly, call, expect)
    # Zero rows and zero columns are NumPy's.
    for shape, (operation, text, call, _) in itertools.product(((0, 3), (3, 0), (0, 2, 2)), _ROWS_CALLS):
        yield Case(operation, f"{text} f64 shape={shape}", partial(_made, partial(np.zeros, shape)), call, None)


# The row loop of each call of _ROWS_CALLS, by its text.
_ROWS_CALLS_KERNEL = {text: kernel for _, text, _, kernel in _ROWS_CALLS}


def _rows_value_cases() -> Iterator[Case]:
    """Yield the row loops' cases over every value class of the judge, and the guards of maximum and fmax."""
    for shape, (operation, text, call, kernel) in itertools.product(ROWS_VALUE_SHAPES, _ROWS_CALLS):
        n = int(np.prod(shape))
        plain, positional = judge_cases.classes("f64")
        classes = [(cls, 0) for cls in plain] + [(cls, p) for cls in positional for p in sorted({0, n // 2, n - 1})]
        for cls, position in classes:
            maker = partial(_rows_values, shape, cls, position)
            yield Case(operation, f"{text} f64 shape={shape} x={cls}@{position}", partial(_made, maker), call,
                       _rows_expect(kernel, maker(), call))
    for operation, text, call, kernel in _ROWS_CALLS:
        if kernel not in ("cummax_rows_f64", "cumfmax_rows_f64"):
            continue
        for label, value in (("negative zero", -0.0), ("positive zero", 0.0), ("NaN of another pattern",
                                                                                 _from_bits((_PAYLOAD_NAN,))[0])):
            def make(value=value) -> tuple:
                """Build a matrix with NaNs of one pattern, and `value` at ROWS_STOP_AT."""
                x = _rows_values(ROWS_STOP_SHAPE, "nan_some")
                x[ROWS_STOP_AT] = value
                return (x,)
            yield Case(operation, f"{text} f64 shape={ROWS_STOP_SHAPE} x=nan_some, {label} at {ROWS_STOP_AT}", make,
                       call, _rows_expect(kernel, make()[0], call))
        yield Case(operation, f"{text} f64 shape={ROWS_STOP_SHAPE} x=nan_some invalid flag after",
                   partial(_made, partial(_rows_values, ROWS_STOP_SHAPE, "nan_some")),
                   partial(_invalid_flag_after, call), kernel)


def _rows_stop_cases() -> Iterator[Case]:
    """Yield the cases where np.add or np.multiply's row loop hands the rest of the call to NumPy part way.

    A NaN, an overflow, an underflow, an infinity times zero or infinities of
    both signs in the middle of a column, under each np.errstate setting, in
    place and not: the result, the warnings or the error, and the array
    afterwards must be NumPy's. (np.nancumsum replaces the NaN first, and
    its loop runs to the end.)
    """
    # The element at ROWS_STOP_AT, the one below it, and the ufuncs whose
    # loop each pair stops.
    triggers = (
        ("NaN", np.nan, 1.0, ("add", "multiply")),
        ("overflow", 1e308, 1e308, ("add", "multiply")),
        ("underflow", 1e-300, 1e-300, ("multiply",)),
        ("infinity then zero", np.inf, 0.0, ("multiply",)),
        ("infinities of both signs", -np.inf, np.inf, ("add",)),
    )
    below = (ROWS_STOP_AT[0] + 1, ROWS_STOP_AT[1])
    for label, value, next_value, ufuncs in triggers:
        def make(value=value, next_value=next_value) -> tuple:
            """Build a matrix near 1 with the trigger at ROWS_STOP_AT and `next_value` below it."""
            x = _with_element(ROWS_STOP_SHAPE, value)
            x[below] = next_value
            return (x,)
        for (operation, text, call, kernel), setting in itertools.product(_ROWS_CALLS, ROWS_ERRSTATES):
            ufunc = {"cumsum_rows_f64": "add", "cumprod_rows_f64": "multiply"}.get(kernel)
            if ufunc not in ufuncs:
                continue
            yield Case(operation, f"np.errstate(all={setting!r}) {text} f64 shape={ROWS_STOP_SHAPE} x={label}", make,
                       partial(_in_errstate, setting, call), _rows_expect(kernel, make()[0], call))


def rows_accumulate_cases() -> Iterator[Case]:
    """Yield every case of the row loops, of both operations they are counted under."""
    yield from _rows_layout_cases()
    yield from _rows_value_cases()
    yield from _rows_stop_cases()


def accumulate_cases() -> Iterator[Case]:
    """Yield the cases of `np.maximum.accumulate` and `np.fmax.accumulate`, and of the row loops.

    Both ufuncs take cummax_i64 on int64. On float64 np.fmax takes
    cumfmax_f64 and np.maximum cummax_f64, unless the array holds a
    signalling NaN, a negative zero or NaNs of more than one pattern
    (`_cumfmax_takes`). On a C-ordered float64 matrix along its first axis
    the row loops take np.maximum, np.fmax, np.add and np.multiply. Other
    ufuncs' accumulations pass through the hook uncounted.
    """
    for case in unary_cases("accumulate", {"i64": "cummax_i64", "f64": "cummax_f64"}, ("f32", "i32", "u64"),
                            (*_accumulate_spellings(np.maximum), *_OTHER_ACCUMULATIONS), empty_takes=False):
        yield _with_rows_expectation(_with_cumfmax_expectation(case))
    for case in unary_cases("accumulate", {"i64": "cummax_i64", "f64": "cumfmax_f64"}, ("f32", "i32", "u64"),
                            _accumulate_spellings(np.fmax), empty_takes=False):
        yield _with_rows_expectation(_with_cumfmax_expectation(case))
    yield from (case for case in rows_accumulate_cases() if case.operation == "accumulate")
    for patterns in _SHORT_FLOATS:
        text = " ".join(f"{p:#x}" for p in patterns)
        for name, call, kernel in _FLOAT_ACCUMULATIONS:
            expect = kernel if _cumfmax_takes(_from_bits(patterns)) else None
            yield Case("accumulate", f"{name} f64 x=[{text}]", partial(_made, partial(_from_bits, patterns)), call,
                       expect)
    for numbers in _SHORT_INTS:
        for text, call in (("np.maximum.accumulate(x)", _maximum_accumulate), ("np.fmax.accumulate(x)", _fmax_accumulate)):
            yield Case("accumulate", f"{text} i64 x={list(numbers)}",
                       partial(_made, partial(np.array, numbers, np.int64)), call, "cummax_i64")
    for name, call, kernel in _FLOAT_ACCUMULATIONS:
        # A signalling NaN is NumPy's: np.fmax answers it with a quiet NaN
        # where the kernel would skip it, and which NaN np.maximum gives
        # depends on NumPy's build.
        for n in VALUE_SIZES:
            yield Case("accumulate", f"{name} f64 n={n} x=signalling and negative NaNs",
                       partial(_made, partial(unusual_nans, "f64", n)), call, None)
            yield Case("accumulate", f"{name} f64 n={n} x=negative NaNs with a payload",
                       partial(_made, partial(_quiet_nans_only, n)), call, kernel)
        yield Case("accumulate", f"{name} f64 n={ACCUMULATE_LATE_N} x=signalling NaN last only",
                   partial(_made, partial(_late_signalling_nan, ACCUMULATE_LATE_N)), call, None)
        # A kernel's vmaxpd sets the invalid flag for a NaN; NumPy's loop leaves it clear.
        for n in FEW_SIZES:
            yield Case("accumulate", f"{name} f64 n={n} x=nan_some invalid flag after",
                       partial(_made, partial(values, "f64", n, "nan_some")),
                       partial(_invalid_flag_after, call), kernel)
    yield from _accumulate_guard_cases()


# ------------------------------------------------- floating-point status flags

# The C library, whose fenv functions read and clear the processor's
# floating-point status flags. Found by name, so that it is glibc's libm on
# Linux and libSystem's on macOS.
_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
# The invalid-operation flag of fenv.h. Its value is 1 both on x86-64 Linux and
# on ARM64 macOS.
_FE_INVALID = 1


def _invalid_flag_after(call: Callable[..., object], *arguments: object) -> tuple:
    """Make a call with the invalid-operation flag cleared, and say whether the call left it set.

    NumPy clears the flag after its own loops, so a caller that reads the
    flags afterwards, as C code beside NumPy can, finds it clear. A kernel
    whose instructions set it for a NaN operand must leave it clear too.

    Args:
        call: Makes the call on the arguments.
        arguments: The call's arguments.

    Returns:
        (the call's result, whether the invalid flag was set afterwards).
    """
    _LIBM.feclearexcept(_FE_INVALID)
    result = call(*arguments)
    return result, bool(_LIBM.fetestexcept(_FE_INVALID))


# The inexact flag of fenv.h, and all of its flags: their values differ
# between ARM64 macOS and x86-64 Linux.
_FE_INEXACT = 0x10 if ON_ARM64 else 0x20
_FE_ALL_EXCEPT = 0x9F if ON_ARM64 else 0x3D


def _float_flags_after(call: Callable[..., object], *arguments: object) -> tuple:
    """Make a call with the invalid and inexact flags raised, and return the flags it left.

    NumPy's float sum clears the flags it reports (invalid, divide by zero,
    overflow, underflow) and leaves the inexact flag, which its additions
    set when one of them rounds. A kernel must leave the same flags.

    Args:
        call: Makes the call on the arguments.
        arguments: The call's arguments.

    Returns:
        (the call's result, every flag of fenv.h set afterwards).
    """
    _LIBM.feclearexcept(_FE_ALL_EXCEPT)
    _LIBM.feraiseexcept(_FE_INVALID | _FE_INEXACT)
    result = call(*arguments)
    flags = _LIBM.fetestexcept(_FE_ALL_EXCEPT)
    _LIBM.feclearexcept(_FE_ALL_EXCEPT)
    return result, flags


# ---------------------------------------------------------------- reduceat

# The reduceat kernels: (ufunc, element type) -> kernel. np.fmax.reduceat on
# float64 has the most cases, and the others the same sweeps over values and
# layouts with their expectations worked out.
_REDUCEAT_KERNELS: dict[tuple[np.ufunc, str], str] = {
    (np.fmax, "f64"): "fmax_reduce_f64",
    (np.fmin, "f64"): "fmin_reduce_f64",
    (np.maximum, "f64"): "maximum_reduce_f64",
    (np.minimum, "f64"): "minimum_reduce_f64",
    (np.fmax, "f32"): "fmax_reduce_f32",
    (np.fmin, "f32"): "fmin_reduce_f32",
}
# The spec name of a float element type, by NumPy dtype.
_FLOAT_NAMES = {np.dtype(np.float64): "f64", np.dtype(np.float32): "f32"}
# Per float size in bytes: the unsigned type of the same width, the sign bit,
# the magnitude mask, the pattern of infinity, and the quiet bit of a NaN.
_FLOAT_BITS = {
    8: (np.uint64, 0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000, 0x0008000000000000),
    4: (np.uint32, 0x80000000, 0x7FFFFFFF, 0x7F800000, 0x00400000),
}
# Bit patterns of the arrays built to hit the reduceat guards, per float size
# in bytes: +0.0, -0.0, -1.0, 2.0, 1.0, a quiet NaN, a negative quiet NaN
# with a payload.
_GUARD_BITS = {
    8: (_POS_ZERO, _NEG_ZERO, 0xBFF0000000000000, 0x4000000000000000, _ONE, _QUIET_NAN, _PAYLOAD_NAN),
    4: (0x00000000, 0x80000000, 0xBF800000, 0x40000000, 0x3F800000, 0x7FC00000, 0xFFC00123),
}

# Run lengths of the regular starts of np.fmax.reduceat: runs of one element,
# which the binding copies, the shortest runs the kernel is called for, the
# length it was timed for, and a long one.
_REDUCEAT_RUNS = (1, 2, 3, 16, 100)
# Run length of the starts in the sweep over every value class, the layouts
# and the spellings.
_REDUCEAT_RUN = 16
# One start in this many, on average, in the irregular starts.
_REDUCEAT_SPARSE = 8
# Every how many elements the starts with one repeated start are placed.
_REDUCEAT_REPEAT_STEP = 3
# Element count of the arrays built to hit the binding's guards: ten groups
# of four.
_REDUCEAT_GUARD_N = 40
# Expectation of a reduceat case that `_reduceat_expect` works out.
_WORKED_OUT = "worked out"
# The two-dimensional layout, whose rows the default axis reduces.
_ROWS = next(variant for variant in VARIANTS if variant.name == "rows")


def _early_signalling_nan(n: int) -> np.ndarray:
    """Return random float64 values whose only signalling NaN is the first element."""
    x = values("f64", n)
    x.view(np.uint64)[0] = _UNUSUAL_NANS[8][1]
    return x


def _fmax_reduceat(x, starts):
    """Return `np.fmax.reduceat(x, starts)`."""
    return np.fmax.reduceat(x, starts)


def _regular_starts(run: int, n: int) -> np.ndarray:
    """Return the int64 starts of runs of `run` elements over `n`, from 0."""
    return np.arange(0, n, run, dtype=np.int64)


def _irregular_starts(n: int) -> np.ndarray:
    """Return increasing int64 starts at random positions of `n` elements, not always including 0."""
    rng = np.random.default_rng([SEED, n])
    return np.unique(rng.integers(0, n, max(1, n // _REDUCEAT_SPARSE))).astype(np.int64)


def _repeated_starts(n: int) -> np.ndarray:
    """Return regular int64 starts with the middle one given twice, so that the first of the two is one element."""
    starts = _regular_starts(_REDUCEAT_REPEAT_STEP, n)
    middle = len(starts) // 2
    return np.insert(starts, middle, starts[middle])


def _decreasing_starts(n: int) -> np.ndarray:
    """Return int64 starts that go back twice, so that two runs are one element each."""
    return np.array([0, n // 2, n // 4, 3 * n // 4, n - 1], np.int64)


def _last_start(n: int) -> np.ndarray:
    """Return the regular starts with n - 1 added as the last: a last run of one element."""
    return np.append(_regular_starts(_REDUCEAT_RUN, n), np.int64(n - 1))


def _fixed_starts(starts: tuple[int, ...]) -> np.ndarray:
    """Return the given starts as an int64 array."""
    return np.array(starts, np.int64)


# The starts that are in range for any n of at least one: (text, maker of n).
_REDUCEAT_STARTS: tuple[tuple[str, Callable[[int], object]], ...] = (
    *((f"runs of {run}", partial(_regular_starts, run)) for run in _REDUCEAT_RUNS),
    ("irregular", _irregular_starts),
    ("[0]", lambda n: _fixed_starts((0,))),
    ("[n // 2]", lambda n: _fixed_starts((n // 2,))),
    ("one repeated", _repeated_starts),
    ("decreasing", _decreasing_starts),
    ("last n - 1", _last_start),
)

# Starts that the binding leaves to NumPy whatever the array: out of range
# (NumPy raises IndexError), empty, indices of another type, which NumPy
# converts, and a list.
_REDUCEAT_FOREIGN_STARTS: tuple[tuple[str, Callable[[int], object]], ...] = (
    ("[0, n]", lambda n: _fixed_starts((0, n))),
    ("[0, -1]", lambda n: _fixed_starts((0, -1))),
    ("[n]", lambda n: _fixed_starts((n,))),
    ("empty", lambda n: np.empty(0, np.int64)),
    ("int32", lambda n: _regular_starts(_REDUCEAT_RUN, n).astype(np.int32)),
    ("list", lambda n: _regular_starts(_REDUCEAT_RUN, n).tolist()),
)


def _reduceat_takes(x: np.ndarray, starts: np.ndarray, ufunc: np.ufunc = np.fmax) -> bool:
    """Say whether the binding takes `ufunc.reduceat(x, starts)` for a plain float x and int64 starts.

    It is the binding's rule written again in NumPy, so that the sweep over
    the value classes checks both ways of every guard: no index outside
    [0, n); not runs longer than REDUCEAT_MAX_MEAN_RUN on average above
    REDUCEAT_ANY_RUN_MAX_N elements, each architecture's own; no signalling NaN; and the call is left to NumPy when the array
    holds a negative zero and a result is a zero, or holds NaNs of more than
    one bit pattern and a result is a NaN; and, on x86-64, when the array of
    np.maximum or np.minimum holds a NaN of any kind. The rule is otherwise
    the same for every ufunc and element type with a kernel.

    Args:
        x: The array, contiguous float64 or float32, one-dimensional.
        starts: The starts, contiguous int64, one-dimensional.
        ufunc: np.fmax, np.fmin, np.maximum or np.minimum.

    Returns:
        True when the kernel must take the call.
    """
    n = len(x)
    if n == 0 or len(starts) == 0 or starts.min() < 0 or starts.max() >= n:
        return False
    # Long runs of a large array are NumPy's on x86-64 (reduceat_runs_too_long).
    if REDUCEAT_ANY_RUN_MAX_N is not None and n > REDUCEAT_ANY_RUN_MAX_N and n // len(starts) > REDUCEAT_MAX_MEAN_RUN:
        return False
    unsigned, sign, magnitude, infinity, quiet = _FLOAT_BITS[x.dtype.itemsize]
    bits = x.view(unsigned)
    nan = (bits & unsigned(magnitude)) > unsigned(infinity)
    if (nan & ((bits & unsigned(quiet)) == 0)).any():
        return False
    # On x86-64 NumPy's np.maximum and np.minimum give a NaN of their own, so
    # their call is left to NumPy there at the first NaN the binding reads,
    # and every element is read (reduceat_declines_nan).
    if platform.machine() in X86_64_MACHINES and ufunc in (np.maximum, np.minimum) and nan.any():
        return False
    # The values of the results do not depend on which bits a run returns,
    # so NumPy's own call says which are zeros and NaNs.
    result = ufunc.reduceat(x, starts)
    if (bits == unsigned(sign)).any() and (result == 0).any():
        return False
    return not (len(np.unique(bits[nan])) > 1 and np.isnan(result).any())


def _reduceat_expect(x_maker: Callable[[], np.ndarray], starts_maker: Callable[[], np.ndarray],
                     ufunc: np.ufunc = np.fmax) -> str | None:
    """Return the kernel for a plain call of `ufunc.reduceat` built by the two makers, or None when the call is NumPy's.

    Args:
        x_maker: Builds the array, plain and one-dimensional.
        starts_maker: Builds the starts, plain int64.
        ufunc: np.fmax, np.fmin, np.maximum or np.minimum.

    Returns:
        The kernel name, or None.
    """
    x = x_maker()
    kernel = _REDUCEAT_KERNELS.get((ufunc, _FLOAT_NAMES.get(x.dtype, "")))
    return kernel if kernel is not None and _reduceat_takes(x, starts_maker(), ufunc) else None


def _reduceat_case(label: str, x_maker: Callable[[], object], starts_maker: Callable[[], object],
                   call: Callable | None = None, expect: str | None = _WORKED_OUT,
                   ufunc: np.ufunc = np.fmax) -> Case:
    """Build one reduceat case.

    Args:
        label: What the case is, after the call's text.
        x_maker: Builds the array.
        starts_maker: Builds the starts.
        call: Makes the call on the array and the starts; None for
            `ufunc.reduceat` itself.
        expect: The expectation. _WORKED_OUT, the default, has
            `_reduceat_expect` work it out for a plain call.
        ufunc: The ufunc whose reduceat the case calls.

    Returns:
        The case.
    """
    if expect == _WORKED_OUT:
        expect = _reduceat_expect(x_maker, starts_maker, ufunc)
    return Case("reduceat", label, partial(_built_each, x_maker, starts_maker), call or ufunc.reduceat, expect)


def _float_bits(*patterns: int) -> Callable[[], np.ndarray]:
    """Return a maker of the float64 array holding exactly the given bit patterns."""
    return partial(_from_bits, tuple(patterns))


def _from_bits_f32(patterns: tuple[int, ...]) -> np.ndarray:
    """Return a float32 array holding exactly the given bit patterns."""
    return np.array(patterns, np.uint32).view(np.float32)


def _sibling_guard_cases(ufunc: np.ufunc, dtype: str) -> Iterator[Case]:
    """Yield the guard cases of a reduceat kernel other than np.fmax's on float64, each worked out.

    The arrays are groups of four, as for np.fmax on float64, chosen so that
    for the maximum and for the minimum some run's result is and is not a
    zero beside a negative zero, and a NaN among NaNs of two patterns; with
    runs of four and runs of one. Then signalling NaNs and NaNs of one
    unusual pattern at every size.

    Args:
        ufunc: np.fmax, np.fmin, np.maximum or np.minimum.
        dtype: "f64" or "f32".
    """
    size = np.dtype(np.float64 if dtype == "f64" else np.float32).itemsize
    pos, neg, minus_one, two, one, quiet, payload = _GUARD_BITS[size]
    from_bits = _from_bits if size == 8 else _from_bits_f32
    groups = _REDUCEAT_GUARD_N // 4
    name = f"np.{ufunc.__name__}.reduceat(x, s) {dtype}"
    arrays = (
        ("zeros of both signs and -1", (neg, pos, minus_one, neg)),
        ("zeros of both signs and 2", (neg, pos, two, neg)),
        ("a negative zero, -1 and 2", (neg, pos, minus_one, two)),
        ("positive zeros", (pos, minus_one, pos, two)),
        ("all NaN of two patterns", (quiet, payload, quiet, payload)),
        ("all NaN of one pattern", (payload,) * 4),
        ("NaNs of two patterns and numbers", (quiet, payload, one, two)),
        ("NaNs of one pattern and numbers", (payload, one, payload, two)),
    )
    for text, group in arrays:
        maker = partial(from_bits, group * groups)
        for runs in (4, 1):
            yield _reduceat_case(f"{name} x={text} s=runs of {runs}", maker,
                                 partial(_regular_starts, runs, _REDUCEAT_GUARD_N), ufunc=ufunc)
    for n in VALUE_SIZES:
        regular = partial(_regular_starts, _REDUCEAT_RUN, n)
        # A 1-element run copies x[0] verbatim (matching NumPy) without calling
        # the kernel; runs of 2+ elements decline inside the kernel on sNaN.
        yield _reduceat_case(f"{name} n={n} x=signalling and negative NaNs s=runs of 16",
                             partial(unusual_nans, dtype, n), regular, expect=ANY if n == 1 else None, ufunc=ufunc)
        yield _reduceat_case(f"{name} n={n} x=negative NaNs with a payload s=runs of 16",
                             partial(_quiet_nans_only, n, dtype), regular, ufunc=ufunc)
    if dtype == "f64":
        late = partial(_late_signalling_nan, ACCUMULATE_LATE_N)
        yield _reduceat_case(f"{name} n={ACCUMULATE_LATE_N} x=signalling NaN last only", late,
                             partial(_regular_starts, _REDUCEAT_RUN, ACCUMULATE_LATE_N), expect=None, ufunc=ufunc)


def _reduceat_guard_cases() -> Iterator[Case]:
    """Yield the cases built to hit the guards, each with its expectation stated, not worked out.

    The array is ten groups of four: a negative zero, a positive zero and
    negative values, or NaNs of two patterns, with the runs placed so that a
    run's result is or is not the ambiguous value.
    """
    groups = _REDUCEAT_GUARD_N // 4
    minus_one, two = 0xBFF0000000000000, 0x4000000000000000
    both_zeros = _float_bits(*(_NEG_ZERO, _POS_ZERO, minus_one, _NEG_ZERO) * groups)
    starts_of_four = partial(_regular_starts, 4, _REDUCEAT_GUARD_N)
    yield _reduceat_case("np.fmax.reduceat(x, s) zeros of both signs, a zero result", both_zeros, starts_of_four,
                         expect=None)
    # A negative zero that no result is: every run of four ends at a 2.0.
    zeros_then_two = _float_bits(*(_NEG_ZERO, _POS_ZERO, minus_one, two) * groups)
    yield _reduceat_case("np.fmax.reduceat(x, s) a negative zero, no zero result", zeros_then_two, starts_of_four,
                         expect="fmax_reduce_f64")
    # Positive zeros only: a zero result with no negative zero stays with the kernel.
    positive_zeros = _float_bits(*(_POS_ZERO, minus_one, _POS_ZERO, minus_one) * groups)
    yield _reduceat_case("np.fmax.reduceat(x, s) positive zeros, a zero result", positive_zeros, starts_of_four,
                         expect="fmax_reduce_f64")
    two_nans = _float_bits(*(_QUIET_NAN, _PAYLOAD_NAN, _QUIET_NAN, _PAYLOAD_NAN) * groups)
    yield _reduceat_case("np.fmax.reduceat(x, s) all NaN of two patterns", two_nans, starts_of_four, expect=None)
    one_nan = _float_bits(*(_PAYLOAD_NAN,) * _REDUCEAT_GUARD_N)
    yield _reduceat_case("np.fmax.reduceat(x, s) all NaN of one pattern", one_nan, starts_of_four,
                         expect="fmax_reduce_f64")
    # NaNs of two patterns, none a result: every run of four holds a number.
    nans_and_one = _float_bits(*(_QUIET_NAN, _PAYLOAD_NAN, _ONE, _OTHER_NAN) * groups)
    yield _reduceat_case("np.fmax.reduceat(x, s) NaNs of three patterns, no NaN result", nans_and_one,
                         starts_of_four, expect="fmax_reduce_f64")
    # The same array with runs of one element: a result is a NaN.
    yield _reduceat_case("np.fmax.reduceat(x, s) NaNs of three patterns, runs of 1", nans_and_one,
                         partial(_regular_starts, 1, _REDUCEAT_GUARD_N), expect=None)
    for n in VALUE_SIZES:
        regular = partial(_regular_starts, _REDUCEAT_RUN, n)
        yield _reduceat_case(f"np.fmax.reduceat(x, s) n={n} x=signalling and negative NaNs s=runs of 16",
                             partial(unusual_nans, "f64", n), regular, expect=ANY if n == 1 else None)
        yield _reduceat_case(f"np.fmax.reduceat(x, s) n={n} x=negative NaNs with a payload s=runs of 16",
                             partial(_quiet_nans_only, n), regular)
    # On x86-64 long runs (above 16,384 / 512) go to NumPy. On ARM64 every run
    # length is taken and signalling NaNs are checked per multi-element run:
    # s=[n // 2] never reads x[0], and s=decreasing copies the 1-element run
    # [n - 1] verbatim (as NumPy does), so both take fmax_reduce_f64 on ARM64;
    # the regular runs include x[n - 1] in the last 16-element run, which
    # declines inside the kernel on both architectures.
    long_ok = "fmax_reduce_f64" if ON_ARM64 else None
    yield _reduceat_case(f"np.fmax.reduceat(x, s) n={ACCUMULATE_LATE_N} x=signalling NaN first s=[n // 2]",
                         partial(_early_signalling_nan, ACCUMULATE_LATE_N),
                         partial(_fixed_starts, (ACCUMULATE_LATE_N // 2,)), expect=long_ok)
    yield _reduceat_case(f"np.fmax.reduceat(x, s) n={ACCUMULATE_LATE_N} x=signalling NaN last only s=decreasing",
                         partial(_late_signalling_nan, ACCUMULATE_LATE_N),
                         partial(_decreasing_starts, ACCUMULATE_LATE_N), expect=long_ok)
    late = partial(_late_signalling_nan, ACCUMULATE_LATE_N)
    yield _reduceat_case(f"np.fmax.reduceat(x, s) n={ACCUMULATE_LATE_N} x=signalling NaN last only", late,
                         partial(_regular_starts, _REDUCEAT_RUN, ACCUMULATE_LATE_N), expect=None)


# Spellings of ufunc.reduceat(x, s) on a plain float64 array, and the kernel
# that takes them, or None: (text, call, kernel). `axis` -1 names the one axis
# as 0 does.
_REDUCEAT_SPELLINGS: tuple[tuple[str, Callable, str | None], ...] = (
    ("np.fmax.reduceat(x, s)", _fmax_reduceat, "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, 0)", lambda x, s: np.fmax.reduceat(x, s, 0), "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, axis=0)", lambda x, s: np.fmax.reduceat(x, s, axis=0), "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, axis=-1)", lambda x, s: np.fmax.reduceat(x, s, axis=-1), "fmax_reduce_f64"),
    ("np.fmax.reduceat(array=x, indices=s)", lambda x, s: np.fmax.reduceat(array=x, indices=s), "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, 0, None, None)", lambda x, s: np.fmax.reduceat(x, s, 0, None, None), "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, axis=0, dtype=None, out=None)",
     lambda x, s: np.fmax.reduceat(x, s, axis=0, dtype=None, out=None), "fmax_reduce_f64"),
    ("np.fmax.reduceat(x, s, axis=None)", lambda x, s: np.fmax.reduceat(x, s, axis=None), None),
    ("np.fmax.reduceat(x, s, axis=np.int64(0))", lambda x, s: np.fmax.reduceat(x, s, axis=np.int64(0)), None),
    ("np.fmax.reduceat(x, s, dtype=np.float64)", lambda x, s: np.fmax.reduceat(x, s, dtype=np.float64), None),
    ("np.fmax.reduceat(x, s, out=o)",
     lambda x, s: np.fmax.reduceat(x, s, out=np.empty(np.shape(s), np.float64)), None),
    ("np.maximum.reduceat(x, s)", np.maximum.reduceat, "maximum_reduce_f64"),
    ("np.minimum.reduceat(array=x, indices=s)", lambda x, s: np.minimum.reduceat(array=x, indices=s),
     "minimum_reduce_f64"),
    ("np.fmin.reduceat(x, s, axis=-1)", lambda x, s: np.fmin.reduceat(x, s, axis=-1), "fmin_reduce_f64"),
    ("np.maximum.reduceat(x, s, dtype=np.float64)", lambda x, s: np.maximum.reduceat(x, s, dtype=np.float64), None),
    ("np.add.reduceat(x, s)", np.add.reduceat, None),
    ("np.fmin.reduceat(x, s)", np.fmin.reduceat, "fmin_reduce_f64"),
)


def _reduceat_layout_cases() -> Iterator[Case]:
    """Yield every layout of the array and of the starts, every spelling, and the neighbouring element types.

    Only a plain one-dimensional float64 array and a plain one-dimensional
    int64 array of starts are taken. The starts of a two-dimensional array
    are those of its rows, which the default axis reduces.
    """
    for n in LAYOUT_SIZES:
        regular = partial(_regular_starts, _REDUCEAT_RUN, n)
        for variant in variants_for("f64", n):
            rows = n // COLUMNS if variant.dims == 2 else n
            starts = partial(_regular_starts, _REDUCEAT_RUN, rows) if variant.dims == 2 else regular
            expect = "fmax_reduce_f64" if variant.plain and variant.dims == 1 else None
            if not variant.predictable:
                expect = ANY
            yield _reduceat_case(f"np.fmax.reduceat(x, s) f64 n={n} x layout={variant.name}",
                                 partial(_variant_of, "f64", n, variant, "x"), starts, expect=expect)
        # Runs of two, so that even at the smallest size there are several
        # starts: NumPy flags an array of one element contiguous whatever its
        # strides, and the kernel may then take it.
        pairs = _regular_starts(2, n)
        for variant in variants_for("i64", len(pairs)):
            expect = "fmax_reduce_f64" if variant.plain and variant.dims == 1 else None
            if not variant.predictable:
                expect = ANY
            yield _reduceat_case(f"np.fmax.reduceat(x, s) f64 n={n} s=runs of 2 layout={variant.name}",
                                 partial(values, "f64", n), partial(variant.build, pairs), expect=expect)
        for text, call, kernel in _REDUCEAT_SPELLINGS:
            yield _reduceat_case(f"{text} f64 n={n}", partial(values, "f64", n), regular, call, kernel)
        # The other kernels on every layout of the array, and their ufuncs on
        # the element types that have no kernel.
        for (ufunc, dtype), kernel in _REDUCEAT_KERNELS.items():
            if (ufunc, dtype) == (np.fmax, "f64"):
                continue
            for variant in variants_for(dtype, n):
                rows = n // COLUMNS if variant.dims == 2 else n
                starts = partial(_regular_starts, _REDUCEAT_RUN, rows) if variant.dims == 2 else regular
                expect = kernel if variant.plain and variant.dims == 1 else None
                if not variant.predictable:
                    expect = ANY
                yield _reduceat_case(f"np.{ufunc.__name__}.reduceat(x, s) {dtype} n={n} x layout={variant.name}",
                                     partial(_variant_of, dtype, n, variant, "x"), starts, expect=expect, ufunc=ufunc)
        for ufunc in (np.fmax, np.fmin, np.maximum, np.minimum):
            for dtype in ("f32", "i64", "i32"):
                if (ufunc, dtype) not in _REDUCEAT_KERNELS:
                    yield _reduceat_case(f"np.{ufunc.__name__}.reduceat(x, s) {dtype} n={n}",
                                         partial(values, dtype, n), regular, expect=None, ufunc=ufunc)
        rows = partial(_variant_of, "f64", n, _ROWS, "x")
        yield _reduceat_case(f"np.fmax.reduceat(x, s, axis=1) f64 n={n} x=rows", rows,
                             partial(_fixed_starts, (0, 1, 1)),
                             lambda x, s: np.fmax.reduceat(x, s, axis=1), None)
        for text, starts in _REDUCEAT_FOREIGN_STARTS:
            yield _reduceat_case(f"np.fmax.reduceat(x, s) f64 n={n} s={text}", partial(values, "f64", n),
                                 partial(starts, n), expect=None)
    for text, starts in _REDUCEAT_FOREIGN_STARTS:
        yield _reduceat_case(f"np.fmax.reduceat(x, s) f64 n=0 s={text}", partial(values, "f64", 0),
                             partial(starts, 0), expect=None)


# The ufuncs and element types whose loop the binding replaces on some
# architecture (hook_loop.c), so that their reduceat passes the runs to
# NumPy's own loop (try_reduceat_loop), uncounted. np.arctan2 is hooked on
# ARM64 only, and is NumPy's own reduceat elsewhere; the cases are the same.
_REDUCEAT_LOOP_UFUNCS: tuple[tuple[np.ufunc, str], ...] = (
    (np.add, "f64"), (np.subtract, "f64"), (np.add, "f32"), (np.subtract, "f32"),
    (np.multiply, "f64"), (np.divide, "f64"), (np.remainder, "f64"), (np.arctan2, "f64"),
)


# The starts the value classes are tried with for those ufuncs: runs of 16,
# and starts that go back, which make runs of one element. Every kind of
# starts is tried on random values.
_REDUCEAT_LOOP_STARTS: tuple[tuple[str, Callable[[int], object]], ...] = (
    ("runs of 16", partial(_regular_starts, _REDUCEAT_RUN)),
    ("decreasing", _decreasing_starts),
)


def _with_zeros(dtype: str, n: int) -> np.ndarray:
    """Return random values of `dtype` with every third element a zero, of either sign, so that a division by them raises."""
    x = values(dtype, n).copy()
    x[::3] = 0.0
    x[1::6] = -0.0
    return x


def _reduceat_raising(ufunc: np.ufunc, x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Return `ufunc.reduceat(x, starts)` with every floating-point exception NumPy reports raised as an error."""
    with np.errstate(all="raise"):
        return ufunc.reduceat(x, starts)


def _reduceat_loop_cases() -> Iterator[Case]:
    """Yield the cases of the ufuncs whose reduceat runs NumPy's own loop through the binding, each uncounted.

    Every value class at a few sizes on runs of 16 and on starts that go
    back, which puts NaNs, infinities and zeros in runs and so raises the
    flags NumPy warns of; random values with every kind of starts; zeros of both signs, which a division or a remainder by them makes
    raise divide by zero or invalid, with NumPy's warnings and, under
    np.errstate(all="raise"), its errors; a misaligned array, which NumPy
    copies before its loop; and the starts NumPy refuses.
    """
    for ufunc, dtype in _REDUCEAT_LOOP_UFUNCS:
        name = f"np.{ufunc.__name__}.reduceat(x, s) {dtype}"
        for n, _, label, maker in value_arrays(dtype, FEW_SIZES):
            for text, starts in _REDUCEAT_LOOP_STARTS:
                yield _reduceat_case(f"{name} {label} s={text}", maker, partial(starts, n), expect=None, ufunc=ufunc)
        for n in FEW_SIZES:
            regular = partial(_regular_starts, _REDUCEAT_RUN, n)
            for text, starts in _REDUCEAT_STARTS:
                yield _reduceat_case(f"{name} n={n} s={text}", partial(values, dtype, n), partial(starts, n),
                                     expect=None, ufunc=ufunc)
            zeros = partial(_with_zeros, dtype, n)
            yield _reduceat_case(f"{name} n={n} x=zeros of both signs s=runs of 16", zeros, regular,
                                 expect=None, ufunc=ufunc)
            yield _reduceat_case(f"{name} n={n} x=zeros of both signs s=runs of 16 errstate=raise", zeros, regular,
                                 partial(_reduceat_raising, ufunc), expect=None, ufunc=ufunc)
            yield _reduceat_case(f"{name} n={n} x layout=misaligned s=runs of 16",
                                 partial(_variant_of, dtype, n, _MISALIGNED, "x"), regular, expect=None, ufunc=ufunc)
            for text, starts in _REDUCEAT_FOREIGN_STARTS:
                yield _reduceat_case(f"{name} n={n} s={text}", partial(values, dtype, n), partial(starts, n),
                                     expect=None, ufunc=ufunc)


def reduceat_cases() -> Iterator[Case]:
    """Yield the cases of `np.fmax.reduceat`, `np.fmin.reduceat`, `np.maximum.reduceat`, `np.minimum.reduceat` and the ufuncs whose loop is hooked.

    A kernel takes a plain one-dimensional array of its element type (float64
    for all four ufuncs, float32 for np.fmax and np.fmin) and plain
    one-dimensional int64 starts in [0, n), and runs once per run; see the
    binding's try_reduceat. For each kernel: every value class at every size
    with runs of 16 and irregular starts; a few sizes with every kind of
    starts; the guards; layouts; and whether the call leaves the
    invalid-operation flag set. For np.fmax on float64, also the spellings,
    the layouts of the starts and the neighbouring types.
    """
    for (ufunc, dtype), kernel in _REDUCEAT_KERNELS.items():
        name = f"np.{ufunc.__name__}.reduceat(x, s) {dtype}"
        for n, _, label, maker in value_arrays(dtype):
            for text, starts in (("runs of 16", partial(_regular_starts, _REDUCEAT_RUN, n)),
                                 ("irregular", partial(_irregular_starts, n))):
                yield _reduceat_case(f"{name} {label} s={text}", maker, starts, ufunc=ufunc)
        for n, _, label, maker in value_arrays(dtype, FEW_SIZES):
            for text, starts in _REDUCEAT_STARTS:
                yield _reduceat_case(f"{name} {label} s={text}", maker, partial(starts, n), ufunc=ufunc)
        if (ufunc, dtype) != (np.fmax, "f64"):
            yield from _sibling_guard_cases(ufunc, dtype)
        for n in FEW_SIZES:
            nan_some = partial(values, dtype, n, "nan_some")
            yield _reduceat_case(f"{name} n={n} x=nan_some invalid flag after",
                                 nan_some, partial(_regular_starts, _REDUCEAT_RUN, n),
                                 partial(_invalid_flag_after, ufunc.reduceat), ufunc=ufunc)
    yield from _reduceat_guard_cases()
    yield from _reduceat_loop_cases()
    yield from _reduceat_long_run_cases()
    yield from _reduceat_layout_cases()


# The x86-64 bounds of hook_method.c, written out rather than read from the
# binding, so that a change to them fails these cases until they change too:
# REDUCEAT_MAX_MEAN_RUN, the longest mean run taken above
# REDUCEAT_ANY_RUN_MAX_N elements on x86-64. ARM64 takes every run length.
_X86_64_MAX_MEAN_RUN = 512
_X86_64_ANY_RUN_MAX_N = 16384
# This machine's, which decide the expectations.
_MAX_MEAN_RUN, _ANY_RUN_MAX_N = (None, None) if ON_ARM64 else (_X86_64_MAX_MEAN_RUN, _X86_64_ANY_RUN_MAX_N)
# How many runs the cases either side of the mean-run bound have: enough that
# the array is above x86-64's REDUCEAT_ANY_RUN_MAX_N.
_REDUCEAT_BOUND_COUNT = 50


def _reduceat_long_run_cases() -> Iterator[Case]:
    """Yield the calls either side of the x86-64 bound on long runs, with the expectation stated.

    On x86-64 above REDUCEAT_ANY_RUN_MAX_N elements (16,384) the binding leaves
    a call to NumPy when its runs average more than REDUCEAT_MAX_MEAN_RUN
    elements (512); on ARM64 every run length is taken. Both architectures run
    the same cases: runs of 96, 97, 512 and 513, and single runs of 2,048,
    2,049, 16,384 and 16,385 elements.
    """
    for (ufunc, dtype), kernel in _REDUCEAT_KERNELS.items():
        name = f"np.{ufunc.__name__}.reduceat(x, s) {dtype}"
        for bound in (96, _X86_64_MAX_MEAN_RUN):
            for run in (bound, bound + 1):
                n = run * _REDUCEAT_BOUND_COUNT
                taken = _ANY_RUN_MAX_N is None or n <= _ANY_RUN_MAX_N or run <= _MAX_MEAN_RUN
                yield _reduceat_case(f"{name} n={n} s=runs of {run}", partial(values, dtype, n),
                                     partial(_regular_starts, run, n), expect=kernel if taken else None, ufunc=ufunc)
        for bound in (2048, _X86_64_ANY_RUN_MAX_N):
            for n in (bound, bound + 1):
                taken = _ANY_RUN_MAX_N is None or n <= _ANY_RUN_MAX_N
                yield _reduceat_case(f"{name} n={n} s=[0]", partial(values, dtype, n), partial(_fixed_starts, (0,)),
                                     expect=kernel if taken else None, ufunc=ufunc)


# ------------------------------------------------------------------- any

# Row widths of the any(axis=1) sweep: either side of each vector and block
# size the kernel may work in (8, 16, 32 and 64 bytes), its own paths (rows of
# 4 have one), the width it was timed for, and two long rows.
ANY_COLS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 22, 31, 32, 33, 63, 64, 65, 100, 1000)
# Row counts of the sweep. A further count per width puts the matrix above
# the size from which the binding releases the interpreter lock
# (_any_large_rows).
ANY_ROWS = (1, 2, 3, 100)
# Element count from which the binding releases the interpreter lock
# (HK_NOGIL_MIN_N in binding.h).
NOGIL_MIN_N = 8192
# Width and row count of the matrix whose only bad byte is its last: more
# than two of the blocks of 16,384 bytes in which the binding checks a matrix.
ANY_LATE_COLS = 22
ANY_LATE_ROWS = 2000
# Every how many rows the matrix with some rows True holds one, and the step
# by which that True moves along the columns from one such row to the next.
ANY_MARKED_EVERY = 3
ANY_MARKED_STEP = 5
# Width and row count of the matrices of the layouts and spellings sweep.
ANY_LAYOUT_SHAPES = ((3, 7), (100, 22), (1000, 22))
# Row widths of the any(axis=0) sweep: those of any(axis=1), a width the
# kernel was asked for, and either side of its passes of four and eight
# strips of 32 columns, with one beyond two passes of eight.
ANY_COLS_COLS = (*ANY_COLS, 30, 127, 128, 129, 255, 256, 257, 513)
# Row counts of the any(axis=0) sweep: one row, the counts at which a narrow
# matrix is under and over the 32 bytes of the kernel's vector, and many. A
# further count per width releases the interpreter lock (_any_large_rows).
ANY_COLS_ROWS = (1, 2, 3, 5, 100)
# Width and row count of the matrices of the any(axis=0) layouts and
# spellings sweep: a matrix under 32 bytes, a shape the kernel was asked for,
# and one large enough to release the interpreter lock.
ANY_COLS_LAYOUT_SHAPES = ((3, 7), (30, 31), (1000, 22))
# Shapes of the any(axis=0) matrices that hold bytes other than 0 and 1: under
# 32 bytes, narrow, a row of exactly one vector, wide, and a tall one.
ANY_COLS_BAD_SHAPES = ((1, 1), (1, 31), (3, 7), (5, 4), (30, 31), (2, 32), (7, 33), (3, 100), (4, 300), (2000, 22))


def _any_rows_kernel(rows: int, cols: int) -> str | None:
    """Return what takes m.any(axis=1) on a clean C-ordered boolean matrix of `rows` by `cols`.

    Args:
        rows: Row count, at least 0.
        cols: Elements per row, at least 1.

    Returns:
        "any_rows_bool": every width is taken on both architectures.
    """
    return "any_rows_bool"


def _any_large_rows(cols: int) -> int:
    """Return the fewest rows of `cols` elements that the binding runs without the interpreter lock."""
    return NOGIL_MIN_N // cols + 1


def _any_matrix(maker: Callable[[], np.ndarray], cols: int) -> np.ndarray:
    """Return `maker`'s elements as a C-ordered matrix of `cols` columns.

    Args:
        maker: Builds a one-dimensional array whose length `cols` divides.
        cols: Elements per row, at least 1.

    Returns:
        The matrix, of its own memory.
    """
    return maker().reshape(-1, cols).copy()


def _any_random(rows: int, cols: int, dtype: str = "bool") -> np.ndarray:
    """Return random elements of `dtype` as a C-ordered matrix of `rows` by `cols`."""
    return values(dtype, rows * cols, arg="mask").reshape(rows, cols).copy()


def _any_sparse(rows: int, cols: int) -> np.ndarray:
    """Return a boolean matrix of `rows` by `cols` in which some rows hold a True and the others none.

    Random data of a few hundred elements has a True in nearly every row,
    which a kernel that reduced the wrong elements could still match.
    """
    m = np.zeros((rows, cols), np.bool_)
    marked = np.arange(0, rows, ANY_MARKED_EVERY)
    m[marked, (marked * ANY_MARKED_STEP) % cols] = True
    return m


def _any_bad(rows: int, cols: int, byte: int) -> np.ndarray:
    """Return a boolean matrix whose True elements are stored as `byte`, not 1.

    NumPy takes any non-zero byte as True. On one of the kernel's paths a
    byte above 1 changes the results of the rows beside it, so the binding
    must keep such a matrix away from the kernel.
    """
    return _bad_mask(rows * cols, byte).reshape(rows, cols)


def _any_late_bad(byte: int) -> np.ndarray:
    """Return a boolean matrix of zeros whose last element is stored as `byte`: clean until its last block."""
    return _late_bad_mask(ANY_LATE_ROWS * ANY_LATE_COLS, byte).reshape(ANY_LATE_ROWS, ANY_LATE_COLS)


def _any_out(m):
    """Run `m.any(axis=1, out=o)` into a new array of the right length and return `o`."""
    return m.any(axis=1, out=np.empty(np.shape(m)[0], np.bool_))


def _any_function_out(m):
    """Run `np.any(m, axis=1, out=o)` into a new array of the right length and return `o`."""
    return np.any(m, axis=1, out=np.empty(np.shape(m)[0], np.bool_))


def _any_where(m):
    """Run `m.any(axis=1, where=w)` with a `where` that leaves out the first column."""
    where = np.ones(np.shape(m), np.bool_)
    where[:, 0] = False
    return m.any(axis=1, where=where)


# The spellings of any(axis=1) that take the kernel, first the two the sweep
# over every value runs.
_ANY_TAKING: tuple[tuple[str, Callable], ...] = (
    ("m.any(axis=1)", lambda m: m.any(axis=1)),
    ("np.any(m, axis=1)", lambda m: np.any(m, axis=1)),
    ("m.any(axis=-1)", lambda m: m.any(axis=-1)),
    ("m.any(1)", lambda m: m.any(1)),
    ("m.any(-1)", lambda m: m.any(-1)),
    ("np.any(m, axis=-1)", lambda m: np.any(m, axis=-1)),
    ("np.any(m, 1)", lambda m: np.any(m, 1)),
    ("np.any(m, -1)", lambda m: np.any(m, -1)),
)
# Spellings of the same operation, or of one beside it, that must stay with NumPy.
_ANY_NEVER: tuple[tuple[str, Callable], ...] = (
    ("m.any()", lambda m: m.any()),
    ("np.any(m)", np.any),
    ("m.any(axis=None)", lambda m: m.any(axis=None)),
    ("np.any(m, axis=None)", lambda m: np.any(m, axis=None)),
    ("m.any(axis=(1,))", lambda m: m.any(axis=(1,))),
    ("np.any(m, axis=(1,))", lambda m: np.any(m, axis=(1,))),
    ("m.any(axis=np.int64(1))", lambda m: m.any(axis=np.int64(1))),
    ("np.any(m, axis=np.int64(1))", lambda m: np.any(m, axis=np.int64(1))),
    ("m.any(axis=1, keepdims=True)", lambda m: m.any(axis=1, keepdims=True)),
    ("np.any(m, axis=1, keepdims=True)", lambda m: np.any(m, axis=1, keepdims=True)),
    ("m.any(axis=1, keepdims=False)", lambda m: m.any(axis=1, keepdims=False)),
    ("m.any(1, None)", lambda m: m.any(1, None)),
    ("np.any(m, 1, None)", lambda m: np.any(m, 1, None)),
    ("m.any(axis=1, out=o)", _any_out),
    ("np.any(m, axis=1, out=o)", _any_function_out),
    ("m.any(axis=1, where=w)", _any_where),
    ("np.any(a=m, axis=1)", lambda m: np.any(a=m, axis=1)),
    ("m.any(axis=2)", lambda m: m.any(axis=2)),
    ("m.all(axis=1)", lambda m: m.all(axis=1)),
    ("np.all(m, axis=1)", lambda m: np.all(m, axis=1)),
    ("np.logical_or.reduce(m, axis=1)", lambda m: np.logical_or.reduce(m, axis=1)),
)
# Ways a boolean matrix can be laid out or wrapped, built from a C-ordered
# one, and whether the kernel takes it.
_ANY_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], object], str | None], ...] = (
    ("contiguous", np.copy, "any_rows_bool"),
    ("readonly", _readonly, "any_rows_bool"),
    ("fortran", np.asfortranarray, None),
    ("strided rows", lambda m: np.repeat(m, 2, axis=0)[::2], None),
    ("strided columns", lambda m: np.repeat(m, 2, axis=1)[:, ::2], None),
    ("transposed", lambda m: np.ascontiguousarray(m.T).T, None),
    ("subclass", lambda m: m.copy().view(_Subclass), None),
    ("memmap", _memmap, None),
    ("masked_array", lambda m: np.ma.array(m.copy()), ANY),
    ("list", lambda m: m.tolist(), None),
)


def _any_laid_out(build: Callable[[np.ndarray], object], rows: int, cols: int) -> object:
    """Return a random boolean matrix of `rows` by `cols` as `build` lays it out."""
    return build(_any_random(rows, cols))


def _any_cube(rows: int, cols: int) -> np.ndarray:
    """Return a random boolean matrix of `rows` by `cols` as a C-ordered array of shape (rows, 1, cols)."""
    return _any_random(rows, cols).reshape(rows, 1, cols)


def _any_flat(rows: int, cols: int) -> np.ndarray:
    """Return the elements of a random boolean matrix of `rows` by `cols` as one dimension."""
    return _any_random(rows, cols).ravel()


def _any_case(label: str, maker: Callable[[], object], call: Callable, expect: str | None) -> Case:
    """Return one case of `any`, its one argument built by `maker`."""
    return Case("any", label, partial(_made, maker), call, expect)


def _any_value_cases() -> Iterator[Case]:
    """Yield every boolean value class at every width and row count, for the two main spellings.

    Positional classes put their element first, in the middle and last of
    the matrix's elements, and so in its first, a middle and its last row.
    """
    for cols in ANY_COLS:
        for rows in (*ANY_ROWS, _any_large_rows(cols)):
            expect = _any_rows_kernel(rows, cols)
            for _, _, label, maker in value_arrays("bool", (rows * cols,), arg="m"):
                shape = f"{rows}x{cols} {label.split(' ', 1)[1]}"
                for text, call in _ANY_TAKING[:2]:
                    yield _any_case(f"{text} bool {shape}", partial(_any_matrix, maker, cols), call, expect)
            yield _any_case(f"m.any(axis=1) bool {rows}x{cols} some rows", partial(_any_sparse, rows, cols),
                            _ANY_TAKING[0][1], expect)
        for text, call in _ANY_TAKING[:2]:
            yield _any_case(f"{text} bool 0x{cols}", partial(_any_random, 0, cols), call, "any_rows_bool")


def _any_layout_cases() -> Iterator[Case]:
    """Yield every spelling, every layout and every element type beside bool, at a few shapes."""
    for rows, cols in ANY_LAYOUT_SHAPES:
        shape = f"{rows}x{cols}"
        matrix = partial(_any_random, rows, cols)
        for text, call in _ANY_TAKING:
            yield _any_case(f"{text} bool {shape}", matrix, call, "any_rows_bool")
        for text, call in _ANY_NEVER:
            yield _any_case(f"{text} bool {shape}", matrix, call, None)
        for name, build, expect in _ANY_LAYOUTS:
            for text, call in _ANY_TAKING[:2]:
                yield _any_case(f"{text} bool {shape} layout={name}", partial(_any_laid_out, build, rows, cols), call,
                                expect)
        for dtype in ("u8", "i64", "f64"):
            for text, call in _ANY_TAKING[:2]:
                yield _any_case(f"{text} {dtype} {shape}", partial(_any_random, rows, cols, dtype), call, None)
        for text, call in _ANY_TAKING[:2]:
            yield _any_case(f"{text} bool {shape} as 3-D", partial(_any_cube, rows, cols), call, None)
            yield _any_case(f"{text} bool {rows * cols} in 1-D", partial(_any_flat, rows, cols), call, None)
    for text, call in _ANY_TAKING[:2] + _ANY_NEVER[:2]:
        for rows in (0, 3):
            yield _any_case(f"{text} bool {rows}x0", partial(_any_random, rows, 0), call, None)
        yield _any_case(f"{text} bool 0x0", partial(_any_random, 0, 0), call, None)


# Wide-matrix shapes checked on both architectures (formerly either side of
# the ARM64 width bound; every width is now taken on both architectures).
_ANY_WIDE_SHAPES = (
    (103, 320),
    (103, 321),
    (1, 32768),
    (1, 32769),
    (64, 512),
    (65, 512),
)


def _any_bound_cases() -> Iterator[Case]:
    """Yield wide matrices for m.any(axis=1), all expected to take any_rows_bool.

    Each matrix has some rows with a True and others with none, covering widths
    320, 321, 512 and single wide rows above 32,768 elements on both
    architectures.
    """
    for rows, cols in _ANY_WIDE_SHAPES:
        for text, call in _ANY_TAKING[:2]:
            yield _any_case(f"{text} bool {rows}x{cols} some rows", partial(_any_sparse, rows, cols), call,
                            "any_rows_bool")


def _any_bad_byte_cases() -> Iterator[Case]:
    """Yield matrices holding bytes other than 0 and 1, which any_rows_bool handles directly.

    The widths and row counts include matrices of fewer than 32 elements of
    a width other than 4, verifying every path maps non-zero bytes to 1.
    """
    for byte in BAD_MASK_BYTES:
        for cols in (1, 3, 4, 7, 22, 33, 100):
            for rows in (1, 3, 100):
                for text, call in _ANY_TAKING[:2]:
                    yield _any_case(f"{text} bool {rows}x{cols} mask bytes are {byte}",
                                    partial(_any_bad, rows, cols, byte), call, "any_rows_bool")
        for text, call in _ANY_TAKING[:2]:
            yield _any_case(f"{text} bool {ANY_LATE_ROWS}x{ANY_LATE_COLS} last mask byte is {byte}",
                            partial(_any_late_bad, byte), call, "any_rows_bool")


def _any_cols_out(m):
    """Run `m.any(axis=0, out=o)` into a new array of the right length and return `o`."""
    return m.any(axis=0, out=np.empty(np.shape(m)[1], np.bool_))


def _any_cols_function_out(m):
    """Run `np.any(m, axis=0, out=o)` into a new array of the right length and return `o`."""
    return np.any(m, axis=0, out=np.empty(np.shape(m)[1], np.bool_))


def _any_cols_where(m):
    """Run `m.any(axis=0, where=w)` with a `where` that leaves out the first row."""
    where = np.ones(np.shape(m), np.bool_)
    where[0] = False
    return m.any(axis=0, where=where)


# The spellings of any(axis=0) that take the kernel, first the two the sweep
# over every value runs.
_ANY_COLS_TAKING: tuple[tuple[str, Callable], ...] = (
    ("m.any(axis=0)", lambda m: m.any(axis=0)),
    ("np.any(m, axis=0)", lambda m: np.any(m, axis=0)),
    ("m.any(axis=-2)", lambda m: m.any(axis=-2)),
    ("m.any(0)", lambda m: m.any(0)),
    ("m.any(-2)", lambda m: m.any(-2)),
    ("np.any(m, axis=-2)", lambda m: np.any(m, axis=-2)),
    ("np.any(m, 0)", lambda m: np.any(m, 0)),
    ("np.any(m, -2)", lambda m: np.any(m, -2)),
)
# Spellings of the same operation, or of one beside it, that must stay with
# NumPy. `axis=False` is axis 0 to NumPy; the binding takes only an int.
_ANY_COLS_NEVER: tuple[tuple[str, Callable], ...] = (
    ("m.any(axis=(0,))", lambda m: m.any(axis=(0,))),
    ("np.any(m, axis=(0,))", lambda m: np.any(m, axis=(0,))),
    ("m.any(axis=np.int64(0))", lambda m: m.any(axis=np.int64(0))),
    ("np.any(m, axis=np.int64(0))", lambda m: np.any(m, axis=np.int64(0))),
    ("m.any(axis=False)", lambda m: m.any(axis=False)),
    ("np.any(m, axis=False)", lambda m: np.any(m, axis=False)),
    ("m.any(axis=0, keepdims=True)", lambda m: m.any(axis=0, keepdims=True)),
    ("np.any(m, axis=0, keepdims=True)", lambda m: np.any(m, axis=0, keepdims=True)),
    ("m.any(axis=0, keepdims=False)", lambda m: m.any(axis=0, keepdims=False)),
    ("m.any(0, None)", lambda m: m.any(0, None)),
    ("np.any(m, 0, None)", lambda m: np.any(m, 0, None)),
    ("m.any(axis=0, out=o)", _any_cols_out),
    ("np.any(m, axis=0, out=o)", _any_cols_function_out),
    ("m.any(axis=0, where=w)", _any_cols_where),
    ("np.any(a=m, axis=0)", lambda m: np.any(a=m, axis=0)),
    ("m.any(axis=-3)", lambda m: m.any(axis=-3)),
    ("m.all(axis=0)", lambda m: m.all(axis=0)),
    ("np.all(m, axis=0)", lambda m: np.all(m, axis=0)),
    ("np.logical_or.reduce(m, axis=0)", lambda m: np.logical_or.reduce(m, axis=0)),
)


def _any_cols_bad(rows: int, cols: int, byte: int) -> np.ndarray:
    """Return a boolean matrix with a True in some rows, each stored as `byte`, not 1.

    NumPy takes any non-zero byte as True along axis 0 and answers with a 1,
    and so does the kernel, which is given such a matrix as it is. Few
    elements are True, so that a column's result depends on single bytes.

    Args:
        rows: Rows of the matrix.
        cols: Columns of the matrix.
        byte: The byte a True is stored as, 2 to 255.

    Returns:
        The matrix, of its own memory.
    """
    return (_any_sparse(rows, cols).view(np.uint8) * np.uint8(byte)).view(np.bool_)


def _any_cols_mixed(rows: int, cols: int) -> np.ndarray:
    """Return a boolean matrix whose bytes are 0 for the most part and otherwise any value from 1 to 255.

    Columns hold several different non-zero bytes, whose bitwise or is yet
    another byte: the kernel must answer 1 for each of them and 0 for the
    columns of zeros.
    """
    raw = values("u8", rows * cols, arg="m").reshape(rows, cols).copy()
    raw[_any_random(rows, cols)] = 0
    raw[:, ::ANY_MARKED_EVERY] = 0
    return raw.view(np.bool_)


def _any_cols_value_cases() -> Iterator[Case]:
    """Yield every boolean value class at every width and row count of any(axis=0), for the two main spellings.

    Positional classes put their element first, in the middle and last of
    the matrix's elements, and so in its first, a middle and its last column.
    A matrix of no rows stays with NumPy.
    """
    for cols in ANY_COLS_COLS:
        for rows in (*ANY_COLS_ROWS, _any_large_rows(cols)):
            for _, _, label, maker in value_arrays("bool", (rows * cols,), arg="m"):
                shape = f"{rows}x{cols} {label.split(' ', 1)[1]}"
                for text, call in _ANY_COLS_TAKING[:2]:
                    yield _any_case(f"{text} bool {shape}", partial(_any_matrix, maker, cols), call,
                                    "any_cols_bool")
            yield _any_case(f"m.any(axis=0) bool {rows}x{cols} some columns", partial(_any_sparse, rows, cols),
                            _ANY_COLS_TAKING[0][1], "any_cols_bool")
        for text, call in _ANY_COLS_TAKING[:2]:
            yield _any_case(f"{text} bool 0x{cols}", partial(_any_random, 0, cols), call, None)


def _any_cols_layout_cases() -> Iterator[Case]:
    """Yield every spelling of any(axis=0), every layout and every element type beside bool, at a few shapes."""
    for rows, cols in ANY_COLS_LAYOUT_SHAPES:
        shape = f"{rows}x{cols}"
        matrix = partial(_any_random, rows, cols)
        for text, call in _ANY_COLS_TAKING:
            yield _any_case(f"{text} bool {shape}", matrix, call, "any_cols_bool")
        for text, call in _ANY_COLS_NEVER:
            yield _any_case(f"{text} bool {shape}", matrix, call, None)
        for name, build, expect in _ANY_LAYOUTS:
            # The layouts the kernel of axis 1 takes are those this one takes.
            taken = "any_cols_bool" if expect == "any_rows_bool" else expect
            for text, call in _ANY_COLS_TAKING[:2]:
                yield _any_case(f"{text} bool {shape} layout={name}", partial(_any_laid_out, build, rows, cols), call,
                                taken)
        for dtype in ("u8", "i64", "f64"):
            for text, call in _ANY_COLS_TAKING[:2]:
                yield _any_case(f"{text} {dtype} {shape}", partial(_any_random, rows, cols, dtype), call, None)
        for text, call in _ANY_COLS_TAKING[:2]:
            yield _any_case(f"{text} bool {shape} as 3-D", partial(_any_cube, rows, cols), call, None)
            yield _any_case(f"{text} bool {rows * cols} in 1-D", partial(_any_flat, rows, cols), call, None)
    for text, call in _ANY_COLS_TAKING[:2]:
        for rows in (0, 3):
            yield _any_case(f"{text} bool {rows}x0", partial(_any_random, rows, 0), call, None)
        yield _any_case(f"{text} bool 0x0", partial(_any_random, 0, 0), call, None)


def _any_cols_bad_byte_cases() -> Iterator[Case]:
    """Yield matrices holding bytes other than 0 and 1, which the kernel of any(axis=0) takes.

    The result must be NumPy's, True for a column that holds any non-zero
    byte, and each of its bytes must be 0 or 1.
    """
    for rows, cols in ANY_COLS_BAD_SHAPES:
        for text, call in _ANY_COLS_TAKING[:2]:
            for byte in BAD_MASK_BYTES:
                yield _any_case(f"{text} bool {rows}x{cols} mask bytes are {byte}",
                                partial(_any_cols_bad, rows, cols, byte), call, "any_cols_bool")
            yield _any_case(f"{text} bool {rows}x{cols} mask bytes are of every value",
                            partial(_any_cols_mixed, rows, cols), call, "any_cols_bool")


def any_cases() -> Iterator[Case]:
    """Yield the cases of `any` along either axis of a boolean matrix, by method and by function.

    Along axis 1 the kernel takes a plain, C-ordered, two-dimensional boolean
    array with at least one column whose bytes are all 0 or 1, with `axis` 1
    or -1 as a Python int and no other argument; see the binding's
    hk_try_any_rows. Along axis 0 it takes such an array with at least one
    row and one column, whatever its bytes, with `axis` 0 or -2; see
    hk_try_any_cols.
    """
    yield from _any_value_cases()
    yield from _any_layout_cases()
    yield from _any_bound_cases()
    yield from _any_bad_byte_cases()
    yield from _any_cols_value_cases()
    yield from _any_cols_layout_cases()
    yield from _any_cols_bad_byte_cases()


# ------------------------------------------------- argmax and argmin along rows

# Narrowest row the binding gives to the operation's kernel, by element type;
# narrower rows go to its own loop (ARGEXT_ROWS_KERNEL_COLS_F64 and _F32 in
# hook_function.c).
ARGEXT_ROWS_KERNEL_COLS = {"f64": 6, "f32": 9}
# Row widths of the argmax(axis=1) sweep: each width the binding's loop takes,
# either side of the threshold for each type, either side of the kernels'
# own vector widths, and two long rows.
ARGEXT_ROWS_COLS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 33, 100)
# Row counts of the sweep: either side of the loop's four float64 and eight
# float32 lanes. A further count per width puts the matrix above the size from
# which the binding releases the interpreter lock (_any_large_rows).
ARGEXT_ROWS_ROWS = (1, 3, 4, 5, 9)
# Shapes of the layouts and spellings sweep: each path of the rows hook. A
# call the rows hook declines goes to NumPy, which calls the type slot once
# per row, and the slot takes runs of any length, so those cases expect ANY.
# Results are compared either way.
ARGEXT_ROWS_LAYOUT_SHAPES = ((9, 3), (100, 7), (100, 22))
# Every how many rows the matrix of ties holds a NaN, and the step by which
# the NaN moves along the columns from one such row to the next.
ARGEXT_ROWS_NAN_EVERY = 3
ARGEXT_ROWS_NAN_STEP = 5
# Smallest and one past the largest whole number in the matrix of ties.
ARGEXT_ROWS_TIE_RANGE = (-2, 3)


def _argext_rows_kernel(name: str, dtype: str, rows: int, cols: int) -> str:
    """Return the kernel, or the binding's loop, that takes `name` along axis 1 of a matrix.

    Args:
        name: "argmax" or "argmin".
        dtype: "f64" or "f32".
        rows: Row count; a matrix of none goes to the binding's loop.
        cols: Elements per row, at least 1.

    Returns:
        The name the binding counts the call under.
    """
    if rows > 0 and cols >= ARGEXT_ROWS_KERNEL_COLS[dtype]:
        return f"{name}_{dtype}"
    return f"{name}_rows_{dtype}"


def _argext_matrix(dtype: str, rows: int, cols: int, cls: str = judge_cases.RANDOM) -> np.ndarray:
    """Return elements of a value class as a C-ordered matrix of `rows` by `cols`."""
    return values(dtype, rows * cols, cls, arg="m").reshape(rows, cols).copy()


def _argext_ties(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return a matrix of a few whole numbers, signed zeros and NaNs, in which every row decides by its rule.

    Most rows hold ties for their maximum and their minimum, and zeros of
    both signs; every ARGEXT_ROWS_NAN_EVERY-th row holds two NaNs, the first
    at a column that moves from row to row. Random data rarely ties, and a
    loop that kept the last of a tie, or the last NaN, could still match it.
    """
    rng = np.random.default_rng(SEED)
    m = rng.integers(*ARGEXT_ROWS_TIE_RANGE, size=(rows, cols)).astype(np_dtype(dtype))
    m[m == 0] = np.where(rng.random(int((m == 0).sum())) < 0.5, -0.0, 0.0)
    marked = np.arange(0, rows, ARGEXT_ROWS_NAN_EVERY)
    first = (marked * ARGEXT_ROWS_NAN_STEP) % cols
    m[marked, first] = np.nan
    m[marked, (first + 1 + marked) % cols] = np.nan
    return m


def _argext_cube(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return a random matrix of `rows` by `cols` as a C-ordered array of shape (rows, 1, cols)."""
    return _argext_matrix(dtype, rows, cols).reshape(rows, 1, cols)


def _argext_laid_out(build: Callable[[np.ndarray], object], dtype: str, rows: int, cols: int) -> object:
    """Return a random matrix of `rows` by `cols` as `build` lays it out."""
    return build(_argext_matrix(dtype, rows, cols))


def _argext_rows_out(name: str) -> Callable:
    """Return a call of `m.<name>(axis=1, out=o)` into a new array of the right length."""
    return lambda m: getattr(m, name)(axis=1, out=np.empty(np.shape(m)[0], np.intp))


def _argext_rows_spellings(name: str) -> tuple[tuple[tuple[str, Callable], ...], tuple[tuple[str, Callable], ...]]:
    """Return the spellings of `name` along axis 1 that take the rows path, and those that must not.

    Args:
        name: "argmax" or "argmin".

    Returns:
        (taking, never): each a tuple of (text, call). The first two of the
        taking spellings are the ones the sweep over every value runs.
    """
    function = getattr(np, name)
    taking = (
        (f"np.{name}(m, axis=1)", lambda m: function(m, axis=1)),
        (f"m.{name}(axis=1)", lambda m: getattr(m, name)(axis=1)),
        (f"m.{name}(1)", lambda m: getattr(m, name)(1)),
        (f"m.{name}(-1)", lambda m: getattr(m, name)(-1)),
        (f"m.{name}(axis=-1)", lambda m: getattr(m, name)(axis=-1)),
        (f"m.{name}(axis=1, out=None)", lambda m: getattr(m, name)(axis=1, out=None)),
        (f"m.{name}(1, None)", lambda m: getattr(m, name)(1, None)),
        (f"np.{name}(m, 1)", lambda m: function(m, 1)),
        (f"np.{name}(m, -1)", lambda m: function(m, -1)),
        (f"np.{name}(m, axis=-1)", lambda m: function(m, axis=-1)),
        (f"np.{name}(m, axis=1, out=None)", lambda m: function(m, axis=1, out=None)),
        (f"np.{name}(m, 1, None)", lambda m: function(m, 1, None)),
        (f"np.{name}(a=m, axis=1)", lambda m: function(a=m, axis=1)),
        (f"np.nan{name}(m, axis=1)", lambda m: getattr(np, f"nan{name}")(m, axis=1)),
    )
    never = (
        (f"m.{name}(axis=0)", lambda m: getattr(m, name)(axis=0)),
        (f"np.{name}(m, axis=0)", lambda m: function(m, axis=0)),
        (f"m.{name}(axis=1, keepdims=True)", lambda m: getattr(m, name)(axis=1, keepdims=True)),
        (f"np.{name}(m, axis=1, keepdims=True)", lambda m: function(m, axis=1, keepdims=True)),
        (f"m.{name}(axis=1, keepdims=False)", lambda m: getattr(m, name)(axis=1, keepdims=False)),
        (f"m.{name}(axis=1, out=o)", _argext_rows_out(name)),
        (f"m.{name}(axis=np.int64(1))", lambda m: getattr(m, name)(axis=np.int64(1))),
        (f"np.{name}(m, axis=np.int64(1))", lambda m: function(m, axis=np.int64(1))),
        (f"m.{name}(axis=True)", lambda m: getattr(m, name)(axis=True)),
        (f"m.{name}(axis=2)", lambda m: getattr(m, name)(axis=2)),
        (f"m.{name}(axis=-3)", lambda m: getattr(m, name)(axis=-3)),
        (f"m.{name}(axis=1, bogus=1)", lambda m: getattr(m, name)(axis=1, bogus=1)),
    )
    return taking, never


# Ways a matrix can be laid out or wrapped, built from a C-ordered one, and
# whether the rows path takes it: True, False, or ANY for a wrapper whose own
# method decides.
_ARGEXT_ROWS_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], object], bool | str], ...] = (
    ("contiguous", np.copy, True),
    ("readonly", _readonly, True),
    ("fortran", np.asfortranarray, False),
    ("strided rows", lambda m: np.repeat(m, 2, axis=0)[::2], False),
    ("strided columns", lambda m: np.repeat(m, 2, axis=1)[:, ::2], False),
    ("transposed", lambda m: np.ascontiguousarray(m.T).T, False),
    ("byteswapped", _byteswapped, False),
    ("subclass", lambda m: m.copy().view(_Subclass), False),
    ("memmap", _memmap, False),
    ("matrix", np.asmatrix, False),
    ("masked_array", lambda m: np.ma.array(m.copy()), ANY),
    # np.argmax makes an array of a list and calls its method, which takes
    # it; a list has no method of its own and raises.
    ("list", lambda m: m.tolist(), ANY),
)


def _argext_rows_case(name: str, label: str, maker: Callable[[], object], call: Callable,
                      expect: str | None) -> Case:
    """Return one case of argmax or argmin along rows, its one argument built by `maker`."""
    return Case(name, label, partial(_made, maker), call, expect)


def _argext_rows_value_cases(name: str) -> Iterator[Case]:
    """Yield every value class of both float types at every width and row count, for the two main spellings.

    Args:
        name: "argmax" or "argmin".

    Yields:
        The cases. Positional classes put their element first, in the middle
        and last of the matrix's elements, and so in its first, a middle and
        its last row.
    """
    taking, _ = _argext_rows_spellings(name)
    for dtype in ("f64", "f32"):
        for cols in ARGEXT_ROWS_COLS:
            for rows in (*ARGEXT_ROWS_ROWS, _any_large_rows(cols)):
                expect = _argext_rows_kernel(name, dtype, rows, cols)
                for _, _, label, maker in value_arrays(dtype, (rows * cols,), arg="m"):
                    shape = f"{rows}x{cols} {label.split(' ', 1)[1]}"
                    for text, call in taking[:2]:
                        yield _argext_rows_case(name, f"{text} {dtype} {shape}", partial(_any_matrix, maker, cols),
                                                call, expect)
                for text, call in taking[:2]:
                    yield _argext_rows_case(name, f"{text} {dtype} {rows}x{cols} ties, signed zeros, NaNs",
                                            partial(_argext_ties, dtype, rows, cols), call, expect)
            for text, call in taking[:2]:
                yield _argext_rows_case(name, f"{text} {dtype} 0x{cols}", partial(_argext_matrix, dtype, 0, cols),
                                        call, _argext_rows_kernel(name, dtype, 0, cols))


def _argext_rows_layout_cases(name: str) -> Iterator[Case]:
    """Yield every spelling, every layout and other element types, at a few shapes.

    Args:
        name: "argmax" or "argmin".

    Yields:
        The cases.
    """
    taking, never = _argext_rows_spellings(name)
    for dtype in ("f64", "f32"):
        for rows, cols in ARGEXT_ROWS_LAYOUT_SHAPES:
            shape = f"{rows}x{cols}"
            expect = _argext_rows_kernel(name, dtype, rows, cols)
            matrix = partial(_argext_matrix, dtype, rows, cols)
            for text, call in taking:
                yield _argext_rows_case(name, f"{text} {dtype} {shape}", matrix, call, expect)
            for text, call in never:
                yield _argext_rows_case(name, f"{text} {dtype} {shape}", matrix, call, ANY)
            for layout, build, takes in _ARGEXT_ROWS_LAYOUTS:
                laid_out = partial(_argext_laid_out, build, dtype, rows, cols)
                layout_expect = expect if takes is True else ANY
                for text, call in taking[:2]:
                    yield _argext_rows_case(name, f"{text} {dtype} {shape} layout={layout}", laid_out, call,
                                            layout_expect)
            for text, call in taking[:2]:
                cube = partial(_argext_cube, dtype, rows, cols)
                yield _argext_rows_case(name, f"{text} {dtype} {shape} as 3-D", cube, call, ANY)
    for other in ("i64", "i32", "u8"):
        for text, call in _argext_rows_spellings(name)[0][:2]:
            yield _argext_rows_case(name, f"{text} {other} 9x3", partial(_argext_matrix, other, 9, 3), call, None)
    for dtype in ("f64", "f32"):
        for text, call in taking[:2]:
            for rows, cols in ((3, 0), (0, 0)):
                yield _argext_rows_case(name, f"{text} {dtype} {rows}x{cols}",
                                        partial(_argext_matrix, dtype, rows, cols), call, None)


def argext_rows_cases(name: str) -> Iterator[Case]:
    """Yield the cases of `argmax` or `argmin` along the last axis of a matrix.

    The function and method hooks take a plain, C-ordered, two-dimensional
    float32 or float64 array with at least one column, `axis` 1 or -1 as a
    Python int, and `out` absent or None; see the binding's
    hk_try_argext_rows. Rows of ARGEXT_ROWS_KERNEL_COLS elements and more go
    to the operation's kernel once per row, narrower ones to the binding's
    own loop.

    Args:
        name: "argmax" or "argmin".

    Yields:
        The cases.
    """
    yield from _argext_rows_value_cases(name)
    yield from _argext_rows_layout_cases(name)


# ------------------------------------------------------------------ unique

# The widest range of values np.unique's narrow kernel is always given: the
# binding's UNIQUE_FREE_SPAN. Above it the range may be as wide as the array
# is long.
UNIQUE_FREE_SPAN = 256
# Wide-range radix deduplication thresholds (UNIQUE_RADIX_* in hook_function.c).
UNIQUE_RADIX_MIN_N = 256
UNIQUE_RADIX_SAMPLE = 256
UNIQUE_RADIX_MIN_DISTINCT = 248
# Element counts of the sweep over ranges: either side of the free range, of
# the size from which the lock is released, and of the kernel's chunk of 64.
UNIQUE_SIZES = (1, 2, 16, 63, 64, 65, 255, 256, 257, 1000, 8191, 8192, 8193, 100003)
# Range widths of the sweep, as functions of the element count: name -> width.
_UNIQUE_WIDTHS: dict[str, Callable[[int], int]] = {
    "1": lambda n: 1,
    "2": lambda n: 2,
    "10": lambda n: 10,
    "64": lambda n: 64,
    "65": lambda n: 65,
    "256": lambda n: UNIQUE_FREE_SPAN,
    "257": lambda n: UNIQUE_FREE_SPAN + 1,
    "n": lambda n: n,
    "n+1": lambda n: n + 1,
    "1000000": lambda n: 1_000_000,
}
# Where each range starts: name -> its first value, given its width.
_UNIQUE_STARTS: dict[str, Callable[[int], int]] = {
    "0": lambda width: 0,
    "-5": lambda width: -5,
    "1000": lambda width: 1000,
    "int64 min": lambda width: _INT64_MIN,
    "int64 max": lambda width: _INT64_MAX - width + 1,
}
# The kernels of np.unique with flags: the counts, taken for every flag, and
# the inverse, which runs as well when the inverse is asked for. A case
# expects the second for a call that asks for the inverse.
UNIQUE_COUNTS = "unique_counts_i64"
UNIQUE_INVERSE = "unique_inverse_i64"
# The calls swept over every range and value class: the plain call, the
# counts alone, and every part at once, each with the kernel that must take
# it on a narrow range.
_UNIQUE_SWEEP: tuple[tuple[str, Callable, str], ...] = (
    ("np.unique(x)", np.unique, "unique_i64"),
    ("np.unique(x, return_counts=True)", partial(np.unique, return_counts=True), UNIQUE_COUNTS),
    ("np.unique(x, True, True, True)",
     partial(np.unique, return_index=True, return_inverse=True, return_counts=True), UNIQUE_INVERSE),
)
# Element types next to int64 and int32 that np.unique accepts and that have no kernel.
_UNIQUE_NEIGHBOURS = ("u64", "u8", "i16", "bool", "f64")
# Layouts that reach the kernel: plain arrays, and arrays the binding copies
# in C order first, as NumPy's flatten() does. The others (another byte
# order, a subclass, a memory map, a list, a 0-d array) are NumPy's; a
# masked array is NumPy's to route.
_UNIQUE_COPIED = frozenset({"strided", "reversed", "fortran_rows"})


def _unique_takes(x: np.ndarray) -> bool:
    """Say whether the binding takes `np.unique(x)` narrow kernel for an int64/int32 array.

    It is the binding's rule written again in NumPy: at least one element,
    and the largest minus the smallest less than the element count or
    UNIQUE_FREE_SPAN, whichever is more.

    Args:
        x: The array's values, of any shape.

    Returns:
        True when the narrow kernel must take the call.
    """
    if x.size == 0:
        return False
    return int(x.max()) - int(x.min()) < max(x.size, UNIQUE_FREE_SPAN)


def _unique_radix_taken(x: np.ndarray, want_index: bool, want_inverse: bool, want_counts: bool = False) -> bool:
    """Mirror unique_radix routing in hook_function.c for wide-range int64/int32."""
    n = x.size
    if n < UNIQUE_RADIX_MIN_N or n >= (1 << 26):
        return False
    if want_index or want_inverse:
        return True
    if want_counts and not ON_ARM64:
        return False
    flat = np.ascontiguousarray(x).ravel()
    step = n // UNIQUE_RADIX_SAMPLE
    sample = flat[np.arange(UNIQUE_RADIX_SAMPLE) * step]
    return int(np.unique(sample).size) >= UNIQUE_RADIX_MIN_DISTINCT


def _unique_expect_for(dtype: str, x: np.ndarray, kernel: str) -> str | None:
    """Return the exact unique kernel/loop name for `x` given its narrow kernel name `kernel`."""
    if dtype not in ("i64", "i32") or x.size == 0:
        return None
    if _unique_takes(x):
        return kernel if dtype == "i64" else kernel.replace("_i64", "_i32")
    want_index = kernel == UNIQUE_COUNTS or kernel == UNIQUE_INVERSE
    want_inverse = kernel == UNIQUE_INVERSE
    want_counts = kernel == UNIQUE_COUNTS
    # Note: UNIQUE_COUNTS is shared by return_counts=True and return_index=True in
    # _UNIQUE_SWEEP; callers wanting exact wide-range routing for return_counts
    # alone call _unique_expect_flags directly.
    if _unique_radix_taken(x, want_index, want_inverse, want_counts):
        return f"unique_radix_{dtype}"
    return None


def _unique_expect_flags(dtype: str, x: np.ndarray, want_index: bool, want_inverse: bool,
                         want_counts: bool) -> str | None:
    """Return the exact unique kernel or radix loop name for explicit return flags."""
    if dtype not in ("i64", "i32") or x.size == 0:
        return None
    if _unique_takes(x):
        if want_inverse:
            return f"unique_inverse_{dtype}"
        if want_index or want_counts:
            return f"unique_counts_{dtype}"
        return f"unique_{dtype}"
    if _unique_radix_taken(x, want_index, want_inverse, want_counts):
        return f"unique_radix_{dtype}"
    return None


def _unique_expect(dtype: str, variant: Variant, x: np.ndarray, kernel: str) -> str | None:
    """Return the kernel for a call of `np.unique` on `x` laid out as `variant`, or None or ANY.

    Args:
        dtype: Element type as a spec name.
        variant: How the array is laid out.
        x: The array's values, contiguous.
        kernel: The kernel that takes the call on a narrow range: unique_i64
            for the plain call, UNIQUE_COUNTS or UNIQUE_INVERSE for one with
            flags.

    Returns:
        `kernel` (or its i32 / radix counterpart), None when NumPy must answer,
        or ANY for a masked array.
    """
    if not variant.predictable:
        return ANY
    if dtype not in ("i64", "i32") or not (variant.plain or variant.name in _UNIQUE_COPIED):
        return None
    built = variant.build(x)
    return _unique_expect_for(dtype, np.asarray(built), kernel)


def _labels(n: int, width: int, start: int) -> np.ndarray:
    """Build n int64 values in [start, start + width), with both ends present when n allows.

    Args:
        n: Element count.
        width: Width of the range, at least 1.
        start: Its first value.

    Returns:
        A contiguous one-dimensional int64 array.
    """
    offsets = np.random.default_rng([SEED, n, width]).integers(0, width, n, dtype=np.uint64)
    if n >= 2:
        offsets[0], offsets[-1] = width - 1, 0
    return (offsets + np.uint64(start % (1 << 64))).view(np.int64)


def _unique_range_cases() -> Iterator[Case]:
    """Yield the calls of _UNIQUE_SWEEP on int64 values of each range width and start, at every size of UNIQUE_SIZES.

    Yields:
        The cases, each taken when its range is narrow enough or wide radix applies.
    """
    flags_of = {
        "unique_i64": (False, False, False),
        UNIQUE_COUNTS: (False, False, True),
        UNIQUE_INVERSE: (True, True, True),
    }
    for n, (width_name, width_of), (start_name, start_of), (text, call, kernel) in itertools.product(
            UNIQUE_SIZES, _UNIQUE_WIDTHS.items(), _UNIQUE_STARTS.items(), _UNIQUE_SWEEP):
        width = width_of(n)
        maker = partial(_labels, n, width, start_of(width))
        wi, wv, wc = flags_of[kernel]
        yield Case("unique", f"{text} i64 n={n} width={width_name} from={start_name}", partial(_made, maker),
                   call, _unique_expect_flags("i64", maker(), wi, wv, wc))


def _unique_value_cases() -> Iterator[Case]:
    """Yield the calls of _UNIQUE_SWEEP on every value class of the judge, and of the kernel's spec, at every size.

    Yields:
        The cases. Wide-range high-cardinality arrays route to unique_radix_*.
    """
    flags_of = {
        "unique_i64": (False, False, False),
        UNIQUE_COUNTS: (False, False, True),
        UNIQUE_INVERSE: (True, True, True),
    }
    for dtype in ("i64", "i32"):
        for (_, _, label, maker), (text, call, kernel) in itertools.product(value_arrays(dtype), _UNIQUE_SWEEP):
            wi, wv, wc = flags_of[kernel]
            yield Case("unique", f"{text} {dtype} {label}", partial(_made, maker), call,
                       _unique_expect_flags(dtype, maker(), wi, wv, wc))
        own = spec(f"unique_{dtype}").args[0].classes
        for (cls, build), n, (text, call, kernel) in itertools.product(own.items(), VALUE_SIZES, _UNIQUE_SWEEP):
            maker = partial(_spec_class, build, dtype, n)
            wi, wv, wc = flags_of[kernel]
            yield Case("unique", f"{text} {dtype} n={n} x={cls}", partial(_made, maker), call,
                       _unique_expect_flags(dtype, maker(), wi, wv, wc))


def _unique_wide_cases() -> Iterator[Case]:
    """Yield explicit wide-range int64 and int32 cases covering unique_radix_* routing boundaries."""
    rng = np.random.default_rng(SEED)
    flag_combos = (
        ("np.unique(x)", np.unique, False, False, False),
        ("np.unique(x, return_counts=True)", partial(np.unique, return_counts=True), False, False, True),
        ("np.unique(x, return_index=True)", partial(np.unique, return_index=True), True, False, False),
        ("np.unique(x, return_inverse=True)", partial(np.unique, return_inverse=True), False, True, False),
        ("np.unique(x, True, True, True)",
         partial(np.unique, return_index=True, return_inverse=True, return_counts=True), True, True, True),
    )
    for dtype in ("i64", "i32"):
        info = np.iinfo(np_dtype(dtype))
        for n in (UNIQUE_RADIX_MIN_N - 1, UNIQUE_RADIX_MIN_N, 1000, 10000):
            # Wide high-cardinality: taken when n >= UNIQUE_RADIX_MIN_N.
            hi = rng.integers(info.min, info.max, n, dtype=np_dtype(dtype), endpoint=True)
            # Wide low-cardinality: 10 distinct values spread over >10^9 range.
            step = (int(info.max) - int(info.min)) // 9
            palette = np.array([int(info.min) + k * step for k in range(10)], dtype=np_dtype(dtype))
            lo = palette[rng.integers(0, 10, n)]
            lo[0], lo[-1] = info.min, info.max
            for label, arr in (("wide high-card", hi), ("wide 10 vals", lo)):
                for text, call, wi, wv, wc in flag_combos:
                    yield Case("unique", f"{text} {dtype} n={n} {label}", lambda a=arr: (a.copy(),), call,
                               _unique_expect_flags(dtype, arr, wi, wv, wc))
        # Extreme pair: INT_MIN and INT_MAX repeated across 512 elements (low-card wide).
        extremes = np.where((np.arange(512) & 1) == 0, info.min, info.max).astype(np_dtype(dtype))
        for text, call, wi, wv, wc in flag_combos:
            yield Case("unique", f"{text} {dtype} n=512 extremes", lambda a=extremes: (a.copy(),), call,
                       _unique_expect_flags(dtype, extremes, wi, wv, wc))


def _unique_spellings() -> tuple[tuple[Spelling, str | None], ...]:
    """Return the spellings of np.unique: the ones the binding takes, and the ones that are NumPy's.

    Returns:
        The spellings, each with the kernel that must take it on a narrow
        range, or None for a NEVER one. TAKES ones are the call written in
        the ways NumPy 2.3 to 2.5 accept it, with each flag absent, True or
        False, and the array API's functions that call np.unique by name;
        NEVER ones ask for something else, or give a flag NumPy reads as
        true or false that is not True or False itself.
    """
    plain = "unique_i64"
    return (
        (Spelling("np.unique(x)", np.unique), plain),
        (Spelling("np.unique(ar=x)", lambda x: np.unique(ar=x)), plain),
        (Spelling("np.unique(x, False, False, False)", lambda x: np.unique(x, False, False, False)), plain),
        (Spelling("np.unique(x, False, False, False, None)", lambda x: np.unique(x, False, False, False, None)),
         plain),
        (Spelling("np.unique(x, return_index=False, return_inverse=False, return_counts=False)",
                  lambda x: np.unique(x, return_index=False, return_inverse=False, return_counts=False)), plain),
        (Spelling("np.unique(x, axis=None)", lambda x: np.unique(x, axis=None)), plain),
        (Spelling("np.unique(x, equal_nan=False)", lambda x: np.unique(x, equal_nan=False)), plain),
        (Spelling("np.unique(x, equal_nan=True)", lambda x: np.unique(x, equal_nan=True)), plain),
        (Spelling("np.unique(x, sorted=True)", lambda x: np.unique(x, sorted=True)), plain),
        (Spelling("np.unique(x, return_counts=True)", lambda x: np.unique(x, return_counts=True)), UNIQUE_COUNTS),
        (Spelling("np.unique(x, return_inverse=True)", lambda x: np.unique(x, return_inverse=True)),
         UNIQUE_INVERSE),
        (Spelling("np.unique(x, return_index=True)", lambda x: np.unique(x, return_index=True)), UNIQUE_COUNTS),
        (Spelling("np.unique(x, True, True, True)", lambda x: np.unique(x, True, True, True)), UNIQUE_INVERSE),
        (Spelling("np.unique(x, False, True, False, None)", lambda x: np.unique(x, False, True, False, None)),
         UNIQUE_INVERSE),
        (Spelling("np.unique(x, return_index=True, return_inverse=True)",
                  lambda x: np.unique(x, return_index=True, return_inverse=True)), UNIQUE_INVERSE),
        (Spelling("np.unique(x, return_index=True, return_counts=True)",
                  lambda x: np.unique(x, return_index=True, return_counts=True)), UNIQUE_COUNTS),
        (Spelling("np.unique(x, return_inverse=True, return_counts=True, equal_nan=False)",
                  lambda x: np.unique(x, return_inverse=True, return_counts=True, equal_nan=False)), UNIQUE_INVERSE),
        (Spelling("np.unique(x, return_counts=True, sorted=True)",
                  lambda x: np.unique(x, return_counts=True, sorted=True)), UNIQUE_COUNTS),
        (Spelling("np.unique_counts(x)", np.unique_counts), UNIQUE_COUNTS),
        (Spelling("np.unique_inverse(x)", np.unique_inverse), UNIQUE_INVERSE),
        (Spelling("np.unique_all(x)", np.unique_all), UNIQUE_INVERSE),
        (Spelling("np.unique(x, return_counts=0)", lambda x: np.unique(x, return_counts=0), NEVER), None),
        (Spelling("np.unique(x, return_counts=None)", lambda x: np.unique(x, return_counts=None), NEVER), None),
        (Spelling("np.unique(x, return_inverse=1)", lambda x: np.unique(x, return_inverse=1), NEVER), None),
        (Spelling("np.unique(x, return_index=np.True_)", lambda x: np.unique(x, return_index=np.True_), NEVER),
         None),
        (Spelling("np.unique(x, return_inverse=True, axis=0)",
                  lambda x: np.unique(x, return_inverse=True, axis=0), NEVER), None),
        (Spelling("np.unique(x, return_counts=True, sorted=False)",
                  lambda x: np.unique(x, return_counts=True, sorted=False), NEVER), None),
        (Spelling("np.unique(x, axis=0)", lambda x: np.unique(x, axis=0), NEVER), None),
        (Spelling("np.unique(x, axis=-1)", lambda x: np.unique(x, axis=-1), NEVER), None),
        (Spelling("np.unique(x, sorted=False)", lambda x: np.unique(x, sorted=False), NEVER), None),
        (Spelling("np.unique(x, equal_nan=0)", lambda x: np.unique(x, equal_nan=0), NEVER), None),
        (Spelling("np.unique(x, False, False, False, None, True)",
                  lambda x: np.unique(x, False, False, False, None, True), NEVER), None),
        (Spelling("np.unique(x, bogus=1)", lambda x: np.unique(x, bogus=1), NEVER), None),
        (Spelling("np.unique()", lambda x: np.unique(), NEVER), None),
        (Spelling("np.unique_values(x)", np.unique_values, NEVER), None),
    )


def _unique_variant(maker: Callable[[], np.ndarray], variant: Variant) -> tuple:
    """Build the one argument of a unique layout case: values from `maker` in a variant."""
    return (variant.build(maker()),)


def _unique_layout_cases() -> Iterator[Case]:
    """Yield every spelling of np.unique in every layout, on labels of ten values, for int64 and its neighbours.

    Yields:
        The cases, at LAYOUT_SIZES and on an empty array, which is NumPy's.
    """
    spellings = _unique_spellings()
    for dtype in ("i64", *_UNIQUE_NEIGHBOURS):
        for n, (spelling, kernel) in itertools.product(LAYOUT_SIZES, spellings):
            maker = partial(_ten_labels, dtype, n)
            for variant in variants_for(dtype, n):
                expect = _unique_expect(dtype, variant, maker(), kernel) if spelling.kind == TAKES else None
                yield Case("unique", f"{spelling.text} {dtype} n={n} x=0..9 layout={variant.name}",
                           partial(_unique_variant, maker, variant), spelling.call, expect)
        for spelling, _ in spellings:
            yield Case("unique", f"{spelling.text} {dtype} n=0", partial(_built, dtype, 0, CONTIGUOUS),
                       spelling.call, None)
    for n in LAYOUT_SIZES:
        yield Case("unique", f"np.unique(x) longlong n={n} x=0..9",
                   lambda n=n: (_ten_labels("i64", n).astype(np.longlong),), np.unique, None)


def _ten_labels(dtype: str, n: int) -> np.ndarray:
    """Build n labels from 0 to 9 of an element type: 0 and 1 for bool."""
    values_ = np.random.default_rng([SEED, n]).integers(0, 10, n)
    return (values_ % 2).astype(bool) if dtype == "bool" else values_.astype(np_dtype(dtype))


def unique_cases() -> Iterator[Case]:
    """Yield the cases of `np.unique`.

    The function hook takes narrow-range int64/int32 arrays via unique*_i64 /
    unique*_i32 and wide-range int64/int32 arrays via unique_radix_i64 /
    unique_radix_i32; see the binding's try_unique. Everything else is NumPy's.
    """
    yield from _unique_value_cases()
    yield from _unique_range_cases()
    yield from _unique_wide_cases()
    yield from _unique_layout_cases()
# ---------------------------------------------------------------- inplace

# The binding's loops for adds, subtracts, multiplies and divides whose
# output is their first input, on ARM64 and x86-64 (hook_loop.c), by
# operation and element type. Elsewhere they are not built and every call is
# NumPy's.
INPLACE_KERNELS = {
    ("add", "f64"): "add_inplace_f64", ("subtract", "f64"): "subtract_inplace_f64",
    ("add", "f32"): "add_inplace_f32", ("subtract", "f32"): "subtract_inplace_f32",
    ("multiply", "f64"): "multiply_inplace_f64", ("divide", "f64"): "divide_inplace_f64",
}
# The operations, and the element types each one's loops take.
INPLACE_TYPES = {"add": ("f64", "f32"), "subtract": ("f64", "f32"), "multiply": ("f64",), "divide": ("f64",)}
# The operations whose loops also take a number for the second operand, which
# steps by zero: `w *= 0.9`.
INPLACE_SCALAR_OPERATIONS = ("multiply", "divide")
# The ufunc, the in-place operator and the operator of each.
INPLACE_UFUNCS = {
    "add": (np.add, operator.iadd, operator.add),
    "subtract": (np.subtract, operator.isub, operator.sub),
    "multiply": (np.multiply, operator.imul, operator.mul),
    "divide": (np.divide, operator.itruediv, operator.truediv),
}
# The operator's symbol, as the case labels show it.
INPLACE_SYMBOLS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
# Element types every operation's layouts and spellings are swept on: the
# loops must leave those an operation's loops do not take to NumPy.
INPLACE_SWEPT_TYPES = ("f64", "f32", "i64", "i32")
# The fewest elements the loops take, by element type: INPLACE_MIN_N_F64 and
# INPLACE_MIN_N_F32 in hook_loop.c.
INPLACE_MIN_N = {"f64": 131072, "f32": 65536}
# Bytes the loops handle per step, a cache line of the Apple M1: 16 float64
# or 32 float32 elements.
INPLACE_LINE_BYTES = 128
# The scalar of the case with a scalar operand, which steps by zero.
INPLACE_SCALAR = 0.375
# Layouts on which a plain call must be taken: NumPy hands the loop the
# array's own memory. On the others it may copy first, or not.
INPLACE_TAKEN_LAYOUTS = ("contiguous", "rows")
# Layouts the in-place cases skip: a list or a zero-dimensional array cannot
# be written in place as an operand, and a masked array decides for itself.
INPLACE_SKIPPED_LAYOUTS = ("list", "zero_d", "masked_array")
# A value whose sum with itself overflows, by element type, for the cases
# under np.errstate; its product with itself overflows too, and its
# reciprocal is a divisor that overflows a quotient.
INPLACE_HUGE = {"f64": 1e308, "f32": 3e38}
# A float64 whose square underflows.
INPLACE_TINY = 1e-300
# The numbers the scalar cases multiply and divide by, as their bits where a
# NaN's payload matters: a plain number, zeros of both signs, infinities, a
# subnormal number, a huge one, NumPy's NaN, a signalling NaN and a negative
# quiet NaN with a payload.
INPLACE_SCALARS = (
    ("0.375", np.float64(0.375)), ("0.0", np.float64(0.0)), ("-0.0", np.float64(-0.0)),
    ("inf", np.float64(np.inf)), ("-inf", np.float64(-np.inf)), ("5e-324", np.float64(5e-324)),
    ("1e308", np.float64(1e308)), ("nan", np.float64(np.nan)),
    ("signalling NaN", np.uint64(0x7FF4000000000001).view(np.float64)),
    ("negative NaN with a payload", np.uint64(0xFFF8000000000123).view(np.float64)),
)
# Columns of the matrix whose rows are each divided by their own sum, as a
# softmax does: wider than the float64 loops' minimum, so each row reaches a
# loop with a number for its second operand.
INPLACE_WIDE_ROW = 131072 + 17
# Shape of the matrix of the case that reproduces the gradient step of
# mlp_train, by element type: a product on several threads, then w -= b.
# Accelerate multiplies a float32 matrix of 784 x 256 by the batch on one
# thread, so the float32 case has a wider one, which it threads.
INPLACE_MATRIX = {"f64": (784, 256), "f32": (784, 1024)}
# Rows of the batch the matrix is multiplied by.
INPLACE_BATCH = 128
# The factor of the weight-decay case, `w *= 0.9`.
INPLACE_DECAY = 0.9


def _inplace_sizes(dtype: str) -> tuple[int, ...]:
    """Return the sizes of the sweep over values for one element type.

    Args:
        dtype: "f64" or "f32".

    Returns:
        The general sweep, and the sizes around the type's limit, which is a
        multiple of the loops' step of one line, with the sizes above it
        ending in a part step.
    """
    line = INPLACE_LINE_BYTES // np_dtype(dtype).itemsize
    limit = INPLACE_MIN_N[dtype]
    return tuple(sorted({*VALUE_SIZES, *(limit + d for d in (-1, 0, 1, line - 1, line + 1))}))


def _inplace_layout_sizes(dtype: str) -> tuple[int, ...]:
    """Return the sizes of the sweep over layouts and spellings for one element type.

    Args:
        dtype: One of INPLACE_SWEPT_TYPES: a type without a minimum of its
            own is swept at float64's sizes.

    Returns:
        Empty, the general sizes, and the type's limit and one below it.
    """
    limit = INPLACE_MIN_N.get(dtype, INPLACE_MIN_N["f64"])
    return (0, *LAYOUT_SIZES, limit - 1, limit)


def _inplace_expect(operation: str, dtype: str, n: int) -> str | None:
    """Say whether a loop takes a plain in-place call of `operation` on `n` elements of `dtype`.

    Args:
        operation: A key of INPLACE_TYPES.
        dtype: Element type as a spec name.
        n: Element count.

    Returns:
        The loop's name, or None where the loops are not built, for an element
        type the operation's loops do not take, or when the array has fewer
        elements than the type's INPLACE_MIN_N.
    """
    if not HAS_INPLACE_LOOPS or dtype not in INPLACE_TYPES[operation] or n < INPLACE_MIN_N[dtype]:
        return None
    return INPLACE_KERNELS[operation, dtype]


def _pair(dtype: str, n: int, w_class: str, b_class: str, w_variant: Variant = CONTIGUOUS,
          b_variant: Variant = CONTIGUOUS) -> tuple:
    """Build the two operands of an in-place case.

    Args:
        dtype: Element type as a spec name.
        n: Element count of each.
        w_class: Value class of the array written to.
        b_class: Value class of the other.
        w_variant: Layout of the array written to.
        b_variant: Layout of the other.

    Returns:
        (w, b).
    """
    w = _build_values(w_variant, dtype, n, w_class, n // 2, "w")
    b = _build_values(b_variant, dtype, n, b_class, n // 3, "b")
    return w, b


def _nan_pair(dtype: str, n: int) -> tuple:
    """Build two operands of a float type that both hold NaNs, of different payloads and signs."""
    return unusual_nans(dtype, n), np.roll(unusual_nans(dtype, n), 1)


def _in_place(operation: str, w, b):
    """Call `w += b`, or the in-place operator of another operation, and return what it returns."""
    return INPLACE_UFUNCS[operation][1](w, b)


def _ufunc_out(operation: str, w, b):
    """Call `np.add(w, b, out=w)` or the same for subtract."""
    return INPLACE_UFUNCS[operation][0](w, b, out=w)


def _ufunc_out_second(operation: str, w, b):
    """Call `np.add(b, w, out=w)`: the output is the second input."""
    return INPLACE_UFUNCS[operation][0](b, w, out=w)


def _ufunc_new(operation: str, w, b):
    """Call `np.add(w, b)`, into a new array."""
    return INPLACE_UFUNCS[operation][0](w, b)


def _with_itself(operation: str, w, b):
    """Call `w += w`, or the same of another operation."""
    return INPLACE_UFUNCS[operation][1](w, w)


def _scalar(operation: str, w, b):
    """Call `w += 0.375`: a scalar operand steps by zero."""
    return INPLACE_UFUNCS[operation][1](w, INPLACE_SCALAR)


def _by_number(operation: str, number: np.float64, w, b):
    """Call `w *= number`, or the same of another operation; b is not used.

    Args:
        operation: A key of INPLACE_UFUNCS.
        number: The second operand, an np.float64 so that its bits reach the
            loop as they are.
        w: The array written to.
        b: Not used.

    Returns:
        What the operator returns.
    """
    return INPLACE_UFUNCS[operation][1](w, number)


def _by_row_sums(operation: str, w, b):
    """Call `m /= m.sum(axis=1, keepdims=True)` on a matrix of two wide rows: each row by its own sum."""
    rows = w.reshape(2, -1)
    INPLACE_UFUNCS[operation][1](rows, rows.sum(axis=1, keepdims=True))
    return w


def _wide_rows() -> tuple:
    """Build the matrix of two rows of INPLACE_WIDE_ROW float64 elements, flattened, and an unused operand."""
    w = values("f64", 2 * INPLACE_WIDE_ROW, arg="w")
    return w, w[:1].copy()


def _shifted(operation: str, w, b):
    """Call `w[1:] += w[:-1]`: operands that overlap by all but one element."""
    INPLACE_UFUNCS[operation][1](w[1:], w[:-1])
    return w


def _shifted_back(operation: str, w, b):
    """Call `np.add(w[:-1], w[1:], out=w[:-1])`: the second input starts one element after the output."""
    INPLACE_UFUNCS[operation][0](w[:-1], w[1:], out=w[:-1])
    return w


def _elided(operation: str, w, b):
    """Call `(w * 1.0) + b`: NumPy may add into the temporary in place, which the loop then takes."""
    temporary = w * 1.0
    return INPLACE_UFUNCS[operation][2](temporary, b)


def _reduce(operation: str, w, b):
    """Call `np.add.reduce(w)`: the accumulator steps by zero."""
    return INPLACE_UFUNCS[operation][0].reduce(w)


def _accumulate(operation: str, w, b):
    """Call `np.add.accumulate(w)`: each output is the next element's first input, one element apart."""
    return INPLACE_UFUNCS[operation][0].accumulate(w)


def _column_sums(operation: str, w, b):
    """Call `np.add.reduce(rows, axis=0)` on a matrix: NumPy may add row after row into the result."""
    return INPLACE_UFUNCS[operation][0].reduce(w.reshape(-1, COLUMNS), axis=0)


def _broadcast_row(operation: str, w, b):
    """Call `rows += b[:COLUMNS]`: one row added to every row of a matrix."""
    rows = w.reshape(-1, COLUMNS)
    INPLACE_UFUNCS[operation][1](rows, b[:COLUMNS])
    return w


def _errstate(setting: str, operation: str, w, b):
    """Call `w += b` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        operation: A key of INPLACE_UFUNCS.
        w: The array written to.
        b: The other.

    Returns:
        What the operator returns.
    """
    with np.errstate(all=setting):
        return INPLACE_UFUNCS[operation][1](w, b)


def _overflowing(operation: str, dtype: str, n: int) -> tuple:
    """Build operands of a float type whose sum, difference, product or quotient overflows at every third element."""
    w, b = values(dtype, n, arg="w"), values(dtype, n, arg="b")
    huge = INPLACE_HUGE[dtype]
    w[::3] = huge
    b[::3] = {"add": huge, "subtract": -huge, "multiply": huge, "divide": 1 / huge}[operation]
    return w, b


def _underflowing(n: int) -> tuple:
    """Build float64 operands whose product underflows, and whose quotient by the second overflows, at every third element."""
    w, b = values("f64", n, arg="w"), values("f64", n, arg="b")
    w[::3] = INPLACE_TINY
    b[::3] = INPLACE_TINY
    return w, b


def _dividing_by_zero(n: int) -> tuple:
    """Build float64 operands whose second is a zero of either sign at every third element, and the first a zero at every ninth."""
    w, b = values("f64", n, arg="w"), values("f64", n, arg="b")
    b[::3] = 0.0
    b[1::6] = -0.0
    w[::9] = 0.0
    return w, b


def _after_product(operation: str, w, b):
    """Multiply a batch by `w` with the BLAS, as a training loop does, then update `w` in place.

    Args:
        operation: A key of INPLACE_UFUNCS.
        w: The weights, of INPLACE_MATRIX's shape for their type.
        b: The update, of the same shape and type.

    Returns:
        w after the update, and the product, so both are compared.
    """
    batch = values("f64", INPLACE_BATCH * w.shape[0], arg="x").reshape(INPLACE_BATCH, w.shape[0]).astype(w.dtype)
    product = batch @ w
    INPLACE_UFUNCS[operation][1](w, b)
    return w, product


def _decay_after_product(w, b):
    """Multiply a batch by `w` with the BLAS, then decay `w` in place, `w *= 0.9`: weight decay.

    Args:
        w: The weights, of INPLACE_MATRIX's float64 shape.
        b: Not used.

    Returns:
        w after the decay, and the product.
    """
    batch = values("f64", INPLACE_BATCH * w.shape[0], arg="x").reshape(INPLACE_BATCH, w.shape[0])
    product = batch @ w
    w *= INPLACE_DECAY
    return w, product


def _matrix_pair(dtype: str) -> tuple:
    """Build the weights and the update of the gradient-step case for one element type."""
    shape = INPLACE_MATRIX[dtype]
    size = shape[0] * shape[1]
    return values(dtype, size, arg="w").reshape(shape), values(dtype, size, arg="b").reshape(shape)


def inplace_cases() -> Iterator[Case]:
    """Yield the cases of adds, subtracts, multiplies and divides whose output is their first input.

    On ARM64 the binding's loops take a call on float64, and for an add or a
    subtract on float32, when the output is the first input, all three
    operands step by one element and the second input is the output or
    shares no byte with it: `w += b`, `w -= b`, `np.multiply(w, b, out=w)`,
    `w /= w`, and an operation NumPy makes in place into a temporary. A
    multiply or a divide also takes a number for the second operand, which
    steps by zero: `w *= 0.9`. A reduction, an accumulation, a number for an
    add or a subtract, a strided or byte-swapped operand, and every other
    element type are NumPy's. On other architectures every call is NumPy's.
    """
    for operation, dtypes in INPLACE_TYPES.items():
        call = partial(_in_place, operation)
        symbol = INPLACE_SYMBOLS[operation]
        text = f"w {symbol}= b"
        for dtype in dtypes:
            yield from _inplace_value_cases(operation, dtype, call, text)
        if operation in INPLACE_SCALAR_OPERATIONS:
            yield from _inplace_scalar_cases(operation)
        spellings = (
            (text, call, TAKES),
            (f"np.{operation}(w, b, out=w)", partial(_ufunc_out, operation), TAKES),
            (f"w {symbol}= w", partial(_with_itself, operation), TAKES),
            (f"np.{operation}(b, w, out=w)", partial(_ufunc_out_second, operation), NEVER),
            (f"np.{operation}(w, b)", partial(_ufunc_new, operation), NEVER),
            (f"w {symbol}= 0.375", partial(_scalar, operation),
             TAKES if operation in INPLACE_SCALAR_OPERATIONS else NEVER),
            (f"np.{operation}.reduce(w)", partial(_reduce, operation), NEVER),
            (f"np.{operation}.accumulate(w)", partial(_accumulate, operation), NEVER),
            (f"w[1:] {symbol}= w[:-1]", partial(_shifted, operation), MAYBE),
            (f"np.{operation}(w[:-1], w[1:], out=w[:-1])", partial(_shifted_back, operation), MAYBE),
            (f"(w * 1.0) {symbol} b", partial(_elided, operation), MAYBE),
            (f"np.{operation}.reduce(rows, axis=0)", partial(_column_sums, operation), MAYBE),
            (f"rows {symbol}= b[:{COLUMNS}]", partial(_broadcast_row, operation), MAYBE),
        )
        for dtype in INPLACE_SWEPT_TYPES:
            yield from _inplace_layout_cases(operation, dtype, spellings)
        for dtype in dtypes:
            rows, cols = INPLACE_MATRIX[dtype]
            yield Case("inplace", f"x @ w, then {text}, on {rows} x {cols} {dtype}", partial(_matrix_pair, dtype),
                       partial(_after_product, operation), _inplace_expect(operation, dtype, rows * cols))
            # Large enough for NumPy's elision of temporaries, which may then
            # make the operation in place into the temporary.
            yield Case("inplace", f"(w * 1.0) {symbol} b on {rows} x {cols} {dtype}", partial(_matrix_pair, dtype),
                       partial(_elided, operation), ANY if ON_ARM64 else None)
    rows, cols = INPLACE_MATRIX["f64"]
    yield Case("inplace", f"x @ w, then w *= {INPLACE_DECAY}, on {rows} x {cols} f64", partial(_matrix_pair, "f64"),
               _decay_after_product, _inplace_expect("multiply", "f64", rows * cols))


def _inplace_value_cases(operation: str, dtype: str, call: Callable, text: str) -> Iterator[Case]:
    """Yield the sweep over values of `w += b`, or the same of another operation, on one float type.

    Args:
        operation: A key of INPLACE_TYPES.
        dtype: An element type the operation's loops take.
        call: Runs the in-place operator on (w, b).
        text: The statement, as the case labels show it.

    Yields:
        Every value class in either operand at every size of the type's
        sweep, NaNs of unusual payloads in both, and an overflow under each
        setting of np.errstate; for a multiply, an underflow too, and for a
        divide, division by zeros of both signs.
    """
    plain, positional = judge_cases.classes(dtype)
    flagging = [("overflowing every third", partial(_overflowing, operation, dtype))]
    if operation == "multiply":
        flagging.append(("underflowing every third", _underflowing))
    if operation == "divide":
        flagging.append(("dividing by zero every third", _dividing_by_zero))
        flagging.append(("overflowing by a tiny divisor every third", _underflowing))
    for n in _inplace_sizes(dtype):
        expect = _inplace_expect(operation, dtype, n)
        for cls in (*plain, *positional):
            yield Case("inplace", f"{text} {dtype} n={n} w={cls}", partial(_pair, dtype, n, cls, judge_cases.RANDOM),
                       call, expect)
            yield Case("inplace", f"{text} {dtype} n={n} b={cls}", partial(_pair, dtype, n, judge_cases.RANDOM, cls),
                       call, expect)
        yield Case("inplace", f"{text} {dtype} n={n} both=signalling and negative NaNs", partial(_nan_pair, dtype, n),
                   call, expect)
        for label, make in flagging:
            for setting in ("raise", "warn", "ignore"):
                yield Case("inplace", f"np.errstate(all={setting!r}) {text} {dtype} n={n} {label}",
                           partial(make, n), partial(_errstate, setting, operation), expect)


def _inplace_scalar_cases(operation: str) -> Iterator[Case]:
    """Yield the sweep over values of `w *= number` or `w /= number` on float64.

    Args:
        operation: One of INPLACE_SCALAR_OPERATIONS.

    Yields:
        Every value class of w by 0.375, and random w and w with NaNs of
        unusual payloads by each of INPLACE_SCALARS, at every size of the
        float64 sweep, each also under np.errstate(all="raise"); and each row
        of a matrix of two wide rows by its own sum.
    """
    symbol = INPLACE_SYMBOLS[operation]
    plain, positional = judge_cases.classes("f64")
    for n in _inplace_sizes("f64"):
        expect = _inplace_expect(operation, "f64", n)
        by_default = partial(_by_number, operation, np.float64(INPLACE_SCALAR))
        for cls in (*plain, *positional):
            yield Case("inplace", f"w {symbol}= {INPLACE_SCALAR} f64 n={n} w={cls}",
                       partial(_pair, "f64", n, cls, judge_cases.RANDOM), by_default, expect)
        for label, number in INPLACE_SCALARS:
            by_number = partial(_by_number, operation, number)
            yield Case("inplace", f"w {symbol}= {label} f64 n={n}", partial(_pair, "f64", n, judge_cases.RANDOM,
                       judge_cases.RANDOM), by_number, expect)
            yield Case("inplace", f"w {symbol}= {label} f64 n={n} w=signalling and negative NaNs",
                       partial(_nan_pair, "f64", n), by_number, expect)
            yield Case("inplace", f"np.errstate(all='raise') w {symbol}= {label} f64 n={n}",
                       partial(_pair, "f64", n, judge_cases.RANDOM, judge_cases.RANDOM),
                       partial(_errstate_number, operation, number), expect)
    yield Case("inplace", f"m {symbol}= m.sum(axis=1, keepdims=True) on 2 x {INPLACE_WIDE_ROW} f64", _wide_rows,
               partial(_by_row_sums, operation), _inplace_expect(operation, "f64", INPLACE_WIDE_ROW))


def _errstate_number(operation: str, number: np.float64, w, b):
    """Call `w *= number`, or the same of another operation, with every floating-point error raised.

    Args:
        operation: A key of INPLACE_UFUNCS.
        number: The second operand.
        w: The array written to.
        b: Not used.

    Returns:
        What the operator returns.
    """
    with np.errstate(all="raise"):
        return INPLACE_UFUNCS[operation][1](w, number)


def _inplace_layout_cases(operation: str, dtype: str, spellings: tuple) -> Iterator[Case]:
    """Yield every spelling of an in-place operation on every layout of one element type.

    Args:
        operation: A key of INPLACE_TYPES.
        dtype: One of INPLACE_SWEPT_TYPES, taken by the operation's loops or not.
        spellings: (label, call, kind) triples, kind saying whether a loop
            TAKES the plain call, NEVER takes it, or MAYBE does.

    Yields:
        One case per spelling, size and layout.
    """
    for n in _inplace_layout_sizes(dtype):
        takes = _inplace_expect(operation, dtype, n)
        for spelling_text, spelling_call, kind in spellings:
            for variant in variants_for(dtype, n):
                if variant.name in INPLACE_SKIPPED_LAYOUTS:
                    continue
                expect = None
                # A reduction down the rows of a matrix may combine each row
                # into the result in place, which the loop takes.
                if spelling_call.func is _reduce and variant.dims == 2 and takes:
                    expect = ANY
                elif kind != NEVER and takes:
                    taken = kind == TAKES and variant.name in INPLACE_TAKEN_LAYOUTS
                    expect = takes if taken else ANY
                yield Case("inplace", f"{spelling_text} {dtype} n={n} layout={variant.name}",
                           partial(_pair, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM, variant, variant),
                           spelling_call, expect)


# ---------------------------------------------------------------- compare

# The float64 comparisons whose `dd->?` loops the binding replaces on ARM64
# (hook_loop.c): the ufunc, its Python operator and the operator's symbol.
# Elsewhere the loops are not built and every call is NumPy's.
COMPARE_UFUNCS = {
    "less": (np.less, operator.lt, "<"),
    "less_equal": (np.less_equal, operator.le, "<="),
    "greater": (np.greater, operator.gt, ">"),
    "greater_equal": (np.greater_equal, operator.ge, ">="),
    "equal": (np.equal, operator.eq, "=="),
    "not_equal": (np.not_equal, operator.ne, "!="),
}
# The comparison Python makes of `number OP x` when the number is a Python
# float or int, whose own operator gives up on an array: `0.5 < x` is
# `x > 0.5`, served by greater's loop. A NumPy number compares itself, so
# `np.float64(0.5) < x` is `np.less(0.5, x)`, served by less's.
COMPARE_REFLECTED = {
    "less": "greater", "less_equal": "greater_equal", "greater": "less", "greater_equal": "less_equal",
    "equal": "equal", "not_equal": "not_equal",
}
# Sizes of the sweep over values: every size up to past two steps of the
# loops (16 elements), the neighbours of larger powers of two, and sizes from
# which NumPy releases the interpreter lock and the ufunc lane stops.
COMPARE_SIZES = (*range(1, 35), 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 1025,
                 8191, 8192, 8193, 16383, 16384, 16385, 20000, 100003)
# Fewer sizes, for the sweeps over numbers, spellings and layouts.
COMPARE_FEW_SIZES = (1, 2, 15, 16, 17, 31, 32, 33, 100, 1000, 8193, 20000, 100003)
# Sizes of the layout sweep: no elements, and LAYOUT_SIZES.
COMPARE_LAYOUT_SIZES = (0, *LAYOUT_SIZES)
# Numbers the arrays are compared with, as np.float64 so that a NaN keeps its
# bits: a plain number, zeros of both signs, infinities, the smallest
# subnormal, a huge number, NumPy's NaN, a signalling NaN and a negative quiet
# NaN with a payload.
COMPARE_NUMBERS = (
    ("0.5", np.float64(0.5)), ("0.0", np.float64(0.0)), ("-0.0", np.float64(-0.0)),
    ("inf", np.float64(np.inf)), ("-inf", np.float64(-np.inf)), ("5e-324", np.float64(5e-324)),
    ("1e308", np.float64(1e308)), ("nan", np.float64(np.nan)),
    ("signalling NaN", np.uint64(0x7FF4000000000001).view(np.float64)),
    ("negative NaN with a payload", np.uint64(0xFFF8000000000123).view(np.float64)),
)
# Bit patterns of the special values every pair of which the grid case
# compares: zeros of both signs, infinities, the smallest subnormal of both
# signs, the largest number, 0.5 and -0.5, NumPy's NaN, a signalling NaN of
# either sign, and a negative quiet NaN with a payload.
COMPARE_SPECIAL_BITS = (
    0x0000000000000000, 0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000,
    0x0000000000000001, 0x8000000000000001, 0x7FEFFFFFFFFFFFFF, 0x3FE0000000000000, 0xBFE0000000000000,
    0x7FF8000000000000, 0x7FF4000000000001, 0xFFF4000000000001, 0xFFF8000000000123,
)
# Layouts on which a call is taken: NumPy hands the loop the operands' own
# memory with steps of one element (Fortran order and C order alike), or
# converts a list to such an array first. A memory-mapped array and a
# subclass are ndarrays to the loop.
COMPARE_TAKEN_LAYOUTS = ("contiguous", "readonly", "memmap", "subclass", "rows", "fortran_rows", "list")
# Layouts the loops never see with steps they take: every second element.
COMPARE_DECLINED_LAYOUTS = ("strided",)
# The layout of every second element.
_STRIDED = next(variant for variant in VARIANTS if variant.name == "strided")
# Shapes of the broadcasting cases: a matrix against a row of it, against a
# column, a column against a row (an outer comparison), and a short
# matrix of long rows against a column.
COMPARE_BROADCASTS = (((300, 41), (41,)), ((300, 41), (300, 1)), ((300, 1), (1, 41)), ((3, 7000), (3, 1)))
# The judge's value class with NaNs among random values.
COMPARE_NAN_CLASS = "nan_some"
# The factor random values in [0, 1) are scaled by before they are truncated
# to an integer type, for the cases of mixed element types.
COMPARE_INTEGER_SCALE = 100.0
# np.errstate settings the cases on NaNs run under. np.errstate(all="call")
# and all="log" are left to the ufunc lane's cases: the loops' answer to them
# is the same as to "warn", a flag left set or not.
COMPARE_ERRSTATES = ("raise", "warn", "ignore")


def _compare_kernel(name: str) -> str | None:
    """Return the loop that takes a plain call of comparison `name` on float64, or None where it is not built."""
    return f"{name}_f64" if ON_ARM64 else None


def _compare_pair(n: int, x_class: str, y_class: str, x_variant: Variant = CONTIGUOUS,
                  y_variant: Variant = CONTIGUOUS) -> tuple:
    """Build the two float64 operands of an array-against-array case.

    Args:
        n: Element count of each.
        x_class: Value class of the first.
        y_class: Value class of the second.
        x_variant: Layout of the first.
        y_variant: Layout of the second.

    Returns:
        (x, y).
    """
    x = _build_values(x_variant, "f64", n, x_class, n // 2, "x")
    y = _build_values(y_variant, "f64", n, y_class, n // 3, "y")
    return x, y


def _compare_ties(n: int) -> tuple:
    """Build float64 operands equal at every second element, with zeros of both signs among the ties.

    Args:
        n: Element count of each.

    Returns:
        (x, y): y is x with every second element, from the second, replaced
        by other random values, and with -0.0 where x holds +0.0 at every
        fifth element.
    """
    x = values("f64", n, arg="x")
    y = x.copy()
    y[1::2] = values("f64", n, arg="y")[1::2]
    x[::5] = 0.0
    y[::5] = -0.0
    return x, y


def _compare_unusual_nans(n: int) -> tuple:
    """Build float64 operands that both hold signalling and negative NaNs with payloads, at different positions."""
    return unusual_nans("f64", n), np.roll(unusual_nans("f64", n), 1)


def _compare_grid(count: int) -> tuple:
    """Build operands that between them hold every ordered pair of COMPARE_SPECIAL_BITS, cut to `count` elements.

    Args:
        count: Element count, at most the number of pairs.

    Returns:
        (x, y).
    """
    bits = np.array(COMPARE_SPECIAL_BITS, dtype=np.uint64)
    x, y = np.meshgrid(bits, bits)
    return x.ravel()[:count].view(np.float64).copy(), y.ravel()[:count].view(np.float64).copy()


def _compare_number_operand(n: int, unusual: bool) -> tuple:
    """Build the array of an array-against-number case: random values, or NaNs of unusual payloads among them.

    Args:
        n: Element count.
        unusual: Whether signalling and negative NaNs are spread through it.

    Returns:
        (x, an unused operand), so that the calls take the same arguments
        as an array-against-array case.
    """
    x = unusual_nans("f64", n) if unusual else values("f64", n, judge_cases.RANDOM, 0, "x")
    return x, x[:1].copy()


def _ufunc_arrays(name: str, x, y):
    """Call `np.less(x, y)`, or the ufunc of another comparison."""
    return COMPARE_UFUNCS[name][0](x, y)


def _operator_arrays(name: str, x, y):
    """Call `x < y`, or the operator of another comparison."""
    return COMPARE_UFUNCS[name][1](x, y)


def _ufunc_number(name: str, number: object, x, y):
    """Call `np.less(x, number)`; y is not used."""
    return COMPARE_UFUNCS[name][0](x, number)


def _ufunc_number_first(name: str, number: object, x, y):
    """Call `np.less(number, x)`: the number is the first operand; y is not used."""
    return COMPARE_UFUNCS[name][0](number, x)


def _operator_number(name: str, number: object, x, y):
    """Call `x < number`; y is not used."""
    return COMPARE_UFUNCS[name][1](x, number)


def _operator_number_first(name: str, number: object, x, y):
    """Call `number < x`, which Python turns into `x > number`; y is not used."""
    return COMPARE_UFUNCS[name][1](number, x)


def _compare_errstate(setting: str, call: Callable, x, y):
    """Make a comparison with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise".
        call: Makes the comparison on (x, y).
        x: The first operand.
        y: The second.

    Returns:
        What the call returns.
    """
    with np.errstate(all=setting):
        return call(x, y)


def _compare_into(name: str, kind: str, x, y):
    """Call `np.less(x, y, out=...)` with an output of one kind, and return the result and the output.

    Args:
        name: A key of COMPARE_UFUNCS.
        kind: "fresh", a new bool array; "strided", every second element of
            a bool array; "float", a float64 array, which NumPy casts the
            answers into; "overlapping", the bytes of x seen as bools, which
            NumPy copies x out of first; "where", a bool array written only
            where x > 0; "readonly", which NumPy refuses.
        x: The first operand.
        y: The second.

    Returns:
        (the result, the output), so that both are compared.
    """
    n = len(x)
    if kind == "fresh":
        out = np.zeros(n, np.bool_)
    elif kind == "strided":
        out = np.zeros(2 * n, np.bool_)[::2]
    elif kind == "float":
        out = np.full(n, 7.0)
    elif kind == "overlapping":
        out = x.view(np.bool_)[:n]
    elif kind == "where":
        out = np.zeros(n, np.bool_)
        return COMPARE_UFUNCS[name][0](x, y, out=out, where=x > 0), out
    else:
        out = np.zeros(n, np.bool_)
        out.flags.writeable = False
    return COMPARE_UFUNCS[name][0](x, y, out=out), out


# What each kind of output of _compare_into expects: taken, left to NumPy, or
# either. NumPy casts into a float64 output through a buffer of bools, copies
# an input the output overlaps, and calls the loop once per run of True of a
# `where` mask; whether it does each with contiguous steps is NumPy's affair.
COMPARE_OUTPUTS = {"fresh": TAKES, "strided": NEVER, "float": MAYBE, "overlapping": MAYBE, "where": MAYBE,
                   "readonly": NEVER}


def _compare_mixed(x_type: str, y_type: str, n: int) -> tuple:
    """Build operands of two element types, from the same random float64 values.

    Args:
        x_type: NumPy type name of the first, such as "float32".
        y_type: The second's.
        n: Element count.

    Returns:
        (x, y): an integer type gets the values scaled by
        COMPARE_INTEGER_SCALE and truncated, a float or complex type the
        values themselves.
    """
    built = []
    for arg, type_name in (("x", x_type), ("y", y_type)):
        v = values("f64", n, arg=arg)
        built.append((v * COMPARE_INTEGER_SCALE if np.dtype(type_name).kind in "iu" else v).astype(type_name))
    return tuple(built)


# Pairs of element types for the mixed cases, and whether they reach the
# float64 loop: NumPy promotes float32 and int64 against float64 to float64
# and casts through buffers, which it may hand the loop as whole runs or not;
# float32 and int64 alone have loops of their own.
COMPARE_MIXED = ((("float32", "float64"), MAYBE), (("int64", "float64"), MAYBE), (("float64", "int32"), MAYBE),
                 (("float32", "float32"), NEVER), (("int64", "int64"), NEVER), (("float64", "complex128"), NEVER))


def _compare_flags(call: Callable, x, y):
    """Make a comparison with the invalid and inexact flags raised, and return its result and the flags it left."""
    return _float_flags_after(call, x, y)


def _compare_broadcast(shape: tuple[int, ...], other: tuple[int, ...]) -> tuple:
    """Build operands of two shapes that broadcast against each other: random values, and values with NaNs."""
    return (values("f64", math.prod(shape), arg="x").reshape(shape),
            values("f64", math.prod(other), COMPARE_NAN_CLASS, 0, "y").reshape(other))


def _compare_filter(name: str, x, y):
    """Select the elements of x for which `x < 0.5`, or another comparison with 0.5, holds: `x[x < 0.5]`."""
    return x[COMPARE_UFUNCS[name][1](x, 0.5)]


def _compare_where(name: str, x, y):
    """Call `np.where(x < 0.5, x, y)`, or the same with another comparison."""
    return np.where(COMPARE_UFUNCS[name][1](x, 0.5), x, y)


def _compare_value_cases(name: str) -> Iterator[Case]:
    """Yield one comparison's sweep over values against an array.

    Args:
        name: A key of COMPARE_UFUNCS.

    Yields:
        Every value class in either operand at every size of COMPARE_SIZES,
        written as the operator; ties with zeros of both signs, NaNs of
        unusual payloads in both and every pair of special values, through
        the ufunc and the operator.
    """
    ufunc, _, symbol = COMPARE_UFUNCS[name]
    kernel = _compare_kernel(name)
    plain, positional = judge_cases.classes("f64")
    call = partial(_operator_arrays, name)
    for n in COMPARE_SIZES:
        for cls in (*plain, *positional):
            yield Case("compare", f"x {symbol} y f64 n={n} x={cls}", partial(_compare_pair, n, cls, judge_cases.RANDOM),
                       call, kernel)
            yield Case("compare", f"x {symbol} y f64 n={n} y={cls}", partial(_compare_pair, n, judge_cases.RANDOM, cls),
                       call, kernel)
        for text, spelled in ((f"x {symbol} y", call), (f"np.{name}(x, y)", partial(_ufunc_arrays, name))):
            yield Case("compare", f"{text} f64 n={n} ties with signed zeros", partial(_compare_ties, n), spelled, kernel)
            yield Case("compare", f"{text} f64 n={n} both=signalling and negative NaNs",
                       partial(_compare_unusual_nans, n), spelled, kernel)
    pairs = len(COMPARE_SPECIAL_BITS) ** 2
    for count in sorted({*range(1, 34), pairs}):
        if count <= pairs:
            yield Case("compare", f"np.{name}(x, y) f64 every pair of special values, first {count}",
                       partial(_compare_grid, count), partial(_ufunc_arrays, name), kernel)


def _compare_number_cases(name: str) -> Iterator[Case]:
    """Yield one comparison's sweep against a number on either side.

    Args:
        name: A key of COMPARE_UFUNCS.

    Yields:
        Random arrays, and arrays with NaNs of unusual payloads, against each
        of COMPARE_NUMBERS at every size of COMPARE_FEW_SIZES, the number
        second and first, through the ufunc and the operator, as an
        np.float64 and as a Python float with the same bits; a Python float
        first through the operator is served by the reflected comparison's
        loop (COMPARE_REFLECTED). A Python int is compared too.
    """
    _, _, symbol = COMPARE_UFUNCS[name]
    kernel = _compare_kernel(name)
    reflected = _compare_kernel(COMPARE_REFLECTED[name])
    for n in COMPARE_FEW_SIZES:
        for unusual in (False, True):
            data = "signalling and negative NaNs" if unusual else "random"
            make = partial(_compare_number_operand, n, unusual)
            for label, number in COMPARE_NUMBERS:
                python = float(number)
                for text, spelled, expect in (
                        (f"np.{name}(x, {label})", partial(_ufunc_number, name, number), kernel),
                        (f"np.{name}({label}, x)", partial(_ufunc_number_first, name, number), kernel),
                        (f"x {symbol} np.float64({label})", partial(_operator_number, name, number), kernel),
                        (f"np.float64({label}) {symbol} x", partial(_operator_number_first, name, number), kernel),
                        (f"x {symbol} {label}", partial(_operator_number, name, python), kernel),
                        (f"{label} {symbol} x", partial(_operator_number_first, name, python), reflected)):
                    yield Case("compare", f"{text} f64 n={n} x={data}", make, spelled, expect)
        make = partial(_compare_number_operand, n, False)
        yield Case("compare", f"x {symbol} 1 f64 n={n}", make, partial(_operator_number, name, 1), kernel)
        yield Case("compare", f"1 {symbol} x f64 n={n}", make, partial(_operator_number_first, name, 1), reflected)


def _compare_layout_cases(name: str) -> Iterator[Case]:
    """Yield one comparison on every layout of both operands, against an array and against a number on either side.

    Args:
        name: A key of COMPARE_UFUNCS.

    Yields:
        One case per spelling, size and layout. A layout in
        COMPARE_TAKEN_LAYOUTS is taken, a layout in COMPARE_DECLINED_LAYOUTS
        is left to NumPy, and on the others NumPy may copy first or not.
    """
    kernel = _compare_kernel(name)
    spellings = (
        (f"np.{name}(x, y)", partial(_ufunc_arrays, name)),
        (f"np.{name}(x, 0.5)", partial(_ufunc_number, name, 0.5)),
        (f"np.{name}(0.5, x)", partial(_ufunc_number_first, name, 0.5)),
    )
    for n in COMPARE_LAYOUT_SIZES:
        for variant in variants_for("f64", n):
            if kernel is None or n == 0 or variant.name in COMPARE_DECLINED_LAYOUTS:
                expect = None
            elif variant.name in COMPARE_TAKEN_LAYOUTS:
                expect = kernel
            else:
                expect = ANY
            for text, spelled in spellings:
                yield Case("compare", f"{text} f64 n={n} layout={variant.name}",
                           partial(_compare_pair, n, judge_cases.RANDOM, judge_cases.RANDOM, variant, variant),
                           spelled, expect)


def _compare_misc_cases(name: str) -> Iterator[Case]:
    """Yield one comparison with outputs, broadcasting, other element types, error settings and flags.

    Args:
        name: A key of COMPARE_UFUNCS.

    Yields:
        Every kind of output of _compare_into; every second element of an
        array against an array, a number or a number first, which is not
        taken; operands that broadcast, whose inner loops step by one element
        and zero and are taken; a matrix's every second column against a
        row; mixed element types; NaNs under each of COMPARE_ERRSTATES; the
        flags each form leaves; and the comparison used as a filter and in
        np.where.
    """
    _, _, symbol = COMPARE_UFUNCS[name]
    kernel = _compare_kernel(name)
    for n in COMPARE_FEW_SIZES:
        for kind, expectation_kind in COMPARE_OUTPUTS.items():
            expect = {TAKES: kernel, NEVER: None, MAYBE: ANY if kernel else None}[expectation_kind]
            # NumPy hands the loop one element with the step of a contiguous
            # array, whatever the output's own step.
            if kind == "strided" and n == 1 and kernel:
                expect = ANY
            yield Case("compare", f"np.{name}(x, y, out=...) f64 n={n} out={kind}",
                       partial(_compare_pair, n, judge_cases.RANDOM, "nan_some"), partial(_compare_into, name, kind),
                       expect)
        for (x_type, y_type), expectation_kind in COMPARE_MIXED:
            expect = ANY if kernel and expectation_kind == MAYBE else None
            yield Case("compare", f"x {symbol} y {x_type} with {y_type} n={n}", partial(_compare_mixed, x_type, y_type, n),
                       partial(_operator_arrays, name), expect)
        for setting in COMPARE_ERRSTATES:
            for text, spelled, make in (
                    (f"x {symbol} y", partial(_operator_arrays, name), partial(_compare_unusual_nans, n)),
                    (f"x {symbol} nan", partial(_operator_number, name, np.float64(np.nan)),
                     partial(_compare_number_operand, n, False)),
                    (f"nan {symbol} x", partial(_ufunc_number_first, name, np.float64(np.nan)),
                     partial(_compare_number_operand, n, True))):
                yield Case("compare", f"np.errstate(all={setting!r}) {text} f64 n={n}", make,
                           partial(_compare_errstate, setting, spelled), kernel)
        for text, spelled, make in (
                (f"x {symbol} y", partial(_operator_arrays, name), partial(_compare_unusual_nans, n)),
                (f"x {symbol} 0.5", partial(_operator_number, name, 0.5), partial(_compare_number_operand, n, True)),
                (f"np.{name}(nan, x)", partial(_ufunc_number_first, name, np.float64(np.nan)),
                 partial(_compare_number_operand, n, False))):
            yield Case("compare", f"flags left by {text} f64 n={n}", make, partial(_compare_flags, spelled), kernel)
        yield Case("compare", f"x[x {symbol} 0.5] f64 n={n}", partial(_compare_number_operand, n, True),
                   partial(_compare_filter, name), kernel)
        yield Case("compare", f"np.where(x {symbol} 0.5, x, y) f64 n={n}",
                   partial(_compare_pair, n, "nan_some", judge_cases.RANDOM), partial(_compare_where, name), kernel)
        # One element is contiguous to NumPy whatever its step.
        strided = ANY if n == 1 and kernel else None
        for text, spelled in ((f"x[::2] {symbol} y[::2]", partial(_operator_arrays, name)),
                              (f"x[::2] {symbol} 0.5", partial(_operator_number, name, 0.5)),
                              (f"np.{name}(0.5, x[::2])", partial(_ufunc_number_first, name, 0.5))):
            yield Case("compare", f"{text} f64 n={n}", partial(_compare_pair, n, "nan_some", judge_cases.RANDOM,
                                                                 _STRIDED, _STRIDED), spelled, strided)
    for shape, other in COMPARE_BROADCASTS:
        for first in (True, False):
            make = partial(_compare_broadcast, shape, other) if first else partial(_swapped_broadcast, shape, other)
            yield Case("compare", f"x {symbol} y f64 shapes {shape if first else other} and {other if first else shape}",
                       make, partial(_operator_arrays, name), kernel)
    # A matrix's every second column steps by two elements, which NumPy's
    # iterator copies through its buffers in runs it then hands the loop
    # contiguous, measured with NumPy 2.5.5; whether it does is its affair.
    shape = COMPARE_BROADCASTS[0][0]
    yield Case("compare", f"m[:, ::2] {symbol} row f64 shape {shape}", partial(_every_second_column, shape),
               partial(_operator_arrays, name), ANY if kernel else None)


def _swapped_broadcast(shape: tuple[int, ...], other: tuple[int, ...]) -> tuple:
    """Build the operands of _compare_broadcast in the other order."""
    x, y = _compare_broadcast(shape, other)
    return y, x


def _every_second_column(shape: tuple[int, int]) -> tuple:
    """Build every second column of a matrix of `shape`, whose inner loop steps by two elements, and a row to compare it with."""
    m = values("f64", math.prod(shape), arg="x").reshape(shape)[:, ::2]
    return m, values("f64", m.shape[1], arg="y")


def compare_cases() -> Iterator[Case]:
    """Yield the cases of the float64 comparisons: `<`, `<=`, `>`, `>=`, `==` and `!=`.

    On ARM64 the binding's loops take a comparison of float64 operands into
    bools when both inputs step by one element, or one steps by one and the
    other, a number or a broadcast column, by zero, and the output steps by
    one bool and shares no byte with an input: `x < y`, `x < 0.5`,
    `np.less(0.5, x)`, `0.5 < x` (which Python makes `x > 0.5`). Every other
    step pattern is NumPy's, and so is every other element type. On other
    architectures every call is NumPy's.
    """
    for name in COMPARE_UFUNCS:
        yield from _compare_value_cases(name)
        yield from _compare_number_cases(name)
        yield from _compare_layout_cases(name)
        yield from _compare_misc_cases(name)
# ---------------------------------------------------------------- remainder

# The binding's loop for float64 `x % c` with a number for c, on ARM64 and
# x86-64 (hook_loop.c, remainder_f64.h). Elsewhere it is not built.
REMAINDER_KERNEL = "remainder_f64" if ON_ARM64 or platform.machine() in X86_64_MACHINES else None
# The divisors every value class is tried with at every size: an angle in
# degrees, the fractional part, 2 pi, a full turn, and negative divisors,
# which the loop serves by symmetry.
REMAINDER_DIVISORS = (180.0, 1.0, 2 * math.pi, 360.0, -1.0, -180.0)
# The divisors of the cases built to reach every path of the loop: the common
# ones, powers of two (multiplied by a reciprocal rather than divided), and
# magnitudes at each of the loop's bounds: the smallest subnormal, the
# smallest normal, tiny and huge numbers, the largest double, and 2^972, from
# which the limit on |x| is infinity.
REMAINDER_EDGE_DIVISORS = (1.0, -1.0, 180.0, -180.0, 2 * math.pi, -2 * math.pi, 360.0, 0.1, 3.0, 0.75, -0.5,
                           5e-324, -2.0**-1022, 1e-300, 1e300, float(np.finfo(np.float64).max),
                           -float(np.finfo(np.float64).max), 2.0**971, 2.0**972, 2.0**1023, 7.0)
# Divisors the loop leaves to NumPy, whose code for them is the C library's
# fmod: zeros of both signs, infinities and NaNs, as bits where a payload
# matters.
REMAINDER_DECLINED_DIVISORS = (
    ("0.0", np.float64(0.0)), ("-0.0", np.float64(-0.0)), ("inf", np.float64(np.inf)),
    ("-inf", np.float64(-np.inf)), ("nan", np.float64(np.nan)),
    ("signalling NaN", np.uint64(0x7FF4000000000001).view(np.float64)),
    ("negative NaN with a payload", np.uint64(0xFFF8000000000123).view(np.float64)),
)
# Dividends every edge case mixes in: zeros of both signs, infinities, NaNs of
# unusual payloads, subnormal, tiny, huge and largest numbers, exact
# multiples of the common divisors, and numbers around 2^51 to 2^53, where
# the quotient by 1 leaves the loop's range.
REMAINDER_EDGE_VALUES = (
    0.0, -0.0, np.inf, -np.inf, np.nan, np.uint64(0x7FF0000000000001).view(np.float64),
    np.uint64(0xFFF4000000000123).view(np.float64), 5e-324, -5e-324, 2.0**-1022, -2.0**-1023, 1e-310, -1e-310,
    1e-300, -1e-300, np.finfo(np.float64).max, -np.finfo(np.float64).max, 1e300, -1e300, 1.0, -1.0, 0.5, -0.5,
    180.0, -180.0, 360.0, -540.0, 2 * math.pi, -2 * math.pi, math.pi, 2.0**52, -2.0**52, 2.0**53, 2.0**52 - 0.5,
    2.0**51 + 0.5, -(2.0**51 + 0.5), 1e16, -1e16, 0.1, -0.1, 1e-20, -1e-20, 1e22, 4.5e15, -4.5e15,
)
# Element counts of the edge cases: one element, one under and over a block
# of eight, and enough for every value at several positions in a block.
REMAINDER_EDGE_SIZES = (1, 7, 8, 9, 17, 1000)
# Element count of the cases spread over many magnitudes.
REMAINDER_SPREAD_N = 4096
# Element counts of the timed sizes, compared as wholes.
REMAINDER_LARGE_SIZES = (100000, 1048576)
# Standard deviation of the normal dividends of the large cases: angles in
# degrees of a few turns, and coordinates.
REMAINDER_SPREAD = 1000.0
# Exponent range of the dividends spread over every magnitude.
REMAINDER_EXPONENTS = (-1074, 1023)
# How far either side of a divisor's own exponent the dividends of the
# near-range cases go: past 2^52 times the divisor above, and past 2^-1022
# times it below where doubles reach that far.
REMAINDER_NEAR_EXPONENTS = 60
# Multiples of the divisor whose neighbours the overshoot cases take: small
# ones, and quotients around 2^51, 2^52 and 2^53.
REMAINDER_MULTIPLES = (*range(-40, 41), *(2**51 + k for k in range(-8, 9)), *(2**52 + k for k in range(-8, 9)),
                       *(-(2**52) + k for k in range(-8, 9)), *(2**53 + k for k in range(-2, 3)))
# Element types the layouts and spellings are swept on: only float64 is
# served.
REMAINDER_SWEPT_TYPES = ("f64", "f32", "i64", "i32")
# Layouts on which a plain call must be taken: NumPy hands the loop the
# array's own memory. On the others it may copy first, or not.
REMAINDER_TAKEN_LAYOUTS = ("contiguous", "rows")
# Divisor of the spellings of the layout sweep, and the scale of the column
# of divisors of `rows % column`.
REMAINDER_SPELLING_DIVISOR = 180.0
REMAINDER_COLUMN_STEP = 0.75


def _remainder_rng(label: str) -> np.random.Generator:
    """Return a generator seeded from SEED and `label`, so that each maker's data is fixed and its own."""
    return np.random.default_rng([SEED, *label.encode()])


def _remainder_edges(n: int) -> np.ndarray:
    """Build `n` dividends cycling through REMAINDER_EDGE_VALUES in two orders, so each value meets several positions in a block."""
    edges = np.array(REMAINDER_EDGE_VALUES, dtype=np.float64)
    cycle = np.concatenate([edges, edges[::-1], edges[::3]])
    return np.resize(cycle, n)


def _remainder_every_magnitude(n: int) -> np.ndarray:
    """Build `n` dividends of both signs whose exponents are spread over every double's."""
    rng = _remainder_rng("every magnitude")
    lo, hi = REMAINDER_EXPONENTS
    exponents = rng.integers(lo, hi, n, endpoint=True)
    return np.ldexp(rng.uniform(1.0, 2.0, n), exponents) * rng.choice([-1.0, 1.0], n)


def _remainder_near(c: float, n: int) -> np.ndarray:
    """Build `n` dividends of both signs whose quotients by `c` cross both of the loop's bounds.

    Args:
        c: The divisor.
        n: Element count.

    Returns:
        Dividends whose exponents lie within REMAINDER_NEAR_EXPONENTS of c's.
    """
    rng = _remainder_rng("near")
    lo, hi = REMAINDER_EXPONENTS
    own = math.frexp(abs(c))[1]
    exponents = np.clip(rng.integers(own - REMAINDER_NEAR_EXPONENTS, own + REMAINDER_NEAR_EXPONENTS, n), lo, hi)
    return np.ldexp(rng.uniform(1.0, 2.0, n), exponents) * rng.choice([-1.0, 1.0], n)


def _remainder_multiples(c: float) -> np.ndarray:
    """Build the finite multiples of `c` by REMAINDER_MULTIPLES, and the doubles either side of each.

    Next to a multiple the rounded quotient may be the next integer, which
    the loop corrects; the multiples near 2^52 sit at the edge of its range.
    """
    with np.errstate(all="ignore"):
        base = np.array(REMAINDER_MULTIPLES, dtype=np.float64) * c
        base = base[np.isfinite(base)]
        return np.concatenate([base, np.nextafter(base, np.inf), np.nextafter(base, -np.inf)])


def _remainder_spread(n: int) -> np.ndarray:
    """Build `n` normal dividends around zero with standard deviation REMAINDER_SPREAD."""
    return _remainder_rng("spread").normal(0.0, REMAINDER_SPREAD, n)


def _remainder_by(c, x):
    """Call `x % c`."""
    return x % c


def _remainder_errstate(setting: str, c, x):
    """Call `x % c` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes: "raise", "warn" or "ignore".
        c: The divisor.
        x: The dividends.

    Returns:
        What the operator returns.
    """
    with np.errstate(all=setting):
        return x % c


def _remainder_angles(e):
    """Call `(e + np.pi) % (2 * np.pi) - np.pi`: angles wrapped into [-pi, pi)."""
    return (e + np.pi) % (2 * np.pi) - np.pi


def _remainder_function(x):
    """Call `np.remainder(x, 180.0)`."""
    return np.remainder(x, REMAINDER_SPELLING_DIVISOR)


def _remainder_mod(x):
    """Call `np.mod(x, 180.0)`."""
    return np.mod(x, REMAINDER_SPELLING_DIVISOR)


def _remainder_in_place(x):
    """Call `x %= 180.0`, and return x."""
    x %= REMAINDER_SPELLING_DIVISOR
    return x


def _remainder_out_self(x):
    """Call `np.remainder(x, 180.0, out=x)`, and return what it returns and x."""
    return np.remainder(x, REMAINDER_SPELLING_DIVISOR, out=x), x


def _remainder_out_other(x):
    """Call `np.remainder(x, 180.0, out=y)` into a new array of x's shape and of the result's type."""
    out = np.empty(np.shape(x), dtype=np.result_type(np.asarray(x), REMAINDER_SPELLING_DIVISOR))
    return np.remainder(x, REMAINDER_SPELLING_DIVISOR, out=out), out


def _remainder_python_int(x):
    """Call `x % 3`: a Python int, which NumPy makes a float64 divisor for a float64 array."""
    return x % 3


def _remainder_float32_number(x):
    """Call `x % np.float32(1.5)`: a float32 number, which a float64 array casts to float64."""
    return x % np.float32(1.5)


def _remainder_array_divisor(x):
    """Call `x % (x * 0 + 7.0)`: an array of divisors, which is NumPy's."""
    with np.errstate(all="ignore"):
        return x % (x * 0 + 7.0)


def _remainder_reflected(x):
    """Call `1000.0 % x`: the array is the divisor, which is NumPy's."""
    with np.errstate(all="ignore"):
        return 1000.0 % x


def _remainder_fmod(x):
    """Call `np.fmod(x, 180.0)`: another ufunc, which the loop must not take."""
    return np.fmod(x, REMAINDER_SPELLING_DIVISOR)


def _remainder_divmod(x):
    """Call `divmod(x, 180.0)`: the divmod ufunc, which the loop must not take."""
    return divmod(x, REMAINDER_SPELLING_DIVISOR)


def _remainder_floor_divide(x):
    """Call `x // 180.0`: floor division, which the loop must not take."""
    return x // REMAINDER_SPELLING_DIVISOR


def _remainder_column(x):
    """Call `rows % column`: x as rows of COLUMNS (or of one), each row by its own number.

    The divisor steps by zero along each row, and NumPy decides how many
    calls of the loop that takes.
    """
    a = np.asarray(x)
    rows = a.reshape(-1, COLUMNS) if a.size % COLUMNS == 0 else a.reshape(-1, 1)
    column = np.arange(1, rows.shape[0] + 1, dtype=np.float64).reshape(-1, 1) * REMAINDER_COLUMN_STEP
    return rows % column


def _remainder_overlapping_divisor(x):
    """Call `np.remainder(x, x[:1], out=x)`: the divisor is the output's first element, broadcast."""
    with np.errstate(all="ignore"):
        return np.remainder(x, x[:1], out=x), x


# The spellings of the layout sweep: label, call, and whether the loop TAKES
# a plain float64 call, NEVER does, or MAYBE does.
REMAINDER_SPELLINGS = (
    ("x % 180.0", partial(_remainder_by, REMAINDER_SPELLING_DIVISOR), TAKES),
    ("np.remainder(x, 180.0)", _remainder_function, TAKES),
    ("np.mod(x, 180.0)", _remainder_mod, TAKES),
    ("x %= 180.0", _remainder_in_place, TAKES),
    ("np.remainder(x, 180.0, out=x)", _remainder_out_self, TAKES),
    ("np.remainder(x, 180.0, out=y)", _remainder_out_other, TAKES),
    ("x % 3", _remainder_python_int, TAKES),
    ("x % np.float32(1.5)", _remainder_float32_number, TAKES),
    ("x % (x * 0 + 7.0)", _remainder_array_divisor, NEVER),
    ("1000.0 % x", _remainder_reflected, NEVER),
    ("np.fmod(x, 180.0)", _remainder_fmod, NEVER),
    ("divmod(x, 180.0)", _remainder_divmod, NEVER),
    ("x // 180.0", _remainder_floor_divide, NEVER),
    ("rows % column", _remainder_column, MAYBE),
    ("np.remainder(x, x[:1], out=x)", _remainder_overlapping_divisor, MAYBE),
)


def remainder_cases() -> Iterator[Case]:
    """Yield the cases of `x % c` on arrays.

    On ARM64 and x86-64 the binding's loop takes a float64 call whose
    dividend and output step by one element, whose divisor is one finite,
    nonzero number, and whose output is the dividend or shares no byte with
    it or the divisor: `x % 180.0`, `np.remainder(x, c)`, `np.mod(x, c)`,
    `x %= c`. A zero, infinite or NaN divisor, an array of divisors, strided
    operands, other element types and other ufuncs are NumPy's. On other
    architectures every call is NumPy's.
    """
    yield from _remainder_value_cases()
    yield from _remainder_edge_cases()
    yield from _remainder_layout_cases()


def _remainder_value_cases() -> Iterator[Case]:
    """Yield every float64 value class at every size of the sweep, by each of REMAINDER_DIVISORS."""
    for _n, _cls, label, make in value_arrays("f64"):
        for c in REMAINDER_DIVISORS:
            yield Case("remainder", f"x % {c!r} f64 {label}", partial(_made, make), partial(_remainder_by, c),
                       REMAINDER_KERNEL)


def _remainder_edge_cases() -> Iterator[Case]:
    """Yield the cases built to reach every path of the loop and every flag NumPy's code raises.

    For each of REMAINDER_EDGE_DIVISORS: the edge values at each of
    REMAINDER_EDGE_SIZES, NaNs of unusual payloads, dividends of every
    magnitude, dividends whose quotients cross the loop's bounds, and
    neighbours of multiples, each under np.errstate set to raise, warn and
    ignore. Then each of REMAINDER_DECLINED_DIVISORS, which NumPy keeps; and
    the timed sizes and expressions.
    """
    makers = [(f"edges n={n}", partial(_remainder_edges, n)) for n in REMAINDER_EDGE_SIZES]
    makers.append((f"every magnitude n={REMAINDER_SPREAD_N}", partial(_remainder_every_magnitude, REMAINDER_SPREAD_N)))
    makers.append(("signalling and negative NaNs n=1000", partial(unusual_nans, "f64", 1000)))
    for c in REMAINDER_EDGE_DIVISORS:
        own = [*makers, (f"quotients across the bounds n={REMAINDER_SPREAD_N}",
                         partial(_remainder_near, c, REMAINDER_SPREAD_N)),
               ("neighbours of multiples", partial(_remainder_multiples, c))]
        for label, make in own:
            for setting in ("raise", "warn", "ignore"):
                yield Case("remainder", f"np.errstate(all={setting!r}) x % {c!r} f64 {label}", partial(_made, make),
                           partial(_remainder_errstate, setting, c), REMAINDER_KERNEL)
    for label, c in REMAINDER_DECLINED_DIVISORS:
        for setting in ("raise", "warn", "ignore"):
            yield Case("remainder", f"np.errstate(all={setting!r}) x % {label} f64 edges n=1000",
                       partial(_made, partial(_remainder_edges, 1000)), partial(_remainder_errstate, setting, c), None)
    for n in REMAINDER_LARGE_SIZES:
        normal = partial(_remainder_spread, n)
        for c in (180.0, 1.0, 360.0, 2 * math.pi, -1.0):
            yield Case("remainder", f"x % {c!r} f64 n={n} normal", partial(_made, normal), partial(_remainder_by, c),
                       REMAINDER_KERNEL)
        yield Case("remainder", f"(e + np.pi) % (2 * np.pi) - np.pi f64 n={n}", partial(_made, normal),
                   _remainder_angles, REMAINDER_KERNEL)


def _remainder_layout_expect(dtype: str, n: int, kind: str, variant: Variant) -> str | None:
    """Say whether the loop takes one case of the layout sweep.

    Args:
        dtype: One of REMAINDER_SWEPT_TYPES.
        n: Element count.
        kind: TAKES, NEVER or MAYBE, for a plain float64 array.
        variant: The array's layout.

    Returns:
        The loop's name for a plain float64 call it takes; ANY where NumPy
        decides (another layout, a spelling that MAYBE takes, an integer
        array that a float divisor promotes to float64, a list that NumPy
        makes a float64 array); None otherwise, and wherever the loop is not
        built.
    """
    if REMAINDER_KERNEL is None or kind == NEVER or n == 0:
        return None
    if dtype == "f64":
        taken = kind == TAKES and variant.name in REMAINDER_TAKEN_LAYOUTS
        return REMAINDER_KERNEL if taken else ANY
    if dtype == "f32":
        return ANY if variant.name == "list" else None
    return ANY


def _remainder_layout_cases() -> Iterator[Case]:
    """Yield every spelling on every layout of every swept element type, empty and at the layout sizes."""
    for dtype in REMAINDER_SWEPT_TYPES:
        for n in (0, *LAYOUT_SIZES):
            for text, call, kind in REMAINDER_SPELLINGS:
                for variant in variants_for(dtype, n):
                    expect = _remainder_layout_expect(dtype, n, kind, variant)
                    yield Case("remainder", f"{text} {dtype} n={n} layout={variant.name}",
                               partial(_built, dtype, n, variant), call, expect)


# ------------------------------------------------------------------ arctan2

# The exact kernel of float64 `np.arctan2(y, x)`, on ARM64 (hook_loop.c), and
# the clean-room inexact kernel on both ARM64 and x86-64 under install(inexact=True).
ATAN2_KERNEL = "atan2_f64" if ON_ARM64 else None
ATAN2_INEXACT_KERNEL = "atan2_inexact_f64" if HAS_ATAN2_INEXACT else None
# Element counts of the value sweep that crosses every value class of y with
# every one of x: one element, an odd count that leaves the kernel a last
# element of its own, and a few vectors.
ATAN2_CROSS_SIZES = (1, 7, 64)
# Values every pair of which the edge cases try: zeros of both signs,
# infinities, NaNs (quiet, signalling, negative with a payload), denormals,
# the smallest normal, the largest double, the bounds of the kernel's vector
# path (2^-511 and 2^512) and their neighbours, ordinary numbers of both
# signs, and numbers whose ratios are where the C library's atan2 changes
# path: 1/8, 1/4, 1/2, 1, 6/7, 3/4.
ATAN2_EDGE_VALUES = (
    0.0, -0.0, np.inf, -np.inf, np.nan, np.uint64(0x7FF4000000000001).view(np.float64),
    np.uint64(0xFFF8000000000123).view(np.float64), 5e-324, -5e-324, 2.0**-1022, -(2.0**-1022),
    np.finfo(np.float64).max, -np.finfo(np.float64).max, 2.0**-511, 2.0**-512, 2.0**512, 2.0**511,
    1e-300, 1e300, 1.0, -1.0, 0.5, 0.25, 0.125, 8.0, 6.0, 7.0, 3.0, 4.0, -2.0, 0.1, -0.3,
)
# Element count of the cases spread over every magnitude, and of the cases
# placed beside the ratios where the algorithm changes path.
ATAN2_SPREAD_N = 4096
# Exponent range of the values spread over every magnitude.
ATAN2_EXPONENTS = (-1074, 1023)
# Ratios of y to x beside which the path cases place their points, and how
# many units in the last place either side they go.
ATAN2_RATIOS = (1.0, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0, 6.0 / 7.0, 0.75, 0.4, 1.0 / 3.0)
ATAN2_ULPS = 4
# Element counts of the timed sizes, compared as wholes.
ATAN2_LARGE_SIZES = (100000, 1048576)
# Element types the layouts and spellings are swept on: only float64 is
# served. Integers are converted to float64 first.
ATAN2_SWEPT_TYPES = ("f64", "f32", "i64")
# Layouts on which a plain call must be taken: NumPy hands the loop the
# arrays' own memory, contiguous or strided, which the hook takes either way.
# On the others (misaligned, byte-swapped, a list, a masked array, a 0-d
# array) NumPy may copy or convert first, or the call may fail to broadcast;
# into a read-only array an `out=` spelling is an error.
ATAN2_TAKEN_LAYOUTS = ("contiguous", "strided", "reversed", "memmap", "subclass", "rows", "fortran_rows")
# The number of the spellings that pass a number for y or for x.
ATAN2_NUMBER = 0.5


def _atan2_rng(label: str) -> np.random.Generator:
    """Return a generator seeded from SEED and `label`, so that each maker's data is fixed and its own."""
    return np.random.default_rng([SEED, *b"atan2", *label.encode()])


def _atan2_pair(make_y: Callable[[], np.ndarray], make_x: Callable[[], np.ndarray]) -> tuple:
    """Build the two arguments of a case, y and x, from one maker each."""
    return make_y(), make_x()


def _atan2_edges() -> tuple:
    """Build every ordered pair of ATAN2_EDGE_VALUES, then the same pairs shuffled.

    In order, each value meets every other at a fixed place in a vector of
    the kernel; shuffled, it meets them beside other kinds of pair.
    """
    edges = np.array(ATAN2_EDGE_VALUES, dtype=np.float64)
    y, x = np.repeat(edges, len(edges)), np.tile(edges, len(edges))
    order = _atan2_rng("edges").permutation(len(y))
    return np.concatenate([y, y[order]]), np.concatenate([x, x[order]])


def _atan2_spread() -> tuple:
    """Build ATAN2_SPREAD_N points whose coordinates have either sign and any exponent."""
    rng = _atan2_rng("spread")
    lo, hi = ATAN2_EXPONENTS

    def one() -> np.ndarray:
        """Return one coordinate per point."""
        return np.ldexp(rng.uniform(1.0, 2.0, ATAN2_SPREAD_N), rng.integers(lo, hi, ATAN2_SPREAD_N, endpoint=True)) \
            * rng.choice([-1.0, 1.0], ATAN2_SPREAD_N)

    return one(), one()


def _atan2_paths(exponent: int) -> tuple:
    """Build ATAN2_SPREAD_N points beside the ratios where the C library's atan2 changes path.

    Args:
        exponent: Power of two around which x lies.

    Returns:
        (y, x), each y[i] within ATAN2_ULPS units in the last place of x[i]
        times one of ATAN2_RATIOS, either sign on either.
    """
    rng = _atan2_rng(f"paths {exponent}")
    n = ATAN2_SPREAD_N
    x = np.ldexp(rng.uniform(0.5, 1.0, n), exponent + rng.integers(-2, 3, n))
    y = x * rng.choice(ATAN2_RATIOS, n)
    y = (y.view(np.int64) + rng.integers(-ATAN2_ULPS, ATAN2_ULPS + 1, n)).view(np.float64)
    return y * rng.choice([-1.0, 1.0], n), x * rng.choice([-1.0, 1.0], n)


def _atan2_gradients(n: int) -> tuple:
    """Build `n` gradients of an 8-bit image scaled to [0, 1]: many zeros and many ties, as skimage's hog meets."""
    rng = _atan2_rng(f"gradients {n}")
    return rng.integers(-255, 256, n) / 255.0, rng.integers(-255, 256, n) / 255.0


def _atan2_normal(n: int) -> tuple:
    """Build `n` points with standard normal coordinates."""
    rng = _atan2_rng(f"normal {n}")
    return rng.standard_normal(n), rng.standard_normal(n)


def _atan2(y, x):
    """Call `np.arctan2(y, x)`."""
    return np.arctan2(y, x)


def _atan2_errstate(setting: str, y, x):
    """Call `np.arctan2(y, x)` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes: "raise", "warn" or "ignore".
        y: The ordinates.
        x: The abscissae.

    Returns:
        What np.arctan2 returns.
    """
    with np.errstate(all=setting):
        return np.arctan2(y, x)


def _atan2_out_y(y, x):
    """Call `np.arctan2(y, x, out=y)`, and return what it returns and y."""
    return np.arctan2(y, x, out=y), y


def _atan2_out_x(y, x):
    """Call `np.arctan2(y, x, out=x)`, and return what it returns and x."""
    return np.arctan2(y, x, out=x), x


def _atan2_out_other(y, x):
    """Call `np.arctan2(y, x, out=out)` into a new array of the result's shape and type."""
    out = np.empty(np.broadcast(np.asarray(y), np.asarray(x)).shape, np.result_type(np.asarray(y), np.asarray(x), 1.0))
    return np.arctan2(y, x, out=out), out


def _atan2_same(y, x):
    """Call `np.arctan2(y, y)`: one array as both operands."""
    return np.arctan2(y, y)


def _atan2_number_x(y, x):
    """Call `np.arctan2(y, 0.5)`: x is a number, which the loop sees as a step of zero."""
    return np.arctan2(y, ATAN2_NUMBER)


def _atan2_number_y(y, x):
    """Call `np.arctan2(0.5, x)`: y is a number, which the loop sees as a step of zero."""
    return np.arctan2(ATAN2_NUMBER, x)


def _atan2_shifted_out(y, x):
    """Call `np.arctan2(y[1:], x[1:], out=y[:-1])`: the output overlaps y one element behind it."""
    a = np.asarray(y)
    if a.ndim != 1 or a.size < 2:
        return np.arctan2(y, x)
    return np.arctan2(a[1:], np.asarray(x)[1:], out=a[:-1]), a


def _atan2_where(y, x):
    """Call `np.arctan2(y, x, out=zeros, where=mask)`, every third element masked."""
    shape = np.broadcast(np.asarray(y), np.asarray(x)).shape
    mask = (np.arange(int(np.prod(shape))) % 3 != 0).reshape(shape)
    out = np.zeros(shape, np.result_type(np.asarray(y), np.asarray(x), 1.0))
    return np.arctan2(y, x, out=out, where=mask)


def _atan2_reduce(y, x):
    """Call `np.arctan2.reduce(y)`.

    Over one dimension the loop's output steps by zero and is its y, each
    result the next element's y, which is NumPy's. Over the rows of a matrix
    the output is a whole row and exactly the loop's y, which the kernel
    takes, a row at a time.
    """
    return np.arctan2.reduce(y)


def _atan2_accumulate(y, x):
    """Call `np.arctan2.accumulate(y)`: the loop's y is its output one element behind, which is NumPy's."""
    return np.arctan2.accumulate(y)


def _atan2_degrees(y, x):
    """Call `np.rad2deg(np.arctan2(y, x)) % 180`, as skimage's hog does."""
    return np.rad2deg(np.arctan2(y, x)) % 180


# The spellings of the layout sweep: label, call, and whether the loop TAKES
# a plain float64 call, NEVER does, or MAYBE does.
ATAN2_SPELLINGS = (
    ("np.arctan2(y, x)", _atan2, TAKES),
    ("np.arctan2(y, x, out=y)", _atan2_out_y, TAKES),
    ("np.arctan2(y, x, out=x)", _atan2_out_x, TAKES),
    ("np.arctan2(y, x, out=out)", _atan2_out_other, TAKES),
    ("np.arctan2(y, y)", _atan2_same, TAKES),
    ("np.rad2deg(np.arctan2(y, x)) % 180", _atan2_degrees, TAKES),
    ("np.arctan2(y, 0.5)", _atan2_number_x, TAKES),
    ("np.arctan2(0.5, x)", _atan2_number_y, TAKES),
    ("np.arctan2(y[1:], x[1:], out=y[:-1])", _atan2_shifted_out, MAYBE),
    ("np.arctan2(y, x, where=mask)", _atan2_where, MAYBE),
    ("np.arctan2.reduce(y)", _atan2_reduce, MAYBE),
    ("np.arctan2.accumulate(y)", _atan2_accumulate, NEVER),
)


# Tolerance for `np.rad2deg(np.arctan2(y, x)) % 180` under install(inexact=True):
# multiplying by 180/pi and wrapping modulo 180 turns a 1-ULP difference in
# radians into at most 2 ULP of the 180-degree modulus.
@dataclass(frozen=True)
class _DegreesTolerance:
    """Tolerance spec for the `rad2deg(arctan2) % 180` spelling under inexact=True."""

    # Allowed error in units in the last place of 180.0 degrees: 5 ULP in
    # radians (1 ULP kernel + up to 4 ULP Intel SVML AVX-512 `_la` in NumPy)
    # plus 1 ULP rounding from multiplying by 180/pi and wrapping mod 180.
    tolerance_ulp: int = 6
    # Unused relative-L2 bound (this tolerance is ULP-based).
    tolerance_rel_l2: object = None
    # Modulus for cyclic angle comparison: on ARM64 macOS, atan2f(0, -x) rounds pi
    # down to 0x40490fda (179.99998 deg) while correctly-rounded pi is 0x40490fdb
    # (180.0 % 180 = 0.0 deg), which matches glibc on x86-64.
    tolerance_wrap: float = 180.0

    @staticmethod
    def tolerance_scale(_y: np.ndarray, _x: np.ndarray) -> float:
        """Return the 180-degree modulus as the error scale."""
        return 180.0


_ATAN2_DEGREES_TOLERANCE = _DegreesTolerance()


def atan2_cases(inexact: bool = False) -> Iterator[Case]:
    """Yield the cases of `np.arctan2(y, x)`.

    Under default `install()`, ARM64 runs exact `atan2_f64` and x86-64 leaves
    the call to NumPy. Under `install(inexact=True)`, both ARM64 and x86-64 run
    clean-room `atan2_inexact_f64` within 1 ULP. In both modes the hook takes
    a float64 call whose output does not step by zero and is y, is x, or shares
    no byte with either.

    Args:
        inexact: False for default `install()`; True for `install(inexact=True)`.

    Yields:
        The cases.
    """
    kernel = ATAN2_INEXACT_KERNEL if inexact else ATAN2_KERNEL
    tolerance = spec("atan2_inexact_f64") if inexact else None
    yield from _atan2_value_cases(kernel, tolerance)
    yield from _atan2_edge_cases(kernel, tolerance)
    if inexact:
        f32_kernel = "arctan2_inexact_f32" if HAS_UNARY_INEXACT else None
        f32_tol = spec("arctan2_inexact_f32")
        yield from _atan2_f32_value_cases(f32_kernel, f32_tol)
        yield from _atan2_f32_edge_cases(f32_kernel, f32_tol)
    yield from _atan2_layout_cases(kernel, tolerance, inexact=inexact)


def _atan2_f32_value_cases(kernel: str | None, tolerance: Kernel | None) -> Iterator[Case]:
    """Yield float32 value-class cases for `np.arctan2(y, x)` under `install(inexact=True)`."""
    random_y = {n: partial(values, "f32", n, arg="y") for n in VALUE_SIZES}
    random_x = {n: partial(values, "f32", n, arg="x") for n in VALUE_SIZES}
    for n, _cls, label, make in value_arrays("f32", arg="y"):
        yield Case(ATAN2, f"np.arctan2(y, x) f32 {label} x=random", partial(_atan2_pair, make, random_x[n]), _atan2,
                   kernel, tolerance=tolerance)
    for n, _cls, label, make in value_arrays("f32", arg="x"):
        yield Case(ATAN2, f"np.arctan2(y, x) f32 {label} y=random", partial(_atan2_pair, random_y[n], make), _atan2,
                   kernel, tolerance=tolerance)


def _atan2_f32_edges() -> tuple[np.ndarray, np.ndarray]:
    """Build every ordered pair of float32 edge values (zeros, infs, NaNs, axes, extremes)."""
    vals = np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0,
                     np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal,
                     np.finfo(np.float32).tiny, np.finfo(np.float32).max, -np.finfo(np.float32).max,
                     float("inf"), float("-inf"), float("nan")], dtype=np.float32)
    return np.repeat(vals, len(vals)), np.tile(vals, len(vals))


def _atan2_f32_edge_cases(kernel: str | None, tolerance: Kernel | None) -> Iterator[Case]:
    """Yield float32 edge, errstate, and large-array cases for `np.arctan2`."""
    makers = [
        ("every pair of edge values", _atan2_f32_edges),
        ("signalling and negative NaNs n=1000",
         partial(_atan2_pair, partial(unusual_nans, "f32", 1000), partial(values, "f32", 1000, arg="x"))),
    ]
    for label, make in makers:
        for setting in ("raise", "warn", "ignore"):
            yield Case(ATAN2, f"np.errstate(all={setting!r}) np.arctan2(y, x) f32 {label}", make,
                       partial(_atan2_errstate, setting), kernel, tolerance=tolerance)
    for n in ATAN2_LARGE_SIZES:
        yield Case(ATAN2, f"np.arctan2(y, x) f32 n={n} normal",
                   lambda n=n: tuple(a.astype(np.float32) for a in _atan2_normal(n)), _atan2, kernel,
                   tolerance=tolerance)
        yield Case(ATAN2, f"np.rad2deg(np.arctan2(y, x)) % 180 f32 n={n} gradients",
                   lambda n=n: tuple(a.astype(np.float32) for a in _atan2_gradients(n)), _atan2_degrees, kernel,
                   tolerance=_ATAN2_DEGREES_TOLERANCE if tolerance is not None else None)


def _atan2_value_cases(kernel: str | None, tolerance: Kernel | None) -> Iterator[Case]:
    """Yield every float64 value class of y beside random x, and of x beside random y, at every size; then every pair of classes at ATAN2_CROSS_SIZES."""
    random_y = {n: partial(values, "f64", n, arg="y") for n in VALUE_SIZES}
    random_x = {n: partial(values, "f64", n, arg="x") for n in VALUE_SIZES}
    for n, _cls, label, make in value_arrays("f64", arg="y"):
        yield Case(ATAN2, f"np.arctan2(y, x) f64 {label} x=random", partial(_atan2_pair, make, random_x[n]), _atan2,
                   kernel, tolerance=tolerance)
    for n, _cls, label, make in value_arrays("f64", arg="x"):
        yield Case(ATAN2, f"np.arctan2(y, x) f64 {label} y=random", partial(_atan2_pair, random_y[n], make), _atan2,
                   kernel, tolerance=tolerance)
    for (n, _cy, label_y, make_y), (m, _cx, label_x, make_x) in itertools.product(
            value_arrays("f64", ATAN2_CROSS_SIZES, "y"), value_arrays("f64", ATAN2_CROSS_SIZES, "x")):
        if n == m:
            yield Case(ATAN2, f"np.arctan2(y, x) f64 {label_y} {label_x.split(' ', 1)[1]}",
                       partial(_atan2_pair, make_y, make_x), _atan2, kernel, tolerance=tolerance)


def _atan2_edge_cases(kernel: str | None, tolerance: Kernel | None) -> Iterator[Case]:
    """Yield the cases built to reach every path of the atan2 kernels and every flag they raise.

    Every pair of ATAN2_EDGE_VALUES, points of every magnitude, points beside
    the ratios where the algorithm changes path at ordinary magnitudes and at
    the bounds of the kernel's vector path, and signalling and negative NaNs,
    each under np.errstate set to raise, warn and ignore; then the timed
    sizes.
    """
    makers = [("every pair of edge values", _atan2_edges), (f"every magnitude n={ATAN2_SPREAD_N}", _atan2_spread)]
    makers += [(f"beside the path ratios at 2^{e} n={ATAN2_SPREAD_N}", partial(_atan2_paths, e))
               for e in (0, -30, 40, -511, 511)]
    makers.append(("signalling and negative NaNs n=1000",
                   partial(_atan2_pair, partial(unusual_nans, "f64", 1000), partial(values, "f64", 1000, arg="x"))))
    for label, make in makers:
        for setting in ("raise", "warn", "ignore"):
            yield Case(ATAN2, f"np.errstate(all={setting!r}) np.arctan2(y, x) f64 {label}", make,
                       partial(_atan2_errstate, setting), kernel, tolerance=tolerance)
    for n in ATAN2_LARGE_SIZES:
        yield Case(ATAN2, f"np.arctan2(y, x) f64 n={n} normal", partial(_atan2_normal, n), _atan2, kernel,
                   tolerance=tolerance)
        yield Case(ATAN2, f"np.rad2deg(np.arctan2(y, x)) % 180 f64 n={n} gradients", partial(_atan2_gradients, n),
                   _atan2_degrees, kernel, tolerance=_ATAN2_DEGREES_TOLERANCE if tolerance is not None else None)


def _atan2_layout_expect(kernel: str | None, dtype: str, n: int, kind: str,
                         y_variant: Variant, x_variant: Variant, f32_kernel: str | None = None) -> str | None:
    """Say whether the loop takes one case of the layout sweep.

    Args:
        kernel: Expected kernel name for a taken float64 call, or None when unbound.
        dtype: One of ATAN2_SWEPT_TYPES.
        n: Element count.
        kind: TAKES, NEVER or MAYBE, for plain float arrays.
        y_variant: The layout of y.
        x_variant: The layout of x.
        f32_kernel: Expected kernel name for a taken float32 call, or None when unbound.

    Returns:
        The kernel's name for a plain call it takes; ANY where NumPy
        decides; None otherwise, and wherever the loop is not built.
    """
    if kind == NEVER or n == 0:
        return None
    if dtype == "f64":
        if kernel is None:
            return None
        taken = kind == TAKES and {y_variant.name, x_variant.name} <= set(ATAN2_TAKEN_LAYOUTS) \
            and y_variant.dims == x_variant.dims
        return kernel if taken else ANY
    if dtype == "f32":
        if f32_kernel is not None:
            taken = kind == TAKES and {y_variant.name, x_variant.name} <= set(ATAN2_TAKEN_LAYOUTS) \
                and y_variant.dims == x_variant.dims
            return f32_kernel if taken else ANY
        if kernel is None:
            return None
        return ANY if "list" in (y_variant.name, x_variant.name) else None
    if kernel is None:
        return None
    return ANY


def _atan2_layout_cases(kernel: str | None, tolerance: Kernel | None, inexact: bool = False) -> Iterator[Case]:
    """Yield every spelling with y and then x in every layout, the other contiguous, for every swept type, empty and at the layout sizes."""
    f32_kernel = "arctan2_inexact_f32" if (inexact and HAS_UNARY_INEXACT) else None
    f32_tol = spec("arctan2_inexact_f32") if inexact else None
    for dtype in ATAN2_SWEPT_TYPES:
        for n in (0, *LAYOUT_SIZES):
            for text, call, kind in ATAN2_SPELLINGS:
                for variant in variants_for(dtype, n):
                    pairs = (("y", variant, CONTIGUOUS), ("x", CONTIGUOUS, variant))
                    if variant.dims > 1:
                        # Both in the same two-dimensional layout, so that they broadcast.
                        pairs = (("both", variant, variant),)
                    for which, y_variant, x_variant in pairs:
                        make = partial(_atan2_pair, partial(_atan2_built, dtype, n, y_variant, "y"),
                                       partial(_atan2_built, dtype, n, x_variant, "x"))
                        base_tol = f32_tol if dtype == "f32" else tolerance
                        case_tol = (_ATAN2_DEGREES_TOLERANCE if call is _atan2_degrees else base_tol) \
                            if base_tol is not None else None
                        yield Case(ATAN2, f"{text} {dtype} n={n} {which} layout={variant.name}", make, call,
                                   _atan2_layout_expect(kernel, dtype, n, kind, y_variant, x_variant, f32_kernel),
                                   tolerance=case_tol)


def _atan2_built(dtype: str, n: int, variant: Variant, arg: str) -> object:
    """Build one operand of a layout case: random values of `dtype` in a variant."""
    return _build_values(variant, dtype, n, arg=arg)


# ------------------------------------------- unary inexact float64 & float32

# The unary inexact math ops mapped to (ufunc, {dtype: kernel name}).
UNARY_INEXACT_OPS: dict[str, tuple[np.ufunc, dict[str, str]]] = {
    COS: (np.cos, {"f64": "cos_inexact_f64", "f32": "cos_inexact_f32"}),
    SIN: (np.sin, {"f64": "sin_inexact_f64", "f32": "sin_inexact_f32"}),
    EXP: (np.exp, {"f64": "exp_inexact_f64", "f32": "exp_inexact_f32"}),
    CBRT: (np.cbrt, {"f64": "cbrt_inexact_f64"}),
    LOG: (np.log, {"f64": "log_inexact_f64", "f32": "log_inexact_f32"}),
    LOG1P: (np.log1p, {"f64": "log1p_inexact_f64"}),
    TANH: (np.tanh, {"f64": "tanh_inexact_f64", "f32": "tanh_inexact_f32"}),
    TAN: (np.tan, {"f64": "tan_inexact_f64"}),
}
# Types swept in the unary inexact layout sweep.
UNARY_INEXACT_SWEPT_TYPES = ("f64", "f32", "i64")
# Layouts where the unary inexact loop is guaranteed to take a plain float call.
UNARY_INEXACT_TAKEN_LAYOUTS = ("contiguous", "unaligned", "strided", "reversed", "readonly", "2d_c", "2d_f")
# Large sizes checked for each unary inexact kernel.
UNARY_INEXACT_LARGE_SIZES = (4096, 16384)
# Edge values per operation for float64 errstate checks where IEEE-754, glibc,
# Apple libm, and AVX-512 SVML agree on reported floating-point flags (omits
# subnormal inputs for log1p and tan, where glibc and Apple libm raise
# FE_UNDERFLOW while AVX-512 SVML does not).
UNARY_INEXACT_ERRSTATE_VALUES: dict[str, tuple[tuple[str, tuple[float, ...]], ...]] = {
    COS: (
        ("ordinary+huge", (0.0, -0.0, 0.5, -1.5, np.pi / 2.0, float(2**20), -1e50, 1e200, float("nan"))),
        ("infinities", (float("inf"), float("-inf"), 0.0, 1.0)),
    ),
    SIN: (
        ("ordinary+huge", (0.0, -0.0, 0.5, -1.5, np.pi / 2.0, float(2**20), -1e50, 1e200, float("nan"))),
        ("infinities", (float("inf"), float("-inf"), 0.0, 1.0)),
        ("subnormal", (1e-315, -1e-315, 0.0, 1.0)),
    ),
    EXP: (
        ("ordinary+infinities", (0.0, -0.0, 1.0, -1.0, 700.0, -700.0, float("inf"), float("-inf"), float("nan"))),
        ("overflow", (1000.0, 710.0, 0.0, 1.0)),
        ("underflow", (-1000.0, -800.0, 0.0, 1.0)),
    ),
    CBRT: (
        ("all-classes", (0.0, -0.0, 1.0, -8.0, 27.0, 1e-315, -1e-315, 1e300, float("inf"), float("-inf"), float("nan"))),
    ),
    LOG: (
        ("positive+subnormal", (1.0, 0.5, 2.0, 1e-315, float(np.finfo(np.float64).smallest_subnormal),
                                float("inf"), float("nan"))),
        ("zero", (0.0, -0.0, 1.0)),
        ("negative", (-1.0, -1e-315, float("-inf"), 1.0)),
    ),
    LOG1P: (
        ("ordinary+huge", (0.0, -0.0, 1e-15, -1e-15, 0.25, -0.25, 2.0**53, 1e100, float("inf"), float("nan"))),
        ("minus-one", (-1.0, 0.0, 1.0)),
        ("below-minus-one", (-2.0, float("-inf"), 0.0)),
    ),
    TANH: (
        ("all-classes", (0.0, -0.0, 2.0**-28, -2.0**-28, 0.25, -0.25,
                         19.061547465398498, -19.061547465398498, 20.0, -20.0,
                         5e-324, -5e-324, float("inf"), float("-inf"), float("nan"))),
    ),
    TAN: (
        ("ordinary+huge", (0.0, -0.0, 0.5, -1.5, np.pi / 4.0, np.pi / 2.0, float(2**20), -1e50, 1e200, float("nan"))),
        ("infinities", (float("inf"), float("-inf"), 0.0, 1.0)),
    ),
}
# Edge values per operation for float32 errstate checks where macOS ARM64 and
# Linux x86-64 NumPy agree on reported flags (omits subnormal input for exp,
# where macOS libm and glibc disagree).
UNARY_INEXACT_F32_ERRSTATE_VALUES: dict[str, tuple[tuple[str, tuple[float, ...]], ...]] = {
    COS: (
        ("ordinary+huge", (0.0, -0.0, 0.5, -1.5, np.pi / 2.0, float(2**14), -1e10, 1e30, float("nan"))),
        ("infinities", (float("inf"), float("-inf"), 0.0, 1.0)),
        ("subnormal", (1e-40, -1e-40, 0.0, 1.0)),
    ),
    SIN: (
        ("ordinary+huge", (0.0, -0.0, 0.5, -1.5, np.pi / 2.0, float(2**14), -1e10, 1e30, float("nan"))),
        ("infinities", (float("inf"), float("-inf"), 0.0, 1.0)),
        ("subnormal", (1e-40, -1e-40, 0.0, 1.0)),
    ),
    EXP: (
        ("ordinary+infinities", (0.0, -0.0, 1.0, -1.0, 80.0, -80.0, float("inf"), float("-inf"), float("nan"))),
        ("overflow", (100.0, 89.0, 0.0, 1.0)),
        ("underflow", (-105.0, -200.0, 0.0, 1.0)),
    ),
    LOG: (
        ("positive+subnormal", (1.0, 0.5, 2.0, 1e-40, float(np.finfo(np.float32).smallest_subnormal),
                                float("inf"), float("nan"))),
        ("zero", (0.0, -0.0, 1.0)),
        ("negative", (-1.0, -1e-40, float("-inf"), 1.0)),
    ),
    TANH: (
        ("all-classes", (0.0, -0.0, 2.0**-12, -2.0**-12, 0.625, -0.625, 9.010913, 9.010914, -20.0, 20.0,
                         1e-40, -1e-40, float("inf"), float("-inf"), float("nan"))),
    ),
}


def _unary_call(ufunc: np.ufunc, x: object) -> object:
    """Call `ufunc(x)`."""
    return ufunc(x)


def _unary_inplace(ufunc: np.ufunc, x: np.ndarray) -> np.ndarray:
    """Call `ufunc(x, out=x)` in place."""
    return ufunc(x, out=x)


def _unary_overlap(ufunc: np.ufunc, x: np.ndarray) -> np.ndarray:
    """Call `ufunc(x[1:], out=x[:-1])` with partial overlap (must fall back to NumPy)."""
    return ufunc(x[1:], out=x[:-1])


def _unary_errstate(ufunc: np.ufunc, setting: str, x: np.ndarray) -> np.ndarray:
    """Call `ufunc(x)` under `np.errstate(all=setting)`."""
    with np.errstate(all=setting):
        return ufunc(x)


def _unary_arr(vals: tuple[float, ...], dtype: object = np.float64) -> tuple[np.ndarray]:
    """Return a 1-tuple containing an array of `vals` in `dtype`."""
    return (np.array(vals, dtype=dtype),)


def _unary_large(op: str, n: int, dtype: object = np.float64) -> tuple[np.ndarray]:
    """Build a large input exercising the vector fast path of `op`."""
    rng = np.random.default_rng(SEED + n)
    if op == EXP:
        hi = 80.0 if dtype == np.float32 else 700.0
        return (rng.uniform(-hi, hi, n).astype(dtype),)
    if op == LOG:
        return (rng.uniform(0.01, 100.0, n).astype(dtype),)
    if op == LOG1P:
        return (rng.uniform(-0.5, 10.0, n).astype(dtype),)
    if op == TANH:
        return (rng.uniform(-10.0, 10.0, n).astype(dtype),)
    if op == CBRT:
        return (rng.standard_normal(n).astype(dtype),)
    return (rng.uniform(-100.0, 100.0, n).astype(dtype),)


def _unary_built(dtype: str, n: int, variant: Variant) -> tuple[object]:
    """Build one operand of a unary layout case."""
    return (_build_values(variant, dtype, n, arg="x"),)


def unary_inexact_cases(op: str) -> Iterator[Case]:
    """Yield the `delivery check` cases for one unary inexact math op under `install(inexact=True)`.

    Args:
        op: One of COS, SIN, EXP, CBRT, LOG, TANH.

    Yields:
        The cases covering value classes, errstate flags, layouts, and overlap.
    """
    ufunc, by_dtype = UNARY_INEXACT_OPS[op]
    for dtype, kernel_name in by_dtype.items():
        np_dt = np.float64 if dtype == "f64" else np.float32
        kernel = kernel_name if HAS_UNARY_INEXACT else None
        tolerance = spec(kernel_name)
        errstate_map = UNARY_INEXACT_ERRSTATE_VALUES if dtype == "f64" else UNARY_INEXACT_F32_ERRSTATE_VALUES
        for n, _cls, label, make in value_arrays(dtype, arg="x"):
            yield Case(op, f"np.{op}(x) {dtype} {label}", partial(_made, make), partial(_unary_call, ufunc), kernel,
                       tolerance=tolerance)
        for label, vals in errstate_map[op]:
            for setting in ("raise", "warn", "ignore"):
                yield Case(op, f"np.errstate(all={setting!r}) np.{op}(x) {dtype} {label}",
                           partial(_unary_arr, vals, np_dt), partial(_unary_errstate, ufunc, setting), kernel,
                           tolerance=tolerance)
        for n in UNARY_INEXACT_LARGE_SIZES:
            yield Case(op, f"np.{op}(x) {dtype} n={n} large", partial(_unary_large, op, n, np_dt),
                       partial(_unary_call, ufunc), kernel, tolerance=tolerance)
            yield Case(op, f"np.{op}(x, out=x) {dtype} n={n} in place", partial(_unary_large, op, n, np_dt),
                       partial(_unary_inplace, ufunc), kernel, tolerance=tolerance)
        yield Case(op, f"np.{op}(x[1:], out=x[:-1]) {dtype} overlap", partial(_unary_large, op, 64, np_dt),
                   partial(_unary_overlap, ufunc), ANY, tolerance=tolerance)
    f64_tol = spec(by_dtype["f64"]) if "f64" in by_dtype else None
    f32_tol = spec(by_dtype["f32"]) if "f32" in by_dtype else None
    has_any = HAS_UNARY_INEXACT
    for dtype in UNARY_INEXACT_SWEPT_TYPES:
        for n in (0, *LAYOUT_SIZES):
            for variant in variants_for(dtype, n):
                if not has_any or n == 0:
                    expect = None
                    case_tol = None
                elif dtype in by_dtype:
                    expect = by_dtype[dtype] if variant.name in UNARY_INEXACT_TAKEN_LAYOUTS else ANY
                    # Python list layouts promote elements to float64, so they run the f64 kernel when present.
                    if "list" in variant.name:
                        case_tol = f64_tol
                    else:
                        case_tol = f32_tol if dtype == "f32" else f64_tol
                elif dtype == "f32":
                    expect = ANY if ("f64" in by_dtype and "list" in variant.name) else None
                    case_tol = f64_tol if expect is not None else None
                elif dtype == "f64":
                    expect = None
                    case_tol = None
                else:
                    expect = ANY if "f64" in by_dtype else (ANY if "list" in variant.name else None)
                    case_tol = f64_tol if expect is not None else None
                yield Case(op, f"np.{op}(x) {dtype} n={n} layout={variant.name}",
                           partial(_unary_built, dtype, n, variant), partial(_unary_call, ufunc), expect,
                           tolerance=case_tol)


# ---------------------------------------- scipy.special unary inexact kernels

# Tolerance floors covering `scipy.special.erfc`'s early flush to 0.0 on
# [26.64, 27.3) where the kernel produces accurate subnormals.
_SCIPY_ERFC_FLUSH_LO = 26.6
_SCIPY_ERFC_FLUSH_HI = 27.3
_SCIPY_ERFC_FLUSH_SCALE = 1e-294
# Worst-case ULP gap vs `scipy.special.erf` float64 (5 ULP SciPy + 1 ULP kernel).
_SCIPY_ERF_F64_ULP = 6
# Worst-case ULP gap vs `scipy.special.erfc` float64 (509 ULP SciPy + 4 ULP kernel + margin).
_SCIPY_ERFC_F64_ULP = 520
# Sizes for SciPy large/in-place checks (matching unary inexact ops).
_SCIPY_LARGE_SIZES = (4096, 16384)
# Edge value tuples checked under `np.errstate(all=setting)` (none raise FP flags).
_SCIPY_ERRSTATE_F64: dict[str, tuple[float, ...]] = {
    ERF: (0.0, -0.0, 2.0**-28, -2.0**-28, 0.5, -0.5, 1.0, -1.0, 4.0, -4.0, 6.0, -6.0,
          5e-324, -5e-324, float("inf"), float("-inf"), float("nan")),
    ERFC: (0.0, -0.0, 0.5, -0.5, 1.904517906777301, 3.0, -3.0, -5.8635847487551684,
           26.54, 26.64174755704633, 27.0, 27.285, 28.0, 5e-324, -5e-324,
           float("inf"), float("-inf"), float("nan")),
    EXPIT: (0.0, -0.0, 1e-15, -1e-15, 0.5, -0.5, 10.0, -10.0, 36.7368005696771,
            -36.8143392042968, -708.0, -745.0, -1000.0, 1000.0, 5e-324, -5e-324,
            float("inf"), float("-inf"), float("nan")),
}
_SCIPY_ERRSTATE_F32: dict[str, tuple[float, ...]] = {
    ERF: (0.0, -0.0, 2.0**-14, -2.0**-14, 0.5, -0.5, 1.0, -1.0, 3.9, -3.9, 5.0, -5.0,
          1e-40, -1e-40, float("inf"), float("-inf"), float("nan")),
    ERFC: (0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 4.0, -4.0, 9.5, 10.0, 10.1, 12.0,
           1e-40, -1e-40, float("inf"), float("-inf"), float("nan")),
    EXPIT: (0.0, -0.0, 1e-8, -1e-8, 0.5, -0.5, 8.0, -8.0, 16.7, -16.700891,
            -88.0, -104.0, -200.0, 200.0, 1e-40, -1e-40,
            float("inf"), float("-inf"), float("nan")),
}


@dataclass(frozen=True)
class _ErfF64Tolerance:
    """Tolerance spec comparing `erf_inexact_f64` against `scipy.special.erf`."""

    # Maximum allowed ULP difference against `scipy.special.erf`.
    tolerance_ulp: int = _SCIPY_ERF_F64_ULP
    # Unused relative-L2 bound (this tolerance is ULP-based).
    tolerance_rel_l2: object = None
    # Unused scale override (uses max(|expected|, |got|)).
    tolerance_scale: object = None


@dataclass(frozen=True)
class _ErfcF64Tolerance:
    """Tolerance spec comparing `erfc_inexact_f64` against `scipy.special.erfc`."""

    # Maximum allowed ULP difference against `scipy.special.erfc`.
    tolerance_ulp: int = _SCIPY_ERFC_F64_ULP
    # Unused relative-L2 bound (this tolerance is ULP-based).
    tolerance_rel_l2: object = None

    @staticmethod
    def tolerance_scale(x: np.ndarray) -> np.ndarray:
        """Return `|math.erfc(v)|`, floored across SciPy's early-flush range."""
        x_f64 = np.asarray(x, dtype=np.float64)
        ref = np.array([math.erfc(v) for v in x_f64.tolist()], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            in_flush = (x_f64 >= _SCIPY_ERFC_FLUSH_LO) & (x_f64 < _SCIPY_ERFC_FLUSH_HI)
        return np.where(in_flush, np.maximum(np.abs(ref), _SCIPY_ERFC_FLUSH_SCALE), np.abs(ref))


_SCIPY_ERF_F64_TOLERANCE = _ErfF64Tolerance()
_SCIPY_ERFC_F64_TOLERANCE = _ErfcF64Tolerance()


def _scipy_large(op: str, n: int, dtype: object) -> tuple[np.ndarray]:
    """Build a large finite input covering all branches of a `scipy.special` kernel.

    Args:
        op: One of ERF, ERFC, EXPIT.
        n: Element count.
        dtype: `np.float64` or `np.float32`.

    Returns:
        A 1-tuple holding the input array.
    """
    rng = np.random.default_rng(SEED + n)
    if op == ERFC:
        hi = 11.0 if dtype == np.float32 else 28.0
        lo = -5.0 if dtype == np.float32 else -7.0
        return (rng.uniform(lo, hi, n).astype(dtype),)
    if op == EXPIT:
        bound = 110.0 if dtype == np.float32 else 760.0
        return (rng.uniform(-bound, bound, n).astype(dtype),)
    bound = 6.0 if dtype == np.float32 else 7.0
    return (rng.uniform(-bound, bound, n).astype(dtype),)


def _scipy_complex(n: int) -> tuple[np.ndarray]:
    """Build a `complex128` array that must fall back to SciPy."""
    rng = np.random.default_rng(SEED + n)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n),)


def scipy_inexact_cases(op: str) -> Iterator[Case]:
    """Yield `delivery check` cases for one `scipy.special` op under `install(inexact=True)`.

    Args:
        op: One of ERF, ERFC, EXPIT.

    Yields:
        Cases covering value classes, errstate flags, large/in-place arrays,
        partial overlap, layouts, and complex fallbacks.
    """
    import scipy.special as sp

    ufunc = getattr(sp, op)
    by_dtype = {"f64": f"{op}_inexact_f64", "f32": f"{op}_inexact_f32"}
    tol_by_dtype = {
        "f64": (_SCIPY_ERF_F64_TOLERANCE if op == ERF
                else _SCIPY_ERFC_F64_TOLERANCE if op == ERFC
                else spec("expit_inexact_f64")),
        "f32": spec(f"{op}_inexact_f32"),
    }
    for dtype, kernel_name in by_dtype.items():
        np_dt = np.float64 if dtype == "f64" else np.float32
        kernel = kernel_name if HAS_SCIPY_INEXACT else None
        tolerance = tol_by_dtype[dtype]
        errstate_vals = _SCIPY_ERRSTATE_F64[op] if dtype == "f64" else _SCIPY_ERRSTATE_F32[op]
        for n, _cls, label, make in value_arrays(dtype, arg="x"):
            yield Case(op, f"scipy.special.{op}(x) {dtype} {label}", partial(_made, make),
                       partial(_unary_call, ufunc), kernel, tolerance=tolerance)
        for setting in ("raise", "warn", "ignore"):
            yield Case(op, f"np.errstate(all={setting!r}) scipy.special.{op}(x) {dtype}",
                       partial(_unary_arr, errstate_vals, np_dt),
                       partial(_unary_errstate, ufunc, setting), kernel, tolerance=tolerance)
        for n in _SCIPY_LARGE_SIZES:
            yield Case(op, f"scipy.special.{op}(x) {dtype} n={n} large",
                       partial(_scipy_large, op, n, np_dt),
                       partial(_unary_call, ufunc), kernel, tolerance=tolerance)
            yield Case(op, f"scipy.special.{op}(x, out=x) {dtype} n={n} in place",
                       partial(_scipy_large, op, n, np_dt),
                       partial(_unary_inplace, ufunc), kernel, tolerance=tolerance)
        yield Case(op, f"scipy.special.{op}(x[1:], out=x[:-1]) {dtype} overlap",
                   partial(_scipy_large, op, 64, np_dt),
                   partial(_unary_overlap, ufunc), ANY, tolerance=tolerance)
    for dtype in UNARY_INEXACT_SWEPT_TYPES:
        for n in (0, *LAYOUT_SIZES):
            for variant in variants_for(dtype, n):
                if not HAS_SCIPY_INEXACT or n == 0:
                    expect = None
                    case_tol = None
                elif dtype in by_dtype:
                    expect = by_dtype[dtype] if variant.name in UNARY_INEXACT_TAKEN_LAYOUTS else ANY
                    case_tol = tol_by_dtype["f64"] if "list" in variant.name else tol_by_dtype[dtype]
                else:
                    expect = ANY
                    case_tol = tol_by_dtype["f64"]
                yield Case(op, f"scipy.special.{op}(x) {dtype} n={n} layout={variant.name}",
                           partial(_unary_built, dtype, n, variant),
                           partial(_unary_call, ufunc), expect, tolerance=case_tol)
    if op != EXPIT:
        yield Case(op, f"scipy.special.{op}(z) complex128", partial(_scipy_complex, 64),
                   partial(_unary_call, ufunc), None)


# -------------------------------------------------- inexact float64 power

# Exact scalar exponents left to NumPy's own fast paths.
POWER_PASSTHROUGH_EXPONENTS = (-1.0, 0.0, 0.5, 1.0)
# Non-integer and large scalar exponents routed to `pow_inexact_f64`.
POWER_GENERAL_EXPONENTS = (2.4, -0.5, -2.5, 1.0 / 3.0, 20.0, -20.0, float("inf"), float("-inf"), float("nan"))
# Edge-case (x, y) tuples for errstate flag checks.
POWER_ERRSTATE_CASES: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...] = (
    ("specials", (0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 2.0, 0.5),
     (0.0, 0.0, np.inf, np.inf, 0.0, 0.0, 3.0, 2.4)),
    ("neg_base", (-2.0, -2.0, -2.0, -2.0, -0.5, -3.0), (2.0, 3.0, -2.0, -3.0, 2.5, 2.5)),
    ("divbyzero", (0.0, -0.0, 0.0, -0.0), (-1.0, -1.0, -2.0, -3.0)),
    ("overflow", (1e200, -1e200, 2.0), (3.0, 3.0, 1024.0)),
    ("underflow", (1e-200, -1e-200, 2.0), (3.0, 3.0, -1075.0)),
)
# Large sizes checked for power kernels.
POWER_LARGE_SIZES = (4096, 16384)
# Layouts where `loop.power.f64` takes a float64 call directly or via blocks.
POWER_TAKEN_LAYOUTS = ("contiguous", "unaligned", "strided", "reversed", "readonly", "2d_c", "2d_f")


def _hypot_pair(x_make: Callable[[], np.ndarray], y_make: Callable[[], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Build an `(x, y)` operand pair for `np.hypot`."""
    return x_make(), y_make()


def _hypot_call(x: object, y: object) -> object:
    """Call `np.hypot(x, y)`."""
    return np.hypot(x, y)


def _hypot_errstate(setting: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Call `np.hypot(x, y)` under `np.errstate(all=setting)`."""
    with np.errstate(all=setting):
        return np.hypot(x, y)


def _hypot_out_x(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Call `np.hypot(x, y, out=x)` in place on x."""
    return np.hypot(x, y, out=x), x


def _hypot_out_y(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Call `np.hypot(x, y, out=y)` in place on y."""
    return np.hypot(x, y, out=y), y


def _hypot_overlap(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Call `np.hypot(x[1:], y[1:], out=x[:-1])` with partial overlap."""
    return np.hypot(x[1:], y[1:], out=x[:-1]), x


def _hypot_large(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build two random float64 arrays for large `np.hypot` checks."""
    rng = np.random.default_rng(SEED + n)
    return rng.standard_normal(n) * 10.0, rng.standard_normal(n) * 10.0


def _hypot_errstate_pairs() -> tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...]:
    """Return `(label, xs, ys)` tuples covering IEEE-754 `hypot` special values and flags."""
    snan = float(np.uint64(0x7FF0000000000001).view(np.float64))
    qnan = float("nan")
    inf = float("inf")
    sub = float(np.finfo(np.float64).smallest_subnormal)
    dmax = float(np.finfo(np.float64).max)
    return (
        ("ordinary+scaled", (0.0, -0.0, 3.0, 1e200, 1e-200, 1e100), (0.0, -0.0, 4.0, 1e200, 1e-200, 1e-100)),
        ("infinities+qnan", (inf, -inf, qnan, 1.0, inf), (1.0, qnan, inf, -inf, inf)),
        ("snan", (snan, inf, snan, 1.0), (1.0, snan, inf, snan)),
        ("subnormal+zero", (sub, 0.0, -sub, 0.0), (0.0, sub, 0.0, -sub)),
        ("subnormal+subnormal", (sub, sub), (sub, -sub)),
        ("overflow", (dmax, dmax), (dmax, 1.0)),
    )


def hypot_inexact_cases() -> Iterator[Case]:
    """Yield `delivery check` cases for `np.hypot` under `install(inexact=True)`.

    Yields:
        Cases covering value classes, errstate flags, large arrays, in-place
        aliasing, partial overlap, scalar broadcast, and layout sweeps.
    """
    kernel = "hypot_inexact_f64" if HAS_UNARY_INEXACT else None
    tolerance = spec("hypot_inexact_f64")
    random_x = {n: partial(values, "f64", n, arg="x") for n in VALUE_SIZES}
    random_y = {n: partial(values, "f64", n, arg="y") for n in VALUE_SIZES}
    for n, _cls, label, make in value_arrays("f64", arg="x"):
        yield Case(HYPOT, f"np.hypot(x, y) f64 {label} y=random", partial(_hypot_pair, make, random_y[n]),
                   _hypot_call, kernel, tolerance=tolerance)
    for n, _cls, label, make in value_arrays("f64", arg="y"):
        yield Case(HYPOT, f"np.hypot(x, y) f64 {label} x=random", partial(_hypot_pair, random_x[n], make),
                   _hypot_call, kernel, tolerance=tolerance)
    for label, xs, ys in _hypot_errstate_pairs():
        for setting in ("raise", "warn", "ignore"):
            yield Case(HYPOT, f"np.errstate(all={setting!r}) np.hypot(x, y) f64 {label}",
                       partial(lambda a, b: (np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)), xs, ys),
                       partial(_hypot_errstate, setting), kernel, tolerance=tolerance)
    for n in UNARY_INEXACT_LARGE_SIZES:
        yield Case(HYPOT, f"np.hypot(x, y) f64 n={n} large", partial(_hypot_large, n), _hypot_call, kernel,
                   tolerance=tolerance)
        yield Case(HYPOT, f"np.hypot(x, y, out=x) f64 n={n} in place x", partial(_hypot_large, n), _hypot_out_x, kernel,
                   tolerance=tolerance)
        yield Case(HYPOT, f"np.hypot(x, y, out=y) f64 n={n} in place y", partial(_hypot_large, n), _hypot_out_y, kernel,
                   tolerance=tolerance)
    yield Case(HYPOT, "np.hypot(x[1:], y[1:], out=x[:-1]) f64 overlap", partial(_hypot_large, 64), _hypot_overlap,
               ANY, tolerance=tolerance)
    yield Case(HYPOT, "np.hypot(x, 3.0) f64 scalar broadcast",
               lambda: (np.linspace(-5.0, 5.0, 128), 3.0), _hypot_call, kernel, tolerance=tolerance)
    yield Case(HYPOT, "np.hypot(3.0, y) f64 scalar broadcast",
               lambda: (3.0, np.linspace(-5.0, 5.0, 128)), _hypot_call, kernel, tolerance=tolerance)
    for dtype in UNARY_INEXACT_SWEPT_TYPES:
        for n in (0, *LAYOUT_SIZES):
            for variant in variants_for(dtype, n):
                if not HAS_UNARY_INEXACT or n == 0:
                    expect = None
                    case_tol = None
                elif dtype == "f64":
                    expect = kernel if variant.name in UNARY_INEXACT_TAKEN_LAYOUTS else ANY
                    case_tol = tolerance
                elif dtype == "i64":
                    expect = ANY
                    case_tol = tolerance
                else:
                    expect = ANY if "list" in variant.name else None
                    case_tol = tolerance if expect is not None else None
                yield Case(HYPOT, f"np.hypot(x, y) {dtype} n={n} layout={variant.name}",
                           partial(_hypot_pair, partial(_atan2_built, dtype, n, variant, "x"),
                                   partial(_atan2_built, dtype, n, variant, "y")),
                           _hypot_call, expect, tolerance=case_tol)


def _pow_scalar_np(k: float, x: np.ndarray) -> np.ndarray:
    """Call `np.power(x, k)`."""
    return np.power(x, k)


def _pow_scalar_op(k: float, x: np.ndarray) -> np.ndarray:
    """Call `x ** k`."""
    return x**k


def _pow_array(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Call `np.power(x, y)`."""
    return np.power(x, y)


def _pow_inplace_x(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Call `np.power(x, y, out=x)`."""
    return np.power(x, y, out=x)


def _pow_inplace_y(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Call `np.power(x, y, out=y)`."""
    return np.power(x, y, out=y)


def _pow_overlap(x: np.ndarray) -> np.ndarray:
    """Call `np.power(x[1:], 3.0, out=x[:-1])` with partial overlap (must fall back to NumPy)."""
    return np.power(x[1:], 3.0, out=x[:-1])


def _pow_reduce(x: np.ndarray) -> np.ndarray:
    """Call `np.power.reduce(x)` (output step is 0, must fall back to NumPy)."""
    return np.power.reduce(x)


def _pow_errstate(setting: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Call `np.power(x, y)` under `np.errstate(all=setting)`."""
    with np.errstate(all=setting):
        return np.power(x, y)


def _pow_pair_arr(xs: tuple[float, ...], ys: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Build a pair of float64 arrays from tuples."""
    return (np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64))


def _pow_large_x(n: int) -> tuple[np.ndarray]:
    """Build a large positive float64 base array."""
    rng = np.random.default_rng(SEED + n)
    return (rng.uniform(0.05, 10.0, n),)


def _pow_large_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a large positive float64 base and signed exponent array."""
    rng = np.random.default_rng(SEED + n)
    return (rng.uniform(0.05, 100.0, n), rng.uniform(-2.5, 2.5, n))


def _pow_pair_built(dtype: str, n: int, variant: Variant) -> tuple[object, object]:
    """Build two operands of a layout case for `np.power`."""
    return (_build_values(variant, dtype, n, arg="x"), _build_values(variant, dtype, n, arg="y"))


def _pow_broadcast_row(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n, 4)` base and `(4,)` exponent arrays to test broadcasting."""
    rng = np.random.default_rng(SEED + n)
    return (rng.uniform(0.1, 5.0, (n, 4)), np.array([2.4, -0.5, 3.0, -2.5], dtype=np.float64))


def _pow_broadcast_col(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n, 4)` base and `(n, 1)` exponent arrays to test broadcasting."""
    rng = np.random.default_rng(SEED + n)
    return (rng.uniform(0.1, 5.0, (n, 4)), rng.uniform(-2.0, 2.0, (n, 1)))


def power_inexact_cases() -> Iterator[Case]:
    """Yield `delivery check` cases for float64 `np.power` / `**` under `install(inexact=True)`."""
    k_int = "pow_int_inexact_f64" if HAS_POWER_INEXACT else None
    k_gen = "pow_inexact_f64" if HAS_POWER_INEXACT else None
    tol_int = spec("pow_int_inexact_f64")
    tol_gen = spec("pow_inexact_f64")

    for _n, _cls, label, make in value_arrays("f64", arg="x"):
        yield Case(POWER, f"np.power(x, 3) f64 {label}", partial(_made, make), partial(_pow_scalar_np, 3), k_int,
                   tolerance=tol_int)
        yield Case(POWER, f"np.power(x, -3) f64 {label}", partial(_made, make), partial(_pow_scalar_np, -3), k_int,
                   tolerance=tol_int)
        yield Case(POWER, f"np.power(x, 2.4) f64 {label}", partial(_made, make), partial(_pow_scalar_np, 2.4), k_gen,
                   tolerance=tol_gen)

    for k in range(-POW_INT_MAX_ABS_K, POW_INT_MAX_ABS_K + 1):
        if abs(k) < 2:
            continue
        # NumPy's `x ** 2` operator dispatches to `np.square`, not `np.power`.
        yield Case(POWER, f"x ** {k} f64 n=256", partial(_pow_large_x, 256), partial(_pow_scalar_op, k),
                   None if k == 2 else k_int, tolerance=tol_int)
        yield Case(POWER, f"np.power(x, {k}) f64 n=256", partial(_pow_large_x, 256), partial(_pow_scalar_np, k), k_int,
                   tolerance=tol_int)

    for k in POWER_PASSTHROUGH_EXPONENTS:
        yield Case(POWER, f"np.power(x, {k}) f64 passthrough", partial(_pow_large_x, 256), partial(_pow_scalar_np, k),
                   None, tolerance=tol_gen)

    for k in POWER_GENERAL_EXPONENTS:
        yield Case(POWER, f"np.power(x, {k}) f64 general", partial(_pow_large_x, 256), partial(_pow_scalar_np, k),
                   k_gen, tolerance=tol_gen)

    for label, xs, ys in POWER_ERRSTATE_CASES:
        for setting in ("raise", "warn", "ignore"):
            yield Case(POWER, f"np.errstate(all={setting!r}) np.power f64 {label}",
                       partial(_pow_pair_arr, xs, ys), partial(_pow_errstate, setting), k_gen, tolerance=tol_gen)

    for n in POWER_LARGE_SIZES:
        yield Case(POWER, f"np.power(x, 3) f64 n={n} large", partial(_pow_large_x, n), partial(_pow_scalar_np, 3),
                   k_int, tolerance=tol_int)
        yield Case(POWER, f"np.power(x, y) f64 n={n} large", partial(_pow_large_pair, n), _pow_array, k_gen,
                   tolerance=tol_gen)
        yield Case(POWER, f"np.power(x, y, out=x) f64 n={n} in place", partial(_pow_large_pair, n), _pow_inplace_x,
                   k_gen, tolerance=tol_gen)
        yield Case(POWER, f"np.power(x, y, out=y) f64 n={n} in place", partial(_pow_large_pair, n), _pow_inplace_y,
                   k_gen, tolerance=tol_gen)

    yield Case(POWER, "np.power(x, y) f64 broadcast row", partial(_pow_broadcast_row, 64), _pow_array, k_gen,
               tolerance=tol_gen)
    yield Case(POWER, "np.power(x, y) f64 broadcast col", partial(_pow_broadcast_col, 64), _pow_array, k_gen,
               tolerance=tol_gen)
    yield Case(POWER, "np.power(x[1:], 3, out=x[:-1]) f64 overlap", partial(_pow_large_x, 64), _pow_overlap, None,
               tolerance=tol_int)
    yield Case(POWER, "np.power.reduce(x) f64", partial(_pow_large_x, 8), _pow_reduce, None, tolerance=tol_gen)

    for dtype in ("f64", "f32", "i64"):
        for n in (0, *LAYOUT_SIZES):
            for variant in variants_for(dtype, n):
                if k_gen is None or n == 0:
                    expect = None
                elif dtype == "f64":
                    expect = k_gen if variant.name in POWER_TAKEN_LAYOUTS else ANY
                else:
                    expect = ANY if "list" in variant.name else None
                yield Case(POWER, f"np.power(x, y) {dtype} n={n} layout={variant.name}",
                           partial(_pow_pair_built, dtype, n, variant), _pow_array, expect, tolerance=tol_gen)


# -------------------------------------------------- inexact np.fft

# Power-of-two sizes checked for np.fft.fft and np.fft.ifft.
FFT_C2C_SIZES = (1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096, 16384)
# Power-of-two output/input lengths checked for np.fft.rfft and np.fft.irfft.
FFT_REAL_SIZES = (4, 8, 16, 32, 64, 256, 1024, 4096, 16384)
# Smooth 2-3-5 composite sizes taken by fft_smooth_inexact_c128 (odd and even).
FFT_SMOOTH_SIZES = (3, 5, 6, 9, 10, 12, 15, 18, 30, 60, 240, 1000, 4800)
# Even smooth 2-3-5 sizes >= 6 (including odd-half lengths 6, 10, 18, 30) for rfft/irfft.
FFT_SMOOTH_REAL_SIZES = (6, 10, 12, 18, 30, 60, 240, 1000, 4800)
# Prime and non-2-3-5-smooth lengths that must fall back to NumPy.
FFT_UNSUPPORTED_SIZES = (7, 11, 17, 26)
# Power-of-two sizes checked for single-precision complex64 / float32 kernels.
FFT_C64_SIZES = (1, 2, 4, 8, 16, 64, 256, 1024, 4096)
# Cross-column batch widths checked for fft_cols_inexact_c128 (sub-strip, strip, >16 tiled).
FFT_COLS_COUNTS = (2, 4, 8, 17)
# Magnitude thresholds matching kernel decline guards (2^769 for f64, 2^97 for f32).
FFT_C128_DECLINE_MAGNITUDE = float(2.0 ** 769)
FFT_C64_DECLINE_MAGNITUDE = float(2.0 ** 97)
# Valid norm values accepted by the FFT hooks.
FFT_NORMS = (None, "backward", "ortho", "forward")
# Seed offset for FFT delivery cases.
FFT_CASE_SEED = 5070
# Pad and truncate target sizes for mismatched-n= cases.
FFT_PAD_TARGET = 128
FFT_TRUNC_TARGET = 32
FFT_SMOOTH_PAD_TARGET = 60
FFT_SMOOTH_TRUNC_TARGET = 12
FFT_C64_LARGE_SCALE = 1e18


def _fft_c128(n: int, kind: str = "random") -> tuple[np.ndarray]:
    """Build one `complex128` array of length `n` in the named value class.

    Args:
        n: Element count.
        kind: One of "random", "zeros", "const", "impulse", "denormal",
            "large_ok", "large_decline", "nan", "inf", "snan".

    Returns:
        1-tuple containing the contiguous `complex128` array.
    """
    rng = np.random.default_rng(FFT_CASE_SEED + n)
    if kind == "zeros":
        return (np.zeros(n, dtype=np.complex128),)
    if kind == "const":
        return (np.full(n, 1.5 - 0.75j, dtype=np.complex128),)
    if kind == "impulse":
        a = np.zeros(n, dtype=np.complex128)
        if n > 0:
            a[0] = 1.0 + 0.0j
        return (a,)
    if kind == "denormal":
        tiny = np.finfo(np.float64).smallest_subnormal
        return (((rng.integers(-20, 20, n) + 1j * rng.integers(-20, 20, n)) * tiny).astype(np.complex128),)
    base = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    if kind == "large_ok":
        return (base * 1e150,)
    if kind == "large_decline":
        base[0] = complex(FFT_C128_DECLINE_MAGNITUDE, 0.0)
        return (base,)
    if kind == "nan":
        base[n // 2] = complex(np.nan, 0.0)
        return (base,)
    if kind == "inf":
        base[n // 2] = complex(np.inf, -1.0)
        return (base,)
    if kind == "snan":
        bits = base.view(np.uint64)
        bits[0] = np.uint64(0x7FF0000000000001)
        return (base,)
    return (base,)


def _fft_f64(n: int, kind: str = "random") -> tuple[np.ndarray]:
    """Build one `float64` array of length `n` for `np.fft.rfft` and real `fft`/`ifft` cases.

    Args:
        n: Element count.
        kind: One of "random", "zeros", "const", "denormal", "large_decline", "nan", "inf".

    Returns:
        1-tuple containing the contiguous `float64` array.
    """
    rng = np.random.default_rng(FFT_CASE_SEED + 1000 + n)
    if kind == "zeros":
        return (np.zeros(n, dtype=np.float64),)
    if kind == "const":
        return (np.full(n, 2.25, dtype=np.float64),)
    if kind == "denormal":
        tiny = np.finfo(np.float64).smallest_subnormal
        return ((rng.integers(-20, 20, n) * tiny).astype(np.float64),)
    base = rng.standard_normal(n).astype(np.float64)
    if kind == "large_decline":
        base[0] = FFT_C128_DECLINE_MAGNITUDE
    elif kind == "nan":
        base[n // 2] = np.nan
    elif kind == "inf":
        base[n // 2] = np.inf
    return (base,)


def _fft_c64(n: int, kind: str = "random") -> tuple[np.ndarray]:
    """Build one `complex64` array of length `n` in the named value class.

    Args:
        n: Element count.
        kind: One of "random", "zeros", "const", "denormal", "large_ok",
            "large_decline", "nan", "inf", "snan".

    Returns:
        1-tuple containing the contiguous `complex64` array.
    """
    rng = np.random.default_rng(FFT_CASE_SEED + 2000 + n)
    if kind == "zeros":
        return (np.zeros(n, dtype=np.complex64),)
    if kind == "const":
        return (np.full(n, np.complex64(1.5 - 0.75j), dtype=np.complex64),)
    if kind == "denormal":
        tiny = np.finfo(np.float32).smallest_subnormal
        return (((rng.integers(-20, 20, n) + 1j * rng.integers(-20, 20, n)) * tiny).astype(np.complex64),)
    base = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    if kind == "large_ok":
        return ((base * FFT_C64_LARGE_SCALE).astype(np.complex64),)
    if kind == "large_decline":
        base[0] = np.complex64(FFT_C64_DECLINE_MAGNITUDE + 0.0j)
        return (base,)
    if kind == "nan":
        base[n // 2] = np.complex64(np.nan + 0.0j)
        return (base,)
    if kind == "inf":
        base[n // 2] = np.complex64(np.inf - 1.0j)
        return (base,)
    if kind == "snan":
        bits = base.view(np.uint32)
        bits[0] = np.uint32(0x7F800001)
        return (base,)
    return (base,)


def _fft_f32(n: int, kind: str = "random") -> tuple[np.ndarray]:
    """Build one `float32` array of length `n` for single-precision `rfft`/`fft`.

    Args:
        n: Element count.
        kind: One of "random", "zeros", "const", "large_decline", "nan", "inf".

    Returns:
        1-tuple containing the contiguous `float32` array.
    """
    rng = np.random.default_rng(FFT_CASE_SEED + 3000 + n)
    if kind == "zeros":
        return (np.zeros(n, dtype=np.float32),)
    if kind == "const":
        return (np.full(n, np.float32(2.25), dtype=np.float32),)
    base = rng.standard_normal(n).astype(np.float32)
    if kind == "large_decline":
        base[0] = np.float32(FFT_C64_DECLINE_MAGNITUDE)
    elif kind == "nan":
        base[n // 2] = np.float32(np.nan)
    elif kind == "inf":
        base[n // 2] = np.float32(np.inf)
    return (base,)


def _fft_irfft_special_imag(n: int, where: int) -> tuple[np.ndarray]:
    """Build an `irfft` input whose ignored DC or Nyquist imaginary component is NaN.

    Args:
        n: Output real length (input has `n // 2 + 1` complex elements).
        where: Index (`0` or `n // 2`) where `imag` is set to NaN.

    Returns:
        1-tuple containing the `complex128` array.
    """
    a = _fft_c128(n // 2 + 1)[0]
    a[where] = complex(a[where].real, np.nan)
    return (a,)


def _fft_call(fn: Callable, kwargs: dict, x: object) -> object:
    """Invoke `fn(x, **kwargs)`."""
    return fn(x, **kwargs)


def _fft_with_out(fn: Callable, out_shape: tuple[int, ...], out_dtype: type,
                  kwargs: dict, x: np.ndarray) -> object:
    """Invoke `fn(x, out=out, **kwargs)` with a fresh output buffer."""
    out = np.empty(out_shape, dtype=out_dtype)
    return fn(x, out=out, **kwargs)


def _fft_out_same(fn: Callable, x: np.ndarray) -> object:
    """Invoke `fn(x, out=x)` aliasing input and output (must fall back to NumPy)."""
    return fn(x, out=x)


def _fft_subclass(make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Wrap the array from `make` in an `ndarray` subclass."""
    return (make()[0].view(_Subclass),)


def _fft_reshape(shape: tuple[int, ...], make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Reshape the array produced by `make` to `shape`."""
    return (make()[0].reshape(shape),)


def _fft_strided(make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Return a strided view `arr[::2]` from `make`."""
    return (make()[0][::2],)


def _fft_reversed(make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Return a reversed view `arr[::-1]` from `make`."""
    return (make()[0][::-1],)


def _fft_byteswapped(make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Return a non-native-endian copy of `make`."""
    a = make()[0]
    return (a.astype(a.dtype.newbyteorder()),)


def _fft_readonly(make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Return a read-only array from `make`."""
    a = make()[0].copy()
    a.setflags(write=False)
    return (a,)


def _fft_cast(dtype: type, make: Callable[[], tuple[np.ndarray]]) -> tuple[np.ndarray]:
    """Cast the array from `make` to `dtype` without triggering ComplexWarning."""
    arr = make()[0]
    if np.iscomplexobj(arr) and not np.issubdtype(dtype, np.complexfloating):
        return (arr.real.astype(dtype),)
    return (arr.astype(dtype),)


def _fft_empty(dtype: type) -> tuple[np.ndarray]:
    """Return an empty 1D array of `dtype`."""
    return (np.empty(0, dtype=dtype),)


def _fft_0d(dtype: type) -> tuple[np.ndarray]:
    """Return a 0-dimensional array of `dtype`."""
    return (np.array(1, dtype=dtype),)


def _fft_list(n: int) -> tuple[list]:
    """Return a Python list of `n` floats."""
    return ([float(i) for i in range(n)],)


def fft_inexact_cases(op: str) -> Iterator[Case]:
    """Yield `delivery check` cases for `np.fft.fft`, `ifft`, `rfft`, or `irfft` under `install(inexact=True)`.

    Args:
        op: One of "fft", "ifft", "rfft", "irfft".

    Yields:
        Cases covering power-of-two `complex128`/`float64`, cross-column non-last-axis
        `fft`/`ifft`, smooth 2-3-5 composite lengths, single-precision `complex64`/`float32`,
        mismatched `n=` padding/truncation, `out=`, decline guards, and NumPy fallbacks.
    """
    fn_map = {"fft": np.fft.fft, "ifft": np.fft.ifft, "rfft": np.fft.rfft, "irfft": np.fft.irfft}
    kernel_map = {
        "fft": "fft_inexact_c128",
        "ifft": "ifft_inexact_c128",
        "rfft": "rfft_inexact_f64",
        "irfft": "irfft_inexact_c128",
    }
    smooth_kernel_map = {
        "fft": "fft_smooth_inexact_c128",
        "ifft": "ifft_smooth_inexact_c128",
        "rfft": "rfft_smooth_inexact_f64",
        "irfft": "irfft_smooth_inexact_c128",
    }
    c64_kernel_map = {
        "fft": "fft_inexact_c64",
        "ifft": "ifft_inexact_c64",
        "rfft": "rfft_inexact_f32",
        "irfft": "irfft_inexact_c64",
    }
    fn = fn_map[op]
    kernel = kernel_map[op] if HAS_FFT_INEXACT else None
    smooth_kernel = smooth_kernel_map[op] if HAS_FFT_INEXACT else None
    c64_kernel = c64_kernel_map[op] if HAS_FFT_INEXACT else None
    cols_kernel = ("ifft_cols_inexact_c128" if op == "ifft" else "fft_cols_inexact_c128") if HAS_FFT_INEXACT else None
    tol_c128 = spec("fft_inexact_c128")
    tol_cols = spec("fft_cols_inexact_c128")
    tol_smooth = spec("fft_smooth_inexact_c128")
    tol_c64 = spec("fft_inexact_c64")
    is_real_in = op == "rfft"
    is_irfft = op == "irfft"
    sizes = FFT_REAL_SIZES if (is_real_in or is_irfft) else FFT_C2C_SIZES
    in_dtype = np.float64 if is_real_in else np.complex128
    out_dtype = np.float64 if is_irfft else np.complex128

    def make_in(n: int, kind: str = "random") -> Callable[[], tuple[np.ndarray]]:
        """Return a zero-arg builder for a `float64`/`complex128` input for length `n`.

        Args:
            n: Target transform length.
            kind: Value class passed to the generator.

        Returns:
            Zero-argument callable returning a 1-tuple of the array.
        """
        if is_real_in:
            return partial(_fft_f64, n, kind)
        return partial(_fft_c128, n // 2 + 1 if is_irfft else n, kind)

    def make_c64_in(n: int, kind: str = "random") -> Callable[[], tuple[np.ndarray]]:
        """Return a zero-arg builder for a `float32`/`complex64` input for length `n`.

        Args:
            n: Target transform length.
            kind: Value class passed to the generator.

        Returns:
            Zero-argument callable returning a 1-tuple of the array.
        """
        if is_real_in:
            return partial(_fft_f32, n, kind)
        return partial(_fft_c64, n // 2 + 1 if is_irfft else n, kind)

    def out_len(n: int) -> int:
        """Return the output length along the transformed axis for length `n`.

        Args:
            n: Target transform length.

        Returns:
            Output axis extent (`n // 2 + 1` for `rfft`, else `n`).
        """
        return n // 2 + 1 if is_real_in else n

    # Power-of-two c128 / f64 sizes and all norm modes.
    for n in sizes:
        for norm in FFT_NORMS:
            kw = {} if norm is None else {"norm": norm}
            yield Case(op, f"np.fft.{op}(x) n={n} norm={norm}", make_in(n),
                       partial(_fft_call, fn, kw), kernel, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(x, n={n}) matching", make_in(n),
                   partial(_fft_call, fn, {"n": n}), kernel, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(x, out=out) n={n}", make_in(n),
                   partial(_fft_with_out, fn, (out_len(n),), out_dtype, {}), kernel, tolerance=tol_c128)

    # Real float64 inputs directly to fft / ifft (all sizes >= 1, including n=1, 2).
    if not (is_real_in or is_irfft):
        for n in (1, 2, 4, 16, 64, 256):
            yield Case(op, f"np.fft.{op}(f64) n={n}", partial(_fft_f64, n),
                       partial(_fft_call, fn, {}), kernel, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(f64) smooth n=15", partial(_fft_f64, 15),
                   partial(_fft_call, fn, {}), smooth_kernel, tolerance=tol_smooth)
        yield Case(op, f"np.fft.{op}(f64) smooth n=60", partial(_fft_f64, 60),
                   partial(_fft_call, fn, {}), smooth_kernel, tolerance=tol_smooth)

    # Smooth 2-3-5 composite c128 / f64 (odd & even for fft/ifft, even >= 6 incl. odd half for rfft/irfft).
    smooth_sizes = FFT_SMOOTH_REAL_SIZES if (is_real_in or is_irfft) else FFT_SMOOTH_SIZES
    for n in smooth_sizes:
        for norm in FFT_NORMS[:3]:
            kw = {"n": n} if is_irfft else {}
            if norm is not None:
                kw["norm"] = norm
            yield Case(op, f"np.fft.{op}(x) smooth n={n} norm={norm}", make_in(n),
                       partial(_fft_call, fn, kw), smooth_kernel, tolerance=tol_smooth)
    yield Case(op, f"np.fft.{op}(x, out=out) smooth n=60", make_in(60),
               partial(_fft_with_out, fn, (out_len(60),), out_dtype, {}), smooth_kernel, tolerance=tol_smooth)
    yield Case(op, f"np.fft.{op}(x) smooth n=60 nan decline", make_in(60, "nan"),
               partial(_fft_call, fn, {}), None, tolerance=tol_smooth)
    yield Case(op, f"np.fft.{op}(x) smooth n=60 large_decline", make_in(60, "large_decline"),
               partial(_fft_call, fn, {}), None, tolerance=tol_smooth)

    # Single-precision complex64 / float32 power-of-two transforms (1D, norms, batched axis=-1, declines).
    c64_sizes = FFT_REAL_SIZES[:6] if (is_real_in or is_irfft) else FFT_C64_SIZES
    for n in c64_sizes:
        yield Case(op, f"np.fft.{op}(x) c64/f32 n={n}", make_c64_in(n),
                   partial(_fft_call, fn, {}), c64_kernel, tolerance=tol_c64)
    c64_out_dtype = np.float32 if is_irfft else np.complex64
    yield Case(op, f"np.fft.{op}(x, norm='ortho') c64/f32 n=256", make_c64_in(256),
               partial(_fft_call, fn, {"norm": "ortho"}), c64_kernel, tolerance=tol_c64)
    yield Case(op, f"np.fft.{op}(x, out=out) c64/f32 n=64", make_c64_in(64),
               partial(_fft_with_out, fn, (out_len(64),), c64_out_dtype, {}), c64_kernel, tolerance=tol_c64)
    c64_in_64 = 33 if is_irfft else 64
    c64_gen_fn = _fft_f32 if is_real_in else _fft_c64
    yield Case(op, f"np.fft.{op}(2d_rows, axis=-1) c64/f32",
               partial(_fft_reshape, (4, c64_in_64), partial(c64_gen_fn, 4 * c64_in_64)),
               partial(_fft_call, fn, {"axis": -1}), c64_kernel, tolerance=tol_c64)
    if not (is_real_in or is_irfft):
        yield Case(op, f"np.fft.{op}(f32) n=64", partial(_fft_f32, 64),
                   partial(_fft_call, fn, {}), c64_kernel, tolerance=tol_c64)
    for kind in ("large_decline", "nan", "inf") if is_real_in else ("large_decline", "nan", "inf", "snan"):
        yield Case(op, f"np.fft.{op}(x) c64/f32 n=64 {kind} decline", make_c64_in(64, kind),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c64)
    yield Case(op, f"np.fft.{op}(x) c64/f32 smooth n=12 fallback", make_c64_in(12),
               partial(_fft_call, fn, {}), None, tolerance=tol_c64)

    # Value classes for pow2 c128 / f64 (taken and declined).
    taken_kinds = ("zeros", "const", "denormal") if is_real_in else ("zeros", "const", "impulse", "denormal", "large_ok")
    for kind in taken_kinds:
        for n in (16, 256):
            yield Case(op, f"np.fft.{op}(x) n={n} {kind}", make_in(n, kind),
                       partial(_fft_call, fn, {}), kernel, tolerance=tol_c128)
    decline_kinds = ("large_decline", "nan", "inf") if is_real_in else ("large_decline", "nan", "inf", "snan")
    for kind in decline_kinds:
        for n in (16, 256):
            yield Case(op, f"np.fft.{op}(x) n={n} {kind} decline", make_in(n, kind),
                       partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    if is_irfft:
        yield Case(op, "np.fft.irfft(x) nan in Y[0].imag decline", partial(_fft_irfft_special_imag, 64, 0),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)
        yield Case(op, "np.fft.irfft(x) nan in Y[M].imag decline", partial(_fft_irfft_special_imag, 64, 32),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)

    # Read-only input and singleton-batch 2D shapes are taken.
    yield Case(op, f"np.fft.{op}(readonly) n=64", partial(_fft_readonly, make_in(64)),
               partial(_fft_call, fn, {}), kernel, tolerance=tol_c128)
    in_len_64 = 33 if is_irfft else 64
    yield Case(op, f"np.fft.{op}((1, {in_len_64}), axis=-1)", partial(_fft_reshape, (1, in_len_64), make_in(64)),
               partial(_fft_call, fn, {"axis": -1}), kernel, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(({in_len_64}, 1), axis=0)", partial(_fft_reshape, (in_len_64, 1), make_in(64)),
               partial(_fft_call, fn, {"axis": 0}), kernel, tolerance=tol_c128)

    # Multi-slice batched shapes.
    yield Case(op, f"np.fft.{op}(2d_rows, axis=-1) fallback",
               partial(_fft_reshape, (4, in_len_64), partial(_fft_f64 if is_real_in else _fft_c128, 4 * in_len_64)),
               partial(_fft_call, fn, {"axis": -1}), None, tolerance=tol_c128)
    if not (is_real_in or is_irfft):
        for cols in FFT_COLS_COUNTS:
            yield Case(op, f"np.fft.{op}(2d_cols (64, {cols}), axis=0)",
                       partial(_fft_reshape, (64, cols), partial(_fft_c128, 64 * cols)),
                       partial(_fft_call, fn, {"axis": 0}), cols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols (64, 8), axis=0, norm='ortho')",
                   partial(_fft_reshape, (64, 8), partial(_fft_c128, 64 * 8)),
                   partial(_fft_call, fn, {"axis": 0, "norm": "ortho"}), cols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols f64 (64, 8), axis=0)",
                   partial(_fft_reshape, (64, 8), partial(_fft_f64, 64 * 8)),
                   partial(_fft_call, fn, {"axis": 0}), cols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(3d (3, 16, 4), axis=1)",
                   partial(_fft_reshape, (3, 16, 4), partial(_fft_c128, 3 * 16 * 4)),
                   partial(_fft_call, fn, {"axis": 1}), cols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols (64, 8), axis=0) nan decline",
                   partial(_fft_reshape, (64, 8), partial(_fft_c128, 64 * 8, "nan")),
                   partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols (12, 4), axis=0) smooth fallback",
                   partial(_fft_reshape, (12, 4), partial(_fft_c128, 12 * 4)),
                   partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
    else:
        rcols_kernel = ("irfft_cols_inexact_c128" if is_irfft else "rfft_cols_inexact_f64") if HAS_FFT_INEXACT else None
        rcols_in_rows = 33 if is_irfft else 64
        rcols_gen = _fft_f64 if is_real_in else _fft_c128
        for cols in FFT_COLS_COUNTS:
            yield Case(op, f"np.fft.{op}(2d_cols ({rcols_in_rows}, {cols}), axis=0)",
                       partial(_fft_reshape, (rcols_in_rows, cols), partial(rcols_gen, rcols_in_rows * cols)),
                       partial(_fft_call, fn, {"axis": 0}), rcols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols ({rcols_in_rows}, 8), axis=0, norm='ortho')",
                   partial(_fft_reshape, (rcols_in_rows, 8), partial(rcols_gen, rcols_in_rows * 8)),
                   partial(_fft_call, fn, {"axis": 0, "norm": "ortho"}), rcols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols ({rcols_in_rows}, 5), axis=0, norm='forward')",
                   partial(_fft_reshape, (rcols_in_rows, 5), partial(rcols_gen, rcols_in_rows * 5)),
                   partial(_fft_call, fn, {"axis": 0, "norm": "forward"}), rcols_kernel, tolerance=tol_cols)
        rcols_out_rows = 64 if is_irfft else 33
        yield Case(op, f"np.fft.{op}(2d_cols, axis=0, out=out) even",
                   partial(_fft_reshape, (rcols_in_rows, 8), partial(rcols_gen, rcols_in_rows * 8)),
                   partial(_fft_with_out, fn, (rcols_out_rows, 8), out_dtype, {"axis": 0}), rcols_kernel,
                   tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols, axis=0, out=out) odd",
                   partial(_fft_reshape, (rcols_in_rows, 5), partial(rcols_gen, rcols_in_rows * 5)),
                   partial(_fft_with_out, fn, (rcols_out_rows, 5), out_dtype, {"axis": 0}), rcols_kernel,
                   tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols, axis=0, n=128) padded",
                   partial(_fft_reshape, (rcols_in_rows, 8), partial(rcols_gen, rcols_in_rows * 8)),
                   partial(_fft_call, fn, {"axis": 0, "n": 128}), rcols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols, axis=0, n=128) odd padded",
                   partial(_fft_reshape, (rcols_in_rows, 5), partial(rcols_gen, rcols_in_rows * 5)),
                   partial(_fft_call, fn, {"axis": 0, "n": 128}), rcols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols, axis=0, n=32) truncated",
                   partial(_fft_reshape, (rcols_in_rows, 8), partial(rcols_gen, rcols_in_rows * 8)),
                   partial(_fft_call, fn, {"axis": 0, "n": 32}), rcols_kernel, tolerance=tol_cols)
        rcols_3d_rows = 9 if is_irfft else 16
        yield Case(op, f"np.fft.{op}(3d (3, {rcols_3d_rows}, 4), axis=1)",
                   partial(_fft_reshape, (3, rcols_3d_rows, 4), partial(rcols_gen, 3 * rcols_3d_rows * 4)),
                   partial(_fft_call, fn, {"axis": 1}), rcols_kernel, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(3d (2, {rcols_3d_rows}, 5), axis=1) odd",
                   partial(_fft_reshape, (2, rcols_3d_rows, 5), partial(rcols_gen, 2 * rcols_3d_rows * 5)),
                   partial(_fft_call, fn, {"axis": 1}), rcols_kernel, tolerance=tol_cols)
        for kind in ("nan", "inf", "large_decline"):
            yield Case(op, f"np.fft.{op}(2d_cols, axis=0) {kind} decline",
                       partial(_fft_reshape, (rcols_in_rows, 8), partial(rcols_gen, rcols_in_rows * 8, kind)),
                       partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
            yield Case(op, f"np.fft.{op}(2d_cols, axis=0) odd {kind} decline",
                       partial(_fft_reshape, (rcols_in_rows, 5), partial(rcols_gen, rcols_in_rows * 5, kind)),
                       partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
        if is_irfft:
            def _make_irfft_dc_nyq_nan(row: int, cols: int) -> tuple[np.ndarray]:
                """Return a 2D half-spectrum with NaN in the ignored imaginary part at `row`."""
                arr = _fft_c128(33 * cols)[0].reshape(33, cols).copy()
                arr[row, 1] = 1.0 + 1j * np.nan
                return (arr,)
            yield Case(op, "np.fft.irfft(2d_cols, axis=0) DC imag nan decline",
                       partial(_make_irfft_dc_nyq_nan, 0, 8),
                       partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
            yield Case(op, "np.fft.irfft(2d_cols, axis=0) Nyquist imag nan decline",
                       partial(_make_irfft_dc_nyq_nan, 32, 5),
                       partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
        yield Case(op, f"np.fft.{op}(2d_cols smooth, axis=0) fallback",
                   partial(_fft_reshape, (7 if is_irfft else 12, 4),
                           partial(rcols_gen, (7 if is_irfft else 12) * 4)),
                   partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_cols)
        f32_cols_gen = _fft_f32 if is_real_in else _fft_c64
        yield Case(op, f"np.fft.{op}(2d_cols f32/c64, axis=0) fallback",
                   partial(_fft_reshape, (rcols_in_rows, 4), partial(f32_cols_gen, rcols_in_rows * 4)),
                   partial(_fft_call, fn, {"axis": 0}), None, tolerance=tol_c64)

    # Mismatched n= (padding/truncation) for pow2 & smooth, plus unsupported prime/odd lengths.
    yield Case(op, f"np.fft.{op}(x, n={FFT_PAD_TARGET}) padded", make_in(64),
               partial(_fft_call, fn, {"n": FFT_PAD_TARGET}), kernel, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, n={FFT_TRUNC_TARGET}) truncated", make_in(64),
               partial(_fft_call, fn, {"n": FFT_TRUNC_TARGET}), kernel, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, n={FFT_SMOOTH_PAD_TARGET}) smooth padded", make_in(24),
               partial(_fft_call, fn, {"n": FFT_SMOOTH_PAD_TARGET}), smooth_kernel, tolerance=tol_smooth)
    yield Case(op, f"np.fft.{op}(x, n={FFT_SMOOTH_TRUNC_TARGET}) smooth truncated", make_in(24),
               partial(_fft_call, fn, {"n": FFT_SMOOTH_TRUNC_TARGET}), smooth_kernel, tolerance=tol_smooth)
    yield Case(op, f"np.fft.{op}(x, n={FFT_PAD_TARGET}) c64/f32 padded", make_c64_in(64),
               partial(_fft_call, fn, {"n": FFT_PAD_TARGET}), c64_kernel, tolerance=tol_c64)
    for n in FFT_UNSUPPORTED_SIZES:
        yield Case(op, f"np.fft.{op}(x) unsupported n={n}", make_in(n if not is_irfft else 2 * n),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    if is_real_in or is_irfft:
        yield Case(op, f"np.fft.{op}(x) n=2 below min", make_in(2),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(x) odd n=9 fallback", make_in(9),
                   partial(_fft_call, fn, {"n": 9}), None, tolerance=tol_c128)

    # Invalid arguments (exceptions must match NumPy exactly).
    yield Case(op, f"np.fft.{op}(x, norm='bad')", make_in(16),
               partial(_fft_call, fn, {"norm": "bad"}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, axis=None)", make_in(16),
               partial(_fft_call, fn, {"axis": None}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, axis=5)", make_in(16),
               partial(_fft_call, fn, {"axis": 5}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, n=0)", make_in(16),
               partial(_fft_call, fn, {"n": 0}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, out=wrong_shape)", make_in(16),
               partial(_fft_with_out, fn, (out_len(16) + 1,), out_dtype, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(x, out=wrong_dtype)", make_in(16),
               partial(_fft_with_out, fn, (out_len(16),), np.complex64, {}), None, tolerance=tol_c128)
    if not (is_real_in or is_irfft):
        yield Case(op, f"np.fft.{op}(x, out=x) aliased", make_in(64),
                   partial(_fft_out_same, fn), None, tolerance=tol_c128)

    # Non-contiguous, non-native, unsupported dtype, empty, 0-d, subclass, list inputs.
    yield Case(op, f"np.fft.{op}(strided)", partial(_fft_strided, make_in(128)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(reversed)", partial(_fft_reversed, make_in(64)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(byteswapped)", partial(_fft_byteswapped, make_in(64)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(subclass)", partial(_fft_subclass, make_in(64)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(list)", partial(_fft_list, 16),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(empty)", partial(_fft_empty, in_dtype),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(0d)", partial(_fft_0d, in_dtype),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(int64)", partial(_fft_cast, np.int64, make_in(64)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    if is_real_in or is_irfft:
        wrong_dt = np.complex64 if is_real_in else np.float32
        yield Case(op, f"np.fft.{op}({wrong_dt.__name__})", partial(_fft_cast, wrong_dt, make_in(64)),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)


def _fft2_tol(base_spec: object, factor: float = 2.0) -> object:
    """Return a tolerance object scaling `base_spec.tolerance_rel_l2` by `factor` for 2D FFTs.

    Args:
        base_spec: Loaded judge `Kernel` spec for `fft_inexact_c128` or `fft_inexact_c64`.
        factor: Multiplier applied to the 1D tolerance bound.

    Returns:
        Namespace exposing `tolerance_rel_l2` as expected by `delivery.check._within_tolerance`.
    """
    from types import SimpleNamespace
    base_rel_l2 = base_spec.tolerance_rel_l2

    def scaled_rel_l2(n: int) -> float:
        """Return `factor` times the base relative L2 bound for transform length `n`."""
        return factor * float(base_rel_l2(n))

    return SimpleNamespace(tolerance_rel_l2=scaled_rel_l2)


# NumPy 2.3 and 2.4 ignore `out=` in `ifft2` and `irfft2`; NumPy 2.5 honors it.
# Mirror `hk_prepare_fft_ifft2` / `hk_prepare_fft_irfft2` in fft.c.
_IFFT2_OUT_PROBE = np.zeros((3, 3), dtype=np.complex128)
_IFFT2_HONORS_OUT = np.fft.ifft2(np.zeros((3, 3), dtype=np.complex128), out=_IFFT2_OUT_PROBE) is _IFFT2_OUT_PROBE
_IRFFT2_OUT_PROBE = np.zeros((3, 2), dtype=np.float64)
_IRFFT2_HONORS_OUT = np.fft.irfft2(np.zeros((3, 2), dtype=np.complex128), out=_IRFFT2_OUT_PROBE) is _IRFFT2_OUT_PROBE


def fft2_inexact_cases(op: str) -> Iterator[Case]:
    """Yield `delivery check` cases for `np.fft.fft2`, `ifft2`, `rfft2`, or `irfft2`.

    Args:
        op: One of "fft2", "ifft2", "rfft2", "irfft2".

    Yields:
        Cases covering zero-transpose and cache-blocked transpose paths, pow2 and
        smooth 2-3-5 shapes, `complex64`/`float32`, real inputs to `fft2`/`ifft2`,
        3D batches, `s=` padding/truncation, `out=`, edge `axes`, declines, and
        NumPy fallbacks.
    """
    fn_map = {"fft2": np.fft.fft2, "ifft2": np.fft.ifft2, "rfft2": np.fft.rfft2, "irfft2": np.fft.irfft2}
    c128_k_map = {
        "fft2": "fft2_inexact_c128",
        "ifft2": "ifft2_inexact_c128",
        "rfft2": "rfft2_inexact_f64",
        "irfft2": "irfft2_inexact_c128",
    }
    c64_k_map = {
        "fft2": "fft2_inexact_c64",
        "ifft2": "ifft2_inexact_c64",
        "rfft2": "rfft2_inexact_f32",
        "irfft2": "irfft2_inexact_c64",
    }
    fn = fn_map[op]
    k_c128 = c128_k_map[op] if HAS_FFT_INEXACT else None
    k_c64 = c64_k_map[op] if HAS_FFT_INEXACT else None
    tol_c128 = _fft2_tol(spec("fft_inexact_c128"))
    tol_c64 = _fft2_tol(spec("fft_inexact_c64"))
    is_real_in = op == "rfft2"
    is_irfft = op == "irfft2"
    in_dtype = np.float64 if is_real_in else np.complex128
    out_dtype = np.float64 if is_irfft else np.complex128
    c64_out_dtype = np.float32 if is_irfft else np.complex64

    def make_2d(shape: tuple[int, ...], kind: str = "random", single: bool = False) -> Callable[[], tuple[np.ndarray]]:
        """Return a builder for a 2D/3D array matching `op` and logical transform shape `shape`."""
        r_shape = (*shape[:-1], shape[-1] // 2 + 1) if is_irfft else shape
        total = int(np.prod(r_shape))
        if single:
            gen = _fft_f32 if is_real_in else _fft_c64
        else:
            gen = _fft_f64 if is_real_in else _fft_c128
        return partial(_fft_reshape, r_shape, partial(gen, total, kind))

    def out_shape_of(shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return output shape for logical transform shape `shape`."""
        if is_real_in:
            return (*shape[:-1], shape[-1] // 2 + 1)
        return shape

    # Zero-transpose pow2 shapes and norms.
    for shape in ((16, 32), (64, 64), (1, 16), (16, 4)):
        for norm in FFT_NORMS[:3]:
            kw = {} if norm is None else {"norm": norm}
            yield Case(op, f"np.fft.{op}{shape} norm={norm}", make_2d(shape),
                       partial(_fft_call, fn, kw), k_c128, tolerance=tol_c128)
    # Cache-blocked transpose path (large pow2 >= 1024x512).
    large_shape = (1024, 512) if not is_real_in else (1024, 1024)
    yield Case(op, f"np.fft.{op}{large_shape} transpose path", make_2d(large_shape),
               partial(_fft_call, fn, {"norm": "ortho"}), k_c128, tolerance=tol_c128)
    # Smooth 2-3-5 shapes (taken on x86-64; left to NumPy on ARM64).
    for shape in ((12, 30), (24, 15 if not (is_real_in or is_irfft) else 20)):
        yield Case(op, f"np.fft.{op}{shape} smooth", make_2d(shape),
                   partial(_fft_call, fn, {}), k_c128 if ON_X86_64 else None, tolerance=tol_c128)
    # Single-precision complex64 / float32.
    for shape in ((16, 32), (64, 64)):
        yield Case(op, f"np.fft.{op}{shape} c64/f32", make_2d(shape, single=True),
                   partial(_fft_call, fn, {"norm": "ortho"}), k_c64, tolerance=tol_c64)
    # Real inputs directly to fft2 / ifft2.
    if not (is_real_in or is_irfft):
        yield Case(op, f"np.fft.{op}(f64 (32, 16))",
                   partial(_fft_reshape, (32, 16), partial(_fft_f64, 32 * 16)),
                   partial(_fft_call, fn, {}), k_c128, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(f32 (32, 16))",
                   partial(_fft_reshape, (32, 16), partial(_fft_f32, 32 * 16)),
                   partial(_fft_call, fn, {}), k_c64, tolerance=tol_c64)
        yield Case(op, f"np.fft.{op}(f64 (1024, 512)) transpose",
                   partial(_fft_reshape, (1024, 512), partial(_fft_f64, 1024 * 512)),
                   partial(_fft_call, fn, {}), k_c128, tolerance=tol_c128)
    # 3D batched last two axes.
    yield Case(op, f"np.fft.{op}(3d (3, 16, 32))", make_2d((3, 16, 32)),
               partial(_fft_call, fn, {}), k_c128, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(3d (2, 16, 32)) c64/f32", make_2d((2, 16, 32), single=True),
               partial(_fft_call, fn, {}), k_c64, tolerance=tol_c64)
    # s= padding & truncation.
    yield Case(op, f"np.fft.{op}(s=(32, 64)) padded", make_2d((16, 32)),
               partial(_fft_call, fn, {"s": (32, 64)}), k_c128, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(s=(8, 16)) truncated", make_2d((16, 32)),
               partial(_fft_call, fn, {"s": (8, 16)}), k_c128, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(s=(32, 64)) c64/f32 padded", make_2d((16, 32), single=True),
               partial(_fft_call, fn, {"s": (32, 64)}), k_c64, tolerance=tol_c64)
    # out= valid, aliased, wrong shape/dtype, and mismatched s[0].
    honors_out = (
        True if op in ("fft2", "rfft2") else (_IFFT2_HONORS_OUT if op == "ifft2" else _IRFFT2_HONORS_OUT)
    )
    yield Case(op, f"np.fft.{op}(out=out)", make_2d((16, 32)),
               partial(_fft_with_out, fn, out_shape_of((16, 32)), out_dtype, {}),
               k_c128 if honors_out else None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(out=out) c64/f32", make_2d((16, 32), single=True),
               partial(_fft_with_out, fn, out_shape_of((16, 32)), c64_out_dtype, {}),
               k_c64 if honors_out else None, tolerance=tol_c64)
    yield Case(op, f"np.fft.{op}(out=out, s=(16, 64))", make_2d((16, 32)),
               partial(_fft_with_out, fn, out_shape_of((16, 64)), out_dtype, {"s": (16, 64)}),
               k_c128 if honors_out else None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(out=out, s=(32, 32))", make_2d((16, 32)),
               partial(_fft_with_out, fn, out_shape_of((32, 32)), out_dtype, {"s": (32, 32)}),
               k_c128 if (is_irfft and honors_out) else None, tolerance=tol_c128)
    if not (is_real_in or is_irfft):
        yield Case(op, f"np.fft.{op}(out=x) aliased", make_2d((16, 32)),
                   partial(_fft_out_same, fn), None, tolerance=tol_c128)
    # Declines (non-finite / overflow risk).
    for kind in ("nan", "inf", "large_decline"):
        yield Case(op, f"np.fft.{op}(2d) {kind} decline", make_2d((16, 32), kind),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c128)
        yield Case(op, f"np.fft.{op}(2d) c64/f32 {kind} decline", make_2d((16, 32), kind, single=True),
                   partial(_fft_call, fn, {}), None, tolerance=tol_c64)
    # Axes / s edge cases and fallbacks.
    yield Case(op, f"np.fft.{op}(axes=(0, 1))", make_2d((16, 32)),
               partial(_fft_call, fn, {"axes": (0, 1)}), k_c128, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(axes=None) 2d", make_2d((16, 32)),
               partial(_fft_call, fn, {"axes": None}), k_c128, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(axes=None) 3d fallback", make_2d((2, 8, 8)),
               partial(_fft_call, fn, {"axes": None}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(s=(8, 8), axes=None) fallback", make_2d((16, 32)),
               partial(_fft_call, fn, {"s": (8, 8), "axes": None}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(axes=(-1, -2)) reversed fallback", make_2d((16, 32)),
               partial(_fft_call, fn, {"axes": (-1, -2)}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(axes=(0, 2)) non-adjacent fallback", make_2d((2, 8, 16)),
               partial(_fft_call, fn, {"axes": (0, 2)}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(prime (7, 11)) fallback", make_2d((7, 11 if not (is_real_in or is_irfft) else 14)),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(fortran) fallback",
               lambda: (np.asfortranarray(make_2d((16, 32))()[0]),),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)
    yield Case(op, f"np.fft.{op}(empty) fallback",
               lambda: (np.empty((0, 8), dtype=in_dtype),),
               partial(_fft_call, fn, {}), None, tolerance=tol_c128)


# --- bottleneck's nanmean, nanstd, nanmin and nanmax -----------------------

# The four functions served through bottleneck, each an operation of its own.
BN_FUNCTIONS = ("nanmean", "nanstd", "nanmin", "nanmax")
# Shapes of the C-ordered matrices the value classes fill, rows by columns:
# one element, one row, one column, either side of a block of 32 columns, and
# the application's window length with a block's worth of columns.
BN_SHAPES = ((1, 1), (1, 7), (7, 1), (3, 31), (5, 33), (40, 37), (252, 64))
# Columns of the rolling windows built over a one-dimensional array of
# values: rows overlap, as in empyrical's rolling statistics.
BN_WINDOW_COLS = (1, 3, 33, 64)
# Element count the windows are built over.
BN_WINDOW_N = 300
# Values of ddof the nanstd cases try besides the default: bottleneck takes
# any int, and a large one gives NaN everywhere.
BN_DDOFS = (0, 1, 2, -1, 1000)
# Shape of the matrices of the layout and spelling cases, large enough that
# the hook releases the interpreter lock (HK_NOGIL_MIN_N).
BN_LAYOUT_SHAPE = (300, 41)
# Elements left between the rows of the matrix whose rows have gaps.
BN_GAP = 5
# Element counts of the one-dimensional arrays the value classes fill, reduced
# over every element: one element, either side of a block of 16, a series of
# twenty years of trading days, and one long enough to release the
# interpreter lock (HK_NOGIL_MIN_N).
BN_ALL_SIZES = (1, 2, 15, 16, 17, 33, 5040, 10000)
# The kernels' forms, as in their names: down the columns of a matrix, along
# its rows, and over every element.
BN_COLS, BN_ROWS, BN_ALL = "cols", "rows", "all"


def _bn(function: str):
    """Return one of bottleneck's functions, looked up at call time."""
    import bottleneck

    return getattr(bottleneck, function)


def _bn_call(function: str, a, *args, **kwargs):
    """Call bottleneck's `function` on `a` with the given arguments."""
    return _bn(function)(a, *args, **kwargs)


def _bn_keywords(function: str) -> dict:
    """Return the keywords every case of a function passes: ddof=1 for nanstd, as empyrical does."""
    return {"ddof": 1} if function == "nanstd" else {}


def _bn_case(function: str, label: str, maker: Callable[[], object], call: Callable, form: str | None) -> Case:
    """Return one case of a bottleneck function.

    Args:
        function: One of BN_FUNCTIONS.
        label: What the call is.
        maker: Builds the array.
        call: Makes the call on the array.
        form: The kernel that must take the call, as one of BN_FORMS, or None
            when no kernel may.

    Returns:
        The case, under the operation `bn.<function>`.
    """
    return Case(f"bn.{function}", f"bn.{function} {label}", partial(_made, maker), call,
                f"{function}_{form}_f64" if form else None)


def _bn_matrix(maker: Callable[[], np.ndarray], rows: int, cols: int) -> np.ndarray:
    """Return the values of `maker` as a C-ordered matrix of `rows` by `cols`."""
    return maker().reshape(rows, cols)


def _bn_windows(maker: Callable[[], np.ndarray], cols: int) -> np.ndarray:
    """Return rolling windows of `cols` elements over the values of `maker`, one window per row.

    The layout of the view empyrical reduces, `rolling_window(x, cols).T`:
    row i is x[i : i + cols], so consecutive rows overlap and the elements of
    a row are adjacent. Read-only, as an overlapping view should be.
    """
    x = maker()
    rows = len(x) - cols + 1
    return np.lib.stride_tricks.as_strided(x, (rows, cols), (8, 8), writeable=False)


def _bn_random(rows: int, cols: int) -> np.ndarray:
    """Return a C-ordered float64 matrix of random values with some NaN."""
    return values("f64", rows * cols, "nan_some", 0, "bn").reshape(rows, cols)


def _bn_axis1_form(cols: int) -> str:
    """Return the kernel that takes axis 1 of a C-ordered matrix of `cols` columns.

    With one column the kept axis has a stride of one element too, and the
    column kernel takes it; otherwise the row kernel does (hook_bottleneck.c).
    """
    return BN_COLS if cols == 1 else BN_ROWS


def _bn_value_cases(function: str) -> Iterator[Case]:
    """Yield every float64 value class in each form: C-ordered matrices and rolling windows along each axis, and every element."""
    keywords = _bn_keywords(function)
    down = partial(_bn_call, function, axis=0, **keywords)
    along = partial(_bn_call, function, axis=1, **keywords)
    every = partial(_bn_call, function, **keywords)
    for rows, cols in BN_SHAPES:
        for _, _, label, maker in value_arrays("f64", (rows * cols,), arg="bn"):
            matrix = partial(_bn_matrix, maker, rows, cols)
            yield _bn_case(function, f"{rows}x{cols} {label}", matrix, down, BN_COLS)
            yield _bn_case(function, f"(a, axis=1) {rows}x{cols} {label}", matrix, along, _bn_axis1_form(cols))
    for cols in BN_WINDOW_COLS:
        for _, _, label, maker in value_arrays("f64", (BN_WINDOW_N,), arg="bn"):
            yield _bn_case(function, f"windows of {cols} {label}", partial(_bn_windows, maker, cols), down, BN_COLS)
    for n in BN_ALL_SIZES:
        for _, _, label, maker in value_arrays("f64", (n,), arg="bn"):
            yield _bn_case(function, f"(a) n={n} {label}", maker, every, BN_ALL)


def _bn_positional(ddof: int, axis: int, a: np.ndarray) -> np.ndarray:
    """Return `bn.nanstd(a, axis, ddof)`, every argument by position."""
    return _bn("nanstd")(a, axis, ddof)


def _bn_ddof_cases() -> Iterator[Case]:
    """Yield nanstd with every value of ddof, by keyword and by position, in each form."""
    rows, cols = BN_SHAPES[-2]
    for ddof in BN_DDOFS:
        for cls in ("random", "nan_some", "nan_all", "zeros", "inf_mix"):
            maker = partial(lambda c: values("f64", rows * cols, c, 0, "bn").reshape(rows, cols), cls)
            for axis, form in ((0, BN_COLS), (1, BN_ROWS)):
                yield _bn_case("nanstd", f"{rows}x{cols} x={cls} axis={axis} ddof={ddof}", maker,
                               partial(_bn_call, "nanstd", axis=axis, ddof=ddof), form)
                yield _bn_case("nanstd", f"{rows}x{cols} x={cls} (a, {axis}, {ddof})", maker,
                               partial(_bn_positional, ddof, axis), form)
            yield _bn_case("nanstd", f"{rows}x{cols} x={cls} axis=None ddof={ddof}", maker,
                           partial(_bn_call, "nanstd", axis=None, ddof=ddof), BN_ALL)


def _bn_fortran(rows: int, cols: int) -> np.ndarray:
    """Return a Fortran-ordered matrix: its axis 1 is the one a column kernel reduces, its axis 0 a row kernel's."""
    return np.asfortranarray(_bn_random(rows, cols))


def _bn_gapped(rows: int, cols: int) -> np.ndarray:
    """Return a matrix whose rows are BN_GAP elements apart: the first columns of a wider one."""
    return _bn_random(rows, cols + BN_GAP)[:, :cols]


def _bn_layout_cases(function: str) -> Iterator[Case]:
    """Yield the spellings and layouts the kernels take, and the ones they leave to bottleneck."""
    rows, cols = BN_LAYOUT_SHAPE
    keywords = _bn_keywords(function)
    matrix = partial(_bn_random, rows, cols)
    line = lambda: values("f64", rows * cols, "nan_some", 0, "bn")  # noqa: E731
    taking = (
        ("(a, 0)", matrix, lambda a, f=function, k=keywords: _bn(f)(a, 0, **k), BN_COLS),
        ("(a, axis=0)", matrix, partial(_bn_call, function, axis=0, **keywords), BN_COLS),
        ("(a, axis=-2)", matrix, partial(_bn_call, function, axis=-2, **keywords), BN_COLS),
        ("(a=a, axis=0)", matrix, lambda a, f=function, k=keywords: _bn(f)(a=a, axis=0, **k), BN_COLS),
        ("(a, 1)", matrix, lambda a, f=function, k=keywords: _bn(f)(a, 1, **k), BN_ROWS),
        ("(a, axis=1)", matrix, partial(_bn_call, function, axis=1, **keywords), BN_ROWS),
        ("(a, axis=-1)", matrix, partial(_bn_call, function, axis=-1, **keywords), BN_ROWS),
        ("(a=a, axis=1)", matrix, lambda a, f=function, k=keywords: _bn(f)(a=a, axis=1, **k), BN_ROWS),
        ("(a) no axis", matrix, partial(_bn_call, function, **keywords), BN_ALL),
        ("(a, axis=None)", matrix, partial(_bn_call, function, axis=None, **keywords), BN_ALL),
        ("(a, None)", matrix, lambda a, f=function, k=keywords: _bn(f)(a, None, **k), BN_ALL),
        ("(a=a)", matrix, lambda a, f=function, k=keywords: _bn(f)(a=a, **k), BN_ALL),
        ("(a) 1-D", line, partial(_bn_call, function, **keywords), BN_ALL),
        ("(a, axis=0) 1-D", line, partial(_bn_call, function, axis=0, **keywords), BN_ALL),
        ("(a, axis=-1) 1-D", line, partial(_bn_call, function, axis=-1, **keywords), BN_ALL),
        ("(a, axis=None) Fortran order", partial(_bn_fortran, rows, cols),
         partial(_bn_call, function, axis=None, **keywords), BN_ALL),
        ("(a) 3-D", lambda: _bn_random(rows, cols)[:, :40].copy().reshape(rows, 4, 10),
         partial(_bn_call, function, **keywords), BN_ALL),
        ("(a, axis=1) Fortran order", partial(_bn_fortran, rows, cols),
         partial(_bn_call, function, axis=1, **keywords), BN_COLS),
        ("(a, axis=-1) Fortran order", partial(_bn_fortran, rows, cols),
         partial(_bn_call, function, axis=-1, **keywords), BN_COLS),
        ("(a, axis=0) Fortran order", partial(_bn_fortran, rows, cols),
         partial(_bn_call, function, axis=0, **keywords), BN_ROWS),
        ("(a, axis=0) rows with gaps", partial(_bn_gapped, rows, cols),
         partial(_bn_call, function, axis=0, **keywords), BN_COLS),
        ("(a, axis=1) rows with gaps", partial(_bn_gapped, rows, cols),
         partial(_bn_call, function, axis=1, **keywords), BN_ROWS),
        ("(a, axis=0) misaligned", lambda r=rows, c=cols: _misaligned(_bn_random(r, c).ravel()).reshape(r, c),
         partial(_bn_call, function, axis=0, **keywords), BN_COLS),
        ("(a, axis=1) misaligned", lambda r=rows, c=cols: _misaligned(_bn_random(r, c).ravel()).reshape(r, c),
         partial(_bn_call, function, axis=1, **keywords), BN_ROWS),
        ("(a) misaligned", lambda r=rows, c=cols: _misaligned(_bn_random(r, c).ravel()),
         partial(_bn_call, function, **keywords), BN_ALL),
        ("(a, axis=0) read-only", lambda r=rows, c=cols: _readonly(_bn_random(r, c).ravel()).reshape(r, c),
         partial(_bn_call, function, axis=0, **keywords), BN_COLS),
        ("(a, axis=1) read-only", lambda r=rows, c=cols: _readonly(_bn_random(r, c).ravel()).reshape(r, c),
         partial(_bn_call, function, axis=1, **keywords), BN_ROWS),
        ("(a) read-only", lambda r=rows, c=cols: _readonly(_bn_random(r, c).ravel()),
         partial(_bn_call, function, **keywords), BN_ALL),
    )
    for text, maker, call, form in taking:
        yield _bn_case(function, f"{text} {rows}x{cols}", maker, call, form)
    never = (
        ("(a, axis=np.int64(0))", matrix, partial(_bn_call, function, axis=np.int64(0), **keywords)),
        ("(a, axis=True)", matrix, partial(_bn_call, function, axis=True, **keywords)),
        ("(a, axis=2) out of range", matrix, partial(_bn_call, function, axis=2, **keywords)),
        ("(a, axis=-3) out of range", matrix, partial(_bn_call, function, axis=-3, **keywords)),
        ("(a, axis=0, out=None) unknown keyword", matrix, partial(_bn_call, function, axis=0, out=None)),
        ("(a, 0, 1, 2) too many", matrix, lambda a, f=function: _bn(f)(a, 0, 1, 2)),
        ("1-D (a, axis=1) out of range", line, partial(_bn_call, function, axis=1, **keywords)),
        ("1-D (a, axis=np.int64(0))", line, partial(_bn_call, function, axis=np.int64(0), **keywords)),
        ("1-D strided", lambda: line()[::2], partial(_bn_call, function, **keywords)),
        ("1-D reversed", lambda: line()[::-1], partial(_bn_call, function, **keywords)),
        ("1-D empty", lambda: np.empty(0), partial(_bn_call, function, **keywords)),
        ("0-D", lambda: np.array(2.5), partial(_bn_call, function, **keywords)),
        ("(a) columns strided", lambda: _bn_random(rows, 2 * cols)[:, ::2], partial(_bn_call, function, **keywords)),
        ("(a) rows with gaps", partial(_bn_gapped, rows, cols), partial(_bn_call, function, **keywords)),
        ("(a) transposed 3-D", lambda: _bn_random(rows, cols)[:, :40].copy().reshape(rows, 4, 10).transpose(1, 0, 2),
         partial(_bn_call, function, **keywords)),
        ("3-D (a, axis=0)", lambda: _bn_random(rows, cols)[:, :40].reshape(rows, 4, 10),
         partial(_bn_call, function, axis=0, **keywords)),
        ("float32", lambda: _bn_random(rows, cols).astype(np.float32), partial(_bn_call, function, axis=0, **keywords)),
        ("float32 (a)", lambda: _bn_random(rows, cols).astype(np.float32), partial(_bn_call, function, **keywords)),
        ("int64", lambda: np.arange(rows * cols, dtype=np.int64).reshape(rows, cols),
         partial(_bn_call, function, axis=0, **keywords)),
        ("byte-swapped", lambda: _byteswapped(_bn_random(rows, cols)), partial(_bn_call, function, axis=0, **keywords)),
        ("byte-swapped (a)", lambda: _byteswapped(_bn_random(rows, cols)), partial(_bn_call, function, **keywords)),
        ("subclass", lambda: _bn_random(rows, cols).view(_Subclass), partial(_bn_call, function, axis=0, **keywords)),
        ("subclass (a)", lambda: _bn_random(rows, cols).view(_Subclass), partial(_bn_call, function, **keywords)),
        ("list", lambda: _bn_random(4, 3).tolist(), partial(_bn_call, function, axis=0, **keywords)),
        ("list (a)", lambda: _bn_random(4, 3).tolist(), partial(_bn_call, function, **keywords)),
        ("rows reversed", lambda: _bn_random(rows, cols)[::-1], partial(_bn_call, function, axis=0, **keywords)),
        ("rows reversed (a, axis=1)", lambda: _bn_random(rows, cols)[::-1], partial(_bn_call, function, axis=1, **keywords)),
        ("columns strided", lambda: _bn_random(rows, 2 * cols)[:, ::2], partial(_bn_call, function, axis=0, **keywords)),
        ("columns strided (a, axis=1)", lambda: _bn_random(rows, 2 * cols)[:, ::2],
         partial(_bn_call, function, axis=1, **keywords)),
        ("row stride 0", lambda: np.broadcast_to(_bn_random(1, cols), (rows, cols)),
         partial(_bn_call, function, axis=0, **keywords)),
        ("row stride 0 (a, axis=1)", lambda: np.broadcast_to(_bn_random(1, cols), (rows, cols)),
         partial(_bn_call, function, axis=1, **keywords)),
        ("0 rows", lambda: _bn_random(0, cols), partial(_bn_call, function, axis=0, **keywords)),
        ("0 rows (a, axis=1)", lambda: _bn_random(0, cols), partial(_bn_call, function, axis=1, **keywords)),
        ("0 columns", lambda: _bn_random(rows, 0), partial(_bn_call, function, axis=0, **keywords)),
        ("0 columns (a, axis=1)", lambda: _bn_random(rows, 0), partial(_bn_call, function, axis=1, **keywords)),
        ("0 columns (a)", lambda: _bn_random(rows, 0), partial(_bn_call, function, **keywords)),
    )
    for text, maker, call in never:
        yield _bn_case(function, f"{text} {rows}x{cols}", maker, call, None)
    if function == "nanstd":
        for text, ddof in (("np.int64(1)", np.int64(1)), ("1.0", 1.0), ("True", True), ("2**40", 2 ** 40)):
            for axis in (0, 1, None):
                yield _bn_case(function, f"(a, axis={axis}, ddof={text}) {rows}x{cols}", matrix,
                               partial(_bn_call, function, axis=axis, ddof=ddof), None)
    else:
        for axis in (0, 1, None):
            yield _bn_case(function, f"(a, axis={axis}, ddof=1) {rows}x{cols}", matrix,
                           partial(_bn_call, function, axis=axis, ddof=1), None)


def bottleneck_cases(function: str) -> Iterator[Case]:
    """Yield the cases of one of bottleneck's functions.

    A plain float64 ndarray in native byte order is taken in three forms (see
    hook_bottleneck.c): two dimensions reduced along the axis given as a
    Python int, by the column kernel when the other axis has a stride of one
    element and by the row kernel when the reduced one has, the other axis a
    positive stride that is a whole number of elements; and every element of
    a C- or Fortran-contiguous array of at least one element, with `axis`
    absent or None or, in one dimension, naming it, by the kernel over every
    element. bottleneck must be installed; it is a dependency of the
    development environment.

    Args:
        function: One of BN_FUNCTIONS.
    """
    import bottleneck  # noqa: F401  Imported before install(), as most programs do.

    yield from _bn_value_cases(function)
    if function == "nanstd":
        yield from _bn_ddof_cases()
    yield from _bn_layout_cases(function)

# ----------------------------------------------------------------- argsort

# The binding's limits for a stable argsort (sort_stable.c): how many
# elements out of order still leave an array to NumPy, and the share of an
# array one run may leave out and still leave it to NumPy. The element counts
# from which the kernels take a stable argsort and the default kind,
# ARGSORT_MIN_N and ARGSORT_DEFAULT_MIN_N, differ by architecture and come
# from hotkernels.hooks.
ARGSORT_FALL_LIMIT = 8
# The number of elements the binding's test for ties looks at before the sort
# (HK_TIE_SAMPLE in binding.h): up to it the test sees every element.
ARGSORT_TIE_SAMPLE = 1024
# The element count from which ARM64 takes an argsort of the default kind of
# an array nearly in order whose stray elements belong far inside its long
# run (ARGSORT_DEFAULT_SPREAD_MIN_N in hook_method.c; x86-64 never takes one),
# and the sizes of the cases built around it: either side of it, and one
# sorted with the interpreter lock released.
_ARM64_ARGSORT_SPREAD_MIN_N = 4096
ARGSORT_SPREAD_SIZES = (_ARM64_ARGSORT_SPREAD_MIN_N - 1, _ARM64_ARGSORT_SPREAD_MIN_N, 100003)
# Element type (spec name) -> the counter of the default kind's calls.
ARGSORT_DEFAULT_KERNELS = {
    "f64": "argsort_default_f64", "i64": "argsort_default_i64", "u64": "argsort_default_u64",
    "f32": "argsort_default_f32", "i32": "argsort_default_i32", "u32": "argsort_default_u32",
}
# Whether the default kind is taken at all: on ARM64 only. On x86-64 every
# such call is NumPy's, whose vector argsort is faster there
# (argsort_default_taken in hook_method.c).
ARGSORT_DEFAULT_TAKEN = ON_ARM64
# Sizes of the default kind's cases of ties: the smallest array taken, the
# largest whose every element the test before the sort sees and the next,
# and one sorted with the interpreter lock released.
ARGSORT_TIE_SIZES = (ARGSORT_DEFAULT_MIN_N, ARGSORT_TIE_SAMPLE, ARGSORT_TIE_SAMPLE + 1, 100003)
ARGSORT_RUN_REMAINDER = 32
# Element type (spec name) -> the kernel that sorts it.
ARGSORT_KERNELS = {
    "f64": "argsort_f64", "i64": "argsort_i64", "u64": "argsort_u64",
    "f32": "argsort_f32", "i32": "argsort_i32", "u32": "argsort_u32",
}
# Element types no argsort kernel sorts.
ARGSORT_NEIGHBOURS = ("u8", "bool")
# Sizes of the cases built to sit either side of the order tests: just above
# the smallest array taken, an ordinary one, and one sorted with the
# interpreter lock released.
ARGSORT_ORDER_SIZES = (ARGSORT_MIN_N, 1000, 100003)
# Distinct values of the arrays built with ties, few enough that every
# element has several equals; and the float values of the array that mixes
# zeros of both signs and NaN with numbers, shuffled.
ARGSORT_TIE_VALUES = 5
ARGSORT_FLOAT_TIES = np.array([0.0, -0.0, 1.0, -1.0, np.nan])
# The distance between neighbouring values of the sorted arrays the order
# cases are built from, which leaves room for no two to be equal.
ARGSORT_VALUE_STEP = 3
# In the descending array with ties, each value is held by about this many elements.
ARGSORT_TIE_RUN = 4
# One element in this many, at the end, is a NaN in the sorted array that ends in NaNs.
ARGSORT_NAN_TAIL = 8
# The step of the view in the case that sorts every third element backwards.
ARGSORT_VIEW_STEP = 3
# How the label of a case on the masked-array layout ends.
_MASKED_LAYOUT = "layout=masked_array"
# The layouts that are one-dimensional views with a step, as the labels of
# their cases end.
_STEPPED_LAYOUTS = ("layout=strided", "layout=reversed")


def _stable(x):
    """Return `x.argsort(kind="stable")`."""
    return x.argsort(kind="stable")


def _argsort_sorted(dtype: str, n: int) -> np.ndarray:
    """Build `n` distinct elements of `dtype` in ascending order."""
    steps = np.arange(n) * ARGSORT_VALUE_STEP
    if dtype == "u64":
        return steps.astype(np.uint64)
    if dtype == "u32":
        return steps.astype(np.uint32)
    return (steps - n).astype(np_dtype(dtype))


def _argsort_with_falls(dtype: str, n: int, falls: int) -> tuple:
    """Build ascending runs of equal length with exactly `falls` places where an element is below the one before."""
    runs = falls + 1
    x = _argsort_sorted(dtype, n)
    out = np.concatenate([x[i::runs] for i in range(runs)])
    return (out,)


def _argsort_with_tail(dtype: str, n: int, tail: int, at_start: bool, descending: bool = False) -> tuple:
    """Build a sorted array with `tail` shuffled elements at one end.

    Args:
        dtype: Element type as a spec name.
        n: Element count.
        tail: How many elements are out of order.
        at_start: Put them before the sorted part instead of after it.
        descending: Sort the rest in strictly descending order.

    Returns:
        The one argument of the call.
    """
    x = _argsort_sorted(dtype, n)
    if descending:
        x = x[::-1].copy()
    shuffled = np.random.default_rng(SEED).permutation(x[:tail] if at_start else x[n - tail:])
    return (np.concatenate([shuffled, x[tail:]] if at_start else [x[: n - tail], shuffled]),)


def _argsort_with_rises(dtype: str, n: int, rises: int) -> tuple:
    """Build strictly descending runs with exactly `rises` places where an element is not below the one before."""
    (ascending,) = _argsort_with_falls(dtype, n, rises)
    return (ascending[::-1].copy(),)


def _argsort_descending_ties(dtype: str, n: int) -> tuple:
    """Build `n` elements in descending order in which every value repeats."""
    return (np.sort(np.arange(n) % (n // ARGSORT_TIE_RUN + 1))[::-1].astype(np_dtype(dtype)),)


def _argsort_ties(dtype: str, n: int, zeros: bool) -> tuple:
    """Build shuffled elements of a few values; for floats optionally zeros of both signs among them."""
    rng = np.random.default_rng(SEED)
    if zeros:
        return (ARGSORT_FLOAT_TIES[rng.integers(0, len(ARGSORT_FLOAT_TIES), n)],)
    return (rng.integers(0, ARGSORT_TIE_VALUES, n).astype(np_dtype(dtype)),)


def _argsort_nan_in_order(n: int, where: str) -> tuple:
    """Build ascending float64 with NaNs: at the end, where they sort, or in the middle, out of order."""
    x = np.arange(n, dtype=np.float64)
    if where == "end":
        x[n - n // ARGSORT_NAN_TAIL:] = np.nan
    else:
        x[n // 2] = np.nan
    return (x,)


def _argsort_order_cases(dtype: str, kernel: str, operation: str = "argsort",
                         text: str = "x.argsort(kind='stable')", call: Callable = _stable,
                         ties_taken: bool = True) -> Iterator[Case]:
    """Yield the cases either side of the binding's tests for input in order.

    Args:
        dtype: Element type as a spec name.
        kernel: The name the binding counts a taken call under.
        operation: The operation the cases belong to.
        text: The call as text, for labels.
        call: Makes the call on the one array: a stable argsort, a stable
            sort of values, a lexsort by the one key, or an argsort of the
            default kind. All of them look at the order of the array the
            same way.
        ties_taken: Whether an array with equal elements is taken. False for
            the default kind, which leaves every such array to NumPy.

    Yields:
        The cases.
    """
    for n in ARGSORT_ORDER_SIZES:
        def case(label: str, make: Callable[[], tuple], expect: str | None) -> Case:
            """Build one case on an array made for the order tests."""
            return Case(operation, f"{text} {dtype} n={n} {label}", make, call, expect)
        yield case("sorted", lambda n=n: (_argsort_sorted(dtype, n),), kernel)
        yield case("strictly descending", lambda n=n: (_argsort_sorted(dtype, n)[::-1].copy(),), kernel)
        tied = kernel if ties_taken else None
        yield case("descending with ties", partial(_argsort_descending_ties, dtype, n), tied)
        yield case("a few values", partial(_argsort_ties, dtype, n, False), tied)
        for falls in (1, ARGSORT_FALL_LIMIT, ARGSORT_FALL_LIMIT + 1, 4 * ARGSORT_FALL_LIMIT):
            yield case(f"{falls} falls", partial(_argsort_with_falls, dtype, n, falls),
                       None if falls <= ARGSORT_FALL_LIMIT else kernel)
            yield case(f"descending but for {falls} rises", partial(_argsort_with_rises, dtype, n, falls),
                       None if falls <= ARGSORT_FALL_LIMIT else kernel)
        # A shuffled stretch short enough to leave one long run, and one twice too long.
        short, long = n // (2 * ARGSORT_RUN_REMAINDER), n // (ARGSORT_RUN_REMAINDER // 2)
        for at_start, descending in itertools.product((False, True), (False, True)):
            place = ("start" if at_start else "end") + (", descending" if descending else "")
            if short > 2 * ARGSORT_FALL_LIMIT:
                yield case(f"sorted but {short} at the {place}",
                           partial(_argsort_with_tail, dtype, n, short, at_start, descending), None)
            # A stretch this short may hold few enough elements out of order
            # to count as nearly sorted, which is the other test's business.
            yield case(f"sorted but {long} at the {place}",
                       partial(_argsort_with_tail, dtype, n, long, at_start, descending),
                       kernel if long > 4 * ARGSORT_FALL_LIMIT else ANY)


def _default(x):
    """Return `x.argsort()`, the default kind."""
    return x.argsort()


# How a stray element of the default kind's spread cases relates to the
# middle element of the long run: every stray element spread over the whole
# range, one belonging just past the middle (the binding's test finds it far),
# or one just short of it (near). The rest of the stray stretch is the
# elements of that end shuffled among themselves, which belong near.
_SPREAD_REACHES = ("spread over the whole range", "one just past the middle", "one just short of the middle")


def _argsort_spread(dtype: str, n: int, at_start: bool, descending: bool, reach: str) -> tuple:
    """Build a sorted array, one end of which holds stray elements, for the default kind's spread test.

    The array is `_argsort_sorted`, ascending or strictly descending, with its
    first or last n // (2 * ARGSORT_RUN_REMAINDER) elements out of place:
    short enough that the rest is one long run, the binding's "nearly in
    order". Every value is distinct: the sorted values are multiples of
    ARGSORT_VALUE_STEP apart, and a stray value is one of them plus or minus
    one. A stray element that belongs past the run's middle element (before
    it in the run's order for one after the run, after it for one before)
    makes the binding's look call the array spread (hk_stable_look_spread).

    Args:
        dtype: Element type as a spec name.
        n: Element count.
        at_start: Put the stray elements before the run instead of after it.
        descending: Make the run strictly descending.
        reach: One of _SPREAD_REACHES.

    Returns:
        The one argument of the call.
    """
    rng = np.random.default_rng(SEED)
    x = _argsort_sorted(dtype, n)
    if descending:
        x = x[::-1].copy()
    stray = n // (2 * ARGSORT_RUN_REMAINDER)
    run = slice(stray, n) if at_start else slice(0, n - stray)
    ends = x[:stray] if at_start else x[n - stray:]
    middle = x[run][(n - stray) // 2]
    if reach == _SPREAD_REACHES[0]:
        # Values from all over the run, each moved one up: none equal to another.
        picked = x[run][rng.permutation(n - stray)[:stray]]
        stretch = picked + np.ones(1, x.dtype)
    else:
        # A stray element belongs past the middle when it is above the middle
        # element for a stray end the run's order puts below it (the start of
        # an ascending run, the end of a descending one), and below it for
        # the other end. The one value placed next to the run also breaks the
        # run there, so that the run is exactly the rest.
        low_end = at_start != descending
        above = low_end == (reach == _SPREAD_REACHES[1])
        one = np.ones(1, x.dtype)
        value = middle + one if above else middle - one
        stretch = rng.permutation(ends)
        stretch[-1 if at_start else 0] = value[0]
    return (np.concatenate([stretch, x[run]] if at_start else [x[run], stretch]).astype(x.dtype),)


def _argsort_spread_time(time: str, n: int, at_start: bool, descending: bool, reach: str) -> tuple:
    """Build `_argsort_spread`'s int64 array as times, for the spread test on time keys.

    The int64 values are small multiples of ARGSORT_VALUE_STEP, none of them
    NaT, so the times order as the integers do.

    Args:
        time: The time type with its unit, such as "datetime64[ns]".
        n: Element count.
        at_start: Put the stray elements before the run instead of after it.
        descending: Make the run strictly descending.
        reach: One of _SPREAD_REACHES.

    Returns:
        The one argument of the call.
    """
    (x,) = _argsort_spread("i64", n, at_start, descending, reach)
    return (x.view(time),)


def _argsort_spread_cases(dtype: str, kernel: str | None, time: str | None = None) -> Iterator[Case]:
    """Yield the default kind's cases of arrays nearly in order, either side of the spread test.

    An array nearly in order is NumPy's, except on ARM64 from
    ARGSORT_DEFAULT_SPREAD_MIN_N elements when a stray element belongs past
    the middle of its long run, where NumPy's quicksort is slower than the
    kernel.

    Args:
        dtype: Element type as a spec name; "i64" for times.
        kernel: The name the binding counts a taken call under, None where
            the default kind is never taken.
        time: For times, the time type with its unit, such as
            "datetime64[ns]", that the int64 array is viewed as; None for
            the array's own type.

    Yields:
        The cases.
    """
    for n, at_start, descending, reach in itertools.product(ARGSORT_SPREAD_SIZES, (False, True), (False, True),
                                                            _SPREAD_REACHES):
        far = reach != _SPREAD_REACHES[2]
        taken = (far and kernel is not None and ARGSORT_DEFAULT_SPREAD_MIN_N is not None
                 and n >= ARGSORT_DEFAULT_SPREAD_MIN_N)
        place = ("start" if at_start else "end") + (", descending" if descending else "")
        make = (partial(_argsort_spread, dtype, n, at_start, descending, reach) if time is None
                else partial(_argsort_spread_time, time, n, at_start, descending, reach))
        yield Case("argsort", f"x.argsort() {time or dtype} n={n} sorted but the {place} stray, {reach}",
                   make, _default, kernel if taken else None)


def _argsort_has_ties(x: np.ndarray) -> bool:
    """Say whether two elements of `x` are equal as NumPy's sort compares them.

    Neither of two equal elements sorts before the other: -0.0 and 0.0 are
    equal, and so are any two NaNs, whatever their bits.

    Args:
        x: A one-dimensional array.

    Returns:
        True when some value is held by two elements or more.
    """
    if x.dtype.kind == "f":
        nan = np.isnan(x)
        if np.count_nonzero(nan) > 1:
            return True
        # np.unique sorts, and its sort holds -0.0 and 0.0 equal.
        x = x[~nan]
    return np.unique(x).size < x.size


def _argsort_unique(dtype: str, n: int) -> np.ndarray:
    """Build `n` distinct elements of `dtype`, shuffled, spread over the type's range.

    Args:
        dtype: Element type as a spec name.
        n: Element count.

    Returns:
        The array.
    """
    rng = np.random.default_rng(SEED)
    if dtype == "f64":
        x = rng.standard_normal(n)
    elif dtype == "f32":
        x = rng.standard_normal(n).astype(np.float32)
    else:
        info = np.iinfo(np_dtype(dtype))
        x = rng.integers(info.min, info.max, n, dtype=np_dtype(dtype), endpoint=True)
    # Random draws may repeat by birthday paradox (especially in 32 bits); drop any.
    x = np.unique(x)
    while x.size < n:
        x = np.unique(np.concatenate([x, x[: n - x.size] + np.dtype(np_dtype(dtype)).type(1)]))
    return rng.permutation(x[:n])


def _argsort_tie_at(dtype: str, n: int, where: str) -> tuple:
    """Build distinct shuffled elements but for one pair of equal ones.

    Args:
        dtype: Element type as a spec name.
        n: Element count.
        where: Which pair: "smallest" or "largest" (the two that sort first
            or last), or "first" or "last" (the element at that place of the
            array is given the value of one elsewhere).

    Returns:
        The one argument of the call.
    """
    x = _argsort_unique(dtype, n)
    order = np.argsort(x, kind="stable")
    if where == "smallest":
        x[order[1]] = x[order[0]]
    elif where == "largest":
        x[order[-2]] = x[order[-1]]
    elif where == "first":
        x[0] = x[n // 2]
    else:
        x[-1] = x[n // 2]
    return (x,)


def _argsort_with_specials(n: int, specials: tuple[float, ...], tie_largest: bool = False) -> tuple:
    """Build distinct shuffled float64 with some special values put in at random places.

    Args:
        n: Element count.
        specials: Values that replace as many elements: NaNs, zeros of either
            sign, infinities. A NaN is given as its bits, so that NaNs of other
            payloads can be told apart.
        tie_largest: Make the two largest numbers equal too, so that a tie
            lies next to the NaNs in sorted order.

    Returns:
        The one argument of the call.
    """
    x = _argsort_unique("f64", n)
    places = np.random.default_rng(SEED + 1).choice(n, size=len(specials), replace=False)
    for place, value in zip(places, specials):
        x[place] = np.array(value, np.uint64).view(np.float64) if isinstance(value, int) else value
    if tie_largest:
        numbers = np.flatnonzero(~np.isnan(x))
        order = numbers[np.argsort(x[numbers], kind="stable")]
        x[order[-2]] = x[order[-1]]
    return (x,)


# Bits of NaNs for the default kind's cases: NumPy's own, and a negative one
# with a payload. Two NaNs of any bits are equal to NumPy's sort.
_ARGSORT_NAN = 0x7FF8000000000000
_ARGSORT_OTHER_NAN = 0xFFF8000000000123
# Special float64 values put among distinct numbers, by label, and whether
# the array is then free of ties: zeros of either sign, NaNs and infinities.
_ARGSORT_SPECIALS = {
    "one NaN": ((_ARGSORT_NAN,), False, True),
    "two NaNs": ((_ARGSORT_NAN, _ARGSORT_NAN), False, False),
    "two NaNs of other bits": ((_ARGSORT_NAN, _ARGSORT_OTHER_NAN), False, False),
    "one NaN and a tie just below it": ((_ARGSORT_NAN,), True, False),
    "-0.0 alone": ((-0.0,), False, True),
    "0.0 and -0.0": ((0.0, -0.0), False, False),
    "inf and -inf": ((np.inf, -np.inf), False, True),
    "inf twice": ((np.inf, np.inf), False, False),
    "inf and a NaN": ((np.inf, _ARGSORT_NAN), False, True),
}
# Integers whose bits are all ones, the largest key the test before the sort
# holds apart from the others: -1 for signed ints, max for unsigned ints.
_ARGSORT_ALL_ONES = {
    "i64": -1, "u64": np.iinfo(np.uint64).max,
    "i32": -1, "u32": np.iinfo(np.uint32).max,
}


def _argsort_all_ones(dtype: str, n: int, count: int) -> tuple:
    """Build distinct shuffled integers, `count` of them all ones in their bits.

    Args:
        dtype: "i64" or "u64".
        n: Element count.
        count: How many elements hold the value whose bits are all ones.

    Returns:
        The one argument of the call.
    """
    x = _argsort_unique(dtype, n)
    value = _ARGSORT_ALL_ONES[dtype]
    x = x[x != value]
    x = np.concatenate([x, np.full(n - x.size, x[0], x.dtype)])
    x[:count] = value
    return (np.random.default_rng(SEED).permutation(x),)


def argsort_default_cases() -> Iterator[Case]:
    """Yield the cases of `argsort` of the default kind.

    On ARM64 the kernels take it on the arrays they take for a stable sort
    that have no two equal elements, from ARGSORT_DEFAULT_MIN_N elements; an
    array with a tie anywhere, found before the sort or after it, is NumPy's.
    Every value class at every size checks that no array with a tie is taken;
    the cases after it place one tie where each test must find it. On x86-64
    the same cases expect every call to be NumPy's.
    """
    for dtype, kernel in ARGSORT_DEFAULT_KERNELS.items():
        kernel = kernel if ARGSORT_DEFAULT_TAKEN else None
        for n, _cls, label, maker in value_arrays(dtype):
            x = maker()
            taken_here = ARGSORT_DEFAULT_TAKEN and n >= ARGSORT_DEFAULT_MIN_N
            expect = ANY if taken_here and not _argsort_has_ties(x) else None
            yield Case("argsort", f"x.argsort() {dtype} {label}", partial(_made, maker), _default, expect)
        yield from _argsort_order_cases(dtype, kernel, text="x.argsort()", call=_default, ties_taken=False)
        yield from _argsort_spread_cases(dtype, kernel)
        for n in (ARGSORT_DEFAULT_MIN_N - 1, *ARGSORT_TIE_SIZES):
            taken = kernel if n >= ARGSORT_DEFAULT_MIN_N and kernel else None
            yield Case("argsort", f"x.argsort() {dtype} n={n} distinct",
                       lambda dtype=dtype, n=n: (_argsort_unique(dtype, n),), _default, taken)
            yield Case("argsort", f"np.argsort(x, kind='quicksort') {dtype} n={n} distinct",
                       lambda dtype=dtype, n=n: (_argsort_unique(dtype, n),),
                       lambda x: np.argsort(x, kind="quicksort"), taken)
            yield Case("argsort", f"x[::-1].argsort() {dtype} n={n} distinct, reversed",
                       lambda dtype=dtype, n=n: (_argsort_unique(dtype, n),), lambda x: x[::-1].argsort(), taken)
            for where in ("smallest", "largest", "first", "last"):
                yield Case("argsort", f"x.argsort() {dtype} n={n} distinct but the {where} tied",
                           partial(_argsort_tie_at, dtype, n, where), _default, None)
            yield Case("argsort", f"x.argsort() {dtype} n={n} all equal",
                       lambda dtype=dtype, n=n: (np.full(n, 7, np_dtype(dtype)),), _default, None)
            yield Case("argsort", f"x.argsort() {dtype} n={n} sorted but for one tie",
                       lambda dtype=dtype, n=n: (np.sort(_argsort_tie_at(dtype, n, "last")[0]),), _default, None)
            if dtype == "f64":
                for label, (specials, tie_largest, distinct) in _ARGSORT_SPECIALS.items():
                    yield Case("argsort", f"x.argsort() f64 n={n} {label}",
                               partial(_argsort_with_specials, n, specials, tie_largest), _default,
                               taken if distinct else None)
            elif dtype == "f32":
                # Float32 specials: signed zeros, NaNs, infinities.
                f32_nan = np.uint32(0x7FC00000)
                f32_other_nan = np.uint32(0xFFC00123)
                for label, vals, distinct in (
                    ("one NaN", (f32_nan,), True),
                    ("two NaNs of other bits", (f32_nan, f32_other_nan), False),
                    ("-0.0 alone", (-0.0,), True),
                    ("0.0 and -0.0", (0.0, -0.0), False),
                    ("inf and -inf", (np.inf, -np.inf), True),
                    ("inf twice", (np.inf, np.inf), False),
                ):
                    def make_f32_sp(n=n, vals=vals):
                        """Build distinct float32 with special values placed randomly."""
                        arr = _argsort_unique("f32", n)
                        places = np.random.default_rng(SEED + 1).choice(n, size=len(vals), replace=False)
                        for p, v in zip(places, vals):
                            arr[p] = v.view(np.float32) if isinstance(v, np.uint32) else np.float32(v)
                        return (arr,)
                    yield Case("argsort", f"x.argsort() f32 n={n} {label}", make_f32_sp, _default,
                               taken if distinct else None)
            else:
                for count in (1, 2):
                    yield Case("argsort", f"x.argsort() {dtype} n={n} {count} all-ones",
                               partial(_argsort_all_ones, dtype, n, count), _default, taken if count == 1 else None)


# The time types the argsort takes, as NumPy names them, and the name their
# counters end in.
ARGSORT_TIME_TYPES = {"datetime64": "datetime", "timedelta64": "timedelta"}
# Every unit NumPy gives a time, from years to attoseconds.
ARGSORT_TIME_UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
# The size every unit is tried at, and the units every size is tried at.
ARGSORT_TIME_N = 1000
ARGSORT_TIME_SIZE_UNITS = ("ns", "s")
# Sizes of the sweep over sizes: one below the limit, the limit, either side
# of the sample of the test for ties, and one sorted with the interpreter
# lock released.
ARGSORT_TIME_SIZES = (ARGSORT_MIN_N - 1, ARGSORT_MIN_N, ARGSORT_TIE_SAMPLE, ARGSORT_TIE_SAMPLE + 1, 100003)
# NaT's bits, the int64 minimum, which NumPy sorts after every time; and the
# int64 maximum, the largest time, which the binding's key for NaT is.
_NAT = np.iinfo(np.int64).min
_LATEST = np.iinfo(np.int64).max
# How many NaTs the cases with several hold.
ARGSORT_NATS = 5


def _time_distinct(n: int) -> np.ndarray:
    """Build `n` distinct shuffled int64 over the whole range but its two ends and NaT's bits.

    The cases put those three values in themselves, so the draw must not hold
    them: three more elements are drawn than needed and any of them dropped.

    Args:
        n: Element count.

    Returns:
        The array.
    """
    x = _argsort_unique("i64", n + 3)
    return x[(x > _NAT + 1) & (x < _LATEST)][:n]


def _time_values(n: int, layout: str) -> np.ndarray:
    """Build the bits of one time case.

    Args:
        n: Element count.
        layout: Which case, a key of ARGSORT_TIME_LAYOUTS.

    Returns:
        The times' int64 bits.
    """
    rng = np.random.default_rng(SEED + 2)
    x = _time_distinct(n)
    if layout == "distinct":
        pass
    elif layout == "NaT first":
        x[0] = _NAT
    elif layout == "NaT last":
        x[-1] = _NAT
    elif layout == "NaTs":
        x[rng.choice(n, ARGSORT_NATS, replace=False)] = _NAT
    elif layout in ("NaT beside the latest time", "the latest and earliest times"):
        # The int64 maximum and minimum plus one are real times, after and
        # before every other; the first is the binding's key for NaT.
        place = rng.choice(n, 3, replace=False)
        x[place[0]], x[place[1]] = _LATEST, _NAT + 1
        if layout == "NaT beside the latest time":
            x[place[2]] = _NAT
    elif layout == "the latest time twice and NaT":
        x[:3] = (_LATEST, _LATEST, _NAT)
        x = rng.permutation(x)
    elif layout == "all NaT":
        x[:] = _NAT
    elif layout == "sorted, NaT last":
        x = np.sort(x)
        x[-1] = _NAT
    elif layout == "sorted, NaTs last":
        x = np.sort(x)
        x[-ARGSORT_NATS:] = _NAT
    elif layout == "sorted, NaT first":
        x = np.sort(x)
        x[0] = _NAT
    elif layout == "descending, NaT first":
        x = np.sort(x)[::-1].copy()
        x[0] = _NAT
    elif layout == "descending, NaT last":
        x = np.sort(x)[::-1].copy()
        x[-1] = _NAT
    return x


# The cases of every time argsort, by label: whether the stable kinds and the
# default kind are taken from ARGSORT_MIN_N elements. A NaT sorts last and
# equals another NaT, so several are ties, and an array with ties is NumPy's
# under the default kind. The int64 maximum is a time below NaT. In the order
# of the times an array of int64 order with NaT first is one fall from sorted,
# and so nearly in order and NumPy's, while one with NaT last is sorted.
ARGSORT_TIME_LAYOUTS = {
    "distinct": (True, True),
    "NaT first": (True, True),
    "NaT last": (True, True),
    "NaTs": (True, False),
    "NaT beside the latest time": (True, True),
    "the latest and earliest times": (True, True),
    "the latest time twice and NaT": (True, False),
    "all NaT": (True, False),
    "sorted, NaT last": (True, True),
    "sorted, NaTs last": (True, False),
    "sorted, NaT first": (False, False),
    "descending, NaT first": (True, True),
    "descending, NaT last": (False, False),
}


def _time_case(dtype: str, unit: str, n: int, layout: str, stable: bool) -> Case:
    """Build one argsort case of times.

    Args:
        dtype: "datetime64" or "timedelta64".
        unit: The unit, one of ARGSORT_TIME_UNITS.
        n: Element count.
        layout: A key of ARGSORT_TIME_LAYOUTS.
        stable: The stable kind if true, else the default kind.

    Returns:
        The case.
    """
    taken = (ARGSORT_TIME_LAYOUTS[layout][0 if stable else 1] and n >= ARGSORT_MIN_N
             and (stable or ARGSORT_DEFAULT_TAKEN))
    kernel = f"argsort_{'' if stable else 'default_'}{ARGSORT_TIME_TYPES[dtype]}"
    text = "x.argsort(kind='stable')" if stable else "x.argsort()"
    return Case("argsort", f"{text} {dtype}[{unit}] n={n} {layout}",
                lambda: (_time_values(n, layout).view(f"{dtype}[{unit}]"),), _stable if stable else _default,
                kernel if taken else None)


def argsort_time_cases() -> Iterator[Case]:
    """Yield the cases of `argsort` of datetime64 and timedelta64.

    The int64 kernel takes them as it takes int64, on keys that put NaT last
    (docs/sort-design.md, "Times"): the stable kinds, and on ARM64 the default
    kind when no two times are equal, two NaTs among them. Every layout of
    ARGSORT_TIME_LAYOUTS for every unit of both types, and at every size of
    ARGSORT_TIME_SIZES for two units; the default kind's arrays nearly in
    order either side of its spread test, for the same two units; then other
    spellings and layouts.
    """
    for dtype, name in ARGSORT_TIME_TYPES.items():
        for unit in ARGSORT_TIME_UNITS:
            for layout in ARGSORT_TIME_LAYOUTS:
                for stable in (True, False):
                    yield _time_case(dtype, unit, ARGSORT_TIME_N, layout, stable)
        for unit in ARGSORT_TIME_SIZE_UNITS:
            for n in ARGSORT_TIME_SIZES:
                for layout in ARGSORT_TIME_LAYOUTS:
                    for stable in (True, False):
                        yield _time_case(dtype, unit, n, layout, stable)
        n, time = ARGSORT_TIME_N, f"{dtype}[ns]"
        stable_kernel = f"argsort_{name}"
        default_kernel = f"argsort_default_{name}" if ARGSORT_DEFAULT_TAKEN else None
        # Nearly in order: the spread test compares the times' keys.
        for unit in ARGSORT_TIME_SIZE_UNITS:
            yield from _argsort_spread_cases("i64", default_kernel, time=f"{dtype}[{unit}]")

        def made(layout: str = "NaT beside the latest time", time: str = time) -> tuple:
            """Build the case's array of times."""
            return (_time_values(n, layout).view(time),)
        for text, call, kernel in (
            ("np.argsort(x, kind='mergesort')", lambda x: np.argsort(x, kind="mergesort"), stable_kernel),
            ("x.argsort(stable=True)", lambda x: x.argsort(stable=True), stable_kernel),
            ("np.argsort(x)", np.argsort, default_kernel),
            ("np.argsort(x, kind='quicksort')", lambda x: np.argsort(x, kind="quicksort"), default_kernel),
            ("x[::-1].argsort(kind='stable')", lambda x: x[::-1].argsort(kind="stable"), stable_kernel),
            (f"x[::{ARGSORT_VIEW_STEP}].argsort()", lambda x: x[::ARGSORT_VIEW_STEP].argsort(), default_kernel),
            ("x.argsort(kind='heapsort')", lambda x: x.argsort(kind="heapsort"), None),
            ("x.argsort(kind='stable', descending=False)", lambda x: x.argsort(kind="stable", descending=False), None),
            ("x.reshape(10, -1).argsort(kind='stable')", lambda x: x.reshape(10, -1).argsort(kind="stable"), None),
            ("x.reshape(-1, 10).argsort()", lambda x: x.reshape(-1, 10).argsort(), None),
            # None flattens, and is NumPy's as for every element type.
            ("np.argsort(x, axis=None, kind='stable')", lambda x: np.argsort(x, axis=None, kind="stable"), None),
            ("x.byteswap().view(swapped).argsort(kind='stable')",
             lambda x: x.byteswap().view(x.dtype.newbyteorder()).argsort(kind="stable"), None),
        ):
            yield Case("argsort", f"{text} {time} n={n} NaT beside the latest time", made, call, kernel)


def argsort_cases() -> Iterator[Case]:
    """Yield the cases of a stable `argsort`.

    The kernels take `kind='stable'`, `kind='mergesort'` and `stable=True`
    on a plain one-dimensional float64, int64 or uint64 array of at least
    ARGSORT_MIN_N elements that is not nearly in order already; see the
    binding's try_argsort.
    """
    taken = dict(min_n=ARGSORT_MIN_N, any_shape=False)
    spellings = (
        Spelling("x.argsort(kind='stable')", _stable, **taken),
        Spelling("np.argsort(x, kind='mergesort')", lambda x: np.argsort(x, kind="mergesort"), normalises=True, **taken),
        Spelling("x.argsort(stable=True)", lambda x: x.argsort(stable=True), sweep_values=False, **taken),
        Spelling("np.argsort(x, stable=True)", lambda x: np.argsort(x, stable=True), normalises=True,
                 sweep_values=False, **taken),
        Spelling("x.argsort(-1, 'stable')", lambda x: x.argsort(-1, "stable"), sweep_values=False, **taken),
        Spelling("x.argsort(axis=0, kind='mergesort', order=None, stable=None)",
                 lambda x: x.argsort(axis=0, kind="mergesort", order=None, stable=None), sweep_values=False, **taken),
        Spelling("x.argsort(kind=None, stable=True)", lambda x: x.argsort(kind=None, stable=True),
                 sweep_values=False, **taken),
        # The default kind is taken when no two elements are equal, which
        # depends on the data: argsort_default_cases says when.
        Spelling("x.argsort()", lambda x: x.argsort(), MAYBE),
        Spelling("np.argsort(x)", np.argsort, MAYBE, normalises=True),
        Spelling("x.argsort(kind='quicksort')", lambda x: x.argsort(kind="quicksort"), MAYBE),
        Spelling("x.argsort(kind='heapsort')", lambda x: x.argsort(kind="heapsort"), NEVER),
        # NumPy reads the first letter only; the hook takes its two full names.
        Spelling("x.argsort(kind='Stable')", lambda x: x.argsort(kind="Stable"), NEVER),
        Spelling("x.argsort(kind='s')", lambda x: x.argsort(kind="s"), NEVER),
        Spelling("x.argsort(kind='merge')", lambda x: x.argsort(kind="merge"), NEVER),
        Spelling("x.argsort(kind='nonsense')", lambda x: x.argsort(kind="nonsense"), NEVER),
        Spelling("x.argsort(stable=False)", lambda x: x.argsort(stable=False), MAYBE),
        Spelling("x.argsort(stable=None)", lambda x: x.argsort(stable=None), MAYBE),
        Spelling("x.argsort(kind='quicksort', stable=False)", lambda x: x.argsort(kind="quicksort", stable=False),
                 NEVER),
        Spelling("x.argsort(None)", lambda x: x.argsort(None), NEVER),
        Spelling("x.argsort(stable=1)", lambda x: x.argsort(stable=1), NEVER),
        Spelling("x.argsort(kind='stable', stable=True)", lambda x: x.argsort(kind="stable", stable=True), NEVER),
        Spelling("x.argsort(kind='stable', stable=False)", lambda x: x.argsort(kind="stable", stable=False), NEVER),
        Spelling("x.argsort(None, 'stable')", lambda x: x.argsort(None, "stable"), NEVER),
        Spelling("x.argsort(1, 'stable')", lambda x: x.argsort(1, "stable"), NEVER),
        Spelling("x.argsort(np.int64(0), 'stable')", lambda x: x.argsort(np.int64(0), "stable"), NEVER),
        Spelling("x.argsort(kind='stable', order='f0')", lambda x: x.argsort(kind="stable", order="f0"), NEVER),
        Spelling("x.argsort(kind='stable', descending=False)",
                 lambda x: x.argsort(kind="stable", descending=False), NEVER),
        Spelling("x.argsort(stable=True, descending=True)", lambda x: x.argsort(stable=True, descending=True), NEVER),
        Spelling("x.argsort(-1, 'stable', None, True)", lambda x: x.argsort(-1, "stable", None, True), NEVER),
        Spelling("x.argsort(kind='stable', kinds='stable')", lambda x: x.argsort(kind="stable", kinds="stable"), NEVER),
        # np.unique sorts a flattened copy stably when asked for the first index of each value.
        Spelling("np.unique(x, return_index=True)", lambda x: np.unique(x, return_index=True), MAYBE,
                 normalises=True),
    )
    by_text = {spelling.text: spelling for spelling in spellings}
    for case in unary_cases("argsort", ARGSORT_KERNELS, ARGSORT_NEIGHBOURS, spellings, empty_takes=False):
        layout = case.label.rsplit(" ", 1)[-1]
        if layout == _ROWS_LAYOUT:
            # A matrix of COLUMNS columns is short rows: the rows loop takes
            # every spelling it knows, whatever the kind.
            text, dtype, _size, _layout = case.label.rsplit(" ", 3)
            if dtype in SORT_ROWS_TYPES and text in _ARGSORT_ROWS_TAKEN:
                yield replace(case, expect=f"argsort_rows_{dtype}")
            else:
                yield case
        elif layout == _MASKED_LAYOUT:
            # A masked array's own argsort fills the masked elements and calls
            # the method of the plain array underneath with the `kind` it was
            # given, whatever else the caller passed, so a call no kernel may
            # take on a plain array can reach one there.
            yield replace(case, expect=ANY)
        elif layout in _STEPPED_LAYOUTS:
            # The kernel sorts a copy, so a one-dimensional view with a step
            # is taken like a contiguous array. scikit-learn sorts a reversed one.
            text, dtype, size, _layout = case.label.rsplit(" ", 3)
            takes = by_text[text].kind == TAKES and dtype in ARGSORT_KERNELS
            elements = int(size.removeprefix("n="))
            yield replace(case, expect=ARGSORT_KERNELS[dtype] if elements >= ARGSORT_MIN_N else None) if takes else case
        else:
            if case.label.endswith(" x=desc") and case.expect in ARGSORT_KERNELS.values():
                (arr,) = case.make()
                rises = int(np.sum(arr[1:] >= arr[:-1]))
                if 1 <= rises <= ARGSORT_FALL_LIMIT:
                    yield replace(case, expect=None)
                    continue
            yield case
    yield from unusual_nan_cases("argsort", {"f64": "argsort_f64"}, "x.argsort(kind='stable')", _stable,
                                 min_n=ARGSORT_MIN_N)
    for dtype, kernel in ARGSORT_KERNELS.items():
        yield from _argsort_order_cases(dtype, kernel)
    yield from argsort_default_cases()
    for n in ARGSORT_ORDER_SIZES:
        yield Case("argsort", f"x.argsort(kind='stable') f64 n={n} zeros of both signs and NaN, shuffled",
                   partial(_argsort_ties, "f64", n, True), _stable, "argsort_f64")
        yield Case("argsort", f"x.argsort(kind='stable') f64 n={n} sorted, NaNs last",
                   partial(_argsort_nan_in_order, n, "end"), _stable, "argsort_f64")
        yield Case("argsort", f"x.argsort(kind='stable') f64 n={n} sorted, a NaN in the middle",
                   partial(_argsort_nan_in_order, n, "middle"), _stable, None)
        # What scikit-learn's ranking metrics call: a stable sort of the scores, reversed.
        yield Case("argsort", f"np.argsort(np.flip(x), axis=-1, kind='stable') f64 n={n}",
                   lambda n=n: (values("f64", n),), lambda x: np.argsort(np.flip(x), axis=-1, kind="stable"),
                   "argsort_f64")
        yield Case("argsort", f"x[::-{ARGSORT_VIEW_STEP}].argsort(kind='stable') i64 n={n}",
                   lambda n=n: (values("i64", ARGSORT_VIEW_STEP * n),),
                   lambda x: x[::-ARGSORT_VIEW_STEP].argsort(kind="stable"), "argsort_i64")
        # C's `long long` is a NumPy type of its own, and 64 bits wide like `long`.
        yield Case("argsort", f"x.argsort(kind='stable') longlong n={n}",
                   lambda n=n: (values("i64", n).astype(np.longlong),), _stable, "argsort_i64")
        yield Case("argsort", f"x.argsort(kind='stable') ulonglong n={n}",
                   lambda n=n: (values("u64", n).astype(np.ulonglong),), _stable, "argsort_u64")
    yield from argsort_time_cases()
    yield from sort_rows_cases("argsort")


# ------------------------------------------------------ sorts along short rows

# The widest row the rows loops take (SORT_ROWS_MAX_COLS in sort_rows.c).
SORT_ROWS_MAX_COLS = 16
# A call leaves at most one row in SORT_ROWS_LEFT_SHARE, and
# SORT_ROWS_LEFT_FLOOR more, to NumPy; with more it is NumPy's whole (the
# constants of the same names in sort_rows.c).
SORT_ROWS_LEFT_SHARE = 8
SORT_ROWS_LEFT_FLOOR = 64
# Rows of the matrices that put the number of rows left to NumPy either side
# of the limit.
SORT_ROWS_ROUND_ROWS = 1000
# Widths of the sweep: every width the loops take, and one past.
SORT_ROWS_COLS = tuple(range(1, SORT_ROWS_MAX_COLS + 2))
# Row counts of the sweep: one, either side of the argsort loop's four lanes,
# and a count per width above the size from which the lock is released.
SORT_ROWS_ROWS = (1, 3, 4, 5, 9)
# Element types the loops sort, and others that must stay NumPy's.
SORT_ROWS_TYPES = ("f64", "i64")
SORT_ROWS_NEIGHBOURS = ("f32", "i32", "u64")
# Shapes of the sweep over spellings and layouts: narrow, the widest taken,
# and one past it.
SORT_ROWS_LAYOUT_SHAPES = ((9, 3), (100, 7), (100, 16), (100, 17))
# Smallest and one past the largest whole number of the matrices of ties.
SORT_ROWS_TIE_RANGE = (-2, 3)
# Every how many rows the float matrix of ties holds NaNs.
SORT_ROWS_NAN_EVERY = 3
# NaNs of other signs and payloads than np.nan: a sort that copied a NaN it
# had not been given, or moved one of them past another, would change bits.
SORT_ROWS_NAN_BITS = (0xFFF8000000000000, 0x7FF8000000000123, 0xFFF4000000000001)
# The label ending of the matrix layout of the one-dimensional sweeps.
_ROWS_LAYOUT = "layout=rows"
# Spellings of the one-dimensional argsort sweep that the rows loop takes on
# a matrix of COLUMNS columns: every kind and spelling it knows.
_ARGSORT_ROWS_TAKEN = frozenset({
    "x.argsort(kind='stable')", "np.argsort(x, kind='mergesort')", "x.argsort(stable=True)",
    "np.argsort(x, stable=True)", "x.argsort(-1, 'stable')", "x.argsort(kind=None, stable=True)", "x.argsort()",
    "np.argsort(x)", "x.argsort(kind='quicksort')", "x.argsort(kind='heapsort')", "x.argsort(stable=False)",
    "x.argsort(stable=None)", "x.argsort(1, 'stable')",
})


def _sort_rows_matrix(dtype: str, rows: int, cols: int) -> np.ndarray:
    """Return random elements of `dtype` as a C-ordered matrix of `rows` by `cols`."""
    return values(dtype, rows * cols, arg="m").reshape(rows, cols).copy()


def _sort_rows_ties(dtype: str, rows: int, cols: int, specials: bool = True) -> np.ndarray:
    """Return a matrix of a few whole numbers, in which most rows hold equal elements.

    Args:
        dtype: Element type as a spec name.
        rows: Row count.
        cols: Elements per row.
        specials: For float64, give the zeros random signs, put a NaN of
            another kind (np.nan, its negative, NaNs with payloads) into
            every SORT_ROWS_NAN_EVERY-th row, and infinities into some rows:
            rows whose order NumPy decides. For int64, put the extremes into
            some rows.

    Returns:
        The matrix. The same arguments always give the same matrix.
    """
    rng = np.random.default_rng(SEED)
    m = rng.integers(*SORT_ROWS_TIE_RANGE, size=(rows, cols)).astype(np_dtype(dtype))
    if not specials:
        return m
    if dtype == "f64":
        m[m == 0] = np.where(rng.random(int((m == 0).sum())) < 0.5, -0.0, 0.0)
        nans = np.array(SORT_ROWS_NAN_BITS, np.uint64).view(np.float64)
        for r in range(0, rows, SORT_ROWS_NAN_EVERY):
            m[r, rng.integers(0, cols)] = np.nan
            m[r, rng.integers(0, cols)] = nans[r % len(nans)]
        m[1::4, 0] = np.inf
        m[2::4, -1] = -np.inf
    else:
        m[1::4, 0] = np.iinfo(np.int64).max
        m[2::4, -1] = np.iinfo(np.int64).min
    return m


def _sort_rows_undecided_rows(dtype: str, left: int) -> np.ndarray:
    """Return SORT_ROWS_ROUND_ROWS random rows of six, of which `left`, spread out, hold rows the loop leaves.

    For float64 each such row holds both zeros and a NaN; for int64 it holds
    a tie, which the argsort loop leaves to NumPy under kind="heapsort" and,
    off ARM64, under the default kind.
    """
    m = _sort_rows_matrix(dtype, SORT_ROWS_ROUND_ROWS, 6)
    rows = np.linspace(0, SORT_ROWS_ROUND_ROWS - 1, left).astype(int)
    if dtype == "f64":
        m[rows, :3] = (-0.0, 0.0, np.nan)
    else:
        m[rows, 1] = m[rows, 0]
    return m


def _sort_rows_binary(dtype: str, cols: int) -> np.ndarray:
    """Return every row of `cols` zeros and ones, 2 ** cols rows: a network that sorts these sorts every row."""
    return ((np.arange(1 << cols)[:, None] >> np.arange(cols)) & 1).astype(np_dtype(dtype))


def _sort_in_place(m, **kwargs):
    """Call `m.sort(**kwargs)` and return `m` with what the call returned."""
    returned = m.sort(**kwargs)
    return returned, m


def _sort_rows_spellings(operation: str) -> tuple[tuple[tuple[str, Callable], ...], tuple[tuple[str, Callable], ...]]:
    """Return the spellings of a sort along the rows that the rows loops take, and those that must not.

    Args:
        operation: "sort" or "argsort".

    Returns:
        (taking, never): each a tuple of (text, call). The first two of the
        taking spellings are the ones the sweep over every value runs.
    """
    if operation == "sort":
        taking = (
            ("np.sort(m, axis=1)", lambda m: np.sort(m, axis=1)),
            ("m.sort(axis=1)", lambda m: _sort_in_place(m, axis=1)),
            ("np.sort(m)", np.sort),
            ("np.sort(m, -1)", lambda m: np.sort(m, -1)),
            ("np.sort(a=m, axis=1)", lambda m: np.sort(a=m, axis=1)),
            ("np.sort(m, axis=1, kind=None, order=None)", lambda m: np.sort(m, axis=1, kind=None, order=None)),
            ("np.sort(m, axis=1, kind='quicksort')", lambda m: np.sort(m, axis=1, kind="quicksort")),
            ("np.sort(m, axis=-1, kind='stable')", lambda m: np.sort(m, axis=-1, kind="stable")),
            ("np.sort(m, 1, 'mergesort')", lambda m: np.sort(m, 1, "mergesort")),
            ("np.sort(m, axis=1, kind='heapsort')", lambda m: np.sort(m, axis=1, kind="heapsort")),
            ("np.sort(m, axis=1, stable=True)", lambda m: np.sort(m, axis=1, stable=True)),
            ("np.sort(m, axis=1, stable=False)", lambda m: np.sort(m, axis=1, stable=False)),
            ("m.sort()", _sort_in_place),
            ("m.sort(-1, 'stable')", lambda m: (m.sort(-1, "stable"), m)),
            ("m.sort(axis=1, kind='heapsort')", lambda m: _sort_in_place(m, axis=1, kind="heapsort")),
            ("m.sort(stable=True)", lambda m: _sort_in_place(m, stable=True)),
        )
        never = (
            ("np.sort(m, axis=0)", lambda m: np.sort(m, axis=0)),
            ("np.sort(m, axis=None)", lambda m: np.sort(m, axis=None)),
            ("np.sort(m, axis=np.int64(1))", lambda m: np.sort(m, axis=np.int64(1))),
            ("np.sort(m, axis=1, kind='Stable')", lambda m: np.sort(m, axis=1, kind="Stable")),
            ("np.sort(m, axis=1, kind='q')", lambda m: np.sort(m, axis=1, kind="q")),
            ("np.sort(m, axis=1, kind='stable', stable=True)", lambda m: np.sort(m, axis=1, kind="stable", stable=True)),
            ("np.sort(m, axis=1, order='f0')", lambda m: np.sort(m, axis=1, order="f0")),
            ("m.sort(axis=0)", lambda m: _sort_in_place(m, axis=0)),
            ("m.sort(axis=True)", lambda m: _sort_in_place(m, axis=True)),
            ("m.sort(axis=1, stable=1)", lambda m: _sort_in_place(m, axis=1, stable=1)),
            ("m.sort(axis=1, bogus=1)", lambda m: _sort_in_place(m, axis=1, bogus=1)),
        )
        return taking, never
    taking = (
        ("np.argsort(m, axis=1)", lambda m: np.argsort(m, axis=1)),
        ("m.argsort(axis=1)", lambda m: m.argsort(axis=1)),
        ("np.argsort(m)", np.argsort),
        ("m.argsort()", lambda m: m.argsort()),
        ("m.argsort(-1)", lambda m: m.argsort(-1)),
        ("np.argsort(a=m, axis=1)", lambda m: np.argsort(a=m, axis=1)),
        ("np.argsort(m, axis=1, kind='quicksort')", lambda m: np.argsort(m, axis=1, kind="quicksort")),
        ("np.argsort(m, axis=1, kind='stable')", lambda m: np.argsort(m, axis=1, kind="stable")),
        ("np.argsort(m, kind='mergesort', axis=1)", lambda m: np.argsort(m, kind="mergesort", axis=1)),
        ("np.argsort(m, axis=1, kind='heapsort')", lambda m: np.argsort(m, axis=1, kind="heapsort")),
        ("np.argsort(m, axis=1, stable=True)", lambda m: np.argsort(m, axis=1, stable=True)),
        ("m.argsort(axis=1, stable=False)", lambda m: m.argsort(axis=1, stable=False)),
        ("m.argsort(1, 'stable', None)", lambda m: m.argsort(1, "stable", None)),
    )
    never = (
        ("np.argsort(m, axis=0)", lambda m: np.argsort(m, axis=0)),
        ("np.argsort(m, axis=None)", lambda m: np.argsort(m, axis=None)),
        ("m.argsort(axis=np.int64(1))", lambda m: m.argsort(axis=np.int64(1))),
        ("m.argsort(axis=1, kind='Stable')", lambda m: m.argsort(axis=1, kind="Stable")),
        ("m.argsort(axis=1, kind='h')", lambda m: m.argsort(axis=1, kind="h")),
        ("m.argsort(axis=1, kind='stable', stable=True)", lambda m: m.argsort(axis=1, kind="stable", stable=True)),
        ("m.argsort(axis=1, order='f0')", lambda m: m.argsort(axis=1, order="f0")),
        ("m.argsort(axis=1, descending=True)", lambda m: m.argsort(axis=1, descending=True)),
        ("m.argsort(axis=2)", lambda m: m.argsort(axis=2)),
        ("m.argsort(axis=1, bogus=1)", lambda m: m.argsort(axis=1, bogus=1)),
    )
    return taking, never


def _sort_rows_expect(operation: str, dtype: str, rows: int, cols: int) -> str | None:
    """Return the loop that takes a sort along the rows of a plain C-ordered matrix, or None.

    Args:
        operation: "sort" or "argsort".
        dtype: Element type as a spec name.
        rows: Row count; a matrix of none is NumPy's.
        cols: Elements per row; more than SORT_ROWS_MAX_COLS, or none, is NumPy's.

    Returns:
        The name the binding counts the call under.
    """
    if dtype in SORT_ROWS_TYPES and rows > 0 and 1 <= cols <= SORT_ROWS_MAX_COLS:
        return f"{operation}_rows_{dtype}"
    return None


# Ways a matrix can be laid out or wrapped, built from a C-ordered one, and
# whether the rows loops take it: True, False, or ANY where NumPy's np.sort
# makes a C-ordered copy first and calls its method, which the loop then
# takes, or a wrapper's own method decides.
_SORT_ROWS_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], object], bool | str], ...] = (
    ("contiguous", np.copy, True),
    ("fortran", np.asfortranarray, ANY),
    ("strided rows", lambda m: np.repeat(m, 2, axis=0)[::2], ANY),
    ("strided columns", lambda m: np.repeat(m, 2, axis=1)[:, ::2], ANY),
    ("transposed", lambda m: np.ascontiguousarray(m.T).T, ANY),
    ("misaligned", lambda m: _misaligned(m.ravel()).reshape(m.shape), ANY),
    ("byteswapped", _byteswapped, False),
    ("subclass", lambda m: m.copy().view(_Subclass), False),
    ("memmap", _memmap, ANY),
    ("matrix", np.asmatrix, ANY),
    ("masked_array", lambda m: np.ma.array(m.copy()), ANY),
    ("list", lambda m: m.tolist(), ANY),
)


def _sort_rows_kind(text: str) -> str:
    """Return the kind a spelling asks for: "stable", "heap" or "quick" (NumPy's default)."""
    if "heapsort" in text:
        return "heap"
    if "stable=False" in text:
        return "quick"
    return "stable" if any(word in text for word in ("'stable'", "mergesort", "stable=True")) else "quick"


def _sort_rows_undecided(operation: str, kind: str, m: np.ndarray) -> int:
    """Count the rows of `m` that the binding's rows loop hands to NumPy (see sort_rows.c).

    Args:
        operation: "sort" or "argsort".
        kind: What _sort_rows_kind says of the spelling.
        m: The matrix, two-dimensional.

    Returns:
        For np.sort, the float64 rows holding a NaN or zeros of both signs.
        For np.argsort, the rows holding two equal elements (NaNs are equal
        to each other) when the loop's stable order may not be NumPy's: the
        heapsort kind, and the default kind off ARM64.
    """
    if operation == "sort":
        # A row of one element is itself: the loop copies it and asks nothing.
        if m.dtype.kind != "f" or m.shape[1] < 2:
            return 0
        bits = m.view(np.uint64)
        both_zeros = (bits == np.uint64(1 << 63)).any(axis=1) & (bits == 0).any(axis=1)
        return int((np.isnan(m).any(axis=1) | both_zeros).sum())
    if kind == "stable" or (kind == "quick" and ON_ARM64):
        return 0
    s = np.sort(m, axis=1)
    equal = (s[:, 1:] == s[:, :-1])
    if m.dtype.kind == "f":
        equal |= np.isnan(s[:, 1:]) & np.isnan(s[:, :-1])
    return int(equal.any(axis=1).sum())


def _sort_rows_case(operation: str, label: str, maker: Callable[[], object], call: Callable,
                    expect: str | None) -> Case:
    """Return one case of a sort along rows, its one argument built by `maker`.

    Where `expect` names a rows loop and the argument is a matrix, the loop
    takes the call only if it hands no more than one row in
    SORT_ROWS_LEFT_SHARE, and SORT_ROWS_LEFT_FLOOR more, to NumPy; with more
    the whole call is NumPy's, and the expectation says so.
    """
    if expect not in (None, ANY):
        m = maker()
        if isinstance(m, np.ndarray) and m.ndim == 2:
            limit = len(m) // SORT_ROWS_LEFT_SHARE + SORT_ROWS_LEFT_FLOOR
            if _sort_rows_undecided(operation, _sort_rows_kind(label), m) > limit:
                expect = None
    return Case(operation, label, partial(_made, maker), call, expect)


def _sort_rows_value_cases(operation: str) -> Iterator[Case]:
    """Yield every value class of both element types at every width and row count, for the two main spellings.

    Args:
        operation: "sort" or "argsort".

    Yields:
        The cases.
    """
    taking, _ = _sort_rows_spellings(operation)
    for dtype in SORT_ROWS_TYPES:
        for cols in SORT_ROWS_COLS:
            for rows in (*SORT_ROWS_ROWS, _any_large_rows(cols)):
                expect = _sort_rows_expect(operation, dtype, rows, cols)
                # NumPy's own float np.sort of rows of 17 or more is not
                # repeatable on ARM64 where a row holds zeros of both signs:
                # its Highway sort draws random pivots. Such rows are compared
                # only where NumPy answers the same twice.
                unrepeatable = operation == "sort" and dtype == "f64" and cols > SORT_ROWS_MAX_COLS
                for _, cls, label, maker in value_arrays(dtype, (rows * cols,), arg="m"):
                    if unrepeatable and cls == "zeros":
                        continue
                    shape = f"{rows}x{cols} {label.split(' ', 1)[1]}"
                    for text, call in taking[:2]:
                        yield _sort_rows_case(operation, f"{text} {dtype} {shape}", partial(_any_matrix, maker, cols),
                                              call, expect)
                for text, call in taking:
                    for specials in (False,) if unrepeatable else (True, False):
                        name = "ties, NaNs, signed zeros, infinities" if specials else "ties"
                        yield _sort_rows_case(operation, f"{text} {dtype} {rows}x{cols} {name}",
                                              partial(_sort_rows_ties, dtype, rows, cols, specials), call, expect)
            if 2 <= cols <= SORT_ROWS_MAX_COLS:
                # Every row of zeros and ones: the proof of the network for this width.
                for text, call in taking[:2]:
                    yield _sort_rows_case(operation, f"{text} {dtype} every row of {cols} zeros and ones",
                                          partial(_sort_rows_binary, dtype, cols), call,
                                          _sort_rows_expect(operation, dtype, 1 << cols, cols))


def _sort_rows_layout_cases(operation: str) -> Iterator[Case]:
    """Yield every spelling, every layout and other element types and shapes, at a few shapes.

    Args:
        operation: "sort" or "argsort".

    Yields:
        The cases.
    """
    taking, never = _sort_rows_spellings(operation)
    for dtype in SORT_ROWS_TYPES:
        for rows, cols in SORT_ROWS_LAYOUT_SHAPES:
            shape = f"{rows}x{cols}"
            expect = _sort_rows_expect(operation, dtype, rows, cols)
            matrix = partial(_sort_rows_matrix, dtype, rows, cols)
            for text, call in never:
                yield _sort_rows_case(operation, f"{text} {dtype} {shape}", matrix, call, None)
            for layout, build, takes in _SORT_ROWS_LAYOUTS:
                laid_out = partial(_argext_laid_out, build, dtype, rows, cols)
                layout_expect = expect if takes is True else (None if takes is False or expect is None else ANY)
                for text, call in taking[:2]:
                    yield _sort_rows_case(operation, f"{text} {dtype} {shape} layout={layout}", laid_out, call,
                                          layout_expect)
            for text, call in taking[:2]:
                readonly = partial(_argext_laid_out, _readonly, dtype, rows, cols)
                # np.sort copies a read-only matrix and m.sort raises on it;
                # an argsort only reads it.
                readonly_expect = None if text.startswith("m.sort") else expect
                yield _sort_rows_case(operation, f"{text} {dtype} {shape} layout=readonly", readonly, call,
                                      readonly_expect)
                cube = partial(lambda r, c: _sort_rows_matrix(dtype, r, c).reshape(r, 1, c), rows, cols)
                yield _sort_rows_case(operation, f"{text} {dtype} {shape} as 3-D", cube, call, None)
                longlong = partial(lambda r, c: _sort_rows_matrix("i64", r, c).astype(np.longlong), rows, cols)
                if dtype == "i64":
                    yield _sort_rows_case(operation, f"{text} longlong {shape}", longlong, call, expect)
    for other in SORT_ROWS_NEIGHBOURS:
        for text, call in taking[:2]:
            yield _sort_rows_case(operation, f"{text} {other} 9x3", partial(_sort_rows_matrix, other, 9, 3), call, None)
    for dtype in SORT_ROWS_TYPES:
        for text, call in taking[:2]:
            for rows, cols in ((3, 0), (0, 3), (0, 0)):
                yield _sort_rows_case(operation, f"{text} {dtype} {rows}x{cols}",
                                      partial(_sort_rows_matrix, dtype, rows, cols), call, None)
            # Ties, NaNs and zeros of both signs in most rows: a float sort, and
            # an argsort that leaves ties to NumPy, is NumPy's whole.
            yield _sort_rows_case(operation, f"{text} {dtype} 1000x6 ties in every row",
                                  partial(_sort_rows_ties, dtype, 1000, 6), call,
                                  _sort_rows_expect(operation, dtype, 1000, 6))
        # Either side of the most rows a call may leave to NumPy, 189 of 1000.
        limit = SORT_ROWS_ROUND_ROWS // SORT_ROWS_LEFT_SHARE + SORT_ROWS_LEFT_FLOOR
        for left in (limit, limit + 1):
            for text, call in taking:
                yield _sort_rows_case(operation, f"{text} {dtype} {SORT_ROWS_ROUND_ROWS}x6, {left} rows undecided",
                                      partial(_sort_rows_undecided_rows, dtype, left), call,
                                      _sort_rows_expect(operation, dtype, SORT_ROWS_ROUND_ROWS, 6))


def sort_rows_cases(operation: str) -> Iterator[Case]:
    """Yield the cases of a sort along the last axis of a matrix of a few columns.

    The function hook of np.sort and the method hooks of sort and argsort
    take a plain, C-ordered, aligned, two-dimensional float64 or int64 array
    with 1 to SORT_ROWS_MAX_COLS columns and at least one row, `axis` 1 or -1
    as a Python int or absent, `order` absent or None and any kind NumPy
    names in full; see the binding's sort_rows.c. Rows whose order NumPy
    decides go to NumPy inside the call, so every case of those is compared
    bit for bit like the rest.

    Args:
        operation: "sort" or "argsort".

    Yields:
        The cases.
    """
    yield from _sort_rows_value_cases(operation)
    yield from _sort_rows_layout_cases(operation)


# ------------------------------------------- stable sorts of one-dimensional values

# Element type (spec name) -> the name the binding counts a stable sort of a
# one-dimensional array's values under: the argsort kernel of the type,
# counted apart (sort_stable.c).
SORT_STABLE_KERNELS = {
    "f64": "sort_stable_f64", "i64": "sort_stable_i64", "u64": "sort_stable_u64",
    "f32": "sort_stable_f32", "i32": "sort_stable_i32", "u32": "sort_stable_u32",
}
# The element count from which the kernels take it, HK_SORT_STABLE_MIN_N in
# binding.h, differs by architecture: SORT_STABLE_MIN_N from hotkernels.hooks.
# NaNs of four bit patterns: NumPy's, and the three of the short-row sorts.
# Each is equal to the others for NumPy's comparison, so a stable sort keeps
# them in their order; a sort that rebuilt an element from its key, or moved
# one NaN past another, would change bits.
SORT_STABLE_NAN_BITS = (0x7FF8000000000000, *SORT_ROWS_NAN_BITS)
# Spellings of the one-dimensional sweep that the rows loop takes on the
# matrix layout, a matrix of COLUMNS columns sorted along its last axis.
_SORT_STABLE_ROWS_TAKEN = frozenset({
    "np.sort(x, kind='stable')", "x.sort(kind='stable')", "np.sort(x, kind='mergesort')", "np.sort(x, stable=True)",
    "np.sort(x, -1, 'stable')", "np.sort(x, kind='stable', order=None, stable=None)", "np.sort(a=x, kind='stable')",
    "x.sort(stable=True)", "x.sort(-1, 'mergesort')", "x.sort(kind=None, stable=True)", "np.sort(x)", "x.sort()",
    "np.sort(x, kind='quicksort')", "np.sort(x, kind='heapsort')", "x.sort(kind='heapsort')",
    "np.sort(x, stable=False)", "x.sort(stable=None)", "x.sort(1, 'stable')",
})
# The spelling that sorts a flattened copy, which is one-dimensional whatever
# the argument's shape.
_SORT_STABLE_FLAT = "np.sort(x, axis=None, kind='stable')"
# Columns of the matrices sorted flattened and along their first axis, two
# sorts the rows loop does not take.
SORT_STABLE_MATRIX_COLS = 7


def _sort_stable(x):
    """Return `np.sort(x, kind="stable")`."""
    return np.sort(x, kind="stable")


def _sort_stable_in_place(x):
    """Call `x.sort(kind="stable")` and return `x` with what the call returned."""
    return _sort_in_place(x, kind="stable")


def _sort_stable_spellings() -> tuple[Spelling, ...]:
    """Return the spellings of a stable sort of a one-dimensional array's values, and of calls that must stay NumPy's.

    The function hook of np.sort takes a plain array of any step; NumPy's
    np.sort copies anything else into one and calls the copy's method, which
    the method hook takes, so a spelling of np.sort normalises. The method
    sorts in place and takes a writeable plain array whose elements do not
    overlap.
    """
    taken = dict(min_n=SORT_STABLE_MIN_N, any_shape=False)
    function = dict(normalises=True, **taken)
    return (
        Spelling("np.sort(x, kind='stable')", _sort_stable, **function),
        Spelling("x.sort(kind='stable')", _sort_stable_in_place, **taken),
        Spelling("np.sort(x, kind='mergesort')", lambda x: np.sort(x, kind="mergesort"), sweep_values=False,
                 **function),
        Spelling("np.sort(x, stable=True)", lambda x: np.sort(x, stable=True), sweep_values=False, **function),
        Spelling("np.sort(x, axis=0, kind='stable')", lambda x: np.sort(x, axis=0, kind="stable"),
                 sweep_values=False, **function),
        Spelling("np.sort(x, -1, 'stable')", lambda x: np.sort(x, -1, "stable"), sweep_values=False, **function),
        Spelling("np.sort(x, kind='stable', order=None, stable=None)",
                 lambda x: np.sort(x, kind="stable", order=None, stable=None), sweep_values=False, **function),
        Spelling("np.sort(a=x, kind='stable')", lambda x: np.sort(a=x, kind="stable"), sweep_values=False,
                 **function),
        Spelling(_SORT_STABLE_FLAT, lambda x: np.sort(x, axis=None, kind="stable"), sweep_values=False, **function),
        Spelling("x.sort(stable=True)", lambda x: _sort_in_place(x, stable=True), sweep_values=False, **taken),
        Spelling("x.sort(-1, 'mergesort')", lambda x: (x.sort(-1, "mergesort"), x), sweep_values=False, **taken),
        Spelling("x.sort(axis=0, kind='stable', order=None, stable=None)",
                 lambda x: _sort_in_place(x, axis=0, kind="stable", order=None, stable=None), sweep_values=False,
                 **taken),
        Spelling("x.sort(kind=None, stable=True)", lambda x: _sort_in_place(x, kind=None, stable=True),
                 sweep_values=False, **taken),
        Spelling("np.sort(x)", np.sort, NEVER),
        Spelling("x.sort()", _sort_in_place, NEVER),
        Spelling("np.sort(x, kind='quicksort')", lambda x: np.sort(x, kind="quicksort"), NEVER),
        Spelling("np.sort(x, kind='heapsort')", lambda x: np.sort(x, kind="heapsort"), NEVER),
        Spelling("x.sort(kind='heapsort')", lambda x: _sort_in_place(x, kind="heapsort"), NEVER),
        # NumPy reads the first letter only; the hooks take its two full names.
        Spelling("np.sort(x, kind='Stable')", lambda x: np.sort(x, kind="Stable"), NEVER),
        Spelling("x.sort(kind='m')", lambda x: _sort_in_place(x, kind="m"), NEVER),
        Spelling("np.sort(x, stable=False)", lambda x: np.sort(x, stable=False), NEVER),
        Spelling("x.sort(stable=None)", lambda x: _sort_in_place(x, stable=None), NEVER),
        Spelling("np.sort(x, kind='stable', stable=True)", lambda x: np.sort(x, kind="stable", stable=True), NEVER),
        Spelling("np.sort(x, kind='stable', order='f0')", lambda x: np.sort(x, kind="stable", order="f0"), NEVER),
        Spelling("np.sort(x, axis=np.int64(0), kind='stable')", lambda x: np.sort(x, axis=np.int64(0), kind="stable"),
                 NEVER),
        Spelling("x.sort(1, 'stable')", lambda x: (x.sort(1, "stable"), x), NEVER),
        Spelling("x.sort(kind='stable', descending=False)", lambda x: _sort_in_place(x, kind="stable", descending=False),
                 NEVER),
        Spelling("x.sort(stable=True, descending=True)", lambda x: _sort_in_place(x, stable=True, descending=True),
                 NEVER),
    )


def _sort_stable_sweep() -> Iterator[Case]:
    """Yield the sweeps of unary_cases over values and layouts, with what the layouts it cannot judge expect.

    - The matrix layout of COLUMNS columns is short rows: the rows loop takes
      a sort along the last axis under any kind it knows, for float64 and
      int64. A sort of the flattened copy is one-dimensional and the kernel's.
    - A view with a step, or a reversed one, is a plain array to the hooks:
      np.sort copies it and the method sorts it in place.
    - A read-only array is NumPy's to sort in place, which raises.
    """
    spellings = _sort_stable_spellings()
    by_text = {spelling.text: spelling for spelling in spellings}
    for case in unary_cases("sort", SORT_STABLE_KERNELS, ARGSORT_NEIGHBOURS, spellings, empty_takes=False):
        layout = case.label.rsplit(" ", 1)[-1]
        if not layout.startswith("layout="):
            if case.label.endswith(" x=desc") and case.expect in SORT_STABLE_KERNELS.values():
                (arr,) = case.make()
                rises = int(np.sum(arr[1:] >= arr[:-1]))
                if 1 <= rises <= ARGSORT_FALL_LIMIT:
                    yield replace(case, expect=None)
                    continue
            yield case
            continue
        text, dtype, size, _layout = case.label.rsplit(" ", 3)
        elements = int(size.removeprefix("n="))
        takes = by_text[text].kind == TAKES and dtype in SORT_STABLE_KERNELS
        if layout == _ROWS_LAYOUT:
            if text == _SORT_STABLE_FLAT and takes:
                flat = elements // COLUMNS * COLUMNS
                yield replace(case, expect=SORT_STABLE_KERNELS[dtype] if flat >= SORT_STABLE_MIN_N else None)
            elif dtype in SORT_ROWS_TYPES and text in _SORT_STABLE_ROWS_TAKEN:
                yield replace(case, expect=f"sort_rows_{dtype}")
            else:
                yield case
        elif layout in _STEPPED_LAYOUTS and takes:
            yield replace(case, expect=SORT_STABLE_KERNELS[dtype] if elements >= SORT_STABLE_MIN_N else None)
        elif layout == "layout=readonly" and text.startswith("x.sort"):
            yield replace(case, expect=None)
        elif layout == _MASKED_LAYOUT:
            # A masked array's own sort argsorts the filled data and takes it.
            yield replace(case, expect=ANY)
        else:
            if case.label.endswith(" x=desc") and case.expect in ARGSORT_KERNELS.values():
                (arr,) = case.make()
                rises = int(np.sum(arr[1:] >= arr[:-1]))
                if 1 <= rises <= ARGSORT_FALL_LIMIT:
                    yield replace(case, expect=None)
                    continue
            yield case


def _sort_stable_specials(n: int) -> tuple:
    """Build shuffled float64 of a few values, zeros of both signs, and NaNs of SORT_STABLE_NAN_BITS."""
    (x,) = _argsort_ties("f64", n, True)
    bits = x.view(np.uint64)
    nans = np.flatnonzero(np.isnan(x))
    for k, pattern in enumerate(SORT_STABLE_NAN_BITS):
        bits[nans[k::len(SORT_STABLE_NAN_BITS)]] = pattern
    return (x,)


def _sort_stable_sorted_specials(n: int) -> tuple:
    """Build ascending float64 whose zeros have both signs in no order, ending in NaNs of SORT_STABLE_NAN_BITS.

    Equal elements of different bits are in order for NumPy's comparison, so
    the binding answers the array as it is, which a stable sort keeps.
    """
    x = np.round(np.linspace(-3, 3, n))
    zeros = np.flatnonzero(x == 0)
    x[zeros] = np.where(np.random.default_rng(SEED).random(len(zeros)) < 0.5, -0.0, 0.0)
    tail = n // ARGSORT_NAN_TAIL
    bits = x.view(np.uint64)
    for k, pattern in enumerate(SORT_STABLE_NAN_BITS):
        bits[n - tail + k::len(SORT_STABLE_NAN_BITS)] = pattern
    return (x,)


def _sort_stable_descending_zeros(n: int) -> tuple:
    """Build strictly descending float64 but for 0.0 followed by -0.0, which are equal: not strictly descending."""
    x = np.arange(n // 2, n // 2 - n, -1, dtype=np.float64)
    zero = int(np.flatnonzero(x == 0)[0])
    x = np.insert(x, zero + 1, -0.0)[:n]
    return (x,)


def _zero_step(n: int) -> tuple:
    """Build a writeable view of one float64 element repeated `n` times: a step of zero."""
    base = np.array([1.5])
    return (np.lib.stride_tricks.as_strided(base, shape=(n,), strides=(0,), writeable=True),)


def _sort_stable_cases() -> Iterator[Case]:
    """Yield the cases of a stable sort of a one-dimensional array's values.

    np.sort(x, kind='stable') and x.sort(kind='stable'), with `kind`
    'mergesort' or `stable=True` too, on a plain one-dimensional float64,
    int64 or uint64 array of at least SORT_STABLE_MIN_N elements that is not
    nearly in order; see the binding's sort_stable.c. Every case is compared
    bit for bit, so the signs of zeros and the payloads of NaNs are checked.
    """
    yield from _sort_stable_sweep()
    yield from unusual_nan_cases("sort", {"f64": "sort_stable_f64"}, "np.sort(x, kind='stable')", _sort_stable,
                                 min_n=SORT_STABLE_MIN_N)
    for dtype, kernel in SORT_STABLE_KERNELS.items():
        yield from _argsort_order_cases(dtype, kernel, "sort", "np.sort(x, kind='stable')", _sort_stable)
        yield from _argsort_order_cases(dtype, kernel, "sort", "x.sort(kind='stable')", _sort_stable_in_place)
    for n in ARGSORT_ORDER_SIZES:
        for text, call in (("np.sort(x, kind='stable')", _sort_stable), ("x.sort(kind='stable')", _sort_stable_in_place)):
            yield Case("sort", f"{text} f64 n={n} zeros of both signs and NaNs of four kinds, shuffled",
                       partial(_sort_stable_specials, n), call, "sort_stable_f64")
            yield Case("sort", f"{text} f64 n={n} sorted, zeros of both signs, NaNs of four kinds last",
                       partial(_sort_stable_sorted_specials, n), call, "sort_stable_f64")
            yield Case("sort", f"{text} f64 n={n} sorted, a NaN in the middle",
                       partial(_argsort_nan_in_order, n, "middle"), call, None)
            yield Case("sort", f"{text} f64 n={n} descending, 0.0 then -0.0",
                       partial(_sort_stable_descending_zeros, n), call, None)
            yield Case("sort", f"{text} longlong n={n}", lambda n=n: (values("i64", n).astype(np.longlong),), call,
                       "sort_stable_i64")
            yield Case("sort", f"{text} ulonglong n={n}", lambda n=n: (values("u64", n).astype(np.ulonglong),), call,
                       "sort_stable_u64")
            # Times order like integers but for NaT, which sorts last: not the integer kernel's.
            yield Case("sort", f"{text} datetime64 n={n}", lambda n=n: (values("i64", n).view("datetime64[ns]"),),
                       call, None)
        yield Case("sort", f"np.sort(np.flip(x), kind='stable') f64 n={n}", lambda n=n: (values("f64", n),),
                   lambda x: np.sort(np.flip(x), kind="stable"), "sort_stable_f64")
        yield Case("sort", f"x[::-{ARGSORT_VIEW_STEP}].sort(kind='stable') i64 n={n}",
                   lambda n=n: (values("i64", ARGSORT_VIEW_STEP * n),),
                   lambda x: (x[::-ARGSORT_VIEW_STEP].sort(kind="stable"), x), "sort_stable_i64")
        yield Case("sort", f"x.sort(kind='stable') f64 n={n} a step of zero", partial(_zero_step, n),
                   _sort_stable_in_place, None)
        # A matrix flattened by NumPy, and sorted along a long first axis.
        cols = SORT_STABLE_MATRIX_COLS
        yield Case("sort", f"np.sort(m, axis=None, kind='stable') f64 {n}x{cols}",
                   lambda n=n: (values("f64", n * cols).reshape(n, cols),),
                   lambda m: np.sort(m, axis=None, kind="stable"), "sort_stable_f64")
        yield Case("sort", f"np.sort(m, axis=0, kind='stable') f64 {n}x{cols}",
                   lambda n=n: (values("f64", n * cols).reshape(n, cols),),
                   lambda m: np.sort(m, axis=0, kind="stable"), None)


def sort_cases() -> Iterator[Case]:
    """Yield the cases of np.sort and x.sort: short rows of a matrix, and stable sorts of one-dimensional arrays."""
    yield from sort_rows_cases("sort")
    yield from _sort_stable_cases()


# ----------------------------------------------------------------- lexsort

# Element type (spec name) -> the name the binding counts a key of np.lexsort
# under: the argsort kernel of the type, reached through its type slot.
LEXSORT_KERNELS = {
    "f64": "lexsort_f64", "i64": "lexsort_i64", "u64": "lexsort_u64",
    "f32": "lexsort_f32", "i32": "lexsort_i32", "u32": "lexsort_u32",
}
# The element count from which they take a key, LEXSORT_MIN_N in
# sort_stable.c, differs by architecture: LEXSORT_MIN_N from hotkernels.hooks.
# Element types of keys whose slot is not hooked.
LEXSORT_NEIGHBOURS = ("u8", "bool")
# Sizes of the sweeps of key types and layouts: either side of the limit, an
# ordinary size, and one sorted by a kernel with more than one digit pass.
LEXSORT_SIZES = (2, LEXSORT_MIN_N - 1, LEXSORT_MIN_N, 1000, 20000)
# Keys of the multi-dimensional cases: how many keys, and the length of each
# run sorted along the other axis.
LEXSORT_KEYS = 3
LEXSORT_RUNS = 4


def _lexsort_ties(dtype: str, n: int, arg: str = "t") -> np.ndarray:
    """Build `n` elements of `dtype` drawn from ARGSORT_TIE_VALUES values: a key whose ties a later key decides.

    Args:
        dtype: Element type as a spec name.
        n: Element count.
        arg: Name of the key. Different names give different data, and the
            same name the same data.

    Returns:
        A contiguous one-dimensional array.
    """
    rng = np.random.default_rng([SEED, *arg.encode()])
    return rng.integers(0, ARGSORT_TIE_VALUES, n).astype(np_dtype(dtype))


def _lexsort_shuffled_pair(n: int, sign: int, swaps: int = 0) -> tuple:
    """Build int64 keys (x, t) such that `t`, read in the order a sort by `x` leaves, is in order or reversed.

    Args:
        n: Element count.
        sign: 1 for `t` equal to `x`, so that the indices np.lexsort hands
            the second key's function, not in order themselves, point at
            keys in ascending order; -1 for `t` equal to `-x`, strictly
            descending in that order.
        swaps: Pairs of neighbouring elements of `t` to exchange, in that
            order, so that it is only nearly in order.

    Returns:
        The two keys.
    """
    x = np.random.default_rng(SEED).permutation(n).astype(np.int64)
    t = sign * x
    order = np.argsort(x)
    for k in np.linspace(1, n - 2, swaps).astype(int):
        t[order[k]], t[order[k + 1]] = t[order[k + 1]], t[order[k]]
    return x, t


def _lexsort_one(x):
    """Return `np.lexsort((x,))`."""
    return np.lexsort((x,))


def _lexsort_two(x, t):
    """Return `np.lexsort((x, t))`: sorted by `t`, ties by `x`."""
    return np.lexsort((x, t))


def _lexsort_expect(dtypes: tuple[str, ...], n: int) -> str | None:
    """Return the kernel expected to take a key of np.lexsort on shuffled keys of these types, or None.

    Args:
        dtypes: The keys' element types as spec names, as np.lexsort is given them.
        n: The length each key is sorted along.

    Returns:
        The name of the first key's type that has a kernel, when the keys
        are long enough for it.
    """
    served = [dtype for dtype in dtypes if dtype in LEXSORT_KERNELS]
    return LEXSORT_KERNELS[served[0]] if served and n >= LEXSORT_MIN_N else None


def _lexsort_value_cases() -> Iterator[Case]:
    """Yield every value class of each element type at every size, as the only key and as the first of two."""
    for dtype, kernel in LEXSORT_KERNELS.items():
        for n, _cls, label, maker in value_arrays(dtype):
            expect = kernel if n >= LEXSORT_MIN_N else None
            if expect is not None and _cls == "desc":
                arr = maker()
                rises = int(np.sum(arr[1:] >= arr[:-1]))
                if 1 <= rises <= ARGSORT_FALL_LIMIT:
                    expect = None
            yield Case("lexsort", f"np.lexsort((x,)) {dtype} {label}", partial(_made, maker), _lexsort_one, expect)
            # Sorted by a key of ties first, so this key's indices come out of order.
            # When the first key `t` has ties, `x` is seen in `t`'s order, which
            # shuffles any descending tie runs of `x` back into unsorted data.
            expect_two = kernel if n >= LEXSORT_MIN_N else None
            yield Case("lexsort", f"np.lexsort((x, t)) {dtype} {label}",
                       lambda maker=maker, n=n, dtype=dtype: (maker(), _lexsort_ties(dtype, n)), _lexsort_two, expect_two)


# Ways a key can be laid out or wrapped before np.lexsort converts it, and
# whether the slot then takes it: np.lexsort copies any key that is not
# contiguous, aligned and in native order into a buffer of its own, and
# reads the element type's table, whatever the wrapper. A list of Python
# numbers becomes an array of NumPy's choosing.
_LEXSORT_LAYOUTS: tuple[tuple[str, Callable[[np.ndarray], object], bool | str], ...] = (
    ("contiguous", np.copy, True),
    ("strided", _strided, True),
    ("reversed", _reversed, True),
    ("misaligned", _misaligned, True),
    ("readonly", _readonly, True),
    ("byteswapped", _byteswapped, True),
    ("subclass", lambda a: a.copy().view(_Subclass), True),
    ("memmap", _memmap, True),
    ("masked_array", lambda a: np.ma.array(a.copy()), True),
    ("list", lambda a: a.tolist(), ANY),
)


def _lexsort_layout_cases() -> Iterator[Case]:
    """Yield every layout of a key, keys of other types and of mixed types, and keys of every size."""
    for dtype in (*LEXSORT_KERNELS, *LEXSORT_NEIGHBOURS):
        for n in LEXSORT_SIZES:
            for layout, build, takes in _LEXSORT_LAYOUTS:
                expect = ANY if takes == ANY else _lexsort_expect((dtype,), n)
                yield Case("lexsort", f"np.lexsort((x, t)) {dtype} n={n} layout={layout}",
                           lambda build=build, n=n, dtype=dtype: (build(values(dtype, n)), build(_lexsort_ties(dtype, n))),
                           _lexsort_two, expect)
        for n in (0, 1):
            yield Case("lexsort", f"np.lexsort((x,)) {dtype} n={n}", lambda n=n, dtype=dtype: (values(dtype, n),),
                       _lexsort_one, None)
    every = (*LEXSORT_KERNELS, *LEXSORT_NEIGHBOURS)
    for first, second in itertools.product(every, every):
        if first == second:
            continue
        for n in (LEXSORT_MIN_N - 1, ORDINARY_N):
            yield Case("lexsort", f"np.lexsort((x, t)) x={first} t={second} n={n}",
                       lambda first=first, second=second, n=n: (values(first, n), _lexsort_ties(second, n)),
                       _lexsort_two, _lexsort_expect((first, second), n))
    for n in ARGSORT_ORDER_SIZES:
        yield Case("lexsort", f"np.lexsort((x, t)) longlong n={n}",
                   lambda n=n: (values("i64", n).astype(np.longlong), _lexsort_ties("i64", n).astype(np.longlong)),
                   _lexsort_two, "lexsort_i64")
        yield Case("lexsort", f"np.lexsort((x, t)) ulonglong n={n}",
                   lambda n=n: (values("u64", n).astype(np.ulonglong), _lexsort_ties("u64", n).astype(np.ulonglong)),
                   _lexsort_two, "lexsort_u64")
        # Times order like integers but for NaT, which sorts last: not the integer kernel's.
        yield Case("lexsort", f"np.lexsort((x,)) datetime64 n={n}",
                   lambda n=n: (values("i64", n).view("datetime64[ns]"),), _lexsort_one, None)


def _lexsort_shape_cases() -> Iterator[Case]:
    """Yield keys of two dimensions, sorted along either axis, and a matrix whose rows are the keys."""
    for dtype, kernel in LEXSORT_KERNELS.items():
        for n in (LEXSORT_MIN_N - 1, ORDINARY_N):
            expect = kernel if n >= LEXSORT_MIN_N else None
            keys = partial(lambda d, k: tuple(_lexsort_ties(d, k, f"k{i}") for i in range(LEXSORT_KEYS)), dtype, n)
            yield Case("lexsort", f"np.lexsort(m) {dtype} {LEXSORT_KEYS}x{n}", lambda keys=keys: (np.stack(keys()),),
                       np.lexsort, expect)
            yield Case("lexsort", f"np.lexsort((a, b)) {dtype} {LEXSORT_RUNS}x{n}, along the last axis",
                       lambda d=dtype, n=n: (values(d, LEXSORT_RUNS * n).reshape(LEXSORT_RUNS, n),
                                            _lexsort_ties(d, LEXSORT_RUNS * n).reshape(LEXSORT_RUNS, n)),
                       _lexsort_two, expect)
            yield Case("lexsort", f"np.lexsort((a, b), axis=0) {dtype} {n}x{LEXSORT_RUNS}",
                       lambda d=dtype, n=n: (values(d, LEXSORT_RUNS * n).reshape(n, LEXSORT_RUNS),
                                            _lexsort_ties(d, LEXSORT_RUNS * n).reshape(n, LEXSORT_RUNS)),
                       lambda a, b: np.lexsort((a, b), axis=0), expect)


def _lexsort_special_cases() -> Iterator[Case]:
    """Yield keys in order and nearly in order, and float keys of zeros of both signs and NaNs of four kinds."""
    for dtype, kernel in LEXSORT_KERNELS.items():
        yield from _argsort_order_cases(dtype, kernel, "lexsort", "np.lexsort((x,))", _lexsort_one)
    for n in ARGSORT_ORDER_SIZES:
        yield Case("lexsort", f"np.lexsort((x,)) f64 n={n} zeros of both signs and NaNs of four kinds, shuffled",
                   partial(_sort_stable_specials, n), _lexsort_one, "lexsort_f64")
        yield Case("lexsort", f"np.lexsort((t, x)) f64 n={n} x of zeros of both signs and NaNs of four kinds",
                   lambda n=n: (_lexsort_ties("f64", n), _sort_stable_specials(n)[0]), _lexsort_two, "lexsort_f64")
        yield Case("lexsort", f"np.lexsort((x, t)) f64 n={n} x sorted, zeros of both signs, NaNs last",
                   lambda n=n: (_sort_stable_sorted_specials(n)[0], _lexsort_ties("f64", n)), _lexsort_two,
                   "lexsort_f64")
        # A first key that leaves the second in order, in strictly descending
        # order, and nearly in either, which the second key's function then
        # leaves to NumPy with indices that are not in order.
        for sign, name in ((1, "t = x"), (-1, "t = -x")):
            for swaps in (0, 1, ARGSORT_FALL_LIMIT, ARGSORT_FALL_LIMIT + 1):
                yield Case("lexsort", f"np.lexsort((x, t)) i64 n={n} {name}, {swaps} neighbours of t swapped",
                           partial(_lexsort_shuffled_pair, n, sign, swaps), _lexsort_two, "lexsort_i64")


def lexsort_cases() -> Iterator[Case]:
    """Yield the cases of `np.lexsort`.

    np.lexsort sorts by each key in turn, last key last, through the stable
    argsort function of the key's element type, which the binding's type-slot
    hooks replace for float64, int64 and uint64 (and C's long long and
    unsigned long long); see sort_stable.c. A key is taken from
    LEXSORT_MIN_N elements unless it is nearly in order in the order the keys
    before it left.
    """
    yield from _lexsort_value_cases()
    yield from _lexsort_layout_cases()
    yield from _lexsort_shape_cases()
    yield from _lexsort_special_cases()


# ------------------------------------------------------------------ ufunc lane

# The most elements a result may have for the ufunc lane: LANE_MAX_ELEMENTS in hook_ufunc.c.
LANE_MAX_ELEMENTS = 16384
# NumPy's default buffer size in elements, LANE_BUFFER_ELEMENTS in hook_ufunc.c.
# The lane takes an array and a row of it only when the result fits in one
# buffer of whole rows, which NumPy then fills in one loop call.
LANE_BUFFER_ELEMENTS = 8192
# The elements beyond which NumPy, and the lane, release the interpreter lock.
LANE_THREADS_ELEMENTS = 500
# Element types the lane takes, as spec names.
LANE_DTYPES = ("f64", "f32", "i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8", "bool")
# Element types it leaves to NumPy, as NumPy type names. Not long double: on
# x86-64 it is 10 bytes of an 80-bit number in 16 of storage, and the 6 bytes
# of padding NumPy leaves as they were differ from one run to the next, so its
# results cannot be compared bytewise.
LANE_OTHER_DTYPES = ("float16", "complex64", "complex128")
# Sizes of the sweep over values: below and on both sides of NumPy's
# threshold for releasing the lock.
LANE_VALUE_SIZES = (1, 3, 16, LANE_THREADS_ELEMENTS, LANE_THREADS_ELEMENTS + 1)
# Sizes of random values only: large, at the limit and one above it.
LANE_LARGE_SIZES = (4096, LANE_MAX_ELEMENTS, LANE_MAX_ELEMENTS + 1)
# Sizes of the sweep over layouts and spellings.
LANE_LAYOUT_SIZES = (16, 1000, 20000)
# The ufuncs of the sweeps over layouts, numbers and outputs: arithmetic,
# comparisons, maxima, a transcendental function of two operands, logic and
# bits, and those whose integer loops raise or set flags.
LANE_LAYOUT_UFUNCS = ("add", "subtract", "multiply", "true_divide", "floor_divide", "remainder", "power", "greater",
                      "equal", "maximum", "minimum", "arctan2", "logical_and", "bitwise_and", "left_shift", "exp",
                      "negative", "absolute", "sqrt", "isnan", "invert")
# Element types of the sweep over layouts and outputs.
LANE_LAYOUT_DTYPES = ("f64", "f32", "i64", "u8", "bool")
# The ufuncs for which NumPy deprecates a positional output and warns; the
# lane leaves such calls to NumPy.
LANE_POSITIONAL_DEPRECATED = ("maximum", "minimum")
# The ufuncs whose integer loops raise a Python error for some values
# (a negative exponent): the lane's counter does not move for a call that
# raises, so no expectation is stated for them on integer values.
LANE_RAISING_INTEGER_UFUNCS = ("power", "float_power", "ldexp")
# Numbers on one side of a call: Python floats and ints at the edges of what
# the lane converts (2^24 and 2^53, the limits of float32 and float64 for an
# exact int; the int8, uint8, int32 and int64 ranges; a float32 overflow), and
# NumPy numbers of the array's type and of others, and a bool, which is no int
# to the lane.
LANE_NUMBERS = (2.0, -0.5, 0.0, -0.0, float("inf"), float("nan"), 1e300, 3.5e38, 0, 1, -7, 127, 128, -129, 255,
                256, 2**24, 2**24 + 1, 2**31, 2**53, 2**53 + 1, 2**63 - 1, 2**63, 2**64, -1, True,
                np.float64(1.5), np.float32(-2.5), np.int64(4), np.int32(-3), np.uint8(7), np.bool_(True),
                np.float16(1.0), np.longlong(5), 1j)
# Matrix and row shapes of the sweep over rows: rows of 2, 6, 24 and 3,000
# elements, results inside and outside one buffer of whole rows (8,190
# elements of rows of 6; two rows of 3,000), a row of one and a column, which
# the lane leaves to NumPy, and three dimensions.
LANE_ROW_SHAPES = (((7, 2), (2,)), ((12, 6), (6,)), ((1365, 6), (6,)), ((1366, 6), (6,)), ((5, 4, 6), (4, 6)),
                   ((5, 4, 6), (6,)), ((2, 3000), (3000,)), ((3, 3000), (3000,)), ((9, 1), (1,)), ((4, 5), (4, 1)),
                   ((1, 9), (9,)), ((4, 3), (1, 3)))
# Floating-point error settings each error case runs under.
LANE_ERRSTATES = ("warn", "raise", "ignore", "call", "log")


def _lane_ufuncs() -> tuple[np.ufunc, ...]:
    """Return the ufuncs the lane hooks: those of the numpy namespace with one or two inputs and one output."""
    found = {id(u): u for u in vars(np).values() if type(u) is np.ufunc}
    return tuple(sorted((u for u in found.values() if u.nin in (1, 2) and u.nout == 1 and u.signature is None),
                        key=lambda u: u.__name__))


def _lane_array(x: object) -> bool:
    """Say whether the lane reads or writes an operand as an array: an exact ndarray it takes as it is."""
    return (type(x) is np.ndarray and x.ndim >= 1 and x.flags.c_contiguous and x.flags.aligned
            and x.dtype.isnative and 1 <= x.size <= LANE_MAX_ELEMENTS and x.dtype.char in _LANE_TYPE_CHARS)


# The type characters of the element types the lane takes.
_LANE_TYPE_CHARS = frozenset(np.dtype(np_dtype(name)).char for name in LANE_DTYPES) | {"q", "Q"}


def _lane_number(x: object) -> bool:
    """Say whether an operand is a number the lane may take: a Python float or int, or a NumPy number of its types."""
    return type(x) in (float, int) or (isinstance(x, np.generic) and type(x) is np.dtype(type(x)).type
                                       and np.dtype(type(x)).char in _LANE_TYPE_CHARS)


def _lane_converts(x: object, dtype: np.dtype) -> bool:
    """Say whether the lane converts a number exactly to a loop's element type, as hook_ufunc.c's number_as does.

    Args:
        x: The number.
        dtype: The type NumPy resolved the number to.

    Returns:
        True for a NumPy number of exactly that type, a Python float to float64,
        or to float32 unless it is finite and rounds to an infinity, and a
        Python int in an integer type's range, or of magnitude at most 2^53 for
        float64 and 2^24 for float32.
    """
    if isinstance(x, np.generic):
        return np.dtype(type(x)).num == dtype.num
    if type(x) is float:
        if dtype == np.float64:
            return True
        return dtype == np.float32 and not (math.isfinite(x) and abs(x) > float(np.finfo(np.float32).max))
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return info.min <= x <= info.max and -(2**63) <= x <= 2**63 - 1
    if dtype == np.float64:
        return abs(x) <= 2**53
    if dtype == np.float32:
        return abs(x) <= 2**24
    return False


def _lane_resolved(ufunc: np.ufunc, inputs: tuple) -> tuple | None:
    """Return the types NumPy resolves a call to, as the lane asks for them, or None when it cannot."""
    types = tuple(type(x) if type(x) in (float, int) else np.asarray(x).dtype for x in inputs)
    try:
        return ufunc.resolve_dtypes((*types, None))
    except Exception:  # Any refusal means NumPy has no loop the lane could take.
        return None


def _lane_disjoint_or_same(a: np.ndarray, out: np.ndarray) -> bool:
    """Say whether an input is the output's own memory or no part of it, as hook_ufunc.c's may_share does."""
    a_start, out_start = a.__array_interface__["data"][0], out.__array_interface__["data"][0]
    if a_start == out_start and a.nbytes == out.nbytes:
        return True
    return a_start + a.nbytes <= out_start or out_start + out.nbytes <= a_start


def _lane_takes(ufunc: np.ufunc, inputs: tuple, out: object = None, positional: bool = False) -> bool:
    """Say whether the ufunc lane must take a call, from its conditions in docs/ufunc-lane-design.md.

    Stated apart from hook_ufunc.c, from NumPy's own type resolution, so that
    the cases check the lane against its design rather than against itself.

    Args:
        ufunc: The ufunc called.
        inputs: Its inputs.
        out: The output it is given, or None.
        positional: Whether the output is given positionally.

    Returns:
        True when every condition holds.
    """
    if positional and ufunc.__name__ in LANE_POSITIONAL_DEPRECATED:
        return False
    arrays = [x for x in inputs if isinstance(x, np.ndarray)]
    if not arrays or not all(_lane_array(x) or (_lane_number(x) and not isinstance(x, np.ndarray)) for x in inputs):
        return False
    shape = max(arrays, key=lambda a: a.ndim).shape
    total = math.prod(shape)
    for a in arrays:
        if a.shape == shape:
            continue
        if a.ndim >= len(shape) or tuple(shape[len(shape) - a.ndim:]) != a.shape:
            return False
        if a.size < 2 or total > (LANE_BUFFER_ELEMENTS // a.size) * a.size:
            return False
    resolved = _lane_resolved(ufunc, inputs)
    if resolved is None or resolved[-1].char not in _LANE_TYPE_CHARS:
        return False
    for x, dtype in zip(inputs, resolved):
        if dtype.char not in _LANE_TYPE_CHARS:
            return False
        if isinstance(x, np.ndarray) or isinstance(x, np.generic):
            if np.asarray(x).dtype.num != dtype.num:
                return False
        elif dtype == np.bool_ or not _lane_converts(x, dtype):
            return False
    if out is not None:
        if not (_lane_array(out) and out.flags.writeable and out.shape == shape and out.dtype.num == resolved[-1].num):
            return False
        if not all(_lane_disjoint_or_same(a, out) for a in arrays):
            return False
    return True


def _lane_expect(ufunc: np.ufunc, inputs: tuple, out: object = None, positional: bool = False) -> str | None:
    """Return a case's expectation: the lane, none, or ANY for a call whose integer loop may raise.

    Args:
        ufunc: The ufunc called.
        inputs: Its inputs.
        out: The output it is given, or None.
        positional: Whether the output is given positionally.

    Returns:
        "ufunc_lane", None or ANY.
    """
    if not _lane_takes(ufunc, inputs, out, positional):
        return None
    raising = ufunc.__name__ in LANE_RAISING_INTEGER_UFUNCS and all(
        np.asarray(x).dtype.kind in "iub" for x in inputs)
    return ANY if raising else "ufunc_lane"


def _lane_call(ufunc: np.ufunc, *inputs):
    """Call a ufunc on its inputs."""
    return ufunc(*inputs)


def _lane_call_errstate(setting: str, ufunc: np.ufunc, *inputs):
    """Call a ufunc with every floating-point error set to `setting`, through np.errstate.

    Args:
        setting: A value np.errstate takes. "call" calls a function that
            records nothing; "log" needs an object with a `write` method.
        ufunc: The ufunc.
        *inputs: Its inputs.

    Returns:
        What the ufunc returns.
    """
    handlers = {"call": lambda kind, flag: None, "log": _DiscardingLog()}
    if setting in handlers:
        with np.errstate(all=setting, call=handlers[setting]):
            return ufunc(*inputs)
    with np.errstate(all=setting):
        return ufunc(*inputs)


class _DiscardingLog:
    """An object np.errstate(all="log") can write its messages to; it keeps none."""

    def write(self, message: str) -> None:
        """Discard a message."""


def _lane_out_keyword(ufunc: np.ufunc, *arguments):
    """Call `ufunc(*inputs, out=out)`, the output being the last argument, and return whether it returned `out` itself."""
    *inputs, out = arguments
    return ufunc(*inputs, out=out) is out, out


def _lane_out_tuple(ufunc: np.ufunc, *arguments):
    """Call `ufunc(*inputs, out=(out,))` and return whether it returned `out` itself."""
    *inputs, out = arguments
    return ufunc(*inputs, out=(out,)) is out, out


def _lane_out_positional(ufunc: np.ufunc, *arguments):
    """Call `ufunc(*inputs, out)` and return whether it returned `out` itself."""
    *inputs, out = arguments
    return ufunc(*inputs, out) is out, out


def _lane_out_none(ufunc: np.ufunc, *inputs):
    """Call `ufunc(*inputs, out=None)`, which NumPy takes as no output."""
    return ufunc(*inputs, out=None)


def _lane_where(ufunc: np.ufunc, *inputs):
    """Call `ufunc(*inputs, where=True)`: a keyword the lane leaves to NumPy."""
    return ufunc(*inputs, where=True)


def _lane_in_place(ufunc: np.ufunc, *arguments):
    """Call `ufunc(x, y, out=x)`, the first input being the output, as `x += y` does."""
    return ufunc(*arguments, out=arguments[0]) is arguments[0]


def _lane_operator(op: Callable, *inputs):
    """Apply a Python operator to the inputs, as `a + b` does."""
    return op(*inputs)


def _lane_inputs(ufunc: np.ufunc, dtype: str, n: int, x_class: str, y_class: str, position: int = 0) -> tuple:
    """Build the inputs of one call: one array per input, the second of its own value class.

    Args:
        ufunc: The ufunc, which says how many inputs.
        dtype: Element type as a spec name.
        n: Element count.
        x_class: Value class of the first input.
        y_class: Value class of the second.
        position: Index of the interesting element, for positional classes.

    Returns:
        The inputs.
    """
    x = values(dtype, n, x_class, position, arg="x")
    return (x,) if ufunc.nin == 1 else (x, values(dtype, n, y_class, position, arg="y"))


def _lane_case(label: str, ufunc: np.ufunc, make: Callable[[], tuple], call: Callable, out_index: int | None = None,
               positional: bool = False, expect: str | None | object = "auto") -> Case:
    """Make one case of the lane, its expectation worked out from the built arguments.

    Args:
        label: What the case is.
        ufunc: The ufunc called.
        make: Builds the arguments `call` takes after the ufunc.
        call: Makes the call: takes the ufunc, then the arguments.
        out_index: Index among the arguments of the output given, or None.
        positional: Whether that output is given positionally.
        expect: The expectation, or "auto" to work it out with _lane_expect.

    Returns:
        The case.
    """
    if expect == "auto":
        arguments = make()
        out = arguments[out_index] if out_index is not None else None
        inputs = arguments[:ufunc.nin]
        expect = _lane_expect(ufunc, inputs, out, positional)
    return Case("ufunc", label, make, partial(call, ufunc), expect)


def _lane_value_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield every hooked ufunc over every element type and value class at small sizes, and random values at large ones."""
    for ufunc in ufuncs:
        for dtype in LANE_DTYPES:
            plain, positional = judge_cases.classes(dtype)
            for n in LANE_VALUE_SIZES:
                for cls in plain:
                    for y_class in dict.fromkeys((cls, judge_cases.RANDOM)):
                        yield _lane_case(f"{ufunc.__name__} {dtype} n={n} x={cls} y={y_class}", ufunc,
                                         partial(_lane_inputs, ufunc, dtype, n, cls, y_class), _lane_call)
                for cls in positional:
                    yield _lane_case(f"{ufunc.__name__} {dtype} n={n} x={cls}@last", ufunc,
                                     partial(_lane_inputs, ufunc, dtype, n, cls, cls, n - 1), _lane_call)
            for n in LANE_LARGE_SIZES:
                yield _lane_case(f"{ufunc.__name__} {dtype} n={n} random", ufunc,
                                 partial(_lane_inputs, ufunc, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM),
                                 _lane_call)
        for name in LANE_OTHER_DTYPES:
            yield _lane_case(f"{ufunc.__name__} {name} n=16", ufunc,
                             lambda ufunc=ufunc, name=name: tuple(values("f64", 16, arg=a).astype(name)
                                                                  for a in ("x", "y")[:ufunc.nin]),
                             _lane_call, expect=None)


def _lane_mixed_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield two-input ufuncs on arrays of two different element types: NumPy's loop then needs a cast, or does not."""
    for ufunc in ufuncs:
        if ufunc.nin != 2:
            continue
        for first in LANE_LAYOUT_DTYPES:
            for second in LANE_LAYOUT_DTYPES:
                if first != second:
                    yield _lane_case(f"{ufunc.__name__} {first} with {second} n=16", ufunc,
                                     lambda first=first, second=second: (values(first, 16, arg="x"),
                                                                         values(second, 16, arg="y")),
                                     _lane_call)


def _lane_number_inputs(dtype: str, n: int, number: object, first: bool) -> tuple:
    """Build an array and a number, the number first or second."""
    x = values(dtype, n, arg="x")
    return (number, x) if first else (x, number)


def _lane_number_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield two-input ufuncs on an array and a number, on either side, over every element type."""
    for ufunc in ufuncs:
        if ufunc.nin != 2:
            continue
        for dtype in LANE_DTYPES:
            for number in LANE_NUMBERS:
                for first in (False, True):
                    side = "first" if first else "second"
                    yield _lane_case(f"{ufunc.__name__} {dtype} n=16 with {type(number).__name__} {number!r} {side}",
                                     ufunc, partial(_lane_number_inputs, dtype, 16, number, first),
                                     partial(_lane_call_errstate, "ignore"))


def _lane_variant_inputs(ufunc: np.ufunc, dtype: str, n: int, variant: Variant, both: bool) -> tuple:
    """Build the inputs of a call whose first input, or both, have one layout.

    Args:
        ufunc: The ufunc, which says how many inputs.
        dtype: Element type as a spec name.
        n: Element count.
        variant: Layout of the first input.
        both: Whether the second input has the layout too; else it is contiguous.

    Returns:
        The inputs.
    """
    x = _build_values(variant, dtype, n, arg="x")
    if ufunc.nin == 1:
        return (x,)
    y = values(dtype, n, arg="y")
    return (x, variant.build(y) if both else y)


def _lane_layout_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield the sweep over layouts and array kinds, and over the operator spellings."""
    operators = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "true_divide": operator.truediv,
                 "greater": operator.gt, "equal": operator.eq, "negative": operator.neg, "absolute": abs,
                 "invert": operator.invert, "bitwise_and": operator.and_, "power": operator.pow}
    for ufunc in ufuncs:
        for dtype in LANE_LAYOUT_DTYPES:
            for n in LANE_LAYOUT_SIZES:
                for variant in VARIANTS:
                    if n < variant.min_n or (np_dtype(dtype).itemsize == 1 and not variant.for_single_bytes):
                        continue
                    for both in (False, True)[: ufunc.nin]:
                        expect = "auto" if variant.predictable else ANY
                        yield _lane_case(f"{ufunc.__name__} {dtype} n={n} {variant.name}{' both' if both else ''}",
                                         ufunc, partial(_lane_variant_inputs, ufunc, dtype, n, variant, both),
                                         partial(_lane_call_errstate, "ignore"), expect=expect)
                if ufunc.__name__ in operators:
                    op = operators[ufunc.__name__]
                    yield _lane_case(f"{ufunc.__name__} as an operator {dtype} n={n}", ufunc,
                                     partial(_lane_inputs, ufunc, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM),
                                     lambda _ufunc, *inputs, op=op: _lane_operator(op, *inputs))
                yield _lane_case(f"{ufunc.__name__} {dtype} n={n} where=True", ufunc,
                                 partial(_lane_inputs, ufunc, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM),
                                 _lane_where, expect=None)
                yield _lane_case(f"{ufunc.__name__} {dtype} n={n} out=None", ufunc,
                                 partial(_lane_inputs, ufunc, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM),
                                 _lane_out_none)


def _lane_output_arguments(ufunc: np.ufunc, dtype: str, n: int, kind: str) -> tuple:
    """Build the inputs and an output of one kind.

    Args:
        ufunc: The ufunc.
        dtype: Element type of the inputs, as a spec name.
        n: Element count.
        kind: "fresh" (of the result's type), "first" (the first input itself),
            "other_type" (float64 for a float32 result, else float32),
            "overlapping" (one element after the first input, in the same
            buffer), "strided", "readonly" or "larger" (one more dimension).

    Returns:
        The inputs followed by the output.
    """
    inputs = _lane_inputs(ufunc, dtype, n, judge_cases.RANDOM, judge_cases.RANDOM)
    resolved = _lane_resolved(ufunc, inputs)
    result = resolved[-1] if resolved is not None else np.dtype(np.float64)
    if kind == "first":
        return (*inputs, inputs[0])
    if kind == "overlapping":
        buffer = np.concatenate([inputs[0], inputs[0][:1]])
        return (buffer[:n], *inputs[1:], buffer[1:].astype(result) if buffer.dtype != result else buffer[1:])
    if kind == "other_type":
        return (*inputs, np.zeros(n, np.float32 if result != np.float32 else np.float64))
    if kind == "strided":
        return (*inputs, np.zeros(2 * n, result)[::2])
    if kind == "readonly":
        out = np.zeros(n, result)
        out.flags.writeable = False
        return (*inputs, out)
    if kind == "larger":
        return (*inputs, np.zeros((2, n), result))
    return (*inputs, np.zeros(n, result))


def _lane_output_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield the calls with an output: keyword, tuple and positional, of every kind."""
    spellings = (("out=", _lane_out_keyword, False), ("out=(..,)", _lane_out_tuple, False),
                 ("positional out", _lane_out_positional, True))
    kinds = ("fresh", "first", "other_type", "overlapping", "strided", "readonly", "larger")
    for ufunc in ufuncs:
        for dtype in LANE_LAYOUT_DTYPES:
            for n in (16, 1000):
                for kind in kinds:
                    # NumPy alone gives different results from one run to the
                    # next here: after the loop raises, its buffered cast into
                    # the output copies what was left in its buffer.
                    if (kind == "other_type" and ufunc.__name__ in LANE_RAISING_INTEGER_UFUNCS
                            and np_dtype(dtype).kind in "iub"):
                        continue
                    for text, call, positional in spellings:
                        yield _lane_case(f"{ufunc.__name__} {dtype} n={n} {text} {kind}", ufunc,
                                         partial(_lane_output_arguments, ufunc, dtype, n, kind),
                                         lambda u, *a, call=call: _lane_call_errstate_out(call, u, *a),
                                         out_index=ufunc.nin, positional=positional)


def _lane_call_errstate_out(call: Callable, ufunc: np.ufunc, *arguments):
    """Make a call with an output with floating-point errors ignored, so random data does not warn."""
    with np.errstate(all="ignore"):
        return call(ufunc, *arguments)


def _lane_row_inputs(dtype: str, shape: tuple, row: tuple, row_first: bool) -> tuple:
    """Build an array and a row of it, the row first or second."""
    m = values(dtype, math.prod(shape), arg="x").reshape(shape)
    r = values(dtype, math.prod(row), arg="y").reshape(row)
    return (r, m) if row_first else (m, r)


def _lane_row_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield two-input ufuncs on an array and a row of it, the row on either side, and in place."""
    for ufunc in ufuncs:
        if ufunc.nin != 2:
            continue
        for dtype in ("f64", "f32", "i64", "bool"):
            for shape, row in LANE_ROW_SHAPES:
                for row_first in (False, True):
                    yield _lane_case(f"{ufunc.__name__} {dtype} {shape} with {row}{' first' if row_first else ''}",
                                     ufunc, partial(_lane_row_inputs, dtype, shape, row, row_first),
                                     partial(_lane_call_errstate, "ignore"))
                yield _lane_case(f"{ufunc.__name__} {dtype} {shape} with {row} in place", ufunc,
                                 partial(_lane_row_inputs, dtype, shape, row, False),
                                 lambda u, *a: _lane_call_errstate_out(_lane_in_place, u, *a), out_index=0)


def _lane_error_inputs(ufunc: np.ufunc, dtype: str, kind: str) -> tuple:
    """Build inputs that make a loop raise floating-point exceptions or a Python error.

    Args:
        ufunc: The ufunc.
        dtype: Element type as a spec name.
        kind: "specials": zeros of both signs, infinities, NaN and the largest
            numbers in both inputs; "zero_divisor": random values over zeros;
            "negative_exponent": a negative second operand for integer powers.

    Returns:
        The inputs, of 16 elements.
    """
    x = values(dtype, 16, arg="x")
    if kind == "zero_divisor":
        y = np.zeros(16, x.dtype)
    elif kind == "negative_exponent":
        y = np.full(16, -1, x.dtype) if x.dtype.kind == "i" else values(dtype, 16, arg="y")
    else:
        x = values(dtype, 16, "extremes", arg="x")
        y = values(dtype, 16, "inf_mix" if x.dtype.kind == "f" else "extremes", arg="y")
    return (x,) if ufunc.nin == 1 else (x, y)


def _lane_error_cases(ufuncs: tuple[np.ufunc, ...]) -> Iterator[Case]:
    """Yield calls whose loops raise flags or errors, under every np.errstate setting, and in place."""
    for ufunc in ufuncs:
        for dtype in ("f64", "f32", "i64", "u8"):
            for kind in ("specials", "zero_divisor", "negative_exponent"):
                for setting in LANE_ERRSTATES:
                    yield _lane_case(f"{ufunc.__name__} {dtype} {kind} errstate={setting}", ufunc,
                                     partial(_lane_error_inputs, ufunc, dtype, kind),
                                     partial(_lane_call_errstate, setting), expect=ANY)
                yield _lane_case(f"{ufunc.__name__} {dtype} {kind} in place, errstate=raise", ufunc,
                                 partial(_lane_error_inputs, ufunc, dtype, kind),
                                 lambda u, *a: _lane_errstate_in_place(u, *a), expect=ANY)


def _lane_errstate_in_place(ufunc: np.ufunc, *inputs):
    """Call `ufunc(x, y, out=x)` under np.errstate(all="raise"), and return x whatever happens."""
    with np.errstate(all="raise"):
        try:
            ufunc(*inputs, out=inputs[0])
        except FloatingPointError:
            pass
    return inputs[0]


def ufunc_cases() -> Iterator[Case]:
    """Yield the cases of the ufunc lane: elementwise ufunc calls on small arrays.

    Every hooked ufunc over every element type the lane takes and its value
    classes; arrays of two element types; numbers of every kind on either
    side; layouts, array kinds and operator spellings; outputs of every kind
    and spelling; an array and a row of it; and loops that raise, under every
    error setting. Each case states whether the lane must take it, worked out
    by _lane_takes from the design's conditions, except where the call may
    raise, when only the results are compared.
    """
    every = _lane_ufuncs()
    chosen = tuple(u for u in every if u.__name__ in LANE_LAYOUT_UFUNCS)
    yield from _lane_value_cases(every)
    yield from _lane_mixed_cases(chosen)
    yield from _lane_number_cases(chosen)
    yield from _lane_layout_cases(chosen)
    yield from _lane_output_cases(chosen)
    yield from _lane_row_cases(chosen)
    yield from _lane_error_cases(chosen)



# ------------------------------------------------------------------ gather

# The gather loop by element type, as a spec name: it moves bytes, so every
# integer and float type of a width counts under that width's loop.
_TAKE_LOOPS = {"f64": "take_64", "i64": "take_64", "u64": "take_64",
               "f32": "take_32", "i32": "take_32", "u32": "take_32"}
# Element types the gather loop leaves to NumPy: narrower ones, wider ones,
# and types of four or eight bytes that are not integers or floats.
_TAKE_DECLINED_TYPES = ("i8", "u8", "bool", "i16", "u16", "float16", "longdouble", "complex64",
                        "complex128", "datetime64[s]", "timedelta64[ms]", "object", "U2")
# Value classes of the array in the sweep over sizes: data whose bit patterns
# a loop that computed on its elements would change.
_TAKE_VALUE_CLASSES = {"f64": ("random", "nan_some"), "f32": ("random", "nan_some"), "i64": ("random", "extremes"),
                       "u64": ("random", "extremes"), "i32": ("random", "extremes"), "u32": ("random", "extremes")}
# Sizes of the sweep over values: every size of the value sweep would repeat
# what these show, a loop with no thresholds on the element count but the
# interpreter lock's.
_TAKE_SIZES = (1, 2, 3, 7, 8, 9, 16, 17, 100, 1000, 8193, 20000)
# Widths of the rows of the matrices taken by row, in elements. With 4- and
# 8-byte elements they reach every size the loop copies differently: one
# element, 8, 12, 16, 20 to 28, 32, and more than 32 bytes, rows with a
# prefetch from 65 bytes, and rows copied by memcpy from 96 when the index
# ascends.
_TAKE_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 33, 64)
# Rows of those matrices: above the size from which the loop releases the
# interpreter lock for the narrow ones, and more than the rows fetched ahead.
_TAKE_ROWS = 300
# The SALib call of the issue: a vector of 32,768 float64 taken by a table of
# 32,768 x 100 positions, `A[r]`.
_TAKE_TABLE = (32768, 100)


def _take_index(kind: str, rows: int, count: int) -> np.ndarray:
    """Build an np.intp index of positions in range.

    Args:
        kind: "random" (repeats, any order), "sorted" (the same, ascending),
            "descending", "same" (one position throughout), "ends" (the first
            and the last position in turn), or "permutation".
        rows: Number of positions to choose from, at least 1.
        count: Number of indices.

    Returns:
        A contiguous one-dimensional np.intp array.
    """
    rng = np.random.default_rng(SEED + count)
    if kind == "same":
        return np.full(count, rows // 2, np.intp)
    if kind == "ends":
        return np.where(np.arange(count) % 2 == 0, 0, rows - 1).astype(np.intp)
    if kind == "permutation":
        return rng.permutation(np.arange(count) % rows).astype(np.intp)
    index = rng.integers(0, rows, count).astype(np.intp)
    if kind == "sorted":
        index.sort()
    elif kind == "descending":
        index = np.sort(index)[::-1].copy()
    return index


# How many indices each sweep case has, as a function of the rows: as many, one,
# and more than twice as many.
_TAKE_COUNTS = (("as many", lambda rows: rows), ("one", lambda rows: 1), ("2n + 1", lambda rows: 2 * rows + 1))
# Kinds of index in the sweeps.
_TAKE_INDEX_KINDS = ("random", "sorted", "descending", "same", "ends", "permutation")


def _take_vector(dtype: str, n: int, cls: str, kind: str, count: int) -> tuple:
    """Build a one-dimensional array from a value class and an index into it."""
    return (values(dtype, n, cls), _take_index(kind, n, count))


def _take_matrix(dtype: str, rows: int, width: int, kind: str, order: str = "C") -> tuple:
    """Build a matrix of `rows` rows of `width` and an index of as many of its rows.

    Args:
        dtype: Element type, as a spec name.
        rows: Rows of the matrix.
        width: Elements of a row.
        kind: Kind of index, as for _take_index.
        order: "C" or "F", the matrix's layout.

    Returns:
        (matrix, index).
    """
    matrix = np.asarray(values(dtype, rows * width).reshape(rows, width), order=order)
    return (matrix, _take_index(kind, rows, rows))


def _take_with_bad_index(dtype: str, n: int, value: int, where: str, kind: str = "random") -> tuple:
    """Build an array and an index of it with one index out of range or negative.

    Args:
        dtype: Element type, as a spec name.
        n: Element count of the array.
        value: The index put in, such as -1 or n.
        where: "first", "middle" or "last": where it is put.
        kind: Kind of the other indices, as for _take_index.

    Returns:
        (array, index).
    """
    index = _take_index(kind, n, n)
    index[{"first": 0, "middle": n // 2, "last": n - 1}[where]] = value
    return (values(dtype, n), index)


def _take_rows_with_bad_index(rows: int, width: int, value: int, where: str, kind: str) -> tuple:
    """As _take_with_bad_index, for a float64 matrix of `rows` rows of `width`."""
    matrix, index = _take_matrix("f64", rows, width, kind)
    index[{"first": 0, "middle": rows // 2, "last": rows - 1}[where]] = value
    return (matrix, index)


def _take_typed_array(dtype: str, n: int) -> tuple:
    """Build an array of a NumPy type the loop declines, and an index of it.

    Args:
        dtype: A NumPy type name, such as "complex64" or "object".
        n: Element count.

    Returns:
        (array, index).
    """
    numbers = values("f64", n) * 100
    if dtype == "object":
        array = np.array([float(v) for v in numbers], dtype=object)
    elif dtype == "U2":
        array = np.array([str(int(v) % 100) for v in numbers], dtype="U2")
    elif dtype.startswith(("datetime64", "timedelta64")):
        array = numbers.astype(np.int64).astype(dtype)
    elif dtype in DTYPES_BY_SPEC_NAME:
        array = values(dtype, n)
    else:
        array = numbers.astype(dtype)
    return (array, _take_index("random", n, n))


# The spec names of element types, which `values` builds from the judge's classes.
DTYPES_BY_SPEC_NAME = ("i8", "u8", "bool", "i16", "u16", "i32", "u32", "i64", "u64", "f32", "f64")


def _take_index_typed(dtype: str, n: int) -> tuple:
    """Build a float64 array and an index of it held in another type: `dtype`, a NumPy type name."""
    index = _take_index("random", min(n, 100), n)
    return (values("f64", n), index.astype(dtype))


def _take_index_variant(dtype: str, n: int, variant: Variant) -> tuple:
    """Build an array of `n` elements of `dtype` and an index of it in a variant's layout or kind."""
    return (values(dtype, n), variant.build(_take_index("random", n // COLUMNS or 1, n)))


def _take_array_variant(dtype: str, n: int, variant: Variant) -> tuple:
    """Build an array in a variant's layout or kind, and an index in range for its rows and its flat elements."""
    return (_build_values(variant, dtype, n), _take_index("random", max(n // COLUMNS, 1), n))


def _take_into(a, index):
    """Run `np.take(a, index, out=o)` into an array of the right shape and type, and return `o`."""
    out = np.empty(np.shape(index), np.asarray(a).dtype)
    return np.take(a, index, out=out)


def _take_table() -> tuple:
    """Build the SALib call's vector and its table of positions."""
    rows, columns = _TAKE_TABLE
    rng = np.random.default_rng(SEED)
    return (rng.random(rows), rng.integers(0, rows, (rows, columns)))


# The ways of writing a gather, and whether the loop takes a plain call. The
# function forms reach the method through np.take's Python code, which turns
# a list into an array first, so they normalise.
_TAKE_SPELLINGS = (
    Spelling("a[idx]", lambda a, index: a[index]),
    Spelling("np.take(a, idx)", lambda a, index: np.take(a, index), normalises=True),
    Spelling("a.take(idx)", lambda a, index: a.take(index)),
    Spelling("np.take(a, idx, axis=0)", lambda a, index: np.take(a, index, axis=0), normalises=True),
    Spelling("np.take(a, indices=idx, axis=None, out=None, mode='raise')",
             lambda a, index: np.take(a, indices=index, axis=None, out=None, mode="raise"), normalises=True),
    Spelling("a.take(idx, 0, None, 'raise')", lambda a, index: a.take(index, 0, None, "raise")),
    Spelling("a[idx][:3]", lambda a, index: a[index][:3]),
)
# Spellings of a one-dimensional call that the loop must leave to NumPy.
_TAKE_NEVER = (
    Spelling("np.take(a, idx, mode='wrap')", lambda a, index: np.take(a, index, mode="wrap"), NEVER),
    Spelling("np.take(a, idx, mode='clip')", lambda a, index: np.take(a, index, mode="clip"), NEVER),
    Spelling("np.take(a, idx, mode=None)", lambda a, index: np.take(a, index, mode=None), NEVER),
    Spelling("np.take(a, idx, out=o)", _take_into, NEVER),
    Spelling("np.take(a, idx, axis=np.int64(0))", lambda a, index: np.take(a, index, axis=np.int64(0)), NEVER),
    Spelling("np.take(a, idx, axis=1)", lambda a, index: np.take(a, index, axis=1), NEVER),
    Spelling("a[idx,]", lambda a, index: a[index,], NEVER),
    Spelling("a[idx.tolist()]", lambda a, index: a[np.asarray(index).tolist()], NEVER),
    Spelling("np.take(a, idx.tolist())", lambda a, index: np.take(a, np.asarray(index).tolist()), NEVER),
)


def _take_value_cases() -> Iterator[Case]:
    """Yield every element type the loop takes, at every size of the sweep, with every kind and count of index."""
    for dtype, loop in _TAKE_LOOPS.items():
        for n in _TAKE_SIZES:
            for cls in _TAKE_VALUE_CLASSES[dtype]:
                for kind in _TAKE_INDEX_KINDS:
                    for count_label, count in _TAKE_COUNTS:
                        make = partial(_take_vector, dtype, n, cls, kind, count(n))
                        label = f"{dtype} n={n} a={cls} idx={kind}, {count_label}"
                        yield Case("take", f"a[idx] {label}", make, _TAKE_SPELLINGS[0].call, loop)
                        yield Case("take", f"np.take(a, idx) {label}", make, _TAKE_SPELLINGS[1].call, loop)


def _take_row_cases() -> Iterator[Case]:
    """Yield the rows of matrices of every width the loop copies differently, of 4- and 8-byte elements, by every spelling and kind of index."""
    rows_spellings = (
        ("m[idx]", lambda m, index: m[index], True),
        ("np.take(m, idx, axis=0)", lambda m, index: np.take(m, index, axis=0), True),
        ("m.take(idx, axis=-2)", lambda m, index: m.take(index, axis=-2), True),
        ("np.take(m, idx)", lambda m, index: np.take(m, index), True),
        ("np.take(m, idx, axis=1)", lambda m, index: np.take(m, index % m.shape[1], axis=1), False),
        ("np.take(m, idx, axis=-1)", lambda m, index: np.take(m, index % m.shape[1], axis=-1), False),
        ("m[idx, :]", lambda m, index: m[index, :], False),
        ("m[idx2d]", lambda m, index: m[index.reshape(-1, 3)] if index.size % 3 == 0 else m[index.reshape(1, -1)],
         True),
    )
    for dtype in ("f64", "f32", "i32", "u64"):
        loop = _TAKE_LOOPS[dtype]
        for width in _TAKE_WIDTHS:
            for kind in _TAKE_INDEX_KINDS:
                make = partial(_take_matrix, dtype, _TAKE_ROWS, width, kind)
                for text, call, takes in rows_spellings:
                    yield Case("take", f"{text} {dtype} {_TAKE_ROWS} x {width} idx={kind}", make, call,
                               loop if takes else None)
            fortran = partial(_take_matrix, dtype, _TAKE_ROWS, width, "random", "F")
            # A Fortran-ordered matrix of one column is C-ordered too.
            yield Case("take", f"m[idx] {dtype} {_TAKE_ROWS} x {width} Fortran order", fortran,
                       lambda m, index: m[index], loop if width == 1 else None)
    # More dimensions: a cube by its first axis, and with a two-dimensional index.
    cube = lambda: (values("f64", ORDINARY_N).reshape(CUBE_SHAPE), _take_index("random", ORDINARY_N // 20, 30))
    yield Case("take", "m[idx] f64 cube", cube, lambda m, index: m[index], "take_64")
    yield Case("take", "m[idx2d] f64 cube", cube, lambda m, index: m[index.reshape(5, 6)], "take_64")
    yield Case("take", "np.take(m, idx, axis=0) f64 cube", cube, lambda m, index: np.take(m, index, axis=0), "take_64")
    yield Case("take", "np.take(m, idx, axis=-3) f64 cube", cube, lambda m, index: np.take(m, index, axis=-3),
               "take_64")
    yield Case("take", "np.take(m, idx, axis=-2) f64 cube", cube,
               lambda m, index: np.take(m, index % 5, axis=-2), None)
    yield Case("take", "np.take(m, idx, axis=3) f64 cube", cube, lambda m, index: np.take(m, index, axis=3), None)
    # Rows of no elements, and a matrix of no rows.
    yield Case("take", "m[idx] f64 300 x 0", lambda: (np.zeros((_TAKE_ROWS, 0)), _take_index("random", _TAKE_ROWS, 10)),
               lambda m, index: m[index], None)
    yield Case("take", "m[idx] f64 0 x 2, idx of one", lambda: (np.zeros((0, COLUMNS)), np.zeros(1, np.intp)),
               lambda m, index: m[index], None)
    # The SALib call, at its size: above the lock's threshold many times over.
    yield Case("take", "A[r] f64 SALib table", _take_table, lambda a, index: a[index], "take_64")
    yield Case("take", "np.take(A, r) f64 SALib table", _take_table, lambda a, index: np.take(a, index), "take_64")


def _take_bad_index_cases() -> Iterator[Case]:
    """Yield the calls with an index NumPy wraps or rejects: none is the loop's.

    Negative indices NumPy wraps once; one at -n - 1 or below, or at n or
    above, makes it raise IndexError. Each is put first, in the middle and
    last, so that the loop meets it before it has copied anything, halfway,
    and after it has copied every other element; on wide rows, sorted, it
    meets it in the loop that calls memcpy, and otherwise among the rows it
    prefetches.
    """
    for dtype in ("f64", "f32"):
        for n in (1, 16, 1000, 20000):
            for value in dict.fromkeys((-1, -n, -n - 1, n, n + 1, 2**62, -2**63)):
                for where in ("first", "middle", "last"):
                    make = partial(_take_with_bad_index, dtype, n, value, where)
                    for spelling in _TAKE_SPELLINGS[:4]:
                        yield Case("take", f"{spelling.text} {dtype} n={n} idx {value} {where}", make,
                                   spelling.call, None)
    for width in (2, 12, 64):
        for kind in ("random", "sorted"):
            for value in (-1, _TAKE_ROWS):
                for where in ("first", "middle", "last"):
                    make = partial(_take_rows_with_bad_index, _TAKE_ROWS, width, value, where, kind)
                    yield Case("take", f"m[idx] f64 {_TAKE_ROWS} x {width} idx={kind} {value} {where}", make,
                               lambda m, index: m[index], None)
                    yield Case("take", f"np.take(m, idx, axis=0) f64 {_TAKE_ROWS} x {width} idx={kind} {value} {where}",
                               make, lambda m, index: np.take(m, index, axis=0), None)
    # An index into an empty array is out of range; an empty index is NumPy's.
    empties = (
        ("empty array, empty idx", lambda: (np.zeros(0), np.zeros(0, np.intp))),
        ("empty array, idx of one", lambda: (np.zeros(0), np.zeros(1, np.intp))),
        ("n=100, empty idx", lambda: (values("f64", 100), np.zeros(0, np.intp))),
        ("n=100, empty idx of two dimensions", lambda: (values("f64", 100), np.zeros((3, 0), np.intp))),
    )
    for text, make in empties:
        for spelling in _TAKE_SPELLINGS[:4]:
            yield Case("take", f"{spelling.text} f64 {text}", make, spelling.call, None)


def _take_layout_cases() -> Iterator[Case]:
    """Yield every layout and kind of the array and of the index, every spelling, and the types the loop declines."""
    for dtype in ("f64", "f32", "i64", "u32"):
        loop = _TAKE_LOOPS[dtype]
        for n in (0, *LAYOUT_SIZES):
            for spelling in (*_TAKE_SPELLINGS, *_TAKE_NEVER):
                for variant in variants_for(dtype, n):
                    expect = expectation(loop, spelling, variant, n)
                    # The index of an empty array is empty, and NumPy's.
                    if n == 0 and expect == loop:
                        expect = None
                    yield Case("take", f"{spelling.text} {dtype} n={n} a={variant.name}",
                               partial(_take_array_variant, dtype, n, variant), spelling.call, expect)
                if n == 0:
                    continue
                for variant in variants_for("i64", n):
                    # The index must be plain, aligned and of at least one dimension.
                    plain = variant.plain and variant.name != "misaligned"
                    if variant.name == "list" or spelling.kind == NEVER:
                        expect = None
                    elif not variant.predictable:
                        expect = ANY
                    else:
                        expect = loop if plain else None
                    yield Case("take", f"{spelling.text} {dtype} n={n} idx={variant.name}",
                               partial(_take_index_variant, dtype, n, variant), spelling.call, expect)
    for dtype in _TAKE_DECLINED_TYPES:
        # long double is a float of 8 bytes on macOS on ARM64, which the loop
        # takes, and of 16 on x86-64, which it does not.
        expect = "take_64" if dtype == "longdouble" and np.dtype(dtype).itemsize == 8 else None
        for spelling in _TAKE_SPELLINGS[:4]:
            yield Case("take", f"{spelling.text} {dtype} n=1000", partial(_take_typed_array, dtype, ORDINARY_N),
                       spelling.call, expect)
    for dtype in ("int32", "int16", "int8", "uint8", "uint32", "uint64", "longlong", "float64", "bool", "object"):
        for spelling in _TAKE_SPELLINGS[:4]:
            yield Case("take", f"{spelling.text} f64 n=1000 idx {dtype}", partial(_take_index_typed, dtype, ORDINARY_N),
                       spelling.call, None)
    # The index is the array itself, and the array a view of the index.
    own = lambda: (np.arange(ORDINARY_N, dtype=np.intp)[::-1].copy(),)
    yield Case("take", "a[a] i64", own, lambda a: a[a], "take_64")
    yield Case("take", "np.take(a, a) i64", own, lambda a: np.take(a, a), "take_64")
    yield Case("take", "a[idx] f64 view of idx", lambda: (_take_index("random", ORDINARY_N, ORDINARY_N),),
               lambda index: index.view(np.float64)[index], "take_64")


_TAA_LOOPS = {
    "f64": "take_along_axis_64", "i64": "take_along_axis_64", "u64": "take_along_axis_64",
    "f32": "take_along_axis_32", "i32": "take_along_axis_32", "u32": "take_along_axis_32",
    "u8": None, "i16": None,
}
_TAA_INDEX_DTYPES = ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64")


def _taa_make(dtype: str, a_shape: tuple[int, ...], idx_dtype: str, idx_shape: tuple[int, ...],
              axis: int | None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Build `(arr, indices)` for a valid `np.take_along_axis` case."""
    rng = np.random.default_rng(seed)
    dt = np_dtype(dtype)
    idt = np_dtype(idx_dtype)
    n = int(np.prod(a_shape))
    if np.issubdtype(dt, np.floating):
        arr = rng.standard_normal(n).astype(dt).reshape(a_shape)
    else:
        high = min(1000, int(np.iinfo(dt).max))
        arr = rng.integers(0, high, size=n, dtype=dt).reshape(a_shape)
    bound = n if axis is None else a_shape[axis]
    idx = rng.integers(0, bound, size=int(np.prod(idx_shape)), dtype=idt).reshape(idx_shape)
    return arr, idx


def _taa_call(axis, arr, idx):
    """Call `np.take_along_axis(arr, idx, axis=axis)`."""
    return np.take_along_axis(arr, idx, axis=axis)


def _taa_default(arr, idx):
    """Call `np.take_along_axis(arr, idx)` with default `axis`."""
    return np.take_along_axis(arr, idx)


def _taa_keywords(arr, idx):
    """Call `np.take_along_axis` with keyword arguments."""
    return np.take_along_axis(arr=arr, indices=idx, axis=-1)


def take_along_axis_cases() -> Iterator[Case]:
    """Yield test cases for `np.take_along_axis`."""
    for dtype, expected in _TAA_LOOPS.items():
        for idx_dtype in _TAA_INDEX_DTYPES:
            yield Case("take_along_axis", f"{dtype} idx={idx_dtype} 2D axis=-1",
                       partial(_taa_make, dtype, (17, 23), idx_dtype, (17, 31), -1, seed=1),
                       partial(_taa_call, -1), expected)
        yield Case("take_along_axis", f"{dtype} idx=i64 2D axis=0",
                   partial(_taa_make, dtype, (19, 13), "i64", (25, 13), 0, seed=2),
                   partial(_taa_call, 0), expected)
        yield Case("take_along_axis", f"{dtype} idx=u16 3D axis=1",
                   partial(_taa_make, dtype, (4, 9, 11), "u16", (4, 7, 11), 1, seed=3),
                   partial(_taa_call, 1), expected)
        yield Case("take_along_axis", f"{dtype} idx=i32 axis=None",
                   partial(_taa_make, dtype, (5, 7), "i32", (15,), None, seed=4),
                   partial(_taa_call, None), expected)
        yield Case("take_along_axis", f"{dtype} idx=u16 default axis",
                   partial(_taa_make, dtype, (7, 13), "u16", (7, 5), -1, seed=5),
                   _taa_default, expected)
        yield Case("take_along_axis", f"{dtype} keepdims (17, 1)",
                   partial(_taa_make, dtype, (17, 23), "i64", (17, 1), -1, seed=6),
                   partial(_taa_call, -1), expected)

    # CLAHE shape from skimage_pipeline.
    yield Case("take_along_axis", "CLAHE (81,256) x (81,1024) u16",
               partial(_taa_make, "i64", (81, 256), "u16", (81, 1024), -1, seed=9),
               partial(_taa_call, -1), "take_along_axis_64")
    # Keyword arguments.
    yield Case("take_along_axis", "keyword args f64 u16",
               partial(_taa_make, "f64", (11, 17), "u16", (11, 29), -1, seed=10),
               _taa_keywords, "take_along_axis_64")

    # Negative and out-of-range indices (first, middle, last) must decline to NumPy.
    for pos_name, pos in (("first", 0), ("mid", 5), ("last", 9)):
        for bad_val in (-1, 100):
            def _bad_idx(pos=pos, bad_val=bad_val):
                arr, idx = _taa_make("f64", (4, 10), "i64", (4, 10), -1, seed=12)
                idx.ravel()[pos] = bad_val
                return arr, idx
            yield Case("take_along_axis", f"bad idx {bad_val} at {pos_name}", _bad_idx, partial(_taa_call, -1), None)

    # Odd-byte offset views (taken).
    def _odd_taa():
        ab = np.zeros(4 * 8 * 8 + 1, dtype=np.uint8)
        arr = ab[1:].view(np.float64).reshape(4, 8)
        arr[:] = np.arange(32, dtype=np.float64).reshape(4, 8)
        ib = np.zeros(4 * 12 * 2 + 1, dtype=np.uint8)
        idx = ib[1:].view(np.uint16).reshape(4, 12)
        idx[:] = (np.arange(48, dtype=np.uint16) % 8).reshape(4, 12)
        return arr, idx

    yield Case("take_along_axis", "odd-byte offset f64 u16", _odd_taa, partial(_taa_call, -1), "take_along_axis_64")

    # Declined: broadcast mismatch, non-integer/bool index, Fortran order, empty, subclass, np.int64 axis.
    yield Case("take_along_axis", "broadcast mismatch declined",
               lambda: (np.zeros((4, 10), np.float64), np.zeros((1, 5), np.int64)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "bool index declined",
               lambda: (np.zeros((4, 10), np.float64), np.zeros((4, 2), np.bool_)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "float index declined",
               lambda: (np.zeros((4, 10), np.float64), np.zeros((4, 2), np.float64)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "Fortran arr declined",
               lambda: (np.asfortranarray(np.arange(40, dtype=np.float64).reshape(4, 10)),
                        np.zeros((4, 5), np.int64)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "empty arr declined",
               lambda: (np.zeros((4, 0), np.float64), np.zeros((4, 0), np.int64)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "subclass declined",
               lambda: (np.arange(40, dtype=np.float64).reshape(4, 10).view(_Subclass),
                        np.zeros((4, 5), np.int64)),
               partial(_taa_call, -1), None)
    yield Case("take_along_axis", "np.int64 axis declined",
               partial(_taa_make, "f64", (4, 10), "i64", (4, 5), 0, seed=13),
               partial(_taa_call, np.int64(0)), None)


def take_cases() -> Iterator[Case]:
    """Yield the cases of gathering by an integer index: `a[idx]`, `np.take(a, idx)` and `a.take(idx)`."""
    yield from _take_value_cases()
    yield from _take_row_cases()
    yield from _take_bad_index_cases()
    yield from _take_layout_cases()


# ------------------------------------------ nanargmax, mean, flatnonzero, ix_
#
# Calls whose cost on a short array is NumPy's Python around them, answered by
# function hooks without it (hook_function.c, "calls on short arrays").

# Element types each of the first three serves, and their neighbours, which
# stay NumPy's.
NANARGMAX_KERNELS = {"f64": "nanargmax_f64", "f32": "nanargmax_f32"}
NANARGMAX_NEIGHBOURS = ("i64", "i32")
MEAN_KERNELS = {"f64": "mean_f64", "f32": "mean_f32"}
MEAN_NEIGHBOURS = ("i64", "bool")
VAR_KERNELS = {"f64": "var_f64", "f32": "var_f32"}
STD_KERNELS = {"f64": "std_f64", "f32": "std_f32"}
FLATNONZERO_KERNELS = {"bool": "flatnonzero_bool"}
FLATNONZERO_NEIGHBOURS = ("u8", "f64", "i64")
# The shapes of more than one dimension the sweeps reshape an array of a
# multiple of four elements into: a C-ordered matrix and a cube.
SHORT_SHAPES = ((-1, 4), (-1, 2, 2))
# Small arrays at the edges of what the mean takes, as (label, values). A
# quotient below the smallest normal double from a sum that is not zero is
# NumPy's, whether or not it is exact; sums that are not finite are NumPy's.
MEAN_EDGES = (
    ("one -0.0", (-0.0,)),
    ("two -0.0", (-0.0, -0.0)),
    ("-0.0 and 0.0", (-0.0, 0.0)),
    ("the smallest subnormal", (_DBL_TRUE_MIN,)),
    ("the smallest subnormal and 0: an inexact half", (_DBL_TRUE_MIN, 0.0)),
    ("two smallest subnormals: an exact quotient", (_DBL_TRUE_MIN, _DBL_TRUE_MIN)),
    ("the smallest normal", (_DBL_MIN,)),
    ("the smallest normal and 0: a subnormal quotient", (_DBL_MIN, 0.0)),
    ("twice the smallest normal and 0", (2 * _DBL_MIN, 0.0)),
    ("the largest two: an overflow", (_DBL_MAX, _DBL_MAX)),
    ("the largest and its negative", (_DBL_MAX, -_DBL_MAX)),
    ("inf and 1", (np.inf, 1.0)),
    ("inf and -inf", (np.inf, -np.inf)),
    ("a NaN", (1.0, np.nan, 2.0)),
    ("1, 2 and 4: a quotient that rounds", (1.0, 2.0, 4.0)),
)


def _nanargmax_expect(kernel: str, x: np.ndarray) -> str | None:
    """Say whether the binding takes np.nanargmax of a plain contiguous float array.

    Args:
        kernel: The kernel row that counts the array's element type.
        x: The array.

    Returns:
        `kernel` when the array has an element and no NaN; else None.
    """
    return kernel if x.size and not np.isnan(x).any() else None


def _mean_expect(x: np.ndarray) -> str | None:
    """Say whether the binding takes np.mean of a plain C-contiguous aligned float64 array.

    Args:
        x: The array.

    Returns:
        "mean_f64" when the array has an element, its sum in NumPy's order
        is finite, and the quotient is at least the smallest normal double
        or the sum is zero; else None.
    """
    if x.size == 0:
        return None
    with np.errstate(all="ignore"):
        total = np.add.reduce(x.ravel())
        if not np.isfinite(total):
            return None
        mean = total / np.float64(x.size)
    return None if total != 0 and abs(mean) < _DBL_MIN else "mean_f64"


def _mean_errstate(setting: str, x):
    """Call `np.mean(x)` with every floating-point error set to `setting`.

    Args:
        setting: A value np.errstate takes, such as "raise" or "warn".
        x: The array.

    Returns:
        The mean.
    """
    with np.errstate(all=setting):
        return np.mean(x)


def _layout_expect(kernel: str | None, spelling: Spelling, variant: Variant, n: int, aligned_only: bool) -> str | None:
    """Say whether a function hook of this section takes a call on random values in a layout.

    As `expectation`, but a list, which these hooks never take, and for the
    mean a misaligned array, which NumPy sums in another order, are NumPy's.

    Args:
        kernel: The kernel row for the element type, or None.
        spelling: How the call is written.
        variant: How the array is laid out.
        n: Element count.
        aligned_only: Whether a misaligned array is NumPy's.

    Returns:
        The kernel row's name, None, or ANY.
    """
    if variant.name == "list" or (aligned_only and variant is _MISALIGNED):
        return None if variant.predictable else ANY
    return expectation(kernel, spelling, variant, n)


def _short_layout_cases(operation: str, kernels: dict[str, str], neighbours: tuple[str, ...],
                        spellings: tuple[Spelling, ...], aligned_only: bool = False) -> Iterator[Case]:
    """Yield every spelling on every layout at LAYOUT_SIZES and on an empty array, for an operation of this section.

    Args:
        operation: Operation name.
        kernels: Element type (spec name) -> kernel row.
        neighbours: Element types the operation has no row for.
        spellings: The ways of writing the call.
        aligned_only: Whether a misaligned array is NumPy's.

    Yields:
        The cases. Random values hold no NaN, so every taken spelling takes them.
    """
    for dtype in (*kernels, *neighbours):
        kernel = kernels.get(dtype)
        for n, spelling in itertools.product(LAYOUT_SIZES, spellings):
            for variant in variants_for(dtype, n):
                yield Case(operation, f"{spelling.text} {dtype} n={n} layout={variant.name}",
                           partial(_built, dtype, n, variant), spelling.call,
                           _layout_expect(kernel, spelling, variant, n, aligned_only))
        for spelling in spellings:
            yield Case(operation, f"{spelling.text} {dtype} n=0", partial(_built, dtype, 0, CONTIGUOUS),
                       spelling.call, None)


def _shaped(maker: Callable[[], np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """Build an array with a maker and reshape it, C-ordered.

    Args:
        maker: Builds a one-dimensional array.
        shape: The new shape, with -1 for the length NumPy works out.

    Returns:
        The reshaped array, its own copy.
    """
    return maker().reshape(shape).copy()


def nanargmax_cases() -> Iterator[Case]:
    """Yield the cases of `np.nanargmax`.

    The function hook takes a contiguous float32 or float64 array of any
    shape with at least one element, with axis absent or None (0 or -1 for
    one dimension), out absent or None and keepdims unset or False, when the
    argmax kernel's answer is not a NaN: when the array holds none. Every
    other call is NumPy's.
    """
    for dtype, kernel in NANARGMAX_KERNELS.items():
        for n, _, label, maker in value_arrays(dtype):
            yield Case("nanargmax", f"np.nanargmax(x) {dtype} {label}", partial(_made, maker), np.nanargmax,
                       _nanargmax_expect(kernel, maker()))
            if n % 4 == 0:
                for shape in SHORT_SHAPES:
                    shaped = partial(_shaped, maker, shape)
                    yield Case("nanargmax", f"np.nanargmax(x) {dtype} shape {shape} {label}",
                               partial(_made, shaped), np.nanargmax, _nanargmax_expect(kernel, shaped()))
        for n in (1, 2, 16, 1000, 100003):
            yield Case("nanargmax", f"np.nanargmax(x) {dtype} n={n} x=signalling and negative NaNs",
                       partial(_made, partial(unusual_nans, dtype, n)), np.nanargmax, None)
    spellings = (
        Spelling("np.nanargmax(x)", np.nanargmax),
        Spelling("np.nanargmax(a=x)", lambda x: np.nanargmax(a=x)),
        Spelling("np.nanargmax(x, None)", lambda x: np.nanargmax(x, None)),
        Spelling("np.nanargmax(x, axis=None)", lambda x: np.nanargmax(x, axis=None)),
        Spelling("np.nanargmax(x, axis=0)", lambda x: np.nanargmax(x, axis=0), any_shape=False),
        Spelling("np.nanargmax(x, axis=-1)", lambda x: np.nanargmax(x, axis=-1), any_shape=False),
        Spelling("np.nanargmax(x, None, None)", lambda x: np.nanargmax(x, None, None)),
        Spelling("np.nanargmax(x, keepdims=False)", lambda x: np.nanargmax(x, keepdims=False)),
        Spelling("np.nanargmax(x, keepdims=True)", lambda x: np.nanargmax(x, keepdims=True), NEVER),
        Spelling("np.nanargmax(x, axis=np.int64(0))", lambda x: np.nanargmax(x, axis=np.int64(0)), NEVER),
        Spelling("np.nanargmax(x, out=o)", lambda x: np.nanargmax(x, out=np.empty((), np.intp)), NEVER),
        Spelling("np.nanargmax(x, bogus=1)", lambda x: np.nanargmax(x, bogus=1), NEVER),
        Spelling("np.nanargmin(x)", np.nanargmin, NEVER),
    )
    yield from _short_layout_cases("nanargmax", NANARGMAX_KERNELS, NANARGMAX_NEIGHBOURS, spellings)


def mean_cases() -> Iterator[Case]:
    """Yield the cases of `np.mean`.

    The function hook takes an aligned C-contiguous float64 array of any
    shape with at least one element, with axis absent or None (0 or -1 for
    one dimension), dtype and out absent or None, keepdims unset or False and
    where unset, when the sum is finite and the quotient cannot underflow
    (_mean_expect). Every other call is NumPy's.
    """
    for n, _, label, maker in value_arrays("f64"):
        yield Case("mean", f"np.mean(x) f64 {label}", partial(_made, maker), np.mean, _mean_expect(maker()))
        if n % 4 == 0:
            for shape in SHORT_SHAPES:
                shaped = partial(_shaped, maker, shape)
                yield Case("mean", f"np.mean(x) f64 shape {shape} {label}", partial(_made, shaped), np.mean,
                           _mean_expect(shaped()))
    for n in (1, 2, 16, 1000, 100003):
        yield Case("mean", f"np.mean(x) f64 n={n} x=signalling and negative NaNs",
                   partial(_made, partial(unusual_nans, "f64", n)), np.mean, None)
    for label, numbers in MEAN_EDGES:
        x = np.array(numbers, np.float64)
        expect = _mean_expect(x)
        yield Case("mean", f"np.mean(x) f64 {label}", partial(_made, x.copy), np.mean, expect)
        for setting in ("raise", "warn", "ignore"):
            yield Case("mean", f"np.errstate(all={setting!r}) np.mean(x) f64 {label}", partial(_made, x.copy),
                       partial(_mean_errstate, setting), expect)
    spellings = (
        Spelling("np.mean(x)", np.mean),
        Spelling("np.mean(a=x)", lambda x: np.mean(a=x)),
        Spelling("np.mean(x, None)", lambda x: np.mean(x, None)),
        Spelling("np.mean(x, axis=None)", lambda x: np.mean(x, axis=None)),
        Spelling("np.mean(x, axis=0)", lambda x: np.mean(x, axis=0), any_shape=False),
        Spelling("np.mean(x, axis=-1)", lambda x: np.mean(x, axis=-1), any_shape=False),
        Spelling("np.mean(x, None, None, None)", lambda x: np.mean(x, None, None, None)),
        Spelling("np.mean(x, keepdims=False)", lambda x: np.mean(x, keepdims=False)),
        Spelling("np.mean(x, keepdims=True)", lambda x: np.mean(x, keepdims=True)),
        Spelling("np.mean(x, dtype=np.float64)", lambda x: np.mean(x, dtype=np.float64), NEVER),
        Spelling("np.mean(x, out=o)", lambda x: np.mean(x, out=np.empty((), np.float64)), NEVER),
        Spelling("np.mean(x, where=True)", lambda x: np.mean(x, where=True), NEVER),
        Spelling("np.mean(x, axis=(0,))", lambda x: np.mean(x, axis=(0,)), any_shape=False),
        Spelling("np.mean(x, bogus=1)", lambda x: np.mean(x, bogus=1), NEVER),
        Spelling("x.mean()", lambda x: x.mean()),
        Spelling("x.mean(axis=None, keepdims=True)", lambda x: x.mean(axis=None, keepdims=True)),
        Spelling("np.average(x)", np.average, ANY),
    )
    for case in _short_layout_cases("mean", MEAN_KERNELS, MEAN_NEIGHBOURS, spellings, aligned_only=True):
        if case.expect is None and (" f64 " in case.label or " f32 " in case.label):
            dtype = "f64" if " f64 " in case.label else "f32"
            if "np.average" in case.label and ("layout=list" in case.label or "layout=zero_d" in case.label):
                case = replace(case, expect=ANY)
            elif "layout=zero_d" in case.label and "axis=0" not in case.label and "axis=-1" not in case.label \
               and "axis=(0,)" not in case.label and "dtype=" not in case.label and " out=" not in case.label \
               and "where=" not in case.label and "bogus=" not in case.label and "np.average" not in case.label:
                case = replace(case, expect=MEAN_KERNELS[dtype])
            elif "layout=rows" in case.label and ("axis=0" in case.label or "axis=-1" in case.label or "axis=(0,)" in case.label):
                case = replace(case, expect=MEAN_KERNELS[dtype])
        yield case
    yield from _axis_extra_cases("mean")


# Shapes and axes exercised by the general axis-reduction sweeps for sum, mean,
# var, and std (widths <= 7, widths >= 8, axis=0, middle axes, contiguous
# tuple axes, and empty shapes).
AXIS_REDUCE_SHAPES_AXES: tuple[tuple[tuple[int, ...], object, bool], ...] = (
    ((9, 1), 0, True),
    ((9, 5), 0, True),
    ((16, 19), 0, True),
    ((16, 19), -1, True),
    ((16, 128), -1, True),
    ((16, 129), -1, True),
    ((16, 257), -1, True),
    ((100, 12), 0, True),
    ((4, 5, 7), 1, True),
    ((4, 5, 7), (0, 1), True),
    ((4, 5, 7), (1, 2), True),
    ((4, 5, 7), (0, 2), False),
    ((4, 5, 7), (), False),
    ((2, 3, 4, 5), (1, 2), True),
    ((0, 5), 1, True),
    ((5, 0), 0, True),
)


def _axis_reduce_expect(op: str, dtype: str, x: np.ndarray, axis: object, ddof: int = 0) -> str | None:
    """Predict whether the binding takes a general axis reduction on `x`.

    Args:
        op: One of "sum", "mean", "var", "std".
        dtype: "f64" or "f32".
        x: Input array.
        axis: Single int, tuple of ints, or None.
        ddof: Degrees of freedom for var/std.

    Returns:
        Expected counter name, or None when NumPy must handle the call.
    """
    table = {"sum": SUM_ROWS_LOOPS, "mean": MEAN_KERNELS, "var": VAR_KERNELS, "std": STD_KERNELS}
    if op == "sum":
        if axis == () or axis == (0, 2):
            return None
        with np.errstate(all="raise"):
            try:
                res = np.sum(x, axis=axis)
            except FloatingPointError:
                return None
        if np.any(~np.isfinite(res)):
            return None
        return table[op][dtype]
    if axis == () or axis == (0, 2):
        return None
    axes = (axis,) if isinstance(axis, int) else tuple(axis) if isinstance(axis, tuple) else tuple(range(x.ndim))
    mid = math.prod(x.shape[a] for a in axes)
    if mid < 1 or (op in ("var", "std") and (ddof < 0 or ddof >= mid)):
        return None
    if x.size == 0:
        return table[op][dtype]
    min_normal = _DBL_MIN if dtype == "f64" else np.finfo(np.float32).tiny
    with np.errstate(all="raise"):
        try:
            s = np.sum(x, axis=axis)
            if np.any(~np.isfinite(s)):
                return None
            m = s / np.float64(mid)
            if np.any((s != 0) & (np.abs(m.astype(x.dtype)) < min_normal)):
                return None
            if op in ("var", "std"):
                m_kd = np.mean(x, axis=axis, keepdims=True)
                ss = np.sum((x - m_kd) ** 2, axis=axis)
                if np.any(~np.isfinite(ss)):
                    return None
                v = ss / np.float64(mid - ddof)
                if np.any((ss != 0) & (np.abs(v.astype(x.dtype)) < min_normal)):
                    return None
        except FloatingPointError:
            return None
    return table[op][dtype]


def _axis_reduce_mixed(dtype: str, shape: tuple[int, ...], seed: int = 19) -> np.ndarray:
    """Build a C-ordered array of mixed magnitudes for axis-reduction checks.

    Args:
        dtype: "f64" or "f32".
        shape: Target shape.
        seed: Generator seed.

    Returns:
        Array of random normals scaled by powers of two in [-10, 10].
    """
    if 0 in shape:
        return np.empty(shape, np_dtype(dtype))
    rng = np.random.default_rng(seed)
    scale = np.exp2(rng.integers(-10, 10, size=shape))
    return (rng.standard_normal(shape) * scale).astype(np_dtype(dtype))


def _var_std_cases(op: str, kernels: dict[str, str]) -> Iterator[Case]:
    """Yield delivery check cases for `np.var`/`x.var` or `np.std`/`x.std`.

    Args:
        op: "var" or "std".
        kernels: Mapping from spec dtype name to counter name.
    """
    fn = getattr(np, op)
    for dtype, kernel in kernels.items():
        for shape, axis, takes_axis in AXIS_REDUCE_SHAPES_AXES:
            maker = partial(_axis_reduce_mixed, dtype, shape)
            x = maker()
            for keepdims in (False, True):
                ddofs = (0, 1) if op in ("var", "std") else (0,)
                for ddof in ddofs:
                    expect = _axis_reduce_expect(op, dtype, x, axis, ddof) if takes_axis else None
                    yield Case(op, f"np.{op} {dtype} shape={shape} axis={axis} ddof={ddof} kd={keepdims}",
                               partial(_made, maker),
                               lambda a, ax=axis, d=ddof, kd=keepdims: fn(a, axis=ax, ddof=d, keepdims=kd),
                               expect)
                    yield Case(op, f"x.{op} {dtype} shape={shape} axis={axis} ddof={ddof} kd={keepdims}",
                               partial(_made, maker),
                               lambda a, ax=axis, d=ddof, kd=keepdims: getattr(a, op)(axis=ax, ddof=d, keepdims=kd),
                               expect)
        # Whole-array, ddof edge cases, declined kwargs, non-finite values, and errstate.
        base = partial(_axis_reduce_mixed, dtype, (13, 17))
        yield Case(op, f"np.{op}(x) {dtype} whole", partial(_made, base), fn, kernel)
        yield Case(op, f"x.{op}() {dtype} whole", partial(_made, base), lambda a: getattr(a, op)(), kernel)
        yield Case(op, f"np.{op}(x, ddof=1) {dtype}", partial(_made, base), lambda a: fn(a, ddof=1), kernel)
        yield Case(op, f"np.{op}(x, ddof=-1) {dtype}", partial(_made, base), lambda a: fn(a, ddof=-1), None)
        yield Case(op, f"np.{op}(x, ddof=True) {dtype}", partial(_made, base), lambda a: fn(a, ddof=True), None)
        yield Case(op, f"np.{op}(x, ddof=1.0) {dtype}", partial(_made, base), lambda a: fn(a, ddof=1.0), None)
        yield Case(op, f"np.{op}(x, ddof=221) {dtype}", partial(_made, base), lambda a: fn(a, ddof=221), None)
        yield Case(op, f"np.{op}(x, dtype=x.dtype) {dtype}", partial(_made, base),
                   lambda a: fn(a, dtype=a.dtype), None)
        yield Case(op, f"np.{op}(x, out=o) {dtype}", partial(_made, base),
                   lambda a: fn(a, out=np.empty((), a.dtype)), None)
        yield Case(op, f"np.{op}(x, where=True) {dtype}", partial(_made, base),
                   lambda a: fn(a, where=True), None)
        yield Case(op, f"np.{op}(x, mean=0.0) {dtype}", partial(_made, base),
                   lambda a: fn(a, mean=0.0), None)
        yield Case(op, f"np.{op}(x, correction=1) {dtype}", partial(_made, base),
                   lambda a: fn(a, correction=1), None)
        yield Case(op, f"np.{op}(x) {dtype} misaligned", partial(_made, lambda b=base: _misaligned_matrix(b())),
                   fn, None)
        yield Case(op, f"np.{op}(x) {dtype} fortran", partial(_made, lambda b=base: np.asfortranarray(b())),
                   fn, None)
        yield Case(op, f"np.{op}(x, axis=0) {dtype} nan",
                   partial(_made, lambda dt=dtype: np.array([[1.0, np.nan], [2.0, 3.0]], np_dtype(dt))),
                   lambda a: fn(a, axis=0), None)
        yield Case(op, f"np.{op}(x, axis=0) {dtype} inf",
                   partial(_made, lambda dt=dtype: np.array([[1.0, np.inf], [2.0, 3.0]], np_dtype(dt))),
                   lambda a: fn(a, axis=0), None)
        yield Case(op, f"np.{op}(x, axis=0) {dtype} empty slice",
                   partial(_made, lambda dt=dtype: np.empty((0, 4), np_dtype(dt))),
                   lambda a: fn(a, axis=0), None)
        for setting in ("raise", "warn", "ignore"):
            yield Case(op, f"np.errstate(all={setting!r}) np.{op}(x, axis=0) {dtype}",
                       partial(_made, base),
                       lambda a, s=setting: _call_with_errstate(s, fn, a, axis=0), kernel)
    for other in ("i64", "bool"):
        yield Case(op, f"np.{op}(x) {other}", partial(_made, lambda dt=other: np.ones((4, 5), np_dtype(dt))),
                   fn, None)


def _call_with_errstate(setting: str, fn: Callable, *args, **kwargs):
    """Call `fn(*args, **kwargs)` inside `np.errstate(all=setting)`."""
    with np.errstate(all=setting):
        return fn(*args, **kwargs)


def var_cases() -> Iterator[Case]:
    """Yield delivery check cases for `np.var` and `x.var`."""
    yield from _var_std_cases("var", VAR_KERNELS)


def std_cases() -> Iterator[Case]:
    """Yield delivery check cases for `np.std` and `x.std`."""
    yield from _var_std_cases("std", STD_KERNELS)


def _axis_extra_cases(op: str) -> Iterator[Case]:
    """Yield general axis cases for `sum` or `mean` covering widths > 7, axis=0, tuples, and keepdims."""
    kernels = SUM_ROWS_LOOPS if op == "sum" else MEAN_KERNELS
    fn = getattr(np, op)
    for dtype in kernels:
        for shape, axis, takes_axis in AXIS_REDUCE_SHAPES_AXES:
            maker = partial(_axis_reduce_mixed, dtype, shape)
            x = maker()
            for keepdims in (False, True):
                expect = _axis_reduce_expect(op, dtype, x, axis) if takes_axis else None
                yield Case(op, f"np.{op} {dtype} shape={shape} axis={axis} kd={keepdims}",
                           partial(_made, maker),
                           lambda a, f=fn, ax=axis, kd=keepdims: f(a, axis=ax, keepdims=kd),
                           expect)
                yield Case(op, f"x.{op} {dtype} shape={shape} axis={axis} kd={keepdims}",
                           partial(_made, maker),
                           lambda a, o=op, ax=axis, kd=keepdims: getattr(a, o)(axis=ax, keepdims=kd),
                           expect)


def flatnonzero_cases() -> Iterator[Case]:
    """Yield the cases of `np.flatnonzero`.

    The function hook takes a C-contiguous boolean array of any shape, the
    empty one included, whose bytes are all 0 or 1. Every other call is
    NumPy's, which ravels it and calls its nonzero method.
    """
    for n, _, label, maker in value_arrays("bool"):
        yield Case("flatnonzero", f"np.flatnonzero(m) bool {label}", partial(_made, maker), np.flatnonzero,
                   "flatnonzero_bool")
        if n % 4 == 0:
            for shape in SHORT_SHAPES:
                yield Case("flatnonzero", f"np.flatnonzero(m) bool shape {shape} {label}",
                           partial(_made, partial(_shaped, maker, shape)), np.flatnonzero, "flatnonzero_bool")
    for n in LAYOUT_SIZES:
        for byte in BAD_MASK_BYTES:
            yield Case("flatnonzero", f"np.flatnonzero(m) n={n} mask bytes are {byte}",
                       lambda n=n, byte=byte: (_bad_mask(n, byte),), np.flatnonzero, ANY)
    spellings = (
        Spelling("np.flatnonzero(m)", np.flatnonzero),
        Spelling("np.flatnonzero(a=m)", lambda m: np.flatnonzero(a=m), NEVER),
        Spelling("np.nonzero(np.ravel(m))[0]", lambda m: np.nonzero(np.ravel(m))[0], NEVER),
    )
    for case in _short_layout_cases("flatnonzero", FLATNONZERO_KERNELS, FLATNONZERO_NEIGHBOURS, spellings):
        # The empty mask is taken: the binding's nonzero answers it.
        empty = case.label == "np.flatnonzero(m) bool n=0"
        yield replace(case, expect="flatnonzero_bool") if empty else case


def _ix_seen(*sequences) -> tuple:
    """Call `np.ix_` and return what a caller could see of its arrays.

    `describe` compares an array's type, element type, shape, a few flags and
    bytes; a caller can also see its strides, whether it owns its data and
    whether it is a view, and index with the mesh.

    Args:
        *sequences: The arguments of np.ix_.

    Returns:
        The mesh, each array's strides, whether each owns its data and
        whether each has a base.
    """
    mesh = np.ix_(*sequences)
    return mesh, [a.strides for a in mesh], [a.flags.owndata for a in mesh], [a.base is None for a in mesh]


def _ix_indexed(a: np.ndarray, *sequences) -> np.ndarray:
    """Return `a[np.ix_(*sequences)]`, the call ix_ is made for."""
    return a[np.ix_(*sequences)]


def _ix_arguments(*makers: Callable[[], object]) -> tuple:
    """Build the arguments of an ix_ case, each afresh.

    Args:
        *makers: Each builds one argument.

    Returns:
        The arguments.
    """
    return tuple(make() for make in makers)


class _ListSubclass(list):
    """A do-nothing subclass of list. The binding must leave it to NumPy."""


# The arguments of the ix_ cases, as (label, makers, whether the binding takes
# the call). Lists and tuples of Python ints that fit int64, empty ones, and
# one-dimensional integer arrays of any layout are taken; masks, other
# element types, nested sequences, NumPy integers, ints beyond int64 and
# subclasses are NumPy's.
IX_ARGUMENTS: tuple[tuple[str, tuple[Callable[[], object], ...], bool], ...] = (
    ("a list of 17 and a list of 11", (lambda: list(range(17)), lambda: list(range(11))), True),
    ("one list", (lambda: [3, 1, 2],), True),
    ("lists out of order with repeats and negatives", (lambda: [5, -1, 5, 0], lambda: [-3, 2]), True),
    ("three lists", (lambda: [0, 1], lambda: [2], lambda: [4, 3, 2]), True),
    ("a tuple and a list", (lambda: (1, 2, 3), lambda: [0]), True),
    ("an empty list", (lambda: [], lambda: [1, 2]), True),
    ("an empty tuple alone", (lambda: (),), True),
    ("the extremes of int64", (lambda: [-2**63, 2**63 - 1], lambda: [0]), True),
    ("an int64 array and a list", (lambda: np.arange(4), lambda: [1, 0]), True),
    ("an int32 array and a uint8 array", (lambda: np.arange(3, dtype=np.int32), lambda: np.arange(2, dtype=np.uint8)),
     True),
    ("a strided int64 array", (lambda: np.arange(10)[::3], lambda: [1]), True),
    ("a reversed int64 array", (lambda: np.arange(5)[::-1], lambda: [1]), True),
    ("a readonly int64 array", (lambda: _readonly(np.arange(5)), lambda: [1]), True),
    ("a byteswapped int64 array", (lambda: _byteswapped(np.arange(5)), lambda: [1]), True),
    ("an empty int64 array", (lambda: np.arange(0), lambda: [1]), True),
    ("32 lists", tuple((lambda k=k: [k]) for k in range(32)), True),
    ("64 lists", tuple((lambda k=k: [k, k + 1]) for k in range(64)), True),
    ("65 lists", tuple((lambda k=k: [k]) for k in range(65)), False),
    ("no argument", (), False),
    ("a list of bools", (lambda: [True, False, True], lambda: [1]), False),
    ("a bool array", (lambda: np.array([True, False, True]), lambda: [1]), False),
    ("ints and a bool", (lambda: [1, True], lambda: [1]), False),
    ("a list of floats", (lambda: [1.0, 2.0], lambda: [1]), False),
    ("a float64 array", (lambda: np.arange(3.0), lambda: [1]), False),
    ("a list of np.int64", (lambda: [np.int64(1), np.int64(2)], lambda: [1]), False),
    ("2**63 in a list", (lambda: [2**63, 1], lambda: [0]), False),
    ("-2**63 - 1 in a list", (lambda: [-2**63 - 1], lambda: [0]), False),
    ("2**64 in a list", (lambda: [2**64], lambda: [0]), False),
    ("a nested list", (lambda: [[1, 2], [3, 4]], lambda: [0]), False),
    ("a matrix", (lambda: np.arange(4).reshape(2, 2), lambda: [0]), False),
    ("a zero-dimensional array", (lambda: np.array(3), lambda: [0]), False),
    ("a range", (lambda: range(3), lambda: [0]), False),
    ("a list subclass", (lambda: _ListSubclass([1, 2]), lambda: [0]), False),
    ("an ndarray subclass", (lambda: np.arange(3).view(_Subclass), lambda: [0]), False),
    ("a string", (lambda: "ab", lambda: [0]), False),
)


def ix_cases() -> Iterator[Case]:
    """Yield the cases of `np.ix_`, alone and indexing a matrix, as IX_ARGUMENTS says."""
    for label, makers, taken in IX_ARGUMENTS:
        make = partial(_ix_arguments, *makers)
        yield Case("ix_", f"np.ix_ of {label}", make, _ix_seen, "ix_i64" if taken else None)
    matrix = partial(np.arange, 17 * 11 * 1.0)
    yield Case("ix_", "a[np.ix_(rows, cols)] of a 17 x 11 matrix",
               partial(_ix_arguments, lambda: matrix().reshape(17, 11), lambda: [16, 0, 3], lambda: [10, 2]),
               _ix_indexed, "ix_i64")
    yield Case("ix_", "np.ix_(rows, cols=...) by keyword",
               partial(_ix_arguments, lambda: [1, 2]), lambda r: np.ix_(r, cols=[1]), None)


# Fewest elements for which `rng.standard_normal`, `rng.normal`, `rng.uniform`,
# `rng.standard_exponential`, `rng.exponential`, and `rng.random` take their fused
# 4-way PCG64 loops (hook_random.c).
STANDARD_NORMAL_MIN_N = 256
NORMAL_MIN_N = 256
UNIFORM_MIN_N = 256
STANDARD_EXPONENTIAL_MIN_N = 256
EXPONENTIAL_MIN_N = 256
RANDOM_MIN_N = 256
# Sizes checked for each hooked `Generator` method, straddling the minimum
# thresholds and vector/tail boundaries.
_RANDOM_SIZES = (1, 16, 255, 256, 257, 258, 259, 511, 512, 513, 1024, 10_000, 100_000)
# Fewest PCG64 words, one per float64 and one per two float32, for which
# `rng.random` and `rng.uniform` use several threads under `install(threads=N)`
# (binding.h), and the draws checked around it. Under `--threads N` they are cut.
RANDOM_PAR_MIN_WORDS = 262_144
_RANDOM_PAR_WORDS = (RANDOM_PAR_MIN_WORDS - 1, RANDOM_PAR_MIN_WORDS, 2 * RANDOM_PAR_MIN_WORDS + 3)
# FMA-sensitive `(loc, scale)` pair for checking `Generator.normal` rounding parity.
_NORMAL_FMA_LOC = 3.141592653589793
_NORMAL_FMA_SCALE = 2.718281828459045
# FMA-sensitive `(low, high)` pair for checking `Generator.uniform` rounding parity.
_UNIFORM_FMA_LOW = -2.718281828459045
_UNIFORM_FMA_HIGH = 3.141592653589793
# Scale for checking `Generator.exponential`: its products round.
_EXPONENTIAL_SCALE = 2.718281828459045
# Fewest elements `rng.integers` takes: any draw that is not empty (hook_random.c).
INTEGERS_MIN_N = 1
# Sizes checked for `rng.integers`, around the elements one step of its loops
# makes: 4, 8, 16, 32 or 256.
_INTEGERS_SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35, 36, 63, 64, 65, 255, 256, 257, 287, 288, 289,
                   1000, 10_000, 100_000)
# The element types `rng.integers` draws, by the name of their kernel.
_INTEGERS_KERNELS = {
    "integers_i64": np.int64, "integers_i32": np.int32, "integers_i16": np.int16, "integers_i8": np.int8,
    "integers_u64": np.uint64, "integers_u32": np.uint32, "integers_u16": np.uint16, "integers_u8": np.uint8,
    "integers_bool": np.bool_,
}
# The half word cached before a draw of `rng.integers` that starts from one.
_CACHED_UINTEGER = 0xDEADBEEF
# Fewest elements for which the legacy `np.random.random_sample` and
# `np.random.standard_normal` take their MT19937 loops (hook_random.c). `rand` and
# `randn` call them.
LEGACY_RANDOM_SAMPLE_MIN_N = 256
LEGACY_STANDARD_NORMAL_MIN_N = 256
# Sizes checked for them: around the minimum, and around the 312 doubles, or about
# 245 normal values, that one block of the state gives.
_LEGACY_SIZES = (1, 16, 255, 256, 257, 311, 312, 313, 314, 489, 490, 491, 623, 624, 625, 1000, 10_001, 100_000)


class _GeneratorSubclass(np.random.Generator):
    """A Generator subclass, which the random hook must leave to NumPy."""


class _IntSubclass(int):
    """An int subclass, which the hook of `integers` does not read as a bound."""


class _PCG64Subclass(np.random.PCG64):
    """A PCG64 subclass, which the random hook must leave to NumPy."""


class _RandomStateSubclass(np.random.RandomState):
    """A RandomState subclass, which the legacy random hooks must leave to NumPy."""


class _MT19937Subclass(np.random.MT19937):
    """An MT19937 subclass, which the legacy random hooks must leave to NumPy."""


def _random_with_state(seed: int, call: Callable[[np.random.Generator], object],
                       prefix_uint32: bool = False) -> tuple:
    """Run `call` on a fresh PCG64 Generator and capture its result and post-call state.

    Args:
        seed: Seed for `np.random.default_rng`.
        call: Callable taking the Generator and returning the draw result.
        prefix_uint32: When True, draw a `uint32` first so `has_uint32` is 1.

    Returns:
        (result, bit_generator.state dict, trailing normal(16), trailing uint32(16)).
    """
    rng = np.random.default_rng(seed)
    if prefix_uint32:
        rng.integers(0, 1000, size=1, dtype=np.uint32)
    result = call(rng)
    state = rng.bit_generator.state
    tail_f64 = rng.standard_normal(16)
    tail_u32 = rng.integers(0, 1000, size=16, dtype=np.uint32)
    return result, state, tail_f64, tail_u32


def standard_normal_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.standard_normal`."""
    for n in _RANDOM_SIZES:
        taken = "standard_normal_f64" if n >= STANDARD_NORMAL_MIN_N else None
        yield Case("standard_normal", f"rng.standard_normal({n})",
                   lambda: (None,), lambda _, n=n: _random_with_state(SEED + n, lambda r: r.standard_normal(n)), taken)
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case("standard_normal", f"rng.standard_normal({label})",
                   lambda: (None,), lambda _, s=shape: _random_with_state(SEED + sum(s), lambda r: r.standard_normal(s)),
                   "standard_normal_f64")
    for label, dt in (("np.float64", np.float64), ("float", float), ("'float64'", "float64"),
                      ("'f8'", "f8"), ("'d'", "d"), ("np.dtype('float64')", np.dtype("float64")),
                      ("np.dtype('<f8')", np.dtype("<f8"))):
        yield Case("standard_normal", f"rng.standard_normal(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 7, lambda r: r.standard_normal(500, dtype=dt)),
                   "standard_normal_f64")
    yield Case("standard_normal", "rng.standard_normal(size=(20, 20))",
               lambda: (None,), lambda _: _random_with_state(SEED + 11, lambda r: r.standard_normal(size=(20, 20))),
               "standard_normal_f64")
    yield Case("standard_normal", "rng.standard_normal(out=c_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 13, lambda r: r.standard_normal(out=np.empty((20, 20)))),
               "standard_normal_f64")
    yield Case("standard_normal", "rng.standard_normal(out=f_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 14, lambda r: r.standard_normal(out=np.empty((16, 20), order="F"))),
               "standard_normal_f64")
    yield Case("standard_normal", "rng.standard_normal(size=(20, 20), out=buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 15, lambda r: r.standard_normal(size=(20, 20), out=np.empty((20, 20)))),
               "standard_normal_f64")
    yield Case("standard_normal", "unbound Generator.standard_normal(rng, 500)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 17, lambda r: np.random.Generator.standard_normal(r, 500)),
               "standard_normal_f64")
    yield Case("standard_normal", "star-args and kwargs",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 19, lambda r: r.standard_normal(*(500,), **{"dtype": np.float64})),
               "standard_normal_f64")
    yield Case("standard_normal", "functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 23, lambda r: partial(r.standard_normal, dtype=np.float64)(500)),
               "standard_normal_f64")
    yield Case("standard_normal", "with cached uint32 preserved",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 29, lambda r: r.standard_normal(512), prefix_uint32=True),
               "standard_normal_f64")
    # Chained mixed-size calls crossing rejection and tail paths.
    yield Case("standard_normal", "chained mixed sizes (tail + multi-seed)",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.standard_normal(k) for k in (256, 3, 513, 1, 2048)])
                   for s in (0, 1, 2, 42)
               ),
               "standard_normal_f64")
    # Float32 cases.
    for n in _RANDOM_SIZES:
        taken = "standard_normal_f32" if n >= STANDARD_NORMAL_MIN_N else None
        yield Case("standard_normal", f"rng.standard_normal({n}, dtype=np.float32)",
                   lambda: (None,),
                   lambda _, n=n: _random_with_state(SEED + 100 + n, lambda r: r.standard_normal(n, dtype=np.float32)),
                   taken)
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case("standard_normal", f"rng.standard_normal({label}, dtype=np.float32)",
                   lambda: (None,),
                   lambda _, s=shape: _random_with_state(SEED + 100 + sum(s), lambda r: r.standard_normal(s, dtype=np.float32)),
                   "standard_normal_f32")
    for label, dt in (("np.float32", np.float32), ("'float32'", "float32"),
                      ("'f4'", "f4"), ("'f'", "f"), ("np.dtype('float32')", np.dtype("float32")),
                      ("np.dtype('<f4')", np.dtype("<f4"))):
        yield Case("standard_normal", f"rng.standard_normal(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 107, lambda r: r.standard_normal(500, dtype=dt)),
                   "standard_normal_f32")
    yield Case("standard_normal", "rng.standard_normal(dtype=np.float32, out=c_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 113, lambda r: r.standard_normal(dtype=np.float32, out=np.empty((20, 20), dtype=np.float32))),
               "standard_normal_f32")
    yield Case("standard_normal", "rng.standard_normal(dtype=np.float32, out=f_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 114, lambda r: r.standard_normal(dtype=np.float32, out=np.empty((16, 20), dtype=np.float32, order="F"))),
               "standard_normal_f32")
    yield Case("standard_normal", "rng.standard_normal(size=(20, 20), dtype=np.float32, out=buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 115, lambda r: r.standard_normal(size=(20, 20), dtype=np.float32, out=np.empty((20, 20), dtype=np.float32))),
               "standard_normal_f32")
    for n in (256, 257, 511, 512, 1024):
        yield Case("standard_normal", f"rng.standard_normal({n}, dtype=np.float32) with prefix uint32",
                   lambda: (None,),
                   lambda _, n=n: _random_with_state(SEED + 129 + n, lambda r: r.standard_normal(n, dtype=np.float32),
                                                     prefix_uint32=True),
                   "standard_normal_f32")
    yield Case("standard_normal", "unbound Generator.standard_normal(rng, 500, np.float32)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 117, lambda r: np.random.Generator.standard_normal(r, 500, np.float32)),
               "standard_normal_f32")
    yield Case("standard_normal", "float32 star-args and kwargs",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 119, lambda r: r.standard_normal(*(500,), **{"dtype": np.float32})),
               "standard_normal_f32")
    yield Case("standard_normal", "float32 functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 123, lambda r: partial(r.standard_normal, dtype=np.float32)(500)),
               "standard_normal_f32")
    yield Case("standard_normal", "float32 chained mixed sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.standard_normal(k, dtype=np.float32) for k in (256, 3, 513, 1, 2048)],
                                      prefix_uint32=(s % 2 == 1))
                   for s in (0, 1, 2, 42)
               ),
               "standard_normal_f32")
    # Declined cases.
    yield Case("standard_normal", "scalar rng.standard_normal()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.standard_normal()), None)
    yield Case("standard_normal", "dtype=np.float32, out=float64 mismatch",
               lambda: (None,),
               lambda _: np.random.default_rng(SEED).standard_normal(dtype=np.float32, out=np.empty(500, dtype=np.float64)),
               None)
    yield Case("standard_normal", "default dtype, out=float32 mismatch",
               lambda: (None,),
               lambda _: np.random.default_rng(SEED).standard_normal(out=np.empty(500, dtype=np.float32)),
               None)
    yield Case("standard_normal", "dtype='>f4' non-native",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.standard_normal(500, dtype=">f4")), None)
    yield Case("standard_normal", "float32 out=non-contiguous",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.standard_normal(dtype=np.float32, out=np.empty(2000, dtype=np.float32)[::2])),
               None)
    yield Case("standard_normal", "float32 out=readonly",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.standard_normal(dtype=np.float32, out=_readonly(np.empty(500, dtype=np.float32)))),
               None)
    yield Case("standard_normal", "out=0D float32",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.standard_normal(dtype=np.float32, out=np.empty((), dtype=np.float32))),
               None)
    yield Case("standard_normal", "out=non-contiguous",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.standard_normal(out=np.empty(2000)[::2])), None)
    yield Case("standard_normal", "out=wrong shape",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.standard_normal(size=(10, 40), out=np.empty(300))), None)
    yield Case("standard_normal", "out=readonly",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.standard_normal(out=_readonly(np.empty(500)))), None)
    yield Case("standard_normal", "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).standard_normal(500), None)
    yield Case("standard_normal", "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).standard_normal(500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case("standard_normal", f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).standard_normal(500), None)


def normal_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.normal`."""
    for n in _RANDOM_SIZES:
        taken = "normal_f64" if n >= NORMAL_MIN_N else None
        yield Case("normal", f"rng.normal({_NORMAL_FMA_LOC}, {_NORMAL_FMA_SCALE}, size={n})",
                   lambda: (None,),
                   lambda _, n=n: _random_with_state(SEED + 200 + n, lambda r: r.normal(_NORMAL_FMA_LOC, _NORMAL_FMA_SCALE, size=n)),
                   taken)
    yield Case("normal", "rng.normal(size=512) defaults",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 201, lambda r: r.normal(size=512)),
               "normal_f64")
    yield Case("normal", "rng.normal(0.0, 1.0, size=10000) preserves +0.0 from -0.0",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 202, lambda r: r.normal(0.0, 1.0, size=10_000)),
               "normal_f64")
    for label, loc, scale in (
        ("(-0.0, 0.0)", -0.0, 0.0),
        ("(0.0, 0.0)", 0.0, 0.0),
        ("(1.0, 1e308)", 1.0, 1e308),
        ("(int, int)", 3, 2),
        ("(np.float64, np.float32)", np.float64(1.5), np.float32(0.5)),
        ("(np.int64, np.int32)", np.int64(-4), np.int32(3)),
    ):
        yield Case("normal", f"rng.normal{label} size=500",
                   lambda: (None,),
                   lambda _, lo=loc, sc=scale: _random_with_state(SEED + 203, lambda r: r.normal(lo, sc, size=500)),
                   "normal_f64")
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case("normal", f"rng.normal(1.5, 2.5, {label})",
                   lambda: (None,),
                   lambda _, s=shape: _random_with_state(SEED + 204 + sum(s), lambda r: r.normal(1.5, 2.5, s)),
                   "normal_f64")
    yield Case("normal", "with cached uint32 preserved",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 229, lambda r: r.normal(1.0, 2.0, size=512), prefix_uint32=True),
               "normal_f64")
    yield Case("normal", "unbound Generator.normal(rng, 1.0, 2.0, 500)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 217, lambda r: np.random.Generator.normal(r, 1.0, 2.0, 500)),
               "normal_f64")
    yield Case("normal", "star-args and kwargs",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 219, lambda r: r.normal(*(1.0,), **{"scale": 2.0, "size": 500})),
               "normal_f64")
    yield Case("normal", "functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 223, lambda r: partial(r.normal, loc=1.0, scale=2.0)(size=500)),
               "normal_f64")
    yield Case("normal", "chained mixed sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.normal(_NORMAL_FMA_LOC, _NORMAL_FMA_SCALE, size=k)
                                                    for k in (256, 3, 513, 1, 2048)])
                   for s in (0, 1, 2, 42)
               ),
               "normal_f64")
    # Declined cases.
    yield Case("normal", "scalar rng.normal()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.normal()), None)
    yield Case("normal", "size=()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.normal(size=())), None)
    yield Case("normal", "size=0",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.normal(size=0)), None)
    for label, loc, scale in (
        ("scale=-1.0", 0.0, -1.0),
        ("scale=-0.0", 0.0, -0.0),
        ("loc=nan", float("nan"), 1.0),
        ("scale=nan", 0.0, float("nan")),
        ("loc=inf", float("inf"), 1.0),
        ("loc=-inf", float("-inf"), 1.0),
        ("scale=inf", 0.0, float("inf")),
        ("scale=-inf", 0.0, float("-inf")),
        ("loc=bool", True, 1.0),
        ("scale=bool", 0.0, True),
        ("loc=10**400", 10**400, 1.0),
        ("loc=array", np.ones(500), 1.0),
        ("scale=array", 0.0, np.ones(500)),
    ):
        yield Case("normal", f"declined {label}",
                   lambda: (None,), lambda _, lo=loc, sc=scale: np.random.default_rng(SEED).normal(lo, sc, size=500),
                   None)
    yield Case("normal", "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).normal(0.0, 1.0, size=500), None)
    yield Case("normal", "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).normal(0.0, 1.0, size=500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case("normal", f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).normal(0.0, 1.0, size=500), None)


def random_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.random`."""
    for n in _RANDOM_SIZES:
        taken = "random_f64" if n >= RANDOM_MIN_N else None
        yield Case("random", f"rng.random({n})",
                   lambda: (None,), lambda _, n=n: _random_with_state(SEED + 300 + n, lambda r: r.random(n)), taken)
    for n in _RANDOM_PAR_WORDS:
        yield Case("random", f"rng.random({n})",
                   lambda: (None,), lambda _, n=n: _random_with_state(SEED + 300 + n, lambda r: r.random(n)),
                   "random_f64")
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case("random", f"rng.random({label})",
                   lambda: (None,), lambda _, s=shape: _random_with_state(SEED + 300 + sum(s), lambda r: r.random(s)),
                   "random_f64")
    for label, dt in (("np.float64", np.float64), ("float", float), ("'float64'", "float64"),
                      ("'f8'", "f8"), ("'d'", "d"), ("np.dtype('float64')", np.dtype("float64")),
                      ("np.dtype('<f8')", np.dtype("<f8"))):
        yield Case("random", f"rng.random(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 307, lambda r: r.random(500, dtype=dt)),
                   "random_f64")
    yield Case("random", "rng.random(size=(20, 20))",
               lambda: (None,), lambda _: _random_with_state(SEED + 311, lambda r: r.random(size=(20, 20))),
               "random_f64")
    yield Case("random", "rng.random(out=c_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 313, lambda r: r.random(out=np.empty((20, 20)))),
               "random_f64")
    yield Case("random", "rng.random(out=f_buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 314, lambda r: r.random(out=np.empty((16, 20), order="F"))),
               "random_f64")
    yield Case("random", "rng.random(size=(20, 20), out=buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 315, lambda r: r.random(size=(20, 20), out=np.empty((20, 20)))),
               "random_f64")
    yield Case("random", "unbound Generator.random(rng, 500)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 317, lambda r: np.random.Generator.random(r, 500)),
               "random_f64")
    yield Case("random", "star-args and kwargs",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 319, lambda r: r.random(*(500,), **{"dtype": np.float64})),
               "random_f64")
    yield Case("random", "functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 323, lambda r: partial(r.random, dtype=np.float64)(500)),
               "random_f64")
    yield Case("random", "with cached uint32 preserved",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 329, lambda r: r.random(512), prefix_uint32=True),
               "random_f64")
    yield Case("random", "chained mixed sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.random(k) for k in (256, 3, 513, 1, 2048)])
                   for s in (0, 1, 2, 42)
               ),
               "random_f64")
    # Float32 cases, from both states of the cached half word.
    for n in _RANDOM_SIZES:
        taken = "random_f32" if n >= RANDOM_MIN_N else None
        for prefix, note in ((False, ""), (True, " with prefix uint32")):
            yield Case("random", f"rng.random({n}, dtype=np.float32){note}",
                       lambda: (None,),
                       lambda _, n=n, p=prefix: _random_with_state(
                           SEED + 400 + n, lambda r: r.random(n, dtype=np.float32), prefix_uint32=p),
                       taken)
    for words, prefix in itertools.product(_RANDOM_PAR_WORDS, (False, True)):
        yield Case("random", f"rng.random({2 * words + 1}, dtype=np.float32){' with prefix uint32' if prefix else ''}",
                   lambda: (None,),
                   lambda _, n=2 * words + 1, p=prefix: _random_with_state(
                       SEED + 400 + n, lambda r: r.random(n, dtype=np.float32), prefix_uint32=p),
                   "random_f32")
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10)), ("3D odd (7, 9, 11)", (7, 9, 11))):
        yield Case("random", f"rng.random({label}, dtype=np.float32)",
                   lambda: (None,),
                   lambda _, s=shape: _random_with_state(SEED + 400 + sum(s), lambda r: r.random(s, dtype=np.float32)),
                   "random_f32")
    for label, dt in (("'float32'", "float32"), ("'f4'", "f4"), ("'f'", "f"),
                      ("np.dtype('float32')", np.dtype("float32")), ("np.dtype('<f4')", np.dtype("<f4"))):
        yield Case("random", f"rng.random(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 407, lambda r: r.random(500, dtype=dt)),
                   "random_f32")
    for order in ("C", "F"):
        yield Case("random", f"rng.random(dtype=np.float32, out={order.lower()}_buf)",
                   lambda: (None,),
                   lambda _, o=order: _random_with_state(
                       SEED + 413, lambda r: r.random(dtype=np.float32, out=np.empty((17, 19), dtype=np.float32, order=o))),
                   "random_f32")
    yield Case("random", "rng.random(size=(20, 20), dtype=np.float32, out=buf)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 415, lambda r: r.random(size=(20, 20), dtype=np.float32, out=np.empty((20, 20), dtype=np.float32))),
               "random_f32")
    yield Case("random", "unbound Generator.random(rng, 500, np.float32)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 417, lambda r: np.random.Generator.random(r, 500, np.float32)),
               "random_f32")
    yield Case("random", "float32 functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 423, lambda r: partial(r.random, dtype=np.float32)(500)),
               "random_f32")
    yield Case("random", "float32 chained odd and even sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.random(k, dtype=np.float32) for k in (257, 3, 512, 1, 259, 256, 2049)],
                                      prefix_uint32=(s % 2 == 1))
                   for s in (0, 1, 2, 42)
               ),
               "random_f32")
    # Declined cases.
    yield Case("random", "scalar rng.random()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random()), None)
    yield Case("random", "size=()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(size=())), None)
    yield Case("random", "size=0",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(size=0)), None)
    yield Case("random", "scalar rng.random(dtype=np.float32)",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(dtype=np.float32)), None)
    yield Case("random", "dtype=np.float16 unsupported",
               lambda: (None,), lambda _: np.random.default_rng(SEED).random(500, dtype=np.float16), None)
    yield Case("random", "dtype='>f4' non-native",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(500, dtype=">f4")), None)
    yield Case("random", "dtype=np.float32, out=float64 mismatch",
               lambda: (None,),
               lambda _: np.random.default_rng(SEED).random(dtype=np.float32, out=np.empty(500, dtype=np.float64)), None)
    yield Case("random", "default dtype, out=float32 mismatch",
               lambda: (None,),
               lambda _: np.random.default_rng(SEED).random(out=np.empty(500, dtype=np.float32)), None)
    yield Case("random", "float32 out=non-contiguous",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.random(dtype=np.float32, out=np.empty(2000, dtype=np.float32)[::2])),
               None)
    yield Case("random", "float32 out=readonly",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.random(dtype=np.float32, out=_readonly(np.empty(500, dtype=np.float32)))),
               None)
    yield Case("random", "float32 out=0D",
               lambda: (None,),
               lambda _: _random_with_state(SEED, lambda r: r.random(dtype=np.float32, out=np.empty((), dtype=np.float32))),
               None)
    yield Case("random", "dtype='>f8' non-native",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(500, dtype=">f8")), None)
    yield Case("random", "out=non-contiguous",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(out=np.empty(2000)[::2])), None)
    yield Case("random", "out=wrong shape",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(size=(10, 40), out=np.empty(300))), None)
    yield Case("random", "out=readonly",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(out=_readonly(np.empty(500)))), None)
    yield Case("random", "out=0D",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.random(out=np.empty(()))), None)
    yield Case("random", "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).random(500), None)
    yield Case("random", "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).random(500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case("random", f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).random(500), None)


def uniform_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.uniform`."""
    for n in (*_RANDOM_SIZES, *_RANDOM_PAR_WORDS):
        taken = "uniform_f64" if n >= UNIFORM_MIN_N else None
        yield Case("uniform", f"rng.uniform({_UNIFORM_FMA_LOW}, {_UNIFORM_FMA_HIGH}, size={n})",
                   lambda: (None,),
                   lambda _, n=n: _random_with_state(SEED + 500 + n, lambda r: r.uniform(_UNIFORM_FMA_LOW, _UNIFORM_FMA_HIGH, size=n)),
                   taken)
    yield Case("uniform", "rng.uniform(size=512) defaults",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 501, lambda r: r.uniform(size=512)),
               "uniform_f64")
    yield Case("uniform", "rng.uniform(high=2.5, size=512) low by default",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 502, lambda r: r.uniform(high=2.5, size=512)),
               "uniform_f64")
    for label, low, high in (
        ("(-0.0, -0.0)", -0.0, -0.0),
        ("(-0.0, 0.0)", -0.0, 0.0),
        ("(3.0, 3.0)", 3.0, 3.0),
        ("(-8e307, 8e307)", -8e307, 8e307),
        ("(5e-324, 1e-323) subnormal", 5e-324, 1e-323),
        ("(1e16, 1e16 + 4)", 1e16, 1e16 + 4),
        ("(int, int)", -3, 2),
        ("(2**53 + 1, 2**70)", 2**53 + 1, 2**70),
        ("(np.float64, np.float32)", np.float64(-1.5), np.float32(0.1)),
        ("(np.int64, np.int32)", np.int64(-(2**62) - 1), np.int32(3)),
    ):
        yield Case("uniform", f"rng.uniform{label} size=500",
                   lambda: (None,),
                   lambda _, lo=low, hi=high: _random_with_state(SEED + 503, lambda r: r.uniform(lo, hi, size=500)),
                   "uniform_f64")
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case("uniform", f"rng.uniform(-1.5, 2.5, {label})",
                   lambda: (None,),
                   lambda _, s=shape: _random_with_state(SEED + 504 + sum(s), lambda r: r.uniform(-1.5, 2.5, s)),
                   "uniform_f64")
    yield Case("uniform", "with cached uint32 preserved",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 529, lambda r: r.uniform(1.0, 2.0, size=512), prefix_uint32=True),
               "uniform_f64")
    yield Case("uniform", "unbound Generator.uniform(rng, 1.0, 2.0, 500)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 517, lambda r: np.random.Generator.uniform(r, 1.0, 2.0, 500)),
               "uniform_f64")
    yield Case("uniform", "star-args and kwargs",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 519, lambda r: r.uniform(*(1.0,), **{"high": 2.0, "size": 500})),
               "uniform_f64")
    yield Case("uniform", "functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 523, lambda r: partial(r.uniform, low=1.0, high=2.0)(size=500)),
               "uniform_f64")
    yield Case("uniform", "chained mixed sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.uniform(_UNIFORM_FMA_LOW, _UNIFORM_FMA_HIGH, size=k)
                                                    for k in (256, 3, 513, 1, 2048)])
                   for s in (0, 1, 2, 42)
               ),
               "uniform_f64")
    # Declined cases.
    yield Case("uniform", "scalar rng.uniform()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.uniform()), None)
    yield Case("uniform", "scalar rng.uniform(1.0, 2.0)",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.uniform(1.0, 2.0)), None)
    yield Case("uniform", "size=()",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.uniform(size=())), None)
    yield Case("uniform", "size=0",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.uniform(size=0)), None)
    yield Case("uniform", "size=[20, 20]",
               lambda: (None,), lambda _: _random_with_state(SEED, lambda r: r.uniform(size=[20, 20])), None)
    yield Case("uniform", "size=-1",
               lambda: (None,), lambda _: np.random.default_rng(SEED).uniform(size=-1), None)
    yield Case("uniform", "unknown keyword out=",
               lambda: (None,), lambda _: np.random.default_rng(SEED).uniform(size=500, out=np.empty(500)), None)
    for label, low, high in (
        ("high < low", 1.0, 0.0),
        ("(0.0, -0.0)", 0.0, -0.0),
        ("low=nan", float("nan"), 1.0),
        ("high=nan", 0.0, float("nan")),
        ("high=inf", 0.0, float("inf")),
        ("low=-inf", float("-inf"), 1.0),
        ("(inf, inf)", float("inf"), float("inf")),
        ("range overflows", -1e308, 1e308),
        ("low=bool", True, 2.0),
        ("high=np.bool_", 0.0, np.bool_(True)),
        ("low=np.float16", np.float16(0.1), 1.0),
        ("high=np.uint64", 0.0, np.uint64(3)),
        ("high=10**400", 0.0, 10**400),
        ("low=str", "0", 1.0),
        ("low=None", None, 1.0),
        ("high=complex", 0.0, 1 + 0j),
        ("low=0D array", np.array(0.5), 1.0),
        ("low=array", np.zeros(500), 1.0),
        ("high=list", 0.0, [1.0] * 500),
    ):
        yield Case("uniform", f"declined {label}",
                   lambda: (None,), lambda _, lo=low, hi=high: _random_with_state(SEED, lambda r: r.uniform(lo, hi, size=500)),
                   None)
    yield Case("uniform", "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).uniform(0.0, 1.0, size=500), None)
    yield Case("uniform", "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).uniform(0.0, 1.0, size=500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case("uniform", f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).uniform(0.0, 1.0, size=500), None)


def standard_exponential_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.standard_exponential`."""
    op = "standard_exponential"
    for dtype in (np.float64, np.float32):
        name = np.dtype(dtype).name
        kernel = "standard_exponential_f64" if dtype is np.float64 else "standard_exponential_f32"
        for n in _RANDOM_SIZES:
            taken = kernel if n >= STANDARD_EXPONENTIAL_MIN_N else None
            for prefix, note in ((False, ""), (True, " with prefix uint32")):
                yield Case(op, f"rng.standard_exponential({n}, {name}){note}",
                           lambda: (None,),
                           lambda _, n=n, t=dtype, p=prefix: _random_with_state(
                               SEED + 600 + n, lambda r: r.standard_exponential(n, dtype=t), prefix_uint32=p),
                           taken)
        for label, shape in (("2D (100, 4)", (100, 4)), ("3D odd (7, 9, 11)", (7, 9, 11))):
            yield Case(op, f"rng.standard_exponential({label}, {name})",
                       lambda: (None,),
                       lambda _, s=shape, t=dtype: _random_with_state(
                           SEED + 600 + sum(s), lambda r: r.standard_exponential(s, t)),
                       kernel)
        for order in ("C", "F"):
            yield Case(op, f"rng.standard_exponential({name}, out={order.lower()}_buf)",
                       lambda: (None,),
                       lambda _, o=order, t=dtype: _random_with_state(
                           SEED + 613, lambda r: r.standard_exponential(dtype=t, out=np.empty((17, 19), dtype=t, order=o))),
                       kernel)
        yield Case(op, f"size and out, positional method, {name}",
                   lambda: (None,),
                   lambda _, t=dtype: _random_with_state(
                       SEED + 615, lambda r: r.standard_exponential((20, 20), t, "zig", np.empty((20, 20), dtype=t))),
                   kernel)
        yield Case(op, f"unbound Generator.standard_exponential(rng, 500, {name})",
                   lambda: (None,),
                   lambda _, t=dtype: _random_with_state(
                       SEED + 617, lambda r: np.random.Generator.standard_exponential(r, 500, t)),
                   kernel)
        yield Case(op, f"functools.partial, {name}",
                   lambda: (None,),
                   lambda _, t=dtype: _random_with_state(
                       SEED + 623, lambda r: partial(r.standard_exponential, dtype=t, method="zig")(500)),
                   kernel)
        yield Case(op, f"chained odd and even sizes, {name}",
                   lambda: (None,),
                   lambda _, t=dtype: tuple(
                       _random_with_state(s, lambda r: [r.standard_exponential(k, dtype=t)
                                                        for k in (257, 3, 512, 1, 259, 256, 2049)],
                                          prefix_uint32=(s % 2 == 1))
                       for s in (0, 1, 2, 42)
                   ),
                   kernel)
        # Declined cases of either element type.
        for label, call in (
            ("no size", lambda r, t: r.standard_exponential(dtype=t)),
            ("size=()", lambda r, t: r.standard_exponential((), t)),
            ("size=0", lambda r, t: r.standard_exponential(0, t)),
            ("size=[20, 20]", lambda r, t: r.standard_exponential([20, 20], t)),
            ("method='inv'", lambda r, t: r.standard_exponential(500, t, method="inv")),
            ("method='ZIG'", lambda r, t: r.standard_exponential(500, t, method="ZIG")),
            ("method=None", lambda r, t: r.standard_exponential(500, t, method=None)),
            ("method is a str subclass", lambda r, t: r.standard_exponential(500, t, method=np.str_("zig"))),
            ("out=non-contiguous", lambda r, t: r.standard_exponential(dtype=t, out=np.empty(2000, dtype=t)[::2])),
            ("out=0D", lambda r, t: r.standard_exponential(dtype=t, out=np.empty((), dtype=t))),
        ):
            yield Case(op, f"{label}, {name}",
                       lambda: (None,),
                       lambda _, c=call, t=dtype: _random_with_state(SEED, lambda r: c(r, t)), None)
        for label, call in (
            ("size=-1", lambda r, t: r.standard_exponential(-1, t)),
            ("out=readonly", lambda r, t: r.standard_exponential(dtype=t, out=_readonly(np.empty(500, dtype=t)))),
            ("out=other dtype", lambda r, t: r.standard_exponential(
                dtype=t, out=np.empty(500, dtype=np.float32 if t is np.float64 else np.float64))),
            ("out=other shape", lambda r, t: r.standard_exponential((10, 40), t, out=np.empty((40, 10), dtype=t))),
        ):
            yield Case(op, f"{label}, {name}",
                       lambda: (None,),
                       lambda _, c=call, t=dtype: c(np.random.default_rng(SEED), t), None)
    for label, dt in (("'float64'", "float64"), ("float", float), ("np.dtype('<f8')", np.dtype("<f8"))):
        yield Case(op, f"rng.standard_exponential(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 607, lambda r: r.standard_exponential(500, dtype=dt)),
                   "standard_exponential_f64")
    for label, dt in (("'float32'", "float32"), ("'f'", "f"), ("np.dtype('<f4')", np.dtype("<f4"))):
        yield Case(op, f"rng.standard_exponential(500, dtype={label})",
                   lambda: (None,),
                   lambda _, dt=dt: _random_with_state(SEED + 607, lambda r: r.standard_exponential(500, dtype=dt)),
                   "standard_exponential_f32")
    for label, dt in (("np.float16", np.float16), ("'>f8'", ">f8"), ("'>f4'", ">f4"), ("np.int64", np.int64)):
        yield Case(op, f"dtype={label}",
                   lambda: (None,), lambda _, dt=dt: np.random.default_rng(SEED).standard_exponential(500, dtype=dt), None)
    yield Case(op, "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).standard_exponential(500), None)
    yield Case(op, "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).standard_exponential(500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case(op, f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).standard_exponential(500), None)


def exponential_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.exponential`."""
    op, kernel = "exponential", "exponential_f64"
    for n in _RANDOM_SIZES:
        yield Case(op, f"rng.exponential({_EXPONENTIAL_SCALE}, size={n})",
                   lambda: (None,),
                   lambda _, n=n: _random_with_state(SEED + 700 + n, lambda r: r.exponential(_EXPONENTIAL_SCALE, size=n)),
                   kernel if n >= EXPONENTIAL_MIN_N else None)
    yield Case(op, "rng.exponential(size=512) default",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 701, lambda r: r.exponential(size=512)),
               kernel)
    for label, scale in (
        ("0.0", 0.0), ("1.0", 1.0), ("5e-324 subnormal", 5e-324), ("1.7e308 overflows", 1.7e308), ("int", 3),
        ("2**53 + 1", 2**53 + 1), ("np.float64", np.float64(0.1)), ("np.float32", np.float32(0.1)),
        ("np.int64", np.int64(2**62 + 1)), ("np.int32", np.int32(3)),
    ):
        yield Case(op, f"scale={label}, size=500",
                   lambda: (None,),
                   lambda _, s=scale: _random_with_state(SEED + 703, lambda r: r.exponential(s, size=500)),
                   kernel)
    for label, shape in (("2D (100, 4)", (100, 4)), ("3D (8, 9, 10)", (8, 9, 10))):
        yield Case(op, f"rng.exponential(2.5, {label})",
                   lambda: (None,),
                   lambda _, s=shape: _random_with_state(SEED + 704 + sum(s), lambda r: r.exponential(2.5, s)),
                   kernel)
    yield Case(op, "with cached uint32 preserved",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 729, lambda r: r.exponential(2.0, size=512), prefix_uint32=True),
               kernel)
    yield Case(op, "unbound Generator.exponential(rng, 2.0, 500)",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 717, lambda r: np.random.Generator.exponential(r, 2.0, 500)),
               kernel)
    yield Case(op, "functools.partial",
               lambda: (None,),
               lambda _: _random_with_state(SEED + 723, lambda r: partial(r.exponential, scale=2.0)(size=500)),
               kernel)
    yield Case(op, "chained mixed sizes",
               lambda: (None,),
               lambda _: tuple(
                   _random_with_state(s, lambda r: [r.exponential(_EXPONENTIAL_SCALE, size=k)
                                                    for k in (256, 3, 513, 1, 2048)])
                   for s in (0, 1, 2, 42)
               ),
               kernel)
    # Declined cases.
    for label, call in (
        ("scalar rng.exponential()", lambda r: r.exponential()),
        ("scalar rng.exponential(2.0)", lambda r: r.exponential(2.0)),
        ("size=()", lambda r: r.exponential(size=())),
        ("size=0", lambda r: r.exponential(size=0)),
        ("size=[20, 20]", lambda r: r.exponential(size=[20, 20])),
    ):
        yield Case(op, label, lambda: (None,), lambda _, c=call: _random_with_state(SEED, c), None)
    yield Case(op, "size=-1",
               lambda: (None,), lambda _: np.random.default_rng(SEED).exponential(size=-1), None)
    yield Case(op, "unknown keyword out=",
               lambda: (None,), lambda _: np.random.default_rng(SEED).exponential(size=500, out=np.empty(500)), None)
    for label, scale in (
        ("negative", -1.0), ("-0.0", -0.0), ("nan", float("nan")), ("inf", float("inf")), ("-inf", float("-inf")),
        ("bool", True), ("np.float16", np.float16(0.1)), ("np.uint64", np.uint64(3)), ("10**400", 10**400),
        ("str", "1"), ("None", None), ("complex", 1 + 0j), ("0D array", np.array(0.5)), ("array", np.ones(500)),
        ("list", [1.0] * 500),
    ):
        yield Case(op, f"declined scale={label}",
                   lambda: (None,), lambda _, s=scale: _random_with_state(SEED, lambda r: r.exponential(s, size=500)),
                   None)
    yield Case(op, "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).exponential(2.0, size=500), None)
    yield Case(op, "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).exponential(2.0, size=500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case(op, f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).exponential(2.0, size=500), None)


def _integers_with_state(seed: int, call: Callable[[np.random.Generator], object], cached: bool = False) -> tuple:
    """Run `call` on a fresh PCG64 Generator without drawing integers around it.

    `_random_with_state` draws `uint32` values itself, which the hook of `integers`
    would count.

    Args:
        seed: Seed for `np.random.default_rng`.
        call: Callable taking the Generator and returning the draw result.
        cached: Whether the Generator starts with half a word cached.

    Returns:
        (result, bit_generator.state dict, trailing float32 and float64 normal
        draws). The float32 ones start from the cached half word if there is one.
    """
    rng = np.random.default_rng(seed)
    if cached:
        rng.bit_generator.state = {**rng.bit_generator.state, "has_uint32": 1, "uinteger": _CACHED_UINTEGER}
    result = call(rng)
    state = rng.bit_generator.state
    return result, state, rng.standard_normal(16, dtype=np.float32), rng.standard_normal(16)


def _integer_ranges(dtype: type) -> dict[str, tuple[int, int]]:
    """Return closed ranges of an integer type that reach each way NumPy draws it.

    Args:
        dtype: A NumPy integer type.

    Returns:
        (lowest, highest) by name. A range of `2**(b - 1) + 1` values rejects
        nearly half of the units of `b` bits, and one of a power of two none.
    """
    info = np.iinfo(dtype)
    low, high = int(info.min), int(info.max)
    ranges = {
        "ten values": (0, 9),
        "two values": (high - 1, high),
        "a power of two": (low, low + 63),
        "most rejections": (low, low + 2 ** (info.bits - 1)),
        "all but one": (low, high - 1),
        "whole type": (low, high),
    }
    if info.bits == 64:
        for name, span in (("2**31 + 1", 2**31 + 1), ("2**32 - 1", 2**32 - 1), ("2**32", 2**32), ("2**32 + 1", 2**32 + 1),
                           ("10**12", 10**12)):
            ranges[f"{name} values"] = (-5 if low < 0 else 5, (-5 if low < 0 else 5) + span - 1)
    return ranges


def integers_cases() -> Iterator[Case]:
    """Yield stream-equality and decline cases for `Generator.integers`, and what `choice` sends it."""
    op = "integers"

    def case(label: str, call: Callable[[np.random.Generator], object], kernel: str | None,
             seed: int = 0, cached: bool = False) -> Case:
        """Return one case that compares the result and the state."""
        return Case(op, label + (" with cached uint32" if cached else ""), lambda: (None,),
                    lambda _: _integers_with_state(SEED + 800 + seed, call, cached), kernel)

    for kernel, dtype in _INTEGERS_KERNELS.items():
        name = np.dtype(dtype).name
        if dtype is np.bool_:
            ranges = {"both values": (0, 1)}
        else:
            ranges = _integer_ranges(dtype)
        for index, n in enumerate(_INTEGERS_SIZES):
            # Every size with one range of the type, and the other ranges in turn.
            spans = list(ranges.values())
            for low, high in dict.fromkeys((spans[0], spans[index % len(spans)])):
                for cached in (False, True):
                    yield case(f"rng.integers({low}, {high}, size={n}, dtype={name}, endpoint=True)",
                               lambda r, lo=low, hi=high, n=n, t=dtype: r.integers(lo, hi, n, t, True),
                               kernel if n >= INTEGERS_MIN_N else None, n, cached)
        for label, (low, high) in ranges.items():
            for cached in (False, True):
                yield case(f"{label}, {name}, size=5000",
                           lambda r, lo=low, hi=high, t=dtype: r.integers(lo, hi + 1, size=5000, dtype=t),
                           kernel, 1, cached)
                yield case(f"{label}, {name}, no size",
                           lambda r, lo=low, hi=high, t=dtype: [r.integers(lo, hi + 1, dtype=t) for _ in range(9)],
                           kernel, 2, cached)
        yield case(f"3D odd (7, 9, 11), {name}", lambda r, t=dtype: r.integers(0, 2, (7, 9, 11), t), kernel, 3)
        yield case(f"size=(), {name}", lambda r, t=dtype: r.integers(0, 2, (), t), kernel, 4)
        yield case(f"chained odd and even sizes, {name}",
                   lambda r, t=dtype: [r.integers(0, 2, k, t) for k in (257, 3, 512, 1, 33, 256, 2049)], kernel, 5, True)
        # Declined on every type.
        for label, call in (
            ("one value", lambda r, t: r.integers(1, 2, size=500, dtype=t)),
            ("one value, no size", lambda r, t: r.integers(1, dtype=t)),
            ("size=0", lambda r, t: r.integers(0, 2, size=0, dtype=t)),
            ("size=(4, 0)", lambda r, t: r.integers(0, 2, size=(4, 0), dtype=t)),
            ("size is a list", lambda r, t: r.integers(0, 2, size=[20, 20], dtype=t)),
            ("size is a NumPy integer", lambda r, t: r.integers(0, 2, size=np.int64(500), dtype=t)),
            ("array of highs", lambda r, t: r.integers(0, np.full(500, 2), dtype=t)),
            ("0-d array", lambda r, t: r.integers(np.array(0), 2, size=500, dtype=t)),
            ("float bound", lambda r, t: r.integers(0, 2.0, size=500, dtype=t)),
            ("bool bound", lambda r, t: r.integers(False, 2, size=500, dtype=t)),
        ):
            yield case(f"{label}, {name}", lambda r, c=call, t=dtype: c(r, t), None, 6, True)
        bounds = (0, 1) if dtype is np.bool_ else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
        for label, args in (
            ("low out of bounds", (bounds[0] - 1, bounds[1])),
            ("high out of bounds", (bounds[0], bounds[1] + 2)),
            ("no values", (1, 1)),
            ("high < low", (1, 0)),
            ("far out of bounds", (-(2**70), 2**70)),
        ):
            yield Case(op, f"{label}, {name}", lambda: (None,),
                       lambda _, a=args, t=dtype: np.random.default_rng(SEED).integers(*a, size=500, dtype=t), None)
    # Spellings of the arguments.
    for label, call in (
        ("rng.integers(10)", lambda r: r.integers(10)),
        ("rng.integers(10, size=500)", lambda r: r.integers(10, size=500)),
        ("rng.integers(10, None, 500)", lambda r: r.integers(10, None, 500)),
        ("all keywords", lambda r: r.integers(size=500, high=9, low=-9, endpoint=False, dtype=np.int64)),
        ("NumPy integer bounds", lambda r: r.integers(np.int8(-3), np.uint64(9), size=500)),
        ("unbound Generator.integers(rng, 10, size=500)", lambda r: np.random.Generator.integers(r, 10, size=500)),
        ("functools.partial", lambda r: partial(r.integers, 0, 10)(500)),
    ):
        yield case(label, call, "integers_i64", 7)
    for label, dt, kernel in (
        ("int", int, "integers_i64"), ("bool", bool, "integers_bool"), ("'int64'", "int64", "integers_i64"),
        ("'i4'", "i4", "integers_i32"), ("'uint8'", "uint8", "integers_u8"), ("'bool'", "bool", "integers_bool"),
        ("np.longlong", np.longlong, "integers_i64"), ("np.ulonglong", np.ulonglong, "integers_u64"),
        ("np.intp", np.intp, "integers_i64"), ("np.dtype('<i2')", np.dtype("<i2"), "integers_i16"),
        ("None", None, None), ("float", float, None), ("np.float64", np.float64, None), ("'l'", "l", None),
        ("'>i4'", ">i4", None), ("np.dtype('>i8')", np.dtype(">i8"), None), ("np.integer", np.integer, None),
        ("object", object, None),
    ):
        yield Case(op, f"dtype={label}", lambda: (None,),
                   lambda _, dt=dt: np.random.default_rng(SEED).integers(0, 2, size=500, dtype=dt), kernel)
        yield Case(op, f"dtype={label}, no size", lambda: (None,),
                   lambda _, dt=dt: np.random.default_rng(SEED).integers(0, 2, dtype=dt), kernel)
    for label, call in (
        ("endpoint=1", lambda r: r.integers(0, 9, 500, endpoint=1)),
        ("endpoint=None", lambda r: r.integers(0, 9, 500, endpoint=None)),
        ("endpoint=np.True_", lambda r: r.integers(0, 9, 500, endpoint=np.True_)),
        ("lists of bounds", lambda r: r.integers([1, 2, 3], [[10], [20]])),
        ("str bound", lambda r: r.integers("5", size=500)),
        ("nan bound", lambda r: r.integers(0, float("nan"), size=500)),
        ("int subclass bound", lambda r: r.integers(0, _IntSubclass(9), size=500)),
        ("size=-1", lambda r: r.integers(9, size=-1)),
        ("no arguments", lambda r: r.integers()),
        ("unknown keyword out=", lambda r: r.integers(9, size=500, out=np.empty(500, np.int64))),
        ("argument given twice", lambda r: r.integers(9, low=0)),
    ):
        yield Case(op, label, lambda: (None,), lambda _, c=call: c(np.random.default_rng(SEED)), None)
    yield Case(op, "Generator subclass",
               lambda: (None,), lambda _: _GeneratorSubclass(np.random.PCG64(SEED)).integers(9, size=500), None)
    yield Case(op, "PCG64 subclass",
               lambda: (None,), lambda _: np.random.Generator(_PCG64Subclass(SEED)).integers(9, size=500), None)
    for name, cls in (("PCG64DXSM", np.random.PCG64DXSM), ("MT19937", np.random.MT19937),
                      ("SFC64", np.random.SFC64), ("Philox", np.random.Philox)):
        yield Case(op, f"BitGenerator {name}",
                   lambda: (None,), lambda _, cls=cls: np.random.Generator(cls(SEED)).integers(9, size=500), None)
    # `choice` and `bytes` have no hook. NumPy's own code calls `integers` in some
    # of their forms.
    items = np.arange(0.0, 1000.0)
    weights = np.arange(1.0, 1001.0) / 500500.0
    for label, call, kernel in (
        ("rng.choice(1000)", lambda r: r.choice(1000), "integers_i64"),
        ("rng.choice(1000, 500)", lambda r: r.choice(1000, 500), "integers_i64"),
        ("rng.choice(1000, 3)", lambda r: r.choice(1000, 3), "integers_i64"),
        ("rng.choice(1000, (20, 25))", lambda r: r.choice(1000, (20, 25)), "integers_i64"),
        ("rng.choice(items)", lambda r: r.choice(items), "integers_i64"),
        ("rng.choice(items, 500)", lambda r: r.choice(items, 500), "integers_i64"),
        ("rng.choice(list, 500)", lambda r: r.choice(["a", "b", "c"], 500), "integers_i64"),
        ("rng.choice(2D, 500, axis=1)", lambda r: r.choice(items.reshape(10, 100), 500, axis=1), "integers_i64"),
        ("rng.choice(1, 500)", lambda r: r.choice(1, 500), None),
        ("rng.choice(1000, 500, p=p)", lambda r: r.choice(1000, 500, p=weights), None),
        ("rng.choice(1000, 500, replace=False)", lambda r: r.choice(1000, 500, replace=False), None),
        ("rng.choice(20000, 5000, replace=False)", lambda r: r.choice(20000, 5000, replace=False), None),
        ("rng.choice(1000, 500, replace=False, p=p)", lambda r: r.choice(1000, 500, replace=False, p=weights), None),
        ("rng.bytes(1001)", lambda r: r.bytes(1001), "integers_u32"),
        ("rng.permutation(1000)", lambda r: r.permutation(1000), None),
    ):
        for cached in (False, True):
            yield case(label, call, kernel, 8, cached)


def _legacy_state(generator: object) -> tuple:
    """Return the state of a `RandomState` on any bit generator, as arrays and numbers.

    Args:
        generator: A `RandomState`, or the module `np.random` for the global one.

    Returns:
        The name of the bit generator, its fields in the order of their names,
        and the flag and value of the kept normal draw.
    """
    state = generator.get_state(legacy=False)
    inner = state["state"]
    return (state["bit_generator"], *(np.asarray(inner[name], dtype=object if name in ("state", "inc") else None)
                                      for name in sorted(inner)), state["has_gauss"], state["gauss"])


def _legacy_with_state(make: Callable[[], np.random.RandomState], call: Callable[[np.random.RandomState], object]) -> tuple:
    """Run `call` on a new `RandomState`, and capture its result, the state after it, and what the next draws give.

    Args:
        make: Returns the generator.
        call: Takes the generator and returns the draw.

    Returns:
        The draw, the state after it, and three more draws of different kinds.
    """
    generator = make()
    result = call(generator)
    return result, _legacy_state(generator), generator.randn(3), generator.rand(3), generator.randint(0, 1000, 5)


def _global_with_state(call: Callable[[], object], seeded: bool = True) -> tuple:
    """Run `call` on the global generator of `np.random`, and give it its state back.

    Args:
        call: Draws from `np.random`.
        seeded: Whether to call `np.random.seed`. Otherwise the generator is set to
            position 623, where it starts in a new process.

    Returns:
        The draw and the state after it.
    """
    saved = np.random.get_state()
    try:
        np.random.seed(SEED)
        if not seeded:
            name, key, _, has_gauss, gauss = np.random.get_state()
            np.random.set_state((name, key, 623, has_gauss, gauss))
        return call(), _legacy_state(np.random)
    finally:
        np.random.set_state(saved)


def legacy_cases(op: str) -> Iterator[Case]:
    """Yield the cases of a hooked method of the legacy `RandomState`.

    Args:
        op: `"legacy_random_sample"`, which `rand` and `random` call, or
            `"legacy_standard_normal"`, which `randn` calls.

    Yields:
        The cases, those a kernel takes and those left to NumPy.
    """
    normal = op == "legacy_standard_normal"
    kernel = f"{op}_f64"
    minimum = LEGACY_STANDARD_NORMAL_MIN_N if normal else LEGACY_RANDOM_SAMPLE_MIN_N
    short, method = ("randn", "standard_normal") if normal else ("rand", "random_sample")

    def seeded() -> np.random.RandomState:
        """Return a generator that starts at an even word of its state."""
        return np.random.RandomState(SEED)

    def odd() -> np.random.RandomState:
        """Return one that starts at an odd word, so that a draw straddles each twist."""
        return np.random.RandomState(np.random.MT19937(SEED))

    def keeping() -> np.random.RandomState:
        """Return one that keeps a normal value for its next draw."""
        generator = np.random.RandomState(SEED)
        generator.randn()
        return generator

    def case(label: str, make: Callable[[], np.random.RandomState], call: Callable[[np.random.RandomState], object],
             taken: str | None) -> Case:
        """Return the case that compares `call` and the state after it."""
        return Case(op, label, lambda: (None,), lambda _: _legacy_with_state(make, call), taken)

    for n in _LEGACY_SIZES:
        for start, make in (("seeded", seeded), ("odd position", odd), ("value kept", keeping)):
            yield case(f"rs.{short}({n}), {start}", make, lambda g, n=n: getattr(g, short)(n),
                       kernel if n >= minimum else None)
    for label, call in (
        (f"rs.{short}(20, 25)", lambda g: getattr(g, short)(20, 25)),
        (f"rs.{short}(7, 9, 11)", lambda g: getattr(g, short)(7, 9, 11)),
        (f"rs.{method}(500)", lambda g: getattr(g, method)(500)),
        (f"rs.{method}(size=(20, 25))", lambda g: getattr(g, method)(size=(20, 25))),
        (f"unbound RandomState.{method}(rs, 500)", lambda g: getattr(np.random.RandomState, method)(g, 500)),
        (f"functools.partial of {method}", lambda g: partial(getattr(g, method), size=500)()),
        ("chained odd and even sizes", lambda g: [getattr(g, short)(k) for k in (257, 3, 512, 1, 625, 256, 2049)]),
        ("mixed with draws of NumPy's", lambda g: [draw for k in (300, 1, 301) for draw in (
            getattr(g, short)(k), g.randint(0, 9, k), g.randn(7), g.normal(1.0, 2.0, 5), g.uniform(size=3))]),
        ("after set_state(get_state())", lambda g: (g.set_state(g.get_state()), getattr(g, short)(501))[1]),
        ("after seed()", lambda g: (g.randn(3), g.seed(SEED + 1), getattr(g, short)(501))[2]),
    ):
        yield case(label, seeded, call, kernel)
    # States that only `set_state` makes: a kept value without its flag, a flag
    # other than 0 and 1, and a block of state with a few words left.
    for pos, has_gauss, gauss in ((624, 0, 0.5), (0, 2, 0.25), (621, 1, -0.0), (622, 0, 0.5), (623, 2, -1.5)):
        yield case(f"pos={pos}, has_gauss={has_gauss}, gauss={gauss}", seeded,
                   lambda g, state=(pos, has_gauss, gauss): (
                       g.set_state(("MT19937", g.get_state()[1], *state)), getattr(g, short)(500))[1], kernel)
    for label, call in (
        (f"np.random.{short}(500)", lambda: getattr(np.random, short)(500)),
        (f"np.random.{method}(500)", lambda: getattr(np.random, method)(500)),
        *(() if normal else (("np.random.random(500)", lambda: np.random.random(500)),
                             ("np.random.ranf(500)", lambda: np.random.ranf(500)),
                             ("np.random.sample(size=500)", lambda: np.random.sample(size=500)))),
    ):
        for start, is_seeded in (("seeded", True), ("odd position", False)):
            yield Case(op, f"{label}, {start}", lambda: (None,),
                       lambda _, c=call, s=is_seeded: _global_with_state(c, s), kernel)
    if not normal:
        weights = np.arange(1.0, 1001.0) / 500500.0
        yield case("rs.choice(1000, 500, p=p)", seeded, lambda g: g.choice(1000, 500, p=weights), kernel)
    # Declined cases.
    for label, call in (
        (f"rs.{short}()", lambda g: getattr(g, short)()),
        ("size=None", lambda g: getattr(g, method)(None)),
        ("size=()", lambda g: getattr(g, method)(())),
        ("size=0", lambda g: getattr(g, method)(0)),
        ("size=[20, 20]", lambda g: getattr(g, method)([20, 20])),
        ("size=np.int64(500)", lambda g: getattr(g, method)(np.int64(500))),
        ("size=True", lambda g: getattr(g, method)(True)),
        ("rs.normal(size=500)", lambda g: g.normal(size=500)),
        ("rs.uniform(size=500)", lambda g: g.uniform(size=500)),
        ("rs.choice(1000, 500)", lambda g: g.choice(1000, 500)),
    ):
        yield case(label, seeded, call, None)
    for label, call in (
        (f"rs.{short}(-1)", lambda g: getattr(g, short)(-1)),
        (f"rs.{short}(500.0)", lambda g: getattr(g, short)(500.0)),
        ("size=(2**32, 2**32)", lambda g: getattr(g, method)((2**32, 2**32))),
        ("unknown keyword out=", lambda g: getattr(g, method)(500, out=np.empty(500))),
        ("two arguments", lambda g: getattr(g, method)(500, 500)),
    ):
        yield Case(op, label, lambda: (None,), lambda _, c=call: c(np.random.RandomState(SEED)), None)
    for label, make in (
        ("RandomState subclass", lambda: _RandomStateSubclass(SEED)),
        ("MT19937 subclass", lambda: np.random.RandomState(_MT19937Subclass(SEED))),
        ("BitGenerator PCG64", lambda: np.random.RandomState(np.random.PCG64(SEED))),
    ):
        yield case(label, make, lambda g: getattr(g, short)(500), None)


# Every operation that has a hook, with its exact cases.
OPERATIONS: dict[str, Callable[[], Iterator[Case]]] = {
    "argmax": partial(argext_cases, "argmax"),
    "argmin": partial(argext_cases, "argmin"),
    "clip": clip_cases,
    "compress": compress_cases,
    "maskfill": maskfill_cases,
    "scatter": scatter_cases,
    "nonzero": nonzero_cases,
    "cumsum": partial(cumsum_cases, False),
    "astype": astype_cases,
    "sum": sum_cases,
    "count_nonzero": count_nonzero_cases,
    "histogram": histogram_cases,
    "bincount": bincount_cases,
    "isin": isin_cases,
    "searchsorted": searchsorted_cases,
    "interp": interp_cases,
    "where": where_cases,
    "accumulate": accumulate_cases,
    "reduceat": reduceat_cases,
    "any": any_cases,
    "round": round_cases,
    "median": median_cases,
    "nanmean": partial(nan_cases, np.nanmean),
    "nanvar": nanvar_cases,
    "quantile": quantile_cases,
    "percentile": partial(quantile_cases, True),
    "unique": unique_cases,
    "inplace": inplace_cases,
    "compare": compare_cases,
    "remainder": remainder_cases,
    "arctan2": atan2_cases,
    **{f"bn.{function}": partial(bottleneck_cases, function) for function in BN_FUNCTIONS},
    "bn.nanmedian": nanmedian_cases,
    "argsort": argsort_cases,
    "sort": sort_cases,
    "lexsort": lexsort_cases,
    "ufunc": ufunc_cases,
    "take": take_cases,
    "take_along_axis": take_along_axis_cases,
    "nanargmax": nanargmax_cases,
    "mean": mean_cases,
    "var": var_cases,
    "std": std_cases,
    "flatnonzero": flatnonzero_cases,
    "ix_": ix_cases,
    "standard_normal": standard_normal_cases,
    "normal": normal_cases,
    "random": random_cases,
    "uniform": uniform_cases,
    "standard_exponential": standard_exponential_cases,
    "exponential": exponential_cases,
    "integers": integers_cases,
    "legacy_random_sample": partial(legacy_cases, "legacy_random_sample"),
    "legacy_standard_normal": partial(legacy_cases, "legacy_standard_normal"),
}

# Operations that have kernels which are not bit-identical to NumPy, with the
# cases that run under install(inexact=True).
INEXACT_OPERATIONS: dict[str, Callable[[], Iterator[Case]]] = {
    "cumsum": partial(cumsum_cases, True),
    "arctan2": partial(atan2_cases, True),
    "cos": partial(unary_inexact_cases, COS),
    "sin": partial(unary_inexact_cases, SIN),
    "exp": partial(unary_inexact_cases, EXP),
    "log": partial(unary_inexact_cases, LOG),
    "log1p": partial(unary_inexact_cases, LOG1P),
    "tanh": partial(unary_inexact_cases, TANH),
    "tan": partial(unary_inexact_cases, TAN),
    "erf": partial(scipy_inexact_cases, ERF),
    "erfc": partial(scipy_inexact_cases, ERFC),
    "expit": partial(scipy_inexact_cases, EXPIT),
    "hypot": hypot_inexact_cases,
    "cbrt": partial(unary_inexact_cases, CBRT),
    "power": power_inexact_cases,
    "fft": partial(fft_inexact_cases, "fft"),
    "ifft": partial(fft_inexact_cases, "ifft"),
    "rfft": partial(fft_inexact_cases, "rfft"),
    "irfft": partial(fft_inexact_cases, "irfft"),
    "fft2": partial(fft2_inexact_cases, "fft2"),
    "ifft2": partial(fft2_inexact_cases, "ifft2"),
    "rfft2": partial(fft2_inexact_cases, "rfft2"),
    "irfft2": partial(fft2_inexact_cases, "irfft2"),
}
