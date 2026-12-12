"""Generates the inputs a kernel is checked against.

A "case" is one call to the kernel: an element count, a placement in memory, a
set of values for the scalar arguments, and a "value class" for each input
argument. A value class is a recipe for an array, such as `nan_at` (random data
with a NaN at one index) or `all_true`.

Every case is fully determined by its description, so a failure can always be
rerun from the text the judge prints.
"""
from __future__ import annotations

import itertools
import zlib
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from .build import ARCH
from .memory import ARRANGEMENTS, ODD
from .spec import (DEFAULT_SCALARS, EDGES_CLASS, NAN_NEGATIVE, NAN_PATTERNS, NAN_PAYLOAD, NAN_SIGNALLING, SIZE_N,
                   In, InOut, Kernel, Times, drawn_class, element_count, np_dtype)

# --- Which sizes are tested -------------------------------------------------

# Every size from min_n up to this is tested, and "positional" classes are
# tried at every index. 65 is one past 64, the widest block a kernel is likely
# to process per step, so every leftover count is covered.
EXHAUSTIVE_MAX_N = 65
# Above the exhaustive range, powers of two from 2**7 to 2**22 (about four
# million) are tested, each with one less and one more.
MIN_POWER = 7
MAX_POWER = 22
# Arrays larger than this are slow to generate, so they get fewer cases.
LARGE_MIN_N = 65536
# Sizes far from any power of two, tested as well, so that a path that starts
# at a large size meets a count whose leftovers and search depth are not those
# of a power: one between each two sizes at which the search kernels change
# path on one architecture or the other (65,536, 262,144, 524,288 and
# 1,048,576), and two above the last. Their remainders modulo 64 are 3, 37,
# 49, 32 and 1.
OFF_POWER_SIZES = (200_003, 400_037, 777_777, 1_500_000, 3_000_001)
# Kernels with two inputs get every pairing of value classes up to this size.
CROSS_PRODUCT_MAX_N = 4096
# The field of a case description that names its scalar set.
SCALARS_FIELD = "scalars"
# The field of a case description that says the output buffer aliases an input.
ALIAS_FIELD = "alias"
ALIAS_TRUE = "true"
# Share of fresh random cases run with an aliased output when active on this arch.
ALIAS_FRESH_SHARE = 0.5

# --- Cases without `prepare` ------------------------------------------------

# The field of a case description that names the argument passed without its
# `prepare`: `unprepared=a`.
UNPREPARED_FIELD = "unprepared"
# Unprepared cases are tried at every size up to this, which covers the
# leftover counts of a kernel that works in groups of up to sixteen ...
UNPREPARED_SMALL_MAX_N = 17
# ... and at each power of two from 2**5 to 2**MAX_POWER with one less and
# one more, which covers the sizes where a kernel changes path (16, 64,
# 65,536, 262,144, 524,288 and 1,048,576 for the search kernels on one
# architecture or the other). Above LARGE_MIN_N only the two
# neighbours are kept, as in the thinner sweep of a scalar set: one is below
# such a size and one above it.
UNPREPARED_MIN_POWER = 5
# Unprepared cases alternate between these two arrangements: the buffers flush
# against the guard page after them, then before them.
UNPREPARED_ARRANGEMENTS = ARRANGEMENTS[:2]

# --- Fresh random cases -----------------------------------------------------

# How many extra cases are generated from a new seed on every run.
FRESH_CASE_COUNT = 400
# How many scalar sets a spec's `draw_scalars` draws from that seed on every
# run. Each gets the thinner sweep of a listed set, so each costs as much.
DRAWN_SET_COUNT = 4
# Most fresh cases are small; a share of them are larger.
FRESH_SMALL_MAX_N = 300
FRESH_LARGE_MAX_N = 5000
FRESH_LARGE_SHARE = 0.1

# --- Values used by the value classes ---------------------------------------

FLOAT_EQUAL_VALUE = 1.5      # every element, in the "equal" class
INT_EQUAL_VALUE = 7          # every element, in the integer "equal" class
TIE_DISTINCT_VALUES = 4      # few distinct values, so duplicates are common
DENORMAL_MULTIPLES = 50      # denormals are small multiples of the smallest one
INF_SHARE = 0.1              # share of +inf, and of -inf, in "inf_mix"
NAN_SHARE = 0.2              # share of NaN in "nan_some"
SPIKE_BACKGROUND = 1         # background is clipped to [-1, 1] ...
SPIKE_VALUE = 10             # ... so one element at +/-10 clearly stands out
BOOL_SPARSE_SHARE = 0.05     # share of True in "sparse"
BOOL_DENSE_SHARE = 0.95      # share of True in "dense"
EVEN_SHARE = 0.5             # a fair coin
# Dirty boolean value classes: mask bytes in [2, 255], which NumPy treats as
# True. The fixed bytes catch kernels that add bytes (2), test only the low bit
# (2, 128), test only the sign bit (2), or compare against 255.
DIRTY_SOME = "dirty_some"
DIRTY_ALL = "dirty_all"
DIRTY_AT = "dirty_at"
DIRTY_CLASSES = (DIRTY_SOME, DIRTY_ALL, DIRTY_AT)
DIRTY_BYTES = (2, 128, 255)
DIRTY_MIN_BYTE = 2
DIRTY_MAX_BYTE = 255
DIRTY_SHARE = 0.2            # share of dirty bytes in "dirty_some"
# The "exact_sum" class: whole numbers of at most this magnitude, or less where
# the element count needs it. Large enough to vary, small enough that every
# sum stays exact at the sizes the judge reaches (see _f_exact_sum).
EXACT_SUM_MAX = 1000
# The "edges" class: how many floating-point steps an element may lie from an
# edge, either side. Rounding moves a computed bin position or comparison by
# a step or two; four is the reach a review's fuzzer found enough.
EDGE_STEPS = 4
# Complex value-class constants: constant value for DC-cancellation tests,
# and large finite scale (below 2^768 decline threshold) for scaling tests.
COMPLEX_CONST_VALUE = 1.5 - 0.75j
COMPLEX_LARGE_SCALE = 1e150
COMPLEX64_LARGE_SCALE = 1e15

RANDOM = "random"
EXACT_SUM = "exact_sum"
# The class of each kind of data whose elements repeat one another, against
# which a class drawn from that data is tried at every size: a needle equal to
# an element inside a run of equal ones shows which side of the run a search
# answers, wherever the search cuts the run. Random booleans repeat already.
REPEATED_CLASS = {"f": "ties", "i": "small", "b": RANDOM, "c": "const"}


@dataclass
class _Recipe:
    """What a value-class function needs to build its array."""

    # NumPy dtype of the array to build.
    dt: np.dtype
    # Element count.
    n: int
    # Index of the interesting element, for positional classes. 0 otherwise.
    p: int
    # Random generator seeded from the case description.
    rng: np.random.Generator
    # The argument's default random array, which many classes modify.
    base: np.ndarray


# The NaN pattern classes (`nan_patterns` in a spec): the name of a pattern's
# scattered class is NAN_CLASS_PREFIX + pattern + NAN_SOME_SUFFIX, and of its
# positional class NAN_CLASS_PREFIX + pattern + NAN_AT_SUFFIX:
# `nan_payload_some`, `nan_payload_at`.
NAN_CLASS_PREFIX = "nan_"
NAN_SOME_SUFFIX = "_some"
NAN_AT_SUFFIX = "_at"
# Unsigned integer type of each float width, to write a NaN's bits without
# passing them through a floating-point register, which would quiet a
# signalling NaN (a float32 one converted to float64 and back, for one).
_BITS_TYPE = {4: np.uint32, 8: np.uint64}


# Value classes, keyed by (kind, class name), in definition order.
# kind is "f" for floats, "b" for booleans, "i" for integers.
_MAKERS: dict[tuple[str, str], Callable[[_Recipe], np.ndarray]] = {}
# Names of the classes that place one interesting element at a chosen index.
POSITIONAL: set[str] = set()
# The classes an argument gets only when its spec opts into them, by name:
# the NaN pattern classes, each mapped to its pattern. `classes` leaves them
# out; `arg_classes` adds those of the argument's `nan_patterns`.
OPT_IN: dict[str, str] = {}


def _value_class(kind: str, name: str, positional: bool = False):
    """Register a function as the value class `name` for one kind of data."""
    def register(fn):
        """Store the function in the registry and return it unchanged."""
        _MAKERS[(kind, name)] = fn
        if positional:
            POSITIONAL.add(name)
        return fn
    return register


def _spike_background(r: _Recipe) -> np.ndarray:
    """Return the base array clipped to a narrow range, ready to receive a spike."""
    return np.clip(r.base, -SPIKE_BACKGROUND, SPIKE_BACKGROUND)


def _with_value_at(r: _Recipe, value) -> np.ndarray:
    """Return a copy of the base array with one element replaced."""
    a = r.base.copy()
    a[r.p] = value
    return a


# --- Float value classes ----------------------------------------------------

@_value_class("f", RANDOM)
def _f_random(r):
    """Normally distributed values."""
    return r.base


@_value_class("f", "equal")
def _f_equal(r):
    """Every element the same."""
    return np.full(r.n, FLOAT_EQUAL_VALUE, r.dt)


@_value_class("f", "asc")
def _f_asc(r):
    """Sorted ascending."""
    return np.sort(r.base)


@_value_class("f", "desc")
def _f_desc(r):
    """Sorted descending."""
    return np.sort(r.base)[::-1].copy()


@_value_class("f", "ties")
def _f_ties(r):
    """Only a few distinct values, so most elements have duplicates."""
    return r.rng.integers(0, TIE_DISTINCT_VALUES, r.n).astype(r.dt)


@_value_class("f", "zeros")
def _f_zeros(r):
    """A mix of positive and negative zero."""
    return np.where(r.rng.random(r.n) < EVEN_SHARE, 0.0, -0.0).astype(r.dt)


@_value_class("f", "denormal")
def _f_denormal(r):
    """Denormal (subnormal) values of both signs."""
    multiples = r.rng.integers(-DENORMAL_MULTIPLES, DENORMAL_MULTIPLES, r.n)
    return (multiples * np.finfo(r.dt).smallest_subnormal).astype(r.dt)


@_value_class("f", "inf_mix")
def _f_inf_mix(r):
    """Random values with some positive and negative infinities."""
    a = r.base.copy()
    draw = r.rng.random(r.n)
    a[draw < INF_SHARE] = np.inf
    a[draw > 1 - INF_SHARE] = -np.inf
    return a


@_value_class("f", "nan_all")
def _f_nan_all(r):
    """Every element NaN."""
    return np.full(r.n, np.nan, r.dt)


@_value_class("f", "nan_some")
def _f_nan_some(r):
    """Random values with NaN scattered through them."""
    a = r.base.copy()
    a[r.rng.random(r.n) < NAN_SHARE] = np.nan
    return a


@_value_class("f", "extremes")
def _f_extremes(r):
    """The largest and smallest representable magnitudes, and zero."""
    info = np.finfo(r.dt)
    return r.rng.choice(np.array([info.max, -info.max, info.tiny, -info.tiny, 0.0], r.dt), r.n)


@_value_class("f", EXACT_SUM)
def _f_exact_sum(r):
    """Nonzero whole numbers whose every sum is exactly representable.

    A float type holds every whole number up to 2**digits exactly (2**24 for
    float32, 2**53 for float64). The magnitudes here are at most that divided
    by the element count, so the sum of any of the elements, taken in any
    order and grouped in any way, is a whole number within that range, and
    every addition on the way is exact. A sum, a running sum or a mean's
    total is then the same to the bit whatever order a kernel adds in, which
    is what lets a kernel with a tolerance be compared exactly on this data.
    No element is zero, so leaving any one out changes the sum.

    Raises:
        ValueError: The element count exceeds 2**digits, where even ones and
            minus ones could sum past the exact range.
    """
    digits = np.finfo(r.dt).nmant + 1
    largest = min(EXACT_SUM_MAX, 2**digits // max(r.n, 1))
    if largest < 1:
        raise ValueError(f"exact_sum: {r.n} elements can sum past 2**{digits}")
    magnitudes = r.rng.integers(1, largest, r.n, endpoint=True)
    signs = np.where(r.rng.random(r.n) < EVEN_SHARE, 1, -1)
    return (magnitudes * signs).astype(r.dt)


@_value_class("f", "nan_at", positional=True)
def _f_nan_at(r):
    """Random values with a single NaN at index p."""
    return _with_value_at(r, np.nan)


@_value_class("f", "max_at", positional=True)
def _f_max_at(r):
    """A clear maximum at index p."""
    a = _spike_background(r)
    a[r.p] = SPIKE_VALUE
    return a


@_value_class("f", "min_at", positional=True)
def _f_min_at(r):
    """A clear minimum at index p."""
    a = _spike_background(r)
    a[r.p] = -SPIKE_VALUE
    return a


@_value_class("f", "posinf_at", positional=True)
def _f_posinf_at(r):
    """Random values with positive infinity at index p."""
    return _with_value_at(r, np.inf)


@_value_class("f", "neginf_at", positional=True)
def _f_neginf_at(r):
    """Random values with negative infinity at index p."""
    return _with_value_at(r, -np.inf)


@_value_class("f", "two_max_at", positional=True)
def _f_two_max_at(r):
    """The same maximum at index p and at its mirror image, to test tie-breaking."""
    a = _spike_background(r)
    a[r.p] = SPIKE_VALUE
    a[r.n - 1 - r.p] = SPIKE_VALUE
    return a


@_value_class("f", "neg_zero_at", positional=True)
def _f_neg_zero_at(r):
    """Random values with a single negative zero at index p.

    The `zeros` class is nothing but zeros, so a kernel that treats an array
    with zeros in it as a special case never meets one zero among ordinary
    values there. This class is that case.
    """
    return _with_value_at(r, -0.0)


# --- NaN pattern classes, which a spec opts into ----------------------------

def nan_bits(dt: np.dtype, pattern: str, rng: np.random.Generator) -> int:
    """Return the bits of one NaN of a pattern, as an unsigned integer of the type's width.

    IEEE 754 binary formats: a NaN has every exponent bit set and a nonzero
    significand; the significand's top bit set makes it quiet, clear makes it
    signalling. The rest of the significand is the payload.

    Args:
        dt: float32 or float64.
        pattern: One of NAN_PATTERNS.
        rng: Generator the payload is drawn from.

    Returns:
        For NAN_PAYLOAD a positive quiet NaN with a payload drawn at random,
        never zero; for NAN_NEGATIVE the quiet NaN `-np.nan`, sign set and no
        payload; for NAN_SIGNALLING a positive signalling NaN with a payload
        drawn at random, never zero, since a zero one would be an infinity.

    Raises:
        ValueError: `pattern` is not one of NAN_PATTERNS.
    """
    info = np.finfo(dt)
    width = dt.itemsize * 8
    exponent = ((1 << info.nexp) - 1) << info.nmant
    quiet = 1 << (info.nmant - 1)
    payload = int(rng.integers(1, quiet))
    if pattern == NAN_PAYLOAD:
        return exponent | quiet | payload
    if pattern == NAN_NEGATIVE:
        return (1 << (width - 1)) | exponent | quiet
    if pattern == NAN_SIGNALLING:
        return exponent | payload
    raise ValueError(f"unknown NaN pattern {pattern!r}")


def _with_nan_bits(r: _Recipe, pattern: str, where: np.ndarray | int) -> np.ndarray:
    """Return a copy of the base array with NaNs of one pattern at some indices.

    Every NaN placed has the same bits, drawn once from the case's generator,
    so an array never holds two NaN patterns: a kernel whose domain is "one
    NaN pattern" (the running and reduced maxima) can opt in too.

    Args:
        r: The class's recipe.
        pattern: One of NAN_PATTERNS.
        where: A boolean mask or an index: where the NaNs go.

    Returns:
        The new array. The bits are written through an unsigned view, so a
        signalling NaN stays signalling.
    """
    a = r.base.copy()
    a.view(_BITS_TYPE[r.dt.itemsize])[where] = nan_bits(r.dt, pattern, r.rng)
    return a


def _nan_pattern_classes(pattern: str) -> None:
    """Register the scattered and the positional class of one NaN pattern, as opt-in classes.

    Args:
        pattern: One of NAN_PATTERNS.
    """
    some, at = nan_pattern_classes(pattern)

    def scattered(r):
        """Random values with NaNs of the pattern scattered through them, as `nan_some` places np.nan."""
        return _with_nan_bits(r, pattern, r.rng.random(r.n) < NAN_SHARE)

    def placed(r):
        """Random values with a single NaN of the pattern at index p."""
        return _with_nan_bits(r, pattern, r.p)

    _value_class("f", some)(scattered)
    _value_class("f", at, positional=True)(placed)
    OPT_IN[some] = OPT_IN[at] = pattern


def nan_pattern_classes(pattern: str) -> tuple[str, str]:
    """Return the names of a NaN pattern's two classes.

    Args:
        pattern: One of NAN_PATTERNS.

    Returns:
        (scattered, positional): `nan_<pattern>_some` and `nan_<pattern>_at`.
    """
    stem = NAN_CLASS_PREFIX + pattern
    return stem + NAN_SOME_SUFFIX, stem + NAN_AT_SUFFIX


for _pattern in NAN_PATTERNS:
    _nan_pattern_classes(_pattern)


# --- Boolean value classes --------------------------------------------------

@_value_class("b", RANDOM)
def _b_random(r):
    """True and False with equal probability."""
    return r.base


@_value_class("b", "all_false")
def _b_all_false(r):
    """Every element False."""
    return np.zeros(r.n, bool)


@_value_class("b", "all_true")
def _b_all_true(r):
    """Every element True."""
    return np.ones(r.n, bool)


@_value_class("b", "sparse")
def _b_sparse(r):
    """Mostly False."""
    return r.rng.random(r.n) < BOOL_SPARSE_SHARE


@_value_class("b", "dense")
def _b_dense(r):
    """Mostly True."""
    return r.rng.random(r.n) < BOOL_DENSE_SHARE


@_value_class("b", "alternating")
def _b_alternating(r):
    """False, True, False, True, ..."""
    return (np.arange(r.n) % 2).astype(bool)


@_value_class("b", "one_true_at", positional=True)
def _b_one_true_at(r):
    """All False except index p."""
    a = np.zeros(r.n, bool)
    a[r.p] = True
    return a


@_value_class("b", "one_false_at", positional=True)
def _b_one_false_at(r):
    """All True except index p."""
    a = np.ones(r.n, bool)
    a[r.p] = False
    return a


def _dirty_byte(rng: np.random.Generator) -> int:
    """Draw a boolean byte above 1: one of DIRTY_BYTES or a random byte in [2, 255].

    Args:
        rng: Random generator seeded from the case description.

    Returns:
        An integer byte in [DIRTY_MIN_BYTE, DIRTY_MAX_BYTE].
    """
    choices = (*DIRTY_BYTES, int(rng.integers(DIRTY_MIN_BYTE, DIRTY_MAX_BYTE, endpoint=True)))
    return choices[int(rng.integers(0, len(choices)))]


@_value_class("b", DIRTY_SOME)
def _b_dirty_some(r):
    """Random 0/1 booleans with bytes in [2, 255] scattered through them."""
    a = r.base.view(np.uint8).copy()
    a[r.rng.random(r.n) < DIRTY_SHARE] = _dirty_byte(r.rng)
    return a.view(np.bool_)


@_value_class("b", DIRTY_ALL)
def _b_dirty_all(r):
    """Every element a boolean byte above 1."""
    return np.full(r.n, _dirty_byte(r.rng), np.uint8).view(np.bool_)


@_value_class("b", DIRTY_AT, positional=True)
def _b_dirty_at(r):
    """Random 0/1 booleans with a single byte above 1 at index p."""
    a = r.base.view(np.uint8).copy()
    a[r.p] = _dirty_byte(r.rng)
    return a.view(np.bool_)


# --- Integer value classes --------------------------------------------------

@_value_class("i", RANDOM)
def _i_random(r):
    """Uniform over the whole range of the type."""
    return r.base


@_value_class("i", "small")
def _i_small(r):
    """Only a few distinct values, so most elements have duplicates."""
    return r.rng.integers(0, TIE_DISTINCT_VALUES, r.n).astype(r.dt)


@_value_class("i", "equal")
def _i_equal(r):
    """Every element the same."""
    return np.full(r.n, INT_EQUAL_VALUE, r.dt)


@_value_class("i", "asc")
def _i_asc(r):
    """Sorted ascending."""
    return np.sort(r.base)


@_value_class("i", "desc")
def _i_desc(r):
    """Sorted descending."""
    return np.sort(r.base)[::-1].copy()


@_value_class("i", "extremes")
def _i_extremes(r):
    """The minimum and maximum of the type, and zero."""
    info = np.iinfo(r.dt)
    return r.rng.choice(np.array([info.min, info.max, 0], r.dt), r.n)


@_value_class("i", "max_at", positional=True)
def _i_max_at(r):
    """The type's maximum at index p, over a background of half-range values."""
    a = (r.base // 2).astype(r.dt)
    a[r.p] = np.iinfo(r.dt).max
    return a


@_value_class("i", "min_at", positional=True)
def _i_min_at(r):
    """The type's minimum at index p, over a background of half-range values."""
    a = (r.base // 2).astype(r.dt)
    a[r.p] = np.iinfo(r.dt).min
    return a


# --- Complex value classes --------------------------------------------------

@_value_class("c", RANDOM)
def _c_random(r):
    """Standard normal real and imaginary components."""
    return r.base


@_value_class("c", "zeros")
def _c_zeros(r):
    """All zeros."""
    return np.zeros(r.n, r.dt)


@_value_class("c", "ones")
def _c_ones(r):
    """All 1+0j (DC spike, all other DFT bins cancel to zero)."""
    return np.ones(r.n, r.dt)


@_value_class("c", "const")
def _c_const(r):
    """Complex constant (DC spike with both components, all other bins zero)."""
    return np.full(r.n, COMPLEX_CONST_VALUE, r.dt)


@_value_class("c", "alternating")
def _c_alternating(r):
    """Alternating +1, -1 (Nyquist spike, all other DFT bins zero)."""
    signs = np.where(np.arange(r.n) % 2 == 0, 1.0, -1.0)
    return signs.astype(r.dt)


@_value_class("c", "impulse")
def _c_impulse(r):
    """Unit impulse at index 0 (flat unit spectrum)."""
    a = np.zeros(r.n, r.dt)
    if r.n > 0:
        a[0] = 1.0 + 0.0j
    return a


@_value_class("c", "pure_real")
def _c_pure_real(r):
    """Random real part, zero imaginary part."""
    return r.base.real.astype(r.dt)


@_value_class("c", "pure_imag")
def _c_pure_imag(r):
    """Zero real part, random imaginary part."""
    return (1j * r.base.imag).astype(r.dt)


@_value_class("c", "neg_zero")
def _c_neg_zero(r):
    """Negative zeros in both components."""
    return np.full(r.n, complex(-0.0, -0.0), r.dt)


@_value_class("c", "denormal")
def _c_denormal(r):
    """Subnormal real and imaginary components."""
    fdt = np.dtype(r.dt.type(0).real.dtype)
    tiny = np.finfo(fdt).smallest_subnormal
    re = r.rng.integers(-DENORMAL_MULTIPLES, DENORMAL_MULTIPLES, r.n) * tiny
    im = r.rng.integers(-DENORMAL_MULTIPLES, DENORMAL_MULTIPLES, r.n) * tiny
    return (re + 1j * im).astype(r.dt)


@_value_class("c", "large")
def _c_large(r):
    """Large finite complex values scaled safely below each dtype's decline threshold."""
    scale = COMPLEX64_LARGE_SCALE if r.dt == np.complex64 else COMPLEX_LARGE_SCALE
    return (r.base * scale).astype(r.dt)


@_value_class("c", "nan_some")
def _c_nan_some(r):
    """Random values with NaNs scattered in real or imaginary parts."""
    a = r.base.copy()
    mask = r.rng.random(r.n) < NAN_SHARE
    a[mask] = complex(np.nan, 0.0)
    return a


@_value_class("c", "inf_mix")
def _c_inf_mix(r):
    """Random values with positive and negative infinities."""
    a = r.base.copy()
    draw = r.rng.random(r.n)
    a[draw < INF_SHARE] = complex(np.inf, 0.0)
    a[draw > 1 - INF_SHARE] = complex(0.0, -np.inf)
    return a


@_value_class("c", "impulse_at", positional=True)
def _c_impulse_at(r):
    """Unit impulse at index p (pure complex sinusoid in spectrum)."""
    a = np.zeros(r.n, r.dt)
    a[r.p] = 1.0 + 0.0j
    return a


@_value_class("c", "nan_at", positional=True)
def _c_nan_at(r):
    """Random values with a single NaN at index p."""
    return _with_value_at(r, complex(np.nan, 0.0))


@_value_class("c", "inf_at", positional=True)
def _c_inf_at(r):
    """Random values with a single infinity at index p."""
    return _with_value_at(r, complex(np.inf, 0.0))


# --- Building inputs --------------------------------------------------------

def _kind(dtype: np.dtype) -> str:
    """Map a NumPy dtype to the kind used to look up value classes."""
    return "i" if dtype.kind in "iu" else dtype.kind


def classes(dtype_name: str) -> tuple[list[str], list[str]]:
    """Return the (plain, positional) general value-class names for a spec type.

    The NaN pattern classes (OPT_IN) and dirty boolean classes (DIRTY_CLASSES)
    are left out here; `arg_classes` adds them per input argument.
    """
    kind = _kind(np_dtype(dtype_name))
    names = [name for (k, name) in _MAKERS if k == kind and name not in OPT_IN and name not in DIRTY_CLASSES]
    return ([n for n in names if n not in POSITIONAL], [n for n in names if n in POSITIONAL])


def arg_classes(arg: In | InOut) -> tuple[list[str], list[str]]:
    """Return the (plain, positional) value-class names for one argument.

    Args:
        arg: The input argument.

    Returns:
        The classes of the argument's type, plus DIRTY_CLASSES for boolean
        inputs, plus the scattered and positional classes of each pattern in
        `arg.resolved_nan_patterns` (all of NAN_PATTERNS for float inputs
        unless opted out), then the classes the spec gives this argument alone,
        then EDGES_CLASS when it has `edges`, and last the class drawn from
        another argument when it has `draws_from`. Returns empty lists for a
        `fixed` input table.

    Raises:
        ValueError: If one of the argument's own classes has the name of a
            class of its type, which would make a case description ambiguous.
    """
    if getattr(arg, "fixed", None) is not None:
        return [], []
    plain, positional = classes(arg.dtype)
    if arg.dtype == "bool":
        plain.extend((DIRTY_SOME, DIRTY_ALL))
        positional.append(DIRTY_AT)
    for pattern in arg.resolved_nan_patterns:
        some, at = nan_pattern_classes(pattern)
        plain.append(some)
        positional.append(at)
    own = list(arg.classes or {})
    if arg.edges is not None:
        own.append(EDGES_CLASS)
    if drawn_class(arg):
        own.append(drawn_class(arg))
    clash = sorted(set(own) & (set(plain + positional) | set(OPT_IN) | set(DIRTY_CLASSES)))
    if clash:
        raise ValueError(f"argument {arg.name!r}: value class {clash[0]!r} already exists for {arg.dtype}")
    return plain + own, positional


def repeated_class(dtype_name: str) -> str:
    """Return the value class of a spec type whose elements repeat one another.

    Args:
        dtype_name: A spec type name such as `f64`.

    Returns:
        The name of the class, from REPEATED_CLASS.
    """
    return REPEATED_CLASS[_kind(np_dtype(dtype_name))]


def _crc(text: str) -> int:
    """Hash a string to an integer that is stable across runs, for seeding."""
    return zlib.crc32(text.encode())


def base(dtype_name: str, n: int, seed: int, arg: str) -> np.ndarray:
    """Return the default random array for an argument.

    The same (type, size, seed, argument name) always gives the same array.
    """
    dt = np_dtype(dtype_name)
    rng = np.random.default_rng([seed, n, _crc(arg)])
    kind = _kind(dt)
    if kind == "f":
        return rng.standard_normal(n).astype(dt)
    if kind == "c":
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
    if kind == "b":
        return rng.random(n) < EVEN_SHARE
    info = np.iinfo(dt)
    return rng.integers(info.min, info.max, n, dtype=dt, endpoint=True)


def make(dtype_name: str, cls: str, p: int, n: int, seed: int, arg: str,
         base_arr: np.ndarray) -> np.ndarray:
    """Build the array for one argument from its value class."""
    dt = np_dtype(dtype_name)
    rng = np.random.default_rng([seed, n, _crc(arg), _crc(cls)])
    return _MAKERS[(_kind(dt), cls)](_Recipe(dt, n, p, rng, base_arr))


@dataclass(frozen=True)
class Case:
    """One call to the kernel, described completely enough to reproduce it."""

    # Element count.
    n: int
    # Where the buffers sit in memory: one of memory.ARRANGEMENTS.
    arr: str
    # Seed all random data in the case is derived from.
    seed: int
    # One (argument name, value class, index) per input argument. The index
    # only matters for positional classes.
    picks: tuple[tuple[str, str, int], ...]
    # Which of the kernel's scalar sets supplies the scalar arguments.
    scalars: str = DEFAULT_SCALARS
    # Name of the input argument passed without its `prepare`, or None. Such a
    # case checks memory safety and the calling convention, and its result is
    # not compared with the oracle.
    unprepared: str | None = None
    # True when the kernel's output buffer aliases the input its spec names
    # (`Out(..., alias=...)`), so both arguments point at the same writable buffer.
    alias: bool = False

    def __str__(self) -> str:
        """Format as the text the judge prints and `--case` accepts.

        The scalar set is left out when it is the default one, the unprepared
        argument when there is none, and `alias` when False, so a kernel
        without them prints exactly what it always did.
        """
        parts = [f"n={self.n}", f"arr={self.arr}", f"seed={self.seed}"]
        if self.scalars != DEFAULT_SCALARS:
            parts.append(f"{SCALARS_FIELD}={self.scalars}")
        if self.unprepared:
            parts.append(f"{UNPREPARED_FIELD}={self.unprepared}")
        if self.alias:
            parts.append(f"{ALIAS_FIELD}={ALIAS_TRUE}")
        for arg, cls, p in self.picks:
            parts.append(f"{arg}={cls}@{p}" if cls in POSITIONAL else f"{arg}={cls}")
        return " ".join(parts)

    @staticmethod
    def parse(text: str) -> "Case":
        """Rebuild a case from the text produced by `__str__`."""
        fields = dict(part.split("=", 1) for part in text.split())
        n, arr, seed = int(fields.pop("n")), fields.pop("arr"), int(fields.pop("seed"))
        scalars = fields.pop(SCALARS_FIELD, DEFAULT_SCALARS)
        unprepared = fields.pop(UNPREPARED_FIELD, None)
        alias_raw = fields.pop(ALIAS_FIELD, None)
        if alias_raw not in (None, ALIAS_TRUE):
            raise ValueError(f"invalid {ALIAS_FIELD} value {alias_raw!r}; expected {ALIAS_TRUE!r}")
        alias = alias_raw == ALIAS_TRUE
        picks = []
        for arg, value in fields.items():
            cls, _, p = value.partition("@")
            picks.append((arg, cls, int(p or 0)))
        return Case(n, arr, seed, tuple(picks), scalars, unprepared, alias)


# First element of the key under which `build_inputs` keeps a prepared or fixed array in its cache.
_PREPARED = "prepared"
_FIXED = "fixed"


def _build_order(ins: list) -> list:
    """Return the input arguments in the order their arrays are built.

    Args:
        ins: The kernel's input arguments, in argument order.

    Returns:
        The same arguments, every one that draws from another after all
        those that do not, so a source is always built before the arguments
        drawn from it. Otherwise in argument order.
    """
    return [a for a in ins if not a.draws_from] + [a for a in ins if a.draws_from]


def _draw(source: np.ndarray, count: int, rng: np.random.Generator,
          base_arr: np.ndarray) -> np.ndarray:
    """Build an array of elements of another argument, at random indices.

    Args:
        source: The other argument's array, as the kernel receives it.
        count: Element count of the array to build.
        rng: Random generator seeded from the case description.
        base_arr: The drawing argument's default random array, returned when
            the source has no element to draw.

    Returns:
        `count` elements of `source`, drawn with replacement.
    """
    if source.size == 0:
        return base_arr
    return source[rng.integers(0, source.size, count)]


def near_edges(edges, dtype_name: str, count: int, rng: np.random.Generator) -> np.ndarray:
    """Build an array of values on and next to a kernel's edges: the `edges` class.

    Args:
        edges: The values at which the kernel's answer changes, as the spec's
            `edges` function returned them for the case's scalars. At least one.
        dtype_name: The argument's spec type, `f32` or `f64`. The edges are
            rounded to it first, which is what the kernel compares with.
        count: Element count of the array to build.
        rng: Random generator seeded from the case description.

    Returns:
        `count` elements, each an edge chosen at random, moved by a whole
        number of floating-point steps drawn from -EDGE_STEPS to EDGE_STEPS:
        one element in 2 * EDGE_STEPS + 1 sits on an edge exactly.

    Raises:
        ValueError: `edges` is empty.
    """
    dt = np_dtype(dtype_name)
    # An edge beyond the type's range rounds to an infinity, whose neighbour
    # towards zero is the largest finite value: still a value next to it.
    with np.errstate(over="ignore"):
        points = np.asarray(edges, dtype=np.float64).ravel().astype(dt)
    if points.size == 0:
        raise ValueError("edges: the spec's function returned no values")
    values = points[rng.integers(0, points.size, count)]
    steps = rng.integers(-EDGE_STEPS, EDGE_STEPS, count, endpoint=True)
    up, down = dt.type(np.inf), dt.type(-np.inf)
    # A step up from the largest finite value is an infinity, the value next to it.
    with np.errstate(over="ignore"):
        for step in range(1, EDGE_STEPS + 1):
            values = np.where(steps >= step, np.nextafter(values, up), values)
            values = np.where(steps <= -step, np.nextafter(values, down), values)
    return values.astype(dt)


def build_inputs(k: Kernel, case: Case, cache: dict | None = None) -> dict[str, np.ndarray]:
    """Build the input arrays for a case, keyed by argument name.

    Args:
        k: The kernel's spec.
        case: The case to build inputs for.
        cache: Arrays kept between cases that share an element count, or None
            to build everything afresh. It holds each argument's base random
            array, and every array each argument's `prepare` produced at this
            size, by value class: most cases of one size differ in one
            argument only, and preparing the others again (sorting four
            million elements, for example) would be most of the cost of the
            check. The caller empties it when the element count changes.

    Returns:
        One contiguous array per In or InOut argument, by argument name. The
        arrays may be shared with the cache and with other cases, so they
        must not be modified.
    """
    picks = {arg: (cls, p) for arg, cls, p in case.picks}
    scalars = k.scalar_values(case.scalars)
    inputs = {}
    for a in _build_order(k.ins):
        count = element_count(a, case.n, scalars=scalars)
        if getattr(a, "fixed", None) is not None:
            fixed_key = (_FIXED, a.name, count, case.scalars)
            if cache is not None and fixed_key in cache:
                inputs[a.name] = cache[fixed_key]
            else:
                made = np.ascontiguousarray(a.fixed(case.n, scalars), np_dtype(a.dtype))
                if len(made) != count:
                    raise ValueError(f"{k.name}: fixed input {a.name} returned {len(made)} elements, expected {count}")
                inputs[a.name] = made
                if cache is not None:
                    cache[fixed_key] = made
            continue
        key = (a.name, count, case.seed)
        if cache is not None and key in cache:
            base_arr = cache[key]
        else:
            base_arr = base(a.dtype, count, case.seed, a.name)
            if cache is not None:
                cache[key] = base_arr
        cls, p = picks.get(a.name, (RANDOM, 0))
        if cls in POSITIONAL and count == 0:
            # There is no element to place: an empty buffer is empty in every class.
            cls = RANDOM
        # A positional class picks its index from the case's element count; a
        # buffer of a fixed length may be shorter than that.
        p = p % count if count else 0
        # A drawn argument depends on its source's class too, so only the
        # arrays of the others are kept. An unprepared array costs nothing to
        # make again, and must not be taken for the prepared one. Values on
        # the edges depend on the scalar set, which the key does not name.
        unprepared = case.unprepared == a.name
        on_edges = cls == EDGES_CLASS and a.edges is not None
        keep = (cache is not None and a.prepare is not None and not a.draws_from and not unprepared
                and not on_edges)
        kept_key = (_PREPARED, a.name, cls, p, count, case.seed)
        if keep and kept_key in cache:
            inputs[a.name] = cache[kept_key]
            continue
        if cls == drawn_class(a):
            rng = np.random.default_rng([case.seed, count, _crc(a.name), _crc(cls)])
            made = _draw(inputs[a.draws_from], count, rng, base_arr)
        elif on_edges:
            rng = np.random.default_rng([case.seed, count, _crc(a.name), _crc(cls)])
            edges = a.edges(*k.oracle_scalars(case.scalars))
            made = near_edges(edges, a.dtype, count, rng)
        elif a.classes and cls in a.classes:
            # A class the spec gives this argument alone: built from the
            # argument's default random array by the spec's own function.
            made = a.classes[cls](base_arr)
        else:
            made = make(a.dtype, cls, p, count, case.seed, a.name, base_arr)
        inputs[a.name] = finish_input(a, made, unprepared)
        if keep:
            cache[kept_key] = inputs[a.name]
    return {a.name: inputs[a.name] for a in k.ins}


def finish_input(arg: In | InOut, values: np.ndarray, unprepared: bool = False) -> np.ndarray:
    """Give an input array the layout and order its argument requires.

    Args:
        arg: The argument the array is for.
        values: The array as generated.
        unprepared: Leave out the argument's `prepare`, for a case that
            checks memory safety only. The argument's `unprepared` function
            is applied instead when it is one.

    Returns:
        A contiguous array of the argument's type, passed through the
        argument's `prepare` function when the spec gives one, or through
        what replaces it when `unprepared`.
    """
    array = np.ascontiguousarray(values, np_dtype(arg.dtype))
    prepare = arg.prepare
    if unprepared:
        prepare = arg.unprepared if callable(arg.unprepared) else None
    if prepare is None:
        return array
    return np.ascontiguousarray(prepare(array), np_dtype(arg.dtype))


def default_input(arg: In | InOut, n: int, seed: int,
                  scalars: dict[str, int | float] | None = None, cls: str = RANDOM) -> np.ndarray:
    """Build the array for an argument as used for timing: random data, or one plain value class of it.

    Args:
        arg: The argument the array is for.
        n: The value of the kernel's Size argument.
        seed: Seed of the random data.
        scalars: The scalar values of the call, by argument name. Needed only
            for an argument whose length is given by a Scalar.
        cls: The value class to build, from a timed scalar set's
            `timed_classes`: a plain class of the argument's type. RANDOM
            for the default random data.

    Returns:
        Data of the argument's length in the class asked for, prepared as the
        spec asks: the array a checked case with this class, size and seed
        is given.
    """
    count = element_count(arg, n, scalars=scalars)
    if getattr(arg, "fixed", None) is not None:
        return np.ascontiguousarray(arg.fixed(n, scalars or {}), np_dtype(arg.dtype))
    made = base(arg.dtype, count, seed, arg.name)
    if cls != RANDOM:
        made = make(arg.dtype, cls, 0, count, seed, arg.name, made)
    return finish_input(arg, made)


# --- Enumerating cases ------------------------------------------------------

def sizes(min_n: int, max_n: int | None = None,
          valid_n: Callable[[int], bool] | None = None,
          extra_sizes: tuple[int, ...] = ()) -> list[int]:
    """Return the element counts to test: every small size, then powers of two with neighbours, OFF_POWER_SIZES, and extra_sizes.

    Args:
        min_n: Smallest count to include.
        max_n: Largest count to include, or None for no limit.
        valid_n: Optional predicate restricting counts to a kernel's size domain.
        extra_sizes: Additional counts requested by the spec.

    Returns:
        The counts, ascending.
    """
    out = set(range(min_n, EXHAUSTIVE_MAX_N + 1)) | set(OFF_POWER_SIZES) | set(extra_sizes)
    for power in range(MIN_POWER, MAX_POWER + 1):
        out |= {2**power - 1, 2**power, 2**power + 1}
    return sorted(s for s in out if s >= min_n and (max_n is None or s <= max_n)
                  and (valid_n is None or valid_n(s)))


def is_large_power(n: int) -> bool:
    """Return whether a size is a power of two above LARGE_MIN_N.

    The thinner sweeps leave these sizes out: generating arrays is most of
    what a large size costs, and the power's two neighbours, which the sweeps
    keep, lie either side of any path boundary at the power.

    Args:
        n: An element count.

    Returns:
        True for 131,072, 262,144 and the other powers above LARGE_MIN_N.
    """
    return n > LARGE_MIN_N and n & (n - 1) == 0


def large_turn(n: int, valid_n: Callable[[int], bool] | None = None,
               extra_sizes: tuple[int, ...] = ()) -> int:
    """Return the turn of a size above LARGE_MIN_N in the rotation of value classes.

    Above LARGE_MIN_N each argument keeps few classes, and more of its
    classes are taken in turn at each size, so that every class meets a
    large size (see _single_argument_cases). The turn counts the sizes the
    thinner sweeps keep there, LARGE_TURNS of them, so that a scalar set
    meets every class of a list no longer than that. A power of two takes
    the turn of the size after it (unless `valid_n` restricts sizes, in which
    case every valid size above LARGE_MIN_N counts).

    Args:
        n: An element count above LARGE_MIN_N.
        valid_n: Optional predicate restricting sizes to the kernel's domain.
        extra_sizes: Additional counts requested by the spec.

    Returns:
        How many sizes of the thinner sweep lie above LARGE_MIN_N and below `n`.
    """
    return sum(1 for s in sizes(LARGE_MIN_N + 1, n - 1, valid_n, extra_sizes)
               if valid_n is not None or not is_large_power(s))


# How many turns the rotation of classes above LARGE_MIN_N has: the sizes
# there that the thinner sweeps keep, the neighbours of each power of two and
# OFF_POWER_SIZES.
LARGE_TURNS = sum(1 for s in sizes(LARGE_MIN_N + 1) if not is_large_power(s))


def _thin_pick(plain: list[str], positional: list[str], turn: int, set_index: int,
               turns: int) -> tuple[list[str], list[str]]:
    """Return the one class a further scalar set adds for an argument at a size above LARGE_MIN_N.

    The plain and the positional classes rotate as one list. Where that list
    is no longer than the sweep's turns, every set takes the same class at a size,
    so an array prepared for one serves the others, and each set meets every
    class. Where it is longer by k classes, the sets take turns among k + 1
    starting points, one place apart, so that each misses k classes, the
    sets between them meet every class, and a size prepares no more than
    k + 1 arrays of the argument for all its sets.

    Args:
        plain: The argument's plain classes that take turns.
        positional: Its positional classes.
        turn: The size's turn, from `large_turn`.
        set_index: The scalar set's position among the sets of the sweep,
            the default one 0.
        turns: How many turns the sweep has: LARGE_TURNS, or fewer above a
            spec's `check_max_n`.

    Returns:
        (plain, positional): one of them holds the class, the other is empty.
    """
    pool = plain + positional
    if not pool:
        return [], []
    surplus = len(pool) - turns
    shift = set_index % (surplus + 1) if surplus > 0 else 0
    cls = pool[(turn + shift) % len(pool)]
    return ([], [cls]) if cls in positional else ([cls], [])


def _in_turn(pool: list[str], turn: int) -> list[str]:
    """Return the class of a list whose turn it is, alone in a list.

    Args:
        pool: The classes to rotate through, in their usual order.
        turn: The size's turn, from `large_turn`.

    Returns:
        One class, or none when the pool is empty.
    """
    return [pool[turn % len(pool)]] if pool else []


def _positions(n: int, thin: bool = False) -> list[int]:
    """Return the indices at which positional classes place their element.

    Args:
        n: Element count of the case.
        thin: Use the first, middle and last index even at small sizes, where
            every index is tried otherwise.

    Returns:
        The indices, ascending and without repeats.
    """
    if n <= EXHAUSTIVE_MAX_N and not thin:
        return list(range(n))
    return sorted({0, n // 2, n - 1}) if n else []


def _single_argument_cases(k: Kernel, n: int, seed: int, scalars: str, thin: bool,
                           set_index: int = 0, turn_from: int = 0, turns: int = LARGE_TURNS,
                           alias: bool = False) -> Iterator[Case]:
    """Yield the cases of one size in which one argument at a time leaves random data.

    Args:
        k: The kernel's spec.
        n: Element count.
        seed: Seed of the cases' random data.
        scalars: Name of the scalar set the cases use.
        thin: Yield the reduced sweep: one arrangement per case instead of
            every one, and three indices per positional class.
        set_index: The scalar set's position among the sets of the sweep,
            which shifts the turns of an argument with more classes than
            LARGE_TURNS (_thin_pick).
        turn_from: The turn of the first size above LARGE_MIN_N the sweep
            runs, so that a sweep that starts higher up, above a spec's
            `check_max_n`, still begins its rotation with the first class.
        turns: How many turns the sweep has above LARGE_MIN_N (_thin_pick).
        alias: True when every yielded case runs with the spec's aliased output.

    Returns:
        An iterator over the cases. Above LARGE_MIN_N, where large arrays
        are slow to generate, each argument keeps `random` and the classes
        of the spec's `exact_on`. The full sweep adds the plain class whose
        turn it is at this size (`large_turn`), and its first positional
        class and the positional class whose turn it is, each at the first,
        middle and last index: every class meets a large size there. The
        thinner sweep adds one class, plain or positional (_thin_pick), a
        positional one at the middle index.
    """
    ins = k.oracle_ins
    exhaustive, large = n <= EXHAUSTIVE_MAX_N, n > LARGE_MIN_N
    # Small sizes are tried in every arrangement; larger ones only flush
    # against each guard page, and with every element at an odd address
    # once per size, on random data (below).
    arrangements = ARRANGEMENTS if exhaustive else ARRANGEMENTS[:2]
    scalar_values = k.scalar_values(scalars)
    turn = large_turn(n, k.valid_n, k.extra_sizes) - turn_from if large else 0
    emitted = 0
    for a in ins:
        plain, positional = arg_classes(a)
        if large:
            # A class the spec compares exactly on is kept: a tolerance is
            # widest at the largest sizes, and there that class is the only
            # one that can tell a wrong sum from a reordered one. A drawn
            # class is left to _drawn_cases, which tries it at every size.
            exact = [cls for cls in plain[1:] if cls in k.exact_classes]
            others = [cls for cls in plain[1:] if cls not in exact and cls != drawn_class(a)]
            if thin:
                extra, positional = _thin_pick(others, positional, turn, set_index, turns)
            else:
                extra = _in_turn(others, turn)
                positional = list(dict.fromkeys(positional[:1] + _in_turn(positional, turn)))
            plain = plain[:1] + exact + extra
        for cls in plain:
            # The thin sweep rotates through the arrangements instead of trying all.
            chosen = [arrangements[(emitted + n) % len(arrangements)]] if thin else arrangements
            for arr in chosen:
                yield _case(ins, n, arr, seed, scalars, {a.name: (cls, 0)}, alias=alias)
                emitted += 1
            if not exhaustive and cls == RANDOM and a is ins[0]:
                # Every argument random, every buffer at an odd byte: a path
                # that starts at a larger size meets elements not aligned to
                # their size. Once per size, since the case is the same
                # whichever argument it is counted under. Not in `emitted`,
                # so the rotation of the other cases stays as it was.
                yield _case(ins, n, ODD, seed, scalars, {}, alias=alias)
        # The interesting element is placed by the buffer's own length, which
        # is not `n` for a buffer sized by a scalar or by a fixed number.
        count = element_count(a, n, scalars=scalar_values)
        # The thinner sweep places it in the middle only at a large size: what
        # no other case reaches there is a path well into the array.
        places = ([count // 2] if count else []) if large and thin else _positions(count, thin)
        for cls in positional:
            for i, p in enumerate(places):
                # Rotate through arrangements so each index meets several.
                arr = arrangements[(p + n) % len(arrangements)] if exhaustive \
                    else arrangements[(i + turn) % len(arrangements)]
                yield _case(ins, n, arr, seed, scalars, {a.name: (cls, p)}, alias=alias)


def _case(ins: list, n: int, arr: str, seed: int, scalars: str, chosen: dict,
          alias: bool = False) -> Case:
    """Build a case in which the arguments not in `chosen` get random data.

    Args:
        ins: The kernel's input arguments.
        n: Element count.
        arr: Memory arrangement.
        seed: Seed of the case's random data.
        scalars: Name of the scalar set.
        chosen: Argument name -> (value class, index) for the arguments that
            do not get random data.
        alias: True when the output buffer aliases the input named by the spec.

    Returns:
        The case.
    """
    picks = tuple((a.name, *chosen.get(a.name, (RANDOM, 0))) for a in ins)
    return Case(n, arr, seed, picks, scalars, alias=alias)


def _drawn_cases(k: Kernel, n: int, seed: int, scalars: str, thin: bool) -> Iterator[Case]:
    """Yield the cases of one size that the other sweeps leave out for a drawn class.

    A class drawn from another argument is in its argument's list of classes,
    so the single-argument sweep tries it with the source random, and the
    pairings with every class of the source. These cases add the source's
    class of repeated values at every size and in every scalar set, and the
    random source above LARGE_MIN_N, where the single-argument sweep keeps
    a few classes of each argument and never the drawn one.

    Args:
        k: The kernel's spec.
        n: Element count.
        seed: Seed of the cases' random data.
        scalars: Name of the scalar set the cases use.
        thin: Whether this is the thinner sweep of a further scalar set.

    Returns:
        An iterator over the cases, one memory arrangement each.
    """
    ins = k.oracle_ins
    paired = not thin and n <= CROSS_PRODUCT_MAX_N and len(ins) == 2
    by_name = {a.name: a for a in ins}
    for a in ins:
        if not a.draws_from:
            continue
        source = by_name[a.draws_from]
        sources = [] if paired else [repeated_class(source.dtype)]
        if n > LARGE_MIN_N:
            sources.append(RANDOM)
        for i, cls in enumerate(dict.fromkeys(sources)):
            arr = ARRANGEMENTS[(i + n) % len(ARRANGEMENTS)]
            yield _case(ins, n, arr, seed, scalars,
                        {source.name: (cls, 0), a.name: (drawn_class(a), 0)})


def fixed_cases(k: Kernel, seed: int = 1, drawn: list[str] | tuple[str, ...] = (),
                arch: str = ARCH) -> Iterator[Case]:
    """Yield the fixed set of cases, identical on every run, and the sweeps of a run's drawn scalar sets.

    For each size and each input argument, every value class is tried while the
    other arguments hold random data. Kernels with two inputs also get every
    pairing of plain classes at small and medium sizes.

    That full sweep runs with the default scalar values. Every further scalar
    set gets a thinner one: the same value classes at the same sizes (less the
    exact powers of two above LARGE_MIN_N), but one memory arrangement per case,
    three indices per positional class, and no pairings.
    An argument drawn from another is also tried, at every size and in every
    scalar set, against the source's class of repeated values.
    A scalar chooses a path through the kernel; what has to be shown is that
    each path handles every size and every kind of value, not that it does so
    at every index a second time. Above LARGE_MIN_N each argument keeps
    `random`, the classes of the spec's `exact_on`, and classes taken in
    turn: a plain and a positional one in the full sweep, one of either in
    the thinner (see _single_argument_cases).

    When the spec declares an aliased output active on `arch`
    (`k.alias_active(arch)`), each size and scalar set also gets the thinner
    single-argument sweep with `alias=True`, reusing the size's cached arrays.

    The scalar sets the run drew (`drawn`) get the thinner sweep as well,
    after the listed sets of each size. Their cases share the listed sets'
    seed of data, so the arrays of a size serve them too; only their scalar
    values are new.

    The cases come size by size, every scalar set of one size before the next
    size, so that the arrays of a size are generated once and shared.

    Args:
        k: The kernel's spec.
        seed: Seed of the cases' random data.
        drawn: Names of the scalar sets drawn for this run, from
            `Kernel.drawn_set_names`. Empty for the fixed cases alone.
        arch: Architecture being checked, which decides whether an `on=`-scoped
            `alias` output is active.

    Returns:
        An iterator over the cases.

    Raises:
        ValueError: A class of the spec's `exact_on` is not a plain value
            class of any floating-point input.
    """
    check_exact_classes(k)
    check_timed_classes(k)
    ins = k.oracle_ins
    alias_active = k.alias_active(arch)
    # A spec's `check_max_n`, `valid_n` or `extra_sizes` can change the sweep's turns.
    checked = sizes(k.min_n, k.check_max_n, k.valid_n, k.extra_sizes)
    turns = sum(1 for n in checked if n > LARGE_MIN_N and (k.valid_n is not None or not is_large_power(n)))
    for n in checked:
        for set_index, scalars in enumerate([*k.scalar_set_names, *drawn]):
            thin = scalars != DEFAULT_SCALARS
            if thin and k.valid_n is None and is_large_power(n):
                # Large sizes near a power of two come in threes: the power,
                # one less and one more. Generating them is most of what a
                # scalar set costs, so the thin sweep keeps the two
                # neighbours, which leave a tail.
                continue
            yield from _single_argument_cases(k, n, seed, scalars, thin, set_index, turns=turns)
            yield from _drawn_cases(k, n, seed, scalars, thin)
            if alias_active:
                yield from _single_argument_cases(k, n, seed, scalars, thin=True, set_index=set_index,
                                                  turns=turns, alias=True)
            if len(ins) == 2 and n <= CROSS_PRODUCT_MAX_N and not thin:
                first, second = ins
                for c1 in arg_classes(first)[0]:
                    for c2 in arg_classes(second)[0]:
                        yield _case(ins, n, ARRANGEMENTS[n % 2], seed, scalars,
                                    {first.name: (c1, 0), second.name: (c2, 0)})


def large_sizes(k: Kernel) -> list[int]:
    """Return the element counts above the spec's `check_max_n` at which large cases are compared.

    Args:
        k: The kernel's spec.

    Returns:
        The sizes of `sizes` above the cap, without the exact powers of two
        above LARGE_MIN_N (`is_large_power`): the two neighbours of such a
        power lie either side of a path boundary there, as in the thin sweep
        of a scalar set. Ascending; empty for a spec without `large_checks`.
    """
    if not k.large_checks or k.check_max_n is None:
        return []
    return [n for n in sizes(k.min_n, valid_n=k.valid_n, extra_sizes=k.extra_sizes)
            if n > k.check_max_n and (k.valid_n is not None or not is_large_power(n))]


def _small_input_cases(k: Kernel, n: int, seed: int, scalars: str) -> Iterator[Case]:
    """Yield every value class of each input whose length does not follow `n`, the other inputs random.

    Such an input is sized by a scalar or fixed, so its arrays stay small at
    any `n`, and it is what a large-array path handles element by element:
    `interp`'s queries, a search's needles. Out of range, NaN, infinite and
    repeated values in it reach the path only this way above LARGE_MIN_N,
    where the sweep keeps a few classes per argument, taken in turn.

    Args:
        k: The kernel's spec.
        n: Element count.
        seed: Seed of the cases' random data.
        scalars: Name of the scalar set the cases use.

    Returns:
        An iterator over the cases: every plain class, and every positional
        class at the first, middle and last index of the input's own length,
        one memory arrangement per case, alternating between the two that
        put the buffers flush against a guard page.
    """
    scalar_values = k.scalar_values(scalars)
    arrangements = ARRANGEMENTS[:2]
    emitted = 0
    for a in k.oracle_ins:
        if a.len == SIZE_N:
            continue
        plain, positional = arg_classes(a)
        count = element_count(a, n, scalars=scalar_values)
        chosen = [(cls, 0) for cls in plain] + [(cls, p) for cls in positional for p in _positions(count, thin=True)]
        for cls, p in chosen:
            yield _case(k.oracle_ins, n, arrangements[emitted % len(arrangements)], seed, scalars, {a.name: (cls, p)})
            emitted += 1


def large_cases(k: Kernel, seed: int = 1, drawn: list[str] | tuple[str, ...] = (),
                arch: str = ARCH) -> Iterator[Case]:
    """Yield the compared cases above `check_max_n` of a spec with `large_checks`.

    At each size of `large_sizes`, in every scalar set, the default one
    and the run's drawn ones included, the thin sweep a further scalar set gets at that size: up to
    LARGE_MIN_N every value class with one memory arrangement per case and
    three indices per positional class; above it each input's `random`
    class, any class of the spec's `exact_on` and the one class whose turn
    it is (_thin_pick), a positional one at the middle index,
    with the other inputs random, and each drawn argument taking its drawn class against the
    source's repeated values and against a random source. In the default
    set and every timed one, each input whose length does not follow `n`
    also gets every value class (_small_input_cases). When the spec declares
    an aliased output active on `arch`, the thin single-argument sweep also
    runs with `alias=True`. They are ordinary cases, compared with the oracle
    and rerun by their description like any other. A case that two sweeps give
    alike is yielded once.

    Args:
        k: The kernel's spec.
        seed: Seed of the cases' random data.
        drawn: Names of the scalar sets drawn for this run (`drawn_set_names`).
            A large-array path takes the scalars as the small one does, so a
            combination that only a draw reaches is compared there too. They
            are never timed, so they get the thin sweep alone.
        arch: Architecture being checked, which decides whether an `on=`-scoped
            `alias` output is active.

    Returns:
        An iterator over the cases, size by size, every scalar set of one size
        before the next size; empty for a spec without `large_checks`.
    """
    alias_active = k.alias_active(arch)
    # The rotation of classes starts at the first size above the cap, and has as many turns as sizes there.
    above = [large_turn(n, k.valid_n, k.extra_sizes) for n in large_sizes(k) if n > LARGE_MIN_N]
    turn_from, turns = min(above, default=0), len(above)
    for n in large_sizes(k):
        for set_index, scalars in enumerate([*k.scalar_set_names, *drawn]):
            sweeps = [_single_argument_cases(k, n, seed, scalars, thin=True, set_index=set_index,
                                             turn_from=turn_from, turns=turns),
                      _drawn_cases(k, n, seed, scalars, thin=True)]
            if alias_active:
                sweeps.append(_single_argument_cases(k, n, seed, scalars, thin=True, set_index=set_index,
                                                     turn_from=turn_from, turns=turns, alias=True))
            if scalars in k.timed_scalar_sets:
                sweeps.append(_small_input_cases(k, n, seed, scalars))
            # Above LARGE_MIN_N each input's own case is the all-random one,
            # so the inputs give the same case several times over.
            seen = set()
            for case in itertools.chain(*sweeps):
                if case not in seen:
                    seen.add(case)
                    yield case


def check_timed_classes(k: Kernel) -> None:
    """Reject a class in a scalar set's `timed_classes` that is not a plain class of its argument's type.

    The spec format checks the rest of `timed_classes` itself; the value
    classes are defined here.

    Args:
        k: The kernel's spec.

    Raises:
        ValueError: A class is unknown, positional (it needs an index the
            timing does not give), or of another type.
    """
    ins = {a.name: a for a in k.ins}
    for scalar_set in k.scalar_sets:
        for name, cls in scalar_set.timed_classes.items():
            plain = classes(ins[name].dtype)[0]
            if cls not in plain:
                raise ValueError(f"{k.name}: scalar set {scalar_set.name!r} times {name} as {cls!r}, "
                                 f"which is not a plain value class of {ins[name].dtype}")


def check_exact_classes(k: Kernel) -> None:
    """Reject a class in the spec's `exact_on` that no floating-point input has.

    The spec format cannot check this itself, since the value classes are
    defined here.

    Args:
        k: The kernel's spec.

    Raises:
        ValueError: A name is not a plain value class of any floating-point
            input, so no case would ever be compared exactly on it.
    """
    known = {cls for a in k.float_ins for cls in arg_classes(a)[0]}
    unknown = sorted(set(k.exact_classes) - known)
    if unknown:
        raise ValueError(f"{k.name}: exact_on names {unknown}, which no floating-point input has as a value class")


def _sized_by_scalar(k: Kernel) -> bool:
    """Return whether any input of the kernel takes its length from a Scalar (directly or via Times)."""
    return any((isinstance(a.len, str) and a.len != SIZE_N) or (isinstance(a.len, Times) and isinstance(a.len.factor, str))
               for a in k.ins)


def fresh_cases(k: Kernel, seed: int, count: int = FRESH_CASE_COUNT,
                drawn: list[str] | tuple[str, ...] = (), arch: str = ARCH) -> Iterator[Case]:
    """Yield random cases from a seed that changes on every run.

    These stop a kernel from passing merely by fitting the fixed cases. Each
    one draws its scalar set at random from all the kernel has: the listed
    ones and those drawn for the run.

    Args:
        k: The kernel's spec.
        seed: The run's fresh seed, which the cases' data is made from.
        count: How many cases to yield.
        drawn: Names of the scalar sets drawn for this run.
        arch: Architecture being checked, which decides whether an `on=`-scoped
            `alias` output is active.

    Returns:
        An iterator over the cases.
    """
    rng = np.random.default_rng(seed)
    scalar_sets = [*k.scalar_set_names, *drawn]
    alias_active = k.alias_active(arch)
    # An input sized by a scalar needs the scalar set before its value class
    # can be drawn. Every other kernel draws the set last, as it always did,
    # so its fresh cases are the ones the same seed always gave.
    set_first = _sized_by_scalar(k)
    valid_small = [s for s in range(k.min_n, FRESH_SMALL_MAX_N) if k.valid_n(s)] if k.valid_n else None
    valid_large = [s for s in range(k.min_n, FRESH_LARGE_MAX_N) if k.valid_n(s)] if k.valid_n else None
    for _ in range(count):
        want_large = rng.random() < FRESH_LARGE_SHARE
        if k.valid_n is not None:
            pool_n = valid_large if want_large and valid_large else (valid_small or valid_large)
            if not pool_n:
                raise ValueError(f"{k.name}: valid_n accepts no size below {FRESH_LARGE_MAX_N}")
            n = int(rng.choice(pool_n))
        else:
            top = FRESH_LARGE_MAX_N if want_large else FRESH_SMALL_MAX_N
            n = int(rng.integers(k.min_n, top))
        scalars = str(rng.choice(scalar_sets)) if set_first else DEFAULT_SCALARS
        scalar_values = k.scalar_values(scalars)
        picks = []
        for a in k.oracle_ins:
            plain, positional = arg_classes(a)
            elements = element_count(a, n, scalars=scalar_values) if set_first else n
            # Positional classes need at least one element to place.
            pool = plain + (positional if elements > 0 else [])
            cls = str(rng.choice(pool))
            p = int(rng.integers(0, elements)) if cls in POSITIONAL else 0
            picks.append((a.name, cls, p))
        arr = str(rng.choice(ARRANGEMENTS))
        # A kernel with one scalar set draws nothing here, so its fresh cases
        # are the ones the same seed always gave.
        if not set_first and len(scalar_sets) > 1:
            scalars = str(rng.choice(scalar_sets))
        alias = bool(rng.random() < ALIAS_FRESH_SHARE) if alias_active else False
        yield Case(n, arr, seed, tuple(picks), scalars, alias=alias)


def unprepared_sizes(min_n: int) -> list[int]:
    """Return the element counts at which unprepared cases are tried.

    They do not stop at `check_max_n`, which spares a slow oracle, since the
    oracle is not run on them.

    Args:
        min_n: Smallest count to include.

    Returns:
        Every count from `min_n` to UNPREPARED_SMALL_MAX_N, then every power
        of two from 2**UNPREPARED_MIN_POWER with one less and one more, the
        powers above LARGE_MIN_N left out, and OFF_POWER_SIZES. Ascending.
    """
    out = set(range(min_n, UNPREPARED_SMALL_MAX_N + 1)) | set(OFF_POWER_SIZES)
    for power in range(UNPREPARED_MIN_POWER, MAX_POWER + 1):
        out |= {2**power - 1, 2**power + 1}
        if 2**power <= LARGE_MIN_N:
            out.add(2**power)
    return sorted(s for s in out if s >= min_n)


def unprepared_cases(k: Kernel, seed: int = 1, drawn: list[str] | tuple[str, ...] = ()) -> Iterator[Case]:
    """Yield the cases in which an input declared `unprepared` skips its `prepare`.

    For each size of `unprepared_sizes`, each scalar set (the drawn ones of
    the run included) and each such
    argument: every plain value class of the argument, or only the first
    above LARGE_MIN_N, each once with the other arguments random and once
    with every argument that draws from it taking its drawn class, so that
    needles equal elements of the unsorted array. One memory arrangement per
    case, alternating between UNPREPARED_ARRANGEMENTS. The cases come size by
    size, every scalar set of one size before the next size, so that the
    arrays of a size are generated once.

    Args:
        k: The kernel's spec.
        seed: Seed of the cases' random data.
        drawn: Names of the scalar sets drawn for this run, tried after the
            listed ones at each size.

    Returns:
        An iterator over the cases; empty for a kernel with no unprepared input.
    """
    ins, raw = k.oracle_ins, k.unprepared_ins
    if not raw:
        return
    unp_sizes = [s for s in unprepared_sizes(k.min_n) if k.valid_n is None or k.valid_n(s)]
    for n in unp_sizes:
        for scalars in [*k.scalar_set_names, *drawn]:
            emitted = 0
            for a in raw:
                plain = [cls for cls in arg_classes(a)[0] if cls != drawn_class(a)]
                if n > LARGE_MIN_N:
                    plain = plain[:1]
                drawing = {d.name: (drawn_class(d), 0) for d in ins if d.draws_from == a.name}
                for cls in plain:
                    variants = [{a.name: (cls, 0)}] + ([{a.name: (cls, 0), **drawing}] if drawing else [])
                    for chosen in variants:
                        arr = UNPREPARED_ARRANGEMENTS[(emitted + n) % len(UNPREPARED_ARRANGEMENTS)]
                        picks = _case(ins, n, arr, seed, scalars, chosen).picks
                        yield Case(n, arr, seed, picks, scalars, a.name)
                        emitted += 1
