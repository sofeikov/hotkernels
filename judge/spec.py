"""The kernel spec format.

Each kernel directory has a `spec.py` that defines `KERNEL = Kernel(...)`. The
spec tells the judge how to call the kernel and what the right answer is.

The format is provisional: it is the smallest thing that covers the kernels we
have. Extend it when a kernel needs something it cannot express.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

# Element types a buffer can have: spec name -> (NumPy dtype, C type).
DTYPES: dict[str, tuple[type, str]] = {
    "f32": (np.float32, "float"),
    "f64": (np.float64, "double"),
    "i8": (np.int8, "int8_t"),
    "i16": (np.int16, "int16_t"),
    "i32": (np.int32, "int32_t"),
    "i64": (np.int64, "int64_t"),
    "u8": (np.uint8, "uint8_t"),
    "u16": (np.uint16, "uint16_t"),
    "u32": (np.uint32, "uint32_t"),
    "u64": (np.uint64, "uint64_t"),
    "bool": (np.bool_, "bool"),
    "c64": (np.complex64, "float _Complex"),
    "c128": (np.complex128, "double _Complex"),
}

# Complex element types: stored as interleaved (re, im) pairs and never
# returned in scalar registers.
COMPLEX_DTYPES = ("c64", "c128")

# Types a kernel can return: spec name -> C type. Every non-complex element
# type, plus `usize` for counts and `void` for kernels that only write to a
# buffer.
RETURNS: dict[str, str] = {name: c for name, (_, c) in DTYPES.items() if name not in COMPLEX_DTYPES} | {
    "usize": "size_t",
    "void": "void",
}

EXACT = "exact"
# Keys of a tolerance mode: the allowed error in units in the last place (or a
# relative L2 norm bound for transforms whose bins can cancel to zero), an
# optional function giving the magnitude the ULP unit is taken at, and optional
# names of value classes on which the output is compared exactly all the same.
TOLERANCE_ULP = "tolerance_ulp"
TOLERANCE_REL_L2 = "tolerance_rel_l2"
TOLERANCE_SCALE = "scale"
TOLERANCE_EXACT_ON = "exact_on"
_MODE_KEYS = {TOLERANCE_ULP, TOLERANCE_REL_L2, TOLERANCE_SCALE, TOLERANCE_EXACT_ON}
# Spec type names of the real floating-point element types (eligible for
# `edges` and `nan_patterns`), and of all floating-point/complex element types
# (eligible for `exact_on`).
FLOAT_DTYPES = ("f32", "f64")
NUMERIC_FLOAT_DTYPES = FLOAT_DTYPES + COMPLEX_DTYPES
USED_RETURN = "return"
USED_CAPACITY = "capacity"


def np_dtype(name: str) -> np.dtype:
    """Return the NumPy dtype for a spec type name such as `f32`."""
    return np.dtype(DTYPES[name][0])


# Scalar argument types: spec name -> C type. Integers travel in the integer
# argument registers and floats in the floating-point ones.
SCALARS: dict[str, str] = {"usize": "size_t", "i64": "int64_t", "f32": "float", "f64": "double"}
FLOAT_SCALARS = ("f32", "f64")

# The value of `len` and `capacity` that means "as many elements as the Size argument says".
SIZE_N = "n"

# Name of the scalar set in which every Scalar has its own `value`. It always
# exists, is always checked and is always timed.
DEFAULT_SCALARS = "default"
# The architectures the judge knows, by the name of their kernel directory.
ARM64, X86_64 = "arm64", "x86_64"
ARCHITECTURES = (ARM64, X86_64)
# Optional ISA-tier kernel directory for x86-64 AVX-512 (`x86-64-v4`).
X86_64_AVX512 = "x86_64_avx512"
# Every kernel directory variant accepted by `--arch`.
KERNEL_VARIANTS = (ARM64, X86_64, X86_64_AVX512)
# Optional AVX-512 extensions a spec may require beyond `x86-64-v4`.
AVX512_VBMI2 = "avx512vbmi2"
AVX512_EXTENSIONS = (AVX512_VBMI2,)


def base_arch(variant: str) -> str:
    """Return the host architecture name for a kernel directory variant.

    Args:
        variant: A name from KERNEL_VARIANTS.

    Returns:
        `X86_64` for `X86_64_AVX512`, otherwise `variant` unchanged.
    """
    return X86_64 if variant == X86_64_AVX512 else variant

# Return types a declining kernel may have, and the sentinel each returns to
# decline a call: all ones in the 64-bit integer result register (`SIZE_MAX`
# for `usize`, `-1` for `i64`).
DECLINE_SENTINELS: dict[str, int] = {"usize": (1 << 64) - 1, "i64": -1}
# C expressions for the decline sentinel, defined as `HK_KERNEL_DECLINED` in
# the generated header when a spec declares declines.
DECLINE_C_EXPR: dict[str, str] = {"usize": "SIZE_MAX", "i64": "INT64_C(-1)"}

# Words a case description uses for its own fields (`n=4 arr=end seed=1
# scalars=wide unprepared=a alias=true x=random`), which an argument or a
# scalar set must not be named.
RESERVED_NAMES = ("n", "arr", "seed", "scalars", "unprepared", "alias")
# Start of the name of the value class an argument with `draws_from` gets:
# `from_a` for one drawn from the argument `a`.
DRAWN_PREFIX = "from_"
# Name of the value class an argument with `edges` gets.
EDGES_CLASS = "edges"
# The NaN bit patterns a floating-point input can opt into with
# `nan_patterns`, beyond the one NaN every input meets (`np.nan`: positive,
# quiet, no payload). Each gives the argument two value classes, defined in
# `judge/cases.py`: a quiet NaN with a nonzero payload ...
NAN_PAYLOAD = "payload"
# ... a quiet NaN with its sign bit set and no payload ...
NAN_NEGATIVE = "negative"
# ... and a signalling NaN: the quiet bit clear and a nonzero payload.
NAN_SIGNALLING = "signalling"
NAN_PATTERNS = (NAN_PAYLOAD, NAN_NEGATIVE, NAN_SIGNALLING)
# A scalar set drawn by the spec's `draw_scalars` is named by this word, the
# seed of the run and its number among the run's draws, joined by
# DRAWN_SET_SEPARATOR: `drawn:8812345:2`. A listed set's name is a plain
# identifier, so it can never be read as one.
DRAWN_SET_PREFIX = "drawn"
DRAWN_SET_SEPARATOR = ":"
# How many scalar sets the spec's `draw_scalars` is asked for when the spec is
# loaded, from a fixed seed, to reject a function that draws outside what the
# judge can pass before any case runs.
DRAW_PROBES = 64
# Seed of the draws made when the spec is loaded.
DRAW_PROBE_SEED = 0
# Range of each integer scalar type: the values a drawn set may give it.
INTEGER_RANGES = {"usize": (0, 2**64 - 1), "i64": (-(2**63), 2**63 - 1)}


@dataclass(frozen=True)
class Times:
    """A buffer size that is a multiple of the Size argument.

    `Out("out", "i64", capacity=Times(3), used=USED_RETURN, scratch=True)` is
    an output with room for three elements per element of input: a kernel
    that needs working memory in proportion to `n`, such as a sort, reports
    the elements that are its result and uses the rest as it likes. `factor`
    may also name an integer `Scalar` argument (e.g. `Times("cols")` for a
    2D matrix of `n` rows by `cols` columns).
    """

    # Elements per Size element: a positive integer, or an integer Scalar name.
    factor: int | str


def drawn_set_name(seed: int, index: int) -> str:
    """Return the name of one scalar set drawn by a spec's `draw_scalars`.

    Args:
        seed: The seed of the run's fresh cases, which the draw is made from.
        index: Which of the run's draws this is, from 0.

    Returns:
        `drawn:<seed>:<index>`, the name a case description gives the set and
        from which `Kernel.scalar_values` draws it again.
    """
    return DRAWN_SET_SEPARATOR.join((DRAWN_SET_PREFIX, str(seed), str(index)))


def parse_drawn_set(set_name: str) -> tuple[int, int] | None:
    """Read the seed and index out of the name of a drawn scalar set.

    Args:
        set_name: The name of any scalar set.

    Returns:
        (seed, index) for a name made by `drawn_set_name`, otherwise None.

    Raises:
        ValueError: The name starts as a drawn set's does and is not one.
    """
    prefix, _, rest = set_name.partition(DRAWN_SET_SEPARATOR)
    if prefix != DRAWN_SET_PREFIX:
        return None
    seed, _, index = rest.partition(DRAWN_SET_SEPARATOR)
    if not (seed.isdigit() and index.isdigit()):
        raise ValueError(f"{set_name!r} is not the name of a drawn scalar set; "
                         f"those are {DRAWN_SET_PREFIX}:<seed>:<index>")
    return int(seed), int(index)


def drawn_class(arg) -> str | None:
    """Return the name of the value class an argument draws from another, if any.

    Args:
        arg: A buffer argument.

    Returns:
        DRAWN_PREFIX followed by the source's name for an In with
        `draws_from`, otherwise None.
    """
    source = getattr(arg, "draws_from", None)
    return f"{DRAWN_PREFIX}{source}" if source else None


@dataclass(frozen=True)
class Declines:
    """Inputs on which a kernel may decline and hand the call back to NumPy.

    A declining kernel returns all ones in its integer result register
    (`SIZE_MAX` for `usize`, `-1` for `i64`). Where `when` is true the judge
    accepts either a decline or NumPy's result; where it is false a decline
    fails as a wrong result.
    """

    # Predicate over the oracle's arguments (inputs and scalars, in order)
    # returning True when the kernel is permitted to decline the call.
    when: Callable
    # Short phrase naming the declined inputs, shown in failure messages.
    why: str


@dataclass(frozen=True)
class In:
    """A read-only input buffer."""

    # Argument name, as used in the C prototype and passed to the oracle.
    name: str
    # Element type: a key of DTYPES.
    dtype: str
    # Element count: SIZE_N for the kernel's Size argument, a fixed number for
    # a buffer whose length does not depend on it (a set of test values, for
    # example), the name of an integer Scalar argument whose value is the
    # length (the needles of a search, whose number has nothing to do with the
    # length of the array searched), or Times(k) / Times(scalar_name). A length
    # given by a scalar is checked for the values the kernel's scalar sets give it.
    len: str | int | Times = SIZE_N
    # Applied to every generated array before the call, for kernels that are
    # only defined on some inputs: `np.sort` for one that needs sorted data,
    # for example. Takes the array and returns one of the same length. Timing
    # inputs pass through it too, unless a distribution supplies them.
    prepare: Callable | None = None
    # Value classes of this argument alone, tried next to the ones every
    # argument of its type gets: name -> function. For inputs a caller sends
    # that the general classes do not produce, such as a set of test values
    # padded with repeats. Each function takes the argument's default random
    # array and returns an array of the same length and type, which it must
    # not build by modifying the one it was given. A name appears in case
    # descriptions (`test=padded_3`), so it must not be the name of a
    # general value class.
    classes: dict[str, Callable] | None = None
    # Name of another input argument whose values this one may be drawn from:
    # the needles of a search, drawn from the array searched, so that some of
    # them equal its elements. It gives this argument one more value class,
    # DRAWN_PREFIX + the source's name (`v=from_a`), whose elements are
    # elements of the source as the kernel receives it. The source has the
    # same element type and does not itself draw from another argument.
    draws_from: str | None = None
    # Also try this argument without `prepare`, in cases that check memory
    # safety and the calling convention and do not compare the result. For an
    # input a caller can send outside the kernel's domain with nothing to stop
    # it: NumPy does not check that `np.searchsorted`'s array is sorted, and
    # neither does the binding, so the kernel must stay inside its buffers on
    # unsorted data, whatever it returns. True passes the generated data as it
    # is. A function is applied in place of `prepare`, for the part of the
    # domain the binding does enforce: interp's sample points with their NaNs
    # replaced, since the binding sends a NaN among them to NumPy. It takes the
    # array and returns one of the same length. Needs `prepare`.
    unprepared: bool | Callable = False
    # The values at which the kernel's answer changes with its scalars: clip's
    # bounds, a histogram's bin edges. A function over the scalar values as
    # the oracle receives them (`edges(nbins, lo, hi)`), returning the values
    # as an array. It gives this argument one more value class, EDGES_CLASS
    # (`x=edges`), whose elements lie on those values and a few steps either
    # side, in every scalar set. Only for a floating-point argument of a
    # kernel with scalars.
    edges: Callable | None = None
    # NaN bit patterns this argument is also tried with: names from
    # NAN_PATTERNS, or None for the default (all of NAN_PATTERNS on a
    # floating-point input, none on any other). Each gives it a scattered
    # class and a positional one (`x=nan_signalling_some`,
    # `x=nan_signalling_at@3`), in which every NaN has that one pattern.
    # Pass an empty tuple or a subset only to opt out of patterns on which
    # NumPy has no single answer (issue 272). Only for a floating-point
    # argument. See docs/decline-design.md.
    nan_patterns: tuple[str, ...] | None = None
    # Builder for a derived read-only table passed to the kernel (such as a
    # precomputed FFT twiddle table): `fn(n, scalars) -> ndarray`. The table is
    # placed in read-only guarded memory like any `In`, omitted from value-class
    # sweeps and from the oracle's arguments, and reused across the timing pool.
    fixed: Callable | None = None

    @property
    def resolved_nan_patterns(self) -> tuple[str, ...]:
        """The NaN bit patterns tried on this input: all of NAN_PATTERNS for floats unless opted out or fixed."""
        if self.fixed is not None:
            return ()
        if self.nan_patterns is not None:
            return self.nan_patterns
        return NAN_PATTERNS if self.dtype in FLOAT_DTYPES else ()


@dataclass(frozen=True)
class Out:
    """An output buffer the kernel writes to."""

    # Argument name, as used in the C prototype.
    name: str
    # Element type: a key of DTYPES.
    dtype: str
    # How many elements the buffer can hold: SIZE_N for the kernel's Size
    # argument, a fixed number (a table of counts, for example), the name
    # of an integer Scalar argument whose value is the capacity (a histogram's
    # bin count, for example), or Times(k) for k times the Size argument (the
    # result of a sort and the working memory it needs, for example).
    capacity: str | int | Times = SIZE_N
    # How much of the buffer the kernel fills: USED_CAPACITY means all of it,
    # USED_RETURN means the kernel returns the number of elements it wrote.
    used: str = USED_CAPACITY
    # True lets the kernel write anywhere inside the capacity, not only the
    # elements it reports. Only the reported elements are compared with the
    # oracle; the rest of the buffer may hold anything afterwards. Writing past
    # the capacity is still a failure. Needs used=USED_RETURN. A binding must
    # never show a caller the unreported part of such a buffer.
    scratch: bool = False
    # Name of an In argument that this output buffer may alias: the kernel is
    # also checked with both arguments pointing at the same writable buffer, as
    # in `np.clip(x, lo, hi, out=x)`. None when the output never aliases an input.
    alias: str | None = None
    # Architectures on which `alias` is checked, from ARCHITECTURES, or None for
    # every architecture. Only valid when `alias` is set.
    on: tuple[str, ...] | None = None

    def aliases_on(self, arch: str) -> bool:
        """Return whether this output is checked in place on `arch`.

        Args:
            arch: Architecture name, from ARCHITECTURES.

        Returns:
            True when `alias` is set and `on` is None or includes `arch`.
        """
        return self.alias is not None and (self.on is None or arch in self.on or base_arch(arch) in self.on)


@dataclass(frozen=True)
class InOut:
    """A buffer the kernel reads and modifies in place.

    It starts as an input array and is compared, in full, with the oracle's
    result afterwards. The oracle receives the array like any other input and
    must return the modified copy without changing its argument.
    """

    # Argument name, as used in the C prototype and passed to the oracle.
    name: str
    # Element type: a key of DTYPES.
    dtype: str
    # NaN bit patterns this buffer is also tried with, as for an In.
    nan_patterns: tuple[str, ...] | None = None
    # An in-place buffer always has as many elements as the Size argument says,
    # is filled completely, and is never scratch. These mirror the fields of In
    # and Out so the judge can treat it as either.
    len = SIZE_N
    capacity = SIZE_N
    used = USED_CAPACITY
    scratch = False
    alias = None
    on = None
    prepare = None
    classes = None
    draws_from = None
    unprepared = False
    edges = None

    @property
    def resolved_nan_patterns(self) -> tuple[str, ...]:
        """The NaN bit patterns tried on this buffer: all of NAN_PATTERNS for floats unless opted out."""
        if self.nan_patterns is not None:
            return self.nan_patterns
        return NAN_PATTERNS if self.dtype in FLOAT_DTYPES else ()

    def aliases_on(self, arch: str) -> bool:
        """Return False: an InOut buffer is always in place and has no separate alias mode.

        Args:
            arch: Architecture name, unused.

        Returns:
            False.
        """
        return False


@dataclass(frozen=True)
class Scratch:
    """A caller-provided writable working buffer the kernel may freely overwrite.

    Placed in its own writable guarded arena so any out-of-bounds read or write
    faults as memory safety, never passed to the oracle, and never compared
    after the call.
    """

    # Argument name, as used in the C prototype.
    name: str
    # Element type: a key of DTYPES.
    dtype: str
    # How many elements the scratch buffer holds: SIZE_N, a fixed count, an
    # integer Scalar name, Times(k), or a callable `fn(n, scalars) -> int`.
    capacity: str | int | Times | Callable[[int, dict[str, int | float]], int] = SIZE_N


@dataclass(frozen=True)
class Size:
    """The element count, passed to the kernel as a `size_t`."""

    # Argument name, as used in the C prototype.
    name: str


@dataclass(frozen=True)
class Scalar:
    """A scalar argument: a bound, a bin count, a fill value.

    A scalar has no value classes. It takes its `value` in the default scalar
    set, whatever the kernel's `scalar_sets` give it in the listed others,
    and, when the spec has `draw_scalars`, whatever that draws on each run.
    """

    # Argument name, as used in the C prototype and passed to the oracle.
    name: str
    # Scalar type: a key of SCALARS.
    dtype: str
    # The value in the default scalar set.
    value: int | float


@dataclass(frozen=True)
class ScalarSet:
    """One more combination of values for a kernel's Scalar arguments.

    Scalars are given together because they are rarely independent: a lower
    bound must not exceed the upper one, and a bin count belongs to a range.
    """

    # Name, as it appears in a case description (`scalars=<name>`) and in the
    # heading of a timing table.
    name: str
    # Scalar argument name -> value. A Scalar left out keeps its default value.
    values: dict[str, int | float]
    # True to time the kernel with these values as well as check it. Each
    # timed set adds a full timing sweep, so keep them few.
    timed: bool = False
    # Input argument name -> the value class its timing inputs take in this
    # set, for a caller who passes something other than random data with
    # these scalars: interp's queries in order, `{"x": "asc"}`. An input left
    # out is random, as in every other timed set. It changes the timing only;
    # the check tries every class in every set already. A plain value class
    # of the argument's type (judge/cases.py), not one of its own, the class
    # on its edges or the one drawn from another argument. Needs `timed`, and
    # a spec without `distributions`, which supply every timing input.
    timed_classes: dict[str, str] = field(default_factory=dict)
    # Further named input distributions, timed with this set alone: name ->
    # fn(rng, n) -> {arg: array}, as the kernel's `distributions`. For inputs
    # that are valid only with these scalars, such as labels spread over the
    # whole of a range of 256 values that the default range of ten does not
    # hold (unique_i64). The kernel's own distributions are timed with this
    # set too. Needs `timed`, and a spec with `distributions`, whose names
    # these must not repeat.
    timed_distributions: dict[str, Callable] = field(default_factory=dict)


def element_count(arg: In | Out | InOut | Scratch, n: int, capacity: bool = False,
                  scalars: dict[str, int | float] | None = None) -> int:
    """Return how many elements a buffer argument has.

    Args:
        arg: A buffer argument.
        n: The value of the kernel's Size argument in this call.
        capacity: Read the buffer's `capacity` instead of its `len`. An In has
            only a length, an Out or Scratch only a capacity, and an InOut has both.
        scalars: The scalar values of this call, by argument name. Needed only
            for a buffer whose capacity is given by a Scalar.

    Returns:
        `n` when the spec says SIZE_N, a multiple of `n` when it says
        Times(k), the scalar's value when it names a Scalar, otherwise the
        fixed element count it gives.

    Raises:
        ValueError: The size is a scalar and `scalars` was not given.
    """
    declared = arg.capacity if capacity or isinstance(arg, (Out, Scratch)) else arg.len
    if declared == SIZE_N:
        return n
    if isinstance(declared, Times):
        if isinstance(declared.factor, str):
            if scalars is None:
                raise ValueError(f"{arg.name}: its size is Times({declared.factor!r}), "
                                 "so the scalar values of the call are needed")
            return int(scalars[declared.factor]) * n
        return declared.factor * n
    if callable(declared):
        if scalars is None:
            raise ValueError(f"{arg.name}: its capacity is computed by a function, "
                             "so the scalar values of the call are needed")
        return int(declared(n, scalars))
    if isinstance(declared, str):
        if scalars is None:
            raise ValueError(f"{arg.name}: its size is the scalar {declared!r}, "
                             "so the scalar values of the call are needed")
        return int(scalars[declared])
    return declared


@dataclass
class Kernel:
    """Everything the judge needs to know about one kernel."""

    # Kernel name. Also the C function name and the directory name.
    name: str
    # Return type: a key of RETURNS.
    returns: str
    # Arguments in C order: a mix of In, Out, InOut, Size and Scalar.
    args: list
    # Python function that returns the correct answer. It receives one NumPy
    # array per In or InOut, in argument order, followed by one value per
    # Scalar, in argument order: `oracle(x, lo, hi)` for a kernel declared as
    # `f(x, out, n, lo, hi)`.
    oracle: Callable
    # How output is compared with the oracle: EXACT for byte equality, or
    # {"tolerance_ulp": k} to allow k units in the last place on floats. The
    # unit is taken at the size of the value itself, unless the dict also has
    # "scale": a function over the same arguments as the oracle that returns, per
    # output element, the magnitude the unit is taken at. A running sum needs
    # that: its rounding error is bounded by the sizes of the terms, not by
    # the size of a result that may have cancelled to almost nothing. The dict
    # may also have "exact_on": names of value classes on which the output is
    # compared byte for byte all the same, because on that data every order of
    # the kernel's arithmetic gives NumPy's bits (`exact_sum` for a sum). A
    # case is compared exactly when every floating-point input has one of
    # them. The judge tries these classes at every size, since the tolerance
    # is widest at the largest.
    mode: str | dict = EXACT
    # Smallest element count the kernel is ever called with.
    min_n: int = 0
    # Largest element count used for correctness, or None for the judge's full
    # range. For kernels whose NumPy oracle is too slow to run on millions of
    # elements once per case. Timing always uses the full sweep.
    check_max_n: int | None = None
    # Above `check_max_n`, still compare the kernel with the oracle on a thin
    # sweep: at the sizes the full sweep would reach, less the exact powers of
    # two above 65,536, in every scalar set, one random case per input and the
    # drawn cases, one memory arrangement each. For a cap that spares the time
    # of the full sweep rather than an oracle that cannot run at all. Needs
    # `check_max_n`.
    large_checks: bool = False
    # Named input distributions used for timing: name -> fn(rng, n) -> {arg: array}.
    # When absent, timing uses uniformly random inputs.
    distributions: dict[str, Callable] | None = None
    # What is timed as NumPy, when that is not the oracle. Takes the same
    # arguments. Needed for in-place operations, where the oracle has to copy
    # its input and the statement a user would write does not.
    numpy: Callable | None = None
    # Whether the NumPy routine timed takes branches that depend on the
    # values of its inputs: a comparison sort, a binary search, a selection.
    # On the judge's small pool of inputs the processor learns those
    # branches, and NumPy looks faster than it is on data it has not seen,
    # so the judge times this spec's NumPy column on a pool of fresh inputs
    # of its own (bench.numpy_pool_size). The kernel and the naive C keep the
    # small pool.
    numpy_branches: bool = False
    # Further combinations of scalar values to check the kernel with, beyond
    # the default one made of every Scalar's own `value`. Without them a kernel
    # with scalars is verified for a single combination only.
    scalar_sets: list[ScalarSet] = field(default_factory=list)
    # A function that draws one more combination of scalar values at random:
    # fn(rng) -> {scalar name: value}, from a NumPy Generator. The judge draws
    # a few on every run, from the seed of the fresh cases, and checks each as
    # it checks a listed set, so that a combination nobody wrote down is
    # tried too. It must stay inside the kernel's domain (`lo < hi`, at least
    # one bin, as the kernel's docstring defines it), and should reach the
    # extremes of it on purpose. A scalar it leaves out keeps its default.
    # Drawn sets are never timed.
    draw_scalars: Callable | None = None
    # Inputs on which the kernel may decline by returning all ones in its
    # integer result register, or None when it must serve its whole domain.
    declines: Declines | None = None
    # Predicate restricting tested and timed element counts to the kernel's
    # size domain (for example, powers of two for a radix-4/2 FFT), or None
    # when every count from `min_n` up is valid.
    valid_n: Callable[[int], bool] | None = None
    # Extra element counts included in correctness sweeps (still filtered by
    # `min_n`, `check_max_n`, and `valid_n`), e.g. smooth composite sizes.
    extra_sizes: tuple[int, ...] = ()
    # Optional override of default timing sizes (`bench.SIZES`), e.g. smooth
    # composite sizes for mixed-radix kernels.
    bench_sizes: tuple[int, ...] | None = None
    # Optional x86-64 AVX-512 extensions required beyond `x86-64-v4` by this
    # kernel's `x86_64_avx512/kernel.s` variant (e.g. `("avx512vbmi2",)`).
    avx512_requires: tuple[str, ...] = ()
    # The drawn sets resolved so far, by name: drawing again gives the same
    # values, and a case asks for its set's values several times.
    _drawn: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Reject specs the judge cannot handle, with a message naming the kernel."""
        if self.returns not in RETURNS:
            raise ValueError(f"{self.name}: unknown return type {self.returns!r}")
        for a in self.args:
            if isinstance(a, (In, Out, InOut, Scratch)) and a.dtype not in DTYPES:
                raise ValueError(f"{self.name}: unknown dtype {a.dtype!r} for {a.name}")
            if isinstance(a, Scalar) and a.dtype not in SCALARS:
                raise ValueError(f"{self.name}: unknown scalar type {a.dtype!r} for {a.name}")
            if not isinstance(a, Size) and a.name in RESERVED_NAMES:
                raise ValueError(f"{self.name}: an argument cannot be named {a.name!r}; "
                                 "case descriptions use that word")
        if self.valid_n is not None and not callable(self.valid_n):
            raise ValueError(f"{self.name}: valid_n must be a function, not {self.valid_n!r}")
        if self.bench_sizes is not None and (not self.bench_sizes or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in self.bench_sizes)):
            raise ValueError(f"{self.name}: bench_sizes must be a non-empty tuple of non-negative ints")
        if not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in self.extra_sizes):
            raise ValueError(f"{self.name}: extra_sizes must contain non-negative ints")
        self._check_fixed()
        self._check_scalar_sets()
        self._check_multiples()
        self._check_scalar_sizes()
        self._check_draw_scalars()
        self._check_draws()
        self._check_unprepared()
        if self.large_checks and self.check_max_n is None:
            raise ValueError(f"{self.name}: large_checks=True needs check_max_n; "
                             "without a cap every size is already compared")
        if len(self.outs) > 1:
            raise ValueError(f"{self.name}: at most one Out or InOut argument is supported")
        if self.out and self.out.used == USED_RETURN and self.returns != "usize":
            raise ValueError(f"{self.name}: used='return' needs returns='usize'")
        if self.out and self.out.scratch and self.out.used != USED_RETURN:
            raise ValueError(f"{self.name}: scratch=True needs used='return'; a buffer "
                             "that is filled completely has no unreported part")
        self._check_mode()
        self._check_exact_on()
        self._check_edges()
        self._check_nan_patterns()
        self._check_alias()
        self._check_declines()
        self._check_avx512_requires()

    def _check_avx512_requires(self) -> None:
        """Reject invalid `avx512_requires` declarations.

        Each entry must be a distinct extension name from AVX512_EXTENSIONS.
        """
        req = self.avx512_requires
        if (not isinstance(req, tuple) or set(req) - set(AVX512_EXTENSIONS)
                or len(set(req)) != len(req)):
            raise ValueError(f"{self.name}: avx512_requires must be a tuple of distinct names "
                             f"from {AVX512_EXTENSIONS}, not {req!r}")

    def _check_mode(self) -> None:
        """Validate `mode`: exact, ULP tolerance, or relative L2 tolerance."""
        if self.mode == EXACT:
            return
        if not isinstance(self.mode, dict):
            raise ValueError(f"{self.name}: mode must be 'exact', {{'tolerance_ulp': k}}, "
                             "or {'tolerance_rel_l2': rtol}")
        if set(self.mode) - _MODE_KEYS:
            raise ValueError(f"{self.name}: unknown keys in mode: {sorted(set(self.mode) - _MODE_KEYS)}")
        has_ulp = self.tolerance_ulp is not None
        has_rel_l2 = self.tolerance_rel_l2 is not None
        if not has_ulp and not has_rel_l2:
            raise ValueError(f"{self.name}: mode must be 'exact', {{'tolerance_ulp': k}}, "
                             "or {'tolerance_rel_l2': rtol}")
        if has_ulp and has_rel_l2:
            raise ValueError(f"{self.name}: mode cannot set both {TOLERANCE_ULP!r} and {TOLERANCE_REL_L2!r}")
        if has_rel_l2:
            if self.tolerance_scale is not None:
                raise ValueError(f"{self.name}: {TOLERANCE_SCALE!r} is only valid with {TOLERANCE_ULP!r}")
            tol = self.tolerance_rel_l2
            if not callable(tol) and (isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol <= 0):
                raise ValueError(f"{self.name}: {TOLERANCE_REL_L2} must be a positive number or callable, "
                                 f"not {tol!r}")

    def _check_fixed(self) -> None:
        """Reject invalid `fixed` declarations on In buffers."""
        for a in self.ins:
            fixed = getattr(a, "fixed", None)
            if fixed is None:
                continue
            if not callable(fixed):
                raise ValueError(f"{self.name}: fixed of {a.name} must be a function, not {fixed!r}")
            for field_name in ("prepare", "classes", "draws_from", "edges", "nan_patterns"):
                if getattr(a, field_name) is not None:
                    raise ValueError(f"{self.name}: fixed input {a.name} cannot also set {field_name}")
            if a.unprepared is not False:
                raise ValueError(f"{self.name}: fixed input {a.name} cannot also set unprepared")

    def _check_exact_on(self) -> None:
        """Reject an `exact_on` that is not a list of class names, or that no input could use.

        Whether each name is a value class of a floating-point input is
        checked where the classes are known, when the cases are made.
        """
        names = self.mode.get(TOLERANCE_EXACT_ON, ()) if isinstance(self.mode, dict) else ()
        if isinstance(names, str) or not all(isinstance(name, str) for name in names):
            raise ValueError(f"{self.name}: exact_on must be a list of value class names, not {names!r}")
        if names and not self.float_ins:
            raise ValueError(f"{self.name}: exact_on names value classes, but no input is floating-point")

    def _check_edges(self) -> None:
        """Reject `edges` on an input that is not floating-point, or of a kernel without scalars.

        The class places values a few floating-point steps from each edge,
        and the edges are computed from the scalars.
        """
        for a in self.ins:
            if a.edges is None:
                continue
            if a.dtype not in FLOAT_DTYPES:
                raise ValueError(f"{self.name}: {a.name} has edges, but is {a.dtype}, not floating-point")
            if not callable(a.edges):
                raise ValueError(f"{self.name}: edges of {a.name} must be a function, not {a.edges!r}")
            if not self.scalars:
                raise ValueError(f"{self.name}: {a.name} has edges, but the kernel has no scalars to compute them from")

    def _check_nan_patterns(self) -> None:
        """Reject `nan_patterns` that is not a tuple of names from NAN_PATTERNS, or on an input that is not floating-point."""
        for a in self.ins:
            patterns = a.nan_patterns
            if patterns is None:
                continue
            if a.dtype not in FLOAT_DTYPES:
                raise ValueError(f"{self.name}: {a.name} has nan_patterns, but is {a.dtype}, not floating-point")
            if not isinstance(patterns, tuple) or set(patterns) - set(NAN_PATTERNS) or len(set(patterns)) != len(patterns):
                raise ValueError(f"{self.name}: nan_patterns of {a.name} must be a tuple of distinct names "
                                 f"from {NAN_PATTERNS}, not {patterns!r}")

    def _check_alias(self) -> None:
        """Reject an invalid `alias` or `on` declaration on an Out buffer.

        An aliased output must name an In argument of the same element type and
        declared length, fill its whole capacity, and not be scratch. `on` is
        allowed only beside `alias` and must name one or more known
        architectures.
        """
        ins = {a.name: a for a in self.args if isinstance(a, In)}
        for a in self.outs:
            if not isinstance(a, Out):
                continue
            if a.on is not None:
                if a.alias is None:
                    raise ValueError(f"{self.name}: {a.name} has on={a.on!r}, which needs alias")
                if (not isinstance(a.on, tuple) or not a.on or set(a.on) - set(ARCHITECTURES)
                        or len(set(a.on)) != len(a.on)):
                    raise ValueError(f"{self.name}: on of {a.name} must be a non-empty tuple of distinct names "
                                     f"from {ARCHITECTURES}, not {a.on!r}")
            if a.alias is None:
                continue
            target = ins.get(a.alias)
            if target is None:
                raise ValueError(f"{self.name}: {a.name} aliases {a.alias!r}, which is not an In argument")
            if target.dtype != a.dtype:
                raise ValueError(f"{self.name}: {a.name} is {a.dtype} and aliases {target.name}, "
                                 f"which is {target.dtype}")
            if a.capacity != target.len:
                raise ValueError(f"{self.name}: {a.name} has capacity {a.capacity!r} and aliases "
                                 f"{target.name}, whose length is {target.len!r}")
            if a.used != USED_CAPACITY or a.scratch:
                raise ValueError(f"{self.name}: aliased output {a.name} must fill its capacity and not be scratch")

    def _check_declines(self) -> None:
        """Reject `declines` with an unsupported return type or beside an in-place or aliased output.

        A kernel that writes into the caller's memory (`InOut` or an `alias`
        output) cannot decline half-way, because it would leave the caller's
        array half modified. A declining kernel signals a decline by returning
        all ones in its integer result register, which requires a return type
        in DECLINE_SENTINELS.
        """
        if self.declines is None:
            return
        if not isinstance(self.declines, Declines):
            raise ValueError(f"{self.name}: declines must be a Declines instance, not {self.declines!r}")
        if not callable(self.declines.when):
            raise ValueError(f"{self.name}: declines.when must be a function, not {self.declines.when!r}")
        if not isinstance(self.declines.why, str) or not self.declines.why.strip():
            raise ValueError(f"{self.name}: declines.why must be a non-empty string, not {self.declines.why!r}")
        if self.returns not in DECLINE_SENTINELS:
            raise ValueError(f"{self.name}: declines needs returns in {tuple(DECLINE_SENTINELS)}, "
                             f"not {self.returns!r}")
        if any(isinstance(a, InOut) for a in self.args):
            raise ValueError(f"{self.name}: a kernel with an InOut buffer cannot declare declines; "
                             "it writes into the caller's memory")
        if any(isinstance(a, Out) and a.alias is not None for a in self.outs):
            raise ValueError(f"{self.name}: a kernel with an aliased output cannot declare declines; "
                             "it writes into the caller's memory")

    def alias_active(self, arch: str) -> bool:
        """Return whether this kernel's output is checked in place on `arch`.

        Args:
            arch: Architecture name, from ARCHITECTURES.

        Returns:
            True when the kernel has an Out with `alias` enabled on `arch`.
        """
        return isinstance(self.out, Out) and self.out.aliases_on(arch)

    def _check_multiples(self) -> None:
        """Reject invalid Times sizes or callable capacities on non-Scratch buffers."""
        integer_scalars = {a.name for a in self.scalars if a.dtype not in FLOAT_SCALARS}
        for a in self.buffers:
            if isinstance(a, InOut) and isinstance(getattr(a, "len", None), Times):
                raise ValueError(f"{self.name}: the length of InOut {a.name} cannot be a Times")
            declared = a.capacity if isinstance(a, (Out, Scratch)) else a.len
            if callable(declared):
                if not isinstance(a, Scratch):
                    raise ValueError(f"{self.name}: callable size is only supported on Scratch ({a.name})")
                continue
            if not isinstance(declared, Times):
                continue
            factor = declared.factor
            if isinstance(factor, str):
                if factor not in integer_scalars:
                    raise ValueError(f"{self.name}: Times({factor!r}) on {a.name} must name an integer Scalar")
            elif isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
                raise ValueError(f"{self.name}: size of {a.name} is Times({factor!r}); "
                                 "the factor must be a whole number of at least 1 or an integer Scalar name")

    def _check_scalar_sizes(self) -> None:
        """Reject a buffer whose size names something other than an integer Scalar.

        An Out's or Scratch's capacity and an In's length may be given by a
        scalar. The scalar is then an element count, so no scalar set may make
        it negative.
        """
        integer_scalars = {a.name for a in self.scalars if a.dtype not in FLOAT_SCALARS}
        for a in self.buffers:
            declared = a.capacity if isinstance(a, (Out, Scratch)) else a.len
            if not isinstance(declared, str) or declared == SIZE_N:
                continue
            what = "capacity" if isinstance(a, (Out, Scratch)) else "length"
            if declared not in integer_scalars:
                raise ValueError(f"{self.name}: {what} of {a.name} is {declared!r}, "
                                 "which is not an integer Scalar argument")
        for set_name in self.scalar_set_names:
            self._check_sizes_of(set_name, self.scalar_values(set_name))

    def _check_sizes_of(self, set_name: str, values: dict[str, int | float]) -> None:
        """Reject a scalar set that makes the length or capacity of a buffer negative.

        Args:
            set_name: The set's name, for the message.
            values: The value of every scalar in the set.

        Raises:
            ValueError: A buffer sized by a scalar would have fewer than no elements.
        """
        for a in self.buffers:
            declared = a.capacity if isinstance(a, (Out, Scratch)) else a.len
            if isinstance(declared, str) and declared != SIZE_N and values[declared] < 0:
                what = "capacity" if isinstance(a, (Out, Scratch)) else "length"
                raise ValueError(f"{self.name}: scalar set {set_name!r} makes {declared} negative, "
                                 f"and it is the {what} of {a.name}")
            if isinstance(declared, Times) and isinstance(declared.factor, str) and values[declared.factor] < 1:
                raise ValueError(f"{self.name}: scalar set {set_name!r} makes Times({declared.factor!r}) < 1 "
                                 f"for {a.name}")
            if callable(declared):
                cap = declared(max(self.min_n, 1), values)
                if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
                    raise ValueError(f"{self.name}: scalar set {set_name!r} gives invalid Scratch capacity {cap!r} "
                                     f"for {a.name}")

    def _check_draws(self) -> None:
        """Reject an argument that draws from something it cannot draw from.

        The source must be another input of the same element type that does
        not itself draw from an argument: the judge builds every source before
        the arguments drawn from it, in one pass.
        """
        ins = {a.name: a for a in self.ins}
        for a in self.ins:
            if not a.draws_from:
                continue
            source = ins.get(a.draws_from)
            if source is None or source is a:
                raise ValueError(f"{self.name}: {a.name} draws from {a.draws_from!r}, "
                                 "which is not another input argument")
            if source.dtype != a.dtype:
                raise ValueError(f"{self.name}: {a.name} is {a.dtype} and draws from "
                                 f"{source.name}, which is {source.dtype}")
            if source.draws_from:
                raise ValueError(f"{self.name}: {a.name} draws from {source.name}, "
                                 "which itself draws from another argument")

    def _check_unprepared(self) -> None:
        """Reject `unprepared` on an input without `prepare`, and a value that is neither True nor a function.

        Without `prepare` every case already passes the data as generated,
        so the flag would add nothing but cases.
        """
        for a in self.ins:
            if a.unprepared is False:
                continue
            if a.prepare is None:
                raise ValueError(f"{self.name}: {a.name} is tried unprepared, but has no prepare")
            if a.unprepared is not True and not callable(a.unprepared):
                raise ValueError(f"{self.name}: unprepared of {a.name} must be True or a function, "
                                 f"not {a.unprepared!r}")

    @property
    def unprepared_ins(self) -> list[In]:
        """The inputs that are also tried without their `prepare`, in argument order."""
        return [a for a in self.ins if a.unprepared is not False]

    def _check_scalar_sets(self) -> None:
        """Reject scalar sets with a bad name or a value for an unknown scalar."""
        known = {a.name for a in self.scalars}
        seen = {DEFAULT_SCALARS}
        for scalar_set in self.scalar_sets:
            name = scalar_set.name
            if name in seen or name in RESERVED_NAMES or not name.isidentifier():
                raise ValueError(f"{self.name}: scalar set name {name!r} is a duplicate, "
                                 "reserved, or not a plain identifier")
            seen.add(name)
            unknown = sorted(set(scalar_set.values) - known)
            if unknown:
                raise ValueError(f"{self.name}: scalar set {name!r} gives values for "
                                 f"{unknown}, which are not Scalar arguments")
            self._check_timed_classes(scalar_set)
            self._check_timed_distributions(scalar_set)

    def _check_timed_distributions(self, scalar_set: ScalarSet) -> None:
        """Reject a set's own distributions on a set that is not timed, beside no kernel distributions, or by a name in use.

        Args:
            scalar_set: One of the spec's listed scalar sets.
        """
        if not scalar_set.timed_distributions:
            return
        name = scalar_set.name
        if not scalar_set.timed:
            raise ValueError(f"{self.name}: scalar set {name!r} gives timed_distributions but is not timed")
        if not self.distributions:
            raise ValueError(f"{self.name}: scalar set {name!r} gives timed_distributions, but the spec "
                             "has no distributions of its own")
        taken = set(self.distributions)
        for other in self.scalar_sets:
            if other is scalar_set:
                break
            taken |= set(other.timed_distributions)
        clash = sorted(set(scalar_set.timed_distributions) & taken)
        if clash:
            raise ValueError(f"{self.name}: scalar set {name!r} names distributions {clash}, "
                             "which are already in use")
        for dist, make in scalar_set.timed_distributions.items():
            if not callable(make):
                raise ValueError(f"{self.name}: distribution {dist!r} of scalar set {name!r} is not a function")

    def _check_timed_classes(self, scalar_set: ScalarSet) -> None:
        """Reject `timed_classes` on a set that is not timed, for an argument that is not an input, or beside `distributions`.

        Whether each class exists for its argument's type is checked by
        `cases.check_timed_classes`, since the value classes are defined there.

        Args:
            scalar_set: One of the spec's listed scalar sets.
        """
        if not scalar_set.timed_classes:
            return
        name = scalar_set.name
        if not scalar_set.timed:
            raise ValueError(f"{self.name}: scalar set {name!r} gives timed_classes but is not timed")
        if self.distributions:
            raise ValueError(f"{self.name}: scalar set {name!r} gives timed_classes, but the spec's "
                             "distributions supply every timing input")
        inputs = {a.name for a in self.ins}
        unknown = sorted(set(scalar_set.timed_classes) - inputs)
        if unknown:
            raise ValueError(f"{self.name}: scalar set {name!r} gives timed_classes for "
                             f"{unknown}, which are not input arguments")

    def _check_draw_scalars(self) -> None:
        """Reject a `draw_scalars` that is not a function, or that draws a set the judge cannot pass.

        The function is asked for DRAW_PROBES sets from a fixed seed, and each
        goes through the checks every drawn set does (`_drawn_values`), so a
        spec that draws an unknown scalar or a negative count fails when it
        is loaded rather than in the middle of a run.
        """
        if self.draw_scalars is None:
            return
        if not callable(self.draw_scalars):
            raise ValueError(f"{self.name}: draw_scalars must be a function, not {self.draw_scalars!r}")
        if not self.scalars:
            raise ValueError(f"{self.name}: draw_scalars is given, but the kernel has no scalars")
        for index in range(DRAW_PROBES):
            self.scalar_values(drawn_set_name(DRAW_PROBE_SEED, index))
        self._drawn.clear()

    def _drawn_values(self, seed: int, index: int) -> dict[str, int | float]:
        """Draw one scalar set with the spec's `draw_scalars`, and check what it gives.

        Args:
            seed: The seed of the run the set belongs to.
            index: Which of the run's draws it is.

        Returns:
            Scalar argument name -> value, for the scalars the function drew:
            a Python int for an integer scalar and a Python float for a
            floating-point one, an f32 rounded to float32 so that the oracle,
            the edges and the kernel all receive the same number.

        Raises:
            ValueError: The kernel has no `draw_scalars`, or the function
                drew a scalar the kernel does not have, a value that is not a
                number of the scalar's type, or a negative buffer size.
        """
        if self.draw_scalars is None:
            raise ValueError(f"{self.name}: a drawn scalar set was asked for, but the spec has no draw_scalars")
        drawn = self.draw_scalars(np.random.default_rng([seed, index]))
        by_name = {a.name: a for a in self.scalars}
        unknown = sorted(set(drawn) - set(by_name))
        if unknown:
            raise ValueError(f"{self.name}: draw_scalars gave values for {unknown}, which are not Scalar arguments")
        values = {}
        for name, value in drawn.items():
            dtype = by_name[name].dtype
            if dtype in FLOAT_SCALARS:
                value = float(value)
                if dtype == "f32":
                    with np.errstate(over="ignore"):
                        value = float(np.float32(value))
            else:
                low, high = INTEGER_RANGES[dtype]
                if isinstance(value, (float, np.floating)) or int(value) != value or not low <= int(value) <= high:
                    raise ValueError(f"{self.name}: draw_scalars gave {name} = {value!r}, "
                                     f"which is not a whole number in [{low}, {high}]")
                value = int(value)
            values[name] = value
        return values

    @property
    def scalars(self) -> list[Scalar]:
        """The Scalar arguments, in argument order."""
        return [a for a in self.args if isinstance(a, Scalar)]

    @property
    def scalar_set_names(self) -> list[str]:
        """The names of every listed scalar set, the default one first; the drawn ones are not among them."""
        return [DEFAULT_SCALARS] + [scalar_set.name for scalar_set in self.scalar_sets]

    @property
    def timed_scalar_sets(self) -> list[str]:
        """The names of the scalar sets that are timed: the default one first."""
        return [DEFAULT_SCALARS] + [s.name for s in self.scalar_sets if s.timed]

    def timed_tables(self, default_distribution: str) -> list[tuple[str, str]]:
        """Return every timing table: the pairs of an input distribution and a scalar set that are timed.

        Args:
            default_distribution: The name the timing gives its random inputs
                when the spec has no `distributions`.

        Returns:
            (distribution, scalar set) pairs: each of the kernel's
            distributions with every timed set, in that order, then each
            timed set's own distributions with that set alone.
        """
        dists = list(self.distributions) if self.distributions else [default_distribution]
        tables = [(dist, scalars) for dist in dists for scalars in self.timed_scalar_sets]
        for scalar_set in self.scalar_sets:
            if scalar_set.timed:
                tables += [(dist, scalar_set.name) for dist in scalar_set.timed_distributions]
        return tables

    def distribution(self, dist: str, set_name: str = DEFAULT_SCALARS) -> Callable | None:
        """Return the function that makes one named distribution's timing inputs.

        Args:
            dist: The distribution's name.
            set_name: The scalar set it is timed with, whose own
                `timed_distributions` are looked in after the kernel's.

        Returns:
            fn(rng, n) -> {arg: array}, or None when neither the kernel nor
            the set names the distribution, whose inputs are then random.
        """
        if self.distributions and dist in self.distributions:
            return self.distributions[dist]
        for scalar_set in self.scalar_sets:
            if scalar_set.name == set_name:
                return scalar_set.timed_distributions.get(dist)
        return None

    def timed_classes(self, set_name: str = DEFAULT_SCALARS) -> dict[str, str]:
        """Return the value class each input takes when one scalar set is timed.

        Args:
            set_name: The name of a scalar set: the default one, a listed one
                or a drawn one.

        Returns:
            Input argument name -> value class, for the inputs the set's
            `timed_classes` gives; empty for the default set, a drawn set and
            a set that gives none, whose inputs are all random.
        """
        for scalar_set in self.scalar_sets:
            if scalar_set.name == set_name:
                return dict(scalar_set.timed_classes)
        return {}

    def drawn_set_names(self, seed: int, count: int) -> list[str]:
        """Return the names of the scalar sets a run draws, or none when the spec cannot draw.

        Args:
            seed: The seed of the run's fresh cases.
            count: How many sets to draw.

        Returns:
            `count` names made by `drawn_set_name`, or an empty list for a
            spec without `draw_scalars`.
        """
        if self.draw_scalars is None:
            return []
        return [drawn_set_name(seed, index) for index in range(count)]

    def scalar_values(self, set_name: str = DEFAULT_SCALARS) -> dict[str, int | float]:
        """Return the value of every Scalar argument in one scalar set.

        Args:
            set_name: DEFAULT_SCALARS, the name of one of `scalar_sets`, or the
                name of a drawn set (`drawn:<seed>:<index>`), which is drawn
                again from its seed and index.

        Returns:
            Scalar argument name -> value, in argument order. Empty for a
            kernel without scalars.

        Raises:
            ValueError: There is no such set, or a drawn set breaks a rule of
                `_drawn_values` or of the buffer sizes.
        """
        values = {a.name: a.value for a in self.scalars}
        if set_name == DEFAULT_SCALARS:
            return values
        drawn = parse_drawn_set(set_name)
        if drawn is not None:
            if set_name not in self._drawn:
                self._drawn[set_name] = values | self._drawn_values(*drawn)
                self._check_sizes_of(set_name, self._drawn[set_name])
            return dict(self._drawn[set_name])
        for scalar_set in self.scalar_sets:
            if scalar_set.name == set_name:
                return values | scalar_set.values
        raise ValueError(f"{self.name}: no scalar set named {set_name!r}; "
                         f"it has {', '.join(self.scalar_set_names)}")

    def oracle_scalars(self, set_name: str = DEFAULT_SCALARS) -> list:
        """Return the scalar values of one set as the oracle receives them.

        Args:
            set_name: DEFAULT_SCALARS, the name of one of `scalar_sets`, or
                the name of a drawn set.

        Returns:
            One value per Scalar, in argument order: a Python int for an
            integer, a Python float for an f64, and a `np.float32` for an f32,
            so that the oracle computes with the value the kernel is passed
            and not with a double that rounds differently.
        """
        values = self.scalar_values(set_name)
        converted = []
        for a in self.scalars:
            if a.dtype == "f32":
                converted.append(np.float32(values[a.name]))
            elif a.dtype == "f64":
                converted.append(float(values[a.name]))
            else:
                converted.append(int(values[a.name]))
        return converted

    @property
    def ins(self) -> list[In | InOut]:
        """The input buffers, in argument order: inputs (including fixed tables) and in-place buffers."""
        return [a for a in self.args if isinstance(a, (In, InOut))]

    @property
    def oracle_ins(self) -> list[In | InOut]:
        """The input buffers passed to the oracle and swept over value classes: `ins` without `fixed` tables."""
        return [a for a in self.ins if getattr(a, "fixed", None) is None]

    @property
    def outs(self) -> list[Out | InOut]:
        """The buffers the kernel writes as its result, in argument order: outputs and in-place buffers."""
        return [a for a in self.args if isinstance(a, (Out, InOut))]

    @property
    def scratches(self) -> list[Scratch]:
        """The caller-provided scratch buffers, in argument order."""
        return [a for a in self.args if isinstance(a, Scratch)]

    @property
    def buffers(self) -> list[In | Out | InOut | Scratch]:
        """Every pointer argument, in argument order."""
        return [a for a in self.args if isinstance(a, (In, Out, InOut, Scratch))]

    @property
    def out(self) -> Out | InOut | None:
        """The single buffer the kernel writes, or None for kernels that only return a value."""
        outs = self.outs
        return outs[0] if outs else None

    def largest_buffer(self, n: int, set_name: str = DEFAULT_SCALARS) -> int:
        """Return the element count of the largest buffer in one call.

        Args:
            n: The value of the kernel's Size argument.
            set_name: The scalar set the call is made with.

        Returns:
            The largest element count among the kernel's buffers, or `n` for a
            kernel without buffers. For a kernel whose buffers all have `n`
            elements or fewer this is `n`; it is larger when a scalar gives a
            buffer more elements than that.
        """
        scalars = self.scalar_values(set_name)
        counts = [element_count(a, n, scalars=scalars) for a in self.buffers]
        return max([n, *counts])

    @property
    def tolerance_ulp(self) -> int | None:
        """Allowed error in units in the last place, or None when not in ULP tolerance mode."""
        if isinstance(self.mode, dict):
            return self.mode.get(TOLERANCE_ULP)
        return None

    @property
    def tolerance_rel_l2(self) -> float | Callable[[int], float] | None:
        """Allowed relative L2 norm error (constant or callable of `n`), or None when not in rel-L2 mode."""
        if isinstance(self.mode, dict):
            return self.mode.get(TOLERANCE_REL_L2)
        return None

    @property
    def tolerance_scale(self) -> Callable | None:
        """The function giving the magnitude each output element's error is measured at.

        Returns:
            The spec's scale function, which takes the oracle's arguments and
            returns one magnitude per output element, or None when the unit in
            the last place is taken at the size of the value itself.
        """
        if isinstance(self.mode, dict):
            return self.mode.get(TOLERANCE_SCALE)
        return None

    @property
    def float_ins(self) -> list[In | InOut]:
        """The non-fixed inputs of a floating-point or complex type, in argument order."""
        return [a for a in self.oracle_ins if a.dtype in NUMERIC_FLOAT_DTYPES]

    @property
    def exact_classes(self) -> tuple[str, ...]:
        """The value classes on which a tolerance kernel is compared exactly; empty if none."""
        if isinstance(self.mode, dict):
            return tuple(self.mode.get(TOLERANCE_EXACT_ON, ()))
        return ()

    def allowed_ulp(self, classes: dict[str, str]) -> int | None:
        """Return the ULP tolerance one case is compared with.

        Args:
            classes: The value class of each input argument in the case, by
                argument name. An argument left out counts as random.

        Returns:
            The spec's tolerance in units in the last place, or None for an
            exact comparison: in exact mode, in relative L2 mode, and in ULP
            tolerance mode when every floating-point input has one of the
            classes of `exact_on`.
        """
        exact = self.exact_classes
        if exact and all(classes.get(a.name) in exact for a in self.float_ins):
            return None
        return self.tolerance_ulp

    def allowed_rel_l2(self, classes: dict[str, str], n: int) -> float | None:
        """Return the relative L2 tolerance one case is compared with.

        Args:
            classes: The value class of each input argument in the case, by
                argument name. An argument left out counts as random.
            n: Element count of the case.

        Returns:
            The allowed relative L2 error, or None for an exact comparison:
            in exact or ULP mode, or when every floating-point/complex input
            has one of the classes of `exact_on`.
        """
        tol = self.tolerance_rel_l2
        if tol is None:
            return None
        exact = self.exact_classes
        if exact and all(classes.get(a.name) in exact for a in self.float_ins):
            return None
        return float(tol(n)) if callable(tol) else float(tol)


def load_spec(kernel_dir: Path) -> Kernel:
    """Import `spec.py` from a kernel directory and return its `KERNEL`."""
    path = Path(kernel_dir) / "spec.py"
    if not path.exists():
        raise FileNotFoundError(f"no spec.py in {kernel_dir}")
    module_spec = importlib.util.spec_from_file_location(f"_hk_spec_{path.parent.name}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    kernel = getattr(module, "KERNEL", None)
    if not isinstance(kernel, Kernel):
        raise ValueError(f"{path} must define KERNEL = Kernel(...)")
    return kernel
