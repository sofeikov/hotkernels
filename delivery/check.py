"""Runs the cases: each call once on plain NumPy and once with hotkernels
installed, and compares everything a caller could observe.

Two runs of a case agree when the result has the same type, element type,
shape, flags and bytes (or, for a kernel that declares a tolerance, values
within it), the same exception was raised with the same message, the same
warnings were issued, and the arguments are in the same state afterwards.
On top of that each case says whether a kernel should have taken the call,
and the binding's counters are checked against it: a condition in the
binding that silently stopped matching would pass every comparison while
delivering nothing.
"""
from __future__ import annotations

import array
import functools
import hashlib
import logging
import importlib
import multiprocessing
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

import hotkernels
from hotkernels.environment import BINDING_MODULE
from hotkernels.hooks import (
    BOTTLENECK_HOOKS,
    FUNCTION,
    HAS_SCIPY_INEXACT,
    HOOKS,
    KERNELS,
    METHOD,
    SCIPY_HOOKS,
)

from . import guard_pages as G
from .cases import ANY, INEXACT_OPERATIONS, OPERATIONS, Case
from judge.worker import _matches_rel_l2

log = logging.getLogger(__name__)

# Bytes of a digest that stands in for an array's contents.
DIGEST_BYTES = 16
# Largest buffer (bytes) compared directly as raw bytes instead of hashing with blake2b.
_INLINE_BYTES = 256
# Minimum length for hashing homogeneous Python float/bool/int sequences through a C buffer.
_SEQUENCE_FAST_MIN = 16
# Longest description of a value shown in a failure.
SHOWN_CHARACTERS = 300

# Bits of the significand NumPy reports (`np.finfo(np.longdouble).nmant`)
# for the x87 80-bit extended format, which a long double is on x86-64 Linux.
# The format stores 64 significand bits with the leading one explicit, and
# NumPy counts the 63 after it.
X87_SIGNIFICAND_BITS = 63
# Bytes of an x87 80-bit value: 8 of significand and 2 of sign and exponent.
# NumPy stores it in 16 bytes and leaves the 6 after these as they were, so
# they differ from run to run and say nothing about the value.
X87_VALUE_BYTES = 10
# True on platforms whose `longdouble` is the padded x87 80-bit format.
_IS_X87 = np.finfo(np.longdouble).nmant == X87_SIGNIFICAND_BITS
# Item size of `longdouble`, cached alongside `_IS_X87` for fast x87 slicing.
_LONGDOUBLE_ITEMSIZE = np.dtype(np.longdouble).itemsize
# Element types whose x87 padding bytes must be stripped before comparing.
_X87_DTYPES = (np.longdouble, np.clongdouble)
# Exact-type tuple used by fast scalar/array checks in `describe()`.
_NDARRAY_TYPE = np.ndarray
_MASKED_TYPE = np.ma.MaskedArray
_GENERIC_TYPE = np.generic

# What a case ended in.
RETURNED = "returned"
RAISED = "raised"

# Shares each operation's cases are split into when the check runs in several
# processes. Enough that the operation with the most work (clip, about 40
# seconds of it on an Apple M1 Pro) does not leave one process running alone
# at the end; few enough that each share is still a second or more of work
# for the larger operations, against 5 ms to install and uninstall.
SHARDS_PER_OPERATION = 12
# How worker processes are started. Spawned, not forked: a fork of a process
# whose NumPy has started its BLAS threads can deadlock, and spawn behaves the
# same on macOS and Linux.
START_METHOD = "spawn"


@dataclass(frozen=True)
class Outcome:
    """Everything observable about one run of a case."""

    # (RETURNED, description of the result) or (RAISED, exception type, message).
    ending: tuple
    # (category name, message) of every warning issued, in order.
    warnings: tuple
    # Description of the arguments after the call.
    arguments: tuple
    # The result itself, kept only for cases compared within a tolerance.
    raw: object = None
    # The arguments after the call, kept only for cases compared within a
    # tolerance (so an in-place `out=` argument can be checked within tolerance).
    raw_arguments: tuple | None = None


@dataclass(frozen=True)
class Failure:
    """One case whose two runs disagree, or whose kernel expectation failed."""

    # The case's label.
    label: str
    # What disagreed.
    problem: str
    # What plain NumPy gave, shortened.
    expected: str
    # What the run with hotkernels gave, shortened.
    got: str


@dataclass(frozen=True)
class Summary:
    """The outcome of one operation's cases."""

    # Operation name, with a suffix for the run under install(inexact=True).
    operation: str
    # Number of cases run.
    cases: int
    # Number of cases a kernel took.
    taken: int
    # The cases that failed.
    failures: tuple[Failure, ...]


def _digest(data: bytes) -> str:
    """Return a short hash that stands in for a buffer's contents."""
    return hashlib.blake2b(data, digest_size=DIGEST_BYTES).hexdigest()


def _value_bytes(array: np.ndarray) -> bytes:
    """Return the bytes of an array's elements that hold their values, in C order.

    That is every byte, except for a long double or complex long double in
    the x87 80-bit format (x86-64 Linux): there only the first
    X87_VALUE_BYTES of each 16-byte long double are kept, since NumPy leaves
    the padding after them as it was. On ARM64 macOS a long double is a
    double, and on ARM64 Linux an IEEE quad with no padding; both keep every
    byte.

    Args:
        array: Any array, of any layout.

    Returns:
        The bytes to compare: equal for two arrays of one element type and
        shape exactly when their elements have the same bits.
    """
    contiguous = array if array.flags.c_contiguous else np.ascontiguousarray(array)
    if _IS_X87 and contiguous.dtype.type in _X87_DTYPES:
        # A complex long double is two long doubles, each padded the same way.
        # ravel() promotes 0-d arrays to 1-d so changing itemsize via view() succeeds.
        elements = contiguous.ravel().view(np.uint8).reshape(-1, _LONGDOUBLE_ITEMSIZE)
        return elements[:, :X87_VALUE_BYTES].tobytes()
    return contiguous.tobytes()


def _array_contents(array: np.ndarray) -> bytes | str:
    """Return comparable contents for an ndarray: repr for object arrays, raw bytes if small, or blake2b digest.

    Because `describe()` also includes `dtype.str` and `shape`, two descriptions
    compared for equality always have identical byte counts and therefore always
    take the same raw-vs-digest branch.

    Args:
        array: Any non-masked ndarray.

    Returns:
        `repr(array.tolist())` for object arrays, raw value bytes when at most
        `_INLINE_BYTES`, or a `DIGEST_BYTES`-byte blake2b digest otherwise.
    """
    if array.dtype.hasobject:
        return repr(array.tolist())
    contiguous = array if array.flags.c_contiguous else np.ascontiguousarray(array)
    if _IS_X87 and contiguous.dtype.type in _X87_DTYPES:
        # ravel() promotes 0-d arrays to 1-d so changing itemsize via view() succeeds.
        data = contiguous.ravel().view(np.uint8).reshape(-1, _LONGDOUBLE_ITEMSIZE)[:, :X87_VALUE_BYTES].tobytes()
        return data if len(data) <= _INLINE_BYTES else hashlib.blake2b(data, digest_size=DIGEST_BYTES).digest()
    if contiguous.nbytes <= _INLINE_BYTES:
        return contiguous.tobytes()
    view = contiguous if contiguous.ndim == 1 else contiguous.ravel()
    try:
        return hashlib.blake2b(view, digest_size=DIGEST_BYTES).digest()
    except (BufferError, TypeError):
        return hashlib.blake2b(contiguous.tobytes(), digest_size=DIGEST_BYTES).digest()


def _describe_homogeneous_sequence(type_name: str, seq: list | tuple) -> tuple | None:
    """Hash a homogeneous float, bool, or fixed-width int sequence via a C buffer.

    Returns None for mixed types, object elements, or arbitrary-precision ints
    that do not fit in int64 or uint64, so `describe()` falls back to recursive
    per-element descriptions.

    Args:
        type_name: `"list"` or `"tuple"`.
        seq: Non-empty sequence longer than `_SEQUENCE_FAST_MIN`.

    Returns:
        A comparable descriptor tuple, or None to use element-wise comparison.
    """
    types = set(map(type, seq))
    if len(types) != 1:
        return None
    elem_type = next(iter(types))
    if elem_type is float:
        buf = array.array("d", seq)
        return (type_name, "float_seq", len(seq), hashlib.blake2b(buf, digest_size=DIGEST_BYTES).digest())
    if elem_type is bool:
        buf = bytes(seq)
        return (type_name, "bool_seq", len(seq), hashlib.blake2b(buf, digest_size=DIGEST_BYTES).digest())
    if elem_type is int:
        for typecode in ("q", "Q"):
            try:
                buf = array.array(typecode, seq)
            except OverflowError:
                continue
            return (type_name, "int_seq", len(seq), typecode, hashlib.blake2b(buf, digest_size=DIGEST_BYTES).digest())
    return None


def describe(value: object) -> tuple:
    """Reduce a value to a comparable description.

    An array becomes its type, element type, shape, flags and either raw bytes
    (for small buffers) or a hash of its bytes, so +0.0 differs from -0.0 and
    NaNs are compared by their bits. A masked array adds its mask. Containers
    are described element by element. An x87 long double is compared by its
    value bytes only (`_value_bytes`).

    Args:
        value: A result, or an argument after a call.

    Returns:
        A nested tuple that is equal for two values exactly when a caller
        could not tell them apart.
    """
    value_type = type(value)
    if value_type is _NDARRAY_TYPE:
        flags = value.flags
        return ("array", "ndarray", value.dtype.str, value.shape,
                (flags.c_contiguous, flags.f_contiguous, flags.writeable),
                _array_contents(value))
    if isinstance(value, _MASKED_TYPE):
        return ("masked", value_type.__name__, describe(np.asarray(value.data)), describe(np.ma.getmaskarray(value)))
    if isinstance(value, _NDARRAY_TYPE):
        flags = value.flags
        return ("array", value_type.__name__, value.dtype.str, value.shape,
                (flags.c_contiguous, flags.f_contiguous, flags.writeable),
                _array_contents(value))
    if isinstance(value, _GENERIC_TYPE):
        if _IS_X87 and value_type in _X87_DTYPES:
            data = _value_bytes(np.asarray(value))
        else:
            data = value.tobytes()
        return ("scalar", value_type.__name__, value.dtype.str, data)
    if value_type is tuple or value_type is list:
        if len(value) > _SEQUENCE_FAST_MIN:
            fast = _describe_homogeneous_sequence(value_type.__name__, value)
            if fast is not None:
                return fast
        return (value_type.__name__, tuple(describe(item) for item in value))
    if isinstance(value, (tuple, list)):
        return (value_type.__name__, tuple(describe(item) for item in value))
    return ("object", value_type.__name__, repr(value))


def capture(case: Case, arguments: tuple | None = None, guarded: bool = False,
            _issued: list[tuple[str, str]] | None = None) -> Outcome:
    """Run one case and record everything observable about it.

    Args:
        case: The case.
        arguments: Its arguments, built by `case.make()` for this run, or
            None to build them here. Building them first lets a caller read
            the counters after the arguments exist and before the call: the
            ufunc lane counts the ufunc calls that build them.
        guarded: Whether to enable the loaded guard-page allocator around
            `case.make()` and `case.call()`, leaving `describe()` on NumPy's
            default allocator.
        _issued: Optional reusable warning list owned by an outer
            `warnings.catch_warnings()` block in `run_operation()`. Cleared
            right before `case.call()` so warnings from `case.make()` are not
            attributed to the call.

    Returns:
        The outcome, with the raw result kept when the case has a tolerance.
    """
    if arguments is None:
        if guarded:
            with G.active():
                arguments = case.make()
        else:
            arguments = case.make()
    raw = None
    if _issued is not None:
        _issued.clear()
        try:
            if guarded:
                with G.active():
                    raw = case.call(*arguments)
            else:
                raw = case.call(*arguments)
            ending = (RETURNED, describe(raw))
        except Exception as error:  # Any exception is a result to compare.
            ending = (RAISED, type(error).__name__, str(error))
        recorded = tuple(_issued) if _issued else ()
    else:
        with warnings.catch_warnings(record=True) as issued:
            warnings.simplefilter("always")
            try:
                if guarded:
                    with G.active():
                        raw = case.call(*arguments)
                else:
                    raw = case.call(*arguments)
                ending = (RETURNED, describe(raw))
            except Exception as error:  # Any exception is a result to compare.
                ending = (RAISED, type(error).__name__, str(error))
        recorded = tuple((w.category.__name__, str(w.message)) for w in issued)
    return Outcome(ending, recorded, describe(arguments), raw if case.tolerance else None,
                   arguments if case.tolerance else None)


def _arrays_match_tolerance(a: object, b: object, ulp: int, scale: np.ndarray | None,
                            wrap: float | None = None) -> bool:
    """Compare two values recursively, allowing `ulp` ULP on finite floating-point elements.

    Args:
        a: Expected value from plain NumPy.
        b: Value from hotkernels.
        ulp: Allowed difference in units in the last place.
        scale: Per-element scale magnitude array, or None to use the larger
            of the two elements compared.
        wrap: Optional modulus for cyclic comparisons (for example `180.0` for
            angles modulo 180 degrees), or None for linear distance.

    Returns:
        True when both values have matching types, shapes and dtypes, exact
        special values (infinities and NaNs), and finite floats within `ulp`.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_arrays_match_tolerance(x, y, ulp, scale, wrap) for x, y in zip(a, b))
    if isinstance(a, np.floating):
        a = np.asarray(a)
        b = np.asarray(b)
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        return describe(a) == describe(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind != "f":
        return describe(a) == describe(b)
    special = ~np.isfinite(a) | ~np.isfinite(b)
    identical = (a == b) | (np.isnan(a) & np.isnan(b))
    if scale is None and wrap is None:
        # In IEEE-754 bit order, ±inf is 1 ULP past ±DBL_MAX / ±FLT_MAX.
        one_inf = (np.isinf(a) & np.isfinite(b)) | (np.isinf(b) & np.isfinite(a))
        if np.any(one_inf):
            unsigned = f"u{a.dtype.itemsize}"
            mag_mask = np.uint64((1 << (8 * a.dtype.itemsize - 1)) - 1)
            a_mag = (np.ascontiguousarray(a).view(unsigned).astype(np.uint64) & mag_mask).astype(np.int64)
            b_mag = (np.ascontiguousarray(b).view(unsigned).astype(np.uint64) & mag_mask).astype(np.int64)
            overflow_close = one_inf & (np.signbit(a) == np.signbit(b)) & (np.abs(a_mag - b_mag) <= ulp)
            identical = identical | overflow_close
    with np.errstate(invalid="ignore", over="ignore"):
        if scale is None:
            magnitude = np.maximum(np.abs(a), np.abs(b))
        else:
            if scale.size == a.size and scale.shape != a.shape:
                scale = scale.reshape(a.shape)
            magnitude = np.minimum(np.abs(scale), np.finfo(a.dtype).max).astype(a.dtype)
        diff = np.abs(b - a)
        if wrap is not None:
            period = np.asarray(wrap, dtype=a.dtype)
            diff = np.minimum(diff, np.abs(period - diff))
        close = diff <= ulp * np.spacing(magnitude)
    return bool(np.where(special, identical, close).all())


def _arrays_match_rel_l2(a: object, b: object, tol_fn) -> bool:
    """Compare two values recursively under a relative L2 norm tolerance.

    Args:
        a: Expected value from plain NumPy.
        b: Value from hotkernels.
        tol_fn: Callable `fn(n) -> float` or float constant giving the relative L2 bound.

    Returns:
        True when types, shapes, dtypes, and flags match and values satisfy the
        relative L2 norm bound.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_arrays_match_rel_l2(x, y, tol_fn) for x, y in zip(a, b))
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        return describe(a) == describe(b)
    flags_a = (a.flags.c_contiguous, a.flags.f_contiguous, a.flags.writeable)
    flags_b = (b.flags.c_contiguous, b.flags.f_contiguous, b.flags.writeable)
    if a.dtype != b.dtype or a.shape != b.shape or flags_a != flags_b:
        return False
    if a.dtype.kind not in ("f", "c"):
        return describe(a) == describe(b)
    n = max(a.size, 2)
    rtol = float(tol_fn(n)) if callable(tol_fn) else float(tol_fn)
    ok, _ = _matches_rel_l2(b.ravel(), a.ravel(), rtol)
    return ok


def _within_tolerance(case: Case, expected: Outcome, got: Outcome) -> bool:
    """Say whether a result is within the tolerance its kernel's spec declares.

    The rule is the judge's: for ULP specs, NaN and infinity must be in the
    same positions and finite elements within `tolerance_ulp` ULP; for relative
    L2 specs, float/complex outputs must satisfy `tolerance_rel_l2`.

    Args:
        case: A case with a tolerance.
        expected: The run on plain NumPy.
        got: The run with hotkernels.

    Returns:
        True when both runs returned values of one type and shape that agree
        within the tolerance.
    """
    rel_l2 = getattr(case.tolerance, "tolerance_rel_l2", None)
    if rel_l2 is not None:
        return _arrays_match_rel_l2(expected.raw, got.raw, rel_l2)
    scale = None
    if case.tolerance.tolerance_scale is not None:
        scale = np.asarray(case.tolerance.tolerance_scale(*(np.asarray(a).ravel() for a in case.make())), dtype=np.float64)
    wrap = getattr(case.tolerance, "tolerance_wrap", None)
    return _arrays_match_tolerance(expected.raw, got.raw, case.tolerance.tolerance_ulp, scale, wrap)


def _arguments_within_tolerance(case: Case, expected: Outcome, got: Outcome) -> bool:
    """Say whether post-call arguments agree within the case's tolerance (for in-place `out=`).

    Args:
        case: A case with a tolerance.
        expected: The run on plain NumPy.
        got: The run with hotkernels.

    Returns:
        True when every argument matches within the spec's tolerance.
    """
    if expected.raw_arguments is None or got.raw_arguments is None:
        return False
    rel_l2 = getattr(case.tolerance, "tolerance_rel_l2", None)
    if rel_l2 is not None:
        return _arrays_match_rel_l2(expected.raw_arguments, got.raw_arguments, rel_l2)
    scale = None
    if case.tolerance.tolerance_scale is not None:
        scale = np.asarray(case.tolerance.tolerance_scale(*(np.asarray(a).ravel() for a in case.make())), dtype=np.float64)
    return _arrays_match_tolerance(expected.raw_arguments, got.raw_arguments, case.tolerance.tolerance_ulp, scale)


def _shorten(value: object) -> str:
    """Format a value for a failure message, cut to a readable length."""
    text = repr(value)
    return text if len(text) <= SHOWN_CHARACTERS else text[:SHOWN_CHARACTERS] + "..."


def _disagreement(case: Case, expected: Outcome, got: Outcome) -> Failure | None:
    """Compare the two runs of a case.

    Args:
        case: The case.
        expected: The run on plain NumPy.
        got: The run with hotkernels installed.

    Returns:
        A Failure naming the first thing that differs, or None.
    """
    if expected.ending != got.ending:
        both_returned = expected.ending[0] == got.ending[0] == RETURNED
        if not (case.tolerance and both_returned and _within_tolerance(case, expected, got)):
            return Failure(case.label, "result differs", _shorten(expected.ending), _shorten(got.ending))
    if expected.warnings != got.warnings:
        return Failure(case.label, "warnings differ", _shorten(expected.warnings), _shorten(got.warnings))
    if expected.arguments != got.arguments:
        if not (case.tolerance and _arguments_within_tolerance(case, expected, got)):
            return Failure(case.label, "arguments differ after the call", _shorten(expected.arguments), _shorten(got.arguments))
    return None


def _expectation_failure(case: Case, own_kernels: tuple[str, ...], before: dict, after: dict) -> Failure | None:
    """Check the binding's counters against what a case expects.

    Args:
        case: The case.
        own_kernels: The kernels of the case's operation.
        before: Calls taken per kernel before the case ran.
        after: The same afterwards.

    Returns:
        A Failure when the expected kernel did not run, or when one of the
        operation's kernels ran for a call that must be left to NumPy.
    """
    if case.expect == ANY:
        return None
    ran = [kernel for kernel in own_kernels if after[kernel] > before[kernel]]
    if case.expect is None and ran:
        return Failure(case.label, "a kernel took a call that belongs to NumPy", "no kernel", ", ".join(ran))
    if case.expect is not None and after[case.expect] <= before[case.expect]:
        return Failure(case.label, "the kernel did not take the call", case.expect, ", ".join(ran) or "no kernel")
    return None


def operation_kernels(operation: str) -> tuple[str, ...]:
    """Return the names of the kernels that serve an operation."""
    return tuple(kernel.name for kernel in KERNELS if kernel.operation == operation)


@dataclass(frozen=True)
class CaseFilter:
    """Which cases a run keeps. A dataclass rather than a closure, so that it
    can be sent to the worker processes."""

    # Keep only cases of the operation with this name; None keeps every operation.
    only: str | None = None
    # Keep only cases whose label contains this text; None keeps every case.
    text: str | None = None

    def __call__(self, case: Case) -> bool:
        """Say whether a case passes both filters.

        Args:
            case: The case.

        Returns:
            True when the case runs.
        """
        return (self.only is None or case.operation == self.only) and (self.text is None or self.text in case.label)


def summary_name(operation: str, inexact: bool) -> str:
    """Return the name an operation's summary carries.

    Args:
        operation: Operation name.
        inexact: Whether its cases run under install(inexact=True).

    Returns:
        The operation's name, with a suffix for the inexact run.
    """
    return f"{operation} (inexact)" if inexact else operation


def _expectation_failure_counts(case: Case, own_kernels: tuple[str, ...], own_count: int,
                                expect_pos: dict[str, int], before: tuple[int, ...],
                                after: tuple[int, ...]) -> Failure | None:
    """Check compact counter tuples against what a case expects.

    Args:
        case: The case.
        own_kernels: The kernels of the case's operation, matching the first
            `own_count` positions of `before` and `after`.
        own_count: Number of leading positions belonging to `own_kernels`.
        expect_pos: Kernel name -> index in `before` and `after`.
        before: Counts read via `binding.taken_at()` before the call.
        after: Counts read via `binding.taken_at()` after the call.

    Returns:
        A Failure when the expected kernel did not run, or when one of the
        operation's kernels ran for a call that must be left to NumPy.
    """
    expect = case.expect
    if expect == ANY:
        return None
    if before == after:
        if expect is None:
            return None
        return Failure(case.label, "the kernel did not take the call", expect, "no kernel")
    if expect is None:
        ran = [own_kernels[i] for i in range(own_count) if after[i] > before[i]]
        if ran:
            return Failure(case.label, "a kernel took a call that belongs to NumPy", "no kernel", ", ".join(ran))
        return None
    pos = expect_pos[expect]
    if after[pos] <= before[pos]:
        ran = [own_kernels[i] for i in range(own_count) if after[i] > before[i]]
        return Failure(case.label, "the kernel did not take the call", expect, ", ".join(ran) or "no kernel")
    return None


def _counter_reader(binding: object, own_kernels: tuple[str, ...],
                    selected: list[Case]) -> tuple[Callable[[], tuple[int, ...]], int, dict[str, int]] | None:
    """Return a fast tuple-based counter reader when supported by the binding.

    Args:
        binding: The imported `_binding` module.
        own_kernels: Kernels serving the current operation.
        selected: Cases that will be checked in this operation.

    Returns:
        `(read, own_count, expect_pos)` where `read()` returns a tuple of
        `hk_taken` counts, or None if the binding lacks `taken_at`.
    """
    taken_at = getattr(binding, "taken_at", None)
    kernel_names = getattr(binding, "kernel_names", None)
    if taken_at is None or kernel_names is None:
        return None
    watched = tuple(dict.fromkeys((*own_kernels, *(c.expect for c in selected if c.expect not in (None, ANY)))))
    name_to_idx = {name: idx for idx, name in enumerate(kernel_names())}
    indices = tuple(name_to_idx[name] for name in watched)
    expect_pos = {name: idx for idx, name in enumerate(watched)}
    return (lambda: taken_at(indices)), len(own_kernels), expect_pos


def _run_memory_only(operation: str, selected: list[Case], inexact: bool) -> Summary:
    """Run one operation's cases with hotkernels installed, checking only crashes and dispatch.

    Used by guard-page and sanitizer runs where another job already verifies
    result equivalence against plain NumPy on the same platform. Skips the
    plain-NumPy reference call and result hashing while still checking that the
    expected kernel took each call.

    Args:
        operation: Operation name.
        selected: Cases already filtered.
        inexact: Whether to install the kernels that are not bit-identical.

    Returns:
        The summary. hotkernels is left uninstalled.
    """
    hotkernels.install(inexact=inexact)
    binding = importlib.import_module(BINDING_MODULE)
    own_kernels = operation_kernels(operation)
    reader = _counter_reader(binding, own_kernels, selected)
    guarded = G.is_loaded()
    failures, taken = [], 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if reader is not None:
                read_counters, own_count, expect_pos = reader
                for case in selected:
                    if guarded:
                        with G.active():
                            arguments = case.make()
                            before = read_counters()
                            try:
                                case.call(*arguments)
                            except Exception:  # Negative cases intentionally raise.
                                pass
                            after = read_counters()
                    else:
                        arguments = case.make()
                        before = read_counters()
                        try:
                            case.call(*arguments)
                        except Exception:  # Negative cases intentionally raise.
                            pass
                        after = read_counters()
                    if before != after:
                        taken += any(after[i] > before[i] for i in range(own_count))
                    failure = _expectation_failure_counts(case, own_kernels, own_count, expect_pos, before, after)
                    if failure:
                        failures.append(failure)
            else:
                for case in selected:
                    if guarded:
                        with G.active():
                            arguments = case.make()
                            before = binding.counters()[0]
                            try:
                                case.call(*arguments)
                            except Exception:  # Negative cases intentionally raise.
                                pass
                            after = binding.counters()[0]
                    else:
                        arguments = case.make()
                        before = binding.counters()[0]
                        try:
                            case.call(*arguments)
                        except Exception:  # Negative cases intentionally raise.
                            pass
                        after = binding.counters()[0]
                    taken += any(after[kernel] > before[kernel] for kernel in own_kernels)
                    failure = _expectation_failure(case, own_kernels, before, after)
                    if failure:
                        failures.append(failure)
    finally:
        hotkernels.uninstall()
    return Summary(summary_name(operation, inexact), len(selected), taken, tuple(failures))


def run_operation(operation: str, cases: Iterable[Case], inexact: bool, keep: Callable[[Case], bool],
                  memory_only: bool = False) -> Summary:
    """Run one operation's cases on plain NumPy, then with hotkernels installed.

    Args:
        operation: Operation name.
        cases: The cases.
        inexact: Whether to install the kernels that are not bit-identical.
        keep: Says which cases to run.
        memory_only: When True, skip the plain-NumPy pass and result hashing,
            exercising hotkernels for memory safety and dispatch counts only.

    Returns:
        The summary. hotkernels is left uninstalled.
    """
    selected = [case for case in cases if keep(case)]
    hotkernels.uninstall()
    if memory_only:
        return _run_memory_only(operation, selected, inexact)
    issued: list[tuple[str, str]] = []
    guarded = G.is_loaded()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = lambda msg, cat, *_: issued.append((cat.__name__, str(msg)))
        expected = [capture(case, _issued=issued) for case in selected]
        hotkernels.install(inexact=inexact)
        binding = importlib.import_module(BINDING_MODULE)
        own_kernels = operation_kernels(operation)
        reader = _counter_reader(binding, own_kernels, selected)
        failures, taken = [], 0
        try:
            if reader is not None:
                read_counters, own_count, expect_pos = reader
                for case, want in zip(selected, expected):
                    if guarded:
                        with G.active():
                            arguments = case.make()
                    else:
                        arguments = case.make()
                    before = read_counters()
                    got = capture(case, arguments, guarded=guarded, _issued=issued)
                    after = read_counters()
                    if before != after:
                        taken += any(after[i] > before[i] for i in range(own_count))
                    failure = (_disagreement(case, want, got)
                               or _expectation_failure_counts(case, own_kernels, own_count, expect_pos, before, after))
                    if failure:
                        failures.append(failure)
            else:
                for case, want in zip(selected, expected):
                    if guarded:
                        with G.active():
                            arguments = case.make()
                    else:
                        arguments = case.make()
                    before = binding.counters()[0]
                    got = capture(case, arguments, guarded=guarded, _issued=issued)
                    after = binding.counters()[0]
                    taken += any(after[kernel] > before[kernel] for kernel in own_kernels)
                    failure = _disagreement(case, want, got) or _expectation_failure(case, own_kernels, before, after)
                    if failure:
                        failures.append(failure)
        finally:
            hotkernels.uninstall()
    return Summary(summary_name(operation, inexact), len(selected), taken, tuple(failures))


# Name of the summary line for the checks of install() and uninstall() themselves.
INSTALLATION = "install and uninstall"
# What a function or method hook's name is an attribute of, by the part of the
# name before the dot: `function.sum` is np.sum, `method.sum` is
# np.ndarray.sum and `ufunc.reduceat` is np.ufunc.reduceat. Each such object
# must be the same object after install() and after uninstall().
_HOOK_OWNERS = {"function": np, "method": np.ndarray, "ufunc": np.ufunc, "random": np.random.Generator,
                "random_state": np.random.RandomState}
# The hooks behind the clip ufunc's loop, which also take every call the
# function and method hooks of clip take.
_CLIP_LOOP_HOOKS = ("loop.clip.f32", "loop.clip.f64")
# Element count of the arrays the check of clip's direct path clips.
_DIRECT_CLIP_N = 16


# bottleneck's functions whose call pointers hotkernels changes.
_BOTTLENECK_FUNCTIONS = ("nanmean", "nanstd", "nanmin", "nanmax", "nanmedian")

# Run in a fresh interpreter: install() must not import bottleneck, and an
# import after it must be served, with bottleneck's own answer, and stop being
# served after uninstall(). Prints "ok" when all of that holds.
_LATE_IMPORT_PROGRAM = """
import sys, numpy as np, hotkernels
hotkernels.install()
assert "bottleneck" not in sys.modules, "install() imported bottleneck"
import bottleneck
x = np.random.default_rng(0).standard_normal((300, 41))
taken = bottleneck.nanstd(x, axis=0, ddof=1)
calls = {k.name: k.calls for k in hotkernels.report().kernels}["nanstd_cols_f64"]
assert calls == 1, f"the late import was not served: {calls} calls"
hotkernels.uninstall()
assert bottleneck.nanstd(x, axis=0, ddof=1).tobytes() == taken.tobytes(), "results differ"
assert not any(type(f).__name__ == "_DeferredModuleFinder" for f in sys.meta_path), "the finder is left behind"
print("ok")
"""

# Run in a fresh interpreter: a `bottleneck.reduce` whose functions are not
# what the hook was written for (here Python functions) must leave the five
# hooks off, say so in report(), and keep the functions working. Prints "ok".
_FOREIGN_LAYOUT_PROGRAM = """
import sys, types, hotkernels
fake = types.ModuleType("bottleneck.reduce")
for name in ("nanmean", "nanstd", "nanmin", "nanmax", "nanmedian"):
    setattr(fake, name, lambda a, axis=None, ddof=0: "bottleneck's own")
sys.modules["bottleneck.reduce"] = fake
hotkernels.install()
report = hotkernels.report()
assert report.installed, "install() did not install the rest"
assert sum("bottleneck" in p for p in report.problems) == 5, report.problems
assert fake.nanmean(None, axis=0) == "bottleneck's own"
print("ok")
"""


def _runs_clean(program: str) -> bool:
    """Run a check in a fresh interpreter and say whether it printed "ok".

    Args:
        program: Python source that prints "ok" when its statement holds.

    Returns:
        Whether it did, exiting without an error.
    """
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        log.debug("fresh interpreter failed: %s", done.stderr)
    return done.returncode == 0 and done.stdout.strip() == "ok"


def _bottleneck_objects() -> list[object]:
    """Return bottleneck's functions that hotkernels changes pointers in."""
    import bottleneck

    return [getattr(bottleneck, name) for name in _BOTTLENECK_FUNCTIONS]


def _resolve_attr(obj: object, path: str) -> object:
    """Resolve a dotted attribute path on an object.

    Args:
        obj: Root object (such as the `numpy` module or `np.ndarray`).
        path: One or more dot-separated attribute names (e.g. `"fft.fft"`).

    Returns:
        The attribute reached by following each component of `path`.
    """
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _numpy_objects() -> list[object]:
    """Return the NumPy functions and methods hotkernels changes pointers in.

    Read from the package's own table of hooks, so a hook added there is
    checked here without being listed again. The ufunc call hook changes a
    field of every ufunc, not an attribute, and is not of either kind.
    """
    names = (hook.name.split(".", 1) for hook in HOOKS if hook.kind in (FUNCTION, METHOD))
    return [_resolve_attr(_HOOK_OWNERS[owner], attribute) for owner, attribute in names]


def _kernel_calls(binding) -> int:
    """Return how many calls all kernels have taken."""
    return sum(binding.counters()[0].values())


def _exercise() -> None:
    """Make one call to each kind of hook that a kernel takes when installed."""
    x = np.arange(1000, dtype=np.float64)
    mask = x > 500
    x.argmax(), np.clip(x, 0.0, 1.0), np.count_nonzero(x), x.astype(np.uint8).sum(), x[mask]
    x[mask] = 0.0


def _clip_direct_path(binding) -> bool:
    """Say whether `np.clip` and `x.clip` reach the clip kernels without the clip loop.

    The loop hook takes every call the function and method hooks take, so
    the kernel counters cannot tell which ran. With the loop hooks removed
    for the moment, only the direct path can move them.

    Args:
        binding: The extension module, with hotkernels installed.

    Returns:
        True when each of the four calls, `np.clip` and `x.clip` on float32
        and on float64, moved its kernel's counter and gave NumPy's answer.
    """
    for hook in _CLIP_LOOP_HOOKS:
        binding.remove(hook)
    try:
        served = []
        for dtype, kernel in ((np.float32, "clip_f32"), (np.float64, "clip_f64")):
            x = np.linspace(-1.0, 1.0, _DIRECT_CLIP_N, dtype=dtype)
            expected = np.minimum(np.maximum(x, dtype(-0.5)), dtype(0.5))
            for clip in (np.clip, np.ndarray.clip):
                before = binding.counters()[0][kernel]
                result = clip(x, -0.5, 0.5)
                right = result.dtype == dtype and np.array_equal(result, expected)
                served.append(right and binding.counters()[0][kernel] == before + 1)
        return all(served)
    finally:
        for hook in _CLIP_LOOP_HOOKS:
            binding.apply(hook)


# Shapes for the checks that one Python call of argmax counts once in
# report(), however many times NumPy calls the type slot for it: short rows
# of a three-dimensional array, which the rows hook leaves to NumPy and the
# slot takes one by one, and columns of 1,000, which it takes with `axis=0`.
_COUNTED_ROWS_SHAPE = (300, 3, 2)
_COUNTED_COLUMNS_SHAPE = (1000, 4)


def _counted_once(binding, call: Callable[[], object], column: int) -> bool:
    """Say whether one Python call moved the argmax counters of `report()` by exactly one.

    Args:
        binding: The extension module, with hotkernels installed.
        call: Makes one call of np.argmax or x.argmax that NumPy splits into
            many calls of the type slot.
        column: 0 for the kernel counters ("Kernel calls"), 1 for the
            operation counters ("Left to NumPy").

    Returns:
        True when the counters of that column together moved by one and
        those of the other column did not move.
    """
    before = binding.counters()
    call()
    after = binding.counters()
    moved = [sum(after[c].values()) - sum(before[c].values()) for c in (0, 1)]
    return moved[column] == 1 and moved[1 - column] == 0


def installation_checks() -> Summary:
    """Check install(), uninstall(), enabled() and report() themselves.

    Returns:
        A summary with one failure per statement that does not hold: NumPy's
        objects keep their identity, uninstall() leaves no hook behind, a
        second install() changes nothing, enabled() restores the state it
        found, arguments included, float cumsum is only taken under install(inexact=True), and
        one Python call of argmax counts once in report() however many
        times NumPy calls the type slot for it.
    """
    binding = importlib.import_module(BINDING_MODULE)
    checks: list[tuple[str, bool]] = []
    hotkernels.uninstall()
    before = _numpy_objects()
    bottleneck_before = _bottleneck_objects()

    hotkernels.install()
    checks.append(("NumPy's objects are the same objects after install()", all(a is b for a, b in zip(before, _numpy_objects()))))
    checks.append(("bottleneck's functions are the same objects after install()",
                   all(a is b for a, b in zip(bottleneck_before, _bottleneck_objects()))))
    checks.append(("bottleneck's functions are hooked by install()", all(binding.applied(h) for h in BOTTLENECK_HOOKS)))
    _exercise()
    calls = _kernel_calls(binding)
    checks.append(("kernels take calls after install()", calls >= 6))
    hotkernels.install()
    checks.append(("a second install() does not reset the counters", _kernel_calls(binding) == calls))
    checks.append(("report() counts the calls", sum(k.calls for k in hotkernels.report().kernels) == calls))
    checks.append(("report() renders when installed", "installed" in str(hotkernels.report())))
    checks.append(("np.clip and x.clip reach the kernels without the clip loop", _clip_direct_path(binding)))
    rows = np.ones(_COUNTED_ROWS_SHAPE)
    checks.append(("one np.argmax over many short rows counts once as a kernel call",
                   _counted_once(binding, lambda: np.argmax(rows, axis=-1), 0)))
    columns = np.ones(_COUNTED_COLUMNS_SHAPE)
    checks.append(("one x.argmax(axis=0) over many long columns counts once as a kernel call",
                   _counted_once(binding, lambda: columns.argmax(axis=0), 0)))
    np.cumsum(np.ones(1000))
    checks.append(("float cumsum is left to NumPy by install()", binding.counters()[0]["cumsum_f64"] == 0))
    np.power(np.full(1000, 1.5), 3)
    np.power(np.full(1000, 1.5), 2.4)
    checks.append(("inexact power is left to NumPy by install()",
                   binding.counters()[0]["pow_int_inexact_f64"] == 0
                   and binding.counters()[0]["pow_inexact_f64"] == 0))
    if HAS_SCIPY_INEXACT:
        import scipy.special as sp

        sp.erf(np.ones(1000, dtype=np.float64))
        sp.erfc(np.ones(1000, dtype=np.float64))
        sp.expit(np.ones(1000, dtype=np.float64))
        checks.append(("scipy.special is left alone by install()",
                       not any(binding.applied(h) for h in SCIPY_HOOKS)
                       and binding.counters()[0]["erf_inexact_f64"] == 0
                       and binding.counters()[0]["erfc_inexact_f64"] == 0
                       and binding.counters()[0]["expit_inexact_f64"] == 0))
    with hotkernels.enabled():
        pass
    checks.append(("enabled() leaves an existing installation in place", hotkernels.report().installed))
    with hotkernels.enabled(inexact=True):
        np.cumsum(np.ones(1000))
        checks.append(("enabled(inexact=True) inside install() takes float cumsum",
                       binding.counters()[0]["cumsum_f64"] == 1))
    checks.append(("enabled(inexact=True) inside install() puts install()'s arguments back",
                   hotkernels.report().installed and not hotkernels.report().inexact))

    hotkernels.uninstall()
    hotkernels.install(bottleneck=False)
    checks.append(("install(bottleneck=False) leaves bottleneck alone",
                   not any(binding.applied(h) for h in BOTTLENECK_HOOKS)
                   and all("bottleneck=False" in k.note for k in hotkernels.report().kernels if k.numpy_call.startswith("bn."))))
    hotkernels.install()
    checks.append(("install() after install(bottleneck=False) hooks bottleneck",
                   all(binding.applied(h) for h in BOTTLENECK_HOOKS)))

    hotkernels.install(inexact=True)
    np.cumsum(np.ones(1000))
    checks.append(("float cumsum is taken under install(inexact=True)", binding.counters()[0]["cumsum_f64"] == 1))
    np.arctan2(np.ones(1000), np.ones(1000))
    checks.append(("inexact arctan2 is taken under install(inexact=True)",
                   binding.counters()[0]["atan2_inexact_f64"] == 1))
    for ufunc, kname in ((np.cos, "cos_inexact_f64"), (np.sin, "sin_inexact_f64"),
                         (np.exp, "exp_inexact_f64"), (np.cbrt, "cbrt_inexact_f64")):
        ufunc(np.ones(1000))
        checks.append((f"inexact {ufunc.__name__} is taken under install(inexact=True)",
                       binding.counters()[0][kname] == 1))
    np.arctan2(np.ones(1000, dtype=np.float32), np.ones(1000, dtype=np.float32))
    checks.append(("inexact float32 arctan2 is taken under install(inexact=True)",
                   binding.counters()[0]["arctan2_inexact_f32"] == 1))
    for ufunc, kname in ((np.cos, "cos_inexact_f32"), (np.sin, "sin_inexact_f32"),
                         (np.exp, "exp_inexact_f32"), (np.log, "log_inexact_f32"),
                         (np.tanh, "tanh_inexact_f32")):
        ufunc(np.ones(1000, dtype=np.float32))
        checks.append((f"inexact float32 {ufunc.__name__} is taken under install(inexact=True)",
                       binding.counters()[0][kname] == 1))
    np.power(np.full(1000, 1.5), 3)
    checks.append(("inexact power (int k) is taken under install(inexact=True)",
                   binding.counters()[0]["pow_int_inexact_f64"] == 1))
    np.power(np.full(1000, 1.5), 2.4)
    np.power(np.full(1000, 1.5), np.full(1000, 2.4))
    checks.append(("inexact power (general) is taken under install(inexact=True)",
                   binding.counters()[0]["pow_inexact_f64"] == 2))
    np.fft.fft(np.ones(64, dtype=np.complex128))
    checks.append(("inexact np.fft.fft is taken under install(inexact=True)",
                   binding.counters()[0]["fft_inexact_c128"] == 1))
    np.fft.ifft(np.ones(64, dtype=np.complex128))
    checks.append(("inexact np.fft.ifft is taken under install(inexact=True)",
                   binding.counters()[0]["ifft_inexact_c128"] == 1))
    np.fft.rfft(np.ones(64, dtype=np.float64))
    checks.append(("inexact np.fft.rfft is taken under install(inexact=True)",
                   binding.counters()[0]["rfft_inexact_f64"] == 1))
    np.fft.irfft(np.ones(33, dtype=np.complex128))
    checks.append(("inexact np.fft.irfft is taken under install(inexact=True)",
                   binding.counters()[0]["irfft_inexact_c128"] == 1))
    if HAS_SCIPY_INEXACT:
        import scipy.special as sp

        for fname, k64, k32 in (("erf", "erf_inexact_f64", "erf_inexact_f32"),
                                ("erfc", "erfc_inexact_f64", "erfc_inexact_f32"),
                                ("expit", "expit_inexact_f64", "expit_inexact_f32")):
            fn = getattr(sp, fname)
            fn(np.ones(1000, dtype=np.float64))
            fn(np.ones(1000, dtype=np.float32))
            checks.append((f"inexact scipy.special.{fname} is taken under install(inexact=True)",
                           binding.counters()[0][k64] == 1 and binding.counters()[0][k32] == 1))
        checks.append(("scipy.special hooks are applied under install(inexact=True)",
                       all(binding.applied(h) for h in SCIPY_HOOKS)))

    hotkernels.uninstall()
    binding.reset_counters()
    _exercise()
    checks.append(("no hook is applied after uninstall()", not any(binding.applied(name) for name in binding.hooks())))
    checks.append(("no kernel takes a call after uninstall()", _kernel_calls(binding) == 0))
    if HAS_SCIPY_INEXACT:
        import scipy.special as sp

        sp.erf(np.ones(1000, dtype=np.float64))
        checks.append(("scipy.special.erf is restored after uninstall()",
                       binding.counters()[0]["erf_inexact_f64"] == 0))
    checks.append(("NumPy's objects are the same objects after uninstall()", all(a is b for a, b in zip(before, _numpy_objects()))))
    checks.append(("bottleneck's functions are the same objects after uninstall()",
                   all(a is b for a, b in zip(bottleneck_before, _bottleneck_objects()))))
    checks.append(("install() does not import bottleneck, and serves it once imported", _runs_clean(_LATE_IMPORT_PROGRAM)))
    checks.append(("a bottleneck of another layout is left alone, and install() still works",
                   _runs_clean(_FOREIGN_LAYOUT_PROGRAM)))
    checks.append(("report() renders when not installed", "not installed" in str(hotkernels.report())))
    with hotkernels.enabled():
        checks.append(("enabled() installs for its block", hotkernels.report().installed))
    checks.append(("enabled() uninstalls what it installed", not hotkernels.report().installed))

    # Multi-core configuration: explicit threads, context restore, and uninstall reset.
    hotkernels.install(threads=2)
    checks.append(("install(threads=2) sets report().threads",
                   hotkernels.report().threads == 2 and hotkernels.get_threads() == 2))
    with hotkernels.enabled(threads=3):
        checks.append(("enabled(threads=3) updates threads inside block",
                       hotkernels.report().threads == 3 and hotkernels.get_threads() == 3))
    checks.append(("enabled(threads=3) restores threads on exit",
                   hotkernels.report().threads == 2 and hotkernels.get_threads() == 2))
    hotkernels.uninstall()
    checks.append(("uninstall() resets get_threads() to 1", hotkernels.get_threads() == 1))

    failures = tuple(Failure(statement, "does not hold", "true", "false") for statement, holds in checks if not holds)
    return Summary(INSTALLATION, len(checks), 0, failures)


# Separator between index spec and total in a `--shard` argument such as "1/3".
SHARD_SEPARATOR = "/"
# Separator between start and end of an inclusive slice range such as "1-2/5".
SHARD_RANGE_SEPARATOR = "-"
# Separator between disjoint indices or ranges such as "1,3/4".
SHARD_LIST_SEPARATOR = ","


@dataclass(frozen=True)
class ShardSpec:
    """One or more 1-based slices drawn from a partition of `total` equal shards."""

    # Sorted, unique 1-based shard indices in `1..total`.
    indices: tuple[int, ...]
    # Total number of shards in the partition, at least 1.
    total: int


def parse_shard(spec: str) -> ShardSpec:
    """Parse a 1-based shard specification such as `1/3`, `1-2/5`, or `1,3/4`.

    Args:
        spec: Text of the form `INDICES/TOTAL`, where `INDICES` is a
            comma-separated list of positive integers or inclusive `START-END`
            ranges, and `TOTAL` is a positive integer.

    Returns:
        A `ShardSpec` with sorted, unique indices in `1..total`.

    Raises:
        ValueError: `spec` is malformed, contains empty/non-digit tokens,
            out-of-range indices, descending ranges, or overlapping/duplicate
            indices.
    """
    parts = spec.split(SHARD_SEPARATOR)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError(f"expected INDICES/TOTAL, got {spec!r}")
    index_spec, total_text = parts
    total = int(total_text)
    if total < 1:
        raise ValueError(f"shard total must be at least 1, got {spec!r}")
    tokens = index_spec.split(SHARD_LIST_SEPARATOR)
    if not index_spec or any(not token for token in tokens):
        raise ValueError(f"expected INDICES/TOTAL, got {spec!r}")
    seen: set[int] = set()
    for token in tokens:
        bounds = token.split(SHARD_RANGE_SEPARATOR)
        if len(bounds) == 1:
            if not bounds[0].isdigit():
                raise ValueError(f"invalid shard index {token!r} in {spec!r}")
            start = end = int(bounds[0])
        elif len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ValueError(f"shard range start exceeds end in {spec!r}")
        else:
            raise ValueError(f"invalid shard token {token!r} in {spec!r}")
        if start < 1 or end > total:
            raise ValueError(f"shard index must be between 1 and {total}, got {spec!r}")
        for index in range(start, end + 1):
            if index in seen:
                raise ValueError(f"duplicate or overlapping shard index {index} in {spec!r}")
            seen.add(index)
    return ShardSpec(tuple(sorted(seen)), total)


def _select_tasks(work: list[tuple[str, bool]],
                  shard: ShardSpec | None) -> list[tuple[str, bool, int]]:
    """Return the `(operation, inexact, block)` slices assigned to this shard.

    Blocks are interleaved across operations before slicing so every shard gets
    a balanced mix of large and small operations, and the union of shards
    `1/N .. N/N` covers every block exactly once.

    Args:
        work: Ordered `(operation, inexact)` pairs.
        shard: Optional parsed `ShardSpec`.

    Returns:
        Ordered `(operation, inexact, block)` tuples to execute.
    """
    tasks = [(operation, inexact, block)
             for block in range(SHARDS_PER_OPERATION)
             for operation, inexact in work]
    if shard is None:
        return tasks
    chosen = {index - 1 for index in shard.indices}
    return [task for pos, task in enumerate(tasks) if pos % shard.total in chosen]


def run(operations: dict, inexact_operations: dict, keep: Callable[[Case], bool],
        memory_only: bool = False, shard: ShardSpec | None = None) -> Iterator[Summary]:
    """Run every operation, the exact kernels first.

    Args:
        operations: Operation name -> function yielding its cases, run under
            a plain install().
        inexact_operations: The same for cases run under install(inexact=True).
        keep: Says which cases to run.
        memory_only: When True, skip the plain-NumPy pass and result hashing.
        shard: Optional parsed `ShardSpec` selecting slices of the work.

    Yields:
        One summary per operation that had at least one case to run.
    """
    if shard is None:
        for inexact, table in ((False, operations), (True, inexact_operations)):
            for operation, make_cases in table.items():
                summary = run_operation(operation, make_cases(), inexact, keep, memory_only=memory_only)
                if summary.cases:
                    yield summary
        return
    work = [(operation, inexact) for inexact, table in ((False, operations), (True, inexact_operations))
            for operation in table]
    by_op: dict[tuple[str, bool], list[int]] = {}
    for operation, inexact, block in _select_tasks(work, shard):
        by_op.setdefault((operation, inexact), []).append(block)
    for operation, inexact in work:
        blocks = by_op.get((operation, inexact))
        if not blocks:
            continue
        parts = [run_shard(operation, inexact, block, SHARDS_PER_OPERATION, keep, memory_only=memory_only)
                 for block in sorted(blocks)]
        summary = _merge(parts)
        if summary.cases:
            yield summary


@functools.cache
def _operation_cases(operation: str, inexact: bool) -> tuple[Case, ...]:
    """Build an operation's cases once per process.

    A worker process runs several shares of one operation; the cases are built
    on its first and kept for the rest. They cannot be sent from the parent,
    since they hold functions, so each process builds its own. Building is
    deterministic: every process gets the same cases in the same order.

    Args:
        operation: Operation name, a key of OPERATIONS or INEXACT_OPERATIONS.
        inexact: Which of the two tables to read.

    Returns:
        The operation's cases, in order.
    """
    table = INEXACT_OPERATIONS if inexact else OPERATIONS
    return tuple(table[operation]())


def _every_case(case: Case) -> bool:
    """Keep every case: the filter of a share whose cases were filtered already."""
    return True


def run_shard(operation: str, inexact: bool, shard: int, shards: int, keep: CaseFilter,
              memory_only: bool = False) -> Summary:
    """Run one share of an operation's cases, in a worker process.

    The cases the filter keeps are split into `shards` contiguous blocks of
    nearly equal size, so the failures of the blocks, put together in block
    order, are in the order a run in one process gives.

    Args:
        operation: Operation name.
        inexact: Whether its cases run under install(inexact=True).
        shard: Which block to run, from 0 to `shards` - 1.
        shards: How many blocks the cases are split into.
        keep: Says which cases to run.
        memory_only: When True, skip the plain-NumPy pass and result hashing.

    Returns:
        The summary of this block alone. hotkernels is left uninstalled.
    """
    kept = [case for case in _operation_cases(operation, inexact) if keep(case)]
    start, stop = len(kept) * shard // shards, len(kept) * (shard + 1) // shards
    return run_operation(operation, kept[start:stop], inexact, _every_case, memory_only=memory_only)


def _merge(parts: list[Summary]) -> Summary:
    """Put the summaries of an operation's blocks together.

    Args:
        parts: One summary per block, in block order. They share a name.

    Returns:
        The operation's summary, as a run in one process would give it.
    """
    failures = tuple(failure for part in parts for failure in part.failures)
    return Summary(parts[0].operation, sum(p.cases for p in parts), sum(p.taken for p in parts), failures)


def run_parallel(operations: dict, inexact_operations: dict, keep: CaseFilter, jobs: int,
                 guard_pages: Path | None = None, memory_only: bool = False,
                 shard: ShardSpec | None = None) -> Iterator[Summary]:
    """Run every operation in worker processes, each split into shares.

    Each share installs and uninstalls hotkernels in its own process, as
    `run_operation` does in one, so no share can see another's state.

    Args:
        operations: Operation name -> function yielding its cases, run under a
            plain install(). Only the names are used: the workers build the
            cases from the same tables.
        inexact_operations: The same for cases run under install(inexact=True).
        keep: Says which cases to run.
        jobs: Number of worker processes, at least 1.
        guard_pages: The guard-page allocator's module (guard_pages.build), which
            each worker loads and enables around hotkernels calls; None for
            NumPy's own.
        memory_only: When True, skip the plain-NumPy pass and result hashing.
        shard: Optional parsed `ShardSpec` selecting slices of the work.

    Yields:
        One summary per operation that had at least one case to run, in the
        order the operations finish.

    Raises:
        RuntimeError: A worker process died, as a crash in a kernel makes it.
    """
    work = [(operation, inexact) for inexact, table in ((False, operations), (True, inexact_operations))
            for operation in table]
    tasks = _select_tasks(work, shard)
    expected_blocks: dict[tuple[str, bool], list[int]] = {}
    for operation, inexact, block in tasks:
        expected_blocks.setdefault((operation, inexact), []).append(block)
    done_blocks: dict[tuple[str, bool], dict[int, Summary]] = {key: {} for key in expected_blocks}
    context = multiprocessing.get_context(START_METHOD)
    initializer, initargs = (G.load, (guard_pages,)) if guard_pages is not None else (None, ())
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context, initializer=initializer,
                             initargs=initargs) as pool:
        # Every operation's first share before any operation's second, so the
        # operations finish in a spread and the progress lines come steadily.
        futures = {
            pool.submit(run_shard, operation, inexact, block, SHARDS_PER_OPERATION, keep, memory_only):
                (operation, inexact, block)
            for operation, inexact, block in tasks
        }
        try:
            for future in as_completed(futures):
                operation, inexact, block = futures[future]
                key = (operation, inexact)
                done = done_blocks[key]
                done[block] = future.result()
                blocks = expected_blocks[key]
                if len(done) == len(blocks):
                    summary = _merge([done[b] for b in sorted(blocks)])
                    if summary.cases:
                        yield summary
        except BrokenProcessPool as error:
            raise RuntimeError("a worker process died, as a crash in a kernel or in NumPy makes it; "
                               "rerun with --jobs 1 to see which case") from error
