"""Proves the judge catches kernels that are wrong in known ways.

Each fixture kernel has a correct version and several deliberately broken
variants. The selftest passes only if the correct versions pass and every
broken variant is caught for the reason it was built to trigger.

Each fixture's correct version runs first, checking both the kernel and its
naive reference and building the shared naive and harness libraries. As soon
as a fixture's correct version finishes, its passing and broken variants run
in parallel reusing those libraries and skipping the already-checked naive
reference. When timing is enabled, the slow variant runs alone once all other
checks have finished.
"""
from __future__ import annotations

import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from . import bench as B
from . import cores
from . import placement as P
from . import rounds as R
from .build import (ARCH, ARM64, ROOT, UNPROBED_C_FLAGS, X86_64, BuildError, _header,
                    c_stack_issues, x86_64_level_flag)
from .cases import (DIRTY_ALL, DIRTY_AT, DIRTY_BYTES, DIRTY_CLASSES, DIRTY_MAX_BYTE, DIRTY_MIN_BYTE, DIRTY_SOME,
                    DRAWN_SET_COUNT, EDGE_STEPS, EXACT_SUM, FRESH_LARGE_MAX_N, LARGE_MIN_N, LARGE_TURNS,
                    OFF_POWER_SIZES, OPT_IN, POSITIONAL, RANDOM, TIE_DISTINCT_VALUES, Case, arg_classes,
                    build_inputs, check_timed_classes, classes, fixed_cases, is_large_power, large_cases,
                    large_sizes, make, nan_pattern_classes, repeated_class, sizes, unprepared_cases,
                    unprepared_sizes)
from .check import KERNEL, LINT, NAIVE, Built, CheckResult, build_all, check
from .draws import float_range, log_uniform_int
from .lint import lint_source
from .render import render
from .spec import (AVX512_VBMI2, DEFAULT_SCALARS, EDGES_CLASS, FLOAT_DTYPES, KERNEL_VARIANTS, NAN_NEGATIVE,
                   NAN_PATTERNS, NAN_SIGNALLING, TOLERANCE_REL_L2, TOLERANCE_ULP, USED_RETURN, X86_64_AVX512,
                   Declines, In, InOut, Kernel, Out, Scalar, ScalarSet, Scratch, Size, Times, base_arch,
                   drawn_class, element_count, load_spec, np_dtype, parse_drawn_set)
from .stack import parse_disassembly, parse_listing, stack_issues
from .worker import CALLING_CONVENTION, MEMORY_SAFETY, WRONG_RESULT, _matches, _matches_rel_l2

log = logging.getLogger(__name__)

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# The fixture that ships as C, on which the stack rule reads compiled code.
C_STACK_KERNEL = "frame_u8"
# Where the kernels are: those that ship as C on this architecture must keep
# the stack rule as compiled with the judge's flags.
KERNELS = ROOT / "kernels"
# Synthetic compiler listings the stack rule is tried on, one directory per
# architecture.
LISTINGS = FIXTURES / "listings"

# Fixture kernel -> broken variant -> the failure category that must catch it.
EXPECT = {
    "argmax_f32": {
        "skip_tail": WRONG_RESULT,
        "ignore_nan": WRONG_RESULT,
        "last_tie": WRONG_RESULT,
        "aligned_only": WRONG_RESULT,
        # Rebuilds its pointer from a 16-byte boundary and whole elements,
        # right wherever x is a multiple of 4. Caught only by the `odd`
        # arrangement, which starts a buffer of 4-byte elements at an odd byte.
        "element_aligned": WRONG_RESULT,
        # Takes the last of tied maxima from 1,048,576 elements on. Caught
        # only if a class other than `random` and the first positional one
        # is tried above LARGE_MIN_N, which the rotation of classes does.
        "last_tie_large": WRONG_RESULT,
        "overread": MEMORY_SAFETY,
        "clobber_register": CALLING_CONVENTION,
        # Right, and lowers its stack pointer by two pages before it first
        # touches the stack: caught only by the stack rule.
        "unprobed_frame": LINT,
    },
    "compress_f32": {
        "write_past_used": MEMORY_SAFETY,
        "write_input": MEMORY_SAFETY,
        # Each moves elements through a floating-point register and changes
        # some NaN on the way, and is right on np.nan, the only NaN the
        # general classes make. Caught only if the spec's `nan_patterns`
        # really add their classes. `quiets_signalling` sets the quiet bit
        # of a signalling NaN and nothing else, so only that pattern's
        # classes catch it; `canonical_nan` writes every NaN as np.nan.
        "quiets_signalling": WRONG_RESULT,
        "canonical_nan": WRONG_RESULT,
    },
    # The same operation with a scratch output buffer. Its correct kernel and
    # its naive C both leave a stray element past the reported output, which is
    # exactly what compress_f32/write_past_used is rejected for.
    "compress_scratch_f32": {
        "write_past_capacity": MEMORY_SAFETY,
    },
    # A kernel with a scalar argument that also sizes its output. Both broken
    # variants are right for the default scalar value and wrong for another,
    # so they are caught only if the other scalar sets are really run.
    "tally_u8": {
        "fixed_modulus": WRONG_RESULT,
        "clears_default_capacity": MEMORY_SAFETY,
    },
    # A kernel with an input whose length is a scalar. One variant reads a
    # byte past that input, which only a buffer placed by the scalar's value
    # catches. The other is right for the default length alone.
    "rank_u8": {
        "needle_overread": MEMORY_SAFETY,
        "fixed_count": WRONG_RESULT,
        # Right on sorted data, which is all the ordinary cases give it, and
        # reads past the end of the array on some unsorted data. Caught only
        # if the input declared `unprepared` is really tried without `prepare`.
        "trusts_order": MEMORY_SAFETY,
        # Wrong from 1,048,576 elements on, far above the spec's check_max_n
        # and the largest fresh case. Caught only if the spec's large_checks
        # really compares cases above the cap.
        "large_path": WRONG_RESULT,
    },
    # A kernel compared within a tolerance: cumsum_f32's spec. The broken
    # variant leaves one element out of the sum above 65,536 elements, where
    # the float32 tolerance is wider than that element on random data. Caught
    # only if the class the spec compares exactly on is tried at those sizes.
    "running_sum_f32": {
        "drops_element": WRONG_RESULT,
    },
    # A kernel that ships as C, with a frame of eight pages and a jump table
    # inside it. It has no broken variant: the selftest compiles it again
    # without the compiler's stack probe, and the stack rule must catch that
    # (_c_stack_outcomes).
    C_STACK_KERNEL: {},
    # A kernel that may decline when any mask byte exceeds 1. Its correct
    # version declines on dirty masks, its passing variant serves them without
    # declining, and its broken variants decline on clean masks, write past the
    # output before declining, or test only the low bit of each mask byte.
    "compress_decline_f32": {
        "declines_clean": WRONG_RESULT,
        "write_past_then_decline": MEMORY_SAFETY,
        "low_bit_only": WRONG_RESULT,
    },
    # A kernel whose output may alias its input. Its broken variant copies
    # forward, which is right whenever out != x and fails only in place.
    "reverse_f32": {
        "wrong_in_place": WRONG_RESULT,
    },
}
# Broken variants that must be caught on one of some value classes and no
# other: (fixture kernel, variant) -> the classes. The failing case must name
# one of them, which shows the failure came from the classes the variant
# exists to test and not from some other fault in it.
CAUGHT_BY_CLASS = {
    ("compress_f32", "quiets_signalling"): set(nan_pattern_classes(NAN_SIGNALLING)),
    ("compress_f32", "canonical_nan"): set(OPT_IN),
    ("compress_decline_f32", "low_bit_only"): set(DIRTY_CLASSES),
}
# Broken variants that must be caught specifically on an `alias=true` case.
CAUGHT_BY_ALIAS = {("reverse_f32", "wrong_in_place")}
# A broken variant caught only by a scalar set the spec does not list: it clears
# at most 32 buckets of `tally_u8`'s table, which is right for every listed
# bucket count and wrong for the larger ones its `draw_scalars` gives. Its step
# also reruns the failing case with `--case` and expects the same failure, so
# it is not in EXPECT.
DRAWN_SETS_KERNEL, DRAWN_SETS_VARIANT = "tally_u8", "clears_32_buckets"
# The seed the drawn sets are inspected with, without running a kernel.
_DRAWN_SETS_SEED = 418
# Broken variants that exist for one architecture only, because the rule they
# break does: architecture -> fixture kernel -> variant -> failure category.
_ARCH_EXPECT = {
    # macOS reserves x18.
    ARM64: {"argmax_f32": {"uses_x18": LINT}},
    # x86-64 kernels are held to an instruction-set level, and must clear the
    # upper halves of the vector registers before returning.
    X86_64: {"argmax_f32": {"beyond_level": LINT, "no_vzeroupper": CALLING_CONVENTION}},
}
# Variants that must pass `check`: fixture kernel -> variants, each in the
# fixture's `<arch>/passing/` directory. `probed_frame` has the frame of
# argmax_f32/unprobed_frame, lowered a page at a time in a loop: the stack rule
# must follow the loop and accept it. `accepts_dirty` serves dirty masks
# without declining, proving `declines` is permissive.
PASSING = {
    "argmax_f32": ["probed_frame"],
    "compress_decline_f32": ["accepts_dirty"],
}
# The header of a synthetic disassembly, as objdump prints the kernel's symbol.
_STACK_HEADER = "0000000000000000 <k>:"
# Synthetic disassemblies the stack rule is tried on, without building
# anything: (what it shows, architecture, the instructions as objdump prints
# them after their address, whether the rule must flag it). The ARM64 ones are
# in llvm-objdump's spelling (macOS); the x86-64 ones in GNU objdump's (Linux)
# and llvm-objdump's, since this file may run on either machine.
_STACK_CASES = [
    ("two pages in one step", ARM64,
     ["sub\tsp, sp, #0x2, lsl #12 ; =0x2000", "str\txzr, [sp]", "ret"], True),
    ("a page at a time, in a loop", ARM64,
     ["mov\tx4, #0x2", "sub\tsp, sp, #0x1, lsl #12 ; =0x1000", "str\txzr, [sp]", "subs\tx4, x4, #0x1",
      "b.ne\t0x4 <k+0x4>", "add\tsp, sp, #0x2, lsl #12 ; =0x2000", "ret"], False),
    ("a page at a time, in a loop that touches nothing", ARM64,
     ["mov\tx4, #0x2", "sub\tsp, sp, #0x1, lsl #12 ; =0x1000", "subs\tx4, x4, #0x1",
      "b.ne\t0x4 <k+0x4>", "str\txzr, [sp]", "ret"], True),
    ("a page, then more before a touch", ARM64,
     ["sub\tsp, sp, #0x1, lsl #12 ; =0x1000", "sub\tsp, sp, #0x10", "str\txzr, [sp]", "ret"], True),
    ("a page on one path, more where it joins another", ARM64,
     ["cbz\tx0, 0x8 <k+0x8>", "sub\tsp, sp, #0x1, lsl #12 ; =0x1000", "sub\tsp, sp, #0x10", "ret"], True),
    ("an amount held in a register", ARM64, ["sub\tsp, sp, x9", "ret"], True),
    ("pre- and post-indexed stores", ARM64,
     ["stp\tx29, x30, [sp, #-0x10]!", "ldp\tx29, x30, [sp], #0x10", "cmp\tsp, x9", "ret"], False),
    ("three pages in one step", X86_64, ["sub    rsp,0x3008", "mov    QWORD PTR [rsp],0x0", "ret"], True),
    ("a page at a time, in a loop", X86_64,
     ["mov    edx,0x2", "sub    rsp,0x1000", "mov    QWORD PTR [rsp],0x0", "dec    edx",
      "jne    4 <k+0x4>", "add    rsp,0x2000", "ret"], False),
    ("saved registers and a small frame", X86_64,
     ["push   rbx", "push   rbp", "sub    rsp,0x8", "vmovdqu XMMWORD PTR [rsp+rcx*8+0x10],xmm0",
      "add    rsp,0x8", "pop    rbp", "pop    rbx", "notrack jmp r11"], False),
    ("the red zone below a page", X86_64,
     ["sub    rsp,0x1000", "vmovdqu XMMWORD PTR [rsp-0x40],xmm0", "ret"], True),
    ("two pages in one step, in llvm-objdump's spelling", X86_64,
     ["cmp\trdx, 0x8000", "jae\t0x3 <k+0x3>", "sub\trsp, 0x2000", "ret"], True),
]
# Synthetic compiler listings the stack rule is tried on, in LISTINGS: (what
# it shows, architecture, file, whether the rule must flag it, whether an
# indirect branch is taken to reach every instruction, as in an assembly
# kernel, rather than the targets the listing names). The kernel's symbol is
# `k`. Each file's first lines say what it shows.
_LISTING_CASES = [
    ("a frame probed by ___chkstk_darwin, with a jump table inside it", ARM64, "chkstk_jump_table", False, False),
    ("the frame lowered in one step", ARM64, "unprobed", True, False),
    ("___chkstk_darwin with a size the rule cannot read", ARM64, "chkstk_unknown_size", True, False),
    ("a jump table after a probing loop", ARM64, "loop_jump_table", False, False),
    ("a jump table after a probing loop, read as an assembly kernel's", ARM64, "loop_jump_table", True, True),
    ("a call into a function of the listing that lowers two pages at once", ARM64, "call_into_listing", True,
     False),
    ("a jump table after a probing loop", X86_64, "loop_jump_table", False, False),
    ("a jump table after a probing loop, read as an assembly kernel's", X86_64, "loop_jump_table", True, True),
    ("the frame lowered in one step", X86_64, "unprobed", True, False),
    ("a call into a function of the listing that lowers two pages at once", X86_64, "call_into_listing", True,
     False),
    ("calls and a tail call outside the listing", X86_64, "calls_outside", False, False),
]
# The symbol of the kernel in each synthetic listing, as each object format names it.
_LISTING_SYMBOL = {ARM64: "_k", X86_64: "k"}

# A variant that is correct but slow: it must pass correctness and then be
# reported as significantly slower than naive C.
SLOW_KERNEL, SLOW_VARIANT = "argmax_f32", "slow"
# The slow variant is timed on a reduced sweep; the gap is large enough.
_SLOW_SIZES = [1024, 65536]
_SLOW_SAMPLES = 150

# The fixture whose timing buffers are inspected: it has two inputs and an
# output, and the sizes cover a pool of many small inputs and single large ones.
PLACEMENT_KERNEL = "compress_f32"
_PLACEMENT_SIZES = [16, 1024, 65536, 1048576]
# The same fixture is timed as if its NumPy routine branched on the data, at
# sizes where NumPy's pool is larger than the kernel's and where it is not.
# The name its NumPy contender is given, which the timing does not read.
_NUMPY_POOL_SIZES = [16, 1024, 1048576]
_NUMPY_CONTENDER = "numpy"

# The stability check repeats the full timing sweep this many times ...
STABILITY_RUNS = 10
# ... and passes when no size varies by more than this between runs.
STABILITY_LIMIT = 0.03
STABILITY_KERNEL = "argmax_f32"


# The fixture with an argument drawn from another, whose cases are inspected.
DRAWN_KERNEL = "rank_u8"
# The fixture with an input that is also tried without its `prepare`, whose
# cases are inspected, and the size from which its random array, as generated,
# is expected to be out of order: sixteen random bytes come out sorted fewer
# than once in 10**13 tries.
UNPREPARED_KERNEL = "rank_u8"
_UNSORTED_FROM_N = 16

# The float types whose `exact_sum` class is inspected, and the seed it is made with.
_EXACT_SUM_TYPES = ("f32", "f64")
_EXACT_SUM_SEED = 1
# The seed the NaN pattern classes are inspected with, and the smallest size
# at which a scattered class must hold some NaN: its share is NAN_SHARE, so
# at 64 elements the chance of none is about 0.8**64, one in 1.6 million, and
# the seed is fixed.
_NAN_PATTERN_SEED = 419
_NAN_SOME_MIN_N = 64
# A name that is not a NaN pattern, which the spec format must refuse.
_UNKNOWN_NAN_PATTERN = "quiet"
# The seed the dirty boolean classes are inspected with, and the smallest size
# at which `dirty_some` must hold a byte above 1 (share DIRTY_SHARE = 0.2).
_DIRTY_SEED = 273
_DIRTY_SOME_MIN_N = 64
# An unknown architecture name, which `Out(..., on=...)` must refuse.
_UNKNOWN_ARCH = "riscv64"
# The fixed sweep cap for the `on=` architecture-capability probe spec.
_ALIAS_PROBE_MAX_N = 16
# Return types `declines` must refuse.
_BAD_DECLINE_RETURNS = ("void", "f32", "f64", "bool")

# The spec the `edges` class is inspected on: a histogram, whose edges are
# many, in ranges of every scale up to the top of float64. Its sizes stop
# here: the class is not tried above LARGE_MIN_N, and a few thousand elements
# reach every edge of the largest table.
_EDGES_BINS, _EDGES_LO, _EDGES_HI = 50, -3.0, 3.0
_EDGES_MAX_N = 4097
_FLOAT64_MAX = float(np.finfo(np.float64).max)
# Bin counts the probe's drawn sets take, by scale.
_EDGES_DRAWN_BINS = (1, 10_000)
# The seed of the drawn sets the `edges` class is inspected in.
_EDGES_DRAWN_SEED = 11
_EDGES_SETS = [
    ScalarSet("one_bin", {"nbins": 1}),
    ScalarSet("prime_bins", {"nbins": 997, "lo": -2.5, "hi": 3.5}),
    ScalarSet("tiny_range", {"nbins": 20, "lo": -1e-3, "hi": 1e-3}),
    ScalarSet("denormal_range", {"nbins": 5, "lo": -1e-310, "hi": 1e-310}),
    ScalarSet("top_of_range", {"nbins": 1000, "lo": _FLOAT64_MAX - 1e298, "hi": _FLOAT64_MAX}),
]
# From this many elements an array of the class is expected to hold a value on
# an edge and values on both sides of one: each element is on an edge with
# probability 1 / (2 * EDGE_STEPS + 1), so 200 miss all of them about once in
# 10**10 tries.
_EDGES_FULL_FROM_N = 200

# The step for a capacity given as a multiple of n (spec.Times): the factor it
# is sized with, the element counts it is sized at, and factors the format
# must refuse.
_TIMES_FACTOR = 3
_TIMES_SIZES = [0, 1, 17, 4096]
_TIMES_BAD_FACTORS = [0, -1, 1.5, True]

# The probe spec of `timed_classes`: its queries' count in both its sets, the
# sample points it is timed at, and the scalar set that times them in order.
_TIMED_CLASS_QUERIES = 257
_TIMED_CLASS_N = 100
_TIMED_CLASS_SET = "ordered"
# Fields of a scalar set the spec format must refuse, by what is wrong with
# them, each with the `timed_classes` it gives. The class must be checked when
# the cases are made, the rest when the spec loads.
_BAD_TIMED_CLASSES = {
    "a set that is not timed": ({"x": "asc"}, False),
    "an argument that is not an input": ({"out": "asc"}, True),
    "an unknown class": ({"x": "sideways"}, True),
    "a positional class": ({"x": sorted(POSITIONAL)[0]}, True),
}

# The probe spec of `timed_distributions`: the kernel's own distribution, the
# timed set with one of its own, that distribution's name, the value every
# element of its input has, and the element count it is built at.
_SET_DIST_KERNEL = "own"
_SET_DIST_SET = "wide"
_SET_DIST_NAME = "spread"
_SET_DIST_VALUE = 7.0
_SET_DIST_N = 100
# Fields of a scalar set the spec format must refuse, by what is wrong with
# them: (whether the set is timed, whether the kernel has distributions, the
# set's own distributions' names).
_BAD_SET_DISTRIBUTIONS = {
    "a set that is not timed": (False, True, [_SET_DIST_NAME]),
    "a kernel without distributions": (True, False, [_SET_DIST_NAME]),
    "a name the kernel's distributions use": (True, True, [_SET_DIST_KERNEL]),
}


@dataclass
class Outcome:
    """The result of one selftest step."""

    # What was tested, such as "argmax_f32/skip_tail".
    label: str
    # True when the judge behaved as required.
    ok: bool
    # One-line explanation of what happened.
    detail: str


def _variant_path(name: str, variant: str) -> Path:
    """Return the assembly source of a broken variant of a fixture kernel."""
    return FIXTURES / name / ARCH / "broken" / f"{variant}.s"


def _describe_failure(result: CheckResult) -> str:
    """Summarise a check failure in one line."""
    f = result.failure
    return f"{f.category}: {f.message}"


def _correct_outcome(name: str) -> tuple[Outcome, Built | None]:
    """Check that the correct version of a fixture kernel passes.

    Args:
        name: The fixture kernel.

    Returns:
        The outcome and the compiled artefacts (or None when the build failed),
        so variants of the same fixture can reuse naive.dylib and harness.dylib.
    """
    result = check(FIXTURES / name)
    if result.ok:
        return Outcome(f"{name} (correct)", True, f"passed {result.cases:,} cases"), result.built
    return (Outcome(f"{name} (correct)", False,
                    f"unexpectedly failed: {_describe_failure(result)} [{result.failure.case}]"),
            result.built)


def _passing_outcome(name: str, variant: str, shared: Built | None = None) -> Outcome:
    """Check that a variant that keeps to every rule passes.

    Args:
        name: The fixture kernel.
        variant: The variant, a file in the fixture's `<arch>/passing/` directory.
        shared: Compiled artefacts from `_correct_outcome`, when available.

    Returns:
        Passed when `check` accepts the variant.
    """
    label = f"{name}/{variant} (passing)"
    asm = FIXTURES / name / ARCH / "passing" / f"{variant}.s"
    result = check(FIXTURES / name, asm=asm, tag=f"passing-{variant}",
                   shared=shared, check_naive=shared is None)
    if result.ok:
        return Outcome(label, True, f"passed {result.cases:,} cases")
    return Outcome(label, False, f"unexpectedly failed: {_describe_failure(result)} [{result.failure.case}]")


def _stack_outcomes() -> Iterator[Outcome]:
    """Check the stack rule on synthetic disassemblies of both architectures.

    The fixtures try the rule only on this machine's architecture and its
    objdump; these try both, in the spellings of both objdumps.

    Returns:
        One outcome per case of _STACK_CASES: passed when the rule flags the
        case exactly when it must.
    """
    for what, arch, lines, flagged in _STACK_CASES:
        # Each instruction is given four bytes, which is all the analysis
        # needs: the branch targets above are written to match.
        text = "\n".join([_STACK_HEADER, *(f"{4 * n:8x}:\t{line}" for n, line in enumerate(lines))])
        issues = stack_issues(parse_disassembly(text, "k", arch), arch)
        label = f"stack rule ({arch}): {what}"
        if bool(issues) == flagged:
            yield Outcome(label, True, issues[0] if issues else "accepted")
        else:
            yield Outcome(label, False, f"flagged: {issues[0]}" if issues else "NOT flagged")


def _listing_outcomes() -> Iterator[Outcome]:
    """Check the stack rule on synthetic compiler listings of both architectures.

    The C fixtures try the rule only on this machine's compiler; these try
    the reading of both architectures' listings on either machine.

    Returns:
        One outcome per case of _LISTING_CASES: passed when the rule flags
        the case exactly when it must.
    """
    for what, arch, name, flagged, every in _LISTING_CASES:
        code = parse_listing((LISTINGS / arch / f"{name}.s").read_text(), _LISTING_SYMBOL[arch], arch)
        if every:
            code = replace(code, indirect_targets=None)
        issues = stack_issues(code, arch) if code.entry is not None else ["the listing does not define k"]
        label = f"stack rule on a listing ({arch}): {what}"
        if bool(issues) == flagged:
            yield Outcome(label, True, issues[0] if issues else "accepted")
        else:
            yield Outcome(label, False, f"flagged: {issues[0]}" if issues else "NOT flagged")


def _c_kernels() -> list[Path]:
    """Return the directories of the kernels that ship as C on this architecture, in name order."""
    return sorted(d for d in KERNELS.iterdir()
                  if (d / "spec.py").exists() and (d / "naive.c").exists() and not (d / ARCH / "kernel.s").exists())


def _c_stack_outcomes() -> list[Outcome]:
    """Check the stack rule on compiled C: a frame without its probe, and the kernels that ship as C.

    The fixture's correct version, compiled with the judge's flags, is checked
    by its `check`. Here it is compiled again without the compiler's probe,
    so that its eight pages are lowered in one step, which the rule must
    catch. Every kernel that ships as C on this architecture must keep the
    rule with the judge's flags, the `argsort` kernels among them.

    Returns:
        The fixture's outcome, then one per kernel that ships as C.
    """
    outcomes = []
    k = load_spec(FIXTURES / C_STACK_KERNEL)
    label = f"{C_STACK_KERNEL} (compiled without a stack probe)"
    try:
        issues = c_stack_issues(k, FIXTURES / C_STACK_KERNEL / "naive.c", UNPROBED_C_FLAGS, tag="listing-unprobed")
        outcomes.append(Outcome(label, True, issues[0]) if issues else Outcome(label, False, "was NOT caught"))
    except BuildError as e:
        outcomes.append(Outcome(label, False, f"did not compile: {e}"))
    for d in _c_kernels():
        label = f"stack rule on {d.name} (ships as C on {ARCH})"
        try:
            issues = c_stack_issues(load_spec(d), d / "naive.c", tag="listing-selftest")
        except BuildError as e:
            outcomes.append(Outcome(label, False, f"did not compile: {e}"))
            continue
        outcomes.append(Outcome(label, not issues, f"flagged: {issues[0]}" if issues else "accepted"))
    return outcomes


def _broken_outcome(name: str, variant: str, expected: str, shared: Built | None = None) -> Outcome:
    """Check that a broken variant is rejected, and for the expected reason.

    Args:
        name: The fixture kernel.
        variant: The broken variant's file stem.
        expected: Failure category that must catch it.
        shared: Compiled artefacts from `_correct_outcome`, when available.

    Returns:
        Passed when the variant fails with `expected`.
    """
    label = f"{name}/{variant}"
    result = check(FIXTURES / name, asm=_variant_path(name, variant), tag=f"broken-{variant}",
                   shared=shared, check_naive=shared is None)
    if result.ok:
        return Outcome(label, False, f"was NOT caught (expected: {expected})")
    caught_correctly = result.failure.category == expected and result.failure.who == KERNEL
    classes = CAUGHT_BY_CLASS.get((name, variant))
    if caught_correctly and (name, variant) in CAUGHT_BY_ALIAS:
        is_alias = Case.parse(result.failure.case).alias if result.failure.case else False
        if not is_alias:
            return Outcome(label, False, f"caught as {_describe_failure(result)} [{result.failure.case}], "
                                         "expected on an alias=true case")
        return Outcome(label, True, f"caught as {_describe_failure(result)} [{result.failure.case}]")
    if caught_correctly and classes is not None:
        picked = {cls for _arg, cls, _p in Case.parse(result.failure.case).picks} if result.failure.case else set()
        if not picked & classes:
            return Outcome(label, False, f"caught as {_describe_failure(result)} [{result.failure.case}], "
                                         f"expected on one of {sorted(classes)}")
        return Outcome(label, True, f"caught as {_describe_failure(result)} [{result.failure.case}]")
    if caught_correctly:
        return Outcome(label, True, f"caught as {_describe_failure(result)}")
    return Outcome(label, False, f"caught as {_describe_failure(result)}, expected {expected}")


def _drawn_sets_outcomes(name: str, variant: str, shared: Built | None = None) -> list[Outcome]:
    """Check that a variant wrong only outside the listed scalar sets is caught in a drawn one, and reruns.

    Args:
        name: The fixture kernel, whose spec has `draw_scalars`.
        variant: A broken variant that is right for every listed scalar set.
        shared: Compiled artefacts from `_correct_outcome`, when available.

    Returns:
        Two outcomes: whether the check caught the variant as a wrong
        result in a drawn scalar set, and whether `--case` with the failing
        case's description gave the same failure again.
    """
    label = f"{name}/{variant}"
    asm, tag = _variant_path(name, variant), f"broken-{variant}"
    result = check(FIXTURES / name, asm=asm, tag=tag, shared=shared, check_naive=shared is None)
    if result.ok:
        return [Outcome(label, False, f"was NOT caught (expected: {WRONG_RESULT} in a drawn scalar set)"),
                Outcome(f"{label} (--case)", False, "nothing to rerun")]
    f = result.failure
    drawn = parse_drawn_set(Case.parse(f.case).scalars) is not None if f.case else False
    caught = f.category == WRONG_RESULT and f.who == KERNEL and drawn
    first = Outcome(label, caught, f"caught as {_describe_failure(result)} [{f.case}]" if caught
                    else f"caught as {_describe_failure(result)} [{f.case}], expected {WRONG_RESULT} in a drawn set")
    again = check(FIXTURES / name, asm=asm, tag=tag, case=f.case,
                  shared=shared, check_naive=shared is None).failure
    same = again is not None and (again.category, again.message, again.details, again.case) == (
        f.category, f.message, f.details, f.case)
    rerun = Outcome(f"{label} (--case)", same, "the drawn case fails again, identically" if same
                    else f"rerun gave {again.category + ': ' + again.message if again else 'a pass'}")
    return [first, rerun]


def _slow_outcomes(speed: bool, shared: Built | None = None) -> Iterator[Outcome]:
    """Check the slow variant: it must pass correctness, then be reported as slower.

    Args:
        speed: Whether to time the variant against naive C as well.
        shared: Compiled artefacts from `_correct_outcome`, when available.

    Yields:
        The correctness outcome, and the timing outcome when `speed` is True.
    """
    label = f"{SLOW_KERNEL}/{SLOW_VARIANT}"
    result = check(FIXTURES / SLOW_KERNEL, asm=_variant_path(SLOW_KERNEL, SLOW_VARIANT),
                   tag=f"broken-{SLOW_VARIANT}", shared=shared, check_naive=shared is None)
    if not result.ok:
        yield Outcome(f"{label} (correctness)", False,
                      f"unexpectedly failed: {_describe_failure(result)}")
        return
    yield Outcome(f"{label} (correctness)", True, "passes correctness, as intended")
    if not speed:
        return

    built = result.built
    harness = B.Harness(built.k, built.harness)
    kernel_fn, _kernel_lib = B.function_address(built.kernel, built.k.name)
    naive_fn, _naive_lib = B.function_address(built.naive, built.k.name)
    data = B.measure(built.k, harness, {KERNEL: kernel_fn, NAIVE: naive_fn},
                     sizes=_SLOW_SIZES, samples=_SLOW_SAMPLES)
    overall = B.analyse(data, KERNEL, [NAIVE])["overall"][f"vs_{NAIVE}"]
    reported_slower = overall["significant"] and overall["speedup"] < 1
    verdict = "significantly slower" if reported_slower else "NOT significantly slower"
    yield Outcome(f"{label} (speed)", reported_slower,
                  f"reported as {verdict}: {overall['speedup']:.2f}x "
                  f"[{overall['lo']:.2f} – {overall['hi']:.2f}]")


def _misplaced(placement: str, shared: Built | None = None) -> list[str]:
    """Find timing outputs that are not where the judge says it puts them.

    Args:
        placement: P.APART or P.CLOSE.
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Returns:
        One description per output buffer of the placement fixture that is
        out of place: for P.APART, not clear of an input of its own call; for
        P.CLOSE, not P.CLOSE_BYTES after the input it is placed against.
        Empty when every buffer is in place.
    """
    built, k = (shared, shared.k) if shared is not None else build_all(FIXTURES / PLACEMENT_KERNEL)[::2]
    harness = B.Harness(k, built.harness)
    naive, _naive_lib = B.function_address(built.naive, k.name)
    found = []
    for n in _PLACEMENT_SIZES:
        pool, outs, _numpy_pool = B._timing_setup(k, harness, {NAIVE: naive}, B.DEFAULT_DISTRIBUTION, n,
                                                  placement=placement).buffers
        for entry, made in zip(pool, outs):
            inputs = [entry[a.name] for a in k.ins]
            starts = [array.ctypes.data for array in inputs]
            for a in (a for a in k.outs if isinstance(a, Out)):
                address = made[a.name].ctypes.data
                if placement == P.APART:
                    in_place = P.clear_of(address, starts)
                else:
                    anchor = P.anchor_of(made[a.name].size, inputs)
                    in_place = P.gaps(address, [anchor]) == [P.CLOSE_BYTES]
                if not in_place:
                    found.append(f"{a.name} at n={n:,}: {P.gaps(address, starts)} bytes after its inputs")
    return found


def _placement_outcomes(shared: Built | None = None) -> Iterator[Outcome]:
    """Check that timing outputs sit where the judge says, in both placements.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Yields:
        One outcome per placement mode.
    """
    wanted = {P.APART: "every output is clear of its inputs",
              P.CLOSE: f"every output is {P.CLOSE_BYTES} bytes behind its input"}
    for placement, description in wanted.items():
        found = _misplaced(placement, shared)
        yield Outcome(f"timing buffers ({placement})", not found, found[0] if found else description)


def _numpy_pool_flaws(shared: Built | None = None) -> list[str]:
    """Find where NumPy's pool of a spec with `numpy_branches` is not what the judge says.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Returns:
        One description per flaw: the native contenders' pool differs from
        the one a spec without `numpy_branches` gets, NumPy's pool is not
        `numpy_pool_size` inputs, does not begin with the native pool, or
        holds an input twice; or a spec without `numpy_branches` gives NumPy
        a pool other than the native one. Empty when there is none.
    """
    built, plain = (shared, shared.k) if shared is not None else build_all(FIXTURES / PLACEMENT_KERNEL)[::2]
    branchy = replace(plain, numpy_branches=True)
    harness = B.Harness(plain, built.harness)
    naive, _naive_lib = B.function_address(built.naive, plain.name)
    contenders = {NAIVE: naive, _NUMPY_CONTENDER: None}
    dist = next(iter(plain.distributions))
    found = []
    for n in _NUMPY_POOL_SIZES:
        mine, _outs, numpy_pool = B._timing_setup(branchy, harness, contenders, dist, n).buffers
        theirs, _outs, plain_numpy = B._timing_setup(plain, harness, contenders, dist, n).buffers
        if plain_numpy is not theirs:
            found.append(f"n={n:,}: without numpy_branches NumPy has a pool of its own")
        if len(mine) != len(theirs) or any(
                not np.array_equal(a[arg.name], b[arg.name]) for a, b in zip(mine, theirs) for arg in plain.ins):
            found.append(f"n={n:,}: numpy_branches changed the kernel's pool")
        wanted = B.numpy_pool_size(branchy, n)
        if len(numpy_pool) != wanted or wanted < len(mine):
            found.append(f"n={n:,}: NumPy's pool has {len(numpy_pool)} inputs, not {wanted}")
        if any(a is not b for a, b in zip(numpy_pool, mine)):
            found.append(f"n={n:,}: NumPy's pool does not begin with the kernel's")
        distinct = {tuple(entry[arg.name].tobytes() for arg in plain.ins) for entry in numpy_pool}
        if len(distinct) != len(numpy_pool):
            found.append(f"n={n:,}: NumPy's pool holds an input twice")
    if B.numpy_pool_size(branchy, _NUMPY_POOL_SIZES[0]) <= B.numpy_pool_size(plain, _NUMPY_POOL_SIZES[0]):
        found.append(f"n={_NUMPY_POOL_SIZES[0]}: NumPy's pool is no larger than the kernel's")
    return found


def _numpy_pool_outcomes(shared: Built | None = None) -> Iterator[Outcome]:
    """Check that a spec with `numpy_branches` times NumPy on fresh inputs and the kernel as before.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Yields:
        A single outcome summarising any pool flaws.
    """
    found = _numpy_pool_flaws(shared)
    yield Outcome("numpy_branches (pools)", not found,
                  found[0] if found else "NumPy goes round fresh inputs that begin with the kernel's pool, "
                  "which is unchanged")


def _missing_drawn_cases(name: str) -> list[str]:
    """Find the sizes and scalar sets at which a fixture lacks the drawn cases it is promised.

    At every size the fixture is checked at, in every scalar set, there must
    be a case, among the fixed cases and, above `check_max_n`, the large ones, in which each argument with `draws_from` takes its drawn class
    while the source takes its class of repeated values; the drawn array must
    hold only elements of the source as the kernel receives it, and the
    source must repeat values wherever it has more elements than that class
    has distinct values.

    Args:
        name: A fixture kernel with at least one argument that draws from another.

    Returns:
        One description per size, scalar set and argument that falls short.
        Empty when nothing does.
    """
    k = load_spec(FIXTURES / name)
    cases = list(itertools.chain(fixed_cases(k), large_cases(k)))
    found = []
    for a in (a for a in k.ins if a.draws_from):
        source = next(s for s in k.ins if s.name == a.draws_from)
        repeated = repeated_class(source.dtype)
        wanted = {(a.name, drawn_class(a)), (source.name, repeated)}
        for n in sizes(k.min_n, k.check_max_n) + large_sizes(k):
            for scalars in k.scalar_set_names:
                match = [c for c in cases if c.n == n and c.scalars == scalars
                         and wanted <= {(arg, cls) for arg, cls, _p in c.picks}]
                where = f"{a.name} at n={n:,}, scalars={scalars}"
                if not match:
                    found.append(f"{where}: no case drawn from {source.name}={repeated}")
                    continue
                inputs = build_inputs(k, match[0])
                drawn, values = inputs[a.name], inputs[source.name]
                if values.size and not np.isin(drawn, values).all():
                    found.append(f"{where}: values that are not elements of {source.name}")
                if values.size > TIE_DISTINCT_VALUES and np.unique(values).size == values.size:
                    found.append(f"{where}: {source.name} has no repeated value")
    return found


def _drawn_outcomes() -> Iterator[Outcome]:
    """Check that values drawn from another argument are generated where promised."""
    found = _missing_drawn_cases(DRAWN_KERNEL)
    yield Outcome(f"{DRAWN_KERNEL} (drawn values)", not found,
                  found[0] if found else "drawn from repeated values at every size and scalar set")


def _missing_unprepared_cases(name: str) -> list[str]:
    """Find the sizes and scalar sets at which a fixture lacks the unprepared cases it is promised.

    At every size of `unprepared_sizes`, in every scalar set, each input
    declared `unprepared` must have a case that names it, and in the case of
    its random class from _UNSORTED_FROM_N elements up the array must reach
    the kernel out of order, while the same case without the field gives it
    sorted.

    Args:
        name: A fixture kernel whose `prepare` sorts an input declared `unprepared=True`.

    Returns:
        One description per size, scalar set and argument that falls short.
        Empty when nothing does.
    """
    k = load_spec(FIXTURES / name)
    cases = list(unprepared_cases(k))
    found = []
    for a in k.unprepared_ins:
        for n in unprepared_sizes(k.min_n):
            for scalars in k.scalar_set_names:
                where = f"{a.name} at n={n:,}, scalars={scalars}"
                match = [c for c in cases if c.n == n and c.scalars == scalars and c.unprepared == a.name
                         and (a.name, RANDOM, 0) in c.picks]
                if not match:
                    found.append(f"{where}: no unprepared case")
                    continue
                if n < _UNSORTED_FROM_N:
                    continue
                raw = build_inputs(k, match[0])[a.name]
                prepared = build_inputs(k, replace(match[0], unprepared=None))[a.name]
                if (np.diff(raw.astype(np.int64)) >= 0).all():
                    found.append(f"{where}: the unprepared array is sorted")
                if not (np.diff(prepared.astype(np.int64)) >= 0).all():
                    found.append(f"{where}: the prepared array is not sorted")
    return found


def _unprepared_outcomes() -> Iterator[Outcome]:
    """Check that an input declared `unprepared` is tried without `prepare` where promised."""
    found = _missing_unprepared_cases(UNPREPARED_KERNEL)
    yield Outcome(f"{UNPREPARED_KERNEL} (unprepared cases)", not found,
                  found[0] if found else "unsorted at every size and scalar set")


def _exact_sum_flaws(dtype_name: str) -> list[str]:
    """Find the sizes at which the `exact_sum` class breaks its promise for one float type.

    At every size the judge checks or draws fresh cases at, the array must
    hold nonzero whole numbers whose magnitudes add up to no more than
    2**digits of the type, so that every sum of its elements is exact.

    Args:
        dtype_name: `f32` or `f64`.

    Returns:
        One description per size that falls short; empty when none does.
    """
    digits = np.finfo(np_dtype(dtype_name)).nmant + 1
    found = []
    for n in sorted(set(sizes(0)) | {FRESH_LARGE_MAX_N}):
        x = make(dtype_name, EXACT_SUM, 0, n, _EXACT_SUM_SEED, "x", np.empty(0))
        whole = x.astype(np.float64)
        if (whole == 0).any() or (whole != np.round(whole)).any():
            found.append(f"{dtype_name} at n={n:,}: an element that is zero or not whole")
        elif np.abs(whole).sum() > 2.0**digits:
            found.append(f"{dtype_name} at n={n:,}: magnitudes add up past 2**{digits}")
    return found


def _exact_sum_outcomes() -> Iterator[Outcome]:
    """Check that the `exact_sum` class keeps every sum exact at every size."""
    found = [flaw for dtype_name in _EXACT_SUM_TYPES for flaw in _exact_sum_flaws(dtype_name)]
    yield Outcome("exact_sum (values)", not found,
                  found[0] if found else "whole, nonzero, every sum exact, at every size")


def _nan_pattern_spec(dtype_name: str, patterns: tuple | None = None) -> Kernel:
    """Build a spec whose first input uses `patterns` (default: all NaN patterns) and whose second opts out.

    Args:
        dtype_name: `f32` or `f64`.
        patterns: The first input's `nan_patterns`, or None for the default.

    Returns:
        A spec with the input `x` (using `patterns`) and a second input `y` of
        the same type that explicitly opts out with `nan_patterns=()`.
    """
    return Kernel(name="nan_patterns_probe", returns="void",
                  args=[In("x", dtype_name, nan_patterns=patterns), In("y", dtype_name, nan_patterns=()), Size("n")],
                  oracle=lambda x, y: None)


def _nan_bits_flaw(a: np.ndarray, pattern: str) -> str | None:
    """Say what is wrong with the NaNs of one array of a pattern's class, if anything.

    Args:
        a: The array, as `build_inputs` gave it to the kernel.
        pattern: The pattern its class promises.

    Returns:
        None when every NaN has the pattern and all have the same bits,
        otherwise what is wrong.
    """
    info = np.finfo(a.dtype)
    bits = a.view(f"u{a.dtype.itemsize}")[np.isnan(a)].astype(np.uint64)
    if np.unique(bits).size > 1:
        return "NaNs of more than one pattern in one array"
    if bits.size == 0:
        return None
    word = int(bits[0])
    quiet_bit = 1 << (info.nmant - 1)
    sign = word >> (a.dtype.itemsize * 8 - 1)
    quiet = bool(word & quiet_bit)
    payload = word & (quiet_bit - 1)
    # (sign bit, quiet, nonzero payload) of each pattern; NAN_PAYLOAD's is the default.
    want = {NAN_NEGATIVE: (1, True, False), NAN_SIGNALLING: (0, False, True)}.get(pattern, (0, True, True))
    if (sign, quiet, payload != 0) != want:
        return f"a NaN 0x{word:x}, not of the pattern {pattern!r}"
    return None


def _nan_pattern_flaws(dtype_name: str) -> list[str]:
    """Find where the NaN pattern classes of one float type break their promise.

    At every size the full sweep tries up to LARGE_MIN_N and the largest
    fresh size, each class is built as a kernel receives it: every NaN of
    the class's pattern and of one pattern per array, a positional class's
    NaN at its index and nowhere else, a scattered class with some NaN once
    the array is large enough for its share. And the classes reach an
    argument only by its `nan_patterns`.

    Args:
        dtype_name: `f32` or `f64`.

    Returns:
        One description per flaw; empty when there is none.
    """
    k = _nan_pattern_spec(dtype_name)
    found = []
    plain, positional = arg_classes(k.ins[0])
    general = set(sum(classes(dtype_name), []))
    if general & set(OPT_IN):
        found.append(f"{dtype_name}: {sorted(general & set(OPT_IN))} in general classes()")
    if set(sum(arg_classes(k.ins[1]), [])) & set(OPT_IN):
        found.append(f"{dtype_name}: an argument opting out with nan_patterns=() still has a NaN pattern class")
    one = _nan_pattern_spec(dtype_name, (NAN_SIGNALLING,))
    if set(sum(arg_classes(one.ins[0]), [])) & set(OPT_IN) != set(nan_pattern_classes(NAN_SIGNALLING)):
        found.append(f"{dtype_name}: nan_patterns=('signalling',) did not give exactly that pattern's classes")
    for n in sorted(set(sizes(1, LARGE_MIN_N)) | {FRESH_LARGE_MAX_N}):
        for pattern in NAN_PATTERNS:
            some, at = nan_pattern_classes(pattern)
            if some not in plain or at not in positional:
                found.append(f"{dtype_name}: x defaults to {pattern!r} and lacks its classes")
                return found
            a = build_inputs(k, Case(n, "end", _NAN_PATTERN_SEED, (("x", some, 0), ("y", RANDOM, 0))))["x"]
            flaw = _nan_bits_flaw(a, pattern)
            if flaw is None and n >= _NAN_SOME_MIN_N and not np.isnan(a).any():
                flaw = "no NaN"
            if flaw:
                found.append(f"{dtype_name} {some} at n={n:,}: {flaw}")
            for p in sorted({0, n // 2, n - 1}):
                a = build_inputs(k, Case(n, "end", _NAN_PATTERN_SEED, (("x", at, p), ("y", RANDOM, 0))))["x"]
                flaw = _nan_bits_flaw(a, pattern)
                if flaw is None and list(np.flatnonzero(np.isnan(a))) != [p]:
                    flaw = f"NaNs at {list(np.flatnonzero(np.isnan(a)))[:4]}, not at {p} alone"
                if flaw:
                    found.append(f"{dtype_name} {at}@{p} at n={n:,}: {flaw}")
    return found


def _nan_pattern_outcomes() -> Iterator[Outcome]:
    """Check that the NaN pattern classes hold NaNs of their pattern alone, and reach only the inputs that opt in."""
    found = [flaw for dtype_name in FLOAT_DTYPES for flaw in _nan_pattern_flaws(dtype_name)]
    try:
        _nan_pattern_spec("f64", (NAN_PATTERNS[0], _UNKNOWN_NAN_PATTERN))
        found.append("a spec naming an unknown NaN pattern was accepted")
    except ValueError:
        pass
    try:
        Kernel(name="nan_patterns_probe", returns="void", args=[In("x", "i64", nan_patterns=NAN_PATTERNS), Size("n")],
               oracle=lambda x: None)
        found.append("nan_patterns on an integer input was accepted")
    except ValueError:
        pass
    yield Outcome("nan patterns (values)", not found,
                  found[0] if found else "on by default for every float input, opt-out works, one pattern to an array")


def _dirty_bool_outcomes() -> Iterator[Outcome]:
    """Check that dirty boolean classes produce bytes in [2, 255] and reach every bool input."""
    k = Kernel(name="dirty_probe", returns="void", args=[In("mask", "bool"), Size("n")], oracle=lambda mask: None)
    found = []
    if set(sum(classes("bool"), [])) & set(DIRTY_CLASSES):
        found.append("dirty classes leaked into general classes('bool')")
    plain, positional = arg_classes(k.ins[0])
    if DIRTY_SOME not in plain or DIRTY_ALL not in plain or DIRTY_AT not in positional:
        found.append("bool input lacks dirty_some, dirty_all or dirty_at")
    seen_bytes: set[int] = set()
    for n in sizes(1, 65):
        all_arr = build_inputs(k, Case(n, "end", _DIRTY_SEED, (("mask", DIRTY_ALL, 0),)))["mask"].view(np.uint8)
        if not ((all_arr >= DIRTY_MIN_BYTE) & (all_arr <= DIRTY_MAX_BYTE)).all():
            found.append(f"dirty_all at n={n}: byte outside [{DIRTY_MIN_BYTE}, {DIRTY_MAX_BYTE}]")
            break
        seen_bytes.update(int(b) for b in np.unique(all_arr))
        some_arr = build_inputs(k, Case(n, "end", _DIRTY_SEED, (("mask", DIRTY_SOME, 0),)))["mask"].view(np.uint8)
        if n >= _DIRTY_SOME_MIN_N and not (some_arr > 1).any():
            found.append(f"dirty_some at n={n}: no byte above 1")
            break
        p = n // 2
        at_arr = build_inputs(k, Case(n, "end", _DIRTY_SEED, (("mask", DIRTY_AT, p),)))["mask"].view(np.uint8)
        dirty_positions = list(np.flatnonzero(at_arr > 1))
        if dirty_positions != [p]:
            found.append(f"dirty_at@{p} at n={n}: dirty bytes at {dirty_positions[:4]}, not [{p}]")
            break
    missing = [b for b in DIRTY_BYTES if b not in seen_bytes]
    if missing:
        found.append(f"dirty_all across n=1..65 missed sentinel bytes {missing}")
    if not any(b not in DIRTY_BYTES for b in seen_bytes):
        found.append("dirty_all across n=1..65 never drew a byte outside DIRTY_BYTES")
    yield Outcome("dirty booleans (values)", not found,
                  found[0] if found else "bytes 2, 128, 255 and drawn bytes in [2, 255] on every bool input")


def _decline_alias_format_outcomes() -> Iterator[Outcome]:
    """Check spec validation, `on=` architecture gating, `alias` round-tripping, and generated glue."""
    dirty = Declines(when=lambda x: False, why="test")
    bad_specs = {
        "declines with InOut": lambda: Kernel(
            name="bad", returns="usize", args=[InOut("x", "f64"), Size("n")],
            oracle=lambda x: x, declines=dirty,
        ),
        "declines with aliased Out": lambda: Kernel(
            name="bad", returns="usize", args=[In("x", "f64"), Out("out", "f64", alias="x"), Size("n")],
            oracle=lambda x: x, declines=dirty,
        ),
        **{
            f"declines with returns={ret!r}": (lambda r=ret: Kernel(
                name="bad", returns=r, args=[In("x", "f64"), Size("n")],
                oracle=lambda x: 0, declines=dirty,
            ))
            for ret in _BAD_DECLINE_RETURNS
        },
        "on without alias": lambda: Kernel(
            name="bad", returns="void", args=[In("x", "f64"), Out("out", "f64", on=(ARM64,)), Size("n")],
            oracle=lambda x: x,
        ),
        "unknown arch in on": lambda: Kernel(
            name="bad", returns="void",
            args=[In("x", "f64"), Out("out", "f64", alias="x", on=(_UNKNOWN_ARCH,)), Size("n")],
            oracle=lambda x: x,
        ),
        "empty on": lambda: Kernel(
            name="bad", returns="void",
            args=[In("x", "f64"), Out("out", "f64", alias="x", on=()), Size("n")],
            oracle=lambda x: x,
        ),
        "alias of unknown In": lambda: Kernel(
            name="bad", returns="void", args=[In("x", "f64"), Out("out", "f64", alias="y"), Size("n")],
            oracle=lambda x: x,
        ),
        "alias of different dtype": lambda: Kernel(
            name="bad", returns="void", args=[In("x", "f32"), Out("out", "f64", alias="x"), Size("n")],
            oracle=lambda x: x,
        ),
        "alias with used=return": lambda: Kernel(
            name="bad", returns="usize",
            args=[In("x", "f64"), Out("out", "f64", used=USED_RETURN, alias="x"), Size("n")],
            oracle=lambda x: x,
        ),
    }
    accepted = []
    for what, build in bad_specs.items():
        try:
            build()
        except ValueError:
            continue
        accepted.append(what)
    yield Outcome("declines & alias (bad specs)", not accepted,
                  f"accepted {accepted[0]}" if accepted else "invalid declines, alias and on= combinations are refused")

    found = []
    for target, other in ((ARM64, X86_64), (X86_64, ARM64)):
        probe = Kernel(
            name="alias_on_probe", returns="void",
            args=[In("x", "f32"), Out("out", "f32", alias="x", on=(target,)), Size("n")],
            oracle=lambda x: x, check_max_n=_ALIAS_PROBE_MAX_N,
        )
        on_cases = list(fixed_cases(probe, arch=target))
        off_cases = list(fixed_cases(probe, arch=other))
        if not any(c.alias for c in on_cases):
            found.append(f"on=({target!r},) produced no alias cases for {target}")
        if any(c.alias for c in off_cases):
            found.append(f"on=({target!r},) produced alias cases for {other}")
        aliased = next((c for c in on_cases if c.alias), None)
        if aliased is not None and Case.parse(str(aliased)) != aliased:
            found.append(f"Case.parse did not round-trip {str(aliased)!r}")
    # A declining kernel that returns a float through a one-element output buffer.
    float_out = Kernel(
        name="decline_float_out_probe", returns="usize",
        args=[In("x", "f64"), Out("result", "f64", capacity=1), Size("n")],
        oracle=lambda x: x.sum(),
        declines=Declines(when=lambda x: not np.isfinite(x.sum()), why="non-finite sum"),
    )
    if element_count(float_out.out, 100, capacity=True) != 1:
        found.append("capacity=1 output did not size to 1")
    header_text = _header(float_out).read_text()
    if "#define HK_KERNEL_DECLINED (SIZE_MAX)" not in header_text:
        found.append("generated kernel.h did not define HK_KERNEL_DECLINED for declining usize kernel")
    yield Outcome("declines & alias (on= and glue)", not found,
                  found[0] if found else "on= scopes alias cases per architecture, Case round-trips, "
                  "and kernel.h defines HK_KERNEL_DECLINED")


def _draw_spec(draw, **fields) -> Kernel:
    """Build a spec with one bucket count that sizes its output, drawn by `draw`.

    Args:
        draw: The spec's `draw_scalars`, valid or not.
        **fields: Further fields of the spec, such as `check_max_n` and
            `large_checks`.

    Returns:
        The spec, if the format accepts it.

    Raises:
        ValueError: The format rejects the function or what it draws.
    """
    return Kernel(
        name="draw_probe",
        returns="void",
        args=[In("x", "u8"), Out("counts", "i64", capacity="nbuckets"), Size("n"), Scalar("nbuckets", "usize", 1)],
        oracle=lambda x, nbuckets: np.zeros(nbuckets, np.int64),
        draw_scalars=draw,
        **fields,
    )


# The probe spec with `large_checks`: its bucket counts, drawn log-uniformly
# between these, and its `check_max_n`, below which only the fixed cases run.
_LARGE_PROBE_BUCKETS = (1, 64)
_LARGE_PROBE_MAX_N = 1025

# Functions that draw outside what the judge can pass, by what is wrong with
# them: each must make the spec format refuse the spec.
_BAD_DRAWS = {
    "an unknown scalar": lambda rng: {"nbins": 3},
    "a negative count": lambda rng: {"nbuckets": -1},
    "a fraction": lambda rng: {"nbuckets": 2.5},
    "not a function": 5,
}


def _missing_drawn_sweeps(name: str, seed: int) -> list[str]:
    """Find where a fixture's drawn scalar sets fall short of what the judge promises for them.

    The sets drawn from one seed must come out the same from a spec loaded
    afresh, which is what lets `--case` rerun one; two seeds must draw
    different sets; and at every size of the thinner sweep, every drawn set
    must have cases, above `check_max_n` too in a spec with `large_checks`.

    Args:
        name: A fixture kernel whose spec has `draw_scalars`.
        seed: The fresh seed to draw with.

    Returns:
        One description per shortfall; empty when there is none.
    """
    k, again = load_spec(FIXTURES / name), load_spec(FIXTURES / name)
    drawn = k.drawn_set_names(seed, DRAWN_SET_COUNT)
    found = []
    if [k.scalar_values(s) for s in drawn] != [again.scalar_values(s) for s in drawn]:
        found.append("a drawn set gives other values when its spec is loaded again")
    other = k.drawn_set_names(seed + 1, DRAWN_SET_COUNT)
    if [k.scalar_values(s) for s in drawn] == [k.scalar_values(s) for s in other]:
        found.append("two seeds draw the same sets")
    swept = {(c.n, c.scalars) for c in fixed_cases(k, drawn=drawn)}
    # The thinner sweep leaves out the powers of two above LARGE_MIN_N, as for a listed set.
    thin = [n for n in sizes(k.min_n, k.check_max_n) if not is_large_power(n)]
    found += [f"no case at n={n:,}, scalars={s}" for n in thin for s in drawn if (n, s) not in swept]
    # A spec with `large_checks` compares its drawn sets above the cap as well.
    large = _draw_spec(lambda rng: {"nbuckets": log_uniform_int(rng, *_LARGE_PROBE_BUCKETS)},
                       check_max_n=_LARGE_PROBE_MAX_N, large_checks=True)
    drawn = large.drawn_set_names(seed, DRAWN_SET_COUNT)
    swept = {(c.n, c.scalars) for c in large_cases(large, drawn=drawn)}
    found += [f"no large case at n={n:,}, scalars={s}" for n in large_sizes(large) for s in drawn
              if (n, s) not in swept]
    return found


def _draw_format_outcomes() -> Iterator[Outcome]:
    """Check that drawn scalar sets are reproducible and swept, and that a bad `draw_scalars` is refused."""
    found = _missing_drawn_sweeps(DRAWN_SETS_KERNEL, _DRAWN_SETS_SEED)
    yield Outcome(f"{DRAWN_SETS_KERNEL} (drawn sets)", not found,
                  found[0] if found else "the same from their names, new per seed, swept at every size, large ones included")
    accepted = []
    for what, draw in _BAD_DRAWS.items():
        try:
            _draw_spec(draw)
        except ValueError:
            continue
        accepted.append(what)
    yield Outcome("draw_scalars (bad draws)", not accepted,
                  f"accepted {accepted[0]}" if accepted else "a draw the judge cannot pass is refused when the spec loads")


def _histogram_edges(nbins, lo, hi) -> np.ndarray:
    """The bin edges NumPy computes for a histogram: the `edges` of the probe spec.

    Args:
        nbins: Bin count.
        lo: Lower end of the range.
        hi: Upper end of the range.

    Returns:
        The nbins + 1 edges.
    """
    return np.histogram_bin_edges(np.empty(0), bins=nbins, range=(lo, hi))


def _draw_histogram(rng) -> dict:
    """Draw a bin count and a range for the probe spec, as `histogram_f64`'s spec draws them.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"nbins": count, "lo": lower end, "hi": upper end}: a finite range of
        any of `float_range`'s kinds, with edges strictly increasing.
    """
    lo, hi = float_range(rng, np.float64)
    nbins = log_uniform_int(rng, *_EDGES_DRAWN_BINS)
    while nbins > 1 and not (np.diff(np.linspace(lo, hi, nbins + 1)) > 0).all():
        nbins //= 2
    return {"nbins": nbins, "lo": lo, "hi": hi}


def _edges_spec() -> Kernel:
    """Build the spec the `edges` class is inspected on: a histogram with edges declared, and drawn sets."""
    return Kernel(
        name="edges_probe",
        returns="void",
        args=[In("x", "f64", edges=_histogram_edges), Out("counts", "i64", capacity="nbins"), Size("n"),
              Scalar("nbins", "usize", _EDGES_BINS), Scalar("lo", "f64", _EDGES_LO), Scalar("hi", "f64", _EDGES_HI)],
        oracle=lambda x, nbins, lo, hi: np.histogram(x, bins=nbins, range=(lo, hi))[0],
        check_max_n=_EDGES_MAX_N,
        scalar_sets=_EDGES_SETS,
        draw_scalars=_draw_histogram,
    )


def _ordered(values: np.ndarray) -> np.ndarray:
    """Map float64 values to integers that count floating-point steps.

    Args:
        values: Float64 values, none of them NaN.

    Returns:
        One int64 per value, such that two values n steps apart differ by n,
        and both zeros map to 0.
    """
    bits = values.view(np.int64)
    # A negative float has the sign bit set: its magnitude's bits, negated.
    return np.where(bits < 0, -(bits & np.int64(0x7FFFFFFFFFFFFFFF)), bits)


def _apart(edges: np.ndarray) -> bool:
    """Return whether every two edges are more than 2 * EDGE_STEPS floating-point steps apart.

    Args:
        edges: The edges, ascending, as `_ordered` maps them.

    Returns:
        True when no value within EDGE_STEPS of one edge is within EDGE_STEPS of another.
    """
    return edges.size < 2 or bool(np.diff(edges).min() > 2 * EDGE_STEPS)


def _missing_edge_values(k: Kernel) -> list[str]:
    """Find the sizes and scalar sets at which a spec's `edges` class falls short.

    At every size up to LARGE_MIN_N, in every scalar set, the listed ones and
    those drawn from _EDGES_DRAWN_SEED, there must be a case of the class.
    Every element of its array must lie within EDGE_STEPS floating-point
    steps of an edge the scalars give, and from _EDGES_FULL_FROM_N elements
    the array must hold a value on an edge, and values on both sides of one
    where the edges are more than 2 * EDGE_STEPS steps apart. Edges closer
    than that, as a drawn range a few steps wide gives, leave no value
    between them that is nearer to neither.

    Args:
        k: A spec with one input that has `edges`.

    Returns:
        One description per size and scalar set that falls short. Empty when
        nothing does.
    """
    drawn = k.drawn_set_names(_EDGES_DRAWN_SEED, DRAWN_SET_COUNT)
    cases = list(fixed_cases(k, drawn=drawn))
    a = next(a for a in k.ins if a.edges is not None)
    found = []
    for n in sizes(k.min_n, min(k.check_max_n, LARGE_MIN_N)):
        for scalars in [*k.scalar_set_names, *drawn]:
            where = f"{a.name} at n={n:,}, scalars={scalars}"
            match = [c for c in cases if c.n == n and c.scalars == scalars and (a.name, EDGES_CLASS, 0) in c.picks]
            if not match:
                found.append(f"{where}: no case of the edges class")
                continue
            values = build_inputs(k, match[0])[a.name]
            edges = _ordered(np.asarray(a.edges(*k.oracle_scalars(scalars)), np.float64))
            offsets = _ordered(values)[:, None] - edges[None, :]
            nearest = offsets[np.arange(len(values)), np.abs(offsets).argmin(axis=1)] if n else offsets
            if (np.abs(nearest) > EDGE_STEPS).any():
                found.append(f"{where}: a value more than {EDGE_STEPS} steps from every edge")
            elif n >= _EDGES_FULL_FROM_N and not (nearest == 0).any():
                found.append(f"{where}: no value on an edge")
            elif n >= _EDGES_FULL_FROM_N and _apart(edges) and not ((nearest < 0).any() and (nearest > 0).any()):
                found.append(f"{where}: no value on one side of an edge")
    return found


def _edges_outcomes() -> Iterator[Outcome]:
    """Check that the `edges` class places values on and next to the edges in every scalar set."""
    found = _missing_edge_values(_edges_spec())
    yield Outcome("edges (values)", not found,
                  found[0] if found else f"within {EDGE_STEPS} steps of an edge, at every size and scalar set, "
                  "drawn ones included")


def _missing_large_classes(k: Kernel, drawn: list[str]) -> list[str]:
    """Find where the cases above LARGE_MIN_N fall short of what the judge promises for them.

    The default set must meet every value class of every input but a drawn
    one at a size above LARGE_MIN_N, with every positional class in the
    middle of one. Each further set, the drawn ones included, must meet
    every class too, or all but as many as the input has beyond
    LARGE_TURNS; and the further sets between them must meet every class,
    positional ones in the middle. Every size of OFF_POWER_SIZES must have
    cases in every set.

    Args:
        k: A spec without `check_max_n`, so that its fixed cases reach every size.
        drawn: Names of the drawn sets to inspect as well.

    Returns:
        One description per shortfall; empty when there is none.
    """
    large = [c for c in fixed_cases(k, drawn=drawn) if c.n > LARGE_MIN_N]
    met = {(c.scalars, arg, cls) for c in large for arg, cls, _ in c.picks}
    middle = {(c.scalars, arg, cls) for c in large for arg, cls, p in c.picks if cls in POSITIONAL and p == c.n // 2}
    sized = {(c.scalars, c.n) for c in large}
    further = [s for s in [*k.scalar_set_names, *drawn] if s != DEFAULT_SCALARS]
    found = []
    for a in k.ins:
        plain, positional = arg_classes(a)
        turning = [cls for cls in plain[1:] + positional if cls != drawn_class(a)]
        found += [f"{a.name}={cls} never above {LARGE_MIN_N:,} in the default set"
                  for cls in turning if (DEFAULT_SCALARS, a.name, cls) not in met]
        found += [f"{a.name}={cls} never in the middle above {LARGE_MIN_N:,} in the default set"
                  for cls in positional if (DEFAULT_SCALARS, a.name, cls) not in middle]
        allowed = max(0, len(turning) - LARGE_TURNS)
        for scalars in further:
            missed = [cls for cls in turning if (scalars, a.name, cls) not in met]
            if len(missed) > allowed:
                found.append(f"{a.name}={missed[0]} never above {LARGE_MIN_N:,}, scalars={scalars}")
        if further:
            found += [f"{a.name}={cls} above {LARGE_MIN_N:,} in no further set" for cls in turning
                      if not any((s, a.name, cls) in met for s in further)]
            found += [f"{a.name}={cls} in the middle above {LARGE_MIN_N:,} in no further set" for cls in positional
                      if not any((s, a.name, cls) in middle for s in further)]
    found += [f"no case at n={n:,}, scalars={s}" for s in [*k.scalar_set_names, *drawn] for n in OFF_POWER_SIZES
              if (s, n) not in sized]
    return found


def _large_classes_outcomes() -> Iterator[Outcome]:
    """Check that every value class, in the middle too, and every size far from a power of two meet the large sizes."""
    k = replace(_edges_spec(), check_max_n=None)
    found = _missing_large_classes(k, k.drawn_set_names(_EDGES_DRAWN_SEED, DRAWN_SET_COUNT))
    yield Outcome("large sizes (classes)", not found,
                  found[0] if found else f"every class above {LARGE_MIN_N:,} in the default set and across the "
                  "others, positional ones in the middle, at sizes far from a power of two too")


def _times_spec(factor) -> Kernel:
    """Build a spec whose output has `factor` elements per element of input.

    Args:
        factor: The factor given to Times, valid or not.

    Returns:
        The spec, if the format accepts it.

    Raises:
        ValueError: The format rejects the factor.
    """
    return Kernel(
        name="times_probe",
        returns="usize",
        args=[In("x", "f64"), Out("out", "i64", capacity=Times(factor), used=USED_RETURN, scratch=True),
              Size("n")],
        oracle=lambda x: x,
    )


def _times_outcomes() -> Iterator[Outcome]:
    """Check that a capacity given as a multiple of n is sized as one, and a bad factor refused."""
    k = _times_spec(_TIMES_FACTOR)
    counts = [element_count(k.out, n, capacity=True) for n in _TIMES_SIZES]
    wanted = [_TIMES_FACTOR * n for n in _TIMES_SIZES]
    sized = counts == wanted and [k.largest_buffer(n) for n in _TIMES_SIZES] == wanted
    yield Outcome("capacity Times(k) (sizes)", sized,
                  f"{_TIMES_FACTOR} elements per element of n" if sized else f"got {counts}, wanted {wanted}")
    accepted = []
    for factor in _TIMES_BAD_FACTORS:
        try:
            _times_spec(factor)
        except ValueError:
            continue
        accepted.append(factor)
    yield Outcome("capacity Times(k) (bad factors)", not accepted,
                  f"accepted {accepted}" if accepted else "a factor that is not a whole number of at least 1 is refused")


def _timed_class_spec(timed_classes: dict[str, str], timed: bool = True) -> Kernel:
    """Build a spec with queries sized by a scalar and one more scalar set that times them in a class.

    Args:
        timed_classes: The `timed_classes` of the further set, valid or not.
        timed: Whether that set is timed.

    Returns:
        The spec, if the format accepts it.

    Raises:
        ValueError: The format rejects the set.
    """
    return Kernel(
        name="timed_class_probe",
        returns="void",
        args=[In("x", "f64", len="queries"), In("xp", "f64", prepare=np.sort),
              Out("out", "f64", capacity="queries"), Size("n"),
              Scalar("queries", "usize", _TIMED_CLASS_QUERIES)],
        oracle=lambda x, xp, queries: x,
        scalar_sets=[ScalarSet(_TIMED_CLASS_SET, {}, timed=timed, timed_classes=timed_classes)],
    )


def _timed_classes_outcomes() -> Iterator[Outcome]:
    """Check that a set's `timed_classes` reaches its timing inputs alone, and that a bad one is refused."""
    k = _timed_class_spec({"x": "asc"})
    plain = B._inputs(k, B.DEFAULT_DISTRIBUTION, _TIMED_CLASS_N, 0, k.scalar_values(), k.timed_classes())
    ordered = B._inputs(k, B.DEFAULT_DISTRIBUTION, _TIMED_CLASS_N, 0, k.scalar_values(_TIMED_CLASS_SET),
                        k.timed_classes(_TIMED_CLASS_SET))
    checked = build_inputs(k, Case(_TIMED_CLASS_N, "end", 0, (("x", "asc", 0), ("xp", RANDOM, 0)),
                                   _TIMED_CLASS_SET))
    found = []
    if not np.array_equal(ordered["x"], checked["x"]):
        found.append("the timed queries differ from the checked case of their class")
    if np.all(np.diff(plain["x"]) >= 0):
        found.append("the default set's queries are in order too")
    if not np.array_equal(ordered["xp"], plain["xp"]):
        found.append("an input the set does not name changed")
    yield Outcome("timed_classes (inputs)", not found,
                  found[0] if found else "the named input is timed in its class, as its checked case has it; "
                  "the rest stay random")
    accepted = []
    for what, (given, timed) in _BAD_TIMED_CLASSES.items():
        try:
            check_timed_classes(_timed_class_spec(given, timed))
        except ValueError:
            continue
        accepted.append(what)
    yield Outcome("timed_classes (bad sets)", not accepted,
                  f"accepted {accepted[0]}" if accepted else "a class the timing cannot build is refused")


def _filled(value: float):
    """Return a distribution whose input `x` holds one value only.

    Args:
        value: The value of every element.

    Returns:
        fn(rng, n) -> {"x": array}, as a spec's distributions are.
    """
    def make(rng, n):
        """Build the input: n elements, every one `value`."""
        return {"x": np.full(n, value)}
    return make


def _set_distribution_spec(timed: bool = True, own: bool = True,
                           names: tuple[str, ...] | list[str] = (_SET_DIST_NAME,)) -> Kernel:
    """Build a spec with one more scalar set that has distributions of its own.

    Args:
        timed: Whether that set is timed.
        own: Whether the kernel has distributions of its own.
        names: The names of the set's own distributions.

    Returns:
        The spec, if the format accepts it.

    Raises:
        ValueError: The format rejects the set.
    """
    return Kernel(
        name="set_distribution_probe",
        returns="void",
        args=[In("x", "f64"), Out("out", "f64"), Size("n"), Scalar("lo", "f64", 0.0)],
        oracle=lambda x, lo: x,
        distributions={_SET_DIST_KERNEL: _filled(0.0)} if own else None,
        scalar_sets=[ScalarSet(_SET_DIST_SET, {"lo": 1.0}, timed=timed,
                               timed_distributions={name: _filled(_SET_DIST_VALUE) for name in names})],
    )


def _set_distributions_outcomes() -> Iterator[Outcome]:
    """Check that a set's own distributions are timed with that set alone, and that a bad one is refused."""
    k = _set_distribution_spec()
    expected = [(_SET_DIST_KERNEL, DEFAULT_SCALARS), (_SET_DIST_KERNEL, _SET_DIST_SET), (_SET_DIST_NAME, _SET_DIST_SET)]
    tables = k.timed_tables(B.DEFAULT_DISTRIBUTION)
    made = B._inputs(k, _SET_DIST_NAME, _SET_DIST_N, 0, k.scalar_values(_SET_DIST_SET), {}, _SET_DIST_SET)
    found = []
    if tables != expected:
        found.append(f"the tables are {tables}")
    if not np.all(made["x"] == _SET_DIST_VALUE):
        found.append("the set's distribution did not make its inputs")
    yield Outcome("timed_distributions (tables)", not found,
                  found[0] if found else "a set's own distribution is timed with that set alone, "
                  "and the kernel's with every timed set")
    accepted = []
    for what, (timed, own, names) in _BAD_SET_DISTRIBUTIONS.items():
        try:
            _set_distribution_spec(timed, own, names)
        except ValueError:
            continue
        accepted.append(what)
    yield Outcome("timed_distributions (bad sets)", not accepted,
                  f"accepted {accepted[0]}" if accepted else "a set's distributions the timing cannot use are refused")


def _expected() -> dict[str, dict[str, str]]:
    """Return every broken variant this architecture has.

    Returns:
        Fixture kernel -> variant -> the failure category that must catch it:
        the variants every architecture shares, then this one's own.
    """
    own = _ARCH_EXPECT.get(ARCH, {})
    return {name: {**variants, **own.get(name, {})} for name, variants in EXPECT.items()}


def _one(step: Callable[..., Outcome], *args) -> list[Outcome]:
    """Run a step that gives one outcome, and return it as a list.

    Args:
        step: The step, such as `_correct_outcome`.
        *args: Its arguments.

    Returns:
        The step's outcome, alone in a list.
    """
    return [step(*args)]


def _slow(timed: bool, shared: Built | None = None) -> list[Outcome]:
    """Run the slow variant's step.

    Args:
        timed: Whether it is timed as well as checked.
        shared: Compiled artefacts of `SLOW_KERNEL`, when available.

    Returns:
        Its outcomes: the check, and the timing when `timed`.
    """
    return list(_slow_outcomes(timed, shared))


def _variant_steps(name: str, variants: dict[str, str],
                   shared: Built | None) -> list[Callable[[], list[Outcome]]]:
    """List the variant checks of one fixture kernel, reusing its shared build.

    Args:
        name: The fixture kernel.
        variants: Its broken variants -> the failure category that must catch each.
        shared: Compiled artefacts from `_correct_outcome`, when available.

    Returns:
        One function per variant check, each returning its outcomes: the
        passing variants, then every broken variant, then any fixture-specific
        follow-up checks.
    """
    steps = ([partial(_one, _passing_outcome, name, variant, shared) for variant in PASSING.get(name, [])]
             + [partial(_one, _broken_outcome, name, variant, expected, shared)
                for variant, expected in variants.items()])
    if name == DRAWN_SETS_KERNEL:
        steps.append(partial(_drawn_sets_outcomes, DRAWN_SETS_KERNEL, DRAWN_SETS_VARIANT, shared))
    if name == C_STACK_KERNEL:
        steps.append(_c_stack_outcomes)
    return steps


def _run_steps(steps: list[Callable[[], list[Outcome]]]) -> list[Outcome]:
    """Run steps one after another, returning their flattened outcomes.

    Args:
        steps: Functions that each return a list of outcomes.

    Returns:
        All outcomes in step order.
    """
    return [outcome for step in steps for outcome in step()]


# Parameters for the selftest check of multi-process rounds with a NumPy contender.
_ROUNDS_TEST_SIZE = 64
_ROUNDS_TEST_COUNT = 2
_ROUNDS_TEST_SAMPLES = 4
_ROUNDS_TEST_MIN_SAMPLES = 2
_ROUNDS_TEST_NUMPY = "numpy"
# Synthetic load averages used to check macOS/Linux busy-load warnings.
_QUIET_LOAD_TEST = 0.5
# Synthetic per-round speedups used to check `analyse_rounds` arithmetic.
_SYNTHETIC_SPEEDUPS = (2.0, 2.0, 2.0)
_SYNTHETIC_BASE_NS = 100.0
_SYNTHETIC_ROUND_SAMPLES = 5


def _load_and_rounds_outcomes() -> Iterator[Outcome]:
    """Check load-average warnings and multi-round analysis without building a kernel.

    Yields:
        Outcomes verifying `cores.throttle_warnings` checks load on macOS too
        (`core=None`), and `bench.analyse_rounds` pools synthetic rounds cleanly.
    """
    quiet = cores.throttle_warnings(None, load=_QUIET_LOAD_TEST)
    busy = cores.throttle_warnings(None, load=cores._BUSY_LOAD)
    load_ok = (not quiet) and len(busy) == 1 and "load average" in busy[0]
    yield Outcome("load warnings (any platform)", load_ok,
                  "warns at or above _BUSY_LOAD even without core pinning" if load_ok
                  else f"quiet={quiet!r}, busy={busy!r}")

    synthetic = [
        {B.DEFAULT_DISTRIBUTION: {_ROUNDS_TEST_SIZE: {
            KERNEL: np.full(_SYNTHETIC_ROUND_SAMPLES, _SYNTHETIC_BASE_NS / speedup),
            NAIVE: np.full(_SYNTHETIC_ROUND_SAMPLES, _SYNTHETIC_BASE_NS),
            _ROUNDS_TEST_NUMPY: np.full(_SYNTHETIC_ROUND_SAMPLES, _SYNTHETIC_BASE_NS * 2.0),
        }}}
        for speedup in _SYNTHETIC_SPEEDUPS
    ]
    report = B.analyse_rounds(synthetic, KERNEL, [NAIVE, _ROUNDS_TEST_NUMPY])
    row = report["distributions"][B.DEFAULT_DISTRIBUTION]["sizes"][0]
    expected_samples = len(_SYNTHETIC_SPEEDUPS) * _SYNTHETIC_ROUND_SAMPLES
    stats_ok = (
        row["samples"] == expected_samples
        and abs(row["vs_naive"]["speedup"] - 2.0) < 1e-9
        and abs(row["vs_numpy"]["speedup"] - 4.0) < 1e-9
        and abs(report["overall"]["vs_naive"]["speedup"] - 2.0) < 1e-9
    )
    yield Outcome("analyse_rounds (multiple baselines)", stats_ok,
                  f"pooled {len(_SYNTHETIC_SPEEDUPS)} rounds ({expected_samples} samples) for naive and NumPy"
                  if stats_ok else f"unexpected report row: {row}")

    verdict_cases = [
        ({"speedup": 1.005, "lo": 0.998, "hi": 1.012, "significant": False}, B.VERDICT_NO_DIFF),
        ({"speedup": 0.995, "lo": 0.991, "hi": 0.999, "significant": True}, B.VERDICT_SLOWER),
        ({"speedup": 1.010, "lo": 1.005, "hi": 1.015, "significant": True}, B.VERDICT_BELOW_MARGIN),
        ({"speedup": B.COMPARE_MIN_GAIN, "lo": 1.010, "hi": 1.030, "significant": True}, B.VERDICT_FASTER),
    ]
    verdict_ok = all(B.compare_outcome(case) == want for case, want in verdict_cases)
    yield Outcome("compare_outcome (keep margin)", verdict_ok,
                  f"requires CI clear of 1.0 and >= {B.COMPARE_MIN_GAIN:.2f}x for {B.VERDICT_FASTER}"
                  if verdict_ok else "verdict mismatch on keep-margin boundaries")


def _rounds_subprocess_list(shared: Built | None = None) -> list[Outcome]:
    """Check that `judge.rounds.measure` runs compiled contenders alongside the NumPy oracle.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Returns:
        One outcome verifying subprocess rounds return valid per-round timings
        for kernel, naive C and NumPy, and `analyse_rounds` summarises them.
    """
    label = f"{PLACEMENT_KERNEL} (rounds with NumPy)"
    if shared is None or shared.kernel is None:
        return [Outcome(label, False, "shared build unavailable")]
    libraries: dict[str, Path | None] = {
        KERNEL: shared.kernel,
        NAIVE: shared.naive,
        _ROUNDS_TEST_NUMPY: None,
    }
    try:
        measured = R.measure(
            shared.k, shared.kernel_dir, shared.harness, libraries,
            [_ROUNDS_TEST_SIZE], _ROUNDS_TEST_SAMPLES, _ROUNDS_TEST_COUNT,
            None, min_samples=_ROUNDS_TEST_MIN_SAMPLES,
        )
    except RuntimeError as e:
        return [Outcome(label, False, str(e))]
    report = B.analyse_rounds(measured, KERNEL, [NAIVE, _ROUNDS_TEST_NUMPY])
    first_dist = next(iter(report["distributions"].values()))
    row = first_dist["sizes"][0]
    ok = (
        len(measured) == _ROUNDS_TEST_COUNT
        and row["n"] == _ROUNDS_TEST_SIZE
        and row["vs_naive"]["speedup"] > 0
        and row["vs_numpy"]["speedup"] > 0
    )
    return [Outcome(label, ok,
                    f"{_ROUNDS_TEST_COUNT} fresh processes timed kernel, naive C and NumPy"
                    if ok else f"unexpected round report: {row}")]


def _placement_list(shared: Built | None = None) -> list[Outcome]:
    """Return the timing-buffer placement outcomes as a list.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Returns:
        The placement outcomes.
    """
    return list(_placement_outcomes(shared))


def _numpy_pool_list(shared: Built | None = None) -> list[Outcome]:
    """Return the `numpy_branches` pool outcomes as a list.

    Args:
        shared: Compiled artefacts of `PLACEMENT_KERNEL`, when available.

    Returns:
        The pool outcomes.
    """
    return list(_numpy_pool_outcomes(shared))


def _complex_fft_outcomes() -> list[Outcome]:
    """Check the complex dtype, Scratch, fixed input, valid_n and relative-L2 tolerance support.

    Returns:
        One Outcome per check: spec validation, complex cases/fixed table
        generation, valid_n filtering, and relative-L2 comparison edge cases.
    """
    outcomes: list[Outcome] = []

    def is_pow2(n: int) -> bool:
        """Return True when n is a power of two."""
        return n >= 1 and (n & (n - 1)) == 0

    def twiddles(n: int, _scalars: dict) -> np.ndarray:
        """Build a dummy unit-circle complex128 table of length n."""
        return np.ones(n, dtype=np.complex128)

    spec = Kernel(
        name="selftest_fft_c128",
        returns="usize",
        args=[
            In("x", "c128"),
            In("tw", "c128", fixed=twiddles),
            Out("out", "c128"),
            Scratch("scratch", "c128"),
            Size("n"),
        ],
        oracle=lambda x: np.fft.fft(x),
        mode={TOLERANCE_REL_L2: lambda n: 16.0 * np.finfo(np.float64).eps * max(1.0, float(np.log2(max(n, 2))))},
        min_n=1,
        check_max_n=1024,
        valid_n=is_pow2,
    )
    valid_ok = (
        len(spec.oracle_ins) == 1
        and spec.oracle_ins[0].name == "x"
        and len(spec.scratches) == 1
        and spec.scratches[0].name == "scratch"
        and len(spec.buffers) == 4
    )
    outcomes.append(Outcome("complex FFT spec (c128, Scratch, fixed, valid_n, rel_l2)", valid_ok,
                            "accepted" if valid_ok else "unexpected spec properties"))

    # Invalid combinations must be rejected.
    bad_cases = [
        ("both ulp and rel_l2", lambda: Kernel(
            name="bad1", returns="void", args=[In("x", "c128"), Out("out", "c128"), Size("n")],
            oracle=lambda x: x, mode={TOLERANCE_ULP: 1, TOLERANCE_REL_L2: 1e-12})),
        ("fixed with prepare", lambda: Kernel(
            name="bad2", returns="void",
            args=[In("x", "c128", fixed=twiddles, prepare=lambda a: a), Out("out", "c128"), Size("n")],
            oracle=lambda x: x)),
        ("complex return type", lambda: Kernel(
            name="bad3", returns="c128", args=[In("x", "c128"), Size("n")], oracle=lambda x: x[0])),
        ("non-positive rel_l2", lambda: Kernel(
            name="bad4", returns="void", args=[In("x", "c128"), Out("out", "c128"), Size("n")],
            oracle=lambda x: x, mode={TOLERANCE_REL_L2: 0.0})),
    ]
    rejected_all = True
    failed_label = ""
    for label, make_bad in bad_cases:
        try:
            make_bad()
            rejected_all = False
            failed_label = label
            break
        except ValueError:
            pass
    outcomes.append(Outcome("complex FFT spec validation rejects invalid configs", rejected_all,
                            "all 4 invalid specs rejected" if rejected_all else f"accepted {failed_label}"))

    # Fixed cases respect valid_n and build fixed tables without sweeping them.
    seen_ns = {c.n for c in fixed_cases(spec)}
    expected_ns = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}
    first_case = next(fixed_cases(spec))
    built = build_inputs(spec, first_case)
    cases_ok = (
        seen_ns == expected_ns
        and len(first_case.picks) == 1
        and first_case.picks[0][0] == "x"
        and "tw" in built
        and built["tw"].dtype == np.complex128
        and len(built["tw"]) == first_case.n
    )
    outcomes.append(Outcome("complex FFT cases (valid_n and fixed input)", cases_ok,
                            f"{len(seen_ns)} power-of-two sizes, fixed table built" if cases_ok
                            else f"got sizes {sorted(seen_ns)}"))

    # Relative L2 norm matching: near-zero cancellation, huge/tiny scaling, single corrupted bin, all-zero, non-finite.
    ref = np.array([1024.0 + 0j, 0.0 + 0j, 0.0 + 0j, 0.0 + 0j], dtype=np.complex128)
    near_zero_ok = _matches_rel_l2(ref + np.array([0.0, 1e-13, -1e-13j, 0.0]), ref, 1e-12)[0]
    corrupt_bin_caught = not _matches_rel_l2(ref + np.array([0.0, 1e-6, 0.0, 0.0]), ref, 1e-12)[0]
    huge = ref * 1e180
    huge_ok = _matches_rel_l2(huge * (1.0 + 1e-14), huge, 1e-12)[0]
    tiny = ref * 1e-305
    tiny_ok = _matches_rel_l2(tiny * (1.0 + 1e-14), tiny, 1e-12)[0]
    zeros = np.zeros(4, dtype=np.complex128)
    zeros_ok = _matches_rel_l2(zeros, zeros, 1e-12)[0] and not _matches_rel_l2(zeros + 1e-300, zeros, 1e-12)[0]
    nf_ref = np.array([np.nan + 0j, 1.0 + 0j], dtype=np.complex128)
    nf_ok = (
        _matches_rel_l2(np.array([np.nan + 0j, 1.0 + 1e-15j]), nf_ref, 1e-12)[0]
        and not _matches_rel_l2(np.array([0.0 + 0j, 1.0 + 0j]), nf_ref, 1e-12)[0]
    )
    rel_ok = near_zero_ok and corrupt_bin_caught and huge_ok and tiny_ok and zeros_ok and nf_ok
    outcomes.append(Outcome("relative L2 tolerance check", rel_ok,
                            "handles near-zero bins, huge/subnormal scaling, zeros, and non-finite"
                            if rel_ok else "mismatch in _matches_rel_l2"))

    # IEEE-754 overflow-boundary adjacency: ±DBL_MAX is 1 ULP from ±inf.
    dmax = np.finfo(np.float64).max
    ovf_got = np.array([dmax, np.nextafter(dmax, 0.0), -dmax, dmax], dtype=np.float64)
    ovf_exp = np.array([np.inf, np.inf, np.inf, np.inf], dtype=np.float64)
    ovf_tol = _matches(ovf_got, ovf_exp, 1)
    ovf_exact = _matches(ovf_got, ovf_exp, None)
    ovf_ok = (bool(ovf_tol[0]) and not bool(ovf_tol[1]) and not bool(ovf_tol[2])
              and not bool(ovf_exact.any()))
    outcomes.append(Outcome("overflow-boundary ULP adjacency", ovf_ok,
                            "accepts same-sign max/inf at ulp=1 and rejects farther, opposite-sign, and exact mode"
                            if ovf_ok else f"unexpected mask tol={ovf_tol.tolist()} exact={ovf_exact.tolist()}"))

    # Complex64 (c64), Times(str) for 2D column layouts, callable Scratch capacity, extra_sizes, bench_sizes.
    c64_spec = Kernel(
        name="selftest_fft_c64",
        returns="usize",
        args=[
            In("x", "c64", len=Times("cols")),
            In("tw", "c64", fixed=lambda n, _s: np.ones(n, dtype=np.complex64)),
            Out("out", "c64", capacity=Times("cols")),
            Scratch("scratch", "c64", capacity=lambda n, s: n * min(int(s["cols"]), 16)),
            Size("rows"),
            Scalar("cols", "usize", 4),
        ],
        oracle=lambda x, cols: np.fft.fft(x.reshape(-1, cols), axis=0).ravel(),
        mode={TOLERANCE_REL_L2: lambda n: 16.0 * np.finfo(np.float32).eps * max(1.0, float(np.log2(max(n, 2))))},
        min_n=1,
        check_max_n=128,
        valid_n=lambda n: n >= 1 and (n % 3 == 0 or is_pow2(n)),
        extra_sizes=(12, 15, 24),
        bench_sizes=(12, 16, 24),
        scalar_sets=[ScalarSet("wide", {"cols": 20})],
    )
    c64_ns = {c.n for c in fixed_cases(c64_spec)}
    c64_case = next(c for c in fixed_cases(c64_spec) if c.n == 12 and c.scalars == "wide")
    c64_built = build_inputs(c64_spec, c64_case)
    c64_scalars = c64_spec.scalar_values("wide")
    c64_scratch_cap = element_count(c64_spec.scratches[0], 12, capacity=True, scalars=c64_scalars)
    c64_ok = (
        12 in c64_ns and 15 in c64_ns and 24 in c64_ns
        and c64_built["x"].dtype == np.complex64
        and len(c64_built["x"]) == 12 * 20
        and c64_built["tw"].dtype == np.complex64
        and len(c64_built["tw"]) == 12
        and c64_scratch_cap == 12 * 16
        and c64_spec.bench_sizes == (12, 16, 24)
    )
    outcomes.append(Outcome("complex64, Times(scalar), callable Scratch, extra_sizes, bench_sizes",
                            c64_ok, "accepted and sized 2D/c64 inputs" if c64_ok else "unexpected c64/Times behavior"))
    return outcomes


# CPU flags required in /proc/cpuinfo to execute x86_64_avx512 fixtures natively.
_AVX512_CPU_FLAGS = frozenset({"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"})
_PROC_CPUINFO = Path("/proc/cpuinfo")
_AVX512_FIXTURE = "argmax_f32"


def _host_has_avx512() -> bool:
    """Return True when the Linux x86-64 host reports all `x86-64-v4` AVX-512 flags."""
    if ARCH != X86_64 or not _PROC_CPUINFO.exists():
        return False
    for line in _PROC_CPUINFO.read_text().splitlines():
        if line.startswith("flags"):
            flags = set(line.partition(":")[2].split())
            return _AVX512_CPU_FLAGS <= flags
    return False


def _avx512_spec_outcomes() -> list[Outcome]:
    """Check `x86_64_avx512` spec, lint, alias, and assembler-flag logic on every platform."""
    outcomes: list[Outcome] = []
    ok_variant = (
        X86_64_AVX512 in KERNEL_VARIANTS
        and base_arch(X86_64_AVX512) == X86_64
        and Out("out", "f32", alias="x", on=(X86_64,)).aliases_on(X86_64_AVX512)
        and not Out("out", "f32", alias="x", on=(ARM64,)).aliases_on(X86_64_AVX512)
    )
    outcomes.append(Outcome("avx512 variant and alias inheritance", ok_variant,
                            "x86_64_avx512 maps to x86_64" if ok_variant else "variant or alias mismatch"))

    level_v4, flag_v4 = x86_64_level_flag(X86_64_AVX512)
    level_vbmi2, flag_vbmi2 = x86_64_level_flag(X86_64_AVX512, (AVX512_VBMI2,))
    flags_ok = (
        level_v4 == "x86-64-v4"
        and "+avx512f+avx512cd+avx512bw+avx512dq+avx512vl" in flag_v4
        and "+avx512_vbmi2" not in flag_v4
        and "+avx512_vbmi2" in flag_vbmi2
        and level_vbmi2 == "x86-64-v4+avx512vbmi2"
    )
    outcomes.append(Outcome("avx512 assembler level flags", flags_ok,
                            "x86-64-v4 baseline and optional +avx512vbmi2" if flags_ok else f"got {flag_v4!r}"))

    valid_spec = Kernel(
        name="avx512_req_probe", returns="void",
        args=[In("x", "u8"), Size("n")], oracle=lambda x: None,
        avx512_requires=(AVX512_VBMI2,),
    )
    bad_reqs = [
        ("unknown extension", "avx512fp16"),
        ("list instead of tuple", [AVX512_VBMI2]),
        ("duplicate extension", (AVX512_VBMI2, AVX512_VBMI2)),
    ]
    rejected = True
    bad_label = ""
    for what, req in bad_reqs:
        try:
            Kernel(name="avx512_bad", returns="void", args=[In("x", "u8"), Size("n")],
                   oracle=lambda x: None, avx512_requires=req)
            rejected = False
            bad_label = what
            break
        except ValueError:
            pass
    req_ok = valid_spec.avx512_requires == (AVX512_VBMI2,) and rejected
    outcomes.append(Outcome("avx512_requires validation", req_ok,
                            "accepts ('avx512vbmi2',), rejects invalid entries" if req_ok
                            else f"accepted {bad_label}"))

    lint_ok = (
        not lint_source("vpternlogd zmm2, zmm2, zmm2, 0xFF\nvzeroupper\nret\n", X86_64_AVX512)
        and bool(lint_source("call foo\n", X86_64_AVX512))
    )
    outcomes.append(Outcome("avx512 lint rules", lint_ok,
                            "reuses x86-64 leaf/syscall/data rules" if lint_ok else "unexpected lint result"))
    return outcomes


def _avx512_outcomes() -> list[Outcome]:
    """Check `x86_64_avx512` fixtures statically on Linux x86-64, and at runtime when supported."""
    if ARCH != X86_64:
        return []
    outcomes: list[Outcome] = []
    fixture = FIXTURES / _AVX512_FIXTURE
    variant_dir = fixture / X86_64_AVX512

    static_ok = check(fixture, arch=X86_64_AVX512, static_only=True, tag="avx512-static-correct")
    outcomes.append(Outcome(
        f"{_AVX512_FIXTURE}/x86_64_avx512 (static)",
        static_ok.ok,
        "passed static lint/level/ELF/stack checks" if static_ok.ok
        else f"unexpectedly failed: {_describe_failure(static_ok)}",
    ))

    beyond = check(fixture, asm=variant_dir / "broken" / "beyond_level.s",
                   arch=X86_64_AVX512, static_only=True, tag="avx512-beyond-level")
    beyond_ok = (not beyond.ok) and beyond.failure.category == LINT
    outcomes.append(Outcome(
        f"{_AVX512_FIXTURE}/x86_64_avx512/beyond_level",
        beyond_ok,
        f"caught as {_describe_failure(beyond)}" if beyond_ok
        else ("was NOT caught" if beyond.ok else f"caught as {_describe_failure(beyond)}, expected {LINT}"),
    ))

    no_vz_static = check(fixture, asm=variant_dir / "broken" / "no_vzeroupper.s",
                         arch=X86_64_AVX512, static_only=True, tag="avx512-no-vz-static")
    outcomes.append(Outcome(
        f"{_AVX512_FIXTURE}/x86_64_avx512/no_vzeroupper (static)",
        no_vz_static.ok,
        "passed static checks (caught only at runtime)" if no_vz_static.ok
        else f"unexpectedly failed: {_describe_failure(no_vz_static)}",
    ))

    if not _host_has_avx512():
        outcomes.append(Outcome(
            f"{_AVX512_FIXTURE}/x86_64_avx512 (runtime)",
            True,
            "skipped (host CPU lacks x86-64-v4 AVX-512)",
        ))
        return outcomes

    runtime_ok = check(fixture, arch=X86_64_AVX512, tag="avx512-correct")
    outcomes.append(Outcome(
        f"{_AVX512_FIXTURE}/x86_64_avx512 (correct)",
        runtime_ok.ok,
        f"passed {runtime_ok.cases:,} cases" if runtime_ok.ok
        else f"unexpectedly failed: {_describe_failure(runtime_ok)} [{runtime_ok.failure.case}]",
    ))

    no_vz = check(fixture, asm=variant_dir / "broken" / "no_vzeroupper.s",
                  arch=X86_64_AVX512, tag="avx512-no-vzeroupper",
                  shared=runtime_ok.built, check_naive=runtime_ok.built is None)
    no_vz_ok = (not no_vz.ok) and no_vz.failure.category == CALLING_CONVENTION
    outcomes.append(Outcome(
        f"{_AVX512_FIXTURE}/x86_64_avx512/no_vzeroupper",
        no_vz_ok,
        f"caught as {_describe_failure(no_vz)}" if no_vz_ok
        else ("was NOT caught" if no_vz.ok
              else f"caught as {_describe_failure(no_vz)}, expected {CALLING_CONVENTION}"),
    ))
    return outcomes


def _outcomes(speed: bool) -> list[Outcome]:
    """Run every selftest step and return the outcomes, in the order they are reported.

    Each fixture's correct version runs first in parallel while the unbuilt
    checks run on the main thread. As soon as a fixture's correct version
    finishes, its variants (and, when `speed` is False, the slow variant) are
    submitted to the same pool reusing its naive reference and harness. When
    `speed` is True, the slow variant runs alone once every thread finishes.

    Args:
        speed: Whether the slow variant is timed as well as checked.

    Returns:
        The fixtures' outcomes in the order of EXPECT, then the checks of the
        spec format, the timing buffers and NumPy's pool, then the slow variant.
    """
    expected = _expected()
    workers = max(len(expected), os.cpu_count() or 1)
    correct_outcomes: dict[str, Outcome] = {}
    variant_futures: dict[str, list] = {}
    built_by_name: dict[str, Built | None] = {}
    slow_future = None
    placement_future = None
    numpy_pool_future = None
    rounds_future = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        correct_futures = {pool.submit(_correct_outcome, name): name for name in expected}
        # Neither builds a library: they read specs and make inputs.
        unbuilt = [*_drawn_outcomes(), *_unprepared_outcomes(), *_times_outcomes(), *_exact_sum_outcomes(),
                   *_nan_pattern_outcomes(), *_dirty_bool_outcomes(), *_decline_alias_format_outcomes(),
                   *_edges_outcomes(), *_draw_format_outcomes(),
                   *_large_classes_outcomes(), *_timed_classes_outcomes(), *_set_distributions_outcomes(),
                   *_stack_outcomes(), *_listing_outcomes(), *_load_and_rounds_outcomes(),
                   *_complex_fft_outcomes(), *_avx512_spec_outcomes(), *_avx512_outcomes()]
        for future in as_completed(correct_futures):
            name = correct_futures[future]
            outcome, shared = future.result()
            correct_outcomes[name] = outcome
            built_by_name[name] = shared
            steps = _variant_steps(name, expected[name], shared)
            if shared is not None:
                variant_futures[name] = [pool.submit(step) for step in steps]
            else:
                # Without a shared build each variant rebuilds naive/harness into
                # the same files, so keep them sequential.
                variant_futures[name] = [pool.submit(_run_steps, steps)]
            if name == PLACEMENT_KERNEL:
                placement_future = pool.submit(_placement_list, shared)
                numpy_pool_future = pool.submit(_numpy_pool_list, shared)
                rounds_future = pool.submit(_rounds_subprocess_list, shared)
            if name == SLOW_KERNEL and not speed:
                slow_future = pool.submit(_slow, False, shared)
        fixtures = [
            outcome
            for name in expected
            for outcome in [correct_outcomes[name],
                            *(o for fut in variant_futures[name] for o in fut.result())]
        ]
        placement = placement_future.result() if placement_future else _placement_list()
        numpy_pool = numpy_pool_future.result() if numpy_pool_future else _numpy_pool_list()
        rounds = rounds_future.result() if rounds_future else _rounds_subprocess_list()
        slow = slow_future.result() if slow_future is not None else None
    if slow is None:
        slow = _slow(speed, built_by_name.get(SLOW_KERNEL))
    return fixtures + unbuilt + placement + numpy_pool + rounds + slow


def selftest(speed: bool = True) -> bool:
    """Run every selftest step and log the results. Returns True when all passed.

    With `speed` off, the slow variant is checked for correctness only; shared
    CI runners are too noisy to time anything.
    """
    log.info("judge selftest (%s)%s\n", ARCH, "" if speed else ", timing skipped")
    outcomes = list(_outcomes(speed))
    failed = sum(not outcome.ok for outcome in outcomes)
    log.info(render("selftest.txt.j2", outcomes=outcomes, failed=failed).rstrip())
    return failed == 0


def stability(runs: int = STABILITY_RUNS) -> bool:
    """Repeat the timing sweep on a correct fixture and log how much it varies.

    Returns True when, at every size, the slowest run's median is within
    STABILITY_LIMIT of the fastest run's.
    """
    built, failure, k = build_all(FIXTURES / STABILITY_KERNEL)
    if failure:
        log.error("build failed: %s", failure.message)
        return False
    harness = B.Harness(k, built.harness)
    kernel_fn, _kernel_lib = B.function_address(built.kernel, k.name)

    medians: dict[int, list[float]] = {n: [] for n in B.SIZES}
    for run in range(1, runs + 1):
        data = B.measure(k, harness, {KERNEL: kernel_fn})
        for n, times in data[B.DEFAULT_DISTRIBUTION].items():
            medians[n].append(float(np.median(times[KERNEL])))
        log.info("  run %d/%d done", run, runs)

    rows = [{"n": n, "fastest": min(values), "slowest": max(values),
             "spread": max(values) / min(values) - 1} for n, values in medians.items()]
    worst = max(row["spread"] for row in rows)
    ok = worst <= STABILITY_LIMIT
    log.info("\n" + render("stability.txt.j2", runs=runs, name=k.name, arch=ARCH, rows=rows,
                           worst=worst, ok=ok, limit=STABILITY_LIMIT).rstrip())
    return ok
