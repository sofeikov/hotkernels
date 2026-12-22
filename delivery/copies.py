"""Checks that the hand-kept copies of "which call takes which kernel" agree.

Which NumPy call takes which kernel is decided by the binding's C, and written
again by hand in Python, in documents and in the docsite's router figure.
Nothing derives one from another (issue 275), so this module reads each copy
and compares it with the source of truth, as far as the copy can be parsed
reliably. The design, what is checked and what is not, is in
docs/delivery-design.md, "Copies of the binding's rules".

The sources of truth:

- `hotkernels/src/hotkernels/hooks.py`: the kernels (`KERNELS`), each with its
  NumPy call, element type, operation and hooks, and the hooks (`HOOKS`). It
  is executed twice, once as ARM64 and once as x86-64 sees it, since some
  kernels and limits differ by architecture. It needs NumPy and nothing of
  the binding, so the check needs no build.
- The `#define`s of the binding's C, for the limits: the sizes, counts and
  bytes at which a hook starts or stops taking a call. A `#define` under
  `#if defined(__aarch64__)` or `#if defined(__x86_64__)` holds for that
  architecture only.

Every disagreement is a `Drift`: the copy, the line, and what to change.
"""
from __future__ import annotations

import ast
import importlib.util
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest import mock

from judge.spec import Out, load_spec

log = logging.getLogger(__name__)

# The repository's root, which every path below is relative to.
ROOT = Path(__file__).resolve().parent.parent

# The source of truth for kernels, calls and hooks.
HOOKS_PY = "hotkernels/src/hotkernels/hooks.py"
# The binding's C.
BINDING = "hotkernels/src/hotkernels/_binding"
BINDING_H = f"{BINDING}/binding.h"
MODULE_C = f"{BINDING}/module.c"
# The kernels the judge knows, one directory each.
KERNELS_DIR = "kernels"
# The copies.
ROUTER_JS = "docsite/static/widgets/router.js"
DESIGN_MD = "docs/delivery-design.md"
START_MD = "docsite/pages/start.md"
PACKAGE_README = "hotkernels/README.md"
CASES_PY = "delivery/cases.py"
TIMING_PY = "delivery/timing.py"

# The two architectures, as platform.machine() names them on the machines
# the package is built for. hooks.py is executed once as each.
ARM64 = "arm64"
X86_64 = "x86_64"
MACHINES = (ARM64, X86_64)
# The C preprocessor's name for each architecture.
C_ARCH_MACROS = {"__aarch64__": ARM64, "__x86_64__": X86_64}
# The architecture whose kernels the "Kernels" column of the design's hook
# table counts, as the paragraph above the table says.
TABLE_COUNTS = ARM64

# Element types as NumPy names them. A kernel whose element type is one of
# these must be offered for that type by each copy that lists types.
DTYPES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
          "float16", "float32", "float64", "complex128")
# Kernel names: lower-case words joined by underscores that end in an element
# type or a width. Used to find names among the backticked words of a
# document, where `argsort` or `np.put` are not kernel names.
KERNEL_NAME = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*_(?:bool|[iuf]?(?:8|16|32|64)|c128)$")
# A backticked word in Markdown.
BACKTICKED = re.compile(r"`([^`]+)`")
# The hook of the ufunc lane, which every elementwise ufunc call reaches, and
# how a document names what it serves: by the word "ufunc".
LANE_HOOK = "ufunc.call"
LANE_PATTERN = r"\bufunc\b"
# The section headings of the copies whose lists are checked.
START_SECTION = "## What gets faster"
README_SECTION = "## What gets faster"
DESIGN_SECTION = "### Which hook serves which kernel"
# A Markdown table's separator line.
TABLE_RULE = re.compile(r"^\|(?:-+\|)+$")


@dataclass(frozen=True)
class Drift:
    """One statement of a copy that disagrees with the source of truth."""

    # The copy, as a path from the repository's root.
    copy: str
    # Line of the copy, counted from 1, or None when the drift is something missing from the whole copy.
    line: int | None
    # What disagrees, and what the source of truth says.
    message: str


@dataclass(frozen=True)
class Kernel:
    """One row of `KERNELS` in hooks.py, as both architectures see it."""

    # Kernel name, as in `kernels/` and the binding's counters.
    name: str
    # The NumPy call, as report() shows it.
    numpy_call: str
    # Element type, as a NumPy type name, or a description such as "64-bit".
    elements: str
    # Operation the binding counts its calls left to NumPy under, or None.
    operation: str | None
    # True for a loop built into the binding rather than a kernel of `kernels/`.
    builtin: bool
    # The kernel that serves this row, for a row counted apart, or None.
    served_by: str | None
    # Hooks that deliver it, by architecture: empty where it has none.
    hooks: dict[str, tuple[str, ...]]
    # Architectures where hooks.py gives a reason it is not installed, such
    # as a loop the binding builds for ARM64 only.
    unbound_on: frozenset[str]
    # Whether hooks.py marks the kernel as declining, by architecture.
    declines: dict[str, bool]
    # Whether hooks.py marks the kernel as safe in place (`alias`), by architecture.
    alias: dict[str, bool]

    def bound_on(self, machine: str) -> bool:
        """Whether a hook delivers the kernel on an architecture.

        Args:
            machine: ARM64 or X86_64.

        Returns:
            True when hooks.py gives it a hook there and no reason it is not installed.
        """
        return bool(self.hooks[machine]) and machine not in self.unbound_on

    @property
    def bound(self) -> bool:
        """Whether a hook delivers the kernel on either architecture."""
        return any(self.bound_on(machine) for machine in MACHINES)

    @property
    def own_kernel(self) -> bool:
        """Whether the row is a kernel of `kernels/`, not a loop of the binding or another row's kernel."""
        return not self.builtin and self.served_by is None


@dataclass(frozen=True)
class Mirror:
    """A copy of a limit held as a named constant."""

    # The file, as a path from the repository's root.
    path: str
    # The constant: NAME, or NAME[key] for one entry of a dict (NAME.key in JavaScript).
    name: str
    # What the C value is divided by before it is compared: the element size,
    # for a limit the C states in bytes and the copy in elements.
    per: int = 1


@dataclass(frozen=True)
class Quote:
    """A copy of a limit written as a number in a document."""

    # The document, as a path from the repository's root.
    path: str
    # Text the first column of a row of the document's table holds; the
    # number must appear in one such row. None: anywhere in the document's
    # checked section.
    row: str | None = None


@dataclass(frozen=True)
class Limit:
    """A size, count or byte limit of the binding, and its copies."""

    # The `#define` in the binding's C that holds the value.
    macro: str
    # The architectures whose value the copies hold. Where it is both, the
    # C must give it the same value on both.
    machines: tuple[str, ...] = MACHINES
    # Copies held as named constants.
    mirrors: tuple[Mirror, ...] = ()
    # Copies written as numbers in documents.
    quotes: tuple[Quote, ...] = ()


# The key of each architecture in router.js's objects of per-architecture
# limits, `{ arm: 4096, x86: 65536 }`.
ROUTER_KEYS = {ARM64: "arm", X86_64: "x86"}


def _by_machine(macro: str, router: str, hooks: str, quotes: tuple[Quote, ...] = ()) -> tuple[Limit, ...]:
    """A limit whose value differs by architecture, as one Limit per architecture.

    Args:
        macro: The binding's `#define`, defined once for each architecture.
        router: The router.js object that holds both values, `{ arm: ..., x86: ... }`.
        hooks: hooks.py's mirror of it, which holds the value of the machine it runs on.
        quotes: Copies in documents. They quote the ARM64 value, so only the
            ARM64 Limit checks them.

    Returns:
        One Limit for each architecture.
    """
    return tuple(Limit(macro, machines=(machine,),
                       mirrors=(Mirror(ROUTER_JS, f"{router}.{ROUTER_KEYS[machine]}"), Mirror(HOOKS_PY, hooks)),
                       quotes=quotes if machine == ARM64 else ())
                 for machine in MACHINES)


# The limits whose copies are checked. hooks.py's own mirrors are read as the
# architecture each value belongs to. A limit a binding pull request adds or
# copies into another file is added here.
LIMITS: tuple[Limit, ...] = (
    Limit("LANE_MAX_ELEMENTS", mirrors=(Mirror(ROUTER_JS, "LANE_MAX_N"),),
          quotes=(Quote(START_MD, "every other NumPy ufunc"),)),
    Limit("CLIP_I64_MAX_N",
          mirrors=(Mirror(ROUTER_JS, "SHORT_LOOP_MAX_N"), Mirror(CASES_PY, "CLIP_I64_MAX_N"),
                   Mirror(TIMING_PY, "CLIP_I64_MAX_N")),
          quotes=(Quote(START_MD, "np.clip("), Quote(PACKAGE_README))),
    Limit("ROUND_F64_MAX_N",
          mirrors=(Mirror(ROUTER_JS, "SHORT_LOOP_MAX_N"), Mirror(CASES_PY, "ROUND_F64_MAX_N"),
                   Mirror(TIMING_PY, "ROUND_F64_MAX_N")),
          quotes=(Quote(START_MD, "np.round("), Quote(DESIGN_MD, "np.round("), Quote(PACKAGE_README))),
    # The int64 sum's and the float64-to-float32 cast's limits differ by
    # architecture. The package README quotes only ARM64's.
    *(Limit("SUM_I64_MAX_N", machines=(machine,),
            mirrors=(Mirror(ROUTER_JS, f"SUM_I64_MAX_N.{key}"), Mirror(HOOKS_PY, "SUM_I64_MAX_N")),
            quotes=(Quote(START_MD, "np.sum(x)"), *((Quote(PACKAGE_README),) if machine == ARM64 else ())))
      for machine, key in ((ARM64, "arm"), (X86_64, "x86"))),
    *(Limit("CAST_F64_F32_MAX_N", machines=(machine,),
            mirrors=(Mirror(ROUTER_JS, f"CAST_F64_F32_MAX_N.{key}"), Mirror(HOOKS_PY, "CAST_F64_F32_MAX_N")),
            quotes=(Quote(START_MD, "x.astype(np.float32)"), Quote(DESIGN_MD, "x.astype(np.float32)"),
                    *((Quote(PACKAGE_README),) if machine == ARM64 else ())))
      for machine, key in ((ARM64, "arm"), (X86_64, "x86"))),
    Limit("CAST_I16_I64_MAX_N",
          mirrors=(Mirror(ROUTER_JS, "CAST_I16_I64_MAX_N"), Mirror(HOOKS_PY, "CAST_I16_I64_MAX_N")),
          quotes=(Quote(START_MD, "x.astype(np.int64)"), Quote(DESIGN_MD, "x.astype(np.float32)"),
                  Quote(PACKAGE_README))),
    Limit("BINCOUNT_FREE_BINS", mirrors=(Mirror(CASES_PY, "BINCOUNT_FREE_BINS"),),
          quotes=(Quote(START_MD, "np.bincount("),)),
    Limit("UNIQUE_RADIX_MIN_N", mirrors=(Mirror(ROUTER_JS, "UNIQUE_RADIX_MIN_N"), Mirror(CASES_PY, "UNIQUE_RADIX_MIN_N"),
                                         Mirror(TIMING_PY, "UNIQUE_RADIX_MIN_N")),
          quotes=(Quote(START_MD, "np.unique("), Quote(DESIGN_MD, "`unique`"))),
    Limit("UNIQUE_RADIX_SAMPLE", mirrors=(Mirror(ROUTER_JS, "UNIQUE_RADIX_SAMPLE"), Mirror(CASES_PY, "UNIQUE_RADIX_SAMPLE"))),
    Limit("UNIQUE_RADIX_MIN_DISTINCT", mirrors=(Mirror(ROUTER_JS, "UNIQUE_RADIX_MIN_DISTINCT"),
                                                Mirror(CASES_PY, "UNIQUE_RADIX_MIN_DISTINCT"))),
    # The sorts' bounds differ by architecture: 128 on ARM64, measured on a
    # pool of arrays (docs/pool-timing-design.md), 256 on x86-64. cases.py and
    # timing.py import them from hooks.py, which is checked as each machine.
    *_by_machine("ARGSORT_MIN_N", "ARGSORT_MIN_N", "ARGSORT_MIN_N",
                 quotes=(Quote(START_MD, "np.argsort(x, kind"), Quote(DESIGN_MD, "`argsort`, stable"),
                         Quote(PACKAGE_README))),
    # The default kind's own bound. start.md's row for it says "as for the
    # stable argsort" and quotes no number of its own.
    *_by_machine("ARGSORT_DEFAULT_MIN_N", "ARGSORT_DEFAULT_MIN_N", "ARGSORT_DEFAULT_MIN_N",
                 quotes=(Quote(DESIGN_MD, "`argsort`, stable"), Quote(PACKAGE_README))),
    # The size from which the default kind takes an array nearly in order
    # whose stray elements belong far from where they are; x86-64 never does.
    Limit("ARGSORT_DEFAULT_SPREAD_MIN_N", machines=(ARM64,),
          mirrors=(Mirror(ROUTER_JS, "ARGSORT_DEFAULT_SPREAD_MIN_N"),
                   Mirror(HOOKS_PY, "ARGSORT_DEFAULT_SPREAD_MIN_N"),
                   Mirror(CASES_PY, "_ARM64_ARGSORT_SPREAD_MIN_N")),
          quotes=(Quote(START_MD, "np.argsort(x)"), Quote(PACKAGE_README))),
    # Not a bound on the call but the size of the sample the default kind's
    # test for ties looks at. The figure states it and the cases are built
    # around it, so it is checked like a limit.
    Limit("HK_TIE_SAMPLE",
          mirrors=(Mirror(ROUTER_JS, "TIE_SAMPLE"), Mirror(CASES_PY, "ARGSORT_TIE_SAMPLE"))),
    *_by_machine("HK_SORT_STABLE_MIN_N", "SORT_STABLE_MIN_N", "SORT_STABLE_MIN_N",
                 quotes=(Quote(START_MD, "np.sort(x, kind"), Quote(DESIGN_MD, "np.sort(x, kind"))),
    *_by_machine("LEXSORT_MIN_N", "LEXSORT_MIN_N", "LEXSORT_MIN_N",
                 quotes=(Quote(START_MD, "np.lexsort("), Quote(DESIGN_MD, "np.lexsort("))),
    # The most elements np.median sorts on the stack; above it, the selection.
    Limit("MEDIAN_F64_SORT_MAX_N", mirrors=(Mirror(CASES_PY, "MEDIAN_F64_SORT_MAX_N"),)),
    Limit("SORT_ROWS_MAX_COLS", mirrors=(Mirror(ROUTER_JS, "SORT_ROWS_MAX_COLS"),),
          quotes=(Quote(START_MD, "np.sort(m, axis=1)"), Quote(DESIGN_MD, "np.sort(m, axis=1)"),
                  Quote(PACKAGE_README))),
    Limit("INPLACE_MIN_N_F64",
          mirrors=(Mirror(ROUTER_JS, "INPLACE_MIN_N.float64"), Mirror(HOOKS_PY, "PROBE_INPLACE_N[float64]"),
                   Mirror(CASES_PY, "INPLACE_MIN_N[f64]"), Mirror(TIMING_PY, "INPLACE_MIN_N_F64")),
          quotes=(Quote(START_MD, "w -= b"), Quote(START_MD, "w *= b"), Quote(PACKAGE_README))),
    Limit("INPLACE_MIN_N_F32",
          mirrors=(Mirror(ROUTER_JS, "INPLACE_MIN_N.float32"), Mirror(HOOKS_PY, "PROBE_INPLACE_N[float32]"),
                   Mirror(CASES_PY, "INPLACE_MIN_N[f32]"), Mirror(TIMING_PY, "INPLACE_MIN_N_F32")),
          quotes=(Quote(START_MD, "w -= b"), Quote(PACKAGE_README))),
    # The run lengths an x86-64 reduceat leaves to NumPy; ARM64 takes every run length.
    Limit("REDUCEAT_ANY_RUN_MAX_N", machines=(X86_64,),
          mirrors=(Mirror(ROUTER_JS, "REDUCEAT_ANY_RUN_MAX_N"), Mirror(HOOKS_PY, "REDUCEAT_ANY_RUN_MAX_N"),
                   Mirror(CASES_PY, "_X86_64_ANY_RUN_MAX_N")),
          quotes=(Quote(START_MD, "np.fmax.reduceat("), Quote(PACKAGE_README))),
    Limit("REDUCEAT_MAX_MEAN_RUN", machines=(X86_64,),
          mirrors=(Mirror(ROUTER_JS, "REDUCEAT_MAX_MEAN_RUN"), Mirror(HOOKS_PY, "REDUCEAT_MAX_MEAN_RUN"),
                   Mirror(CASES_PY, "_X86_64_MAX_MEAN_RUN")),
          quotes=(Quote(START_MD, "np.fmax.reduceat("), Quote(PACKAGE_README))),
    # The searches answered by counting differ by architecture: each
    # architecture's hooks.py holds its own, and the documents quote ARM64's.
    *(Limit(f"SEARCH_EDGES_MAX_{suffix}", machines=(machine,), mirrors=(Mirror(HOOKS_PY, f"SEARCH_EDGES_MAX_{suffix}"),),
            quotes=(Quote(PACKAGE_README),) if machine == ARM64 else ())
      for suffix in ("F64", "F32", "I64") for machine in MACHINES),
    Limit("HK_NOGIL_MIN_N", mirrors=(Mirror(CASES_PY, "NOGIL_MIN_N"),)),
    Limit("ARGEXT_ROWS_KERNEL_COLS_F64", mirrors=(Mirror(CASES_PY, "ARGEXT_ROWS_KERNEL_COLS[f64]"),)),
    Limit("ARGEXT_ROWS_KERNEL_COLS_F32", mirrors=(Mirror(CASES_PY, "ARGEXT_ROWS_KERNEL_COLS[f32]"),)),
    Limit("HK_FFT_MAX_N", mirrors=(Mirror(ROUTER_JS, "FFT_MAX_N"),),
          quotes=(Quote(START_MD, "np.fft.fft("), Quote(DESIGN_MD, "np.fft.fft"),
                  Quote(PACKAGE_README))),
    Limit("HK_FFT_COLS_MAX_ROWS", mirrors=(Mirror(ROUTER_JS, "FFT_COLS_MAX_ROWS"),),
          quotes=(Quote(START_MD, "np.fft.fft("), Quote(DESIGN_MD, "np.fft.fft"),
                  Quote(PACKAGE_README))),
    Limit("HK_FFT_RFFT_MIN_N", mirrors=(Mirror(ROUTER_JS, "FFT_RFFT_MIN_N"),),
          quotes=(Quote(START_MD, "np.fft.fft("), Quote(PACKAGE_README))),
    Limit("POW_INT_MAX_ABS_K",
          mirrors=(Mirror(ROUTER_JS, "POW_INT_MAX_ABS_K"), Mirror(HOOKS_PY, "POW_INT_MAX_ABS_K")),
          quotes=(Quote(START_MD, "np.power("), Quote(DESIGN_MD, "np.power("), Quote(PACKAGE_README))),
    Limit("STANDARD_NORMAL_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "STANDARD_NORMAL_MIN_N"), Mirror(HOOKS_PY, "STANDARD_NORMAL_MIN_N"),
                   Mirror(CASES_PY, "STANDARD_NORMAL_MIN_N"), Mirror(TIMING_PY, "STANDARD_NORMAL_MIN_N")),
          quotes=(Quote(START_MD, "rng.standard_normal("),)),
    Limit("NORMAL_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "NORMAL_MIN_N"), Mirror(HOOKS_PY, "NORMAL_MIN_N"),
                   Mirror(CASES_PY, "NORMAL_MIN_N"), Mirror(TIMING_PY, "NORMAL_MIN_N")),
          quotes=(Quote(START_MD, "rng.normal("),)),
    Limit("UNIFORM_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "UNIFORM_MIN_N"), Mirror(HOOKS_PY, "UNIFORM_MIN_N"),
                   Mirror(CASES_PY, "UNIFORM_MIN_N"), Mirror(TIMING_PY, "UNIFORM_MIN_N")),
          quotes=(Quote(START_MD, "rng.uniform("),)),
    Limit("STANDARD_EXPONENTIAL_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "STANDARD_EXPONENTIAL_MIN_N"), Mirror(HOOKS_PY, "STANDARD_EXPONENTIAL_MIN_N"),
                   Mirror(CASES_PY, "STANDARD_EXPONENTIAL_MIN_N"), Mirror(TIMING_PY, "STANDARD_EXPONENTIAL_MIN_N")),
          quotes=(Quote(START_MD, "rng.standard_exponential("),)),
    Limit("EXPONENTIAL_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "EXPONENTIAL_MIN_N"), Mirror(HOOKS_PY, "EXPONENTIAL_MIN_N"),
                   Mirror(CASES_PY, "EXPONENTIAL_MIN_N"), Mirror(TIMING_PY, "EXPONENTIAL_MIN_N")),
          quotes=(Quote(START_MD, "rng.exponential("),)),
    Limit("INTEGERS_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "INTEGERS_MIN_N"), Mirror(CASES_PY, "INTEGERS_MIN_N")),
          quotes=(Quote(START_MD, "rng.integers("),)),
    Limit("RANDOM_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "RANDOM_MIN_N"), Mirror(HOOKS_PY, "RANDOM_MIN_N"),
                   Mirror(CASES_PY, "RANDOM_MIN_N"), Mirror(TIMING_PY, "RANDOM_MIN_N")),
          quotes=(Quote(START_MD, "rng.random("),)),
    Limit("LEGACY_RANDOM_SAMPLE_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "LEGACY_RANDOM_SAMPLE_MIN_N"), Mirror(HOOKS_PY, "LEGACY_RANDOM_SAMPLE_MIN_N"),
                   Mirror(CASES_PY, "LEGACY_RANDOM_SAMPLE_MIN_N"), Mirror(TIMING_PY, "LEGACY_RANDOM_SAMPLE_MIN_N")),
          quotes=(Quote(START_MD, "np.random.rand("),)),
    Limit("LEGACY_STANDARD_NORMAL_MIN_N",
          mirrors=(Mirror(ROUTER_JS, "LEGACY_STANDARD_NORMAL_MIN_N"), Mirror(HOOKS_PY, "LEGACY_STANDARD_NORMAL_MIN_N"),
                   Mirror(CASES_PY, "LEGACY_STANDARD_NORMAL_MIN_N"),
                   Mirror(TIMING_PY, "LEGACY_STANDARD_NORMAL_MIN_N")),
          quotes=(Quote(START_MD, "np.random.randn("),)),
    Limit("HK_PAR_MIN_RANDOM", mirrors=(Mirror(CASES_PY, "RANDOM_PAR_MIN_WORDS"),),
          quotes=(Quote(START_MD, "rng.random("), Quote(START_MD, "rng.uniform("))),
)

# What the check compares, copy by copy, as its report lists it.
CHECKED: tuple[tuple[str, str], ...] = (
    (f"{BINDING_H}, {MODULE_C}", "kernel and operation names against each other and KERNELS; hook names against HOOKS"),
    (HOOKS_PY, "its mirrors of the binding's limits"),
    (f"{CASES_PY}, {TIMING_PY}", "their copies of the binding's limits"),
    (ROUTER_JS, "kernel names, element types per operation, C_KERNELS, limit constants"),
    (DESIGN_MD, "kernel names and the Kernels counts of \"Which hook serves which kernel\", limits"),
    (START_MD, "a row and its element types for every kernel, limits"),
    (PACKAGE_README, "a mention of every call a kernel serves, limits"),
)

# Numeric constants of router.js that are not a limit of the binding, so no
# Limit lists them: the array sizes the reader chooses between, and the
# bytes of an element of each type the in-place loops take.
ROUTER_NOT_LIMITS = ("SIZES", "INPLACE_BYTES")


# ---------------------------------------------------------------- reading


def _read(root: Path, path: str) -> str:
    """Read a file of the repository.

    Args:
        root: The repository's root.
        path: The file, relative to the root.

    Returns:
        Its text.
    """
    return (root / path).read_text(encoding="utf-8")


def load_hooks(root: Path, machine: str) -> ModuleType:
    """Execute hooks.py as it runs on one architecture.

    hooks.py decides by `platform.machine()` which kernels and limits apply,
    so it is executed with that function answering `machine`. It is loaded
    from its file under a module name of its own, so neither the package nor
    its binding is imported.

    Args:
        root: The repository's root.
        machine: ARM64 or X86_64.

    Returns:
        The module.
    """
    name = f"_hotkernels_hooks_{machine}"
    spec = importlib.util.spec_from_file_location(name, root / HOOKS_PY)
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the defining module up in sys.modules.
    sys.modules[name] = module
    try:
        with mock.patch("platform.machine", return_value=machine):
            spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


def load_kernels(modules: dict[str, ModuleType]) -> dict[str, Kernel]:
    """Merge `KERNELS` of hooks.py as each architecture sees it.

    Args:
        modules: hooks.py, executed as each architecture.

    Returns:
        Kernel name -> its row, in the order of `KERNELS`.
    """
    rows = {machine: {info.name: info for info in module.KERNELS} for machine, module in modules.items()}
    first = rows[MACHINES[0]]
    return {
        name: Kernel(name, info.numpy_call, info.elements, info.operation, info.builtin, info.served_by,
                     {machine: rows[machine][name].hooks if name in rows[machine] else () for machine in MACHINES},
                     frozenset(machine for machine in MACHINES
                               if name not in rows[machine] or rows[machine][name].unbound_reason is not None),
                     {machine: bool(rows[machine][name].declines) if name in rows[machine] else False
                      for machine in MACHINES},
                     {machine: bool(rows[machine][name].alias) if name in rows[machine] else False
                      for machine in MACHINES})
        for name, info in first.items()
    }


def _strip_c_comments(text: str) -> str:
    """Remove the comments of C source, keeping its line breaks.

    Args:
        text: C source.

    Returns:
        The source with each comment blanked, lines where they were.
    """
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _arch_of(condition: str) -> str | None:
    """The architecture a preprocessor condition selects, or None for any other condition.

    Args:
        condition: The text after `#if`.

    Returns:
        ARM64 or X86_64 for exactly `defined(__aarch64__)` or `defined(__x86_64__)`.
    """
    match = re.fullmatch(r"\s*defined\s*\(\s*(\w+)\s*\)\s*", condition)
    return C_ARCH_MACROS.get(match.group(1)) if match else None


def c_defines(root: Path) -> dict[str, list[tuple[str, frozenset[str], str, int]]]:
    """Read every `#define NAME value` of the binding's C.

    Tracks `#if defined(__aarch64__)` and `#if defined(__x86_64__)` and their
    `#else`, so that a define under one of them is known to hold on that
    architecture only. Any other condition holds on both, as far as this
    reading is concerned.

    Args:
        root: The repository's root.

    Returns:
        Macro name -> each definition: its value text, the architectures it
        holds on, its file and its line.
    """
    defines: dict[str, list[tuple[str, frozenset[str], str, int]]] = {}
    for path in sorted((root / BINDING).glob("*.[ch]")):
        relative = str(path.relative_to(root))
        # One entry per open #if: the architectures its current branch holds on.
        stack: list[frozenset[str]] = []
        for number, line in enumerate(_strip_c_comments(path.read_text(encoding="utf-8")).splitlines(), 1):
            directive = re.match(r"\s*#\s*(\w+)\s*(.*)", line)
            if not directive:
                continue
            word, rest = directive.groups()
            if word == "if":
                arch = _arch_of(rest)
                stack.append(frozenset({arch}) if arch else frozenset(MACHINES))
            elif word in ("ifdef", "ifndef"):
                stack.append(frozenset(MACHINES))
            elif word == "else" and stack:
                # The other architecture, for a branch that selected one.
                stack[-1] = frozenset(MACHINES) - stack[-1] or frozenset(MACHINES)
            elif word == "elif" and stack:
                stack[-1] = frozenset(MACHINES)
            elif word == "endif" and stack:
                stack.pop()
            elif word == "define":
                match = re.match(r"(\w+)\s+(.+?)\s*$", rest)
                if match:
                    holds = frozenset(MACHINES).intersection(*stack) if stack else frozenset(MACHINES)
                    defines.setdefault(match.group(1), []).append((match.group(2), holds, relative, number))
    return defines


def c_value(text: str) -> int | None:
    """Evaluate the value of a numeric `#define`.

    Args:
        text: The value as written, such as `4096` or `((size_t)2 << 20)`.

    Returns:
        The number, or None for a value that is not plain integer arithmetic.
    """
    text = re.sub(r"\(\s*(?:size_t|int|unsigned|long|int64_t|uint64_t|npy_intp)\s*\)", "", text)
    text = re.sub(r"(\d+)[uUlL]+\b", r"\1", text)
    if not re.fullmatch(r"(?:\d+|\s+|[()+\-*/]|<<|>>)+", text):
        return None
    try:
        return int(eval(text, {"__builtins__": {}}))  # noqa: S307 - digits and operators only, checked above
    except (SyntaxError, ZeroDivisionError):
        return None


def c_list(text: str, start: str) -> list[str]:
    """Read the comma-separated items of a C initializer or enum body.

    Args:
        text: C source.
        start: Text that ends just before the opening brace, such as
            `typedef enum`. The first match is read.

    Returns:
        The items, comments removed, in order.
    """
    body = _strip_c_comments(text)
    begin = body.index("{", body.index(start)) + 1
    end = body.index("}", begin)
    return [item.strip() for item in body[begin:end].split(",") if item.strip()]


def python_constants(root: Path, path: str) -> dict[str, tuple[object, int]]:
    """Read the module-level constants of a Python file without importing it.

    Args:
        root: The repository's root.
        path: The file, relative to the root.

    Returns:
        Name -> (value, line) for every module-level assignment of one name
        whose value is a literal.
    """
    constants: dict[str, tuple[object, int]] = {}
    for node in ast.parse(_read(root, path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = (ast.literal_eval(node.value), node.lineno)
            except ValueError:
                continue
    return constants


def router_constants(text: str) -> dict[str, tuple[object, int]]:
    """Read the numeric top-level constants of router.js.

    Args:
        text: The file.

    Returns:
        Name -> (value, line): a number, or a dict of numbers for an object
        such as `{ float64: 131072, float32: 65536 }`.
    """
    constants: dict[str, tuple[object, int]] = {}
    for number, line in enumerate(text.splitlines(), 1):
        match = re.match(r"const ([A-Z][A-Z0-9_]*) = (.+);\s*$", line)
        if not match:
            continue
        name, value = match.groups()
        if re.fullmatch(r"\d+", value):
            constants[name] = (int(value), number)
        elif re.fullmatch(r"\{\s*(\w+:\s*\d+\s*,?\s*)+\}", value):
            constants[name] = ({key: int(n) for key, n in re.findall(r"(\w+):\s*(\d+)", value)}, number)
    return constants


def _line_of(text: str, offset: int) -> int:
    """The line of a character offset into a text.

    Args:
        text: The text.
        offset: A character offset into it.

    Returns:
        The line the offset is on, counted from 1.
    """
    return text.count("\n", 0, offset) + 1


def markdown_section(text: str, heading: str) -> tuple[str, int]:
    """Cut one section out of a Markdown document.

    Args:
        text: The document.
        heading: The section's heading line, such as `## What gets faster`.

    Returns:
        The section, from its heading to the next heading of the same or a
        higher level, and the line its heading is on.
    """
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    after = re.search(rf"^#{{1,{level}}} ", text[start + len(heading):], flags=re.M)
    end = start + len(heading) + after.start() if after else len(text)
    return text[start:end], _line_of(text, start)


def markdown_table(section: str, first_line: int) -> list[tuple[int, list[str]]]:
    """Read the first table of a Markdown section.

    Args:
        section: The section's text.
        first_line: The line of the document the section starts on.

    Returns:
        Each body row's line in the document and its cells, header and
        separator left out. A `|` inside backticks is kept inside its cell.
    """
    rows = []
    lines = section.splitlines()
    begin = next(i for i, line in enumerate(lines) if TABLE_RULE.match(line.strip()))
    for index in range(begin + 1, len(lines)):
        line = lines[index].strip()
        if not line.startswith("|"):
            break
        # Split on the pipes outside backticks.
        cells = [cell.strip() for cell in re.split(r"\|(?=(?:[^`]*`[^`]*`)*[^`]*$)", line.strip("|"))]
        rows.append((first_line + index, cells))
    return rows


# ---------------------------------------------------------------- spellings


def call_patterns(kernel: Kernel, compare_operators: dict[str, str]) -> list[re.Pattern]:
    """How a document may name a call a kernel serves.

    Derived from the kernel's hooks and its NumPy call in hooks.py: a function
    hook `function.bincount` is written `np.bincount`, a method hook
    `method.cumsum` `.cumsum`, an inner-loop hook of a comparison its
    operator, a call such as `x += y` its operator between spaces.

    Args:
        kernel: The kernel.
        compare_operators: hooks.py's ufunc name -> operator of the comparisons.

    Returns:
        Patterns; a document names the call when one of them matches.
    """
    patterns = set()
    for hook in {hook for hooks in kernel.hooks.values() for hook in hooks}:
        # A hook's name is its kind, the hooked name, and for some an element type: loop.clip.f32.
        kind, _, rest = hook.partition(".")
        name = rest.split(".")[0]
        if hook == LANE_HOOK:
            patterns.add(LANE_PATTERN)
        elif kind == "function":
            patterns.add(rf"np\.{re.escape(name)}\b")
        elif kind in ("method", "ufunc"):
            patterns.add(rf"\.{re.escape(name)}\b")
        elif kind == "bottleneck":
            patterns.add(rf"\b{re.escape(name)}\b")
        elif kind == "random":
            patterns.add(rf"rng\.{re.escape(name)}\b")
        elif kind == "scipy":
            patterns.add(rf"scipy\.special\.{re.escape(name)}\b")
        elif kind == "loop":
            patterns.add(rf"np\.{re.escape(name)}\b")
            if name in compare_operators:
                patterns.add(rf"(?<![<>=!]){re.escape(compare_operators[name])}(?![<>=])")
    for part in kernel.numpy_call.split(","):
        part = part.strip()
        operator = re.fullmatch(r"\w+ (\S+) \w+", part)
        function = re.match(r"np\.(\w+)", part)
        scipy_fn = re.match(r"scipy\.special\.(\w+)", part)
        if operator:
            patterns.add(rf" {re.escape(operator.group(1))} ")
        elif function:
            patterns.add(rf"np\.{re.escape(function.group(1))}\b")
        elif scipy_fn:
            patterns.add(rf"scipy\.special\.{re.escape(scipy_fn.group(1))}\b")
        elif "[" in part:
            patterns.add(re.escape(part))
    return [re.compile(pattern) for pattern in sorted(patterns)]


def names_call(text: str, patterns: list[re.Pattern]) -> bool:
    """Whether a text names a call by any of its patterns.

    Args:
        text: The text.
        patterns: From `call_patterns`.

    Returns:
        True when one pattern matches.
    """
    return any(pattern.search(text) for pattern in patterns)


def _has_dtype(text: str, dtype: str) -> bool:
    """Whether a text names an element type as a word of its own (`int64`, not `uint64`).

    An integer type is also named by the word "integer", as in "every
    integer type" or "integer arrays".

    Args:
        text: The text.
        dtype: A NumPy type name.

    Returns:
        True when the text names it.
    """
    if re.search(rf"(?<![\w.]){re.escape(dtype)}(?!\w)", text):
        return True
    return re.match(r"u?int", dtype) is not None and re.search(r"\bintegers?\b", text) is not None


def _formats(value: int) -> list[str]:
    """The ways a document may write a number.

    Args:
        value: The number.

    Returns:
        It with thousands separators and without, the longer first.
    """
    return sorted({f"{value:,}", str(value)}, key=len, reverse=True)


def _quotes_number(text: str, value: int) -> bool:
    """Whether a text holds a number as a number of its own, not part of a longer one.

    Args:
        text: The text.
        value: The number, found written either way `_formats` gives.

    Returns:
        True when it is there.
    """
    return any(re.search(rf"(?<![\d,.]){re.escape(form)}(?![\d]|,\d)", text) for form in _formats(value))


# ---------------------------------------------------------------- checks


def check_names(root: Path, kernels: dict[str, Kernel], modules: dict[str, ModuleType]) -> list[Drift]:
    """Compare the binding's name lists with each other, with hooks.py and with `kernels/`.

    - `hk_kernel` in binding.h and `hk_kernel_names` in module.c: the same
      length, and each enum entry is its name in capitals behind `HK_`.
    - `hk_operation` and `hk_operation_names`, the same way.
    - `hk_kernel_names` and the names of `KERNELS` in hooks.py: the same set.
    - Every operation of `hk_operation_names` is the operation of some row of `KERNELS`. (A row's operation
      need not be there: the binding does not count the calls some loops leave to NumPy.)
    - The hook names in the C hook tables and the names of `HOOKS` on either architecture: the same set,
      and every hook a row of `KERNELS` names is one of them.
    - Every kernel of its own in `KERNELS` has a directory under `kernels/`.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.
        modules: hooks.py, as each architecture.

    Returns:
        The drifts found.
    """
    drifts = []
    header, module_c = _read(root, BINDING_H), _read(root, MODULE_C)
    for enum_end, names_start, prefix in (("} hk_kernel;", "hk_kernel_names[HK_KERNEL_COUNT]", "HK_"),
                                          ("} hk_operation;", "hk_operation_names[HK_OPERATION_COUNT]", "HK_OP_")):
        # The enum is the last one opened before its closing line.
        body = header[:header.index(enum_end) + 1]
        body = body[body.rindex("typedef enum"):]
        enum = [item for item in c_list(body, "typedef enum") if not item.endswith("_COUNT")]
        names = [item.strip('"') for item in c_list(module_c, names_start)]
        if len(enum) != len(names):
            drifts.append(Drift(MODULE_C, None, f"{names_start.split('[')[0]} has {len(names)} names and the enum in "
                                f"{BINDING_H} {len(enum)} entries: they must be the same, in the same order"))
        for position, (entry, name) in enumerate(zip(enum, names)):
            if _identifier(entry.removeprefix(prefix)) != _identifier(name):
                drifts.append(Drift(MODULE_C, None, f"entry {position} of {names_start.split('[')[0]} is \"{name}\" "
                                    f"and of the enum in {BINDING_H} {entry}: the two lists must be in the same order, "
                                    f"each enum entry the name in capitals"))
                break
    kernel_names = [item.strip('"') for item in c_list(module_c, "hk_kernel_names[HK_KERNEL_COUNT]")]
    operation_names = [item.strip('"') for item in c_list(module_c, "hk_operation_names[HK_OPERATION_COUNT]")]
    for name in sorted(set(kernel_names) - set(kernels)):
        drifts.append(Drift(HOOKS_PY, None, f"the binding counts \"{name}\" (hk_kernel_names in {MODULE_C}) and "
                            f"KERNELS has no row for it"))
    for name in sorted(set(kernels) - set(kernel_names)):
        drifts.append(Drift(MODULE_C, None, f"KERNELS in {HOOKS_PY} has \"{name}\" and hk_kernel_names does not"))
    used = {kernel.operation for kernel in kernels.values()}
    for name in sorted(set(operation_names) - used):
        drifts.append(Drift(HOOKS_PY, None, f"hk_operation_names in {MODULE_C} has \"{name}\" and no row of "
                            f"KERNELS has that operation"))
    c_hooks = set()
    for path in sorted((root / BINDING).glob("hook_*.c")):
        c_hooks.update(re.findall(r'\{\s*"([a-z_]+\.[a-z0-9_.]+)"\s*,\s*\w+_apply\b', path.read_text(encoding="utf-8")))
    py_hooks = {hook.name for module in modules.values() for hook in module.HOOKS}
    for name in sorted(c_hooks - py_hooks):
        drifts.append(Drift(HOOKS_PY, None, f"the binding has the hook \"{name}\" and HOOKS has no entry for it"))
    for name in sorted(py_hooks - c_hooks):
        drifts.append(Drift(HOOKS_PY, None, f"HOOKS has \"{name}\" and no hook table of {BINDING} does"))
    for kernel in kernels.values():
        for hook in sorted({hook for hooks in kernel.hooks.values() for hook in hooks} - c_hooks):
            drifts.append(Drift(HOOKS_PY, None, f"KERNELS gives {kernel.name} the hook \"{hook}\", which the "
                                f"binding does not have"))
        if kernel.own_kernel and not (root / KERNELS_DIR / kernel.name).is_dir():
            drifts.append(Drift(HOOKS_PY, None, f"KERNELS has {kernel.name} as a kernel of its own and "
                                f"{KERNELS_DIR}/{kernel.name} does not exist: a loop of the binding is "
                                f"builtin=True, another row's kernel served_by"))
    return drifts


def _identifier(name: str) -> str:
    """A name with case and punctuation removed, so that `HK_OP_BN_NANMEAN` and `bn.nanmean` compare equal.

    Args:
        name: A C identifier or a counter's name.

    Returns:
        Its letters and digits, in lower case.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _limit_values(defines: dict, limit: Limit) -> tuple[dict[str, int], list[Drift]]:
    """The value of a limit on each architecture its copies hold.

    Args:
        defines: From `c_defines`.
        limit: The limit.

    Returns:
        Architecture -> value, and the drifts found reading it: a macro that
        is missing, not a number, or different on two architectures whose
        copies must agree.
    """
    values, drifts = {}, []
    for machine in limit.machines:
        found = {c_value(text) for text, holds, _, _ in defines.get(limit.macro, []) if machine in holds}
        if len(found) != 1 or None in found:
            drifts.append(Drift(BINDING, None, f"{limit.macro} has no single numeric #define for {machine} in "
                                f"the binding (found {sorted(map(str, found)) or 'none'}): update LIMITS in "
                                f"delivery/copies.py if the limit was renamed or removed"))
            continue
        values[machine] = found.pop()
    if len(limit.machines) > 1 and len(set(values.values())) > 1:
        drifts.append(Drift(BINDING, None, f"{limit.macro} differs by architecture ({values}) and LIMITS in "
                            f"delivery/copies.py says its copies hold one value: give it machines=(...)"))
    return values, drifts


def _mirror_value(constants: dict[str, tuple[object, int]], name: str) -> tuple[object, int] | None:
    """Look up a mirror's constant, or one entry of a constant dict.

    Args:
        constants: Name -> (value, line), from `python_constants`, `router_constants` or a module.
        name: NAME, NAME[key] or NAME.key.

    Returns:
        (value, line), or None when there is no such constant or entry. A
        dict's key matches by its own text or, for a NumPy type, its name.
    """
    match = re.fullmatch(r"(\w+)(?:\[(\w+)\]|\.(\w+))?", name)
    base, key = match.group(1), match.group(2) or match.group(3)
    if base not in constants:
        return None
    value, line = constants[base]
    if key is None:
        return value, line
    for entry, item in (value.items() if isinstance(value, dict) else ()):
        if key in (str(entry), getattr(entry, "__name__", None)):
            return item, line
    return None


def check_limits(root: Path, modules: dict[str, ModuleType]) -> list[Drift]:
    """Compare every copy of a limit in LIMITS with the binding's `#define`.

    A mirror must equal the value (divided by its `per`); a quote must find
    the number in its document: in a row of the table its section holds that
    names the call, or anywhere in the section. Every numeric constant of
    router.js must be a mirror of some limit, or listed in ROUTER_NOT_LIMITS.

    Args:
        root: The repository's root.
        modules: hooks.py, as each architecture.

    Returns:
        The drifts found.
    """
    drifts = []
    defines = c_defines(root)
    router = router_constants(_read(root, ROUTER_JS))
    python = {path: python_constants(root, path) for path in (CASES_PY, TIMING_PY)}
    hooks_constants = {machine: {name: (value, None) for name, value in vars(module).items()}
                       for machine, module in modules.items()}
    sections = _document_sections(root)
    mirrored_router = set(ROUTER_NOT_LIMITS)
    for limit in LIMITS:
        values, found = _limit_values(defines, limit)
        drifts += found
        for mirror in limit.mirrors:
            # hooks.py is read as each architecture; any other copy holds one
            # value, which _limit_values has found the same on each.
            machines = values if mirror.path == HOOKS_PY else dict(list(values.items())[:1])
            for machine, value in machines.items():
                if mirror.path == HOOKS_PY:
                    constants = hooks_constants[machine]
                elif mirror.path == ROUTER_JS:
                    constants = router
                    mirrored_router.add(mirror.name.split(".")[0])
                else:
                    constants = python[mirror.path]
                got = _mirror_value(constants, mirror.name)
                want = value // mirror.per
                if got is None:
                    drifts.append(Drift(mirror.path, None, f"{mirror.name}, a copy of {limit.macro}, is missing: "
                                        f"restore it, or update LIMITS in delivery/copies.py"))
                elif got[0] != want:
                    where = f" as {machine} sees it" if mirror.path == HOOKS_PY else ""
                    drifts.append(Drift(mirror.path, got[1], f"{mirror.name} is {got[0]}{where} and {limit.macro} "
                                        f"in the binding is {value}" + (f", {want} per element" if mirror.per > 1 else "")))
        value = values.get(ARM64, next(iter(values.values()), None))
        for quote in limit.quotes if value is not None else ():
            drifts += _check_quote(sections[quote.path], quote, limit.macro, value)
    for name, (_, line) in sorted(router.items()):
        if name not in mirrored_router:
            drifts.append(Drift(ROUTER_JS, line, f"the constant {name} is no limit LIMITS in delivery/copies.py "
                                f"knows: add a Limit naming the binding's #define it copies, or add it to "
                                f"ROUTER_NOT_LIMITS"))
    return drifts


def _document_sections(root: Path) -> dict[str, tuple[str, int]]:
    """The checked section of each document that quotes limits.

    Args:
        root: The repository's root.

    Returns:
        Document -> the section's text and the line its heading is on.
    """
    return {path: markdown_section(_read(root, path), heading)
            for path, heading in ((START_MD, START_SECTION), (DESIGN_MD, DESIGN_SECTION),
                                  (PACKAGE_README, README_SECTION))}


def _check_quote(section: tuple[str, int], quote: Quote, macro: str, value: int) -> list[Drift]:
    """Check that a document quotes a limit's value.

    Args:
        section: The document's checked section and its first line.
        quote: Where the number must be.
        macro: The limit's #define, for the message.
        value: The limit's value.

    Returns:
        A drift if the number is not there.
    """
    text, first_line = section
    if quote.row is None:
        if _quotes_number(text, value):
            return []
        return [Drift(quote.path, first_line, f"{macro} is {value:,} in the binding, and the section "
                      f"\"{text.splitlines()[0].lstrip('# ')}\" does not say {value:,} anywhere")]
    rows = [(line, cells) for line, cells in markdown_table(text, first_line) if quote.row in cells[0]]
    if not rows:
        return [Drift(quote.path, first_line, f"no row of the table names {quote.row!r} in its first column, "
                      f"where {macro} ({value:,}) is quoted: update LIMITS in delivery/copies.py if the row was renamed")]
    if any(_quotes_number(" | ".join(cells), value) for _, cells in rows):
        return []
    return [Drift(quote.path, rows[0][0], f"{macro} is {value:,} in the binding, and the row for {quote.row!r} "
                  f"does not say {value:,}")]


def check_router(root: Path, kernels: dict[str, Kernel]) -> list[Drift]:
    """Compare the data of router.js with `KERNELS`.

    - Every kernel it names (`kernel(...)`, `builtin(...)`, the `k`, `rows`
      and `compare` of an element type) is a row of `KERNELS`, and
      `builtin(...)` names exactly the loops of the binding.
    - For every operation the figure shows, it offers every element type a
      kernel of that operation takes: the figure shows a representative
      statement per call, but not fewer types than the binding takes.
    - `C_KERNELS` lists exactly the kernels that ship as C: a kernel of its
      own, installed on an architecture, with no `kernel.s` there.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.

    Returns:
        The drifts found.
    """
    drifts = []
    text = _read(root, ROUTER_JS)
    named: dict[str, int] = {}
    for match in re.finditer(r'\b(kernel|inexactKernel|builtin)\("([a-z0-9_]+)"', text):
        kind, name = match.groups()
        line = _line_of(text, match.start())
        named.setdefault(name, line)
        if name in kernels and (kind == "builtin") != kernels[name].builtin:
            drifts.append(Drift(ROUTER_JS, line, f"{name} is drawn as {'a loop of the binding' if kind == 'builtin' else 'a kernel'} "
                                f"and KERNELS has builtin={kernels[name].builtin}: use "
                                f"{'builtin' if kernels[name].builtin else 'kernel'}(\"{name}\")"))
    for match in re.finditer(r'\b(?:k|rows|compare): "([a-z0-9_]+)"', text):
        named.setdefault(match.group(1), _line_of(text, match.start()))
    for name, line in sorted(named.items(), key=lambda item: item[1]):
        if name not in kernels:
            drifts.append(Drift(ROUTER_JS, line, f"\"{name}\" is no row of KERNELS in {HOOKS_PY}"))
    shown = {kernels[name].operation for name in named if name in kernels}
    offered = {(kernels[name].operation, kernels[name].elements) for name in named if name in kernels}
    # A row counted apart, such as sort_stable_u64, is offered where the kernel that serves it is.
    offered |= {(kernel.operation, kernel.elements) for kernel in kernels.values() if kernel.served_by in named}
    for kernel in kernels.values():
        if (kernel.bound and kernel.operation in shown and kernel.elements in DTYPES
                and (kernel.operation, kernel.elements) not in offered):
            drifts.append(Drift(ROUTER_JS, None, f"the figure shows {kernel.operation} and offers no "
                                f"{kernel.elements} kernel for it: {kernel.name} ({kernel.numpy_call}) takes "
                                f"{kernel.elements}. Offer the type in the statement's types"))
    drifts += _check_c_kernels(root, text, kernels)
    return drifts


def _check_c_kernels(root: Path, text: str, kernels: dict[str, Kernel]) -> list[Drift]:
    """Compare router.js's `C_KERNELS` with the kernels that have no assembly on an architecture.

    Args:
        root: The repository's root.
        text: router.js.
        kernels: The rows of `KERNELS`.

    Returns:
        The drifts found.
    """
    match = re.search(r"const C_KERNELS = \{(.*?)\};", text, flags=re.S)
    if not match:
        return [Drift(ROUTER_JS, None, "C_KERNELS is missing")]
    listed = dict(re.findall(r"(\w+): \"([\w-]+)\"", match.group(1)))
    arch_dirs = {ARM64: "arm64", X86_64: "x86_64"}
    expected = {}
    for kernel in kernels.values():
        in_c = [machine for machine in MACHINES if kernel.own_kernel and kernel.bound_on(machine)
                and not (root / KERNELS_DIR / kernel.name / arch_dirs[machine] / "kernel.s").exists()]
        if in_c:
            expected[kernel.name] = "both" if len(in_c) == len(MACHINES) else {ARM64: "ARM64", X86_64: "x86-64"}[in_c[0]]
    line = _line_of(text, match.start())
    return [Drift(ROUTER_JS, line, f"C_KERNELS gives {name} {listed.get(name, 'nothing')}, and it ships as C on "
                  f"{expected.get(name, 'no architecture')}")
            for name in sorted(set(listed) | set(expected)) if listed.get(name) != expected.get(name)]


def check_start(root: Path, kernels: dict[str, Kernel], compare_operators: dict[str, str]) -> list[Drift]:
    """Compare the table of start.md's "What gets faster" with `KERNELS`.

    For every kernel a hook delivers, some row's first column names a call it
    serves (see `call_patterns`), and for a kernel of one NumPy element type,
    some such row's second column names that type.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.
        compare_operators: hooks.py's ufunc name -> operator of the comparisons.

    Returns:
        The drifts found.
    """
    drifts = []
    text, first_line = markdown_section(_read(root, START_MD), START_SECTION)
    rows = markdown_table(text, first_line)
    for kernel in kernels.values():
        if not kernel.bound:
            continue
        patterns = call_patterns(kernel, compare_operators)
        matching = [(line, cells) for line, cells in rows if names_call(cells[0], patterns)]
        if not matching:
            drifts.append(Drift(START_MD, first_line, f"no row of the table names a call {kernel.name} serves "
                                f"({kernel.numpy_call}, hooks {', '.join(_all_hooks(kernel))})"))
        elif kernel.elements in DTYPES and not any(_has_dtype(cells[1], kernel.elements) for _, cells in matching):
            drifts.append(Drift(START_MD, matching[0][0], f"{kernel.name} takes {kernel.numpy_call} on "
                                f"{kernel.elements}, and no row for that call lists {kernel.elements} in "
                                f"\"Element types\""))
    return drifts


def _all_hooks(kernel: Kernel) -> list[str]:
    """The hooks that deliver a kernel on either architecture.

    Args:
        kernel: The kernel.

    Returns:
        Their names, sorted.
    """
    return sorted({hook for hooks in kernel.hooks.values() for hook in hooks})


def check_readme(root: Path, kernels: dict[str, Kernel], compare_operators: dict[str, str]) -> list[Drift]:
    """Check that the package README's "What gets faster" names every call a kernel serves.

    The section is prose, so only the call is looked for, not its element types.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.
        compare_operators: hooks.py's ufunc name -> operator of the comparisons.

    Returns:
        The drifts found.
    """
    text, first_line = markdown_section(_read(root, PACKAGE_README), README_SECTION)
    return [Drift(PACKAGE_README, first_line, f"\"What gets faster\" names no call {kernel.name} serves "
                  f"({kernel.numpy_call}, hooks {', '.join(_all_hooks(kernel))})")
            for kernel in kernels.values() if kernel.bound and not names_call(text, call_patterns(kernel, compare_operators))]


def _row_kernels(cell: str, kernels: dict[str, Kernel]) -> set[str]:
    """The kernels whose operation or NumPy call the first cell of a hook-table row names.

    Each backticked call is reduced to its name (`np.where(mask, a, b)` to
    `where`, `np.fmax.reduceat(x, starts)` to `fmax.reduceat`, `np.fft.fft(x)` to
    `fft`); a name that starts with a dot continues the previous one's module
    (`bottleneck.nanmean`, `.nanstd`). A name matches a kernel whose operation
    it is (`bottleneck.` read as `bn.`) or whose NumPy call it is.

    Args:
        cell: The first cell.
        kernels: The rows of `KERNELS`.

    Returns:
        The names of the kernels it matches.
    """
    names, module = set(), ""
    for word in BACKTICKED.findall(cell):
        word = re.sub(r"\(.*$", "", word).strip()
        if word.startswith("."):
            word = module + word
        module = word.rsplit(".", 1)[0] if "." in word else ""
        names.update({word, word.removeprefix("np."), word.removeprefix("np.fft."),
                      word.removeprefix("scipy.special."), word.replace("bottleneck.", "bn.")})
    return {kernel.name for kernel in kernels.values() if kernel.operation in names or kernel.numpy_call in names}


def check_design(root: Path, kernels: dict[str, Kernel]) -> list[Drift]:
    """Compare the table "Which hook serves which kernel" of docs/delivery-design.md with `KERNELS`.

    - Every kernel name the table writes in backticks is a row of `KERNELS`.
    - A row whose "Kernels" column starts with a number counts the kernels of
      its own that the first column's calls reach on ARM64 (see `_row_kernels`).
    - Every kernel a hook delivers is named in the table or counted by such a row.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.

    Returns:
        The drifts found.
    """
    drifts = []
    text, first_line = markdown_section(_read(root, DESIGN_MD), DESIGN_SECTION)
    accounted = set()
    for line, cells in markdown_table(text, first_line):
        for word in BACKTICKED.findall(" | ".join(cells)):
            if word in kernels or KERNEL_NAME.match(word):
                if word in kernels:
                    accounted.add(word)
                elif not (root / KERNELS_DIR / word).is_dir():
                    drifts.append(Drift(DESIGN_MD, line, f"`{word}` is no kernel: not a row of KERNELS in "
                                        f"{HOOKS_PY} and not under {KERNELS_DIR}/"))
        count = re.match(r"(\d+)\b", cells[1])
        if not count:
            continue
        reached = _row_kernels(cells[0], kernels)
        counted = sorted(name for name in reached if kernels[name].own_kernel and kernels[name].bound_on(TABLE_COUNTS))
        accounted.update(reached)
        if int(count.group(1)) != len(counted):
            drifts.append(Drift(DESIGN_MD, line, f"the row for {cells[0][:60]} counts {count.group(1)} kernels, and "
                                f"KERNELS has {len(counted)} for those calls on {TABLE_COUNTS}: "
                                f"{', '.join(counted) or 'none'}"))
    for kernel in kernels.values():
        if kernel.bound and kernel.name not in accounted:
            drifts.append(Drift(DESIGN_MD, first_line, f"{kernel.name} ({kernel.numpy_call}) is neither named in the "
                                f"table nor counted by a row whose first column names its operation, "
                                f"\"{kernel.operation}\", or its call"))
    return drifts


def check_specs(root: Path, kernels: dict[str, Kernel]) -> list[Drift]:
    """Compare each kernel's `declines` and `alias` spec capabilities with hooks.py and the binding's #defines.

    Args:
        root: The repository's root.
        kernels: The rows of `KERNELS`.

    Returns:
        One drift per disagreement between `kernels/<name>/spec.py`, `hooks.py`,
        and the binding's `#define HK_<NAME>_ALIAS` / `HK_KERNEL_DECLINED`.
    """
    drifts = []
    defines = c_defines(root)
    for kernel in kernels.values():
        if not (kernel.own_kernel and kernel.bound):
            continue
        spec_dir = root / KERNELS_DIR / kernel.name
        if not (spec_dir / "spec.py").exists():
            continue
        spec = load_spec(spec_dir)
        spec_declines = spec.declines is not None
        for machine in MACHINES:
            if kernel.declines[machine] != spec_declines:
                drifts.append(Drift(HOOKS_PY, None, f"{kernel.name} has declines={kernel.declines[machine]} as "
                                    f"{machine} sees it, and kernels/{kernel.name}/spec.py has "
                                    f"declines={spec_declines}"))
            spec_alias = spec.alias_active(machine)
            if kernel.alias[machine] != spec_alias:
                drifts.append(Drift(HOOKS_PY, None, f"{kernel.name} has alias={kernel.alias[machine]} as "
                                    f"{machine} sees it, and kernels/{kernel.name}/spec.py has "
                                    f"alias={spec_alias} on {machine}"))
        if spec_declines and "HK_KERNEL_DECLINED" not in defines:
            drifts.append(Drift(BINDING_H, None, f"kernels/{kernel.name}/spec.py declares declines, "
                                "and the binding does not #define HK_KERNEL_DECLINED"))
        if isinstance(spec.out, Out) and spec.out.alias is not None:
            macro = f"HK_{kernel.name.upper()}_ALIAS"
            entries = defines.get(macro, [])
            for machine in MACHINES:
                want = 1 if spec.alias_active(machine) else 0
                matching = [(text, path, line) for text, machines, path, line in entries if machine in machines]
                if not matching:
                    drifts.append(Drift(BINDING_H, None, f"{macro} is not #defined for {machine}, and "
                                        f"kernels/{kernel.name}/spec.py declares Out(..., alias=...)"))
                    continue
                text, path, line = matching[-1]
                got = c_value(text)
                if got != want:
                    drifts.append(Drift(path, line, f"{macro} is {text} for {machine}, and "
                                        f"kernels/{kernel.name}/spec.py has alias={want} on {machine}"))
    return drifts


def find_drifts(root: Path = ROOT) -> list[Drift]:
    """Run every check.

    Args:
        root: The repository's root.

    Returns:
        Every drift found, grouped by check.
    """
    modules = {machine: load_hooks(root, machine) for machine in MACHINES}
    kernels = load_kernels(modules)
    compare_operators = modules[ARM64].COMPARE_OPERATORS
    return [
        *check_names(root, kernels, modules),
        *check_specs(root, kernels),
        *check_limits(root, modules),
        *check_router(root, kernels),
        *check_design(root, kernels),
        *check_start(root, kernels, compare_operators),
        *check_readme(root, kernels, compare_operators),
    ]


def main() -> None:
    """Run the hand-kept copies check without importing or building `hotkernels`."""
    from .render import render

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    drifts = find_drifts()
    by_copy: dict[str, list[Drift]] = {}
    for drift in drifts:
        by_copy.setdefault(drift.copy, []).append(drift)
    log.info("%s", render("copies.txt.j2", by_copy=by_copy, total=len(drifts), checks=CHECKED).rstrip("\n"))
    raise SystemExit(0 if not drifts else 1)


if __name__ == "__main__":
    main()
