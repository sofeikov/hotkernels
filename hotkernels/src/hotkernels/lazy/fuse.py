"""Fusion by pattern: finding expressions in the pending graph, and the kernel calls that compute one in a single pass.

An expression is a tree of element-by-element operations on float64 arrays
whose intermediate results nobody else reads: `a * b + c` is two
operations and one intermediate. NumPy computes it in two passes over
memory and allocates the intermediate; a kernel written for the shape of
that tree computes it in one pass and allocates nothing but the result. A
longer expression is covered with several shapes, and their kernels are
called block by block as one program, so that what one gives the next
stays in the cache and the whole expression is still one pass over memory.

This module has the three parts of that, each usable alone:

- `find` reads the expressions off the nodes one computation is about to
  take. It is also what `programs/mine.py` counts patterns with.
- `shapes_at` lists the shapes of tree a kernel could be written for, cut
  out of an expression, and `canonical` names one so that two trees of one
  shape have one name.
- `tile` covers an expression with the shapes of a library, each tile one
  kernel call, by the fewest calls, and `plan` does that for every
  expression of a computation and joins the tiles that feed one another
  into programs: it is what `enable` gives `evaluate` as its planner.

`enable` also has small calls made as the graph is built instead of written
as nodes (`array.at_once_below`): below `MIN_ELEMENTS` nothing is fused, so
a node would cost its writing and its computing for nothing.

What a fused kernel may contain is decided by one rule: every operation in
it is a single IEEE operation that NumPy makes with the same instruction,
in the order the program wrote them. Then each element goes through the
same roundings as in NumPy's separate passes, and the bits are NumPy's. The
operations of `ARITHMETIC`, `UNARY`, `COMPARISONS` and `np.where` are such
operations, and so are those of `SCALED`, `np.radians` and `np.degrees`,
each a multiplication by a constant; `np.exp`, `np.tanh` and a power other than 2 are calls into a
mathematics library, which a kernel cannot make, and end an expression.

Each equation this relies on, that a call is one such operation, that two
operands may change places, that an intermediate need not be written, is a
record of `laws.py` with a name; five of the tables below are built from
those records, and `laws_of` names the laws a node is read by.
"""
from __future__ import annotations

import enum
import math
import operator
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np

from .. import environment
from .._threads import (
    AUTO_MAX_THREADS,
    DEFAULT_THREADS,
    EXTERNAL_THREAD_ENVS as _EXTERNAL_THREAD_ENVS,
    THREADS_ENV,
    auto_threads as _auto_threads,
    resolve_threads as _resolve_threads,
)
from . import array, compressed, evaluate, graph, laws, namespace, rules
from .compressed import (
    Arange, Bitmask, BitpackedInt, Broadcast, Constant, DecimalFloat, Dictionary, Repeat, RepKind, RLE, RLELinear,
)
from .graph import Node

# Integer representation tags cached as plain ints for zero-call inline commits.
_DENSE_REP = int(RepKind.DENSE)
_BITMASK_REP = int(RepKind.BITMASK)

# The element types every operand and result of a fused expression may have.
FLOAT64 = np.dtype(np.float64)
FLOAT32 = np.dtype(np.float32)
FUSIBLE_DTYPES = frozenset({FLOAT64, FLOAT32})
# The element type a comparison inside an expression has.
BOOLEAN = np.dtype(np.bool_)

# Statuses of a planned fused group, recorded for the graph page (issue 312).
STATUS_PLANNED = "planned"
STATUS_RAN = "ran"
STATUS_REPLAYED = "replayed"
STATUS_GIVEN_UP = "given_up"

# Kinds of fused group, describing how the group executes.
KIND_PROGRAM = "program"
KIND_STORE = "store"
KIND_REDUCTION = "reduction"
KIND_ROW_SUM = "row_sum"
KIND_STACKED_ROW_SUM = "stacked_row_sum"
KIND_BITMASK = "bitmask"

# Enable 1-bit packed boolean mask intermediates and SIMD kernels by default (issue 594).
BITMASKS = True
# Enable zero-byte / small-descriptor symbolic arrays by default (issue 595).
SYMBOLIC = True
# Default minimum logical bytes for symbolic arrays (issue 595).
SYMBOLIC_MIN_BYTES = namespace.SYMBOLIC_MIN_BYTES
# Enable Dictionary and RLE compressed execution by default (issue 596).
COMPRESSED_OPS = True
# Runtime toggle mirroring `enable(bitmasks=...)`.
_bitmasks_enabled = False
# Runtime toggle mirroring `enable(symbolic=...)`.
_symbolic_enabled = False
# Runtime toggle mirroring `enable(compressed_ops=...)`.
_compressed_ops_enabled = False
# Maximum cardinality and ratio for natural `palette[codes]` -> Dictionary output.
_DICT_MAX_CARD = 65_536
_DICT_MAX_RATIO = 0.05
# Maximum run ratio for natural `np.repeat(values, counts)` -> RLE output.
_RLE_MAX_RATIO = 0.10
# Arithmetic ufunc -> `_symbolic.h` opcode.
_SYM_OP_CODES: dict[Any, int] = {
    np.add: 0, np.subtract: 1, np.multiply: 2, np.true_divide: 3,
}
# Exact integer reductions supported directly on symbolic descriptors.
_SYM_EXACT_INT_SUM_DTYPES: frozenset[np.dtype] = frozenset({
    np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.int16), np.dtype(np.int8),
    np.dtype(np.uint64), np.dtype(np.uint32), np.dtype(np.uint16), np.dtype(np.uint8),
    np.dtype(np.bool_),
})
# Comparison/reduction ufuncs handled directly on symbolic descriptors.
_SYM_MINMAX_OPS: frozenset[Any] = frozenset({np.min, np.amin, np.max, np.amax})
_SYM_LOGIC_REDUCE_OPS: frozenset[Any] = frozenset({np.any, np.all, np.count_nonzero})
_SYM_SUM_OPS: frozenset[Any] = frozenset({np.sum})
# Comparison ufunc -> `_bitmask.h` opcode.
_BM_CMP_CODES: dict[Any, int] = {
    np.greater: 0, np.greater_equal: 1, np.less: 2, np.less_equal: 3, np.equal: 4, np.not_equal: 5,
}
# Opcode flip when normalizing `scalar op array` to `array op scalar`.
_BM_CMP_FLIP: dict[int, int] = {0: 2, 1: 3, 2: 0, 3: 1, 4: 4, 5: 5}
# Binary bitwise/logical ufunc -> `_bitmask.h` combine opcode.
_BM_BINOP_CODES: dict[Any, int] = {
    np.bitwise_and: 0, np.logical_and: 0,
    np.bitwise_or: 1, np.logical_or: 1,
    np.bitwise_xor: 2, np.logical_xor: 2,
}
# In-place boolean write node names -> `_bitmask.h` combine opcode.
_BM_INPLACE_NAMES: dict[str, int] = {"x &= y": 0, "x |= y": 1, "x ^= y": 2}
# Unary NOT ufuncs handled on packed mask words.
_BM_NOT_OPS: frozenset[Any] = frozenset({np.invert, np.logical_not})
# Unary floating-point predicates -> `_bitmask.h` predicate opcode.
_BM_PRED_CODES: dict[Any, int] = {np.isfinite: 0, np.isnan: 1, np.isinf: 2}
# Full boolean reductions supported directly on packed mask words.
_BM_REDUCE_OPS: frozenset[Any] = frozenset({np.any, np.all, np.count_nonzero, np.sum})
# Input dtypes supported by comparison, `where`, and `maskfill` bitmask kernels.
_BM_IN_DTYPES: frozenset[np.dtype] = frozenset({
    np.dtype(np.float64), np.dtype(np.float32), np.dtype(np.int64), np.dtype(np.int32),
})
# Input dtypes supported by `bitmask_compress` (`x[mask]`).
_BM_COMPRESS_DTYPES: frozenset[np.dtype] = _BM_IN_DTYPES | frozenset({
    np.dtype(np.complex128), np.dtype(np.uint8), BOOLEAN,
})
# Dtypes accepted by `_core.c`'s `set_bitmasks` deferral filter.
_BM_DEFER_DTYPES: frozenset[np.dtype] = _BM_IN_DTYPES | frozenset({BOOLEAN})
# Ufuncs kept deferred by `_core.c` when bitmasks are enabled.
_BM_WAITS: frozenset[Any] = (
    frozenset(_BM_CMP_CODES) | frozenset(_BM_PRED_CODES) | frozenset(_BM_BINOP_CODES) | _BM_NOT_OPS
)
# Producer ufuncs considered by Pass 2 of `_plan_bitmasks`.
_BM_CMP_OR_PRED: frozenset[Any] = frozenset(_BM_CMP_CODES) | frozenset(_BM_PRED_CODES)
# Human-readable opcode labels for recording/diagnostics.
_BM_CMP_LABELS: tuple[str, ...] = ("gt", "ge", "lt", "le", "eq", "ne")
_BM_BINOP_LABELS: tuple[str, ...] = ("and", "or", "xor")
_BM_PRED_LABELS: tuple[str, ...] = ("isfinite", "isnan", "isinf")
# Maximum float-exact integer magnitude for lossless Python int -> float64 conversion.
_BM_F64_EXACT_INT = 1 << 53
_BM_F32_EXACT_INT = 1 << 24
_BM_I64_MIN, _BM_I64_MAX = -(1 << 63), (1 << 63) - 1
_BM_I32_MIN, _BM_I32_MAX = -(1 << 31), (1 << 31) - 1

# Reasons a planned group was given up at runtime (or tail-replayed).
REASON_LAYOUT = "array layout"
REASON_EXCEPTION = "floating-point exception"
REASON_COPIES = "too many copies"
REASON_FLAGGED = "previously flagged"
REASON_MISSING = "missing operand"

# Memory and execution notes attached to groups that ran.
DETAIL_IN_PLACE = "in place"
DETAIL_LENT = "reused operand buffer"
DETAIL_THROUGH = "via temporary"
DETAIL_COPIED = "copied target"
DETAIL_OTHERWISE = "fallback row-array program"
DETAIL_REPLAYED = "tail replayed in NumPy"
DETAIL_DIRECT_STORE = "direct ufunc store"

# Planner-side explanations for operations left unfused.
HINT_FLAGGED = "line previously raised a floating-point exception"
HINT_PROGRAM_LIMIT = "exceeded fused program limits"

class Op(enum.StrEnum):
    """An operation by the name a pattern gives it. A member is that name, its own in lower case, so the text of
    a pattern (`add(V0,mul(S0,V1))`) is made of members, and one equals the same word wherever it is written:
    in a kernel's name, in `make_kernel.py`, in a node's name."""

    # Arithmetic of two operands.
    ADD = enum.auto()
    SUB = enum.auto()
    MUL = enum.auto()
    DIV = enum.auto()
    MAX = enum.auto()
    MIN = enum.auto()
    # Of one operand. SQ is one multiplication of a value by itself.
    NEG = enum.auto()
    ABS = enum.auto()
    SQRT = enum.auto()
    SQ = enum.auto()
    FLOOR = enum.auto()
    FRAC = enum.auto()
    # Clean-room inexact transcendental/math steps (enabled only when `inexact=True`).
    COS = enum.auto()
    SIN = enum.auto()
    EXP = enum.auto()
    LOG = enum.auto()
    TANH = enum.auto()
    CBRT = enum.auto()
    TAN = enum.auto()
    LOG1P = enum.auto()
    ARCTAN2 = enum.auto()
    POW = enum.auto()
    HYPOT = enum.auto()
    # Comparisons, whose result is a mask.
    GT = enum.auto()
    GE = enum.auto()
    LT = enum.auto()
    LE = enum.auto()
    EQ = enum.auto()
    NE = enum.auto()
    # `np.where`.
    WHERE = enum.auto()
    # The reductions over every element that a pattern may end in. Each is also the name of its node.
    SUM = enum.auto()
    MEAN = enum.auto()


class LeafKind(enum.StrEnum):
    """What a leaf of a pattern reads. A member is the letter a pattern's name has for it, as in `V0` and `S0`."""

    # An array read along the innermost axis.
    VECTOR = "V"
    # A number that is the same along it.
    SCALAR = "S"


class Result(enum.StrEnum):
    """What an expression gives, when it is not the sum or the mean of one, which is named by its `Op`."""

    # An array of its own.
    ARRAY = enum.auto()
    # An array stored into part of another.
    STORE = enum.auto()


class Overwrite(enum.StrEnum):
    """How a program's result gets into an array that a write is made into."""

    # Written where the array is.
    INTO_ARRAY = enum.auto()
    # Computed into a temporary of the part and assigned from there.
    THROUGH = enum.auto()
    # Written into a copy of the array.
    COPIED = enum.auto()


# Element-by-element operations of two operands that are one IEEE operation each, by the name a pattern gives them.
ARITHMETIC = {np.add: Op.ADD, np.subtract: Op.SUB, np.multiply: Op.MUL, np.true_divide: Op.DIV,
              np.maximum: Op.MAX, np.minimum: Op.MIN}
# The same of one operand. `np.square` is one multiplication.
UNARY = {np.negative: Op.NEG, np.absolute: Op.ABS, np.sqrt: Op.SQRT, np.square: Op.SQ, np.floor: Op.FLOOR}
# The five tables below that say how a call is read, and which operands may change places, are built from the
# records of `laws.py`: each entry is a law with a name, held to NumPy by `tests/test_lazy_laws.py`. Nothing is in
# one of them without a law. They keep the form the readers take them in, `_Finder` here and `find` of `_core.c`.

# Conversions between degrees and radians, each a multiplication by a constant, by the constant: the laws
# `scale-radians` and its three siblings. NumPy's loop for each is one IEEE multiplication by a constant the
# compiler folded in double, so a kernel's product by the same float64 has its bits (issue 315). Each is read as
# `mul` with its constant as a number; `operation_of` writes the constant second, as NumPy multiplies, though a
# product's order does not change its bits.
RADIANS, DEGREES = laws.RADIANS, laws.DEGREES
SCALED = laws.mapping(laws.Table.SCALED)
# Comparisons. Their result is a mask, which a pattern reads only as the condition of a `where`.
COMPARISONS = {np.greater: Op.GT, np.greater_equal: Op.GE, np.less: Op.LT, np.less_equal: Op.LE,
               np.equal: Op.EQ, np.not_equal: Op.NE}
# The names of the comparisons.
MASKS = frozenset(COMPARISONS.values())
# The operations whose two operands may be written in either order: the laws `commute-add`, `commute-mul`,
# `commute-max` and `commute-min`, those of them that hold on this machine. On x86-64 `np.maximum` and
# `np.minimum` give the second operand of two zeros, so `np.maximum(x, 0.0)` and `np.maximum(0.0, x)` differ
# where x is -0.0, and a kernel takes their operands only in the order the program wrote them.
COMMUTATIVE = frozenset(ARITHMETIC[ufunc] for ufunc in laws.members(laws.Table.COMMUTATIVE))
# Every such operation by the callable a node holds for it.
OPERATIONS = {**ARITHMETIC, **UNARY, **COMPARISONS, np.where: Op.WHERE}
# Clean-room SIMD math operations allowed inside fused programs only when `inexact=True`.
INEXACT_UNARY_F64 = {
    np.cos: Op.COS, np.sin: Op.SIN, np.exp: Op.EXP, np.log: Op.LOG,
    np.tanh: Op.TANH, np.cbrt: Op.CBRT, np.tan: Op.TAN, np.log1p: Op.LOG1P,
}
INEXACT_BINARY_F64 = {
    np.arctan2: Op.ARCTAN2, np.power: Op.POW, operator.pow: Op.POW, np.hypot: Op.HYPOT,
}
INEXACT_UNARY_F32 = {
    np.cos: Op.COS, np.sin: Op.SIN, np.exp: Op.EXP, np.log: Op.LOG, np.tanh: Op.TANH,
}
INEXACT_BINARY_F32 = {
    np.arctan2: Op.ARCTAN2,
}
INEXACT_F64 = {**INEXACT_UNARY_F64, **INEXACT_BINARY_F64}
INEXACT_F32 = {**INEXACT_UNARY_F32, **INEXACT_BINARY_F32}
INEXACT_OPS = frozenset(INEXACT_F64.values())
# Literal scalar exponents that `hook_loop.c` leaves to NumPy's exact fast paths.
POW_EXACT_EXPONENTS = frozenset({-1.0, 0.0, 0.5, 1.0})
# The ufunc an in-place operator applies, by the name `array.py` gives its write: the four laws `operator-write-*`.
IN_PLACE = laws.mapping(laws.Table.IN_PLACE)
# The largest whole number a float64 or float32 holds exactly: a Python integer up to it is the same number as a float.
EXACT_INTEGER = 2 ** 53
EXACT_INTEGER_F32 = 2 ** 24
# Largest finite float32 magnitude; larger finite Python floats overflow on conversion to float32.
FLT_MAX = float(np.finfo(np.float32).max)
# The kinds of element type, by NumPy's letters for them, that hold whole numbers: booleans, and integers with a
# sign and without. `whole_kind` of `_core.c` asks the same of NumPy's numbers for its types.
WHOLE_KINDS = "biu"
# NumPy's scalar types of those kinds: `np.bool_` and one for each integer type of C, `np.int64` and `np.longlong`
# apart. Beside a float64 array NumPy gives each of them the float64 its own conversion makes, once, and then
# runs the float64 loop, so such a scalar is a number to a kernel by that value (`_is_number`): the law
# `whole-number`. The types are listed and not asked for by `isinstance(x, np.integer)`: `np.timedelta64` is an
# `np.signedinteger` too, and is no number.
WHOLE_SCALARS = frozenset(laws.members(laws.Table.WHOLE_SCALARS))
# Whole-number scalar types that keep a float32 array as float32 under NumPy 2 NEP-50 promotion rules.
WHOLE_SCALARS_F32 = frozenset({np.bool_, np.int8, np.uint8, np.int16, np.uint16})
# The divisors of `np.remainder`/`%` that lower to `frac(x) = x - floor(x)`: the laws `mod-one` and `mod-one-float`.
MOD_ONE_DIVISORS = laws.members(laws.Table.MOD_ONE_DIVISORS)
# The exponents of `np.power` that NumPy computes as one multiplication, `x * x`: the laws `square` and
# `square-float`.
SQUARE_EXPONENTS = laws.members(laws.Table.SQUARE_EXPONENTS)
# The reductions over every element that a pattern may end in, by the node's name.
REDUCTIONS = frozenset({Op.SUM, Op.MEAN})

# The most operations deep an expression is read: below that an operand is read as an array, which is then the
# top of an expression of its own. A loop that adds to one array a few thousand times without ever asking for a
# value writes a tree that deep, and reading, covering and writing down a tree each walk it one call per level.
MOST_DEPTH = 200

# The most operations a shape cut out of an expression may have. A kernel of more would need more registers than
# hold its operands and intermediates, and no shape of more was common in the programs mined.
MOST_OPERATIONS = 6

# The most operations a tree may have, counted along every path from its top, once an intermediate that is read
# more than once has been put inside it (`_share`): one under two readers counts twice, one shared under another
# that is shared four times, and so on. The longest expression of the corpus, `veros_eos`'s, has 1,086. No walk of
# planning goes down every path, so the count bounds the size of a program and not the time to plan it.
MOST_SHARED_PATHS = 2000
# Up to this many paths an intermediate is put inside its reader however often that reads it. It is also the limit
# a computation is read with when a program made with MOST_SHARED_PATHS is larger than `_fused` takes.
FEW_SHARED_PATHS = 256
# The most times a reader may read an intermediate that is put inside it past FEW_SHARED_PATHS. Putting it there
# saves the pass that writes it, once, and costs a little at each read, where a kernel that would have read an
# array may fit less well. Read up to 32 times it was mostly level or faster, and a polynomial in two variables
# read 45 times and more took 6% to 13% longer. `veros_eos` reads none more than 16 times.
MOST_SHARED_READS = 16


@dataclass(frozen=True, slots=True)
class Leaf:
    """One operand of an expression that is not computed inside it."""

    # What it reads.
    kind: LeafKind
    # Its place among the expression's operands.
    place: int


@dataclass(frozen=True, slots=True)
class Term:
    """One operation of an expression."""

    # The operation's name in a pattern: a member of `Op`, or text equal to one, which is what the C core hands
    # over for a reduction, whose name it takes from the node.
    op: str
    # Its operands: terms and leaves.
    operands: tuple
    # The node that wrote it.
    node: Node = field(compare=False, hash=False)
    # Extra inner nodes folded into this term (such as the `floor(x)` node of `x - np.floor(x)` -> `Op.FRAC`).
    extra: tuple[Node, ...] = field(default=(), compare=False, hash=False)


@dataclass(slots=True)
class ViewOf:
    """An operand that is part of an array a write is made into: what the array held there before the write."""

    # The node of the array's contents before the write. None in a record kept only for its steps.
    old: Node | None
    # The view operations that lead from the array to the part.
    steps: tuple

    def of(self, value: np.ndarray) -> np.ndarray:
        """Take the part of an array.

        Args:
            value: The array's contents, or a copy of them.

        Returns:
            NumPy's view of the part.
        """
        for step in self.steps:
            value = step.of(value)
        return value


@dataclass(slots=True)
class Expression:
    """A tree of operations one computation is about to take, with what it reads."""

    # The node whose value the expression gives.
    root: Node
    # The tree. Its top is the root's operation.
    term: Term
    # What it reads, in the order the leaves count: nodes, `ndarray`s, numbers, and `ViewOf` for a part written into.
    operands: list
    # A member of `Result`, or for a sum or a mean the reduction's name, a member of `Op` or text equal to one.
    result: str
    # The shape the element-by-element operations run over.
    shape: tuple[int, ...]
    # For Result.STORE: where the result goes, as the part of a copy of an array. None otherwise.
    target: ViewOf | None = None
    # What planning reads off the tree, where the reader has written it down already, as the C core's does:
    # `_signature` of the tree; the nodes of its terms in ascending number; and the different error settings
    # those nodes were written under. None where it has not, and planning works each out.
    signature: tuple | None = None
    nodes: list | None = None
    errstates: tuple | None = None
    # How many intermediates read more than once were put inside this expression (`_share`).
    shared: int = 0

    @property
    def elements(self) -> int:
        """How many elements each operation of the expression computes."""
        count = 1
        for length in self.shape:
            count *= length
        return count


def count_uses(todo: list[Node], unread: dict[int, int] | None = None) -> dict[int, int]:
    """Count how often each node is read by the nodes of one computation.

    Args:
        todo: The pending nodes about to be computed.
        unread: When given, filled with node number -> how many of those nodes keep it as the old contents of
            an array they write the whole of without reading it: `np.add(a, b, out=x)` once `rewrite_write`
            has made it one call. Such a node is referred to, which `held_among` has to know, and is not read.

    Returns:
        Node number -> how many operands of those nodes it is. An operand written twice counts twice.
    """
    uses: dict[int, int] = {}
    for node in todo:
        args = node.args
        if type(node.operation) is _WholeCall and not node.operation.reads_old:
            old, args = args[0], args[1:]
            if unread is not None and type(old) is Node:
                unread[old.number] = unread.get(old.number, 0) + 1
        for arg in args:
            if type(arg) is Node:
                uses[arg.number] = uses.get(arg.number, 0) + 1
    return uses


def _spare_references(nodes: list) -> list[int]:
    """Count the references to each object of a list, this function's own among them.

    Args:
        nodes: Any objects.

    Returns:
        `sys.getrefcount` of each, in order.
    """
    return [sys.getrefcount(node) for node in nodes]


# What `_spare_references` reports for an object that its list alone refers to: the list's reference and the ones
# the count itself makes. Measured, not assumed, since an interpreter may count its own references differently.
_ALONE = _spare_references([object()])[0]


def _calibrate_local_alone() -> int:
    """Measure `sys.getrefcount` of an object held only by one list and one local variable."""
    holder = [object()]
    item = holder[0]
    return sys.getrefcount(item)


# Baseline refcount for a pending node inside `todo` bound to a single local variable.
_LOCAL_ALONE = _calibrate_local_alone()


def held_among(todo: list[Node], uses: dict[int, int], unread: dict[int, int] | None = None) -> set[int]:
    """Find the nodes of a computation whose value something outside it will want.

    Such a node is one the program holds a lazy array of, or one that a
    pending node outside this computation reads. Either way its value may
    be asked for later, so computing past it would compute it twice. Both
    show as a reference: CPython counts references exactly, and a node of
    this computation is referred to by the nodes of it that read it, by the
    list it is in here, and by nothing else unless one of the two holds.

    The count decides only what is worth fusing. A node that a fused
    expression skips stays pending and is computed when it is asked for,
    whatever this says.

    Args:
        todo: The pending nodes about to be computed. The caller's one list of them: a second list would count.
        uses: How often each node is read by the nodes of the computation, from `count_uses`.
        unread: How often each is referred to by them without being read, from `count_uses`; None for never.

    Returns:
        The numbers of the nodes with a reference the computation and the list do not account for.
    """
    spare = _spare_references(todo)
    if not unread:
        return {node.number for node, count in zip(todo, spare) if count - _ALONE > uses.get(node.number, 0)}
    return {node.number for node, count in zip(todo, spare)
            if count - _ALONE > uses.get(node.number, 0) + unread.get(node.number, 0)}


def _is_number(arg: Any, dtype: np.dtype = FLOAT64) -> bool:
    """Say whether an operand is a number a kernel can take in a register.

    Args:
        arg: An operand as the program wrote it.
        dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

    Returns:
        True for scalars that keep `dtype` under NumPy 2 NEP-50 rules and fit
        exactly (or follow NumPy's scalar conversion) for the kernel loop.
    """
    kind = type(arg)
    if dtype == FLOAT32:
        if kind is float:
            return not math.isfinite(arg) or abs(arg) <= FLT_MAX
        return (kind is np.float32 or (kind is int and -EXACT_INTEGER_F32 <= arg <= EXACT_INTEGER_F32)
                or kind in WHOLE_SCALARS_F32)
    return (kind is float or kind is np.float64 or (kind is int and -EXACT_INTEGER <= arg <= EXACT_INTEGER)
            or kind in WHOLE_SCALARS)


def is_whole_number(arg: Any, dtype: np.dtype = FLOAT64) -> bool:
    """Say whether an operand is one whole number or boolean of NumPy's, which a kernel takes as a number.

    Args:
        arg: An operand as a node has it: a node, an `ndarray`, a NumPy scalar, a Python number.
        dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

    Returns:
        True for a compatible NumPy scalar of a whole-number or boolean type
        and for a 0-D node or array of such a type. False for a Python number,
        a float, and anything with a dimension.
    """
    kind = type(arg)
    if dtype == FLOAT32:
        if kind in WHOLE_SCALARS_F32:
            return True
        return ((kind is Node or kind is np.ndarray) and not arg.shape
                and arg.dtype.kind in WHOLE_KINDS and arg.dtype.itemsize <= 2)
    if kind in WHOLE_SCALARS:
        return True
    return (kind is Node or kind is np.ndarray) and not arg.shape and arg.dtype.kind in WHOLE_KINDS


# The innermost dimension below which an expression with one value for each row (`dx[:, :, None]` beside a grid)
# is planned a second way, with the value read as an array: `SHORTEST_RUN` of `_fused.c`. A kernel takes one
# value for a number in a call, so a number that is another for each row makes every row a run of its own, which
# is how such an expression is planned and how it is quickest where a kernel can read the other arrays where they
# lie. Where one of them steps over elements and has to be gathered, a block is many rows, and the module gives
# the program up. The second program is for then: the module fills a block with each value as often as its row is
# long, and the kernels read that as they read any array (`_Group.otherwise`).
ROW_VALUES_BELOW = 32


def _leaf_kind(arg: Any, shape: tuple[int, ...], dtype: np.dtype = FLOAT64) -> str | None:
    """Classify an operand that is read, not computed, by an expression.

    Args:
        arg: A node, an `ndarray` or a number.
        shape: The shape the expression's operations run over; at least one dimension.
        dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

    Returns:
        LeafKind.VECTOR for an array of `dtype` as long as the shape along the innermost
        axis, LeafKind.SCALAR for a compatible number, an array of `dtype` of length one along it,
        a 0-D array of a compatible whole-number or boolean type, or a settled
        `Constant` symbolic node of `dtype`, and None for anything a fused
        kernel does not read: another element type, a length that is not known.
    """
    if _is_number(arg, dtype):
        return LeafKind.SCALAR
    if type(arg) is not Node and type(arg) is not np.ndarray:
        return None
    if type(arg) is Node and arg.rep != RepKind.DENSE and arg.operation is None and arg.failure is None:
        val = arg.value
        if type(val) is Constant and val.dtype == dtype and val.dtype.isnative:
            return LeafKind.SCALAR
        if type(val) is Broadcast and val.dtype == dtype and val.dtype.isnative and graph.is_known(val.shape):
            return LeafKind.SCALAR if val.shape[-1] == 1 != shape[-1] else (
                LeafKind.VECTOR if val.shape[-1] == shape[-1] else None
            )
        return None
    if arg.dtype != dtype or not arg.dtype.isnative:
        # One whole number, `np.asarray(3)` or `counts.sum()`, is a number as its NumPy scalar is (`_is_number`).
        # With a dimension it is an array of another type, which NumPy converts element by element.
        return LeafKind.SCALAR if is_whole_number(arg, dtype) else None
    if not arg.shape or arg.shape[-1] == 1 != shape[-1]:
        return LeafKind.SCALAR
    return LeafKind.VECTOR if arg.shape[-1] == shape[-1] and graph.is_known(arg.shape) else None


def call_of(node: Node) -> tuple[Any, tuple] | None:
    """Read a node as one call of an element-by-element function, if it is one.

    Args:
        node: A pending node.

    Returns:
        (the ufunc or `np.where`, its operands as written), or None. A write
        into the whole of an array by an in-place operator is the operator's
        ufunc on what the array held and the operand, and one by a ufunc with
        `out=` is the ufunc on its own operands; `rewrite_write` says why
        those have the bits of the write.
    """
    operation, args = node.operation, node.args
    if node.kind == rules.ELEMENTWISE:
        return (operation, args) if not node.kwargs else None
    if node.kind != rules.WRITE:
        return None
    if type(operation) is array._Write:
        if operation.steps:
            return None
        if type(operation.perform) is array._Into:
            # `np.add(a, b, out=x)` leaves nothing of what `x` held: the operands after it are the call's.
            return (operation.perform.function, args[1:]) if isinstance(operation.perform.function, np.ufunc) else None
        ufunc = IN_PLACE.get(node.name)
        return (ufunc, args) if ufunc is not None else None
    if type(operation) is _WholeCall:
        # A write `rewrite_write` has already turned into its ufunc.
        return operation.ufunc, (args if operation.reads_old else args[1:])
    return None


def _is_exact_pow_exponent(arg: Any) -> bool:
    """Return True when `arg` is a literal scalar exponent `hook_loop.c` leaves to NumPy."""
    kind = type(arg)
    if kind is bool or kind is np.bool_:
        return True
    if kind in (int, float, np.float64) or kind in WHOLE_SCALARS:
        return arg in POW_EXACT_EXPONENTS
    return False


def _package_inexact() -> bool:
    """Return whether `hotkernels.install(inexact=True)` is currently active without importing it."""
    pkg = sys.modules.get("hotkernels")
    state = getattr(pkg, "_state", None) if pkg is not None else None
    return bool(getattr(state, "installed", False) and getattr(state, "inexact", False))


def operation_of(node: Node, inexact: bool | None = None) -> tuple[str, tuple] | None:
    """Read a node as one operation of an expression, if it is one a kernel can make.

    Args:
        node: A pending node.
        inexact: Whether clean-room inexact math steps are eligible. Defaults
            to `_inexact_enabled` when None.

    Returns:
        (the operation's name in a pattern, its operands as written), or None.
        `np.radians(x)` and the other conversions of `SCALED` are `mul` of
        `x` and their constant, which the program did not write.
    """
    call = call_of(node)
    if call is None:
        return None
    operation, args = call
    name = OPERATIONS.get(operation)
    if name is not None:
        return name, args
    factor = SCALED.get(operation)
    if factor is not None and len(args) == 1 and node.dtype == FLOAT64:
        return ARITHMETIC[np.multiply], (args[0], factor)
    # `x ** np.int64(2)` is `np.power(x, np.int64(2))`, whose loop is handed the exponent as the float64 2.0 and
    # multiplies, as it does for a Python 2: the same bits as `x * x`, at a multiplication's speed.
    if (operation is np.power or operation is operator.pow) \
            and (type(args[1]) in (int, float) or type(args[1]) in WHOLE_SCALARS) and args[1] in SQUARE_EXPONENTS:
        return Op.SQ, args[:1]
    if (operation is np.remainder or operation is operator.mod) and len(args) == 2 \
            and type(args[1]) not in (bool, np.bool_) \
            and (type(args[1]) in (int, float, np.float64, np.float32) or type(args[1]) in WHOLE_SCALARS) \
            and args[1] in MOD_ONE_DIVISORS:
        return Op.FRAC, args[:1]
    use_inexact = _inexact_enabled if inexact is None else bool(inexact)
    if use_inexact:
        if node.dtype == FLOAT64:
            if (operation is np.power or operation is operator.pow) and len(args) == 2:
                if not _is_exact_pow_exponent(args[1]):
                    return Op.POW, args
                return None
            inexact_op = INEXACT_F64.get(operation)
            if inexact_op is not None:
                return inexact_op, args
        elif node.dtype == FLOAT32:
            inexact_op = INEXACT_F32.get(operation)
            if inexact_op is not None:
                return inexact_op, args
    return None


def laws_of(node: Node) -> tuple[str, ...]:
    """Name the reading laws by which a node is one operation of a pattern.

    For whoever shows a graph, not for a computation: nothing that plans or computes calls it. It asks
    `call_of` and `operation_of` what the node is read as and names the laws of `laws.py` that say so, so it
    cannot disagree with the readers about which nodes are read.

    Args:
        node: A pending node.

    Returns:
        The names of the laws, in the registry's order of kinds: none for a node that is no operation of a
        pattern, and none for an operation written as the pattern names it, `a + b`.
    """
    call, read = call_of(node), operation_of(node)
    if call is None or read is None:
        return ()
    operation, args = call
    found = []
    if node.kind == rules.WRITE:
        into = (type(node.operation.perform) is array._Into if type(node.operation) is array._Write
                else not node.operation.reads_old)
        found.append(laws.ReadByCode.OUT_WRITE if into else laws.owner(laws.Table.IN_PLACE, node.name).name)
    scaled = (laws.owner(laws.Table.SCALED, operation)
              if isinstance(operation, np.ufunc) and node.dtype == FLOAT64 else None)
    if scaled is not None:
        found.append(scaled.name)
    if read[0] == Op.SQ and operation is not np.square:
        found.append(laws.owner(laws.Table.SQUARE_EXPONENTS, args[1]).name)
    if read[0] == Op.FRAC:
        found.append(laws.owner(laws.Table.MOD_ONE_DIVISORS, args[1]).name)
    if read[0] == Op.MUL and len(args) == 2 and type(args[0]) is Node and args[0] is args[1]:
        found.append(laws.ReadByCode.SQUARE_PRODUCT)
    if any(is_whole_number(arg) for arg in args):
        found.append(laws.ReadByCode.WHOLE_NUMBER)
    return tuple(found)


class _WholeCall:
    """What a write into the whole of an array calls once it is its one ufunc call.

    `x += y` is, as written, a copy of `x` and the sum made into the copy.
    This makes the sum of what `x` held and `y` into new memory laid out as
    the copy would have been, or, when nothing reads the old contents again,
    into the memory `x` has: one pass either way, and the second is what
    NumPy does.
    """

    __slots__ = ("ufunc", "reads_old", "shape", "dtype")

    def __init__(self, ufunc: np.ufunc, reads_old: bool, shape: tuple[int, ...], dtype: np.dtype) -> None:
        """Remember the call.

        Args:
            ufunc: The operation.
            reads_old: True for an in-place operator, whose first operand is what the array held. False for a
                ufunc with `out=`, which reads only its own operands; the node keeps the old contents as its
                first operand all the same, since their memory is where the result may go.
            shape: Concrete output shape, used to allocate when `old` was fused away and is None.
            dtype: Output element type, used alongside `shape` when `old` is None.
        """
        self.ufunc = ufunc
        self.reads_old = reads_old
        self.shape = shape
        self.dtype = dtype

    def __call__(self, old: Any, *values: Any) -> np.ndarray:
        """Make the call into new memory.

        Args:
            old: The array's contents before the write, or None when an earlier unread `out=` write
                was absorbed into another fused group.
            *values: The operands after it.

        Returns:
            The array's contents after the write, laid out as a copy of `old` would be.
        """
        new = np.empty_like(old) if type(old) is np.ndarray else np.empty(self.shape, dtype=self.dtype)
        return self.ufunc(old, *values, out=new) if self.reads_old else self.ufunc(*values, out=new)

    def in_place(self, old: np.ndarray, *values: Any) -> np.ndarray:
        """Make the call into the memory the array has.

        Args:
            old: The array's contents before the write, in an array nothing else will read.
            *values: The operands after it.

        Returns:
            The same array, holding the result.
        """
        return self.ufunc(old, *values, out=old) if self.reads_old else self.ufunc(*values, out=old)


def rewrite_write(node: Node) -> bool:
    """Turn a write into the whole of a float64 array into the one call that gives the same array.

    As written, the node copies what the array held and applies the
    operator to the copy in place: two passes over memory. `old + y` is one
    pass and has the same bits when everything is float64: the same loop
    adds the same operands, and nothing is cast on the way into the array.
    The result is laid out as the copy would have been. The node keeps its
    kind, its name, its line and the old contents as its first operand.

    Args:
        node: A pending node.

    Returns:
        True when the node was rewritten.
    """
    if (node.kind != rules.WRITE or type(node.operation) is not array._Write
            or node.dtype not in FUSIBLE_DTYPES or not node.dtype.isnative or not node.shape):
        return False
    call = call_of(node)
    if call is None or not isinstance(call[0], np.ufunc) or not graph.is_known(node.shape):
        return False
    if any(_leaf_kind(arg, node.shape, node.dtype) is None for arg in call[1]):
        return False
    reads_old = type(node.operation.perform) is not array._Into
    node.operation = _WholeCall(call[0], reads_old, node.shape, node.dtype)
    return True


class _Finder:
    """Reads the expressions off the nodes of one computation."""

    def __init__(self, todo: list[Node], fewest: int, skip: set[int] | None = None,
                 held: set[int] | None = None, inexact: bool | None = None) -> None:
        """Start on one computation.

        Args:
            todo: The pending nodes about to be computed.
            fewest: The fewest elements an expression's operations run over for it to be read.
            skip: Node numbers already planned in an earlier pass of this computation, or None.
            held: Optional explicit set of held node numbers instead of refcount inspection.
            inexact: Whether clean-room inexact math steps are eligible. Defaults to `_inexact_enabled`.
        """
        # The numbers of the nodes about to be computed.
        self.taking = {node.number for node in todo}
        # Node numbers already planned in an earlier pass, never re-planned or absorbed as inner nodes.
        self.skip: set[int] | tuple[()] = skip or ()
        # Whether clean-room inexact math steps may be read into expressions.
        self.inexact: bool = _inexact_enabled if inexact is None else bool(inexact)
        # How often each node is read by the nodes of the computation.
        # How often each is kept, unread, as the old contents of an array a rewritten write gives the whole of.
        self.unread: dict[int, int] = {}
        self.uses = count_uses(todo, self.unread)
        # The numbers of the nodes whose value something outside the computation will want.
        self.held = held_among(todo, self.uses, self.unread) if held is None else held
        self.fewest = fewest
        # The numbers of the nodes that are inside an expression found so far, and not its root.
        self.inside: set[int] = set()
        # The same in the order they were put there, so that a tree given up can take its nodes out again.
        self.journal: list[int] = []
        # How many operations deep the operand being read is.
        self.depth = 0

    def give_up(self, mark: int) -> None:
        """Take out the nodes put inside since a point: the tree they were read for is not an expression.

        Args:
            mark: The length the journal had at that point.
        """
        for number in self.journal[mark:]:
            self.inside.discard(number)
        del self.journal[mark:]

    def _put_inside(self, node: Node) -> None:
        """Note that a node is computed inside an expression.

        Args:
            node: The node.
        """
        self.inside.add(node.number)
        self.journal.append(node.number)

    def expression(self, root: Node) -> Expression | None:
        """Read the largest expression that ends in a node.

        Args:
            root: A node about to be computed that is inside no expression.

        Returns:
            The expression, or None when the node is not the top of one.
        """
        if not graph.is_known(root.shape):
            return None
        operands: list = []
        if root.kind == rules.REDUCTION:
            return self._reduction(root, operands)
        if root.kind == rules.WRITE and type(root.operation) is array._Write and root.operation.steps:
            return self._store(root, operands)
        if root.kind == rules.WRITE and type(root.operation) is array._Write and type(root.operation.perform) is array._Assign:
            return self._store(root, operands)
        if not root.shape or root.dtype not in FUSIBLE_DTYPES or not root.dtype.isnative or _elements(root.shape) < self.fewest:
            return None
        term = self._term(root, root.shape, operands, inner=False, dtype=root.dtype)
        return Expression(root, term, operands, Result.ARRAY, root.shape) if term is not None else None

    def _reduction(self, root: Node, operands: list) -> Expression | None:
        """Read a sum or a mean over every element of an expression.

        Args:
            root: A reduction about to be computed.
            operands: The list the expression's operands are added to.

        Returns:
            The expression, or None unless the reduction is of every element
            of an array that an expression gives and nothing else reads.
        """
        if root.name not in REDUCTIONS or len(root.args) != 1 or root.kwargs or root.dtype != FLOAT64:
            return None
        reduced = root.args[0]
        if type(reduced) is not Node or not reduced.shape or not self._is_inner(reduced, reduced.shape):
            return None
        if _elements(reduced.shape) < self.fewest:
            return None
        inner = self._term(reduced, reduced.shape, operands, inner=True)
        if inner is None:
            return None
        return Expression(root, Term(root.name, (inner,), root), operands, root.name, reduced.shape)

    def _store(self, root: Node, operands: list) -> Expression | None:
        """Read a write into part of an array as an expression stored there.

        `x[index] = e` stores `e`; `x[index] += e` and a ufunc with
        `out=x[index]` store the operation, which reads what the part held.

        Args:
            root: A deferred write about to be computed.
            operands: The list the expression's operands are added to.

        Returns:
            The expression, or None when what is stored is not one.
        """
        write = root.operation
        old = root.args[0]
        if type(old) is not Node or old.dtype not in FUSIBLE_DTYPES or not old.dtype.isnative or not graph.is_known(old.shape):
            return None
        dtype = old.dtype
        steps, perform = write.steps, write.perform
        if _elements(old.shape) < self.fewest:
            return None  # The part is no larger than the array.
        if type(perform) is array._Assign:
            if not rules.is_basic_index(perform.index):
                return None
            part = rules.basic_shape(steps[-1].shape if steps else old.shape, perform.index)
            stored = root.args[1]
            if (part is None or not part or type(stored) is not Node or stored.shape != part
                    or stored.dtype != dtype or not self._is_inner(stored, part)):
                return None
            term = self._term(stored, part, operands, inner=True, dtype=dtype)
            target = ViewOf(old, steps + (array._Step(operator.getitem, "getitem", (perform.index,), {}, part, dtype,
                                                      root.origin),))
            return Expression(root, term, operands, Result.STORE, part, target) if term is not None else None
        part = steps[-1].shape
        if not part or not graph.is_known(part) or steps[-1].dtype != dtype:
            return None
        target = ViewOf(old, steps)
        if type(perform) is array._Into:
            fn = perform.function
            name = ARITHMETIC.get(fn) or UNARY.get(fn)
            if name is None and self.inexact:
                if dtype == FLOAT64:
                    if fn is np.power and len(root.args) >= 3 and _is_exact_pow_exponent(root.args[2]):
                        name = None
                    else:
                        name = INEXACT_F64.get(fn)
                elif dtype == FLOAT32:
                    name = INEXACT_F32.get(fn)
            written = root.args[1:]
        else:
            name, written = ARITHMETIC.get(IN_PLACE.get(root.name)), (target,) + root.args[1:]
        if name is None:
            return None
        term = self._operation(root, name, written, part, operands, dtype=dtype)
        return Expression(root, term, operands, Result.STORE, part, target) if term is not None else None

    def _is_inner(self, node: Node, shape: tuple[int, ...]) -> bool:
        """Say whether a node may be computed inside an expression instead of by itself.

        Args:
            node: An operand of a node of the expression.
            shape: The shape the expression's operations run over.

        Returns:
            True for a pending node of that shape that this computation
            takes, that one pending node reads, once, and that the program
            holds no lazy array of.
        """
        number = node.number
        return (node.operation is not None and number in self.taking and self.uses.get(number) == 1
                and node.shape == shape and number not in self.held and number not in self.skip)

    def _term(self, node: Node, shape: tuple[int, ...], operands: list, inner: bool,
              dtype: np.dtype = FLOAT64) -> Term | None:
        """Read a node and what it is computed from as a tree.

        Args:
            node: A pending node of the expression's shape.
            shape: The shape the expression's operations run over.
            operands: The list the expression's operands are added to.
            inner: Whether the node is inside the expression, and not its root.
            dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

        Returns:
            The tree, or None when the node is not an operation a kernel can make on these operands.
        """
        read = operation_of(node, inexact=self.inexact)
        if read is None:
            return None
        term = self._operation(node, read[0], read[1], shape, operands, dtype=dtype)
        if term is not None and inner:
            self._put_inside(node)
        return term

    def _operation(self, node: Node, name: str, written: tuple, shape: tuple[int, ...], operands: list,
                   dtype: np.dtype = FLOAT64) -> Term | None:
        """Read one operation and its operands as a tree.

        Args:
            node: The node that wrote the operation.
            name: The operation's name in a pattern.
            written: Its operands as written.
            shape: The shape the expression's operations run over.
            operands: The list the expression's operands are added to.
            dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

        Returns:
            The tree, or None when an operand is one a kernel does not read.
            Nothing is added to `operands` then.
        """
        mark, inside = len(operands), len(self.journal)
        parts = []
        for place, arg in enumerate(written):
            part = self._operand(arg, shape, operands, mask=name == Op.WHERE and place == 0, dtype=dtype)
            if part is None:
                del operands[mark:]
                self.give_up(inside)
                return None
            parts.append(part)
        if name == Op.MUL and parts[0] == parts[1] and type(parts[0]) is Leaf:
            return Term(Op.SQ, (parts[0],), node)
        if (name == Op.SUB and len(parts) == 2 and type(parts[0]) is Leaf and parts[0].kind == LeafKind.VECTOR
                and type(parts[1]) is Term and parts[1].op == Op.FLOOR
                and len(parts[1].operands) == 1 and parts[1].operands[0] == parts[0]):
            return Term(Op.FRAC, (parts[0],), node, extra=(parts[1].node, *parts[1].extra))
        return Term(name, tuple(parts), node)

    def _operand(self, arg: Any, shape: tuple[int, ...], operands: list, mask: bool,
                 dtype: np.dtype = FLOAT64) -> Term | Leaf | None:
        """Read one operand of an operation: a tree if it is computed inside the expression, a leaf if it is read.

        Args:
            arg: The operand as written.
            shape: The shape the expression's operations run over.
            operands: The list the expression's operands are added to.
            mask: Whether the operand is the condition of a `where`, which has to be a comparison made inside.
            dtype: Element type of the expression (`FLOAT64` or `FLOAT32`).

        Returns:
            The tree or the leaf, or None for an operand a kernel does not read.
        """
        if mask and dtype != FLOAT64:
            return None
        if type(arg) is Node and self.depth < MOST_DEPTH and self._is_inner(arg, shape):
            read = operation_of(arg, inexact=self.inexact)
            if read is not None and (read[0] in MASKS) == mask and arg.dtype == (BOOLEAN if mask else dtype):
                self.depth += 1
                term = self._operation(arg, read[0], read[1], shape, operands, dtype=dtype)
                self.depth -= 1
                if term is not None:
                    self._put_inside(arg)
                    return term
        if mask:
            return None
        if type(arg) is ViewOf:
            kind = LeafKind.VECTOR
        else:
            kind = _leaf_kind(arg, shape, dtype)
            if kind is None:
                return None
        for place, known in enumerate(operands):
            if known is arg and kind == LeafKind.VECTOR:
                return Leaf(kind, place)
        operands.append(arg)
        return Leaf(kind, len(operands) - 1)


# The C core that was last told this module's classes and tables, or None.
_told_core: Any = None


def _reading_core() -> Any:
    """Return the C core when it is the one writing nodes, told what it needs of this module the first time.

    Returns:
        The core, whose `find` reads expressions as `_Finder` does and gives
        the same `Expression`s; or None when the layer runs in Python alone,
        where `_Finder` reads them.
    """
    global _told_core
    core = array._core
    if core is not None and core is not _told_core:
        core.find_setup(Expression=Expression, Term=Term, Leaf=Leaf, ViewOf=ViewOf, WholeCall=_WholeCall,
                        operations=OPERATIONS, in_place=IN_PLACE, arithmetic=ARITHMETIC, unary=UNARY, masks=MASKS,
                        reductions=REDUCTIONS, square_exponents=SQUARE_EXPONENTS, square=Op.SQ, where=Op.WHERE,
                        sub=Op.SUB, floor=Op.FLOOR, frac=Op.FRAC,
                        vector=LeafKind.VECTOR, scalar=LeafKind.SCALAR, array=Result.ARRAY, store=Result.STORE, mul=Op.MUL,
                        float64=FLOAT64, float32=FLOAT32, boolean=BOOLEAN, power=np.power, pow=operator.pow,
                        multiply=np.multiply, mod=operator.mod, remainder=np.remainder,
                        mod_one_divisors=MOD_ONE_DIVISORS,
                        is_basic_index=rules.is_basic_index, exact_integer=EXACT_INTEGER,
                        exact_integer_f32=EXACT_INTEGER_F32, flt_max=FLT_MAX,
                        most_depth=MOST_DEPTH, most_shared_paths=MOST_SHARED_PATHS,
                        few_shared_paths=FEW_SHARED_PATHS, most_shared_reads=MOST_SHARED_READS,
                        whole_scalars=WHOLE_SCALARS, whole_scalars_f32=WHOLE_SCALARS_F32, scaled=SCALED,
                        short_row=SHORT_ROW, slight_row=SLIGHT_ROW,
                        row_operations=ROW_OPERATIONS,
                        inexact_f64=INEXACT_F64, inexact_f32=INEXACT_F32,
                        inexact_ops=tuple(INEXACT_OPS), pow_op=Op.POW,
                        pow_exact_exponents=tuple(POW_EXACT_EXPONENTS))
        _told_core = core
    return core


# The innermost dimension below which one operation by itself can be an expression, and the one up to which it is
# for an array that does not lie in one run: `SHORTEST_ROW` and `SLIGHT_ROW` of `_fused.c`. NumPy walks operands it
# cannot take as one run a row at a time, and for rows this short the call of its loop costs more than the row's
# arithmetic. Timed on 100,000 rows of 2, 4, 8 and 15 elements, the layer against NumPy's one call:
#
#   table - row                 an operand the same for every row        9.1, 6.6, 2.6 and 1.8 times as fast
#   wide[:, half:] * 0.1        a slice with as much again between rows  1.5, 1.4, 1.5 times, and 0.64 at 15
#   table * other               both in one run                          0.85 to 0.93: NumPy walks them as one too
#   table * column[:, None]     one value for each row                   0.23 to 0.63, a call for each row
#
# So the first is an expression below SHORT_ROW, the second up to SLIGHT_ROW, and the others never by a kernel's
# call. The four operations of arithmetic are made a row at a time by a loop of the module's own (`program_rows`
# of `_fused.c`), which has nothing in it but the row's arithmetic, and for those every layout but the third is an
# expression below SHORT_ROW.
SHORT_ROW = 16
SLIGHT_ROW = 8
# The operations the module makes a row at a time, by their names in a pattern: `ROW_KERNELS` of `_fused.c`.
ROW_OPERATIONS = (Op.ADD, Op.SUB, Op.MUL, Op.DIV)


def worth_alone(expression: Expression) -> bool:
    """Say whether one operation by itself is worth a kernel: NumPy would make it a row of a few elements at a time.

    Args:
        expression: An expression read off a computation.

    Returns:
        True when it gives an array of two dimensions or more whose
        innermost is shorter than `SHORT_ROW`, and one of these holds. An
        array it reads along that dimension is the same along an outer one
        (`table - row`). The operation is one of `ROW_OPERATIONS`, which
        the module makes a row at a time by a loop of its own, and an
        operand is one value for each row (`table * column[:, None]`) or
        does not lie in one run. Or the innermost is `SLIGHT_ROW` at most
        and an operand does not lie in one run, for any operation. An
        operand that has its value is asked how it lies; one still pending
        has no layout to ask, and then a view counts as one that cuts its
        rows, which the module finds out and walks as one run if it does
        not, and anything else as lying in one run.
    """
    if expression.result == Result.ARRAY and type(expression.term) is Term and (
            expression.term.op == Op.FRAC or expression.term.op in INEXACT_OPS):
        return True
    shape = expression.shape
    if expression.result != Result.ARRAY or len(shape) < 2 or not 0 < shape[-1] < SHORT_ROW:
        return False
    by_rows = (expression.root.dtype == FLOAT64 and type(expression.term) is Term
               and expression.term.op in ROW_OPERATIONS)
    for operand in expression.operands:
        laid = getattr(operand, "shape", None)
        if not laid:
            continue  # A number.
        if laid[-1] != shape[-1]:
            if by_rows and laid[-1] == 1 and any(length != 1 for length in laid):
                return True  # One value for each row.
            continue
        if tuple(laid) != tuple(shape):
            return True
        if not by_rows and shape[-1] > SLIGHT_ROW:
            continue
        if type(operand) is Node and operand.operation is not None:
            if operand.kind == rules.VIEW:
                return True
        else:
            value = operand.value if type(operand) is Node else operand
            if type(value) is np.ndarray and not value.flags.c_contiguous:
                return True
    return False


def _find_python(todo: list[Node], fewest: int = 1, alone: bool = False, share: bool = False,
                 in_one_run: bool = True, skip: set[int] | None = None,
                 held: set[int] | None = None, inexact: bool | None = None,
                 most_paths: int | None = None) -> tuple[list[Expression], set[int]]:
    """Read the expressions off `todo` using Python's `_Finder`, optionally skipping already-planned nodes.

    Args:
        todo: Pending nodes about to be computed, newest first. Must be the caller's one list of them.
        fewest: The fewest elements an expression's operations run over for it to be read.
        alone: Whether one operation by itself counts as an expression whatever its shape.
        share: Whether an intermediate read more than once inside one expression is put inside it (`_share`).
        in_one_run: When `share` is True, whether sharing is limited to expressions in one run of memory.
        skip: Node numbers already planned in an earlier pass of this computation, or None.
        held: Optional explicit set of held node numbers instead of refcount inspection.
        inexact: Whether clean-room inexact math steps are eligible. Defaults to `_inexact_enabled`.
        most_paths: What an expression with shared intermediates is limited to. Defaults to `MOST_SHARED_PATHS`.

    Returns:
        (the expressions found, the numbers of the nodes inside them).
    """
    finder = _Finder(todo, fewest, skip=skip, held=held, inexact=inexact)
    found = []
    for node in todo:
        if node.number in finder.inside or node.number in finder.skip:
            continue
        mark = len(finder.journal)
        expression = finder.expression(node)
        if expression is not None and (alone or count_operations(expression.term) > 1 or expression.result == Result.STORE
                                       or worth_alone(expression)):
            found.append(expression)
        else:
            finder.give_up(mark)
    if share:
        shared = {number: count for number, count in finder.uses.items()
                  if count >= 2 and number not in finder.held and number not in finder.skip}
        if shared:
            found = _share(found, shared, in_one_run, finder.inside,
                           MOST_SHARED_PATHS if most_paths is None else most_paths)
    return found, finder.inside


def _has_non_dense_operand(todo: list[Node]) -> bool:
    """Return True when any pending node in `todo` reads a non-dense node.

    Kept as a separate function so no `Node` loop variable remains alive in
    `find()`'s frame when `held_among` checks reference counts.
    """
    for node in todo:
        if node.rep != RepKind.DENSE:
            return True
        for arg in node.args:
            if type(arg) is Node and arg.rep != RepKind.DENSE:
                return True
    return False


def find(todo: list[Node], fewest: int = 1, alone: bool = False, share: bool = False,
         in_one_run: bool = True, most_paths: int | None = None) -> tuple[list[Expression], set[int]]:
    """Read the expressions off the nodes one computation is about to take.

    Args:
        todo: The pending nodes about to be computed, newest first, as `evaluate` lists them: a node is then met
            before the nodes it reads, so the largest tree it is the top of is read before any part of it. The
            caller's one list of them, since references are counted (`held_among`).
        fewest: The fewest elements an expression's operations run over for it to be read.
        alone: Whether one operation by itself counts as an expression whatever its shape. Not for a
            computation, where NumPy's own call is the way to make one operation unless it would make it a
            row of a few elements at a time (`worth_alone`); it does for the oracle of a kernel of one operation.
        share: Whether an intermediate read more than once, all of its readers in one expression and held by
            nothing else, is put inside that expression (`_share`).
        in_one_run: When `share` is True, whether sharing is limited to expressions whose operands are all known
            to lie in one run of memory.
        most_paths: What an expression with shared intermediates is limited to. Defaults to `MOST_SHARED_PATHS`.

    Returns:
        (the expressions of two operations or more, with those of one
        that count; the numbers of the nodes inside them). Each node is in
        one expression at most; a node inside one is not the root of
        another.
    """
    if (_symbolic_enabled or _compressed_ops_enabled) and _has_non_dense_operand(todo):
        expressions, inside = _find_python(todo, fewest, alone, share, in_one_run, most_paths=most_paths)
        for expression in expressions:
            terms = list(terms_of(expression.term))
            if expression.signature is None:
                expression.signature = _signature(expression.term)
            if expression.nodes is None:
                all_nodes = [node for term in terms for node in (term.node, *term.extra)]
                expression.nodes = tuple(sorted(all_nodes, key=_number))
            if expression.errstates is None:
                seen: dict[int, Any] = {}
                for term in terms:
                    seen[id(term.node.errstate)] = term.node.errstate
                    for extra in term.extra:
                        seen[id(extra.errstate)] = extra.errstate
                expression.errstates = tuple(seen.values())
        return expressions, inside
    core = _reading_core()
    if core is not None:
        return core.find(todo, fewest, alone, share, in_one_run, MOST_SHARED_PATHS if most_paths is None else most_paths)
    return _find_python(todo, fewest, alone, share, in_one_run, most_paths=most_paths)


def _number(node: Node) -> int:
    """Return a node's number, to sort by."""
    return node.number


def _elements(shape: tuple[int, ...]) -> int:
    """Count the elements of an array of a shape.

    Args:
        shape: A shape whose lengths are all known.

    Returns:
        Their product.
    """
    count = 1
    for length in shape:
        count *= length
    return count


def count_operations(part: Term | Leaf) -> int:
    """Count the operations of a tree.

    Args:
        part: A tree or a leaf.

    Returns:
        How many different terms it has. A term that is under two others, an intermediate read twice that
        `_share` put inside, is one operation.
    """
    return sum(1 for _ in terms_of(part))


def count_nodes(part: Term | Leaf) -> int:
    """Count all nodes represented by a tree, including extra folded nodes (such as `floor` inside `Op.FRAC`).

    Args:
        part: A tree or a leaf.

    Returns:
        Total count of unique term nodes plus their `extra` nodes.
    """
    return sum(1 + len(term.extra) for term in terms_of(part))


@dataclass(frozen=True, slots=True)
class Shape:
    """A tree cut out of an expression: the operations one kernel call would make."""

    # Its name: the operations as written, with numbered leaves, such as "add(mul(S0,V0),V1)".
    name: str
    # The term at its top.
    top: Term
    # What each leaf of the name is, in the order of their numbers within each kind: a term whose value is read as
    # an array, or a leaf of the expression.
    vectors: tuple
    scalars: tuple
    # The terms whose operations it makes, the top first.
    terms: tuple

    @property
    def operations(self) -> int:
        """How many operations it has."""
        return len(self.terms)


def _cuts(part: Term | Leaf, budget: int) -> Iterator[tuple[Any, int]]:
    """List the ways to cut a tree off below a term, within a number of operations.

    Args:
        part: A tree or a leaf of an expression.
        budget: The most operations the cut tree may have.

    Yields:
        (the cut tree, its operations). The cut tree is a nested tuple
        `(op, parts, term)` where it keeps an operation, and the leaf or the
        term itself where it reads a value: a term kept whole stands for
        the array it gives.
    """
    if type(part) is Leaf:
        yield part, 0
        return
    if part.op not in MASKS:
        yield part, 0  # A comparison gives a mask, which no kernel reads as an array: it is kept or nothing is.
    if budget < 1:
        return
    for parts, used in _combinations(part.operands, budget - 1):
        yield (part.op, parts, part), used + 1


def _combinations(operands: tuple, budget: int) -> Iterator[tuple[tuple, int]]:
    """List the ways to cut each of several operands, within one budget for all.

    Args:
        operands: The operands of one term.
        budget: The most operations the cut operands may have together.

    Yields:
        (one cut per operand, the operations they have together).
    """
    if not operands:
        yield (), 0
        return
    for first, used in _cuts(operands[0], budget):
        for rest, more in _combinations(operands[1:], budget - used):
            yield (first,) + rest, used + more


def _structure(cut: Any) -> str:
    """Write a cut tree without numbering its leaves, to order the operands of a commutative operation by.

    Args:
        cut: A cut tree from `_cuts`.

    Returns:
        Text such as "mul(S,V)".
    """
    if type(cut) is Leaf:
        return cut.kind
    if type(cut) is Term:
        return LeafKind.VECTOR
    op, parts, _ = cut
    texts = [_structure(part) for part in parts]
    if op in COMMUTATIVE:
        texts.sort()
    return f"{op}({','.join(texts)})"


def _named(cut: Any, vectors: list, scalars: list, terms: list) -> str:
    """Write a cut tree with its leaves numbered in the order they are met, collecting what each leaf is.

    Args:
        cut: A cut tree from `_cuts`.
        vectors: The values read as arrays so far; grows.
        scalars: The numbers read so far; grows.
        terms: The terms whose operations the tree keeps, so far; grows.

    Returns:
        The tree's name. The operands of a commutative operation are
        written in the order of their structure, so `c + a * b` and
        `a * b + c` have one name.
    """
    if type(cut) is Leaf and cut.kind == LeafKind.SCALAR:
        scalars.append(cut)
        return f"{LeafKind.SCALAR}{len(scalars) - 1}"
    if type(cut) is Leaf or type(cut) is Term:
        # Each place an array is read is a leaf of its own, even where two read one array: a kernel takes a
        # pointer per leaf, and may be given the same one twice. So `a + s * a` is served by the kernel of
        # `a + s * b`, and a shape's name does not depend on which of its arrays happen to be the same.
        vectors.append(cut)
        return f"{LeafKind.VECTOR}{len(vectors) - 1}"
    op, parts, term = cut
    terms.append(term)
    if op in COMMUTATIVE:
        parts = sorted(parts, key=_structure)
    return f"{op}({','.join(_named(part, vectors, scalars, terms) for part in parts)})"


def shapes_at(term: Term, most: int = MOST_OPERATIONS) -> list[Shape]:
    """List the trees of two operations or more that can be cut out of an expression with a term at their top.

    Args:
        term: A term of an expression.
        most: The most operations a tree may have.

    Returns:
        One `Shape` per tree.
    """
    found = []
    for cut, used in _cuts(term, most):
        if used < 2:
            continue
        found.append(_shape(cut))
    return found


def _shape(cut: Any) -> Shape:
    """Name a cut tree and collect what it reads and what it keeps.

    Args:
        cut: A cut tree from `_cuts` that keeps its top term.

    Returns:
        The shape.
    """
    vectors: list = []
    scalars: list = []
    terms: list = []
    name = _named(cut, vectors, scalars, terms)
    return Shape(name, cut[2], tuple(vectors), tuple(scalars), tuple(terms))


def whole_shape(expression: Expression) -> Shape:
    """Return the shape that keeps every operation of an expression.

    Args:
        expression: An expression.

    Returns:
        The shape, whose name is the expression's.
    """
    return _shape(_whole(expression.term))


def terms_of(part: Term | Leaf) -> Iterator[Term]:
    """List the terms of a tree, the top first.

    Args:
        part: A tree or a leaf.

    Yields:
        Each term, once: one that is under two others (`_share`) is listed where it is first met.
    """
    seen: set[int] = set()
    stack = [part]
    while stack:
        each = stack.pop()
        if type(each) is Term and id(each) not in seen:
            seen.add(id(each))
            yield each
            stack.extend(reversed(each.operands))


def canonical(expression: Expression) -> str:
    """Name a whole expression as a pattern would be named.

    Args:
        expression: An expression.

    Returns:
        The name of the tree that keeps every operation.
    """
    return whole_shape(expression).name


def _whole(part: Term | Leaf) -> Any:
    """Cut nothing off a tree: the cut tree that keeps every operation.

    Args:
        part: A tree or a leaf.

    Returns:
        The tree in the form `_cuts` yields.
    """
    if type(part) is Leaf:
        return part
    return part.op, tuple(_whole(operand) for operand in part.operands), part


@dataclass(frozen=True, slots=True)
class Pattern:
    """A shape of the library as a tree, to hold against the terms of an expression."""

    # The operation's name, or empty for a leaf.
    op: str
    # The operation's operands, as patterns.
    parts: tuple = ()
    # For a leaf: what it reads, and its number among the shape's leaves of that kind. None for an operation.
    kind: LeafKind | None = None
    place: int = 0


def parse(name: str) -> Pattern:
    """Read a shape's name as a tree.

    Args:
        name: A name as `whole_shape` writes one, such as "add(V0,mul(S0,V1))".

    Returns:
        The tree.
    """
    return _parse(name, 0)[0]


def _parse(text: str, start: int) -> tuple[Pattern, int]:
    """Read one operation or leaf of a shape's name.

    Args:
        text: The name.
        start: Where the operation or leaf begins.

    Returns:
        (the tree, the place in the text after it).
    """
    end = start
    while end < len(text) and text[end] not in "(,)":
        end += 1
    word = text[start:end]
    if end == len(text) or text[end] != "(":
        return Pattern("", (), LeafKind(word[0]), int(word[1:])), end
    parts = []
    at = end + 1
    while True:
        part, at = _parse(text, at)
        parts.append(part)
        at += 1  # Past the comma after the operand, or the bracket that closes the operation.
        if text[at - 1] == ")":
            return Pattern(word, tuple(parts)), at


def _fits(pattern: Pattern, part: Term | Leaf, vectors: list, scalars: list, terms: list,
          stop: frozenset[int] | None = None) -> bool:
    """Hold a pattern against part of an expression.

    Args:
        pattern: A pattern, or part of one.
        part: A term or a leaf of an expression.
        vectors: What the pattern's vector leaves read, by their numbers; filled in where the pattern fits.
        scalars: The same for its scalar leaves.
        terms: The terms whose operations the pattern makes; grows where it fits.
        stop: Node numbers that may be the top of a tile but must not be absorbed as interior terms.

    Returns:
        True when the pattern fits. A vector leaf fits an array the
        expression reads and any term that gives one, whose value is then
        computed first; a scalar leaf fits a number alone. The operands of
        a commutative operation are tried in both orders. Where it does
        not fit, `terms` is as it was; leaves filled in on the way are
        left, and are written again by whatever fits later.
    """
    if not pattern.op:
        if pattern.kind == LeafKind.SCALAR:
            if type(part) is not Leaf or part.kind != LeafKind.SCALAR:
                return False
            scalars[pattern.place] = part
            return True
        if type(part) is Leaf:
            if part.kind != LeafKind.VECTOR:
                return False
        elif part.op in MASKS:
            return False  # A comparison gives a mask, which no kernel reads as an array.
        vectors[pattern.place] = part
        return True
    if type(part) is not Term or part.op != pattern.op:
        return False
    if stop and terms and part.node.number in stop:
        return False
    parts, operands = pattern.parts, part.operands
    if len(parts) != len(operands):
        return False
    mark = len(terms)
    terms.append(part)
    for sub, operand in zip(parts, operands):
        if not _fits(sub, operand, vectors, scalars, terms, stop):
            break
    else:
        return True
    del terms[mark + 1:]
    if (pattern.op in COMMUTATIVE and _fits(parts[0], operands[1], vectors, scalars, terms, stop)
            and _fits(parts[1], operands[0], vectors, scalars, terms, stop)):
        return True
    del terms[mark:]
    return False


@dataclass(frozen=True, slots=True)
class Entry:
    """One shape of the library, ready to be held against expressions."""

    # The shape's name and the same as a tree.
    name: str
    pattern: Pattern
    # What computes it.
    kernel: Any
    # How many vector leaves and scalar leaves the shape has.
    vectors: int
    scalars: int
    # What each operand of the shape's top operation is: an operation's name, LeafKind.VECTOR or LeafKind.SCALAR. And the same
    # with the two operands the other way round, for a top operation whose operands may be in either order; else None.
    heads: tuple[str, ...] = ()
    turned: tuple[str, ...] | None = None


def index(library: dict[str, Any]) -> dict[str, list[Entry]]:
    """Arrange a library by the operation at the top of each shape, which is what a term is looked up by.

    Args:
        library: Shape name -> what computes it.

    Returns:
        Operation name -> the entries whose shape has it at the top, the largest shapes first.
    """
    by_top: dict[str, list[Entry]] = {}
    for name, kernel in library.items():
        pattern = parse(name)
        heads = tuple(part.op or part.kind for part in pattern.parts)
        turned = heads[::-1] if pattern.op in COMMUTATIVE and len(heads) == 2 and heads[0] != heads[1] else None
        entry = Entry(name, pattern, kernel, name.count(LeafKind.VECTOR), name.count(LeafKind.SCALAR), heads, turned)
        by_top.setdefault(pattern.op, []).append(entry)
    for entries in by_top.values():
        entries.sort(key=lambda entry: entry.name.count("("), reverse=True)
    return by_top


@dataclass(frozen=True, slots=True)
class Tile:
    """One kernel call of a tiling: a shape of the library, placed on an expression."""

    # The shape as placed: its top term and what its leaves read.
    shape: Shape
    # The library's entry for the shape's name.
    kernel: Any


def tile(term: Term, library: dict[str, list[Entry]],
         stop: frozenset[int] | None = None) -> tuple[int, dict[int, Tile]]:
    """Cover a tree with shapes of a library, by the fewest passes over memory.

    Every operation is computed by one pass: a tile's, or NumPy's own call
    for an operation no tile covers. The fewest passes are found from the
    leaves up: at each term, every shape of the library with that term's
    operation at its top is held against the tree.

    Args:
        term: The top of an expression, or of part of one.
        library: The library, from `index`.
        stop: Node numbers that may be the top of a tile but must not be absorbed as interior terms.

    Returns:
        (the number of passes, the tiles by the number of the node at each
        tile's top). A term that is the top of no tile is computed by its
        node's own call.
    """
    best: dict[int, tuple[int, Tile | None]] = {}
    total = _passes(term, library, best, stop)
    tiles: dict[int, Tile] = {}
    _collect(term, best, tiles, set())
    return total, tiles


def _passes(part: Term, library: dict[str, list[Entry]], best: dict[int, tuple[int, Tile | None]],
            stop: frozenset[int] | None = None) -> int:
    """Find the fewest passes for the tree below a term, remembering how.

    A function of the module and not one made inside `tile`: a function
    that calls itself through a name of the function it was made in is part
    of a cycle of references, which Python frees only when its collector
    next runs. Everything a tiling touches would stay alive until then, the
    nodes of the expression and the arrays they read among them.

    Args:
        part: A term of the expression.
        library: The library, from `index`.
        best: The answers so far, by the identity of the term: (passes, the tile at its top or None).
        stop: Node numbers that may be the top of a tile but must not be absorbed as interior terms.

    Returns:
        The number of passes.
    """
    known = best.get(id(part))
    if known is not None:
        return known[0]
    cost = 1
    for operand in part.operands:
        if type(operand) is Term:
            cost += _passes(operand, library, best, stop)
    choice: tuple[int, Tile | None] = (cost, None)
    found = tuple(operand.op if type(operand) is Term else operand.kind for operand in part.operands)
    for entry in library.get(part.op, ()):
        # Most shapes cannot fit, and it shows in the operands of their top operation, without a walk of the tree.
        if entry.heads != found and not _may_fit(entry.heads, found) \
                and (entry.turned is None or not _may_fit(entry.turned, found)):
            continue
        vectors: list = [None] * entry.vectors
        scalars: list = [None] * entry.scalars
        terms: list = []
        if not _fits(entry.pattern, part, vectors, scalars, terms, stop):
            continue
        cost = 1
        for vector in vectors:
            if type(vector) is Term:
                cost += _passes(vector, library, best, stop)
        # As many passes with a kernel as without: the kernel, whose pass is a step of a program and stays in the
        # cache. Among kernels the first that is cheapest, and the library has the largest shapes first.
        if cost < choice[0] or (cost == choice[0] and choice[1] is None):
            choice = (cost, Tile(Shape(entry.name, part, tuple(vectors), tuple(scalars), tuple(terms)), entry.kernel))
    best[id(part)] = choice
    return choice[0]


def _may_fit(heads: tuple[str, ...], found: tuple[str, ...]) -> bool:
    """Say whether a shape's top operation could take a term's operands, by what each operand is.

    Args:
        heads: What the shape has for each operand: an operation's name, LeafKind.VECTOR or LeafKind.SCALAR.
        found: What the term has: an operation's name for a term, LeafKind.VECTOR or LeafKind.SCALAR for something read.

    Returns:
        False when some operand cannot fit: an operation where the term
        has another or none, a number where the term has none, or an array
        where the term has a number or a mask. True otherwise, which does
        not say that the shape fits; `_fits` does.
    """
    if len(heads) != len(found):
        return False
    for wanted, there in zip(heads, found):
        if wanted != there and (wanted != LeafKind.VECTOR or there == LeafKind.SCALAR or there in MASKS):
            return False
    return True


def _collect(part: Term, best: dict[int, tuple[int, Tile | None]], tiles: dict[int, Tile], seen: set[int]) -> None:
    """Walk the chosen tiling from a term down, collecting its tiles.

    Args:
        part: A term of the expression.
        best: What `_passes` found.
        tiles: The tiles by the number of the node at each one's top; grows.
        seen: The identities of the terms collected so far; grows. A term under two others (`_share`) is walked
            once, or a chain of shared intermediates would be walked twice as often for each it is long.
    """
    if id(part) in seen:
        return
    seen.add(id(part))
    chosen = best[id(part)][1]
    if chosen is None:
        below = [operand for operand in part.operands if type(operand) is Term]
    else:
        tiles[part.node.number] = chosen
        below = [vector for vector in chosen.shape.vectors if type(vector) is Term]
    for operand in below:
        _collect(operand, best, tiles, seen)


# ---- The library: one kernel per shape, each shape read off its kernel's own oracle. ----

# The arrays and numbers a kernel's oracle is run on to read its shape: their values are never computed. The
# numbers are no whole numbers, since a whole exponent or factor can be a different operation.
PROBE_LENGTH, PROBE_NUMBER, PROBE_STEP = 4, 1.3, 0.25
# How the name of a shape that ends in a sum, and in a mean, starts.
SUM_PREFIX, MEAN_PREFIX = "sum(", "mean("


class NoPattern(ValueError):
    """Raised for a kernel whose oracle is not one expression of operations a kernel can make."""


@dataclass(frozen=True, slots=True)
class Kernel:
    """One fused kernel, as the entry of a shape in the library."""

    # The kernel's name.
    name: str
    # Its place in the table of `_fused`.
    index: int
    # For each array the kernel takes, in the order of its arguments, the number of the shape's vector leaf it reads.
    vectors: tuple[int, ...]
    # The same for its numbers and the shape's scalar leaves.
    scalars: tuple[int, ...]
    # True for a kernel that returns one number.
    reduces: bool
    # True for the entry of a mean, which is the kernel's sum divided by the number of elements.
    mean: bool = False


def pattern_of(oracle: Any, vectors: int, scalars: int,
               dtype: np.dtype = FLOAT64) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Read the shape a kernel computes off its oracle, by running the oracle on lazy arrays.

    The oracle is the NumPy expression the judge holds the kernel to. Run
    on lazy arrays it writes the graph of that expression, and the shape of
    that graph is the pattern the kernel serves: the specification is its
    own pattern, and the two cannot disagree.

    Args:
        oracle: The spec's oracle: `oracle(*arrays, *numbers)`.
        vectors: How many arrays it takes.
        scalars: How many numbers it takes after them.
        dtype: Element type of the probe arrays (`FLOAT64` or `FLOAT32`).

    Returns:
        (the shape's name, for each array argument the number of the vector
        leaf it is, for each number argument the number of the scalar leaf).

    Raises:
        NoPattern: When the oracle's graph is not one expression that keeps every operation.
    """
    arrays = [array.wrap(np.full(PROBE_LENGTH, 1.0 + place, dtype=dtype)) for place in range(vectors)]
    numbers = [PROBE_NUMBER + PROBE_STEP * place for place in range(scalars)]
    result = oracle(*arrays, *numbers)
    if not isinstance(result, array.LazyArray) or not result._node.pending:
        raise NoPattern("the oracle computed its result: an operation in it is not deferred")
    root = result._node
    todo = evaluate._needed([root])
    expressions, _ = find(todo, alone=True)
    if len(expressions) != 1 or expressions[0].root is not root or count_nodes(expressions[0].term) != len(todo):
        raise NoPattern("the oracle is not one expression of operations a kernel can make")
    expression = expressions[0]
    shape = whole_shape(expression)
    nodes = [lazy._node for lazy in arrays]
    read_vectors = [expression.operands[leaf.place] for leaf in shape.vectors]
    read_scalars = [expression.operands[leaf.place] for leaf in shape.scalars]
    # By identity for the arrays: two lazy arrays are never equal to Python, they give a lazy array of booleans.
    vector_order = tuple(_place_of(node, read_vectors, by_identity=True) for node in nodes)
    scalar_order = tuple(_place_of(number, read_scalars, by_identity=False) for number in numbers)
    if len(read_vectors) != vectors or len(read_scalars) != scalars:
        raise NoPattern("the oracle reads an argument twice, or a number that is not an argument")
    return shape.name, vector_order, scalar_order


def _place_of(argument: Any, read: list, by_identity: bool) -> int:
    """Find which leaf of a shape reads one argument of an oracle.

    Args:
        argument: The node of an array the oracle was given, or a number it was given.
        read: What the shape's leaves of that kind read, in the order of their numbers.
        by_identity: Whether a leaf reads the argument when it is the same object, and not merely equal to it.

    Returns:
        The leaf's number.

    Raises:
        NoPattern: When no leaf reads the argument.
    """
    for place, operand in enumerate(read):
        if operand is argument or (not by_identity and operand == argument):
            return place
    raise NoPattern("the oracle does not read every one of its arguments")


# The module that calls the kernels, once `enable` has imported it.
_fused: Any = None
# The libraries in use: shape name -> kernel. Empty until `enable` has loaded them.
# `LIBRARY` and `LIBRARY_F32` hold strictly bit-exact kernels only; the `_INEXACT`
# tables add the clean-room SIMD math steps enabled under `inexact=True`.
LIBRARY: dict[str, Kernel] = {}
LIBRARY_F32: dict[str, Kernel] = {}
LIBRARY_INEXACT: dict[str, Kernel] = {}
LIBRARY_F32_INEXACT: dict[str, Kernel] = {}
# The same arranged for `tile`.
_BY_TOP: dict[str, list[Entry]] = {}
_BY_TOP_F32: dict[str, list[Entry]] = {}
_BY_TOP_INEXACT: dict[str, list[Entry]] = {}
_BY_TOP_F32_INEXACT: dict[str, list[Entry]] = {}
# The calls that wait for a kernel, worked out once when the library is loaded and handed to the core at every
# `enable`: (the callables a kernel makes, those of them that are comparisons a kernel selects by). `enable` is
# called for every run of a program that is timed, and reading the comparisons off the library's eighty names
# took 0.26 ms each time, which was a fifth of a program that takes 1.3 ms.
_WAITS: tuple[frozenset, frozenset] = (frozenset(), frozenset())
_WAITS_INEXACT: tuple[frozenset, frozenset] = (frozenset(), frozenset())
# Runtime flag mirroring `enable(inexact=...)`.
_inexact_enabled: bool = False


def _load_fused_metadata() -> list[dict[str, Any]] | None:
    """Read precomputed fused kernel metadata installed in `hotkernels/fused_kernels.json`.

    Returns:
        List of metadata dicts in `KERNELS[]` order, or None when the JSON file
        is not present (such as an unbuilt checkout).
    """
    import json
    from importlib import resources

    try:
        data_file = resources.files("hotkernels").joinpath("fused_kernels.json")
        if data_file.is_file():
            return json.loads(data_file.read_text())
    except (ImportError, OSError, ValueError) as error:
        # The library is loaded in the first recording of replay, which a signal handler may interrupt.
        from .replay_surroundings import pass_on_foreign

        pass_on_foreign(error)
        return None
    return None


def load_library(module: Any, dtype: str = "f64", include_inexact: bool = False) -> dict[str, Kernel]:
    """Read the shape of every kernel of `dtype` that the built module has.

    Prefers the precomputed `hotkernels/fused_kernels.json` table shipped in
    the package so wheels need neither `judge` nor runtime oracle probing.

    Args:
        module: `_fused`, built from the kernels' directories.
        dtype: Element type tag to load (`"f64"` or `"f32"`).
        include_inexact: When True, also include inexact clean-room math step entries.

    Returns:
        Shape name -> kernel. A kernel that sums has a second entry for the
        mean of the same expression.
    """
    table = {row[0]: place for place, row in enumerate(module.kernels())}
    meta = _load_fused_metadata()
    found: dict[str, Kernel] = {}
    if meta is not None:
        for entry in meta:
            if entry["dtype"] != dtype or entry["name"] not in table:
                continue
            if entry.get("inexact", False) and not include_inexact:
                continue
            name = entry["pattern"]
            vectors = tuple(entry["vector_order"])
            scalars = tuple(entry["scalar_order"])
            reduces = bool(entry["reduces"])
            kernel = Kernel(entry["name"], table[entry["name"]], vectors, scalars, reduces)
            found[name] = kernel
            if name.startswith(SUM_PREFIX):
                found[MEAN_PREFIX + name[len(SUM_PREFIX):]] = Kernel(
                    entry["name"], kernel.index, vectors, scalars, True, mean=True
                )
        return found
    return found


# ---- Planning one computation, and computing its groups. ----

# The fewest elements an expression has for its operations to be fused. Below it the calls are left to NumPy:
# reading an expression off the graph costs about two microseconds a node, and a pass of NumPy's over fewer
# elements than this costs no more than that, so there is nothing to win back. Kept by the corpus's two loops of
# stencils just above it (issue 311): raised above 39,204 or 65,536 it costs `wave` or `gray_scott` its 1.38x or
# 1.41x; at 16,384 they are the same (docs/lazy-fusion-design.md, "Planning").
MIN_ELEMENTS = 32_768
# The elements of a block of a program (`_fused.program`): what the kernels of an expression pass from one to
# the next is this long, so that it stays in the first-level cache whatever the arrays' size.
BLOCK_ELEMENTS = 4096
# What `_fused.program` takes at most: steps, arrays or numbers read, and buffers. As `_fused.c` has them.
MOST_STEPS, MOST_OPERANDS, MOST_BUFFERS = 512, 128, 64
# Where a program's last step writes: the program's result. And the place of a program's first buffer while its
# steps are written, counted down from here, before the count of its operands is known.
RESULT, BUFFERS = -1, -2
# The programs of the expressions planned so far, by result kind and the signature of the tree: (steps, how
# many arrays, the kernels' names, where each thing read is among the expression's operands). At most this many.
_RECIPES: dict[tuple, tuple] = {}
RECIPE_LIMIT = 4096
# Whether an expression with an intermediate inside it makes a program larger than `_fused` takes, by the same key.
_TOO_LARGE: dict[tuple, bool] = {}
# Cached `_fused.compile_program` capsules keyed by `(steps, arrays, numbers_given)`.
_COMPILED_PROGRAMS: dict[tuple, Any] = {}
# Sentinel distinguishing cache misses from cached `None` entries.
_MISSING = object()
# Leaf lock protecting planner recipe/program/errstate caches shared between `_on_deferred` and `evaluate`.
# Strict lock order: `graph.LOCK` -> `graph._WARN_HOOK_LOCK` -> `_ASYNC_LOCK` -> `_CACHE_LOCK`.
_CACHE_LOCK = threading.Lock()


def compile_steps(steps: tuple, arrays: int, numbers_given: int) -> Any:
    """Return a cached C `CompiledProgram` capsule for `steps`, or None if unavailable.

    Args:
        steps: Program steps tuple as `_fused.program` takes them.
        arrays: Number of array operands read by the program.
        numbers_given: Number of scalar operands read by the program.

    Returns:
        A `hotkernels_fused_program` PyCapsule, or None when `_fused.compile_program` is unavailable.
    """
    if _fused is None or not steps or not hasattr(_fused, "compile_program"):
        return None
    key = (steps, arrays, numbers_given)
    compiled = _COMPILED_PROGRAMS.get(key)
    if compiled is None:
        with _CACHE_LOCK:
            compiled = _COMPILED_PROGRAMS.get(key)
            if compiled is None:
                if len(_COMPILED_PROGRAMS) >= RECIPE_LIMIT:
                    _COMPILED_PROGRAMS.clear()
                compiled = _fused.compile_program(steps, arrays, numbers_given)
                _COMPILED_PROGRAMS[key] = compiled
    return compiled
# The place of something a program reads that is none of its expression's operands.
UNPLACED = -1
# How many arrays each kernel reads, by its place in the table of `_fused`. Filled by `enable`.
LIBRARY_VECTORS: dict[int, int] = {}
# Which floating-point exceptions each kernel can raise, by its place in the table of `_fused`. Filled by `enable`.
LIBRARY_RAISES: dict[int, int] = {}
# Kernel indices whose assembled ARM64 source uses non-temporal loads (`ldnp`). On Apple Silicon, reading an
# aliased operand with `ldnp` and immediately storing to the same cache line stalls ~10x, so whole-array
# in-place overwrites and dead-operand lending are skipped for groups containing these kernels.
LIBRARY_NON_TEMPORAL: set[int] = set()
# Whether to use block-guarded L1 scratch + memcpy for whole-array in-place writes and dead-operand lending when
# a raisable exception is watched under `'warn'`. On Linux (glibc), avoiding `np.empty()` saves `mmap` page faults
# and wins across programs; on macOS, the allocator already reuses warm freed pages so the L1 `memcpy` adds
# ~15% overhead unless a second DRAM pass (`Result.STORE` / `assign_rows`) is eliminated.
GUARD_WHOLE = sys.platform != "darwin"
# Floating-point exceptions each operation of a pattern can raise, by the names `_EXCEPTIONS` maps.
# Pure sign/bit manipulations (`neg`, `abs`, `where`) raise none; `add`/`sub`/`mul`/`sq` never raise `divide`;
# `max`/`min`/comparisons/`sqrt` can only raise `invalid` (e.g. signaling NaN or negative root).
_OP_EXCEPTIONS: dict[str, tuple[str, ...]] = {
    Op.NEG: (),
    Op.ABS: (),
    Op.WHERE: (),
    Op.MAX: ("invalid",),
    Op.MIN: ("invalid",),
    Op.GT: ("invalid",),
    Op.GE: ("invalid",),
    Op.LT: ("invalid",),
    Op.LE: ("invalid",),
    Op.EQ: ("invalid",),
    Op.NE: ("invalid",),
    Op.SQRT: ("invalid",),
    Op.FLOOR: ("invalid",),
    Op.FRAC: ("invalid",),
    Op.ADD: ("invalid", "over", "under"),
    Op.SUB: ("invalid", "over", "under"),
    Op.MUL: ("invalid", "over", "under"),
    Op.SQ: ("invalid", "over", "under"),
    Op.DIV: ("invalid", "divide", "over", "under"),
    Op.COS: ("invalid", "under"),
    Op.SIN: ("invalid", "under"),
    Op.EXP: ("invalid", "over", "under"),
    Op.LOG: ("invalid", "divide"),
    Op.TANH: (),
    Op.CBRT: ("invalid", "under"),
    Op.TAN: ("invalid", "under"),
    Op.LOG1P: ("invalid", "divide", "under"),
    Op.ARCTAN2: ("invalid", "under"),
    Op.POW: ("invalid", "divide", "over", "under"),
    Op.HYPOT: ("invalid", "over", "under"),
    Op.SUM: ("invalid", "over", "under"),
    Op.MEAN: ("invalid", "over", "under"),
}
# Sentinel returned by `_Group._elementwise` when a block-guarded walk stopped after committing earlier blocks
# and `_replay_tail` finished the untouched suffix through NumPy's own calls.
_REPLAYED = -2
# With fusion on, a call that gives fewer elements than this is made as the graph is built, not written as a
# node (`array.at_once_below`). The same count as MIN_ELEMENTS: below it nothing is planned, so a node would only
# cost its writing and its computing. Read by `enable`.
AT_ONCE_BELOW = MIN_ELEMENTS
# Whether a small element-by-element call is made by the loop NumPy would run for it (`array.call_loops`;
# docs/lazy-replay-design.md, stage 1). Read by `enable`; False is for measuring what it gives.
CALL_LOOPS = True
# Whether single elements are read and written, and numbers added and compared, by the C core's own roads
# (`array.quick_numbers`; docs/lazy-replay-design.md, stage 3). Read by `enable`; False is for measuring.
QUICK_NUMBERS = True
# Whether a number those roads make is handed to the program as NumPy's own scalar and not inside a lazy array.
# Read by `enable`; False is for measuring.
BARE_NUMBERS = True
# Whether a fresh array with fewer than `AT_ONCE_BELOW` elements is handed to the program as NumPy's own `ndarray`
# and not inside a lazy array (`array.bare_arrays`). Read by `enable`; False is for measuring.
BARE_ARRAYS = True
# Whether `enable()` installs the capped mmap buffer pool (`PyDataMem_Handler` in `_fused.c`) for large array
# allocations (>= 256 KiB). On Linux (glibc), freed large arrays are returned to the OS and refaulted; on macOS,
# libmalloc already caches freed large allocations with zero page faults. Read by `enable`; override via `pool=`.
POOL = sys.platform != "darwin"
# Default maximum bytes held in the buffer pool (live + cached) before overflow falls through to the system allocator.
# 512 MiB covers `veros_eos`, `hdiff`, `veros_isoneutral`, `veros_tke`, `salib_sobol`, `astropy_models`, and
# `black_scholes` at their large sizes while bounding resident pooled memory.
POOL_CAP_BYTES = 512 * 1024 * 1024
# Environment variable to enable async background dispatch of closed fused groups (issue 590).
ASYNC_ENV = "HOTKERNELS_ASYNC"
# Async background dispatch is opt-in and disabled by default so pure-NumPy workloads pay zero overhead.
DEFAULT_ASYNC_DISPATCH = False
# Minimum output element count for a closed group to be dispatched to the background worker.
DEFAULT_ASYNC_MIN_ELEMENTS = 32_768
# Maximum number of live in-flight async jobs before new boundaries wait for gather() or sync.
ASYNC_MAX_INFLIGHT = 64
# Hard cap on total un-gathered async jobs (including already-reaped finished jobs).
ASYNC_MAX_RETAINED = 1024
# Maximum entries retained in the lightweight elementwise depth tracker before clearing.
ASYNC_DEPTH_LIMIT = 8192
# Lines of the program remembered at most as ones whose kernel raised an exception NumPy reports.
FLAGGED_LIMIT = 4096
# The floating-point exceptions `_fused` reports, by the name `np.errstate` has for each. Filled by `enable`.
_EXCEPTIONS: dict[str, int] = {}
# What `np.errstate` calls leaving an exception unreported, and what it calls warning without raising or calling back.
IGNORED, WARNED = "ignore", "warn"


@dataclass
class Stats:
    """What fusion did, for the tools that measure it."""

    # Computations planned, and nanoseconds spent planning them.
    plans: int = 0
    planning_ns: int = 0
    # Expressions found, and those of them at least one kernel call was planned for.
    expressions: int = 0
    tiled: int = 0
    # Kernel calls made, by kernel name.
    calls: dict[str, int] = field(default_factory=dict)
    # Nodes computed inside a kernel call instead of by a call of their own.
    fused_nodes: int = 0
    # Kernel calls given up: the arrays were laid out in a way the kernels do not read, or an exception was
    # raised that NumPy would have reported.
    declined: int = 0
    flagged: int = 0
    # Writes turned into one NumPy call: into a whole array, and into part of one.
    whole_writes: int = 0
    part_writes: int = 0
    # Intermediates read more than once that were put inside the one expression that reads them.
    shared: int = 0
    # Fused elementwise groups that reused a dead operand's buffer instead of allocating a new output array.
    lent: int = 0

    def reset(self) -> None:
        """Start counting from nothing."""
        self.__init__()


# The one set of counters of the process.
STATS = Stats()


@dataclass
class AsyncStats:
    """Counters for opt-in async background dispatch of closed fused groups (issue 590)."""

    # Closed fused groups enqueued onto the background worker.
    submitted: int = 0
    # Async groups whose background result was accepted and installed at gather time.
    completed: int = 0
    # Total nanoseconds spent blocking in `_fused.async_wait`.
    waited_ns: int = 0
    # Async groups discarded because a watched floating-point flag fired.
    discarded_fp: int = 0
    # Async groups discarded because their root node was garbage-collected before gather().
    discarded_abandoned: int = 0
    # Candidate groups rejected before enqueueing or declined by `_fused`.
    declined_layout: int = 0
    # Async groups skipped by the worker because an upstream dependency faulted or declined.
    dep_faulted: int = 0
    # Async groups that chained directly onto another in-flight async job's buffer.
    chained: int = 0

    def reset(self) -> None:
        """Start counting from nothing."""
        self.__init__()


# Lock guarding all process-wide async dispatch bookkeeping (`_async_inflight`, `_async_depth`,
# `_guarded_inputs`, `_async_read_bases`, `ASYNC_STATS`, and `_AsyncJob` teardown fields).
# Never held across blocking `_fused.async_wait` / `_fused.async_drain` calls or across `graph.LOCK`.
_ASYNC_LOCK = threading.RLock()
# Process-wide counters for async background dispatch.
ASYNC_STATS = AsyncStats()
# Whether opt-in async background dispatch of closed fused groups is active.
_async_enabled: bool = DEFAULT_ASYNC_DISPATCH
# Minimum element count required to dispatch a closed group asynchronously.
_async_min_elements: int = DEFAULT_ASYNC_MIN_ELEMENTS
# Per-thread re-entrancy guard preventing `_on_deferred` from firing recursively on one thread.
_async_local = threading.local()
# Live in-flight async jobs keyed by root node number. Holds no strong reference to any `Node`.
_async_inflight: dict[int, "_AsyncJob"] = {}
# Approximate elementwise chain depth keyed by node number for detecting `MOST_DEPTH` cuts.
_async_depth: dict[int, int] = {}
# Write-guarded exposed plain ndarray inputs currently read by in-flight async jobs: id(arr) -> [arr, count].
_guarded_inputs: dict[int, list[Any]] = {}
# All array buffers (exposed and unexposed) currently read by in-flight async jobs: id(arr) -> [arr, count].
_async_read_bases: dict[int, list[Any]] = {}


def _fuse_before_fork() -> None:
    """Acquire fuse locks in strict order after `graph.LOCK` before `os.fork()`."""
    _ASYNC_LOCK.acquire()
    _CACHE_LOCK.acquire()


def _fuse_after_fork_parent() -> None:
    """Release fuse locks in reverse order in the parent after `os.fork()`."""
    _CACHE_LOCK.release()
    _ASYNC_LOCK.release()


def _fuse_after_fork_child() -> None:
    """Replace inherited fuse locks and thread-local re-entrancy state in a forked child."""
    global _ASYNC_LOCK, _CACHE_LOCK, _async_local
    _CACHE_LOCK = threading.Lock()
    _ASYNC_LOCK = threading.RLock()
    _async_local = threading.local()


graph._before_fork_hooks.append(_fuse_before_fork)
graph._after_fork_parent_hooks.append(_fuse_after_fork_parent)
graph._after_fork_hooks.append(_fuse_after_fork_child)

# The lines of the program whose kernel call raised a floating-point exception that NumPy reports. Such a call's
# result is dropped and NumPy's calls are made, so the expression is computed twice; a line that did it once is
# left to NumPy from then on, which is what a loop over data with an infinity or a division by zero needs. A
# line whose program was declined for the layout of its arrays is not remembered: its next turn may have others.
_flagged: set[graph.Origin] = set()
# The lines of the program whose program was run and kept where its result had to go into a copy of an array. At
# such a line's next turn the array is copied before the program runs, not after; see `_Group._elementwise`.
_kept: set[graph.Origin] = set()


def _leave_to_numpy(origin: graph.Origin | None) -> None:
    """Remember a line of the program as one whose expressions are NumPy's calls from now on.

    Args:
        origin: The line that wrote the node a group was to give the value of; None for a node without one.
    """
    with _CACHE_LOCK:
        if len(_flagged) >= FLAGGED_LIMIT:
            _flagged.clear()
        if origin is not None:
            _flagged.add(origin)


class _StoreCall:
    """What a write into part of an array calls once its one operation is made straight into the part.

    `x[i] = a + b` is, as written, the sum into a temporary and the
    temporary assigned into a copy of `x`. This makes the sum with the part
    of the copy as its `out=`: the same loop on the same operands, and no temporary.
    """

    __slots__ = ("target", "ufunc")

    def __init__(self, target: ViewOf, ufunc: np.ufunc) -> None:
        """Remember where the result goes and what makes it.

        Args:
            target: The part written into, as steps from the array.
            ufunc: The operation whose result is stored.
        """
        # The steps alone, under no node: a reference to the node of the old contents kept here would be
        # counted as a reader of them, and the write would never be made in place (`evaluate.reusable`).
        self.target = ViewOf(None, target.steps)
        self.ufunc = ufunc

    def __call__(self, old: np.ndarray, *values: Any) -> np.ndarray:
        """Make the operation into the part of a copy of what the array held.

        Args:
            old: The array's contents before the write.
            *values: The operation's operands.

        Returns:
            The array's contents after the write.
        """
        new, part = _copy_for(self.target, old)
        self.ufunc(*values, out=part)
        return new

    def in_place(self, old: np.ndarray, *values: Any) -> np.ndarray:
        """Make the operation into the part of the memory the array has.

        Args:
            old: The array's contents before the write, in an array nothing else will read.
            *values: The operation's operands. One that is a view of `old` may overlap the part; NumPy then
                computes as if it did not, which is what the assignment of a temporary gives.

        Returns:
            The same array, written into.
        """
        self.ufunc(*values, out=self.target.of(old))
        return old


def _copy_for(target: ViewOf, old: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Make the array a write gives, ready for the part to be written.

    Args:
        target: The part written into, as steps from the array.
        old: The array's contents before the write.

    Returns:
        (the new array, the part of it to write). The new array is a copy
        of the old one, as the write is defined. Where the part is all of
        it, every element is about to be written and nothing is copied: the
        new array is empty memory of the copy's layout.
    """
    new = np.empty_like(old) if target.of(old).size == old.size else old.copy(order=array.KEPT_ORDER)
    return new, target.of(new)


def assign_rows(part: np.ndarray, values: np.ndarray) -> None:
    """Assign an array into a part of another of the same shape: `part[...] = values`.

    NumPy's assignment calls its copying loop once for each row of a part
    that does not lie in one run, and for rows of a few elements the module
    copies them quicker (`_fused.assign`). Rows of `SHORT_ROW` elements or
    more, and whatever the module does not take, are NumPy's.

    Args:
        part: Where the values belong: a float64 array, usually a slice of one.
        values: What to put there, of the same shape.
    """
    if part.ndim > 1 and part.shape[-1] < SHORT_ROW and _fused is not None and _fused.assign(part, values):
        return
    part[...] = values


# How many operations a program has to have for each array the module copies or fills before a kernel reads it,
# when one of them is a value for each row that it fills in. Timed on the kinetic energy routine, whose arrays step
# over a time level: five operations on two such arrays and a value for each row took 3.99 ms for NumPy's 2.43 ms,
# and seventeen on three and one took 3.94 ms and 5.36 ms in the flux's two directions for 6.9 ms in each.
OPERATIONS_A_COPY = 3


def _copies(operands: tuple, shape: tuple[int, ...] | None = None) -> tuple[int, int]:
    """Count the arrays among a program's operands that the module would have to copy before a kernel can read them.

    An array that steps over elements, `tke[:, :, :, tau]` of a grid with
    a time level as its last axis, is copied into a run a block at a time,
    which costs about what a pass of NumPy's over it does: 458 µs for a
    million elements three apart. A program is worth that only when it
    saves more passes than it makes copies. One kernel of two operations
    that reads two such arrays replaces one pass by two copies, and timed
    0.6 ms slower than NumPy's two calls; thirteen operations that read
    three are 1.7 times NumPy's calls.

    When `shape` is given, axes of length 1 in `shape` are ignored before
    checking contiguity (matching `_fused.c`'s size-1 axis squeezing).
    Co-located 2/3/4-channel interleaved slices sharing the same
    `(itemsize, kept_strides)` with inner stride `2..4 * itemsize` are
    clustered as a single stepped stream.

    Args:
        operands: What the program reads: arrays and numbers.
        shape: Optional expression shape used to ignore size-1 axes.

    Returns:
        (how many different stepped streams need gathering, how many
        operands are one value for each row). The second is counted only when
        there is one of the first.
    """
    seen: set | None = None
    channel_buckets: dict[tuple, list[int]] | None = None
    filled: set | None = None
    for operand in operands:
        if type(operand) is not np.ndarray or not operand.ndim:
            continue
        if shape is not None and len(shape) >= operand.ndim:
            offset = len(shape) - operand.ndim
            kept_axes = [ax for ax in range(operand.ndim) if shape[offset + ax] != 1]
            if not kept_axes:
                continue
            kept_shape = tuple(operand.shape[ax] for ax in kept_axes)
            kept_strides = tuple(operand.strides[ax] for ax in kept_axes)
        else:
            kept_shape = operand.shape
            kept_strides = operand.strides
        if kept_shape[-1] == 1:
            if operand.size > 1:
                if filled is None:
                    filled = set()
                filled.add((operand.__array_interface__["data"][0], operand.strides))
        elif not any(stride == operand.itemsize and length > 1 for length, stride in zip(kept_shape, kept_strides)):
            # No kept dimension with length > 1 is a run of elements side by side.
            ptr = operand.__array_interface__["data"][0]
            last_stride = kept_strides[-1]
            itemsize = operand.itemsize
            if 0 < last_stride <= 4 * itemsize and last_stride % itemsize == 0 and last_stride > itemsize:
                if channel_buckets is None:
                    channel_buckets = {}
                key = (itemsize, kept_strides)
                channel_buckets.setdefault(key, []).append(ptr)
            else:
                if seen is None:
                    seen = set()
                seen.add((ptr, kept_strides))
    stepped = len(seen) if seen is not None else 0
    if channel_buckets is not None:
        for (itemsize, kept_strides), ptrs in channel_buckets.items():
            last_stride = kept_strides[-1]
            ptrs.sort()
            group_min = ptrs[0]
            stepped += 1
            for ptr in ptrs[1:]:
                if ptr - group_min >= last_stride:
                    group_min = ptr
                    stepped += 1
    return (stepped, len(filled) if filled is not None else 0) if stepped else (0, 0)


def _out_of_order(operands: tuple, shape: tuple[int, ...]) -> np.ndarray | None:
    """Find the array whose layout NumPy gives a program's result, where that is not C order.

    NumPy gives the result of an operation the order its operands lie in
    memory: `a.T * 2` of a C-ordered `a` is Fortran-ordered, and a later sum
    of it adds in that order. `_fused.program` walks its arrays in the order
    of the array it fills and declines operands that lie otherwise, so new
    memory in C order is right for nearly every program and is what is tried
    first. This is asked when that was declined.

    Args:
        operands: What the program reads: arrays and numbers.
        shape: The shape of the result.

    Returns:
        The first array among the operands of the result's shape, when a
        stride of it is larger than the one before it, so that
        `np.empty_like` of it is memory in that array's order. None when
        there is no array of the shape or the first lies in C order: the
        module then declined for another reason. Whether every other
        operand lies as this one does is the module's to say.
    """
    for operand in operands:
        if type(operand) is np.ndarray and operand.shape == shape:
            strides = operand.strides
            if any(strides[axis] < strides[axis + 1] for axis in range(len(strides) - 1)):
                return operand
            return None
    return None


def _bytes_of(array: np.ndarray) -> tuple[int, int] | None:
    """Work out the stretch of memory an array's elements lie in.

    Args:
        array: Any array.

    Returns:
        (the address of its first byte, the address after its last), for an array with elements and no stride
        below zero; None for any other, which a caller takes to lie anywhere.
    """
    if not array.size or any(stride < 0 for stride in array.strides):
        return None
    first = array.__array_interface__["data"][0]
    return first, first + sum((length - 1) * stride for length, stride in zip(array.shape, array.strides)) + array.itemsize


def _disjoint_columns(first: np.ndarray, second: np.ndarray) -> bool:
    """Say whether two views of one array occupy strictly disjoint column or channel ranges.

    For example, `particles[:, :2]` and `particles[:, 2:]` have interleaved bounding boxes in memory,
    yet share zero bytes because their column intervals `[0, 16)` and `[16, 32)` mod 32 are disjoint.
    Similarly, `lab[..., 0]` and `lab[..., 1]` have equal element strides `pitch = 24` (> `itemsize = 8`)
    and non-overlapping byte offsets modulo `pitch`.

    Args:
        first: First array view.
        second: Second array view.

    Returns:
        True when both views share no bytes under modulo `pitch` arithmetic.
    """
    if first.itemsize != second.itemsize:
        return False
    itemsize = first.itemsize
    if first.ndim >= 1 and second.ndim >= 1:
        pitch = first.strides[-1]
        if (pitch > itemsize and pitch % itemsize == 0 and second.strides[-1] == pitch
                and all(s % pitch == 0 for s in first.strides[:-1])
                and all(s % pitch == 0 for s in second.strides[:-1])):
            rem = (second.__array_interface__["data"][0] - first.__array_interface__["data"][0]) % pitch
            if rem >= itemsize and rem + itemsize <= pitch:
                return True
    if first.ndim < 2 or second.ndim < 2:
        return False
    if first.strides[-1] != itemsize or second.strides[-1] != itemsize:
        return False
    pitch = first.strides[-2]
    if pitch <= 0 or second.strides[-2] != pitch:
        return False
    first_row = first.shape[-1] * itemsize
    second_row = second.shape[-1] * itemsize
    if first_row + second_row > pitch:
        return False
    if any(s % pitch != 0 for s in first.strides[:-2]) or any(s % pitch != 0 for s in second.strides[:-2]):
        return False
    rem = (second.__array_interface__["data"][0] - first.__array_interface__["data"][0]) % pitch
    return rem >= first_row and rem + second_row <= pitch


def _partially_overlaps(operands: tuple, out: np.ndarray) -> bool:
    """Say whether any array operand shares memory with `out` without being `out` element for element.

    Args:
        operands: The operands passed to `_fused.program`.
        out: The destination array.

    Returns:
        True when an operand overlaps `out` at a different address or with different strides (or has a negative
        stride), so in-place execution would clobber unread elements and must fall back to a temporary.
    """
    out_bytes = _bytes_of(out)
    if out_bytes is None:
        return True
    out_low, out_high = out_bytes
    out_ptr = out.__array_interface__["data"][0]
    out_strides = out.strides
    for operand in operands:
        if type(operand) is not np.ndarray or not operand.ndim:
            continue
        op_bytes = _bytes_of(operand)
        if op_bytes is None:
            return True
        if op_bytes[0] >= out_high or out_low >= op_bytes[1] or _disjoint_columns(out, operand):
            continue
        if operand.__array_interface__["data"][0] != out_ptr or operand.strides != out_strides:
            return True
    return False


def _tail_slices(order: tuple[int, ...], shape: tuple[int, ...], index: tuple[int, ...]) -> list[tuple[slice, ...]]:
    """Decompose the lexicographic tail `>= index` (in `order`) into disjoint rectangular slice tuples.

    Every slice preserves the array's dimensionality (`slice(p, p + 1)` rather than integer indexing) so NumPy's
    broadcasting rules apply identically to every operand on every slab.

    Args:
        order: The walk order of dimensions returned by `_fused.program`.
        shape: The shape of the output array in its own dimension order.
        index: The first untouched multi-index in `order` (at least one coordinate is non-zero).

    Returns:
        Disjoint slice tuples in the array's own dimension order covering all elements `>= index` in `order`.
    """
    ndim = len(shape)
    walk_shape = tuple(shape[axis] for axis in order)
    last_nz = ndim - 1
    while last_nz > 0 and index[last_nz] == 0:
        last_nz -= 1
    slabs: list[tuple[slice, ...]] = []
    # First slab: from `index[last_nz]` to end of axis `last_nz`, fixed on outer axes, full on inner axes.
    walk_slab = ([slice(index[axis], index[axis] + 1) for axis in range(last_nz)]
                 + [slice(index[last_nz], walk_shape[last_nz])]
                 + [slice(None) for _ in range(last_nz + 1, ndim)])
    orig = [slice(None)] * ndim
    for axis in range(ndim):
        orig[order[axis]] = walk_slab[axis]
    slabs.append(tuple(orig))
    # Remaining slabs: for each outer axis `k` moving outward, from `index[k] + 1` to end.
    for axis in range(last_nz - 1, -1, -1):
        if index[axis] + 1 < walk_shape[axis]:
            walk_slab = ([slice(index[outer], index[outer] + 1) for outer in range(axis)]
                         + [slice(index[axis] + 1, walk_shape[axis])]
                         + [slice(None) for _ in range(axis + 1, ndim)])
            orig = [slice(None)] * ndim
            for pos in range(ndim):
                orig[order[pos]] = walk_slab[pos]
            slabs.append(tuple(orig))
    return slabs


def _slice_operand(value: Any, slab: tuple[slice, ...], ndim: int) -> Any:
    """Slice an operand to match one slab of an `ndim`-dimensional expression, preserving broadcasting.

    Args:
        value: An `ndarray` or scalar operand.
        slab: The slice tuple for the full expression's dimensions.
        ndim: The dimensionality of the expression.

    Returns:
        A view of `value` covering `slab` (leaving length-1 broadcast axes and scalars untouched).
    """
    if type(value) is not np.ndarray or value.ndim == 0:
        return value
    offset = ndim - value.ndim
    selection = tuple(slice(None) if value.shape[axis] == 1 else slab[offset + axis] for axis in range(value.ndim))
    return value[selection]


def _pattern_raises(shape_name: str) -> int:
    """Compute the `_fused` exception bitmask that a kernel of shape `shape_name` can raise.

    Args:
        shape_name: Canonical shape name of the kernel (e.g. `add(V0,mul(S0,V1))`).

    Returns:
        Bitwise OR of `_EXCEPTIONS` bits for every operation present in `shape_name`.
    """
    bits = 0
    stack = [parse(shape_name)]
    while stack:
        part = stack.pop()
        if part.op:
            for name in _OP_EXCEPTIONS.get(part.op, ("invalid", "divide", "over", "under")):
                bits |= _EXCEPTIONS[name]
            stack.extend(part.parts)
    return bits


def _program_raises(steps: tuple) -> int:
    """Compute the `_fused` exception bitmask that a program's steps can raise.

    Args:
        steps: Program steps as `_fused.program` takes them.

    Returns:
        Bitwise OR of `LIBRARY_RAISES` for each step's kernel.
    """
    bits = 0
    for step in steps:
        bits |= LIBRARY_RAISES.get(step[0], 0)
    return bits


class _Group:
    """The nodes computed together under one node: the tiles of an expression that feed one another, with what they read.

    For a sum or a mean it is one kernel call that returns a number. For
    anything else it is a program: a kernel call for each tile, the calls
    made block by block, so that what one tile gives the next stays in the
    cache and only the group's own result is written to memory (`_fused.program`).
    """

    __slots__ = ("kernel", "steps", "arrays", "names", "sources", "members", "watched", "hard", "can_raise",
                 "non_temporal", "result", "target", "shape", "dtype", "otherwise", "compiled", "status", "reason",
                 "detail", "ran_names")

    def __init__(self, kernel: Kernel | None, steps: tuple, arrays: int, names: tuple[str, ...], sources: list,
                 members: list[Node], watched: int, result: str, target: ViewOf | None, shape: tuple[int, ...],
                 hard: int = 0, can_raise: int = 0, non_temporal: bool = False, dtype: np.dtype = FLOAT64) -> None:
        """Remember one planned group.

        Args:
            kernel: The kernel of a group that is one call returning a number; None for a program.
            steps: For a program, its steps as `_fused.program` takes them.
            arrays: For a program, how many of `sources` are arrays; the rest are numbers.
            names: The names of the kernels called, one for each call, for the counters.
            sources: What is read, the arrays and then the numbers: nodes, `ndarray`s, numbers, a `ViewOf`.
            members: The nodes inside, oldest first, without the node the group gives the value of.
            watched: The floating-point exceptions NumPy would report for these nodes, as `_fused`'s bits.
            result: Result.ARRAY, Result.STORE, or a name of REDUCTIONS.
            target: For Result.STORE, the part of the array written into.
            shape: The shape the operations run over.
            hard: Subset of `watched` whose `errstate` action is neither `'ignore'` nor `'warn'` (e.g. `'raise'`).
            can_raise: Bitmask of `_fused` exceptions that this group's kernels can actually raise.
            non_temporal: True when any step uses non-temporal loads (`ldnp` on ARM64).
            dtype: Element type of the group (`FLOAT64` or `FLOAT32`).
        """
        self.kernel, self.steps, self.arrays, self.names = kernel, steps, arrays, names
        self.sources, self.members, self.watched = sources, members, watched
        self.hard, self.can_raise, self.non_temporal = hard, can_raise, non_temporal
        self.result, self.target, self.shape, self.dtype = result, target, shape, dtype
        # A second program for the same nodes, run when the module gives this one up: the expression with one
        # value for each row read as an array (`_plan_expression`). It is its steps, how many arrays it reads, its
        # kernels' names, and where each thing it reads is among `sources`: no reference to a node or an array, since
        # one more would be taken for a reader of them (`_held`). None for nearly every group.
        self.otherwise: tuple | None = None
        self.compiled = compile_steps(steps, arrays, len(sources) - arrays) if kernel is None and steps else None
        # Execution outcome recorded for graph inspection: plain strings only.
        self.status: str = STATUS_PLANNED
        self.reason: str = ""
        self.detail: str = ""
        self.ran_names: tuple[str, ...] | None = None

    @property
    def kind(self) -> str:
        """What kind of fused group this is, for graph recording."""
        if self.kernel is not None or self.result in REDUCTIONS:
            return KIND_REDUCTION
        if self.result == Result.STORE:
            return KIND_STORE
        return KIND_PROGRAM

    def operands(self) -> tuple | None:
        """Collect the values the kernel reads.

        Returns:
            The operands as `_fused` takes them, or None when one is not
            there: a node that failed, or was never computed.
        """
        values = []
        for source in self.sources:
            kind = type(source)
            if kind is Node:
                if source.operation is not None or source.failure is not None:
                    return None
                source = source.value
            elif kind is ViewOf:
                old = source.old
                if old.operation is not None or old.failure is not None:
                    return None
                source = source.of(compressed.materialize_value(old.value))
            if type(source) is Constant:
                source = float(source.fill_value)
            elif type(source) is Broadcast:
                source = source.materialize()
            elif compressed.is_compressed(source):
                return None
            elif type(source) is not np.ndarray or not source.ndim:
                source = float(source)
            values.append(source)
        return tuple(values)

    def _written(self, node: Node) -> Node:
        """Find the write whose array the group's result belongs in.

        Args:
            node: The write the group gives the value of.

        Returns:
            `node`, unless what its array held is itself a write of the
            whole array that the group computes inside: `np.add(a, b,
            out=x); np.multiply(x, 0.5, out=x)` is one kernel call, and its
            result belongs where `x` was before the first of the two. Then
            the earliest such write.
        """
        write = node
        while True:
            old = write.args[0]
            if type(old) is Node and type(old.operation) is _WholeCall and any(old is member for member in self.members):
                write = old
            else:
                return write

    def _held(self, write: Node) -> int:
        """Count the references this group and its members have to the node a write's array held.

        Args:
            write: The write whose array the group's result belongs in, from `_written`.

        Returns:
            How many references to the write's first operand are the
            plan's own, which `evaluate.reusable` then does not take for
            readers: the other nodes inside the group that read it, each
            place it is among what the kernel reads, and the record of the
            part written into.
        """
        old = write.args[0]
        held = sum(1 for source in self.sources if source is old)
        held += sum(1 for member in self.members if member is not write for arg in member.args if arg is old)
        parts = {id(source) for source in self.sources if type(source) is ViewOf and source.old is old}
        if self.target is not None and self.target.old is old:
            parts.add(id(self.target))
        return held + len(parts)

    def _apart(self, write: Node) -> int:
        """Count the views of the written array that the program reads and that lie outside the part it writes.

        `y[i, :] = a * x[i, :] + b * y[i - 1, :] + c * y[i - 2, :]`, a recurrence over the rows of an array,
        reads two rows of the array it writes a third of. The rows read are views computed before the program
        runs, and each view's array refers to the array it is a view of, which `evaluate.reusable` takes for a
        reader of what the array held: the write then went to a copy of the whole array, once for every row,
        and a filter of 1,500 rows on 1.5 million elements took 11.6 s where NumPy takes 37 ms. A view that
        shares no byte with the part written shows the same elements before and after the write, so it is no
        reader of anything the write changes.

        Args:
            write: The write whose array the group's result belongs in, from `_written`.

        Returns:
            How many different operands of the program are computed views made directly of the array the write's
            first operand holds, with no byte in common with the part written. None for a write of the whole
            array, and none when a layout is one whose bytes `_bytes_of` does not work out.
        """
        old = write.args[0]
        if self.result != Result.STORE or self.target is None or type(old) is not Node or type(old.value) is not np.ndarray:
            return 0
        memory = old.value
        written_view = self.target.of(memory)
        written = _bytes_of(written_view)
        if written is None:
            return 0
        views: dict[int, bool] = {}
        for source in self.sources:
            if type(source) is Node and source.operation is None and source.number not in views:
                value = source.value
                if type(value) is np.ndarray and value.base is memory:
                    read = _bytes_of(value)
                    views[source.number] = (read is not None and (read[1] <= written[0] or written[1] <= read[0])) \
                        or _disjoint_columns(written_view, value)
        return sum(views.values())

    def _may_overwrite(self, write: Node) -> Overwrite:
        """Say whether the kernel may write its result into the memory the written array has.

        When the group's operations cannot raise any watched exception, or every
        raisable watched exception is `'warn'` (NumPy's default `errstate`), the
        kernel writes directly into the array (using block-guarded L1 commits
        whenever a watched flag can fire, replaying only from a faulting block
        if one occurs). When a raisable watched exception has a hard action such
        as `'raise'` or `'call'`, the result goes to a temporary first so the
        array stays untouched if NumPy raises.

        Args:
            write: The write whose array the result belongs in, from `_written`.

        Returns:
            Overwrite.INTO_ARRAY when it may write into the array. Overwrite.THROUGH
            when the array is reusable but a hard exception action prevents in-place
            commits. Overwrite.COPIED when something else still reads what it held.
        """
        held = self._held(write)
        # The record of the part written into refers to the old node and reads nothing of it. No name here may
        # refer to that node while its references are counted.
        reading = held - (1 if self.target is not None and self.target.old is write.args[0]
                          and not any(source is self.target for source in self.sources) else 0)
        if not evaluate.reusable(write, held, self._apart(write)):
            return Overwrite.COPIED
        if reading:
            if self.hard & self.can_raise:
                return Overwrite.THROUGH
            if self.result != Result.STORE:
                if self.non_temporal:
                    return Overwrite.THROUGH
                if (self.watched & self.can_raise) and (not GUARD_WHOLE or _parallel_eligible(self.shape)):
                    return Overwrite.THROUGH
        return Overwrite.INTO_ARRAY

    def _lendable(self, node: Node, shape: tuple[int, ...]) -> Node | None:
        """Find a dead array source whose memory this group may reuse instead of allocating a new output.

        Mirrors `evaluate._lendable` for fused elementwise groups: reuses a computed,
        unexposed, writable float64 operand of at least `evaluate.LEND_BYTES` that owns
        its memory, matches the output shape and layout, and has no references outside
        this group. Skipped when a raisable watched exception has a hard action
        (`'raise'`, `'call'`, etc.), when a step uses non-temporal loads (`ldnp`), or
        on platforms where guarded L1 copies cost more than warm allocation (`not GUARD_WHOLE`).

        Args:
            node: The group's root node.
            shape: The shape of the output array.

        Returns:
            The dead source node whose buffer may be lent, or None.
        """
        if self.non_temporal or (self.hard & self.can_raise):
            return None
        if (self.watched & self.can_raise) and (not GUARD_WHOLE or _parallel_eligible(shape)):
            return None
        # Determine the target strides NumPy/out_of_order would give without keeping a ref to any candidate's array.
        target_strides: tuple[int, ...] | None = None
        for place in range(self.arrays):
            source = self.sources[place]
            kind = type(source)
            if kind is Node:
                if source.operation is not None or source.failure is not None:
                    return None
                val = source.value
            elif kind is ViewOf:
                if source.old.operation is not None or source.old.failure is not None:
                    return None
                val = source.of(source.old.value)
            else:
                val = source
            if type(val) is np.ndarray and val.shape == shape:
                strides = val.strides
                if any(strides[axis] < strides[axis + 1] for axis in range(len(strides) - 1)):
                    target_strides = strides
                break
        val = source = None
        for place in range(self.arrays):
            source = self.sources[place]
            if type(source) is not Node or source.operation is not None or source.failure is not None or source.exposed:
                continue
            memory = source.value
            if (type(memory) is not np.ndarray or memory.base is not None or not memory.flags.writeable
                    or memory.dtype != self.dtype or memory.shape != shape or memory.nbytes < evaluate.LEND_BYTES):
                continue
            if target_strides is None:
                if not memory.flags.c_contiguous:
                    continue
            elif memory.strides != target_strides:
                continue
            memory = source = None
            if _group_lend_counts(self, node, place) == _GROUP_LENT_ALONE:
                return self.sources[place]
        return None

    def _replay_tail(self, node: Node, out: np.ndarray, order: tuple[int, ...], index: tuple[int, ...],
                     quiet: Any) -> None:
        """Finish computing the untouched lexicographic tail `>= index` through NumPy after a guarded block faulted.

        Earlier blocks `< index` in `order` are already bit-identical to NumPy and raised no watched flags; every
        element `>= index` is untouched in `out` and all operands. Executes each node in `self.members + [node]`
        outer-most across the disjoint rectangular slabs of the tail, preserving NumPy's exact bits, warning order,
        origin lines, and deduplicating repeated warnings across slabs of the same node.

        Args:
            node: The group's root node.
            out: The destination view (`memory`, `target.of(memory)`, or `lent.value`) being filled.
            order: The dimension walk order reported by `_fused.program`.
            index: The first untouched multi-index in `order`.
            quiet: The active `evaluate._Quiet` context manager, or None.
        """
        STATS.flagged += 1
        _leave_to_numpy(node.origin)
        slabs = _tail_slices(order, out.shape, index)
        ndim = out.ndim
        chain = [*self.members, node]
        computed: dict[int, list[Any]] = {}
        for member in chain:
            if quiet is not None and member.errstate is not quiet.active:
                quiet.under(member.errstate)
            seen_warnings: set[tuple[Any, str]] = set()
            results: list[Any] = []
            for slab_idx, slab in enumerate(slabs):
                if member.kind == rules.WRITE:
                    op = member.operation
                    if type(op) is _WholeCall:
                        rest = [computed[arg.number][slab_idx] if type(arg) is Node and arg.number in computed
                                else _slice_operand(arg.value if type(arg) is Node else arg, slab, ndim)
                                for arg in member.args[1:]]
                        if op.reads_old:
                            first_arg = member.args[0]
                            first_val = (computed[first_arg.number][slab_idx]
                                         if type(first_arg) is Node and first_arg.number in computed
                                         else _slice_operand(first_arg.value, slab, ndim))
                            res = op.ufunc(first_val, *rest)
                        else:
                            res = op.ufunc(*rest)
                        if member is node:
                            out[slab] = res
                        else:
                            results.append(res)
                    else:
                        # Result.STORE top write (`array._Write`): `_Assign`, `_Into`, or in-place operator.
                        perform = op.perform
                        if type(perform) is array._Assign:
                            stored = member.args[1]
                            val = (computed[stored.number][slab_idx]
                                   if type(stored) is Node and stored.number in computed
                                   else _slice_operand(stored.value if type(stored) is Node else stored, slab, ndim))
                            out[slab] = val
                        elif type(perform) is array._Into:
                            vals = [computed[arg.number][slab_idx] if type(arg) is Node and arg.number in computed
                                    else _slice_operand(arg.value if type(arg) is Node else arg, slab, ndim)
                                    for arg in member.args[1:]]
                            perform.function(*vals, out=out[slab])
                        else:
                            vals = [computed[arg.number][slab_idx] if type(arg) is Node and arg.number in computed
                                    else _slice_operand(arg.value if type(arg) is Node else arg, slab, ndim)
                                    for arg in member.args[1:]]
                            IN_PLACE[member.name](out[slab], *vals, out=out[slab])
                else:
                    vals = [computed[arg.number][slab_idx] if type(arg) is Node and arg.number in computed
                            else _slice_operand(arg.value if type(arg) is Node else arg, slab, ndim)
                            for arg in member.args]
                    res = member.operation(*vals, **member.kwargs)
                    if member is node:
                        out[slab] = res
                    else:
                        results.append(res)
                if quiet is not None and quiet.caught:
                    for warning in quiet.caught:
                        key = (warning.category, str(warning.message))
                        if key not in seen_warnings:
                            seen_warnings.add(key)
                            quiet.found.append((warning, member.origin))
                    quiet.caught.clear()
            if member is not node:
                computed[member.number] = results

    def _into_new(self, operands: tuple, shape: tuple[int, ...], lent: Node | None = None,
                  guard: int = 0, node: Node | None = None) -> tuple[int | tuple, np.ndarray, bool]:
        """Run the group's program into new (or lent) memory, laid out as NumPy lays out the result.

        Args:
            operands: What the program reads.
            shape: The shape of the result.
            lent: Dead operand node whose buffer may be reused in place of allocating `out`, or None.
            guard: Exception bitmask to guard per block when reusing `lent`.
            node: Group root node to commit inline immediately after an in-place `lent` write.

        Returns:
            (what `_fused.program` returned, the memory it filled, whether `lent` was used).
        """
        like = _out_of_order(operands, shape)
        used_lent = lent is not None
        out = lent.value if used_lent else (np.empty_like(like) if like is not None else np.empty(shape, dtype=self.dtype))
        sig_token = graph.defer_signals() if used_lent and node is not None else 0
        try:
            if self.compiled is not None:
                raised = _fused.run_compiled(self.compiled, operands, out, BLOCK_ELEMENTS, guard if used_lent else 0)
            else:
                raised = _fused.program(self.steps, self.arrays, operands, out, BLOCK_ELEMENTS, guard if used_lent else 0)
            if (used_lent and node is not None and raised.__class__ is int
                    and raised != _fused.DECLINED and not (raised & self.watched)):
                # Commit before restoring signals so a deferred KeyboardInterrupt
                # cannot leave `node` pending after `lent.value` was overwritten in place.
                node.value = out
                node.rep = _DENSE_REP
                node.operation = None
                node.args = ()
                node.kwargs = {}
                lent.value = None
        finally:
            graph.restore_signals(sig_token)
        if raised == _fused.DECLINED and like is not None and 1 in shape:
            used_lent = False
            out = None
            out = np.empty(shape, dtype=self.dtype)
            if self.compiled is not None:
                raised = _fused.run_compiled(self.compiled, operands, out, BLOCK_ELEMENTS, 0)
            else:
                raised = _fused.program(self.steps, self.arrays, operands, out, BLOCK_ELEMENTS, 0)
        return raised, out, used_lent

    def _elementwise(self, node: Node, write: Node | None, operands: tuple, how: Overwrite, lent: Node | None,
                     origin: Any = None, quiet: Any = None) -> tuple[int, Any]:
        """Make the group's kernel call into the memory its result belongs in.

        Args:
            node: The group's root node.
            write: The write whose array the result belongs in, from `_written`; None when the group's node is
                no write.
            operands: What the kernel reads.
            how: Overwrite.INTO_ARRAY, Overwrite.THROUGH or Overwrite.COPIED, from `_may_overwrite`.
            lent: Dead operand node whose buffer `_into_new` may reuse, or None.
            origin: The line that wrote the node the group gives the value of.
            quiet: The active `evaluate._Quiet` context manager for tail replay, or None.

        Returns:
            (what `_fused.program` returned or `_REPLAYED`, the node's value). For a
            write the value is the array written into: the one the node's
            first operand holds when `how` is `INTO_ARRAY` or `THROUGH`, and otherwise
            a copy of it, or new memory where every element is written.
        """
        guard = 0 if (self.hard & self.can_raise) else (self.watched & self.can_raise)
        if write is None:
            raised, out, used_lent = self._into_new(operands, self.shape, lent, guard, node)
            if type(raised) is tuple:
                _, order, index = raised
                try:
                    self._replay_tail(node, out, order, index, quiet)
                    node.value = out
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    if used_lent:
                        lent.value = None
                except BaseException as error:
                    if used_lent and node.operation is not None:
                        lent.value = None
                        evaluate._fail(node, error)
                    raise
                return _REPLAYED, out
            if used_lent and raised != _fused.DECLINED and not (raised & self.watched):
                if lent.value is not None:
                    lent.value = None
                STATS.lent += 1
                self.detail = DETAIL_LENT
            return raised, out
        old = write.args[0]
        if (self.result != Result.STORE and type(old) is Node and old.operation is not None and old.failure is None
                and any(old is member for member in self.members)):
            # What the array held is an operation this program makes itself (`e = a - b; e /= s`): there is no
            # memory of the array's yet, and the write's value is new memory, as the operation's would have been.
            raised, out, used_lent = self._into_new(operands, self.shape, lent, guard, node)
            if type(raised) is tuple:
                _, order, index = raised
                try:
                    self._replay_tail(node, out, order, index, quiet)
                    node.value = out
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    if used_lent:
                        lent.value = None
                except BaseException as error:
                    if used_lent and node.operation is not None:
                        lent.value = None
                        evaluate._fail(node, error)
                    raise
                return _REPLAYED, out
            if used_lent and raised != _fused.DECLINED and not (raised & self.watched):
                if lent.value is not None:
                    lent.value = None
                STATS.lent += 1
                self.detail = DETAIL_LENT
            return raised, out
        if (self.result != Result.STORE and type(write.operation) is _WholeCall and not write.operation.reads_old
                and type(old) is Node and old.failure is None and (old.operation is not None or old.value is None)):
            # An earlier `out=` write whose old contents were absorbed into another group's `plan.inner`
            # (or never materialized): compute directly into fresh/lent memory without dereferencing `old.value`.
            raised, out, used_lent = self._into_new(operands, self.shape, lent, guard, node)
            if type(raised) is tuple:
                _, order, index = raised
                try:
                    self._replay_tail(node, out, order, index, quiet)
                    node.value = out
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    if used_lent:
                        lent.value = None
                except BaseException as error:
                    if used_lent and node.operation is not None:
                        lent.value = None
                        evaluate._fail(node, error)
                    raise
                return _REPLAYED, out
            if used_lent and raised != _fused.DECLINED and not (raised & self.watched):
                if lent.value is not None:
                    lent.value = None
                STATS.lent += 1
                self.detail = DETAIL_LENT
            return raised, out
        if type(old) is not Node or old.operation is not None or old.failure is not None:
            return _fused.DECLINED, None
        if old.rep != RepKind.DENSE:
            compressed.materialize_node(old, expose=False)
        memory = old.value
        through = self.result == Result.STORE and how != Overwrite.INTO_ARRAY
        made: int | tuple | None = None
        if self.result != Result.STORE:
            # The whole array is written: where it is, or into new memory laid out as it is. Never a copy.
            value = out = memory if how == Overwrite.INTO_ARRAY else np.empty_like(memory)
        elif how == Overwrite.INTO_ARRAY:
            value, out = memory, self.target.of(memory)
        elif how == Overwrite.COPIED and origin in _kept:
            # This line's program ran and was kept before, so it is taken to run again: the array is copied
            # first and the program writes the part of the copy, a pass fewer than by way of a temporary.
            through = False
            value, out = _copy_for(self.target, memory)
            if out.size != value.size:
                evaluate.WRITES["copied"] += 1
        else:
            # Computed into a temporary of the part, and assigned from it once the result is known to be kept:
            # into the array itself (`x[i] += e` under a hard errstate), or into a copy of it when
            # something else still reads what it held. A pass more; and no array is copied for a result that
            # is dropped or a program that is declined.
            value = None
            made, out, _ = self._into_new(operands, self.target.of(memory).shape)
        if made is None:
            sig_token = graph.defer_signals() if how == Overwrite.INTO_ARRAY else 0
            try:
                if self.compiled is not None:
                    raised = _fused.run_compiled(self.compiled, operands, out, BLOCK_ELEMENTS,
                                                 guard if how == Overwrite.INTO_ARRAY else 0)
                else:
                    raised = _fused.program(self.steps, self.arrays, operands, out, BLOCK_ELEMENTS,
                                            guard if how == Overwrite.INTO_ARRAY else 0)
                if (how == Overwrite.INTO_ARRAY and raised.__class__ is int
                        and raised != _fused.DECLINED and not (raised & self.watched)):
                    # Commit before restoring signals so a deferred KeyboardInterrupt
                    # cannot leave `node` pending after `memory` was overwritten.
                    node.value = value
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    old.value = None
            finally:
                graph.restore_signals(sig_token)
            if raised == _fused.DECLINED and how == Overwrite.INTO_ARRAY and _partially_overlaps(operands, out):
                # Partial overlap (e.g. `u[1:-1] += 2.0 * u[:-2]` or `x += x.T`): cannot write directly into `out`,
                # so fall back to computing into a temporary and assigning from there.
                how = Overwrite.THROUGH
                if self.result != Result.STORE:
                    value = out = np.empty_like(memory)
                    if self.compiled is not None:
                        raised = _fused.run_compiled(self.compiled, operands, out, BLOCK_ELEMENTS, 0)
                    else:
                        raised = _fused.program(self.steps, self.arrays, operands, out, BLOCK_ELEMENTS, 0)
                else:
                    through = True
                    value = None
                    raised, out, _ = self._into_new(operands, self.target.of(memory).shape)
        else:
            raised = made
        if type(raised) is tuple:
            _, order, index = raised
            try:
                self._replay_tail(node, out, order, index, quiet)
                node.value = value
                node.rep = _DENSE_REP
                node.operation = None
                node.args = ()
                node.kwargs = {}
                old.value = None
            except BaseException as error:
                if node.operation is not None:
                    old.value = None
                    evaluate._fail(node, error)
                raise
            evaluate.WRITES["in_place"] += 1
            return _REPLAYED, value
        kept = raised != _fused.DECLINED and not raised & self.watched
        if kept and through:
            if how == Overwrite.THROUGH:
                value, part = memory, self.target.of(memory)
                self.detail = DETAIL_THROUGH
            else:
                value, part = _copy_for(self.target, memory)
                self.detail = DETAIL_COPIED
                if part.size != value.size:
                    evaluate.WRITES["copied"] += 1
            sig_token = graph.defer_signals() if how == Overwrite.THROUGH else 0
            try:
                assign_rows(part, out)
                if how == Overwrite.THROUGH:
                    # Commit before restoring signals right after mutating `memory` in place.
                    node.value = value
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    old.value = None
            finally:
                graph.restore_signals(sig_token)
        if kept and value is memory:
            # The old node's memory is this node's now.
            if old.value is not None:
                old.value = None
            evaluate.WRITES["in_place"] += 1
            if not self.detail:
                self.detail = DETAIL_IN_PLACE
        elif kept and how == Overwrite.COPIED and not self.detail:
            self.detail = DETAIL_COPIED
        if kept and how == Overwrite.COPIED and origin is not None:
            with _CACHE_LOCK:
                if len(_kept) >= FLAGGED_LIMIT:
                    _kept.clear()
                _kept.add(origin)
        return raised, value

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the group's node: one kernel call for a sum or a mean, otherwise the group's program.

        Args:
            node: The pending node the group gives the value of.
            quiet: The active `evaluate._Quiet` context manager for warning/errstate handling, or None.

        Returns:
            True when the node has its value. False when the call was not
            made or its result was dropped: an operand is missing, the
            arrays are laid out in a way the kernels do not read, or the
            kernel raised an exception NumPy would have reported, in which
            case NumPy's own calls are what report it.
        """
        if node.origin in _flagged:
            # The line's kernel raised a reported exception after this plan was made, in this same computation.
            self.status, self.reason = STATUS_GIVEN_UP, REASON_FLAGGED
            return False
        # Asked before the operands are collected: a view of the array among them would count as a reader of it,
        # and the operands tuple itself would hold an extra reference to a lendable operand's array.
        write = self._written(node) if node.kind == rules.WRITE else None
        how = self._may_overwrite(write) if write is not None else Overwrite.COPIED
        lent: Node | None = None
        if self.kernel is None and self.result not in REDUCTIONS and (
                write is None or (self.result != Result.STORE and type(write.args[0]) is Node
                                  and write.args[0].operation is not None
                                  and any(write.args[0] is member for member in self.members))):
            lent = self._lendable(node, self.shape)
        operands = self.operands()
        if operands is None:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_MISSING
            return False
        stepped, filled = _copies(operands, self.shape) if self.steps else (0, 0)
        operations = len(self.members) + (0 if self.result == Result.STORE else 1)
        if stepped and (operations <= stepped if not filled else operations < OPERATIONS_A_COPY * (stepped + filled)):
            # As many arrays to copy as passes the program saves: NumPy's own calls are as quick.
            STATS.declined += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_COPIES
            return False
        kernel = self.kernel
        if kernel is not None:
            answer = _fused.reduce(kernel.index, operands)
            if answer == _fused.DECLINED:
                STATS.declined += 1
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
            total, raised = answer
            count = 1
            for length in self.shape:
                count *= length
            value: Any = np.float64(total / count) if kernel.mean else np.float64(total)
        elif self.result in REDUCTIONS:
            answer = _fused.reduce_program(self.steps, self.arrays, operands, BLOCK_ELEMENTS)
            if answer == _fused.DECLINED:
                STATS.declined += 1
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
            total, raised = answer
            count = 1
            for length in self.shape:
                count *= length
            value = np.float64(total / count) if self.result == Op.MEAN else np.float64(total)
        else:
            raised, value = self._elementwise(node, write, operands, how, lent, node.origin, quiet)
            if raised == _REPLAYED:
                if node.operation is not None:
                    node.value = value
                    graph.settle(node)
                else:
                    graph._pending.discard(weakref.ref(node))
                self.status, self.reason, self.detail = STATUS_REPLAYED, REASON_EXCEPTION, DETAIL_REPLAYED
                self.sources, self.members = (), ()
                return True
            if raised == _fused.DECLINED:
                if self.otherwise is not None:
                    # Given up, perhaps for a value that differs from row to row: the program that reads it as an array.
                    steps, arrays, names, places = self.otherwise
                    second = _Group(None, steps, arrays, names, [self.sources[place] for place in places], self.members,
                                    self.watched, self.result, self.target, self.shape, self.hard, _program_raises(steps),
                                    any(step[0] in LIBRARY_NON_TEMPORAL for step in steps), dtype=self.dtype)
                    if not second.run(node, quiet):
                        self.status, self.reason = second.status, second.reason
                        return False
                    # As after a program of this group's own: nothing here may keep the nodes alive past the call.
                    self.status, self.reason = second.status, second.reason
                    self.detail = f"{DETAIL_OTHERWISE} ({second.detail})" if second.detail else DETAIL_OTHERWISE
                    self.ran_names = second.names
                    self.sources, self.members = (), ()
                    return True
                STATS.declined += 1
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
        if raised & self.watched:
            STATS.flagged += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_EXCEPTION
            _leave_to_numpy(node.origin)
            return False
        if node.operation is not None:
            node.value = value
            graph.settle(node)
        else:
            graph._pending.discard(weakref.ref(node))
        self.status = STATUS_RAN
        for name in self.names:
            STATS.calls[name] = STATS.calls.get(name, 0) + 1
        STATS.fused_nodes += len(self.members)
        # The nodes inside are done with. Nothing here may keep them alive past the call.
        self.sources, self.members = (), ()
        return True


def _group_lend_counts(group: _Group, node: Node, place: int) -> tuple[int, int]:
    """Count references to one source node of a group and to its array value.

    Args:
        group: The planned group about to run.
        node: The group's root node.
        place: Index of the candidate source in `group.sources`.

    Returns:
        (`sys.getrefcount` of the source minus the references held by `group` and `node`,
        `sys.getrefcount` of its value), this function's own references among them.
    """
    src = group.sources[place]
    held = sum(1 for item in group.sources if item is src)
    held += sum(1 for member in group.members for arg in member.args if arg is src)
    held += sum(1 for arg in node.args if arg is src)
    return sys.getrefcount(src) - held, sys.getrefcount(src.value)


def _calibrated_group_lending() -> tuple[int, int]:
    """Measure what `_group_lend_counts` reports for a source node that nothing outside the group holds.

    Returns:
        `_group_lend_counts` of a dead source node and its unshared array value.
    """
    src = Node(0, "array", None, (), {}, (2,), FLOAT64, value=np.zeros(2))
    root = Node(1, "negative", np.negative, (src,), {}, (2,), FLOAT64)
    group = _Group(None, (), 1, (), [src], [], 0, Result.ARRAY, None, (2,))
    del src
    return _group_lend_counts(group, root, 0)


# What `_group_lend_counts` reports for a source node that only the group holds, with no live views of its array.
_GROUP_LENT_ALONE = _calibrated_group_lending()


class Plan:
    """Which nodes of one computation are computed together: what `evaluate` asks a planner for."""

    __slots__ = ("inner", "groups", "direct_stores", "unfused_hints", "_snapshots", "_laws", "has_unknown", "_node_reps")

    def __init__(self, has_unknown: bool = False) -> None:
        """Start with nothing planned.

        Args:
            has_unknown: True when at least one pending node in the computation had an unknown shape
                (a pending mask's selection), so remaining nodes are replanned once its length is known.
        """
        # The numbers of the nodes computed inside a group.
        self.inner: set[int] = set()
        # The groups, by the number of the node each gives the value of.
        self.groups: dict[int, Any] = {}
        # Direct part-store rewrites (`x[index] = op(...)`): write node id -> (inner node id, kernel label).
        self.direct_stores: dict[int, tuple[int, str]] = {}
        # Planner-side explanations for unfused nodes: node id -> reason string.
        self.unfused_hints: dict[int, str] = {}
        # Plain-int snapshots of planned groups captured before execution clears `members`.
        self._snapshots: list[tuple[int, tuple[int, ...], tuple[int, ...], str, tuple[str, ...]]] = []
        # Reading laws applied to nodes in planned groups (`fuse.laws_of`): node id -> tuple of law names.
        self._laws: dict[int, tuple[str, ...]] = {}
        # Whether pending nodes with unknown shapes remain to be replanned once their lengths become known.
        self.has_unknown: bool = has_unknown
        # Planned physical representations recorded for `record_graphs()` (node id -> rep name).
        self._node_reps: dict[int, str] = {}

    def replan(self, todo: list[Node], record: bool = False) -> set[int]:
        """Plan remaining pending nodes after an unknown length became known, merging into this plan in place.

        Mutates `self.inner` and `self.groups` in place so an active `_core.run_nodes` loop sees the
        newly-planned groups on its next iteration.

        Args:
            todo: Remaining pending nodes of this computation, newest first. Must be the caller's one
                list of them so `held_among` sees accurate refcounts.
            record: True when an observer is recording this computation, so newly-planned groups are
                snapshotted before they execute.

        Returns:
            The node numbers newly added to `self.inner` (empty when nothing new was planned).
        """
        started = time.perf_counter_ns()
        STATS.plans += 1
        already = self.inner | self.groups.keys() | self.direct_stores.keys()
        skip = already if already and any(pending.number in already for pending in todo) else None
        more = _plan_nodes(todo, dry_run=False, skip=skip)
        STATS.planning_ns += time.perf_counter_ns() - started
        if more is None:
            self.has_unknown = False
            return set()
        self.has_unknown = more.has_unknown
        if not (more.groups or more.inner or (record and more.unfused_hints)):
            return set()
        if record:
            more.snapshot(todo)
            self._snapshots.extend(more._snapshots)
            self._laws.update(more._laws)
        self.inner.update(more.inner)
        self.groups.update(more.groups)
        self.direct_stores.update(more.direct_stores)
        self.unfused_hints.update(more.unfused_hints)
        self._node_reps.update(more._node_reps)
        return more.inner

    def snapshot(self, todo: Iterable[Node] = ()) -> None:
        """Capture plain node IDs, planned kernels and reading laws before execution frees `members`.

        Args:
            todo: Pending nodes of this computation, so `laws_of` can name reading laws on grouped nodes.
        """
        self._snapshots = []
        grouped: set[int] = set()
        for root, group in sorted(self.groups.items()):
            inner = tuple(sorted(member.number for member in group.members))
            members = tuple(sorted((*inner, root)))
            self._snapshots.append((root, members, inner, group.kind, tuple(group.names)))
            grouped.update(members)
        for root, (inner_id, _) in self.direct_stores.items():
            grouped.add(root)
            grouped.add(inner_id)
        self._laws = {}
        for node in todo:
            if node.number in grouped:
                applied = laws_of(node)
                if applied:
                    self._laws[node.number] = applied

    def finish_recording(self, failed: set[int] | None = None, preview: bool = False) -> dict[str, Any]:
        """Summarise every planned group's outcome as plain data, holding no live nodes.

        Args:
            failed: Node IDs whose computation raised, or None.
            preview: True for a pending graph where no group has executed yet.

        Returns:
            Dict with `groups` (list of plain group dicts sorted by root ID),
            `unfused_hints` (node ID -> planner reason string), and
            `laws` (node ID -> list of reading-law names applied).
        """
        entries: list[dict[str, Any]] = []
        for root, members, inner, kind, names in self._snapshots:
            group = self.groups[root]
            if preview:
                status, reason, detail, kernels = STATUS_PLANNED, "", "", names
            else:
                status, reason, detail = group.status, group.reason, group.detail
                kernels = getattr(group, "ran_names", None) or names
            entries.append({
                "root": root, "members": list(members), "inner": list(inner), "kind": kind,
                "kernels": list(kernels), "status": status, "reason": reason, "detail": detail,
            })
        for root, (inner_id, label) in sorted(self.direct_stores.items()):
            if preview:
                status, detail = STATUS_PLANNED, ""
            elif failed and root in failed:
                status, detail = STATUS_GIVEN_UP, ""
            else:
                status, detail = STATUS_RAN, DETAIL_DIRECT_STORE
            entries.append({
                "root": root, "members": sorted((inner_id, root)), "inner": [inner_id], "kind": KIND_STORE,
                "kernels": [label], "status": status, "reason": "", "detail": detail,
            })
        entries.sort(key=lambda item: item["root"])
        for index, entry in enumerate(entries):
            entry["id"] = index
        return {
            "groups": entries,
            "unfused_hints": dict(self.unfused_hints),
            "laws": {node_id: list(applied) for node_id, applied in self._laws.items()},
            "node_reps": dict(self._node_reps),
        }

    def run(self, group: _Group, node: Node, quiet: Any = None) -> bool:
        """Compute a group's node with its kernel. See `_Group.run`."""
        return group.run(node, quiet)

    def members(self, group: _Group) -> list[Node]:
        """Return the nodes inside a group whose kernel call was not made, oldest first, and let go of them.

        Args:
            group: A group whose `run` returned False.

        Returns:
            The nodes, for `evaluate` to compute one by one. The group
            forgets them and what it reads: it will not run again, and a
            reference kept here would keep arrays in memory until the whole
            computation is over, where NumPy's own calls free each as soon
            as its last reader has run.
        """
        nodes = list(group.members)
        group.sources, group.members, group.target = (), (), None
        return nodes


# The exceptions NumPy would report under each error setting met so far, by the identity of the setting's
# dictionary: (dictionary, watched bits, hard bits where action is neither 'ignore' nor 'warn').
_watched: dict[int, tuple[dict, int, int]] = {}


def _errstate_flags(errstate: dict | None) -> tuple[int, int]:
    """Return `(watched, hard)` exception bitmasks for a NumPy error setting.

    Args:
        errstate: The `np.errstate` a node was written under.

    Returns:
        (`watched`, `hard`): `watched` holds `_fused`'s bits for every exception not set to `'ignore'`;
        `hard` holds the subset whose action is neither `'ignore'` nor `'warn'` (`'raise'`, `'call'`,
        `'print'`, `'log'`).
    """
    if errstate is None:
        return 0, 0
    known = _watched.get(id(errstate))
    if known is not None and known[0] is errstate:
        return known[1], known[2]
    bits = hard = 0
    for name, bit in _EXCEPTIONS.items():
        action = errstate.get(name, IGNORED)
        if action != IGNORED:
            bits |= bit
            if action != WARNED:
                hard |= bit
    if getattr(errstate, "call", None) is None:
        with _CACHE_LOCK:
            _watched[id(errstate)] = (errstate, bits, hard)
    return bits, hard


def _watched_under(errstate: dict | None) -> int:
    """Return the floating-point exceptions NumPy reports under an error setting.

    Args:
        errstate: The `np.errstate` a node was written under.

    Returns:
        `_fused`'s bits for the exceptions that are warned of, raised or
        otherwise acted on; an exception that is ignored changes nothing.
    """
    return _errstate_flags(errstate)[0]


# The reductions along a last axis of a few elements that `_fused.row_sums` makes, by the node's name. NumPy's mean
# is its sum divided by the count. `np.max` and `np.min` along such rows were tried and are not here: on x86-64 the
# sign of a zero and which NaN they give depend on the row's length and the number of rows (`_short_row_sums`).
ROW_REDUCTIONS = frozenset({Op.SUM, Op.MEAN})
# The shortest and the longest last axis a sum along it is made by `_fused.row_sums`: `LONGEST_SUMMED_ROW` of
# `_fused.c`. NumPy adds a row of fewer than eight elements from left to right, starting from 0.0, whichever order
# its iterator walks the rows in; from eight it adds pairwise. A row of one is a copy, for which NumPy's pass is
# quick already.
SHORTEST_SUMMED_ROW, LONGEST_SUMMED_ROW = 2, 7
# What a sum along rows reads to be one pass with the product: the names of `operation_of` for `a * b` and `a * a`.
ROW_PRODUCTS = frozenset({Op.MUL, Op.SQ})
# The name the counters give `_fused.row_sums`, with a product and without.
ROW_SUMS_OF_PRODUCTS, ROW_SUMS = "row_sums(mul)", "row_sums"
# The name they give `_fused.stacked_row_sums`: a product one of whose sides is arrays put side by side.
STACKED_ROW_SUMS = "row_sums(mul of dstack)"
# What an array put side by side may be for that pass to compute it as it reads: an array and a number added or
# subtracted (`_folded_column`).
FOLDED = frozenset({Op.ADD, Op.SUB})


def _normalize_axes(axis: Any, ndim: int) -> tuple[int, ...] | None:
    """Normalize an axis int or tuple of ints to unique non-negative axes.

    Args:
        axis: Single integer axis or tuple of integer axes.
        ndim: Number of array dimensions.

    Returns:
        Tuple of normalized unique axes, or None if invalid or duplicated.
    """
    if isinstance(axis, bool):
        return None
    raw = (axis,) if isinstance(axis, int) else axis if isinstance(axis, tuple) else None
    if raw is None or not raw:
        return None
    out: list[int] = []
    seen: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        norm = item + ndim if item < 0 else item
        if norm < 0 or norm >= ndim or norm in seen:
            return None
        seen.add(norm)
        out.append(norm)
    return tuple(out)


def _summed_along_short_rows(node: Node) -> bool:
    """Say whether a node is a sum or a mean along a last axis of a few elements, of a float64 array.

    Args:
        node: A pending node.

    Returns:
        True for `np.sum` or `np.mean`, as a function or a method, of a
        pending node of two dimensions or more and `MIN_ELEMENTS` elements
        or more, along its last axis alone, by position or as `axis=`, with
        `keepdims=` or without, whose last axis is `SHORTEST_SUMMED_ROW` to
        `LONGEST_SUMMED_ROW` long. `dtype=`, `initial=`, `where=` and `out=`
        are never a node's (`rules.REDUCTION_KEYWORDS`).
    """
    if node.kind != rules.REDUCTION or node.name not in ROW_REDUCTIONS or node.dtype != FLOAT64:
        return False
    args = node.args
    reduced = args[0]
    if type(reduced) is not Node or reduced.dtype != FLOAT64 or not graph.is_known(reduced.shape):
        return False
    shape = reduced.shape
    if len(shape) < 2 or not SHORTEST_SUMMED_ROW <= shape[-1] <= LONGEST_SUMMED_ROW or _elements(shape) < MIN_ELEMENTS:
        return False
    axis = args[1] if len(args) > 1 else node.kwargs.get("axis")
    if axis is None:
        return False
    return _normalize_axes(axis, len(shape)) == (len(shape) - 1,)


def _short_row_sums(todo: list[Node], skip: set[int] | None = None) -> list[tuple[Node, Node | None, Node | None, list]]:
    """Find the sums along rows of a few elements in one computation, and the product each may be made with.

    A function of its own so that no name of it refers to a product when
    references are counted: `held_among` would take it for one the
    program holds.

    Args:
        todo: The pending nodes about to be computed. The caller's one list of them.
        skip: Node numbers already planned in an earlier pass of this computation, or None.

    Returns:
        (the sum or mean, the product it adds, the stack the product reads,
        the stack's columns) for each, where the product is a pending
        `a * b` or `a * a` of two float64 arrays of its shape, computed
        here, that nothing but the sum reads and the program holds no lazy
        array of; None for the product where there is none, and the sum
        then adds the array it reads once that has its value. The stack is
        a side of the product that `_stacked_side` says is read column by
        column, or None. The columns are what `_folded_column` gives for
        each of the stack's arrays, in order, and empty where there is no
        stack.
    """
    sums = [node for node in todo if node.kind == rules.REDUCTION and (not skip or node.number not in skip)
            and _summed_along_short_rows(node)]
    if not sums:
        return []
    taking = {node.number for node in todo}
    unread: dict[int, int] = {}
    uses = count_uses(todo, unread)
    held = held_among(todo, uses, unread)
    if skip:
        held = held | skip
    found = []
    for total in sums:
        reduced = total.args[0]
        number = reduced.number
        product = None
        if reduced.operation is not None and reduced.kind == rules.ELEMENTWISE and number in taking \
                and uses.get(number) == 1 and number not in held:
            read = operation_of(reduced)
            if read is not None and read[0] in ROW_PRODUCTS and all(
                    type(arg) in (Node, np.ndarray) and arg.dtype == FLOAT64 and tuple(arg.shape) == reduced.shape
                    and _may_be_in_c_order(arg) for arg in read[1]):
                product = reduced
        stack = None if product is None else _stacked_side(operation_of(product), taking, uses, held)
        columns = [] if stack is None else [_folded_column(column, taking, uses, held) for column in stack.args]
        if product is not None or _may_be_in_c_order(reduced):
            found.append((total, product, stack, columns))
    return found


def _stacked_side(read: tuple, taking: set[int], uses: dict[int, int], held: set[int]) -> Node | None:
    """Find the side of a product that is arrays put side by side, which a sum along rows may read column by column.

    Args:
        read: What `operation_of` gives for the product: its name and its operands.
        taking: The numbers of the nodes of the computation.
        uses: How many nodes of the computation read each node, by its number.
        held: The numbers of the nodes the program holds a lazy array of.

    Returns:
        The first operand of `a * b` that is a pending `np.dstack` of
        float64 arrays, computed here, that nothing but the product reads
        and the program holds no lazy array of. None when neither is, and
        for `a * a`.
    """
    if not STACKED or read[0] != Op.MUL:
        return None
    for arg in read[1]:
        if type(arg) is Node and arg.operation is rules.stack_last and arg.number in taking \
                and uses.get(arg.number) == 1 and arg.number not in held and all(
                    column.dtype == FLOAT64 and _may_be_in_c_order(column) for column in arg.args):
            return arg
    return None


def _folded_column(column: Node | np.ndarray, taking: set[int], uses: dict[int, int],
                   held: set[int]) -> tuple[Node | np.ndarray, Node | None, float | None]:
    """Read an array put side by side as an array plus a number, which the stacked sum may compute as it reads.

    `np.dstack((x - 1, y))` writes `x - 1` into an array of its own, which
    the pass then reads. `_fused.stacked_row_sums` can read `x` and add
    -1.0 to each element instead: the law `stack-fold`, for a column that
    is a difference or a sum with a number. A subtraction of `s` is, in
    IEEE 754, the addition of `-s`, and an addition is the same whichever
    side the number is on; the two differ only in the bits of a NaN, so
    a number that is NaN is not taken.

    Args:
        column: An array the stack reads: a node or an `ndarray`.
        taking: The numbers of the nodes of the computation.
        uses: How many nodes of the computation read each node, by its number.
        held: The numbers of the nodes the program holds a lazy array of.

    Returns:
        (the array the pass reads, the node computed inside the pass, the
        number added to each element). For a pending `a - s`, `a + s` or
        `s + a` of a float64 array `a` of the column's shape that may be
        walked in C order and a number `s` that is not NaN, computed here,
        read by the stack alone and held by nothing, that is `a`, the
        column, and `-s` or `s`. For any other column it is the column,
        None and None.
    """
    unchanged = (column, None, None)
    if type(column) is not Node or column.operation is None or column.kind != rules.ELEMENTWISE \
            or column.number not in taking or uses.get(column.number) != 1 or column.number in held:
        return unchanged
    read = operation_of(column)
    if read is None or read[0] not in FOLDED or len(read[1]) != 2:
        return unchanged
    left, right = read[1]
    if _is_number(right):
        side, number = left, right
    elif read[0] == Op.ADD and _is_number(left):
        side, number = right, left
    else:
        return unchanged
    if type(side) not in (Node, np.ndarray) or side.dtype != FLOAT64 or tuple(side.shape) != column.shape \
            or not _may_be_in_c_order(side):
        return unchanged
    # NumPy converts the number to float64 once, as `float()` does (`_is_number`).
    value = float(number)
    if value != value:
        return unchanged
    return side, column, -value if read[0] == Op.SUB else value


def _may_be_in_c_order(arg: Node | np.ndarray) -> bool:
    """Say whether an array a sum along rows reads may be walked in C order, as far as can be told before computing.

    Args:
        arg: A node or an `ndarray`.

    Returns:
        `_in_c_order` of its value where it has one; True for a node still
        pending, whose layout `_RowSum.run` looks at once it is computed.
    """
    if type(arg) is Node:
        if arg.operation is not None:
            return True
        if arg.failure is not None or type(arg.value) is not np.ndarray:
            return False
        arg = arg.value
    return _in_c_order(arg)


def _in_c_order(value: np.ndarray) -> bool:
    """Say whether NumPy walks an array in C order: what makes the arrays it computes from it C-contiguous.

    Args:
        value: A float64 array.

    Returns:
        True when the strides of its axes longer than one are positive and
        fall from each such axis to the next: NumPy's iterator then keeps
        the axes in the order written, and a product or a sum it makes of
        the array is laid out in C order, which is the layout
        `_RowSum.run` gives.
    """
    before = None
    for length, stride in zip(value.shape, value.strides):
        if length == 1:
            continue
        if stride <= 0 or (before is not None and stride >= before):
            return False
        before = stride
    return True


class _RowSum:
    """A sum or a mean along a last axis of a few elements, of an array or of a product made with it: one pass.

    NumPy calls its loop once for each row of such a sum, which costs more
    than the row's arithmetic: `np.sum(a * b, axis=-1)` on four million
    rows of two is 38 ms of the loop's calls after an 11 ms pass for the
    products. `_fused.row_sums` walks the rows itself, and multiplies as it
    adds when the product is computed inside, so there is no array of
    products. Each product is rounded and each row added from left to
    right from 0.0, which is NumPy's order for rows this short.
    """

    __slots__ = ("sources", "members", "target", "watched", "mean", "names", "status", "reason", "detail")

    def __init__(self, sources: list, members: list[Node], watched: int, mean: bool) -> None:
        """Remember one planned sum.

        Args:
            sources: What is added: the array the sum reads, or the two arrays of the product computed inside;
                nodes or `ndarray`s, of one shape.
            members: The product, when it is computed inside; otherwise empty.
            watched: The floating-point exceptions NumPy would report for these nodes, as `_fused`'s bits.
            mean: Whether the node is a mean, each sum divided by the row's length.
        """
        self.sources, self.members, self.watched, self.mean = sources, members, watched, mean
        # Nothing is written into part of an array here; `Plan.members` clears it with the rest.
        self.target = None
        has_product = len(sources) > 1 or bool(members)
        self.names = (ROW_SUMS_OF_PRODUCTS if has_product else ROW_SUMS,)
        self.status, self.reason, self.detail = STATUS_PLANNED, "", ""

    @property
    def kind(self) -> str:
        """What kind of fused group this is, for graph recording."""
        return KIND_ROW_SUM

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the sum's node by one pass over what it adds.

        Args:
            node: The pending sum or mean.
            quiet: Unused; accepted for `Plan.run` compatibility.

        Returns:
            True when the node has its value. False when it does not: an
            operand is missing, NumPy would lay out its result otherwise
            than in C order, or the pass raised an exception NumPy would
            have reported. The nodes are then NumPy's calls.
        """
        if node.origin in _flagged:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_FLAGGED
            return False
        values = []
        for source in self.sources:
            if type(source) is Node:
                if source.operation is not None or source.failure is not None:
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_MISSING
                    return False
                source = source.value
            if type(source) is not np.ndarray or not _in_c_order(source):
                STATS.declined += 1
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
            values.append(source)
        first = values[0]
        second = values[1] if len(values) > 1 else (first if self.members and len(values) == 1 else None)
        width = first.shape[-1]
        # In the shape the node has, with `keepdims` or without: an array of its own memory, as NumPy's is.
        sums = np.empty(node.shape)
        raised = _fused.row_sums(sums, first, second, width if self.mean else 0)
        if raised == _fused.DECLINED:
            STATS.declined += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        if raised & self.watched:
            STATS.flagged += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_EXCEPTION
            _leave_to_numpy(node.origin)
            return False
        node.value = sums
        graph.settle(node)
        self.status = STATUS_RAN
        name = ROW_SUMS_OF_PRODUCTS if second is not None else ROW_SUMS
        STATS.calls[name] = STATS.calls.get(name, 0) + 1
        STATS.fused_nodes += len(self.members)
        self.sources, self.members = (), ()
        return True


class _StackedRowSum:
    """A sum or a mean along the last axis of a product with arrays put side by side: one pass over the arrays.

    `np.sum(np.dstack((a, b)) * g, 2)` writes `a` and `b` side by side,
    then the products, then adds each row of two. The k-th element of a row
    of the stack is the element of the k-th array, so
    `_fused.stacked_row_sums` reads it there: there is no array of the
    columns side by side and none of products. A column that is an array
    plus or minus a number is read as the array, and the number added as
    it is read (`_folded_column`), so there is no array of it either. Each
    difference and each product is rounded and each row added from left to
    right from 0.0, as `_RowSum` does.
    """

    __slots__ = ("sources", "members", "target", "watched", "mean", "first", "addends",
                 "names", "status", "reason", "detail")

    def __init__(self, columns: list, addends: tuple[float | None, ...] | None, other: Node | np.ndarray,
                 members: list[Node], watched: int, mean: bool, first: bool) -> None:
        """Remember one planned sum.

        Args:
            columns: What the pass reads for the arrays that were put side by side, in their order: nodes or
                `ndarray`s of two dimensions.
            addends: The number added to each element of each of them, None for one read as it is; None
                when every one is.
            other: The other side of the product: a node or an `ndarray` with one more axis.
            members: The columns computed inside, the stack and the product, oldest first.
            watched: The floating-point exceptions NumPy would report for these nodes, as `_fused`'s bits.
            mean: Whether the node is a mean, each sum divided by the row's length.
            first: Whether the stack is the left side of the product.
        """
        self.sources, self.members, self.watched, self.mean, self.first = columns + [other], members, watched, mean, first
        self.addends = addends
        # Nothing is written into part of an array here; `Plan.members` clears it with the rest.
        self.target = None
        self.names = (STACKED_ROW_SUMS,)
        self.status, self.reason, self.detail = STATUS_PLANNED, "", ""

    @property
    def kind(self) -> str:
        """What kind of fused group this is, for graph recording."""
        return KIND_STACKED_ROW_SUM

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the sum's node by one pass over the columns and the other side of the product.

        Args:
            node: The pending sum or mean.
            quiet: Unused; accepted for `Plan.run` compatibility.

        Returns:
            True when the node has its value. False when it does not, for
            the reasons `_RowSum.run` gives; the stack, the product and the
            sum are then NumPy's calls.
        """
        if node.origin in _flagged:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_FLAGGED
            return False
        values = []
        for source in self.sources:
            if type(source) is Node:
                if source.operation is not None or source.failure is not None:
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_MISSING
                    return False
                source = source.value
            if type(source) is not np.ndarray or not _in_c_order(source):
                STATS.declined += 1
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
            values.append(source)
        columns = tuple(values[:-1])
        # In the shape the node has, with `keepdims` or without: an array of its own memory, as NumPy's is.
        sums = np.empty(node.shape)
        raised = _fused.stacked_row_sums(sums, columns, values[-1], int(self.first), len(columns) if self.mean else 0,
                                         self.addends)
        if raised == _fused.DECLINED:
            STATS.declined += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        if raised & self.watched:
            STATS.flagged += 1
            self.status, self.reason = STATUS_GIVEN_UP, REASON_EXCEPTION
            _leave_to_numpy(node.origin)
            return False
        node.value = sums
        graph.settle(node)
        self.status = STATUS_RAN
        STATS.calls[STACKED_ROW_SUMS] = STATS.calls.get(STACKED_ROW_SUMS, 0) + 1
        STATS.fused_nodes += len(self.members)
        self.sources, self.members = (), ()
        return True


def _plan_row_sum(total: Node, product: Node | None, stack: Node | None, columns: list, planned: Plan) -> None:
    """Plan a sum along rows of a few elements as one pass, with its product inside when it has one.

    Args:
        total: The sum or mean.
        product: The `a * b` or `a * a` it adds, computed inside; None to add the array it reads.
        stack: The side of the product that is arrays put side by side, read column by column and computed
            inside as well; None when the product has none.
        columns: What `_folded_column` gives for each array of the stack, in order; empty without a stack.
        planned: The computation's plan, which gains the group.
    """
    watched = _watched_under(total.errstate)
    if stack is not None:
        first, second = operation_of(product)[1]
        watched |= _watched_under(product.errstate)
        planned.inner.add(product.number)
        planned.inner.add(stack.number)
        members = [stack, product]
        for _, inside, _ in columns:
            if inside is not None:
                # Its exceptions are the pass's as well: one NumPy would report drops the pass.
                watched |= _watched_under(inside.errstate)
                planned.inner.add(inside.number)
                members.append(inside)
        members.sort(key=_number)
        addends = tuple(added for _, _, added in columns) if len(members) > 2 else None
        planned.groups[total.number] = _StackedRowSum([read for read, _, _ in columns], addends,
                                                      second if first is stack else first, members, watched,
                                                      total.name == Op.MEAN, first is stack)
        return
    if product is None:
        sources, members = [total.args[0]], []
    else:
        sources, members = list(operation_of(product)[1]), [product]
        watched |= _watched_under(product.errstate)
        planned.inner.add(product.number)
    planned.groups[total.number] = _RowSum(sources, members, watched, total.name == Op.MEAN)


# ---- Bitpacked boolean mask planner and evaluator (issue 594) ----


def _bm_size(shape: tuple[int, ...]) -> int:
    """Return element count for a concrete shape, or -1 if any length is unknown."""
    if not graph.is_known(shape):
        return -1
    return _elements(shape)


def _bm_scalar_for(val: Any, dtype: np.dtype) -> tuple[bool, Any]:
    """Convert a Python/NumPy scalar losslessly to match `dtype` with NumPy 2 promotion rules.

    Args:
        val: Candidate scalar operand.
        dtype: Target array dtype (`float64`, `float32`, `int64`, or `int32`).

    Returns:
        `(True, converted_scalar)` when lossless and promotion-identical to NumPy, else `(False, None)`.
    """
    if isinstance(val, (Node, np.ndarray)):
        return False, None
    tv = type(val)
    if dtype == np.float64 and (tv is float or tv is np.float64):
        return True, float(val)
    if dtype == np.float64 and tv is int:
        if abs(val) <= _BM_F64_EXACT_INT:
            return True, float(val)
        return False, None
    if not isinstance(val, (int, float, bool, np.integer, np.floating, np.bool_)):
        return False, None
    try:
        if np.result_type(dtype, val) != dtype:
            return False, None
    except TypeError:
        return False, None
    if dtype == np.float64:
        if isinstance(val, (int, bool, np.integer, np.bool_)):
            iv = int(val)
            if abs(iv) > _BM_F64_EXACT_INT:
                return False, None
            return True, float(iv)
        return True, float(val)
    if dtype == np.float32:
        if isinstance(val, (int, bool, np.integer, np.bool_)):
            iv = int(val)
            if abs(iv) > _BM_F32_EXACT_INT:
                return False, None
            return True, float(iv)
        fv = float(val)
        f32 = float(np.float32(fv))
        if np.isnan(fv) or f32 == fv:
            return True, f32
        # For Python float compared against float32 under NEP 50, NumPy casts the float to float32.
        if type(val) is float:
            return True, f32
        return False, None
    if dtype == np.int64:
        if not isinstance(val, (int, bool, np.integer, np.bool_)):
            return False, None
        iv = int(val)
        if _BM_I64_MIN <= iv <= _BM_I64_MAX:
            return True, iv
        return False, None
    if dtype == np.int32:
        if not isinstance(val, (int, bool, np.integer, np.bool_)):
            return False, None
        iv = int(val)
        if _BM_I32_MIN <= iv <= _BM_I32_MAX:
            return True, iv
        return False, None
    return False, None


def _bm_extract_array(arg: Any) -> np.ndarray | None:
    """Return a dense C-contiguous `ndarray` for a computed `Node` or raw `ndarray`, else None."""
    val = arg.value if type(arg) is Node else arg
    if type(val) is np.ndarray and val.flags.c_contiguous:
        return val
    return None


def _bm_extract_mask(arg: Any) -> Bitmask | None:
    """Return a `Bitmask` for a computed `Node` holding one, else None."""
    if type(arg) is Node and type(arg.value) is Bitmask:
        return arg.value
    return None


def _bm_is_0d_node(arg: Any) -> bool:
    """Return True when `arg` is a 0-d `Node` that acts as a scalar value."""
    return type(arg) is Node and arg.shape == ()


def _bm_match_scalar_cmp(node: Node) -> tuple[Any, int, Any, np.dtype] | None:
    """Match a pending comparison between a supported array and a lossless scalar or 0-d `Node`.

    Normalizes `scalar op array` to `array flip(op) scalar`.

    Returns:
        `(array_operand, op_code, scalar_or_node, dtype)` or None.
    """
    op = _BM_CMP_CODES.get(node.operation)
    if op is None or node.kwargs or len(node.args) != 2 or node.dtype != BOOLEAN:
        return None
    a, b = node.args
    a_is_arr = (type(a) is Node and a.shape != ()) or (type(a) is np.ndarray and a.ndim > 0)
    b_is_arr = (type(b) is Node and b.shape != ()) or (type(b) is np.ndarray and b.ndim > 0)
    if a_is_arr == b_is_arr:
        return None
    if a_is_arr:
        arr, sc, code = a, b, op
    else:
        arr, sc, code = b, a, _BM_CMP_FLIP[op]
    dt = arr.dtype
    if dt not in _BM_IN_DTYPES:
        return None
    shape = arr.shape
    if shape != node.shape:
        return None
    if not (len(shape) == 1 and shape[0] < graph.UNKNOWN_FLOOR) and not graph.is_known(shape):
        return None
    if _bm_is_0d_node(sc):
        try:
            if np.result_type(dt, sc.dtype) != dt:
                return None
        except TypeError:
            return None
        return arr, code, sc, dt
    ok, converted = _bm_scalar_for(sc, dt)
    if not ok:
        return None
    return arr, code, converted, dt


def _bm_match_array_cmp(node: Node) -> tuple[Any, Any, int, np.dtype] | None:
    """Match a pending comparison between two matching-dtype, matching-shape arrays."""
    op = _BM_CMP_CODES.get(node.operation)
    if op is None or node.kwargs or len(node.args) != 2 or node.dtype != BOOLEAN:
        return None
    a, b = node.args
    if type(a) not in (Node, np.ndarray) or type(b) not in (Node, np.ndarray):
        return None
    dt = a.dtype
    if dt not in _BM_IN_DTYPES or b.dtype != dt:
        return None
    if not graph.is_known(a.shape) or a.shape != b.shape or a.shape != node.shape:
        return None
    return a, b, op, dt


def _bm_match_unary_pred(node: Node) -> tuple[Any, int, np.dtype] | None:
    """Match `np.isfinite`, `np.isnan`, or `np.isinf` on `float64` or `float32`."""
    pred = _BM_PRED_CODES.get(node.operation)
    if pred is None or node.kwargs or len(node.args) != 1 or node.dtype != BOOLEAN:
        return None
    arr = node.args[0]
    if type(arr) not in (Node, np.ndarray):
        return None
    dt = arr.dtype
    if dt not in (np.float64, np.float32) or not graph.is_known(arr.shape) or arr.shape != node.shape:
        return None
    return arr, pred, dt


def _bm_match_write_op(node: Node) -> tuple[str, Any] | None:
    """Classify a deferred write node that operates on packed boolean masks.

    Returns:
        `("inplace_not", None)`, `("inplace_binop", combine_code)`,
        `("maskfill", (template, whole))`, or None.
    """
    if node.kind != rules.WRITE or type(node.operation) is not array._Write:
        return None
    wop = node.operation
    if wop.steps:
        return None
    perform = wop.perform
    if type(perform) is array._AssignThrough:
        return "maskfill", (perform.template, perform.whole)
    if type(perform) is array._Into and perform.function in _BM_NOT_OPS and len(node.args) == 2:
        return "inplace_not", None
    if node.name in _BM_INPLACE_NAMES and len(node.args) == 2:
        return "inplace_binop", _BM_INPLACE_NAMES[node.name]
    return None


def _bm_is_mask_consumer(node: Node, mask_id: int) -> bool:
    """Return True when `node` accepts a `Bitmask` directly without materializing it."""
    op = node.operation
    if op in _BM_BINOP_CODES and not node.kwargs and len(node.args) == 2:
        a, b = node.args
        return (type(a) in (Node, np.ndarray) and type(b) in (Node, np.ndarray)
                and a.dtype == BOOLEAN and b.dtype == BOOLEAN and a.shape == b.shape)
    if op in _BM_NOT_OPS and not node.kwargs and len(node.args) == 1:
        return True
    if op in _BM_REDUCE_OPS and len(node.args) == 1 and node.args[0].number == mask_id:
        if not node.kwargs or (len(node.kwargs) == 1 and "keepdims" in node.kwargs):
            return True
    if node.kind == rules.NONZERO and not node.kwargs and len(node.args) == 1:
        if op is np.flatnonzero:
            return True
        if node.name == "nonzero[0]" and len(node.args[0].shape) == 1:
            return True
    if type(op) is array._Select and len(node.args) == 2:
        sel = op
        if len(sel.template) == 1 and isinstance(sel.template[0], array._Slot) and node.args[1].number == mask_id:
            base = node.args[0]
            if type(base) in (Node, np.ndarray) and base.dtype in _BM_COMPRESS_DTYPES:
                if graph.is_known(base.shape) and base.shape == node.args[1].shape:
                    return True
    if op is np.where and len(node.args) == 3 and not node.kwargs and node.args[0].number == mask_id:
        if node.dtype in _BM_IN_DTYPES and graph.is_known(node.shape):
            return True
    wmatch = _bm_match_write_op(node)
    if wmatch is not None:
        wkind, winfo = wmatch
        if wkind == "maskfill":
            template, _ = winfo
            if (len(template) == 1 and isinstance(template[0], array._Slot)
                    and len(node.args) == 3 and node.args[2].number == mask_id
                    and node.dtype in _BM_IN_DTYPES and graph.is_known(node.shape)
                    and node.args[0].shape == node.args[2].shape):
                return True
        elif wkind == "inplace_not":
            return (
                node.dtype == BOOLEAN
                and len(node.args) == 2
                and type(node.args[0]) is Node
                and type(node.args[1]) is Node
                and node.args[0].dtype == BOOLEAN
                and node.args[1].dtype == BOOLEAN
                and node.args[0].shape == node.args[1].shape
                and node.args[1].number == mask_id
            )
        elif wkind == "inplace_binop":
            return (
                node.dtype == BOOLEAN
                and len(node.args) == 2
                and type(node.args[0]) is Node
                and type(node.args[1]) in (Node, np.ndarray)
                and node.args[0].dtype == BOOLEAN
                and node.args[1].dtype == BOOLEAN
                and node.args[0].shape == node.args[1].shape
            )
    return False


def _bm_reusable_mask(write: Node, held: int = 0) -> bool:
    """Return True when a boolean write's `Bitmask` words buffer may be overwritten in place.

    Args:
        write: Pending boolean write node whose first operand is the target node.
        held: Number of extra references to `write.args[0]` held by the caller's plan.

    Returns:
        True when `write.args[0]` holds an unexposed, uniquely owned `Bitmask`
        whose `words` buffer can be mutated in place.
    """
    if not write.args:
        return False
    old = write.args[0]
    if type(old) is not Node or old.operation is not None or old.failure is not None or old.exposed:
        return False
    bm = old.value
    if type(bm) is not Bitmask or bm.words.base is not None or not bm.words.flags.writeable:
        return False
    # Sole owner check: the write node holds `old` (plus any alias occurrences in `write.args[1:]`),
    # the plan may hold `held` references, `old.value` holds `bm`, and `bm.words` has no views.
    extra_args = sum(1 for a in write.args[1:] if a is old)
    return sys.getrefcount(old) <= 3 + held + extra_args and sys.getrefcount(bm) <= 3 and sys.getrefcount(bm.words) <= 2


def _bm_settle(node: Node, value: Any, rep: int, quiet: Any) -> None:
    """Store a computed result on `node`, update unknown shape if needed, and settle it."""
    node.value = value
    node.rep = int(rep)
    if not graph.is_known(node.shape):
        node.shape = value[0].shape if type(value) is tuple else value.shape
    origin = node.origin
    graph.settle(node)
    if quiet is not None and getattr(quiet, "caught", None):
        quiet.note(origin)


def _sym_exact_const_sum(const: Constant, node_dtype: np.dtype) -> tuple[bool, Any]:
    """Return `(True, scalar)` when `sum(const)` is bit-exact in O(1), else `(False, None)`.

    Exact cases:
    - Empty array (`size == 0`): `+0.0` (or integer `0`).
    - Integer or boolean dtype: exact arithmetic modulo target width.
    - Float dtype: `+0.0`, `-0.0`, `±inf`, `NaN`, or exact integer/power-of-two fill
      whose product `size * fill` incurs zero rounding (`abs(size * fill) <= 2^53` for f64,
      `<= 2^24` for f32). General floats like `0.1` return `(False, None)` to avoid
      diverging from NumPy's pairwise summation (`symbolic-sum-const-f64`).
    """
    n = const.size
    fill = const.fill_value
    if n == 0:
        return True, node_dtype.type(0)
    if node_dtype in _SYM_EXACT_INT_SUM_DTYPES:
        total = n * int(fill)
        if node_dtype == BOOLEAN:
            return True, np.bool_(total != 0)
        if node_dtype.kind == "u":
            mask = (1 << (node_dtype.itemsize * 8)) - 1
            return True, node_dtype.type(total & mask)
        bits = node_dtype.itemsize * 8
        mask = (1 << bits) - 1
        wrapped = total & mask
        if wrapped >= (1 << (bits - 1)):
            wrapped -= (1 << bits)
        return True, node_dtype.type(wrapped)
    if node_dtype.kind == "f":
        val = float(fill)
        if np.isnan(val):
            return True, node_dtype.type(fill)
        if np.isinf(val):
            return True, node_dtype.type(fill)
        if val == 0.0:
            # NumPy's pairwise sum of all `-0.0` stays `-0.0` when non-empty.
            return True, node_dtype.type(fill)
        if const.dtype.kind == "f":
            limit = _BM_F64_EXACT_INT if node_dtype == FLOAT64 else _BM_F32_EXACT_INT
            if val.is_integer() and abs(n * int(val)) <= limit:
                return True, node_dtype.type(n * int(val))
    return False, None


def _sym_arange_int_sum(ar: Arange, node_dtype: np.dtype) -> tuple[bool, Any]:
    """Return `(True, scalar)` for exact closed-form integer `sum(arange)`, else `(False, None)`."""
    if ar.dtype.kind not in ("i", "u") or node_dtype.kind not in ("i", "u"):
        return False, None
    n = ar.size
    if n == 0:
        return True, node_dtype.type(0)
    s = int(ar.start)
    st = int(ar.step)
    # Exact mathematical sum in Python arbitrary-precision integer.
    total = (n * (2 * s + (n - 1) * st)) // 2
    bits = node_dtype.itemsize * 8
    mask = (1 << bits) - 1
    if node_dtype.kind == "u":
        return True, node_dtype.type(total & mask)
    wrapped = total & mask
    if wrapped >= (1 << (bits - 1)):
        wrapped -= (1 << bits)
    return True, node_dtype.type(wrapped)


def _sym_arange_minmax(ar: Arange, is_max: bool) -> tuple[bool, Any]:
    """Return `(True, scalar)` for exact O(1) `min`/`max` on an integer `Arange`."""
    if ar.size == 0:
        raise ValueError("zero-size array to reduction operation "
                         f"{'maximum' if is_max else 'minimum'} which has no identity")
    if ar.dtype.kind not in ("i", "u"):
        return False, None
    first = int(ar.start)
    last = first + (ar.size - 1) * int(ar.step)
    chosen = max(first, last) if is_max else min(first, last)
    return True, ar.dtype.type(chosen)


def _sym_unwrap_value(arg: Any) -> Any:
    """Return the underlying value of a `Node` or literal argument."""
    return arg.value if type(arg) is Node else arg


def _sym_matches_dtype(dense: np.ndarray, scalar: Any, out_dtype: np.dtype) -> bool:
    """Verify NEP-50-safe dtype promotion before substituting a scalar for a `Constant`."""
    try:
        return np.result_type(dense, scalar) == out_dtype
    except TypeError:
        return False


def _sym_settle_flags(node: Node, value: Any, rep: RepKind, flags: int,
                      dense_args: tuple[Any, ...], quiet: Any) -> bool:
    """Settle a symbolic SIMD kernel result, or replay dense NumPy if a watched FP flag fired."""
    watched = _watched_under(node.errstate) if node.errstate else 0
    if flags & watched:
        return False
    _bm_settle(node, value, rep, quiet)
    return True


def _sym_const_axis_reduce(const: Constant, op: Any, axis: Any, keepdims: bool,
                           node_dtype: np.dtype) -> tuple[bool, Any, RepKind]:
    """Compute an exact `axis=` reduction on a `Constant` descriptor without allocating."""
    ndim = len(const.shape)
    if axis is None:
        norm_axes = tuple(range(ndim))
    elif isinstance(axis, (int, np.integer)) and not isinstance(axis, bool):
        ax = int(axis)
        if ax < 0:
            ax += ndim
        if ax < 0 or ax >= ndim:
            return False, None, RepKind.DENSE
        norm_axes = (ax,)
    elif isinstance(axis, tuple) and all(isinstance(a, (int, np.integer)) and not isinstance(a, bool) for a in axis):
        norm = []
        for a in axis:
            ax = int(a)
            if ax < 0:
                ax += ndim
            if ax < 0 or ax >= ndim or ax in norm:
                return False, None, RepKind.DENSE
            norm.append(ax)
        norm_axes = tuple(norm)
    else:
        return False, None, RepKind.DENSE
    norm_set = set(norm_axes)
    reduced_len = 1
    for ax in norm_axes:
        reduced_len *= const.shape[ax]
    if keepdims:
        out_shape = tuple(1 if idx in norm_set else dim for idx, dim in enumerate(const.shape))
    else:
        out_shape = tuple(dim for idx, dim in enumerate(const.shape) if idx not in norm_set)
    out_size = _elements(out_shape)
    if op in _SYM_MINMAX_OPS:
        if reduced_len == 0:
            raise ValueError("zero-size array to reduction operation "
                             f"{'maximum' if op in (np.max, np.amax) else 'minimum'} which has no identity")
        fill = node_dtype.type(const.fill_value)
    elif op in _SYM_LOGIC_REDUCE_OPS:
        nonzero = bool(const.fill_value != 0) if not (const.dtype.kind == "f" and np.isnan(const.fill_value)) else True
        if op is np.any:
            fill = np.bool_(reduced_len > 0 and nonzero)
        elif op is np.all:
            fill = np.bool_(reduced_len == 0 or nonzero)
        else:
            fill = node_dtype.type(reduced_len if nonzero else 0)
    elif op in _SYM_SUM_OPS:
        slice_const = Constant(const.fill_value, (reduced_len,), const.dtype, reduced_len)
        ok, fill = _sym_exact_const_sum(slice_const, node_dtype)
        if not ok:
            return False, None, RepKind.DENSE
    else:
        return False, None, RepKind.DENSE
    if not out_shape:
        return True, fill, RepKind.DENSE
    return True, Constant(fill, out_shape, node_dtype, out_size), RepKind.SYMBOLIC


def _eval_symbolic_node(node: Node, quiet: Any = None) -> bool:
    """Execute one node with symbolic (`Constant`, `Arange`, `Broadcast`, `Repeat`) operands.

    Returns:
        True when `node` was computed and settled. False to fall back cleanly to
        transient materialization + dense NumPy.
    """
    op = node.operation
    args = node.args
    if not args:
        return False
    sym_vals = [_sym_unwrap_value(arg) for arg in args]
    sym_types = [type(v) for v in sym_vals]

    # 1. Exact O(1) reductions or view preservation on `Constant`.
    if len(args) == 1 and sym_types[0] is Constant:
        const = sym_vals[0]
        if op in (np.reshape, np.transpose, np.squeeze, np.expand_dims, np.ravel):
            view_res = array._try_symbolic_view(op, args if len(args) == 1 else (args[0],), node.kwargs)
            if view_res is not None and type(view_res._node.value) is Constant:
                _bm_settle(node, view_res._node.value, RepKind.SYMBOLIC, quiet)
                return True
    if len(args) == 2 and sym_types[0] is Constant and op in (np.reshape, np.transpose, np.squeeze, np.expand_dims):
        view_res = array._try_symbolic_view(op, (args[0], sym_vals[1]), node.kwargs)
        if view_res is not None and type(view_res._node.value) is Constant:
            _bm_settle(node, view_res._node.value, RepKind.SYMBOLIC, quiet)
            return True
    if len(args) == 1 and sym_types[0] is Constant:
        const = sym_vals[0]
        if op in _SYM_MINMAX_OPS or op in _SYM_LOGIC_REDUCE_OPS or op in _SYM_SUM_OPS:
            if node.kwargs:
                if not set(node.kwargs).issubset({"axis", "keepdims"}):
                    return False
                ok, val, rep = _sym_const_axis_reduce(
                    const, op, node.kwargs.get("axis", None), bool(node.kwargs.get("keepdims", False)), node.dtype
                )
                if ok:
                    _bm_settle(node, val, rep, quiet)
                    return True
                return False
            if op in _SYM_MINMAX_OPS:
                if const.size == 0:
                    raise ValueError("zero-size array to reduction operation "
                                     f"{'maximum' if op in (np.max, np.amax) else 'minimum'} which has no identity")
                _bm_settle(node, node.dtype.type(const.fill_value), RepKind.DENSE, quiet)
                return True
            if op in _SYM_LOGIC_REDUCE_OPS:
                nonzero = bool(const.fill_value != 0) if not (const.dtype.kind == "f" and np.isnan(const.fill_value)) else True
                if op is np.any:
                    val: Any = np.bool_(const.size > 0 and nonzero)
                elif op is np.all:
                    val = np.bool_(const.size == 0 or nonzero)
                else:
                    val = node.dtype.type(const.size if nonzero else 0)
                _bm_settle(node, val, RepKind.DENSE, quiet)
                return True
            ok, val = _sym_exact_const_sum(const, node.dtype)
            if ok:
                _bm_settle(node, val, RepKind.DENSE, quiet)
                return True
            return False
        if isinstance(op, np.ufunc) and op.nin == 1 and op.nout == 1 and not node.kwargs and const.size >= 1:
            # Constant folding on a 1-element array preserves warnings, FP flags, NaN payloads, and -0.0.
            probe = np.array([const.fill_value], dtype=const.dtype)
            res = op(probe)
            out_const = Constant(res[0], const.shape, res.dtype, const.size)
            _bm_settle(node, out_const, RepKind.SYMBOLIC, quiet)
            return True
        return False

    # 2. Exact O(1) reductions on `Arange`.
    if len(args) == 1 and sym_types[0] is Arange and not node.kwargs:
        ar = sym_vals[0]
        if op in _SYM_SUM_OPS:
            ok, val = _sym_arange_int_sum(ar, node.dtype)
            if ok:
                _bm_settle(node, val, RepKind.DENSE, quiet)
                return True
            return False
        if op in _SYM_MINMAX_OPS:
            ok, val = _sym_arange_minmax(ar, op in (np.max, np.amax))
            if ok:
                _bm_settle(node, val, RepKind.DENSE, quiet)
                return True
            return False
        if op in _SYM_LOGIC_REDUCE_OPS and ar.dtype.kind in ("i", "u"):
            n = ar.size
            if n == 0:
                val = np.bool_(False) if op is np.any else (np.bool_(True) if op is np.all else node.dtype.type(0))
                _bm_settle(node, val, RepKind.DENSE, quiet)
                return True
            s, st = int(ar.start), int(ar.step)
            has_zero = (s == 0) or (st != 0 and (-s) % st == 0 and 0 <= (-s) // st < n)
            if op is np.any:
                val = np.bool_(not (n == 1 and s == 0))
            elif op is np.all:
                val = np.bool_(not has_zero)
            else:
                val = node.dtype.type(n - (1 if has_zero else 0))
            _bm_settle(node, val, RepKind.DENSE, quiet)
            return True
        return False

    # 3. Exact O(|source|) reductions on `Repeat`.
    if len(args) == 1 and sym_types[0] is Repeat and not node.kwargs:
        rep_val = sym_vals[0]
        if op in _SYM_MINMAX_OPS:
            if rep_val.size == 0:
                raise ValueError("zero-size array to reduction operation "
                                 f"{'maximum' if op in (np.max, np.amax) else 'minimum'} which has no identity")
            _bm_settle(node, op(rep_val.source), RepKind.DENSE, quiet)
            return True
        if op in _SYM_LOGIC_REDUCE_OPS:
            if rep_val.repeats == 0 or rep_val.source.size == 0:
                val = np.bool_(False) if op is np.any else (np.bool_(True) if op is np.all else node.dtype.type(0))
            elif op is np.any:
                val = np.any(rep_val.source)
            elif op is np.all:
                val = np.all(rep_val.source)
            else:
                val = node.dtype.type(int(np.count_nonzero(rep_val.source)) * rep_val.repeats)
            _bm_settle(node, val, RepKind.DENSE, quiet)
            return True
        if op in _SYM_SUM_OPS and node.dtype in _SYM_EXACT_INT_SUM_DTYPES:
            src_sum = int(np.sum(rep_val.source, dtype=node.dtype)) if node.dtype != BOOLEAN else int(np.any(rep_val.source))
            total = src_sum * rep_val.repeats
            if node.dtype == BOOLEAN:
                val = np.bool_(total != 0)
            elif node.dtype.kind == "u":
                val = node.dtype.type(total & ((1 << (node.dtype.itemsize * 8)) - 1))
            else:
                bits = node.dtype.itemsize * 8
                mask = (1 << bits) - 1
                wrapped = total & mask
                if wrapped >= (1 << (bits - 1)):
                    wrapped -= (1 << bits)
                val = node.dtype.type(wrapped)
            _bm_settle(node, val, RepKind.DENSE, quiet)
            return True

    # 4. Binary elementwise ufuncs involving `Constant`, `Arange`, or `Repeat`.
    if isinstance(op, np.ufunc) and op.nin == 2 and op.nout == 1 and not node.kwargs and len(args) == 2:
        a, b = sym_vals
        ta, tb = sym_types
        # Constant + Constant (same shape) or Constant + scalar -> Constant in O(1).
        if ta is Constant and tb is Constant and a.shape == b.shape:
            res = op(np.array([a.fill_value], dtype=a.dtype), np.array([b.fill_value], dtype=b.dtype))
            _bm_settle(node, Constant(res[0], a.shape, res.dtype, a.size), RepKind.SYMBOLIC, quiet)
            return True
        if ta is Constant and (np.isscalar(b) or (tb is np.ndarray and b.ndim == 0)):
            b_arr = np.array([b.item() if tb is np.ndarray else b])
            res = op(np.array([a.fill_value], dtype=a.dtype), b_arr)
            if res.dtype == node.dtype:
                _bm_settle(node, Constant(res[0], a.shape, res.dtype, a.size), RepKind.SYMBOLIC, quiet)
                return True
        if tb is Constant and (np.isscalar(a) or (ta is np.ndarray and a.ndim == 0)):
            a_arr = np.array([a.item() if ta is np.ndarray else a])
            res = op(a_arr, np.array([b.fill_value], dtype=b.dtype))
            if res.dtype == node.dtype:
                _bm_settle(node, Constant(res[0], b.shape, res.dtype, b.size), RepKind.SYMBOLIC, quiet)
                return True
        # Dense + Constant or Constant + Dense -> substitute scalar when NEP-50 promotion matches.
        if tb is Constant and ta is np.ndarray and a.shape == b.shape:
            if _sym_matches_dtype(a, b.fill_value, node.dtype):
                res = op(a, b.fill_value)
                _bm_settle(node, res, RepKind.DENSE, quiet)
                return True
        if ta is Constant and tb is np.ndarray and a.shape == b.shape:
            if _sym_matches_dtype(b, a.fill_value, node.dtype):
                res = op(a.fill_value, b)
                _bm_settle(node, res, RepKind.DENSE, quiet)
                return True
        # Dense + Arange (or Arange + Dense) via zero-alloc SIMD kernels.
        if _fused is not None and hasattr(_fused, "symbolic_arange_binop"):
            sym_code = _SYM_OP_CODES.get(op)
            if sym_code is not None and (ta is Arange) != (tb is Arange):
                reverse = 1 if ta is Arange else 0
                ar = a if reverse else b
                arr = b if reverse else a
                if (type(arr) is np.ndarray and arr.ndim == 1 and arr.shape == ar.shape
                        and arr.flags.c_contiguous and arr.dtype == ar.dtype and node.dtype == ar.dtype):
                    # NumPy's float64 `arange` uses `delta = (start + step) - start`. Use the SIMD kernel
                    # only when `delta == step` (exact IEEE-754 step) or integer dtype; otherwise fall back.
                    if ar.dtype == FLOAT64 and ar.f64_delta != float(ar.step_val):
                        return False
                    start_arg = float(ar.start_val) if ar.dtype == FLOAT64 else int(ar.start_val)
                    step_arg = float(ar.step_val) if ar.dtype == FLOAT64 else int(ar.step_val)
                    res_pair = _fused.symbolic_arange_binop(arr, start_arg, step_arg, sym_code, reverse)
                    if res_pair is not None:
                        out_arr, flags = res_pair
                        return _sym_settle_flags(node, out_arr, RepKind.DENSE, flags, sym_vals, quiet)
            # Comparisons between dense and Arange emit packed Bitmask directly.
            cmp_code = _BM_CMP_CODES.get(op)
            if (cmp_code is not None and _bitmasks_enabled and node.dtype == BOOLEAN
                    and (ta is Arange) != (tb is Arange) and hasattr(_fused, "symbolic_arange_cmp_bitmask")):
                reverse = 1 if ta is Arange else 0
                ar = a if reverse else b
                arr = b if reverse else a
                if (type(arr) is np.ndarray and arr.ndim == 1 and arr.shape == ar.shape
                        and arr.flags.c_contiguous and arr.dtype == ar.dtype
                        and ar.dtype in (FLOAT64, np.dtype(np.int64))):
                    if ar.dtype == FLOAT64 and ar.f64_delta != float(ar.step_val):
                        return False
                    start_arg = float(ar.start_val) if ar.dtype == FLOAT64 else int(ar.start_val)
                    step_arg = float(ar.step_val) if ar.dtype == FLOAT64 else int(ar.step_val)
                    words = _fused.symbolic_arange_cmp_bitmask(arr, start_arg, step_arg, cmp_code, reverse)
                    if words is not None:
                        _bm_settle(node, Bitmask(words, ar.shape, ar.size, clean=True), RepKind.BITMASK, quiet)
                        return True
        # Dense + Repeat (or Repeat + Dense) via zero-alloc C kernels.
        if _fused is not None and hasattr(_fused, "symbolic_repeat_binop"):
            sym_code = _SYM_OP_CODES.get(op)
            if sym_code is not None and (ta is Repeat) != (tb is Repeat):
                reverse = 1 if ta is Repeat else 0
                rep_val = a if reverse else b
                arr = b if reverse else a
                if (type(arr) is np.ndarray and arr.shape == rep_val.shape and arr.flags.c_contiguous
                        and arr.dtype == FLOAT64 and rep_val.dtype == FLOAT64
                        and rep_val.source.flags.c_contiguous):
                    res_pair = _fused.symbolic_repeat_binop(
                        arr, rep_val.source, rep_val.repeats, rep_val.axis, sym_code, reverse
                    )
                    if res_pair is not None:
                        out_arr, flags = res_pair
                        return _sym_settle_flags(node, out_arr, RepKind.DENSE, flags, sym_vals, quiet)

    return False


# `np.errstate` modes whose side effects cannot be caught and discarded after running on unused palette slots.
_DICT_SIDE_EFFECT_ERR_MODES = frozenset(("call", "print", "log"))


def _dict_apply_palette_ufunc(d: Dictionary, fn: Callable[[np.ndarray], np.ndarray],
                              node: Node, quiet: Any) -> tuple[bool, np.ndarray | None]:
    """Apply an elementwise callable to `d.palette` with unused-slot error and warning safety.

    When `d.palette_exact` is False, an unused slot (such as `0.0` in `1.0 / d`
    or `-1.0` in `np.log(d)`) must not raise, warn, or invoke error callbacks.
    If an error or warning occurs (or the active `errstate` has side effects),
    evaluate only the verified used slots under the active `errstate`.
    """
    import warnings as _warnings
    if d.palette_exact or d.palette.size == 0:
        out_pal = fn(d.palette)
        return True, out_pal
    err = node.errstate if node.errstate is not None else np.geterr()
    has_side_effect_err = any(mode in _DICT_SIDE_EFFECT_ERR_MODES for mode in err.values())
    if not has_side_effect_err:
        raised = False
        with graph.capture_warnings() as caught:
            try:
                out_pal = fn(d.palette)
            except FloatingPointError:
                raised = True
        if not raised and not caught:
            return True, out_pal
    used = d.used_mask()
    if not np.any(used):
        with np.errstate(all="ignore"), graph.suppress_warnings():
            out_pal = fn(d.palette)
        return True, out_pal
    with graph.capture_warnings() as used_caught:
        used_res = fn(d.palette[used])
    out_pal = np.empty(d.palette.size, dtype=used_res.dtype)
    out_pal[used] = used_res
    unused = ~used
    if np.any(unused):
        out_pal[unused] = used_res[0]
    if used_caught:
        if quiet is not None and hasattr(quiet, "found"):
            for w in used_caught:
                quiet.found.append((w, node.origin))
        else:
            for w in used_caught:
                _warnings.warn(w.message, w.category)
    return True, out_pal


def _dict_int_sum(d: Dictionary, node_dtype: np.dtype) -> tuple[bool, Any]:
    """Compute exact integer/bool `sum(d)` from the counts of the codes, or in one pass over them.

    Args:
        d: The dictionary-encoded operand.
        node_dtype: The dtype NumPy gives the sum.

    Returns:
        `(True, sum)`, or `(False, None)` when the dtypes are not exact integers.
    """
    if node_dtype not in _SYM_EXACT_INT_SUM_DTYPES or d.dtype not in _SYM_EXACT_INT_SUM_DTYPES:
        return False, None
    if d.size == 0:
        return True, node_dtype.type(0)
    if (not d.has_counts and d.dtype == np.dtype(np.int64) and node_dtype == np.dtype(np.int64)
            and _fused is not None and hasattr(_fused, "dict_sum_i64_small")):
        res = _fused.dict_sum_i64_small(d.codes, d.palette)
        if res is not None:
            return True, np.int64(res)
    counts = d.counts()
    pal_i = d.palette.astype(np.int64, copy=False)
    total = int(np.sum(counts * pal_i, dtype=np.int64))
    if node_dtype == BOOLEAN:
        return True, np.bool_(total != 0)
    if node_dtype.kind == "u":
        return True, node_dtype.type(total & ((1 << (node_dtype.itemsize * 8)) - 1))
    bits = node_dtype.itemsize * 8
    mask = (1 << bits) - 1
    wrapped = total & mask
    if wrapped >= (1 << (bits - 1)):
        wrapped -= (1 << bits)
    return True, node_dtype.type(wrapped)


def _rle_int_sum(r: RLE, node_dtype: np.dtype) -> tuple[bool, Any]:
    """Compute exact integer/bool `sum(r)` in O(R)."""
    if node_dtype not in _SYM_EXACT_INT_SUM_DTYPES or r.dtype not in _SYM_EXACT_INT_SUM_DTYPES:
        return False, None
    if r.size == 0:
        return True, node_dtype.type(0)
    lengths = r.run_lengths()
    vals = r.values.astype(np.int64, copy=False)
    total = int(np.sum(vals * lengths, dtype=np.int64))
    if node_dtype == BOOLEAN:
        return True, np.bool_(total != 0)
    if node_dtype.kind == "u":
        return True, node_dtype.type(total & ((1 << (node_dtype.itemsize * 8)) - 1))
    bits = node_dtype.itemsize * 8
    mask = (1 << bits) - 1
    wrapped = total & mask
    if wrapped >= (1 << (bits - 1)):
        wrapped -= (1 << bits)
    return True, node_dtype.type(wrapped)


def _eval_dict_node(node: Node, quiet: Any = None) -> bool:
    """Execute a node with `Dictionary` operand(s) in O(|D|) without materializing dense bytes."""
    op = node.operation
    args = node.args
    vals = [_sym_unwrap_value(a) for a in args]
    types = [type(v) for v in vals]

    # Single-operand Dictionary ops.
    if len(args) == 1 and types[0] is Dictionary:
        d: Dictionary = vals[0]
        # Unary ufuncs -> apply to palette in O(|D|).
        if isinstance(op, np.ufunc) and op.nin == 1 and op.nout == 1 and not node.kwargs:
            ok, out_pal = _dict_apply_palette_ufunc(d, op, node, quiet)
            if ok and out_pal is not None and out_pal.dtype == node.dtype:
                _bm_settle(node, d.with_palette(out_pal), RepKind.DICTIONARY, quiet)
                return True
            return False
        # Exact reductions.
        if not node.kwargs:
            if op in _SYM_MINMAX_OPS:
                if d.size == 0:
                    raise ValueError("zero-size array to reduction operation "
                                     f"{'maximum' if op in (np.max, np.amax) else 'minimum'} which has no identity")
                used_pal = d.palette if d.palette_exact else d.palette[d.used_mask()]
                _bm_settle(node, node.dtype.type(op(used_pal)), RepKind.DENSE, quiet)
                return True
            if op in _SYM_LOGIC_REDUCE_OPS:
                if d.size == 0:
                    res: Any = np.bool_(False) if op is np.any else (np.bool_(True) if op is np.all else node.dtype.type(0))
                elif op is np.any:
                    used_pal = d.palette if d.palette_exact else d.palette[d.used_mask()]
                    res = np.bool_(np.any(used_pal))
                elif op is np.all:
                    used_pal = d.palette if d.palette_exact else d.palette[d.used_mask()]
                    res = np.bool_(np.all(used_pal))
                else:
                    counts = d.counts()
                    nz = d.palette != 0
                    res = node.dtype.type(int(np.sum(counts[nz], dtype=np.int64)))
                _bm_settle(node, res, RepKind.DENSE, quiet)
                return True
            if op in _SYM_SUM_OPS:
                ok, res = _dict_int_sum(d, node.dtype)
                if ok:
                    _bm_settle(node, res, RepKind.DENSE, quiet)
                    return True
                return False
            if op is np.unique:
                if d.dtype.kind == "f" and not d.sorted_palette:
                    return False
                used_pal = d.palette if d.palette_exact else d.palette[d.used_mask()]
                res_u = used_pal if d.sorted_palette else np.unique(used_pal)
                _bm_settle(node, res_u.copy(), RepKind.DENSE, quiet)
                return True
            if op is np.bincount and len(d.shape) == 1 and d.dtype.kind in ("i", "u"):
                used = d.used_mask()
                used_pal = d.palette if d.palette_exact else d.palette[used]
                if used_pal.size == 0:
                    _bm_settle(node, np.empty(0, dtype=np.int64), RepKind.DENSE, quiet)
                    return True
                if np.min(used_pal) < 0:
                    raise ValueError("'list' argument must have no negative elements")
                counts = d.counts()
                used_cnt = counts if d.palette_exact else counts[used]
                max_v = int(np.max(used_pal))
                out_bc = np.zeros(max_v + 1, dtype=np.int64)
                np.add.at(out_bc, used_pal.astype(np.intp, copy=False), used_cnt)
                _bm_settle(node, out_bc, RepKind.DENSE, quiet)
                return True
        if op is np.unique and set(node.kwargs) == {"return_counts"} and node.kwargs["return_counts"]:
            if d.dtype.kind == "f" and not d.sorted_palette:
                return False
            counts = d.counts()
            used = d.used_mask()
            used_pal = d.palette if d.palette_exact else d.palette[used]
            used_cnt = counts if d.palette_exact else counts[used]
            if d.sorted_palette:
                _bm_settle(node, (used_pal.copy(), used_cnt.copy()), RepKind.DENSE, quiet)
                return True
            order = np.argsort(used_pal)
            s_pal = used_pal[order]
            s_cnt = used_cnt[order]
            u_pal, inv = np.unique(s_pal, return_inverse=True)
            if u_pal.size == s_pal.size:
                _bm_settle(node, (u_pal, s_cnt), RepKind.DENSE, quiet)
            else:
                agg = np.zeros(u_pal.size, dtype=np.int64)
                np.add.at(agg, inv, s_cnt)
                _bm_settle(node, (u_pal, agg), RepKind.DENSE, quiet)
            return True
        return False

    # `np.clip(d, lo, hi)` on palette in O(|D|).
    if op is np.clip and len(args) == 3 and types[0] is Dictionary and not node.kwargs:
        d = vals[0]
        lo, hi = vals[1], vals[2]
        if (lo is None or np.isscalar(lo)) and (hi is None or np.isscalar(hi)):
            out_pal = np.clip(d.palette, lo, hi)
            if out_pal.dtype == node.dtype:
                _bm_settle(node, d.with_palette(out_pal), RepKind.DICTIONARY, quiet)
                return True
        return False

    # `np.isin(d, test)` on palette in O(|D|).
    if op is np.isin and len(args) == 2 and types[0] is Dictionary and not node.kwargs:
        d = vals[0]
        test_arr = vals[1]
        if type(test_arr) is np.ndarray or np.isscalar(test_arr) or isinstance(test_arr, (list, tuple, set)):
            hit_pal = np.isin(d.palette, test_arr)
            if _bitmasks_enabled and _fused is not None and hasattr(_fused, "dict_cmp_bitmask") and d.size >= MIN_ELEMENTS:
                words = _fused.dict_cmp_bitmask(d.codes, hit_pal)
                if words is not None:
                    _bm_settle(node, Bitmask(words, d.shape, d.size, clean=True), RepKind.BITMASK, quiet)
                    return True
            _bm_settle(node, d.with_palette(hit_pal), RepKind.DICTIONARY, quiet)
            return True
        return False

    # Binary scalar ufuncs `(Dictionary, scalar)` or `(scalar, Dictionary)` -> O(|D|).
    if isinstance(op, np.ufunc) and op.nin == 2 and op.nout == 1 and not node.kwargs and len(args) == 2:
        a, b = vals
        ta, tb = types
        if ta is Dictionary and (np.isscalar(b) or (tb is np.ndarray and b.ndim == 0)):
            b_val = b[()] if tb is np.ndarray else b
            ok, out_pal = _dict_apply_palette_ufunc(a, lambda p: op(p, b_val), node, quiet)
            if ok and out_pal is not None and out_pal.dtype == node.dtype:
                if op in _BM_CMP_CODES and out_pal.dtype == BOOLEAN and _bitmasks_enabled and a.size >= MIN_ELEMENTS:
                    if _fused is not None and hasattr(_fused, "dict_cmp_bitmask"):
                        words = _fused.dict_cmp_bitmask(a.codes, out_pal)
                        if words is not None:
                            _bm_settle(node, Bitmask(words, a.shape, a.size, clean=True), RepKind.BITMASK, quiet)
                            return True
                _bm_settle(node, a.with_palette(out_pal), RepKind.DICTIONARY, quiet)
                return True
        if tb is Dictionary and (np.isscalar(a) or (ta is np.ndarray and a.ndim == 0)):
            a_val = a[()] if ta is np.ndarray else a
            ok, out_pal = _dict_apply_palette_ufunc(b, lambda p: op(a_val, p), node, quiet)
            if ok and out_pal is not None and out_pal.dtype == node.dtype:
                if op in _BM_CMP_CODES and out_pal.dtype == BOOLEAN and _bitmasks_enabled and b.size >= MIN_ELEMENTS:
                    if _fused is not None and hasattr(_fused, "dict_cmp_bitmask"):
                        words = _fused.dict_cmp_bitmask(b.codes, out_pal)
                        if words is not None:
                            _bm_settle(node, Bitmask(words, b.shape, b.size, clean=True), RepKind.BITMASK, quiet)
                            return True
                _bm_settle(node, b.with_palette(out_pal), RepKind.DICTIONARY, quiet)
                return True

    return False


def _eval_rle_node(node: Node, quiet: Any = None) -> bool:
    """Execute a node with `RLE` or `RLELinear` operand(s) in O(R) without expanding."""
    op = node.operation
    args = node.args
    vals = [_sym_unwrap_value(a) for a in args]
    types = [type(v) for v in vals]

    # Single-operand RLE ops.
    if len(args) == 1 and types[0] is RLE:
        r: RLE = vals[0]
        if isinstance(op, np.ufunc) and op.nin == 1 and op.nout == 1 and not node.kwargs:
            out_vals = op(r.values)
            if out_vals.dtype == node.dtype:
                _bm_settle(node, r.with_values(out_vals), RepKind.RLE, quiet)
                return True
            return False
        if not node.kwargs:
            if op in _SYM_MINMAX_OPS:
                if r.size == 0:
                    raise ValueError("zero-size array to reduction operation "
                                     f"{'maximum' if op in (np.max, np.amax) else 'minimum'} which has no identity")
                _bm_settle(node, node.dtype.type(op(r.values)), RepKind.DENSE, quiet)
                return True
            if op in _SYM_LOGIC_REDUCE_OPS:
                if r.size == 0:
                    res: Any = np.bool_(False) if op is np.any else (np.bool_(True) if op is np.all else node.dtype.type(0))
                elif op is np.any:
                    res = np.bool_(np.any(r.values))
                elif op is np.all:
                    res = np.bool_(np.all(r.values))
                else:
                    lengths = r.run_lengths()
                    res = node.dtype.type(int(np.sum(lengths[r.values != 0], dtype=np.int64)))
                _bm_settle(node, res, RepKind.DENSE, quiet)
                return True
            if op is np.unique:
                _bm_settle(node, np.unique(r.values), RepKind.DENSE, quiet)
                return True
            if op in _SYM_SUM_OPS:
                ok, res = _rle_int_sum(r, node.dtype)
                if ok:
                    _bm_settle(node, res, RepKind.DENSE, quiet)
                    return True
                return False
            if op is np.cumsum and len(r.shape) == 1 and node.dtype == np.dtype(np.int64) and r.dtype == np.dtype(np.int64):
                if r.size == 0:
                    _bm_settle(node, np.empty(0, dtype=np.int64), RepKind.DENSE, quiet)
                    return True
                lengths = r.run_lengths()
                steps = r.values.astype(np.int64, copy=True)
                run_totals = steps * lengths
                prefix = np.cumsum(run_totals, dtype=np.int64)
                bases = np.empty(r.num_runs, dtype=np.int64)
                bases[0] = steps[0]
                if r.num_runs > 1:
                    bases[1:] = prefix[:-1] + steps[1:]
                ends_i64 = r.run_ends if r.run_ends.dtype == np.dtype(np.int64) else r.run_ends.astype(np.int64)
                _bm_settle(node, RLELinear(bases, steps, ends_i64, r.shape, node.dtype, r.size), RepKind.RLE, quiet)
                return True
        if op is np.unique and set(node.kwargs) == {"return_counts"} and node.kwargs["return_counts"]:
            lengths = r.run_lengths()
            u_vals, inv = np.unique(r.values, return_inverse=True)
            agg = np.zeros(u_vals.size, dtype=np.int64)
            np.add.at(agg, inv, lengths)
            _bm_settle(node, (u_vals, agg), RepKind.DENSE, quiet)
            return True
        return False

    # `np.clip(r, lo, hi)` on run values in O(R).
    if op is np.clip and len(args) == 3 and types[0] is RLE and not node.kwargs:
        r = vals[0]
        lo, hi = vals[1], vals[2]
        if (lo is None or np.isscalar(lo)) and (hi is None or np.isscalar(hi)):
            out_vals = np.clip(r.values, lo, hi)
            if out_vals.dtype == node.dtype:
                _bm_settle(node, r.with_values(out_vals), RepKind.RLE, quiet)
                return True
        return False

    # Binary scalar ufuncs `(RLE, scalar)` or `(scalar, RLE)` -> O(R).
    if isinstance(op, np.ufunc) and op.nin == 2 and op.nout == 1 and not node.kwargs and len(args) == 2:
        a, b = vals
        ta, tb = types
        if ta is RLE and (np.isscalar(b) or (tb is np.ndarray and b.ndim == 0)):
            b_val = b[()] if tb is np.ndarray else b
            out_vals = op(a.values, b_val)
            if out_vals.dtype == node.dtype:
                _bm_settle(node, a.with_values(out_vals), RepKind.RLE, quiet)
                return True
        if tb is RLE and (np.isscalar(a) or (ta is np.ndarray and a.ndim == 0)):
            a_val = a[()] if ta is np.ndarray else a
            out_vals = op(a_val, b.values)
            if out_vals.dtype == node.dtype:
                _bm_settle(node, b.with_values(out_vals), RepKind.RLE, quiet)
                return True

    return False


def _try_natural_dict_select(node: Node, quiet: Any) -> bool:
    """Emit `Dictionary` directly for `palette[codes]` when small palette & `uint8`/`uint16` codes."""
    op = node.operation
    args = node.args
    if len(args) != 2 or node.kwargs:
        return False
    if type(op) is array._Select:
        if len(op.template) != 1 or not isinstance(op.template[0], array._Slot):
            return False
    elif op is not operator.getitem:
        return False
    pal = _sym_unwrap_value(args[0])
    codes = _sym_unwrap_value(args[1])
    if (type(pal) is not np.ndarray or type(codes) is not np.ndarray
            or pal.ndim != 1 or not pal.flags.c_contiguous or not codes.flags.c_contiguous):
        return False
    if codes.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        return False
    if pal.size == 0 or pal.size > _DICT_MAX_CARD or codes.size < MIN_ELEMENTS:
        return False
    if pal.size / codes.size > _DICT_MAX_RATIO:
        return False
    if int(codes.max()) >= pal.size:
        return False
    _bm_settle(node, Dictionary(codes, pal, codes.shape, codes.size, clean=True), RepKind.DICTIONARY, quiet)
    return True


def _try_natural_rle_repeat(node: Node, quiet: Any) -> bool:
    """Emit `RLE` directly for `np.repeat(values, run_lengths)` when `R / N <= _RLE_MAX_RATIO`."""
    if node.operation is not np.repeat or node.kwargs or len(node.args) != 2:
        return False
    vals = _sym_unwrap_value(node.args[0])
    reps = _sym_unwrap_value(node.args[1])
    if (type(vals) is not np.ndarray or type(reps) is not np.ndarray
            or vals.ndim != 1 or reps.ndim != 1 or vals.size != reps.size
            or not vals.flags.c_contiguous or reps.dtype.kind not in ("i", "u")):
        return False
    if vals.size == 0 or np.any(reps <= 0):
        return False
    run_ends = np.cumsum(reps, dtype=np.int64)
    total = int(run_ends[-1])
    if total < MIN_ELEMENTS or vals.size / total > _RLE_MAX_RATIO:
        return False
    _bm_settle(node, RLE(vals, run_ends, (total,), total, clean=True), RepKind.RLE, quiet)
    return True


def _eval_bitpacked_node(node: Node, quiet: Any = None) -> bool:
    """Execute a node with a `BitpackedInt` operand directly on its packed blocks."""
    if _fused is None or not hasattr(_fused, "bitpacked_sum_i64"):
        return False
    op = node.operation
    args = node.args
    vals = [_sym_unwrap_value(a) for a in args]
    types = [type(v) for v in vals]

    # Single-operand reductions: sum, argmin, argmax.
    if len(args) == 1 and types[0] is BitpackedInt and not node.kwargs:
        bp: BitpackedInt = vals[0]
        # NumPy adds the 32-bit types as `int64` or `uint64`, whose bits are the same modulo 2**64.
        if op is np.sum and node.dtype == np.dtype(np.uint64 if bp.dtype.kind == "u" else np.int64):
            total = np.int64(_fused.bitpacked_sum_i64(*bp.buffers, bp.size))
            _bm_settle(node, node.dtype.type(total.view(np.uint64)) if bp.dtype.kind == "u" else total,
                       RepKind.DENSE, quiet)
            return True
        if op is np.argmin and bp.size > 0:
            idx = _fused.bitpacked_argmin_i64(
                *bp.buffers, bp.size,
            )
            _bm_settle(node, np.int64(idx), RepKind.DENSE, quiet)
            return True
        if op is np.argmax and bp.size > 0:
            idx = _fused.bitpacked_argmax_i64(
                *bp.buffers, bp.size,
            )
            _bm_settle(node, np.int64(idx), RepKind.DENSE, quiet)
            return True
        return False

    # `np.searchsorted(bp, needles, side=...)` on sorted 1D blocks.
    if op is np.searchsorted and types and types[0] is BitpackedInt and len(args) in (2, 3):
        bp = vals[0]
        if not bp.sorted_blocks or len(bp.shape) != 1:
            return False
        kw = node.kwargs
        if kw and not set(kw).issubset({"side", "sorter"}):
            return False
        if kw.get("sorter") is not None:
            return False
        side = vals[2] if len(args) == 3 else kw.get("side", "left")
        if side not in ("left", "right"):
            return False
        side_right = 1 if side == "right" else 0
        raw_needles = vals[1]
        is_scalar = False
        if isinstance(raw_needles, (int, np.integer)) and not isinstance(raw_needles, (bool, np.uint64)):
            iv = int(raw_needles)
            if not (_BM_I64_MIN <= iv <= _BM_I64_MAX):
                return False
            needles_arr = np.array([iv], dtype=np.int64)
            is_scalar = True
        elif type(raw_needles) is np.ndarray and raw_needles.dtype in compressed.BP_ELEMENT_TYPES:
            needles_arr = np.ascontiguousarray(raw_needles, dtype=np.int64).reshape(raw_needles.shape)
        else:
            return False
        out = _fused.bitpacked_searchsorted_i64(
            *bp.buffers, bp.size,
            needles_arr, side_right,
        )
        if out is None:
            return False
        # NumPy answers a needle without dimensions with a scalar.
        result = np.int64(out[0]) if is_scalar else out[()] if out.ndim == 0 else out
        _bm_settle(node, result, RepKind.DENSE, quiet)
        return True

    # `np.clip(bp, lo, hi)` with integer scalar bounds (`lo <= hi`).
    if op is np.clip and len(args) == 3 and types[0] is BitpackedInt and not node.kwargs:
        bp = vals[0]
        if node.dtype != bp.dtype:
            return False
        limits = np.iinfo(bp.dtype)
        lo_raw, hi_raw = vals[1], vals[2]
        if lo_raw is None:
            lo = int(limits.min)
        elif isinstance(lo_raw, (int, np.integer)) and not isinstance(lo_raw, bool):
            lo = int(lo_raw)
        else:
            return False
        if hi_raw is None:
            hi = int(limits.max)
        elif isinstance(hi_raw, (int, np.integer)) and not isinstance(hi_raw, bool):
            hi = int(hi_raw)
        else:
            return False
        if not limits.min <= lo <= hi <= limits.max:
            return False
        if bp.size == 0:
            _bm_settle(node, np.empty(bp.shape, dtype=bp.dtype), RepKind.DENSE, quiet)
            return True
        flat = _fused.bitpacked_clip(*bp.buffers, bp.size, lo, hi, compressed.BP_ELEMENT_TYPES[bp.dtype])
        out = flat.reshape(bp.shape) if flat.shape != bp.shape else flat
        _bm_settle(node, out, RepKind.DENSE, quiet)
        return True

    # Scalar comparisons emitting a packed `Bitmask`.
    if op in _BM_CMP_CODES and not node.kwargs and len(args) == 2 and _bitmasks_enabled and node.dtype == BOOLEAN:
        a, b = vals
        ta, tb = types
        cmp_code = _BM_CMP_CODES[op]
        if ta is BitpackedInt and isinstance(b, (int, np.integer)) and not isinstance(b, bool):
            bp = a
            scalar = int(b)
        elif tb is BitpackedInt and isinstance(a, (int, np.integer)) and not isinstance(a, bool):
            bp = b
            scalar = int(a)
            cmp_code = _BM_CMP_FLIP[cmp_code]
        else:
            return False
        if not (_BM_I64_MIN <= scalar <= _BM_I64_MAX):
            return False
        words = _fused.bitpacked_cmp_bitmask_i64(
            *bp.buffers, bp.size, cmp_code, scalar,
        )
        _bm_settle(node, Bitmask(words, bp.shape, bp.size, clean=True), RepKind.BITMASK, quiet)
        return True

    return False


def _eval_decimal_node(node: Node, quiet: Any = None) -> bool:
    """Execute a comparison or unary FP predicate on a `DecimalFloat` without decoding.

    Returns:
        True when `node` was computed and settled as a `Bitmask`, else False.
    """
    if not _bitmasks_enabled or _fused is None or not hasattr(_fused, "decimal_cmp_bitmask_f64"):
        return False
    if node.kwargs or node.dtype != BOOLEAN:
        return False
    op = node.operation
    args = node.args
    if len(args) == 1 and op in _BM_PRED_CODES:
        a = args[0]
        if type(a) is Node and type(a.value) is DecimalFloat:
            dec: DecimalFloat = a.value
            words = _fused.decimal_unary_pred_f64(*dec.buffers, dec.size, _BM_PRED_CODES[op])
            _bm_settle(node, Bitmask(words, dec.shape, dec.size, clean=True), RepKind.BITMASK, quiet)
            return True
        return False
    if op in _BM_CMP_CODES and len(args) == 2:
        a, b = args
        ta = type(a.value) if type(a) is Node else type(a)
        tb = type(b.value) if type(b) is Node else type(b)
        cmp_code = _BM_CMP_CODES[op]
        if ta is DecimalFloat and not (type(b) is Node and b.shape != ()):
            dec = a.value
            sc_raw = b.value if type(b) is Node else b
        elif tb is DecimalFloat and not (type(a) is Node and a.shape != ()):
            dec = b.value
            sc_raw = a.value if type(a) is Node else a
            cmp_code = _BM_CMP_FLIP[cmp_code]
        else:
            return False
        ok, scalar = _bm_scalar_for(sc_raw, FLOAT64)
        if not ok:
            return False
        words = _fused.decimal_cmp_bitmask_f64(*dec.buffers, dec.size, cmp_code, scalar)
        _bm_settle(node, Bitmask(words, dec.shape, dec.size, clean=True), RepKind.BITMASK, quiet)
        return True
    return False


def _eval_compressed_node(node: Node, quiet: Any = None) -> bool:
    """Execute one bitmask, symbolic, dictionary, RLE, bitpacked, or decimal node via SIMD kernels or O(1)/O(|D|)/O(R) paths.

    Returns:
        True when `node` was computed and settled. False when preconditions fail
        and `evaluate._compute_one` should fall back to dense NumPy.
    """
    if _compressed_ops_enabled:
        for arg in node.args:
            if type(arg) is Node and arg.rep == RepKind.ALP_FLOAT:
                if _eval_decimal_node(node, quiet):
                    return True
                break
        for arg in node.args:
            if type(arg) is Node and arg.rep == RepKind.BITPACKED_INT:
                if _eval_bitpacked_node(node, quiet):
                    return True
                break
        has_dict_rle = any(type(arg) is Node and arg.rep in (RepKind.DICTIONARY, RepKind.RLE) for arg in node.args)
        if has_dict_rle:
            for arg in node.args:
                if type(arg) is Node:
                    if arg.rep == RepKind.DICTIONARY:
                        if _eval_dict_node(node, quiet):
                            return True
                        break
                    if arg.rep == RepKind.RLE:
                        if _eval_rle_node(node, quiet):
                            return True
                        break
        if _try_natural_dict_select(node, quiet):
            return True
        if _try_natural_rle_repeat(node, quiet):
            return True
    if _symbolic_enabled:
        has_sym = any(type(arg) is Node and arg.rep == RepKind.SYMBOLIC for arg in node.args)
        if has_sym and _eval_symbolic_node(node, quiet):
            return True
    return _eval_bitmask_node(node, quiet, held=0)


def _eval_bitmask_node(node: Node, quiet: Any = None, held: int = 0) -> bool:
    """Execute one bitmask consumer node via SIMD kernels.

    Args:
        node: Pending consumer node operating on one or more `Bitmask` operands.
        quiet: Warning/error context passed through from `evaluate.py`.
        held: Number of extra references to `node.args[0]` held by the caller's plan.

    Returns:
        True when `node` was computed and settled. False when preconditions fail
        and `evaluate._compute_one` should fall back to dense NumPy.
    """
    if _fused is None or not _bitmasks_enabled:
        return False
    op = node.operation
    args = node.args
    for arg in args:
        if type(arg) is Node and (arg.operation is not None or arg.failure is not None):
            return False

    # 0. Fast path for boolean indexing `x[mask]` (`_Select` with 1 mask slot).
    if type(op) is array._Select and len(args) == 2:
        if len(op.template) != 1 or not isinstance(op.template[0], array._Slot):
            return False
        bm = _bm_extract_mask(args[1])
        data = _bm_extract_array(args[0])
        if bm is None or data is None or data.shape != bm.shape or data.dtype not in _BM_COMPRESS_DTYPES:
            return False
        out = _fused.bitmask_compress(data, bm.words, bm.size)
        if out is None:
            return False
        _bm_settle(node, out, RepKind.DENSE, quiet)
        return True

    # 1. Bitwise / logical binary ops on two Bitmasks (or Bitmask + dense bool array).
    if op in _BM_BINOP_CODES and not node.kwargs and len(args) == 2 and node.dtype == BOOLEAN:
        a, b = args
        bma, bmb = _bm_extract_mask(a), _bm_extract_mask(b)
        if bma is None and bmb is None:
            return False
        shape = node.shape
        if not graph.is_known(shape):
            return False
        size = _elements(shape)
        if bma is None:
            arr = _bm_extract_array(a)
            if arr is None or arr.dtype != BOOLEAN or arr.shape != shape:
                return False
            bma = Bitmask.from_dense(arr)
        if bmb is None:
            arr = _bm_extract_array(b)
            if arr is None or arr.dtype != BOOLEAN or arr.shape != shape:
                return False
            bmb = Bitmask.from_dense(arr)
        if bma.shape != shape or bmb.shape != shape:
            return False
        words = _fused.bitmask_binop(bma.words, bmb.words, _BM_BINOP_CODES[op], size)
        _bm_settle(node, Bitmask(words, shape, size, clean=True), RepKind.BITMASK, quiet)
        return True

    # 2. Unary NOT on a Bitmask.
    if op in _BM_NOT_OPS and not node.kwargs and len(args) == 1 and node.dtype == BOOLEAN:
        bm = _bm_extract_mask(args[0])
        if bm is None:
            return False
        words = _fused.bitmask_not(bm.words, bm.size)
        _bm_settle(node, Bitmask(words, bm.shape, bm.size, clean=True), RepKind.BITMASK, quiet)
        return True

    # 3. Full reductions: any, all, count_nonzero, sum on a Bitmask.
    if op in _BM_REDUCE_OPS and len(args) == 1:
        bm = _bm_extract_mask(args[0])
        if bm is None:
            return False
        if node.kwargs and not (len(node.kwargs) == 1 and "keepdims" in node.kwargs):
            return False
        keepdims = bool(node.kwargs.get("keepdims", False))
        if op is np.any:
            val: Any = np.bool_(_fused.bitmask_any(bm.words, bm.size))
        elif op is np.all:
            val = np.bool_(_fused.bitmask_all(bm.words, bm.size))
        else:
            val = node.dtype.type(_fused.bitmask_count(bm.words, bm.size))
        if keepdims:
            val = np.full(node.shape, val, dtype=node.dtype)
        _bm_settle(node, val, RepKind.DENSE, quiet)
        return True

    # 4. flatnonzero and 1D nonzero on a Bitmask.
    if node.kind == rules.NONZERO and not node.kwargs and len(args) == 1:
        bm = _bm_extract_mask(args[0])
        if bm is None:
            return False
        if op is np.flatnonzero or (node.name == "nonzero[0]" and len(bm.shape) == 1):
            indices = _fused.bitmask_nonzero(bm.words, bm.size)
            _bm_settle(node, indices, RepKind.DENSE, quiet)
            return True
        return False

    # 6. `np.where(mask, a, b)` with a Bitmask condition.
    if op is np.where and len(args) == 3 and not node.kwargs:
        bm = _bm_extract_mask(args[0])
        if bm is None or node.dtype not in _BM_IN_DTYPES:
            return False
        dt = node.dtype
        shape = node.shape
        if bm.shape != shape:
            return False
        a_arg, b_arg = args[1], args[2]
        a_val = a_arg.value if type(a_arg) is Node else a_arg
        b_val = b_arg.value if type(b_arg) is Node else b_arg
        if type(a_val) is np.ndarray and a_val.ndim > 0:
            if a_val.dtype != dt or not a_val.flags.c_contiguous or a_val.shape != shape:
                return False
            a_in: Any = a_val
        else:
            ok, a_in = _bm_scalar_for(a_val, dt)
            if not ok:
                return False
        if type(b_val) is np.ndarray and b_val.ndim > 0:
            if b_val.dtype != dt or not b_val.flags.c_contiguous or b_val.shape != shape:
                return False
            b_in: Any = b_val
        else:
            ok, b_in = _bm_scalar_for(b_val, dt)
            if not ok:
                return False
        out = _fused.bitmask_where(bm.words, a_in, b_in, bm.size, dt)
        if out is None:
            return False
        if len(shape) != 1:
            out = out.reshape(shape)
        _bm_settle(node, out, RepKind.DENSE, quiet)
        return True

    # 7. Writes: in-place mask ops (`np.logical_not(I, out=I)`, `I &= m2`) and masked assignment `x[m] = val`.
    wmatch = _bm_match_write_op(node)
    if wmatch is not None:
        wkind, winfo = wmatch
        if wkind == "inplace_not":
            if len(args) != 2:
                return False
            can_reuse = _bm_reusable_mask(node, held=held)
            src_bm = _bm_extract_mask(args[1])
            if src_bm is None or args[0].shape != src_bm.shape:
                return False
            if can_reuse and type(args[0].value) is Bitmask and args[0].value.size == src_bm.size:
                dst_words = args[0].value.words
                sig_mask = graph.defer_signals()
                try:
                    words = _fused.bitmask_not(src_bm.words, src_bm.size, dst_words)
                    bm_out = Bitmask(words, src_bm.shape, src_bm.size, clean=True)
                    node.value = bm_out
                    node.rep = _BITMASK_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    args[0].value = None
                finally:
                    graph.restore_signals(sig_mask)
                graph._pending.discard(weakref.ref(node))
                if quiet.caught:
                    quiet.note(node.origin)
            else:
                words = _fused.bitmask_not(src_bm.words, src_bm.size)
                _bm_settle(node, Bitmask(words, src_bm.shape, src_bm.size, clean=True), RepKind.BITMASK, quiet)
            return True
        if wkind == "inplace_binop":
            if len(args) != 2:
                return False
            can_reuse = _bm_reusable_mask(node, held=held)
            bma, bmb = _bm_extract_mask(args[0]), _bm_extract_mask(args[1])
            if bma is None or bmb is None or bma.shape != bmb.shape:
                return False
            if can_reuse:
                sig_mask = graph.defer_signals()
                try:
                    words = _fused.bitmask_binop(bma.words, bmb.words, winfo, bma.size, bma.words)
                    bm_out = Bitmask(words, bma.shape, bma.size, clean=True)
                    node.value = bm_out
                    node.rep = _BITMASK_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    args[0].value = None
                finally:
                    graph.restore_signals(sig_mask)
                graph._pending.discard(weakref.ref(node))
                if quiet.caught:
                    quiet.note(node.origin)
            else:
                words = _fused.bitmask_binop(bma.words, bmb.words, winfo, bma.size)
                _bm_settle(node, Bitmask(words, bma.shape, bma.size, clean=True), RepKind.BITMASK, quiet)
            return True
        if wkind == "maskfill":
            template, _ = winfo
            if len(template) != 1 or not isinstance(template[0], array._Slot) or len(args) != 3:
                return False
            bm = _bm_extract_mask(args[2])
            if bm is None:
                return False
            old_meta = args[0].value
            if type(old_meta) is not np.ndarray or old_meta.shape != bm.shape or old_meta.dtype not in _BM_IN_DTYPES:
                return False
            if not old_meta.flags.c_contiguous:
                return False
            dt = old_meta.dtype
            v_arg = args[1]
            v_val = v_arg.value if type(v_arg) is Node else v_arg
            if type(v_val) is np.ndarray and v_val.ndim > 0:
                if v_val.dtype != dt or not v_val.flags.c_contiguous:
                    return False
                if v_val.base is old_meta or v_val is old_meta:
                    return False
                val_in: Any = v_val
            else:
                ok, val_in = _bm_scalar_for(v_val, dt)
                if not ok:
                    return False
            # Drop `old_meta` before checking `evaluate.reusable(node, held)` so our local does not inflate refcount.
            del old_meta
            if evaluate.reusable(node, held):
                target = args[0].value
                moved = args[0]
            else:
                target = args[0].value.copy()
                moved = None
            if moved is not None:
                sig_mask = graph.defer_signals()
                try:
                    if not _fused.bitmask_maskfill(target, bm.words, val_in, bm.size):
                        return False
                    node.value = target
                    node.rep = _DENSE_REP
                    node.operation = None
                    node.args = ()
                    node.kwargs = {}
                    moved.value = None
                finally:
                    graph.restore_signals(sig_mask)
                graph._pending.discard(weakref.ref(node))
                if quiet.caught:
                    quiet.note(node.origin)
            else:
                if not _fused.bitmask_maskfill(target, bm.words, val_in, bm.size):
                    return False
                _bm_settle(node, target, RepKind.DENSE, quiet)
            return True

    return False


class _BitmaskRangeGroup:
    """Fused 1-pass `(x op1 c1) <and|or|xor> (x op2 c2)` emitting a `Bitmask`."""

    __slots__ = ("sources", "members", "target", "kind", "names", "status", "reason", "detail",
                 "arr_arg", "op1", "c1", "op2", "c2", "combine", "shape", "size")

    def __init__(self, arr_arg: Any, op1: int, c1: Any, op2: int, c2: Any, combine: int,
                 shape: tuple[int, ...], members: list[Node]) -> None:
        self.sources: tuple = (arr_arg,)
        self.members: tuple = tuple(members)
        self.target: Node | None = None
        self.kind = KIND_BITMASK
        self.names = (f"bitmask_range_{_BM_CMP_LABELS[op1]}_{_BM_BINOP_LABELS[combine]}_{_BM_CMP_LABELS[op2]}",)
        self.status = STATUS_PLANNED
        self.reason = ""
        self.detail = ""
        self.arr_arg = arr_arg
        self.op1, self.c1 = op1, c1
        self.op2, self.c2 = op2, c2
        self.combine = combine
        self.shape = shape
        self.size = _elements(shape)

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the fused range predicate directly into a `Bitmask`."""
        val = self.arr_arg.value if type(self.arr_arg) is Node else self.arr_arg
        if type(val) is DecimalFloat and val.shape == self.shape and hasattr(_fused, "decimal_cmp_range_f64"):
            c1, c2 = self.c1, self.c2
            if type(c1) is Node:
                ok, c1 = _bm_scalar_for(c1.value, FLOAT64)
                if not ok:
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                    return False
            if type(c2) is Node:
                ok, c2 = _bm_scalar_for(c2.value, FLOAT64)
                if not ok:
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                    return False
            words = _fused.decimal_cmp_range_f64(*val.buffers, val.size, self.op1, c1, self.op2, c2, self.combine)
            _bm_settle(node, Bitmask(words, self.shape, self.size, clean=True), RepKind.BITMASK, quiet)
            self.status = STATUS_RAN
            return True
        arr = _bm_extract_array(self.arr_arg)
        if arr is None or arr.shape != self.shape or arr.dtype not in _BM_IN_DTYPES:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        c1, c2 = self.c1, self.c2
        if type(c1) is Node:
            ok, c1 = _bm_scalar_for(c1.value, arr.dtype)
            if not ok:
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
        if type(c2) is Node:
            ok, c2 = _bm_scalar_for(c2.value, arr.dtype)
            if not ok:
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
        words = _fused.bitmask_cmp_range(arr, self.op1, c1, self.op2, c2, self.combine)
        if words is None:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        _bm_settle(node, Bitmask(words, self.shape, self.size, clean=True), RepKind.BITMASK, quiet)
        self.status = STATUS_RAN
        return True


class _BitmaskCmpGroup:
    """Single comparison or unary FP predicate emitting a `Bitmask`."""

    __slots__ = ("sources", "members", "target", "kind", "names", "status", "reason", "detail",
                 "mode", "a", "b", "code", "shape", "size")

    def __init__(self, mode: str, a: Any, b: Any, code: int, shape: tuple[int, ...]) -> None:
        self.sources: tuple = (a, b) if mode == "array" else (a,)
        self.members: tuple = ()
        self.target: Node | None = None
        self.kind = KIND_BITMASK
        if mode == "pred":
            label = f"bitmask_{_BM_PRED_LABELS[code]}"
        elif mode == "scalar":
            label = f"bitmask_cmp_scalar_{_BM_CMP_LABELS[code]}"
        else:
            label = f"bitmask_cmp_{_BM_CMP_LABELS[code]}"
        self.names = (label,)
        self.status = STATUS_PLANNED
        self.reason = ""
        self.detail = ""
        self.mode = mode
        self.a = a
        self.b = b
        self.code = code
        self.shape = shape
        self.size = _elements(shape)

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the comparison or unary predicate directly into a `Bitmask`."""
        val_a = self.a.value if type(self.a) is Node else self.a
        if type(val_a) is DecimalFloat and val_a.shape == self.shape and self.mode in ("scalar", "pred"):
            if self.mode == "scalar" and hasattr(_fused, "decimal_cmp_bitmask_f64"):
                sc = self.b
                if type(sc) is Node:
                    ok, sc = _bm_scalar_for(sc.value, FLOAT64)
                    if not ok:
                        self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                        return False
                words = _fused.decimal_cmp_bitmask_f64(*val_a.buffers, val_a.size, self.code, sc)
                _bm_settle(node, Bitmask(words, self.shape, self.size, clean=True), RepKind.BITMASK, quiet)
                self.status = STATUS_RAN
                return True
            if self.mode == "pred" and hasattr(_fused, "decimal_unary_pred_f64"):
                words = _fused.decimal_unary_pred_f64(*val_a.buffers, val_a.size, self.code)
                _bm_settle(node, Bitmask(words, self.shape, self.size, clean=True), RepKind.BITMASK, quiet)
                self.status = STATUS_RAN
                return True
        arr_a = _bm_extract_array(self.a)
        if arr_a is None or arr_a.shape != self.shape:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        if self.mode == "scalar":
            sc = self.b
            if type(sc) is Node:
                ok, sc = _bm_scalar_for(sc.value, arr_a.dtype)
                if not ok:
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                    return False
            words = _fused.bitmask_cmp_scalar(arr_a, self.code, sc)
        elif self.mode == "array":
            arr_b = _bm_extract_array(self.b)
            if arr_b is None or arr_b.shape != self.shape or arr_b.dtype != arr_a.dtype:
                self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
                return False
            words = _fused.bitmask_cmp_array(arr_a, arr_b, self.code)
        else:
            words = _fused.bitmask_unary_pred(arr_a, self.code)
        if words is None:
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        _bm_settle(node, Bitmask(words, self.shape, self.size, clean=True), RepKind.BITMASK, quiet)
        self.status = STATUS_RAN
        return True


class _BitmaskOpGroup:
    """Single bitmask consumer executed through `_eval_bitmask_node`."""

    __slots__ = ("sources", "members", "target", "kind", "names", "status", "reason", "detail")

    def __init__(self, node: Node) -> None:
        self.sources: tuple = tuple(arg for arg in node.args if type(arg) is Node)
        self.members: tuple = ()
        self.target: Node | None = None
        self.kind = KIND_BITMASK
        self.names = (f"bitmask_{node.name}",)
        self.status = STATUS_PLANNED
        self.reason = ""
        self.detail = ""

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Run the consumer on its `Bitmask` operand(s)."""
        held = sum(1 for source in self.sources if source is node.args[0]) if node.args else 0
        ok = _eval_bitmask_node(node, quiet, held=held)
        self.status = STATUS_RAN if ok else STATUS_GIVEN_UP
        if not ok:
            self.reason = REASON_LAYOUT
        return ok


def _plan_bitmasks(todo: list[Node], planned: Plan, dry_run: bool = False,
                   skip: set[int] | None = None) -> None:
    """Plan 1-bit packed boolean mask producers, fused range predicates, and consumers.

    Runs after `_plan_expression` so single-use `np.where(x > c, a, b)` stays
    register-fused in a single `float64` pass (0 mask bytes written).

    Args:
        todo: Pending nodes of this computation, newest first.
        planned: Plan being populated in place.
        dry_run: When True, do not mutate `node.rep`.
        skip: Node numbers already claimed by earlier async groups, or None.
    """
    if _fused is None or not _bitmasks_enabled:
        return
    node_t = Node
    bool_dt = BOOLEAN
    min_el = MIN_ELEMENTS
    unknown_floor = graph.UNKNOWN_FLOOR
    bitmask_rep = int(RepKind.BITMASK)
    planned_inner = planned.inner
    planned_groups = planned.groups
    binop_codes = _BM_BINOP_CODES
    cmp_codes = _BM_CMP_CODES
    cmp_or_pred = _BM_CMP_OR_PRED
    not_ops = _BM_NOT_OPS
    node_reps = planned._node_reps
    local_limit = _LOCAL_ALONE + 1

    if planned_inner or planned_groups or planned.direct_stores or skip:
        claimed = planned_inner | planned_groups.keys() | planned.direct_stores.keys()
        if skip:
            claimed = claimed | skip
    else:
        claimed = set()
    # Fast exit & single forward scan over `todo` (newest-first).
    # `consumers` records only nodes with a pending `bool` or `BITMASK` operand, so
    # numeric comparisons (operands in `_BM_IN_DTYPES`) never appear as values in
    # `consumers`, keeping `sys.getrefcount` exact for Pass 1's single-use check.
    has_bool = False
    bool_count = 0
    has_range_cand = False
    consumers: dict[int, list[Node]] = {}
    mask_ids: set[int] = set()
    for node in todo:
        if node.number in claimed:
            continue
        if node.dtype == bool_dt:
            has_bool = True
            bool_count += 1
            if not has_range_cand and node.operation in binop_codes and not node.kwargs and len(node.args) == 2:
                has_range_cand = True
        for arg in node.args:
            if type(arg) is node_t and (arg.dtype == bool_dt or arg.rep == bitmask_rep):
                has_bool = True
                if arg.operation is not None:
                    anum = arg.number
                    cons = consumers.get(anum)
                    if cons is None:
                        consumers[anum] = [node]
                    else:
                        cons.append(node)
                elif arg.rep == bitmask_rep:
                    mask_ids.add(arg.number)
    if not has_bool:
        return

    sc_cache: dict[int, tuple[Any, int, Any, np.dtype] | None] = {}
    verified_ids: set[int] = set()

    # Pass 1: fused range predicates `(x op1 c1) <op> (x op2 c2)` -> Bitmask.
    if has_range_cand:
        for node in reversed(todo):
            nid = node.number
            if nid in claimed or nid in planned_inner or nid in planned_groups:
                continue
            comb = binop_codes.get(node.operation)
            if comb is None or node.kwargs or len(node.args) != 2 or node.dtype != bool_dt:
                continue
            shape = node.shape
            size = shape[0] if len(shape) == 1 else _bm_size(shape)
            if size < min_el or size >= unknown_floor:
                continue
            left, right = node.args
            if type(left) is not node_t or type(right) is not node_t:
                continue
            if left.operation not in cmp_codes or right.operation not in cmp_codes:
                continue
            lnum, rnum = left.number, right.number
            if lnum == rnum or lnum in claimed or rnum in claimed:
                continue
            if lnum in planned_inner or rnum in planned_inner:
                continue
            if lnum in planned_groups or rnum in planned_groups:
                continue
            ml = sc_cache[lnum] if lnum in sc_cache else _bm_match_scalar_cmp(left)
            if ml is None:
                sc_cache[lnum] = None
                continue
            mr = sc_cache[rnum] if rnum in sc_cache else _bm_match_scalar_cmp(right)
            if mr is None:
                sc_cache[lnum] = ml
                sc_cache[rnum] = None
                continue
            arr_l, op1, c1, dt_l = ml
            arr_r, op2, c2, dt_r = mr
            if arr_l is not arr_r or dt_l != dt_r:
                sc_cache[lnum] = ml
                sc_cache[rnum] = mr
                continue
            # Single-use and unheld check: `ml`/`mr` prove both inputs are in `_BM_IN_DTYPES`
            # (never `bool`), so neither `left` nor `right` is stored as a value in `consumers`.
            if sys.getrefcount(left) > local_limit or sys.getrefcount(right) > local_limit:
                sc_cache[lnum] = ml
                sc_cache[rnum] = mr
                continue
            # Emit Bitmask only when fed into a mask consumer.
            node_cons = consumers.get(nid)
            if not node_cons:
                continue
            matched_cons = False
            for c in node_cons:
                if _bm_is_mask_consumer(c, nid):
                    verified_ids.add(c.number)
                    matched_cons = True
                    break
            if not matched_cons:
                continue
            planned_groups[nid] = _BitmaskRangeGroup(arr_l, op1, c1, op2, c2, comb, shape, [left, right])
            planned_inner.add(lnum)
            planned_inner.add(rnum)
            mask_ids.add(nid)
            node_reps[nid] = "bitmask"
            bool_count -= 3
            if not dry_run:
                node.rep = bitmask_rep

    # Pass 2: single comparisons and unary FP predicates feeding a mask consumer.
    if bool_count > 0:
        for node in reversed(todo):
            nid = node.number
            if nid in claimed or nid in planned_inner or nid in planned_groups:
                continue
            if node.dtype != bool_dt or node.operation not in cmp_or_pred:
                continue
            shape = node.shape
            size = shape[0] if len(shape) == 1 else _bm_size(shape)
            if size < min_el or size >= unknown_floor:
                continue
            node_cons = consumers.get(nid)
            if not node_cons:
                continue
            matched_cons = False
            for c in node_cons:
                if _bm_is_mask_consumer(c, nid):
                    verified_ids.add(c.number)
                    matched_cons = True
                    break
            if not matched_cons:
                continue
            if nid in sc_cache:
                sc = sc_cache[nid]
            else:
                sc = _bm_match_scalar_cmp(node)
                sc_cache[nid] = sc
            if sc is not None:
                arr, code, scalar, _dt = sc
                planned_groups[nid] = _BitmaskCmpGroup("scalar", arr, scalar, code, shape)
                mask_ids.add(nid)
                node_reps[nid] = "bitmask"
                if not dry_run:
                    node.rep = bitmask_rep
                continue
            ac = _bm_match_array_cmp(node)
            if ac is not None:
                a, b, code, _dt = ac
                planned_groups[nid] = _BitmaskCmpGroup("array", a, b, code, shape)
                mask_ids.add(nid)
                node_reps[nid] = "bitmask"
                if not dry_run:
                    node.rep = bitmask_rep
                continue
            up = _bm_match_unary_pred(node)
            if up is not None:
                arr, pred, _dt = up
                planned_groups[nid] = _BitmaskCmpGroup("pred", arr, None, pred, shape)
                mask_ids.add(nid)
                node_reps[nid] = "bitmask"
                if not dry_run:
                    node.rep = bitmask_rep

    if not mask_ids:
        return

    # Pass 3: propagate bitmask consumers (bitwise ops, reductions, nonzero, compress, where, writes).
    for node in reversed(todo):
        nid = node.number
        if nid in claimed or nid in planned_inner or nid in planned_groups:
            continue
        hit = next((arg.number for arg in node.args if type(arg) is node_t and arg.number in mask_ids), None)
        if hit is None:
            continue
        if nid not in verified_ids and not _bm_is_mask_consumer(node, hit):
            continue
        planned_groups[nid] = _BitmaskOpGroup(node)
        op = node.operation
        if op in binop_codes or op in not_ops:
            produces_mask = True
        else:
            wmatch = _bm_match_write_op(node)
            produces_mask = wmatch is not None and wmatch[0] in ("inplace_not", "inplace_binop")
        if produces_mask:
            mask_ids.add(nid)
            node_reps[nid] = "bitmask"
            if not dry_run:
                node.rep = bitmask_rep


def _has_float_expression(todo: list[Node], skip: set[int] | None) -> bool:
    """Return True when `todo` contains a node that could participate in float expression or row-sum fusion.

    Skips bitmask-only graphs (comparisons, boolean ops, indexing, and scalar
    reductions over indexing results such as `np.mean(data[mask])`) so
    `_plan_nodes` avoids running `_short_row_sums` and `find` on them.

    Args:
        todo: Pending nodes of this computation, newest first.
        skip: Node numbers already planned in an earlier pass, or None.

    Returns:
        True when expression or row-sum discovery should run on `todo`.
    """
    node_t = Node
    fusible = FUSIBLE_DTYPES
    min_el = MIN_ELEMENTS
    indexing = rules.INDEXING
    reduction = rules.REDUCTION
    write = rules.WRITE
    for node in todo:
        if skip and node.number in skip:
            continue
        if node.dtype not in fusible:
            continue
        kind = node.kind
        if kind == indexing:
            continue
        if _elements(node.shape) >= min_el:
            return True
        if kind == reduction or kind == write:
            for arg in node.args:
                if (type(arg) is node_t and arg.dtype in fusible
                        and arg.kind != indexing and _elements(arg.shape) >= min_el):
                    return True
    return False


def _plan_nodes(todo: list[Node], dry_run: bool = False, skip: set[int] | None = None) -> Plan | None:
    """Build a fusion plan over `todo`, optionally without updating `STATS` or mutating direct-store nodes.

    Args:
        todo: Pending nodes, newest first.
        dry_run: When True, do not update `STATS` or mutate nodes for direct part stores.
        skip: Node numbers already planned in an earlier pass of this computation, or None.

    Returns:
        The plan, or None when nothing is fused, no unfused hints were recorded, and no unknown-shape nodes exist.
    """
    async_groups: dict[int, _AsyncGroup] = {}
    async_inner: set[int] = set()
    effective_skip = set(skip) if skip else None
    if not dry_run:
        active_pairs: list[tuple[Node, _AsyncJob]] = []
        with _ASYNC_LOCK:
            if _async_inflight:
                for node in todo:
                    if effective_skip is not None and node.number in effective_skip:
                        continue
                    job = _async_inflight.get(node.number)
                    if job is not None and not job.released:
                        active_pairs.append((node, job))
        if active_pairs:
            taking = {node.number for node in todo}
            unread: dict[int, int] = {}
            uses = count_uses(todo, unread)
            held = held_among(todo, uses, unread)
            # Map each pending node number to the pending nodes in `todo` that directly read it.
            readers: dict[int, set[int]] = {}
            for consumer in todo:
                cnum = consumer.number
                for arg in consumer.args:
                    if type(arg) is Node and arg.number in taking:
                        readers.setdefault(arg.number, set()).add(cnum)
            nodes_by_num = {node.number: node for node in todo}
            for root, job in active_pairs:
                if effective_skip is None:
                    effective_skip = set()
                # Only absorb inner nodes that no external holder and no node outside the absorbed set reads.
                candidate_inner = {m for m in job.inner_numbers if m in taking and m not in held
                                   and m not in async_inner and m not in async_groups}
                # Prune transitively in case an inner node feeds another non-absorbable node (including a held
                # member inside `job.inner_numbers`).
                changed = True
                while changed:
                    changed = False
                    for m in list(candidate_inner):
                        if any(r != root.number and r not in candidate_inner for r in readers.get(m, ())):
                            candidate_inner.discard(m)
                            changed = True
                inner_nodes = sorted((nodes_by_num[m] for m in candidate_inner), key=_number)
                async_groups[root.number] = _AsyncGroup(job, inner_nodes)
                effective_skip.add(root.number)
                effective_skip.update(candidate_inner)
                async_inner.update(candidate_inner)
    rewritten, large, unknown = _rewrite_writes(todo, MIN_ELEMENTS, skip=effective_skip)
    if not dry_run:
        STATS.whole_writes += rewritten
    if not large and not async_groups and not _bitmasks_enabled:
        return Plan(has_unknown=True) if unknown else None
    planned = Plan(has_unknown=unknown)
    if async_groups:
        planned.groups.update(async_groups)
        planned.inner.update(async_inner)
    if large and _has_float_expression(todo, effective_skip):
        # Before the expressions are read: a product a sum along rows adds is computed with the sum, not by itself.
        row_sums = _short_row_sums(todo, skip=effective_skip)
        expressions = _read(todo, effective_skip, MOST_SHARED_PATHS)
        if _too_large(expressions, _inexact_enabled):
            del expressions  # They hold nodes, and what holds a node is counted (`held_among`).
            expressions = _read(todo, effective_skip, FEW_SHARED_PATHS)
        for total, product, stack, columns in row_sums:
            _plan_row_sum(total, product, stack, columns, planned)
        for expression in expressions:
            if not dry_run:
                STATS.shared += expression.shared
            if expression.root.number in planned.inner:
                continue  # A product a sum along rows makes.
            if not dry_run:
                STATS.expressions += 1
            _plan_expression(expression, planned, bool(expression.shared), dry_run=dry_run)
    if _bitmasks_enabled:
        _plan_bitmasks(todo, planned, dry_run=dry_run, skip=effective_skip)
    return planned if planned.groups or planned.inner or planned.unfused_hints or unknown else None


def _read(todo: list[Node], skip: set[int] | None, most_paths: int) -> list[Expression]:
    """Read the expressions of one computation, as it is planned.

    Args:
        todo: The pending nodes about to be computed, newest first. The caller's one list of them.
        skip: Node numbers already planned in an earlier pass of this computation, or None.
        most_paths: What an expression with shared intermediates is limited to.

    Returns:
        The expressions.
    """
    if skip:
        return _find_python(todo, MIN_ELEMENTS, share=SHARE, in_one_run=SHARE_IN_ONE_RUN, skip=skip,
                            most_paths=most_paths)[0]
    return find(todo, MIN_ELEMENTS, share=SHARE, in_one_run=SHARE_IN_ONE_RUN, most_paths=most_paths)[0]


def _too_large(expressions: list[Expression], inexact: bool) -> bool:
    """Say whether an intermediate put inside its reader made a program larger than `_fused` takes.

    Such a program is not run at all, and every operation of it would be a NumPy call, so the computation is read
    again with the lower limit. Whether an expression is too large is found by planning it, once for its shape.

    Args:
        expressions: The expressions of one computation.
        inexact: Whether inexact steps are eligible for them.

    Returns:
        True when one of them that has an intermediate inside it is too large.
    """
    for expression in expressions:
        if not expression.shared:
            continue
        operations = count_nodes(expression.term)
        # A program has no more steps or buffers than operations, and reads no more than its operands and them.
        if operations <= MOST_BUFFERS and operations + len(expression.operands) <= MOST_OPERANDS:
            continue
        key = _plan_key(expression, inexact)
        if key in _RECIPES:
            continue  # One program computes the whole of it.
        known = _TOO_LARGE.get(key)
        if known is None:
            trial = Plan()
            _plan_as_read(expression, trial, True, dry_run=True, inexact=inexact)
            hints = set(trial.unfused_hints.values())
            known = HINT_PROGRAM_LIMIT in hints
            if HINT_FLAGGED not in hints:  # With a line left to NumPy, the plan says nothing of the next of its shape.
                if len(_TOO_LARGE) >= RECIPE_LIMIT:
                    _TOO_LARGE.clear()
                _TOO_LARGE[key] = known
        if known:
            return True
    return False


def ensure_library() -> bool:
    """Load `hotkernels._fused` and its precomputed pattern tables without enabling lazy mode.

    Refuses to load or use `_fused` when `environment.unsupported_reason()` reports an
    unsupported platform, Python build, NumPy version, or processor (such as x86-64
    without x86-64-v3 / AVX2).

    Returns:
        True when `_fused` and its kernel tables are loaded and supported here, False otherwise.
    """
    global _fused, _WAITS, _WAITS_INEXACT
    if environment.unsupported_reason() is not None:
        return False
    if _fused is not None:
        return True
    try:
        import importlib
        module = importlib.import_module("hotkernels._fused")
    except ImportError:
        return False
    _fused = module
    _EXCEPTIONS.update(invalid=module.INVALID, divide=module.DIVIDE, over=module.OVER, under=module.UNDER)
    LIBRARY.update(load_library(module, dtype="f64", include_inexact=False))
    LIBRARY_F32.update(load_library(module, dtype="f32", include_inexact=False))
    LIBRARY_INEXACT.update(load_library(module, dtype="f64", include_inexact=True))
    LIBRARY_F32_INEXACT.update(load_library(module, dtype="f32", include_inexact=True))
    all_kernels = (*LIBRARY_INEXACT.items(), *LIBRARY_F32_INEXACT.items())
    LIBRARY_VECTORS.update({kernel.index: len(kernel.vectors) for _, kernel in all_kernels})
    for shape_name, kernel in all_kernels:
        LIBRARY_RAISES[kernel.index] = LIBRARY_RAISES.get(kernel.index, 0) | _pattern_raises(shape_name)
    by_name = {kernel.name: kernel.index for _, kernel in all_kernels}
    meta = _load_fused_metadata()
    if meta is not None:
        for entry in meta:
            if entry.get("non_temporal") and entry["name"] in by_name:
                LIBRARY_NON_TEMPORAL.add(by_name[entry["name"]])
    _BY_TOP.update(index(LIBRARY))
    _BY_TOP_F32.update(index(LIBRARY_F32))
    _BY_TOP_INEXACT.update(index(LIBRARY_INEXACT))
    _BY_TOP_F32_INEXACT.update(index(LIBRARY_F32_INEXACT))
    if hasattr(module, "set_inexact"):
        module.set_inexact(_inexact_enabled or _package_inexact())
    # What may wait for a kernel: the arithmetic a kernel makes, on float64 or float32, and the comparisons a kernel
    # selects by. Everything else on arrays that have their values is made at once, whatever its size.
    # `np.dstack` waits too: a sum along rows of a product with it reads its arrays themselves (`_StackedRowSum`).
    base_waits = (frozenset(ARITHMETIC) | frozenset(UNARY) | frozenset(SCALED)
                  | {operator.pow, np.power, operator.mod, np.remainder, rules.stack_last})
    sel = comparisons_selected_by(LIBRARY)
    _WAITS = (base_waits, sel)
    _WAITS_INEXACT = (base_waits | frozenset(INEXACT_F64), sel)
    return True


def plan_for_outer(todo: list[Node], inexact: bool = False) -> Plan | None:
    """Plan a standalone outer-loop body expression DAG with no minimum element threshold.

    Args:
        todo: Pending `Node` objects forming the expression DAG, newest first, with no
            external references outside `todo` so all intermediates can inline.
        inexact: When True, allow clean-room inexact math steps in the returned plan.

    Returns:
        A `Plan` covering the DAG's expressions (including single-op expressions), or None.
    """
    if not ensure_library():
        return None
    for most_paths in (MOST_SHARED_PATHS, FEW_SHARED_PATHS):
        expressions, _ = _find_python(
            todo, fewest=1, alone=True, share=SHARE, in_one_run=SHARE_IN_ONE_RUN, held=set(), inexact=inexact,
            most_paths=most_paths
        )
        if not _too_large(expressions, inexact):
            break
    if not expressions:
        return None
    planned = Plan()
    for expression in expressions:
        _plan_expression(expression, planned, bool(expression.shared), dry_run=True, inexact=inexact)
    return planned if planned.groups else None


def plan(todo: list[Node]) -> Plan | None:
    """Plan one computation: which of its nodes a kernel call computes together.

    Args:
        todo: The pending nodes about to be computed, newest first. The caller's one list of them.

    Returns:
        The plan, or None when nothing in the computation is fused and no unknown-shape nodes await replanning.
    """
    started = time.perf_counter_ns()
    STATS.plans += 1
    planned = _plan_nodes(todo, dry_run=False)
    STATS.planning_ns += time.perf_counter_ns() - started
    return planned if planned is not None and (planned.groups or planned.inner or planned.has_unknown
                                               or (graph.observer is not None and planned.unfused_hints)) else None


def preview(todo: list[Node]) -> dict[str, Any]:
    """Plan a pending graph without computing anything or mutating any node or `STATS`.

    Args:
        todo: Pending nodes, newest first. Must be the only local list holding
            references to these nodes so `held_among` sees accurate refcounts.

    Returns:
        Plain-data summary as `Plan.finish_recording(preview=True)` returns,
        holding no live nodes. Every group has `status == STATUS_PLANNED`.
    """
    # Hold weak references to write nodes so saving their original `(operation, args)`
    # does not inflate `sys.getrefcount(node)` during `held_among`.
    saved = [(weakref.ref(node), node.operation, node.args) for node in todo if node.kind == rules.WRITE]
    planned: Plan | None = None
    try:
        planned = _plan_nodes(todo, dry_run=True)
        if planned is None:
            return {"groups": [], "unfused_hints": {}, "laws": {}}
        planned.snapshot(todo)
        return planned.finish_recording(preview=True)
    finally:
        if planned is not None:
            for group in planned.groups.values():
                group.sources, group.members, group.target = (), (), None
        for ref, operation, args in saved:
            node = ref()
            if node is not None:
                node.operation, node.args = operation, args


def fusible_info() -> tuple[int, frozenset[str], frozenset[str]]:
    """Return the size threshold and operation names that fusion kernels can cover.

    Returns:
        (`MIN_ELEMENTS`, node names that may join a fused group, comparison node names).
    """
    names: set[str] = {ufunc.__name__ for ufunc in (*ARITHMETIC, *UNARY, *SCALED, *COMPARISONS)}
    names.update(IN_PLACE)
    names.update({Op.WHERE, Op.SUM, Op.MEAN, "power", "pow", "dstack", "setitem"})
    comparisons = frozenset(ufunc.__name__ for ufunc in COMPARISONS)
    return MIN_ELEMENTS, frozenset(names), comparisons


# Whether a sum along rows of a product with arrays put side by side reads the arrays themselves: the law
# `stack-fold` of `laws.py`.
STACKED = True
# Whether an intermediate that is read more than once, all of its readers inside one expression, is computed inside
# that expression: the law `two-readers` of `laws.py`. Applied in C inside `_core.find` (and mirrored in Python
# `find`), cutting 121 MB of temporaries on `veros_eos` for a 1.02x speedup on Apple Silicon and 1.15x on x86-64,
# with no planning overhead on computations that have no shared intermediates (docs/lazy-laws-design.md, issue 389).
SHARE = True
# Whether that is done only where everything the two expressions read is known to lie in one run of memory. A
# program on slices is walked a row at a time or gathered, and a longer program made every such walk longer.
SHARE_IN_ONE_RUN = True


def _paths(part: Term | Leaf, known: dict[int, tuple[int, int]]) -> tuple[int, int]:
    """Count the operations of a tree along every path from its top, and its depth.

    Args:
        part: A tree or a leaf.
        known: The answers so far, by the identity of the term; grows.

    Returns:
        (how many terms a walk of the tree meets, a term under two others once for each; how many operations
        deep the tree is).
    """
    if type(part) is Leaf:
        return 0, 0
    found = known.get(id(part))
    if found is None:
        below = [_paths(operand, known) for operand in part.operands]
        found = known[id(part)] = (1 + sum(count for count, _ in below), 1 + max(depth for _, depth in below))
    return found


def _reads(part: Term | Leaf, known: set[int], counts: dict[int, int]) -> None:
    """Count how often a tree reads each of its expression's arrays.

    Args:
        part: A tree or a leaf.
        known: The identities of the terms counted so far; grows. A term under two others reads its leaves once.
        counts: A place among the expression's operands -> how many of the operands of the tree's different
            terms are the array at that place; grows. It is what `count_uses` counts for the node, when
            every reader of the node is in this tree.
    """
    if type(part) is Leaf:
        if part.kind == LeafKind.VECTOR:
            counts[part.place] = counts.get(part.place, 0) + 1
        return
    if id(part) in known:
        return
    known.add(id(part))
    if part.op == Op.SQ and type(part.operands[0]) is Leaf and call_of(part.node)[0] is np.multiply:
        # `x * x`, which is read as the square of one leaf, is two operands of its node.
        counts[part.operands[0].place] = counts.get(part.operands[0].place, 0) + 2
        return
    for operand in part.operands:
        _reads(operand, known, counts)


def _in_one_run(operand: Any) -> bool:
    """Say whether something an expression reads is known to lie in one run of memory.

    Args:
        operand: An operand of an expression: a node, an `ndarray` or a number.

    Returns:
        True for a number, for a C-contiguous array, and for a pending node that is no view, whose result
        NumPy lays out in one run. False for a view still pending, which has no layout to ask, and for an
        array that steps or is cut.
    """
    if type(operand) is Node:
        if operand.operation is not None:
            return operand.kind != rules.VIEW
        operand = operand.value
    return type(operand) is not np.ndarray or operand.flags.c_contiguous


def _written_again(part: Term | Leaf, places: dict[int, int | Term], known: dict[int, Term]) -> Term | Leaf:
    """Write a tree again with its leaves read from other places, or a term put where a leaf was.

    Args:
        part: A tree or a leaf.
        places: A leaf's place among the operands -> its new place, or the term that takes the leaf's place.
            A place that is not there stays.
        known: The terms written again so far, by the identity of the old one; grows. A term under two others
            is written once, and is under both again.

    Returns:
        The tree, written again. Its terms have the nodes they had.
    """
    if type(part) is Leaf:
        new = places.get(part.place, part.place)
        if type(new) is Term:
            return new if part.kind == LeafKind.VECTOR else part
        return part if new == part.place else Leaf(part.kind, new)
    found = known.get(id(part))
    if found is None:
        found = known[id(part)] = Term(part.op, tuple(_written_again(each, places, known) for each in part.operands),
                                       part.node, extra=part.extra)
    return found


def _one_operation(node: Node) -> Expression | None:
    """Read a node as an expression of the one operation it is.

    The readers give no expression for one operation by itself, which is NumPy's call. One that an
    expression reads more than once is worth reading all the same: it can be computed inside that
    expression (`_share`).

    Args:
        node: A node about to be computed.

    Returns:
        The expression, or None unless the node is an element-by-element operation a kernel makes, on
        arrays of its own shape and numbers, that gives a float64 array.
    """
    if (node.kind != rules.ELEMENTWISE or node.dtype not in FUSIBLE_DTYPES or not node.dtype.isnative
            or not node.shape or not graph.is_known(node.shape)):
        return None
    read = operation_of(node)
    if read is None or read[0] in MASKS or read[0] == Op.WHERE:
        return None
    operands: list = []
    parts = []
    for arg in read[1]:
        kind = _leaf_kind(arg, node.shape, node.dtype)
        if kind is None:
            return None
        place = next((index for index, known in enumerate(operands) if known is arg), None)
        if place is None:
            place = len(operands)
            operands.append(arg)
        parts.append(Leaf(kind, place))
    if read[0] == Op.MUL and len(parts) == 2 and parts[0] == parts[1]:
        return Expression(node, Term(Op.SQ, (parts[0],), node), operands, Result.ARRAY, node.shape)
    return Expression(node, Term(read[0], tuple(parts), node), operands, Result.ARRAY, node.shape)


def _put_inside(reader: Expression, place: int, made: Expression, times: int, most_paths: int) -> Expression | None:
    """Put the expression that gives one of another's arrays inside the other, as a term under each place it is read.

    Args:
        reader: The expression that reads the array.
        place: The array's place among the reader's operands.
        made: The expression whose root is that array's node.
        times: How often the reader's terms read the array.
        most_paths: The most operations the tree may have along its paths.

    Returns:
        The reader with the array's operations inside it and the array's operands among its own, or None when
        the tree would be longer along its paths than that or deeper than `MOST_DEPTH`, or longer than
        `FEW_SHARED_PATHS` for an array read more than `MOST_SHARED_READS` times.
    """
    known: dict[int, tuple[int, int]] = {}
    outer, inner = _paths(reader.term, known), _paths(made.term, known)
    paths = outer[0] + times * inner[0]
    if paths > most_paths or (paths > FEW_SHARED_PATHS and times > MOST_SHARED_READS) or outer[1] + inner[1] > MOST_DEPTH:
        return None
    operands = list(reader.operands)
    at = {id(operand): index for index, operand in enumerate(operands)}
    moved: dict[int, int | Term] = {}
    for index, operand in enumerate(made.operands):
        new = at.get(id(operand))
        if new is None:
            new = at[id(operand)] = len(operands)
            operands.append(operand)
        moved[index] = new
    term = _written_again(reader.term, {place: _written_again(made.term, moved, {})}, {})
    return Expression(reader.root, term, operands, reader.result, reader.shape, reader.target,
                      shared=reader.shared + made.shared + 1)


def _share(expressions: list[Expression], shared: dict[int, int], in_one_run: bool = True,
           inside: set[int] | None = None, most_paths: int = MOST_SHARED_PATHS) -> list[Expression]:
    """Put each intermediate that one expression alone reads, more than once, inside that expression.

    The readers of expressions make an operand of anything read twice, since a tree has one reader for each
    of its terms: `t = a * b; (t + c) * (t - d)` is read as two expressions, and `t` is written to memory for
    the second to read. Here the first is put inside the second, its term under both of its readers. The
    program then computes it once, into a buffer of a block that both steps read (`_Program`): the law
    `two-readers`. Each operation is still made once for each element, on the same operands, so the bits are
    what they were.

    Only where every reader is in the one expression. An intermediate that two expressions read would be a
    program with two results, which there is none of, and is left an array.

    Args:
        expressions: The expressions of one computation, as `_Finder` gave them.
        shared: Node number -> how often the computation's nodes read it, for the nodes read twice or more
            that nothing else holds.
        in_one_run: Whether to merge only when every operand of both expressions is known to lie in one run.
        inside: When given, gains the node number of each intermediate put inside another expression.
        most_paths: The most operations a merged tree may have along its paths.

    Returns:
        The expressions, fewer where one was put inside another; each merged expression records how many
        intermediates were put inside it in `Expression.shared`.
    """
    found: list[Expression | None] = list(expressions)
    by_root = {expression.root.number: place for place, expression in enumerate(expressions)
               if expression.result == Result.ARRAY and expression.root.number in shared}
    ones: dict[int, Expression | None] = {}
    one_run_ok: dict[int, bool] = {}
    changed = True
    while changed:
        changed = False
        for index, reader in enumerate(found):
            if reader is None or reader.result not in (Result.ARRAY, Result.STORE):
                continue
            if in_one_run:
                ok = one_run_ok.get(index)
                if ok is None:
                    ok = one_run_ok[index] = all(map(_in_one_run, reader.operands))
                if not ok:
                    continue
            counts: dict[int, int] | None = None
            for place, operand in enumerate(reader.operands):
                if (type(operand) is not Node or operand.number not in shared
                        or operand.shape != reader.shape or operand.dtype != reader.root.dtype):
                    continue
                at = by_root.get(operand.number)
                if at is not None:
                    made = found[at]
                elif operand.operation is not None:
                    if operand.number not in ones:
                        ones[operand.number] = _one_operation(operand)
                    made = ones[operand.number]
                else:
                    made = None
                if made is None or made is reader:
                    continue
                if counts is None:
                    counts = {}
                    _reads(reader.term, set(), counts)
                if counts.get(place) != shared[operand.number]:
                    continue  # Something else reads it too: it has to be an array.
                if in_one_run:
                    if at is not None:
                        made_ok = one_run_ok.get(at)
                        if made_ok is None:
                            made_ok = one_run_ok[at] = all(map(_in_one_run, made.operands))
                        if not made_ok:
                            continue
                    elif not all(map(_in_one_run, made.operands)):
                        continue
                merged = _put_inside(reader, place, made, counts[place], most_paths)
                if merged is None:
                    continue
                counts = None
                found[index] = merged
                if at is not None:
                    found[at] = None
                if inside is not None:
                    inside.add(made.root.number)
                reader, changed = merged, True
    return [expression for expression in found if expression is not None]


def _rewrite_writes(todo: list[Node], fewest: int, skip: set[int] | None = None) -> tuple[int, bool, bool]:
    """Turn every write into a whole float64 array among some nodes into its one call, and look at their sizes.

    A function of its own so that no name of this module still refers to a
    node when references are counted: `held_among` would take the node for
    one the program holds.

    Args:
        todo: The pending nodes about to be computed.
        fewest: The fewest elements an expression's operations run over for it to be read.
        skip: Node numbers already planned in an earlier pass of this computation, or None.

    Returns:
        (how many writes were rewritten, whether any unplanned node gives an array of
        `fewest` elements or more, whether any node has a length that is not known).
        An expression's operations all give arrays of its shape, so where no node does
        there is no expression worth reading. A length that is not known counts as large.
    """
    rewritten, large, unknown = 0, fewest <= 1, False
    for node in todo:
        if node.kind == rules.WRITE and (not skip or node.number not in skip) and rewrite_write(node):
            rewritten += 1
        shape = node.shape
        if not unknown:
            for length in shape:
                if length >= graph.UNKNOWN_FLOOR:
                    unknown = True
                    break
        if not large and (not skip or node.number not in skip) and _elements(shape) >= fewest:
            large = True
    return rewritten, large, unknown


class _Program:
    """Writes the steps of one program: the tiles of an expression from one tile down, each a kernel call."""

    def __init__(self, expression: Expression, tiles: dict[int, Tile], arrays: frozenset[int] = frozenset()) -> None:
        """Start on one program.

        Args:
            expression: The expression the tiles are placed on.
            tiles: Its tiling, by the number of the node at each tile's top.
            arrays: The numbers of the nodes at the top of the tiles whose result has to be an array, whatever
                reads it: `_as_arrays`. Such a tile is the top of a program of its own, and a tile that reads it
                reads its node.
        """
        self.expression, self.tiles, self.outside = expression, tiles, arrays
        # The steps so far. A place a step reads or writes is an operand's number, or for a buffer its number
        # from BUFFERS down, until the count of operands is known.
        self.steps: list[tuple] = []
        # What the program reads, without repeats: the arrays, the numbers, and where each is among them.
        self.arrays: list = []
        self.numbers: list = []
        self.places: dict[int, int] = {}
        # Buffers not in use, and how many were ever taken.
        self.free: list[int] = []
        self.buffers = 0
        # The nodes the tiles cover, the kernels called, the exceptions NumPy reports, and what the kernels can raise.
        self.covered: list[Node] = []
        self.names: list[str] = []
        self.watched = 0
        self.hard = 0
        self.can_raise = 0
        self.non_temporal = False
        # The numbers of the nodes covered: a tile may make inside itself an operation that is also the top of a
        # tile of its own, when the operation is read twice (`_share`), and the node is covered once.
        self.seen: set[int] = set()
        # How many times the tiles read each tile's result as a buffer, by the number of the node at its top. More
        # than once only for an intermediate that is read twice.
        self.readers: dict[int, int] = {}
        for placed in tiles.values():
            if not placed.kernel.reduces:
                for part in placed.shape.vectors:
                    if type(part) is Term and part.node.number in tiles and part.node.number not in arrays \
                            and not tiles[part.node.number].kernel.reduces:
                        self.readers[part.node.number] = self.readers.get(part.node.number, 0) + 1
        # For a tile read more than once whose steps are written: where its result is, and how many reads are left
        # before its buffer is let go.
        self.kept: dict[int, int] = {}
        self.left: dict[int, int] = {}

    def _place(self, source: Any, among: list) -> int:
        """Return where something the program reads is among its arrays or its numbers, adding it if it is new."""
        known = self.places.get(id(source))
        if known is None:
            known = self.places[id(source)] = len(among)
            among.append(source)
        return known

    def add(self, placed: Tile, writes: int | None = None) -> int:
        """Write the steps of a tile and of the tiles it reads, the tile's own last.

        A tile that fills a buffer takes it only now, when the tiles it
        reads have written their steps and before their buffers are let go:
        so the buffer is none of theirs, and one taken any earlier would
        wait unused under every tile below. A chain of calls, each reading
        the one before, runs in two buffers however long it is.

        Args:
            placed: The tile.
            writes: RESULT for the tile at the top, whose result is the program's. None for a tile under
                another, whose result is a buffer of the program.

        Returns:
            Where the result goes: RESULT, or the buffer's place, which the tile above reads and lets go.
        """
        shape, kernel, expression = placed.shape, placed.kernel, self.expression
        read, taken, several = [], [], []
        for part in shape.vectors:
            below = self.tiles.get(part.node.number) if type(part) is Term and part.node.number not in self.outside else None
            if below is not None and not below.kernel.reduces:
                # A tile under this one: its result is a buffer of this program, let go after this tile's step.
                # One that other tiles read as well is written once and let go after the last of them.
                number = part.node.number
                place = self.kept.get(number)
                if place is None:
                    place = self.add(below)
                    if self.readers.get(number, 1) > 1:
                        self.kept[number], self.left[number] = place, self.readers[number]
                if number in self.left:
                    several.append(number)
                else:
                    taken.append(BUFFERS - place)
                read.append(place)
            else:
                # An array the expression reads, or a term no tile is on, which its node's own call computes first.
                read.append(self._place(_source(expression, part), self.arrays))
        numbers = [self._place(_source(expression, part), self.numbers) for part in shape.scalars]
        if writes is None:
            writes = BUFFERS - (self.free.pop() if self.free else self._new_buffer())
        self.steps.append((kernel.index, writes, *(read[place] for place in kernel.vectors),
                           *(numbers[place] for place in kernel.scalars)))
        # A buffer that several tiles read is let go by the last of their steps, which is not the last tile to
        # come to it: a tile comes to what it reads before the tiles under it write their steps, and writes its
        # own step after them.
        for number in several:
            self.left[number] -= 1
            if not self.left[number]:
                taken.append(BUFFERS - self.kept[number])
        self.free.extend(taken)
        self.names.append(kernel.name)
        self.can_raise |= LIBRARY_RAISES.get(kernel.index, 0)
        if kernel.index in LIBRARY_NON_TEMPORAL:
            self.non_temporal = True
        for term in shape.terms:
            for covered_node in (term.node, *term.extra):
                if covered_node.number not in self.seen:
                    self.seen.add(covered_node.number)
                    self.covered.append(covered_node)
                    w, h = _errstate_flags(covered_node.errstate)
                    self.watched |= w
                    self.hard |= h
        return writes

    def _new_buffer(self) -> int:
        """Take a buffer that was never used."""
        self.buffers += 1
        return self.buffers - 1

    def finished(self) -> tuple:
        """Return the steps as `_fused.program` takes them: a buffer's place counted on from the arrays'."""
        arrays = len(self.arrays)
        resolved = []
        for step in self.steps:
            numbers_from = 2 + LIBRARY_VECTORS[step[0]]
            places = (place if place > BUFFERS else arrays + BUFFERS - place for place in step[1:numbers_from])
            resolved.append((step[0], *places, *step[numbers_from:]))
        return tuple(resolved)


def _signature(part: Term | Leaf, seen: dict[int, int] | None = None) -> tuple:
    """Write down the shape of a tree, with which of the expression's operands each leaf reads.

    Args:
        part: An expression's tree, or part of it.
        seen: The terms visited so far, by `id`, -> their order of first visit; grows. A term under two
            others (`_share`) is written in full once and as `(None, place)` at each later visit, so the
            signature stays linear in unique terms and distinguishes shared subtrees from identical
            unshared ones.

    Returns:
        Nested tuples that are equal for two trees exactly when they have
        the same operations on the same pattern of operands and sharing:
        everything a tiling and its program depend on, and nothing of the values.
    """
    if type(part) is Leaf:
        return (part.kind, part.place)
    if seen is None:
        seen = {}
    found = seen.get(id(part))
    if found is not None:
        return (None, found)
    seen[id(part)] = len(seen)
    return (part.op, *[_signature(operand, seen) for operand in part.operands])


def _plan_key(expression: Expression, inexact: bool) -> tuple:
    """Return what the plan of an expression is remembered by.

    Args:
        expression: The expression.
        inexact: Whether inexact steps are eligible for it.

    Returns:
        That, the type and the kind of its result, and the signature of its tree.
    """
    signature = expression.signature if expression.signature is not None else _signature(expression.term)
    return inexact, expression.root.dtype, expression.result, signature


def _remember(key: tuple, expression: Expression, steps: tuple, arrays: int, names: tuple[str, ...],
              sources: list, can_raise: int, non_temporal: bool) -> None:
    """Keep the program of an expression for the next expression of the same shape.

    A loop writes the same expressions at every turn, and covering a tree
    with shapes is most of what planning one costs. What is kept is the
    program and where each thing it reads is among the expression's
    operands, which is the same for any expression of that shape.

    Save for one thing the signature does not hold. Each number of an
    expression has a place of its own among its operands, but the program
    reads one object once (`_Program._place`): where the same object fills
    two places, the interned `2` of `D1 = 2` and of `2*u` in one statement,
    the program has one number for both, read from the later place. So the
    recipe keeps those pairs of places, and `_replayed` uses it only for an
    expression whose operands are the same object at each pair: the wave
    equation's first step, whose `D1` is `1`, was otherwise computed with
    the `2` of a later step's recipe (issue 311).

    Args:
        key: The expression's result kind and the signature of its tree.
        expression: The expression.
        steps: Its program's steps.
        arrays: How many arrays the program reads.
        names: The kernels it calls, in order.
        sources: What it reads, the arrays and then the numbers: each one of the expression's operands.
        can_raise: Bitmask of `_fused` exceptions the program's kernels can raise.
        non_temporal: True when any step uses non-temporal loads (`ldnp`).
    """
    place_of, shared = _places_by_identity(expression.operands)
    places = tuple(place_of.get(id(source), UNPLACED) for source in sources)
    if UNPLACED in places:
        return
    with _CACHE_LOCK:
        if len(_RECIPES) >= RECIPE_LIMIT:
            _RECIPES.clear()
        _RECIPES[key] = (steps, arrays, names, places, shared, can_raise, non_temporal)


def _places_by_identity(operands: list) -> tuple[dict[int, int], tuple[tuple[int, int], ...]]:
    """Say where each object among an expression's operands is, as a program that reads it once finds it.

    Args:
        operands: The expression's operands. A number has a place of its own each time it is written, so one
            object may be at several places; an array is at one.

    Returns:
        (the last place of each object, by its `id`; each pair of places that hold one object, the earlier first).
    """
    place_of: dict[int, int] = {}
    shared = []
    for place, operand in enumerate(operands):
        earlier = place_of.get(id(operand))
        if earlier is not None:
            shared.append((earlier, place))
        place_of[id(operand)] = place
    return place_of, tuple(shared)


def _replayed(expression: Expression, key: tuple, planned: Plan, dry_run: bool = False) -> bool:
    """Plan an expression from what an earlier one of the same shape was given, if there was one.

    Args:
        expression: The expression.
        key: Its result kind and the signature of its tree.
        planned: The computation's plan, which gains the expression's group.
        dry_run: When True, do not update `STATS`.

    Returns:
        True when the expression is planned. False when its shape is new,
        when the expression planned for it read one object at two places
        and this one has two there (`_remember`), or when its line's kernel
        once raised an exception NumPy reports: the ordinary way decides then.
    """
    recipe = _RECIPES.get(key)
    if recipe is None:
        return False
    steps, arrays, names, places, shared, can_raise, non_temporal = recipe
    operands = expression.operands
    for earlier, later in shared:
        if operands[earlier] is not operands[later]:
            return False
    if expression.result in REDUCTIONS:
        for place in places[:arrays]:
            if getattr(operands[place], "shape", expression.shape) != expression.shape:
                return False
    top, root = expression.term, expression.root
    own = root if expression.result == Result.STORE else top.node
    if own.origin in _flagged:
        planned.unfused_hints[own.number] = HINT_FLAGGED
        return False
    watched, hard = _errstate_flags(own.errstate)
    if expression.nodes is not None:
        for settings in expression.errstates:
            w, h = _errstate_flags(settings)
            watched |= w
            hard |= h
        members = [node for node in expression.nodes if node is not own]
    else:
        covered = [covered_node for term in terms_of(top) for covered_node in (term.node, *term.extra)]
        for node in covered:
            w, h = _errstate_flags(node.errstate)
            watched |= w
            hard |= h
        members = sorted((node for node in covered if node is not own), key=_number)
    planned.groups[own.number] = _Group(None, steps, arrays, names, [operands[place] for place in places], members,
                                        watched, expression.result,
                                        expression.target if expression.result == Result.STORE else None, expression.shape,
                                        hard, can_raise, non_temporal, dtype=expression.root.dtype)
    planned.inner.update(node.number for node in members)
    if not dry_run:
        STATS.tiled += 1
    return True


# The second programs written so far, by the shape of their expression: `_Group.otherwise`, or None for a shape
# that has none. And how many are kept before the memory is emptied.
_seconds: dict[tuple, tuple | None] = {}
SECONDS_LIMIT = 512


def _with_row_values(part: Term | Leaf, operands: list, changed: list[int]) -> Term | Leaf:
    """Write one part of a tree again with each number that is one value for each row read as an array.

    A function of the module and not one made inside its caller: one that
    calls itself by a name of the function it was made in is a cycle of
    references, which keeps the expression's nodes alive until the
    collector next runs, and their arrays with them.

    Args:
        part: A term or a leaf of an expression.
        operands: The expression's operands.
        changed: Gains the place of each leaf that was a number and is an array now.

    Returns:
        The part, written again.
    """
    if type(part) is Leaf:
        shape = getattr(operands[part.place], "shape", None)
        if part.kind == LeafKind.SCALAR and shape and shape[-1] == 1 and any(length != 1 for length in shape):
            changed.append(part.place)
            return Leaf(LeafKind.VECTOR, part.place)
        return part
    return Term(part.op, tuple(_with_row_values(each, operands, changed) for each in part.operands),
                part.node, extra=part.extra)


def _row_values_as_arrays(expression: Expression) -> Expression | None:
    """Write an expression again with each number that is one value for each row read as an array.

    Args:
        expression: An expression as it was read.

    Returns:
        The same expression with those leaves LeafKind.VECTOR, or None when it has
        none: an operand of length one along the innermost axis that has
        more than one element.
    """
    changed: list[int] = []
    term = _with_row_values(expression.term, expression.operands, changed)
    if not changed:
        return None
    return Expression(expression.root, term, expression.operands, expression.result, expression.shape, expression.target,
                      None, expression.nodes, expression.errstates)


def _as_arrays(top: Term, tiles: dict[int, Tile]) -> frozenset[int]:
    """Find the tiles of an expression with a shared intermediate whose result has to be an array.

    A term no tile is on is computed by its node's own call, which reads its operands' nodes. In a tree such
    an operand has that one reader, so its tile is the top of a program and writes an array. Once an
    intermediate read twice is inside the expression (`_share`), its other reader may be a tile, which would
    take it for a buffer of its own program and leave the node without a value.

    Args:
        top: The top of the expression.
        tiles: Its tiling, by the number of the node at each tile's top.

    Returns:
        The numbers of the nodes at the top of the tiles that a term with no tile on it reads.
    """
    tiled = {term.node.number for placed in tiles.values() for term in placed.shape.terms}
    needed = {operand.node.number for term in terms_of(top) if term.node.number not in tiled
              for operand in term.operands if type(operand) is Term and operand.node.number in tiled}
    for placed in tiles.values():
        if placed.kernel.reduces:
            for part in placed.shape.vectors:
                if type(part) is Term and part.node.number in tiled:
                    needed.add(part.node.number)
    return frozenset(needed)


def _shared_group_boundaries(tiles: dict[int, Tile], outside: frozenset[int]) -> set[int]:
    """Find topmost nodes covered by more than one non-reducing tile program.

    When an expression with shared intermediates splits into multiple groups
    (for example around an untiled comparison), each group marks its members in
    `planned.inner`. If two distinct groups both absorb an upstream node, one
    group being flagged or replayed can leave the other reading `None`. Turning
    only the topmost shared nodes into barriers keeps shared multi-operation
    chains fused in a single group while ensuring groups stay disjoint.

    Args:
        tiles: The current tiling, by the number of the node at each tile's top.
        outside: Node numbers whose tile result must be materialized as an array.

    Returns:
        Node numbers of the topmost shared descendants that should become tiling barriers.
    """
    below = {part.node.number for placed in tiles.values() if not placed.kernel.reduces
             for part in placed.shape.vectors if type(part) is Term and part.node.number in tiles
             and part.node.number not in outside and not tiles[part.node.number].kernel.reduces}
    roots = [number for number in tiles if number not in below]
    if len(roots) <= 1:
        return set()
    owner: dict[int, int] = {}
    shared: set[int] = set()
    parents_of: dict[int, set[int]] = {}
    for root_num in roots:
        visited_tiles: set[int] = set()
        stack = [tiles[root_num]]
        while stack:
            placed = stack.pop()
            top_num = placed.shape.top.node.number
            if top_num in visited_tiles:
                continue
            visited_tiles.add(top_num)
            for term in placed.shape.terms:
                tnum = term.node.number
                prev = owner.get(tnum)
                if prev is None:
                    owner[tnum] = root_num
                elif prev != root_num:
                    shared.add(tnum)
                for operand in term.operands:
                    if type(operand) is Term:
                        parents_of.setdefault(operand.node.number, set()).add(tnum)
                for extra_node in term.extra:
                    enum = extra_node.number
                    prev_extra = owner.get(enum)
                    if prev_extra is None:
                        owner[enum] = root_num
                    elif prev_extra != root_num:
                        shared.add(enum)
                    parents_of.setdefault(enum, set()).add(tnum)
            if not placed.kernel.reduces:
                for part in placed.shape.vectors:
                    if type(part) is Term:
                        pnum = part.node.number
                        if pnum in tiles and pnum not in outside and not tiles[pnum].kernel.reduces:
                            stack.append(tiles[pnum])
    return {num for num in shared if num not in parents_of or any(parent not in shared for parent in parents_of[num])}


def _dedupe_bare_operands(expression: Expression) -> None:
    """Merge bit-identical small bare `ndarray` snapshots in `expression.operands`.

    Under `BARE_ARRAYS=True`, `_snapshot_bare()` copies each small `ndarray` at
    every deferred call site, giving repeated reads distinct data pointers. That
    makes `_places_by_identity` and `_copies()` over-count filled operands.

    Args:
        expression: The expression whose `operands` list is canonicalized in place.
    """
    operands = expression.operands
    small_indices: list[int] = []
    for idx, operand in enumerate(operands):
        if type(operand) is np.ndarray and operand.size < AT_ONCE_BELOW:
            small_indices.append(idx)
    if len(small_indices) < 2:
        return
    by_layout: dict[tuple[Any, ...], list[int]] = {}
    for idx in small_indices:
        arr = operands[idx]
        key = (arr.shape, arr.dtype.str, arr.strides)
        by_layout.setdefault(key, []).append(idx)
    updated: list[Any] | None = None
    for idxs in by_layout.values():
        if len(idxs) < 2:
            continue
        seen_ids = {id(operands[idx]) for idx in idxs}
        if len(seen_ids) < 2:
            continue
        canonical_by_bits: dict[bytes, np.ndarray] = {}
        for idx in idxs:
            arr = operands[idx]
            bits = arr.tobytes()
            canonical = canonical_by_bits.get(bits)
            if canonical is None:
                canonical_by_bits[bits] = arr
            elif arr is not canonical:
                if updated is None:
                    updated = operands if isinstance(operands, list) else list(operands)
                updated[idx] = canonical
    if updated is not None and updated is not operands:
        expression.operands = updated


def _plan_expression(expression: Expression, planned: Plan, several: bool = False, dry_run: bool = False,
                     inexact: bool | None = None) -> None:
    """Plan the kernel calls of one expression, and a second program for one whose first may be given up.

    The second is for an expression on rows shorter than `ROW_VALUES_BELOW`
    that reads one value for each row, when its first plan is one program
    for the whole of it: the same expression with the value read as an
    array, planned the same way, and kept beside the first only when it is
    one program for the same nodes.

    Args:
        expression: The expression.
        planned: The computation's plan, which gains the expression's groups.
        several: Whether an intermediate that is read more than once is inside the expression (`_share`).
        dry_run: When True, do not update `STATS` or mutate direct-store nodes.
        inexact: Whether clean-room inexact math steps are eligible. Defaults to `_inexact_enabled`.
    """
    use_inexact = _inexact_enabled if inexact is None else bool(inexact)
    _dedupe_bare_operands(expression)
    _plan_as_read(expression, planned, several, dry_run=dry_run, inexact=use_inexact)
    group = planned.groups.get(expression.root.number)
    if group is None or not group.steps or group.result in REDUCTIONS or not expression.shape or expression.shape[-1] >= ROW_VALUES_BELOW:
        return
    top = expression.term
    whole = (len(expression.nodes) if expression.nodes is not None else count_nodes(top)) - (
        0 if expression.result == Result.STORE else 1)
    if len(group.members) != whole:
        return  # Not one program for the whole expression.
    values = tuple(index for index, operand in enumerate(expression.operands)
                   if getattr(operand, "shape", None) and operand.shape[-1] == 1 and any(length != 1 for length in operand.shape))
    if not values:
        return
    # Remembered by what the first program is remembered by, which of its operands are a value for each row, and
    # where each thing the first program reads is among them: the places below are among the first program's sources,
    # and one number read at two places of the expression is one source of a program planned for it (`_remember`).
    place_of, _ = _places_by_identity(expression.operands)
    layout = tuple(place_of.get(id(source), UNPLACED) for source in group.sources)
    key = (use_inexact, expression.root.dtype, expression.result,
           expression.signature if expression.signature is not None else _signature(top), values, layout)
    cached = _seconds.get(key, _MISSING)
    if cached is not _MISSING:
        group.otherwise = cached
        return
    with _CACHE_LOCK:
        if len(_seconds) >= SECONDS_LIMIT:
            _seconds.clear()
        _seconds[key] = None
    other = _row_values_as_arrays(expression)
    if other is None:
        return
    # Written out here and not planned as an expression is: planning one notes what it found and may rewrite a
    # write, and this program is only kept in case the first is given up.
    if expression.root.dtype == FLOAT32:
        by_top = _BY_TOP_F32_INEXACT if use_inexact else _BY_TOP_F32
    else:
        by_top = _BY_TOP_INEXACT if use_inexact else _BY_TOP
    _, tiles = tile(other.term, by_top)
    placed = tiles.get(other.term.node.number)
    if placed is None or placed.kernel.reduces:
        return
    program = _Program(other, tiles)
    program.add(placed, RESULT)
    if len(program.covered) != count_nodes(top) or len(program.steps) > MOST_STEPS \
            or len(program.arrays) > MOST_OPERANDS or len(program.numbers) > MOST_OPERANDS or program.buffers > MOST_BUFFERS:
        return
    places = []
    for source in program.arrays + program.numbers:
        place = next((index for index, known in enumerate(group.sources) if known is source), None)
        if place is None:
            return  # Something the first program does not read: there is no saying where it is.
        places.append(place)
    result = (program.finished(), len(program.arrays), tuple(program.names), tuple(places))
    with _CACHE_LOCK:
        _seconds[key] = result
    group.otherwise = result


def _plan_as_read(expression: Expression, planned: Plan, several: bool = False, dry_run: bool = False,
                  inexact: bool | None = None) -> None:
    """Plan the kernel calls of one expression.

    The tiles that feed one another become one group, a program: the
    value one gives the next is a buffer of a block, not an array. A tile
    whose operand is a term no tile covers reads that term's node, which
    its own NumPy call computes first; a sum's or a mean's tile is a group
    by itself, and what it sums is an array.

    Args:
        expression: The expression.
        planned: The computation's plan, which gains the expression's groups.
        several: Whether an intermediate that is read more than once is inside the expression (`_share`).
        dry_run: When True, do not update `STATS` or mutate nodes for direct part stores.
        inexact: Whether clean-room inexact math steps are eligible. Defaults to `_inexact_enabled`.
    """
    use_inexact = _inexact_enabled if inexact is None else bool(inexact)
    top, root = expression.term, expression.root
    stores = expression.result == Result.STORE
    dtype = root.dtype
    key = _plan_key(expression, use_inexact)
    if _replayed(expression, key, planned, dry_run=dry_run):
        return
    if dtype == FLOAT32:
        by_top = _BY_TOP_F32_INEXACT if use_inexact else _BY_TOP_F32
    else:
        by_top = _BY_TOP_INEXACT if use_inexact else _BY_TOP
    _, tiles = tile(top, by_top)
    if tiles and not dry_run:
        STATS.tiled += 1
    groups_before = len(planned.groups)
    # The tiles whose result has to be an array though a tile reads it: only where an intermediate is shared.
    # Also ensure no tile absorbs such a node as an interior term and no two groups share a member.
    barriers: frozenset[int] = frozenset()
    outside: frozenset[int] = frozenset()
    if several:
        while True:
            outside = _as_arrays(top, tiles) | barriers
            interior = {node.number for placed in tiles.values() for term in placed.shape.terms
                        for node in ((term.node,) if term is not placed.shape.top else ()) + term.extra}
            more = outside & interior
            if not more:
                more = _shared_group_boundaries(tiles, outside)
            new_barriers = barriers | more
            if new_barriers == barriers:
                break
            barriers = new_barriers
            _, tiles = tile(top, by_top, stop=barriers)
    # The tiles that another tile reads as a buffer: every one that is a vector of a tile that fills an array.
    below = {part.node.number for placed in tiles.values() if not placed.kernel.reduces
             for part in placed.shape.vectors if type(part) is Term and part.node.number in tiles
             and part.node.number not in outside and not tiles[part.node.number].kernel.reduces}
    # When a sum/mean over an expression did not match a dedicated reduction kernel, its tiled inner program
    # can be reduced directly in one pass via `_fused.reduce_program` without materializing the inner array.
    reduce_inner = (top.operands[0] if expression.result in REDUCTIONS and top.node.number not in tiles
                    and len(top.operands) == 1 and type(top.operands[0]) is Term else None)
    for number, placed in tiles.items():
        if number in below:
            continue
        shape, kernel = placed.shape, placed.kernel
        at_top = shape.top is top
        folding = reduce_inner is not None and shape.top is reduce_inner and not kernel.reduces and number not in outside
        # A stored expression's value is the write's: the node at the top of the tree is inside the group too.
        own = root if (at_top and stores) or folding else shape.top.node
        if own.origin in _flagged:
            planned.unfused_hints[own.number] = HINT_FLAGGED
            continue  # This line's kernel raised an exception NumPy reports: its operations are NumPy's now.
        if kernel.reduces:
            read = [_source(expression, part) for part in shape.vectors]
            numbers = [_source(expression, part) for part in shape.scalars]
            sources = [read[place] for place in kernel.vectors] + [numbers[place] for place in kernel.scalars]
            covered, steps, arrays, names = [n for term in shape.terms for n in (term.node, *term.extra)], (), 0, (kernel.name,)
            watched = hard = 0
            for node in covered:
                w, h = _errstate_flags(node.errstate)
                watched |= w
                hard |= h
            can_raise, non_temporal = LIBRARY_RAISES.get(kernel.index, 0), kernel.index in LIBRARY_NON_TEMPORAL
            result, only = shape.top.op, kernel
        else:
            program = _Program(expression, tiles, outside)
            program.add(placed, RESULT)
            if len(program.steps) > MOST_STEPS or len(program.arrays) > MOST_OPERANDS \
                    or len(program.numbers) > MOST_OPERANDS or program.buffers > MOST_BUFFERS:
                planned.unfused_hints[own.number] = HINT_PROGRAM_LIMIT
                continue  # Larger than `_fused` takes: left to NumPy's calls.
            sources, covered = program.arrays + program.numbers, program.covered
            watched, hard, can_raise, non_temporal = program.watched, program.hard, program.can_raise, program.non_temporal
            steps, arrays, names = program.finished(), len(program.arrays), tuple(program.names)
            if folding and (not program.arrays or any(getattr(src, "shape", expression.shape) != expression.shape for src in program.arrays)):
                # Broadcast arrays are declined by `reduce_program`; keep the inner expression fused as an array.
                folding = False
                own = shape.top.node
                if own.origin in _flagged:
                    planned.unfused_hints[own.number] = HINT_FLAGGED
                    continue
            if folding:
                covered.append(root)
                result, only = expression.result, None
                if not dry_run and len(covered) == count_nodes(top) and len(planned.groups) == groups_before:
                    _remember(key, expression, steps, arrays, names, sources, can_raise, non_temporal)
            else:
                result, only = Result.STORE if at_top and stores else Result.ARRAY, None
                if not dry_run and at_top and len(covered) == count_nodes(top) and len(planned.groups) == groups_before:
                    # One program for the whole expression: the next expression of this shape is planned from here.
                    _remember(key, expression, steps, arrays, names, sources, can_raise, non_temporal)
        w, h = _errstate_flags(own.errstate)
        watched |= w
        hard |= h
        members = sorted((node for node in covered if node is not own), key=_number)
        planned.groups[own.number] = _Group(only, steps, arrays, names, sources, members, watched, result,
                                            expression.target if result == Result.STORE else None, expression.shape,
                                            hard, can_raise, non_temporal, dtype=dtype)
        planned.inner.update(node.number for node in members)
    if stores and top.node.number not in tiles and top.node is not root:
        direct_label = _store_directly(expression, dry_run=dry_run)
        if direct_label is not None:
            planned.inner.add(top.node.number)
            planned.direct_stores[root.number] = (top.node.number, direct_label)
            if not dry_run:
                STATS.part_writes += 1


def _source(expression: Expression, part: Term | Leaf) -> Any:
    """Return what a tile reads for one of its leaves.

    Args:
        expression: The expression the tile is placed on.
        part: A leaf of the expression, or a term whose value the tile reads as an array.

    Returns:
        The expression's operand for a leaf, and the node that gives the term's value for a term.
    """
    return expression.operands[part.place] if type(part) is Leaf else part.node


def _store_directly(expression: Expression, dry_run: bool = False) -> str | None:
    """Turn `x[index] = op(...)` into the operation made straight into the part, when no kernel covers its top.

    The write's node takes the operation's operands in place of the
    operation's result, and the operation's node is then not computed. That
    is done only when the two were written on one line under one error
    setting, so that a warning is reported where it would have been.

    Args:
        expression: A stored expression whose top term no tile covers.
        dry_run: When True, check eligibility and return the label without mutating `root`.

    Returns:
        Label for the direct store (e.g. `"store_add"`) when applicable, or None.
    """
    root, stored = expression.root, expression.term.node
    call = call_of(stored)
    # Equal, not the same object: two places on one line each have a record of their own.
    if call is None or not isinstance(call[0], np.ufunc) or stored.origin != root.origin or stored.errstate != root.errstate:
        return None
    if not dry_run:
        root.operation, root.args = _StoreCall(expression.target, call[0]), (root.args[0],) + tuple(call[1])
    return f"store_{call[0].__name__}"


# Package installation ownership tracked against `hotkernels._runtime.install_generation`:
# - `_package_owner_gen`: generation at which `enable()` configured the package, or None.
# - `_package_installed_here`: True when `enable()` installed the package itself (so `disable()` uninstalls).
# - `_package_prev_config`: prior user `_Config` saved when `enable()` updated a user-owned installation.
_package_owner_gen: int | None = None
_package_installed_here = False
_package_prev_config: Any = None
# Saved `graph.MEMORY_WATERMARK` when `enable(memory_watermark=...)` overrides it.
_saved_watermark: int | None = None


def comparisons_selected_by(library: Iterable[str]) -> frozenset:
    """Find the comparisons a library's kernels select by, of an array as it is read with a number.

    `where(le(V0,S0),V1,V2)` selects by `x <= s` on an array as it lies in
    memory. Such a comparison written by itself, `rgb <= 0.5` on an array
    that has its value, has to wait for the `np.where` written on top of
    it, or the kernel never sees it: a comparison is otherwise made at once
    (`array.at_once_below`). A kernel whose comparison reads something
    computed, `where(gt(mul(V0,sub(V1,V2)),S0),S1,V3)`, needs no such rule:
    its comparison reads a node that waits, and so waits itself. The core
    lets a comparison found here wait when it is written that way round,
    an array and then a number, which is all this looks for.

    Args:
        library: The names of the library's shapes.

    Returns:
        The comparisons, as the callables a node holds for them.
    """
    by_name = {name: call for call, name in COMPARISONS.items()}
    found = set()
    for name in library:
        todo = [parse(name)]
        while todo:
            pattern = todo.pop()
            todo.extend(pattern.parts)
            if pattern.op == Op.WHERE and pattern.parts[0].op in MASKS \
                    and tuple((part.op, part.kind) for part in pattern.parts[0].parts) == (("", LeafKind.VECTOR), ("", LeafKind.SCALAR)):
                found.add(by_name[pattern.parts[0].op])
    return frozenset(found)


def _install_package(inexact: bool = False, threads: int | None = None) -> None:
    """Install or update `hotkernels` settings on behalf of `fuse.enable()`.

    When `hotkernels` is not installed, installs it and marks ownership so
    `fuse.disable()` uninstalls it unless the program calls `hotkernels.install()`
    or `hotkernels.uninstall()` directly in the meantime. When `hotkernels` is
    already installed (either by an earlier `fuse.enable()` or by user code),
    applies the requested `inexact` and `threads` settings so eager and lazy
    calls stay consistent while preserving user ownership and prior settings.

    Args:
        inexact: Desired `inexact` mode for eager hooks.
        threads: Explicit `threads` passed to `fuse.enable()`, or None.
    """
    global _package_owner_gen, _package_installed_here, _package_prev_config
    try:
        import hotkernels
    except ImportError:
        return
    _package_owner_gen, _package_installed_here, _package_prev_config = hotkernels._fuse_configure_install(
        inexact, threads, _package_owner_gen, _package_installed_here, _package_prev_config
    )


def _parallel_eligible(shape: tuple[int, ...]) -> bool:
    """Return whether a group of `shape` would run in parallel when unguarded.

    Args:
        shape: Shape of the group's output array.

    Returns:
        True when `_fused` has more than one thread configured and the
        element count meets `_fused.get_parallel_threshold()`.
    """
    if _fused is None or _fused.get_threads() <= 1:
        return False
    elements = 1
    for length in shape:
        elements *= length
    return elements >= _fused.get_parallel_threshold()


def set_threads(threads: int) -> int:
    """Configure the worker thread count for data-parallel fused execution.

    Args:
        threads: Positive thread count, or `0` to pick automatically while
            respecting `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and
            `MKL_NUM_THREADS`.

    Returns:
        The active thread count reported by `_fused`, or `1` when `_fused` is
        not loaded.
    """
    resolved = _resolve_threads(threads)
    if _fused is None or not hasattr(_fused, "set_threads"):
        return DEFAULT_THREADS
    return int(_fused.set_threads(resolved))


def get_threads() -> int:
    """Return the active worker thread count for data-parallel fused execution.

    Returns:
        The thread count configured in `_fused`, or `1` when `_fused` is not
        loaded.
    """
    if _fused is None or not hasattr(_fused, "get_threads"):
        return DEFAULT_THREADS
    return int(_fused.get_threads())


def _shares_base(arr: Any, base: np.ndarray | None) -> bool:
    """Return whether `arr` is `base` or a view whose `.base` chain leads to `base`.

    Args:
        arr: Candidate array operand.
        base: Target base array being written in place, or None.

    Returns:
        True when `base` is an array and `arr` shares it directly or through views.
    """
    if base is None:
        return False
    cur = arr
    while type(cur) is np.ndarray:
        if cur is base:
            return True
        cur = cur.base
    return False


def _guard_inputs(arrays: Iterable[Any], exclude: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Mark unique writable exposed `np.ndarray` inputs and their `.base` chains read-only while an async job reads them.

    Caller must hold `_ASYNC_LOCK`.

    Args:
        arrays: Exposed operands supplied to the background worker.
        exclude: Optional base array being written in place (never marked read-only).

    Returns:
        Tuple of unique `np.ndarray` objects whose write-guard count was incremented.
    """
    if _fused is None or not hasattr(_fused, "async_set_writeable"):
        return ()
    seen: set[int] = set()
    guarded: list[np.ndarray] = []
    for item in arrays:
        cur: Any = item
        while type(cur) is np.ndarray:
            if exclude is not None and cur is exclude:
                break
            key = id(cur)
            if key not in seen:
                seen.add(key)
                entry = _guarded_inputs.get(key)
                if entry is not None:
                    entry[1] += 1
                    guarded.append(cur)
                elif cur.flags.writeable:
                    _fused.async_set_writeable(cur, False)
                    _guarded_inputs[key] = [cur, 1]
                    guarded.append(cur)
            cur = cur.base
    return tuple(guarded)


def _release_guards(guarded: tuple[np.ndarray, ...]) -> None:
    """Decrement write-guard counts for exposed inputs and restore `WRITEABLE` when the last reader finishes.

    Caller must hold `_ASYNC_LOCK`.

    Args:
        guarded: Tuple returned by `_guard_inputs`.
    """
    if not guarded or _fused is None or not hasattr(_fused, "async_set_writeable"):
        return
    for arr in guarded:
        key = id(arr)
        entry = _guarded_inputs.get(key)
        if entry is None:
            continue
        entry[1] -= 1
        if entry[1] <= 0:
            del _guarded_inputs[key]
            _fused.async_set_writeable(arr, True)


def _track_async_readers(arrays: Iterable[Any], exclude: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Record unique `np.ndarray` buffers and `.base` chains read by an in-flight async job.

    Tracked for both exposed and unexposed arrays so in-place reuse, eager writes,
    and array exposure never race with the background worker even when `WRITEABLE`
    is left intact on unexposed internal buffers. Caller must hold `_ASYNC_LOCK`.

    Args:
        arrays: All operands supplied to the background worker.
        exclude: Optional base array being written in place.

    Returns:
        Tuple of unique `np.ndarray` objects whose reader count was incremented.
    """
    seen: set[int] = set()
    tracked: list[np.ndarray] = []
    for item in arrays:
        cur: Any = item
        while type(cur) is np.ndarray:
            if exclude is not None and cur is exclude:
                break
            key = id(cur)
            if key not in seen:
                seen.add(key)
                entry = _async_read_bases.get(key)
                if entry is not None:
                    entry[1] += 1
                else:
                    _async_read_bases[key] = [cur, 1]
                tracked.append(cur)
            cur = cur.base
    return tuple(tracked)


def _release_async_readers(tracked: tuple[np.ndarray, ...]) -> None:
    """Decrement reader counts for buffers tracked by `_track_async_readers`.

    Caller must hold `_ASYNC_LOCK`.

    Args:
        tracked: Tuple returned by `_track_async_readers`.
    """
    for arr in tracked:
        key = id(arr)
        entry = _async_read_bases.get(key)
        if entry is None:
            continue
        entry[1] -= 1
        if entry[1] <= 0:
            del _async_read_bases[key]


def _has_async_reader(arr: Any) -> bool:
    """Return True when `arr` or any array in its `.base` chain is read by an in-flight async job.

    Args:
        arr: Candidate `np.ndarray` or non-array value.

    Returns:
        True if an active background job is reading `arr` or its backing buffer.
    """
    if type(arr) is not np.ndarray:
        return False
    with _ASYNC_LOCK:
        if not _async_read_bases:
            return False
        cur: Any = arr
        while type(cur) is np.ndarray:
            if id(cur) in _async_read_bases:
                return True
            cur = cur.base
    return False


def _wait_before_write() -> None:
    """Drain in-flight async jobs before an eager write so guards and readers clear first."""
    with _ASYNC_LOCK:
        has_work = bool(_async_inflight or _guarded_inputs or _async_read_bases)
    if has_work:
        async_sync()


def _wait_before_expose(value: Any) -> None:
    """Drain in-flight async readers before exposing an array buffer to user code.

    Args:
        value: Array or scalar value about to be marked exposed.
    """
    if _has_async_reader(value):
        async_sync()


def _before_view_compute(todo: list[Node]) -> None:
    """Drain async readers if `todo` evaluates a `VIEW` node over a write-guarded array.

    Skips `VIEW` nodes that are already absorbed as inner nodes of an in-flight
    async root present in `todo`, so normal `gather()` on an async job does not
    sync prematurely.

    Args:
        todo: Pending nodes about to be computed.
    """
    with _ASYNC_LOCK:
        if not _guarded_inputs:
            return
        guarded_ids = set(_guarded_inputs)
        absorbed: set[int] = set()
        for node in todo:
            job = _async_inflight.get(node.number)
            if job is not None and not job.released:
                absorbed.update(job.inner_numbers)
    for node in todo:
        if node.kind == rules.VIEW and node.number not in absorbed and node.args:
            base = node.args[0]
            if type(base) is Node and base.operation is None and base.failure is None:
                cur: Any = base.value
                while type(cur) is np.ndarray:
                    if id(cur) in guarded_ids:
                        async_sync()
                        return
                    cur = cur.base


class _AsyncJob:
    """Handle for one closed fused group currently queued or running on the background worker.

    Holds no strong reference to any `Node` so garbage collection of abandoned
    graphs discards outputs and restores input writeability automatically.
    """

    __slots__ = ("node_number", "capsule", "result_kind", "out", "commit_base", "target",
                 "watched", "names", "inner_numbers", "shape", "guarded", "read_bases",
                 "guards_released", "released", "root_ref", "result_array", "direct_commit",
                 "reaped", "reaped_committed")

    def __init__(self, node_number: int, capsule: Any, result_kind: str, out: np.ndarray | None,
                 commit_base: np.ndarray | None, target: ViewOf | None, watched: int,
                 names: tuple[str, ...], inner_numbers: frozenset[int], shape: tuple[int, ...],
                 guarded: tuple[np.ndarray, ...], read_bases: tuple[np.ndarray, ...],
                 root_node: Node, direct_commit: bool = False) -> None:
        """Record an enqueued background job and attach a weakref cleanup hook to `root_node`.

        Args:
            node_number: Unique number of the root `Node`.
            capsule: `_fused` capsule owning the C `async_job`.
            result_kind: `Result.ARRAY`, `Result.STORE`, or a reduction op name.
            out: Pre-allocated output (or temp) array, or None for scalar reductions.
            commit_base: Exclusively owned base array for `Result.STORE` commit, or None.
            target: Target `ViewOf` for `Result.STORE`, or None.
            watched: Bitmask of watched floating-point flags.
            names: Kernel names executed by this job.
            inner_numbers: Numbers of inner nodes fused inside this job.
            shape: Shape of the expression.
            guarded: Exposed plain `np.ndarray` inputs whose `WRITEABLE` flag was cleared.
            read_bases: All `np.ndarray` inputs tracked in `_async_read_bases`.
            root_node: Root `Node` (held weakly only).
            direct_commit: True when the worker writes directly into `commit_view` without a temp copy.
        """
        self.node_number = node_number
        self.capsule = capsule
        self.result_kind = result_kind
        self.out = out
        self.commit_base = commit_base
        self.target = target
        self.watched = watched
        self.names = names
        self.inner_numbers = inner_numbers
        self.shape = shape
        self.guarded = guarded
        self.read_bases = read_bases
        self.guards_released = False
        self.released = False
        self.direct_commit = direct_commit
        self.reaped = False
        self.reaped_committed = False
        # The array representing this job's result for downstream async chaining.
        # Uncommitted `Result.STORE` holds only the written slice in `out`, never the full array.
        self.result_array: np.ndarray | None = commit_base if result_kind == Result.STORE else out
        self.root_ref = weakref.ref(root_node, self._on_gc)

    def release_guards(self) -> None:
        """Restore `WRITEABLE` on guarded inputs and drop reader tracking once."""
        with _ASYNC_LOCK:
            if not self.guards_released:
                self.guards_released = True
                guarded, self.guarded = self.guarded, ()
                read_bases, self.read_bases = self.read_bases, ()
                _release_guards(guarded)
                _release_async_readers(read_bases)

    def _on_gc(self, _ref: weakref.ref) -> None:
        """Wait for an abandoned in-flight job, release its guards, and drop its buffers."""
        with _ASYNC_LOCK:
            if self.released:
                return
            self.released = True
            capsule = self.capsule
            self.capsule = None
            _async_inflight.pop(self.node_number, None)
            _async_depth.pop(self.node_number, None)
        if _fused is not None and capsule is not None and hasattr(_fused, "async_wait"):
            try:
                _fused.async_wait(capsule)
            except Exception:
                pass
        with _ASYNC_LOCK:
            self.release_guards()
            self.out = None
            self.commit_base = None
            self.result_array = None
            self.target = None
            self.root_ref = None
            ASYNC_STATS.discarded_abandoned += 1


class _AsyncGroup:
    """Plan adapter bridging an in-flight `_AsyncJob` into `evaluate._planned`."""

    __slots__ = ("job", "members", "sources", "target", "names", "kind", "status", "reason", "detail")

    def __init__(self, job: _AsyncJob, members: list[Node]) -> None:
        """Wrap an in-flight job for one computation plan.

        Args:
            job: The `_AsyncJob` for the group's root node.
            members: Absorbed inner nodes to hand back to `evaluate` if the job faults.
        """
        self.job = job
        self.members = members
        self.sources: tuple = ()
        self.target: ViewOf | None = None
        self.names = job.names
        self.kind = (KIND_REDUCTION if job.result_kind in REDUCTIONS
                     else KIND_STORE if job.result_kind == Result.STORE else KIND_PROGRAM)
        self.status = STATUS_PLANNED
        self.reason = ""
        self.detail = ""

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Wait for the background job and commit its result or trigger NumPy fallback.

        Args:
            node: The pending root node.
            quiet: Active `evaluate._Quiet` context manager (unused on fast path).

        Returns:
            True when `node` now holds its settled value, False to fall back to NumPy.
        """
        del quiet
        job = self.job
        with _ASYNC_LOCK:
            if job.released or job.capsule is None:
                return False
            job.released = True
            capsule = job.capsule
            job.capsule = None
            _async_inflight.pop(job.node_number, None)
            _async_depth.pop(job.node_number, None)
        started = time.perf_counter_ns()
        try:
            raised, faulted, dep_faulted, declined, committed, reduce_total = _fused.async_wait(capsule)
        finally:
            elapsed = time.perf_counter_ns() - started
            with _ASYNC_LOCK:
                ASYNC_STATS.waited_ns += elapsed
                job.release_guards()
                job.root_ref = None
        if declined:
            with _ASYNC_LOCK:
                ASYNC_STATS.declined_layout += 1
            STATS.declined += 1
            job.out = job.commit_base = job.result_array = job.target = None
            self.status, self.reason = STATUS_GIVEN_UP, REASON_LAYOUT
            return False
        if faulted:
            if dep_faulted:
                with _ASYNC_LOCK:
                    ASYNC_STATS.dep_faulted += 1
            else:
                with _ASYNC_LOCK:
                    ASYNC_STATS.discarded_fp += 1
                if raised & job.watched:
                    STATS.flagged += 1
                    _leave_to_numpy(node.origin)
            job.out = job.commit_base = job.result_array = job.target = None
            self.status, self.reason = STATUS_GIVEN_UP, REASON_EXCEPTION
            return False
        if job.result_kind in REDUCTIONS:
            count = _elements(job.shape)
            node.value = np.float64(reduce_total / count) if job.result_kind == Op.MEAN else np.float64(reduce_total)
        elif job.result_kind == Result.ARRAY:
            node.value = job.out
        else:
            old = node.args[0]
            effective_committed = bool(committed or job.direct_commit)
            if effective_committed and job.commit_base is not None:
                node.value = job.commit_base
                node.rep = _DENSE_REP
                node.operation = None
                node.args = ()
                node.kwargs = {}
                old.value = None
                graph._pending.discard(weakref.ref(node))
                evaluate.WRITES["in_place"] += 1
                self.detail = DETAIL_IN_PLACE
            else:
                if type(old) is not Node or old.operation is not None or old.failure is not None:
                    job.out = job.commit_base = job.result_array = job.target = None
                    self.status, self.reason = STATUS_GIVEN_UP, REASON_MISSING
                    return False
                value, part = _copy_for(job.target, old.value)
                assign_rows(part, job.out)
                node.value = value
                self.detail = DETAIL_COPIED
                if part.size != value.size:
                    evaluate.WRITES["copied"] += 1
        if node.operation is not None:
            graph.settle(node)
        self.status = STATUS_RAN
        with _ASYNC_LOCK:
            ASYNC_STATS.completed += 1
        for name in job.names:
            STATS.calls[name] = STATS.calls.get(name, 0) + 1
        STATS.fused_nodes += len(self.members)
        job.out = job.commit_base = job.result_array = job.target = None
        self.sources, self.members = (), ()
        return True


def _async_collect_local(root: Node) -> list[Node]:
    """Collect the pending local expression DAG rooted at `root`, stopping at boundaries.

    Caller must hold `_ASYNC_LOCK`.

    Args:
        root: Candidate closed-group root node.

    Returns:
        Pending nodes in descending node number (newest first).
    """
    found: dict[int, Node] = {root.number: root}
    stack: list[Node] = []
    if root.kind == rules.WRITE and type(root.operation) is array._Write:
        # Never walk into `root.args[0]` (the old array contents); only the RHS operands.
        for arg in root.args[1:]:
            if type(arg) is Node and arg.operation is not None and arg.number not in _async_inflight:
                stack.append(arg)
    else:
        for arg in root.args:
            if type(arg) is Node and arg.operation is not None and arg.number not in _async_inflight:
                stack.append(arg)
    while stack:
        node = stack.pop()
        num = node.number
        if num in found or num in _async_inflight:
            continue
        if operation_of(node) is None:
            continue
        found[num] = node
        for arg in node.args:
            if type(arg) is Node and arg.operation is not None and arg.number not in _async_inflight:
                stack.append(arg)
    return [found[n] for n in sorted(found, reverse=True)]


def _async_resolve_source(source: Any, deps: dict[int, Any]) -> tuple[Any, bool, bool]:
    """Resolve one group source to its array/float value, collecting dependency capsules and exposure.

    Caller must hold `_ASYNC_LOCK`.

    Args:
        source: Element of `_Group.sources`.
        deps: Map from dependency job node number to its C capsule; updated in place.

    Returns:
        `(resolved_value, ok, is_exposed)`. Returns `(None, False, False)` if a source is pending
        and not in-flight. `is_exposed` is True when the resolved array originates from an exposed
        node whose memory may be held outside the lazy layer.
    """
    kind = type(source)
    exposed = False
    if kind is Node:
        if source.operation is not None:
            dep_job = _async_inflight.get(source.number)
            if dep_job is not None and not dep_job.released and dep_job.capsule is not None and dep_job.result_array is not None:
                deps[dep_job.node_number] = dep_job.capsule
                return dep_job.result_array, True, False
            # Plain view node (e.g. `a[:-2, 1:-1]`) over a computed or in-flight base array (pure-Python mode).
            if (source.kind == rules.VIEW and source.operation is operator.getitem
                    and len(source.args) == 2 and not source.kwargs and type(source.args[0]) is Node):
                base_val, base_ok, base_exposed = _async_resolve_source(source.args[0], deps)
                if base_ok and type(base_val) is np.ndarray:
                    try:
                        view = operator.getitem(base_val, source.args[1])
                    except Exception:
                        return None, False, False
                    if type(view) is np.ndarray:
                        return view, True, base_exposed
            return None, False, False
        if source.failure is not None:
            return None, False, False
        val = source.value
        exposed = bool(source.exposed)
    elif kind is ViewOf:
        old = source.old
        if old.operation is not None:
            dep_job = _async_inflight.get(old.number)
            if dep_job is None or dep_job.released or dep_job.capsule is None or dep_job.result_array is None:
                return None, False, False
            deps[dep_job.node_number] = dep_job.capsule
            val = source.of(dep_job.result_array)
            exposed = False
        elif old.failure is not None:
            return None, False, False
        else:
            val = source.of(old.value)
            exposed = bool(old.exposed)
    else:
        val = source
    if type(val) is not np.ndarray or not val.ndim:
        val = float(val)
        exposed = False
    return val, True, exposed


def _async_check_commit(root: Node, group: _Group) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Check whether a `Result.STORE` async group may commit directly into a computed array.

    Args:
        root: The `Result.STORE` write node whose target operand is already computed.
        group: The planned `_Group`.

    Returns:
        `(commit_view, commit_base)` when exclusive ownership holds and no in-flight async
        job reads `commit_base`, otherwise `(None, None)`.
    """
    old = root.args[0]
    if type(old) is not Node or old.operation is not None or old.failure is not None or old.exposed or group.target is None:
        return None, None
    held = group._held(root)
    apart = group._apart(root)
    del old
    if not evaluate.reusable(root, held, apart):
        return None, None
    base = root.args[0].value
    if _has_async_reader(base):
        return None, None
    return group.target.of(base), base


def _reap_done_async_jobs() -> int:
    """Release guards, C kept refs, and committed temp buffers of finished jobs without blocking.

    Returns:
        Number of newly reaped finished jobs.
    """
    with _ASYNC_LOCK:
        if _fused is None or not _async_inflight:
            return 0
        reap = getattr(_fused, "async_reap_done", None)
        if reap is None:
            return 0
        reaped_count = 0
        for job in list(_async_inflight.values()):
            if job.reaped or job.released or job.capsule is None:
                continue
            done, committed, faulted, declined = reap(job.capsule)
            if not done:
                continue
            job.reaped = True
            effective_committed = bool((committed or job.direct_commit) and not faulted and not declined)
            job.reaped_committed = effective_committed
            job.release_guards()
            if faulted or declined or (job.result_kind == Result.STORE and effective_committed):
                job.out = None
            reaped_count += 1
        return reaped_count


def _async_audit_info() -> tuple[dict[int, int], dict[int, set[int]], int, set[int]]:
    """Report extra array references, view links, eager outputs, and committed stores held by async dispatch.

    Returns:
        `(extra_refs, extra_views, extra_boundary_bytes, skip_boundary_nodes)` containing only plain
        integers and sets of ints, so `graph.pending_memory_audit()` retains no array references.
    """
    with _ASYNC_LOCK:
        _reap_done_async_jobs()
        extra_refs: dict[int, int] = {}
        extra_views: dict[int, set[int]] = {}
        extra_boundary = 0
        skip_boundary_nodes: set[int] = set()

        def _record_array(obj: Any) -> None:
            """Record one exact ndarray slot or its `.base` view chain."""
            if type(obj) is not np.ndarray:
                return
            if isinstance(obj.base, np.ndarray):
                cur: Any = obj
                while type(cur) is np.ndarray and isinstance(cur.base, np.ndarray):
                    nxt = cur.base
                    nid = id(nxt)
                    views = extra_views.get(nid)
                    if views is None:
                        extra_views[nid] = {id(cur)}
                    else:
                        views.add(id(cur))
                    cur = nxt
            else:
                oid = id(obj)
                extra_refs[oid] = extra_refs.get(oid, 0) + 1

        def _record_obj(obj: Any) -> None:
            """Recursively record ndarray references inside tuples held by C capsules."""
            if type(obj) is np.ndarray:
                _record_array(obj)
            elif type(obj) is tuple:
                for item in obj:
                    _record_obj(item)

        for entry in _guarded_inputs.values():
            _record_array(entry[0])
        for entry in _async_read_bases.values():
            _record_array(entry[0])
        get_kept = getattr(_fused, "async_kept_refs", None) if _fused is not None else None
        for job in _async_inflight.values():
            for arr in job.guarded:
                _record_array(arr)
            for arr in job.read_bases:
                _record_array(arr)
            _record_array(job.out)
            _record_array(job.commit_base)
            _record_array(job.result_array)
            if get_kept is not None and job.capsule is not None:
                kept = get_kept(job.capsule)
                if kept is not None:
                    _record_obj(kept)
            if job.result_kind == Result.ARRAY and job.out is not None and job.out.nbytes >= graph.WATERMARK_MIN_BYTES:
                extra_boundary += job.out.nbytes
            if job.result_kind == Result.STORE and job.reaped_committed:
                skip_boundary_nodes.add(job.node_number)
        entry = job = arr = kept = None
        return extra_refs, extra_views, extra_boundary, skip_boundary_nodes


def _try_submit_async(root: Node) -> bool:
    """Attempt to plan and enqueue a single provably closed expression rooted at `root`.

    Args:
        root: Candidate closed-group root node.

    Returns:
        True when a background job was enqueued for `root`.
    """
    with _ASYNC_LOCK:
        if _fused is None or root.number in _async_inflight or root.origin in _flagged:
            return False
        _reap_done_async_jobs()
        if len(_async_inflight) >= ASYNC_MAX_RETAINED:
            return False
        active_count = sum(1 for item in _async_inflight.values() if not item.reaped)
        if active_count >= ASYNC_MAX_INFLIGHT:
            return False
        local_todo = _async_collect_local(root)
        if not local_todo:
            return False
        # For a direct expression under `np.sum(expr)` or `u[sl] = expr`, the caller's stack holds temporary
        # references to the direct child node while this hook runs. Relax `held` for that direct child only
        # during background planning; `_plan_nodes` re-checks real `held` and `readers` at gather time before
        # absorbing any inner node.
        unread: dict[int, int] = {}
        uses = count_uses(local_todo, unread)
        held = held_among(local_todo, uses, unread)
        direct_num: int | None = None
        if root.kind == rules.REDUCTION and len(root.args) == 1 and type(root.args[0]) is Node:
            direct_num = root.args[0].number
        elif (root.kind == rules.WRITE and type(root.operation) is array._Write
              and type(root.operation.perform) is array._Assign and len(root.args) == 2
              and type(root.args[1]) is Node):
            direct_num = root.args[1].number
        if direct_num is not None and uses.get(direct_num) == 1:
            held.discard(direct_num)
        finder = _Finder(local_todo, _async_min_elements, held=held)
        expr = finder.expression(root)
        if expr is None:
            return False
        tmp_plan = Plan()
        _plan_expression(expr, tmp_plan, several=False, dry_run=True)
        group = tmp_plan.groups.get(root.number)
        if group is None:
            return False
        # Only submit whole single-program or single-reduction groups (never partial sub-expressions).
        if group.result not in REDUCTIONS and group.result != Result.STORE and not group.steps:
            return False
        deps: dict[int, Any] = {}
        resolved: list[Any] = []
        exposed_operands: list[np.ndarray] = []
        for source in group.sources:
            val, ok, is_exposed = _async_resolve_source(source, deps)
            if not ok:
                return False
            resolved.append(val)
            if is_exposed and type(val) is np.ndarray:
                exposed_operands.append(val)
        operands = tuple(resolved)
        stepped, filled = _copies(operands, group.shape) if group.steps else (0, 0)
        operations = len(group.members) + (0 if group.result == Result.STORE else 1)
        if stepped and (operations <= stepped if not filled else operations < OPERATIONS_A_COPY * (stepped + filled)):
            return False
        dep_tuple = tuple(deps.values()) if deps else None
        guarded: tuple[np.ndarray, ...] = ()
        read_bases: tuple[np.ndarray, ...] = ()
        out: np.ndarray | None = None
        commit_view: np.ndarray | None = None
        commit_base: np.ndarray | None = None
        direct_commit = False
        capsule: Any = None
        if group.kernel is not None:
            guarded = _guard_inputs(exposed_operands)
            read_bases = _track_async_readers(operands)
            capsule = _fused.async_submit_reduce(group.kernel.index, operands, group.watched & group.can_raise, dep_tuple)
        elif group.result in REDUCTIONS:
            guarded = _guard_inputs(exposed_operands)
            read_bases = _track_async_readers(operands)
            capsule = _fused.async_submit_reduce_program(group.steps, group.arrays, operands, BLOCK_ELEMENTS,
                                                         group.watched & group.can_raise, dep_tuple)
        elif group.result == Result.STORE:
            if type(root.args[0]) is not Node or root.args[0].failure is not None:
                return False
            if root.args[0].operation is None:
                target_shape = group.target.of(root.args[0].value).shape
                commit_view, commit_base = _async_check_commit(root, group)
            else:
                old = root.args[0]
                old_job = _async_inflight.get(old.number)
                if old_job is None or old_job.released or old_job.capsule is None or old_job.result_array is None:
                    return False
                target_shape = group.target.of(old_job.result_array).shape
                deps[old_job.node_number] = old_job.capsule
                commit_view, commit_base = None, None
                # For safe chained `Result.STORE`, commit into `old_job.result_array` only when `old_job`
                # already exclusively owns it and nothing outside `root`/`group` refers to `old`.
                old_exposed = old.exposed
                del old
                if (not old_exposed and (old_job.result_kind == Result.ARRAY or old_job.commit_base is not None)):
                    old_held = group._held(root)
                    old_nodes, _ = evaluate._old_contents(root)
                    if old_nodes - old_held <= evaluate._ALONE[0] and not _has_async_reader(old_job.result_array):
                        commit_base = old_job.result_array
                        commit_view = group.target.of(commit_base)
            dep_tuple = tuple(deps.values()) if deps else None
            watched = group.watched & group.can_raise
            guard_list = [op for op in exposed_operands if not _shares_base(op, commit_base)]
            read_list = [op for op in operands if type(op) is np.ndarray and not _shares_base(op, commit_base)]
            guarded = _guard_inputs(guard_list, exclude=commit_base)
            read_bases = _track_async_readers(read_list, exclude=commit_base)
            if (commit_view is not None and commit_base is not None and watched == 0
                    and commit_view.flags.writeable
                    and not any(_shares_base(op, commit_base) for op in operands)):
                capsule = _fused.async_submit_program(group.compiled, operands, commit_view, BLOCK_ELEMENTS, 0, dep_tuple)
                if capsule is not None:
                    out = commit_view
                    direct_commit = True
            if capsule is None:
                like = _out_of_order(operands, target_shape)
                out = np.empty_like(like) if like is not None else np.empty(target_shape)
                if commit_view is not None and commit_base is not None:
                    capsule = _fused.async_submit_program(group.compiled, operands, out, BLOCK_ELEMENTS,
                                                          watched, dep_tuple, commit_view, commit_base)
                else:
                    capsule = _fused.async_submit_program(group.compiled, operands, out, BLOCK_ELEMENTS,
                                                          watched, dep_tuple)
            if (capsule is not None and not direct_commit and commit_base is not None
                    and hasattr(_fused, "async_has_commit") and not _fused.async_has_commit(capsule)):
                commit_base = None
        else:
            like = _out_of_order(operands, group.shape)
            out = np.empty_like(like) if like is not None else np.empty(group.shape)
            guarded = _guard_inputs(exposed_operands)
            read_bases = _track_async_readers(operands)
            capsule = _fused.async_submit_program(group.compiled, operands, out, BLOCK_ELEMENTS,
                                                  group.watched & group.can_raise, dep_tuple)
        if capsule is None:
            _release_guards(guarded)
            _release_async_readers(read_bases)
            ASYNC_STATS.declined_layout += 1
            return False
        inner_numbers = frozenset(m.number for m in group.members)
        job = _AsyncJob(root.number, capsule, group.result, out, commit_base, group.target,
                        group.watched & group.can_raise, tuple(group.names), inner_numbers, group.shape,
                        guarded, read_bases, root, direct_commit=direct_commit)
        _async_inflight[root.number] = job
        if group.result == Result.ARRAY and out is not None:
            graph.note_extra_boundary_bytes(out.nbytes)
        ASYNC_STATS.submitted += 1
        if deps:
            ASYNC_STATS.chained += 1
        return True


def _on_deferred(node: Node) -> None:
    """Detect provably closed fused groups as nodes are appended to the graph (issue 590).

    Args:
        node: Newly created pending node (already attached to its cell for writes).
    """
    if not _async_enabled or getattr(_async_local, "in_hook", False) or graph.observer is not None:
        return
    if _fused is None:
        return
    if node.rep != RepKind.DENSE or any(type(arg) is Node and arg.rep != RepKind.DENSE for arg in node.args):
        return
    _async_local.in_hook = True
    try:
        with _ASYNC_LOCK:
            if not _async_enabled or _fused is None:
                return
            _reap_done_async_jobs()
            if len(_async_inflight) >= ASYNC_MAX_RETAINED:
                return
            active_count = sum(1 for item in _async_inflight.values() if not item.reaped)
            if active_count >= ASYNC_MAX_INFLIGHT:
                return
            kind = node.kind
            op = operation_of(node)
            if op is not None:
                if len(_async_depth) > ASYNC_DEPTH_LIMIT:
                    _async_depth.clear()
                max_arg_depth = 0
                depth_cut_candidates: list[Node] = []
                for arg in node.args:
                    if type(arg) is Node and arg.operation is not None and arg.number not in _async_inflight:
                        d = _async_depth.get(arg.number, 0)
                        if d >= MOST_DEPTH:
                            depth_cut_candidates.append(arg)
                        elif d > max_arg_depth:
                            max_arg_depth = d
                for cand in depth_cut_candidates:
                    if (cand.dtype == FLOAT64 and graph.is_known(cand.shape)
                            and _elements(cand.shape) >= _async_min_elements):
                        _try_submit_async(cand)
                _async_depth[node.number] = max_arg_depth + 1
                return
            # Boundary 3: completed `Result.STORE` write (partial slice or `_Assign`).
            if (kind == rules.WRITE and type(node.operation) is array._Write
                    and (bool(node.operation.steps) or type(node.operation.perform) is array._Assign)):
                if (node.dtype == FLOAT64 and graph.is_known(node.shape)
                        and _elements(node.shape) >= _async_min_elements):
                    _try_submit_async(node)
                return
            # Boundary 2: full scalar reduction (`sum` or `mean` over a float64 expression).
            if (kind == rules.REDUCTION and node.name in REDUCTIONS and len(node.args) == 1
                    and not node.kwargs and node.dtype == FLOAT64):
                arg = node.args[0]
                if (type(arg) is Node and arg.operation is not None and arg.number not in _async_inflight
                        and graph.is_known(arg.shape) and _elements(arg.shape) >= _async_min_elements):
                    if not _try_submit_async(node):
                        _try_submit_async(arg)
                return
            # Boundary 1: non-fusable op (e.g. exp, tanh, log, axis reduction, matmul).
            if kind not in (rules.VIEW, rules.WRITE):
                seen: set[int] = set()
                for arg in node.args:
                    if (type(arg) is Node and arg.number not in seen and arg.operation is not None
                            and arg.number not in _async_inflight and arg.dtype == FLOAT64
                            and operation_of(arg) is not None and graph.is_known(arg.shape)
                            and _elements(arg.shape) >= _async_min_elements):
                        seen.add(arg.number)
                        _try_submit_async(arg)
    finally:
        _async_local.in_hook = False


def _async_cancel_all() -> None:
    """Drain the async worker, settle committed in-place stores, restore guards, and clear bookkeeping."""
    global _async_enabled
    with _ASYNC_LOCK:
        _async_enabled = False
        graph.on_deferred = None
        graph.async_audit_hook = None
        evaluate.before_write = None
        evaluate.before_expose = None
        evaluate.before_view_compute = None
        evaluate.has_async_reader = None
    if _fused is not None and hasattr(_fused, "async_drain"):
        _fused.async_drain()
    with _ASYNC_LOCK:
        jobs = list(_async_inflight.values())
        _async_inflight.clear()
        _async_depth.clear()
    for job in sorted(jobs, key=lambda item: item.node_number):
        with _ASYNC_LOCK:
            already_released = job.released
            capsule = job.capsule
            job.released = True
            job.capsule = None
        if (not already_released and capsule is not None and job.result_kind == Result.STORE
                and job.commit_base is not None and _fused is not None and hasattr(_fused, "async_wait")):
            _raised, faulted, _dep_faulted, declined, committed, _total = _fused.async_wait(capsule)
            effective_committed = bool(committed or job.direct_commit)
            if effective_committed and not faulted and not declined:
                root = job.root_ref() if job.root_ref is not None else None
                if root is not None and root.pending:
                    old = root.args[0]
                    root.value = job.commit_base
                    root.rep = _DENSE_REP
                    root.operation = None
                    root.args = ()
                    root.kwargs = {}
                    if type(old) is Node:
                        old.value = None
                    graph._pending.discard(weakref.ref(root))
                root = old = None
        job.release_guards()
        with _ASYNC_LOCK:
            job.out = None
            job.commit_base = None
            job.result_array = None
            job.target = None
            job.root_ref = None
    with _ASYNC_LOCK:
        for arr, _ in list(_guarded_inputs.values()):
            if _fused is not None and hasattr(_fused, "async_set_writeable"):
                _fused.async_set_writeable(arr, True)
        _guarded_inputs.clear()
        _async_read_bases.clear()


def _resolve_async_dispatch(async_dispatch: bool | None) -> bool:
    """Resolve an explicit `async_dispatch` flag or the `HOTKERNELS_ASYNC` environment variable.

    Args:
        async_dispatch: Explicit bool, or None to consult `HOTKERNELS_ASYNC`.

    Returns:
        True when async background dispatch should be enabled.
    """
    if async_dispatch is not None:
        return bool(async_dispatch)
    raw = os.environ.get(ASYNC_ENV, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def set_async_dispatch(enabled: bool, min_elements: int | None = None) -> bool:
    """Enable or disable opt-in async background dispatch of closed fused groups.

    Args:
        enabled: True to attach `_on_deferred` and submit closed groups to the worker.
        min_elements: Optional minimum output element count (`>= 1`).

    Returns:
        True when async dispatch is active after the call.
    """
    global _async_enabled, _async_min_elements
    if min_elements is not None:
        if min_elements < 1:
            raise ValueError(f"min_elements must be >= 1, got {min_elements}")
        _async_min_elements = int(min_elements)
    if not enabled:
        _async_cancel_all()
        return False
    if _fused is None or not hasattr(_fused, "async_submit_program"):
        return False
    with _ASYNC_LOCK:
        _async_enabled = True
        graph.on_deferred = _on_deferred
        graph.async_audit_hook = _async_audit_info
        evaluate.before_write = _wait_before_write
        evaluate.before_expose = _wait_before_expose
        evaluate.before_view_compute = _before_view_compute
        evaluate.has_async_reader = _has_async_reader
    return True


def get_async_dispatch() -> bool:
    """Return whether opt-in async background dispatch is currently enabled."""
    return _async_enabled


def async_sync() -> None:
    """Wait for all queued and running async jobs to finish and restore input writeability."""
    if _fused is None or not hasattr(_fused, "async_drain"):
        return
    _fused.async_drain()
    _reap_done_async_jobs()
    with _ASYNC_LOCK:
        for job in list(_async_inflight.values()):
            if job.capsule is not None and _fused.async_is_done(job.capsule):
                job.release_guards()


def async_stats() -> AsyncStats:
    """Return the process-wide `AsyncStats` counters."""
    return ASYNC_STATS


def reset_async_stats() -> None:
    """Reset the process-wide `AsyncStats` counters."""
    with _ASYNC_LOCK:
        ASYNC_STATS.reset()


def enable(install: bool = True, inexact: bool | None = None, pool: bool | None = None,
           pool_bytes: int | None = None, threads: int | None = None,
           async_dispatch: bool | None = None, async_min_elements: int | None = None,
           memory_watermark: int | None = None, bitmasks: bool | None = None,
           symbolic: bool | None = None, compressed_ops: bool | None = None) -> bool:
    """Have computations planned for fusion from now on, with the package's own kernels installed as well.

    Args:
        install: Whether to have `hotkernels.install()` in effect too,
            which is how the layer is meant to be run. False for a tool
            that sees to the installation itself, or that measures the
            layer without it.
        inexact: When True, enable clean-room SIMD inexact math steps in `_fused`
            and forward `inexact=True` to `hotkernels.install()`. When None,
            inherit the current `hotkernels.install(inexact=...)` state (default False).
        pool: Whether to install the capped mmap buffer pool for large
            array allocations (>= 256 KiB). None uses `POOL`.
        pool_bytes: Maximum bytes the buffer pool may retain. None uses
            `POOL_CAP_BYTES`; 0 disables the pool.
        threads: Worker thread count for data-parallel fused execution at
            gather time (`1` = single-threaded, `0` = auto bounded by
            `AUTO_MAX_THREADS` and BLAS/OpenMP env vars). None consults
            `HOTKERNELS_THREADS` and otherwise defaults to `DEFAULT_THREADS`.
        async_dispatch: Whether to dispatch provably closed fused groups to a
            background worker thread while building the graph (issue 590).
            Defaults to False (or `HOTKERNELS_ASYNC=1` when None).
        async_min_elements: Minimum element count for async background dispatch.
            None uses `DEFAULT_ASYNC_MIN_ELEMENTS`.
        memory_watermark: Override `graph.MEMORY_WATERMARK` while fusion is
            enabled (`0` disables watermark flushing). None leaves the current
            watermark unchanged.
        bitmasks: Whether to enable 1-bit packed boolean mask intermediates
            and SIMD kernels (issue 594). None uses `BITMASKS`.
        symbolic: Whether to enable zero-byte / small-descriptor symbolic
            array representations (issue 595). None uses `SYMBOLIC`.
        compressed_ops: Whether to enable Dictionary and RLE compressed
            execution (issue 596). None uses `COMPRESSED_OPS`.

    Returns:
        True when the fused kernels are built and in use. False when the
        module that calls them is not built (`python -m
        prototypes.lazy.build_fused`): nothing changes then.
    """
    global _saved_watermark, _bitmasks_enabled, _symbolic_enabled, _compressed_ops_enabled, _inexact_enabled
    if not ensure_library():
        if install and environment.unsupported_reason() is not None:
            try:
                import hotkernels
                hotkernels._fuse_record_unsupported()
            except ImportError:
                pass
        return False
    use_inexact = _package_inexact() if inexact is None else bool(inexact)
    _inexact_enabled = use_inexact
    if hasattr(_fused, "set_inexact"):
        _fused.set_inexact(use_inexact)
    core = _reading_core()
    if core is not None and hasattr(core, "set_inexact"):
        core.set_inexact(use_inexact)
    evaluate.planner = plan
    array.assign_rows = assign_rows
    waits = _WAITS_INEXACT if use_inexact else _WAITS
    array.at_once_below(AT_ONCE_BELOW, waits[0], FUSIBLE_DTYPES, waits[1])
    array.call_loops(array.BY_LOOP if CALL_LOOPS else None)
    array.quick_numbers(QUICK_NUMBERS, BARE_NUMBERS)
    array.bare_arrays(BARE_ARRAYS)
    use_bitmasks = BITMASKS if bitmasks is None else bool(bitmasks)
    has_bm = hasattr(_fused, "bitmask_pack") and hasattr(_fused, "bitmask_unpack")
    if use_bitmasks and has_bm:
        _bitmasks_enabled = True
        compressed.set_kernels(_fused.bitmask_pack, _fused.bitmask_unpack)
        array.set_bitmasks(True, _BM_WAITS, BOOLEAN, _BM_DEFER_DTYPES)
    else:
        _bitmasks_enabled = False
        compressed.set_kernels(None, None)
        array.set_bitmasks(False)
    use_symbolic = SYMBOLIC if symbolic is None else bool(symbolic)
    _symbolic_enabled = use_symbolic
    namespace.set_symbolic(use_symbolic, SYMBOLIC_MIN_BYTES)
    use_comp = COMPRESSED_OPS if compressed_ops is None else bool(compressed_ops)
    _compressed_ops_enabled = use_comp
    if use_comp and hasattr(_fused, "dict_materialize"):
        compressed.set_dict_rle_kernels(
            _fused.dict_materialize, _fused.dict_bincount,
            _fused.rle_materialize, _fused.rle_cumsum_materialize,
        )
        compressed.set_probe_kernels(_fused.prefix_probe_dict, _fused.prefix_probe_rle)
        if hasattr(_fused, "bitpacked_encode"):
            compressed.set_bitpacked_kernels(
                _fused.bitpacked_encode, _fused.bitpacked_decode, _fused.bitpacked_probe_bits,
            )
        else:
            compressed.set_bitpacked_kernels(None, None, None)
        if hasattr(_fused, "decimal_encode"):
            compressed.set_decimal_kernels(
                _fused.decimal_encode, _fused.decimal_decode, _fused.decimal_probe_bits,
            )
        else:
            compressed.set_decimal_kernels(None, None, None)
    else:
        compressed.set_dict_rle_kernels(None, None, None, None)
        compressed.set_probe_kernels(None, None)
        compressed.set_bitpacked_kernels(None, None, None)
        compressed.set_decimal_kernels(None, None, None)
    if _bitmasks_enabled or _symbolic_enabled or _compressed_ops_enabled:
        evaluate.compressed_eval = _eval_compressed_node
    else:
        evaluate.compressed_eval = None
    use_pool = POOL if pool is None else pool
    cap = POOL_CAP_BYTES if pool_bytes is None else pool_bytes
    if use_pool and cap > 0:
        _fused.pool_enable(cap)
    else:
        _fused.pool_disable(False)
    if memory_watermark is not None:
        if _saved_watermark is None:
            _saved_watermark = graph.MEMORY_WATERMARK
        graph.MEMORY_WATERMARK = memory_watermark
    resolved_threads = _resolve_threads(threads)
    if hasattr(_fused, "set_threads"):
        _fused.set_threads(resolved_threads)
    if async_min_elements is not None:
        set_async_dispatch(_resolve_async_dispatch(async_dispatch), min_elements=async_min_elements)
    else:
        set_async_dispatch(_resolve_async_dispatch(async_dispatch))
    if install:
        _install_package(inexact=use_inexact, threads=threads)
    return True


def disable(keep_pool: bool = False) -> None:
    """Have every node computed by its own call again, and every operation written as a node.

    The package's kernels are taken out again if `enable()` installed them and
    the program did not install or change the installation itself afterward.

    Args:
        keep_pool: When False (default), drain every cached block from the
            buffer pool and stop caching freed arrays. When True, restore
            NumPy's previous data allocator for subsequent calls while keeping
            cached blocks warm for the next `enable()` (used by timing tools
            that alternate between NumPy and fused rounds of one program).
    """
    global _package_owner_gen, _package_installed_here, _package_prev_config
    global _saved_watermark, _async_min_elements, _bitmasks_enabled, _symbolic_enabled, _compressed_ops_enabled, _inexact_enabled
    _async_cancel_all()
    _async_min_elements = DEFAULT_ASYNC_MIN_ELEMENTS
    _bitmasks_enabled = False
    _symbolic_enabled = False
    _compressed_ops_enabled = False
    _inexact_enabled = False
    core = array._core
    if core is not None and hasattr(core, "set_inexact"):
        core.set_inexact(False)
    namespace.set_symbolic(False)
    compressed.set_kernels(None, None)
    compressed.set_dict_rle_kernels(None, None, None, None)
    compressed.set_probe_kernels(None, None)
    compressed.set_bitpacked_kernels(None, None, None)
    compressed.set_decimal_kernels(None, None, None)
    array.set_bitmasks(False)
    evaluate.compressed_eval = None
    if _saved_watermark is not None:
        graph.MEMORY_WATERMARK = _saved_watermark
        _saved_watermark = None
    if _fused is not None:
        _fused.pool_disable(keep_pool)
        if hasattr(_fused, "set_threads"):
            _fused.set_threads(DEFAULT_THREADS)
        if hasattr(_fused, "set_inexact"):
            _fused.set_inexact(_package_inexact())
    evaluate.planner = None
    array.assign_rows = None
    array.at_once_below(0)
    array.call_loops(None)
    array.quick_numbers(False)
    array.bare_arrays(False)
    if _package_owner_gen is not None:
        owner_gen = _package_owner_gen
        installed_here = _package_installed_here
        prev_config = _package_prev_config
        _package_owner_gen = None
        _package_installed_here = False
        _package_prev_config = None
        import hotkernels
        hotkernels._fuse_release_install(owner_gen, installed_here, prev_config)


def clear_pool() -> None:
    """Unmap every cached block in the buffer pool immediately.

    If fusion is currently disabled (after `disable(keep_pool=True)`), this
    also stops caching newly freed arrays.
    """
    if _fused is not None:
        _fused.pool_clear()


def pool_stats() -> dict[str, int | bool]:
    """Return buffer pool hit, miss, eviction and residency counters.

    Returns:
        Mapping with `hits`, `misses`, `returned`, `evicted`, `cached_bytes`,
        `cached_blocks`, `peak_bytes`, `live_blocks`, `cap_bytes`, `active`,
        and `caching`. Zeroed when `_fused` has not been loaded.
    """
    if _fused is None:
        return {
            "hits": 0, "misses": 0, "returned": 0, "evicted": 0,
            "cached_bytes": 0, "cached_blocks": 0, "peak_bytes": 0, "live_blocks": 0,
            "cap_bytes": 0, "active": False, "caching": False,
        }
    return _fused.pool_stats()


def reset_pool_stats() -> None:
    """Reset the buffer pool's cumulative hit, miss, return and eviction counters."""
    if _fused is not None:
        _fused.pool_reset_stats()


def is_enabled() -> bool:
    """Say whether computations are planned for fusion."""
    return evaluate.planner is plan
