"""The laws fusion computes by, and the equations it must not: one record each, with what holds it to NumPy.

    uv run python -m prototypes.lazy.laws    # the laws, and which hold on this machine

Every time the layer computes an expression with a kernel it relies on an
equation: what the program wrote has the bits of what the kernel computes.
A `Law` is one such equation with a name, its two sides as NumPy
expressions, the condition it holds under, the architectures it holds on
and the limits that say when applying it pays. An equation that is false is
a record too (`REJECTED`), with operands on which its sides differ.

Three kinds of law are applied:

- A reading law says that a call the program wrote is one operation of a
  pattern: `x ** 2` is one multiplication.
- A matching law says that two trees are one pattern: the operands of a sum
  may be in either order.
- A fusion law says that a result need not be written to memory. Both of its
  sides are the same NumPy expression, so it has programs in place of sides:
  some that the layer fuses, and some for each way its condition fails.

`fuse.py` builds its tables `SCALED`, `SQUARE_EXPONENTS`, `IN_PLACE`,
`COMMUTATIVE` and `WHOLE_SCALARS` from these records (`mapping`, `members`),
so nothing is in one of them without a law. `tests/test_lazy_laws.py` holds
every record to NumPy the same way. This module imports nothing of the
layer: a record says what is true of NumPy, and the layer is held to it.

The design is docs/lazy-laws-design.md.
"""
from __future__ import annotations

import logging
import operator
import platform
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

log = logging.getLogger(__name__)

# The kinds of record: three kinds of law the layer applies, and an equation it must not.
READING, MATCHING, FUSION, REJECTED = "reading", "matching", "fusion", "rejected"
# The kinds the layer applies.
APPLIED = (READING, MATCHING, FUSION)

# The architectures the kernels exist for, by the names this module gives them.
ARM64, X86_64 = "arm64", "x86_64"
# What `platform.machine()` calls each of them, in lower case.
_MACHINES = {"arm64": ARM64, "aarch64": ARM64, "x86_64": X86_64, "amd64": X86_64}
# A law that holds wherever there are kernels.
BOTH = frozenset({ARM64, X86_64})

# The tables of `fuse.py` that are built from the records.
SCALED, SQUARE_EXPONENTS, IN_PLACE, COMMUTATIVE, WHOLE_SCALARS = (
    "SCALED", "SQUARE_EXPONENTS", "IN_PLACE", "COMMUTATIVE", "WHOLE_SCALARS")
TABLES = (SCALED, SQUARE_EXPONENTS, IN_PLACE, COMMUTATIVE, WHOLE_SCALARS)

# The constants NumPy's loops for `np.radians` and `np.degrees` multiply by. Its loops are `npy_deg2rad`,
# `x * (NPY_PI / 180.0)`, and `npy_rad2deg`, `x * (180.0 / NPY_PI)`, each constant folded in double by the
# compiler; `np.pi / 180.0` is that same division of the same two doubles (issue 315).
RADIANS, DEGREES = np.pi / 180.0, 180.0 / np.pi

# The NaN this processor's invalid operations give: `np.nan`'s bits on ARM64, the same with the sign set on
# x86-64. Every NaN of a law's operands has these bits, as every fused kernel's spec arranges (`one_nan`): of two
# NaNs of different bits an operation returns its first operand's, and which operand is first in NumPy's loop is
# its compiler's choice.
with np.errstate(invalid="ignore"):
    DEFAULT_NAN = float(np.float64(np.inf) - np.float64(np.inf))

# NumPy's scalar types that hold whole numbers: `np.bool_` and one for each integer type of C. They are listed
# and not asked for by `isinstance(x, np.integer)`: `np.timedelta64` is an `np.signedinteger` too, and no number.
_WHOLE_TYPES = (np.bool_,) + tuple(dict.fromkeys(np.dtype(code).type for code in np.typecodes["AllInteger"]))

# The lengths a fusion law's program is run at when its arrays have one dimension: either side of a kernel's
# step of eight elements and of a program's block of 4,096, and a length of several blocks with elements left
# over.
AROUND_STEPS = (1, 7, 8, 9, 64, 4095, 4096, 4097, 9000)
# The same from 64 elements, for a program of several kernels: on fewer than `fuse.SHORT_ROW` elements every step
# would be a call for a handful of them, and the module leaves such a program to NumPy.
AROUND_BLOCKS = tuple(length for length in AROUND_STEPS if length >= 64)
# How many elements a slice `[1:-1]` leaves out, so that what is stored into one has the lengths above.
ENDS = 2
# Shorter and longer rows than the 16 and 32 elements below which the module walks rows in other ways.
GRID = (30, 40)
# A grid with a last axis as long as a vertical axis of the corpus's ocean routines, and that axis alone.
DEEP_GRID, DEPTH = (9, 12, 26), (26,)
# Rows a sum along the last axis adds from left to right, and the shortest it adds pairwise.
SHORT_ROWS, PAIRWISE_ROW = (2, 3, 4, 5, 6, 7), 8
# How many rows the arrays of a sum along the last axis have.
ROWS = 40
# Rows long enough that one operation on them is NumPy's call: `fuse.SHORT_ROW` is 16.
LONG_ROW = (5, 20)

# Where this package keeps its templates, and the template of this module's listing.
TEMPLATES = Path(__file__).resolve().parent / "templates"
LISTING_TEMPLATE = "laws.txt.j2"


class BadLaw(ValueError):
    """A record that says too little to be checked, or the same thing as another."""


@dataclass(frozen=True)
class Program:
    """One program of a fusion law: lines the layer fuses, or lines in which the law's condition fails."""

    # What the program shows, in a few words: "an intermediate read twice".
    name: str
    # The lines, as a function of arrays and then numbers. It gives one result or a tuple of them, and is run on
    # `ndarray`s for NumPy's answer and on lazy arrays for the layer's. It may write into its arrays.
    run: Callable[..., Any]
    # How many arrays it takes, and how many numbers after them.
    arrays: int
    numbers: int
    # The shapes it is run at: each entry has one shape for each array. Empty for arrays of one dimension, which
    # are run at every length of `AROUND_STEPS`.
    shapes: tuple[tuple[tuple[int, ...], ...], ...]
    # Whether the layer computes it with kernels. False for a program in which the law's condition fails, which
    # the layer leaves to NumPy's calls.
    fused: bool


@dataclass(frozen=True)
class Law:
    """One equation the layer computes by, or one it must not: what a program writes, and what is computed for it."""

    # The law's name, as tests, listings and the documentation give it.
    name: str
    # READING, MATCHING or FUSION for a law the layer applies; REJECTED for an equation it must not.
    kind: str
    # The law in one line, for the listing.
    statement: str
    # What has to be true of the operands, in words.
    condition: str
    # The architectures the law holds on, by this module's names for them. Empty for a rejected equation.
    holds_on: frozenset[str] = BOTH
    # The left side as a program writes it, a function of arrays and then numbers, run on the real NumPy and on
    # lazy arrays. None for a fusion law, whose sides are one expression.
    written: Callable[..., Any] | None = None
    # The right side in the same terms: the operations the layer computes for it.
    computed: Callable[..., Any] | None = None
    # How many arrays the two sides take, and how many numbers after them.
    arrays: int = 0
    numbers: int = 0
    # The table of `fuse.py` this law gives entries to, and the entries as (key, value); None and empty for a
    # law the readers apply by other code. A table that is a set of keys has None for every value.
    table: str | None = None
    entries: tuple[tuple[Any, Any], ...] = ()
    # The names of the constants of `fuse.py` that say when applying the law pays.
    limits: tuple[str, ...] = ()
    # Why the law needs no limit, where it has none.
    unlimited: str = ""
    # Operands on which the two sides differ, arrays as tuples of floats and then numbers: for a rejected
    # equation, and for a law that holds on one architecture, where it is what shows on the other.
    counterexample: tuple[Any, ...] | None = None
    # The programs of a fusion law.
    programs: tuple[Program, ...] = ()


# The names of the reading laws the readers apply by code of their own, with no table: `fuse.laws_of` names a
# node by them.
SQUARE_PRODUCT, OUT_WRITE, WHOLE_NUMBER = "square-product", "out-write", "whole-number"

# Why a reading or a matching law has no limit: nothing is computed that NumPy would not compute.
SAME_INSTRUCTION = "the instruction NumPy's loop executes, in the pass NumPy makes"


def _multiply_add(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute `a * b + c` rounded once, as a fused multiply-add instruction does.

    Args:
        a, b, c: Arrays of finite float64 values, of one length.

    Returns:
        The exact value of each `a * b + c`, rounded to the nearest float64: `Fraction` holds a float exactly
        and `float` of one rounds correctly.
    """
    return np.array([float(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))) for x, y, z in zip(a, b, c)])


def _read_twice(a: Any, b: Any, s: float) -> tuple[Any, Any]:
    """Write a product that two sums read.

    Args:
        a, b: Arrays of one shape.
        s: A number.

    Returns:
        The two sums. The product has to exist for the second, so neither is computed past it.
    """
    product = s * b
    return a + product, a - product


def _held(a: Any, b: Any, s: float) -> tuple[Any, Any]:
    """Write a product the program keeps, and a sum that reads it.

    Args:
        a, b: Arrays of one shape.
        s: A number.

    Returns:
        The sum and the product.
    """
    product = s * b
    return a + product, product


def _store(u: Any, a: Any, b: Any, s: float) -> Any:
    """Assign an expression to part of an array.

    Args:
        u: The array written into.
        a, b: Arrays of its shape.
        s: A number.

    Returns:
        `u`, after the write.
    """
    u[1:-1] = a[1:-1] + s * b[1:-1]
    return u


def _store_shifted(u: Any, a: Any, s: float) -> Any:
    """Assign to part of an array an expression that reads the elements one place before it.

    Args:
        u: The array written into.
        a: An array of its shape.
        s: A number.

    Returns:
        `u`, after the write. The part written overlaps the part read without being it, which no kernel may be
        asked for in one array. The layer has a kernel compute it all the same, into other memory than it reads,
        and the result is NumPy's.
    """
    u[1:] = u[:-1] * s + a[1:]
    return u


def _stencil(u: Any) -> Any:
    """Write the five-point stencil of a grid's interior.

    Args:
        u: An array of two dimensions.

    Returns:
        The stencil: an expression on five slices, each a run for every row.
    """
    return 4.0 * u[1:-1, 1:-1] - (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2])


def _in_place(apply: Callable[[Any, Any], Any]) -> Callable[[Any, Any, float], Any]:
    """Write an in-place operator applied to an array and a product.

    Args:
        apply: The operator as a function, `operator.iadd` for `+=`.

    Returns:
        The lines `x op= s * y` as a function of `x`, `y` and `s`, giving `x`.
    """
    return lambda x, y, s: apply(x, s * y)


LAWS: tuple[Law, ...] = (
    # ---- How a node is read. ----
    Law(name="square", kind=READING,
        statement="x ** 2 is one multiplication",
        condition="float64; the exponent a Python or a whole NumPy number",
        written=lambda x, y: x ** 2 + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        table=SQUARE_EXPONENTS, entries=((2, None),), unlimited=SAME_INSTRUCTION),
    Law(name="square-float", kind=READING,
        statement="x ** 2.0 is one multiplication",
        condition="float64",
        written=lambda x, y: x ** 2.0 + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        table=SQUARE_EXPONENTS, entries=((2.0, None),), unlimited=SAME_INSTRUCTION),
    Law(name=SQUARE_PRODUCT, kind=READING,
        statement="x * x is the square of x",
        condition="float64; both operands the same array",
        written=lambda x, y: x * x + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        unlimited=SAME_INSTRUCTION),
    Law(name="scale-radians", kind=READING,
        statement="np.radians(x) is x * (pi / 180)",
        condition="float64",
        written=lambda x, y: np.radians(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
        table=SCALED, entries=((np.radians, RADIANS),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-deg2rad", kind=READING,
        statement="np.deg2rad(x) is x * (pi / 180)",
        condition="float64",
        written=lambda x, y: np.deg2rad(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
        table=SCALED, entries=((np.deg2rad, RADIANS),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-degrees", kind=READING,
        statement="np.degrees(x) is x * (180 / pi)",
        condition="float64",
        written=lambda x, y: np.degrees(x) + y, computed=lambda x, y: x * DEGREES + y, arrays=2,
        table=SCALED, entries=((np.degrees, DEGREES),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-rad2deg", kind=READING,
        statement="np.rad2deg(x) is x * (180 / pi)",
        condition="float64",
        written=lambda x, y: np.rad2deg(x) + y, computed=lambda x, y: x * DEGREES + y, arrays=2,
        table=SCALED, entries=((np.rad2deg, DEGREES),), unlimited=SAME_INSTRUCTION),
    Law(name=WHOLE_NUMBER, kind=READING,
        statement="a whole number of NumPy's beside a float64 array is its float",
        condition="a scalar of a boolean or an integer type; the other operand a float64 array",
        written=lambda x, y: x * np.int64(3) + y, computed=lambda x, y: x * 3.0 + y, arrays=2,
        table=WHOLE_SCALARS, entries=tuple((kind, None) for kind in _WHOLE_TYPES), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-add", kind=READING,
        statement="x += y on a whole array is x + y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.iadd), computed=lambda x, y, s: x + s * y, arrays=2, numbers=1,
        table=IN_PLACE, entries=(("x += y", np.add),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-sub", kind=READING,
        statement="x -= y on a whole array is x - y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.isub), computed=lambda x, y, s: x - s * y, arrays=2, numbers=1,
        table=IN_PLACE, entries=(("x -= y", np.subtract),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-mul", kind=READING,
        statement="x *= y on a whole array is x * y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.imul), computed=lambda x, y, s: x * (s * y), arrays=2, numbers=1,
        table=IN_PLACE, entries=(("x *= y", np.multiply),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-div", kind=READING,
        statement="x /= y on a whole array is x / y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.itruediv), computed=lambda x, y, s: x / (s * y), arrays=2, numbers=1,
        table=IN_PLACE, entries=(("x /= y", np.true_divide),), unlimited=SAME_INSTRUCTION),
    Law(name=OUT_WRITE, kind=READING,
        statement="np.add(a, b, out=x) is a + b, in the memory x had",
        condition="float64 into float64; the call leaves nothing of what x held",
        written=lambda a, b, x: np.multiply(np.add(a, b, out=x), 0.5, out=x),
        computed=lambda a, b, x: (a + b) * 0.5, arrays=3, unlimited=SAME_INSTRUCTION),

    # ---- When two trees are one pattern. ----
    Law(name="commute-add", kind=MATCHING,
        statement="the operands of a sum may be in either order",
        condition="one kind of NaN among the operands",
        written=lambda a, b, s: s * b + a, computed=lambda a, b, s: a + s * b, arrays=2, numbers=1,
        table=COMMUTATIVE, entries=(("add", None),), unlimited=SAME_INSTRUCTION),
    Law(name="commute-mul", kind=MATCHING,
        statement="the operands of a product may be in either order",
        condition="one kind of NaN among the operands",
        written=lambda a, b, s: (a + b) * s, computed=lambda a, b, s: s * (a + b), arrays=2, numbers=1,
        table=COMMUTATIVE, entries=(("mul", None),), unlimited=SAME_INSTRUCTION),
    Law(name="commute-max", kind=MATCHING,
        statement="the operands of np.maximum may be in either order",
        condition="one kind of NaN among the operands. On x86-64 NumPy's maximum of two zeros is its second operand",
        holds_on=frozenset({ARM64}),
        written=lambda a, b, s: np.maximum(s, a) + b, computed=lambda a, b, s: np.maximum(a, s) + b,
        arrays=2, numbers=1, table=COMMUTATIVE, entries=(("max", None),), unlimited=SAME_INSTRUCTION,
        counterexample=((-0.0,), (-0.0,), 0.0)),
    Law(name="commute-min", kind=MATCHING,
        statement="the operands of np.minimum may be in either order",
        condition="one kind of NaN among the operands. On x86-64 NumPy's minimum of two zeros is its second operand",
        holds_on=frozenset({ARM64}),
        written=lambda a, b, s: np.minimum(s, a) + b, computed=lambda a, b, s: np.minimum(a, s) + b,
        arrays=2, numbers=1, table=COMMUTATIVE, entries=(("min", None),), unlimited=SAME_INSTRUCTION,
        counterexample=((-0.0,), (-0.0,), 0.0)),
    Law(name="twice-read", kind=MATCHING,
        statement="an array read in two places is read as two arrays would be",
        condition="a kernel only reads its inputs",
        written=lambda a, s: a + s * a, computed=lambda a, s: a + s * np.copy(a), arrays=1, numbers=1,
        unlimited=SAME_INSTRUCTION),

    # ---- When a result need not be written. ----
    Law(name="map-map", kind=FUSION,
        statement="an intermediate read once is computed element by element with what reads it",
        condition="every operation one IEEE operation, the instruction NumPy's loop executes; one shape; float64",
        limits=("MIN_ELEMENTS", "MOST_OPERATIONS", "MOST_DEPTH"),
        programs=(
            Program("a sum of an array and a product", lambda a, b, s: a + s * b, 2, 1, (), True),
            Program("an intermediate read twice", _read_twice, 2, 1, (), False),
            Program("an intermediate the program holds", _held, 2, 1, (), False),
            Program("an intermediate of another shape", lambda a, b, s: a + s * b, 2, 1,
                    ((LONG_ROW, LONG_ROW[1:]),), False),
        )),
    Law(name="blocks", kind=FUSION,
        statement="a program of kernels run a block at a time is each kernel run over the whole array",
        condition="as map-map",
        limits=("BLOCK_ELEMENTS",),
        programs=(
            Program("an expression of several kernels",
                    lambda a, b, c, s: ((a + b) * c - a * s) / (b * b + c) - c * a, 3, 1,
                    tuple(((length,),) * 3 for length in AROUND_BLOCKS), True),
        )),
    Law(name="fold-map", kind=FUSION,
        statement="a sum of an expression is computed with no array of the expression",
        condition="NumPy's pairwise additions, in its order for that length; the arrays lie in one run",
        limits=("MIN_ELEMENTS",),
        programs=(
            Program("a sum of squares", lambda x: np.sum(x * x), 1, 0, (), True),
            Program("a mean of squares", lambda x: np.mean(x ** 2), 1, 0, (), True),
            Program("a sum of squares of every other element", lambda x: np.sum(x[::2] * x[::2]), 1, 0, (), False),
        )),
    Law(name="row-fold", kind=FUSION,
        statement="a sum of a product along a last axis of two to seven is added from the left, from 0.0",
        condition="NumPy's result is in C order",
        unlimited="its bound of two to seven elements is where NumPy's order of addition changes: a condition of "
                  "its truth",
        programs=(
            Program("dot products of short rows", lambda a, b: np.sum(a * b, axis=-1), 2, 0,
                    tuple(((ROWS, width), (ROWS, width)) for width in SHORT_ROWS), True),
            Program("dot products of rows of eight", lambda a, b: np.sum(a * b, axis=-1), 2, 0,
                    (((ROWS, PAIRWISE_ROW), (ROWS, PAIRWISE_ROW)),), False),
        )),
    Law(name="store-map", kind=FUSION,
        statement="an expression assigned to part of an array is computed straight into the part",
        condition="float64 into float64; a kernel is never asked to write memory it reads, other than element "
                  "for element",
        limits=("MIN_ELEMENTS",),
        programs=(
            Program("an expression stored into a slice", _store, 3, 1,
                    tuple(((length + ENDS,),) * 3 for length in AROUND_STEPS), True),
            Program("a store that overlaps what it reads", _store_shifted, 2, 1,
                    tuple(((length + ENDS,),) * 2 for length in AROUND_STEPS), True),
        )),
    Law(name="in-place", kind=FUSION,
        statement="a kernel's result may be written over one of its operands, element for element",
        condition="every load of a step comes before its store",
        limits=("MIN_ELEMENTS",),
        programs=(
            Program("an in-place operator on a product", _in_place(operator.isub), 2, 1, (), True),
        )),
    Law(name="walks", kind=FUSION,
        statement="an expression's elements may be visited in any order and in any grouping",
        condition="the result is laid out as NumPy lays it out; strides positive and not growing along the walk",
        limits=("OPERATIONS_A_COPY", "SHORT_ROW", "SLIGHT_ROW", "ROW_VALUES_BELOW"),
        programs=(
            Program("slices of a grid, a run for each row", _stencil, 1, 0, ((GRID,),), True),
            Program("an array the same along the outer axes",
                    lambda a, b, c: a * (b + c), 3, 0, ((DEEP_GRID, DEEP_GRID, DEPTH),), True),
            Program("an array walked backwards", lambda a, b, s: a[::-1] + s * b, 2, 1,
                    tuple(((length,),) * 2 for length in AROUND_STEPS if length > 1), False),
        )),

    # ---- The equations the layer must not apply. ----
    Law(name="contract", kind=REJECTED, holds_on=frozenset(),
        statement="a * b + c as one multiply-add",
        condition="it rounds once where NumPy rounds twice",
        written=lambda a, b, c: a * b + c, computed=_multiply_add, arrays=3,
        counterexample=((1.0 + 2.0 ** -30,), (1.0 + 2.0 ** -30,), (-(1.0 + 2.0 ** -29),))),
    Law(name="reciprocal-number", kind=REJECTED, holds_on=frozenset(),
        statement="x / s = x * (1 / s)",
        condition="the reciprocal is rounded, and then the product",
        written=lambda x, s: x / s, computed=lambda x, s: x * (1.0 / s), arrays=1, numbers=1,
        counterexample=((1.7976931348623157e308,), 3.0)),
    Law(name="reciprocal-array", kind=REJECTED, holds_on=frozenset(),
        statement="x / y = x * (1 / y)",
        condition="the reciprocal is rounded, or overflows",
        written=lambda x, y: x / y, computed=lambda x, y: x * (1.0 / y), arrays=2,
        counterexample=((0.0,), (5e-324,))),
    Law(name="regroup-product", kind=REJECTED, holds_on=frozenset(),
        statement="s0 * (s1 * x) = (s0 * s1) * x",
        condition="multiplication is not associative",
        written=lambda x, s0, s1: s0 * (s1 * x), computed=lambda x, s0, s1: (s0 * s1) * x, arrays=1, numbers=2,
        counterexample=((3.0,), 0.1, 3.0)),
    Law(name="regroup-quotient", kind=REJECTED, holds_on=frozenset(),
        statement="(x / s0) / s1 = x / (s0 * s1)",
        condition="two divisions round twice",
        written=lambda x, s0, s1: (x / s0) / s1, computed=lambda x, s0, s1: x / (s0 * s1), arrays=1, numbers=2,
        counterexample=((1e308,), 3.0, 7.0)),
    Law(name="add-zero", kind=REJECTED, holds_on=frozenset(),
        statement="x + 0.0 = x",
        condition="-0.0 + 0.0 is 0.0",
        written=lambda x: x + 0.0, computed=lambda x: np.positive(x), arrays=1,
        counterexample=((-0.0,),)),
    Law(name="negate-difference", kind=REJECTED, holds_on=frozenset(),
        statement="-(a - b) = b - a",
        condition="where a equals b the two give zeros of different sign",
        written=lambda a, b: -(a - b), computed=lambda a, b: b - a, arrays=2,
        counterexample=((1.0,), (1.0,))),
    Law(name="root-of-square", kind=REJECTED, holds_on=frozenset(),
        statement="np.sqrt(x * x) = np.abs(x)",
        condition="the square overflows, underflows or rounds",
        written=lambda x: np.sqrt(x * x), computed=lambda x: np.abs(x), arrays=1,
        counterexample=((1e308,),)),
    Law(name="add-negated", kind=REJECTED, holds_on=frozenset(),
        statement="a + (-b) = a - b",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: a + (-b), computed=lambda a, b: a - b, arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="subtract-negated", kind=REJECTED, holds_on=frozenset(),
        statement="a - (-b) = a + b",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: a - (-b), computed=lambda a, b: a + b, arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="negate-product", kind=REJECTED, holds_on=frozenset(),
        statement="(-a) * b = -(a * b)",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: (-a) * b, computed=lambda a, b: -(a * b), arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="square-negated", kind=REJECTED, holds_on=frozenset(),
        statement="(-x) ** 2 = x ** 2",
        condition="a negation flips the sign of a NaN",
        written=lambda x: (-x) ** 2, computed=lambda x: x ** 2, arrays=1,
        counterexample=((DEFAULT_NAN,),)),
)


def architecture() -> str:
    """Return this machine's architecture by this module's name for it.

    Returns:
        ARM64 or X86_64, or what `platform.machine()` says, in lower case, for a machine that is neither: no law
        holds there, as no kernel exists there.
    """
    machine = platform.machine().lower()
    return _MACHINES.get(machine, machine)


def holds_here(law: Law) -> bool:
    """Say whether the layer applies a law on this machine.

    Args:
        law: A record.

    Returns:
        True for a law of a kind the layer applies, on an architecture it holds on.
    """
    return law.kind in APPLIED and architecture() in law.holds_on


def by_name(name: str) -> Law:
    """Find a record.

    Args:
        name: The law's name.

    Returns:
        The record.

    Raises:
        KeyError: When no law has that name.
    """
    return _BY_NAME[name]


def mapping(table: str) -> dict[Any, Any]:
    """Build one of `fuse.py`'s tables that maps a key to a value.

    Args:
        table: The table's name: SCALED or IN_PLACE.

    Returns:
        Key -> value, of every entry the laws that hold on this machine give that table, in the laws' order.
    """
    return {key: value for law in LAWS if law.table == table and holds_here(law) for key, value in law.entries}


def members(table: str) -> tuple[Any, ...]:
    """Build one of `fuse.py`'s tables that is a set of keys.

    Args:
        table: The table's name: SQUARE_EXPONENTS, COMMUTATIVE or WHOLE_SCALARS.

    Returns:
        The keys the laws that hold on this machine give that table, in the laws' order.
    """
    return tuple(key for law in LAWS if law.table == table and holds_here(law) for key, _ in law.entries)


def owner(table: str, key: Any) -> Law | None:
    """Find the law an entry of a table comes from.

    Args:
        table: The table's name.
        key: The entry's key.

    Returns:
        The law that holds on this machine and gives the table that key, or None. A key of an entry's own type
        is that entry's, so the exponent 2.0 is `square-float`'s though it equals 2; a key of another type that
        equals an entry, `np.int64(2)`, is the first such entry's.
    """
    equal = None
    for law in LAWS:
        if law.table != table or not holds_here(law):
            continue
        for known, _ in law.entries:
            if known is key or (type(known) is type(key) and known == key):
                return law
            if equal is None and type(known) is not type(key) and _equal(known, key):
                equal = law
    return equal


def _equal(known: Any, key: Any) -> bool:
    """Say whether a table's key equals another value, for values of any two types.

    Args:
        known: A key of an entry.
        key: What is looked for.

    Returns:
        True when Python finds them equal. A comparison that gives no single answer, as one with an array
        does, is no equality.
    """
    try:
        return bool(known == key)
    except (TypeError, ValueError):
        return False


def _refuse(law: Law) -> str | None:
    """Say what a record lacks.

    Args:
        law: A record.

    Returns:
        The reason it cannot be checked, or None for a record that can.
    """
    if law.kind not in APPLIED + (REJECTED,):
        return "its kind is none of the four"
    if law.table is not None and law.table not in TABLES:
        return "its table is none of fuse.py's"
    if bool(law.entries) != (law.table is not None):
        return "a table needs entries, and entries a table"
    if law.kind == FUSION:
        if not law.programs or not any(program.fused for program in law.programs):
            return "a fusion law needs a program the layer fuses"
        if law.written is not None or law.computed is not None:
            return "a fusion law has programs, not sides"
    elif law.written is None or law.computed is None or not law.arrays:
        return "it needs both sides, and an array for them to read"
    if law.kind == REJECTED:
        if law.holds_on or law.table is not None or law.counterexample is None:
            return "a rejected equation holds nowhere, gives no table an entry and has a counterexample"
        return None
    if not law.holds_on <= BOTH or not law.holds_on:
        return "it holds on no architecture there are kernels for"
    if law.holds_on != BOTH and law.counterexample is None:
        return "a law that holds on one architecture needs what shows on the other"
    if bool(law.limits) == bool(law.unlimited):
        return "it needs limits, or the reason it has none, and not both"
    return None


def _checked(laws: tuple[Law, ...]) -> dict[str, Law]:
    """Refuse a registry with a record that cannot be checked, and index the rest.

    Args:
        laws: The records.

    Returns:
        Name -> record.

    Raises:
        BadLaw: For a record that lacks something, a name used twice, or a table's key given by two laws.
    """
    found: dict[str, Law] = {}
    keys: set[tuple[str, Any]] = set()
    for law in laws:
        reason = _refuse(law)
        if reason is not None:
            raise BadLaw(f"{law.name}: {reason}")
        if law.name in found:
            raise BadLaw(f"{law.name}: two records have this name")
        found[law.name] = law
        for key, _ in law.entries:
            # By type as well: the exponents 2 and 2.0 are two entries, and equal to Python.
            entry = (law.table, type(key), key)
            if entry in keys:
                raise BadLaw(f"{law.name}: {key!r} is in {law.table} twice")
            keys.add(entry)
    return found


# The records by name. Building it is what refuses a registry that cannot be checked.
_BY_NAME = _checked(LAWS)


@dataclass(frozen=True)
class Row:
    """One line of the listing."""

    # The law's name and kind.
    name: str
    kind: str
    # "yes" where the layer applies the law on this machine, "no" where it does not.
    applied: str
    # The law in one line.
    statement: str


def rows() -> list[Row]:
    """Describe every record for the listing.

    Returns:
        A row for each, in the registry's order.
    """
    return [Row(law.name, law.kind, "yes" if holds_here(law) else "no", law.statement) for law in LAWS]


def render() -> str:
    """Write the registry as a table.

    Returns:
        One line for each law: its name, its kind, whether the layer applies it on this machine, and what it says.
    """
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                              trim_blocks=True, lstrip_blocks=True)
    return environment.get_template(LISTING_TEMPLATE).render(rows=rows(), architecture=architecture()).strip("\n")


def main() -> None:
    """List the laws, and which of them the layer applies on this machine."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("%s", render())


if __name__ == "__main__":
    # Imported here: `fuse.py` imports this module for every program, and only the listing has a command line.
    import typer

    typer.run(main)
