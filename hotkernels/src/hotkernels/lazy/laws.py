"""The laws fusion computes by, and the equations it must not: one record each, with what holds it to NumPy.

    uv run python -m prototypes.lazy.laws    # the laws, and which hold on this machine

Every time the layer computes an expression with a kernel it relies on an
equation: what the program wrote has the bits of what the kernel computes.
A `Law` is one such equation with a name, its two sides as NumPy
expressions, the condition it holds under, the architectures it holds on
and the limits that say when applying it pays. An equation that is false is
a record too (`Kind.REJECTED`), with operands on which its sides differ. So
is a law of the literature that is true and that the layer does not apply
(`Kind.CANDIDATE`): its equation is held to NumPy's bits as a law's is, so
that what is known of it is kept, and nothing computes by it.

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

The site reads the records too. Its build (`docsite/data.py`, `laws`) writes
each one's name, kind, statement, condition and limits for the figure of the
fusion chapter, runs the two sides of every counterexample, and names the
operands as `written` names its parameters.

The design is docs/lazy-laws-design.md.
"""
from __future__ import annotations

import enum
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

class Kind(enum.StrEnum):
    """What a record is: one of three kinds of law the layer applies, or an equation it must not. A member is the
    word the listing prints, its name in lower case."""

    # A call the program wrote is one operation of a pattern.
    READING = enum.auto()
    # Two trees are one pattern.
    MATCHING = enum.auto()
    # A result need not be written to memory.
    FUSION = enum.auto()
    # A compressed physical representation executes directly in place of dense bytes.
    COMPRESSED = enum.auto()
    # An equation that would not give NumPy's bits.
    REJECTED = enum.auto()
    # A law that gives NumPy's bits and is not applied: tried, and not worth its cost on the programs measured.
    CANDIDATE = enum.auto()


# The kinds the layer applies.
APPLIED = frozenset({Kind.READING, Kind.MATCHING, Kind.FUSION, Kind.COMPRESSED})


class Architecture(enum.StrEnum):
    """An architecture the kernels exist for. A member is the name the listing prints, its own in lower case."""

    # Apple Silicon, and ARM64 under Linux.
    ARM64 = enum.auto()
    # x86-64.
    X86_64 = enum.auto()


# What `platform.machine()` calls each of them, in lower case.
_MACHINES = {"arm64": Architecture.ARM64, "aarch64": Architecture.ARM64,
             "x86_64": Architecture.X86_64, "amd64": Architecture.X86_64}
# A law that holds wherever there are kernels.
BOTH = frozenset(Architecture)


class Table(enum.StrEnum):
    """A table of `fuse.py` that is built from the records. A member's name is the table's name there."""

    # A ufunc that is one multiplication by a constant -> the constant.
    SCALED = enum.auto()
    # The exponents of a power that is one multiplication.
    SQUARE_EXPONENTS = enum.auto()
    # The name of an in-place operator's write -> the ufunc it applies.
    IN_PLACE = enum.auto()
    # The ufuncs whose two operands may change places.
    COMMUTATIVE = enum.auto()
    # NumPy's scalar types that are a number to a kernel by their float.
    WHOLE_SCALARS = enum.auto()
    # The divisors of `%` that compute `x - np.floor(x)` bit for bit.
    MOD_ONE_DIVISORS = enum.auto()


class Limit(enum.StrEnum):
    """A constant of `fuse.py` that says when applying a law pays. A member's name is the constant's name there."""

    # The fewest elements an expression has for its operations to be fused.
    MIN_ELEMENTS = enum.auto()
    # The most operations a shape cut out of an expression may have.
    MOST_OPERATIONS = enum.auto()
    # The most operations deep an expression is read.
    MOST_DEPTH = enum.auto()
    # The most operations along every path from the top of an expression with a shared intermediate.
    MOST_SHARED_PATHS = enum.auto()
    # The same, up to which it does not matter how often the intermediate is read.
    FEW_SHARED_PATHS = enum.auto()
    # The most times an intermediate may be read by an expression longer than that.
    MOST_SHARED_READS = enum.auto()
    # The elements of a block, which a program of kernels is run at a time.
    BLOCK_ELEMENTS = enum.auto()
    # The operations a program has for each array it copies or fills.
    OPERATIONS_A_COPY = enum.auto()
    # The innermost dimension below which one operation by itself can be an expression.
    SHORT_ROW = enum.auto()
    # The same for an operation the module has no loop of its own for.
    SLIGHT_ROW = enum.auto()
    # The innermost dimension below which one value for each row is also planned as an array.
    ROW_VALUES_BELOW = enum.auto()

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
# A grid whose interior has rows longer than the 16 and 32 elements below which the module walks rows in other ways.
GRID = (30, 40)
# A grid with a last axis as long as a vertical axis of the corpus's ocean routines, and that axis alone.
DEEP_GRID, DEPTH = (9, 12, 26), (26,)
# Grids one element longer than rows of 25 and of 15, and arrays of those rows by themselves: a slice of the
# first beside the second has rows at two pitches, which are a program each from `fuse.SHORT_ROW` elements.
WIDE_25, ROWS_25, WIDE_15, ROWS_15 = (6, 5, 26), (6, 5, 25), (6, 5, 16), (6, 5, 15)
# A table of four columns, long enough for a block of 4,096 rows and more.
TABLE = (5000, 4)
# Pixels of four colour values, and one weight for each pixel.
PIXELS, WEIGHTS = (50, 60, 4), (50, 60, 1)
# A shape and the shape of its transpose.
TALL, WIDE = (40, 33), (33, 40)
# Many rows of four and of sixteen elements, and one row of each: below and at `fuse.SHORT_ROW`.
SHORT_TABLE, SHORT_ROW_ALONE, LONG_TABLE, LONG_ROW_ALONE = (500, 4), (4,), (500, 16), (16,)
# Rows a sum along the last axis adds from left to right, and the shortest it adds pairwise.
SHORT_ROWS, PAIRWISE_ROW = (2, 3, 4, 5, 6, 7), 8
# The shape of each array that is put side by side with another before a sum along the last axis.
SIDE_BY_SIDE = (30, 40)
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


# A counterexample's arrays, each as its values, and then its numbers.
Counterexample = tuple[tuple[float, ...] | float, ...]


@dataclass(frozen=True)
class Law:
    """One equation the layer computes by, one it could, or one it must not: what a program writes, and what is
    computed for it."""

    # The law's name, as tests, listings and the documentation give it.
    name: str
    # Whether it is a law the layer applies, and of which kind, one it does not apply, or an equation it must not.
    kind: Kind
    # The law in one line, for the listing.
    statement: str
    # What has to be true of the operands, in words.
    condition: str
    # The architectures the law holds on. Empty for a rejected equation.
    holds_on: frozenset[Architecture] = BOTH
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
    table: Table | None = None
    entries: tuple[tuple[Any, Any], ...] = ()
    # The constants of `fuse.py` that say when applying the law pays.
    limits: tuple[Limit, ...] = ()
    # Why the law needs no limit, where it has none.
    unlimited: str = ""
    # Operands on which the two sides differ, arrays as tuples of floats and then numbers: for a rejected
    # equation, and for a law that holds on one architecture, where it is what shows on the other.
    counterexample: Counterexample | None = None
    # The programs of a fusion law: `fused` says whether the layer applies the law to the program.
    programs: tuple[Program, ...] = ()
    # Operands on which the left side raises a floating-point flag and the right side none, as a counterexample
    # is written: for a candidate whose values are NumPy's and whose warnings are not, which could be applied
    # only where nothing is reported.
    flagged: Counterexample | None = None


class ReadByCode(enum.StrEnum):
    """The reading laws the readers apply by code of their own, with no table: `fuse.laws_of` names a node by
    them. A member is the law's name, which is written out because the laws' names have hyphens."""

    # `x * x` on one array is the square.
    SQUARE_PRODUCT = "square-product"
    # A ufunc with `out=` is the ufunc on its own operands.
    OUT_WRITE = "out-write"
    # A whole number of NumPy's is its float.
    WHOLE_NUMBER = "whole-number"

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


def _cut_rows(x: Any, y: Any, z: Any) -> Any:
    """Write an expression on slices that cut the innermost axis of three grids.

    Args:
        x, y, z: Arrays of three dimensions and one shape.

    Returns:
        The expression. Every slice has rows one element shorter than the grid's, with one element between a
        row and the next, so all of them lie at one pitch.
    """
    left, right = (slice(1, -1), slice(1, -1), slice(None, -1)), (slice(1, -1), slice(1, -1), slice(1, None))
    return (x[left] - y[right]) * z[left] + 0.25 * x[right]


def _shared(a: Any, b: Any, s: float) -> Any:
    """Write a product that one expression reads twice.

    Args:
        a, b: Arrays of one shape.
        s: A number.

    Returns:
        The expression. Nothing but it reads the product, so the product can be computed inside it.
    """
    product = s * b
    return (a + product) * (a - product)


def _shared_and_held(a: Any, b: Any, s: float) -> tuple[Any, Any]:
    """Write a product that one expression reads twice and the program keeps.

    Args:
        a, b: Arrays of one shape.
        s: A number.

    Returns:
        The expression and the product, which has to be an array for the program.
    """
    product = s * b
    return (a + product) * (a - product), product


def _shared_slices(a: Any, b: Any, s: float) -> Any:
    """Write a product on slices that one expression reads twice.

    Args:
        a, b: Grids of one shape.
        s: A number.

    Returns:
        The expression on the interior slices. Not shared while `fuse.SHARE_IN_ONE_RUN` is on.
    """
    interior = (slice(1, -1), slice(1, -1))
    product = s * b[interior]
    return (a[interior] + product) * (a[interior] - product)


def _rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Build a table of two dimensions out of two arrays of one: five results of them, a row each.

    Args:
        a, b: Arrays of one length.

    Returns:
        The table, of five rows of that length.
    """
    return np.stack([a * b, a + b, a - b, b - a, a * a])


def _added_from_the_left(values: np.ndarray) -> np.ndarray:
    """Add the entries of an array along its first axis one at a time, keeping every partial sum.

    Args:
        values: A float64 array of one dimension or more.

    Returns:
        An array of its shape: entry `i` is entries 0 to `i` added in that order, each sum rounded as it is made.
    """
    totals = np.empty_like(values)
    totals[0] = values[0]
    for place in range(1, len(values)):
        totals[place] = totals[place - 1] + values[place]
    return totals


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
    Law(name="square", kind=Kind.READING,
        statement="x ** 2 is one multiplication",
        condition="float64; the exponent a Python or a whole NumPy number",
        written=lambda x, y: x ** 2 + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        table=Table.SQUARE_EXPONENTS, entries=((2, None),), unlimited=SAME_INSTRUCTION),
    Law(name="square-float", kind=Kind.READING,
        statement="x ** 2.0 is one multiplication",
        condition="float64",
        written=lambda x, y: x ** 2.0 + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        table=Table.SQUARE_EXPONENTS, entries=((2.0, None),), unlimited=SAME_INSTRUCTION),
    Law(name="mod-one", kind=Kind.READING,
        statement="x % 1 is x - np.floor(x)",
        condition="float64 or float32; divisor is integer 1",
        written=lambda x, y: (x % 1) + y, computed=lambda x, y: (x - np.floor(x)) + y, arrays=2,
        table=Table.MOD_ONE_DIVISORS, entries=((1, None),), unlimited=SAME_INSTRUCTION),
    Law(name="mod-one-float", kind=Kind.READING,
        statement="x % 1.0 is x - np.floor(x)",
        condition="float64 or float32; divisor is float 1.0",
        written=lambda x, y: (x % 1.0) + y, computed=lambda x, y: (x - np.floor(x)) + y, arrays=2,
        table=Table.MOD_ONE_DIVISORS, entries=((1.0, None),), unlimited=SAME_INSTRUCTION),
    Law(name=ReadByCode.SQUARE_PRODUCT, kind=Kind.READING,
        statement="x * x is the square of x",
        condition="float64; both operands the same array",
        written=lambda x, y: x * x + y, computed=lambda x, y: np.square(x) + y, arrays=2,
        unlimited=SAME_INSTRUCTION),
    Law(name="scale-radians", kind=Kind.READING,
        statement="np.radians(x) is x * (pi / 180)",
        condition="float64",
        written=lambda x, y: np.radians(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
        table=Table.SCALED, entries=((np.radians, RADIANS),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-deg2rad", kind=Kind.READING,
        statement="np.deg2rad(x) is x * (pi / 180)",
        condition="float64",
        written=lambda x, y: np.deg2rad(x) + y, computed=lambda x, y: x * RADIANS + y, arrays=2,
        table=Table.SCALED, entries=((np.deg2rad, RADIANS),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-degrees", kind=Kind.READING,
        statement="np.degrees(x) is x * (180 / pi)",
        condition="float64",
        written=lambda x, y: np.degrees(x) + y, computed=lambda x, y: x * DEGREES + y, arrays=2,
        table=Table.SCALED, entries=((np.degrees, DEGREES),), unlimited=SAME_INSTRUCTION),
    Law(name="scale-rad2deg", kind=Kind.READING,
        statement="np.rad2deg(x) is x * (180 / pi)",
        condition="float64",
        written=lambda x, y: np.rad2deg(x) + y, computed=lambda x, y: x * DEGREES + y, arrays=2,
        table=Table.SCALED, entries=((np.rad2deg, DEGREES),), unlimited=SAME_INSTRUCTION),
    Law(name=ReadByCode.WHOLE_NUMBER, kind=Kind.READING,
        statement="a whole number of NumPy's beside a float64 array is its float",
        condition="a scalar of a boolean or an integer type; the other operand a float64 array",
        written=lambda x, y: x * np.int64(3) + y, computed=lambda x, y: x * 3.0 + y, arrays=2,
        table=Table.WHOLE_SCALARS, entries=tuple((kind, None) for kind in _WHOLE_TYPES), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-add", kind=Kind.READING,
        statement="x += y on a whole array is x + y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.iadd), computed=lambda x, y, s: x + s * y, arrays=2, numbers=1,
        table=Table.IN_PLACE, entries=(("x += y", np.add),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-sub", kind=Kind.READING,
        statement="x -= y on a whole array is x - y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.isub), computed=lambda x, y, s: x - s * y, arrays=2, numbers=1,
        table=Table.IN_PLACE, entries=(("x -= y", np.subtract),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-mul", kind=Kind.READING,
        statement="x *= y on a whole array is x * y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.imul), computed=lambda x, y, s: x * (s * y), arrays=2, numbers=1,
        table=Table.IN_PLACE, entries=(("x *= y", np.multiply),), unlimited=SAME_INSTRUCTION),
    Law(name="operator-write-div", kind=Kind.READING,
        statement="x /= y on a whole array is x / y, laid out as x",
        condition="float64 into float64",
        written=_in_place(operator.itruediv), computed=lambda x, y, s: x / (s * y), arrays=2, numbers=1,
        table=Table.IN_PLACE, entries=(("x /= y", np.true_divide),), unlimited=SAME_INSTRUCTION),
    Law(name=ReadByCode.OUT_WRITE, kind=Kind.READING,
        statement="np.add(a, b, out=x) is a + b, in the memory x had",
        condition="float64 into float64; the call leaves nothing of what x held",
        written=lambda a, b, x: np.multiply(np.add(a, b, out=x), 0.5, out=x),
        computed=lambda a, b, x: (a + b) * 0.5, arrays=3, unlimited=SAME_INSTRUCTION),

    # ---- When two trees are one pattern. ----
    Law(name="commute-add", kind=Kind.MATCHING,
        statement="the operands of a sum may be in either order",
        condition="one kind of NaN among the operands",
        written=lambda a, b, s: s * b + a, computed=lambda a, b, s: a + s * b, arrays=2, numbers=1,
        table=Table.COMMUTATIVE, entries=((np.add, None),), unlimited=SAME_INSTRUCTION),
    Law(name="commute-mul", kind=Kind.MATCHING,
        statement="the operands of a product may be in either order",
        condition="one kind of NaN among the operands",
        written=lambda a, b, s: (a + b) * s, computed=lambda a, b, s: s * (a + b), arrays=2, numbers=1,
        table=Table.COMMUTATIVE, entries=((np.multiply, None),), unlimited=SAME_INSTRUCTION),
    Law(name="commute-max", kind=Kind.MATCHING,
        statement="the operands of np.maximum may be in either order",
        condition="one kind of NaN among the operands. On x86-64 NumPy's maximum of two zeros is its second operand",
        holds_on=frozenset({Architecture.ARM64}),
        written=lambda a, b, s: np.maximum(s, a) + b, computed=lambda a, b, s: np.maximum(a, s) + b,
        arrays=2, numbers=1, table=Table.COMMUTATIVE, entries=((np.maximum, None),), unlimited=SAME_INSTRUCTION,
        counterexample=((-0.0,), (-0.0,), 0.0)),
    Law(name="commute-min", kind=Kind.MATCHING,
        statement="the operands of np.minimum may be in either order",
        condition="one kind of NaN among the operands. On x86-64 NumPy's minimum of two zeros is its second operand",
        holds_on=frozenset({Architecture.ARM64}),
        written=lambda a, b, s: np.minimum(s, a) + b, computed=lambda a, b, s: np.minimum(a, s) + b,
        arrays=2, numbers=1, table=Table.COMMUTATIVE, entries=((np.minimum, None),), unlimited=SAME_INSTRUCTION,
        counterexample=((-0.0,), (-0.0,), 0.0)),
    Law(name="twice-read", kind=Kind.MATCHING,
        statement="an array read in two places is read as two arrays would be",
        condition="a kernel only reads its inputs",
        written=lambda a, s: a + s * a, computed=lambda a, s: a + s * np.copy(a), arrays=1, numbers=1,
        unlimited=SAME_INSTRUCTION),

    # ---- When a result need not be written. ----
    Law(name="map-map", kind=Kind.FUSION,
        statement="an intermediate read once is computed element by element with what reads it",
        condition="every operation one IEEE operation, the instruction NumPy's loop executes; one shape; float64",
        limits=(Limit.MIN_ELEMENTS, Limit.MOST_OPERATIONS, Limit.MOST_DEPTH),
        programs=(
            Program("a sum of an array and a product", lambda a, b, s: a + s * b, 2, 1, (), True),
            Program("an intermediate read twice", _read_twice, 2, 1, (), False),
            Program("an intermediate the program holds", _held, 2, 1, (), False),
            Program("an intermediate of another shape", lambda a, b, s: a + s * b, 2, 1,
                    ((LONG_ROW, LONG_ROW[1:]),), False),
        )),
    Law(name="blocks", kind=Kind.FUSION,
        statement="a program of kernels run a block at a time is each kernel run over the whole array",
        condition="as map-map",
        limits=(Limit.BLOCK_ELEMENTS,),
        programs=(
            Program("an expression of several kernels",
                    lambda a, b, c, s: ((a + b) * c - a * s) / (b * b + c) - c * a, 3, 1,
                    tuple(((length,),) * 3 for length in AROUND_BLOCKS), True),
        )),
    Law(name="fold-map", kind=Kind.FUSION,
        statement="a sum of an expression is computed with no array of the expression",
        condition="NumPy's pairwise additions, in its order for that length; the arrays lie in one run",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("a sum of squares", lambda x: np.sum(x * x), 1, 0, (), True),
            Program("a mean of squares", lambda x: np.mean(x ** 2), 1, 0, (), True),
            Program("a sum of squares of every other element", lambda x: np.sum(x[::2] * x[::2]), 1, 0,
                    tuple(((length,),) for length in AROUND_STEPS if length > 1), False),
        )),
    Law(name="row-fold", kind=Kind.FUSION,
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
    Law(name="stack-fold", kind=Kind.FUSION,
        statement="a sum along the last axis of a product with arrays put side by side reads each array where it "
                  "is, and makes an array plus or minus a number as it reads it",
        condition="two to seven float64 arrays of two dimensions, each walked in C order, as is the other side of "
                  "the product; a number that is not NaN, and a difference or sum nothing else reads",
        unlimited="its bound of two to seven arrays is the bound of row-fold, where NumPy's order of addition "
                  "changes: a condition of its truth",
        programs=(
            Program("dot products with two arrays side by side", lambda a, b, g: np.sum(np.dstack((a, b)) * g, 2),
                    3, 0, ((SIDE_BY_SIDE, SIDE_BY_SIDE, (*SIDE_BY_SIDE, 2)),), True),
            Program("a mean of them, the arrays on the right", lambda a, b, g: np.mean(g * np.dstack((a, b - 1.0)), -1),
                    3, 0, ((SIDE_BY_SIDE, SIDE_BY_SIDE, (*SIDE_BY_SIDE, 2)),), True),
            Program("dot products with columns less and more a number",
                    lambda a, b, g: np.sum(np.dstack((a - 1, 0.5 + b)) * g, 2),
                    3, 0, ((SIDE_BY_SIDE, SIDE_BY_SIDE, (*SIDE_BY_SIDE, 2)),), True),
            Program("arrays turned, which are not walked in C order", lambda a, b, g: np.sum(np.dstack((a.T, b.T)) * g, 2),
                    3, 0, ((SIDE_BY_SIDE[::-1], SIDE_BY_SIDE[::-1], (*SIDE_BY_SIDE, 2)),), False),
        )),
    Law(name="store-map", kind=Kind.FUSION,
        statement="an expression assigned to part of an array is computed straight into the part",
        condition="float64 into float64; a kernel is never asked to write memory it reads, other than element "
                  "for element",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("an expression stored into a slice", _store, 3, 1,
                    tuple(((length + ENDS,),) * 3 for length in AROUND_STEPS), True),
            Program("a store that overlaps what it reads", _store_shifted, 2, 1,
                    tuple(((length + ENDS,),) * 2 for length in AROUND_STEPS), True),
        )),
    Law(name="in-place", kind=Kind.FUSION,
        statement="a kernel's result may be written over one of its operands, element for element",
        condition="every load of a step comes before its store",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("an in-place operator on a product", _in_place(operator.isub), 2, 1, (), True),
        )),
    Law(name="two-readers", kind=Kind.FUSION,
        statement="an intermediate read twice by one expression is computed inside it",
        condition="every reader in the one expression; nothing else holds the intermediate; one shape; operands in one run",
        limits=(Limit.MIN_ELEMENTS, Limit.MOST_SHARED_PATHS, Limit.FEW_SHARED_PATHS, Limit.MOST_SHARED_READS, Limit.MOST_DEPTH),
        programs=(
            Program("a product one expression reads twice", _shared, 2, 1,
                    tuple(((length,),) * 2 for length in AROUND_BLOCKS), True),
            Program("a product read twice that the program keeps", _shared_and_held, 2, 1,
                    tuple(((length,),) * 2 for length in AROUND_BLOCKS), False),
            Program("a product two expressions read", _read_twice, 2, 1,
                    tuple(((length,),) * 2 for length in AROUND_BLOCKS), False),
            Program("a product on slices read twice", _shared_slices, 2, 1, ((GRID, GRID),), False),
        )),
    # The walks: one law, that an expression's elements may be visited in any order and in any grouping when the
    # result is laid out as NumPy lays it out. A record for each walk, since each has a condition and limits of
    # its own.
    Law(name="walk-rows", kind=Kind.FUSION,
        statement="an expression on slices is a run of its kernels for each row",
        condition="strides positive; rows of fewer than sixteen elements all at one pitch",
        limits=(Limit.SHORT_ROW,),
        programs=(
            Program("slices of a grid", _stencil, 1, 0, ((GRID,),), True),
            Program("rows of 25 at two pitches", lambda x, b, z, d: (x[..., :-1] + b) * z[..., :-1] - d, 4, 0,
                    ((WIDE_25, ROWS_25, WIDE_25, ROWS_25),), True),
            Program("rows of 15 at two pitches", lambda x, b, z, d: (x[..., :-1] + b) * z[..., :-1] - d, 4, 0,
                    ((WIDE_15, ROWS_15, WIDE_15, ROWS_15),), False),
            Program("an array walked backwards", lambda a, b, s: a[::-1] + s * b, 2, 1,
                    tuple(((length,),) * 2 for length in AROUND_STEPS if length > 1), False),
        )),
    Law(name="walk-through", kind=Kind.FUSION,
        statement="short rows at one pitch are walked straight through, what lies between them computed and dropped",
        condition="every array has the same elements between its rows; a flag only those raise drops the result",
        limits=(Limit.SHORT_ROW,),
        programs=(
            Program("slices that cut the innermost axis", _cut_rows, 3, 0, ((DEEP_GRID,) * 3,), True),
        )),
    Law(name="walk-repeated", kind=Kind.FUSION,
        statement="an array the same along an outer axis is read from a buffer that repeats it",
        condition="the array has the length of the innermost axis",
        unlimited="the run is lengthened and nothing is copied but the repeated array's own elements",
        programs=(
            Program("a profile beside a grid", lambda a, b, c: a * (b + c), 3, 0,
                    ((DEEP_GRID, DEEP_GRID, DEPTH),), True),
        )),
    Law(name="walk-gathered", kind=Kind.FUSION,
        statement="an array that steps over elements is copied into a block for the kernels",
        condition="more operations than arrays to copy",
        limits=(Limit.OPERATIONS_A_COPY,),
        programs=(
            Program("five operations on three columns",
                    lambda t, o: ((t[:, 1] * t[:, 2] - o[:, 0]) / 3.0 + 1.0) * 0.5, 2, 0, ((TABLE, TABLE),), True),
            Program("two operations on three columns",
                    lambda t, o: (t[:, 1] - t[:, 2]) * o[:, 0], 2, 0, ((TABLE, TABLE),), False),
        )),
    Law(name="walk-row-values", kind=Kind.FUSION,
        statement="one value for each row is a number for the row's run, or is filled into a block",
        condition="the other arrays lie one row after the other",
        limits=(Limit.ROW_VALUES_BELOW, Limit.SHORT_ROW),
        programs=(
            Program("a weight for each pixel", lambda rgb, w: 1.0 - w * (1.0 - rgb), 2, 0,
                    ((PIXELS, WEIGHTS),), True),
        )),
    Law(name="walk-out-of-order", kind=Kind.FUSION,
        statement="arrays that all lie in one other order are walked in that order",
        condition="every array in the same order; no axis of length one",
        unlimited="no pass is added: the arrays are read where they lie",
        programs=(
            Program("three transposed arrays", lambda a, b, c: a.T * (b.T - c.T), 3, 0, ((TALL,) * 3,), True),
            Program("arrays in two orders", lambda a, b, s: a.T + s * b, 2, 1, ((WIDE, TALL),), False),
        )),
    Law(name="walk-alone", kind=Kind.FUSION,
        statement="one operation NumPy would make a short row at a time is a kernel's",
        condition="rows shorter than sixteen, and an operand that does not lie in one run with the others",
        limits=(Limit.SHORT_ROW, Limit.SLIGHT_ROW),
        programs=(
            Program("a table less a row", lambda t, r: t - r, 2, 0, ((SHORT_TABLE, SHORT_ROW_ALONE),), True),
            Program("a table less a row of sixteen", lambda t, r: t - r, 2, 0,
                    ((LONG_TABLE, LONG_ROW_ALONE),), False),
            Program("two tables in one run", lambda t, o: t * o, 2, 0, ((SHORT_TABLE, SHORT_TABLE),), False),
        )),

    # ---- The laws of the literature that are true and not applied (docs/lazy-laws-design.md, "The seven, tried").
    # Their names are those of `programs/candidates.py`, which measures what each could take of a program. ----
    Law(name="constant-array", kind=Kind.CANDIDATE,
        statement="an array of one value beside an array is that value",
        condition="float64; every element of the array still the value it was made with",
        written=lambda a, s: (a * np.full(a.shape, s), a + np.full(a.shape, s), np.full(a.shape, s) / a),
        computed=lambda a, s: (a * s, a + s, s / a), arrays=1, numbers=1),
    Law(name="index-producer", kind=Kind.CANDIDATE,
        statement="np.arange(n) beside a float64 array is a count kept in float64",
        condition="fewer than 2 ** 53 elements, so that every index is a float64 exactly",
        written=lambda a, s: np.arange(len(a)) * s + a,
        computed=lambda a, s: np.arange(len(a), dtype=np.float64) * s + a, arrays=1, numbers=1),
    Law(name="on-demand", kind=Kind.CANDIDATE,
        statement="f(x)[i] is f(x[i]): only the elements asked for are computed",
        condition="every operation element by element; nothing reported under the line's np.errstate",
        written=lambda a, b: (a + b * a)[1::3], computed=lambda a, b: a[1::3] + b[1::3] * a[1::3], arrays=2,
        # Three values, so that repeated they overflow at every third element and the slice asks for none of those.
        flagged=((1e308, 1.0, 1.0), (10.0, 1.0, 1.0))),
    Law(name="map-scan", kind=Kind.CANDIDATE,
        statement="np.cumsum of an expression adds its elements from the left, one at a time",
        condition="float64; one dimension",
        written=lambda a, b: np.cumsum(a * b), computed=lambda a, b: _added_from_the_left(a * b), arrays=2),
    Law(name="axis-fold", kind=Kind.CANDIDATE,
        statement="a sum along the first axis adds the rows in turn; along the last, it is each row's own sum",
        condition="float64; the last axis is added pairwise from eight elements, as a whole array is",
        written=lambda a, b: (np.sum(_rows(a, b), axis=0), np.sum(_rows(a, b), axis=-1)),
        computed=lambda a, b: (_added_from_the_left(_rows(a, b))[-1],
                               np.array([np.sum(row) for row in _rows(a, b)])), arrays=2),
    Law(name="select-first", kind=Kind.CANDIDATE,
        statement="np.where(c, f(a), f(b)) is f(np.where(c, a, b))",
        condition="f applied to one element at a time; nothing reported under the line's np.errstate",
        written=lambda a, b, c: np.where(a > 0.0, np.sqrt(b), np.sqrt(c)),
        computed=lambda a, b, c: np.sqrt(np.where(a > 0.0, b, c)), arrays=3,
        flagged=((1.0,), (1.0,), (-1.0,))),

    # ---- The equations the layer must not apply. ----
    Law(name="contract", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="a * b + c as one multiply-add",
        condition="it rounds once where NumPy rounds twice",
        written=lambda a, b, c: a * b + c, computed=_multiply_add, arrays=3,
        counterexample=((1.0 + 2.0 ** -30,), (1.0 + 2.0 ** -30,), (-(1.0 + 2.0 ** -29),))),
    Law(name="reciprocal-number", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="x / s = x * (1 / s)",
        condition="the reciprocal is rounded, and then the product",
        written=lambda x, s: x / s, computed=lambda x, s: x * (1.0 / s), arrays=1, numbers=1,
        counterexample=((1.7976931348623157e308,), 3.0)),
    Law(name="reciprocal-array", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="x / y = x * (1 / y)",
        condition="the reciprocal is rounded, or overflows",
        written=lambda x, y: x / y, computed=lambda x, y: x * (1.0 / y), arrays=2,
        counterexample=((0.0,), (5e-324,))),
    Law(name="regroup-product", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="s0 * (s1 * x) = (s0 * s1) * x",
        condition="multiplication is not associative",
        written=lambda x, s0, s1: s0 * (s1 * x), computed=lambda x, s0, s1: (s0 * s1) * x, arrays=1, numbers=2,
        counterexample=((3.0,), 0.1, 3.0)),
    Law(name="regroup-quotient", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="(x / s0) / s1 = x / (s0 * s1)",
        condition="two divisions round twice",
        written=lambda x, s0, s1: (x / s0) / s1, computed=lambda x, s0, s1: x / (s0 * s1), arrays=1, numbers=2,
        counterexample=((1e308,), 3.0, 7.0)),
    Law(name="add-zero", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="x + 0.0 = x",
        condition="-0.0 + 0.0 is 0.0",
        written=lambda x: x + 0.0, computed=lambda x: np.positive(x), arrays=1,
        counterexample=((-0.0,),)),
    Law(name="negate-difference", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="-(a - b) = b - a",
        condition="where a equals b the two give zeros of different sign",
        written=lambda a, b: -(a - b), computed=lambda a, b: b - a, arrays=2,
        counterexample=((1.0,), (1.0,))),
    Law(name="root-of-square", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="np.sqrt(x * x) = np.abs(x)",
        condition="the square overflows, underflows or rounds",
        written=lambda x: np.sqrt(x * x), computed=lambda x: np.abs(x), arrays=1,
        counterexample=((1e308,),)),
    Law(name="add-negated", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="a + (-b) = a - b",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: a + (-b), computed=lambda a, b: a - b, arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="subtract-negated", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="a - (-b) = a + b",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: a - (-b), computed=lambda a, b: a + b, arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="negate-product", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="(-a) * b = -(a * b)",
        condition="a negation flips the sign of a NaN",
        written=lambda a, b: (-a) * b, computed=lambda a, b: -(a * b), arrays=2,
        counterexample=((1.0,), (DEFAULT_NAN,))),
    Law(name="square-negated", kind=Kind.REJECTED, holds_on=frozenset(),
        statement="(-x) ** 2 = x ** 2",
        condition="a negation flips the sign of a NaN",
        written=lambda x: (-x) ** 2, computed=lambda x: x ** 2, arrays=1,
        counterexample=((DEFAULT_NAN,),)),
    Law(name="bitmask-bitwise", kind=Kind.COMPRESSED,
        statement="&, |, ^, ~ on packed 1-bit masks match NumPy byte-mask logic",
        condition="comparisons on float64/float32/int64/int32 feeding bitwise/logical ops, padding bits zeroed",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("range and logic", lambda a, b: ~(((a >= -0.5) & (a < 0.5)) | (b > 0.0)), 2, 0, (), True),
            Program("xor of comparisons", lambda a, b: (a > 0.0) ^ (b < 0.0), 2, 0, (), True),
        )),
    Law(name="bitmask-reduce", kind=Kind.COMPRESSED,
        statement="any, all, count_nonzero, sum on packed 1-bit masks match NumPy",
        condition="full reduction without axis on a bitmask with zeroed padding bits",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("count of range", lambda a: np.count_nonzero((a >= -0.5) & (a < 0.5)), 1, 0, (), True),
            Program("any all sum", lambda a, b: (np.any((a > 0.0) & (b > 0.0)),
                                                 np.all((a > -10.0) | (b < 10.0)),
                                                 np.sum(a > 0.0)), 2, 0, (), True),
        )),
    Law(name="bitmask-select", kind=Kind.COMPRESSED,
        statement="nonzero, x[mask], where, and masked setitem read packed 1-bit masks",
        condition="C-contiguous arrays of supported dtypes and matching shape",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("flatnonzero", lambda a: np.flatnonzero((a >= -0.25) & (a < 0.25)), 1, 0, (), True),
            Program("compress", lambda a, b: a[(b >= -0.5) & (b < 0.5)], 2, 0, (), True),
            Program("where", lambda a, b, c: np.where((a >= -0.5) & (a < 0.5), b, c), 3, 0, (), True),
        )),
    Law(name="symbolic-const-reduce", kind=Kind.COMPRESSED,
        statement="min, max, any, all, count_nonzero, and exact sum on Constant run in O(1)",
        condition="non-empty Constant for min/max; integer, bool, +-0.0, +-inf, NaN, or exact integer floats for sum",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("const reductions", lambda a: (
                np.min(np.full(a.shape, 2.5, dtype=np.float64)),
                np.max(np.full(a.shape, -0.0, dtype=np.float64)),
                np.any(np.zeros(a.shape, dtype=np.float64)),
                np.all(np.ones(a.shape, dtype=np.float64)),
                np.count_nonzero(np.full(a.shape, 3.0, dtype=np.float64)),
                np.sum(np.zeros(a.shape, dtype=np.float64)),
                np.sum(np.full(a.shape, 2, dtype=np.int64)),
            ), 1, 0, (), True),
        )),
    Law(name="symbolic-arange-sum-int", kind=Kind.COMPRESSED,
        statement="integer sum on Arange uses exact closed-form n * (2*start + (n-1)*step) // 2",
        condition="integer Arange dtype with exact modulo-width arithmetic",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("arange int sum", lambda a: np.sum(np.arange(a.shape[0], dtype=np.int64)), 1, 0, (), True),
        )),
    Law(name="symbolic-const-fuse", kind=Kind.COMPRESSED,
        statement="Constant float64 operands lower to scalar leaves inside fused expressions",
        condition="float64 Constant whose NEP-50 promotion matches the output dtype",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("const in fused expr", lambda a, b: a * np.full(a.shape, 0.5, dtype=np.float64) + b, 2, 0, (), True),
        )),
    Law(name="symbolic-arange-fuse", kind=Kind.COMPRESSED,
        statement="Arange binary ops and comparisons execute directly in registers without materializing",
        condition="1D C-contiguous array matching Arange dtype and shape, -ffp-contract=off",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("arange add and cmp", lambda a: (
                a + np.arange(a.shape[0], dtype=np.float64),
                np.count_nonzero(a > np.arange(a.shape[0], dtype=np.float64)),
            ), 1, 0, (), True),
        )),
    Law(name="symbolic-sum-const-f64", kind=Kind.REJECTED,
        statement="sum(full(n, c)) = n * c",
        condition="float64 addition is not associative; n * c differs from NumPy's pairwise sum",
        holds_on=frozenset(),
        written=lambda x: np.array([np.sum(np.full(1000, x[0], dtype=np.float64))], dtype=np.float64),
        computed=lambda x: np.array([1000.0 * x[0]], dtype=np.float64),
        arrays=1,
        counterexample=((0.1,),)),
    Law(name="dict-palette-ufunc", kind=Kind.COMPRESSED,
        statement="unary and scalar elementwise ufuncs on Dictionary run on palette in O(|D|)",
        condition="matching output dtype; unused-slot FP warnings suppressed when palette_exact=False",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("dict palette math", lambda a: np.exp(a) * 2.0 + 1.0, 1, 0, (), True),
        )),
    Law(name="dict-set-ops", kind=Kind.COMPRESSED,
        statement="unique, isin, min, max, any, all run in O(|D|) on Dictionary",
        condition="restricted to used palette entries when palette_exact=False",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("dict set ops", lambda a: (np.min(a), np.max(a), np.any(a), np.all(a)), 1, 0, (), True),
        )),
    Law(name="dict-sum-int", kind=Kind.COMPRESSED,
        statement="integer sum on Dictionary is one byte-shuffle pass over the codes or bincount(codes) @ palette",
        condition="integer or bool dtype only (modulo-width exact)",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("dict int sum", lambda a: np.sum(np.asarray(a, dtype=np.int64)), 1, 0, (), True),
        )),
    Law(name="rle-elementwise", kind=Kind.COMPRESSED,
        statement="unary and scalar elementwise ufuncs on RLE run on values in O(R)",
        condition="matching output dtype",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("rle scalar math", lambda a: np.abs(a) + 1.0, 1, 0, (), True),
        )),
    Law(name="rle-reduce-exact", kind=Kind.COMPRESSED,
        statement="min, max, any, all, count_nonzero, unique, and integer sum/cumsum run in O(R)",
        condition="non-empty for min/max; integer/bool dtype for sum and cumsum",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("rle exact reductions", lambda a: (np.min(a), np.max(a), np.any(a), np.all(a), np.count_nonzero(a)), 1, 0, (), True),
        )),
    Law(name="dict-sum-f64", kind=Kind.REJECTED,
        statement="sum(palette[codes]) = bincount(codes) @ palette",
        condition="float64 addition is not associative; grouped sum differs from NumPy's pairwise sum",
        holds_on=frozenset(),
        written=lambda x: np.array([np.sum(np.array([1.0, x[0], -1.0], dtype=np.float64)[np.array([0, 2, 1, 1, 1, 1, 1, 1])])], dtype=np.float64),
        computed=lambda x: np.array([np.dot(np.array([1.0, x[0], -1.0], dtype=np.float64), np.array([1.0, 6.0, 1.0], dtype=np.float64))], dtype=np.float64),
        arrays=1,
        counterexample=((1e-16,),)),
    Law(name="rle-sum-f64", kind=Kind.REJECTED,
        statement="sum(rle(values, lengths)) = dot(values, lengths)",
        condition="float64 addition is not associative; run-weighted sum differs from NumPy's pairwise sum",
        holds_on=frozenset(),
        written=lambda x: np.array([np.sum(np.repeat(np.array([1.0, x[0], -1.0], dtype=np.float64), np.array([1, 6, 1])))], dtype=np.float64),
        computed=lambda x: np.array([np.dot(np.array([1.0, x[0], -1.0], dtype=np.float64), np.array([1.0, 6.0, 1.0], dtype=np.float64))], dtype=np.float64),
        arrays=1,
        counterexample=((1e-16,),)),
    Law(name="bitpacked-fused-scan", kind=Kind.COMPRESSED,
        statement="int64 sum, argmin, argmax, scalar comparisons, clip, and sorted searchsorted run directly on FOR/DELTA blocks",
        condition="int64 data with block-packed FOR or DELTA encoding; non-empty for argmin/argmax; sorted for searchsorted",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("bitpacked scan ops", lambda a: (np.sum(a), np.argmin(a), np.argmax(a)), 1, 0, (), True),
        )),
    Law(name="decimal-cmp-bitpacked", kind=Kind.COMPRESSED,
        statement="scalar and range comparisons and unary FP predicates on decimal float64 run directly on bit-packed integers",
        condition="native float64 data with opt-in encode_decimal; exceptions are patched with IEEE-754 comparisons",
        limits=(Limit.MIN_ELEMENTS,),
        programs=(
            Program("decimal cmp", lambda a: (a > 10.0, np.isnan(a)), 1, 0, (), True),
        )),
    Law(name="alp-sum-direct", kind=Kind.REJECTED,
        statement="sum(alp(x)) = sum(scaled_int_mantissas) / 10**e",
        condition="decimal float64 scaling is not exact under binary float64 addition; direct scaled integer sum differs from NumPy pairwise sum",
        holds_on=frozenset(),
        written=lambda x: np.array([np.sum(np.array([1.0, x[0], x[0], x[0], -1.0], dtype=np.float64))], dtype=np.float64),
        computed=lambda x: np.array([np.sum(np.rint(np.array([1.0, x[0], x[0], x[0], -1.0], dtype=np.float64) * 10.0).astype(np.int64)) / 10.0], dtype=np.float64),
        arrays=1,
        counterexample=((0.1,),)),
)


def architecture() -> Architecture | None:
    """Return this machine's architecture.

    Returns:
        The architecture, or None for a machine that is neither: no law holds there, as no kernel exists there.
    """
    return _MACHINES.get(platform.machine().lower())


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


def mapping(table: Table) -> dict[Any, Any]:
    """Build one of `fuse.py`'s tables that maps a key to a value.

    Args:
        table: The table: SCALED or IN_PLACE.

    Returns:
        Key -> value, of every entry the laws that hold on this machine give that table, in the laws' order.
    """
    return {key: value for law in LAWS if law.table == table and holds_here(law) for key, value in law.entries}


def members(table: Table) -> tuple[Any, ...]:
    """Build one of `fuse.py`'s tables that is a set of keys.

    Args:
        table: The table: SQUARE_EXPONENTS, COMMUTATIVE or WHOLE_SCALARS.

    Returns:
        The keys the laws that hold on this machine give that table, in the laws' order.
    """
    return tuple(key for law in LAWS if law.table == table and holds_here(law) for key, _ in law.entries)


def owner(table: Table, key: Any) -> Law | None:
    """Find the law an entry of a table comes from.

    Args:
        table: The table.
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
    if bool(law.entries) != (law.table is not None):
        return "a table needs entries, and entries a table"
    if law.kind is not Kind.CANDIDATE and law.flagged is not None:
        return "only a candidate has operands on which its sides' flags differ"
    if law.kind is Kind.CANDIDATE:
        return _refuse_candidate(law)
    if law.kind in (Kind.FUSION, Kind.COMPRESSED):
        if not law.programs or not any(program.fused for program in law.programs):
            return "a fusion or compressed law needs a program the layer applies"
        if law.written is not None or law.computed is not None:
            return "a fusion or compressed law has programs, not sides"
    elif law.written is None or law.computed is None or not law.arrays:
        return "it needs both sides, and an array for them to read"
    if law.kind is Kind.REJECTED:
        if law.holds_on or law.table is not None or law.counterexample is None:
            return "a rejected equation holds nowhere, gives no table an entry and has a counterexample"
        return None
    if not law.holds_on:
        return "it holds on no architecture"
    if law.holds_on != BOTH and law.counterexample is None:
        return "a law that holds on one architecture needs what shows on the other"
    if bool(law.limits) == bool(law.unlimited):
        return "it needs limits, or the reason it has none, and not both"
    return None


def _refuse_candidate(law: Law) -> str | None:
    """Say what the record of a law that is not applied lacks.

    Args:
        law: A record of `Kind.CANDIDATE`.

    Returns:
        The reason it cannot be checked, or None for a record that can.
    """
    if law.table is not None or law.limits or law.unlimited or law.counterexample is not None or law.programs:
        return "a candidate gives no table an entry, and has no limit, program or counterexample: nothing applies it"
    if law.written is None or law.computed is None or not law.arrays:
        return "it needs both sides, and an array for them to read"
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

    # The law's name.
    name: str
    # Its kind.
    kind: Kind
    # Whether the layer applies the law on this machine.
    applied: bool
    # The law in one line.
    statement: str


def rows() -> list[Row]:
    """Describe every record for the listing.

    Returns:
        A row for each, in the registry's order.
    """
    return [Row(law.name, law.kind, holds_here(law), law.statement) for law in LAWS]


def render() -> str:
    """Write the registry as a table.

    Returns:
        One line for each law: its name, its kind, whether the layer applies it on this machine, and what it says.
    """
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                              trim_blocks=True, lstrip_blocks=True)
    here = architecture()
    machine = here if here is not None else platform.machine().lower()
    return environment.get_template(LISTING_TEMPLATE).render(rows=rows(), architecture=machine).strip("\n")


def main() -> None:
    """List the laws, and which of them the layer applies on this machine."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("%s", render())


if __name__ == "__main__":
    # Imported here: `fuse.py` imports this module for every program, and only the listing has a command line.
    import typer

    typer.run(main)
