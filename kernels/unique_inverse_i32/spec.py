"""Each int32 label's place among the distinct values: the inverse of `np.unique(x, return_inverse=True)`.

`table` has `span` elements. The kernel writes `out[i] = table[x[i] - lo]` for
every element of `x` inside `[lo, lo + span)`, and -1 for every element
outside it.

The range is tested in unsigned 64-bit arithmetic: `x` is inside it when
`(uint64_t)(int64_t)x - (uint64_t)lo < span`. Defined for every `span` from 1 up.
"""
import numpy as np

from judge.draws import int_anywhere, log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

DTYPE = np.int32
TABLE_DTYPE = np.int64
OUTSIDE = -1
LO = 0
SPAN = 10

INT32_MIN = int(np.iinfo(DTYPE).min)
INT32_MAX = int(np.iinfo(DTYPE).max)

SCALAR_SETS = [
    ScalarSet("one_value", {"span": 1}),
    ScalarSet("binary", {"span": 2}),
    ScalarSet("negative", {"lo": -8, "span": 11}),
    ScalarSet("byte_span", {"lo": -8, "span": 256}, timed=True),
    ScalarSet("wide", {"lo": -8, "span": 65536}),
    ScalarSet("bottom", {"lo": INT32_MIN, "span": 4}),
    ScalarSet("top", {"lo": INT32_MAX - 3, "span": 4}),
    ScalarSet("wraps", {"lo": INT32_MAX - 1, "span": 4}),
]

NEAR_LO, NEAR_HI = -12, 300
ONE_VALUE = 5

EDGE_VALUES = np.array([
    -9, -8, -7, -1, 0, 1, 2, 3, 9, 10, 11, 247, 248, 65527, 65528,
    INT32_MIN, INT32_MIN + 1, INT32_MIN + 3, INT32_MIN + 4,
    INT32_MAX - 4, INT32_MAX - 3, INT32_MAX - 1, INT32_MAX,
], DTYPE)

BINARY_VALUES = 2
CLASS_VALUES = 10
GAP_LABELS = np.array([0, 1, 3, 4, 6, 7, 9], DTYPE)
TIMED_TABLE = 256


def _labels(base):
    """Value class: binary labels, 0 and 1."""
    return np.mod(base, BINARY_VALUES).astype(DTYPE)


def _classes(base):
    """Value class: ten classes, 0 to 9."""
    return np.mod(base, CLASS_VALUES).astype(DTYPE)


def _near(base):
    """Value class: uniform in [NEAR_LO, NEAR_HI)."""
    return (np.mod(base, NEAR_HI - NEAR_LO) + NEAR_LO).astype(DTYPE)


def _one_value(base):
    """Value class: every element is ONE_VALUE."""
    return np.full(base.shape, ONE_VALUE, DTYPE)


def _edges(base):
    """Value class: only the values of EDGE_VALUES."""
    return EDGE_VALUES[np.mod(base, len(EDGE_VALUES))]


X_CLASSES = {
    "labels": _labels,
    "classes": _classes,
    "near": _near,
    "one_value": _one_value,
    "edges": _edges,
}


def _ranks(base):
    """Value class: identity table 0, 1, 2, ..."""
    return np.arange(len(base), dtype=TABLE_DTYPE)


def _ranks_with_gaps(base):
    """Value class: table with holes marked OUTSIDE."""
    present = np.mod(base, 3) != 0
    return np.where(present, np.cumsum(present) - 1, OUTSIDE).astype(TABLE_DTYPE)


def _ranks_but_last(base):
    """Value class: identity except the last entry is OUTSIDE."""
    table = np.arange(len(base), dtype=TABLE_DTYPE)
    table[-1] = OUTSIDE
    return table


TABLE_CLASSES = {
    "ranks": _ranks,
    "ranks_with_gaps": _ranks_with_gaps,
    "ranks_but_last": _ranks_but_last,
}


def oracle(x, table, lo, span):
    """table[x - lo] for each element of x inside [lo, lo + span), OUTSIDE for the others."""
    offset = x.astype(np.int64).view(np.uint64) - np.uint64(lo % (1 << 64))
    inside = offset < np.uint64(span)
    return np.where(inside, table[np.where(inside, offset, 0).astype(np.int64)], OUTSIDE).astype(TABLE_DTYPE)


def unique_inverse(x, table, lo, span):
    """The call a user writes, timed as NumPy."""
    return np.unique(x, return_inverse=True)


def _timed_ranks(present):
    """Build a padded rank table for `present`."""
    table = np.full(TIMED_TABLE, OUTSIDE, TABLE_DTYPE)
    table[:len(present)] = np.where(present, np.cumsum(present) - 1, OUTSIDE)
    return table


def _binary(rng, n):
    """Timing input: binary labels, 0 and 1."""
    return {"x": rng.integers(0, BINARY_VALUES, n).astype(DTYPE), "table": np.arange(TIMED_TABLE, dtype=TABLE_DTYPE)}


def _ten_classes(rng, n):
    """Timing input: ten classes, 0 to 9."""
    return {"x": rng.integers(0, CLASS_VALUES, n).astype(DTYPE), "table": np.arange(TIMED_TABLE, dtype=TABLE_DTYPE)}


def _gaps(rng, n):
    """Timing input: seven of ten classes with gaps in the rank table."""
    present = np.isin(np.arange(CLASS_VALUES), GAP_LABELS)
    return {"x": rng.choice(GAP_LABELS, n), "table": _timed_ranks(present)}


DRAWN_SPAN = (1, 2**17)


def draw_scalars(rng):
    """Draw a range at random; wrapping past INT32_MAX is allowed."""
    span = log_uniform_int(rng, *DRAWN_SPAN)
    return {"lo": int_anywhere(rng, INT32_MIN, INT32_MAX), "span": span}


KERNEL = Kernel(
    name="unique_inverse_i32",
    returns="void",
    args=[
        In("x", "i32", classes=X_CLASSES),
        In("table", "i64", len="span", classes=TABLE_CLASSES),
        Out("out", "i64"),
        Size("n"),
        Scalar("lo", "i64", LO),
        Scalar("span", "usize", SPAN),
    ],
    oracle=oracle,
    numpy=unique_inverse,
    numpy_branches=True,
    scalar_sets=SCALAR_SETS,
    distributions={"binary": _binary, "ten_classes": _ten_classes, "gaps": _gaps},
    draw_scalars=draw_scalars,
)
