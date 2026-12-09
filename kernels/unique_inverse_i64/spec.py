"""Each label's place among the distinct values: the inverse of `np.unique(x, return_inverse=True)`.

`table` has `span` elements. The kernel writes `out[i] = table[x[i] - lo]` for
every element of `x` inside `[lo, lo + span)`, and -1 for every element
outside it. That is deliberate, as for the bincount kernels: the kernel is
safe on any input, so no caller has to be trusted. A caller that wants
NumPy's answer reads the smallest and largest element first, counts the
values of the range between them (`unique_counts_i64`), and gives the kernel
a table that numbers the values present in ascending order from 0; every
element is then inside the range, and `out` is the inverse NumPy returns.

The range is tested in unsigned arithmetic: `x` is inside it when
`(uint64)x - (uint64)lo < span`, and its entry is
`table[(uint64)x - (uint64)lo]`. That is defined for every `lo` and `span`,
a range that wraps past the largest int64 included.

The kernel only copies entries of `table`; it makes no assumption about
their values. The kernel is defined for every `span` from 1 up.
"""
import numpy as np

from judge.draws import int_anywhere, log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

# Element type of the labels, of the table and of the inverse: np.intp, which
# is int64 on both platforms the package serves.
DTYPE = np.int64

# What an element outside the range gets.
OUTSIDE = -1

# The default range: ten classes from 0, the multi-class labels of
# scikit-learn's LabelEncoder (docs/unique-design.md).
LO = 0
SPAN = 10

# The smallest and largest int64.
INT64_MIN = int(np.iinfo(DTYPE).min)
INT64_MAX = int(np.iinfo(DTYPE).max)

# Further ranges. The judge checks every one and times `byte_span`.
SCALAR_SETS = [
    # One value only, and the two values of binary labels.
    ScalarSet("one_value", {"span": 1}),
    ScalarSet("binary", {"span": 2}),
    # A range below zero and across it: labels -1 and 1 and their neighbours.
    ScalarSet("negative", {"lo": -8, "span": 11}),
    # The largest range the binding keeps on its stack: 256 values, 2 KB.
    ScalarSet("byte_span", {"lo": -8, "span": 256}, timed=True),
    # A range the size of a large array: 512 KB of table.
    ScalarSet("wide", {"lo": -8, "span": 65536}),
    # Ranges at both ends of int64, and one that wraps past the largest int64
    # to the smallest.
    ScalarSet("bottom", {"lo": INT64_MIN, "span": 4}),
    ScalarSet("top", {"lo": INT64_MAX - 3, "span": 4}),
    ScalarSet("wraps", {"lo": INT64_MAX - 1, "span": 4}),
]

# `near` draws from [NEAR_LO, NEAR_HI): around zero, some values inside each
# narrow range and some outside it.
NEAR_LO, NEAR_HI = -12, 300

# The value every element of `one_value` has.
ONE_VALUE = 5

# The values of `edges`: the first and last value of each range of the
# scalar sets and the values next to them, and the ends of int64.
EDGE_VALUES = np.array([
    -9, -8, -7, -1, 0, 1, 2, 3, 9, 10, 11, 247, 248, 65527, 65528,
    INT64_MIN, INT64_MIN + 1, INT64_MIN + 3, INT64_MIN + 4,
    INT64_MAX - 4, INT64_MAX - 3, INT64_MAX - 1, INT64_MAX,
], DTYPE)

# `high_bits` adds a multiple of HIGH_STEP, from 0 to HIGH_STEPS - 1 times, to
# a label: a value whose low 32 bits are a valid label and which is far
# outside every range unless nothing was added.
HIGH_STEP = 1 << 32
HIGH_STEPS = 3

# Distinct values of the timing distributions: binary labels and ten classes.
BINARY_VALUES = 2
CLASS_VALUES = 10

# The labels of the `gaps` distribution: seven of the ten classes, so that
# the table numbers them with holes, as it does for labels that skip values.
GAP_LABELS = np.array([0, 1, 3, 4, 6, 7, 9], DTYPE)

# The longest table a timing distribution builds: the widest timed range. A
# call with a narrower range reads only the start of it.
TIMED_TABLE = 256


def _labels(base):
    """Value class: binary labels, 0 and 1, from the uniform default array."""
    return np.mod(base, BINARY_VALUES).astype(DTYPE)


def _classes(base):
    """Value class: ten classes, 0 to 9, from the uniform default array."""
    return np.mod(base, CLASS_VALUES).astype(DTYPE)


def _near(base):
    """Value class: uniform in [NEAR_LO, NEAR_HI), from the uniform default array."""
    return (np.mod(base, NEAR_HI - NEAR_LO) + NEAR_LO).astype(DTYPE)


def _one_value(base):
    """Value class: every element is ONE_VALUE."""
    return np.full(base.shape, ONE_VALUE, DTYPE)


def _edges(base):
    """Value class: only the values of EDGE_VALUES, picked by the default array."""
    return EDGE_VALUES[np.mod(base, len(EDGE_VALUES))]


def _high_bits(base):
    """Value class: classes 0 to 9, two in three of them with bits above the low 32 set."""
    return (np.mod(base, CLASS_VALUES) + np.mod(base // CLASS_VALUES, HIGH_STEPS) * HIGH_STEP).astype(DTYPE)


# Value classes of `x`, next to the general integer ones, which are mostly
# large or negative values outside every range. A class receives the default
# random array and no generator, so each derives its values from that array,
# which is uniform over the whole of int64.
X_CLASSES = {
    "labels": _labels,
    "classes": _classes,
    "near": _near,
    "one_value": _one_value,
    "edges": _edges,
    "high_bits": _high_bits,
}


def _ranks(base):
    """Value class: the table of a range whose every value is present, 0, 1, 2 and on."""
    return np.arange(len(base), dtype=DTYPE)


def _ranks_with_gaps(base):
    """Value class: the table of a range with values missing, OUTSIDE for each, numbered in order otherwise."""
    present = np.mod(base, 3) != 0
    return np.where(present, np.cumsum(present) - 1, OUTSIDE).astype(DTYPE)


def _ranks_but_last(base):
    """Value class: 0, 1, 2 and on, but for the last entry, which is OUTSIDE: a table that is almost the identity."""
    table = np.arange(len(base), dtype=DTYPE)
    table[-1] = OUTSIDE
    return table


# Value classes of `table`, next to the general integer ones: the tables the
# binding builds, and one that differs from the identity in its last entry.
TABLE_CLASSES = {
    "ranks": _ranks,
    "ranks_with_gaps": _ranks_with_gaps,
    "ranks_but_last": _ranks_but_last,
}


def oracle(x, table, lo, span):
    """table[x - lo] for each element of x inside [lo, lo + span), OUTSIDE for the others."""
    offset = x.view(np.uint64) - np.uint64(lo % (1 << 64))
    inside = offset < np.uint64(span)
    return np.where(inside, table[np.where(inside, offset, 0).astype(np.int64)], OUTSIDE).astype(DTYPE)


def unique_inverse(x, table, lo, span):
    """The call a user writes, timed as NumPy. Every timing input is inside [lo, lo + span)."""
    return np.unique(x, return_inverse=True)


def _timed_ranks(present):
    """The table the binding builds for the values marked in `present`, padded with OUTSIDE to TIMED_TABLE entries.

    Args:
        present: One bool per value of the range, from its first value.

    Returns:
        The table: the rank of each present value, OUTSIDE for the others.
    """
    table = np.full(TIMED_TABLE, OUTSIDE, DTYPE)
    table[:len(present)] = np.where(present, np.cumsum(present) - 1, OUTSIDE)
    return table


def _binary(rng, n):
    """Timing input: binary labels, 0 and 1, and the table of a range whose every value is present."""
    return {"x": rng.integers(0, BINARY_VALUES, n).astype(DTYPE), "table": np.arange(TIMED_TABLE, dtype=DTYPE)}


def _ten_classes(rng, n):
    """Timing input: ten classes, 0 to 9, and the table of a range whose every value is present."""
    return {"x": rng.integers(0, CLASS_VALUES, n).astype(DTYPE), "table": np.arange(TIMED_TABLE, dtype=DTYPE)}


def _gaps(rng, n):
    """Timing input: seven of the ten classes, and their table with holes for the other three."""
    present = np.isin(np.arange(CLASS_VALUES), GAP_LABELS)
    return {"x": rng.choice(GAP_LABELS, n), "table": _timed_ranks(present)}


# Spans a drawn set takes, by scale: up to twice the widest listed.
DRAWN_SPAN = (1, 2**17)


def draw_scalars(rng):
    """Draw a range at random: a start near zero, near either end of int64 or anywhere, and a span by scale.

    Any start is allowed, a range that wraps past the largest int64 included.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"lo": start, "span": number of values}.
    """
    span = log_uniform_int(rng, *DRAWN_SPAN)
    return {"lo": int_anywhere(rng, INT64_MIN, INT64_MAX), "span": span}


KERNEL = Kernel(
    name="unique_inverse_i64",
    returns="void",
    args=[
        In("x", "i64", classes=X_CLASSES),
        In("table", "i64", len="span", classes=TABLE_CLASSES),
        Out("out", "i64"),
        Size("n"),
        Scalar("lo", "i64", LO),
        Scalar("span", "usize", SPAN),
    ],
    oracle=oracle,
    numpy=unique_inverse,
    # NumPy's `np.unique(x, return_inverse=True)` takes branches that depend on the data, and on the
    # judge's few timing inputs the processor learns them, so NumPy is timed on fresh inputs
    # (docs/numpy-pool-design.md).
    numpy_branches=True,
    scalar_sets=SCALAR_SETS,
    distributions={"binary": _binary, "ten_classes": _ten_classes, "gaps": _gaps},
    draw_scalars=draw_scalars,
)
