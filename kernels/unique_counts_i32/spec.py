"""How many times each value of a narrow range occurs: the counts of `np.unique(x, return_counts=True)` for int32.

`counts` has `span` elements, and `counts[v - lo]` is how many elements of `x`
equal `v`, for every `v` from `lo` to `lo + span - 1`. Elements outside that
range are ignored.

The range is tested in unsigned 64-bit arithmetic: `x` is counted when
`(uint64_t)(int64_t)x - (uint64_t)lo < span`. Defined for every `span` from 1 up.
"""
import numpy as np

from judge.draws import int_anywhere, log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

DTYPE = np.int32
LO = 0
SPAN = 10

INT32_MIN = int(np.iinfo(DTYPE).min)
INT32_MAX = int(np.iinfo(DTYPE).max)

SCALAR_SETS = [
    ScalarSet("one_value", {"span": 1}),
    ScalarSet("binary", {"span": 2}, timed=True),
    ScalarSet("negative", {"lo": -8, "span": 11}),
    ScalarSet("byte_span", {"lo": -8, "span": 256}, timed=True),
    ScalarSet("thousand", {"lo": 1, "span": 1000}),
    ScalarSet("wide", {"lo": -8, "span": 65536}),
    ScalarSet("bottom", {"lo": INT32_MIN, "span": 4}),
    ScalarSet("top", {"lo": INT32_MAX - 3, "span": 4}),
    ScalarSet("wraps", {"lo": INT32_MAX - 1, "span": 4}),
]

NEAR_LO, NEAR_HI = -12, 1100
ONE_VALUE = 5

EDGE_VALUES = np.array([
    -9, -8, -7, -1, 0, 1, 2, 3, 9, 10, 11, 247, 248, 1000, 1001, 65527, 65528,
    INT32_MIN, INT32_MIN + 1, INT32_MIN + 3, INT32_MIN + 4,
    INT32_MAX - 4, INT32_MAX - 3, INT32_MAX - 1, INT32_MAX,
], DTYPE)

BINARY_VALUES = 2
CLASS_VALUES = 10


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


def oracle(x, lo, span):
    """How many elements of x equal each value from lo to lo + span - 1; the others are ignored."""
    offset = x.astype(np.int64).view(np.uint64) - np.uint64(lo % (1 << 64))
    inside = offset[offset < np.uint64(span)]
    return np.bincount(inside.astype(np.int64), minlength=span).astype(np.int64)


def unique_counts(x, lo, span):
    """The call a user writes, timed as NumPy."""
    return np.unique(x, return_counts=True)


def _binary(rng, n):
    """Timing input: binary labels, 0 and 1."""
    return {"x": rng.integers(0, BINARY_VALUES, n).astype(DTYPE)}


def _ten_classes(rng, n):
    """Timing input: ten classes, 0 to 9."""
    return {"x": rng.integers(0, CLASS_VALUES, n).astype(DTYPE)}


DRAWN_SPAN = (1, 2**17)


def draw_scalars(rng):
    """Draw a range at random; wrapping past INT32_MAX is allowed."""
    span = log_uniform_int(rng, *DRAWN_SPAN)
    return {"lo": int_anywhere(rng, INT32_MIN, INT32_MAX), "span": span}


KERNEL = Kernel(
    name="unique_counts_i32",
    returns="void",
    args=[
        In("x", "i32", classes=X_CLASSES),
        Out("counts", "i64", capacity="span"),
        Size("n"),
        Scalar("lo", "i64", LO),
        Scalar("span", "usize", SPAN),
    ],
    oracle=oracle,
    numpy=unique_counts,
    scalar_sets=SCALAR_SETS,
    distributions={"binary": _binary, "ten_classes": _ten_classes},
    draw_scalars=draw_scalars,
)
