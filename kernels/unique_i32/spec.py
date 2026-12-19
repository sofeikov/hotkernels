"""The distinct values of int32 labels: `np.unique(x)` when the values lie in a narrow range.

`out` has `span` elements. The kernel writes the distinct values of `x` that
lie in `[lo, lo + span)` to `out[0:count]` in ascending order and returns
`count`. Elements outside that range are ignored.

The range is tested in unsigned 64-bit arithmetic: `x` is inside it when
`(uint64_t)(int64_t)x - (uint64_t)lo < span`. The kernel is defined for ranges
whose last value, `lo + span - 1`, is at most `INT32_MAX`.

`out` is scratch: the kernel may use all of it as a table before it writes
the values to its front. Only the first `count` elements are compared.

The kernel is defined for every `span` from 1 up within that limit.
"""
import numpy as np

from judge.draws import int_anywhere, log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size, USED_RETURN

# Element type of the labels.
DTYPE = np.int32

# The default range: ten classes from 0.
LO = 0
SPAN = 10

# The smallest and largest int32.
INT32_MIN = int(np.iinfo(DTYPE).min)
INT32_MAX = int(np.iinfo(DTYPE).max)

# The largest range the binding keeps on its stack: 256 values, from below zero.
BYTE_LO = -8
BYTE_SPAN = 256


def _spread(rng, n):
    """Timing input: labels uniform over the whole of `byte_span`'s range of 256 values."""
    return {"x": rng.integers(BYTE_LO, BYTE_LO + BYTE_SPAN, n).astype(DTYPE)}


def _spread_sorted(rng, n):
    """Timing input: the labels of `_spread` in ascending order."""
    return {"x": np.sort(rng.integers(BYTE_LO, BYTE_LO + BYTE_SPAN, n)).astype(DTYPE)}


SCALAR_SETS = [
    ScalarSet("one_value", {"span": 1}),
    ScalarSet("binary", {"span": 2}),
    ScalarSet("negative", {"lo": -8, "span": 11}),
    ScalarSet("byte_span", {"lo": BYTE_LO, "span": BYTE_SPAN}, timed=True,
              timed_distributions={"spread": _spread, "spread_sorted": _spread_sorted}),
    ScalarSet("wide", {"lo": -8, "span": 65536}),
    ScalarSet("bottom", {"lo": INT32_MIN, "span": 4}),
    ScalarSet("top", {"lo": INT32_MAX - 3, "span": 4}),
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
    """The distinct values of x inside [lo, lo + span), ascending; the others are ignored."""
    offset = x.astype(np.int64).view(np.uint64) - np.uint64(lo % (1 << 64))
    return np.unique(x[offset < np.uint64(span)])


def unique(x, lo, span):
    """The call a user writes, timed as NumPy."""
    return np.unique(x)


def _binary(rng, n):
    """Timing input: binary labels, 0 and 1."""
    return {"x": rng.integers(0, BINARY_VALUES, n).astype(DTYPE)}


def _ten_classes(rng, n):
    """Timing input: ten classes, 0 to 9."""
    return {"x": rng.integers(0, CLASS_VALUES, n).astype(DTYPE)}


DRAWN_SPAN = (1, 2**17)


def draw_scalars(rng):
    """Draw a range at random ending at INT32_MAX at the latest."""
    span = log_uniform_int(rng, *DRAWN_SPAN)
    return {"lo": int_anywhere(rng, INT32_MIN, INT32_MAX - (span - 1)), "span": span}


KERNEL = Kernel(
    name="unique_i32",
    returns="usize",
    args=[
        In("x", "i32", classes=X_CLASSES),
        Out("out", "i32", capacity="span", used=USED_RETURN, scratch=True),
        Size("n"),
        Scalar("lo", "i64", LO),
        Scalar("span", "usize", SPAN),
    ],
    oracle=oracle,
    numpy=unique,
    scalar_sets=SCALAR_SETS,
    distributions={"binary": _binary, "ten_classes": _ten_classes},
    draw_scalars=draw_scalars,
)
