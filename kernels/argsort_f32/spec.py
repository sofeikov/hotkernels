"""Stable sort order: `np.argsort(x, kind="stable")` for float32.

`out[0..n)` receives the indices that sort `x`, equal elements in their
original order. NumPy orders NaN last and calls two elements equal when
neither is less than the other, so `-0.0` and `+0.0` are equal, and so are
any two NaNs, whatever their signs and payloads. A stable sort has one right
answer, and the kernel returns it for every input.

`out` has room for `2n` elements: the result, and `n` of working memory that
the kernel leaves in any state. It is a scratch output, so whatever calls the
kernel owns the buffer and hands on only the first `n` elements.

The kernel is defined for `n` below 2**26.
"""
import numpy as np

from judge.spec import USED_RETURN, In, Kernel, Out, Size, Times

# Elements of working memory and result together, per element of input.
OUT_PER_ELEMENT = 2

# The value classes pick from tables with the default random array. Scaled by
# this and cut to whole numbers, its normally distributed elements make
# integers that are spread evenly over any small modulus.
PICK_SCALE = 1e6
# `zero_signs` holds these values, so every element has equals and the zeros
# of both signs are among them.
TIED_VALUES = np.array([0.0, -0.0, -1.0, 1.0, 2.0], np.float32)
# The whole numbers of `whole` are below this.
WHOLE_RANGE = 1000
# In `nan_kinds`, NAN_PICKS of every NAN_CYCLE elements are a NaN; in
# `specials`, SPECIAL_PICKS of every SPECIAL_CYCLE are a special value.
NAN_PICKS, NAN_CYCLE = 2, 5
SPECIAL_PICKS, SPECIAL_CYCLE = 4, 10
# `nearly_sorted` puts one element in this many out of place, at the end.
UNSORTED_SHARE = 20

# Bit patterns of float32 NaNs that differ in sign and payload. NumPy calls
# them all equal, so a sort must leave them in their original order.
NAN_PATTERNS = np.array([0x7FC00000, 0xFFC00000, 0x7F800001,
                         0xFF800001, 0x7FFFFFFF, 0xFFC00123], np.uint32)

# The values of `specials`: each is one end of the order or a tie across signs.
SPECIAL_VALUES = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0,
                           np.finfo(np.float32).max, -np.finfo(np.float32).max,
                           np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal],
                          np.float32)

# Timing: the scale of the classifier scores (see `_scores`).
SCORE_SHIFT = 1.5


def _nan_kinds(base):
    """Value class: numbers mixed with NaNs of several signs and payloads."""
    picks = np.abs(base.astype(np.float64) * PICK_SCALE).astype(np.int64)
    nans = NAN_PATTERNS[picks % len(NAN_PATTERNS)].view(np.float32)
    return np.where(picks % NAN_CYCLE < NAN_PICKS, nans, base)


def _zero_signs(base):
    """Value class: zeros of both signs among a few other values, so every element has ties."""
    return TIED_VALUES[np.abs(base.astype(np.float64) * PICK_SCALE).astype(np.int64) % len(TIED_VALUES)]


def _specials(base):
    """Value class: the ends of the order and its ties across signs, mixed with numbers."""
    picks = np.abs(base.astype(np.float64) * PICK_SCALE).astype(np.int64)
    special = SPECIAL_VALUES[picks % len(SPECIAL_VALUES)]
    return np.where((picks // len(SPECIAL_VALUES)) % SPECIAL_CYCLE < SPECIAL_PICKS, special, base)


def _whole(base):
    """Value class: whole numbers, whose bits differ only high in the word."""
    return np.floor(np.abs(base) * WHOLE_RANGE % WHOLE_RANGE).astype(np.float32)


def _positive(base):
    """Value class: magnitudes, a narrower window of bits than numbers of both signs."""
    return np.abs(base)


def _nearly_sorted(base):
    """Value class: ascending, with the last few elements out of place."""
    out = np.sort(base)
    tail = max(1, len(out) // UNSORTED_SHARE)
    out[len(out) - tail:] = base[:tail]
    return out


X_CLASSES = {
    "nan_kinds": _nan_kinds,
    "zero_signs": _zero_signs,
    "specials": _specials,
    "whole": _whole,
    "positive": _positive,
    "nearly_sorted": _nearly_sorted,
}


def oracle(x):
    """The indices that sort x, equal elements in their original order."""
    return np.argsort(x, kind="stable")


def _uniform(rng, n):
    """Timing input: uniform in [0, 1)."""
    return {"x": rng.random(n, dtype=np.float32)}


def _scores(rng, n):
    """Timing input: the scores of a binary classifier, as scikit-learn's metrics sort them."""
    labels = rng.integers(0, 2, n)
    scores = 1 / (1 + np.exp(-(rng.standard_normal(n) + SCORE_SHIFT * (labels - 0.5))))
    return {"x": scores.astype(np.float32)}


def _normal(rng, n):
    """Timing input: standard normal, numbers of both signs."""
    return {"x": rng.standard_normal(n, dtype=np.float32)}


KERNEL = Kernel(
    name="argsort_f32",
    returns="usize",  # number of indices written: n
    args=[
        In("x", "f32", classes=X_CLASSES),
        Out("out", "i64", capacity=Times(OUT_PER_ELEMENT), used=USED_RETURN, scratch=True),
        Size("n"),
    ],
    oracle=oracle,
    # NumPy's `np.argsort(x, kind="stable")` takes branches that depend on the data, and on the
    # judge's few timing inputs the processor learns them, so NumPy is timed on fresh inputs
    # (docs/numpy-pool-design.md).
    numpy_branches=True,
    distributions={"uniform": _uniform, "scores": _scores, "normal": _normal},
)
