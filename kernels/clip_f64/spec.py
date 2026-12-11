"""Clamp to a range: `np.clip(x, LO, HI)` for float64 data.

`out` does not overlap `x`, not even as `x` itself: in place the ARM64
kernels redo part of the array from `x` after storing to `out` and give a
wrong zero or NaN (issue 7). The binding clips in place through a buffer of
its own.

The kernel is defined for `lo <= hi` with neither bound NaN. Outside that
NumPy returns `hi` for every non-NaN element (reversed bounds) or NaN (a NaN
bound) and `naive.c` does not, so whatever calls the kernel must send such
calls to NumPy.

The judge checks the pairs of bounds in SCALAR_SETS as well as the default pair,
and a few pairs it draws at random on every run (`draw_scalars`), each with data on and a few steps either side of the two bounds (`x=edges`),
and times the default pair and `zero_lo`, each on the three kinds of data in
DISTRIBUTIONS. Negative zeros are among them because a zero lower bound is the one
case where NumPy's result depends on the sign of a zero element, and a kernel
that is fast for such a bound has to do something about them.

A NaN element comes out as it went in, bits and all, as NumPy's clip leaves
it: a payload, a sign and a signalling NaN's quiet bit. The judge tries `x`
with each (`nan_patterns`). A signalling NaN is what the ARM64 kernels' fast
paths watch the floating-point status register for.
"""
import numpy as np

from judge.draws import any_float, float_range
from judge.spec import NAN_PATTERNS, In, Kernel, Out, Scalar, ScalarSet, Size

LO, HI = -0.5, 0.5

# A denormal magnitude and one near the largest finite value of the type.
TINY, BIG = 1e-310, 1e308

# Further pairs of bounds, all with lo <= hi. The zero bounds matter most:
# NumPy keeps the sign of a zero element that a bound of the other sign would
# otherwise replace, and `np.clip(x, 0, 1)` is probably the commonest call.
SCALAR_SETS = [
    ScalarSet("zero_lo", {"lo": 0.0, "hi": 1.0}, timed=True),
    ScalarSet("neg_zero_lo", {"lo": -0.0, "hi": 1.0}),
    ScalarSet("zero_hi", {"lo": -1.0, "hi": 0.0}),
    ScalarSet("neg_zero_hi", {"lo": -1.0, "hi": -0.0}),
    ScalarSet("both_zero", {"lo": 0.0, "hi": 0.0}),
    ScalarSet("zeros_apart", {"lo": -0.0, "hi": 0.0}),
    ScalarSet("equal", {"lo": 0.25, "hi": 0.25}),
    ScalarSet("infinite", {"lo": float("-inf"), "hi": float("inf")}),
    ScalarSet("half_open", {"lo": 0.5, "hi": float("inf")}),
    ScalarSet("denormal", {"lo": -TINY, "hi": TINY}),
    ScalarSet("wide", {"lo": -BIG, "hi": BIG}),
]


# Share of elements that are -0.0 in the "sparse_negative_zeros" timing data.
SPARSE_NEGATIVE_ZERO_SHARE = 0.001


def _random(rng, n):
    """Timing data: normally distributed values, none of them a zero."""
    return {"x": rng.standard_normal(n).astype(np.float64)}


def _sparse_negative_zeros(rng, n):
    """Timing data: normally distributed values with an occasional -0.0."""
    x = rng.standard_normal(n).astype(np.float64)
    x[rng.random(n) < SPARSE_NEGATIVE_ZERO_SHARE] = -0.0
    return {"x": x}


def _rounded(rng, n):
    """Timing data: normal values rounded to integers, as counts or labels are.

    Rounding a value between -0.5 and 0 gives -0.0, so about a fifth of the
    elements are negative zeros and another fifth positive zeros.
    """
    return {"x": np.round(rng.standard_normal(n)).astype(np.float64)}


DISTRIBUTIONS = {
    "random": _random,
    "sparse_negative_zeros": _sparse_negative_zeros,
    "rounded": _rounded,
}


def oracle(x, lo, hi):
    """x with every element below lo raised to lo and every element above hi lowered to hi."""
    return np.clip(x, lo, hi)


def bounds(lo, hi):
    """The values where clipping starts: the two bounds, around which the judge places values of `x`.

    Args:
        lo: The lower bound, as the oracle receives it.
        hi: The upper bound, as the oracle receives it.

    Returns:
        The two bounds.
    """
    return [lo, hi]


# Shares of the drawn sets: bounds that are an ordinary finite range, and,
# of the rest, bounds made equal. The others are two values of any kind,
# infinities and denormals included, in order.
DRAWN_RANGE_SHARE = 0.3
DRAWN_EQUAL_SHARE = 0.1
# Share of the bounds of a drawn set replaced by a zero of random sign, since a
# zero bound is the one case where NumPy's result depends on the sign of a zero.
DRAWN_ZERO_SHARE = 0.15


def _bound(rng):
    """Draw one bound: a signed zero DRAWN_ZERO_SHARE of the time, otherwise any f64 that is not NaN."""
    if rng.random() < DRAWN_ZERO_SHARE:
        return -0.0 if rng.random() < 0.5 else 0.0
    return any_float(rng, np.float64)


def draw_scalars(rng):
    """Draw a pair of bounds at random, inside the kernel's domain: `lo <= hi`, neither NaN.

    Two zeros of different signs count as equal, and stay in the order they
    were drawn in, so `lo` may be +0.0 with `hi` -0.0, which the binding sends
    as it sends any other pair that is not reversed.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"lo": lower bound, "hi": upper bound}, each exact in f64.
    """
    if rng.random() < DRAWN_RANGE_SHARE:
        lo, hi = float_range(rng, np.float64)
        return {"lo": lo, "hi": hi}
    lo = _bound(rng)
    hi = lo if rng.random() < DRAWN_EQUAL_SHARE else _bound(rng)
    if hi < lo:
        lo, hi = hi, lo
    return {"lo": lo, "hi": hi}


KERNEL = Kernel(
    name="clip_f64",
    returns="void",
    args=[In("x", "f64", edges=bounds), Out("out", "f64", alias="x", on=("x86_64",)), Size("n"),
          Scalar("lo", "f64", LO), Scalar("hi", "f64", HI)],
    oracle=oracle,
    scalar_sets=SCALAR_SETS,
    draw_scalars=draw_scalars,
    distributions=DISTRIBUTIONS,
)
