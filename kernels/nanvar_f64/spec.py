"""Variance of a float64 array, skipping NaN: `np.nanvar(x, ddof=ddof)`, NumPy's result bit for bit.

`np.nanvar` is Python code (`numpy/lib/_nanfunctions_impl.py`, the same in
NumPy 2.3 to 2.5), and `np.nanstd` is the square root of its result, which a
binding takes with one correctly rounded `sqrt`. For a float64 array
`np.nanvar`

1. copies the array and writes +0.0 over every NaN (`_replace_nan(a, 0)`),
2. counts the elements that are not NaN, exactly, as an integer,
3. sums the copy with NumPy's pairwise summation, `0 + pairwise(copy)` (see
   `kernels/sum_f64/spec.py`), and divides the sum by the count converted to
   a double: the mean, exactly as `np.nanmean` forms it
   (`kernels/nanmean_f64/spec.py`);
4. subtracts the mean from every element of the copy, writes +0.0 over the
   NaNs' places again and squares each element in place: `d = x - mean`,
   then `d * d`, two roundings, never fused;
5. sums the squares in the same pairwise order, `0 + pairwise(squares)`;
6. forms `dof = count - ddof` in int64 and, when it is above zero, returns the
   sum divided by `dof` converted to a double; otherwise NaN, the positive
   quiet NaN `np.nan` (NumPy then warns "Degrees of freedom <= 0").

The zeros are added in place of the NaNs in both sums: they are part of the
order. The judge gives `ddof` the values from -1 to more than any count it
makes in its scalar sets, and draws others of either sign up to 2**32 in
magnitude, all the binding passes; `count - ddof` never overflows for those.

Every input is in the domain. No NaN of the input reaches an operation, so
every NaN the arithmetic makes is the processor's default NaN, made as
NumPy's arithmetic makes it: from infinities in the input, or from 0 / 0 for
the mean when every element is NaN, which then meets only places written
over with zeros.

The judge sweeps every size to 65, then powers of two and their neighbours,
which puts NaNs on both sides of every boundary of NumPy's blocks of 8 and
128 elements.
"""
import warnings

import numpy as np

from judge.draws import signed_log_uniform_int
from judge.spec import In, Kernel, Scalar, ScalarSet, Size

# The value classes pick from tables with the default random array. Scaled by
# this and cut to whole numbers, its normally distributed elements make
# integers that are spread evenly over any small modulus.
PICK_SCALE = 1e6
# In `nan_dense`, all but one of every DENSE_CYCLE elements is a NaN.
DENSE_CYCLE = 10
# Bit patterns of NaNs that differ in sign, payload and quietness: np.isnan
# takes them all, so each must count as missing.
NAN_PATTERNS = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001,
                         0xFFF0000000000001, 0x7FFFFFFFFFFFFFFF, 0xFFF8000000000123], np.uint64)
# In `nan_kinds`, NAN_PICKS of every NAN_CYCLE elements are a NaN.
NAN_PICKS, NAN_CYCLE = 2, 5
# The values of `zeros_nan`: zeros of both signs and NaN.
ZERO_NAN_VALUES = np.array([-0.0, -0.0, 0.0, np.nan])
# `offset` adds this to every element: the deviations are then small beside
# the mean, and the two roundings of each square show in the result.
OFFSET = 1e6
# `nan_runs` makes runs of this many NaNs and as many numbers in turn: a
# length that is neither a multiple of 8 nor a divisor of 128.
RUN = 37

# Delta degrees of freedom of the default set: NumPy's default, the
# population variance.
DEFAULT_DDOF = 0
# Further values: the sample variance, more than one, a negative one (NumPy
# takes any int), and one above every count the judge makes, which gives NaN
# everywhere.
CHECKED_DDOF = (1, 2, -1, 100_000_000)


def _nan_dense(base):
    """Value class: nine NaNs in ten, the numbers among them at irregular places."""
    picks = np.abs(base * PICK_SCALE).astype(np.int64)
    return np.where(picks % DENSE_CYCLE != 0, np.nan, base)


def _nan_kinds(base):
    """Value class: numbers mixed with NaNs of several signs, payloads and quietness."""
    picks = np.abs(base * PICK_SCALE).astype(np.int64)
    nans = NAN_PATTERNS[picks % len(NAN_PATTERNS)].view(np.float64)
    return np.where(picks % NAN_CYCLE < NAN_PICKS, nans, base)


def _zeros_nan(base):
    """Value class: zeros of both signs and NaNs only."""
    return ZERO_NAN_VALUES[np.abs(base * PICK_SCALE).astype(np.int64) % len(ZERO_NAN_VALUES)]


def _offset(base):
    """Value class: numbers far from zero with a NaN in five, so every rounding shows."""
    picks = np.abs(base * PICK_SCALE).astype(np.int64)
    return np.where(picks % NAN_CYCLE == 0, np.nan, base + OFFSET)


def _nan_runs(base):
    """Value class: runs of RUN NaNs and RUN numbers in turn, starting with NaNs."""
    return np.where((np.arange(len(base)) // RUN) % 2 == 0, np.nan, base)


# Value classes of `x`, next to the general float ones (which include
# `nan_all`, `nan_some` and `nan_at`).
X_CLASSES = {
    "nan_dense": _nan_dense,
    "nan_kinds": _nan_kinds,
    "zeros_nan": _zeros_nan,
    "offset": _offset,
    "nan_runs": _nan_runs,
}


def scalar_sets():
    """Return one scalar set per further value of ddof; the names spell a minus as `minus_`."""
    return [ScalarSet(f"ddof_{d}".replace("-", "minus_"), {"ddof": d}) for d in CHECKED_DDOF]


def oracle(x, ddof):
    """NumPy's variance of the elements of x that are not NaN.

    Args:
        x: The input array, float64, at least one element.
        ddof: Delta degrees of freedom: the divisor is the count less this.

    Returns:
        `np.nanvar(x, ddof=ddof)` as a float64 scalar: NaN when the count
        does not exceed ddof. NumPy's warnings are silenced; the binding
        leaves those calls to it.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanvar(x, ddof=int(ddof))


# The values of ddof a drawn set takes: the binding passes those up to 2**32 in
# magnitude, for which `count - ddof` is exact in int64 and in a double.
DRAWN_DDOF = (-(2**32), 2**32)


def draw_scalars(rng):
    """Draw a ddof at random, by scale and of either sign, up to DRAWN_DDOF in magnitude.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"ddof": delta degrees of freedom}.
    """
    return {"ddof": signed_log_uniform_int(rng, *DRAWN_DDOF)}


KERNEL = Kernel(
    name="nanvar_f64",
    returns="f64",
    args=[In("x", "f64", classes=X_CLASSES), Size("n"), Scalar("ddof", "i64", DEFAULT_DDOF)],
    oracle=oracle,
    min_n=1,
    scalar_sets=scalar_sets(),
    draw_scalars=draw_scalars,
)
