"""Mean of a float64 array, skipping NaN: `np.nanmean(x)`, NumPy's result bit for bit.

`np.nanmean` is Python code (`numpy/lib/_nanfunctions_impl.py`, the same in
NumPy 2.3 to 2.5). For a float64 array it

1. copies the array and writes +0.0 over every NaN (`_replace_nan(a, 0)`),
2. counts the elements that are not NaN, exactly, as an integer,
3. sums the copy with `np.sum`, which is NumPy's pairwise summation over the
   whole buffer (see `kernels/sum_f64/spec.py`): `0 + pairwise(copy)`,
4. divides the sum by the count converted to a double.

So the result is `(0 + pairwise(z)) / count`, where `z[i]` is `x[i]`, or +0.0
where `x[i]` is a NaN. The zeros are added in place of the NaNs: they are
part of the order, and a NaN beside a -0.0 makes a sum of zeros +0.0. A
kernel makes the same additions in the same order on `z`, and the one
division.

Every input is in the domain. No NaN of the input reaches an addition, so
every NaN the arithmetic makes is the processor's default NaN, made the same
way NumPy's arithmetic makes it: from infinities of both signs, or from 0 / 0
when every element is NaN (NumPy then warns "Mean of empty slice", which is
the binding's to leave to NumPy).

The judge sweeps every size to 65, then powers of two and their neighbours,
which puts NaNs on both sides of every boundary of NumPy's blocks of 8 and
128 elements.
"""
import warnings

import numpy as np

from judge.spec import In, Kernel, Size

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
# The values of `zeros_nan`: zeros of both signs and NaN, so that the sign of
# a zero sum depends on where the NaNs are.
ZERO_NAN_VALUES = np.array([-0.0, -0.0, 0.0, np.nan])
# `offset` adds this to every element: the sum then depends on its order in
# every bit, and a deviation is small beside the mean.
OFFSET = 1e6
# `nan_runs` makes runs of this many NaNs and as many numbers in turn: a
# length that is neither a multiple of 8 nor a divisor of 128.
RUN = 37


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
    """Value class: numbers far from zero with a NaN in five, so every rounding of the sum shows."""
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


def oracle(x):
    """NumPy's mean of the elements of x that are not NaN.

    Args:
        x: The input array, float64, at least one element.

    Returns:
        `np.nanmean(x)` as a float64 scalar: NaN when every element is NaN.
        NumPy's warnings are silenced; the binding leaves those calls to it.
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x)


KERNEL = Kernel(
    name="nanmean_f64",
    returns="f64",
    args=[In("x", "f64", classes=X_CLASSES), Size("n")],
    oracle=oracle,
    min_n=1,
)
