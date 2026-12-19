"""Logarithm of 1 + x: `np.log1p(x)` for float64 data, within 1 ULP.

`out[i]` is `log(1 + x[i])` within 1 ULP of `np.log1p(x)` using exact
`FastTwoSum(2.0, x)` for `x in (sqrt(2)/2 - 1, sqrt(2) - 1)` and
`TwoSum(1.0, x)` correction outside, sharing `log_inexact_f64`'s degree-21 odd
minimax polynomial.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.log1p`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for boundary inputs around 0, -1, switch thresholds, and 2^53.
EDGE_SEED = 5723


def oracle(x):
    """Return `np.log1p(x)`."""
    return np.log1p(x)


def _bits(base):
    """Value class: scrambled bit patterns covering all exponents and NaN payloads."""
    raw = base.view(np.uint64)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint64(MIX)
    mixed ^= mixed >> np.uint64(MIX_SHIFT)
    return mixed.view(np.float64).copy()


def _spread(base):
    """Value class: signed values with exponents spanning the entire float64 range."""
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values around 0, -1, sqrt(2)/2 - 1, sqrt(2) - 1, 2^53, subnormals, and inf."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-0.99, 10.0, n)
    lo = np.sqrt(0.5) - 1.0
    hi = np.sqrt(2.0) - 1.0
    pts = [
        0.0, -0.0, -1.0, -2.0, np.nextafter(-1.0, 0.0), np.nextafter(-1.0, -2.0),
        lo, hi, np.nextafter(lo, -1.0), np.nextafter(lo, 1.0),
        np.nextafter(hi, 0.0), np.nextafter(hi, 2.0),
        2.0**53, np.nextafter(2.0**53, 0.0), 1e-16, -1e-16,
        5e-324, -5e-324, np.inf, -np.inf, np.finfo(np.float64).max,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs in [-0.5, 5.0]."""
    return {"x": rng.uniform(-0.5, 5.0, n)}


def _small(rng, n):
    """Build timing inputs in [-0.25, 0.25] exercising the direct small path."""
    return {"x": rng.uniform(-0.25, 0.25, n)}


KERNEL = Kernel(
    name="log1p_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "small": _small},
)
