"""Hyperbolic tangent: `np.tanh(x)` for float64 data, within 1 ULP.

`out[i]` is `tanh(x[i])` within 1 ULP of `np.tanh(x)` using a clean-room
branchless Pade [5/5] rational for `|x| < 0.75` and `1 - 2/(exp(2|x|) + 1)`
with degree-13 `exp` for `0.75 <= |x| < 19.061547465398498`, with pre-FP
integer masking so `sNaN` and subnormals raise zero flags (matching NumPy on
both ARM64 and x86-64).

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.tanh`, in units in the last place.
# The kernel itself is <= 1 ULP from exact tanh(x); on Linux x86-64, glibc
# tanh(double) (used by naive.c) deviates up to 1.97 ULP from exact while
# NumPy deviates up to 1.13 ULP, so naive.c vs NumPy reaches 2 ULP.
ALLOWED_ULP = 3
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for boundary inputs around the switch and saturation thresholds.
EDGE_SEED = 5721


def oracle(x):
    """Return `np.tanh(x)`."""
    return np.tanh(x)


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
    """Value class: values around 2^-28, 0.75, and saturation (19.061547465398498)."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-20.0, 20.0, n)
    pts = [
        0.0, -0.0, 2**-28, -2**-28, np.nextafter(2**-28, 0.0),
        0.75, -0.75, np.nextafter(0.75, 0.0), np.nextafter(0.75, 1.0),
        19.061547465398498, -19.061547465398498,
        np.nextafter(19.061547465398498, 0.0), np.nextafter(19.061547465398498, 20.0),
        np.inf, -np.inf, 5e-324, -5e-324,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs in [-5, 5], typical of neural nets and ocean models."""
    return {"x": rng.uniform(-5.0, 5.0, n)}


def _small(rng, n):
    """Build timing inputs in [-0.75, 0.75] exercising the Pade [5/5] rational path."""
    return {"x": rng.uniform(-0.75, 0.75, n)}


KERNEL = Kernel(
    name="tanh_inexact_f64",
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
