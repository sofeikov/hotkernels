"""Natural logarithm: `np.log(x)` for float64 data, within 1 ULP.

`out[i]` is `log(x[i])` within 1 ULP of `np.log(x)` using a clean-room
table-free normalization into `[sqrt(2)/2, sqrt(2)]` and a degree-21 odd
minimax polynomial in `u = (m - 1) / (m + 1)`.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.log`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for boundary inputs around 1.0, sqrt(2)/2, sqrt(2), subnormals, and <= 0.
EDGE_SEED = 5722


def oracle(x):
    """Return `np.log(x)`."""
    return np.log(x)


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
    """Value class: positive values near 1, sqrt(2)/2, sqrt(2), subnormals, zero, negative, and inf."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = np.exp(rng.uniform(-50.0, 50.0, n))
    pts = [
        0.0, -0.0, -1.0, -np.inf, np.inf, 1.0,
        np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0),
        np.sqrt(0.5), np.sqrt(2.0),
        np.nextafter(np.sqrt(0.5), 0.0), np.nextafter(np.sqrt(2.0), 2.0),
        5e-324, -5e-324, np.finfo(np.float64).tiny, np.nextafter(np.finfo(np.float64).tiny, 0.0),
        np.finfo(np.float64).max,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs of positive numbers in [0.01, 100]."""
    return {"x": rng.uniform(0.01, 100.0, n)}


def _wide(rng, n):
    """Build timing inputs spanning exp([-50, 50])."""
    return {"x": np.exp(rng.uniform(-50.0, 50.0, n))}


KERNEL = Kernel(
    name="log_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "wide": _wide},
)
