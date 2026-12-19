"""Tangent: `np.tan(x)` for float64 data, within 1 ULP.

`out[i]` is `tan(x[i])` within 1 ULP of `np.tan(x)` using 4-piece Cody-Waite
reduction modulo `pi/2` (Payne-Hanek for `|x| >= 2^20`), parallel degree-15/16
`sin(r)` and `cos(r)` minimax polynomials with `(hi, lo)` tails, and a single
refined division.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.tan`, in units in the last place.
# The kernel itself is within 0.66 ULP of exact tan(x); macOS ARM64 libm
# deviates up to 2.5 ULP from exact (e.g., at x = 8.112647694052688), so
# 0.66 + 2.5 -> 4 ULP (matching cbrt_inexact_f64).
ALLOWED_ULP = 4
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for boundary inputs near odd multiples of pi/2 and huge arguments.
EDGE_SEED = 5724


def oracle(x):
    """Return `np.tan(x)`."""
    return np.tan(x)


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
    """Value class: values near multiples of pi/2, 2^20 threshold, huge args, subnormals, and inf."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-100.0, 100.0, n)
    pts = [
        0.0, -0.0, np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2,
        np.nextafter(np.pi / 2, 0.0), np.nextafter(np.pi / 2, 2.0),
        np.pi, -np.pi, 3 * np.pi / 2, -1.0,
        2.0**20, -2.0**20, np.nextafter(2.0**20, 0.0), 1e12, 1e100, 1e300,
        5e-324, -5e-324, np.inf, -np.inf,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs in [-pi, pi]."""
    return {"x": rng.uniform(-np.pi, np.pi, n)}


def _wide(rng, n):
    """Build timing inputs in [-1000, 1000] exercising Cody-Waite reduction."""
    return {"x": rng.uniform(-1000.0, 1000.0, n)}


KERNEL = Kernel(
    name="tan_inexact_f64",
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
