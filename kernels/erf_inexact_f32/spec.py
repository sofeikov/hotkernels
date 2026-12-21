"""Error function: `scipy.special.erf(x)` for float32 data, within 2 ULP.

`out[i]` is `erf(x[i])` using a clean-room odd-symmetry approximation:
  - `|x| < 2^-12`: `x * (C0_HI + C0_LO)` (`2/sqrt(pi)`)
  - `2^-12 <= |x| < 1.0f`: degree-5 minimax polynomial in `x^2`
  - `1.0f <= |x| < 3.9192059f`: `1 - exp(-x^2) * erfcx(|x|)` with exact
    `TwoProd`, degree-6 `exp`, and `[3/4]` rational `erfcx`
  - `|x| >= 3.9192059f`: `+-1.0f`
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `scipy.special.erf` on float32, in ULP.
ALLOWED_ULP = 2
# Bits of a float32.
BITS = 32
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary inputs.
EDGE_SEED = 6302
# Timing range covering the non-saturated domain.
RANDOM_LO, RANDOM_HI = -4.0, 4.0


def oracle(x):
    """Return `scipy.special.erf(x)`."""
    import scipy.special as sp

    return sp.erf(x)


def _bits(base):
    """Value class: scrambled bit patterns covering all exponents and NaN payloads."""
    raw = base.view(np.uint32)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint32(MIX)
    mixed ^= mixed >> np.uint32(MIX_SHIFT)
    return mixed.view(np.float32).copy()


def _spread(base):
    """Value class: signed values with exponents spanning the full float32 range."""
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values around +-2^-12, +-1.0f, +-3.9192059f, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-4.5, 4.5, n).astype(np.float32)
    sat = np.float32(3.9192059)
    pts = np.array([
        0.0, -0.0, 2.0**-12, -2.0**-12,
        np.nextafter(np.float32(2.0**-12), np.float32(0.0)),
        1.0, -1.0, np.nextafter(np.float32(1.0), np.float32(0.0)),
        np.nextafter(np.float32(1.0), np.float32(2.0)),
        sat, -sat, np.nextafter(sat, np.float32(0.0)), np.nextafter(sat, np.float32(5.0)),
        np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        float("inf"), float("-inf"),
    ], dtype=np.float32)
    count = min(n, len(pts))
    out[:count] = pts[:count]
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-4, 4]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n).astype(np.float32)}


def _black_scholes(rng, n):
    """Build standard normal timing inputs matching float32 Black-Scholes."""
    return {"x": rng.standard_normal(n).astype(np.float32)}


KERNEL = Kernel(
    name="erf_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "black_scholes": _black_scholes},
)
