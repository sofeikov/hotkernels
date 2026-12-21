"""Error function: `scipy.special.erf(x)` for float64 data, within 6 ULP of SciPy (<= 1-2 ULP from exact).

`out[i]` is `erf(x[i])` using a clean-room odd-symmetry approximation:
  - `|x| < 2^-28`: `x * (C0_HI + C0_LO)` (`2/sqrt(pi)`)
  - `2^-28 <= |x| < 1.0`: degree-11 minimax polynomial in `x^2`
  - `1.0 <= |x| < 5.9215871957945083`: `1 - exp(-x^2) * erfcx(|x|)` with exact
    `TwoProd`, degree-11 `exp`, and `[6/7]` rational `erfcx`
  - `|x| >= 5.9215871957945083`: `+-1.0`
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags

SciPy's `erf` deviates up to 5 ULP from exact near `|x| = 0.47`, so
`ALLOWED_ULP` is 6 when comparing against `scipy.special.erf`.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `scipy.special.erf`, in units in the last place.
ALLOWED_ULP = 6
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary inputs.
EDGE_SEED = 6301
# Timing range covering the non-saturated domain.
RANDOM_LO, RANDOM_HI = -4.0, 4.0


def oracle(x):
    """Return `scipy.special.erf(x)`."""
    import scipy.special as sp

    return sp.erf(x)


def _bits(base):
    """Value class: scrambled bit patterns covering all exponents and NaN payloads."""
    raw = base.view(np.uint64)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint64(MIX)
    mixed ^= mixed >> np.uint64(MIX_SHIFT)
    return mixed.view(np.float64).copy()


def _spread(base):
    """Value class: signed values with exponents spanning the full float64 range."""
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values around +-2^-28, +-1.0, +-5.9215871957945083, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-6.5, 6.5, n)
    sat = 5.9215871957945083
    pts = [
        0.0, -0.0, 2.0**-28, -2.0**-28, np.nextafter(2.0**-28, 0.0),
        0.47192359617980895, -0.47192359617980895,
        1.0, -1.0, np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0),
        sat, -sat, np.nextafter(sat, 0.0), np.nextafter(sat, 10.0),
        5e-324, -5e-324, 2.2250738585072009e-308, -2.2250738585072009e-308,
        np.inf, -np.inf,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-4, 4]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n)}


def _black_scholes(rng, n):
    """Build standard normal timing inputs matching Black-Scholes `w1`/`w2`."""
    return {"x": rng.standard_normal(n)}


KERNEL = Kernel(
    name="erf_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "black_scholes": _black_scholes},
)
