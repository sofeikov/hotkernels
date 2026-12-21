"""Logistic sigmoid: `scipy.special.expit(x)` for float64 data, within 4 ULP.

`out[i]` is `1 / (1 + exp(-x[i]))`:
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags
  - `|x| < 2^-55`: `0.5`
  - `x >= 36.736800569677108`: `1.0`
  - `x <= -709.78271289338409`: `+0.0` (matches SciPy's exact flush boundary)
  - `-708.0 <= x < 36.736800569677108`: Cody-Waite + degree-11 minimax `exp(-x)`
    with `FastTwoSum(1.0, r)`, then `1.0 / (1.0 + e)`
  - `-709.78271289338397 <= x < -708.0`: scalar slow path splits
    `2^k = 2^(k + 512) * 2^-512` to compute exact subnormals

The kernel stays within 2 ULP of exact `expit`, while `scipy.special.expit`
deviates up to 2 ULP in the opposite direction, so `ALLOWED_ULP` is 4.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `scipy.special.expit`, in ULP.
ALLOWED_ULP = 4
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary inputs.
EDGE_SEED = 6305
# Timing range covering ML logits.
RANDOM_LO, RANDOM_HI = -10.0, 10.0


def oracle(x):
    """Return `scipy.special.expit(x)`."""
    import scipy.special as sp

    return sp.expit(x)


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
    """Value class: values around +-2^-55, 36.7368, -708..-709.783, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-40.0, 40.0, n)
    pts = [
        0.0, -0.0, 2.0**-55, -2.0**-55, np.nextafter(2.0**-55, 0.0),
        36.736800569677101, 36.736800569677108, 40.0,
        -708.0, -708.5, -709.0, -709.78271289338397, -709.78271289338409, -710.0, -745.0,
        5e-324, -5e-324, np.inf, -np.inf,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-10, 10]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n)}


def _logits(rng, n):
    """Build standard normal timing inputs."""
    return {"x": rng.standard_normal(n)}


KERNEL = Kernel(
    name="expit_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "logits": _logits},
)
