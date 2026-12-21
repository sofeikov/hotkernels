"""Logistic sigmoid: `scipy.special.expit(x)` for float32 data, within 4 ULP.

`out[i]` is `1 / (1 + exp(-x[i]))`:
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags
  - `|x| < 2^-26`: `0.5f`
  - `x >= 16.6355324f`: `1.0f`
  - `x <= -88.7228394f`: `+0.0f` (matches SciPy's exact flush boundary)
  - `2^-26 <= |x| <= 87.0f`: 2-term Cody-Waite + degree-6 minimax `exp(-x)`,
    then `1.0f / (1.0f + e)`
  - `-88.7228394f < x < -87.0f`: scalar slow path evaluates in `float64`

The kernel stays within 2 ULP of exact `expit`, while `scipy.special.expit`
deviates up to 2 ULP in the opposite direction, so `ALLOWED_ULP` is 4.

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `scipy.special.expit` on float32, in ULP.
ALLOWED_ULP = 4
# Bits of a float32.
BITS = 32
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary inputs.
EDGE_SEED = 6306
# Timing range covering ML logits.
RANDOM_LO, RANDOM_HI = -10.0, 10.0


def oracle(x):
    """Return `scipy.special.expit(x)`."""
    import scipy.special as sp

    return sp.expit(x)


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
    """Value class: values around +-2^-26, 16.6355f, -87..-88.723f, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-20.0, 20.0, n).astype(np.float32)
    pts = np.array([
        0.0, -0.0, 2.0**-26, -2.0**-26,
        np.nextafter(np.float32(2.0**-26), np.float32(0.0)),
        16.6355305, 16.6355324, 20.0,
        -87.0, -87.5, -88.0, -88.7228317, -88.7228394, -89.0, -104.0,
        np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal,
        float("inf"), float("-inf"),
    ], dtype=np.float32)
    count = min(n, len(pts))
    out[:count] = pts[:count]
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-10, 10]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n).astype(np.float32)}


def _logits(rng, n):
    """Build standard normal timing inputs."""
    return {"x": rng.standard_normal(n).astype(np.float32)}


KERNEL = Kernel(
    name="expit_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "logits": _logits},
)
