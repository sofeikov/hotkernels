"""Complementary error function: `scipy.special.erfc(x)` for float32 data, within 2 ULP.

`out[i]` is `erfc(x[i])` using a clean-room algorithm:
  - `x <= -3.8325069f`: `2.0f`
  - `x >= 10.0541954f`: `+0.0f`
  - `|x| < 0.5f`: `1 - erf(x)` via `FastTwoSum` and degree-4 polynomial in `x^2`
  - `0.5f <= |x| < 10.0541954f`: promotes to `float64`, where `x^2` is exact,
    evaluates degree-8 `exp(-x^2)` and `[4/5]` rational `erfcx(|x|)`, mirrors
    for negative `x`, and narrows back to `float32` (exact subnormals, no slow path)
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags

`out` may alias `x` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `scipy.special.erfc` on float32, in ULP.
ALLOWED_ULP = 2
# Bits of a float32.
BITS = 32
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary inputs.
EDGE_SEED = 6304
# Timing range covering both small and tail paths.
RANDOM_LO, RANDOM_HI = -3.0, 6.0


def oracle(x):
    """Return `scipy.special.erfc(x)`."""
    import scipy.special as sp

    return sp.erfc(x)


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
    """Value class: values around -3.833f, +-0.5f, 9.19f..10.055f, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-4.5, 10.5, n).astype(np.float32)
    pts = np.array([
        0.0, -0.0, 0.5, -0.5,
        np.nextafter(np.float32(0.5), np.float32(0.0)),
        np.nextafter(np.float32(0.5), np.float32(1.0)),
        -3.8325069, np.nextafter(np.float32(-3.8325069), np.float32(0.0)),
        9.194549, 9.194550, 9.5, 10.0, 10.0541945, 10.0541954, 10.1,
        np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal,
        float("inf"), float("-inf"),
    ], dtype=np.float32)
    count = min(n, len(pts))
    out[:count] = pts[:count]
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-3, 6]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n).astype(np.float32)}


def _tail(rng, n):
    """Build positive tail timing inputs in [1, 10]."""
    return {"x": rng.uniform(1.0, 10.0, n).astype(np.float32)}


KERNEL = Kernel(
    name="erfc_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "tail": _tail},
)
