"""Complementary error function: `erfc(x)` for float64 data across the full IEEE-754 domain.

`out[i]` is `erfc(x[i])` using a clean-room compensated algorithm:
  - `x <= -5.8635847487551684`: `2.0`
  - `x >= 27.285`: `+0.0`
  - `|x| < 0.5`: `1 - erf(x)` via `FastTwoSum` and degree-8 polynomial in `x^2`
  - `0.5 <= |x| < 3.0`: `exp(-x^2) * erfcx(|x|)` with `TwoProd`, degree-11 `exp`,
    and `[7/7]` rational `erfcx` (negative `x` returns `2.0 - r`)
  - `3.0 <= x < 26.54`: same with `[6/6]` rational for `a * erfcx(a)` in `1/a^2`
  - `26.54 <= x < 27.285`: scalar slow path splits `2^k = 2^(k + 512) * 2^-512`
    to produce accurate subnormals down to `5e-324`
  - `NaN`: integer-quieted `qNaN`, raising zero FP flags

Because `scipy.special.erfc` multiplies `erfcx(x)` by `exp(-x*x)` without
compensated squaring (up to 509 ULP error vs `math.erfc` and early flush at
`x = 26.6417`), this spec's oracle uses `math.erfc` directly. The kernel is
within 4 ULP of exact `erfc(x)`, while libm `math.erfc` on macOS differs from
exact by up to 6 ULP on `[0.5, 3.0)`, so `ALLOWED_ULP = 10` covers both errors
plus worst-case opposing signs.

`out` may alias `x` exactly.
"""
import math

import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from `math.erfc`, in ULP (covers kernel <= 4 ULP + libm <= 6 ULP).
ALLOWED_ULP = 10
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary inputs.
EDGE_SEED = 6303
# Timing range covering both small and tail paths.
RANDOM_LO, RANDOM_HI = -3.0, 6.0


def oracle(x):
    """Return `math.erfc(v)` element-wise as a float64 array."""
    arr = np.asarray(x, dtype=np.float64)
    return np.array([math.erfc(v) for v in arr.tolist()], dtype=np.float64).reshape(arr.shape)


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
    """Value class: values around -5.864, +-0.5, +-3.0, 26.54..27.285, subnormals, and specials."""
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-6.0, 28.0, n)
    pts = [
        0.0, -0.0, 0.5, -0.5, np.nextafter(0.5, 0.0), np.nextafter(0.5, 1.0),
        3.0, -3.0, np.nextafter(3.0, 0.0), np.nextafter(3.0, 4.0),
        -5.8635847487551684, np.nextafter(-5.8635847487551684, 0.0),
        np.nextafter(-5.8635847487551684, -10.0),
        26.54, 26.543258454250985, 26.6, 26.641747557046326, 26.64174755704633,
        26.7, 27.0, 27.2, 27.25, 27.28, 27.285, 28.0,
        5e-324, -5e-324, np.inf, -np.inf,
    ]
    for i, v in enumerate(pts):
        if i < n:
            out[i] = v
    return out


def _random(rng, n):
    """Build timing inputs uniformly distributed in [-3, 6]."""
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n)}


def _tail(rng, n):
    """Build positive tail timing inputs in [3, 26]."""
    return {"x": rng.uniform(3.0, 26.0, n)}


KERNEL = Kernel(
    name="erfc_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "tail": _tail},
)
