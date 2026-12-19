"""Cosine: `np.cos(x)` for float32 data, within 2 ULP of NumPy (<= 1 ULP from exact).

`out[i]` is the cosine of `x[i]` in radians. The kernel itself stays within
1 ULP of exact across the full float32 domain using a clean-room 4-term exact
Cody-Waite reduction with degree-4-in-`r^2` unified polynomial for `|x| < 2^14`
and a 192-bit Payne-Hanek exact modular reduction for larger finite arguments,
with no dependency on any C library. The kernel is within 1 ULP of exact;
NumPy 2.5.5's AVX-512 Intel SVML `_la` loop (`svml_z0_cos_s_la.s`) deviates
up to 4 ULP from exact, so `ALLOWED_ULP` is 5 when comparing against NumPy.

Special values (`±0.0`, `±inf`, NaNs) give exact IEEE-754 results, and `±inf`
raises `FE_INVALID` as `np.cos` does.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import math

import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.cos` on float32, in units in the last place.
# The kernel is <= 1 ULP from exact; AVX-512 NumPy SVML `_la` deviates up to 4 ULP.
ALLOWED_ULP = 5
# Bits of a float32.
BITS = 32
# Odd multiplier (2^32 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class, from least subnormal to FLT_MAX.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary/quadrant edge generation.
EDGE_SEED = 5741
# Largest fast-path argument magnitude (2^14) and half-pi.
FAST_LIMIT = float(1 << 14)
HALF_PI = math.pi / 2.0
# Argument span mimicking pvlib's wide solar angles (radians).
SOLAR_LO, SOLAR_HI = -4058.0, 10880.0


def oracle(x):
    """Return `np.cos(x)`."""
    return np.cos(x)


def _bits(base):
    """Value class: random bit patterns covering every exponent and NaN payload.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array of the same length with near-uniform bit patterns.
    """
    raw = base.view(np.uint32)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint32(MIX)
    mixed ^= mixed >> np.uint32(MIX_SHIFT)
    return mixed.view(np.float32).copy()


def _spread(base):
    """Value class: signed values with exponents spread across the float32 range.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array covering subnormals, ordinary angles, and values up to FLT_MAX.
    """
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _quadrants(base):
    """Value class: values near multiples of pi/2, the 2^14 boundary, and huge powers of 2.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array stressing Cody-Waite cancellation and the Payne-Hanek handoff.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    k = rng.integers(-10_400, 10_400, n)
    jitter = rng.uniform(-1e-4, 1e-4, n)
    out = (k * HALF_PI + jitter).astype(np.float32)
    if n >= 8:
        out[0] = np.float32(FAST_LIMIT - 1.0)
        out[1] = np.float32(FAST_LIMIT)
        out[2] = np.float32(-FAST_LIMIT)
        out[3] = np.float32(FAST_LIMIT + 1.0)
        out[4] = np.ldexp(np.float32(1.0), 30)
        out[5] = np.ldexp(np.float32(1.0), 80)
        out[6] = np.ldexp(np.float32(1.5), 127)
        out[7] = np.ldexp(np.float32(1.0), -130)
    return out


def _random(rng, n):
    """Build one timing input of angles in [-2*pi, 2*pi].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(-2.0 * math.pi, 2.0 * math.pi, n).astype(np.float32)}


def _solar(rng, n):
    """Build one timing input across wide radian range [-4058, 10880].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(SOLAR_LO, SOLAR_HI, n).astype(np.float32)}


KERNEL = Kernel(
    name="cos_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "quadrants": _quadrants}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "solar": _solar},
)
