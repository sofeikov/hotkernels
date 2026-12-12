"""Sine: `np.sin(x)` for float64 data, within 1 ULP.

`out[i]` is the sine of `x[i]` in radians, within one unit in the last place of
`np.sin(x)`. Uses a clean-room 3-term Cody-Waite reduction with degree-17/18
Taylor polynomials for `|x| < 2^20` and a 192-byte Payne-Hanek exact modular
reduction for larger finite arguments, with no dependency on any C library.
Runs on both ARM64 and x86-64 under `hotkernels.install(inexact=True)`.

Special values (`±0.0`, `±inf`, NaNs) give the exact IEEE-754 result (preserving
signed zero), `±inf` raises `FE_INVALID`, and nonzero subnormals raise
`FE_UNDERFLOW`.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import math

import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.sin`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier (2^64 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class, from least denormal to DBL_MAX.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary/quadrant edge generation.
EDGE_SEED = 3152
# Largest fast-path argument magnitude (2^20) and half-pi.
FAST_LIMIT = float(1 << 20)
HALF_PI = math.pi / 2.0
# Argument span mimicking pvlib's solar angles (radians).
SOLAR_LO, SOLAR_HI = -4058.0, 10880.0


def oracle(x):
    """Return `np.sin(x)`."""
    return np.sin(x)


def _bits(base):
    """Value class: random bit patterns covering every exponent and NaN payload.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array of the same length with near-uniform bit patterns.
    """
    raw = base.view(np.uint64)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint64(MIX)
    mixed ^= mixed >> np.uint64(MIX_SHIFT)
    return mixed.view(np.float64).copy()


def _spread(base):
    """Value class: signed values with exponents spread across the float64 range.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array covering subnormals, ordinary angles, and values up to DBL_MAX.
    """
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _quadrants(base):
    """Value class: values near multiples of pi/2, the 2^20 boundary, and huge powers of 2.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array stressing Cody-Waite cancellation and the Payne-Hanek handoff.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    k = rng.integers(-667_000, 667_000, n)
    jitter = rng.uniform(-1e-12, 1e-12, n)
    out = k * HALF_PI + jitter
    if n >= 8:
        out[0] = FAST_LIMIT - 1.0
        out[1] = FAST_LIMIT
        out[2] = -FAST_LIMIT
        out[3] = FAST_LIMIT + 1.0
        out[4] = np.ldexp(1.0, 50)
        out[5] = np.ldexp(1.0, 500)
        out[6] = np.ldexp(1.5, 1023)
        out[7] = np.ldexp(1.0, -501)
    return out


def _random(rng, n):
    """Build one timing input of angles in [-2*pi, 2*pi].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(-2.0 * math.pi, 2.0 * math.pi, n)}


def _solar(rng, n):
    """Build one timing input across pvlib's wide radian range [-4058, 10880].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(SOLAR_LO, SOLAR_HI, n)}


KERNEL = Kernel(
    name="sin_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "quadrants": _quadrants}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "solar": _solar},
)
