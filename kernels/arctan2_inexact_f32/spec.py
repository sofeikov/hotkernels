"""Angle of a point: `np.arctan2(y, x)` for float32 data, within 2 ULP of NumPy (<= 1 ULP from exact).

`out[i]` is the angle of `(x[i], y[i])` from the positive x axis, in radians
in [-pi, pi]. Mirrors `atan2_inexact_f64` with a clean-room degree-9 odd
minimax polynomial over `[-tan(pi/8), tan(pi/8)]`, one division residual
`r_lo`, and float64 promotion for extreme/tiny finite ratios. No lookup table
and no dependency on any C library. The kernel is within 1 ULP of exact;
NumPy 2.5.5's AVX-512 Intel SVML `_la` loop (`svml_z0_atan2_s_la.s`) deviates
up to 4 ULP from exact, so `ALLOWED_ULP` is 5 when comparing against NumPy.

Special values (zeros of both signs, infinities, NaNs, axes and diagonals) give
exact IEEE-754 results and matching floating-point flags.

`out` may be exactly `y` or exactly `x`, as when NumPy's loop is called in
place; it does not overlap either in any other way.
"""
import math

import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.arctan2` on float32, in units in the last place.
# The kernel is <= 1 ULP from exact; AVX-512 NumPy SVML `_la` deviates up to 4 ULP.
ALLOWED_ULP = 5
# Bits of a float32.
BITS = 32
# Odd multiplier (2^32 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class, from least subnormal to FLT_MAX.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Ratios of y to x at which the algorithm changes path.
TAN_PI8 = math.sqrt(2.0) - 1.0
PATH_RATIOS = np.array([1.0, TAN_PI8, 1.0 / TAN_PI8, 0.5, 2.0, 0.25, 4.0], dtype=np.float32)
# How far `pairs` moves y from x times the ratio, in ULP.
PAIR_ULPS = 4
# Powers of two around which `pairs` places x, including the 2^-60 and 2^60 bounds.
PAIR_EXPONENTS = np.array([0, -10, 10, -59, -60, -61, 59, 60, 61, -90, 90])
# Seed shared by both arguments of `pairs` so their magnitudes align.
PAIR_SEED = 5746
# Share of zeros and pixel scale in the `gradients` timing distribution.
FLAT_SHARE = 0.2
LEVELS = 255


def oracle(y, x):
    """The angle of each point (x[i], y[i])."""
    return np.arctan2(y, x)


def _bits(base):
    """Value class: random bit patterns, scrambled from the default array.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array of the same length whose bits are close to uniform.
    """
    raw = base.view(np.uint32)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint32(MIX)
    mixed ^= mixed >> np.uint32(MIX_SHIFT)
    return mixed.view(np.float32).copy()


def _spread(base):
    """Value class: either sign, exponents over the whole float32 range.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array covering subnormals to FLT_MAX.
    """
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _pair_parts(n):
    """Return the two arguments of the `pairs` class, built from n alone.

    Args:
        n: Element count.

    Returns:
        Tuple `(y, x)` of float32 arrays of length `n` near path boundaries.
    """
    rng = np.random.default_rng(PAIR_SEED + n)
    x = np.ldexp(rng.uniform(0.5, 1.0, n).astype(np.float32), rng.choice(PAIR_EXPONENTS, n))
    y = x * rng.choice(PATH_RATIOS, n)
    y = (y.view(np.int32) + rng.integers(-PAIR_ULPS, PAIR_ULPS + 1, n, dtype=np.int32)).view(np.float32)
    y *= rng.choice(np.array([-1.0, 1.0], dtype=np.float32), n)
    x *= rng.choice(np.array([-1.0, 1.0], dtype=np.float32), n)
    return y, x


def _pairs_y(base):
    """Value class `pairs` of y: see `_pair_parts`."""
    return _pair_parts(len(base))[0]


def _pairs_x(base):
    """Value class `pairs` of x: see `_pair_parts`."""
    return _pair_parts(len(base))[1]


def _random(rng, n):
    """Build one timing input of standard normal float32 values.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count of each array.

    Returns:
        Dictionary mapping argument names `y` and `x` to float32 arrays.
    """
    return {"y": rng.standard_normal(n).astype(np.float32), "x": rng.standard_normal(n).astype(np.float32)}


def _gradient(rng, n):
    """Return n differences of two 8-bit pixels scaled to [-1, 1] in float32.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        A float32 array with FLAT_SHARE zeros and many ties.
    """
    steps = rng.integers(-LEVELS, LEVELS + 1, n) // rng.integers(1, 16, n)
    steps[rng.random(n) < FLAT_SHARE] = 0
    return (steps / LEVELS).astype(np.float32)


def _gradients(rng, n):
    """Build one timing input resembling image gradients for HOG.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument names `y` and `x` to float32 arrays.
    """
    return {"y": _gradient(rng, n), "x": _gradient(rng, n)}


KERNEL = Kernel(
    name="arctan2_inexact_f32",
    returns="void",
    args=[
        In("y", "f32", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_y}),
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_x}),
        Out("out", "f32"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "gradients": _gradients},
)
