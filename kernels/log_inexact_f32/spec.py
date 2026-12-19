"""Natural logarithm: `np.log(x)` for float32 data, within 4 ULP of NumPy (<= 1 ULP from exact).

`out[i]` is `ln(x[i])`. The kernel itself stays within 1 ULP of exact across
the full float32 domain using centered exponent/significand reduction around
`sqrt(2)/2` and a division-free, table-free degree-10 minimax polynomial, with
no dependency on any C library. The kernel is within 1 ULP of exact; NumPy
2.5.5's AVX-512 Intel SVML `_la` loop (`svml_z0_log_s_la.s`) deviates up to
4 ULP from exact, so `ALLOWED_ULP` is 5 when comparing against NumPy.

Special values (`+1.0 -> +0.0`, `±0.0 -> -inf` with `FE_DIVBYZERO`, `x < 0 -> qNaN`
with `FE_INVALID`, `+inf -> +inf`, NaNs) give exact IEEE-754 results.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import math

import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.log` on float32, in units in the last place.
# The kernel is <= 1 ULP from exact; AVX-512 NumPy SVML `_la` deviates up to 4 ULP.
ALLOWED_ULP = 5
# Bits of a float32.
BITS = 32
# Odd multiplier (2^32 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class, from least subnormal to FLT_MAX.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary generation around 1.0 and sqrt(2)/2.
EDGE_SEED = 5744
# Timing ranges for ordinary and wide positive inputs.
RANDOM_LO, RANDOM_HI = 0.01, 100.0
WIDE_LOG_LO, WIDE_LOG_HI = -60.0 * math.log(2.0), 60.0 * math.log(2.0)


def oracle(x):
    """Return `np.log(x)`."""
    return np.log(x)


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
        A float32 array covering subnormals, positive normals, and negative values.
    """
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values near 1.0, sqrt(2)/2, sqrt(2), powers of 2, subnormals, 0, and negatives.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array stressing log reduction boundaries and special inputs.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = np.exp(rng.uniform(-100.0, 88.0, n)).astype(np.float32)
    specials = np.array([
        1.0, np.nextafter(np.float32(1.0), np.float32(0.0)), np.nextafter(np.float32(1.0), np.float32(2.0)),
        math.sqrt(0.5), math.sqrt(2.0), 0.0, -0.0, -1.0,
        np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).tiny, np.finfo(np.float32).max,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float32)
    count = min(n, len(specials))
    out[:count] = specials[:count]
    return out


def _random(rng, n):
    """Build one timing input of positive floats in [0.01, 100.0].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n).astype(np.float32)}


def _wide(rng, n):
    """Build one timing input spanning [2^-60, 2^60] log-uniformly.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": np.exp(rng.uniform(WIDE_LOG_LO, WIDE_LOG_HI, n)).astype(np.float32)}


KERNEL = Kernel(
    name="log_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "wide": _wide},
)
