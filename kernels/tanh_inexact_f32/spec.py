"""Hyperbolic tangent: `np.tanh(x)` for float32 data, within 2 ULP of NumPy (<= 1 ULP from exact).

`out[i]` is `tanh(x[i])`. The kernel is fully branchless SIMD across every
float32 bit pattern, blending a degree-11 odd minimax polynomial for
`|x| < 0.625` with `1 - 2 / (exp(2|x|) + 1)` for `0.625 <= |x| < 9.010914`,
with no dependency on any C library. Special lanes (`|x| < 2^-12`,
`|x| >= 9.010914`, NaN) are masked in integer registers before any FP op so
`sNaN` raises no `FE_INVALID` and subnormals raise no `FE_UNDERFLOW`. The
kernel is within 1 ULP of exact; NumPy 2.5.5's AVX-512 Intel SVML `_la` loop
(`svml_z0_tanh_s_la.s`) deviates up to 4 ULP from exact, so `ALLOWED_ULP` is 5
when comparing against NumPy.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.tanh` on float32, in units in the last place.
# The kernel is <= 1 ULP from exact; AVX-512 NumPy SVML `_la` deviates up to 4 ULP.
ALLOWED_ULP = 5
# Bits of a float32.
BITS = 32
# Odd multiplier (2^32 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class, from least subnormal to FLT_MAX.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary generation around tanh transition points.
EDGE_SEED = 5745
# Timing ranges for uniform and normal activation inputs.
RANDOM_LO, RANDOM_HI = -5.0, 5.0
ACTIVATION_STD = 2.0


def oracle(x):
    """Return `np.tanh(x)`."""
    return np.tanh(x)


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
        A float32 array covering subnormals, ordinary values, and saturated values.
    """
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values around +-2^-12, +-0.625, +-9.010914, +-20, subnormals, and specials.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array stressing every transition threshold of branchless tanh.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    out = rng.uniform(-10.0, 10.0, n).astype(np.float32)
    specials = np.array([
        0.0, -0.0, 2.0**-12, -2.0**-12,
        np.nextafter(np.float32(2.0**-12), np.float32(0.0)),
        0.625, -0.625, np.nextafter(np.float32(0.625), np.float32(0.0)),
        np.uint32(0x41102CB3).view(np.float32), np.uint32(0x41102CB4).view(np.float32),
        np.uint32(0xC1102CB3).view(np.float32), np.uint32(0xC1102CB4).view(np.float32),
        20.0, -20.0, np.finfo(np.float32).smallest_subnormal, -np.finfo(np.float32).smallest_subnormal,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float32)
    count = min(n, len(specials))
    out[:count] = specials[:count]
    return out


def _random(rng, n):
    """Build one timing input uniformly distributed in [-5.0, 5.0].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(RANDOM_LO, RANDOM_HI, n).astype(np.float32)}


def _activations(rng, n):
    """Build one timing input of normal neural-network activations N(0, 2).

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": (rng.standard_normal(n) * ACTIVATION_STD).astype(np.float32)}


KERNEL = Kernel(
    name="tanh_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "activations": _activations},
)
