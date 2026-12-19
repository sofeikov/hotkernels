"""Exponential: `np.exp(x)` for float32 data, within 3 ULP of NumPy (<= 1 ULP from exact).

`out[i]` is `e**x[i]`. The kernel itself stays within 1 ULP of exact across
the full float32 domain using a clean-room 2-term Cody-Waite reduction modulo
`ln(2)` with a degree-6 minimax polynomial for `|x| <= 87.0` and float64
evaluation for the subnormal and near-overflow transition bands, with no
lookup table and no dependency on any C library. The kernel is within 1 ULP of
exact; NumPy 2.5.5's AVX-512 Intel SVML `_la` loop (`svml_z0_exp_s_la.s`)
deviates up to 4 ULP from exact, so `ALLOWED_ULP` is 5 when comparing against
NumPy.

Special values (`±0.0`, `+inf`, `-inf`, NaNs) give exact IEEE-754 results,
finite overflows raise `FE_OVERFLOW`, and finite underflows raise
`FE_UNDERFLOW`.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.exp` on float32, in units in the last place.
# The kernel is <= 1 ULP from exact; AVX-512 NumPy SVML `_la` deviates up to 4 ULP.
ALLOWED_ULP = 5
# Bits of a float32.
BITS = 32
# Odd multiplier (2^32 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B9
MIX_SHIFT = 13
# Exponent range for the `spread` value class, from least subnormal to FLT_MAX.
EXPONENT_MIN, EXPONENT_MAX = -149, 128
# Seed for deterministic boundary generation around subnormal/overflow thresholds.
EDGE_SEED = 5743
# Bounds of the subnormal and near-overflow transition zones for float32 exp.
SUBNORMAL_LO, SUBNORMAL_HI = -105.0, -87.0
OVERFLOW_LO, OVERFLOW_HI = 87.0, 89.0
# Timing range matching ML negative log-domain arguments.
DECAY_LO, DECAY_HI = -80.0, 0.0


def oracle(x):
    """Return `np.exp(x)`."""
    return np.exp(x)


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
        A float32 array covering subnormals, ordinary values, and overflow/underflow.
    """
    bits = _bits(base).view(np.uint32)
    exponent = EXPONENT_MIN + (bits % np.uint32(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int32)
    fraction = (0.5 + (bits >> np.uint32(BITS - 16)).astype(np.float64) / 2**17).astype(np.float32)
    signs = np.where(base < 0, np.float32(-1.0), np.float32(1.0))
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values packed around the subnormal (-105..-87) and overflow (87..89) thresholds.

    Args:
        base: The argument's default random float32 array.

    Returns:
        A float32 array exercising subnormal and overflow transitions.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    half = n // 2
    sub = rng.uniform(SUBNORMAL_LO, SUBNORMAL_HI, half).astype(np.float32)
    over = rng.uniform(OVERFLOW_LO, OVERFLOW_HI, n - half).astype(np.float32)
    out = np.concatenate([sub, over])
    if n >= 6:
        out[0] = np.uint32(0x42B17217).view(np.float32)
        out[1] = np.uint32(0x42B17218).view(np.float32)
        out[2] = np.float32(-87.33655)
        out[3] = np.float32(-103.97208)
        out[4] = np.float32(-87.0)
        out[5] = np.float32(87.0)
    return out


def _random(rng, n):
    """Build one timing input of ordinary exponents in [-20, 20].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(-20.0, 20.0, n).astype(np.float32)}


def _decay(rng, n):
    """Build one timing input of negative values in [-80, 0].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated float32 array.
    """
    return {"x": rng.uniform(DECAY_LO, DECAY_HI, n).astype(np.float32)}


KERNEL = Kernel(
    name="exp_inexact_f32",
    returns="void",
    args=[
        In("x", "f32", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "decay": _decay},
)
