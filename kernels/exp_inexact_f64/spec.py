"""Exponential: `np.exp(x)` for float64 data, within 1 ULP.

`out[i]` is `e**x[i]`, within one unit in the last place of `np.exp(x)`. Uses a
clean-room Cody-Waite reduction modulo `ln(2)` with a degree-11 minimax
polynomial and integer exponent scaling for `|x| <= 708`, and split-exponent
scaling for subnormal and near-overflow finite inputs, with no lookup table and
no dependency on any C library. Runs on both ARM64 and x86-64 under
`hotkernels.install(inexact=True)`.

Special values (`±0.0`, `+inf`, `-inf`, NaNs) give the exact IEEE-754 result,
finite overflows raise `FE_OVERFLOW`, and finite underflows raise
`FE_UNDERFLOW`.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.exp`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier (2^64 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class, from least denormal to DBL_MAX.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary generation around subnormal/overflow thresholds.
EDGE_SEED = 3153
# Bounds of the subnormal and near-overflow transition zones for float64 exp.
SUBNORMAL_LO, SUBNORMAL_HI = -746.0, -708.0
OVERFLOW_LO, OVERFLOW_HI = 708.0, 710.0
# Timing range matching skimage / ML negative log-domain arguments.
DECAY_LO, DECAY_HI = -121.0, 0.0


def oracle(x):
    """Return `np.exp(x)`."""
    return np.exp(x)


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
        A float64 array covering subnormals, ordinary values, and overflow/underflow.
    """
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _boundaries(base):
    """Value class: values packed around the subnormal (-745..-708) and overflow (708..710) thresholds.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array exercising split-exponent subnormal and overflow transitions.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    half = n // 2
    sub = rng.uniform(SUBNORMAL_LO, SUBNORMAL_HI, half)
    over = rng.uniform(OVERFLOW_LO, OVERFLOW_HI, n - half)
    out = np.concatenate([sub, over])
    if n >= 6:
        out[0] = -708.3964185322641
        out[1] = -745.1332191019412
        out[2] = 709.7827128933840
        out[3] = 709.7827128933841
        out[4] = -708.0
        out[5] = 708.0
    return out


def _random(rng, n):
    """Build one timing input of ordinary exponents in [-20, 20].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(-20.0, 20.0, n)}


def _decay(rng, n):
    """Build one timing input of negative values in [-121, 0], as in skimage and Gaussian models.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(DECAY_LO, DECAY_HI, n)}


KERNEL = Kernel(
    name="exp_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "decay": _decay},
)
