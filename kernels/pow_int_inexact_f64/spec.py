"""Small integer exponent power: `np.power(x, k)` for float64 data and `k` in `[-16, -2] U [2, 16]`.

`out[i]` is `x[i] ** k`, within one unit in the last place of `np.power(x, k)`.
Uses clean-room double-double FMA binary exponentiation (and a double-double
reciprocal for negative `k`) with no lookup table and no dependency on any C
library. Runs on both ARM64 and x86-64 under `hotkernels.install(inexact=True)`.

Special values (`±0.0`, `±inf`, NaNs) give exact IEEE-754 results, and overflow,
underflow, divide-by-zero, and invalid flags match the platform.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Scalar, ScalarSet, Size

# Allowed difference from NumPy's `np.power`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier (2^64 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class, from least denormal to DBL_MAX.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic boundary generation around overflow/underflow limits.
EDGE_SEED = 5731

# Scalar sets covering all integer exponents in [-16, -2] U [2, 16].
# k=3 is the default; k=7 and k=-3 are also timed.
SCALAR_SETS = [
    ScalarSet("k2", {"k": 2}),
    ScalarSet("k4", {"k": 4}),
    ScalarSet("k5", {"k": 5}),
    ScalarSet("k6", {"k": 6}),
    ScalarSet("k7", {"k": 7}, timed=True),
    ScalarSet("k8", {"k": 8}),
    ScalarSet("k9", {"k": 9}),
    ScalarSet("k10", {"k": 10}),
    ScalarSet("k15", {"k": 15}),
    ScalarSet("k16", {"k": 16}),
    ScalarSet("km2", {"k": -2}),
    ScalarSet("km3", {"k": -3}, timed=True),
    ScalarSet("km4", {"k": -4}),
    ScalarSet("km7", {"k": -7}),
    ScalarSet("km16", {"k": -16}),
]


def oracle(x, k):
    """Return `np.power(x, float(k))`."""
    return np.power(x, float(k))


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
    """Value class: values around overflow, underflow, subnormal, and safe-range thresholds.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array exercising overflow, underflow, subnormals, and exact powers of two.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    exps = rng.choice(np.array([-1074, -1022, -512, -340, -100, -60, -50, 0, 50, 60, 100, 340, 512, 1023]), n)
    signs = rng.choice(np.array([-1.0, 1.0]), n)
    out = signs * np.ldexp(rng.uniform(0.5, 2.0, n), exps)
    specials = np.array([
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5,
        1.0 + 2**-52, 1.0 - 2**-53, -1.0 - 2**-52,
        np.ldexp(1.0, -1074), np.ldexp(-1.0, -1022),
        np.finfo(np.float64).max, -np.finfo(np.float64).max,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    m = min(n, len(specials))
    out[:m] = specials[:m]
    return out


def _positive(rng, n):
    """Build one timing input of positive values in `[0.0024, 1.5]`, as in pvlib and prysm.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(0.0024, 1.5, n)}


def _signed(rng, n):
    """Build one timing input of signed ordinary values in `[-10.0, 10.0]`.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(-10.0, 10.0, n)}


KERNEL = Kernel(
    name="pow_int_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "boundaries": _boundaries}),
        Out("out", "f64", alias="x"),
        Size("n"),
        Scalar("k", "i64", value=3),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    scalar_sets=SCALAR_SETS,
    numpy_branches=True,
    distributions={"positive": _positive, "signed": _signed},
)
