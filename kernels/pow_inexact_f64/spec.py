"""General float64 power: `np.power(x, y)` for float64 data, within 1 ULP.

`out[i]` is `x[i] ** y[i]`, within one unit in the last place of
`np.power(x, y)`. Uses a clean-room 128-entry table-driven `log2(x)` with
Sterbenz-exact `u = m - c_i`, double-double `r = u / c_i`, FMA `TwoProd`
`y * (L_hi + L_lo)`, `TwoSum` fractional reduction, and degree-14 `exp`
reconstruction, with no dependency on any C library. Runs on both ARM64 and
x86-64 under `hotkernels.install(inexact=True)`.

Special values (`±0.0`, `±1.0`, `±inf`, NaNs, negative bases with integer vs
non-integer exponents) match NumPy's IEEE-754 results and reported floating-
point flags on each platform.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` or `y` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.power`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier (2^64 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class, from least denormal to DBL_MAX.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seeds for deterministic edge-case value classes.
EDGE_SEED_X = 5732
EDGE_SEED_Y = 5733


def oracle(x, y):
    """Return `np.power(x, y)`."""
    return np.power(x, y)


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


def _near_one(base):
    """Value class for `x`: values clustered tightly around `+1.0` and `-1.0`.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array of `±1.0` perturbed by powers of two from `2^-52` to `2^-4`.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED_X + 100 + n)
    exps = rng.integers(-52, -3, n)
    deltas = rng.choice(np.array([-1.0, 1.0]), n) * np.ldexp(rng.uniform(1.0, 2.0, n), exps)
    centers = rng.choice(np.array([1.0, -1.0]), n)
    return centers + deltas


def _integers(base):
    """Value class for `y`: exact integer exponents (even, odd, negative, large).

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array of exact integer values spanning small and huge magnitudes.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED_Y + 200 + n)
    small = rng.integers(-20, 21, n).astype(np.float64)
    large_choices = np.array([
        -1075.0, -1074.0, -1023.0, -1022.0, 1023.0, 1024.0,
        2.0**52 - 1.0, 2.0**52, 2.0**52 + 1.0, 2.0**53, -(2.0**53), 2.0**60,
    ])
    out = small
    if n >= 4:
        mask = rng.random(n) < 0.25
        out = np.where(mask, rng.choice(large_choices, n), small)
    return out


def _boundaries_x(base):
    """Value class for `x`: table bin midpoints, subnormals, zeros, infinities, NaNs.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array exercising table boundaries and IEEE-754 special bases.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED_X + n)
    bin_idx = rng.integers(0, 128, n)
    m = 1.0 + (bin_idx + 0.5) / 128.0
    m = (m.view(np.int64) + rng.integers(-3, 4, n)).view(np.float64)
    exps = rng.choice(np.array([-1074, -1022, -500, -10, 0, 1, 10, 500, 1023]), n)
    out = rng.choice(np.array([-1.0, 1.0]), n) * np.ldexp(m, exps)
    specials = np.array([
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5,
        1.0 + 2**-52, 1.0 - 2**-53, np.ldexp(1.0, -1074), np.ldexp(1.0, -1022),
        np.finfo(np.float64).max, -np.finfo(np.float64).max,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    k = min(n, len(specials))
    out[:k] = specials[:k]
    return out


def _boundaries_y(base):
    """Value class for `y`: special exponents, huge values, fractional values, integers.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array exercising special exponents and overflow/underflow paths.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED_Y + n)
    out = rng.uniform(-10.0, 10.0, n)
    specials = np.array([
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 2.4, -2.5,
        1e-300, -1e-300, 1e15, -1e15, 1e308, -1e308,
        float("inf"), float("-inf"), float("nan"),
    ], dtype=np.float64)
    k = min(n, len(specials))
    out[:k] = specials[:k]
    return out


def _skimage(rng, n):
    """Build one timing input matching `skimage_delta_e` (`x**2.4` on `[0.09, 1.0]`).

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument names `x`, `y` to arrays.
    """
    return {"x": rng.uniform(0.09, 1.0, n), "y": np.full(n, 2.4, dtype=np.float64)}


def _astropy(rng, n):
    """Build one timing input matching `astropy_models` (`x in [0.01, 1103]`, `y in [-2.5, 0.85]`).

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument names `x`, `y` to arrays.
    """
    return {"x": rng.uniform(0.01, 1103.0, n), "y": rng.uniform(-2.5, 0.85, n)}


def _general(rng, n):
    """Build one timing input of positive ordinary bases and signed exponents.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument names `x`, `y` to arrays.
    """
    return {"x": rng.uniform(0.01, 100.0, n), "y": rng.uniform(-4.0, 4.0, n)}


KERNEL = Kernel(
    name="pow_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "near_one": _near_one, "boundaries": _boundaries_x}),
        In("y", "f64", classes={"bits": _bits, "spread": _spread, "integers": _integers, "boundaries": _boundaries_y}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"skimage": _skimage, "astropy": _astropy, "general": _general},
)
