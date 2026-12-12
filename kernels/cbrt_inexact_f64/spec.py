"""Cube root: `np.cbrt(x)` for float64 data, within 0.51 ULP of exact `cbrt`.

`out[i]` is the real cube root of `x[i]`, computed to within 0.51 ULP of the
exact mathematical cube root using a clean-room exponent division by 3, a
degree-5 minimax initial approximation on `[1, 2)`, and one TwoProd-residual
Halley iteration, with no lookup table and no dependency on any C library.
Runs on both ARM64 and x86-64 under `hotkernels.install(inexact=True)`.

The oracle compares against `np.cbrt(x)` with a 4-ULP tolerance because glibc's
`cbrt(double)` on x86-64 itself deviates up to 3.6 ULP from the exact cube root
(on macOS ARM64 `libm` is within 0.51 ULP, so kernel vs `np.cbrt` is <= 1 ULP).

Special values (`±0.0`, `±inf`, NaNs) give the exact IEEE-754 result, and no
spurious floating-point flags are raised on finite or infinite inputs.

`out` may be exactly `x`, as when NumPy's loop is called in place; it does not
overlap `x` in any other way.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.cbrt`, in units in the last place.
# The kernel itself is within 0.51 ULP of the exact cube root; glibc's `cbrt`
# on Linux x86-64 deviates up to 3.6 ULP from exact, so 0.51 + 3.6 -> 4 ULP.
ALLOWED_ULP = 4
# Bits of a float64.
BITS = 64
# Odd multiplier (2^64 / phi) and shift used to scramble random bits uniformly.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class, from least denormal to DBL_MAX.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for deterministic exact cubes and exponent-mod-3 edge generation.
EDGE_SEED = 3154
# Timing range matching skimage CIELAB luminance values [0.009, 1.0].
LAB_LO, LAB_HI = 0.009, 1.0


def oracle(x):
    """Return `np.cbrt(x)`."""
    return np.cbrt(x)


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
        A float64 array covering subnormals, ordinary values, and values up to DBL_MAX.
    """
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _cubes(base):
    """Value class: exact cubes, powers of two across all mod-3 residues, and subnormals.

    Args:
        base: The argument's default random float64 array.

    Returns:
        A float64 array testing exact rounding on cubes and exponent-mod-3 transitions.
    """
    n = len(base)
    rng = np.random.default_rng(EDGE_SEED + n)
    roots = rng.uniform(-1e50, 1e50, n)
    out = roots * roots * roots
    if n >= 8:
        out[0] = 1.0
        out[1] = -8.0
        out[2] = 27.0
        out[3] = np.ldexp(1.0, -1022)
        out[4] = np.ldexp(-1.0, -1023)
        out[5] = np.ldexp(1.0, -1074)
        out[6] = np.ldexp(1.0, 1023)
        out[7] = np.finfo(np.float64).max
    return out


def _random(rng, n):
    """Build one timing input of standard normal values (both signs).

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.standard_normal(n)}


def _lab(rng, n):
    """Build one timing input in [0.009, 1.0], matching skimage CIELAB colour conversions.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        Dictionary mapping argument name `x` to the generated array.
    """
    return {"x": rng.uniform(LAB_LO, LAB_HI, n)}


KERNEL = Kernel(
    name="cbrt_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "cubes": _cubes}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "lab": _lab},
)
