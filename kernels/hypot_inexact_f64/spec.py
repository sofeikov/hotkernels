"""Euclidean norm: `np.hypot(x, y)` for float64 data, within 1 ULP.

`out[i]` is `hypot(x[i], y[i])` within 1 ULP of `np.hypot(x, y)` using
compensated `TwoProd` + `FastTwoSum` and zero division on the fast path
(`u in [2^-450, 2^450)` or `0`), with `2^±600` scaling and exact IEEE-754
`sNaN`/`inf`/`qNaN` priority on the slow path.

`out` may alias `x` or `y` exactly.
"""
import numpy as np

from judge.spec import TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy's `np.hypot`, in units in the last place.
ALLOWED_ULP = 1
# Bits of a float64.
BITS = 64
# Odd multiplier and shift for uniform bit scrambling.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# Exponent range for the `spread` value class.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Seed for adversarial near-power-of-4 and scaling-boundary pairs.
PAIR_SEED = 5725


def oracle(x, y):
    """Return `np.hypot(x, y)`."""
    return np.hypot(x, y)


def _bits(base):
    """Value class: scrambled bit patterns covering all exponents and NaN payloads."""
    raw = base.view(np.uint64)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint64(MIX)
    mixed ^= mixed >> np.uint64(MIX_SHIFT)
    return mixed.view(np.float64).copy()


def _spread(base):
    """Value class: signed values with exponents spanning the entire float64 range."""
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _pair_parts(n):
    """Generate paired (x, y) arrays covering overflow, underflow, tiny ratios, and unit circle."""
    rng = np.random.default_rng(PAIR_SEED + n)
    exps = np.array([0, -28, 28, -450, -451, -512, -1022, 449, 450, 512, 1023])
    x = np.ldexp(rng.uniform(0.5, 1.0, n), rng.choice(exps, n)) * rng.choice([-1.0, 1.0], n)
    y = np.ldexp(rng.uniform(0.5, 1.0, n), rng.choice(exps, n)) * rng.choice([-1.0, 1.0], n)
    if n >= 6:
        x[0], y[0] = np.inf, np.float64(np.uint64(0x7FF4000000000001).view(np.float64))
        x[1], y[1] = np.float64(np.uint64(0x7FF4000000000001).view(np.float64)), np.inf
        x[2], y[2] = np.inf, np.nan
        x[3], y[3] = -0.0, -0.0
        x[4], y[4] = 5e-324, 5e-324
        x[5], y[5] = np.finfo(np.float64).max, np.finfo(np.float64).max
    return x, y


def _pairs_x(base):
    """Value class `pairs` for x."""
    return _pair_parts(len(base))[0]


def _pairs_y(base):
    """Value class `pairs` for y."""
    return _pair_parts(len(base))[1]


def _random(rng, n):
    """Build standard normal timing inputs."""
    return {"x": rng.standard_normal(n), "y": rng.standard_normal(n)}


def _gradients(rng, n):
    """Build timing inputs with many zeros, mimicking image delta-E / Zernike grids."""
    x = rng.uniform(-1.0, 1.0, n)
    y = rng.uniform(-1.0, 1.0, n)
    x[rng.random(n) < 0.2] = 0.0
    return {"x": x, "y": y}


KERNEL = Kernel(
    name="hypot_inexact_f64",
    returns="void",
    args=[
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_x}),
        In("y", "f64", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_y}),
        Out("out", "f64", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP},
    numpy_branches=True,
    distributions={"random": _random, "gradients": _gradients},
)
