"""Angle of a point: `np.arctan2(y, x)` for float64 data.

`out[i]` is the angle of the point `(x[i], y[i])` from the positive x axis, in
radians in [-pi, pi], as the C library's `atan2(y[i], x[i])` computes it. NumPy
calls that function for every element, so the reference, `naive.c`, is a loop
that calls it too, and is NumPy's result wherever NumPy uses the C library.

**Exact against one C library.** `atan2` is not correctly rounded, and C
libraries differ in which of two neighbouring doubles they return. A kernel
matches NumPy bit for bit only where it computes the same sequence of
operations as the C library it runs beside. The ARM64 kernel computes the
`atan2` of macOS's libsystem_m (docs/atan2-design.md): it passes on macOS 27.2
on Apple silicon and may fail on another version. A binding that ships it
verifies it against the C library where it runs. NumPy on x86-64 calls its own
vector `atan2` (SVML) on processors with AVX-512, which is not the C library's
either.

**Value classes.** Beside the general float classes, which bring zeros of both
signs, denormals, infinities, NaNs and every quadrant, both arguments have
three of their own:

- `bits`: random bit patterns, so every exponent, NaN payloads and signalling
  NaNs included;
- `spread`: either sign, with exponents drawn evenly from the whole range of
  float64, so that the ratio of the two is anything from 2^-2100 to 2^2100;
- `pairs`: built from the element count alone, so that `y=pairs x=pairs`
  places each `y[i]` a few units in the last place from `x[i]` times a ratio at
  which the algorithm changes path (1/8, 1/4, 1/2, 1, 2, 4, 8 and the ratios
  that reduce to them), and at magnitudes next to its scaling thresholds.

`out` may be exactly `y` or exactly `x`, as when NumPy's loop is called in
place; it does not overlap either in any other way.
"""
import numpy as np

from judge.spec import In, Kernel, Out, Size

# Bits of a float64.
BITS = 64
# A large odd constant (2^64 divided by the golden ratio) and the shift with
# which `bits` scrambles the bits of the default array into uniform patterns.
MIX = 0x9E3779B97F4A7C15
MIX_SHIFT = 29
# The smallest and largest powers of two of a float64's magnitude: the least
# denormal and the top of the largest exponent.
EXPONENT_MIN, EXPONENT_MAX = -1074, 1024
# Ratios of y to x at which macOS's atan2 changes path: a tie, the three
# rotations by atan(1/2), atan(1/4) and atan(1/8) and their reciprocals, and
# ratios whose rotation leaves exactly one of those: (6/7 - 1/2) / (1 + 3/7)
# is 1/4.
PATH_RATIOS = np.array([1.0, 0.5, 0.25, 0.125, 2.0, 4.0, 8.0, 6.0 / 7.0, 0.75, 0.4, 1.0 / 3.0])
# How far `pairs` moves y from x times the ratio: up to this many units in the
# last place either way.
PAIR_ULPS = 4
# Powers of two around which `pairs` places x: ordinary magnitudes, and those
# beside 2^-511 and 2^512, where the algorithm scales its operands.
PAIR_EXPONENTS = np.array([0, -20, 20, -511, -512, 511, 512, -540, 540])
# Seed of the generator `pairs` builds both arguments with, the same for y and
# for x so that the two agree.
PAIR_SEED = 221
# Share of zeros in the `gradients` timing distribution: flat parts of an image.
FLAT_SHARE = 0.2
# Levels of an 8-bit image, the scale of the `gradients` distribution.
LEVELS = 255


def oracle(y, x):
    """The angle of each point (x[i], y[i])."""
    return np.arctan2(y, x)


def _bits(base):
    """Value class: random bit patterns, scrambled from the default array.

    Args:
        base: The argument's default random array, standard normal float64.

    Returns:
        A float64 array of the same length whose bits are close to uniform.
    """
    raw = base.view(np.uint64)
    with np.errstate(over="ignore"):
        mixed = raw * np.uint64(MIX)
    mixed ^= mixed >> np.uint64(MIX_SHIFT)
    return mixed.view(np.float64).copy()


def _spread(base):
    """Value class: either sign, exponents over the whole float64 range.

    Args:
        base: The argument's default random array, standard normal float64.

    Returns:
        A float64 array of the same length, from denormals to the largest
        finite values.
    """
    bits = _bits(base).view(np.uint64)
    exponent = EXPONENT_MIN + (bits % np.uint64(EXPONENT_MAX - EXPONENT_MIN)).astype(np.int64)
    fraction = 0.5 + (bits >> np.uint64(BITS - 20)).astype(np.float64) / 2**21
    signs = np.where(base < 0, -1.0, 1.0)
    return signs * np.ldexp(fraction, exponent)


def _pair_parts(n):
    """Return the two arguments of the `pairs` class, built from n alone.

    Args:
        n: Element count.

    Returns:
        (y, x): float64 arrays of n elements, each y[i] within PAIR_ULPS
        units in the last place of x[i] times one of PATH_RATIOS, with either
        sign on either.
    """
    rng = np.random.default_rng(PAIR_SEED + n)
    x = np.ldexp(rng.uniform(0.5, 1.0, n), rng.choice(PAIR_EXPONENTS, n))
    y = x * rng.choice(PATH_RATIOS, n)
    y = (y.view(np.int64) + rng.integers(-PAIR_ULPS, PAIR_ULPS + 1, n)).view(np.float64)
    y *= rng.choice([-1.0, 1.0], n)
    x *= rng.choice([-1.0, 1.0], n)
    return y, x


def _pairs_y(base):
    """Value class `pairs` of y: see `_pair_parts`."""
    return _pair_parts(len(base))[0]


def _pairs_x(base):
    """Value class `pairs` of x: see `_pair_parts`."""
    return _pair_parts(len(base))[1]


def _random(rng, n):
    """Build one timing input of standard normal values: points around the origin.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count of each array.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"y": rng.standard_normal(n), "x": rng.standard_normal(n)}


def _gradient(rng, n):
    """Return n differences of two pixels of an 8-bit image scaled to [0, 1].

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        A float64 array of multiples of 1/LEVELS in [-1, 1], FLAT_SHARE of
        them zero.
    """
    steps = rng.integers(-LEVELS, LEVELS + 1, n) // rng.integers(1, 16, n)
    steps[rng.random(n) < FLAT_SHARE] = 0
    return steps / LEVELS


def _gradients(rng, n):
    """Build one timing input like the gradients a histogram of oriented gradients takes.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count of each array.

    Returns:
        The kernel's input arrays by argument name: many zeros, many ties.
    """
    return {"y": _gradient(rng, n), "x": _gradient(rng, n)}


KERNEL = Kernel(
    name="atan2_f64",
    returns="void",
    args=[
        In("y", "f64", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_y}),
        In("x", "f64", classes={"bits": _bits, "spread": _spread, "pairs": _pairs_x}),
        Out("out", "f64"),
        Size("n"),
    ],
    oracle=oracle,
    # NumPy's `np.arctan2(y, x)` takes branches that depend on the data, and on the judge's few
    # timing inputs the processor learns them, so NumPy is timed on fresh inputs (docs/numpy-pool-
    # design.md).
    numpy_branches=True,
    distributions={"random": _random, "gradients": _gradients},
)
