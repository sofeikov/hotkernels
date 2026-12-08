"""Building blocks for the `draw_scalars` functions of kernel specs.

A spec's `draw_scalars(rng)` draws one combination of scalar values inside the
kernel's domain, and the judge checks a few of them on every run beside the
listed scalar sets. The draws are meant to reach what nobody lists: counts
from one to many thousands, and floating-point values of every magnitude the
type has, its largest, its denormals and its signed zeros among them. These
functions give such values; each spec puts them together under the rules of
its own domain.

Every function takes the NumPy Generator the judge passes to `draw_scalars`,
so a drawn set is the same whenever its name is drawn again.
"""
from __future__ import annotations

import numpy as np

# Share of the draws of `any_float` that give one of the type's special values
# (`special_floats`) instead of a value with random bits: the specials are a
# handful among billions of finite values and would otherwise never come up.
SPECIAL_SHARE = 0.25
# Share of the draws of `float_range` of each kind of range, in the order of
# RANGE_KINDS. Ordinary ranges overlap the judge's data, which is mostly
# within a few units of zero; the others reach the ends of the type.
RANGE_KINDS = ("ordinary", "anywhere", "top", "bottom", "straddle", "denormal", "narrow")
RANGE_SHARES = (0.3, 0.15, 0.1, 0.1, 0.1, 0.1, 0.15)
# An ordinary range: its middle is normally distributed with this standard
# deviation, and its width is ten to a power drawn uniformly between these.
ORDINARY_SPREAD = 2.0
ORDINARY_WIDTH_POWERS = (-8.0, 3.0)
# A range at the top or bottom of the type is as wide as its largest finite
# value times two to a power drawn uniformly between these: from a few hundred
# floating-point steps wide to as wide as the value itself.
END_WIDTH_POWERS = (-40.0, 0.0)
# A denormal range ends at most this many of the smallest denormal from zero,
# on either side.
DENORMAL_STEPS = 1000
# A narrow range is this many floating-point steps wide at most, wherever on
# the line it sits.
NARROW_STEPS = 1000
# How many times `float_range` draws again when a range comes out empty or
# wider than the type can hold, before it falls back to an ordinary one.
RANGE_TRIES = 20
# An ordinary range in the fallback: (-1, 1), which always holds.
FALLBACK_RANGE = (-1.0, 1.0)


def log_uniform_int(rng: np.random.Generator, low: int, high: int) -> int:
    """Draw a whole number whose scale is uniform: as likely between 1 and 10 as between 1,000 and 10,000.

    Args:
        rng: The generator of the draw.
        low: Smallest value, at least 0.
        high: Largest value, at least `low`; up to 2**64 - 1.

    Returns:
        A Python int in [low, high]. The logarithm of one more than it is
        uniform, so 0 and 1 come up as often as any other scale does.
    """
    lo, hi = np.log2(low + 1.0), np.log2(high + 1.0)
    value = int(np.exp2(rng.uniform(lo, hi))) - 1
    return min(max(value, low), high)


def special_floats(dtype, nan: bool = False) -> list[float]:
    """Return the values of a float type that code most often gets wrong.

    Args:
        dtype: np.float32 or np.float64.
        nan: Include the positive quiet NaN, `np.nan`.

    Returns:
        Both zeros, both infinities, the largest finite magnitude, the
        smallest normal one, the smallest denormal, and one, with both signs;
        as Python floats, each exact in the type.
    """
    info = np.finfo(dtype)
    magnitudes = [0.0, float("inf"), float(info.max), float(info.tiny), float(info.smallest_subnormal), 1.0]
    values = [sign * m for m in magnitudes for sign in (1.0, -1.0)]
    return values + ([float("nan")] if nan else [])


def random_finite(rng: np.random.Generator, dtype) -> float:
    """Draw a finite value whose bits are random: every binade of the type is as likely as any other.

    Args:
        rng: The generator of the draw.
        dtype: np.float32 or np.float64.

    Returns:
        A Python float, exact in the type: a uniformly random bit pattern
        below the infinity's, with a random sign. About one in 2,000 (float64)
        or 250 (float32) is a denormal.
    """
    dt = np.dtype(dtype)
    unsigned = np.dtype(f"u{dt.itemsize}")
    infinity_bits = int(np.array(np.inf, dt).view(unsigned))
    bits = np.array(rng.integers(0, infinity_bits), unsigned)
    value = float(bits.view(dt))
    return -value if rng.random() < 0.5 else value


def any_float(rng: np.random.Generator, dtype, finite: bool = False, nan: bool = False) -> float:
    """Draw a value of a float type: a special one a quarter of the time, otherwise one with random bits.

    Args:
        rng: The generator of the draw.
        dtype: np.float32 or np.float64.
        finite: Leave out the infinities.
        nan: Allow the positive quiet NaN among the special values.

    Returns:
        A Python float, exact in the type.
    """
    if rng.random() < SPECIAL_SHARE:
        specials = [v for v in special_floats(dtype, nan) if not finite or np.isfinite(v) or np.isnan(v)]
        return specials[int(rng.integers(0, len(specials)))]
    return random_finite(rng, dtype)


def steps_from(value: float, steps: int, dtype) -> float:
    """Move a finite value by a whole number of floating-point steps of its type.

    Args:
        value: A finite value, exact in the type.
        steps: How many steps; negative moves down.
        dtype: np.float32 or np.float64.

    Returns:
        The value that many representable values away, as a Python float;
        an infinity if the steps go past the largest finite value.
    """
    dt = np.dtype(dtype)
    unsigned = np.dtype(f"u{dt.itemsize}")
    sign_bit = 1 << (8 * dt.itemsize - 1)
    infinity = int(np.array(np.inf, dt).view(unsigned))
    bits = int(np.array(value, dt).view(unsigned))
    # Map the bits to integers that count steps along the line, negative
    # values below zero, so that adding `steps` moves by that many values.
    # Both zeros map to 0, and the infinities to the ends.
    ordered = -(bits & ~sign_bit) if bits & sign_bit else bits
    moved = max(min(ordered + steps, infinity), -infinity)
    back = (-moved) | sign_bit if moved < 0 else moved
    return float(np.array(back, unsigned).view(dt))


def _range_of_kind(rng: np.random.Generator, dtype, kind: str) -> tuple[float, float]:
    """Draw the two ends of one kind of range, which may come out empty or too wide.

    Args:
        rng: The generator of the draw.
        dtype: np.float32 or np.float64.
        kind: One of RANGE_KINDS.

    Returns:
        (lo, hi), each exact in the type, not yet checked.
    """
    largest = float(np.finfo(dtype).max)
    smallest = float(np.finfo(dtype).smallest_subnormal)
    if kind == "ordinary":
        middle = rng.normal(0.0, ORDINARY_SPREAD)
        width = 10.0 ** rng.uniform(*ORDINARY_WIDTH_POWERS)
        lo, hi = middle - width / 2, middle + width / 2
    elif kind == "anywhere":
        lo, hi = sorted((random_finite(rng, dtype), random_finite(rng, dtype)))
    elif kind in ("top", "bottom"):
        end = steps_from(largest, -int(rng.integers(0, NARROW_STEPS)), dtype)
        width = largest * 2.0 ** rng.uniform(*END_WIDTH_POWERS)
        lo, hi = end - width, end
        if kind == "bottom":
            lo, hi = -hi, -lo
    elif kind == "straddle":
        lo = -largest * rng.uniform(0.0, 0.5)
        hi = largest * rng.uniform(0.0, 0.5)
    elif kind == "denormal":
        lo = -smallest * int(rng.integers(0, DENORMAL_STEPS))
        hi = smallest * int(rng.integers(0, DENORMAL_STEPS))
    else:
        lo = random_finite(rng, dtype)
        hi = steps_from(lo, int(rng.integers(1, NARROW_STEPS, endpoint=True)), dtype)
    with np.errstate(over="ignore"):
        return float(np.array(lo, dtype)), float(np.array(hi, dtype))


def float_range(rng: np.random.Generator, dtype) -> tuple[float, float]:
    """Draw a finite range `lo < hi` whose width is finite too, from the ordinary to the extreme.

    The kinds, in the shares of RANGE_SHARES: an ordinary range near zero;
    two values with random bits; a range ending at or just below the largest
    finite value, or starting at or just above the most negative, from a few
    hundred steps wide to as wide as the value; a range across zero up to
    half the largest value either side; a range of denormals; and a range a
    few steps wide anywhere on the line.

    Args:
        rng: The generator of the draw.
        dtype: np.float32 or np.float64.

    Returns:
        (lo, hi) as Python floats, each exact in the type, with lo < hi and
        hi - lo finite in the type.
    """
    for _ in range(RANGE_TRIES):
        kind = RANGE_KINDS[int(rng.choice(len(RANGE_KINDS), p=RANGE_SHARES))]
        lo, hi = _range_of_kind(rng, dtype, kind)
        with np.errstate(over="ignore"):
            width = np.array(hi, dtype) - np.array(lo, dtype)
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi and np.isfinite(width):
            return lo, hi
    return FALLBACK_RANGE


def signed_log_uniform_int(rng: np.random.Generator, low: int, high: int) -> int:
    """Draw a whole number of either sign whose scale is uniform, inside [low, high].

    Args:
        rng: The generator of the draw.
        low: Smallest value, at most 0.
        high: Largest value, at least 0.

    Returns:
        A Python int: with even odds a magnitude from `log_uniform_int` up to
        `high`, or one up to `-low` negated.
    """
    if rng.random() < 0.5:
        return log_uniform_int(rng, 0, high)
    return -log_uniform_int(rng, 0, -low)


# The kinds of `int_anywhere`, in order: near zero, uniform over the range,
# near its lower end, near its upper end. Each as likely as the others.
INT_KINDS = 4
# How far from zero or from an end of the range `int_anywhere` goes in the
# kinds that stay near one: a scale drawn up to this.
INT_NEAR = 1000


def int_anywhere(rng: np.random.Generator, low: int, high: int) -> int:
    """Draw a whole number in [low, high] near zero, near either end, or anywhere between.

    Args:
        rng: The generator of the draw.
        low: Smallest value.
        high: Largest value, at least `low`. The range should contain zero.

    Returns:
        A Python int in [low, high]. The four kinds of INT_KINDS are equally
        likely; those near something stay within INT_NEAR of it, at a scale
        drawn by `log_uniform_int`.
    """
    kind = int(rng.integers(0, INT_KINDS))
    if kind == 0:
        value = signed_log_uniform_int(rng, -INT_NEAR, INT_NEAR)
    elif kind == 1:
        value = int(rng.integers(low, high, endpoint=True))
    elif kind == 2:
        value = low + log_uniform_int(rng, 0, INT_NEAR)
    else:
        value = high - log_uniform_int(rng, 0, INT_NEAR)
    return min(max(value, low), high)


# The layout of `matrix_layout`: the kinds of row step, in order, each as
# likely as the others. Rows that touch (step = cols), rows with a gap
# between them, rows that overlap, and a step so long that at most one row fits.
LAYOUT_KINDS = 4
# The widest gap between rows, and the longest step of the last kind.
LAYOUT_GAP = 1000
LAYOUT_FAR = 2**40
# Rows that overlap start at most this many to a row's width: each element
# then belongs to at most this many rows, which bounds the work of a call at
# this many times its element count.
LAYOUT_OVERLAP = 128


def matrix_layout(rng: np.random.Generator, max_cols: int) -> dict[str, int]:
    """Draw the width and row step of a matrix laid over a flat array: `cols` and `step`.

    Element (i, j) of such a matrix is `a[i * step + j]`. The width's scale
    is uniform from 1 to `max_cols`; the step makes the rows touch, leaves a
    gap of up to LAYOUT_GAP between them, overlaps them by up to all but
    1 / LAYOUT_OVERLAP of a row, or is so long that one row fits.

    Args:
        rng: The generator of the draw.
        max_cols: The widest row to draw.

    Returns:
        {"cols": width, "step": step}, both at least 1.
    """
    cols = log_uniform_int(rng, 1, max_cols)
    kind = int(rng.integers(0, LAYOUT_KINDS))
    if kind == 0:
        step = cols
    elif kind == 1:
        step = cols + log_uniform_int(rng, 1, LAYOUT_GAP)
    elif kind == 2:
        step = log_uniform_int(rng, max(1, -(-cols // LAYOUT_OVERLAP)), cols)
    else:
        step = log_uniform_int(rng, cols, LAYOUT_FAR)
    return {"cols": cols, "step": step}
