"""Inexact power-of-two cross-column 2D complex128 FFT/IFFT: `np.fft.fft(..., axis=0)` and `ifft`.

Computes `cols` independent length-`rows` 1D complex discrete Fourier transforms
(when `direction < 0`) or inverse transforms (when `direction > 0`) along axis 0
of a C-contiguous `(rows, cols)` `complex128` matrix, multiplied by real `scale`:

    out[k, c] = scale * sum_{j=0}^{rows-1} x[j, c] * exp(direction * 2*pi*i * j * k / rows)

for any power-of-two `rows` in `[1, 262_144]` and any `cols >= 1`.

`tw` is the caller-provided read-only table of `rows` `complex128` stage-packed
forward twiddle factors (identical layout to `fft_inexact_c128`). `scratch` is a
caller-provided writable `complex128` working buffer of `rows * min(cols, 16)`
elements: when `cols <= 16` the kernel ping-pongs between `out` and `scratch`,
and when `cols > 16` it tiles across strips of 8 columns using two `(rows, 8)`
halves of `scratch` so working memory stays bounded and cache-resident.

The kernel returns `0` on success, or `HK_KERNEL_DECLINED` (`SIZE_MAX`) when
any real or imaginary component of `x` is non-finite or has magnitude at least
`2**769` (IEEE-754 biased exponent `>= 0x700`), without raising floating-point
exception flags.

Accuracy is bounded in relative L2 norm by `16 * eps * max(1, log2(rows))`
against NumPy's `pocketfft`, where `eps = 2**-52`.
"""
from __future__ import annotations

import math

import numpy as np

from judge.draws import log_uniform_int
from judge.spec import TOLERANCE_REL_L2, Declines, In, Kernel, Out, Scalar, ScalarSet, Scratch, Size, Times

# Largest column length verified and timed by the judge (2^18 = 262,144).
MAX_ROWS = 1 << 18
# Above this row count, run the thin large sweep so multi-column sweeps stay fast.
CHECK_MAX_ROWS = 65536
# Strip width cap: when cols > STRIP_CAP_COLS, scratch holds 2 * rows * 8 elements.
SCRATCH_CAP_COLS = 16
# Default column count (Astropy Lomb-Scargle typical batch width).
DEFAULT_COLS = 8
# Checked column counts exercising scalar tail, 2-col, 4-col, 8-col, and >16 strip tiling.
CHECKED_COLS = (1, 2, 3, 5, 7, 9, 15, 17, 24)
# Timed column counts matching small, cache-line, and strip-tiled widths.
TIMED_COLS = (4, 16)
# Drawn column count range.
DRAWN_COLS = (1, 32)
# IEEE-754 float64 machine epsilon (2^-52).
EPS = float(np.finfo(np.float64).eps)
# Relative L2 error multiplier on `eps * max(1, log2(rows))`.
REL_L2_FACTOR = 16.0
# Magnitude threshold matching biased exponent >= 0x700 (|v| >= 2^769).
DECLINE_MAGNITUDE = float(2.0 ** 769)
# Scales drawn by `draw_scalars`.
DRAWN_SCALES = (1.0, 0.5, 0.25, 1.0 / math.sqrt(2.0), 0.375)


def is_power_of_two(n: int) -> bool:
    """Return True when `n` is a power of two within `[1, MAX_ROWS]`.

    Args:
        n: Candidate row count.

    Returns:
        True iff `1 <= n <= MAX_ROWS` and `n` is a power of two.
    """
    return 1 <= n <= MAX_ROWS and (n & (n - 1)) == 0


def build_twiddles(n: int, _scalars: dict | None = None) -> np.ndarray:
    """Build the stage-packed forward twiddle table of length `n` for Stockham radix-4/2.

    Args:
        n: Power-of-two transform length (`>= 1`).
        _scalars: Unused scalar values dict required by `In(..., fixed=...)`.

    Returns:
        Contiguous `complex128` array of length `n`.
    """
    tw = np.ones(n, dtype=np.complex128)
    if n < 8:
        return tw
    offset = 0
    m = 4
    while 4 * m <= n:
        j = np.arange(m, dtype=np.float64)
        base = -2.0 * np.pi / (4.0 * m)
        for p in (1, 2, 3):
            angles = (p * base) * j
            tw[offset:offset + m] = np.cos(angles) + 1j * np.sin(angles)
            offset += m
        m *= 4
    if m == n // 2:
        j = np.arange(m, dtype=np.float64)
        angles = (-2.0 * np.pi / n) * j
        tw[offset:offset + m] = np.cos(angles) + 1j * np.sin(angles)
    return tw


def _scratch_capacity(rows: int, scalars: dict[str, int | float]) -> int:
    """Return required scratch capacity in complex128 elements: `rows * min(cols, 16)`.

    Args:
        rows: Transform length along axis 0.
        scalars: Call scalar values containing `cols`.

    Returns:
        Working buffer capacity in elements.
    """
    return rows * min(int(scalars["cols"]), SCRATCH_CAP_COLS)


def _rel_l2_bound(rows: int) -> float:
    """Return the allowed relative L2 error for a transform of length `rows`.

    Args:
        rows: Transform length.

    Returns:
        `REL_L2_FACTOR * EPS * max(1.0, log2(max(rows, 2)))`.
    """
    return REL_L2_FACTOR * EPS * max(1.0, math.log2(max(rows, 2)))


def _must_decline(x: np.ndarray, _cols: int, _direction: int, _scale: float) -> bool:
    """Return True when any component of `x` is non-finite or >= 2^769 in magnitude.

    Args:
        x: Input flattened `(rows, cols)` `complex128` array.
        _cols: Number of columns (unused).
        _direction: Transform direction (unused).
        _scale: Output scale factor (unused).

    Returns:
        True iff the kernel is allowed to return `HK_KERNEL_DECLINED`.
    """
    parts = x.view(np.float64)
    return bool(np.any(~np.isfinite(parts)) or np.any(np.abs(parts) >= DECLINE_MAGNITUDE))


def oracle(x: np.ndarray, cols: int, direction: int, scale: float) -> np.ndarray:
    """Reference axis=0 DFT/IDFT computed by NumPy's `pocketfft`.

    Args:
        x: Flattened C-contiguous `(rows, cols)` `complex128` input.
        cols: Number of columns (>= 1).
        direction: `-1` for forward FFT, `+1` for inverse FFT.
        scale: Real multiplier applied to the unscaled transform.

    Returns:
        Flattened `(rows, cols)` `complex128` transform result.
    """
    rows = len(x) // cols
    mat = x.reshape(rows, cols)
    raw = np.fft.fft(mat, axis=0, norm="backward") if direction < 0 else np.fft.ifft(mat, axis=0, norm="forward")
    res = raw if scale == 1.0 else raw * scale
    return res.ravel()


def _scalar_sets() -> list[ScalarSet]:
    """Return checked and timed column-width / inverse scalar sets."""
    sets = [ScalarSet(f"cols_{c}", {"cols": c}, timed=c in TIMED_COLS) for c in sorted(CHECKED_COLS + TIMED_COLS)]
    sets.append(ScalarSet("ifft_forward", {"cols": 8, "direction": 1, "scale": 1.0}, timed=True))
    return sets


def _draw_scalars(rng: np.random.Generator) -> dict[str, int | float]:
    """Draw a random `(cols, direction, scale)` scalar combination.

    Args:
        rng: NumPy random generator supplied by the judge.

    Returns:
        Dict with `cols`, `direction`, and `scale`.
    """
    return {
        "cols": log_uniform_int(rng, *DRAWN_COLS),
        "direction": int(rng.choice([-1, 1])),
        "scale": float(rng.choice(DRAWN_SCALES)),
    }


KERNEL = Kernel(
    name="fft_cols_inexact_c128",
    returns="usize",
    args=[
        In("x", "c128", len=Times("cols")),
        In("tw", "c128", fixed=build_twiddles),
        Out("out", "c128", capacity=Times("cols")),
        Scratch("scratch", "c128", capacity=_scratch_capacity),
        Size("rows"),
        Scalar("cols", "usize", DEFAULT_COLS),
        Scalar("direction", "i64", -1),
        Scalar("scale", "f64", 1.0),
    ],
    oracle=oracle,
    mode={TOLERANCE_REL_L2: _rel_l2_bound},
    min_n=1,
    check_max_n=CHECK_MAX_ROWS,
    large_checks=True,
    valid_n=is_power_of_two,
    bench_sizes=(16, 64, 256, 1024, 4096, 16384, 65536),
    declines=Declines(when=_must_decline, why="non-finite or |component| >= 2^769"),
    scalar_sets=_scalar_sets(),
    draw_scalars=_draw_scalars,
)
