"""Inexact power-of-two 1D complex128 FFT/IFFT: `np.fft.fft` and `np.fft.ifft`.

Computes the length-`n` complex discrete Fourier transform (when `direction < 0`)
or inverse discrete Fourier transform (when `direction > 0`), multiplied by real
`scale`:

    out[k] = scale * sum_{j=0}^{n-1} x[j] * exp(direction * 2*pi*i * j * k / n)

for any power-of-two length `n` in `[1, 1_048_576]`.

`tw` is a caller-provided read-only table of `n` `complex128` stage-packed
forward twiddle factors (`exp(-2*pi*i * p * j / (4*m))` for each radix-4 stage
`m = 4, 16, ...` with `p = 1, 2, 3`, followed by `exp(-2*pi*i * j / n)` for a
trailing radix-2 stage when `log2(n)` is odd). `scratch` is a caller-provided
writable `complex128` working buffer of `n` elements.

The kernel returns `0` on success, or `HK_KERNEL_DECLINED` (`SIZE_MAX`) when
any real or imaginary component of `x` is non-finite or has magnitude at least
`2**769` (IEEE-754 biased exponent `>= 0x700`), without raising floating-point
exception flags.

Accuracy is bounded in relative L2 norm by `16 * eps * max(1, log2(n))` against
NumPy's `pocketfft`, where `eps = 2**-52`.
"""
from __future__ import annotations

import math

import numpy as np

from judge.spec import TOLERANCE_REL_L2, Declines, In, Kernel, Out, Scalar, ScalarSet, Scratch, Size

# Largest transform length verified and timed by the judge (2^20 = 1,048,576).
MAX_N = 1 << 20
# IEEE-754 float64 machine epsilon (2^-52).
EPS = float(np.finfo(np.float64).eps)
# Relative L2 error multiplier on `eps * max(1, log2(n))`.
REL_L2_FACTOR = 16.0
# Magnitude threshold matching biased exponent >= 0x700 (1792 - 1023 = 769).
# Every NaN, infinity, and extreme finite value with |v| >= 2^769 declines.
DECLINE_MAGNITUDE = float(2.0 ** 769)
# Scales drawn by `draw_scalars`: unit, inverse powers of two, and non-powers
# exercising fused output scaling without overflowing or underflowing.
DRAWN_SCALES = (1.0, 0.5, 0.25, 0.125, 1.0 / math.sqrt(2.0), 0.375, 2.0)


def is_power_of_two(n: int) -> bool:
    """Return True when `n` is a power of two within `[1, MAX_N]`.

    Args:
        n: Candidate transform length.

    Returns:
        True iff `1 <= n <= MAX_N` and `n` is a power of two.
    """
    return 1 <= n <= MAX_N and (n & (n - 1)) == 0


def build_twiddles(n: int, _scalars: dict | None = None) -> np.ndarray:
    """Build the stage-packed forward twiddle table of length `n` for Stockham radix-4/2.

    Stage `m = 1` uses trivial unit twiddles and consumes 0 entries.
    Each radix-4 stage `m in {4, 16, ...}` with `4 * m <= n` packs `3 * m`
    contiguous entries: `w1[0..m)`, `w2[0..m)`, `w3[0..m)` where
    `wp[j] = exp(-2*pi*i * p * j / (4*m))`. If `log2(n)` is odd, the final
    radix-2 stage (`m = n // 2`) packs `m` entries `exp(-2*pi*i * j / n)`.
    Total used entries are `max(0, n - 4)`; remaining entries are `1 + 0j`.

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


def _rel_l2_bound(n: int) -> float:
    """Return the allowed relative L2 error for a transform of length `n`.

    Args:
        n: Transform length.

    Returns:
        `REL_L2_FACTOR * EPS * max(1.0, log2(max(n, 2)))`.
    """
    return REL_L2_FACTOR * EPS * max(1.0, math.log2(max(n, 2)))


def _must_decline(x: np.ndarray, _direction: int, _scale: float) -> bool:
    """Return True when any component of `x` is non-finite or >= 2^769 in magnitude.

    Args:
        x: Input `complex128` array.
        _direction: Transform direction scalar (unused).
        _scale: Output scale scalar (unused).

    Returns:
        True iff the kernel is allowed to return `HK_KERNEL_DECLINED`.
    """
    parts = x.view(np.float64)
    return bool(np.any(~np.isfinite(parts)) or np.any(np.abs(parts) >= DECLINE_MAGNITUDE))


def oracle(x: np.ndarray, direction: int, scale: float) -> np.ndarray:
    """Reference DFT/IDFT computed by NumPy's `pocketfft`.

    Args:
        x: Input `complex128` array of power-of-two length.
        direction: `-1` for forward FFT, `+1` for inverse FFT.
        scale: Real multiplier applied to the unscaled transform.

    Returns:
        Scaled `complex128` transform result.
    """
    raw = np.fft.fft(x, norm="backward") if direction < 0 else np.fft.ifft(x, norm="forward")
    return raw if scale == 1.0 else raw * scale


def _draw_scalars(rng: np.random.Generator) -> dict[str, int | float]:
    """Draw a random `(direction, scale)` scalar combination.

    Args:
        rng: NumPy random generator supplied by the judge.

    Returns:
        Dict with `direction` in `{-1, 1}` and `scale` from `DRAWN_SCALES`.
    """
    return {
        "direction": int(rng.choice([-1, 1])),
        "scale": float(rng.choice(DRAWN_SCALES)),
    }


KERNEL = Kernel(
    name="fft_inexact_c128",
    returns="usize",
    args=[
        In("x", "c128"),
        In("tw", "c128", fixed=build_twiddles),
        Out("out", "c128"),
        Scratch("scratch", "c128"),
        Size("n"),
        Scalar("direction", "i64", -1),
        Scalar("scale", "f64", 1.0),
    ],
    oracle=oracle,
    mode={TOLERANCE_REL_L2: _rel_l2_bound},
    min_n=1,
    valid_n=is_power_of_two,
    declines=Declines(when=_must_decline, why="non-finite or |component| >= 2^769"),
    scalar_sets=[
        ScalarSet("ifft_unscaled", {"direction": 1, "scale": 1.0}),
        ScalarSet("ifft_scaled", {"direction": 1, "scale": 0.0625}),
        ScalarSet("fft_ortho", {"direction": -1, "scale": 0.25}),
    ],
    draw_scalars=_draw_scalars,
)
