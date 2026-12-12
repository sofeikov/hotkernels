"""Inexact 2-3-5 smooth composite 1D complex128 FFT/IFFT: `np.fft.fft` and `np.fft.ifft`.

Computes the length-`n` complex discrete Fourier transform (when `direction < 0`)
or inverse discrete Fourier transform (when `direction > 0`), multiplied by real
`scale`:

    out[k] = scale * sum_{j=0}^{n-1} x[j] * exp(direction * 2*pi*i * j * k / n)

for any 2-3-5 smooth integer `n = 2^a * 3^b * 5^c` in `[1, 1_048_576]`.

Radices are ordered deterministically: all radix-4 stages (`n % 4 == 0`),
optional radix-2 (`n % 2 == 0`), all radix-3 stages, then all radix-5 stages.
Stage 0 uses trivial unit twiddles and consumes 0 entries in `tw`; each later
stage of radix `r` and sub-transform width `m` consumes `(r - 1) * m` contiguous
entries `exp(-2*pi*i * p * j / (r * m))` for `p = 1 .. r - 1` and `j = 0 .. m - 1`
(total used entries `<= n - r0 < n`). `scratch` is a caller-provided writable
`complex128` working buffer of `n` elements.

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
# Above this length, use the thin large sweep so multi-radix sweeps stay fast.
CHECK_MAX_N = 65536
# IEEE-754 float64 machine epsilon (2^-52).
EPS = float(np.finfo(np.float64).eps)
# Relative L2 error multiplier on `eps * max(1, log2(n))`.
REL_L2_FACTOR = 16.0
# Magnitude threshold matching biased exponent >= 0x700 (|v| >= 2^769).
DECLINE_MAGNITUDE = float(2.0 ** 769)
# Representative 2-3-5 smooth composite lengths beyond exhaustive small counts
# and powers of two: exercises pure 3/5 powers, mixed 2/3/5, odd-m tails,
# audio/signal frame sizes, and large L2/DRAM transforms.
SMOOTH_EXTRA_SIZES = (
    72, 75, 80, 81, 90, 96, 100, 108, 120, 125, 135, 144, 150, 160, 180, 200,
    216, 225, 240, 243, 250, 270, 300, 320, 360, 375, 400, 405, 432, 450, 480,
    500, 540, 600, 625, 640, 675, 720, 750, 800, 810, 900, 960, 1000, 1080,
    1200, 1250, 1350, 1440, 1500, 1600, 1800, 1920, 2000, 2160, 2400, 2500,
    2700, 3000, 3125, 3200, 3600, 3840, 4000, 4320, 4500, 4800, 5000, 6000,
    7200, 7500, 8000, 9000, 9600, 10000, 12000, 15000, 16000, 18000, 20000,
    24000, 25000, 30000, 32000, 40000, 45000, 48000, 50000, 60000, 75000,
    100000, 120000, 150000, 200000, 240000, 300000, 480000, 600000, 750000,
    960000, 1000000,
)
# Timing sizes spanning small, L1/L2-resident, and out-of-cache smooth composites.
BENCH_SIZES = (12, 60, 240, 1000, 4800, 15000, 48000, 240000, 960000)
# Scales drawn by `draw_scalars`.
DRAWN_SCALES = (1.0, 0.5, 0.25, 1.0 / math.sqrt(2.0), 0.375, 2.0)


def is_smooth_235(n: int) -> bool:
    """Return True when `n` is a 2-3-5 smooth integer within `[1, MAX_N]`.

    Args:
        n: Candidate transform length.

    Returns:
        True iff `1 <= n <= MAX_N` and `n` has no prime factors outside `{2, 3, 5}`.
    """
    if n < 1 or n > MAX_N:
        return False
    rem = n
    while rem % 2 == 0:
        rem //= 2
    while rem % 3 == 0:
        rem //= 3
    while rem % 5 == 0:
        rem //= 5
    return rem == 1


def factor_smooth_235(n: int) -> list[int]:
    """Return the deterministic radix sequence for a 2-3-5 smooth `n >= 1`.

    Order: all radix-4 stages (`n % 4 == 0`), optional radix-2 (`n % 2 == 0`),
    all radix-3 stages, then all radix-5 stages.

    Args:
        n: 2-3-5 smooth positive integer.

    Returns:
        List of stage radices from `{2, 3, 4, 5}` whose product equals `n`.
    """
    radices: list[int] = []
    rem = n
    while rem % 4 == 0:
        radices.append(4)
        rem //= 4
    if rem % 2 == 0:
        radices.append(2)
        rem //= 2
    while rem % 3 == 0:
        radices.append(3)
        rem //= 3
    while rem % 5 == 0:
        radices.append(5)
        rem //= 5
    return radices


def build_twiddles(n: int, _scalars: dict | None = None) -> np.ndarray:
    """Build the stage-packed forward twiddle table of length `n` for Stockham 2-3-4-5.

    Args:
        n: 2-3-5 smooth transform length (`>= 1`).
        _scalars: Unused scalar values dict required by `In(..., fixed=...)`.

    Returns:
        Contiguous `complex128` array of length `n`.
    """
    tw = np.ones(n, dtype=np.complex128)
    radices = factor_smooth_235(n)
    if len(radices) <= 1:
        return tw
    offset = 0
    m = radices[0]
    for r in radices[1:]:
        j = np.arange(m, dtype=np.float64)
        base = -2.0 * np.pi / (r * m)
        for p in range(1, r):
            angles = (p * base) * j
            tw[offset:offset + m] = np.cos(angles) + 1j * np.sin(angles)
            offset += m
        m *= r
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
        x: Input `complex128` array of 2-3-5 smooth length.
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
    name="fft_smooth_inexact_c128",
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
    check_max_n=CHECK_MAX_N,
    large_checks=True,
    valid_n=is_smooth_235,
    extra_sizes=SMOOTH_EXTRA_SIZES,
    bench_sizes=BENCH_SIZES,
    declines=Declines(when=_must_decline, why="non-finite or |component| >= 2^769"),
    scalar_sets=[
        ScalarSet("ifft_unscaled", {"direction": 1, "scale": 1.0}),
        ScalarSet("ifft_scaled", {"direction": 1, "scale": 0.0625}),
        ScalarSet("fft_ortho", {"direction": -1, "scale": 0.25}),
    ],
    draw_scalars=_draw_scalars,
)
