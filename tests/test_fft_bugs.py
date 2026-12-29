"""Regression tests for FFT binding bugs fixed for issue #680.

Covers:
1. Channel isolation for non-last-axis `np.fft.rfft` and `np.fft.irfft`
   (dead all-zero channels stay exactly zero and high-dynamic-range neighbours
   do not leak rounding error).
2. Per-thread FFT scratch buffer cleanup on worker thread exit.
3. Byte-bounded refcounted LRU cache for smooth 2-3-5 twiddle tables and
   cleanup on `hotkernels.uninstall()`.
4. Preservation of NumPy floating-point warnings/exceptions when 2D `s=`
   crops rows or columns holding non-finite or huge values.
5. `ifft2` and `irfft2` `out=` parity with the installed NumPy version.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import hotkernels

# Deterministic RNG seed for test inputs.
SEED = 680
# Column counts spanning even and odd widths, including >16 tiling.
COL_COUNTS = (2, 3, 4, 5, 8, 16, 20)
# Transform length used for column-isolation tests.
COL_ROWS = 1024
# Dynamic-range multiplier for neighbour-column accuracy test.
BIG_CHANNEL_SCALE = 1e12
# Maximum allowed relative L2 error on the quiet neighbouring channel.
QUIET_CHANNEL_REL_L2 = 1e-13
# Number of thread-pool batches and workers per batch for the scratch-leak test.
SCRATCH_LEAK_BATCHES = 20
SCRATCH_LEAK_WORKERS = 4
# Image shape for the scratch-leak test (~2 MB per worker for rfft2).
SCRATCH_LEAK_SHAPE = (512, 512)
# Maximum allowed memory growth across worker-pool batches (MB).
SCRATCH_LEAK_MAX_MB = 12.0
# Smooth-cache sweep parameters.
SMOOTH_SWEEP_LOW = 100_000
SMOOTH_SWEEP_HIGH = 1_000_000
SMOOTH_SWEEP_DRAWS = 160
# Upper bound on held memory during the smooth-cache sweep (MB).
SMOOTH_CACHE_MAX_HELD_MB = 64.0
# Upper bound on held memory remaining after uninstall() (MB).
SMOOTH_CACHE_AFTER_UNINSTALL_MB = 16.0
# Concurrent smooth-cache stress parameters.
STRESS_THREADS = 4
STRESS_ITERS = 30
# Bytes per mebibyte.
MIB = 1024 * 1024
# Expected sentinel value for verifying untouched out= buffers.
OUT_SENTINEL = -123.5
# Smallest 2-3-5 smooth factor list.
SMOOTH_FACTORS = (2, 3, 5)


class _Mallinfo2(ctypes.Structure):
    """Mirror of glibc's `struct mallinfo2`."""

    _fields_ = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd",
        "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost",
    )]


def _glibc_used_bytes() -> int | None:
    """Return total bytes currently handed out by glibc malloc, or None if unavailable.

    Returns:
        `uordblks + hblkhd` from `mallinfo2()`, or None on non-glibc platforms.
    """
    if not sys.platform.startswith("linux"):
        return None
    libc = ctypes.CDLL(None)
    mallinfo2 = getattr(libc, "mallinfo2", None)
    if mallinfo2 is None:
        return None
    mallinfo2.restype = _Mallinfo2
    info = mallinfo2()
    return int(info.uordblks + info.hblkhd)


def _next_smooth_even(start: int) -> int:
    """Return the smallest even 2-3-5 smooth integer >= `start`.

    Args:
        start: Positive lower bound.

    Returns:
        An even integer whose only prime factors are 2, 3, and 5.
    """
    n = start if start % 2 == 0 else start + 1
    while True:
        rem = n
        for factor in SMOOTH_FACTORS:
            while rem % factor == 0:
                rem //= factor
        if rem == 1:
            return n
        n += 2


def _taken_count(kernel: str) -> int:
    """Return the binding's call counter for `kernel`.

    Args:
        kernel: Kernel counter name in `_binding.counters()`.

    Returns:
        Number of calls recorded for `kernel`.
    """
    binding = hotkernels._load_binding()  # noqa: SLF001 - inspect dispatch counter directly
    return int(binding.counters()[0][kernel])


def _rel_l2(got: np.ndarray, expected: np.ndarray) -> float:
    """Compute relative L2 error between `got` and `expected`.

    Args:
        got: Computed array.
        expected: Reference array with the same shape.

    Returns:
        `||got - expected||_2 / ||expected||_2` (0.0 when `expected` is all zeros).
    """
    diff = np.ascontiguousarray(got) - np.ascontiguousarray(expected)
    ref = float(np.linalg.norm(expected))
    if ref == 0.0:
        return float(np.linalg.norm(diff))
    return float(np.linalg.norm(diff) / ref)


def test_rfft_irfft_cols_isolate_zero_channel() -> None:
    """Dead all-zero columns stay exactly zero for both even and odd column counts."""
    rng = np.random.default_rng(SEED)
    for cols in COL_COUNTS:
        rec = rng.standard_normal((COL_ROWS, cols))
        rec[:, 1] = 0.0
        spec = np.fft.rfft(rec, axis=0)
        spec_pad = np.fft.rfft(rec, n=COL_ROWS * 2, axis=0)
        spec_trunc = np.fft.rfft(rec, n=COL_ROWS // 2, axis=0)

        spec_in = rng.standard_normal((COL_ROWS // 2 + 1, cols)) + 1j * rng.standard_normal((COL_ROWS // 2 + 1, cols))
        spec_in[:, 1] = 0.0

        with hotkernels.enabled(inexact=True):
            before_r = _taken_count("rfft_cols_inexact_f64")
            before_i = _taken_count("irfft_cols_inexact_c128")
            got_r = np.fft.rfft(rec, axis=0)
            got_r_pad = np.fft.rfft(rec, n=COL_ROWS * 2, axis=0)
            got_r_trunc = np.fft.rfft(rec, n=COL_ROWS // 2, axis=0)
            got_r_ortho = np.fft.rfft(rec, axis=0, norm="ortho")
            got_i = np.fft.irfft(spec_in, axis=0)
            got_i_pad = np.fft.irfft(spec_in, n=COL_ROWS * 2, axis=0)
            got_i_trunc = np.fft.irfft(spec_in, n=COL_ROWS // 2, axis=0)
            got_i_fwd = np.fft.irfft(spec_in, axis=0, norm="forward")
            after_r = _taken_count("rfft_cols_inexact_f64")
            after_i = _taken_count("irfft_cols_inexact_c128")

        assert after_r > before_r, f"rfft_cols_inexact_f64 not taken for cols={cols}"
        assert after_i > before_i, f"irfft_cols_inexact_c128 not taken for cols={cols}"
        assert not got_r[:, 1].any(), f"rfft zero channel leaked for cols={cols}"
        assert not got_r_pad[:, 1].any(), f"rfft padded zero channel leaked for cols={cols}"
        assert not got_r_trunc[:, 1].any(), f"rfft truncated zero channel leaked for cols={cols}"
        assert not got_r_ortho[:, 1].any(), f"rfft ortho zero channel leaked for cols={cols}"
        assert not got_i[:, 1].any(), f"irfft zero channel leaked for cols={cols}"
        assert not got_i_pad[:, 1].any(), f"irfft padded zero channel leaked for cols={cols}"
        assert not got_i_trunc[:, 1].any(), f"irfft truncated zero channel leaked for cols={cols}"
        assert not got_i_fwd[:, 1].any(), f"irfft forward zero channel leaked for cols={cols}"
        assert _rel_l2(got_r[:, 0], spec[:, 0]) < QUIET_CHANNEL_REL_L2
        assert _rel_l2(got_r_pad[:, 0], spec_pad[:, 0]) < QUIET_CHANNEL_REL_L2
        assert _rel_l2(got_r_trunc[:, 0], spec_trunc[:, 0]) < QUIET_CHANNEL_REL_L2


def test_rfft_irfft_cols_high_dynamic_range_and_parallel() -> None:
    """Large neighbouring column does not pollute a small column, serially or under threads=2."""
    rng = np.random.default_rng(SEED + 1)
    rec = rng.standard_normal((2, COL_ROWS, 4))
    rec[:, :, 0] *= BIG_CHANNEL_SCALE
    rec[:, :, 2] = 0.0
    exp_r = np.fft.rfft(rec, axis=1)

    spec_in = rng.standard_normal((2, COL_ROWS // 2 + 1, 4)) + 1j * rng.standard_normal((2, COL_ROWS // 2 + 1, 4))
    spec_in[:, :, 0] *= BIG_CHANNEL_SCALE
    spec_in[:, :, 2] = 0.0
    exp_i = np.fft.irfft(spec_in, axis=1)

    binding = hotkernels._load_binding()  # noqa: SLF001 - force parallel FFT job dispatch
    binding.set_parallel_threshold(1)
    try:
        with hotkernels.enabled(inexact=True, threads=2):
            before_r = _taken_count("rfft_cols_inexact_f64")
            before_i = _taken_count("irfft_cols_inexact_c128")
            got_r = np.fft.rfft(rec, axis=1)
            got_i = np.fft.irfft(spec_in, axis=1)
            after_r = _taken_count("rfft_cols_inexact_f64")
            after_i = _taken_count("irfft_cols_inexact_c128")
    finally:
        binding.set_parallel_threshold(0)

    assert after_r > before_r
    assert after_i > before_i
    assert not got_r[:, :, 2].any()
    assert not got_i[:, :, 2].any()
    assert _rel_l2(got_r[:, :, 1], exp_r[:, :, 1]) < QUIET_CHANNEL_REL_L2
    assert _rel_l2(got_i[:, :, 1], exp_i[:, :, 1]) < QUIET_CHANNEL_REL_L2


def test_thread_exit_frees_fft_scratch() -> None:
    """Short-lived worker threads doing large FFTs free their TLS scratch buffers on exit."""
    if _glibc_used_bytes() is None:
        pytest.skip("glibc mallinfo2 is unavailable on this platform")
    rng = np.random.default_rng(SEED + 2)
    images = [rng.random(SCRATCH_LEAK_SHAPE) for _ in range(SCRATCH_LEAK_WORKERS)]

    def worker(img: np.ndarray) -> float:
        """Run growing FFT transforms in a worker thread to exercise TLS realloc + exit free.

        Args:
            img: Input 2D float64 array.

        Returns:
            Magnitude of the DC bin (keeps output live until return).
        """
        np.fft.rfft(img[0, :1024])
        np.fft.rfft(img.ravel()[:65536])
        return float(abs(np.fft.rfft2(img)[0, 0]))

    with hotkernels.enabled(inexact=True):
        # Warm up one batch so NumPy/Python thread infrastructure allocates once.
        with ThreadPoolExecutor(SCRATCH_LEAK_WORKERS) as pool:
            list(pool.map(worker, images))
        baseline = _glibc_used_bytes()
        assert baseline is not None

        for _ in range(SCRATCH_LEAK_BATCHES):
            with ThreadPoolExecutor(SCRATCH_LEAK_WORKERS) as pool:
                list(pool.map(worker, images))

        after = _glibc_used_bytes()
        assert after is not None

    delta_mb = (after - baseline) / MIB
    assert delta_mb < SCRATCH_LEAK_MAX_MB, (
        f"FFT scratch buffers leaked across worker threads: +{delta_mb:.1f} MB"
    )


def test_smooth_cache_is_bounded_and_cleared_on_uninstall() -> None:
    """Many distinct large 2-3-5 smooth lengths stay memory-bounded and clear on uninstall()."""
    used_start = _glibc_used_bytes()
    if used_start is None:
        pytest.skip("glibc mallinfo2 is unavailable on this platform")

    rng = np.random.default_rng(SEED + 3)
    raw_lengths = rng.integers(SMOOTH_SWEEP_LOW, SMOOTH_SWEEP_HIGH, SMOOTH_SWEEP_DRAWS)
    smooth_lengths = sorted({
        n for length in raw_lengths
        if ((n := _next_smooth_even(int(length))) & (n - 1)) != 0
    })
    assert len(smooth_lengths) >= 50

    hotkernels.install(inexact=True)
    try:
        sample_checked = False
        for length in smooth_lengths:
            buf = np.ones(length, dtype=np.float64)
            got = np.fft.rfft(buf)
            if not sample_checked:
                # Constant 1s transform has DC == length and all other bins ~0.
                assert abs(got[0] - length) < 1e-6
                sample_checked = True
            del buf, got
        held_mb = (_glibc_used_bytes() - used_start) / MIB
    finally:
        hotkernels.uninstall()

    after_uninstall_mb = (_glibc_used_bytes() - used_start) / MIB
    assert held_mb < SMOOTH_CACHE_MAX_HELD_MB, (
        f"smooth_cache exceeded bound during sweep: {held_mb:.1f} MB"
    )
    assert after_uninstall_mb < SMOOTH_CACHE_AFTER_UNINSTALL_MB, (
        f"smooth_cache retained memory after uninstall(): {after_uninstall_mb:.1f} MB"
    )


def test_smooth_cache_concurrent_eviction() -> None:
    """Concurrent threads sweeping distinct smooth lengths evict safely without crashing."""
    lengths = [_next_smooth_even(40_000 + i * 1_500) for i in range(STRESS_ITERS)]
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        """Sweep smooth FFT lengths in a worker thread.

        Args:
            tid: Thread index offsetting the traversal order.
        """
        try:
            for step in range(STRESS_ITERS):
                n = lengths[(step + tid * 7) % len(lengths)]
                x = np.ones(n, dtype=np.float64)
                y = np.fft.rfft(x)
                assert abs(y[0] - n) < 1e-6
        except BaseException as exc:  # noqa: BLE001 - report worker failure on main thread
            errors.append(exc)

    with hotkernels.enabled(inexact=True):
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(STRESS_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, f"Concurrent smooth-cache worker failed: {errors[0]!r}"


def _raises_fp_error(fn: object, arr: np.ndarray, s: tuple[int, int], out: np.ndarray | None = None) -> bool:
    """Call `fn(arr, s=s, axes=(-2, -1), ...)` under `errstate(all='raise')`.

    Args:
        fn: One of `np.fft.fft2`, `ifft2`, `rfft2`, `irfft2`.
        arr: Input array.
        s: Target 2D transform shape.
        out: Optional output buffer.

    Returns:
        True when `FloatingPointError` was raised, False otherwise.
    """
    kwargs: dict[str, object] = {"s": s, "axes": (-2, -1)}
    if out is not None:
        kwargs["out"] = out
    try:
        with np.errstate(all="raise"):
            fn(arr, **kwargs)
        return False
    except FloatingPointError:
        return True


def test_fft2_cut_region_preserves_fp_warnings() -> None:
    """2D `s=` cropping matches NumPy's FloatingPointError when only the cut region has inf/huge values."""
    x64_row = np.ones((16, 16), dtype=np.float64)
    x64_row[10, 3] = np.inf
    x64_row_two = x64_row.copy()
    x64_row_two[11, 5] = np.inf
    x64_huge = np.ones((16, 16), dtype=np.float64)
    x64_huge[12, 2] = 1e308
    x32_huge = np.ones((16, 16), dtype=np.float32)
    x32_huge[10, 3] = np.float32(-3.4e38)
    x32_row = np.ones((16, 16), dtype=np.float32)
    x32_row[10, 3] = np.inf
    x32_row[11, 4] = np.inf
    z128_col = np.ones((16, 16), dtype=np.complex128)
    z128_col[3, 12] = np.inf
    z64_col = np.ones((16, 16), dtype=np.complex64)
    z64_col[3, 12] = np.inf
    z128_3d = np.ones((2, 16, 16), dtype=np.complex128)
    z128_3d[1, 3, 12] = np.inf

    cases = [
        (np.fft.fft2, x64_row, (8, 16)),
        (np.fft.ifft2, x64_row, (8, 16)),
        (np.fft.rfft2, x64_row, (8, 16)),
        (np.fft.rfft2, x64_row_two, (8, 16)),
        (np.fft.fft2, x64_huge, (8, 16)),
        (np.fft.rfft2, x64_huge, (8, 16)),
        (np.fft.fft2, x32_row, (8, 16)),
        (np.fft.rfft2, x32_row, (8, 16)),
        (np.fft.rfft2, x32_huge, (8, 16)),
        (np.fft.irfft2, z128_col, (16, 8)),
        (np.fft.irfft2, z64_col, (16, 8)),
        (np.fft.irfft2, z128_3d, (16, 8)),
    ]
    plain_results = [_raises_fp_error(fn, arr, s) for fn, arr, s in cases]

    with hotkernels.enabled(inexact=True):
        hk_results = [_raises_fp_error(fn, arr, s) for fn, arr, s in cases]

        # Normal finite truncated call still takes the hotkernels 2D kernel.
        before = _taken_count("fft2_inexact_c128")
        np.fft.fft2(np.ones((16, 16), dtype=np.complex128), s=(8, 16))
        after = _taken_count("fft2_inexact_c128")

        # User out= is untouched when irfft2 declines for inf in a cut column.
        sentinel = np.full((16, 8), OUT_SENTINEL, dtype=np.float64)
        _raises_fp_error(np.fft.irfft2, z128_col, (16, 8), out=sentinel)

    assert hk_results == plain_results
    assert plain_results[0] is True  # fft2 inf in cut row
    assert plain_results[1] is True  # ifft2 inf in cut row
    assert plain_results[9] is True  # irfft2 inf in cut col
    assert after > before
    assert np.all(sentinel == OUT_SENTINEL)


def test_ifft2_and_irfft2_out_matches_numpy() -> None:
    """`ifft2` and `irfft2` match the installed NumPy version's handling of `out=`."""
    rng = np.random.default_rng(SEED + 4)
    specs_r = [np.fft.rfft2(rng.normal(size=(64, 64))) for _ in range(3)]
    specs_c = [np.fft.fft2(rng.normal(size=(64, 64))) for _ in range(3)]

    buf_r_plain = np.zeros((64, 64), dtype=np.float64)
    plain_r = [np.fft.irfft2(s, out=buf_r_plain) for s in specs_r]
    plain_r_is_buf = [f is buf_r_plain for f in plain_r]
    plain_r_vals = [float(f[0, 0]) for f in plain_r]

    buf_c_plain = np.zeros((64, 64), dtype=np.complex128)
    plain_c = [np.fft.ifft2(s, out=buf_c_plain) for s in specs_c]
    plain_c_is_buf = [f is buf_c_plain for f in plain_c]
    plain_c_vals = [complex(f[0, 0]) for f in plain_c]

    with hotkernels.enabled(inexact=True):
        buf_r_hk = np.zeros((64, 64), dtype=np.float64)
        hk_r = [np.fft.irfft2(s, out=buf_r_hk) for s in specs_r]
        hk_r_is_buf = [f is buf_r_hk for f in hk_r]
        hk_r_vals = [float(f[0, 0]) for f in hk_r]

        buf_c_hk = np.zeros((64, 64), dtype=np.complex128)
        hk_c = [np.fft.ifft2(s, out=buf_c_hk) for s in specs_c]
        hk_c_is_buf = [f is buf_c_hk for f in hk_c]
        hk_c_vals = [complex(f[0, 0]) for f in hk_c]

    assert hk_r_is_buf == plain_r_is_buf
    assert np.allclose(hk_r_vals, plain_r_vals, rtol=1e-12, atol=1e-12)
    assert np.allclose(buf_r_hk, buf_r_plain, rtol=1e-12, atol=1e-12)
    assert hk_c_is_buf == plain_c_is_buf
    assert np.allclose(hk_c_vals, plain_c_vals, rtol=1e-12, atol=1e-12)
    assert np.allclose(buf_c_hk, buf_c_plain, rtol=1e-12, atol=1e-12)
