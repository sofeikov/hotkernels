"""Tests for the bounded-buffer sparse selection path (issue 482).

Exercises the density-probe, per-thread 1 MB buffer, mid-mask buffer-overflow
switch back to counting, dirty mask bytes in each phase, and concurrent worker
threads whose per-thread buffers are freed on thread exit.
"""
from __future__ import annotations

import threading

import numpy as np
import pytest

import hotkernels

# Element count larger than the 1 MB per-thread scratch buffer even for 1-byte
# elements, so a mask with a sparse prefix and dense tail overflows the buffer
# for every element width (1, 2, 4 and 8 bytes).
OVERFLOW_N = 1_200_000
# Length of the density-probe block (COMPRESS_BLOCK / NONZERO_BLOCK).
PROBE_BLOCK = 2048
# Non-zero byte values above 1 used to test dirty-mask handling in each phase.
DIRTY_BYTE_EARLY = 3
DIRTY_BYTE_MID = 5
DIRTY_BYTE_TAIL = 7
# Worker thread count for concurrent TLS isolation and destructor checks.
WORKER_THREADS = 4

COMPRESS_DTYPES = (
    np.float64,
    np.int64,
    np.float32,
    np.int32,
    np.int16,
    np.uint16,
    np.uint8,
    np.int8,
    np.bool_,
)


def _make_overflow_masks(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build masks whose first PROBE_BLOCK bytes are False and whose tail is all True.

    Args:
        n: Total mask length; must exceed PROBE_BLOCK + 10_000.

    Returns:
        Four boolean masks: clean, dirty in piece 0, dirty in the buffered
        middle, and dirty near the end after the buffer-overflow switch.
    """
    clean = np.zeros(n, dtype=np.bool_)
    clean[PROBE_BLOCK:] = True

    dirty_early = clean.copy()
    dirty_early.view(np.uint8)[17] = DIRTY_BYTE_EARLY

    dirty_mid = clean.copy()
    dirty_mid.view(np.uint8)[PROBE_BLOCK + 5000] = DIRTY_BYTE_MID

    dirty_tail = clean.copy()
    dirty_tail.view(np.uint8)[-10] = DIRTY_BYTE_TAIL

    return clean, dirty_early, dirty_mid, dirty_tail


def _check_selection_paths(n: int) -> None:
    """Compare hotkernels against NumPy across sparse-to-dense overflow masks.

    Args:
        n: Element count for the arrays and masks.
    """
    masks = _make_overflow_masks(n)
    base = np.arange(n, dtype=np.int64) % 127

    for dtype in COMPRESS_DTYPES:
        x = base.astype(dtype)
        for mask in masks:
            expected = x[mask]
            with hotkernels.enabled():
                got = x[mask]
                got_compress = np.compress(mask, x)
                got_extract = np.extract(mask, x)
            assert np.array_equal(got, expected), f"x[mask] mismatch for {dtype}"
            assert np.array_equal(got_compress, expected), f"np.compress mismatch for {dtype}"
            assert np.array_equal(got_extract, expected), f"np.extract mismatch for {dtype}"

    for mask in masks:
        expected_nz = np.nonzero(mask)[0]
        expected_fnz = np.flatnonzero(mask)
        with hotkernels.enabled():
            got_nz = np.nonzero(mask)[0]
            got_where = np.where(mask)[0]
            got_fnz = np.flatnonzero(mask)
        assert np.array_equal(got_nz, expected_nz)
        assert np.array_equal(got_where, expected_nz)
        assert np.array_equal(got_fnz, expected_fnz)


def test_sparse_to_dense_buffer_overflow() -> None:
    """A mask with a sparse prefix and dense tail switches cleanly when the 1 MB buffer fills."""
    _check_selection_paths(OVERFLOW_N)


def test_sparse_selection_threaded() -> None:
    """Concurrent threads each get their own buffer and agree with NumPy on sparse and overflowing masks."""
    errors: list[BaseException] = []
    # 300,000 elements overflows the 1 MB buffer for 4- and 8-byte elements while
    # staying fast enough to run across four threads simultaneously.
    thread_n = 300_000

    def worker() -> None:
        """Run selection checks inside a worker thread."""
        try:
            _check_selection_paths(thread_n)
        except BaseException as exc:  # noqa: BLE001 - propagate any worker failure to main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(WORKER_THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        pytest.fail(f"Worker thread failed: {errors[0]!r}")
