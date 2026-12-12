"""Tests of 512-byte result placement during lazy graph evaluation (`_core.c`, `_fused.c`, `evaluate.py`, issue 339).

On Linux/glibc, brk-heap allocations carry an inline 16-byte chunk header, so
consecutive MiB-multiple arrays land +16 bytes apart mod 1 MiB and stall Intel
Raptor Cove's 20-bit store-to-load disambiguator. During `evaluate.compute` and
`evaluate.compute_pending`, `_core`'s `"hotkernels_lazy_align"` handler aligns
allocations >= 64 KiB to 512 bytes via `posix_memalign` (preserving `owndata`,
`base is None`, and plain `free`) without overriding `hotkernels_lazy_pool` or
any user-installed `PyDataMem_Handler`, and without touching eager NumPy.
"""
from __future__ import annotations

import gc
import sys

import numpy as np
import pytest
from numpy._core.multiarray import get_handler_name

from prototypes.lazy import array, evaluate, fuse, get_lazy

# Name of the alignment `PyDataMem_Handler` installed by `_core.c`.
ALIGN_HANDLER_NAME = "hotkernels_lazy_align"
# Name of the buffer pool `PyDataMem_Handler` installed by `_fused.c`.
POOL_HANDLER_NAME = "hotkernels_lazy_pool"
# Alignment guarantee in bytes (must match `_core.PLACE_ALIGN_BYTES` and `_fused.c`).
ALIGN_BYTES = 512
# Size threshold in bytes for 512-byte alignment (must match `_core.PLACE_MIN_BYTES`).
MIN_ALIGN_BYTES = 64 * 1024
# Array length (in float64 elements) equal to 128 KiB (above `MIN_ALIGN_BYTES`, below 256 KiB pool threshold).
MEDIUM_FLOATS = 16_384
# Array length (in float64 elements) equal to 1 MiB (above 256 KiB pool threshold, exact multiple of 1 MiB).
ONE_MIB_FLOATS = 131_072
# Array length (in float64 elements) equal to 8 KiB (below `MIN_ALIGN_BYTES`).
SMALL_FLOATS = 1_024
# Page-stagger size (in bytes) used by `_fused.c`'s buffer pool.
PAGE_BYTES = 4096


@pytest.fixture
def placement_enabled():
    """Temporarily enable `evaluate.PLACE = True` and require the C core to be loaded."""
    if evaluate.place_enter is None or evaluate.place_leave is None:
        pytest.skip("the C core is not built")
    previous = evaluate.PLACE
    evaluate.PLACE = True
    try:
        yield
    finally:
        evaluate.PLACE = previous


def test_place_default_matches_platform():
    """`evaluate.PLACE` defaults on on Linux and off on macOS/Windows."""
    assert evaluate.PLACE is (sys.platform == "linux")


def test_core_exposes_placement_constants():
    """The C core exports the alignment and threshold constants matching the design."""
    core = array._core
    if core is None:
        pytest.skip("the C core is not built")
    assert core.PLACE_ALIGN_BYTES == ALIGN_BYTES
    assert core.PLACE_MIN_BYTES == MIN_ALIGN_BYTES


def test_place_enter_and_leave_install_and_restore(placement_enabled):
    """`place_enter` installs the 512-byte alignment handler and `place_leave` restores the prior handler."""
    before = get_handler_name(np.empty(MEDIUM_FLOATS))
    assert before != ALIGN_HANDLER_NAME

    token = evaluate.place_enter()
    assert token is not False
    try:
        arr = np.empty(MEDIUM_FLOATS, dtype=np.float64)
        assert get_handler_name(arr) == ALIGN_HANDLER_NAME
        assert arr.ctypes.data % ALIGN_BYTES == 0
        assert arr.flags.owndata
        assert arr.base is None
        # Small arrays (< 64 KiB) also work cleanly under the handler.
        small = np.empty(SMALL_FLOATS, dtype=np.float64)
        assert get_handler_name(small) == ALIGN_HANDLER_NAME
        # `np.zeros` (`calloc`) preserves zero-fill.
        zeros = np.zeros(MEDIUM_FLOATS, dtype=np.float64)
        assert np.all(zeros == 0.0)
        del small, zeros
    finally:
        evaluate.place_leave(token)

    after = get_handler_name(np.empty(MEDIUM_FLOATS))
    assert after == before
    # An array allocated while the handler was active survives and frees cleanly after restoration.
    arr[:] = 3.25
    assert float(arr[0]) == 3.25 and float(arr[-1]) == 3.25
    del arr
    gc.collect()


def test_place_enter_is_reentrant_and_respects_custom_handlers(placement_enabled):
    """Nested `place_enter` returns False (no-op), and an active pool handler is never overridden."""
    outer = evaluate.place_enter()
    assert outer is not False
    try:
        inner = evaluate.place_enter()
        assert inner is False
        evaluate.place_leave(inner)
        assert get_handler_name(np.empty(MEDIUM_FLOATS)) == ALIGN_HANDLER_NAME
    finally:
        evaluate.place_leave(outer)

    if not fuse.enable(install=False, pool=True, pool_bytes=8 * 1024 * 1024):
        return
    try:
        assert get_handler_name(np.empty(ONE_MIB_FLOATS)) == POOL_HANDLER_NAME
        token = evaluate.place_enter()
        assert token is False
        assert get_handler_name(np.empty(ONE_MIB_FLOATS)) == POOL_HANDLER_NAME
        evaluate.place_leave(token)
    finally:
        fuse.disable()


def test_compute_places_lazy_results_and_leaves_eager_numpy_alone(placement_enabled):
    """Lazy graph evaluation aligns large results to 512 bytes while eager NumPy stays on its default allocator."""
    before = get_handler_name(np.empty(ONE_MIB_FLOATS))
    lazy = get_lazy()
    raw = np.linspace(1.0, 2.0, ONE_MIB_FLOATS, dtype=np.float64)
    x = lazy.asarray(raw)
    # Build a chain of two 1 MiB results so both are allocated inside `evaluate.compute`.
    first = x + 1.0
    second = first * 2.0
    out_first, out_second = array.gather(first, second)

    assert get_handler_name(out_first) == ALIGN_HANDLER_NAME
    assert get_handler_name(out_second) == ALIGN_HANDLER_NAME
    assert out_first.ctypes.data % ALIGN_BYTES == 0
    assert out_second.ctypes.data % ALIGN_BYTES == 0
    assert (out_second.ctypes.data - out_first.ctypes.data) % ALIGN_BYTES == 0
    assert out_first.flags.owndata and out_first.base is None
    assert out_second.flags.owndata and out_second.base is None
    assert np.array_equal(out_second, (raw + 1.0) * 2.0)

    # Eager NumPy after `gather()` still uses the default allocator.
    eager = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
    assert get_handler_name(eager) == before


def test_compute_restores_handler_on_exception(placement_enabled):
    """If computing a node raises, `evaluate.compute` still restores NumPy's prior allocator."""
    before = get_handler_name(np.empty(MEDIUM_FLOATS))
    lazy = get_lazy()
    x = lazy.asarray(np.zeros(MEDIUM_FLOATS, dtype=np.float64))
    with np.errstate(divide="raise"):
        bad = 1.0 / x
    with pytest.raises(FloatingPointError):
        bad.gather()
    assert get_handler_name(np.empty(MEDIUM_FLOATS)) == before


def test_compute_pending_places_results_before_write(placement_enabled):
    """`evaluate.compute_pending` (triggered by an in-place write) also installs and restores placement."""
    before = get_handler_name(np.empty(ONE_MIB_FLOATS))
    lazy = get_lazy()
    raw = np.ones(ONE_MIB_FLOATS, dtype=np.float64)
    a = lazy.asarray(raw.copy())
    b = a + 3.0
    c = b * 2.0
    # Reading `b` forces `compute`; triggering a write on `a` while `c` is pending forces `compute_pending`.
    a[0] = 9.0
    out_c = c.gather()
    assert get_handler_name(out_c) == ALIGN_HANDLER_NAME
    assert out_c.ctypes.data % ALIGN_BYTES == 0
    assert float(out_c[0]) == 8.0
    assert get_handler_name(np.empty(ONE_MIB_FLOATS)) == before


def test_pool_stagger_uses_512_byte_steps_and_aligns_overflow():
    """Pooled `mmap` blocks stagger in 512-byte steps mod 4 KiB, and Linux overflow/sub-pool arrays are 512-byte aligned."""
    if not fuse.enable(install=False, pool=True, pool_bytes=4 * 1024 * 1024):
        pytest.skip("the fused kernels are not built")
    try:
        fuse.clear_pool()
        fuse.reset_pool_stats()
        # Allocate 6 × 1 MiB arrays under a 4 MiB cap: first 3 come from pooled mmap, remaining 3 overflow.
        arrays = [np.empty(ONE_MIB_FLOATS, dtype=np.float64) for _ in range(6)]
        pooled_offsets = [arr.ctypes.data % PAGE_BYTES for arr in arrays[:3]]
        # Every pooled block is 512-byte aligned and consecutive misses land at distinct 512-byte offsets.
        for offset in pooled_offsets:
            assert offset % ALIGN_BYTES == 0
        assert len(set(pooled_offsets)) == len(pooled_offsets)

        if sys.platform == "linux":
            # Overflow allocations (>= 64 KiB) and sub-pool allocations (64-256 KiB) are 512-byte aligned.
            for arr in arrays[3:]:
                assert arr.ctypes.data % ALIGN_BYTES == 0
            med = [np.empty(MEDIUM_FLOATS, dtype=np.float64) for _ in range(4)]
            for arr in med:
                assert arr.ctypes.data % ALIGN_BYTES == 0
            del med
        del arrays
        gc.collect()
    finally:
        fuse.disable()
        fuse.clear_pool()
