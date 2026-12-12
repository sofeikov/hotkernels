"""Tests of the lazy layer's capped mmap buffer pool (`_fused.c` / `fuse.py`, issue 326).

The pool is installed as a NumPy `PyDataMem_Handler` while `fuse.enable()` is
active (by default on Linux, and opt-in via `pool=True` on macOS). It backs
large array allocations (>= 256 KiB) with anonymous `mmap` regions, keeps
freed regions up to `pool_bytes` (preserving `live_bytes + cached_bytes <= cap`),
and falls through to the system allocator for small arrays and overflow.
"""
from __future__ import annotations

import concurrent.futures
import gc

import numpy as np
import pytest
from numpy._core.multiarray import get_handler_name

from prototypes.lazy import fuse, get_lazy

# Pool handler name registered by `_fused.c`.
HANDLER_NAME = "hotkernels_lazy_pool"
# Large array size above `POOL_MIN_BYTES` (256 KiB): 1 MiB (131,072 float64).
ONE_MIB_FLOATS = 131_072
ONE_MIB_BYTES = ONE_MIB_FLOATS * 8
# Small array size below `POOL_MIN_BYTES` (256 KiB): 1,000 float64 (8 KB).
SMALL_FLOATS = 1_000


@pytest.fixture
def fused_pool():
    """Ensure `_fused` is built and leave fusion and the pool disabled after each test."""
    if not fuse.enable(install=False, pool=False):
        pytest.skip("the fused kernels are not built")
    fuse.disable()
    gc.collect()
    fuse.clear_pool()
    fuse.reset_pool_stats()
    try:
        yield
    finally:
        fuse.disable()
        gc.collect()
        fuse.clear_pool()


def test_pool_enables_and_restores_numpy_handler(fused_pool):
    """Enabling the pool attaches the custom `PyDataMem_Handler`, and disabling restores the prior one."""
    before = get_handler_name(np.empty(ONE_MIB_FLOATS))
    assert before != HANDLER_NAME

    assert fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        arr = np.empty(ONE_MIB_FLOATS)
        assert get_handler_name(arr) == HANDLER_NAME
        assert arr.flags.owndata
        assert arr.base is None
        del arr
        gc.collect()
    finally:
        fuse.disable()

    after = get_handler_name(np.empty(ONE_MIB_FLOATS))
    assert after == before
    st = fuse.pool_stats()
    assert not st["active"]
    assert not st["caching"]
    assert st["cached_bytes"] == 0
    assert st["cached_blocks"] == 0


def test_pool_reuses_freed_block_and_zeroes_on_calloc(fused_pool):
    """A freed large array is reused on the next allocation, and `np.zeros` always returns zeroed memory."""
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        fuse.reset_pool_stats()
        first = np.full(ONE_MIB_FLOATS, 42.5, dtype=np.float64)
        assert fuse.pool_stats()["misses"] == 1
        assert fuse.pool_stats()["hits"] == 0
        del first
        gc.collect()
        assert fuse.pool_stats()["cached_blocks"] == 1

        # `np.zeros` hits the cached block (which held 42.5) and must zero every byte.
        second = np.zeros(ONE_MIB_FLOATS, dtype=np.float64)
        assert fuse.pool_stats()["hits"] == 1
        assert fuse.pool_stats()["misses"] == 1
        assert np.all(second == 0.0)
        del second
        gc.collect()
    finally:
        fuse.disable()


def test_pool_best_fit_within_slack_preserves_full_capacity(fused_pool):
    """A slightly smaller request within 25% slack reuses a larger cached block without shrinking it."""
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        fuse.reset_pool_stats()
        big = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
        del big
        gc.collect()
        assert fuse.pool_stats()["cached_blocks"] == 1

        # 90% of 1 MiB fits within the 25% slack window and hits the 1 MiB cached block.
        smaller = np.empty(int(ONE_MIB_FLOATS * 0.9), dtype=np.float64)
        assert fuse.pool_stats()["hits"] == 1
        assert fuse.pool_stats()["misses"] == 1
        del smaller
        gc.collect()

        # Returning it restores its full 1 MiB capacity, so a full 1 MiB request hits again.
        big_again = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
        assert fuse.pool_stats()["hits"] == 2
        assert fuse.pool_stats()["misses"] == 1
        del big_again
        gc.collect()
    finally:
        fuse.disable()


def test_pool_small_arrays_bypass_mmap_pool(fused_pool):
    """Arrays smaller than `POOL_MIN_BYTES` (256 KiB) go straight to system `malloc`/`free`."""
    base_live = fuse.pool_stats()["live_blocks"]
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        fuse.reset_pool_stats()
        tiny = [np.empty(SMALL_FLOATS, dtype=np.float64) for _ in range(16)]
        st = fuse.pool_stats()
        assert st["hits"] == 0 and st["misses"] == 0 and st["live_blocks"] == base_live
        del tiny
        gc.collect()
        assert fuse.pool_stats()["cached_blocks"] == 0
    finally:
        fuse.disable()


def test_pool_cap_overflows_to_system_allocator_without_thrashing(fused_pool):
    """Once live pooled blocks reach the cap, further allocations fall through cleanly to `malloc`."""
    base_live = fuse.pool_stats()["live_blocks"]
    cap = 4 * 1024 * 1024  # 4 MiB cap -> fits at most 3 blocks of ~1 MiB + 4 KiB stagger.
    fuse.enable(install=False, pool=True, pool_bytes=cap)
    try:
        fuse.reset_pool_stats()
        arrays = [np.full(ONE_MIB_FLOATS, float(i), dtype=np.float64) for i in range(6)]
        st = fuse.pool_stats()
        assert st["live_blocks"] - base_live <= 3
        assert st["cached_bytes"] <= cap
        for i, arr in enumerate(arrays):
            assert float(arr[0]) == float(i) and float(arr[-1]) == float(i)
        del arrays
        gc.collect()
        st_after = fuse.pool_stats()
        assert st_after["live_blocks"] == base_live
        assert st_after["cached_bytes"] <= cap
        assert st_after["evicted"] == 0
    finally:
        fuse.disable()


def test_pool_realloc_grow_and_shrink_preserves_data(fused_pool):
    """Resizing a pooled array (both growing and shrinking below 256 KiB) preserves every element."""
    base_live = fuse.pool_stats()["live_blocks"]
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        arr = np.arange(ONE_MIB_FLOATS, dtype=np.float64)
        arr.resize(ONE_MIB_FLOATS * 2, refcheck=False)
        assert np.array_equal(arr[:ONE_MIB_FLOATS], np.arange(ONE_MIB_FLOATS, dtype=np.float64))
        arr.resize(SMALL_FLOATS, refcheck=False)
        assert np.array_equal(arr, np.arange(SMALL_FLOATS, dtype=np.float64))
        del arr
        gc.collect()
        assert fuse.pool_stats()["live_blocks"] == base_live
    finally:
        fuse.disable()


def test_pool_surviving_array_freed_after_disable(fused_pool):
    """An array allocated while the pool is active is freed cleanly after `fuse.disable()`."""
    base_live = fuse.pool_stats()["live_blocks"]
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    survivor = np.arange(ONE_MIB_FLOATS, dtype=np.float64)
    fuse.disable()
    assert fuse.pool_stats()["cached_bytes"] == 0
    assert fuse.pool_stats()["live_blocks"] == base_live + 1
    assert np.array_equal(survivor, np.arange(ONE_MIB_FLOATS, dtype=np.float64))
    del survivor
    gc.collect()
    st = fuse.pool_stats()
    assert st["live_blocks"] == base_live
    assert st["cached_bytes"] == 0


def test_pool_disable_keep_pool_retains_blocks_until_clear(fused_pool):
    """`disable(keep_pool=True)` restores NumPy's allocator while keeping cached blocks warm for the next run."""
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    fuse.reset_pool_stats()
    arr = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
    fuse.disable(keep_pool=True)
    # New allocations outside fusion do not use the pool handler.
    outside = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
    assert get_handler_name(outside) != HANDLER_NAME
    del outside
    # Dropping the array allocated during fusion returns its block to the warm pool.
    del arr
    gc.collect()
    assert fuse.pool_stats()["cached_blocks"] == 1
    # Re-enabling fusion hits that warm block.
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    reused = np.empty(ONE_MIB_FLOATS, dtype=np.float64)
    assert fuse.pool_stats()["hits"] == 1
    del reused
    fuse.disable(keep_pool=True)
    gc.collect()
    assert fuse.pool_stats()["cached_blocks"] == 1
    fuse.clear_pool()
    assert fuse.pool_stats()["cached_blocks"] == 0
    assert not fuse.pool_stats()["caching"]


def test_pool_concurrent_allocations_and_frees(fused_pool):
    """The pool's mutex protects concurrent `malloc`/`calloc`/`free` across worker threads."""
    base_live = fuse.pool_stats()["live_blocks"]
    fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024)
    try:
        # Allocate arrays on the main thread (where the ContextVar handler is installed)
        # and free them concurrently from worker threads to exercise cross-thread `pool_free`.
        batches = [[np.full(ONE_MIB_FLOATS, float(i), dtype=np.float64) for i in range(4)] for _ in range(4)]

        def check_and_drop(batch: list[np.ndarray]) -> None:
            """Verify each array's values and release it from a worker thread."""
            for idx, item in enumerate(batch):
                assert float(item[0]) == float(idx) and float(item[-1]) == float(idx)
            batch.clear()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(check_and_drop, batches))
        gc.collect()
        assert fuse.pool_stats()["live_blocks"] == base_live
    finally:
        fuse.disable()


def test_fused_expression_with_pool_matches_numpy_bit_for_bit(fused_pool):
    """Fused expressions running under the buffer pool match eager NumPy bit for bit and reuse blocks."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal(ONE_MIB_FLOATS)
    b = rng.standard_normal(ONE_MIB_FLOATS)
    c = rng.standard_normal(ONE_MIB_FLOATS)
    expected = (a * b + c) * (a - 0.5 * b) + np.sqrt(np.abs(c) + 1.0)

    fuse.enable(install=False, pool=True, pool_bytes=32 * 1024 * 1024)
    try:
        fuse.reset_pool_stats()
        lazy = get_lazy()
        for _ in range(3):
            la, lb, lc = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c)
            out = ((la * lb + lc) * (la - 0.5 * lb) + lazy.sqrt(lazy.abs(lc) + 1.0)).gather()
            assert out.tobytes() == expected.tobytes()
            del out
            gc.collect()
        assert fuse.pool_stats()["hits"] >= 1
    finally:
        fuse.disable()
