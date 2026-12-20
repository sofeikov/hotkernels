"""Tests for memory-watermarked eager flushing of closed subgraphs (issue #588).

Verifies default watermark configuration, byte accounting, two-tier flush
policy (writes vs non-fusable/unheld backstops), preservation of user-held
fusion expressions, exact warning/exception order and line attribution,
`strict=True` (`NotGathered`), `record_graphs()` visibility, zero reference
retention across flushes, C-core vs pure-Python parity, pool interaction, and
thread safety.
"""
from __future__ import annotations

import concurrent.futures
import gc
import warnings
import weakref

import numpy as np
import pytest

from prototypes.lazy import (
    NotGathered,
    array,
    evaluate,
    fuse,
    gather,
    get_lazy,
    graph,
    record_graphs,
)

# 2 MiB float64 1D array length (262,144 elements).
CHUNK_ELEMS = 256 * 1024
CHUNK_BYTES = CHUNK_ELEMS * 8
# Default watermark expected on `graph.MEMORY_WATERMARK` (256 MiB).
EXPECTED_DEFAULT_WATERMARK = 256 * 1024 * 1024
# Small watermark used in unit tests so allocations stay modest.
TEST_WATERMARK = 4 * 1024 * 1024


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True when two arrays have identical dtype, shape, and raw bytes."""
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def _make_chunk(seed: int, n: int = CHUNK_ELEMS) -> np.ndarray:
    """Create a deterministic float64 array of `n` elements."""
    rng = np.random.default_rng(seed)
    return rng.random(n, dtype=np.float64)


@pytest.fixture
def clean_lazy():
    """Restore default watermark, stats, fusion, and C-core state around each test."""
    orig_wm = graph.MEMORY_WATERMARK
    orig_core = array._core
    gather()
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()
    try:
        yield get_lazy()
    finally:
        gather()
        fuse.disable()
        array.use_core(orig_core)
        graph.MEMORY_WATERMARK = orig_wm
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        gc.collect()


def test_default_watermark_and_disable_via_fuse_enable(clean_lazy):
    """Default watermark is 256 MiB; `fuse.enable(memory_watermark=...)` overrides and restores it."""
    assert graph.MEMORY_WATERMARK == EXPECTED_DEFAULT_WATERMARK
    if not fuse.enable(install=False, pool=False, memory_watermark=0):
        pytest.skip("fused kernels not built")
    try:
        assert graph.MEMORY_WATERMARK == 0
    finally:
        fuse.disable()
    assert graph.MEMORY_WATERMARK == EXPECTED_DEFAULT_WATERMARK

    fuse.enable(install=False, pool=False, memory_watermark=TEST_WATERMARK)
    try:
        assert graph.MEMORY_WATERMARK == TEST_WATERMARK
    finally:
        fuse.disable()
    assert graph.MEMORY_WATERMARK == EXPECTED_DEFAULT_WATERMARK


def test_write_loop_flushes_bounds_memory_and_avoids_copies(clean_lazy, monkeypatch):
    """A multi-step `+=` loop flushes at `MEMORY_WATERMARK`, stays bit-exact, bounds memory, and writes in place."""
    lazy = clean_lazy
    chunks = [_make_chunk(i) for i in range(12)]
    expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    for c in chunks:
        expected += c * 1.5 + 0.25

    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()
    evaluate.WRITES["copied"] = 0
    evaluate.WRITES["in_place"] = 0

    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
    for c in chunks:
        # Pass a fresh expression referencing a chunk no variable holds afterwards.
        acc += (lazy.asarray(c.copy()) * 1.5 + 0.25)
    stats = graph.watermark_stats()
    got = gather(acc)[0]
    assert stats["flushes"] >= 2
    assert _same_bits(got, expected)
    assert evaluate.WRITES["copied"] == 0
    assert graph.pending_count() == 0


def test_write_loop_peak_memory_lower_than_unbounded(clean_lazy, monkeypatch):
    """Watermark flushing bounds pending peak bytes below an unbounded loop."""
    import tracemalloc

    lazy = clean_lazy
    steps = 16

    def run_loop(wm: int) -> tuple[np.ndarray, int]:
        """Run `steps` iterations with watermark `wm` and return `(result, peak_bytes)`."""
        monkeypatch.setattr(graph, "MEMORY_WATERMARK", wm)
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        gc.collect()
        tracemalloc.start()
        try:
            acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
            for i in range(steps):
                # Fresh array per step dropped immediately after `+=`.
                acc += np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64) * 2.0
            res = gather(acc)[0]
            _, peak = tracemalloc.get_traced_memory()
            return res, peak
        finally:
            tracemalloc.stop()

    ref, peak_off = run_loop(0)
    got, peak_on = run_loop(TEST_WATERMARK)
    assert _same_bits(got, ref)
    assert peak_on < peak_off


def test_write_free_functional_loop_and_independent_branches(clean_lazy, monkeypatch):
    """Write-free functional accumulation and independent non-fusable branches trigger the 2x hard backstop."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
    expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    for i in range(10):
        arr = np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64)
        acc = acc + (arr * 0.5 + 1.0)
        expected = expected + (arr * 0.5 + 1.0)
    assert graph.watermark_stats()["flushes"] >= 1
    assert _same_bits(gather(acc)[0], expected)

    graph.reset_pending_bytes()
    graph.reset_watermark_stats()
    branches = []
    exp_branches = []
    for i in range(8):
        arr = np.full(CHUNK_ELEMS, 0.1 * (i + 1), dtype=np.float64)
        branches.append(lazy.exp(lazy.asarray(arr) * 2.0 + 1.0))
        exp_branches.append(np.exp(arr * 2.0 + 1.0))
    assert graph.watermark_stats()["flushes"] >= 1
    got_branches = gather(*branches)
    for g, e in zip(got_branches, exp_branches):
        assert _same_bits(g, e)


def test_user_held_inputs_do_not_flush_mid_expression(clean_lazy, monkeypatch):
    """Pure elementwise expressions over user-held arrays above 2x watermark do not flush mid-expression."""
    lazy = clean_lazy
    if not fuse.enable(install=False, pool=False, memory_watermark=TEST_WATERMARK):
        pytest.skip("fused kernels not built")
    try:
        # Three 4 MiB arrays = 12 MiB > 2 * TEST_WATERMARK (8 MiB), all held in local variables.
        n = 2 * CHUNK_ELEMS
        a_np = _make_chunk(10, n)
        b_np = _make_chunk(11, n)
        c_np = _make_chunk(12, n)
        a = lazy.asarray(a_np)
        b = lazy.asarray(b_np)
        c = lazy.asarray(c_np)

        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        expr = (a * 2.0 + b * 3.0) - c * 0.5
        assert graph.watermark_stats()["flushes"] == 0
        assert graph.pending_count() > 0

        got = gather(expr)[0]
        assert _same_bits(got, (a_np * 2.0 + b_np * 3.0) - c_np * 0.5)
    finally:
        fuse.disable()


def test_warning_order_and_line_attribution_across_flush(clean_lazy, monkeypatch):
    """Warnings fired before and after a watermark flush keep exact NumPy order and source lines."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    zero_arr = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    ones_arr = np.ones(CHUNK_ELEMS, dtype=np.float64)
    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(divide="warn", invalid="warn"):
            warn_line_1 = None
            acc += lazy.asarray(ones_arr.copy()) / zero_arr  # line 1
            for _ in range(4):
                acc += np.full(CHUNK_ELEMS, 1.0, dtype=np.float64)
            acc += lazy.asarray(zero_arr.copy()) / zero_arr  # line 2
            res = gather(acc)[0]

    assert np.all(np.isnan(res))
    assert graph.watermark_stats()["flushes"] >= 1
    msgs = [str(w.message) for w in caught]
    assert len(msgs) >= 2
    assert "divide by zero" in msgs[0]
    assert "invalid value" in msgs[-1]
    assert all(w.filename.endswith("test_lazy_watermark.py") for w in caught)
    assert caught[0].lineno < caught[-1].lineno


def test_exception_across_flush_matches_errstate_raise(clean_lazy, monkeypatch):
    """Under `np.errstate(divide='raise')`, a watermark flush raises at the offending operation."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    zero_arr = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    ones_arr = np.ones(CHUNK_ELEMS, dtype=np.float64)
    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
    with pytest.raises(FloatingPointError):
        with np.errstate(divide="raise"):
            acc += lazy.asarray(ones_arr.copy()) / zero_arr
            for _ in range(5):
                acc += np.full(CHUNK_ELEMS, 1.0, dtype=np.float64)
            gather(acc)


def test_strict_mode_raises_not_gathered_after_watermark_flush(clean_lazy, monkeypatch):
    """Strict arrays still raise `NotGathered` on implicit access after a watermark flush."""
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()
    strict_np = get_lazy(strict=True)
    acc = strict_np.zeros(CHUNK_ELEMS, dtype=np.float64)
    expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    for i in range(6):
        c = np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64)
        acc += c
        expected += c
    assert graph.watermark_stats()["flushes"] >= 1
    with pytest.raises(NotGathered):
        float(acc.sum())
    assert _same_bits(gather(acc)[0], expected)


def test_record_graphs_records_watermark_flushes(clean_lazy, monkeypatch):
    """`record_graphs()` records watermark flushes with `trigger == graph.LIMIT`."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()
    with record_graphs() as recording:
        acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
        for i in range(6):
            acc += np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64)
        acc = acc + 1.0
        gather(acc)
    wm_graphs = [g for g in recording.graphs if g.trigger == graph.LIMIT and g.call == graph.WATERMARK_TRIGGER_CALL]
    assert len(wm_graphs) >= 1
    assert recording.graphs[-1].trigger == graph.GATHER


def test_zero_reference_retention_after_flush(clean_lazy, monkeypatch):
    """Intermediate nodes and arrays are collectible immediately after a watermark flush."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
    tmp = lazy.asarray(_make_chunk(99)) * 2.0
    node_ref = weakref.ref(tmp._node)
    acc += tmp
    del tmp
    for i in range(5):
        acc += np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64)
    gc.collect()
    assert graph.watermark_stats()["flushes"] >= 1
    assert node_ref() is None
    del acc
    gc.collect()
    graph.release_pending()
    assert graph.pending_count() == 0
    assert graph.watermark_stats()["approx_leaf_bytes"] == 0
    assert graph.watermark_stats()["approx_boundary_bytes"] == 0


@pytest.mark.parametrize("use_c_core", [False, True])
def test_python_and_c_core_parity(clean_lazy, monkeypatch, use_c_core):
    """Pure Python and C-core watermark paths produce identical results and both flush."""
    if use_c_core and array._built_core is None:
        pytest.skip("_core extension not built")
    array.use_core(array._built_core if use_c_core else None)
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
    expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
    for i in range(8):
        c = _make_chunk(200 + i)
        acc += lazy.asarray(c.copy()) * 1.25 + 0.5
        expected += c * 1.25 + 0.5
    assert graph.watermark_stats()["flushes"] >= 1
    assert _same_bits(gather(acc)[0], expected)


def test_pool_evictions_bounded_with_watermark(clean_lazy):
    """With a small buffer pool and matching watermark, a multi-step loop stays bit-exact with minimal evictions."""
    lazy = clean_lazy
    if not fuse.enable(install=False, pool=True, pool_bytes=16 * 1024 * 1024, memory_watermark=TEST_WATERMARK):
        pytest.skip("fused kernels not built")
    try:
        fuse.reset_pool_stats()
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
        expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
        for i in range(16):
            c = np.full(CHUNK_ELEMS, float(i + 1), dtype=np.float64)
            acc += lazy.asarray(c.copy()) * 2.0 + 1.0
            expected += c * 2.0 + 1.0
        got = gather(acc)[0]
        assert _same_bits(got, expected)
        assert graph.watermark_stats()["flushes"] >= 2
        assert fuse.pool_stats()["evicted"] == 0
    finally:
        fuse.disable()


def test_concurrent_threads_under_watermark(clean_lazy, monkeypatch):
    """Multiple threads running watermarked lazy loops produce exact results without errors."""
    lazy = clean_lazy
    monkeypatch.setattr(graph, "MEMORY_WATERMARK", TEST_WATERMARK)
    graph.reset_pending_bytes()
    graph.reset_watermark_stats()

    def worker(seed: int) -> bool:
        """Run a 6-step watermarked loop and compare bit-for-bit with NumPy."""
        acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
        expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
        for step in range(6):
            c = np.full(CHUNK_ELEMS, float(seed * 10 + step + 1), dtype=np.float64)
            acc += c * 1.5
            expected += c * 1.5
        return _same_bits(gather(acc)[0], expected)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    assert all(results)


def test_armed_flush_preserves_rhs_fusion_into_write(clean_lazy):
    """Armed post-statement flush lets `rhs` fuse directly into `acc += rhs` with zero copies."""
    lazy = clean_lazy
    if not fuse.enable(install=False, pool=False, memory_watermark=TEST_WATERMARK):
        pytest.skip("fused kernels not built")
    try:
        fuse.STATS.reset()
        evaluate.WRITES.update(in_place=0, copied=0)
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()

        acc = lazy.zeros(CHUNK_ELEMS, dtype=np.float64)
        expected = np.zeros(CHUNK_ELEMS, dtype=np.float64)
        for i in range(8):
            c = _make_chunk(300 + i)
            acc += lazy.asarray(c.copy()) * 1.5 + 0.25
            expected += c * 1.5 + 0.25
        got = gather(acc)[0]
        assert _same_bits(got, expected)
        assert graph.watermark_stats()["flushes"] >= 2
        assert evaluate.WRITES["copied"] == 0
        assert fuse.STATS.whole_writes == 8
        assert fuse.STATS.declined == 0
        assert fuse.STATS.expressions >= 7
        assert fuse.STATS.fused_nodes >= 16
    finally:
        fuse.disable()


def test_abs_and_square_are_fusable_not_watermark_boundaries() -> None:
    """`np.absolute` and `np.square` are treated as fusable ops, not watermark boundaries."""
    assert np.absolute in graph._FUSABLE_OPERATIONS
    assert np.square in graph._FUSABLE_OPERATIONS
    assert not graph.is_boundary_operation(np.absolute, "elementwise")
    assert not graph.is_boundary_operation(np.square, "elementwise")


def test_mixed_c_and_python_watermark_counters_unified(clean_lazy) -> None:
    """`note_pending_bytes` updates C's combined counters when the C core is active."""
    lazy = clean_lazy
    graph.reset_pending_bytes()
    a = np.ones(CHUNK_ELEMS, dtype=np.float64)
    la = lazy.asarray(a)
    leaf = la._node
    fake = graph.Node(10**9, "exp", np.exp, (leaf,), {}, a.shape, a.dtype, kind="elementwise")
    graph.note_pending_bytes(fake)
    stats = graph.watermark_stats()
    assert stats["approx_leaf_bytes"] >= a.nbytes
    assert stats["approx_boundary_bytes"] >= a.nbytes
    if graph.add_watermark_bytes is not None:
        c_leaf, c_boundary = graph.add_watermark_bytes(0, 0)
        assert c_leaf == stats["approx_leaf_bytes"]
        assert c_boundary == stats["approx_boundary_bytes"]
    graph.reset_pending_bytes()
