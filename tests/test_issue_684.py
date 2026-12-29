"""Regression tests for all 13 bugs in issue #684 (lazy writes, views, and aliasing).

Exercises both the pure Python path and the `hotkernels._core` C extension
directly, with sizes `>= fuse.MIN_ELEMENTS` (32,768) where fusion and symbolic
representations apply, and warm-cache second passes where applicable.
"""
from __future__ import annotations

import array as py_array
import ctypes
import gc
import inspect
import mmap
import sys
from multiprocessing import RawArray
from typing import Any, Iterator

import numpy
import pytest

import hotkernels
from hotkernels import _core as hotkernels_core
from hotkernels.lazy import array, compressed, fuse, get_lazy, graph, rules

# Sizes >= `fuse.MIN_ELEMENTS` (32,768) so fusion and symbolic paths trigger unconditionally.
MAT_SIDE = 200
MAT_SHAPE = (MAT_SIDE, MAT_SIDE)
VEC_SIZE = 40_000
SPLIT_SIZE = 80_000
SMALL_VEC = 4
BCAST_SMALL_SHAPE = (200, 300)
BCAST_LARGE_SHAPE = (2, 40_000)
REPEAT_COUNT = 10_000
RESHAPE_ITERS = 100_000
MAX_RESHAPE_BLOCK_DELTA = 1_000
CORE_MODES = ("python", "c")


def _same_bits(expected: Any, got: Any) -> bool:
    """Return True when two array-like results match in dtype, shape, and raw bytes."""
    exp_arr = numpy.asarray(expected)
    got_arr = numpy.asarray(got)
    return (
        exp_arr.dtype == got_arr.dtype
        and exp_arr.shape == got_arr.shape
        and exp_arr.tobytes() == got_arr.tobytes()
    )


def _set_core(mode: str) -> Any:
    """Switch the lazy layer to `"python"` or `"c"` and return the previous core."""
    before = array._core
    if graph._pending:
        gc.collect()
    graph._logged.clear()
    array.views_stand_alone(False)
    if mode == "c":
        array.use_core(hotkernels_core)
        assert array.core_in_use()
        assert hotkernels_core.VERSION == array.CORE_VERSION
    else:
        array.use_core(None)
        assert not array.core_in_use()
    return before


@pytest.fixture(params=CORE_MODES)
def plain_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide plain `get_lazy()` without `fuse.enable()` on both Python and C cores."""
    mode: str = request.param
    before = _set_core(mode)
    fuse.disable()
    try:
        yield get_lazy(), mode
    finally:
        array.use_core(before)
        if graph._pending:
            gc.collect()


@pytest.fixture(params=CORE_MODES)
def fused_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide `get_lazy()` with `fuse.enable()` on both Python and C cores."""
    mode: str = request.param
    before = _set_core(mode)
    fuse._flagged.clear()
    assert fuse.enable()
    try:
        yield get_lazy(), mode
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array.use_core(before)
        if graph._pending:
            gc.collect()


def test_bug01_symbolic_views_and_writes_stay_connected(fused_env: tuple[Any, str]) -> None:
    """Writes through views, splits, and eager slice calls reach symbolic bases and vice versa."""
    lnp, _ = fused_env

    # Diagonal write via ravel() on np.zeros.
    a_ref = numpy.zeros(MAT_SHAPE)
    a_ref.ravel()[::MAT_SIDE + 1] = 1.0
    a_lz = lnp.zeros(MAT_SHAPE)
    a_lz.ravel()[::MAT_SIDE + 1] = 1.0
    assert _same_bits(a_ref, a_lz.gather())

    # np.split on np.zeros and np.arange.
    for maker in (lambda mod: mod.zeros(SPLIT_SIZE), lambda mod: mod.arange(SPLIT_SIZE, dtype=numpy.float64)):
        s_ref = maker(numpy)
        p_ref, q_ref = numpy.split(s_ref, 2)
        p_ref += 1.0
        q_ref -= 2.0
        s_lz = maker(lnp)
        p_lz, q_lz = lnp.split(s_lz, 2)
        p_lz += 1.0
        q_lz -= 2.0
        assert _same_bits(s_ref, s_lz.gather())

    # reshape / squeeze / T writes reach base.
    r_ref = numpy.ones((1, MAT_SIDE, MAT_SIDE))
    r_ref.squeeze()[0, :] = 9.0
    r_lz = lnp.ones((1, MAT_SIDE, MAT_SIDE))
    r_lz.squeeze()[0, :] = 9.0
    assert _same_bits(r_ref, r_lz.gather())

    t_ref = numpy.zeros(MAT_SHAPE)
    t_ref.T[1, :] = 3.0
    t_lz = lnp.zeros(MAT_SHAPE)
    t_lz.T[1, :] = 3.0
    assert _same_bits(t_ref, t_lz.gather())

    rs_ref = numpy.full(SPLIT_SIZE, 2.0)
    rs_ref.reshape(2, VEC_SIZE)[1, :10] = 7.0
    rs_lz = lnp.full(SPLIT_SIZE, 2.0)
    rs_lz.reshape(2, VEC_SIZE)[1, :10] = 7.0
    assert _same_bits(rs_ref, rs_lz.gather())

    # Eager slice writes: fill, copyto, ufunc.at, cumsum(out=).
    e_ref = numpy.zeros(VEC_SIZE)
    e_ref[:100].fill(5.0)
    numpy.copyto(e_ref[100:200], numpy.full(100, 3.0))
    numpy.add.at(e_ref[200:300], numpy.arange(0, 100, 2), 2.0)
    numpy.cumsum(numpy.ones(100), out=e_ref[300:400])
    e_lz = lnp.zeros(VEC_SIZE)
    e_lz[:100].fill(5.0)
    lnp.copyto(e_lz[100:200], lnp.full(100, 3.0))
    lnp.add.at(e_lz[200:300], numpy.arange(0, 100, 2), 2.0)
    lnp.cumsum(numpy.ones(100), out=e_lz[300:400])
    assert _same_bits(e_ref, e_lz.gather())

    # Writes to base are seen by existing views (ravel, T, slice).
    for op_name in ("iadd", "fill", "whole_set"):
        b_ref = numpy.zeros(MAT_SHAPE)
        vr_ref, vt_ref, vs_ref = b_ref.ravel(), b_ref.T, b_ref[:10]
        b_lz = lnp.zeros(MAT_SHAPE)
        vr_lz, vt_lz, vs_lz = b_lz.ravel(), b_lz.T, b_lz[:10]
        if op_name == "iadd":
            b_ref += 4.0
            b_lz += 4.0
        elif op_name == "fill":
            b_ref.fill(6.0)
            b_lz.fill(6.0)
        else:
            b_ref[...] = 8.0
            b_lz[...] = 8.0
        assert _same_bits(vr_ref, vr_lz.gather())
        assert _same_bits(vt_ref, vt_lz.gather())
        assert _same_bits(vs_ref, vs_lz.gather())

    # Read-only symbolic views still stay Constant without materializing.
    c = lnp.zeros(MAT_SHAPE)
    cr = c.reshape(VEC_SIZE)
    ct = c.T
    assert c._node.rep == compressed.RepKind.SYMBOLIC
    assert type(cr._node.value) is compressed.Constant
    assert type(ct._node.value) is compressed.Constant

    # Slice read inside an expression followed by a write to the base stays connected.
    c_expr = lnp.zeros(SPLIT_SIZE)
    v_expr = c_expr[10:10 + VEC_SIZE]
    _ = (v_expr + 1.0).gather()
    c_expr[15] = 99.0
    assert v_expr.gather()[5] == 99.0

    # Gathering a view of a compressed Constant shares memory in both directions.
    c_shared = lnp.zeros(VEC_SIZE)
    v_shared = c_shared[10:20]
    raw_shared = v_shared.gather()
    c_shared[15] = 99.0
    assert raw_shared[5] == 99.0
    raw_shared[2] = 77.0
    assert c_shared.gather()[12] == 77.0


def test_bug02_ellipsis_assign_copies_instead_of_aliasing(fused_env: tuple[Any, str]) -> None:
    """`buf[...] = y` on symbolic arrays copies values so later writes stay independent."""
    lnp, _ = fused_env
    rng = numpy.random.default_rng(1)
    raw = rng.standard_normal(MAT_SHAPE)

    # Exact reproducer from issue #684.
    u_ref = raw.copy()
    prev_ref = numpy.zeros(MAT_SHAPE)
    prev_ref[...] = u_ref
    u_ref[1:-1, 1:-1] += 0.1 * (u_ref[2:, 1:-1] + u_ref[:-2, 1:-1] - 2 * u_ref[1:-1, 1:-1])

    u_raw = raw.copy()
    u_lz = lnp.asarray(u_raw)
    prev_lz = lnp.zeros(MAT_SHAPE)
    prev_lz[...] = u_lz
    u_lz[1:-1, 1:-1] += 0.1 * (u_lz[2:, 1:-1] + u_lz[:-2, 1:-1] - 2 * u_lz[1:-1, 1:-1])
    assert _same_bits(numpy.abs(u_ref - prev_ref).max(), lnp.abs(u_lz - prev_lz).max().gather())
    assert _same_bits(prev_ref, prev_lz.gather())
    assert _same_bits(raw, prev_lz.gather())

    # Settled dense, ones, arange, and pending -> gather -> mutate.
    for mk in (lambda m: m.zeros(MAT_SHAPE), lambda m: m.ones(MAT_SHAPE), lambda m: m.arange(VEC_SIZE, dtype=numpy.float64)):
        src_shape = MAT_SHAPE if mk(numpy).ndim == 2 else (VEC_SIZE,)
        src_raw = rng.standard_normal(src_shape)
        src_orig = src_raw.copy()
        src_lz = lnp.asarray(src_raw)
        dst_lz = mk(lnp)
        dst_lz[...] = src_lz
        src_lz += 10.0
        assert _same_bits(src_orig, dst_lz.gather())

        pend_lz = lnp.asarray(src_orig.copy()) + 1.0
        dst2_lz = mk(lnp)
        dst2_lz[...] = pend_lz
        pend_lz.gather()
        pend_lz += 5.0
        assert _same_bits(src_orig + 1.0, dst2_lz.gather())

    # Symbolic source copied into symbolic destination stays independent.
    s_src = lnp.ones(MAT_SHAPE)
    s_dst = lnp.zeros(MAT_SHAPE)
    s_dst[...] = s_src
    s_src[0, 0] = 99.0
    assert _same_bits(numpy.ones(MAT_SHAPE), s_dst.gather())


def test_bug03_repeat_and_broadcast_snapshot_small_source(fused_env: tuple[Any, str]) -> None:
    """`np.repeat` and arithmetic/copy on `np.broadcast_to` read values from call time."""
    lnp, _ = fused_env

    # np.repeat copies its small source immediately.
    level_ref = numpy.ones(SMALL_VEC)
    sig_ref = numpy.repeat(level_ref, REPEAT_COUNT)
    level_ref[0] = 5.0

    level_lz = lnp.ones(SMALL_VEC)
    sig_lz = lnp.repeat(level_lz, REPEAT_COUNT)
    level_lz[0] = 5.0
    assert _same_bits(sig_ref, sig_lz.gather())
    got_sig_sum = sig_lz.sum()
    assert _same_bits(sig_ref.sum(), got_sig_sum.gather() if isinstance(got_sig_sum, array.LazyArray) else got_sig_sum)

    # np.broadcast_to: live view sees later writes, pending ops/copies keep old snapshot.
    src_ref = numpy.ones(SMALL_VEC)
    b_ref = numpy.broadcast_to(src_ref, (REPEAT_COUNT, SMALL_VEC))
    c_ref = b_ref + 1.0
    d_ref = b_ref.copy()
    s_ref = b_ref.sum()
    src_ref[0] = 9.0

    src_lz = lnp.ones(SMALL_VEC)
    b_lz = lnp.broadcast_to(src_lz, (REPEAT_COUNT, SMALL_VEC))
    c_lz = b_lz + 1.0
    d_lz = b_lz.copy()
    s_lz = b_lz.sum()
    src_lz[0] = 9.0
    assert _same_bits(c_ref, c_lz.gather())
    assert _same_bits(d_ref, d_lz.gather())
    assert _same_bits(s_ref, s_lz.gather() if isinstance(s_lz, array.LazyArray) else s_lz)
    got_b_sum = b_lz.sum()
    assert _same_bits(b_ref.sum(), got_b_sum.gather() if isinstance(got_b_sum, array.LazyArray) else got_b_sum)


def test_bug04_large_bare_table_is_snapshotted(fused_env: tuple[Any, str]) -> None:
    """Large plain `ndarray`s made from small bare arrays are snapshotted when deferred."""
    lnp, mode = fused_env

    # Exact reproducer from issue #684.
    a_ref = numpy.linspace(0, 1, MAT_SIDE)
    d_ref = (a_ref[:, None] - a_ref[None, :]) ** 2
    r_ref = numpy.sqrt(d_ref)
    d_ref[d_ref < 0.1] = 1.0

    a_lz = lnp.linspace(0, 1, MAT_SIDE)
    d_lz = (a_lz[:, None] - a_lz[None, :]) ** 2
    if mode == "c":
        assert type(d_lz) is numpy.ndarray
    r_lz = lnp.sqrt(d_lz)
    d_lz[d_lz < 0.1] = 1.0
    assert _same_bits(r_ref, r_lz.gather())

    # Binary op with a large lazy array also snapshots the bare table.
    big_raw = numpy.ones(MAT_SHAPE)
    d2_ref = (a_ref[:, None] - a_ref[None, :]) ** 2
    r2_ref = big_raw + d2_ref
    d2_ref[...] = 0.0

    d2_lz = (a_lz[:, None] - a_lz[None, :]) ** 2
    r2_lz = lnp.asarray(big_raw.copy()) + d2_lz
    d2_lz[...] = 0.0
    assert _same_bits(r2_ref, r2_lz.gather())

    # In-place writes like fill_diagonal and out= still mutate the bare ndarray directly.
    d3 = (a_lz[:, None] - a_lz[None, :]) ** 2
    lnp.fill_diagonal(d3, 42.0)
    assert float(d3[0, 0]) == 42.0
    big_a = lnp.ones(MAT_SHAPE)
    big_b = lnp.full(MAT_SHAPE, 3.0)
    lnp.add(big_a, big_b, out=d3)
    assert float(d3[0, 0]) == 4.0


@pytest.mark.parametrize("dtype", [numpy.float64, numpy.float32])
@pytest.mark.parametrize("order", ["C", "F"])
def test_bug05_reused_out_scratch_buffer_gathers_cleanly(
    fused_env: tuple[Any, str], dtype: Any, order: str
) -> None:
    """Reusing one `out=` scratch buffer while pending reads remain gathers repeatedly."""
    lnp, _ = fused_env
    rng = numpy.random.default_rng(0)
    a_raw = rng.standard_normal(VEC_SIZE).astype(dtype)
    b_raw = rng.standard_normal(VEC_SIZE).astype(dtype)
    if order == "F":
        a_raw = numpy.asfortranarray(a_raw.reshape(MAT_SHAPE))
        b_raw = numpy.asfortranarray(b_raw.reshape(MAT_SHAPE))
        shape: tuple[int, ...] = MAT_SHAPE
    else:
        shape = (VEC_SIZE,)

    buf_ref = numpy.empty(shape, dtype=dtype, order=order)
    out_ref = []
    for k in range(3):
        numpy.multiply(a_raw, b_raw + k, out=buf_ref)
        out_ref.append(buf_ref + dtype(1.0))

    a_lz = lnp.asarray(a_raw.copy())
    b_lz = lnp.asarray(b_raw.copy())
    buf_lz = lnp.empty(shape, dtype=dtype, order=order)
    out_lz = []
    for k in range(3):
        lnp.multiply(a_lz, b_lz + k, out=buf_lz)
        out_lz.append(buf_lz + dtype(1.0))

    for _ in range(2):
        got = hotkernels.gather(*out_lz)
        for exp_arr, got_arr in zip(out_ref, got):
            assert _same_bits(exp_arr, got_arr)
        assert _same_bits(buf_ref, buf_lz.gather())


def test_bug06_mutated_list_index_or_shape_does_not_change_pending(
    plain_env: tuple[Any, str],
) -> None:
    """Mutating a Python list after indexing, reshaping, or transposing leaves pending results intact."""
    lnp, mode = plain_env
    raw = numpy.arange(VEC_SIZE * 2, dtype=numpy.float64).reshape(VEC_SIZE, 2)

    # Exact reproducer on plain get_lazy().
    data = lnp.asarray(raw.copy())
    rows: list[int] = []
    batches = []
    for i in range(200):
        rows.append(i)
        if len(rows) == 50:
            batches.append(data[rows])
            rows.clear()
    assert batches[0].shape == (50, 2)
    assert _same_bits(raw[:50], batches[0].gather())

    # reshape(shape_list) and transpose(axes_list) with subsequent list mutation.
    shape_list = [MAT_SIDE, MAT_SIDE * 2]
    x = lnp.asarray(raw.copy())
    r = x.reshape(shape_list)
    shape_list[0] = 10
    shape_list[1] = 8000
    assert _same_bits(raw.reshape(MAT_SIDE, MAT_SIDE * 2), r.gather())

    axes_list = [1, 0]
    y = lnp.asarray(raw.copy()) + 0.0
    t = y.transpose(axes_list)
    axes_list[:] = [0, 1]
    y += 1.0  # Forces view step rebuild from snapshotted axes_list.
    assert _same_bits((raw + 1.0).T, t.gather())

    # Also exercise with `fuse.enable()` and pending integer indexing (`select_item`/`set_through`).
    fuse.enable()
    try:
        z = lnp.asarray(raw.copy()) + 0.0
        row_list = [0, 3, 5]
        pending_col = lnp.asarray(numpy.array([0, 1, 0], dtype=numpy.int64)) + 0
        sel = z[row_list, pending_col]
        row_list.clear()
        assert _same_bits(raw[[0, 3, 5], [0, 1, 0]], sel.gather())

        dst = lnp.asarray(raw.copy()) + 0.0
        row_list2 = [1, 2, 4]
        pending_col2 = lnp.asarray(numpy.array([1, 0, 1], dtype=numpy.int64)) + 0
        dst[row_list2, pending_col2] = -1.0
        row_list2.clear()
        exp_dst = raw.copy()
        exp_dst[[1, 2, 4], [1, 0, 1]] = -1.0
        assert _same_bits(exp_dst, dst.gather())
    finally:
        fuse.disable()


def test_bug07_view_of_unnamed_reshape_or_ravel_sees_writes(fused_env: tuple[Any, str]) -> None:
    """Views derived from temporary `reshape`/`ravel` keep their base cell's doubt alive."""
    lnp, _ = fused_env
    raw = numpy.ones(SPLIT_SIZE * 2, dtype=numpy.float64)

    # Exact reproducer: temporary reshape + slice.
    buf = lnp.asarray(raw.copy()) * 2.0
    left = buf.reshape(-1, 2)[:, 0]
    buf *= 0.5
    gc.collect()
    assert _same_bits(raw.reshape(-1, 2)[:, 0], left.gather())

    # Temporary ravel + strided slice.
    buf2 = lnp.asarray(raw.copy()) * 2.0
    evens = buf2.ravel()[::2]
    buf2 *= 0.5
    assert _same_bits(raw[::2], evens.gather())

    # Temporary reshape + transpose.
    buf3 = lnp.asarray(raw.copy()) * 2.0
    trans = buf3.reshape(-1, 2).T
    buf3 *= 0.5
    assert _same_bits(raw.reshape(-1, 2).T, trans.gather())

    # Transitive chain: reshape -> reshape -> write base.
    buf4 = lnp.asarray(raw.copy()) * 2.0
    sub = buf4.reshape(-1, 2).reshape(100, -1)
    buf4 *= 0.5
    assert _same_bits(raw.reshape(100, -1), sub.gather())


def test_bug08_plain_write_with_stale_view_operand(plain_env: tuple[Any, str]) -> None:
    """In plain `get_lazy()`, views rebuilt across a deferred base write never reach NumPy as None."""
    lnp, _ = plain_env
    buf = lnp.asarray(numpy.zeros(200))
    x = lnp.asarray(numpy.ones((300, 200))) * 3.0
    row = x[0]
    x -= 1.0
    buf[:] = row
    assert _same_bits(numpy.full(200, 2.0), buf.gather())

    buf2 = lnp.asarray(numpy.zeros(200))
    x2 = lnp.asarray(numpy.ones((300, 200))) * 3.0
    row2 = x2[0]
    x2 -= 1.0
    lnp.copyto(buf2, row2)
    assert _same_bits(numpy.full(200, 2.0), buf2.gather())

    buf3 = lnp.asarray(numpy.zeros(200))
    x3 = lnp.asarray(numpy.ones((300, 200))) * 3.0
    row3 = x3[0]
    x3 -= 1.0
    buf3 += row3
    assert _same_bits(numpy.full(200, 2.0), buf3.gather())


@pytest.mark.parametrize("use_fuse", [False, True])
@pytest.mark.parametrize("count", [4, VEC_SIZE])
def test_bug09_shared_memory_buffers_receive_writes(
    plain_env: tuple[Any, str], use_fuse: bool, count: int
) -> None:
    """Writes into arrays backed by external buffers always reach the underlying memory."""
    lnp, _ = plain_env
    if use_fuse:
        fuse.enable()
    try:
        values = numpy.arange(1, count + 1, dtype=numpy.float64)

        shared = RawArray("d", count)
        out = lnp.frombuffer(shared)
        out[:] = values
        hotkernels.gather()
        assert _same_bits(values, numpy.frombuffer(shared))

        ba = bytearray(count * 8)
        out_ba = lnp.frombuffer(ba, dtype=numpy.float64)
        out_ba += values
        hotkernels.gather()
        assert _same_bits(values, numpy.frombuffer(ba, dtype=numpy.float64))

        with mmap.mmap(-1, count * 8) as mm:
            out_mm = lnp.frombuffer(mm, dtype=numpy.float64)
            lnp.add(out_mm, values, out=out_mm)
            hotkernels.gather()
            assert _same_bits(values, numpy.frombuffer(mm, dtype=numpy.float64))
            del out_mm
            gc.collect()

        aa = py_array.array("d", [0.0] * count)
        out_aa = lnp.asarray(aa)
        out_aa[:] = values
        hotkernels.gather()
        assert _same_bits(values, numpy.asarray(aa))

        mv_buf = bytearray(count * 8)
        mv = memoryview(mv_buf).cast("d")
        out_mv = lnp.asarray(mv)
        out_mv[:] = values
        hotkernels.gather()
        assert _same_bits(values, numpy.frombuffer(mv_buf, dtype=numpy.float64))

        ca = (ctypes.c_double * count)()
        out_ca = lnp.ctypeslib.as_array(ca)
        out_ca[:] = values
        hotkernels.gather()
        assert _same_bits(values, numpy.ctypeslib.as_array(ca))
    finally:
        if use_fuse:
            fuse.disable()


def test_bug10_positional_out_fallback_when_signature_unavailable(
    plain_env: tuple[Any, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback table resolves positional `out` even when `inspect.signature` raises `ValueError`."""
    lnp, _ = plain_env
    saved_places = dict(array._out_places)
    array._out_places.clear()

    def failing_signature(_fn: Any) -> Any:
        raise ValueError("no signature found for builtin")

    monkeypatch.setattr(inspect, "signature", failing_signature)
    try:
        assert array._parameter_place(numpy.dot) == 2
        assert array._parameter_place(numpy.concatenate) == 2
        assert array._parameter_place(numpy.ndarray.clip) == 3
        assert array._parameter_place(numpy.ndarray.sum) == 3

        rng = numpy.random.default_rng(0)
        x_raw = rng.normal(size=1000)
        x = lnp.asarray(x_raw.copy()) * 1.0
        before = x * 2.0
        x.clip(0, 1, x)
        assert _same_bits(x_raw * 2.0, before.gather())

        fuse.enable()
        try:
            m_raw = rng.normal(size=(300, 300))
            m = lnp.asarray(m_raw.copy()) * 1.0
            c = lnp.zeros((300, 300))
            lnp.dot(m, m, c)
            assert _same_bits(numpy.dot(m_raw, m_raw), c.gather())
        finally:
            fuse.disable()
    finally:
        array._out_places.clear()
        array._out_places.update(saved_places)


def test_bug11_broadcast_to_is_read_only(fused_env: tuple[Any, str]) -> None:
    """Writing into a symbolic `np.broadcast_to` raises `ValueError` like NumPy."""
    lnp, _ = fused_env

    for src, target_shape in (
        (lnp.zeros(300), BCAST_SMALL_SHAPE),
        (lnp.zeros(VEC_SIZE), BCAST_LARGE_SHAPE),
    ):
        m = lnp.broadcast_to(src, target_shape)
        with pytest.raises(ValueError, match="read-only"):
            m[0] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            m[...] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            m += 1.0
        with pytest.raises(ValueError, match="read-only"):
            m.fill(1.0)
        with pytest.raises(ValueError, match="read-only"):
            lnp.add(m, 1.0, out=m)
        with pytest.raises(ValueError, match="read-only"):
            m.T[0] = 1.0

        # Arithmetic on a read-only broadcast produces a writable array.
        y = m + 1.0
        y[0] = 5.0
        expected = numpy.ones(target_shape)
        expected[0] = 5.0
        assert _same_bits(expected, y.gather())


def test_bug12_int_round_sharing_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """`rules.ROUND_INT_SHARES_MEMORY` matches NumPy and disables deferral when True."""
    probe = numpy.zeros(1, dtype=numpy.int64)
    assert rules.ROUND_INT_SHARES_MEMORY == bool(numpy.shares_memory(numpy.round(probe), probe))

    n_i64 = graph.leaf(numpy.arange(10, dtype=numpy.int64), "test")
    n_u32 = graph.leaf(numpy.arange(10, dtype=numpy.uint32), "test")
    n_f64 = graph.leaf(numpy.arange(10, dtype=numpy.float64), "test")

    monkeypatch.setattr(rules, "ROUND_INT_SHARES_MEMORY", True)
    assert not rules._is_plain_rounding((n_i64,), {})
    assert not rules._is_plain_rounding((n_i64, 0), {})
    assert not rules._is_plain_rounding((n_u32,), {"decimals": 2})
    assert rules._is_plain_rounding((n_i64, -1), {})
    assert rules._is_plain_rounding((n_f64,), {})
    assert rules._is_plain_rounding((n_f64, 0), {})


def test_bug13_reshape_does_not_leak_weakrefs(fused_env: tuple[Any, str]) -> None:
    """Repeated `reshape()` on a large array frees dead doubt entries without leaking."""
    lnp, _ = fused_env
    x = lnp.asarray(numpy.arange(float(VEC_SIZE)))
    # Warm up once before measuring allocated blocks.
    x.reshape(MAT_SHAPE)
    gc.collect()
    before = sys.getallocatedblocks()
    for _ in range(RESHAPE_ITERS):
        x.reshape(MAT_SHAPE)
    gc.collect()
    after = sys.getallocatedblocks()
    assert after - before < MAX_RESHAPE_BLOCK_DELTA
    assert not x._cell.doubtful
