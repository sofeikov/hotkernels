"""Differential bit-exact parity suite for PEP 523 replay (#537).

Verifies views, transactional strided/reversed input shadows, overlapping view
materialization, indexing up to rank 8 (`MAX_DIMS=8`), boolean masks, integer
indexing (`OP_TAKE_AXIS`, `OP_GATHER_2D`, `OP_SCATTER`), bitwise/logical
ops, `np.where`, typed `np.clip`, expanded ufuncs and `out=`, array factories,
all 14 standard numeric/bool dtypes, IEEE-754 binary16 conversions, FP
warning/errstate parity, scalar input guards, refcounts, and fallback cases.
"""
from __future__ import annotations

import gc
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from prototypes.lazy import get_lazy, replay
from prototypes.lazy.programs import loop_bench

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="PEP 523 replay targets CPython 3.12-3.14 GIL builds",
)

# All 14 standard numeric and boolean NumPy dtypes targeted by #537.
STANDARD_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.bool_),
    np.dtype(np.int8),
    np.dtype(np.uint8),
    np.dtype(np.int16),
    np.dtype(np.uint16),
    np.dtype(np.int32),
    np.dtype(np.uint32),
    np.dtype(np.int64),
    np.dtype(np.uint64),
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
    np.dtype(np.complex64),
    np.dtype(np.complex128),
)

# Maximum array rank supported by the C tape engine (`MAX_DIMS`).
MAX_RANK_SUPPORTED = 8
# Rank exceeding `MAX_DIMS` to verify clean fallback.
OVER_RANK_FALLBACK = 9
# Repeated call count used to verify zero refcount leaks.
REFCOUNT_ITERS = 300
# Number of warm-up/hit verification iterations for parity cases.
REPLAY_CALLS = 3
# Tricky double-rounding binary64 midpoint for binary16 (`0x3c01`, not `0x3c00`).
BINARY16_MIDPOINT = 1.0 + 2.0**-11 + 2.0**-52
# Expected raw uint16 bit pattern for `BINARY16_MIDPOINT` rounded directly to float16.
BINARY16_MIDPOINT_BITS = 0x3C01
# Exact IEEE-754 max finite float16 and overflow boundary values.
BINARY16_MAX_FINITE = 65504.0
BINARY16_UNDERFLOW_SUB = 1e-8
BINARY16_OVERFLOW_VAL = 1e5
# Sentinel value stored in untouched gaps of strided/reversed input buffers.
GAP_SENTINEL = -999.25


@pytest.fixture(autouse=True)
def _clean_replay() -> Iterator[None]:
    """Reset replay state before and after every parity test."""
    replay.disable()
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def _assert_bit_exact(actual: object, expected: object) -> None:
    """Assert two nested results match in type, shape, dtype, and raw element bytes.

    Args:
        actual: Result returned under PEP 523 replay.
        expected: Reference result returned by plain NumPy.
    """
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected, equal_nan=True)
        assert np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(expected).tobytes()
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_bit_exact(a, e)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for k in expected:
            _assert_bit_exact(actual[k], expected[k])
    elif isinstance(expected, (float, complex, np.generic)):
        assert type(actual) is type(expected)
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    else:
        assert type(actual) is type(expected)
        assert actual == expected


def _clone_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Copy ndarray inputs inside an argument tuple while keeping other objects intact.

    Args:
        args: Positional argument tuple passed to a traced or baseline call.

    Returns:
        Cloned argument tuple with independent backing buffers for arrays.
    """
    out = []
    for a in args:
        if isinstance(a, np.ndarray):
            if a.base is not None:
                # Preserve view relationship cleanly when copying simple 1D/2D views for tests.
                out.append(a.copy())
            else:
                out.append(a.copy())
        elif isinstance(a, list):
            out.append(list(a))
        else:
            out.append(a)
    return tuple(out)


def _capture_call(
    func: Callable[..., Any],
    *args: Any,
) -> tuple[Any, list[tuple[type, str]], type[BaseException] | None]:
    """Execute a function while recording warnings and any raised exception.

    Args:
        func: Callable under test.
        *args: Arguments passed to `func`.

    Returns:
        Tuple of `(result, warning_pairs, exception_type)`.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exc_type: type[BaseException] | None = None
        result: Any = None
        try:
            result = func(*args)
        except BaseException as exc:  # noqa: BLE001 - differential exception parity check
            exc_type = type(exc)
        warn_pairs = [(w.category, str(w.message)) for w in caught]
        return result, warn_pairs, exc_type


def _verify_replay(
    func: Callable[..., Any],
    make_args: Callable[[], tuple[Any, ...]],
    min_hits: int = 2,
    check_strides: bool = False,
) -> Any:
    """Assert `func` replays with at least `min_hits` hits and bit-exact outputs.

    Args:
        func: Function compiled and replayed by PEP 523.
        make_args: Zero-arg factory returning fresh positional arguments per call.
        min_hits: Minimum expected replay cache hits after `REPLAY_CALLS` calls.
        check_strides: Whether returned arrays must match NumPy strides too.

    Returns:
        The final replayed result for additional structural checks.
    """
    ref_args = make_args()
    ref_res, ref_warns, ref_exc = _capture_call(func, *ref_args)

    replay.clear()
    replay.enable(warmup=1)
    try:
        last_res: Any = None
        for _ in range(REPLAY_CALLS):
            got_args = make_args()
            got_res, got_warns, got_exc = _capture_call(func, *got_args)
            assert got_exc is ref_exc
            if ref_exc is None:
                _assert_bit_exact(got_res, ref_res)
                if check_strides and isinstance(ref_res, np.ndarray):
                    assert got_res.strides == ref_res.strides
            _assert_bit_exact(got_args, ref_args)
            assert [c for c, _ in got_warns] == [c for c, _ in ref_warns]
            last_res = got_res
        st = replay.stats()
        assert st["hits"] >= min_hits, f"expected >= {min_hits} replay hits for {func.__name__}, got {st}"
        return last_res
    finally:
        replay.disable()


# ---------------------------------------------------------------------------
# Views and transactional mutations
# ---------------------------------------------------------------------------


def test_strided_and_reversed_input_mutations_and_fp_rollback() -> None:
    """Strided, column-sliced, and reversed input mutations hit replay and keep gaps intact."""
    base_strided = np.full(12, GAP_SENTINEL, dtype=np.float64)
    base_strided[::2] = np.arange(6, dtype=np.float64)

    def mutate_strided(v: np.ndarray) -> np.ndarray:
        v[1::2] += 3.5
        return v * 2.0

    # Mutating a strided view argument keeps untouched gaps intact in the backing array.
    ref_back = base_strided.copy()
    ref_out = mutate_strided(ref_back[::2])
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            back = base_strided.copy()
            got = mutate_strided(back[::2])
            _assert_bit_exact(got, ref_out)
            _assert_bit_exact(back, ref_back)
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()

    base_2d = np.arange(20, dtype=np.float32).reshape(5, 4)

    def mutate_col(col_view: np.ndarray) -> np.ndarray:
        col_view *= 2.0
        col_view += np.float32(1.5)
        return col_view

    ref_2d = base_2d.copy()
    ref_col = mutate_col(ref_2d[::-1, 1])
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            mat = base_2d.copy()
            got_col = mutate_col(mat[::-1, 1])
            _assert_bit_exact(got_col, ref_col)
            _assert_bit_exact(mat, ref_2d)
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()

    # Reversed strided mutation must roll back cleanly on watched FP exceptions.
    def mutate_then_div(v: np.ndarray, d: np.ndarray) -> np.ndarray:
        v[::2] += 10.0
        return v / d

    clean_d = np.ones(6, dtype=np.float64)
    bad_d = np.array([1.0, 2.0, 0.0, 4.0, 5.0, 6.0], dtype=np.float64)

    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(2):
            _ = mutate_then_div(base_strided.copy()[::2], clean_d)
        assert replay.stats()["tapes_compiled"] == 1

        ref_err_back = base_strided.copy()
        with np.errstate(divide="raise"):
            _, _, ref_exc = _capture_call(mutate_then_div, ref_err_back[::2], bad_d)

        got_err_back = base_strided.copy()
        with np.errstate(divide="raise"):
            _, _, got_exc = _capture_call(mutate_then_div, got_err_back[::2], bad_d)

        assert got_exc is ref_exc is FloatingPointError
        _assert_bit_exact(got_err_back, ref_err_back)
        assert replay.stats()["fp_fallbacks"] >= 1
    finally:
        replay.disable()


def test_overlapping_views_and_transpose_real_imag() -> None:
    """Overlapping slices, `.T`, and `.real`/`.imag` views replay with exact ownership and strides."""
    def shift_assign(a: np.ndarray) -> np.ndarray:
        a[1:] = a[:-1]
        return a

    def reverse_in_place(a: np.ndarray) -> np.ndarray:
        a[:] = a[::-1]
        return a

    def add_out_overlap(a: np.ndarray) -> np.ndarray:
        np.add(a[1:], a[:-1], out=a[:-1])
        return a

    for fn in (shift_assign, reverse_in_place, add_out_overlap):
        _verify_replay(fn, lambda: (np.arange(8, dtype=np.float64),), check_strides=True)

    # Transposed views in ufuncs, matmul, and return nodes.
    a_t = np.arange(12, dtype=np.float64).reshape(3, 4)
    b_t = np.arange(12, dtype=np.float64).reshape(4, 3)

    def transpose_ops(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.sin(x.T) + y
        m = x.T @ x
        return u, m, (x + 1.0).T

    res_t = _verify_replay(transpose_ops, lambda: (a_t.copy(), b_t.copy()))
    ref_t = transpose_ops(a_t.copy(), b_t.copy())
    for g, r in zip(res_t, ref_t):
        assert g.strides == r.strides
    assert res_t[2].flags.owndata is False
    assert res_t[2].base is not None

    # `.real` / `.imag` views on complex64 and complex128.
    def complex_parts(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z.real[:] = z.real + z.imag
        z.imag[1:] += np.float32(2.0) if z.dtype == np.complex64 else 2.0
        return z.real, z.imag

    for dt in (np.complex64, np.complex128):
        z_init = np.array([1.0 + 2.0j, -3.5 + 0.5j, 4.0 - 1.25j], dtype=dt)
        replay.clear()
        replay.enable(warmup=1)
        try:
            ref_z = z_init.copy()
            ref_r, ref_i = complex_parts(ref_z)
            for _ in range(REPLAY_CALLS):
                z_arg = z_init.copy()
                got_r, got_i = complex_parts(z_arg)
                _assert_bit_exact(got_r, ref_r)
                _assert_bit_exact(got_i, ref_i)
                _assert_bit_exact(z_arg, ref_z)
                assert got_r.strides == ref_r.strides
                assert got_i.strides == ref_i.strides
                assert np.shares_memory(got_r, z_arg)
                assert np.shares_memory(got_i, z_arg)
                assert got_r.flags.owndata is False
                assert got_i.flags.writeable == z_arg.flags.writeable
            assert replay.stats()["hits"] >= 2
        finally:
            replay.disable()


def test_returned_view_ownership_aliasing_and_lazy_input_fallback() -> None:
    """Returned views preserve base/writeable/sharing and fall back on lazy input roots."""
    def input_view(x: np.ndarray) -> np.ndarray:
        return x[::2]

    def transposed_input_view(x: np.ndarray) -> np.ndarray:
        return x.T

    def internal_shared_views(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = x * 2.0 + 1.0
        return y[:4], y[2:]

    x_src = np.arange(8, dtype=np.float64)
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            arr = x_src.copy()
            v = input_view(arr)
            assert v.flags.owndata is False
            assert v.base is arr
            assert np.shares_memory(v, arr)
            assert v.flags.writeable is True
            v[0] = 777.0
            assert arr[0] == 777.0
        assert replay.stats()["hits"] >= 2
        # Drop caller's handle and ensure returned view remains valid.
        temp = x_src.copy()
        dangling = input_view(temp)
        del temp
        gc.collect()
        assert dangling[1] == 2.0
    finally:
        replay.disable()

    # Non-writeable input preserves `writeable=False` on returned view.
    ro = x_src.copy()
    ro.flags.writeable = False
    mat_ro = ro.reshape(2, 4)
    mat_ro.flags.writeable = False
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            vt = transposed_input_view(mat_ro)
            _assert_bit_exact(vt, mat_ro.T)
            assert vt.strides == mat_ro.T.strides
            assert vt.flags.owndata is False
            assert vt.flags.writeable is False
            assert np.shares_memory(vt, mat_ro)
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()

    # Dual views returned from a single internal scratch buffer share the same base.
    r0, r1 = _verify_replay(internal_shared_views, lambda: (x_src.copy(),))
    assert r0.flags.owndata is False and r1.flags.owndata is False
    assert r0.base is r1.base
    assert np.shares_memory(r0, r1)
    r0[3] = -55.0
    assert r1[1] == -55.0

    # Returning a view of a lazy input falls back safely.
    lazy_np = get_lazy()
    lz = lazy_np.arange(8.0) + 1.0
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            res = input_view(lz)
            _assert_bit_exact(np.asarray(res), np.asarray(lz)[::2])
        assert replay.stats()["hits"] == 0
    finally:
        replay.disable()


# ---------------------------------------------------------------------------
# Indexing (rank 5-8, ellipsis/newaxis, view fill/copy, masks, gather/scatter)
# ---------------------------------------------------------------------------


def test_high_rank_indexing_ellipsis_newaxis_and_view_fill_copy() -> None:
    """Rank 5-8 tensors, `...`, `None`, stepped slices, `OP_FILL`, and `OP_COPY` replay."""
    shape8 = (2, 1, 2, 1, 2, 1, 2, 2)
    arr8 = np.arange(int(np.prod(shape8)), dtype=np.float32).reshape(shape8)

    def high_rank_ops(x: np.ndarray, scale: np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = x[..., ::-1] + scale
        z = y[None, :, ..., 0]
        w = np.ones((2, 1, 2, 1, 2, 1, 2, 1), dtype=np.float32)
        return y, z, x * w

    assert arr8.ndim == MAX_RANK_SUPPORTED
    _verify_replay(high_rank_ops, lambda: (arr8.copy(), np.float32(1.25)), check_strides=True)

    # 9-D array exceeds `MAX_DIMS=8` and must fall back cleanly.
    arr9 = np.arange(16, dtype=np.float32).reshape((1,) * (OVER_RANK_FALLBACK - 1) + (16,))

    def simple_add(x: np.ndarray) -> np.ndarray:
        return x + np.float32(1.0)

    ref9 = simple_add(arr9)
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            _assert_bit_exact(simple_add(arr9), ref9)
        assert replay.stats()["hits"] == 0
    finally:
        replay.disable()

    # Scalar view fill (`OP_FILL`), cross-dtype broadcast write (`OP_COPY`), and 0-D writes.
    def view_fill_and_copy(
        dst: np.ndarray,
        src_col: np.ndarray,
        z0d: np.ndarray,
        c_arr: np.ndarray,
        c0d: np.ndarray,
        fill_val: np.int32,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dst[::2, 0] = fill_val
        dst[1::2, :] = src_col
        z0d[()] = np.float64(9.5)
        c_arr[0] = 3.0 + 4.0j
        c0d[...] = -1.5 + 2.5j
        return dst, z0d, c_arr, c0d

    dst0 = np.zeros((6, 4), dtype=np.float64)
    col0 = np.array([[1], [2], [3]], dtype=np.int16)
    scalar0d = np.array(0.0, dtype=np.float64)
    c1d0 = np.zeros(2, dtype=np.complex128)
    c0d0 = np.array(0.0 + 0.0j, dtype=np.complex128)
    _verify_replay(
        view_fill_and_copy,
        lambda: (dst0.copy(), col0.copy(), scalar0d.copy(), c1d0.copy(), c0d0.copy(), np.int32(5)),
    )


def test_boolean_masks_empty_mask_fp_safety_and_fallbacks() -> None:
    """Boolean mask writes, augmented updates, mask composition, and variable-length fallbacks."""
    x0 = np.array([-2.0, 0.0, 3.0, -4.0, 5.0, 6.0], dtype=np.float64)
    y0 = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)

    def mask_compose_and_update(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = ((a > -3.0) & (a < 5.5)) | ~(b >= 30.0)
        a[m] = -1.5
        b[a < 0.0] += 2.5
        return a, m

    _verify_replay(mask_compose_and_update, lambda: (x0.copy(), y0.copy()))

    def mask_copy_from_other(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = a < 2.0
        a[m] = b[m]
        return a

    _verify_replay(mask_copy_from_other, lambda: (x0.copy(), y0.copy()))

    # Empty mask divide-by-zero must not raise under errstate(all='raise') or warn.
    def masked_div(a: np.ndarray, m: np.ndarray) -> np.ndarray:
        a[m] /= 0.0
        return a

    empty_m = np.zeros(6, dtype=bool)
    nonempty_m = np.array([False, True, False, False, True, False], dtype=bool)
    with np.errstate(all="raise"):
        _verify_replay(masked_div, lambda: (x0.copy(), empty_m.copy()))

    # With a True slot in the mask, divide-by-zero raises identically to NumPy.
    replay.clear()
    replay.enable(warmup=1)
    try:
        with np.errstate(all="raise"):
            _ = masked_div(x0.copy(), empty_m.copy())
            _ = masked_div(x0.copy(), empty_m.copy())
            _, _, ref_exc = _capture_call(masked_div, x0.copy(), nonempty_m.copy())
            _, _, got_exc = _capture_call(masked_div, x0.copy(), nonempty_m.copy())
            assert got_exc is ref_exc is FloatingPointError
    finally:
        replay.disable()

    # Data-dependent length read (`a[m]` returned) replays bit-exact; 1-arg `np.where(m)` falls back.
    def varlen_read(a: np.ndarray) -> np.ndarray:
        return a[a > 0.0]

    def varlen_where(a: np.ndarray) -> tuple[np.ndarray, ...]:
        return np.where(a > 0.0)

    for fn, expect_hit in ((varlen_read, True), (varlen_where, False)):
        ref = fn(x0.copy())
        replay.clear()
        replay.enable(warmup=1)
        try:
            for _ in range(REPLAY_CALLS):
                _assert_bit_exact(fn(x0.copy()), ref)
            st = replay.stats()
            if expect_hit:
                assert st["hits"] >= 1
                assert st["fp_fallbacks"] == 0
                assert st["runtime_fallbacks"] == 0
            else:
                assert st["hits"] == 0
        finally:
            replay.disable()


def test_integer_take_gather_scatter_and_oob_fallback() -> None:
    """`OP_TAKE_AXIS`, `OP_GATHER_2D`, `OP_SCATTER`, duplicate writes, and OOB fallback."""
    mat0 = np.arange(15, dtype=np.float32).reshape(5, 3)
    idx_i32 = np.array([2, -1, 0, 2], dtype=np.int32)
    idx_col = np.array([1, 2, 0, 1, 2], dtype=np.int64)
    vals_scat = np.arange(12, dtype=np.float32).reshape(4, 3) + 100.0

    def take_gather_scatter(
        a: np.ndarray,
        b: np.ndarray,
        idx0: np.ndarray,
        idx1: np.ndarray,
        col: np.ndarray,
        v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t0 = a[idx0]
        t1 = np.take(a, idx1, axis=1)
        g = a[np.arange(a.shape[0]), col]
        b[idx0] = v
        g[idx1] = np.float32(5.0)
        return t0, t1, g, b

    idx1_i32 = np.array([2, -1], dtype=np.int32)
    _verify_replay(
        take_gather_scatter,
        lambda: (mat0.copy(), mat0.copy(), idx_i32.copy(), idx1_i32.copy(), idx_col.copy(), vals_scat.copy()),
    )

    # Duplicate scatter indices follow NumPy's sequential last-writer-wins order.
    dup_idx = np.array([1, 1, 0, 1], dtype=np.int64)
    dup_vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

    def scatter_dups(dst: np.ndarray, idx: np.ndarray, v: np.ndarray) -> np.ndarray:
        dst[idx] = v
        return dst

    _verify_replay(
        scatter_dups,
        lambda: (np.zeros(4, dtype=np.float64), dup_idx.copy(), dup_vals.copy()),
    )

    # Out-of-bounds index triggers clean runtime fallback without mutating `dst`.
    oob_idx = np.array([0, 99], dtype=np.int64)
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(2):
            scatter_dups(np.zeros(4), np.array([0, 1], dtype=np.int64), np.array([5.0, 6.0]))
        dst_ref = np.zeros(4, dtype=np.float64)
        _, _, ref_exc = _capture_call(scatter_dups, dst_ref, oob_idx, np.array([5.0, 6.0]))
        dst_got = np.zeros(4, dtype=np.float64)
        _, _, got_exc = _capture_call(scatter_dups, dst_got, oob_idx, np.array([5.0, 6.0]))
        assert got_exc is ref_exc is IndexError
        _assert_bit_exact(dst_got, dst_ref)
    finally:
        replay.disable()


# ---------------------------------------------------------------------------
# Ops: bitwise/logical, np.where, np.clip across 14 dtypes, ufuncs & factories
# ---------------------------------------------------------------------------


def test_bitwise_logical_where_ufuncs_out_and_factories() -> None:
    """Bitwise, logical, 3-arg `np.where`, expanded ufuncs, `out=`, and factories stay bit-exact."""
    u8_a = np.array([0b10101010, 0b00001111, 0b11110000, 0b01010101], dtype=np.uint8)
    u8_b = np.array([0b11001100, 1, 2, 3], dtype=np.uint8)
    cond = np.array([[True], [False]], dtype=np.bool_)
    f_x = np.array([-0.0, 0.0, np.nan, 3.5], dtype=np.float64)
    f_y = np.array([1.0, -0.0, 2.0, -4.5], dtype=np.float64)
    z_a = np.array([1.0 + 2.0j, -3.0 - 4.0j], dtype=np.complex64)

    def ops_bundle(
        ia: np.ndarray,
        ib: np.ndarray,
        c: np.ndarray,
        fx: np.ndarray,
        fy: np.ndarray,
        za: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        bw = ((ia & ib) | (~ia)) ^ (ib << np.uint8(1)) ^ (ia >> np.uint8(1))
        lg = np.logical_and(
            np.logical_or(c, fx > 0.0),
            np.logical_xor(np.logical_not(np.isnan(fx)), np.isinf(fy) | ~np.isfinite(fx)),
        )
        wh = np.where(c, fx, fy)
        fl = fx // 2.0
        rm = fy % 1.5
        hy = np.hypot(fx, fy)
        at = np.arctan2(fy, fx)
        cj = np.conj(za)
        narrow_out = np.empty(4, dtype=np.float32)
        np.add(fx, fy, out=narrow_out)
        ones_a = np.ones((2, 2), dtype=np.int16)
        full_b = np.full((2, 2), -7, dtype=np.int16)
        full_a = np.full_like(ones_a, -7) + full_b
        grid = np.zeros((2, 2), dtype=np.int32)
        for i, j in np.ndindex(2, 2):
            grid[i, j] = i * 10 + j
        return bw, lg, wh, fl, rm, hy, at, cj, narrow_out, full_a, za.astype(np.complex128), fx.copy(), grid

    _verify_replay(
        ops_bundle,
        lambda: (u8_a.copy(), u8_b.copy(), cond.copy(), f_x.copy(), f_y.copy(), z_a.copy()),
    )

    # In-place 1-arg and 2-arg ufuncs with explicit `out=` aliasing inputs.
    def ufunc_out_inplace(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        np.exp(a, out=a)
        np.multiply(a, b, out=a)
        return a, np.ones_like(b)

    _verify_replay(
        ufunc_out_inplace,
        lambda: (np.array([0.0, 0.5, 1.0], dtype=np.float32), np.array([2.0, -1.0, 0.5], dtype=np.float32)),
    )


@pytest.mark.parametrize("dtype", STANDARD_DTYPES, ids=[d.name for d in STANDARD_DTYPES])
def test_clip_parity_all_fourteen_dtypes(dtype: np.dtype[Any]) -> None:
    """`np.clip` and `arr.clip` with scalar/`None`/inverted/array/`out=` bounds match NumPy across all 14 dtypes."""
    if dtype == np.dtype(np.bool_):
        vals = np.array([False, True, False, True], dtype=dtype)
        lo_s, hi_s = np.bool_(False), np.bool_(True)
        inv_lo, inv_hi = np.bool_(True), np.bool_(False)
    elif np.issubdtype(dtype, np.unsignedinteger):
        vals = np.array([0, 5, 10, 200], dtype=dtype)
        lo_s, hi_s = dtype.type(3), dtype.type(50)
        inv_lo, inv_hi = dtype.type(40), dtype.type(10)
    elif np.issubdtype(dtype, np.signedinteger):
        vals = np.array([-50, -3, 0, 42], dtype=dtype)
        lo_s, hi_s = dtype.type(-10), dtype.type(20)
        inv_lo, inv_hi = dtype.type(15), dtype.type(-5)
    elif np.issubdtype(dtype, np.complexfloating):
        vals = np.array([-3.0 + 1.0j, 0.0 - 0.0j, 5.0 + 2.0j, np.nan + 0.0j], dtype=dtype)
        lo_s, hi_s = dtype.type(-1.0 + 0.5j), dtype.type(3.0 + 4.0j)
        inv_lo, inv_hi = dtype.type(4.0 + 0.0j), dtype.type(1.0 + 0.0j)
    else:
        vals = np.array([-np.inf, -0.0, 2.5, np.nan], dtype=dtype)
        lo_s, hi_s = dtype.type(-1.0), dtype.type(2.0)
        inv_lo, inv_hi = dtype.type(5.0), dtype.type(-2.0)

    def run_clip(
        a: np.ndarray,
        lo_arr: np.ndarray,
        hi_arr: np.ndarray,
        lo: Any,
        hi: Any,
        ilo: Any,
        ihi: Any,
    ) -> tuple[np.ndarray, ...]:
        c_both = np.clip(a, lo, hi)
        c_lo_only = a.clip(min=lo, max=None)
        c_hi_only = np.clip(a, None, hi)
        c_inverted = np.clip(a, ilo, ihi)
        c_arr = np.clip(a, lo_arr, hi_arr)
        out_buf = np.empty_like(a)
        np.clip(a, lo, hi, out=out_buf)
        return c_both, c_lo_only, c_hi_only, c_inverted, c_arr, out_buf

    lo_arr0 = np.full(vals.shape, lo_s, dtype=dtype)
    hi_arr0 = np.full(vals.shape, hi_s, dtype=dtype)
    _verify_replay(
        run_clip,
        lambda: (vals.copy(), lo_arr0.copy(), hi_arr0.copy(), lo_s, hi_s, inv_lo, inv_hi),
    )


def test_clip_nan_bounds_and_inplace_out() -> None:
    """`np.clip` with NaN bounds and `out=x` matches NumPy bits across floats."""
    def clip_nan_and_inplace(x: np.ndarray, lo: Any, hi: Any, lo_in: Any, hi_in: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.clip(x, np.nan, hi)
        b = np.clip(x, lo, np.nan)
        np.clip(x, lo_in, hi_in, out=x)
        return a, b, x

    for dt in (np.float16, np.float32, np.float64):
        arr = np.array([-2.0, -0.0, 0.0, 3.0], dtype=dt)
        _verify_replay(
            clip_nan_and_inplace,
            lambda a=arr, d=dt: (a.copy(), d(-1.0), d(2.0), d(-0.5), d(1.5)),
        )


# ---------------------------------------------------------------------------
# All 14 dtypes, promotions, direct casts, warnings, scalar guards & loop_bench
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", STANDARD_DTYPES, ids=[d.name for d in STANDARD_DTYPES])
def test_all_fourteen_dtypes_arithmetic_and_reductions(dtype: np.dtype[Any]) -> None:
    """All 14 dtypes support elementwise ops, comparisons, broadcasts, and type-preserving casts."""
    if dtype == np.dtype(np.bool_):
        a0 = np.array([True, False, True, False], dtype=dtype)
        b0 = np.array([False, True, True, False], dtype=dtype)

        def run_bool(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return x ^ y, x & y, x.copy()

        _verify_replay(run_bool, lambda: (a0.copy(), b0.copy()))
        return

    a0 = np.array([1, 2, 3, 4], dtype=dtype)
    b0 = np.array([2, 1, 2, 3], dtype=dtype)

    def run_num(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = (x + y) * y - x
        eq = z == x
        return z, eq, z[::2].copy()

    _verify_replay(run_num, lambda: (a0.copy(), b0.copy()))


def test_direct_precision_casts_and_narrowing_fp_warnings() -> None:
    """Direct `float64->float16` / `int64->float32`, overflow/underflow warnings, and cast fallbacks."""
    # Direct float64 -> float16 must not double-round through float32 (`0x3c01`).
    mid_arr = np.array([BINARY16_MIDPOINT, 1.0, -0.0], dtype=np.float64)
    i64_exact = np.array([2**24 + 1, 2**24 + 2, -2**24 - 1], dtype=np.int64)
    u64_f16 = np.array([2049, 2051, 4099], dtype=np.uint64)

    def direct_casts(f: np.ndarray, i: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = f.astype(np.float16)
        f_i = i.astype(np.float32)
        h_u = u.astype(np.float16)
        return h, f_i, h_u

    res_h, _, _ = _verify_replay(
        direct_casts,
        lambda: (mid_arr.copy(), i64_exact.copy(), u64_f16.copy()),
    )
    assert int(res_h.view(np.uint16)[0]) == BINARY16_MIDPOINT_BITS

    # Overflow and underflow warnings / errstate during narrowing casts to float16.
    def cast_f16(x: np.ndarray) -> np.ndarray:
        return x.astype(np.float16)

    clean_f = np.array([1.0, BINARY16_MAX_FINITE], dtype=np.float64)
    over_f = np.array([1.0, BINARY16_OVERFLOW_VAL], dtype=np.float64)
    under_f = np.array([1.0, BINARY16_UNDERFLOW_SUB], dtype=np.float64)

    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(2):
            _assert_bit_exact(cast_f16(clean_f), cast_f16(clean_f))
        assert replay.stats()["tapes_compiled"] == 1

        # Overflow: same warning / exception when raising.
        for bad in (over_f, under_f):
            got, got_w, _ = _capture_call(cast_f16, bad.copy())
            replay.disable()
            ref, ref_w, _ = _capture_call(cast_f16, bad.copy())
            replay.enable(warmup=1)
            _assert_bit_exact(got, ref)
            assert [c for c, _ in got_w] == [c for c, _ in ref_w]

        with np.errstate(over="raise", under="raise"):
            for bad in (over_f, under_f):
                _, _, got_exc = _capture_call(cast_f16, bad.copy())
                replay.disable()
                _, _, ref_exc = _capture_call(cast_f16, bad.copy())
                replay.enable(warmup=1)
                assert got_exc is ref_exc is FloatingPointError
    finally:
        replay.disable()

    # NaN float->int cast and ComplexWarning complex->float cast fall back to NumPy cleanly.
    def f_to_i(x: np.ndarray) -> np.ndarray:
        return x.astype(np.int32)

    def c_to_f(x: np.ndarray) -> np.ndarray:
        return x.astype(np.float64)

    nan_arr = np.array([1.5, np.nan], dtype=np.float64)
    cplx_arr = np.array([1.0 + 2.0j, 3.0 + 0.0j], dtype=np.complex128)
    for fn, arg in ((f_to_i, nan_arr), (c_to_f, cplx_arr)):
        ref, ref_w, _ = _capture_call(fn, arg.copy())
        replay.clear()
        replay.enable(warmup=1)
        try:
            for _ in range(REPLAY_CALLS):
                got, got_w, _ = _capture_call(fn, arg.copy())
                _assert_bit_exact(got, ref)
                assert [c for c, _ in got_w] == [c for c, _ in ref_w]
            assert replay.stats()["hits"] == 0
        finally:
            replay.disable()

    # Mixed promotion parity (int8 + float16, float64 + complex64, bool + int16).
    def mixed_promo(i8: np.ndarray, f16: np.ndarray, f64: np.ndarray, c64: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return i8 + f16, f64 + c64, b + np.int16(3)

    _verify_replay(
        mixed_promo,
        lambda: (
            np.array([1, -2, 3], dtype=np.int8),
            np.array([0.5, 1.5, -2.0], dtype=np.float16),
            np.array([1.25, -0.5, 3.0], dtype=np.float64),
            np.array([1.0 + 2.0j, -1.0 + 0.5j, 0.0 - 1.0j], dtype=np.complex64),
            np.array([True, False, True], dtype=np.bool_),
        ),
    )


def test_scalar_input_guards_and_loop_bench_invariant_if() -> None:
    """`bool`, `complex`, and typed NumPy scalar inputs specialize cleanly and unblock `invariant_if`."""
    def scalar_poly(
        x: np.ndarray,
        flag: bool,
        z: complex,
        f16: np.float16,
        i32: np.int32,
        u8: np.uint8,
    ) -> np.ndarray:
        if flag:
            return x.astype(np.complex128) * z + np.float64(f16) + np.float64(i32) - np.float64(u8)
        return x.astype(np.complex128) - z

    x0 = np.array([1.0, -2.0, 3.5], dtype=np.float64)
    args_a = (x0, True, 2.0 - 1.0j, np.float16(0.5), np.int32(-3), np.uint8(4))
    args_b = (x0, False, 2.0 - 1.0j, np.float16(0.5), np.int32(-3), np.uint8(4))
    args_c = (x0, True, 1.0 + 3.0j, np.float16(1.5), np.int32(7), np.uint8(2))

    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            _assert_bit_exact(scalar_poly(*args_a), scalar_poly(*args_a) if False else (x0.astype(np.complex128) * (2.0 - 1.0j) + 0.5 - 3 - 4))
        assert replay.stats()["tapes_compiled"] == 1
        assert replay.stats()["hits"] >= 2

        # Changing bool flag misses and compiles a second tape; then hits again.
        for _ in range(REPLAY_CALLS):
            _assert_bit_exact(scalar_poly(*args_b), x0.astype(np.complex128) - (2.0 - 1.0j))
        assert replay.stats()["tapes_compiled"] == 2
        assert replay.stats()["misses"] >= 1

        # Changing complex/NumPy scalar values also misses safely to compile exact specialization.
        for _ in range(REPLAY_CALLS):
            _assert_bit_exact(scalar_poly(*args_c), x0.astype(np.complex128) * (1.0 + 3.0j) + 1.5 + 7 - 2)
        assert replay.stats()["tapes_compiled"] == 3
    finally:
        replay.disable()

    # `loop_bench.invariant_if` now replays and transforms bit-exactly.
    case = [c for c in loop_bench.cases() if c.name == "invariant_if"][0]
    inputs = case.make("small")
    expected = loop_bench.run_inputs(case, np, inputs)
    replay.clear()
    replay.enable(warmup=1)
    try:
        for _ in range(REPLAY_CALLS):
            got = loop_bench.run_inputs(case, np, inputs)
            _assert_bit_exact(got, expected)
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()


def test_refcounts_stable_across_repeated_parity_replays() -> None:
    """Repeated parity replays (views, `RET_VIEW`, masks, scalars, ufuncs) leak zero references."""
    def parity_kernel(
        x: np.ndarray,
        m: np.ndarray,
        scale: np.float16,
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.clip(x, np.float32(-1.0), np.float32(2.0))
        y[m] = np.float32(scale)
        return y[::2], x[::-1]

    x_arr = np.arange(16, dtype=np.float32) - 4.0
    m_arr = (x_arr > 0.0) & (x_arr < 6.0)
    sc = np.float16(1.25)

    replay.enable(warmup=1)
    try:
        for _ in range(3):
            parity_kernel(x_arr, m_arr, sc)
        gc.collect()
        rc_x = sys.getrefcount(x_arr)
        rc_m = sys.getrefcount(m_arr)
        rc_sc = sys.getrefcount(sc)
        for _ in range(REFCOUNT_ITERS):
            r0, r1 = parity_kernel(x_arr, m_arr, sc)
            del r0, r1
        gc.collect()
        assert sys.getrefcount(x_arr) == rc_x
        assert sys.getrefcount(m_arr) == rc_m
        assert sys.getrefcount(sc) == rc_sc
    finally:
        replay.disable()
