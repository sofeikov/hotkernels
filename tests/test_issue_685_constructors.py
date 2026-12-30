"""Regression tests for GitHub issue #685 constructor and in-place write bugs.

Covers:
- Bug 2: In-place operators on large `Constant`, `Arange`, and `Bitmask` arrays
  with live `reshape`/`ravel`/`broadcast_to` views, list RHS, `@=`, and
  `np.asarray` view aliasing.
- Bug 7: `np.arange` negative steps on unsigned dtypes, full dtype resolution
  matching NumPy across scalar types, and exact length with mixed float or
  large integer scalar arguments.
- Bug 9: `np.full` / `np.full_like` casting, warnings (emitted once at
  creation), exceptions, empty shapes, `-0.0`, and NaN payloads.
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as real_np
import pytest

import hotkernels.lazy as lazy
from hotkernels.lazy import array as lazy_array
from hotkernels.lazy import compressed, fuse, namespace

# Logical element count above `SYMBOLIC_MIN_BYTES` (32,768 bytes) for float64/int64 arrays.
LARGE_N = 50_000
# 2D matrix shape matching `LARGE_N` elements.
SHAPE_2D = (100, 500)
# Square matrix side length for `@=` tests (`100 * 100 * 8 = 80,000 >= 32,768`).
MAT_SIDE = 100
# `at_once_below` threshold matching typical default configuration.
AT_ONCE_LIMIT = 64
# Non-canonical quiet NaN payload used to verify bit preservation.
NAN_PAYLOAD_BITS = real_np.uint64(0x7FF8000000001234)
# Sign bit pattern of IEEE-754 float64 `-0.0`.
NEG_ZERO_F64_BITS = 0x8000000000000000


def _value(obj: Any) -> Any:
    """Return the scalar or array value from a `LazyArray` or bare NumPy object.

    Args:
        obj: A `LazyArray`, `np.ndarray`, or NumPy scalar.

    Returns:
        The underlying value after calling `.gather()` when present.
    """
    return obj.gather() if hasattr(obj, "gather") else obj


@pytest.fixture()
def lazy_np():
    """Enable symbolic and bitmask lazy execution for one test and restore state.

    Yields:
        The `get_lazy()` stand-in module.
    """
    fuse.enable(symbolic=True, bitmasks=True)
    try:
        yield lazy.get_lazy()
    finally:
        lazy_array.bare_arrays(False)
        lazy_array.at_once_below(0)
        fuse.disable()


# ---------------------------------------------------------------------------
# Bug 2: In-place operators with live views, list RHS, and `@=`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("maker_name,expected_sum", [
    ("zeros", 150_000.0),
    ("ones", 200_000.0),
    ("full", 250_000.0),
])
def test_bug2_constant_reshape_base_and_view_writes(lazy_np, maker_name: str, expected_sum: float) -> None:
    """Verify base and reshape-view in-place writes stay coherent on `Constant` arrays.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        maker_name: Name of the constant constructor (`zeros`, `ones`, or `full`).
        expected_sum: Expected sum after adding `3` to all `LARGE_N` elements.
    """
    def make() -> Any:
        """Construct the test constant array."""
        if maker_name == "full":
            return lazy_np.full(LARGE_N, 2.0)
        return getattr(lazy_np, maker_name)(LARGE_N)

    theta = make()
    assert theta._node.rep == compressed.RepKind.SYMBOLIC
    view = theta.reshape(*SHAPE_2D)
    theta += 3
    assert float(_value(view.sum())) == expected_sum
    assert float(_value(theta.sum())) == expected_sum

    theta2 = make()
    view2 = theta2.reshape(*SHAPE_2D)
    view2 += 3
    assert float(_value(view2.sum())) == expected_sum
    assert float(_value(theta2.sum())) == expected_sum


def test_bug2_constant_ravel_and_broadcast_aliasing(lazy_np) -> None:
    """Verify `ravel()`, `np.asarray(view)`, and `broadcast_to` alias properly across writes.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    theta = lazy_np.zeros(SHAPE_2D)
    flat = theta.ravel()
    theta += 3
    assert float(_value(flat.sum())) == 150_000.0
    assert float(_value(theta.sum())) == 150_000.0

    # `np.asarray(view)` before writing through `theta` must expose the shared buffer.
    theta_res = lazy_np.zeros(LARGE_N)
    view_res = theta_res.reshape(*SHAPE_2D)
    view_np = real_np.asarray(view_res)
    theta_res += 3
    assert float(view_np.sum()) == 150_000.0
    assert float(_value(view_res.sum())) == 150_000.0

    theta_bc = lazy_np.zeros(LARGE_N)
    bc_view = lazy_np.broadcast_to(theta_bc, (2, LARGE_N))
    bc_np = real_np.asarray(bc_view)
    theta_bc += 3
    assert float(bc_np.sum()) == 300_000.0
    assert float(_value(bc_view.sum())) == 300_000.0


def test_bug2_constant_at_once_below_and_short_rows(lazy_np) -> None:
    """Verify `Constant` writes with `at_once_below` active, including short rows.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    lazy_array.at_once_below(AT_ONCE_LIMIT)
    theta = lazy_np.zeros(LARGE_N)
    view = theta.reshape(*SHAPE_2D)
    pending_reader = view + 1.0
    theta += 3
    assert float(_value(pending_reader.sum())) == float(LARGE_N)
    assert float(_value(view.sum())) == 150_000.0
    view += 2
    assert float(_value(theta.sum())) == 250_000.0

    mat = lazy_np.zeros((10_000, 8))
    cols = mat[:, :2]
    cols += lazy_np.ones((10_000, 2))
    assert float(_value(mat.sum())) == 20_000.0
    assert float(_value(cols.sum())) == 20_000.0


def test_bug2_arange_views_and_list_rhs(lazy_np) -> None:
    """Verify in-place writes on `Arange` with reshape/ravel views and a Python list RHS.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    expected_add3 = int((real_np.arange(LARGE_N) + 3).sum())

    arr = lazy_np.arange(LARGE_N)
    assert arr._node.rep == compressed.RepKind.SYMBOLIC
    view = arr.reshape(*SHAPE_2D)
    view_np = real_np.asarray(view)
    arr += 3
    assert int(_value(view.sum())) == expected_add3
    assert int(_value(arr.sum())) == expected_add3
    assert int(view_np.sum()) == expected_add3

    arr_flat = lazy_np.arange(LARGE_N)
    flat = arr_flat.ravel()
    arr_flat += 3
    assert int(_value(flat.sum())) == expected_add3

    arr_view_write = lazy_np.arange(LARGE_N)
    view_write = arr_view_write.reshape(*SHAPE_2D)
    view_write += 3
    assert int(_value(arr_view_write.sum())) == expected_add3

    arr_list = lazy_np.arange(LARGE_N)
    arr_list += [1] * LARGE_N
    expected_list = real_np.arange(LARGE_N) + 1
    assert real_np.array_equal(arr_list.gather(), expected_list)


def test_bug2_bitmask_reshape_ravel_and_aliasing(lazy_np) -> None:
    """Verify in-place bitwise ops on computed `Bitmask` arrays with live views.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    rng = real_np.random.default_rng(0)
    x_raw = rng.standard_normal(LARGE_N)
    y_raw = rng.standard_normal(LARGE_N)
    x = lazy_np.asarray(x_raw)
    y = lazy_np.asarray(y_raw)

    for op_name, expected_mask in [
        ("ior", (x_raw > 0) | (y_raw > 0)),
        ("iand", (x_raw > 0) & (y_raw > 0)),
        ("ixor", (x_raw > 0) ^ (y_raw > 0)),
    ]:
        mask = x > 0
        other = y > 0
        # Evaluate `(mask & other).sum()` so `mask` settles as `RepKind.BITMASK`.
        _ = (mask & other).sum().gather()
        assert mask._node.rep == compressed.RepKind.BITMASK
        mv = mask.reshape(*SHAPE_2D)
        mv_np = real_np.asarray(mv)
        getattr(mask, f"__{op_name}__")(other)
        expected_sum = int(expected_mask.sum())
        assert int(_value(mask.sum())) == expected_sum
        assert int(_value(mv.sum())) == expected_sum
        assert int(mv_np.sum()) == expected_sum

    # View write and `ravel()` on a `Bitmask`.
    mask_v = x > 0
    other_v = y > 0
    _ = (mask_v & other_v).sum().gather()
    assert mask_v._node.rep == compressed.RepKind.BITMASK
    mv_v = mask_v.reshape(*SHAPE_2D)
    mv_v |= other_v.reshape(*SHAPE_2D)
    expected_or = int(((x_raw > 0) | (y_raw > 0)).sum())
    assert int(_value(mask_v.sum())) == expected_or
    assert int(_value(mv_v.sum())) == expected_or

    x2 = lazy_np.asarray(x_raw.reshape(*SHAPE_2D))
    y2 = lazy_np.asarray(y_raw.reshape(*SHAPE_2D))
    m2 = x2 > 0
    n2 = y2 > 0
    _ = (m2 & n2).sum().gather()
    assert m2._node.rep == compressed.RepKind.BITMASK
    m2_flat = m2.ravel()
    m2 |= n2
    assert int(_value(m2_flat.sum())) == expected_or
    assert int(_value(m2.sum())) == expected_or


def test_bug2_constant_imatmul_dense_and_compressed(lazy_np) -> None:
    """Verify `np.ones((n, n)) @= rhs` works for dense, `Constant`, `Broadcast`, and `Arange` RHS.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    dense = real_np.arange(MAT_SIDE * MAT_SIDE, dtype=real_np.float64).reshape(MAT_SIDE, MAT_SIDE)
    expected_dense = real_np.ones((MAT_SIDE, MAT_SIDE)) @ dense
    expected_ones = real_np.ones((MAT_SIDE, MAT_SIDE)) @ real_np.ones((MAT_SIDE, MAT_SIDE))

    a = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    a_view = a.reshape(MAT_SIDE * MAT_SIDE)
    a @= dense
    assert real_np.array_equal(a.gather(), expected_dense)
    assert float(_value(a_view.sum())) == float(expected_dense.sum())

    b = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    b_view = b.reshape(MAT_SIDE * MAT_SIDE)
    b @= lazy_np.ones((MAT_SIDE, MAT_SIDE))
    assert real_np.array_equal(b.gather(), expected_ones)
    assert float(_value(b_view.sum())) == float(expected_ones.sum())

    c = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    c @= lazy_np.broadcast_to(lazy_np.ones((1, MAT_SIDE)), (MAT_SIDE, MAT_SIDE))
    assert real_np.array_equal(c.gather(), expected_ones)

    d = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    d @= lazy_np.arange(MAT_SIDE * MAT_SIDE, dtype=real_np.float64).reshape(MAT_SIDE, MAT_SIDE)
    assert real_np.array_equal(d.gather(), expected_dense)


def test_bug2_repeat_dict_rle_reshape_inplace(lazy_np) -> None:
    """Verify in-place writes on `Repeat`, `Dictionary`, and `RLE` arrays with reshape views.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    rep_src = real_np.arange(100, dtype=real_np.float64)
    rep = lazy_array.wrap_compressed(compressed.Repeat(rep_src, 500, None, (LARGE_N,)), "repeat")
    rep_view = rep.reshape(*SHAPE_2D)
    rep += 1.0
    exp_rep = float((real_np.repeat(rep_src, 500) + 1.0).sum())
    assert float(_value(rep_view.sum())) == exp_rep
    assert float(_value(rep.sum())) == exp_rep

    dict_raw = real_np.tile(real_np.arange(10, dtype=real_np.int64), 5_000)
    d = lazy.encode_dictionary(dict_raw)
    dv = d.reshape(*SHAPE_2D)
    d += 2
    assert int(_value(dv.sum())) == int((dict_raw + 2).sum())

    rle_raw = real_np.repeat(real_np.arange(10, dtype=real_np.int64), 5_000)
    r = lazy.encode_rle(rle_raw)
    rv = r.reshape(*SHAPE_2D)
    r += 2
    assert int(_value(rv.sum())) == int((rle_raw + 2).sum())


# ---------------------------------------------------------------------------
# Bug 7: `np.arange` negative unsigned step, dtype resolution, mixed floats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [real_np.uint8, real_np.uint16, real_np.uint32, real_np.uint64])
def test_bug7a_arange_unsigned_negative_step(lazy_np, dtype: Any) -> None:
    """Verify `Arange` accepts negative integer steps on all unsigned integer dtypes.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        dtype: Unsigned integer scalar type to test.
    """
    desc = compressed.Arange(200, 0, -1, (200,), real_np.dtype(dtype))
    assert type(desc.step_val) is int
    assert desc.step_val == -1
    assert real_np.array_equal(desc.materialize(), real_np.arange(200, 0, -1, dtype=dtype))

    if dtype in (real_np.uint32, real_np.uint64):
        lazy_arr = lazy_np.arange(LARGE_N, 0, -1, dtype=dtype)
        expected = real_np.arange(LARGE_N, 0, -1, dtype=dtype)
        assert lazy_arr._node.rep == compressed.RepKind.SYMBOLIC
        assert lazy_arr.dtype == expected.dtype
        assert real_np.array_equal(lazy_arr.gather(), expected)


def test_bug7b_arange_dtype_resolution_matrix(lazy_np) -> None:
    """Verify symbolic `np.arange` matches NumPy's dtype across all 1/2/3-arg scalar combinations.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    starts = {
        "int": 0,
        "float": 0.0,
        "i8": real_np.int8(0),
        "i16": real_np.int16(0),
        "i32": real_np.int32(0),
        "i64": real_np.int64(0),
        "u8": real_np.uint8(0),
        "u16": real_np.uint16(0),
        "u32": real_np.uint32(0),
        "u64": real_np.uint64(0),
        "f16": real_np.float16(0.0),
        "f32": real_np.float32(0.0),
        "f64": real_np.float64(0.0),
    }
    stops = {k: type(v)(5) for k, v in starts.items()}
    steps = {k: type(v)(1) for k, v in starts.items()}
    keys = list(starts)

    # Save and temporarily lower `SYMBOLIC_MIN_BYTES` so every combination exercises the symbolic path.
    old_min = namespace._symbolic_min_bytes
    namespace.set_symbolic(True, min_bytes=0)
    try:
        for k1 in keys:
            expected = real_np.arange(stops[k1])
            got = lazy_np.arange(stops[k1])
            assert got.dtype == expected.dtype, f"1-arg ({k1}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape

        for k1, k2 in itertools.product(keys, repeat=2):
            expected = real_np.arange(starts[k1], stops[k2])
            got = lazy_np.arange(starts[k1], stops[k2])
            assert got.dtype == expected.dtype, f"2-arg ({k1}, {k2}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape

        for k1, k2, k3 in itertools.product(keys, repeat=3):
            expected = real_np.arange(starts[k1], stops[k2], steps[k3])
            got = lazy_np.arange(starts[k1], stops[k2], steps[k3])
            assert got.dtype == expected.dtype, f"3-arg ({k1}, {k2}, {k3}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape
    finally:
        namespace.set_symbolic(True, min_bytes=old_min)

    # Explicit checks for the issue #685 examples.
    for args in [
        (real_np.uint64(LARGE_N),),
        (real_np.uint64(0), real_np.uint64(LARGE_N), real_np.uint64(1)),
        (real_np.int8(10),),
        (real_np.uint32(10),),
        (real_np.float32(10),),
    ]:
        expected = real_np.arange(*args)
        got = lazy_np.arange(*args)
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert real_np.array_equal(_value(got), expected)

    # Negative step with uint64 endpoint and no dtype matches NumPy's ValueError.
    with pytest.raises(ValueError, match="Maximum allowed size exceeded"):
        lazy_np.arange(real_np.uint64(10), real_np.uint64(0), -1)


def test_bug7c_arange_mixed_float_and_large_int_lengths(lazy_np) -> None:
    """Verify `np.arange` computes exact lengths with narrower floats and large integers.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    cases = [
        (0, 35_000.0, real_np.float32(0.7), real_np.float64),
        (real_np.float32(0.0), real_np.float32(35_000.0), real_np.float32(0.7), real_np.float64),
        (0, 35_000, real_np.float32(0.7), real_np.float64),
        (0, 35_000.0, real_np.longdouble(0.7), real_np.float64),
        (real_np.uint64(1 << 60), real_np.uint64((1 << 60) + LARGE_N), 1, real_np.float64),
    ]
    for start, stop, step, dtype in cases:
        expected = real_np.arange(start, stop, step, dtype=dtype)
        got = lazy_np.arange(start, stop, step, dtype=dtype)
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        assert real_np.array_equal(got.gather(), expected)

    # Exact float64 arguments still stay symbolic.
    sym = lazy_np.arange(0, 35_000.0, 0.7, dtype=real_np.float64)
    exp = real_np.arange(0, 35_000.0, 0.7, dtype=real_np.float64)
    assert sym._node.rep == compressed.RepKind.SYMBOLIC
    assert sym.shape == exp.shape
    assert real_np.array_equal(sym.gather(), exp)


# ---------------------------------------------------------------------------
# Bug 9: `np.full` / `np.full_like` casting, warnings, and exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fill_value,dtype,expect_warning", [
    (real_np.nan, real_np.int64, True),
    (real_np.inf, real_np.int64, True),
    (-real_np.inf, real_np.int64, True),
    (real_np.nan, real_np.uint8, True),
    (300.7, real_np.uint8, False),
    (1e50, real_np.float32, True),
])
def test_bug9_full_casting_and_single_warning(
    lazy_np, fill_value: Any, dtype: Any, expect_warning: bool,
) -> None:
    """Verify `np.full` matches NumPy values and emits any cast warning once at creation.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        fill_value: Scalar fill value passed to `np.full`.
        dtype: Target NumPy dtype.
        expect_warning: Whether NumPy emits a `RuntimeWarning` for this cast.
    """
    with warnings.catch_warnings(record=True) as ref_warnings:
        warnings.simplefilter("always")
        expected = real_np.full(LARGE_N, fill_value, dtype=dtype)

    with warnings.catch_warnings(record=True) as create_warnings:
        warnings.simplefilter("always")
        got = lazy_np.full(LARGE_N, fill_value, dtype=dtype)

    assert got._node.rep == compressed.RepKind.SYMBOLIC
    assert len(create_warnings) == len(ref_warnings)
    if expect_warning:
        assert len(create_warnings) == 1
        assert create_warnings[0].category is RuntimeWarning

    # `with_shape` and materialization must not emit duplicate warnings.
    with warnings.catch_warnings(record=True) as mat_warnings:
        warnings.simplefilter("always")
        reshaped = got._node.value.with_shape(SHAPE_2D)
        assert reshaped.dtype == real_np.dtype(dtype)
        materialized = got.gather()

    assert not mat_warnings
    assert materialized.dtype == expected.dtype
    assert real_np.array_equal(materialized, expected)


def test_bug9_full_like_nan_int64_and_overflow_errors(lazy_np) -> None:
    """Verify `np.full_like(int64, nan)` warns once and integer overflows raise `OverflowError`.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    base = lazy_np.zeros(LARGE_N, dtype=real_np.int64)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        got = lazy_np.full_like(base, real_np.nan)
    assert got._node.rep == compressed.RepKind.SYMBOLIC
    assert got.dtype == real_np.dtype(real_np.int64)
    assert len(ws) == 1 and ws[0].category is RuntimeWarning

    with warnings.catch_warnings(record=True) as mat_ws:
        warnings.simplefilter("always")
        materialized = got.gather()
    assert not mat_ws
    assert real_np.array_equal(materialized, real_np.zeros(LARGE_N, dtype=real_np.int64))

    for bad_fill in (300, -1):
        with pytest.raises(OverflowError):
            lazy_np.full(LARGE_N, bad_fill, dtype=real_np.uint8)
        with pytest.raises(OverflowError):
            compressed.Constant(bad_fill, (0,), real_np.dtype(real_np.uint8))

    # Empty `Constant` with nan/inf into int64 must not warn (matches NumPy).
    for non_finite in (real_np.nan, real_np.inf):
        with warnings.catch_warnings(record=True) as empty_ws:
            warnings.simplefilter("always")
            empty = compressed.Constant(non_finite, (0,), real_np.dtype(real_np.int64))
        assert not empty_ws
        assert empty.materialize().shape == (0,)


def test_bug9_full_preserves_neg_zero_and_nan_payload(lazy_np) -> None:
    """Verify `Constant` preserves IEEE-754 `-0.0` and quiet NaN payload bits.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    neg_zero = lazy_np.full(LARGE_N, -0.0, dtype=real_np.float64)
    assert neg_zero._node.rep == compressed.RepKind.SYMBOLIC
    neg_bits = neg_zero.gather().view(real_np.uint64)
    assert real_np.all(neg_bits == NEG_ZERO_F64_BITS)

    payload_nan = real_np.frombuffer(NAN_PAYLOAD_BITS.tobytes(), dtype=real_np.float64)[0]
    nan_arr = lazy_np.full(LARGE_N, payload_nan, dtype=real_np.float64)
    assert nan_arr._node.rep == compressed.RepKind.SYMBOLIC
    nan_bits = nan_arr.gather().view(real_np.uint64)
    assert real_np.all(nan_bits == NAN_PAYLOAD_BITS)
