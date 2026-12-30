"""Regression tests for GitHub issue #678: dtype metadata, 1-D nonzero views, and broadcast write warnings.

Covers the `hook_index.c`, `hook_method.c`, `hook_slot.c`, `hook_loop.c`,
`hook_ufunc.c`, and `reduce_axis.c` fixes for issue #678:

1. Bug 1: Preserving `dtype.metadata` across masking (`x[mask]`, `np.compress`,
   `np.extract`), indexing (`x[idx]`, `np.take`), axis reductions (`sum`,
   `mean`, `var`, `std` along an axis and with `keepdims=True`), `cumsum`,
   `accumulate`, `reduceat`, `any(axis=...)`, `round`, and small elementwise
   ufuncs (`a + b`, `np.sin`, unary ops, binary mixed-metadata ops, temporary
   elision, and `out=`).
2. Bug 7: 1-D `np.nonzero(mask)`, `np.where(mask)`, and `np.flatnonzero(mask)`
   returning views (`flags.owndata is False`, `.base` is a `(count, 1)` owning
   `ndarray`, matching shape, strides, flags, and `.resize()` error) without
   leaking references.
3. Bug 8: In-place writes into `np.broadcast_arrays` views (`NPY_ARRAY_WARN_ON_WRITE`)
   emitting NumPy's `DeprecationWarning` on the first write, clearing the flag
   so the second write does not warn, and raising without mutating when
   `DeprecationWarning` is turned into an error.
"""
from __future__ import annotations

import gc
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import hotkernels

# Sample HDF5-style enum metadata matching the issue #678 Bug 1 reproducer.
ENUM_METADATA: dict[str, Any] = {"enum": {"RED": 0, "GREEN": 1, "BLUE": 2}}
# Distinct secondary metadata dictionary used to verify binary ufunc precedence.
ALT_METADATA: dict[str, Any] = {"unit": "kelvin"}
# Small array length exercising stack-scratch paths (compress_small, nonzero_small, ufunc lane).
SMALL_N = 16
# Medium array length above HK_STACK_SCRATCH_BYTES (2048 B) and below LANE_MAX_ELEMENTS (16384).
MEDIUM_N = 1200
# Large array length exercising multi-block selection and non-lane ufunc paths.
LARGE_N = 40_000
# Length for broadcast_arrays warning reproducers matching issue #678 Bug 8.
BROADCAST_N = 300
# Narrow column count exercising sort_rows in hook_method.c / sort_rows.c.
SORT_ROWS_COLS = 8
# Iterations used in reference-count stability checks.
REFCOUNT_ITERS = 500
# Maximum allowed refcount drift after GC (0 means exact stability).
MAX_REFCOUNT_DRIFT = 0
# Deterministic RNG seed for reproducible test inputs.
SEED = 678


@pytest.fixture
def hk_installed() -> Iterator[None]:
    """Install default hotkernels for the duration of a test and restore prior state.

    Yields:
        None after ensuring hotkernels is installed.
    """
    was_installed = hotkernels.enabled()
    hotkernels.install()
    try:
        yield
    finally:
        if not was_installed:
            hotkernels.uninstall()


def _compare_plain_vs_hk(fn: Callable[[], Any]) -> tuple[Any, Any]:
    """Run `fn` once with plain NumPy and once with hotkernels installed.

    Args:
        fn: Zero-argument callable returning the array or object to compare.

    Returns:
        A `(plain_result, hk_result)` tuple.
    """
    was_installed = hotkernels.enabled()
    if was_installed:
        hotkernels.uninstall()
    try:
        plain = fn()
        hotkernels.install()
        hk = fn()
    finally:
        if was_installed:
            hotkernels.install()
        else:
            hotkernels.uninstall()
    return plain, hk


# ------------------------------------------------------------------ Bug 1


@pytest.mark.parametrize("dtype_str", ["f8", "f4", "i8", "i4", "u1", "i1", "bool", "i2", "u2"])
@pytest.mark.parametrize("size", [SMALL_N, MEDIUM_N, LARGE_N])
def test_bug1_mask_compress_preserves_metadata(dtype_str: str, size: int) -> None:
    """Verify `x[mask]`, `np.compress`, and `np.extract` preserve dtype metadata.

    Args:
        dtype_str: Short NumPy dtype code served by `hk_try_compress`.
        size: Element count spanning stack-small, sparse, and multi-block paths.
    """
    dt = np.dtype(dtype_str, metadata=ENUM_METADATA)
    rng = np.random.default_rng(SEED)
    if dtype_str == "bool":
        x = (rng.integers(0, 2, size=size) == 1).astype(dt)
    else:
        x = rng.integers(0, 4, size=size).astype(dt)
    sparse_mask = (np.arange(size) % 20) == 0
    dense_mask = (np.arange(size) % 2) == 0

    for mask in (sparse_mask, dense_mask):
        for fn in (
            lambda m=mask: x[m],
            lambda m=mask: np.compress(m, x),
            lambda m=mask: np.extract(m, x),
        ):
            plain, hk = _compare_plain_vs_hk(fn)
            assert hk.dtype.metadata == plain.dtype.metadata == ENUM_METADATA
            assert np.array_equal(hk, plain)


def test_bug1_issue_678_enum_repro(hk_installed: None) -> None:
    """Run the exact HDF5 enum masking reproducer from issue #678 Bug 1.

    Args:
        hk_installed: Fixture ensuring hotkernels is installed.
    """
    colour = np.array([0, 1, 1, 2], dtype=np.dtype("i4", metadata=ENUM_METADATA))
    filtered = colour[colour > 0]
    assert filtered.dtype.metadata == ENUM_METADATA
    assert np.array_equal(filtered, np.array([1, 1, 2], dtype=np.int32))


@pytest.mark.parametrize("dtype_str", ["f8", "f4"])
@pytest.mark.parametrize("op_name", ["sum", "mean", "var", "std"])
@pytest.mark.parametrize("axis,keepdims", [(0, False), (1, False), (0, True), (1, True), (None, True)])
def test_bug1_axis_reductions_preserve_metadata(
    dtype_str: str, op_name: str, axis: int | None, keepdims: bool
) -> None:
    """Verify `sum`, `mean`, `var`, and `std` along axes preserve dtype metadata.

    Args:
        dtype_str: Floating dtype code (`f8` or `f4`).
        op_name: Reduction method/function name.
        axis: Reduction axis or None.
        keepdims: Whether reduced dimensions are kept.
    """
    dt = np.dtype(dtype_str, metadata=ENUM_METADATA)
    x = np.arange(1, 25, dtype=dt).reshape(4, 6)

    plain_m, hk_m = _compare_plain_vs_hk(lambda: getattr(x, op_name)(axis=axis, keepdims=keepdims))
    assert hk_m.dtype.metadata == plain_m.dtype.metadata == ENUM_METADATA
    assert np.array_equal(hk_m, plain_m)

    plain_f, hk_f = _compare_plain_vs_hk(lambda: getattr(np, op_name)(x, axis=axis, keepdims=keepdims))
    assert hk_f.dtype.metadata == plain_f.dtype.metadata == ENUM_METADATA
    assert np.array_equal(hk_f, plain_f)


def test_bug1_method_hooks_preserve_metadata() -> None:
    """Verify method hooks (`cumsum`, `accumulate`, `reduceat`, `any`, `round`, `take`) match NumPy metadata."""
    dt_f8 = np.dtype("f8", metadata=ENUM_METADATA)
    dt_i8 = np.dtype("i8", metadata=ENUM_METADATA)
    dt_bool = np.dtype("bool", metadata=ENUM_METADATA)
    x_f8 = np.arange(1.0, 25.0, dtype=dt_f8).reshape(4, 6)
    x_f8_1d = np.arange(1.0, 17.0, dtype=dt_f8)
    x_i8 = np.arange(1, 17, dtype=dt_i8)
    mask_2d = (np.arange(24).reshape(4, 6) % 3 == 0).astype(dt_bool)
    idx = np.array([0, 3, 10], dtype=np.intp)

    callables: list[Callable[[], np.ndarray]] = [
        lambda: x_i8.cumsum(),
        lambda: x_f8.cumsum(axis=0),
        lambda: mask_2d.cumsum(),
        lambda: np.maximum.accumulate(x_i8),
        lambda: np.maximum.accumulate(x_f8_1d),
        lambda: np.fmax.accumulate(x_f8_1d),
        lambda: np.maximum.accumulate(x_f8, axis=0),
        lambda: np.fmax.accumulate(x_f8, axis=0),
        lambda: np.fmax.reduceat(x_f8_1d, idx),
        lambda: np.add.reduceat(x_f8_1d, idx),
        lambda: mask_2d.any(axis=1),
        lambda: mask_2d.any(axis=0),
        lambda: x_f8.round(1),
        lambda: x_f8[np.array([0, 2], dtype=np.intp)],
        lambda: np.take(x_f8, np.array([0, 2], dtype=np.intp), axis=0),
    ]
    for fn in callables:
        plain, hk = _compare_plain_vs_hk(fn)
        assert hk.dtype.metadata == plain.dtype.metadata
        assert np.array_equal(hk, plain)


def test_bug1_ufunc_lane_metadata_rules() -> None:
    """Verify small elementwise ufunc calls match NumPy's metadata rules in all combinations."""
    dt1 = np.dtype("f8", metadata=ENUM_METADATA)
    dt2 = np.dtype("f8", metadata=ALT_METADATA)
    dt_i4 = np.dtype("i4", metadata=ENUM_METADATA)
    dt_b = np.dtype("bool", metadata=ENUM_METADATA)

    a1 = np.arange(1.0, SMALL_N + 1.0, dtype=dt1)
    a2 = np.arange(2.0, SMALL_N + 2.0, dtype=dt2)
    a0 = np.arange(3.0, SMALL_N + 3.0, dtype=np.float64)
    i1 = np.arange(1, SMALL_N + 1, dtype=dt_i4)
    i0 = np.arange(2, SMALL_N + 2, dtype=np.int32)
    b1 = (np.arange(SMALL_N) % 2 == 0).astype(dt_b)

    cases: list[Callable[[], np.ndarray]] = [
        lambda: a1 + a0,
        lambda: a0 + a1,
        lambda: a1 + a2,
        lambda: a2 + a1,
        lambda: a1 + 1.0,
        lambda: 1.0 + a1,
        lambda: a1 + np.float64(1.0),
        lambda: np.float64(1.0) + a1,
        lambda: i1 + i0,
        lambda: i0 + i1,
        lambda: i1 + 1,
        lambda: 1 + i1,
        lambda: i1 > 0,
        lambda: np.sin(a1),
        lambda: -a1,
        lambda: np.isnan(a1),
        lambda: b1 & b1,
        lambda: ~b1,
        # Compound expressions that would trigger temporary elision on plain arrays.
        lambda: a1 + (a0 + a0),
        lambda: a0 + (a1 + a1),
        lambda: (a1 + a0) * a2,
        # Explicit out= preserves out's own dtype metadata.
        lambda: np.add(a1, a2, out=np.empty(SMALL_N, dtype=np.float64)),
        lambda: np.add(a0, a0, out=np.empty(SMALL_N, dtype=dt1)),
    ]
    for fn in cases:
        plain, hk = _compare_plain_vs_hk(fn)
        assert hk.dtype.metadata == plain.dtype.metadata
        assert np.array_equal(hk, plain)


def test_bug1_metadata_dtype_refcount_stable(hk_installed: None) -> None:
    """Verify preserving metadata via `PyArray_NewFromDescr` does not leak dtype references.

    Args:
        hk_installed: Fixture ensuring hotkernels is installed.
    """
    dt = np.dtype("f8", metadata=ENUM_METADATA)
    x = np.arange(1.0, 25.0, dtype=dt).reshape(4, 6)
    mask = x > 5.0
    def _run_once() -> None:
        """Run one pass of metadata-preserving operations without retaining results."""
        x[mask]
        x.sum(axis=1)
        x.cumsum(axis=0)
        x.round(1)
        _ = x + 1.0

    # Warm up any one-time caches before sampling refcount.
    _run_once()
    gc.collect()
    before = sys.getrefcount(dt)
    for _ in range(REFCOUNT_ITERS):
        _run_once()
    gc.collect()
    after = sys.getrefcount(dt)
    assert after - before <= MAX_REFCOUNT_DRIFT


# ------------------------------------------------------------------ Bug 7


@pytest.mark.parametrize("size", [0, 1, 5, 256, MEDIUM_N, LARGE_N])
@pytest.mark.parametrize("pattern", ["all_false", "all_true", "sparse", "dense"])
def test_bug7_1d_nonzero_and_flatnonzero_return_views(size: int, pattern: str) -> None:
    """Verify 1-D `np.nonzero`, `np.where`, and `np.flatnonzero` return views matching NumPy.

    Args:
        size: Mask length spanning empty, stack-small, sparse-buffer, and dense paths.
        pattern: Boolean density pattern for the mask.
    """
    if pattern == "all_false":
        mask = np.zeros(size, dtype=bool)
    elif pattern == "all_true":
        mask = np.ones(size, dtype=bool)
    elif pattern == "sparse":
        mask = (np.arange(size) % 50) == 0
    else:
        mask = (np.arange(size) % 3) == 0

    for fn in (
        lambda: np.nonzero(mask)[0],
        lambda: np.where(mask)[0],
        lambda: np.flatnonzero(mask),
    ):
        plain, hk = _compare_plain_vs_hk(fn)
        assert np.array_equal(hk, plain)
        assert hk.shape == plain.shape
        assert hk.strides == plain.strides
        assert hk.dtype == plain.dtype
        assert hk.flags.owndata is False
        assert hk.flags.num == plain.flags.num
        assert type(hk.base) is np.ndarray
        assert hk.base.shape == plain.base.shape
        assert hk.base.strides == plain.base.strides
        assert hk.base.dtype == plain.base.dtype
        assert hk.base.flags.owndata is True
        assert hk.base.flags.num == plain.base.flags.num
        with pytest.raises(ValueError, match="does not own its data"):
            hk.resize(hk.size + 1)


def test_bug7_flatnonzero_2d_returns_view() -> None:
    """Verify `np.flatnonzero` on a 2-D C-contiguous mask returns a view matching NumPy."""
    mask = (np.arange(MEDIUM_N).reshape(30, 40) % 7) == 0
    plain, hk = _compare_plain_vs_hk(lambda: np.flatnonzero(mask))
    assert np.array_equal(hk, plain)
    assert hk.flags.owndata is False
    assert type(hk.base) is np.ndarray
    assert hk.base.shape == plain.base.shape
    assert hk.base.strides == plain.base.strides


def test_bug7_nonzero_view_no_refcount_leak(hk_installed: None) -> None:
    """Verify creating 1-D nonzero views and freeing them does not leak base arrays.

    Args:
        hk_installed: Fixture ensuring hotkernels is installed.
    """
    small_mask = (np.arange(SMALL_N) % 2) == 0
    large_mask = (np.arange(MEDIUM_N) % 3) == 0
    # Baseline refcount for a single local ndarray (2 on Python <=3.13, 1 on 3.14+).
    sentinel = np.empty((1, 1), dtype=np.intp)
    single_ref = sys.getrefcount(sentinel)
    for mask in (small_mask, large_mask):
        arr = np.flatnonzero(mask)
        base = arr.base
        assert base is not None
        # Holding `arr` and local `base` gives exactly one extra reference (`arr->base`).
        assert sys.getrefcount(base) == single_ref + 1
        del arr
        # After dropping `arr`, only the local `base` binding remains.
        assert sys.getrefcount(base) == single_ref


# ------------------------------------------------------------------ Bug 8


def _make_broadcast_2d_f64() -> np.ndarray:
    """Create a C-contiguous `(1, BROADCAST_N)` float64 `broadcast_arrays` view with `WARN_ON_WRITE`.

    Returns:
        A writeable `(1, BROADCAST_N)` view whose first write triggers NumPy's `DeprecationWarning`.
    """
    rng = np.random.default_rng(SEED)
    a, _ = np.broadcast_arrays(rng.random(BROADCAST_N), np.ones((1, BROADCAST_N)))
    return a


def _make_broadcast_2d_narrow_f64() -> np.ndarray:
    """Create a narrow `(1, SORT_ROWS_COLS)` float64 `broadcast_arrays` view.

    Returns:
        A writeable `(1, SORT_ROWS_COLS)` view with `WARN_ON_WRITE` set.
    """
    rng = np.random.default_rng(SEED)
    a, _ = np.broadcast_arrays(rng.random(SORT_ROWS_COLS), np.ones((1, SORT_ROWS_COLS)))
    return a


def _make_broadcast_1d_f64() -> np.ndarray:
    """Create a 1-D C-contiguous float64 view inheriting `WARN_ON_WRITE` from `broadcast_arrays`.

    Returns:
        A 1-D writeable view with `WARN_ON_WRITE` set.
    """
    return _make_broadcast_2d_f64()[0]


def _make_broadcast_1d_i64() -> np.ndarray:
    """Create a 1-D C-contiguous int64 view inheriting `WARN_ON_WRITE` from `broadcast_arrays`.

    Returns:
        A 1-D writeable int64 view with `WARN_ON_WRITE` set.
    """
    a, _ = np.broadcast_arrays(np.arange(BROADCAST_N, dtype=np.int64), np.ones((1, BROADCAST_N), dtype=np.int64))
    return a[0]


def _op_maskfill(a: np.ndarray) -> None:
    """Write a scalar through a boolean mask into `a`.

    Args:
        a: Target array.
    """
    a[a < 0.5] = 0.0


def _op_maskscatter(a: np.ndarray) -> None:
    """Write a 1-D value array through a boolean mask into `a`.

    Args:
        a: Target array.
    """
    mask = a < 0.5
    a[mask] = np.zeros(int(mask.sum()), dtype=a.dtype)


def _op_scatter_1d(a: np.ndarray) -> None:
    """Write through an integer index array into 1-D `a`.

    Args:
        a: Target 1-D array.
    """
    a[np.array([0, 1, 2], dtype=np.intp)] = 0.0


def _op_put(a: np.ndarray) -> None:
    """Write into `a` via `ndarray.put`.

    Args:
        a: Target array.
    """
    a.put(np.array([0, 1, 2], dtype=np.intp), 0.0)


def _op_iadd_small(a: np.ndarray) -> None:
    """Add a scalar in place on a small array (ufunc lane path).

    Args:
        a: Target array.
    """
    a += 1.0


def _op_add_out_small(a: np.ndarray) -> None:
    """Call `np.add(..., out=a)` on a small array (ufunc lane path).

    Args:
        a: Target array.
    """
    np.add(a, 1.0, out=a)


def _op_cumsum_i64_out(a: np.ndarray) -> None:
    """Run `np.cumsum(a, out=a)` on a 1-D int64 array.

    Args:
        a: Target 1-D int64 array.
    """
    np.cumsum(a, out=a)


def _op_cumsum_axis0_out(a: np.ndarray) -> None:
    """Run `a.cumsum(axis=0, out=a)` on a 2-D float64 array.

    Args:
        a: Target 2-D float64 array.
    """
    a.cumsum(axis=0, out=a)


def _op_accumulate_axis0_out(a: np.ndarray) -> None:
    """Run `np.add.accumulate(a, axis=0, out=a)` on a 2-D float64 array.

    Args:
        a: Target 2-D float64 array.
    """
    np.add.accumulate(a, axis=0, out=a)


def _op_clip_out(a: np.ndarray) -> None:
    """Run `a.clip(0.0, 0.5, out=a)`.

    Args:
        a: Target array.
    """
    a.clip(0.0, 0.5, out=a)


def _op_sort_rows(a: np.ndarray) -> None:
    """Run `a.sort(axis=1)` on a narrow 2-D float64 array.

    Args:
        a: Target narrow 2-D float64 array.
    """
    a.sort(axis=1)


def _op_sort_stable_1d(a: np.ndarray) -> None:
    """Run `a.sort(kind="stable")` on a 1-D float64 array.

    Args:
        a: Target 1-D float64 array.
    """
    a.sort(kind="stable")


@pytest.mark.parametrize(
    "maker,op",
    [
        (_make_broadcast_2d_f64, _op_maskfill),
        (_make_broadcast_2d_f64, _op_maskscatter),
        (_make_broadcast_1d_f64, _op_scatter_1d),
        (_make_broadcast_2d_f64, _op_put),
        (_make_broadcast_2d_f64, _op_iadd_small),
        (_make_broadcast_2d_f64, _op_add_out_small),
        (_make_broadcast_1d_i64, _op_cumsum_i64_out),
        (_make_broadcast_2d_f64, _op_cumsum_axis0_out),
        (_make_broadcast_2d_f64, _op_accumulate_axis0_out),
        (_make_broadcast_2d_f64, _op_clip_out),
        (_make_broadcast_2d_narrow_f64, _op_sort_rows),
        (_make_broadcast_1d_f64, _op_sort_stable_1d),
    ],
)
def test_bug8_broadcast_arrays_warn_on_write(
    hk_installed: None, maker: Callable[[], np.ndarray], op: Callable[[np.ndarray], None]
) -> None:
    """Verify in-place writes on `broadcast_arrays` views warn once and respect error filters.

    Args:
        hk_installed: Fixture ensuring hotkernels is installed.
        maker: Factory returning a fresh `WARN_ON_WRITE` view.
        op: In-place write operation to test.
    """
    a = maker()
    with warnings.catch_warnings(record=True) as first_warnings:
        warnings.simplefilter("always")
        op(a)
    assert len(first_warnings) == 1
    assert issubclass(first_warnings[0].category, DeprecationWarning)
    assert "broadcast_arrays" in str(first_warnings[0].message)

    # NumPy clears NPY_ARRAY_WARN_ON_WRITE on the first write; the second must not warn.
    with warnings.catch_warnings(record=True) as second_warnings:
        warnings.simplefilter("always")
        op(a)
    assert len(second_warnings) == 0

    # When DeprecationWarning is an error, the write must raise without mutating data.
    b = maker()
    snapshot = b.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning, match="broadcast_arrays"):
            op(b)
    assert np.array_equal(b, snapshot)


def test_bug8_readonly_arrays_still_raise(hk_installed: None) -> None:
    """Verify read-only arrays still raise `ValueError` on in-place hooks.

    Args:
        hk_installed: Fixture ensuring hotkernels is installed.
    """
    a = np.arange(10.0)
    a.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        a[a > 2.0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        a += 1.0
    with pytest.raises(ValueError, match="read-only"):
        a.sort(kind="stable")
