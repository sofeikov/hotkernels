"""Regression tests for Bug 9 of GitHub issue #686 (out-of-range / incompatible assignment).

Verifies that assigning a value that cannot fit the target array's `dtype`
raises NumPy's exact exception on the assignment line (never deferred to a
later `gather()` or reduction), leaves the array unchanged and usable for
subsequent reads and writes, preserves valid casts, and does not disturb
warning deduplication. Covers both `python` and `c` cores, small and large
arrays, plain `get_lazy()` and `fuse.enable()`, views, slices, whole-array
symbolic writes, and pending-index / cached `_assignable` writes.
"""
from __future__ import annotations

import gc
import warnings
from typing import Any, Iterator

import numpy
import pytest

from hotkernels import _core as hotkernels_core
from hotkernels.lazy import array, fuse, get_lazy, graph

# Array sizes below and above `fuse.MIN_ELEMENTS` (32,768) so both dense and symbolic paths run.
SMALL_SIZE = 16
LARGE_SIZE = 50_000
# Cores exercised across all tests in this module.
CORE_MODES = ("python", "c")
# Execution modes: plain `get_lazy()` and `get_lazy()` with `fuse.enable()`.
FUSE_MODES = (False, True)


def _gathered(value: Any) -> Any:
    """Gather a `LazyArray` or return a bare `ndarray` / scalar unchanged.

    Args:
        value: A `LazyArray`, plain `ndarray`, or scalar.

    Returns:
        The underlying NumPy array or scalar.
    """
    return value.gather() if isinstance(value, array.LazyArray) else value


def _same_bits(expected: Any, got: Any) -> bool:
    """Return True when two array-like values match in dtype, shape, and raw bytes.

    Args:
        expected: Reference NumPy array or scalar.
        got: Actual gathered array or scalar.

    Returns:
        True iff dtype, shape, and raw bytes are identical.
    """
    exp_arr = numpy.asarray(expected)
    got_arr = numpy.asarray(got)
    return (
        exp_arr.dtype == got_arr.dtype
        and exp_arr.shape == got_arr.shape
        and exp_arr.tobytes() == got_arr.tobytes()
    )


def _set_core(mode: str) -> Any:
    """Switch the lazy layer to `"python"` or `"c"` and return the previous core.

    Args:
        mode: Either `"python"` or `"c"`.

    Returns:
        The core object active before switching.
    """
    before = array._core
    if graph._pending:
        gc.collect()
    graph._logged.clear()
    array._assignable.clear()
    array.views_stand_alone(False)
    if mode == "c":
        array.use_core(hotkernels_core)
        assert array.core_in_use()
        assert hotkernels_core.VERSION == array.CORE_VERSION
    else:
        array.use_core(None)
        assert not array.core_in_use()
    return before


@pytest.fixture(params=[(core, fused) for core in CORE_MODES for fused in FUSE_MODES],
                ids=[f"{core}-{'fused' if fused else 'plain'}" for core in CORE_MODES for fused in FUSE_MODES])
def lazy_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str, bool]]:
    """Provide `get_lazy()` across all `(core, fused)` combinations.

    Args:
        request: Pytest fixture request carrying `(core_mode, fused_flag)`.

    Yields:
        Tuple `(lazy_numpy, core_mode, fused_flag)`.
    """
    mode, fused = request.param
    before = _set_core(mode)
    fuse._flagged.clear()
    if fused:
        assert fuse.enable()
    else:
        fuse.disable()
    try:
        yield get_lazy(), mode, fused
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array._assignable.clear()
        array.use_core(before)
        if graph._pending:
            gc.collect()


def _numpy_exception(dtype: Any, shape: tuple[int, ...], index: Any, value: Any) -> type[Exception]:
    """Return the exact exception type NumPy raises for `np.zeros(shape, dtype)[index] = value`.

    Args:
        dtype: Target NumPy dtype.
        shape: Target array shape.
        index: Subscript index passed to `__setitem__`.
        value: Value assigned into the slice or element.

    Returns:
        The exception class raised by eager NumPy.
    """
    ref = numpy.zeros(shape, dtype=dtype)
    try:
        ref[index] = value
    except Exception as exc:  # noqa: BLE001 - matching exact NumPy exception class.
        return type(exc)
    raise AssertionError(f"NumPy did not raise for dtype={dtype}, index={index!r}, value={value!r}")


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
def test_bug9_reproducer_overflow_uint8_recovers_cleanly(
    lazy_env: tuple[Any, str, bool], size: int
) -> None:
    """Issue #686 Bug 9 repro: `x[0] = 300` on `uint8` raises on its line and `x` stays usable."""
    lnp, _, _ = lazy_env
    x = lnp.zeros(size, numpy.uint8)
    with pytest.raises(OverflowError):
        x[0] = 300
    x[0] = 255
    assert int(x.sum()) == 255
    expected = numpy.zeros(size, numpy.uint8)
    expected[0] = 255
    assert _same_bits(expected, _gathered(x))


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
@pytest.mark.parametrize(
    ("dtype", "bad_value", "good_value"),
    [
        (numpy.uint8, 300, 255),
        (numpy.uint8, -1, 7),
        (numpy.uint8, 256, 42),
        (numpy.uint8, 300.0, 12),
        (numpy.uint8, -1.0, 3),
        (numpy.uint8, float("nan"), 9),
        (numpy.uint8, float("inf"), 11),
        (numpy.uint8, 1j, 13),
        (numpy.uint8, "abc", 15),
        (numpy.int8, 128, 127),
        (numpy.int8, -129, -128),
        (numpy.int8, numpy.int64(300), -5),
        (numpy.int8, numpy.uint8(200), 5),
        (numpy.int64, numpy.nan, 10),
        (numpy.int64, float("inf"), 20),
        (numpy.int64, float("-inf"), -20),
        (numpy.int64, 1e30, 30),
        (numpy.int64, float(2**63 - 1), 40),
        (numpy.int64, 1 << 100, 50),
        (numpy.int64, 1j, 60),
        (numpy.int64, "abc", 70),
        (numpy.int64, numpy.float64("nan"), 80),
        (numpy.int64, numpy.float64("inf"), 90),
        (numpy.int64, numpy.uint64(2**64 - 1), 100),
        (numpy.float64, 1j, 1.5),
        (numpy.float64, 1 << 2000, 2.5),
        (numpy.float64, "abc", 3.5),
        (numpy.float32, 1j, 1.25),
        (numpy.float32, 1 << 2000, 2.25),
    ],
)
def test_scalar_incompatible_assignment_matches_numpy_and_preserves_array(
    lazy_env: tuple[Any, str, bool], size: int, dtype: Any, bad_value: Any, good_value: Any
) -> None:
    """Incompatible scalar assignments raise NumPy's exact exception on the line and leave `x` intact."""
    lnp, _, _ = lazy_env
    expected_exc = _numpy_exception(dtype, (size,), 0, bad_value)
    x = lnp.zeros(size, dtype)
    with pytest.raises(expected_exc):
        x[0] = bad_value
    # Array must remain completely unchanged and usable.
    assert _same_bits(numpy.zeros(size, dtype), _gathered(x))

    # Also verify on a fresh array without gathering between the failed write and the recovery write.
    y = lnp.zeros(size, dtype)
    with pytest.raises(expected_exc):
        y[0] = bad_value
    y[0] = good_value
    ref = numpy.zeros(size, dtype)
    ref[0] = good_value
    assert _same_bits(ref, _gathered(y))


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (numpy.int64, 3.5),
        (numpy.int64, True),
        (numpy.int64, numpy.int32(-5)),
        (numpy.int64, "42"),
        (numpy.uint8, 0),
        (numpy.uint8, 255),
        (numpy.uint8, 3.5),
        (numpy.uint8, -0.5),
        (numpy.uint8, True),
        (numpy.uint8, numpy.int64(300)),
        (numpy.float64, 1),
        (numpy.float64, -5),
        (numpy.float64, True),
        (numpy.float64, numpy.nan),
        (numpy.float64, float("inf")),
        (numpy.float64, numpy.complex128(1j)),
        (numpy.bool_, 300),
        (numpy.bool_, 1j),
        (numpy.bool_, numpy.nan),
        (numpy.bool_, "abc"),
        (numpy.complex128, 300),
        (numpy.complex128, 1j),
        (numpy.complex128, numpy.nan),
    ],
)
def test_valid_scalar_casts_still_succeed(
    lazy_env: tuple[Any, str, bool], size: int, dtype: Any, value: Any
) -> None:
    """Valid NumPy scalar casts (truncating floats, wrapping NumPy ints, etc.) keep working."""
    lnp, _, _ = lazy_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = numpy.zeros(size, dtype)
        ref[0] = value
        x = lnp.zeros(size, dtype)
        x[0] = value
        got = _gathered(x)
    assert _same_bits(ref, got)


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
@pytest.mark.parametrize("index", [slice(0, 3), slice(None), Ellipsis], ids=["slice3", "all", "ellipsis"])
@pytest.mark.parametrize(
    ("dtype", "bad_value", "good_value"),
    [
        (numpy.uint8, 300, 5),
        (numpy.uint8, -1, 6),
        (numpy.int8, numpy.int64(300), 7),
        (numpy.int64, numpy.nan, 8),
        (numpy.int64, numpy.float64("nan"), 9),
        (numpy.int64, numpy.float64("inf"), 10),
        (numpy.float64, 1j, 11.0),
    ],
)
def test_slice_and_whole_array_scalar_assignments(
    lazy_env: tuple[Any, str, bool], size: int, index: Any, dtype: Any, bad_value: Any, good_value: Any
) -> None:
    """Slice and whole-array (`:`, `...`) writes reject incompatible scalars on both symbolic and dense arrays."""
    lnp, _, _ = lazy_env
    expected_exc = _numpy_exception(dtype, (size,), index, bad_value)
    x = lnp.zeros(size, dtype)
    with pytest.raises(expected_exc):
        x[index] = bad_value
    x[index] = good_value
    ref = numpy.zeros(size, dtype)
    ref[index] = good_value
    assert _same_bits(ref, _gathered(x))


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
def test_array_and_lazy_rhs_assignments(lazy_env: tuple[Any, str, bool], size: int) -> None:
    """Slice assignments with ndarray, list, object, string, and LazyArray RHS match NumPy."""
    lnp, _, _ = lazy_env

    # Incompatible Python list, string ndarray, object ndarray, and string LazyArray raise on the line.
    for dtype, bad_rhs, good_rhs in [
        (numpy.uint8, [300, 1, 2], [10, 20, 30]),
        (numpy.uint8, numpy.array(["a", "b", "c"]), numpy.array([1, 2, 3], dtype=numpy.uint8)),
        (numpy.uint8, lnp.array(["a", "b", "c"]), numpy.array([4, 5, 6], dtype=numpy.uint8)),
        (numpy.uint8, numpy.array([300, 1, 2], dtype=object), numpy.array([7, 8, 9], dtype=numpy.uint8)),
        (numpy.float64, [1j, 2j, 3j], [1.0, 2.0, 3.0]),
        (numpy.float64, numpy.array([1j, 2j, 3j], dtype=object), [4.0, 5.0, 6.0]),
    ]:
        expected_exc = _numpy_exception(
            dtype, (size,), slice(0, 3), _gathered(bad_rhs)
        )
        x = lnp.zeros(size, dtype)
        with pytest.raises(expected_exc):
            x[:3] = bad_rhs
        x[:3] = good_rhs
        ref = numpy.zeros(size, dtype)
        ref[:3] = good_rhs
        assert _same_bits(ref, _gathered(x))

    # Valid wrapping ndarray and LazyArray numeric casts continue to succeed.
    src = numpy.array([300, -1, 2], dtype=numpy.int64)
    for rhs in (src, lnp.asarray(src.copy()) + 0):
        ref_u8 = numpy.zeros(size, numpy.uint8)
        ref_u8[:3] = src
        x_u8 = lnp.zeros(size, numpy.uint8)
        x_u8[:3] = rhs
        assert _same_bits(ref_u8, _gathered(x_u8))

    # Settled 0-d LazyArray holding a NumPy scalar (e.g. `a[1]`) raises on the line when incompatible.
    bad_scalar_lazy = lnp.array([1.0, numpy.nan])[1]
    x_i64 = lnp.zeros(size, numpy.int64)
    with pytest.raises(ValueError):
        x_i64[0] = bad_scalar_lazy
    x_i64[0] = 99
    ref_i64 = numpy.zeros(size, numpy.int64)
    ref_i64[0] = 99
    assert _same_bits(ref_i64, _gathered(x_i64))


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
def test_pending_index_and_assignable_cache_reject_bad_value(
    lazy_env: tuple[Any, str, bool], size: int
) -> None:
    """Pending mask/index writes and warm `_assignable` cache hits still validate the assigned value."""
    lnp, _, _ = lazy_env

    # Pending boolean mask: valid write populates `_assignable`, subsequent bad write must still raise!
    x = lnp.zeros(size, numpy.uint8) + numpy.uint8(0)
    mask = x == 0
    x[mask] = 1
    with pytest.raises(OverflowError):
        x[mask] = 300
    assert int(x.sum()) == size

    # All-False pending boolean mask still raises OverflowError / TypeError like NumPy.
    y = lnp.zeros(size, numpy.uint8) + numpy.uint8(0)
    empty_mask = y > 100
    with pytest.raises(OverflowError):
        y[empty_mask] = 300
    with pytest.raises(TypeError):
        y[empty_mask] = 1j
    y[0] = 42
    assert int(y.sum()) == 42

    # Pending integer index array: warm cache hit followed by bad value raises on the line.
    z = lnp.zeros(size, numpy.uint8) + numpy.uint8(0)
    idx = lnp.arange(3, dtype=numpy.int64) + 0
    z[idx] = 2
    with pytest.raises(OverflowError):
        z[idx] = 300
    assert int(z.sum()) == 6

    # Non-plain dense fancy index and NumPy integer index.
    w = lnp.zeros(size, numpy.uint8) + numpy.uint8(0)
    with pytest.raises(OverflowError):
        w[numpy.array([0, 2])] = 300
    with pytest.raises(OverflowError):
        w[numpy.int64(0)] = 300
    w[numpy.int64(0)] = 7
    assert int(w.sum()) == 7


@pytest.mark.parametrize("size", [SMALL_SIZE, LARGE_SIZE], ids=["small", "large"])
def test_views_pending_chain_and_exposed_arrays_stay_intact(
    lazy_env: tuple[Any, str, bool], size: int
) -> None:
    """Failed writes through views, on pending chains, or on exposed arrays leave state clean."""
    lnp, _, _ = lazy_env

    # Pending chain with an earlier snapshot reading old contents.
    x = lnp.zeros(size, numpy.uint8) + numpy.uint8(1)
    prev = x + numpy.uint8(2)
    with pytest.raises(OverflowError):
        x[0] = 300
    x[0] = 10
    expected_prev = numpy.full(size, 3, dtype=numpy.uint8)
    expected_x = numpy.ones(size, dtype=numpy.uint8)
    expected_x[0] = 10
    assert _same_bits(expected_prev, _gathered(prev))
    assert _same_bits(expected_x, _gathered(x))

    # View write failure leaves base and view intact.
    base = lnp.zeros(size, numpy.uint8)
    view = base[5:15]
    with pytest.raises(OverflowError):
        view[0] = 300
    view[0] = 99
    ref_base = numpy.zeros(size, numpy.uint8)
    ref_base[5] = 99
    assert _same_bits(ref_base, _gathered(base))
    assert _same_bits(ref_base[5:15], _gathered(view))

    # Exposed ndarray wrapped with `asarray`.
    raw = numpy.zeros(size, numpy.uint8)
    exp = lnp.asarray(raw)
    with pytest.raises(OverflowError):
        exp[0] = 300
    exp[0] = 77
    assert int(raw[0]) == 77
    assert int(exp.sum()) == 77


def test_error_precedence_and_warning_deduplication(lazy_env: tuple[Any, str, bool]) -> None:
    """Out-of-bounds index raises `IndexError` before value check, and probing preserves warning dedup."""
    lnp, _, _ = lazy_env
    x = lnp.zeros(LARGE_SIZE, numpy.uint8)
    with pytest.raises(IndexError):
        x[LARGE_SIZE + 10] = 300

    # Probing an out-of-range assignment must not reset `"once"` warning deduplication.
    def _emit_once() -> None:
        """Emit a single user warning to verify deduplication survives assignment probes."""
        warnings.warn("issue_686_assign_probe_dedup", UserWarning)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        _emit_once()
        with pytest.raises(OverflowError):
            x[0] = 300
        _emit_once()
    assert len(caught) == 1
