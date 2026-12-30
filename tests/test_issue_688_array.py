"""Regression tests for GitHub issue #688 bugs in `array.py`, `rules.py`, and `_core.c`.

Covers:
- Bug 1: `x.reshape(..., order=...)` and `x.reshape(..., copy=...)` (plus `shape=...` rejection).
- Bug 2: Writable `.real`, `.imag`, and `.flat` properties on `LazyArray`.
- Bug 3: Indexing by a Python list holding `LazyArray`s (`s[[i, j]]`) without `RecursionError`.
- Bug 4: Python sequence repetition (`[0] * k`, `k * [0]`, `'-' * k`, `(1, 2) * k`, `b'a' * k`).
- Bug 6: NamedTuple rebuilds in `_valued`, `_at_once`, `_made_lazy`, and `_ghosted`.
- Bug 8: `x == 'text'` and `x != 'text'` (plus `None`, `object()`, strings, 0-D) preserving numeric fusion/bitmasks.
- Bug 9: `(mask ** 2).dtype` is `int8` while `np.power(mask, 2).dtype` stays `int64`.
- Bug 10: `x.byteswap()` returning a swapped copy (and `inplace=True` mutating in place), and `x.resize()` updating shape/size/spec.
"""
from __future__ import annotations

from collections import namedtuple
from typing import Any, Iterator

import numpy as np
import pytest

import hotkernels.lazy as lazy
from hotkernels.lazy import array, compressed, fuse, graph
from hotkernels.lazy.compressed import Constant, RepKind

# Matrix side length producing 40,000 elements (>= `fuse.MIN_ELEMENTS`).
MAT_SIDE = 200
# Array length >= `fuse.MIN_ELEMENTS` so symbolic/deferred/bitmask paths activate.
LARGE_N = 50_000
# Small array length exercising the C core's `at_once_below` fast paths too.
SMALL_N = 8
# `at_once_below` limit matching typical `fuse.enable()` defaults.
AT_ONCE_LIMIT = 64
# Resize targets for Bug 10 tests.
RESIZED_1D = 100_000
RESIZED_2D = (200, 500)
# Repeat count for Bug 4 sequence repetition checks.
REPEAT_COUNT = 5
# Expected second element of `np.arange(40_000.).reshape(200, 200).reshape(-1, order='F')`.
FORTRAN_SECOND_ELEMENT = 200.0
# Sample tuple for Bug 6 NamedTuple checks.
Pair = namedtuple("Pair", ["left", "right"])
# Custom tuple subclass that is not a NamedTuple.
class PlainSubTuple(tuple):
    """Tuple subclass without `_fields`/`_make`."""


@pytest.fixture
def core_mode(request: pytest.FixtureRequest) -> Iterator[str]:
    """Configure the lazy layer in `"python"` or `"c"` core mode and restore defaults afterwards.

    Args:
        request: Pytest fixture request providing `"python"` or `"c"`.

    Yields:
        The active core mode string.
    """
    mode: str = request.param
    prev_core = array._core
    prev_at_once = array._at_once_limit
    fuse.disable()
    graph.COUNTS.reset()
    if mode == "c":
        assert array._built_core is not None, "C core extension must be built for [c] tests"
        array.use_core(array._built_core)
    else:
        array.use_core(None)
    try:
        yield mode
    finally:
        fuse.disable()
        array.at_once_below(prev_at_once)
        array.use_core(prev_core)


def _as_array(obj: Any) -> Any:
    """Return the dense NumPy value of a `LazyArray` or leave plain values unchanged.

    Args:
        obj: A `LazyArray`, `np.ndarray`, or scalar.

    Returns:
        The underlying dense array or scalar.
    """
    return obj.gather() if isinstance(obj, array.LazyArray) else obj


def _make_lazy(arr: np.ndarray, *, strict: bool = False) -> array.LazyArray:
    """Wrap a plain NumPy array in a `LazyArray` leaf.

    Args:
        arr: Backing NumPy array.
        strict: Whether the created `LazyArray` is strict.

    Returns:
        A `LazyArray` holding `arr`.
    """
    return array.LazyArray(graph.leaf(arr, "test", strict=strict))


# ---- Bug 1: reshape keyword arguments ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug1_reshape_order_and_copy(core_mode: str) -> None:
    """`x.reshape` accepts `order=` and `copy=`, and `rules.py` honors `copy=True`/`copy=False`."""
    raw = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE)
    x = _make_lazy(raw.copy())

    ordered = x.reshape(-1, order="F")
    ordered_val = _as_array(ordered)
    expected_f = raw.reshape(-1, order="F")
    assert ordered_val[1] == FORTRAN_SECOND_ELEMENT
    np.testing.assert_array_equal(ordered_val, expected_f)

    copied = x.reshape(-1, copy=True)
    assert not copied._cell.doubted
    assert not np.shares_memory(_as_array(copied), _as_array(x))
    np.testing.assert_array_equal(_as_array(copied), raw.reshape(-1, copy=True))

    with pytest.raises(ValueError):
        x.T.reshape(-1, copy=False)

    with pytest.raises(TypeError):
        x.reshape(shape=(MAT_SIDE * MAT_SIDE,), order="F")

    # `copy=True` on a freshly mutated array stays independent even before gathering.
    base = _make_lazy(raw.copy())
    snap = base.reshape(-1, copy=True)
    base[0, 0] = -999.0
    assert _as_array(snap)[0] == 0.0

    # `np.reshape` with `copy=False` on a non-contiguous view raises eagerly too.
    with pytest.raises(ValueError):
        np.reshape(x.T, -1, copy=False)


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug1_reshape_small_c_core(core_mode: str) -> None:
    """`x.reshape(..., order='F')` matches NumPy with `at_once_below` enabled."""
    if core_mode == "c":
        array.at_once_below(AT_ONCE_LIMIT)
    raw = np.arange(16.0).reshape(4, 4)
    x = _make_lazy(raw.copy())
    np.testing.assert_array_equal(_as_array(x.reshape(-1, order="F")), raw.reshape(-1, order="F"))
    with pytest.raises(ValueError):
        x.T.reshape(-1, copy=False)


# ---- Bug 2: writable .real, .imag, .flat ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug2_real_imag_flat_setters(core_mode: str) -> None:
    """`.real`, `.imag`, and `.flat` read and write in place, including views and Constants."""
    raw_c = np.zeros(LARGE_N, dtype=np.complex128)
    z = _make_lazy(raw_c.copy())
    live_view = z[10:20]

    z.real = 1.0
    assert np.all(_as_array(z.real) == 1.0)
    assert np.all(_as_array(live_view).real == 1.0)

    imag_vals = np.arange(LARGE_N, dtype=np.float64)
    z.imag = _make_lazy(imag_vals.copy()) + 2.0
    np.testing.assert_array_equal(_as_array(z.imag), imag_vals + 2.0)
    np.testing.assert_array_equal(_as_array(live_view).imag, imag_vals[10:20] + 2.0)

    # In-place write through getter view also updates `z`.
    z.real[:5] = -7.0
    assert np.all(_as_array(z)[:5].real == -7.0)

    # Constant backing array materializes on `.flat = v`.
    fuse.enable()
    try:
        zeros = array.LazyArray(
            graph.leaf(Constant(0.0, (LARGE_N,), np.float64), "test", rep=int(RepKind.SYMBOLIC))
        )
        zeros_view = zeros[:10]
        assert zeros._node.rep == RepKind.SYMBOLIC
        zeros.flat = 3.5
        assert np.all(_as_array(zeros) == 3.5)
        assert np.all(_as_array(zeros_view) == 3.5)
    finally:
        fuse.disable()

    # Read-only array raises `ValueError`.
    ro = _make_lazy(np.zeros(SMALL_N, dtype=np.complex128))
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        ro.real = 1.0

    # Non-complex `.imag = 1.0` raises `TypeError`.
    real_arr = _make_lazy(np.zeros(SMALL_N, dtype=np.float64))
    with pytest.raises(TypeError):
        real_arr.imag = 1.0

    # Strict getter raises `NotGathered` without computing.
    strict_z = _make_lazy(np.zeros(SMALL_N, dtype=np.complex128), strict=True)
    with pytest.raises(graph.NotGathered):
        _ = strict_z.real


# ---- Bug 3: list of LazyArrays index ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug3_list_of_lazy_index(core_mode: str) -> None:
    """`s[[i, j]]`, nested lists, and tuples with lists never recurse infinitely."""
    raw = np.arange(LARGE_N, dtype=np.float64)
    s = _make_lazy(raw.copy())
    i_pending = np.argmax(s)
    j_settled = _make_lazy(np.int64(3))

    assert i_pending._node.pending
    np.testing.assert_array_equal(_as_array(s[[i_pending, j_settled]]), raw[[raw.argmax(), 3]])
    np.testing.assert_array_equal(_as_array(s[[i_pending, 0]]), raw[[raw.argmax(), 0]])

    nested = s[[[i_pending, 0], [1, j_settled]]]
    np.testing.assert_array_equal(_as_array(nested), raw[[[raw.argmax(), 0], [1, 3]]])

    raw_m = np.arange(100, dtype=np.float64).reshape(10, 10)
    m = _make_lazy(raw_m.copy())
    i_m = np.argmax(m[0])
    j_m = _make_lazy(np.int64(2))
    np.testing.assert_array_equal(_as_array(m[[i_m, j_m], :]), raw_m[[raw_m[0].argmax(), 2], :])

    strict_s = _make_lazy(raw[:10].copy(), strict=True)
    strict_i = np.argmax(strict_s)
    got_strict = strict_s[[strict_i, 0]]
    assert isinstance(got_strict, array.LazyArray) and got_strict._node.strict
    np.testing.assert_array_equal(got_strict.gather(), raw[:10][[raw[:10].argmax(), 0]])


# ---- Bug 4: sequence repetition with lazy integer scalar ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
@pytest.mark.parametrize("at_once", [0, AT_ONCE_LIMIT])
def test_bug4_sequence_repeat(core_mode: str, at_once: int) -> None:
    """Multiplying Python sequences by a lazy integer scalar repeats the sequence."""
    array.at_once_below(at_once)
    raw = np.zeros(REPEAT_COUNT + 1, dtype=np.int64)
    raw[REPEAT_COUNT] = 10
    k_pending = np.argmax(_make_lazy(raw))
    k_settled = _make_lazy(np.int64(REPEAT_COUNT))
    k_uint = _make_lazy(np.uint32(REPEAT_COUNT))

    for k in (k_pending, k_settled, k_uint):
        assert [0] * k == [0] * REPEAT_COUNT
        assert k * [0] == [0] * REPEAT_COUNT
        assert "-" * k == "-" * REPEAT_COUNT
        assert k * "-" == "-" * REPEAT_COUNT
        assert (1, 2) * k == (1, 2) * REPEAT_COUNT
        assert b"a" * k == b"a" * REPEAT_COUNT
        assert bytearray(b"a") * k == bytearray(b"a") * REPEAT_COUNT
        assert [None] * k == [None] * REPEAT_COUNT

    k_div = _make_lazy(np.int64(REPEAT_COUNT))
    np.testing.assert_array_equal(
        _as_array(np.array([1.0] * k_div) / k_div),
        np.array([1.0] * REPEAT_COUNT) / REPEAT_COUNT,
    )

    strict_k = np.argmax(_make_lazy(raw, strict=True))
    with pytest.raises(graph.NotGathered):
        _ = [0] * strict_k

    # 0-D `ndarray` (not a scalar) keeps NumPy's ufunc multiply behavior.
    k_0d = _make_lazy(np.array(REPEAT_COUNT, dtype=np.int64))
    np.testing.assert_array_equal(_as_array([0] * k_0d), [0] * np.array(REPEAT_COUNT, dtype=np.int64))
    np.testing.assert_array_equal(_as_array(k_0d * [0]), np.array(REPEAT_COUNT, dtype=np.int64) * [0])
    with pytest.raises(TypeError):
        _ = "-" * k_0d


# ---- Bug 6: NamedTuple rebuilds in array.py ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug6_namedtuple_rebuilds(core_mode: str) -> None:
    """`_valued`, `_made_lazy`, and `_ghosted` rebuild namedtuples via `_make`."""
    a = _make_lazy(np.arange(4.0))
    b = _make_lazy(np.arange(4.0) + 1.0)
    nt = Pair(a, b)

    valued = array._valued(nt)
    assert type(valued) is Pair
    np.testing.assert_array_equal(valued.left, np.arange(4.0))
    np.testing.assert_array_equal(valued.right, np.arange(4.0) + 1.0)

    ghosted = array._ghosted(nt)
    assert type(ghosted) is Pair
    assert ghosted.left.shape == (4,)

    made = array._made_lazy(Pair(np.arange(2.0), np.arange(2.0)), "test", False)
    assert type(made) is Pair
    assert isinstance(made.left, array.LazyArray)

    sub = PlainSubTuple([a, b])
    assert type(array._valued(sub)) is tuple
    assert type(array._ghosted(sub)) is tuple

    # Operator between a LazyArray and a NamedTuple of arrays/numbers.
    raw_pair = Pair(np.array(1.0), np.array(2.0))
    pair_lhs = _make_lazy(np.arange(2.0))
    res = pair_lhs + raw_pair
    expected = np.arange(2.0) + raw_pair
    np.testing.assert_array_equal(_as_array(res), expected)


# ---- Bug 8: == and != with non-numeric operands ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
@pytest.mark.parametrize("at_once", [0, AT_ONCE_LIMIT])
def test_bug8_eq_ne_non_numeric(core_mode: str, at_once: int) -> None:
    """`x == 'text'` and `x != 'text'` match NumPy while numeric `==` keeps fusion/bitmasks."""
    array.at_once_below(at_once)
    raw = np.array([1.0, 0.0, 2.0, 0.0], dtype=np.float64)
    x = _make_lazy(raw.copy())

    for other in ("missing", None, object()):
        np.testing.assert_array_equal(_as_array(x == other), raw == other)
        np.testing.assert_array_equal(_as_array(x != other), raw != other)
        np.testing.assert_array_equal(_as_array(other == x), other == raw)
        np.testing.assert_array_equal(_as_array(other != x), other != raw)

    str_raw = np.array(["a", "b", "a"])
    str_x = _make_lazy(str_raw.copy())
    np.testing.assert_array_equal(_as_array(str_x == "a"), str_raw == "a")
    np.testing.assert_array_equal(_as_array(str_x != "a"), str_raw != "a")
    np.testing.assert_array_equal(_as_array(x[:3] == str_x), raw[:3] == str_raw)
    np.testing.assert_array_equal(_as_array(x[:3] != str_x), raw[:3] != str_raw)

    x0 = _make_lazy(np.array(1.0))
    assert bool(_as_array(x0 == "text")) is False
    assert bool(_as_array(x0 != "text")) is True

    # Numeric comparisons still defer as `np.equal` and settle as bitmasks under `fuse.enable()`.
    fuse.enable(bitmasks=True)
    try:
        big = _make_lazy(np.zeros(LARGE_N, dtype=np.float64))
        eq_arr = big == 0.0
        eq_node = eq_arr._node
        assert eq_node.pending
        assert eq_node.operation is np.equal
        _ = (eq_arr & (big > -1.0)).sum().gather()
        assert eq_node.rep == RepKind.BITMASK
    finally:
        fuse.disable()


# ---- Bug 9: bool ** 2 vs np.power(bool, 2) ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
@pytest.mark.parametrize("at_once", [0, AT_ONCE_LIMIT])
@pytest.mark.parametrize("size", [SMALL_N, LARGE_N])
def test_bug9_bool_power_two_dtype(core_mode: str, at_once: int, size: int) -> None:
    """`mask ** 2` yields `int8` while `np.power(mask, 2)` stays `int64` in both call orders."""
    array.at_once_below(at_once)
    raw = np.resize(np.array([True, False, True, False]), size)

    # Order 1: `np.power` first (populates plan cache), then `** 2`.
    m1 = _make_lazy(raw.copy())
    p1 = np.power(m1, 2)
    sq1 = m1 ** 2
    assert _as_array(p1).dtype == np.dtype(np.int64)
    assert _as_array(sq1).dtype == np.dtype(np.int8)
    np.testing.assert_array_equal(_as_array(sq1), raw ** 2)

    # Order 2: `** 2` first, then `np.power`.
    m2 = _make_lazy(raw.copy())
    sq2 = m2 ** 2
    p2 = np.power(m2, 2)
    assert _as_array(sq2).dtype == np.dtype(np.int8)
    assert _as_array(p2).dtype == np.dtype(np.int64)

    # Check other exponents and reversed operand order match NumPy.
    for exp in (0, 1, 3, 2.0, np.int8(2), np.int32(2), np.int64(2), np.uint8(2), m1):
        got = m1 ** exp
        ref = raw ** (raw if exp is m1 else exp)
        assert _as_array(got).dtype == ref.dtype
        np.testing.assert_array_equal(_as_array(got), ref)
    for base in (0, 1, 2, 3, -1, 2.0, np.int8(2), np.int32(2), np.int64(2), np.uint8(2)):
        got_r = base ** m1
        ref_r = base ** raw
        assert _as_array(got_r).dtype == ref_r.dtype
        np.testing.assert_array_equal(_as_array(got_r), ref_r)

    # `np.bool_` scalar `** 2` stays `int64`.
    bool_scalar = np.any(m1)
    assert _as_array(bool_scalar ** 2).dtype == np.dtype(np.int64)


# ---- Bug 10: byteswap and resize ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug10_byteswap_and_resize(core_mode: str) -> None:
    """`byteswap()` returns a swapped copy, `byteswap(True)` mutates in place, and `resize()` updates shape."""
    raw = np.array([1, 2, 3, 4], dtype=np.int32)
    x = _make_lazy(raw.copy())
    swapped = x.byteswap()
    assert swapped is not None
    assert swapped is not x
    np.testing.assert_array_equal(_as_array(swapped), raw.byteswap(False))
    np.testing.assert_array_equal(_as_array(x), raw)

    ret_kw = x.byteswap(inplace=True)
    assert ret_kw is x
    np.testing.assert_array_equal(_as_array(x), raw.byteswap(False))

    y = _make_lazy(raw.copy())
    ret_pos = y.byteswap(True)
    assert ret_pos is y
    np.testing.assert_array_equal(_as_array(y), raw.byteswap(False))

    # `resize` updates shape, size, and node spec.
    r = _make_lazy(np.arange(LARGE_N, dtype=np.float64))
    assert r.resize(RESIZED_1D, refcheck=False) is None
    assert r.shape == (RESIZED_1D,)
    assert r.size == RESIZED_1D
    assert r._node.shape == (RESIZED_1D,)
    assert graph.spec(r._node) != 0

    assert r.resize(RESIZED_2D, refcheck=False) is None
    assert r.shape == RESIZED_2D
    assert r.size == RESIZED_2D[0] * RESIZED_2D[1]
    assert r._node.shape == RESIZED_2D

    # Resizing a view raises `ValueError` and leaves shape intact.
    base = _make_lazy(np.arange(100, dtype=np.float64))
    view = base[10:50]
    with pytest.raises(ValueError):
        view.resize(20, refcheck=False)
    assert view.shape == (40,)

    # Resizing a read-only `Broadcast` raises `ValueError`.
    fuse.enable()
    try:
        ro = np.broadcast_to(_make_lazy(np.array([1.0])), (LARGE_N,))
        with pytest.raises(ValueError):
            ro.resize(RESIZED_1D, refcheck=False)
    finally:
        fuse.disable()


# ---- Bug 11 (C core mirror): Fortran-order temporary elision ----

def test_bug11_c_core_f_order_elision() -> None:
    """In `[c]` mode, `a.T * 0.5 + b` matches NumPy's `f_contiguous` flag on this runtime."""
    assert array._built_core is not None, "C core extension must be built for [c] tests"
    prev_core = array._core
    prev_at_once = array._at_once_limit
    fuse.disable()
    array.use_core(array._built_core)
    array.at_once_below(0)
    try:
        raw_a = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE)
        raw_b = np.ones((MAT_SIDE, MAT_SIDE), dtype=np.float64)
        expected = raw_a.T * 0.5 + raw_b
        got = (_make_lazy(raw_a.copy()).T * 0.5 + _make_lazy(raw_b.copy())).gather()
        np.testing.assert_array_equal(got, expected)
        assert got.flags.f_contiguous == expected.flags.f_contiguous
    finally:
        array.at_once_below(prev_at_once)
        array.use_core(prev_core)
