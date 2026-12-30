"""Regression tests for all 11 bugs in GitHub issue #688.

Covers:
- Bug 1: `x.reshape(..., order=...)` and `x.reshape(..., copy=...)` (plus `shape=...` rejection).
- Bug 2: Writable `.real`, `.imag`, and `.flat` properties on `LazyArray`.
- Bug 3: Indexing by a Python list holding `LazyArray`s (`s[[i, j]]`) without `RecursionError`.
- Bug 4: Python sequence repetition (`[0] * k`, `k * [0]`, `'-' * k`, `(1, 2) * k`, `b'a' * k`).
- Bug 5: `np.where(flag, mask_a, mask_b)` with scalar `flag` and non-`Node` args in `_bm_is_mask_consumer`.
- Bug 6: `NamedTuple` rebuilds in `array.py` (`_valued`, `_made_lazy`, `_ghosted`) and `namespace.py` (`_lifted`, `_made_lazy`).
- Bug 7: Documented `hotkernels.gather(w)[0]` / `np.asarray(w)` usage across small and large arrays under `fuse.enable()`.
- Bug 8: `x == 'text'` and `x != 'text'` (plus `None`, `object()`, strings, 0-D) preserving numeric fusion/bitmasks.
- Bug 9: `(mask ** 2).dtype` is `int8` while `np.power(mask, 2).dtype` stays `int64`.
- Bug 10: `x.byteswap()` returning a swapped copy (and `inplace=True` mutating in place), and `x.resize()` updating shape/size/spec.
- Bug 11: Preserving NumPy's temporary-elision memory order (Fortran order on Python <= 3.13, C order on Python 3.14) in both Python and C cores.
"""
from __future__ import annotations

from typing import Any, Iterator, NamedTuple

import sys
import numpy as np
import pytest

import hotkernels
import hotkernels.lazy as lazy
from hotkernels.lazy import array, evaluate, fuse, graph, namespace
from hotkernels.lazy.compressed import Constant, RepKind

# Matrix side length whose float64 size (200 * 200 * 8 = 320 KiB) exceeds `evaluate.LEND_BYTES`.
MAT_SIDE = 200
# Larger square matrix side so `[::2, ::2]` views remain above `evaluate.LEND_BYTES`.
BIG_MAT_SIDE = 400
# Small matrix side whose float64 size (10 * 10 * 8 = 800 B) is below `evaluate.LEND_BYTES`.
SMALL_MAT_SIDE = 10
# Dimension of the symmetric matrix passed to `np.linalg.eigh`.
EIGH_SIDE = 4
# Array length >= `fuse.MIN_ELEMENTS` so symbolic/deferred/bitmask paths activate.
LARGE_N = 50_000
# Large quickstart array size at or above `fuse.MIN_ELEMENTS` (32,768).
DOC_LARGE_N = 1_000_000
# Small array size below `fuse.MIN_ELEMENTS` (32,768).
SMALL_DOC_N = 1_000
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
# Scale factor used in the documented quickstart expression `weights - LEARNING_RATE * gradient`.
LEARNING_RATE = 0.1
# Core backends tested for every case.
CORE_MODES = ("python", "c")
# Fusion states tested for applicable cases.
FUSE_STATES = (False, True)

class _Pair(NamedTuple):
    """Two-array named tuple used in Bug 6 tests."""

    first: Any
    second: Any


Pair = _Pair


class _Nested(NamedTuple):
    """Nested named tuple holding a list and a `_Pair`."""

    items: list[Any]
    pair: _Pair


class _CustomList(list):
    """List subclass used to verify `_rebuild_sequence` preserves list subclasses."""


class _CustomTuple(tuple):
    """Plain tuple subclass without `_fields` or `_make`."""


PlainSubTuple = _CustomTuple


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Reset fusion and installation state around every test."""
    fuse.disable()
    hotkernels.uninstall()
    yield
    fuse.disable()
    hotkernels.uninstall()


@pytest.fixture(params=CORE_MODES)
def core_mode(request: pytest.FixtureRequest) -> Iterator[str]:
    """Configure the lazy layer in `"python"` or `"c"` core mode and restore defaults afterwards.

    Args:
        request: Pytest fixture request providing `"python"` or `"c"`.

    Yields:
        The active core mode string.
    """
    mode = str(request.param)
    prev_core = array._core
    prev_at_once = array._at_once_limit
    fuse.disable()
    graph.COUNTS.reset()
    if mode == "c":
        if array._built_core is None:
            pytest.skip("compiled hotkernels._core is unavailable")
        array.use_core(array._built_core)
    else:
        array.use_core(None)
    try:
        yield mode
    finally:
        fuse.disable()
        array.at_once_below(prev_at_once)
        array.use_core(prev_core)


@pytest.fixture(params=FUSE_STATES, ids=["nofuse", "fuse"])
def fused(request: pytest.FixtureRequest) -> Iterator[bool]:
    """Toggle `fuse.enable(bitmasks=True)` for a test and always disable afterward.

    Args:
        request: Pytest fixture request supplying `False` or `True`.

    Yields:
        Whether fusion is enabled for the test.
    """
    enabled = bool(request.param)
    if enabled:
        assert fuse.enable(bitmasks=True)
    else:
        fuse.disable()
    try:
        yield enabled
    finally:
        fuse.disable()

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

    # Non-integer lazy NumPy scalars match NumPy's TypeError with Python sequences.
    for scalar in (np.bool_(True), np.float64(3.0), np.complex128(1j)):
        lazy_s = _make_lazy(scalar)
        for seq in ([0], (1, 2), "-", b"a", bytearray(b"a")):
            with pytest.raises(TypeError):
                _ = seq * lazy_s
            with pytest.raises(TypeError):
                _ = lazy_s * seq


# ---- Bug 6: NamedTuple rebuilds in array.py ----

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug6_namedtuple_rebuilds(core_mode: str) -> None:
    """`_valued`, `_made_lazy`, and `_ghosted` rebuild namedtuples via `_make`."""
    a = _make_lazy(np.arange(4.0))
    b = _make_lazy(np.arange(4.0) + 1.0)
    nt = Pair(a, b)

    valued = array._valued(nt)
    assert type(valued) is Pair
    np.testing.assert_array_equal(valued.first, np.arange(4.0))
    np.testing.assert_array_equal(valued.second, np.arange(4.0) + 1.0)

    ghosted = array._ghosted(nt)
    assert type(ghosted) is Pair
    assert ghosted.first.shape == (4,)

    made = array._made_lazy(Pair(np.arange(2.0), np.arange(2.0)), "test", False)
    assert type(made) is Pair
    assert isinstance(made.first, array.LazyArray)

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

    # Pending bool array (`x > 5`) squared must also report `int8` before and after gathering,
    # and must not leak references in `_core.c`'s `is_bool_pow_two`.
    for use_fuse in (False, True):
        if use_fuse:
            fuse.enable(bitmasks=True)
        else:
            fuse.disable()
        try:
            mp = _make_lazy(np.arange(size, dtype=np.int64)) > 5
            pp = mp ** 2
            assert pp.dtype == np.dtype(np.int8)
            assert _as_array(pp).dtype == np.dtype(np.int8)
            np.testing.assert_array_equal(_as_array(pp), (np.arange(size, dtype=np.int64) > 5) ** 2)
        finally:
            fuse.disable()

    if core_mode == "c":
        m_ref = _make_lazy(raw.copy())
        ref_before = sys.getrefcount(m_ref._node)
        for _ in range(100):
            tmp = m_ref ** 2
            del tmp
        # Assign outside `assert` so pytest's assertion rewriter does not retain `m_ref._node`.
        ref_after = sys.getrefcount(m_ref._node)
        assert ref_after == ref_before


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

def _make_dummy_node(
    op: Any,
    args: tuple[Any, ...],
    dtype: np.dtype = np.dtype(np.float64),
    shape: tuple[int, ...] = (LARGE_N,),
    kind: str = "elementwise",
    name: str = "dummy",
) -> graph.Node:
    """Create a pending `graph.Node` for unit testing `_bm_is_mask_consumer`.

    Args:
        op: Operation callable stored on the node.
        args: Positional argument tuple for the node.
        dtype: Result dtype of the node.
        shape: Result shape of the node.
        kind: Rule classification string for the node.
        name: Human-readable operation name.

    Returns:
        A freshly allocated `graph.Node`.
    """
    return graph.Node(9999, name, op, args, {}, shape, dtype, kind=kind)


@pytest.mark.parametrize(
    ("label", "flag"),
    [
        ("true", True),
        ("false", False),
        ("np_bool_true", np.bool_(True)),
        ("np_bool_false", np.bool_(False)),
        ("int_one", 1),
        ("int_zero", 0),
    ],
)
def test_bug5_where_scalar_flag_with_masks(
    core_mode: str,
    fused: bool,
    label: str,
    flag: Any,
) -> None:
    """Ensure `np.where(flag, mask_a, mask_b)` matches NumPy for scalar flags.

    Args:
        core_mode: Active lazy core mode (`"python"` or `"c"`).
        fused: Whether `fuse.enable(bitmasks=True)` is active.
        label: Parameter identifier for the scalar condition.
        flag: Scalar condition passed to `np.where`.
    """
    del core_mode, fused, label
    x_np = np.linspace(-1.0, 1.0, LARGE_N)
    lnp = lazy.get_lazy()
    x = lnp.asarray(x_np)
    expected = np.where(flag, x_np > 0, x_np >= 0)
    result = np.asarray(lnp.where(flag, x > 0, x >= 0))
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    assert np.array_equal(result, expected)


def test_bug5_bm_is_mask_consumer_guards_non_nodes() -> None:
    """Ensure `_bm_is_mask_consumer` never reads `.number` or `.shape` off non-`Node` args."""
    bool_dt = np.dtype(np.bool_)
    mask_node = graph.Node(42, "gt", None, (), {}, (LARGE_N,), bool_dt, rep=int(RepKind.BITMASK))
    select_op = array._Select((array._Slot(0),), False)
    maskfill_op = array._Write((), array._AssignThrough((array._Slot(0),), False))
    cases = [
        _make_dummy_node(np.any, (True,), dtype=bool_dt, shape=()),
        _make_dummy_node(np.flatnonzero, (True,), dtype=np.dtype(np.int64), shape=(1,), kind="nonzero", name="flatnonzero"),
        _make_dummy_node(np.nonzero, (True,), dtype=np.dtype(np.int64), shape=(1,), kind="nonzero", name="nonzero[0]"),
        _make_dummy_node(select_op, (np.zeros(LARGE_N), True), dtype=np.dtype(np.float64), shape=(LARGE_N,)),
        _make_dummy_node(np.where, (True, mask_node, mask_node), dtype=bool_dt, shape=(LARGE_N,)),
        _make_dummy_node(maskfill_op, (0.0, mask_node, 1.0), dtype=np.dtype(np.float64), shape=(LARGE_N,), kind="write"),
        _make_dummy_node(maskfill_op, (np.zeros(LARGE_N), mask_node, True), dtype=np.dtype(np.float64), shape=(LARGE_N,), kind="write"),
    ]
    for node in cases:
        assert fuse._bm_is_mask_consumer(node, mask_node.number) is False


def test_bug6_rebuild_sequence_types() -> None:
    """Verify `namespace._rebuild_sequence` handles lists, tuples, NamedTuples, and subclasses."""
    plain_list = [1, 2]
    assert type(namespace._rebuild_sequence(plain_list, [3, 4])) is list
    assert namespace._rebuild_sequence(plain_list, [3, 4]) == [3, 4]

    plain_tuple = (1, 2)
    assert type(namespace._rebuild_sequence(plain_tuple, [3, 4])) is tuple
    assert namespace._rebuild_sequence(plain_tuple, [3, 4]) == (3, 4)

    nt = _Pair(1, 2)
    rebuilt_nt = namespace._rebuild_sequence(nt, [3, 4])
    assert type(rebuilt_nt) is _Pair
    assert rebuilt_nt == _Pair(3, 4)

    clist = _CustomList([1, 2])
    rebuilt_clist = namespace._rebuild_sequence(clist, [3, 4])
    assert type(rebuilt_clist) is _CustomList
    assert rebuilt_clist == [3, 4]

    ctuple = _CustomTuple((1, 2))
    rebuilt_ctuple = namespace._rebuild_sequence(ctuple, [3, 4])
    assert type(rebuilt_ctuple) is tuple
    assert rebuilt_ctuple == (3, 4)


def test_bug6_lifted_nested_namedtuples() -> None:
    """Verify `namespace._lifted` wraps ndarrays inside nested NamedTuples, lists, and tuples."""
    a = np.arange(4.0)
    b = np.arange(4.0, 8.0)
    c = np.arange(8.0, 12.0)
    nested = _Nested([a], _Pair(b, c))
    lifted = namespace._lifted(nested, strict=False)
    assert type(lifted) is _Nested
    assert type(lifted.items) is list
    assert type(lifted.pair) is _Pair
    assert isinstance(lifted.items[0], array.LazyArray)
    assert isinstance(lifted.pair.first, array.LazyArray)
    assert isinstance(lifted.pair.second, array.LazyArray)

    # Containers with no exact ndarrays are returned unchanged.
    unchanged = _Pair(1, 2)
    assert namespace._lifted(unchanged, strict=False) is unchanged


@pytest.mark.parametrize(
    "func_name",
    ["column_stack", "concatenate", "stack", "vstack", "hstack", "dstack", "lexsort"],
)
def test_bug6_namespace_funcs_on_namedtuple_ndarrays(
    core_mode: str,
    fused: bool,
    func_name: str,
) -> None:
    """Verify NumPy sequence-taking functions accept a `NamedTuple` of plain ndarrays.

    Args:
        core_mode: Active lazy core mode (`"python"` or `"c"`).
        fused: Whether `fuse.enable(bitmasks=True)` is active.
        func_name: Name of the NumPy function under test.
    """
    del core_mode, fused
    lnp = lazy.get_lazy()
    if func_name == "lexsort":
        tup = _Pair(np.array([2, 1, 2, 0]), np.array([10, 20, 5, 30]))
    else:
        tup = _Pair(np.arange(6.0).reshape(2, 3), np.arange(6.0, 12.0).reshape(2, 3))
    expected = getattr(np, func_name)(tup)
    actual = np.asarray(getattr(lnp, func_name)(tup))
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)


def test_bug6_vstack_eigh_plain_ndarray(core_mode: str, fused: bool) -> None:
    """Verify `np.vstack(np.linalg.eigh(C))` matches NumPy for plain `ndarray` input.

    Args:
        core_mode: Active lazy core mode (`"python"` or `"c"`).
        fused: Whether `fuse.enable(bitmasks=True)` is active.
    """
    del core_mode, fused
    lnp = lazy.get_lazy()
    raw = np.arange(EIGH_SIDE * EIGH_SIDE, dtype=np.float64).reshape(EIGH_SIDE, EIGH_SIDE)
    sym = raw + raw.T + np.eye(EIGH_SIDE)
    expected = np.vstack(np.linalg.eigh(sym))
    actual = np.asarray(lnp.vstack(lnp.linalg.eigh(sym)))
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected)


@pytest.mark.parametrize(
    "func_name",
    ["column_stack", "concatenate", "stack", "vstack", "hstack", "dstack", "lexsort"],
)
def test_bug6_namespace_funcs_on_namedtuple_lazy_arrays(
    core_mode: str,
    fused: bool,
    func_name: str,
) -> None:
    """Verify NumPy sequence-taking functions accept a `NamedTuple` of `LazyArray`s.

    Args:
        core_mode: Active lazy core mode (`"python"` or `"c"`).
        fused: Whether `fuse.enable(bitmasks=True)` is active.
        func_name: Name of the NumPy function under test.
    """
    del core_mode, fused
    lnp = lazy.get_lazy()
    if func_name == "lexsort":
        a_np, b_np = np.array([2, 1, 2, 0]), np.array([10, 20, 5, 30])
    else:
        a_np = np.arange(6.0).reshape(2, 3)
        b_np = np.arange(6.0, 12.0).reshape(2, 3)
    expected = getattr(np, func_name)(_Pair(a_np, b_np))
    actual = np.asarray(getattr(lnp, func_name)(_Pair(lnp.asarray(a_np), lnp.asarray(b_np))))
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)


def test_bug6_vstack_eigh_lazy_array(core_mode: str, fused: bool) -> None:
    """Verify `np.vstack(np.linalg.eigh(C))` matches NumPy for `LazyArray` input.

    Args:
        core_mode: Active lazy core mode (`"python"` or `"c"`).
        fused: Whether `fuse.enable(bitmasks=True)` is active.
    """
    del core_mode, fused
    lnp = lazy.get_lazy()
    raw = np.arange(EIGH_SIDE * EIGH_SIDE, dtype=np.float64).reshape(EIGH_SIDE, EIGH_SIDE)
    sym = raw + raw.T + np.eye(EIGH_SIDE)
    expected = np.vstack(np.linalg.eigh(sym))
    actual = np.asarray(lnp.vstack(lnp.linalg.eigh(lnp.asarray(sym))))
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected)


def test_bug6_made_lazy_namedtuple() -> None:
    """Verify `namespace._made_lazy` wraps ndarrays inside a `NamedTuple` without losing its type."""
    a = np.arange(4.0)
    b = np.eye(4)
    result = _Pair(a, b)
    wrapped = namespace._made_lazy(result, "np.linalg.eigh", strict=False)
    assert type(wrapped) is _Pair
    assert isinstance(wrapped.first, array.LazyArray)
    assert isinstance(wrapped.second, array.LazyArray)
    # NamedTuples holding no ndarrays are returned unchanged.
    plain = _Pair(1, 2)
    assert namespace._made_lazy(plain, "dummy", strict=False) is plain


def test_bug11_probe_matches_runtime() -> None:
    """Confirm `_NUMPY_ELIDES_F_ORDER` matches a live probe of NumPy's temporary elision."""
    probe_f = np.zeros((MAT_SIDE, MAT_SIDE), dtype=np.float64, order="F")
    probe_c = np.zeros((MAT_SIDE, MAT_SIDE), dtype=np.float64, order="C")
    # Bind outside `assert` so pytest's assertion rewriter does not alter NumPy's temporary elision.
    probe_result = bool((probe_f * 0.5 + probe_c).flags.f_contiguous)
    assert evaluate._NUMPY_ELIDES_F_ORDER is probe_result


def _bug11_expressions() -> list[tuple[str, Any]]:
    """Return `(name, builder)` pairs for Bug 11 layout tests.

    Each `builder(a, b, F, B, big, big2, small_f, small_c)` evaluates one
    expression against either plain NumPy arrays or `LazyArray`s.

    Returns:
        List of `(expression_name, callable)` tuples.
    """
    return [
        ("a.T * 0.5 + b", lambda a, b, F, B, big, big2, sf, sc: a.T * 0.5 + b),
        ("b + a.T * 0.5", lambda a, b, F, B, big, big2, sf, sc: b + a.T * 0.5),
        ("F * 2.0 + B * 3.0", lambda a, b, F, B, big, big2, sf, sc: F * 2.0 + B * 3.0),
        ("B * 3.0 + F * 2.0", lambda a, b, F, B, big, big2, sf, sc: B * 3.0 + F * 2.0),
        ("F * 0.5 + B", lambda a, b, F, B, big, big2, sf, sc: F * 0.5 + B),
        ("B * 0.5 + F", lambda a, b, F, B, big, big2, sf, sc: B * 0.5 + F),
        ("a.T + a", lambda a, b, F, B, big, big2, sf, sc: a.T + a),
        ("a.T * 0.5 + a", lambda a, b, F, B, big, big2, sf, sc: a.T * 0.5 + a),
        ("a[::2] * 0.5 + b[::2]", lambda a, b, F, B, big, big2, sf, sc: a[::2] * 0.5 + b[::2]),
        ("big.T[::2, ::2] * 0.5 + big2[::2, ::2]", lambda a, b, F, B, big, big2, sf, sc: big.T[::2, ::2] * 0.5 + big2[::2, ::2]),
        ("F * 0.5 + big[::2, ::2]", lambda a, b, F, B, big, big2, sf, sc: F * 0.5 + big[::2, ::2]),
        ("B * 0.5 + big[::2, ::2]", lambda a, b, F, B, big, big2, sf, sc: B * 0.5 + big[::2, ::2]),
        ("B * 0.5 + a.T", lambda a, b, F, B, big, big2, sf, sc: B * 0.5 + a.T),
        ("a.T * 0.5 + zeros(200)", lambda a, b, F, B, big, big2, sf, sc: a.T * 0.5 + np.zeros(MAT_SIDE)),
        ("zeros(200) + a.T * 0.5", lambda a, b, F, B, big, big2, sf, sc: np.zeros(MAT_SIDE) + a.T * 0.5),
        ("small_f * 0.5 + small_c", lambda a, b, F, B, big, big2, sf, sc: sf * 0.5 + sc),
    ]


@pytest.mark.parametrize(("name", "builder"), _bug11_expressions())
def test_bug11_layout_matches_numpy_python_core(
    fused: bool,
    name: str,
    builder: Any,
) -> None:
    """Verify values, contiguity flags, and strides match plain NumPy in Python core mode.

    Args:
        fused: Whether `fuse.enable(bitmasks=True)` is active.
        name: Expression label.
        builder: Callable building the expression from operand arrays.
    """
    del fused, name
    before = array._core
    array.use_core(None)
    try:
        a_np = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE)
        b_np = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE) * 0.1
        f_np = np.asfortranarray(a_np)
        c_np = np.ascontiguousarray(b_np)
        big_np = np.arange(BIG_MAT_SIDE * BIG_MAT_SIDE, dtype=np.float64).reshape(BIG_MAT_SIDE, BIG_MAT_SIDE)
        big2_np = np.arange(BIG_MAT_SIDE * BIG_MAT_SIDE, dtype=np.float64).reshape(BIG_MAT_SIDE, BIG_MAT_SIDE) * 0.1
        sf_np = np.zeros((SMALL_MAT_SIDE, SMALL_MAT_SIDE), dtype=np.float64, order="F")
        sc_np = np.zeros((SMALL_MAT_SIDE, SMALL_MAT_SIDE), dtype=np.float64, order="C")

        lnp = lazy.get_lazy()
        expected = builder(a_np, b_np, f_np, c_np, big_np, big2_np, sf_np, sc_np)
        actual = np.asarray(
            builder(
                lnp.asarray(a_np),
                lnp.asarray(b_np),
                lnp.asarray(f_np),
                lnp.asarray(c_np),
                lnp.asarray(big_np),
                lnp.asarray(big2_np),
                lnp.asarray(sf_np),
                lnp.asarray(sc_np),
            )
        )
        assert np.array_equal(actual, expected)
        assert actual.flags.c_contiguous == expected.flags.c_contiguous
        assert actual.flags.f_contiguous == expected.flags.f_contiguous
        assert actual.strides == expected.strides
    finally:
        array.use_core(before)


def test_bug11_lendable_respects_disabled_f_elision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_lendable` keeps C-order output when `_NUMPY_ELIDES_F_ORDER` is False (Python 3.14).

    Args:
        monkeypatch: Pytest monkeypatch helper.
    """
    monkeypatch.setattr(evaluate, "_NUMPY_ELIDES_F_ORDER", False)
    before = array._core
    array.use_core(None)
    fuse.disable()
    try:
        a_np = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE)
        b_np = np.arange(MAT_SIDE * MAT_SIDE, dtype=np.float64).reshape(MAT_SIDE, MAT_SIDE) * 0.1
        lnp = lazy.get_lazy()
        result = np.asarray(lnp.asarray(a_np).T * 0.5 + lnp.asarray(b_np))
        assert np.array_equal(result, a_np.T * 0.5 + b_np)
        assert result.flags.c_contiguous
        assert not result.flags.f_contiguous
    finally:
        array.use_core(before)

def _make_inputs(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic float64 inputs and their eager NumPy reference.

    Args:
        size: Number of elements in each array.

    Returns:
        Tuple `(weights, gradient, expected)` where
        `expected = weights - LEARNING_RATE * gradient`.
    """
    rng = np.random.default_rng(688)
    weights = rng.standard_normal(size)
    gradient = rng.standard_normal(size)
    expected = weights - LEARNING_RATE * gradient
    return weights, gradient, expected


@pytest.mark.parametrize("size", [DOC_LARGE_N, SMALL_DOC_N])
def test_fuse_enable_gather_and_asarray_work_at_every_size(size: int) -> None:
    """`hotkernels.gather(w)[0]` and `np.asarray(w)` work at large and small sizes."""
    assert fuse.enable()
    lnp = hotkernels.get_lazy()
    weights, gradient, expected = _make_inputs(size)

    w_for_gather = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    w_for_asarray = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    if size >= fuse.MIN_ELEMENTS:
        assert isinstance(w_for_gather, hotkernels.LazyArray)
    else:
        assert type(w_for_gather) is np.ndarray
        with pytest.raises(AttributeError):
            w_for_gather.gather()

    got_gather = hotkernels.gather(w_for_gather)[0]
    got_asarray = np.asarray(w_for_asarray)

    assert type(got_gather) is np.ndarray
    assert type(got_asarray) is np.ndarray
    np.testing.assert_array_equal(got_gather, expected)
    np.testing.assert_array_equal(got_asarray, expected)


def test_small_array_gather_method_without_fuse_enable() -> None:
    """Without `fuse.enable()`, `w.gather()` works on a 1,000-element `LazyArray`."""
    lnp = hotkernels.get_lazy()
    weights, gradient, expected = _make_inputs(SMALL_DOC_N)

    w = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    assert isinstance(w, hotkernels.LazyArray)

    got = w.gather()
    assert type(got) is np.ndarray
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("use_fuse", [False, True])
def test_small_array_gather_method_under_strict_lazy(use_fuse: bool) -> None:
    """Under `get_lazy(strict=True)`, `w.gather()` works on 1,000-element arrays.

    Args:
        use_fuse: Whether `fuse.enable()` is active for the test.
    """
    if use_fuse:
        assert fuse.enable()
    lnp = hotkernels.get_lazy(strict=True)
    weights, gradient, expected = _make_inputs(SMALL_DOC_N)

    w = lnp.asarray(weights) - LEARNING_RATE * lnp.asarray(gradient)
    assert isinstance(w, hotkernels.LazyArray)

    got = w.gather()
    assert type(got) is np.ndarray
    np.testing.assert_array_equal(got, expected)
