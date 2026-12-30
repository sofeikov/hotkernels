"""Regression tests for GitHub issue #688 bugs in `fuse.py`, `namespace.py`, and `evaluate.py`.

Covers:
- Bug 5: `np.where(flag, mask_a, mask_b)` with scalar `flag` and non-`Node`
  arguments in `_bm_is_mask_consumer`.
- Bug 6: `NamedTuple` (and nested sequence) rebuilding in `namespace._lifted`
  and `namespace._made_lazy`.
- Bug 11: Preserving NumPy's temporary-elision memory order (Fortran order on
  Python <= 3.13, C order on Python 3.14) in `evaluate._lendable`.
"""
from __future__ import annotations

import collections
from typing import Any, Iterator, NamedTuple

import numpy as np
import pytest

from hotkernels import lazy
from hotkernels.lazy import array, evaluate, fuse, graph, namespace
from hotkernels.lazy.compressed import RepKind

# Array length >= `fuse.MIN_ELEMENTS` (32,768) so lazy bitmask planning activates.
LARGE_N = 50_000
# Square matrix side whose float64 size (200 * 200 * 8 = 320 KiB) exceeds `evaluate.LEND_BYTES`.
MAT_SIDE = 200
# Larger square matrix side so `[::2, ::2]` views remain above `evaluate.LEND_BYTES`.
BIG_MAT_SIDE = 400
# Small matrix side whose float64 size (10 * 10 * 8 = 800 B) is below `evaluate.LEND_BYTES`.
SMALL_MAT_SIDE = 10
# Dimension of the symmetric matrix passed to `np.linalg.eigh`.
EIGH_SIDE = 4
# Core backends tested for every case.
CORE_MODES = ("python", "c")
# Fusion states tested for applicable cases.
FUSE_STATES = (False, True)


class _Pair(NamedTuple):
    """Two-array named tuple used in Bug 6 tests."""

    first: Any
    second: Any


class _Nested(NamedTuple):
    """Nested named tuple holding a list and a `_Pair`."""

    items: list[Any]
    pair: _Pair


class _CustomList(list):
    """List subclass used to verify `_rebuild_sequence` preserves list subclasses."""


class _CustomTuple(tuple):
    """Plain tuple subclass without `_fields` or `_make`."""


@pytest.fixture(params=CORE_MODES)
def core_mode(request: pytest.FixtureRequest) -> Iterator[str]:
    """Select either the Python path or the C core for a test and restore afterward.

    Args:
        request: Pytest fixture request supplying `"python"` or `"c"`.

    Yields:
        The active core mode name.
    """
    before = array._core
    mode = str(request.param)
    if mode == "c":
        if before is None:
            pytest.skip("compiled hotkernels._core is unavailable")
        array.use_core(before)
    else:
        array.use_core(None)
    try:
        yield mode
    finally:
        array.use_core(before)


@pytest.fixture(params=FUSE_STATES, ids=["nofuse", "fuse"])
def fused(request: pytest.FixtureRequest) -> Iterator[bool]:
    """Toggle `fuse.enable()` for a test and always disable afterward.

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
    Pair = collections.namedtuple("Pair", ["a", "b"])
    if func_name == "lexsort":
        tup = Pair(np.array([2, 1, 2, 0]), np.array([10, 20, 5, 30]))
    else:
        tup = Pair(np.arange(6.0).reshape(2, 3), np.arange(6.0, 12.0).reshape(2, 3))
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
    Pair = collections.namedtuple("Pair", ["a", "b"])
    if func_name == "lexsort":
        a_np, b_np = np.array([2, 1, 2, 0]), np.array([10, 20, 5, 30])
    else:
        a_np = np.arange(6.0).reshape(2, 3)
        b_np = np.arange(6.0, 12.0).reshape(2, 3)
    expected = getattr(np, func_name)(Pair(a_np, b_np))
    actual = np.asarray(getattr(lnp, func_name)(Pair(lnp.asarray(a_np), lnp.asarray(b_np))))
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
