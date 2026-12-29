"""Regression tests for issue #683 in the lazy layer.

Covers both bugs reported in issue #683:

1. `np.nonzero`, `mask.nonzero()`, `np.flatnonzero`, and boolean indexing on
   large already-computed lazy arrays keeping the `UNKNOWN_FLOOR` (~2**40)
   stand-in in their reported `len`/`shape`/`size` when `made_now` runs.
2. Shared intermediates read by both an untiled comparison (or another group)
   and a composite fused tile being placed in `planned.inner` and skipped, so
   comparisons silently read `None` or raise `TypeError`, or a flagged sibling
   leaves a second group reading `None`.

Both bugs are exercised with both the pure Python path and the `hotkernels._core`
C extension directly (without relying on `prototypes/lazy/build_core.py`, which
requires `clang`).
"""
from __future__ import annotations

import gc
import warnings
from typing import Any, Callable, Iterator

import numpy
import pytest

import hotkernels
from hotkernels import _core as hotkernels_core
from hotkernels.lazy import array, evaluate, fuse, get_lazy, graph, record_graphs

# Array sizes >= `fuse.MIN_ELEMENTS` (32,768) so fusion and deferred planning run.
IMAGE_SHAPE = (300, 400)
LARGE_SIZE = 40_000
SHAPE_1D = (40_000,)
SHAPE_3D = (40, 40, 30)
ZERO_ROW_SHAPE = (0, 40_000)
MASK_THRESHOLD = 2.0
SEED_IMAGE = 1
SEED_DATA = 0
SEED_ALT_A = 10
SEED_ALT_B = 11
SEED_ALT_C = 12
SEED_ALT_D = 13
REPEATS = 2
CORE_MODES = ("python", "c")


@pytest.fixture(params=CORE_MODES)
def lazy_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Enable fusion and select pure Python or `hotkernels._core` for a test.

    Args:
        request: Pytest fixture request carrying `"python"` or `"c"`.

    Yields:
        `(lazy_numpy_module, mode)` where `mode` is `"python"` or `"c"`.
    """
    mode: str = request.param
    before_core = array._core
    fuse._flagged.clear()
    graph._logged.clear()
    if graph._pending:
        gc.collect()
    array.views_stand_alone(False)
    if mode == "c":
        array.use_core(hotkernels_core)
        assert array.core_in_use()
    else:
        array.use_core(None)
        assert not array.core_in_use()
    assert fuse.enable()
    fuse.STATS.reset()
    try:
        yield get_lazy(), mode
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array.use_core(before_core)
        if graph._pending:
            gc.collect()


def _same_bits(expected: Any, got: Any) -> bool:
    """Return whether two array-like results match in dtype, shape, and raw bytes.

    Args:
        expected: Reference NumPy result.
        got: Result produced by the lazy layer.

    Returns:
        True when dtype, shape, and byte representation are identical.
    """
    exp_arr = numpy.asarray(expected)
    got_arr = numpy.asarray(got)
    return exp_arr.dtype == got_arr.dtype and exp_arr.shape == got_arr.shape and exp_arr.tobytes() == got_arr.tobytes()


def _assert_no_overlap_and_roots_outside_inner(recording: Any) -> None:
    """Assert every recorded fused group keeps roots out of `inner` and `inner` sets disjoint.

    Args:
        recording: Recording object yielded by `record_graphs()`.
    """
    seen_inner: set[int] = set()
    all_roots: set[int] = set()
    all_inner: set[int] = set()
    for recorded_graph in recording.graphs:
        graph_inner: set[int] = set()
        graph_roots: set[int] = set()
        for group in recorded_graph.fusion:
            inner_set = set(group.inner)
            assert group.root not in inner_set
            assert not (graph_inner & inner_set), f"duplicate inner node across groups: {graph_inner & inner_set}"
            graph_inner.update(inner_set)
            graph_roots.add(group.root)
        assert not (graph_roots & graph_inner), f"group root marked inner: {graph_roots & graph_inner}"
        seen_inner.update(graph_inner)
        all_roots.update(graph_roots)
        all_inner.update(graph_inner)
    assert not (all_roots & all_inner)


def _guarded(np: Any, a: Any, b: Any, c: Any) -> Any:
    """Compute `np.where(z == 0, 0.5, z * c)` for `z = a - b`."""
    z = a - b
    return np.where(z == 0, 0.5, z * c)


def _gated(np: Any, a: Any, b: Any, c: Any) -> Any:
    """Compute `np.where(z > 0, c * z, 0.0)` for `z = a - b`."""
    z = a - b
    return np.where(z > 0, c * z, 0.0)


def _inverse_norm(np: Any, a: Any, b: Any, _c: Any) -> Any:
    """Compute `np.where(n == 0, 0.0, 1.0 / n)` for `n = np.sqrt(a * a + b * b)`."""
    n = np.sqrt(a * a + b * b)
    return np.where(n == 0, 0.0, 1.0 / n)


def _flagged_shared(np: Any, a: Any, b: Any, c: Any) -> Any:
    """Share `v = a - b` between `np.sqrt(v)` (which can warn) and `v + c`."""
    v = a - b
    u1 = np.sqrt(v)
    u2 = v + c
    return np.where(u1 == 0, 0.0, u2)


def _chain_shared(np: Any, a: Any, b: Any, c: Any) -> Any:
    """Share multi-op chain `v2 = (a - b) * 2.0` between `np.sqrt(v2)` and `v2 + c`."""
    v1 = a - b
    v2 = v1 * 2.0
    u1 = np.sqrt(v2)
    u2 = v2 + c
    return np.where(u1 == 0, 0.0, u2)


def _single_group_two_readers(np: Any, a: Any, b: Any, c: Any, d: Any) -> Any:
    """Share `z = a * b` inside one expression with no untiled reader."""
    z = a * b
    return (z + c) * (z - d)


def _single_group_where_le(np: Any, a: Any, b: Any, c: Any) -> Any:
    """Share `z = a - b` between `where(le(V0, S0), V1, V2)` condition and branch."""
    z = a - b
    return np.where(z <= 0.5, z * c, a)


def test_nonzero_computed_2d_exact_repro(lazy_env: tuple[Any, str]) -> None:
    """Verify `np.nonzero(mask)` reports the real length after `mask.any()` on a 2-D array.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, mode = lazy_env
    raw = numpy.random.default_rng(SEED_IMAGE).standard_normal(IMAGE_SHAPE)
    exp_mask = raw > MASK_THRESHOLD
    exp_rows, exp_cols = numpy.nonzero(exp_mask)

    for _ in range(REPEATS):
        img = np.asarray(raw)
        mask = img > MASK_THRESHOLD
        assert bool(mask.any()) == bool(exp_mask.any())
        rows, cols = np.nonzero(mask)
        if mode == "c":
            assert not rows._node.pending
            assert not cols._node.pending
        assert len(rows) == len(exp_rows)
        assert len(cols) == len(exp_cols)
        assert rows.shape == exp_rows.shape
        assert cols.shape == exp_cols.shape
        assert rows.size == exp_rows.size
        assert cols.size == exp_cols.size
        assert _same_bits(exp_rows, [int(v) for v in rows])
        assert _same_bits(exp_cols, [int(v) for v in cols])
        assert list(zip(map(int, rows), map(int, cols))) == list(zip(exp_rows.tolist(), exp_cols.tolist()))
        assert _same_bits(exp_rows, rows.gather())
        assert _same_bits(exp_cols, cols.gather())


@pytest.mark.parametrize(
    "shape,kind",
    [
        (SHAPE_1D, "random"),
        (SHAPE_3D, "random"),
        (SHAPE_1D, "all_false"),
        (SHAPE_1D, "all_true"),
    ],
)
def test_nonzero_shapes_and_method_form(lazy_env: tuple[Any, str], shape: tuple[int, ...], kind: str) -> None:
    """Check `np.nonzero`, `mask.nonzero()`, and pending masks across dimensions and densities.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
        shape: Shape of the test mask (at least `fuse.MIN_ELEMENTS` elements).
        kind: Distribution kind (`"random"`, `"all_false"`, or `"all_true"`).
    """
    np, mode = lazy_env
    if kind == "all_false":
        raw_mask = numpy.zeros(shape, dtype=bool)
    elif kind == "all_true":
        raw_mask = numpy.ones(shape, dtype=bool)
    else:
        raw_mask = numpy.random.default_rng(SEED_IMAGE).standard_normal(shape) > 1.0
    expected = numpy.nonzero(raw_mask)

    # Computed mask via np.nonzero and mask.nonzero()
    mask = np.asarray(raw_mask)
    assert bool(mask.any()) == bool(raw_mask.any())
    for got in (np.nonzero(mask), mask.nonzero()):
        assert len(got) == len(expected)
        for exp_part, got_part in zip(expected, got):
            if mode == "c":
                assert not got_part._node.pending
            assert got_part.shape == exp_part.shape
            assert len(got_part) == len(exp_part)
            assert got_part.size == exp_part.size
            assert _same_bits(exp_part, got_part.gather())

    # Pending mask (without calling .any() first)
    pending_mask = np.asarray(raw_mask.astype(numpy.float64)) > 0.5
    got_pending = np.nonzero(pending_mask)
    for exp_part, got_part in zip(expected, got_pending):
        assert len(got_part) == len(exp_part)
        assert got_part.shape == exp_part.shape
        assert _same_bits(exp_part, got_part.gather())


def test_flatnonzero_and_bool_index_observed_and_plain(lazy_env: tuple[Any, str]) -> None:
    """Verify `np.flatnonzero(mask)` and `a[mask]` settle their shape both plain and recorded.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, mode = lazy_env
    raw = numpy.random.default_rng(SEED_IMAGE).standard_normal(LARGE_SIZE)
    raw_mask = raw > 0.5
    exp_flat = numpy.flatnonzero(raw_mask)
    exp_sel = raw[raw_mask]

    for observed in (False, True):
        def run() -> tuple[Any, Any]:
            """Run flatnonzero and boolean indexing on a computed mask."""
            a = np.asarray(raw)
            mask = np.asarray(raw_mask)
            flat = np.flatnonzero(mask)
            sel = a[mask]
            if mode == "c" and not observed and isinstance(flat, array.LazyArray):
                assert not flat._node.pending
            if mode == "c" and not observed and isinstance(sel, array.LazyArray):
                assert not sel._node.pending
            assert flat.shape == exp_flat.shape
            assert len(flat) == len(exp_flat)
            assert flat.size == exp_flat.size
            assert sel.shape == exp_sel.shape
            assert len(sel) == len(exp_sel)
            assert sel.size == exp_sel.size
            got_flat = flat.gather() if isinstance(flat, array.LazyArray) else flat
            got_sel = sel.gather() if isinstance(sel, array.LazyArray) else sel
            return got_flat, got_sel

        if observed:
            with record_graphs():
                got_flat, got_sel = run()
        else:
            got_flat, got_sel = run()
        assert _same_bits(exp_flat, got_flat)
        assert _same_bits(exp_sel, got_sel)


def test_zero_axis_paired_with_unknown_mask_axis(lazy_env: tuple[Any, str]) -> None:
    """Ensure a shape pairing a zero axis with an unknown mask axis reports the real shape.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a = numpy.zeros(ZERO_ROW_SHAPE, dtype=numpy.float64)
    raw_mask = numpy.random.default_rng(SEED_IMAGE).standard_normal(LARGE_SIZE) > 0.5
    expected = raw_a[:, raw_mask]

    for _ in range(REPEATS):
        a = np.asarray(raw_a)
        mask = np.asarray(raw_mask)
        res = a[:, mask]
        assert res.shape == expected.shape
        assert res.size == expected.size
        got = res.gather() if isinstance(res, array.LazyArray) else res
        assert _same_bits(expected, got)


@pytest.mark.parametrize(
    "fn",
    [_guarded, _gated, _inverse_norm],
    ids=["guarded", "gated", "inverse_norm"],
)
def test_shared_intermediate_comparison_and_fused_step(
    lazy_env: tuple[Any, str],
    fn: Callable[[Any, Any, Any, Any], Any],
) -> None:
    """Check issue #683 bug 2 reproducers match NumPy bit-for-bit across warm repeats.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
        fn: Expression function sharing an intermediate between a comparison and a fused step.
    """
    np, _mode = lazy_env
    raw_a, raw_b, raw_c = numpy.round(
        numpy.random.default_rng(SEED_DATA).standard_normal((3, LARGE_SIZE)) * 2.0
    )
    with numpy.errstate(divide="ignore"):
        expected = fn(numpy, raw_a, raw_b, raw_c)
        for _ in range(REPEATS):
            got = fn(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
            assert _same_bits(expected, got)


def test_inverse_norm_default_divide_warn(lazy_env: tuple[Any, str]) -> None:
    """Verify `inverse_norm` matches NumPy and emits its warning under `divide='warn'`.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a, raw_b, raw_c = numpy.round(
        numpy.random.default_rng(SEED_DATA).standard_normal((3, LARGE_SIZE)) * 2.0
    )
    with numpy.errstate(divide="warn"), warnings.catch_warnings(record=True) as exp_warns:
        warnings.simplefilter("always")
        expected = _inverse_norm(numpy, raw_a, raw_b, raw_c)

    for _ in range(REPEATS):
        with numpy.errstate(divide="warn"), warnings.catch_warnings(record=True) as got_warns:
            warnings.simplefilter("always")
            got = _inverse_norm(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
        assert _same_bits(expected, got)
        assert any("divide by zero" in str(w.message) for w in exp_warns)
        assert any("divide by zero" in str(w.message) for w in got_warns)


@pytest.mark.parametrize("op_name", ["eq", "ne", "gt", "lt", "ge", "le"])
@pytest.mark.parametrize("dtype", [numpy.float64, numpy.float32])
def test_shared_intermediate_all_comparisons_and_dtypes(
    lazy_env: tuple[Any, str],
    op_name: str,
    dtype: Any,
) -> None:
    """Verify all six comparison operators work with a shared intermediate in float64 and float32.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
        op_name: Name of the NumPy comparison ufunc (`eq`, `ne`, `gt`, `lt`, `ge`, `le`).
        dtype: Element dtype (`numpy.float64` or `numpy.float32`).
    """
    np, _mode = lazy_env
    cmp_ops = {
        "eq": lambda x, y: x == y,
        "ne": lambda x, y: x != y,
        "gt": lambda x, y: x > y,
        "lt": lambda x, y: x < y,
        "ge": lambda x, y: x >= y,
        "le": lambda x, y: x <= y,
    }
    cmp_fn = cmp_ops[op_name]
    raw_a, raw_b, raw_c = numpy.round(
        numpy.random.default_rng(SEED_DATA).standard_normal((3, LARGE_SIZE)) * 2.0
    ).astype(dtype)

    def expr(mod: Any, a: Any, b: Any, c: Any) -> Any:
        """Compute `np.where(cmp(z, 0), 0.5, z * c)` with `z = a - b`."""
        z = a - b
        return mod.where(cmp_fn(z, dtype(0)), dtype(0.5), z * c)

    expected = expr(numpy, raw_a, raw_b, raw_c)
    for _ in range(REPEATS):
        got = expr(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
        assert _same_bits(expected, got)


def test_recorded_plan_disjoint_and_fuses_inverse_norm(lazy_env: tuple[Any, str]) -> None:
    """Verify recorded plans have no root-in-inner overlap and fuse `sqrt(a*a + b*b)` once.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a, raw_b, raw_c = numpy.round(
        numpy.random.default_rng(SEED_DATA).standard_normal((3, LARGE_SIZE)) * 2.0
    )

    with numpy.errstate(divide="ignore"):
        with record_graphs() as rec_guarded:
            got_guarded = _guarded(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
        assert _same_bits(_guarded(numpy, raw_a, raw_b, raw_c), got_guarded)
        _assert_no_overlap_and_roots_outside_inner(rec_guarded)

        with record_graphs() as rec_inv:
            got_inv = _inverse_norm(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
        assert _same_bits(_inverse_norm(numpy, raw_a, raw_b, raw_c), got_inv)
        _assert_no_overlap_and_roots_outside_inner(rec_inv)
        kernels = [name for g in rec_inv.graphs for fg in g.fusion for name in fg.kernels]
        assert any("sqrt_add_sq" in name for name in kernels), kernels
        assert sum("add_sq" in name for name in kernels) == 1, kernels


def test_flagged_sibling_shared_intermediate(lazy_env: tuple[Any, str]) -> None:
    """Verify a flagged sibling group does not leave another group reading `None`.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a = numpy.random.default_rng(SEED_ALT_A).standard_normal(LARGE_SIZE)
    raw_b = numpy.random.default_rng(SEED_ALT_B).standard_normal(LARGE_SIZE)
    raw_c = numpy.random.default_rng(SEED_ALT_C).standard_normal(LARGE_SIZE)

    with numpy.errstate(invalid="warn"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _flagged_shared(numpy, raw_a, raw_b, raw_c)
        # First call flags `u1`'s origin; second call skips fusing `u1`.
        for _ in range(REPEATS):
            with record_graphs() as rec:
                got = _flagged_shared(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
            assert _same_bits(expected, got)
            _assert_no_overlap_and_roots_outside_inner(rec)


def test_multi_op_shared_upstream_chain_stays_fused(lazy_env: tuple[Any, str]) -> None:
    """Verify a shared multi-op chain between two groups stays fused as one barrier group.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a = numpy.random.default_rng(SEED_ALT_A).standard_normal(LARGE_SIZE)
    raw_b = numpy.random.default_rng(SEED_ALT_B).standard_normal(LARGE_SIZE)
    raw_c = numpy.random.default_rng(SEED_ALT_C).standard_normal(LARGE_SIZE)

    with numpy.errstate(invalid="warn"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _chain_shared(numpy, raw_a, raw_b, raw_c)
        # Inspect the fusion plan directly without `record_graphs()` holding the caller's frame.
        res = _chain_shared(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c))
        todo = evaluate._needed([res._node])
        plan = fuse._plan_nodes(todo, dry_run=True)
        assert plan is not None
        assert not (set(plan.groups) & plan.inner)
        seen_members: set[int] = set()
        for group in plan.groups.values():
            member_ids = {m.number for m in getattr(group, "members", ())}
            assert not (seen_members & member_ids)
            seen_members.update(member_ids)
        # `v2 = (a - b) * 2.0` should stay fused as a single barrier group with `v1` in `inner`.
        assert any(len(getattr(group, "members", ())) == 1 for group in plan.groups.values())
        assert _same_bits(expected, res.gather())
        for _ in range(REPEATS):
            with record_graphs() as rec:
                got = _chain_shared(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c)).gather()
            assert _same_bits(expected, got)
            _assert_no_overlap_and_roots_outside_inner(rec)


def test_single_group_two_readers_preserved(lazy_env: tuple[Any, str]) -> None:
    """Verify single-group `two-readers` fusion still fuses into one group with no regression.

    Args:
        lazy_env: `(lazy_module, mode)` fixture tuple.
    """
    np, _mode = lazy_env
    raw_a = numpy.random.default_rng(SEED_ALT_A).standard_normal(LARGE_SIZE)
    raw_b = numpy.random.default_rng(SEED_ALT_B).standard_normal(LARGE_SIZE)
    raw_c = numpy.random.default_rng(SEED_ALT_C).standard_normal(LARGE_SIZE)
    raw_d = numpy.random.default_rng(SEED_ALT_D).standard_normal(LARGE_SIZE)

    exp_two = _single_group_two_readers(numpy, raw_a, raw_b, raw_c, raw_d)
    res_two = _single_group_two_readers(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c), np.asarray(raw_d))
    todo_two = evaluate._needed([res_two._node])
    plan_two = fuse._plan_nodes(todo_two, dry_run=True)
    assert plan_two is not None
    assert len(plan_two.groups) == 1
    assert len(plan_two.inner) >= 1
    assert _same_bits(exp_two, res_two.gather())

    exp_where = _single_group_where_le(numpy, raw_a, raw_b, raw_c)
    res_where = _single_group_where_le(np, np.asarray(raw_a), np.asarray(raw_b), np.asarray(raw_c))
    todo_where = evaluate._needed([res_where._node])
    plan_where = fuse._plan_nodes(todo_where, dry_run=True)
    assert plan_where is not None
    assert len(plan_where.groups) == 1
    assert len(plan_where.inner) >= 1
    assert _same_bits(exp_where, res_where.gather())
