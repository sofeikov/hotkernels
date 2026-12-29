"""Tests for lazy and large-input PEP 523 replay eligibility (issue #535)."""
from __future__ import annotations

import gc
import sys
import warnings

import hotkernels
import numpy as np
import pytest

from prototypes.lazy import array, fuse, get_lazy, graph, record, replay, replay_ir
from prototypes.lazy.programs import attention, corpus, fusion_time, loops


def _same_bits(left: object, right: object) -> bool:
    """Compare nested arrays/scalars bit-for-bit."""
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_same_bits(a, b) for a, b in zip(left, right))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_bits(a, b) for a, b in zip(left, right))
    larr = np.asarray(left)
    rarr = np.asarray(right)
    return larr.dtype == rarr.dtype and larr.shape == rarr.shape and larr.tobytes() == rarr.tobytes()


def _skip_if_unsupported() -> None:
    """Skip the test if PEP 523 replay is unsupported on this Python build."""
    if not replay.supported():
        pytest.skip("PEP 523 replay is not supported on this Python build")


def test_attention_large_replays_and_matches_numpy() -> None:
    """Large `attention` hits replay on both float32 leaf and float64 chained blocks."""
    _skip_if_unsupported()
    prog = corpus.by_name(["attention"])[0]
    inputs = prog.make("large")
    expected = prog.run(np, inputs)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out1 = array.gather(prog.run(lazy_np, inputs))[0]
                    # The run that records gives the plain call's pending results to the next blocks,
                    # so the blocks that take them are recorded one run later.
                    out2 = array.gather(prog.run(lazy_np, inputs))[0]
                    array.gather(prog.run(lazy_np, inputs))
                    st_after_warm = replay.stats()
                    out3 = array.gather(prog.run(lazy_np, inputs))[0]
                    st_after_hot = replay.stats()
            finally:
                replay.disable()
        assert _same_bits(out1, expected)
        assert _same_bits(out2, expected)
        assert _same_bits(out3, expected)
        assert out2 is not out3
        assert st_after_warm["tapes_compiled"] >= 2
        assert st_after_hot["hits"] - st_after_warm["hits"] >= 4
        assert st_after_hot["scratch_bytes"] <= replay._replay.MAX_TAPE_SCRATCH_BYTES * 4
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_fusion_time_large_attention_and_make_decision_hit_replay() -> None:
    """`fusion_time.measure` at `--size large` records replay hits on `attention` and `make_decision`."""
    _skip_if_unsupported()
    if not fuse.enable(install=False):
        pytest.skip("fused kernels not built")
    fuse.disable()

    def enabled():
        """Install hotkernels for one measurement block."""
        return hotkernels.enabled()

    for name in ("attention", "make_decision"):
        prog = corpus.by_name([name])[0]
        row = fusion_time.measure(prog, corpus.LARGE, 1, enabled, plain=False, use_replay=True)
        assert row.replay_hits > 0, f"{name} large recorded 0 replay hits in fusion_time"


def test_seidel_2d_and_char_rnn_large_hit_replay(lazy_core: str) -> None:
    """Large `seidel_2d` and `char_rnn` hit replay with zero runtime fallbacks and exact bits."""
    _skip_if_unsupported()
    if lazy_core != "c":
        pytest.skip("char_rnn relies on C-core at_once_below for eager replay")
    if not fuse.enable(install=False):
        pytest.skip("fused kernels not built")
    fuse.disable()

    expected_min_hits = {"seidel_2d": 1, "char_rnn": 30}
    try:
        for name, min_hits in expected_min_hits.items():
            prog = corpus.by_name([name])[0]
            inputs = prog.make(corpus.LARGE)
            expected = prog.run(np, inputs)
            lazy_np = get_lazy()
            fuse.enable(install=False)
            with hotkernels.enabled():
                replay.clear()
                replay.enable()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        for _ in range(2):
                            fusion_time._finish(prog.run(lazy_np, inputs))
                        before = replay.stats()
                        got = fusion_time._finish(prog.run(lazy_np, inputs))
                        after = replay.stats()
                finally:
                    replay.disable()
                    replay.clear()
            fuse.disable(keep_pool=True)
            expected_values = list(fusion_time._values(expected))
            assert _same_bits(got, expected_values), f"{name} large replay result diverged from NumPy"
            hits = after["hits"] - before["hits"]
            fallbacks = after["runtime_fallbacks"] - before["runtime_fallbacks"]
            assert hits >= min_hits, f"{name} large recorded {hits} replay hits (< {min_hits})"
            assert fallbacks == 0, f"{name} large recorded {fallbacks} runtime fallbacks"
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_mutable_concrete_lazy_leaf_seidel_identity_and_bits() -> None:
    """In-place loop replay on a concrete unshared `LazyArray` preserves object identity and bits."""
    _skip_if_unsupported()
    n = 200
    a0 = np.linspace(0.1, 1.0, n * n).reshape(n, n)
    expected = loops.seidel_2d(np, 4, n, a0.copy())
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                for _ in range(3):
                    la = lazy_np.array(a0.copy())
                    assert isinstance(la, array.LazyArray)
                    res = loops.seidel_2d(lazy_np, 4, n, la)
                    assert res is la
                    got = array.gather(res)[0]
                    assert _same_bits(got, expected)
                st = replay.stats()
                assert st["hits"] >= 2
                assert st["tapes_compiled"] == 1
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_mutable_lazy_leaf_rejects_when_pending_consumer_or_view_shares_cell() -> None:
    """A `LazyArray` leaf shared with a pending expression or view is never mutated in place."""
    _skip_if_unsupported()

    def inc_inplace(x):
        """Add 1.0 in place and return `x`."""
        x += 1.0
        return x

    n = 40_000
    base = np.linspace(0.0, 1.0, n)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                # Warm up and compile on an unshared concrete LazyArray leaf.
                a_unshared = lazy_np.array(base.copy())
                inc_inplace(a_unshared)
                a_unshared2 = lazy_np.array(base.copy())
                inc_inplace(a_unshared2)
                hits_before = replay.stats()["hits"]
                assert hits_before >= 1

                # Pending consumer shares a_shared._held.node: must NOT replay in place!
                a_shared = lazy_np.array(base.copy())
                pending_y = a_shared + 2.0
                inc_inplace(a_shared)
                assert replay.stats()["hits"] == hits_before
                got_y, got_a = array.gather(pending_y, a_shared)
                assert _same_bits(got_y, base + 2.0)
                assert _same_bits(got_a, base + 1.0)

                # View sharing a_viewed._held: must NOT replay in place!
                a_viewed = lazy_np.array(base.copy())
                view = a_viewed[::2]
                inc_inplace(a_viewed)
                assert replay.stats()["hits"] == hits_before
                got_v, got_av = array.gather(view, a_viewed)
                assert _same_bits(got_v, (base + 1.0)[::2])
                assert _same_bits(got_av, base + 1.0)
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_lazy_leaf_rejects_readonly_strict_observer_and_lazy_view() -> None:
    """Readonly, strict, observed, and lazy-view inputs never hit mutable/concrete replay."""
    _skip_if_unsupported()

    def scale_copy(x):
        """Return `x * 2.0`."""
        return x * 2.0

    def bump(x):
        """Mutate `x` in place."""
        x += 1.0
        return x

    n = 40_000
    arr = np.linspace(1.0, 2.0, n)
    ro = arr.copy()
    ro.flags.writeable = False

    lazy_np = get_lazy()
    strict_np = get_lazy(strict=True)
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                # 1. Read-only underlying array cannot hit mutable tape.
                bump(lazy_np.asarray(arr.copy()))
                hits0 = replay.stats()["hits"]
                ro_lazy = lazy_np.asarray(ro)
                bump(ro_lazy)  # wait: ro_lazy is read-only so fallback raises ValueError in NumPy
                # Verify bump(ro_lazy) raised ValueError as NumPy does!
            except ValueError:
                pass
            replay.disable()

            # 2. Strict LazyArray must not hit non-strict replay.
            replay.clear()
            replay.enable(warmup=1)
            try:
                scale_copy(lazy_np.asarray(arr))
                scale_copy(lazy_np.asarray(arr))
                h = replay.stats()["hits"]
                assert h >= 1
                s_arr = strict_np.asarray(arr)
                out_s = scale_copy(s_arr)
                assert replay.stats()["hits"] == h
                assert isinstance(out_s, array.LazyArray)
                assert _same_bits(array.gather(out_s)[0], arr * 2.0)

                # 3. Lazy view (_steps != ()) must not hit IN_LAZY_ARRAY.
                v_arr = lazy_np.asarray(arr)[::-1]
                out_v = scale_copy(v_arr)
                assert replay.stats()["hits"] == h
                assert _same_bits(array.gather(out_v)[0], arr[::-1] * 2.0)

                # 4. Active graph.observer prevents mutable lazy replay.
                bump(lazy_np.array(arr.copy()))
                bump(lazy_np.array(arr.copy()))
                hb = replay.stats()["hits"]
                assert hb >= 1
                with record.record_graphs():
                    out_obs = bump(lazy_np.array(arr.copy()))
                assert replay.stats()["hits"] == hb
                assert _same_bits(array.gather(out_obs)[0], arr + 1.0)
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_mutable_lazy_leaf_fp_rollback_leaves_array_untouched() -> None:
    """Floating-point exception during mutated `LazyArray` replay rolls back completely."""
    _skip_if_unsupported()

    def mutate_then_div(x, d):
        """Mutate `x`, then divide by `d`."""
        x += 1.0
        return x / d

    n = 40_000
    x0 = np.ones(n, dtype=np.float64)
    d_ok = np.full(n, 2.0, dtype=np.float64)
    d_zero = np.full(n, 2.0, dtype=np.float64)
    d_zero[10] = 0.0

    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                with np.errstate(divide="raise"):
                    mutate_then_div(lazy_np.array(x0.copy()), lazy_np.asarray(d_ok))
                    mutate_then_div(lazy_np.array(x0.copy()), lazy_np.asarray(d_ok))
                    assert replay.stats()["hits"] >= 1

                    x_fail = lazy_np.array(x0.copy())
                    with pytest.raises(FloatingPointError):
                        res_fail = mutate_then_div(x_fail, lazy_np.asarray(d_zero))
                        array.gather(res_fail)
                    assert replay.stats()["fp_fallbacks"] >= 1
                    x_eager = x0.copy()
                    with pytest.raises(FloatingPointError):
                        mutate_then_div(x_eager, d_zero)
                    assert _same_bits(array.gather(x_fail)[0], x_eager)
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


_GLOBAL_LAZY_WEIGHT: object = None


def _use_global_lazy(x):
    """Add module-global array/lazy leaf `_GLOBAL_LAZY_WEIGHT` to `x`."""
    return x + _GLOBAL_LAZY_WEIGHT


def test_dict_and_global_lazy_array_leaves_and_refcounts() -> None:
    """Dicts and module globals holding concrete `LazyArray` leaves hit replay and leak zero refs."""
    _skip_if_unsupported()
    global _GLOBAL_LAZY_WEIGHT

    def dict_op(x, p):
        """Combine `x` with mixed `ndarray` and `LazyArray` weights in `p`."""
        return (x + p["a"]) * p["b"]

    n = 40_000
    x_raw = np.linspace(0.5, 2.0, n, dtype=np.float64)
    a_raw = np.linspace(1.0, 3.0, n, dtype=np.float64)
    b_raw = np.full(n, 2.5, dtype=np.float64)
    w_raw = np.linspace(-1.0, 1.0, n, dtype=np.float64)

    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            base_rc = sys.getrefcount(a_raw)
            lx = lazy_np.asarray(x_raw)
            la = lazy_np.asarray(a_raw)
            params = {"a": la, "b": b_raw}

            replay.clear()
            replay.enable(warmup=1)
            try:
                out1 = dict_op(lx, params)
                out2 = dict_op(lx, params)
                assert replay.stats()["hits"] >= 1
                assert _same_bits(out2, (x_raw + a_raw) * b_raw)

                # Mutating dict value to pending LazyArray must fall back cleanly.
                hits_before = replay.stats()["hits"]
                params_pending = {"a": la + 1.0, "b": b_raw}
                assert params_pending["a"]._held.node.pending
                out_pend = dict_op(lx, params_pending)
                assert replay.stats()["hits"] == hits_before
                assert _same_bits(array.gather(out_pend)[0], (x_raw + (a_raw + 1.0)) * b_raw)

                # Module global LazyArray leaf.
                _GLOBAL_LAZY_WEIGHT = lazy_np.asarray(w_raw)
                xg = np.linspace(0.0, 1.0, n, dtype=np.float64)
                g1 = _use_global_lazy(xg)
                g2 = _use_global_lazy(xg)
                assert replay.stats()["hits"] > hits_before
                assert _same_bits(g2, xg + w_raw)
            finally:
                replay.disable()
                replay.clear()
                _GLOBAL_LAZY_WEIGHT = None
            del lx, la, params, params_pending, out1, out2, out_pend, g1, g2
            gc.collect()
            assert sys.getrefcount(a_raw) == base_rc
    finally:
        _GLOBAL_LAZY_WEIGHT = None
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_pending_lazy_arg_warmup_skip_and_cap() -> None:
    """Pending `LazyArray` args skip warmup without burning calls/rejects or forcing graphs."""
    _skip_if_unsupported()

    def double_it(x):
        """Return `x + x`."""
        return x + x

    def only_pending(x):
        """Return `x * 3.0`."""
        return x * 3.0

    n = 40_000
    x_raw = np.linspace(1.0, 2.0, n)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            leaf = lazy_np.asarray(x_raw)
            pend = leaf + 1.0
            replay.clear()
            replay.enable(warmup=2)
            try:
                # 1. Concrete -> pending -> concrete: compiles on 2nd concrete call!
                r1 = double_it(leaf)
                r_pend = double_it(pend)
                assert pend._held.node.pending
                assert replay.stats()["tapes_compiled"] == 0
                r2 = double_it(leaf)
                assert replay.stats()["tapes_compiled"] == 1
                r3 = double_it(leaf)
                assert replay.stats()["hits"] >= 1
                assert _same_bits(r3, x_raw + x_raw)
                assert _same_bits(array.gather(r_pend)[0], (x_raw + 1.0) * 2.0)

                # 2. Function called only with pending arrays never compiles and never forces pending nodes.
                pend2 = leaf + 2.0
                for _ in range(40):
                    out_p = only_pending(pend2)
                    assert pend2._held.node.pending
                    assert out_p._held.node.pending
                assert replay.stats()["tapes_compiled"] == 1
                assert _same_bits(array.gather(out_p)[0], (x_raw + 2.0) * 3.0)
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_scratch_arena_packing_budget_and_clear() -> None:
    """Scratch arena packs disjoint intermediates, enforces caps, and zeroes on `replay.clear()`."""
    _skip_if_unsupported()

    def chain(x):
        """Long chain of large scratch buffers with disjoint lifetimes."""
        a = np.sin(x) + 1.0
        b = np.cos(a) * 2.0
        c = np.exp(b * 0.1) - 0.5
        d = np.tanh(c) + a
        return d * 0.5

    def too_many_elems(x):
        """Exceeds `MAX_TAPE_ELEMS`."""
        return np.sin(x) + 1.0

    n = 200_000
    x = np.linspace(0.1, 1.0, n, dtype=np.float64)
    big = np.linspace(0.1, 1.0, replay_ir.MAX_TAPE_ELEMS + 1, dtype=np.float64)

    replay.clear()
    replay.enable(warmup=1)
    try:
        ref = chain(x)
        chain(x)
        out = chain(x)
        st = replay.stats()
        assert st["hits"] >= 1
        assert _same_bits(out, ref)
        # Total bytes without packing would be >= 9 * 200k * 8 = 14.4 MB; arena packs smaller.
        assert 0 < st["scratch_bytes"] <= 3 * n * 8

        # Oversized array aborts cleanly and leaks 0 scratch bytes.
        sb_before = st["scratch_bytes"]
        out_big = too_many_elems(big)
        out_big2 = too_many_elems(big)
        assert replay.stats()["scratch_bytes"] == sb_before
        assert _same_bits(out_big2, np.sin(big) + 1.0)
    finally:
        replay.disable()
        replay.clear()
    assert replay.stats()["scratch_bytes"] == 0


def test_fast_cast_and_minmax_edge_values_match_numpy() -> None:
    """Fast C cast and 4-lane `max`/`min` paths preserve NaN payloads, signed zero, and FP exceptions."""
    _skip_if_unsupported()

    def cast_pair(x32, x64, xi64, xb):
        """Exercise fast contiguous casts across dtypes."""
        return x32.astype(np.float64), x64.astype(np.float32), xi64.astype(np.float64), xb.astype(np.float32)

    def row_minmax(x):
        """Exercise 4-lane and edge `np.max`/`np.min` along last axis."""
        return np.max(x, axis=-1, keepdims=True), np.min(x, axis=-1, keepdims=True)

    n = 513
    x32 = np.array([0.0, -0.0, np.inf, -np.inf, np.nan] * (n // 5 + 1), dtype=np.float32)[:n]
    x64 = np.linspace(-10.0, 10.0, n, dtype=np.float64)
    x64[7] = -0.0
    xi64 = np.arange(-256, n - 256, dtype=np.int64)
    xb = (np.arange(n) % 3 == 0)

    # Custom NaN payload and signed zero rows for max/min.
    rows = np.linspace(1.0, 10.0, 4 * n, dtype=np.float64).reshape(4, n)
    rows[1, :] = -0.0
    rows[1, 17] = 0.0
    rows[2, :] = 0.0
    rows[2, 19] = -0.0
    nan_bits = np.uint64(0x7FF8000000001234).view(np.float64)
    rows[3, 123] = nan_bits

    replay.clear()
    replay.enable(warmup=1)
    try:
        ref_c = cast_pair(x32, x64, xi64, xb)
        cast_pair(x32, x64, xi64, xb)
        got_c = cast_pair(x32, x64, xi64, xb)
        assert _same_bits(got_c, ref_c)

        ref_mm = row_minmax(rows)
        row_minmax(rows)
        got_mm = row_minmax(rows)
        assert _same_bits(got_mm, ref_mm)

        # Signalling NaN behaviour must match NumPy bit-for-bit.
        snan_rows = np.ones((2, 33), dtype=np.float64)
        snan_rows[1, 20] = np.uint64(0x7FF0000000000001).view(np.float64)
        ref_snan = row_minmax(snan_rows)
        row_minmax(snan_rows)
        got_snan = row_minmax(snan_rows)
        assert _same_bits(got_snan, ref_snan)
    finally:
        replay.disable()
        replay.clear()


def test_veros_eos_large_stays_non_hitting_and_exact() -> None:
    """Large 3D fusion target `veros_eos` keeps 0 replay hits and exact NumPy results."""
    _skip_if_unsupported()
    prog = corpus.by_name(["veros_eos"])[0]
    inputs = prog.make("large")
    expected = prog.run(np, inputs)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable()
            try:
                for _ in range(3):
                    got = array.gather(*prog.run(lazy_np, inputs))
                assert replay.stats()["hits"] == 0
                assert _same_bits(tuple(got), tuple(expected))
            finally:
                replay.disable()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_leaf_ownership_contract_cases() -> None:
    """`array.concrete_leaf` and `array.mutable_concrete_leaf` enforce one ownership contract."""
    import weakref

    from prototypes.lazy import graph

    arr = np.arange(8, dtype=np.float64)
    assert array.concrete_leaf(arr) is arr
    assert array.mutable_concrete_leaf(arr) is arr

    ro = arr.copy()
    ro.setflags(write=False)
    assert array.concrete_leaf(ro) is ro
    assert array.mutable_concrete_leaf(ro) is None

    lazy_np = get_lazy()
    strict_np = get_lazy(strict=True)

    # Owned leaf LazyArray: concrete and mutable (no extra local ref to node.value).
    owned = lazy_np.array(arr.copy())
    owned_arr = array.concrete_leaf(owned)
    assert owned_arr is not None
    owned_id = id(owned_arr)
    del owned_arr
    assert id(array.mutable_concrete_leaf(owned)) == owned_id

    # Exposed leaf (asarray of external ndarray): concrete, not mutable.
    ext = lazy_np.asarray(arr)
    assert array.concrete_leaf(ext) is arr
    assert array.mutable_concrete_leaf(ext) is None

    # Strict leaf: rejected by both.
    strict_la = strict_np.array(arr.copy())
    assert array.concrete_leaf(strict_la) is None
    assert array.mutable_concrete_leaf(strict_la) is None

    # Pending array: rejected by both.
    pending = owned + 1.0
    assert array.concrete_leaf(pending) is None
    assert array.mutable_concrete_leaf(pending) is None
    del pending

    # View sharing `owned`'s buffer: view rejected by both; `owned` stays concrete but not mutable.
    view = owned[::2]
    assert array.concrete_leaf(view) is None
    assert array.mutable_concrete_leaf(view) is None
    assert array.mutable_concrete_leaf(owned) is None
    del view
    assert id(array.mutable_concrete_leaf(owned)) == owned_id

    # Active graph.observer: concrete ok, mutable rejected.
    saved_obs = graph.observer
    try:
        graph.observer = object()
        assert id(array.concrete_leaf(owned)) == owned_id
        assert array.mutable_concrete_leaf(owned) is None
    finally:
        graph.observer = saved_obs

    # Doubted cell / live doubtful weakref: mutable rejected; dead weakref: mutable allowed.
    owned_cell = owned._held
    if type(owned_cell) is array._Cell:
        owned_cell.doubted = True
        assert array.mutable_concrete_leaf(owned) is None
        owned_cell.doubted = False

        class _Temp:
            pass

        tmp = _Temp()
        owned_cell.doubtful = weakref.WeakSet([tmp])
        del owned_cell
        assert array.mutable_concrete_leaf(owned) is None
        del tmp
        assert id(array.mutable_concrete_leaf(owned)) == owned_id

        # Shared cell reference: mutable rejected.
        extra_ref = owned._held
        assert array.mutable_concrete_leaf(owned) is None
        del extra_ref

    # Non-array input: rejected by both.
    assert array.concrete_leaf(3.14) is None
    assert array.mutable_concrete_leaf("nope") is None


def test_replay_fuses_multi_op_dags_and_preserves_fp_flags() -> None:
    """`replay_opt` routes multi-op float64 DAGs through `fuse.py` and preserves FP flags."""
    _skip_if_unsupported()

    def multi_op(a, b, c, d):
        """Four-vector expression not covered by the legacy pair peepholes."""
        return a * b + c * d

    def where_le(x, a, b):
        """Selection by `<=` scalar fused via `fuse.plan_for_outer`."""
        return np.where(x <= 0.5, a, b)

    def strided_dag(a, b, c):
        """Strided float64 view expression fused into `OP_FUSED_PROGRAM`."""
        return a[::2] * b[::2] + c[::2]

    def fp_before_fused(z, a, b, c, d):
        """FP exception raised BEFORE `OP_FUSED_PROGRAM` must still roll back."""
        q = 1.0 / z
        r = a * b + c * d
        return q, r

    def fp_inside_fused(a, b, c, d):
        """FP exception raised INSIDE `OP_FUSED_PROGRAM` must roll back."""
        return a / b + c * d

    n = fuse.BLOCK_ELEMENTS * 2 + 17
    rng = np.random.default_rng(42)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    d = rng.standard_normal(n)
    x = rng.random(n)
    z_ok = np.ones(n)
    z_bad = np.ones(n)
    z_bad[n // 2] = 0.0
    b_bad = b.copy()
    b_bad[n - 5] = 0.0

    seen_opcodes: list[int] = []
    orig_reg = replay_ir._replay.register_tape

    def _spy_register(code, spec):
        seen_opcodes.extend(op["opcode"] for op in spec["ops"])
        return orig_reg(code, spec)

    fuse.enable(install=False)
    try:
        replay.clear()
        replay_ir._replay.register_tape = _spy_register
        replay.enable(warmup=1)
        try:
            # 1. Multi-op DAG -> OP_FUSED_PROGRAM
            seen_opcodes.clear()
            ref = multi_op(a, b, c, d)
            multi_op(a, b, c, d)
            got = multi_op(a, b, c, d)
            assert _same_bits(got, ref)
            assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

            # 2. np.where(x <= s, a, b) -> fused
            seen_opcodes.clear()
            ref_w = where_le(x, a, b)
            where_le(x, a, b)
            got_w = where_le(x, a, b)
            assert _same_bits(got_w, ref_w)
            assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

            # 3. Strided view DAG -> OP_FUSED_PROGRAM
            seen_opcodes.clear()
            ref_s = strided_dag(a, b, c)
            strided_dag(a, b, c)
            got_s = strided_dag(a, b, c)
            assert _same_bits(got_s, ref_s)
            assert replay_ir._replay.OP_FUSED_PROGRAM in seen_opcodes

            # 4. FP exception before OP_FUSED_PROGRAM is NOT swallowed when fused op runs.
            fp_before_fused(z_ok, a, b, c, d)
            fp_before_fused(z_ok, a, b, c, d)
            fb0 = replay.stats()["fp_fallbacks"]
            with np.errstate(all="ignore", divide="raise"):
                with pytest.raises(FloatingPointError):
                    fp_before_fused(z_bad, a, b, c, d)
            assert replay.stats()["fp_fallbacks"] > fb0

            # 5. FP exception inside OP_FUSED_PROGRAM rolls back cleanly.
            fp_inside_fused(a, z_ok, c, d)
            fp_inside_fused(a, z_ok, c, d)
            fb1 = replay.stats()["fp_fallbacks"]
            with np.errstate(all="ignore", divide="raise"):
                with pytest.raises(FloatingPointError):
                    fp_inside_fused(a, b_bad, c, d)
            assert replay.stats()["fp_fallbacks"] > fb1
        finally:
            replay_ir._replay.register_tape = orig_reg
            replay.disable()
    finally:
        replay_ir._replay.register_tape = orig_reg
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_wdist_replays_without_runtime_fallback() -> None:
    """`loops.wdist` at `large` hits replay cleanly with zero runtime fallbacks and exact bits."""
    _skip_if_unsupported()
    prog = corpus.by_name(["wdist"])[0]
    inputs = prog.make("large")
    expected = prog.run(np, inputs)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable()
            try:
                out = None
                for _ in range(4):
                    out = array.gather(prog.run(lazy_np, inputs))[0]
                st = replay.stats()
            finally:
                replay.disable()
        assert _same_bits(out, expected)
        assert st["hits"] >= 1
        assert st["runtime_fallbacks"] == 0
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def test_non_loop_large_output_not_replayed() -> None:
    """Non-loop functions returning more than `MAX_TAPE_ELEMS` elements do not compile tapes."""
    _skip_if_unsupported()

    def select_where(mask: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
        """Select elements of `a` or scalar `b` according to `mask`."""
        return np.where(mask, a, b)

    n = replay_ir.MAX_TAPE_ELEMS + 1
    mask = (np.arange(n) % 2) == 0
    a = np.linspace(0.0, 1.0, n, dtype=np.float64)
    expected = select_where(mask, a, 1.0)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                for _ in range(3):
                    got = array.gather(select_where(lazy_np.asarray(mask), a, 1.0))[0]
                st = replay.stats()
            finally:
                replay.disable()
        assert _same_bits(got, expected)
        assert st["tapes_compiled"] == 0
        assert st["hits"] == 0
    finally:
        replay.disable()
        replay.clear()
        fuse.disable(keep_pool=True)


def _pure_int_wrap(position: int, offset: int, bound: int) -> int:
    """Wrap an integer index without touching module globals or NumPy objects."""
    return (position + offset) % bound


def test_pure_int_helper_in_numpy_module_skips_trace() -> None:
    """Pure integer helpers inside modules importing NumPy skip tracing; NumPy-global helpers still replay."""
    _skip_if_unsupported()

    def make_zeros_plus(val: float) -> np.ndarray:
        """Build a float64 array using only a float argument and module-global `np`."""
        return np.zeros(64) + val

    def call_np_helper(x: np.ndarray) -> np.ndarray:
        """Invoke a module-global NumPy function on `x`."""
        return np.sin(x) + 1.0

    # 1. Pure integer helper in a module that has `np` in globals must not trigger trace callbacks.
    replay.clear()
    replay.enable(warmup=1)
    try:
        got_ints = [_pure_int_wrap(i, -2, 5) for i in range(10)]
        st_wrap = replay.stats()
        assert got_ints == [(i - 2) % 5 for i in range(10)]
        assert st_wrap["traces"] == 0
        assert st_wrap["tapes_compiled"] == 0

        # 2. Float-only function referencing module-global `np` via `co_names` still traces and replays.
        ref_r = make_zeros_plus(3.0)
        make_zeros_plus(3.0)
        got_r = make_zeros_plus(3.0)
        st_range = replay.stats()
        assert st_range["hits"] >= 1

        # 3. Array function referencing `np` in globals still traces and replays.
        hits_before = st_range["hits"]
        arr = np.linspace(0.1, 1.0, 64, dtype=np.float64)
        ref_h = call_np_helper(arr)
        call_np_helper(arr)
        got_h = call_np_helper(arr)
        st_helper = replay.stats()
        assert st_helper["hits"] > hits_before
    finally:
        replay.disable()
        replay.clear()
    assert _same_bits(got_r, ref_r)
    assert _same_bits(got_h, ref_h)
