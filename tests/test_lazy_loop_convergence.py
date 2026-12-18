"""Convergence of counted-loop replay with large lazy array inputs (#547)."""
from __future__ import annotations

import gc
import sys
import warnings

import numpy as np
import pytest

import hotkernels
from prototypes.lazy import _fused, array, dependences, fuse, get_lazy, outer_loop, replay
from prototypes.lazy.programs import corpus, gray_scott, wave

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="lazy-input replay convergence needs a CPython 3.12-3.14 GIL build",
)


def _same_bits(actual: object, expected: object) -> bool:
    """Compare nested arrays and scalars bit-for-bit.

    Args:
        actual: Value from the lazy/replay path.
        expected: Value from plain NumPy.

    Returns:
        True when types, sizes, dtypes and bytes match.
    """
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and actual.shape == expected.shape
                and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes())
    if isinstance(expected, tuple):
        return (isinstance(actual, tuple) and len(actual) == len(expected)
                and all(_same_bits(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, np.generic):
        return (type(actual) is type(expected)
                and np.asarray(actual).tobytes() == np.asarray(expected).tobytes())
    return type(actual) is type(expected) and actual == expected


def _scaled_loop(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Counted elementwise loop over a vector.

    Args:
        x: Input vector.
        out: Output vector.

    Returns:
        `out`.
    """
    for i in range(x.shape[0]):
        out[i] = x[i] * 2.0 + 1.0
    return out


def _pending_sum(x: np.ndarray) -> float:
    """Counted scalar sum over a vector.

    Args:
        x: Input vector.

    Returns:
        Sum as a Python float.
    """
    total = 0.0
    for i in range(x.shape[0]):
        total = total + x[i]
    return float(total)


def test_replay_accepts_lazy_leaf_array_input_above_at_once_below() -> None:
    """A large lazy leaf argument replays a counted loop without materializing intermediates."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            lazy_x = lazy_np.asarray(x)
            assert isinstance(lazy_x, array.LazyArray)
            out = np.zeros(n)
            expected = _scaled_loop(x, np.zeros(n))
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        got = _scaled_loop(lazy_x, out)
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] >= 1 and st["tapes_compiled"] == 1
        assert _same_bits(got, expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_replay_rejects_pending_lazy_array_and_falls_back_exact() -> None:
    """A pending lazy argument is not forced; replay leaves it to the safe lazy path."""
    x = np.linspace(0.1, 2.0, 40_000)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            pending = lazy_np.asarray(x) * 1.0
            assert isinstance(pending, array.LazyArray)
            assert replay._replay_input_array(pending) is None
            expected = _pending_sum(x)
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    got = _pending_sum(pending)
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] == 0
        assert _same_bits(got, expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_make_decision_large_replays_through_lazy_input() -> None:
    """`make_decision` large reaches its counted-loop tape through the lazy leaf input."""
    program = corpus.by_name(["make_decision"])[0]
    inputs = program.make("large")
    expected = program.run(np, inputs)
    expected = tuple(np.asarray(value) for value in expected)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        got = array.gather(*program.run(lazy_np, inputs))
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] >= 1 and st["tapes_compiled"] == 1
        assert _same_bits(tuple(got), expected)
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


def test_lazy_leaf_replay_does_not_retain_input_references() -> None:
    """Compiled lazy-leaf tapes release extracted input array references after each call."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    base_rc = sys.getrefcount(x)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            lazy_x = lazy_np.asarray(x)
            out = np.zeros(n)
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range(4):
                        _scaled_loop(lazy_x, out)
                assert replay.stats()["hits"] >= 1
                del lazy_x
                gc.collect()
                assert sys.getrefcount(x) == base_rc
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()

def test_lazy_array_c_extraction_direct_held_and_plain_fallback() -> None:
    """C `IN_LAZY_ARRAY` extracts direct-held `LazyArray`s and `ndarray`s without leaking refs."""
    n = 40_000
    x = np.linspace(0.1, 2.0, n)
    base_rc = sys.getrefcount(x)
    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            leaf = lazy_np.asarray(x)
            # Construct a direct-ndarray `_held` LazyArray (matching C core's VALUED form).
            direct_lazy = array.LazyArray.__new__(array.LazyArray)
            direct_lazy._held = x
            direct_lazy._steps = ()
            direct_lazy._seen = None
            pending = leaf * 1.0
            out = np.zeros(n)
            expected = _scaled_loop(x, np.zeros(n))

            replay.clear()
            replay.enable(warmup=1)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _assert_bit_exact_arr = _scaled_loop(leaf, out)
                    assert _same_bits(_assert_bit_exact_arr, expected)
                    # Hit via Cell-backed LazyArray, direct-held LazyArray, and plain ndarray.
                    assert _same_bits(_scaled_loop(leaf, out), expected)
                    assert _same_bits(_scaled_loop(direct_lazy, out), expected)
                    assert _same_bits(_scaled_loop(x, out), expected)
                    st_before_pending = replay.stats()
                    assert st_before_pending["hits"] >= 3
                    assert st_before_pending["tapes_compiled"] == 1
                    # Pending LazyArray must be rejected cleanly without executing tape or crash.
                    got_pending = _scaled_loop(pending, np.zeros(n))
                    assert _same_bits(got_pending, expected)
                del leaf, direct_lazy, pending, _assert_bit_exact_arr, got_pending
                gc.collect()
                assert sys.getrefcount(x) == base_rc
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)
        replay.disable()


# Test sizes and constants for `_fused` and `outer_loop` convergence checks (#547).
_SMALL_VEC = 128
_OUTER_VEC = 270_000
_OUTER_GRID = (520, 520)
_WAVE_SIZE = 64
_WAVE_SPACING = 0.05
_GRAY_SCOTT_SIDE = 34
_DIV_ERRSTATE = {"divide": "raise", "over": "ignore", "under": "ignore", "invalid": "ignore"}


def _div_loop_fn(u: np.ndarray, denom: np.ndarray, steps: int) -> np.ndarray:
    """Iteratively update interior of ``u`` with division by ``denom``.

    Args:
        u: Mutable field modified in place across steps.
        denom: Divisor array checked for watched division-by-zero flags.
        steps: Iteration count.

    Returns:
        Updated ``u`` array.
    """
    for _ in range(steps):
        u[1:-1, 1:-1] = (u[:-2, 1:-1] + u[2:, 1:-1]) / denom[1:-1, 1:-1]
    return u


def _independent_loop_fn(a: np.ndarray, b: np.ndarray, steps: int) -> np.ndarray:
    """Repeatedly write an elementwise expression without cross-iteration reads.

    Args:
        a: First read-only input.
        b: Mutable output overwritten each iteration.
        steps: Iteration count.

    Returns:
        ``b``.
    """
    for _ in range(steps):
        b[:] = a * 2.0 + 1.0
    return b


def _recurrence_loop_fn(x: np.ndarray, steps: int) -> np.ndarray:
    """Repeatedly update ``x`` in place at identical offsets across iterations.

    Args:
        x: Mutable array accumulated in place.
        steps: Iteration count.

    Returns:
        ``x``.
    """
    for _ in range(steps):
        x += 0.5
    return x


def test_fused_compile_program_and_run_compiled() -> None:
    """`_fused.compile_program` caches parsed steps, handles shape changes, and enforces guards."""
    fuse.enable(install=False)
    try:
        mul_idx = fuse.LIBRARY["mul(V0,V1)"].index
        add_idx = fuse.LIBRARY["add(S0,V0)"].index
        steps = (
            (mul_idx, 2, 0, 1),
            (add_idx, fuse.RESULT, 2, 0),
        )
        cap = _fused.compile_program(steps, 2, 1)

        # Initial shape + layout cache warm-up.
        a0 = np.linspace(1.0, 2.0, 3 * 64).reshape(3, 64)
        b0 = np.linspace(0.5, 1.5, 3 * 64).reshape(3, 64)
        scalar0 = 0.25
        out0 = np.empty_like(a0)
        rc0 = _fused.run_compiled(cap, (a0, b0, scalar0), out0, fuse.BLOCK_ELEMENTS, 0)
        assert rc0 == 0
        assert _same_bits(out0, a0 * b0 + scalar0)

        # Repeat with same shape/strides to hit the 1-entry layout cache.
        out0b = np.empty_like(a0)
        rc0b = _fused.run_compiled(cap, (a0, b0, scalar0), out0b, fuse.BLOCK_ELEMENTS, 0)
        assert rc0b == 0
        assert _same_bits(out0b, out0)

        # Different shape must miss layout cache and still produce bit-exact output.
        a1 = np.linspace(-1.0, 3.0, 2 * _SMALL_VEC).reshape(2, _SMALL_VEC)
        b1 = np.linspace(2.0, 4.0, 2 * _SMALL_VEC).reshape(2, _SMALL_VEC)
        out1 = np.empty_like(a1)
        rc1 = _fused.run_compiled(cap, (a1, b1, scalar0), out1, fuse.BLOCK_ELEMENTS, 0)
        assert rc1 == 0
        assert _same_bits(out1, a1 * b1 + scalar0)

        # Shifted overlap between output and input must decline cleanly (`-1` DECLINED).
        rc_alias = _fused.run_compiled(cap, (a0[:, :-1], b0[:, :-1], scalar0), a0[:, 1:], fuse.BLOCK_ELEMENTS, 0)
        assert rc_alias == -1

        # Watched divide-by-zero flag aborts cleanly and reports raised flags.
        div_watch = fuse._watched_under(_DIV_ERRSTATE)
        div_idx = fuse.LIBRARY["div(V0,V1)"].index
        div_cap = _fused.compile_program(((div_idx, fuse.RESULT, 0, 1),), 2, 0)
        num = np.ones(64)
        den = np.ones(64)
        den[17] = 0.0
        div_out = np.zeros(64)
        rc_fp = _fused.run_compiled(div_cap, (num, den), div_out, fuse.BLOCK_ELEMENTS, div_watch)
        fp_flags = rc_fp[0] if isinstance(rc_fp, tuple) else rc_fp
        assert (fp_flags & div_watch) != 0
    finally:
        fuse.disable(keep_pool=True)


def test_fused_compile_loop_ops_and_guards() -> None:
    """`_fused.compile_loop` executes program, 1D disjoint column copy, fill, rotate, and nested loops."""
    fuse.enable(install=False)
    try:
        mul_idx = fuse.LIBRARY["mul(S0,V0)"].index
        div_idx = fuse.LIBRARY["div(V0,V1)"].index
        prog_cap = _fused.compile_program(((mul_idx, fuse.RESULT, 0, 0),), 1, 1)

        # Buffers: 0=p (4x6), 1=q (4x6) for swap, 2=den (4x6).
        shape = (4, 6)
        p = np.arange(24.0).reshape(shape)
        q = np.zeros(shape)
        den = np.ones(shape)
        f8 = outer_loop.FLOAT64_BYTES
        views = (
            (0, 0, shape, (6 * f8, f8)),          # 0: full p
            (1, 0, shape, (6 * f8, f8)),          # 1: full q
            (1, 5 * f8, (4,), (6 * f8,)),         # 2: q[:, -1]
            (1, 4 * f8, (4,), (6 * f8,)),         # 3: q[:, -2]
            (0, 0, (4,), (6 * f8,)),              # 4: p[:, 0]
            (2, 0, shape, (6 * f8, f8)),          # 5: full den
        )
        inner_loop = (
            _fused.LOOP_OP_FOR,
            1,
            (
                (_fused.LOOP_OP_FILL, 4, 1),      # p[:, 0] = 3.0
            ),
        )
        outer_step = (
            _fused.LOOP_OP_FOR,
            0,
            (
                (_fused.LOOP_OP_PROGRAM, prog_cap, (0,), ((0, 0),), 1, fuse.BLOCK_ELEMENTS),
                inner_loop,
                (_fused.LOOP_OP_COPY, 2, 3),      # 1D column copy: q[:, -1] = q[:, -2]
                (_fused.LOOP_OP_ROTATE, (1, 0), (0, 1)),
            ),
        )
        cl = _fused.compile_loop((3, views, 2, 2, (outer_step,)))

        ref_p = p.copy()
        ref_q = q.copy()
        for _ in range(3):
            ref_q = ref_p * 2.0
            ref_p[:, 0] = 3.0
            ref_q[:, -1] = ref_q[:, -2]
            ref_p, ref_q = ref_q, ref_p

        run_p = p.copy()
        run_q = q.copy()
        status, perm = _fused.run_loop(cl, [run_p, run_q, den], (2.0, 3.0), (3, 2), 0)
        assert status == 0 and perm == (1, 0, 2)
        final_p = [run_p, run_q, den][perm[0]]
        final_q = [run_p, run_q, den][perm[1]]
        assert _same_bits(final_p, ref_p)
        assert _same_bits(final_q, ref_q)

        # Read-only written buffer must decline cleanly (`-1`).
        ro_p = p.copy()
        ro_p.setflags(write=False)
        rc_ro, perm_ro = _fused.run_loop(cl, [ro_p, q.copy(), den], (2.0, 3.0), (3, 2), 0)
        assert rc_ro == -1 and perm_ro is None

        # Watched FP exception inside loop returns non-zero mask without altering read-only inputs.
        div_cap = _fused.compile_program(((div_idx, fuse.RESULT, 0, 1),), 2, 0)
        err_loop = (
            _fused.LOOP_OP_FOR,
            0,
            ((_fused.LOOP_OP_PROGRAM, div_cap, (0, 2), (), 1, fuse.BLOCK_ELEMENTS),),
        )
        cl_err = _fused.compile_loop((3, views[:2] + views[5:], 0, 1, (err_loop,)))
        div_watch = fuse._watched_under(_DIV_ERRSTATE)
        bad_den = np.ones(shape)
        bad_den[2, 3] = 0.0
        out_shadow = np.full(shape, 7.0)
        rc_err, _ = _fused.run_loop(cl_err, [p.copy(), out_shadow, bad_den], (), (2,), div_watch)
        assert (rc_err & div_watch) != 0
    finally:
        fuse.disable(keep_pool=True)


def test_outer_loop_classifications() -> None:
    """`classify_outer_loop` and `replay.loop_classes` report independent, recurrence, and stencil."""
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                # 1. Independent loop above `MAX_TAPE_ELEMS`: overwrite from untouched input.
                a = np.linspace(0.0, 1.0, _OUTER_VEC)
                b = np.zeros(_OUTER_VEC)
                ref_b = _independent_loop_fn(a, np.zeros(_OUTER_VEC), 3)
                replay.clear()
                got_b = _independent_loop_fn(a, b, 3)
                assert _same_bits(got_b, ref_b)
                assert replay.loop_classes(_independent_loop_fn.__code__) == [dependences.INDEPENDENT]
                ind_cls = replay.loop_classifications(_independent_loop_fn.__code__)
                assert len(ind_cls) == 1 and not ind_cls[0].dependence

                # 2. Recurrence loop above `MAX_TAPE_ELEMS`: in-place same-offset accumulation.
                x = np.linspace(0.0, 1.0, _OUTER_VEC)
                ref_x = _recurrence_loop_fn(x.copy(), 3)
                replay.clear()
                got_x = _recurrence_loop_fn(x, 3)
                assert _same_bits(got_x, ref_x)
                assert replay.loop_classes(_recurrence_loop_fn.__code__) == [dependences.RECURRENCE]
                assert replay.loop_classifications(_recurrence_loop_fn.__code__)[0].dependence

                # 3. Stencil loop above `MAX_TAPE_ELEMS`: shifted neighbor reads with mutation.
                u_ref = np.linspace(0.0, 1.0, _OUTER_GRID[0] * _OUTER_GRID[1]).reshape(_OUTER_GRID)
                den = np.full(_OUTER_GRID, 2.0)
                expected = _div_loop_fn(u_ref.copy(), den, 3)
                u_run = u_ref.copy()
                replay.clear()
                got = _div_loop_fn(u_run, den, 3)
                assert _same_bits(got, expected)
                assert replay.loop_classes(_div_loop_fn.__code__) == [dependences.STENCIL]
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)


def test_wave_small_and_dynamic_steps_replay_bit_exact() -> None:
    """`wave.solve` converges to one outer-loop plan that handles changing `steps` without recompile."""
    rng = np.random.default_rng(7)
    initial = rng.standard_normal((_WAVE_SIZE, _WAVE_SIZE))
    initial[0, :] = initial[-1, :] = initial[:, 0] = initial[:, -1] = 0.0
    lazy_np = get_lazy()

    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                expected_20 = wave.solve(np, initial, _WAVE_SPACING, 20)
                expected_5 = wave.solve(np, initial, _WAVE_SPACING, 5)
                expected_12 = wave.solve(np, initial, _WAVE_SPACING, 12)

                got_20 = array.gather(wave.solve(lazy_np, initial, _WAVE_SPACING, 20))[0]
                got_5 = array.gather(wave.solve(lazy_np, initial, _WAVE_SPACING, 5))[0]
                got_12 = array.gather(wave.solve(lazy_np, initial, _WAVE_SPACING, 12))[0]
                st = replay.stats()
            finally:
                replay.disable()
        assert st["tapes_compiled"] == 1
        assert st["hits"] >= 2
        assert _same_bits(got_20, expected_20)
        assert _same_bits(got_5, expected_5)
        assert _same_bits(got_12, expected_12)
        assert replay.loop_classes(wave.solve.__code__) == [dependences.STENCIL]
    finally:
        fuse.disable(keep_pool=True)


def test_gray_scott_outer_loop_identity_and_bit_exact() -> None:
    """`gray_scott.simulate` replays through outer-loop IR, preserves input identity, and matches bits."""
    rng = np.random.default_rng(11)
    u0 = rng.uniform(0.5, 1.0, (_GRAY_SCOTT_SIDE, _GRAY_SCOTT_SIDE))
    v0 = rng.uniform(0.0, 0.3, (_GRAY_SCOTT_SIDE, _GRAY_SCOTT_SIDE))
    lazy_np = get_lazy()

    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            ref_u, ref_v = gray_scott.simulate(np, u0.copy(), v0.copy(), 6)
            replay.clear()
            replay.enable(warmup=1)
            try:
                for call_idx in range(3):
                    lu = lazy_np.array(u0)
                    lv = lazy_np.array(v0)
                    out_u, out_v = gray_scott.simulate(lazy_np, lu, lv, 6)
                    assert out_u is lu and out_v is lv
                    gu, gv = array.gather(out_u, out_v)
                    assert _same_bits(gu, ref_u)
                    assert _same_bits(gv, ref_v)
                st = replay.stats()
            finally:
                replay.disable()
        assert st["tapes_compiled"] == 1 and st["hits"] == 2
        assert replay.loop_classes(gray_scott.simulate.__code__) == [dependences.STENCIL]
    finally:
        fuse.disable(keep_pool=True)


def test_cavity_flow_nested_outer_loop_bit_exact() -> None:
    """`cavity_flow` compiles its nested `nt`/`nit` loop nest and matches plain NumPy bit-for-bit."""
    program = corpus.by_name(["cavity_flow"])[0]
    from prototypes.lazy.programs.vendor.npbench import cavity_flow_numpy

    lazy_np = get_lazy()
    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            ref_inputs = program.make("small")
            ref_u, ref_v, ref_p = program.run(np, ref_inputs)

            replay.clear()
            replay.enable(warmup=1)
            try:
                for _ in range(3):
                    run_inputs = program.make("small")
                    got_u, got_v, got_p = array.gather(*program.run(lazy_np, run_inputs))
                    assert _same_bits((got_u, got_v, got_p), (ref_u, ref_v, ref_p))
                st = replay.stats()
            finally:
                replay.disable()
        assert st["hits"] == 2 and st["tapes_compiled"] == 1
        assert replay.loop_classes(cavity_flow_numpy.cavity_flow.__code__) == [dependences.STENCIL]
    finally:
        fuse.disable(keep_pool=True)


def test_outer_loop_pending_lazy_input_and_fp_rollback_and_clear() -> None:
    """Pending lazy inputs decline cleanly, watched FP flags fall back safely, refs stay zero, and clear resets."""
    rng = np.random.default_rng(19)
    u_init = rng.uniform(1.0, 2.0, _OUTER_GRID)
    den_good = rng.uniform(1.5, 3.0, _OUTER_GRID)
    den_bad = den_good.copy()
    den_bad[5, 5] = 0.0
    lazy_np = get_lazy()

    fuse.enable(install=False)
    try:
        with hotkernels.enabled():
            replay.clear()
            replay.enable(warmup=1)
            try:
                # 1. Compile cleanly with a concrete array.
                u_ref = _div_loop_fn(u_init.copy(), den_good, 3)
                u_compile = u_init.copy()
                assert _same_bits(_div_loop_fn(u_compile, den_good, 3), u_ref)
                assert replay.stats()["tapes_compiled"] == 1

                # 2. Replay hit while tracking weakref / refcount of transient inputs.
                u_hit = u_init.copy()
                base_rc = sys.getrefcount(u_hit)
                assert _same_bits(_div_loop_fn(u_hit, den_good, 3), u_ref)
                gc.collect()
                assert sys.getrefcount(u_hit) == base_rc
                assert replay.stats()["hits"] >= 1

                # 3. Pending LazyArray above AT_ONCE_BELOW must be declined without mutating `pending` early.
                hits_before_pending = replay.stats()["hits"]
                pending_den = lazy_np.asarray(den_good) * 1.0
                assert replay._replay_input_array(pending_den) is None
                u_pending = u_init.copy()
                got_pending = array.gather(_div_loop_fn(u_pending, pending_den, 3))[0]
                assert _same_bits(got_pending, u_ref)
                assert replay.stats()["hits"] == hits_before_pending

                # 4. Mid-loop watched FP exception must trigger NumPy's FloatingPointError
                #    via clean fallback (and shadow abort before fallback never leaks partial writes).
                u_err = u_init.copy()
                with np.errstate(divide="raise"):
                    with pytest.raises(FloatingPointError):
                        _div_loop_fn(u_err, den_bad, 3)
                assert replay.stats()["runtime_fallbacks"] >= 1

                # 5. `replay.clear()` clears outer-loop stats and stored loop classifications.
                assert replay.loop_classes(_div_loop_fn.__code__) == [dependences.STENCIL]
                replay.clear()
                assert outer_loop.stats() == {"compiles": 0, "compile_aborts": 0}
                assert outer_loop.loop_classes(_div_loop_fn.__code__) == ()
                assert outer_loop.loop_classifications(_div_loop_fn.__code__) == ()
                assert replay.loop_classes(_div_loop_fn.__code__) == []
            finally:
                replay.disable()
    finally:
        fuse.disable(keep_pool=True)
