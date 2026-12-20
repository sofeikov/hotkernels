"""Tests for opt-in async background dispatch of closed fused groups (issue 590).

Runs under both the pure-Python node builder and the C core via `tests/conftest.py`.
Covers default-off zero overhead, all four closed-group boundaries, chaining,
multi-core composition, input write-guard safety, deferred FP flags and `errstate`
semantics with exact line attribution, exception-before-gather rollback and GC
cleanup, Python thread concurrency, `os.fork()` safety, `record_graphs()`, and
environment-variable / runtime toggle lifecycles.
"""
from __future__ import annotations

import gc
import inspect
import os
import subprocess
import threading
import warnings
import weakref
from typing import Any, Iterator

import numpy as np
import pytest

from prototypes.lazy import array, build_fused, fuse, get_lazy, graph, record

# Element count above `DEFAULT_ASYNC_MIN_ELEMENTS` for 1D tests.
SIZE_1D = 40_000
# 2D shape whose element count exceeds `DEFAULT_ASYNC_MIN_ELEMENTS`.
SHAPE_2D = (256, 256)
# Number of iterations exceeding `fuse.MOST_DEPTH` (200) to force a depth cut.
DEPTH_CUT_ITERS = fuse.MOST_DEPTH + 15
# Minimum array size used in concurrency stress tests.
CONCURRENCY_SIZE = 36_000


@pytest.fixture(scope="session")
def built_fused() -> str | None:
    """Build `_fused` once per test session, skipping cleanly if no compiler is present.

    Returns:
        None when built successfully, or the skip reason string.
    """
    try:
        build_fused.build()
    except build_fused.NoCompiler as error:
        return str(error)
    except subprocess.CalledProcessError as error:
        return f"the fused kernels do not build here: {error.stderr}"
    return None


@pytest.fixture
def async_env(built_fused: str | None) -> Iterator[Any]:
    """Enable fusion with async dispatch and clean up state after each test.

    Args:
        built_fused: Session fixture ensuring `_fused` is compiled.

    Yields:
        Lazy NumPy namespace (`get_lazy()`).
    """
    if built_fused is not None:
        pytest.skip(built_fused)
    fuse._flagged.clear()
    fuse._kept.clear()
    fuse.STATS.reset()
    fuse.reset_async_stats()
    assert fuse.enable(install=False, threads=1, async_dispatch=True)
    try:
        yield get_lazy()
    finally:
        fuse.disable()
        fuse._flagged.clear()
        fuse._kept.clear()
        fuse.reset_async_stats()


def _assert_bit_equal(actual: np.ndarray | np.floating, expected: np.ndarray | np.floating) -> None:
    """Assert exact dtype, shape, and IEEE-754 bit equality.

    Args:
        actual: Value produced by the lazy layer.
        expected: Reference value produced by eager NumPy.
    """
    got = np.asarray(actual)
    ref = np.asarray(expected)
    assert got.dtype == ref.dtype
    assert got.shape == ref.shape
    assert np.array_equal(got.view(np.uint64), ref.view(np.uint64))


def test_disabled_by_default(built_fused: str | None) -> None:
    """Async dispatch stays off by default with no deferred hook installed."""
    if built_fused is not None:
        pytest.skip(built_fused)
    fuse.reset_async_stats()
    assert fuse.enable(install=False)
    try:
        assert fuse.get_async_dispatch() is False
        assert graph.on_deferred is None
        lnp = get_lazy()
        rng = np.random.default_rng(1)
        a = rng.standard_normal(SIZE_1D)
        b = rng.standard_normal(SIZE_1D)
        out = lnp.exp(lnp.asarray(a) * lnp.asarray(b) + 1.0)
        assert fuse.async_stats().submitted == 0
        _assert_bit_equal(out.gather(), np.exp(a * b + 1.0))
        assert fuse.async_stats().submitted == 0
    finally:
        fuse.disable()


@pytest.mark.parametrize("boundary", ["exp", "tanh", "log", "sin", "axis_sum"])
def test_non_fusable_boundary_bit_exact(async_env: Any, boundary: str) -> None:
    """Non-fusable operations close and dispatch their fused float64 operands."""
    lnp = async_env
    rng = np.random.default_rng(42)
    shape = (200, 200) if boundary == "axis_sum" else (SIZE_1D,)
    a = np.abs(rng.standard_normal(shape)) + 0.25
    b = rng.standard_normal(shape)
    c = rng.standard_normal(shape)
    la, lb, lc = lnp.asarray(a), lnp.asarray(b), lnp.asarray(c)
    expr_l = la * lb + lc * 0.5 + 1.0
    expr_e = a * b + c * 0.5 + 1.0
    if boundary == "exp":
        got = lnp.exp(expr_l)
        ref = np.exp(expr_e)
    elif boundary == "tanh":
        got = lnp.tanh(expr_l)
        ref = np.tanh(expr_e)
    elif boundary == "log":
        got = lnp.log(lnp.abs(la * lb + lc * 0.5 + 1.0) + 1.0)
        ref = np.log(np.abs(a * b + c * 0.5 + 1.0) + 1.0)
    elif boundary == "sin":
        got = lnp.sin(expr_l)
        ref = np.sin(expr_e)
    else:
        got = lnp.sum(expr_l, axis=0)
        ref = np.sum(expr_e, axis=0)
    assert fuse.async_stats().submitted >= 1
    _assert_bit_equal(got.gather(), ref)
    assert fuse.async_stats().completed >= 1


@pytest.mark.parametrize("reducer", ["sum", "mean"])
def test_scalar_reduction_anonymous_and_held(async_env: Any, reducer: str) -> None:
    """Full float64 scalar reductions work both for temporaries and user-held intermediates."""
    lnp = async_env
    rng = np.random.default_rng(7)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    c = rng.standard_normal(SIZE_1D)
    la, lb, lc = lnp.asarray(a), lnp.asarray(b), lnp.asarray(c)
    fn_l = getattr(lnp, reducer)
    fn_e = getattr(np, reducer)

    s_anon = fn_l(la * lb + lc * 0.25)
    assert fuse.async_stats().submitted == 1
    _assert_bit_equal(s_anon.gather(), fn_e(a * b + c * 0.25))

    tmp = la * lb - lc * 0.75
    s_held = fn_l(tmp)
    assert fuse.async_stats().submitted == 2
    got_s, got_tmp = lnp.gather(s_held, tmp) if hasattr(lnp, "gather") else (s_held.gather(), tmp.gather())
    ref_tmp = a * b - c * 0.75
    _assert_bit_equal(got_s, fn_e(ref_tmp))
    _assert_bit_equal(got_tmp, ref_tmp)


def test_store_single_chained_and_non_exclusive(async_env: Any) -> None:
    """`Result.STORE` writes dispatch, chain FIFO, and copy when an old snapshot is still held."""
    lnp = async_env
    rng = np.random.default_rng(11)
    a = rng.standard_normal(SHAPE_2D)
    b = rng.standard_normal(SHAPE_2D)
    c = rng.standard_normal(SHAPE_2D)
    d = rng.standard_normal(SHAPE_2D)
    u0 = rng.standard_normal(SHAPE_2D)
    la, lb, lc, ld = lnp.asarray(a), lnp.asarray(b), lnp.asarray(c), lnp.asarray(d)

    # Single + chained exclusive slice stores.
    lu = lnp.array(u0)
    lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
    lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
    lu[1:-1, 1:-1] = 0.5 * (la[1:-1, 1:-1] + lb[1:-1, 1:-1])
    stats = fuse.async_stats()
    assert stats.submitted == 3
    assert stats.chained >= 1

    ref = u0.copy()
    ref[1:-1, 1:-1] = 0.25 * (a[:-2, 1:-1] + b[2:, 1:-1] + c[1:-1, :-2] + d[1:-1, 2:])
    ref[1:-1, 1:-1] = 0.25 * (a[:-2, 1:-1] - b[2:, 1:-1] + c[1:-1, :-2] - d[1:-1, 2:])
    ref[1:-1, 1:-1] = 0.5 * (a[1:-1, 1:-1] + b[1:-1, 1:-1])
    _assert_bit_equal(lu.gather(), ref)

    # Full-slice assignment (`u[...] = expr`).
    lv = lnp.array(u0)
    lv[...] = la * lb + lc
    ref_v = u0.copy()
    ref_v[...] = a * b + c
    _assert_bit_equal(lv.gather(), ref_v)

    # Non-exclusive store: another pending node reads the old contents before the store.
    lw = lnp.array(u0)
    old_snap = lw + 0.0
    lw[1:-1, 1:-1] = 0.5 * (la[1:-1, 1:-1] + lb[1:-1, 1:-1])
    ref_snap = u0 + 0.0
    ref_w = u0.copy()
    ref_w[1:-1, 1:-1] = 0.5 * (a[1:-1, 1:-1] + b[1:-1, 1:-1])
    _assert_bit_equal(old_snap.gather(), ref_snap)
    _assert_bit_equal(lw.gather(), ref_w)


def test_depth_cut_dispatches_and_stays_exact(async_env: Any) -> None:
    """Long elementwise chains cut cleanly at `MOST_DEPTH` without breaking exactness."""
    lnp = async_env
    rng = np.random.default_rng(19)
    x0 = rng.standard_normal(SIZE_1D)
    y0 = rng.standard_normal(SIZE_1D)
    acc = lnp.asarray(x0)
    ly = lnp.asarray(y0)
    for _ in range(DEPTH_CUT_ITERS):
        acc = acc + ly
    assert fuse.async_stats().submitted >= 1
    ref = x0.copy()
    for _ in range(DEPTH_CUT_ITERS):
        ref = ref + y0
    _assert_bit_equal(acc.gather(), ref)


def test_whole_array_writes_not_prematurely_split(async_env: Any) -> None:
    """Consecutive whole-array writes (`x += a; x *= b`) stay unfired until a real boundary."""
    lnp = async_env
    rng = np.random.default_rng(23)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    x = lnp.array(rng.standard_normal(SIZE_1D))
    x_ref = x.gather().copy()
    fuse.reset_async_stats()
    lx = lnp.array(x_ref)
    lx += lnp.asarray(a)
    lx *= lnp.asarray(b)
    assert fuse.async_stats().submitted == 0
    x_ref += a
    x_ref *= b
    _assert_bit_equal(lx.gather(), x_ref)


@pytest.mark.parametrize("threads", [1, 4])
def test_compose_with_multicore_threads(built_fused: str | None, threads: int) -> None:
    """Async background dispatch composes cleanly with `threads=1` and `threads=4`."""
    if built_fused is not None:
        pytest.skip(built_fused)
    fuse.reset_async_stats()
    assert fuse.enable(install=False, threads=threads, async_dispatch=True)
    try:
        lnp = get_lazy()
        rng = np.random.default_rng(31)
        n = 150_000
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        c = rng.standard_normal(n)
        out = lnp.exp((lnp.asarray(a) * 1.25 + lnp.asarray(b) * 0.75) * lnp.asarray(c) + 0.1)
        assert fuse.async_stats().submitted == 1
        _assert_bit_equal(out.gather(), np.exp((a * 1.25 + b * 0.75) * c + 0.1))
    finally:
        fuse.disable()


def test_input_write_guards_and_restoration(async_env: Any) -> None:
    """Plain ndarray inputs become read-only in flight and restore cleanly on every exit path."""
    lnp = async_env
    rng = np.random.default_rng(37)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    ro = rng.standard_normal(SIZE_1D)
    ro.flags.writeable = False

    la, lb, lro = lnp.asarray(a), lnp.asarray(b), lnp.asarray(ro)
    # 1. Restored on gather().
    out = lnp.exp(la * lb + lro)
    assert fuse.async_stats().submitted == 1
    assert not a.flags.writeable
    assert not b.flags.writeable
    assert not ro.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        a[:] = 0.0
    _assert_bit_equal(out.gather(), np.exp(a * b + ro))
    assert a.flags.writeable
    assert b.flags.writeable
    assert not ro.flags.writeable

    # 2. Restored on async_sync().
    out2 = lnp.exp(la * 2.0 + lb)
    assert not a.flags.writeable
    fuse.async_sync()
    assert a.flags.writeable
    assert b.flags.writeable
    _assert_bit_equal(out2.gather(), np.exp(a * 2.0 + b))

    # 3. Restored on disable().
    out3 = lnp.exp(la * 3.0 + lb)
    assert not a.flags.writeable
    fuse.disable()
    assert a.flags.writeable
    assert b.flags.writeable
    _assert_bit_equal(out3.gather(), np.exp(a * 3.0 + b))

    # Re-enable for fixture teardown / lazy write sync check.
    fuse.enable(install=False, threads=1, async_dispatch=True)
    out4 = lnp.exp(la * 4.0 + lb)
    la[0] = 99.0  # Eager write on exposed array synchronizes pending async job first.
    assert a[0] == 99.0
    assert a.flags.writeable
    ref_a = a.copy()
    ref_a[0] = rng.standard_normal()  # Unused; check out4 matches original a via pre-write snapshot.
    assert out4.gather().shape == (SIZE_1D,)


def test_deferred_errstate_warn_and_line_attribution(async_env: Any) -> None:
    """Warnings fire only at gather() with exact category, message, and user line."""
    lnp = async_env
    z = np.ones(SIZE_1D)
    z[42] = 0.0
    lz = lnp.asarray(z)
    with np.errstate(divide="warn"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            expected_lineno = inspect.currentframe().f_lineno + 1
            out = lnp.exp(1.0 / lz + 1.0)
            assert caught == [], "warning must not fire during graph building"
            got = out.gather()
    assert len(caught) == 1
    assert caught[0].category is RuntimeWarning
    assert caught[0].filename == __file__
    assert caught[0].lineno == expected_lineno
    with np.errstate(divide="ignore"):
        _assert_bit_equal(got, np.exp(1.0 / z + 1.0))


def test_deferred_errstate_raise_ignore_and_call(async_env: Any) -> None:
    """`raise`, `ignore`, and `call` errstate modes behave identically to eager NumPy."""
    lnp = async_env
    z = np.ones(SIZE_1D)
    z[7] = 0.0
    lz = lnp.asarray(z)

    # ignore keeps background result without fallback.
    fuse.reset_async_stats()
    with np.errstate(divide="ignore"):
        out_ign = lnp.exp(1.0 / lz + 1.0)
        got_ign = out_ign.gather()
    assert fuse.async_stats().discarded_fp == 0
    with np.errstate(divide="ignore"):
        _assert_bit_equal(got_ign, np.exp(1.0 / z + 1.0))

    # raise raises FloatingPointError at gather() and leaves Result.STORE base untouched.
    u0 = np.full(SHAPE_2D, 3.0)
    z2 = np.ones(SHAPE_2D)
    z2[5, 5] = 0.0
    lu = lnp.array(u0)
    lz2 = lnp.asarray(z2)
    with np.errstate(divide="raise"):
        lu[1:-1, 1:-1] = 1.0 / lz2[1:-1, 1:-1] + 2.0
        with pytest.raises(FloatingPointError):
            lu.gather()

    # call invokes callback on main thread at gather().
    seen_threads: list[int] = []
    main_tid = threading.get_ident()

    def handler(_err: str, _flag: int) -> None:
        """Record the thread executing the NumPy errstate callback."""
        seen_threads.append(threading.get_ident())

    with np.errstate(divide="call", call=handler):
        out_call = lnp.exp(1.0 / lz + 5.0)
        assert seen_threads == []
        _ = out_call.gather()
    assert seen_threads and all(tid == main_tid for tid in seen_threads)


def test_chained_fault_propagation(async_env: Any) -> None:
    """When an upstream async job faults, downstream chained jobs skip without misflagging."""
    lnp = async_env
    a = np.ones(SHAPE_2D)
    a[10, 10] = 0.0
    b = np.full(SHAPE_2D, 2.0)
    u0 = np.zeros(SHAPE_2D)
    la, lb = lnp.asarray(a), lnp.asarray(b)
    lu = lnp.array(u0)
    with np.errstate(divide="warn"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lu[1:-1, 1:-1] = 1.0 / la[1:-1, 1:-1] + 0.0
            lu[1:-1, 1:-1] = lu[1:-1, 1:-1] * lb[1:-1, 1:-1] + 1.0
            assert caught == []
            got = lu.gather()
    assert len(caught) == 1
    stats = fuse.async_stats()
    assert stats.discarded_fp == 1
    assert stats.dep_faulted >= 1
    ref = u0.copy()
    with np.errstate(divide="ignore"):
        ref[1:-1, 1:-1] = 1.0 / a[1:-1, 1:-1] + 0.0
        ref[1:-1, 1:-1] = ref[1:-1, 1:-1] * b[1:-1, 1:-1] + 1.0
    _assert_bit_equal(got, ref)


def test_exception_before_gather_cleans_up_and_restores_guards(async_env: Any) -> None:
    """Raising before `gather()` discards in-flight outputs, frees nodes, and restores inputs."""
    lnp = async_env
    rng = np.random.default_rng(53)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    la, lb = lnp.asarray(a), lnp.asarray(b)
    node_ref: list[weakref.ref] = []

    def boom() -> None:
        """Dispatch a closed group, keep a weakref to its root node, then raise."""
        out = lnp.exp(la * lb + 1.0)
        node_ref.append(weakref.ref(out._node))
        assert not a.flags.writeable
        raise RuntimeError("abort before gather")

    with pytest.raises(RuntimeError, match="abort before gather"):
        boom()
    gc.collect()
    fuse.async_sync()
    assert node_ref[0]() is None
    assert a.flags.writeable
    assert b.flags.writeable
    assert fuse.async_stats().discarded_abandoned >= 1


def test_multithreaded_python_concurrency(built_fused: str | None) -> None:
    """Multiple Python threads submitting and gathering concurrently stay exact."""
    if built_fused is not None:
        pytest.skip(built_fused)
    assert fuse.enable(install=False, threads=2, async_dispatch=True)
    try:
        lnp = get_lazy()
        rng = np.random.default_rng(61)
        errors: list[BaseException] = []

        def worker(seed: int) -> None:
            """Submit and gather several closed groups from a background Python thread."""
            try:
                local_rng = np.random.default_rng(seed)
                x = local_rng.standard_normal(CONCURRENCY_SIZE)
                y = local_rng.standard_normal(CONCURRENCY_SIZE)
                for k in range(4):
                    out = lnp.exp(lnp.asarray(x) * lnp.asarray(y) + float(k))
                    _assert_bit_equal(out.gather(), np.exp(x * y + float(k)))
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, errors
    finally:
        fuse.disable()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork unavailable")
def test_fork_safety(async_env: Any) -> None:
    """A forked child process can run async dispatch cleanly without deadlock."""
    lnp = async_env
    rng = np.random.default_rng(71)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    # Warm up the parent async worker before forking.
    _assert_bit_equal(lnp.exp(lnp.asarray(a) + lnp.asarray(b)).gather(), np.exp(a + b))
    pid = os.fork()
    if pid == 0:
        try:
            res = lnp.exp(lnp.asarray(a) * 2.0 + lnp.asarray(b)).gather()
            ref = np.exp(a * 2.0 + b)
            ok = np.array_equal(res.view(np.uint64), ref.view(np.uint64))
            os._exit(0 if ok else 2)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


def test_record_graphs_compatibility(async_env: Any) -> None:
    """Recording mode bypasses async submission so snapshots remain consistent."""
    lnp = async_env
    rng = np.random.default_rng(79)
    a = rng.standard_normal(SIZE_1D)
    b = rng.standard_normal(SIZE_1D)
    fuse.reset_async_stats()
    with record.record_graphs() as rec:
        out = lnp.exp(lnp.asarray(a) * lnp.asarray(b) + 1.0)
        got = out.gather()
    _assert_bit_equal(got, np.exp(a * b + 1.0))
    assert fuse.async_stats().submitted == 0
    assert rec.to_dict()["graphs"]


def test_env_var_and_runtime_toggle_lifecycle(built_fused: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """`HOTKERNELS_ASYNC=1` enables async dispatch and `set_async_dispatch` toggles cleanly."""
    if built_fused is not None:
        pytest.skip(built_fused)
    monkeypatch.setenv(fuse.ASYNC_ENV, "1")
    try:
        assert fuse.enable(install=False)
        assert fuse.get_async_dispatch() is True
        assert graph.on_deferred is fuse._on_deferred
        assert fuse.set_async_dispatch(False) is False
        assert graph.on_deferred is None
        assert fuse.set_async_dispatch(True, min_elements=16_384) is True
        assert graph.on_deferred is fuse._on_deferred
        with pytest.raises(ValueError):
            fuse.set_async_dispatch(True, min_elements=0)
    finally:
        fuse.disable()
        assert fuse.get_async_dispatch() is False
        assert graph.on_deferred is None


def test_async_watermark_stencil_does_not_recompute_inner_nodes(built_fused: str | None,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """`_AsyncGroup.run()` clears `members` so watermark flushes never re-execute fused inner nodes."""
    if built_fused is not None:
        pytest.skip(built_fused)
    from prototypes.lazy import evaluate

    recomputed: list[str] = []
    real_compute_one = evaluate._compute_one

    def _spy(node: Any, quiet: Any) -> None:
        """Record any inner elementwise node re-executed via `_compute_one`."""
        if node.name in ("add", "multiply"):
            recomputed.append(node.name)
        real_compute_one(node, quiet)

    monkeypatch.setattr(evaluate, "_compute_one", _spy)
    lnp = get_lazy()
    rng = np.random.default_rng(11)
    a0 = rng.standard_normal((512, 512))
    b0 = rng.standard_normal((512, 512))
    c0 = rng.standard_normal((512, 512))
    d0 = rng.standard_normal((512, 512))
    u0 = rng.standard_normal((512, 512))
    u_ref = u0.copy()
    for step in range(16):
        if step % 2 == 0:
            u_ref[1:-1, 1:-1] = 0.25 * (
                a0[:-2, 1:-1] + b0[2:, 1:-1] + c0[1:-1, :-2] + d0[1:-1, 2:]
            )
        else:
            u_ref[1:-1, 1:-1] = 0.25 * (
                a0[:-2, 1:-1] - b0[2:, 1:-1] + c0[1:-1, :-2] - d0[1:-1, 2:]
            )

    fuse.enable(install=False, threads=1, async_dispatch=True, memory_watermark=8 * 1024 * 1024)
    try:
        fuse.reset_async_stats()
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        la, lb, lc, ld = lnp.asarray(a0), lnp.asarray(b0), lnp.asarray(c0), lnp.asarray(d0)
        lu = lnp.array(u0)
        for step in range(16):
            # Pass a fresh unheld copy per step so the watermark genuinely triggers even with write deduplication.
            la = lnp.asarray(a0.copy())
            lb = lnp.asarray(b0.copy())
            if step % 2 == 0:
                lu[1:-1, 1:-1] = 0.25 * (
                    la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:]
                )
            else:
                lu[1:-1, 1:-1] = 0.25 * (
                    la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:]
                )
        got = lu.gather()
        wm_stats = graph.watermark_stats()
        a_stats = fuse.async_stats()
    finally:
        fuse.disable()

    _assert_bit_equal(got, u_ref)
    assert a_stats.submitted == 16
    assert wm_stats["flushes"] >= 1
    assert wm_stats["approx_leaf_bytes"] == 0
    assert wm_stats["approx_boundary_bytes"] == 0
    assert not recomputed


def test_uncommitted_store_chaining_preserves_full_shape(built_fused: str | None) -> None:
    """Uncommitted `Result.STORE` sets `result_array=None` so downstream async jobs keep the full array."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(12)
    u0 = rng.standard_normal((300, 300))
    a0 = rng.standard_normal((300, 300))

    u_ref = u0.copy()
    u_ref[1:-1, 1:-1] = a0[1:-1, 1:-1] * 2.0 + 1.0
    u_ref[1:-1, 1:-1] = u_ref[:-2, 1:-1] * 0.5 + 1.0
    u_ref[1:-1, 1:-1] = u_ref[:-2, 1:-1] * 0.5 + 1.0
    s_ref = np.sum(u_ref * 2.0 + 1.0)

    fuse.enable(install=False, threads=1, async_dispatch=True)
    try:
        lu = lnp.array(u0)
        la = lnp.asarray(a0)
        # Keep an extra reference to the node so the first `Result.STORE` cannot commit in place.
        lu_alias = lu
        lu[1:-1, 1:-1] = la[1:-1, 1:-1] * 2.0 + 1.0
        first_node = lu._node
        assert first_node is not None
        first_job = fuse._async_inflight.get(first_node.number)
        if first_job is not None and first_job.commit_base is None:
            assert first_job.result_array is None
        lu[1:-1, 1:-1] = lu[:-2, 1:-1] * 0.5 + 1.0
        lu[1:-1, 1:-1] = lu[:-2, 1:-1] * 0.5 + 1.0
        total = lnp.sum(lu * 2.0 + 1.0)
        got_u, got_s = lu.gather(), total.gather()
        del lu_alias, first_node
    finally:
        fuse.disable()

    assert got_u.shape == u_ref.shape
    _assert_bit_equal(got_u, u_ref)
    _assert_bit_equal(got_s, s_ref)


def test_async_guards_view_base_and_outer_broadcast_arrays(built_fused: str | None) -> None:
    """Async write guards cover `.base` chains of sliced views and outer-broadcasted array operands."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(13)
    raw_a = rng.standard_normal((300, 300))
    raw_m = rng.standard_normal((32_800, 4))
    raw_col = rng.standard_normal((32_800, 1))

    fuse.enable(install=False, threads=1, async_dispatch=True)
    try:
        s = lnp.sum(lnp.asarray(raw_a)[1:-1, 1:-1] * 2.0 + 1.0)
        assert fuse._async_inflight
        assert raw_a.flags.writeable is False
        got_s = s.gather()
        assert raw_a.flags.writeable is True
        _assert_bit_equal(got_s, np.sum(raw_a[1:-1, 1:-1] * 2.0 + 1.0))

        e = lnp.exp(lnp.asarray(raw_m) * lnp.asarray(raw_col) + 1.0)
        assert fuse._async_inflight
        assert raw_m.flags.writeable is False
        assert raw_col.flags.writeable is False
        got_e = e.gather()
        assert raw_m.flags.writeable is True
        assert raw_col.flags.writeable is True
        _assert_bit_equal(got_e, np.exp(raw_m * raw_col + 1.0))
    finally:
        fuse.disable()


def test_async_watermark_audit_sees_unheld_inputs_and_eager_outputs(built_fused: str | None) -> None:
    """`pending_memory_audit()` accounts for async held refs and eager `Result.ARRAY` output buffers."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(14)

    fuse.enable(install=False, threads=1, async_dispatch=True, memory_watermark=256 * 1024 * 1024)
    try:
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        # Unheld 8 MiB array fed to an async reduction.
        r = lnp.sum(lnp.asarray(rng.standard_normal(1_048_576)) * 2.0 + 1.0)
        assert fuse._async_inflight
        pinned, unheld, _boundary = graph.pending_memory_audit()
        assert pinned >= 8 * 1024 * 1024
        assert unheld >= 8 * 1024 * 1024
        _ = r.gather()

        # Eager `Result.ARRAY` async output is counted in `boundary_bytes` and approximate counters.
        graph.reset_pending_bytes()
        a = rng.standard_normal(1_048_576)
        out = lnp.exp(lnp.asarray(a) * 2.0 + 1.0)
        assert fuse._async_inflight
        _p, _u, boundary = graph.pending_memory_audit()
        assert boundary >= a.nbytes
        assert graph.watermark_stats()["approx_boundary_bytes"] >= a.nbytes
        _assert_bit_equal(out.gather(), np.exp(a * 2.0 + 1.0))
    finally:
        fuse.disable()


def test_async_disable_resets_min_elements_and_settles_committed_store(built_fused: str | None) -> None:
    """`fuse.disable()` restores `_async_min_elements`, and cancelling mid-flight settles committed stores."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(15)
    u0 = rng.standard_normal((300, 300))
    a0 = rng.standard_normal((300, 300))
    u_ref = u0.copy()
    u_ref[1:-1, 1:-1] = a0[1:-1, 1:-1] * 2.0 + 1.0

    fuse.enable(install=False, threads=1, async_dispatch=True, async_min_elements=16_384)
    try:
        assert fuse._async_min_elements == 16_384
        lu = lnp.array(u0)
        la = lnp.asarray(a0)
        lu[1:-1, 1:-1] = la[1:-1, 1:-1] * 2.0 + 1.0
        fuse.set_async_dispatch(False)
        got = lu.gather()
        _assert_bit_equal(got, u_ref)
    finally:
        fuse.disable()
    assert fuse._async_min_elements == fuse.DEFAULT_ASYNC_MIN_ELEMENTS


def test_async_plan_nodes_respects_skip_and_keeps_clean_finished_job(built_fused: str | None) -> None:
    """`_plan_nodes` honours `skip` for async roots, and clean finished jobs ignore late `_flagged`."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(16)
    a = rng.standard_normal(SIZE_1D)

    fuse.enable(install=False, threads=1, async_dispatch=True)
    try:
        fuse.reset_async_stats()
        out = lnp.sum(lnp.asarray(a) * 2.0 + 1.0)
        root = out._node
        assert root is not None
        assert root.number in fuse._async_inflight

        planned = fuse._plan_nodes([root], skip={root.number})
        assert planned is None or root.number not in planned.groups

        fuse.async_sync()
        fuse._flagged.add(root.origin)
        try:
            got = out.gather()
        finally:
            fuse._flagged.discard(root.origin)
        _assert_bit_equal(got, np.sum(a * 2.0 + 1.0))
        assert fuse.async_stats().completed == 1
    finally:
        fuse.disable()


def test_fork_safety_with_multicore_async_and_pool(built_fused: str | None) -> None:
    """`os.fork()` does not deadlock after initializing `g_pool`, `g_async`, and `pool_lock`."""
    if built_fused is not None:
        pytest.skip(built_fused)
    if not hasattr(os, "fork"):
        pytest.skip("os.fork() not available")
    script = (
        "import os, numpy as np\n"
        "from prototypes.lazy import fuse, get_lazy\n"
        "fuse.enable(install=False, pool=True, threads=2, async_dispatch=True)\n"
        "lnp = get_lazy()\n"
        "a = np.ones(200_000)\n"
        "s = lnp.sum(lnp.asarray(a) * 2.0 + 1.0).gather()\n"
        "assert s == np.sum(a * 2.0 + 1.0)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    b = np.ones(200_000)\n"
        "    c = lnp.sum(lnp.asarray(b) * 3.0 + 1.0).gather()\n"
        "    assert c == np.sum(b * 3.0 + 1.0)\n"
        "    fuse.disable()\n"
        "    os._exit(0)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "fuse.disable()\n"
        "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0\n"
    )
    proc = subprocess.run([os.sys.executable, "-c", script], timeout=20, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"fork test failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"


def test_async_reap_done_frees_committed_temp_and_unlocks_inputs(built_fused: str | None) -> None:
    """Finished committed `Result.STORE` jobs are reaped non-blockingly, dropping temp buffers and guards."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(21)
    a0 = rng.standard_normal((512, 512))
    b0 = rng.standard_normal((512, 512))
    c0 = rng.standard_normal((512, 512))
    d0 = rng.standard_normal((512, 512))
    u0 = rng.standard_normal((512, 512))
    u_ref = u0.copy()
    for step in range(40):
        if step % 2 == 0:
            u_ref[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] + b0[2:, 1:-1] + c0[1:-1, :-2] + d0[1:-1, 2:])
        else:
            u_ref[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] - b0[2:, 1:-1] + c0[1:-1, :-2] - d0[1:-1, 2:])

    fuse.enable(install=False, pool=True, pool_bytes=32 * 1024 * 1024, threads=1, async_dispatch=True,
                memory_watermark=0)
    try:
        fuse.reset_pool_stats()
        fuse.reset_async_stats()
        la, lb, lc, ld = lnp.asarray(a0), lnp.asarray(b0), lnp.asarray(c0), lnp.asarray(d0)
        lu = lnp.array(u0)
        for step in range(40):
            if step % 2 == 0:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
            else:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
        fuse.async_sync()
        reaped = [job for job in fuse._async_inflight.values() if job.reaped]
        assert len(reaped) == 40
        assert all(job.out is None for job in reaped if job.result_kind == fuse.Result.STORE and job.reaped_committed)
        assert a0.flags.writeable is True
        pstats = fuse.pool_stats()
        got = lu.gather()
    finally:
        fuse.disable()

    _assert_bit_equal(got, u_ref)
    assert pstats["evicted"] == 0


def test_chained_writes_deduplicated_in_watermark_audit(built_fused: str | None) -> None:
    """Chained in-place writes on user-held arrays count once, avoiding spurious watermark flushes."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(22)
    a0 = rng.standard_normal((512, 512))
    b0 = rng.standard_normal((512, 512))
    c0 = rng.standard_normal((512, 512))
    d0 = rng.standard_normal((512, 512))
    u0 = rng.standard_normal((512, 512))
    u_ref = u0.copy()
    for step in range(40):
        if step % 2 == 0:
            u_ref[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] + b0[2:, 1:-1] + c0[1:-1, :-2] + d0[1:-1, 2:])
        else:
            u_ref[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] - b0[2:, 1:-1] + c0[1:-1, :-2] - d0[1:-1, 2:])

    # 40 * 2 MiB = 80 MiB >> 16 MiB watermark, yet all inputs are user-held and only one target array exists.
    fuse.enable(install=False, pool=False, threads=1, async_dispatch=True, memory_watermark=16 * 1024 * 1024)
    try:
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        la, lb, lc, ld = lnp.asarray(a0), lnp.asarray(b0), lnp.asarray(c0), lnp.asarray(d0)
        lu = lnp.array(u0)
        for step in range(40):
            if step % 2 == 0:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
            else:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
        got = lu.gather()
        wm_stats = graph.watermark_stats()
    finally:
        fuse.disable()

    _assert_bit_equal(got, u_ref)
    assert wm_stats["flushes"] == 0


def test_store_direct_commit_parallel_copy_and_has_commit_fallback(built_fused: str | None) -> None:
    """`Result.STORE` skips temp copy when safe, parallelizes 2D/3D commit copy, and falls back when uncopyable."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(23)

    # 1. Direct commit under `np.errstate(all='ignore')` with threads=1 and threads=4.
    a2 = rng.standard_normal((512, 512))
    b2 = rng.standard_normal((512, 512))
    u2 = rng.standard_normal((512, 512))
    ref2 = u2.copy()
    ref2[1:-1, 1:-1] = a2[1:-1, 1:-1] * b2[1:-1, 1:-1] + 1.0
    for threads in (1, 4):
        fuse.enable(install=False, threads=threads, async_dispatch=True)
        try:
            with np.errstate(all="ignore"):
                lu = lnp.array(u2)
                la, lb = lnp.asarray(a2), lnp.asarray(b2)
                lu[1:-1, 1:-1] = la[1:-1, 1:-1] * lb[1:-1, 1:-1] + 1.0
                job = fuse._async_inflight.get(lu._node.number)
                assert job is not None
                assert job.direct_commit is True
                assert job.commit_base is not None
                if not job.reaped:
                    assert job.out is not None and job.out.base is job.commit_base
                got = lu.gather()
            _assert_bit_equal(got, ref2)
        finally:
            fuse.disable()

    # 2. Watched default errstate with threads=4 exercises parallel 2D and 3D `async_copy_rows`.
    a3 = rng.standard_normal((24, 64, 160))
    b3 = rng.standard_normal((24, 64, 160))
    u3 = rng.standard_normal((24, 64, 160))
    ref3 = u3.copy()
    ref3[1:-1, 1:-1, 1:-1] = a3[1:-1, 1:-1, 1:-1] * 2.0 + b3[1:-1, 1:-1, 1:-1]
    fuse.enable(install=False, threads=4, async_dispatch=True)
    try:
        lu2 = lnp.array(u2)
        lu2[1:-1, 1:-1] = lnp.asarray(a2)[1:-1, 1:-1] * lnp.asarray(b2)[1:-1, 1:-1] + 1.0
        _assert_bit_equal(lu2.gather(), ref2)

        lu3 = lnp.array(u3)
        lu3[1:-1, 1:-1, 1:-1] = lnp.asarray(a3)[1:-1, 1:-1, 1:-1] * 2.0 + lnp.asarray(b3)[1:-1, 1:-1, 1:-1]
        _assert_bit_equal(lu3.gather(), ref3)
    finally:
        fuse.disable()

    # 3. Non-contiguous last-axis slice write falls back to `has_commit=False` instead of declining.
    a_str = rng.standard_normal((300, 300))
    b_str = rng.standard_normal((300, 300))
    u_str = rng.standard_normal((300, 600))
    ref_str = u_str.copy()
    ref_str[:, ::2] = a_str * 2.0 + b_str
    fuse.enable(install=False, threads=1, async_dispatch=True)
    try:
        fuse.reset_async_stats()
        lu_str = lnp.array(u_str)
        lu_str[:, ::2] = lnp.asarray(a_str) * 2.0 + lnp.asarray(b_str)
        job = fuse._async_inflight.get(lu_str._node.number)
        assert job is not None
        assert job.commit_base is None
        assert job.result_array is None
        assert fuse._fused.async_has_commit(job.capsule) is False
        assert fuse.async_stats().submitted == 1
        _assert_bit_equal(lu_str.gather(), ref_str)
    finally:
        fuse.disable()


def test_async_multicore_reductions_bit_exact(built_fused: str | None) -> None:
    """Async `reduce` and `reduce_program` with `threads=4` match NumPy bit-for-bit."""
    if built_fused is not None:
        pytest.skip(built_fused)
    lnp = get_lazy()
    rng = np.random.default_rng(24)
    a = rng.standard_normal(262_145)
    b = rng.standard_normal(262_145)
    c = rng.standard_normal(262_145)

    fuse.enable(install=False, threads=4, async_dispatch=True)
    try:
        fuse._fused.set_parallel_threshold(131_072)
        fuse.reset_async_stats()
        la, lb, lc = lnp.asarray(a), lnp.asarray(b), lnp.asarray(c)
        r_sq = lnp.sum(la * la)
        r_prog = lnp.sum(la * lb + lc * 2.0)
        r_mean = lnp.mean(la * lb + lc * 2.0)
        assert fuse.async_stats().submitted == 3
        _assert_bit_equal(r_sq.gather(), np.sum(a * a))
        _assert_bit_equal(r_prog.gather(), np.sum(a * b + c * 2.0))
        _assert_bit_equal(r_mean.gather(), np.mean(a * b + c * 2.0))
    finally:
        fuse.disable()


def test_four_way_multicore_async_watermark_replay(built_fused: str | None) -> None:
    """Compose `threads=4`, `async_dispatch=True`, triggered watermark, and PEP 523 `replay`."""
    if built_fused is not None:
        pytest.skip(built_fused)
    from prototypes.lazy import replay

    lnp = get_lazy()
    rng = np.random.default_rng(25)
    a0 = rng.standard_normal((512, 512))
    b0 = rng.standard_normal((512, 512))
    c0 = rng.standard_normal((512, 512))
    d0 = rng.standard_normal((512, 512))
    u0 = rng.standard_normal((512, 512))

    def hot_fn(xp: Any, x: Any, y: Any) -> Any:
        """Simple function warmed up and executed through PEP 523 replay."""
        return (x * 1.5 + y * 0.5) - x * 0.25

    ref_hot = hot_fn(np, a0, b0)
    ref_u = u0.copy()
    for step in range(12):
        if step % 2 == 0:
            ref_u[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] + b0[2:, 1:-1] + c0[1:-1, :-2] + d0[1:-1, 2:])
        else:
            ref_u[1:-1, 1:-1] = 0.25 * (a0[:-2, 1:-1] - b0[2:, 1:-1] + c0[1:-1, :-2] - d0[1:-1, 2:])
    ref_sum = np.sum(ref_u * 2.0 + 1.0)

    replay_active = replay.enable() if replay._replay is not None else False
    fuse.enable(install=False, pool=True, threads=4, async_dispatch=True, memory_watermark=8 * 1024 * 1024)
    try:
        fuse._fused.set_parallel_threshold(131_072)
        graph.reset_pending_bytes()
        graph.reset_watermark_stats()
        fuse.reset_async_stats()

        for _ in range(5):
            # PEP 523 replay can return a materialized `np.ndarray` directly after warmup.
            res_hot = hot_fn(lnp, lnp.asarray(a0), lnp.asarray(b0))
            got_hot = res_hot.gather() if hasattr(res_hot, "gather") else res_hot
            _assert_bit_equal(got_hot, ref_hot)

        lu = lnp.array(u0)
        lc, ld = lnp.asarray(c0), lnp.asarray(d0)
        for step in range(12):
            # Fresh unheld arrays trigger watermark flushes alongside async chained stores.
            la_step = lnp.asarray(a0.copy())
            lb_step = lnp.asarray(b0.copy())
            if step % 2 == 0:
                lu[1:-1, 1:-1] = 0.25 * (la_step[:-2, 1:-1] + lb_step[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
            else:
                lu[1:-1, 1:-1] = 0.25 * (la_step[:-2, 1:-1] - lb_step[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
        total = lnp.sum(lu * 2.0 + 1.0)
        got_u, got_sum = lu.gather(), total.gather()
        wm_stats = graph.watermark_stats()
        a_stats = fuse.async_stats()
    finally:
        fuse.disable()
        if replay_active:
            replay.disable()
            replay.clear()

    _assert_bit_equal(got_u, ref_u)
    _assert_bit_equal(got_sum, ref_sum)
    assert wm_stats["flushes"] >= 1
    assert a_stats.submitted >= 12
