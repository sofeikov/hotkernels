"""Regression tests for C-core (`hotkernels._core`) fixes in GitHub issue #686.

Verifies the C extension's evaluation, lending, signal-interrupt, callback-mode,
fork-reset, optional `thread_id` slot, and `__setitem__` value-validation paths
directly on macOS/Linux without relying on Python fallbacks.
"""
from __future__ import annotations

import gc
import os
import signal
import sys
import threading
import warnings
import weakref
from typing import Any, Iterator

import numpy
import pytest

import hotkernels
from hotkernels import _core as hotkernels_core
from hotkernels.lazy import array, evaluate, fuse, get_lazy, graph

# Sizes >= `fuse.MIN_ELEMENTS` (32,768) and >= `LEND_BYTES` (256 KiB = 32,768 float64s)
# so fusion, C-core lending (`lendable`), and deferred writes trigger unconditionally.
LARGE_F64 = 40_000
BUG1_SIZE = 200_000
BUG9_SIZE = 50_000
CTRL_C_SIZE = 200_000
CTRL_C_STEPS = 8
CTRL_C_TRIALS = 20
CTRL_C_BASE_SEC = 0.00025
CORE_MODES = ("python", "c")


def _same_bits(expected: Any, got: Any) -> bool:
    """Return True when two array-like results match in dtype, shape, and raw bytes."""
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
        The previously active core module, or None.
    """
    before = array._core
    if graph._pending:
        gc.collect()
    graph._logged.clear()
    array.views_stand_alone(False)
    if mode == "c":
        array.use_core(hotkernels_core)
        assert array.core_in_use()
        assert hotkernels_core.VERSION == array.CORE_VERSION
    else:
        array.use_core(None)
        assert not array.core_in_use()
    return before


@pytest.fixture
def c_plain_env() -> Iterator[Any]:
    """Provide plain `get_lazy()` with the C core active and fusion disabled."""
    before = _set_core("c")
    fuse.disable()
    try:
        yield get_lazy()
    finally:
        array.use_core(before)
        if graph._pending:
            gc.collect()


@pytest.fixture
def c_fused_env() -> Iterator[Any]:
    """Provide `get_lazy()` with the C core active and `fuse.enable()` on."""
    before = _set_core("c")
    fuse._flagged.clear()
    assert fuse.enable()
    try:
        yield get_lazy()
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array.use_core(before)
        if graph._pending:
            gc.collect()


def test_bug1_plain_now_does_not_lend_under_errstate_call(c_plain_env: Any) -> None:
    """`plain_now()` lends a unique temporary normally, but must not lend under `errstate(..., 'call')`."""
    lnp = c_plain_env
    base = numpy.linspace(0.0, 1.0, BUG1_SIZE)
    a = lnp.asarray(base)

    # Control: with refcount-1 temporary under normal `divide="ignore"`, `plain_now` DOES lend.
    with numpy.errstate(divide="ignore", invalid="ignore"):
        rate_ctrl = (a * 2.0 - 5.0) / (a * 0.0)
        num_ctrl_ref = weakref.ref(rate_ctrl._node.args[0])
        evaluate.compute(list(rate_ctrl._node.args), graph.Trigger(graph.GATHER, "test"))
        lent_ctrl_before = hotkernels_core.lent_count()
        assert hotkernels_core.compute_plain(rate_ctrl._node) is True
        assert hotkernels_core.lent_count() == lent_ctrl_before + 1
        assert num_ctrl_ref() is None

    # Under `divide="call"`, the identical refcount-1 temporary must NOT be lent.
    seen: list[str] = []

    def report(kind: str, _flag: int) -> None:
        """Record the floating-point error kind reported by NumPy."""
        seen.append(kind)

    with numpy.errstate(divide="call", invalid="ignore", call=report):
        rate = (a * 2.0 - 5.0) / (a * 0.0)
        num_ref = weakref.ref(rate._node.args[0])
        evaluate.compute(list(rate._node.args), graph.Trigger(graph.GATHER, "test"))
        lent_before = hotkernels_core.lent_count()
        assert rate._node.pending
        done = hotkernels_core.compute_plain(rate._node)
        assert done is True
        assert not rate._node.pending
        assert hotkernels_core.lent_count() == lent_before
        assert num_ref() is None

    assert seen == ["divide by zero"]


def test_bug1_errstate_call_callback_no_sigsegv_or_uaf(c_fused_env: Any) -> None:
    """Callback reading settled or unrelated lazy arrays during C-core gather never crashes."""
    lnp = c_fused_env
    base = numpy.linspace(0.0, 1.0, BUG1_SIZE)
    other_ref = numpy.arange(LARGE_F64, dtype=numpy.float64)
    other = lnp.asarray(other_ref) * 3.0 + 1.0
    state = lnp.asarray(base)
    ref_state = base.copy()
    log: list[float] = []

    def report(_kind: str, _flag: int) -> None:
        """Read an unrelated pending lazy array from inside NumPy's errstate callback."""
        log.append(float(other[5]))

    with numpy.errstate(divide="call", invalid="ignore", call=report):
        for _ in range(2):
            rate = (state * 2.0 - 5.0) / (state * 0.0)
            state = lnp.minimum(rate, 1.0) + state
            got = float(state.sum())
            with numpy.errstate(divide="ignore", invalid="ignore"):
                ref_rate = (ref_state * 2.0 - 5.0) / (ref_state * 0.0)
                ref_state = numpy.minimum(ref_rate, 1.0) + ref_state
                want = float(ref_state.sum())
            assert _same_bits(want, got)

    assert log and all(val == float(other_ref[5] * 3.0 + 1.0) for val in log)

    # Also exercise the exact cyclic repro from issue #686: must never SIGSEGV or raise TypeError.
    state2 = lnp.asarray(base)
    cyclic_log: list[float] = []

    def cyclic_report(_kind: str, _flag: int) -> None:
        """Read the pending cyclic `state2` array from inside NumPy's errstate callback."""
        cyclic_log.append(float(state2[5]))

    with numpy.errstate(divide="call", invalid="ignore", call=cyclic_report):
        try:
            rate2 = (state2 * 2.0 - 5.0) / (state2 * 0.0)
            state2 = lnp.minimum(rate2, 1.0) + state2
            float(state2.sum())
        except (RuntimeError, RecursionError):
            # Re-entrancy guard raises RuntimeError (or RecursionError before Python guard is active);
            # crucially never SIGSEGV, UAF, or unrelated TypeError.
            pass


def test_bug1_run_nodes_skips_already_settled_nodes_without_typeerror(c_plain_env: Any) -> None:
    """`run_nodes(..., pending_only=False)` skips nodes settled mid-gather by a callback."""
    lnp = c_plain_env
    x = lnp.asarray(numpy.ones(LARGE_F64, dtype=numpy.float64))
    a = x + 1.0
    b = x + 2.0
    c = a + b
    todo = [c._node, b._node, a._node]
    numbers: list[int] = []

    def slow(node: graph.Node) -> None:
        """Settle `node` and pre-settle `b` when computing `a` to simulate re-entrant settlement."""
        if node is a._node:
            # Settle `b` out from under the outer `todo` list while `a` runs.
            assert hotkernels_core.compute_plain(b._node) is True
            assert not b._node.pending
        assert hotkernels_core.compute_plain(node) is True

    def failed(_node: graph.Node, _error: BaseException) -> None:
        """Fail handler (must not be called)."""
        raise AssertionError("unexpected failure callback")

    with evaluate._Quiet() as quiet:
        # Force `a` onto `slow` by mismatching `quiet.active` on `a._node.errstate` only.
        orig_errstate = a._node.errstate
        a._node.errstate = dict(orig_errstate)
        hotkernels_core.run_nodes(todo, None, None, quiet, numbers, slow, failed, False)

    assert not c._node.pending
    assert _same_bits(numpy.full(LARGE_F64, 5.0), c.gather())


def test_bug1_run_nodes_tracks_in_progress_set(c_plain_env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_nodes()` records active node numbers in `graph._in_progress` and delegates busy nodes."""
    lnp = c_plain_env
    in_progress: set[int] = set()
    monkeypatch.setattr(graph, "_in_progress", in_progress, raising=False)

    x = lnp.asarray(numpy.ones(LARGE_F64, dtype=numpy.float64))
    a = x * 2.0
    b = a + 3.0

    # Pre-mark `b` as in-progress: `run_nodes` must delegate `b` to `slow` instead of calling `plain_now`.
    in_progress.add(b._node.number)
    slow_seen: list[int] = []

    def slow(node: graph.Node) -> None:
        """Record delegated busy nodes and settle them."""
        slow_seen.append(node.number)
        in_progress.discard(node.number)
        assert hotkernels_core.compute_plain(node) is True

    def failed(_node: graph.Node, _error: BaseException) -> None:
        """Fail handler (must not be called)."""
        raise AssertionError("unexpected failure callback")

    todo = [b._node, a._node]
    numbers: list[int] = []
    with evaluate._Quiet() as quiet:
        quiet.active = a._node.errstate
        hotkernels_core.run_nodes(todo, None, None, quiet, numbers, slow, failed, False)

    assert slow_seen == [b._node.number]
    assert in_progress == set()
    assert _same_bits(numpy.full(LARGE_F64, 5.0), b.gather())


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="POSIX SIGALRM required")
def test_bug1_sigalrm_handler_reading_unrelated_lazy_array(c_plain_env: Any) -> None:
    """A SIGALRM handler reading an unrelated pending lazy array during C-core gather succeeds."""
    lnp = c_plain_env
    other_ref = numpy.arange(LARGE_F64, dtype=numpy.float64)
    other = lnp.asarray(other_ref) * 2.0 + 7.0
    want_other = float(other_ref[3] * 2.0 + 7.0)
    seen: list[float] = []
    armed = [False]

    def on_alarm(_signum: int, _frame: Any) -> None:
        """Read an unrelated lazy array from inside a signal handler."""
        if armed[0]:
            armed[0] = False
            seen.append(float(other[3]))

    prev = signal.signal(signal.SIGALRM, on_alarm)
    try:
        x_ref = numpy.linspace(1.0, 2.0, CTRL_C_SIZE)
        want = x_ref.copy()
        for _ in range(CTRL_C_STEPS):
            want = want * 1.01 + 0.5

        x = lnp.asarray(x_ref)
        for _ in range(CTRL_C_STEPS):
            x = x * 1.01 + 0.5

        armed[0] = True
        signal.setitimer(signal.ITIMER_REAL, CTRL_C_BASE_SEC)
        try:
            got = x.gather()
        finally:
            armed[0] = False
            signal.setitimer(signal.ITIMER_REAL, 0)

        assert _same_bits(want, got)
        if seen:
            assert seen == [want_other]
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="POSIX SIGALRM required")
def test_bug2_ctrl_c_during_c_core_plain_chain_gives_exact_values(c_plain_env: Any) -> None:
    """Interrupting a C-core `run_nodes`/`plain_now` chain with SIGALRM never corrupts retry results."""
    lnp = c_plain_env
    start = numpy.linspace(1.0, 2.0, CTRL_C_SIZE)
    want = start.copy()
    for _ in range(CTRL_C_STEPS):
        want = (want * 1.01 + 0.25) * 0.99 - 0.1

    armed = [False]

    def on_alarm(_signum: int, _frame: Any) -> None:
        """Raise KeyboardInterrupt only while a trial's gather is armed (xdist-safe)."""
        if armed[0]:
            armed[0] = False
            raise KeyboardInterrupt

    prev = signal.signal(signal.SIGALRM, on_alarm)
    wrong = 0
    try:
        for trial in range(CTRL_C_TRIALS):
            cur = lnp.asarray(start)
            for _ in range(CTRL_C_STEPS):
                cur = (cur * 1.01 + 0.25) * 0.99 - 0.1
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, CTRL_C_BASE_SEC * (trial + 1))
                got = cur.gather()
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0)
            except KeyboardInterrupt:
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0)
                got = cur.gather()
            finally:
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0)
            if not _same_bits(want, got):
                wrong += 1
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)

    assert wrong == 0


def test_bug2_plain_now_detaches_lender_on_keyboard_interrupt_during_warning(c_plain_env: Any) -> None:
    """If `KeyboardInterrupt` fires inside a warning after in-place lending, `lender.value` is detached."""
    lnp = c_plain_env
    base = numpy.zeros(LARGE_F64, dtype=numpy.float64)
    a = lnp.asarray(base)
    with numpy.errstate(divide="warn"):
        # Use an unreferenced temporary `(a + 0.0)` so `div._node.args[1]` has refcount 1 and is lent.
        div = 1.0 / (a + 0.0)
        lender_ref = weakref.ref(div._node.args[1])
        evaluate.compute([div._node.args[1]], graph.Trigger(graph.GATHER, "test"))
        assert lender_ref() is not None and lender_ref().value is not None

        orig_showwarning = warnings.showwarning

        def interrupt_on_warn(*_args: Any, **_kwargs: Any) -> None:
            """Raise KeyboardInterrupt from inside NumPy's post-loop RuntimeWarning."""
            raise KeyboardInterrupt("simulated Ctrl-C during warning")

        warnings.showwarning = interrupt_on_warn
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                with pytest.raises(KeyboardInterrupt):
                    hotkernels_core.compute_plain(div._node)
        finally:
            warnings.showwarning = orig_showwarning

        # `lender` was lent and overwritten in place before KeyboardInterrupt; `lender.value` must be None
        # so no retry can silently recompute `1.0 / inf` instead of `1.0 / 0.0`.
        lender = lender_ref()
        assert lender is not None
        assert lender.value is None


def test_bug3_run_nodes_delegates_callback_errstate_to_slow(c_plain_env: Any) -> None:
    """`run_nodes()` hands nodes with `"call"` or `"log"` errstate to `slow` even when `errstate is active`."""
    lnp = c_plain_env
    x = lnp.asarray(numpy.ones(LARGE_F64, dtype=numpy.float64))
    seen: list[str] = []

    def handler(kind: str, _flag: int) -> None:
        """Record callback invocation."""
        seen.append(kind)

    with numpy.errstate(divide="call", call=handler):
        y = x / 0.0

    slow_nodes: list[int] = []

    def slow(node: graph.Node) -> None:
        """Record that `run_nodes` delegated the `"call"` node to Python."""
        slow_nodes.append(node.number)
        with numpy.errstate(divide="call", call=handler):
            assert hotkernels_core.compute_plain(node) is True

    def failed(_node: graph.Node, _error: BaseException) -> None:
        """Fail handler (must not be called)."""
        raise AssertionError("unexpected failure callback")

    todo = [y._node]
    numbers: list[int] = []
    with evaluate._Quiet() as quiet:
        # Even if `quiet.active` happens to be the exact same dict object, `run_nodes` must delegate `"call"`.
        quiet.active = y._node.errstate
        hotkernels_core.run_nodes(todo, None, None, quiet, numbers, slow, failed, False)

    assert slow_nodes == [y._node.number]
    assert seen == ["divide by zero"]


def test_bug5_reset_after_fork_and_posix_fork(c_plain_env: Any) -> None:
    """`_core.reset_after_fork()` and `pthread_atfork` reset C transient state in child processes."""
    assert hasattr(hotkernels_core, "reset_after_fork")
    hotkernels_core.add_watermark_bytes(1024 * 1024, 2 * 1024 * 1024)
    hotkernels_core.set_flush_armed(True)
    hotkernels_core.reset_after_fork()
    assert hotkernels_core.add_watermark_bytes(0, 0) == (0, 0)

    if not hasattr(os, "fork"):
        return

    # Verify `pthread_atfork` automatically clears C counters in a forked child without hanging.
    hotkernels_core.add_watermark_bytes(4 * 1024 * 1024, 8 * 1024 * 1024)
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            totals = hotkernels_core.add_watermark_bytes(0, 0)
            lnp = get_lazy()
            res = (lnp.asarray(numpy.ones(16, dtype=numpy.float64)) * 3.0).gather()
            ok = totals == (0, 0) and float(res.sum()) == 48.0
            os.write(write_fd, b"OK" if ok else f"BAD:{totals}".encode())
        except BaseException as exc:
            os.write(write_fd, f"ERR:{exc}".encode())
        finally:
            os.close(write_fd)
            os._exit(0)
    else:
        os.close(write_fd)
        data = os.read(read_fd, 256)
        os.close(read_fd)
        _, status = os.waitpid(pid, 0)
        hotkernels_core.reset_after_fork()
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        assert data == b"OK", f"child reported {data!r}"


def test_bug6_core_populates_optional_thread_id_slot(c_plain_env: Any) -> None:
    """When `Node.thread_id` exists, C-core deferred nodes record creating thread and leaves get 0."""
    lnp = c_plain_env
    x = lnp.asarray(numpy.ones(LARGE_F64, dtype=numpy.float64))
    y = x + 1.0
    assert y._node.pending

    if hasattr(graph.Node, "thread_id"):
        assert y._node.thread_id == threading.get_ident()
        assert x._node.thread_id == 0

        worker_tids: list[tuple[int, int]] = []

        def worker() -> None:
            """Create a deferred node on a worker thread and record its thread_id."""
            z = lnp.asarray(numpy.ones(LARGE_F64, dtype=numpy.float64)) + 2.0
            worker_tids.append((threading.get_ident(), z._node.thread_id))
            _ = z.gather()

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert len(worker_tids) == 1
        assert worker_tids[0][0] == worker_tids[0][1]

    assert _same_bits(numpy.full(LARGE_F64, 2.0), y.gather())


def test_bug9_core_set_item_and_set_through_reject_unsafe_values(
    c_plain_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C-core `set_item` / `set_through` fast-path safe writes and delegate unsafe values to Python."""
    lnp = c_plain_env

    # Keep one unrelated pending node alive so `set_now` does not bypass `set_item`/`set_through`.
    anchor = lnp.asarray(numpy.ones(BUG9_SIZE, dtype=numpy.float64)) + 1.0
    assert anchor._node.pending

    # Spy on `array._plain_assignment_fits` to prove which assignments stay in C vs fall back to Python.
    py_calls: list[Any] = []
    orig_fits = array._plain_assignment_fits

    def spy_fits(target: Any, index: Any, value: Any) -> bool:
        """Record fallback to Python `_plain_assignment_fits`."""
        py_calls.append(value)
        return orig_fits(target, index, value)

    monkeypatch.setattr(array, "_plain_assignment_fits", spy_fits)

    # Safe assignments stay on the C `set_item` fast path (two passes to exercise warm caches).
    for _ in range(2):
        u8 = lnp.zeros(BUG9_SIZE, dtype=numpy.uint8)
        u8[0] = 0
        u8[1] = 255
        i8 = lnp.zeros(BUG9_SIZE, dtype=numpy.int8)
        i8[0] = -128
        i8[1] = 127
        f64 = lnp.zeros(BUG9_SIZE, dtype=numpy.float64)
        f64[0] = 1.5
        f64[1] = 42
        c128 = lnp.zeros(BUG9_SIZE, dtype=numpy.complex128)
        c128[0] = 1j
        assert py_calls == []
        assert int(u8.gather()[:2].sum()) == 255
        assert int(i8.gather()[:2].sum()) == -1
        assert float(f64.gather()[:2].sum()) == 43.5
        assert complex(c128.gather()[0]) == 1j

    # Unsafe assignments must return `Miss` from C `set_item` and delegate to Python.
    unsafe_cases = [
        (numpy.uint8, 300),
        (numpy.uint8, -1),
        (numpy.int8, 128),
        (numpy.int8, -129),
        (numpy.int64, float("nan")),
        (numpy.int64, float("inf")),
        (numpy.float64, 1j),
        (numpy.float64, 1 << 2000),
    ]
    for dtype, bad_val in unsafe_cases:
        py_calls.clear()
        arr = lnp.zeros(BUG9_SIZE, dtype=dtype)
        try:
            arr[0] = bad_val
        except (OverflowError, ValueError, TypeError):
            pass
        assert len(py_calls) == 1, f"C set_item failed to delegate {bad_val!r} into {dtype}"

    # Also test `set_through` (pending index) after warming `array._assignable`:
    # a valid write warms `_assignable`, then an out-of-range scalar must still delegate to Python.
    through_calls: list[Any] = []
    orig_through_fits = array._assignment_fits

    def spy_through_fits(target: Any, parts: Any, value: Any) -> bool:
        """Record fallback to Python `_assignment_fits`."""
        through_calls.append(value)
        return orig_through_fits(target, parts, value)

    monkeypatch.setattr(array, "_assignment_fits", spy_through_fits)
    array._assignable.clear()
    idx = lnp.asarray(numpy.array([0, 1], dtype=numpy.intp)) + 0
    u8_warm = lnp.zeros(BUG9_SIZE, dtype=numpy.uint8)
    u8_warm[idx] = 10  # Warms `_assignable` via Python.
    assert len(through_calls) == 1
    through_calls.clear()
    u8_warm[idx] = 20  # Safe scalar hits C `set_through` fast path without Python fallback.
    assert through_calls == []
    assert int(u8_warm.gather()[:2].sum()) == 40

    idx2 = lnp.asarray(numpy.array([0, 1], dtype=numpy.intp)) + 0
    u8_bad = lnp.zeros(BUG9_SIZE, dtype=numpy.uint8)
    i64_warm = lnp.zeros(BUG9_SIZE, dtype=numpy.int64)
    idx3 = lnp.asarray(numpy.array([0, 1], dtype=numpy.intp)) + 0
    i64_warm[idx3] = 5
    assert int(i64_warm.gather()[:2].sum()) == 10
    idx4 = lnp.asarray(numpy.array([0, 1], dtype=numpy.intp)) + 0
    i64_bad = lnp.zeros(BUG9_SIZE, dtype=numpy.int64)

    if hasattr(array, "_assignment_value_fits"):
        # Post-merge: C `set_through` returns `Miss` and Python raises NumPy's exact error immediately,
        # leaving both target arrays unchanged and usable for subsequent valid writes and reads.
        with pytest.raises(OverflowError):
            u8_bad[idx2] = 300
        u8_bad[idx2] = 255
        assert int(u8_bad.gather()[:2].sum()) == 510

        with pytest.raises(ValueError):
            i64_bad[idx4] = float("nan")
        i64_bad[idx4] = 7
        assert int(i64_bad.gather()[:2].sum()) == 14
    else:
        # Standalone branch (pre-merge): prove C `set_through` returned `Miss` and delegated to Python.
        setitem_calls: list[Any] = []
        through_calls.clear()
        orig_defer = array._defer_write

        def spy_defer(*args: Any, **kwargs: Any) -> Any:
            """Record Python `_defer_write` invocations."""
            setitem_calls.append(args)
            return orig_defer(*args, **kwargs)

        monkeypatch.setattr(array, "_defer_write", spy_defer)
        u8_bad[idx2] = 300
        i64_bad[idx4] = float("nan")
        assert len(setitem_calls) == 2

    # Clean up anchor.
    _ = anchor.gather()
