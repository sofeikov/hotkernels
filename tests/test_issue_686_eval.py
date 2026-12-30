"""Regression tests for Bugs 1–8 of issue #686 (lazy evaluation, interrupts, callbacks, forks, threads).

Covers re-entrancy guards (Bug 1), Ctrl-C / `KeyboardInterrupt` atomic commits
(Bug 2), `np.errstate(call=...)` callback capture and restoration (Bug 3),
reference-cycle-free failure storage (Bug 4), `os.register_at_fork` lock
handling (Bug 5), per-thread `compute_pending` scoping (Bug 6), locked
watermark audits under multi-threaded stress (Bug 7), and thread-scoped
warning capture without resetting warning registries (Bug 8).

Parametrized over both `"python"` and `"c"` cores with sizes `>= fuse.MIN_ELEMENTS`
(32,768) where fusion applies.
"""
from __future__ import annotations

import dis
import gc
import logging
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time
import warnings
import weakref
from typing import Any, Iterator

import numpy
import pytest

import hotkernels
from hotkernels import _core as hotkernels_core
from hotkernels.lazy import array, evaluate, fuse, get_lazy, graph

# Core modes tested across every fixture.
CORE_MODES = ("python", "c")
# Array size >= `fuse.MIN_ELEMENTS` (32,768) so fusion activates unconditionally.
LARGE_SIZE = 40_000
# Array size >= `evaluate.LEND_BYTES` (256 KiB = 32,768 float64s) for lending tests.
LEND_SIZE = 200_000
# Matrix side for the Bug 2 momentum loop (1,000,000 float64 elements = 8 MiB).
MOMENTUM_SIDE = 600
# Number of momentum loop iterations in Bug 2 tests.
MOMENTUM_STEPS = 10
# Number of SIGALRM interrupt trials in Bug 2 tests.
INTERRUPT_TRIALS = 20
# Initial SIGALRM timer step in seconds for Bug 2 tests.
INTERRUPT_STEP_S = 0.00025
# Timeout in seconds for child fork processes in Bug 5 tests.
FORK_TIMEOUT_S = 10.0
# Low memory watermark (1 MB) for Bug 7 multi-threaded stress test.
LOW_WATERMARK_BYTES = 1_000_000
# Stress test matrix side for Bug 7 (200x200 float64 = 320 KiB >= WATERMARK_MIN_BYTES).
STRESS_SIDE = 200
# Stress test duration in seconds for Bug 7.
STRESS_DURATION_S = 1.5
# Number of worker threads in Bug 7 stress test.
STRESS_THREADS = 4
# Number of loop iterations for Bug 8 warning deduplication checks.
WARN_LOOP_STEPS = 20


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
    else:
        array.use_core(None)
        assert not array.core_in_use()
    return before


@pytest.fixture(params=CORE_MODES)
def plain_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide plain `get_lazy()` without `fuse.enable()` on both Python and C cores.

    Args:
        request: Pytest fixture request carrying `"python"` or `"c"`.

    Yields:
        `(lazy_numpy_namespace, mode)`.
    """
    mode: str = request.param
    before = _set_core(mode)
    fuse.disable()
    try:
        yield get_lazy(), mode
    finally:
        array.use_core(before)
        if graph._pending:
            gc.collect()


@pytest.fixture(params=CORE_MODES)
def fused_env(request: pytest.FixtureRequest) -> Iterator[tuple[Any, str]]:
    """Provide `get_lazy()` with `fuse.enable()` on both Python and C cores.

    Args:
        request: Pytest fixture request carrying `"python"` or `"c"`.

    Yields:
        `(lazy_numpy_namespace, mode)`.
    """
    mode: str = request.param
    before = _set_core(mode)
    fuse._flagged.clear()
    assert fuse.enable()
    try:
        yield get_lazy(), mode
    finally:
        fuse.disable()
        fuse._flagged.clear()
        array.use_core(before)
        if graph._pending:
            gc.collect()


# ---------------------------------------------------------------------------
# Bug 1: Callback or signal handler reading a lazy array during a gather
# ---------------------------------------------------------------------------


def test_bug1_errstate_callback_cyclic_read_raises_cleanly(fused_env: tuple[Any, str]) -> None:
    """Reading a lazy array depending on an in-progress node raises `RuntimeError` instead of crashing.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    state = lnp.asarray(numpy.linspace(0.0, 1.0, LEND_SIZE))
    log: list[Any] = []

    def report(kind: str, flag: int) -> None:
        """Read `state[5]` during divide-by-zero; cyclic dependency must raise `RuntimeError`."""
        try:
            log.append(float(state[5]))
        except RuntimeError as error:
            log.append(("reentrant", str(error)))

    with numpy.errstate(divide="call", invalid="ignore", call=report):
        for _ in range(3):
            rate = (state * 2.0 - 5.0) / (state * 0.0)
            state = lnp.minimum(rate, 1.0) + state
            total = float(state.sum())
            assert numpy.isneginf(total) or numpy.isnan(total)

    assert len(log) == 1
    assert log[0][0] == "reentrant"
    assert not graph._in_progress


def test_bug1_errstate_callback_reads_unrelated_and_settled_arrays(fused_env: tuple[Any, str]) -> None:
    """Callbacks reading settled or unrelated pending lazy arrays succeed without corrupting the outer gather.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    settled = lnp.asarray(numpy.arange(LARGE_SIZE, dtype=numpy.float64))
    unrelated = lnp.asarray(numpy.arange(LARGE_SIZE, dtype=numpy.float64)) * 2.0 + 3.0
    assert unrelated._node.pending
    observed: list[tuple[float, float]] = []

    def report(kind: str, flag: int) -> None:
        """Read both a settled lazy array and an unrelated pending lazy array."""
        observed.append((float(settled[5]), float(unrelated[5])))

    with numpy.errstate(divide="call", call=report):
        num = lnp.asarray(numpy.ones(LEND_SIZE)) * 2.0
        den = lnp.asarray(numpy.zeros(LEND_SIZE)) * 1.0
        out = (num / den + 1.0).gather()

    assert observed == [(5.0, 13.0)]
    assert numpy.all(numpy.isposinf(out))
    assert not unrelated._node.pending
    assert not graph._in_progress


def test_bug1_signal_handler_reentrant_read_during_gather(plain_env: tuple[Any, str]) -> None:
    """A `SIGALRM` handler reading unrelated or cyclic lazy arrays during gather never crashes or corrupts.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    src = numpy.ones(LEND_SIZE, dtype=numpy.float64)
    unrelated = lnp.asarray(src) * 3.0 + 1.0
    base = lnp.asarray(src)
    chain = base
    for _ in range(15):
        chain = chain + 1.0

    results: list[Any] = []
    old_handler = signal.getsignal(signal.SIGALRM)

    def on_alarm(signum: int, frame: Any) -> None:
        """Read an unrelated lazy array and probe the cyclic target on signal delivery."""
        results.append(("unrelated", float(unrelated[0])))
        try:
            results.append(("cyclic", float(chain[0])))
        except RuntimeError:
            results.append(("cyclic_blocked", None))

    signal.signal(signal.SIGALRM, on_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.0002)
        got = chain.gather()
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)

    assert numpy.array_equal(got, src + 15.0)
    for tag, val in results:
        if tag == "unrelated":
            assert val == 4.0
    assert not graph._in_progress


# ---------------------------------------------------------------------------
# Bug 2: Ctrl-C (`KeyboardInterrupt`) during gather leaves no silent corruption
# ---------------------------------------------------------------------------


def _run_momentum(mod: Any, start: numpy.ndarray) -> Any:
    """Run a 10-step momentum update (`v *= 0.9; v += 0.1 * w; w -= v`).

    Args:
        mod: Either `numpy` or a lazy NumPy namespace.
        start: Initial 2-D float64 weights array.

    Returns:
        Updated weights array (lazy or plain).
    """
    w = mod.asarray(start) * 1.0
    v = mod.zeros(start.shape)
    for _ in range(MOMENTUM_STEPS):
        v *= 0.9
        v += 0.1 * w
        w -= v
    return w


def _run_interrupt_trials(lnp: Any, seed: int) -> tuple[int, int]:
    """Run momentum gather trials interrupted by a gated `SIGALRM` handler.

    Uses a gated `armed` flag so a late macOS/Linux timer signal can never
    escape `try:` and crash a `pytest-xdist` worker.

    Args:
        lnp: Lazy NumPy namespace.
        seed: Random seed for initial weights.

    Returns:
        `(interrupted_count, wrong_count)`.
    """
    start = numpy.random.default_rng(seed).random((MOMENTUM_SIDE, MOMENTUM_SIDE)) + 1.0
    want = _run_momentum(numpy, start)
    armed = [False]

    def on_alarm(signum: int, frame: Any) -> None:
        """Raise `KeyboardInterrupt` only while a trial gather is armed."""
        if armed[0]:
            armed[0] = False
            raise KeyboardInterrupt

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, on_alarm)
    interrupted = 0
    wrong = 0
    try:
        for trial in range(INTERRUPT_TRIALS):
            w = _run_momentum(lnp, start)
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, INTERRUPT_STEP_S * (trial + 1))
                got = w.gather()
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            except KeyboardInterrupt:
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                interrupted += 1
                got = w.gather()
            finally:
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            if not numpy.array_equal(got, want):
                wrong += 1
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
    return interrupted, wrong


def test_bug2_keyboard_interrupt_momentum_fused(fused_env: tuple[Any, str]) -> None:
    """Interrupting a fused momentum gather with `KeyboardInterrupt` never corrupts a retry gather.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    interrupted, wrong = _run_interrupt_trials(lnp, seed=0)
    assert wrong == 0, f"{wrong} of {interrupted} interrupted gathers returned silently wrong values"
    assert interrupted > 0


def test_bug2_keyboard_interrupt_momentum_plain(plain_env: tuple[Any, str]) -> None:
    """Interrupting a plain (unfused) momentum gather with `KeyboardInterrupt` never corrupts a retry.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    interrupted, wrong = _run_interrupt_trials(lnp, seed=1)
    assert wrong == 0, f"{wrong} of {interrupted} interrupted gathers returned silently wrong values"
    assert interrupted > 0


def test_bug2_keyboard_interrupt_with_background_thread(fused_env: tuple[Any, str]) -> None:
    """Interrupting a fused gather while a background thread is alive never corrupts values.

    When any background thread exists (e.g. `pytest-xdist` or a thread pool),
    POSIX can deliver `SIGALRM` to the background thread instead of the main
    thread, bypassing per-thread `pthread_sigmask`.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    stop = threading.Event()
    bg = threading.Thread(target=stop.wait, daemon=True)
    bg.start()
    try:
        interrupted, wrong = _run_interrupt_trials(lnp, seed=2)
    finally:
        stop.set()
        bg.join(timeout=5.0)
    assert wrong == 0, f"{wrong} of {interrupted} interrupted gathers returned silently wrong values"
    assert interrupted > 0


def test_bug2_no_uncovered_jump_backward_in_eval_and_graph() -> None:
    """Critical `try:`/`with:` functions contain zero `JUMP_BACKWARD` instructions outside `co_exceptiontable`.

    Guards against CPython 3.13/3.14 jump-threading dropping loop-back
    `JUMP_BACKWARD` instructions out of `co_exceptiontable`, which would skip
    `finally:` and `LOCK.__exit__` when a signal fires there.
    """
    parse_table = getattr(dis, "_parse_exception_table", None)
    if parse_table is None:
        pytest.skip("dis._parse_exception_table unavailable on this Python version")
    targets = (
        evaluate.compute,
        evaluate.compute_pending,
        evaluate._planned,
        evaluate._compute_one,
        evaluate._Quiet.issue,
        graph.enter_signal_guard,
        graph.leave_signal_guard,
        graph.finish_signal_guard,
        graph._WarningCapture.start,
        graph._WarningCapture.stop,
        graph.pending_nodes,
    )
    uncovered: list[tuple[str, int, str]] = []
    for fn in targets:
        code = fn.__code__
        entries = parse_table(code)
        for instr in dis.get_instructions(code):
            if instr.opname.startswith("JUMP_BACKWARD"):
                covered = any(entry.start <= instr.offset < entry.end for entry in entries)
                if not covered:
                    uncovered.append((fn.__qualname__, instr.offset, instr.opname))
    assert uncovered == [], f"uncovered JUMP_BACKWARD instructions: {uncovered}"


# ---------------------------------------------------------------------------
# Bug 3: `np.errstate(divide="call", call=f)` gathered outside the block
# ---------------------------------------------------------------------------


def test_bug3_errstate_call_gathered_outside_block(fused_env: tuple[Any, str]) -> None:
    """Gathering an operation outside `np.errstate(divide='call', call=f)` invokes `f` and restores `errcall`.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    seen_small: list[str] = []
    seen_large_a: list[str] = []
    seen_large_b: list[str] = []

    def outer_sentinel(kind: str, flag: int) -> None:
        """Sentinel outer errcall that must be preserved after gather."""

    prev_call = numpy.geterrcall()
    numpy.seterrcall(outer_sentinel)
    try:
        with lnp.errstate(divide="call", call=lambda kind, flag: seen_small.append(kind)):
            r_small = lnp.asarray(numpy.ones(4)) / lnp.asarray(numpy.zeros(4))
        with lnp.errstate(divide="call", call=lambda kind, flag: seen_large_a.append(kind)):
            r_a = lnp.asarray(numpy.ones(LARGE_SIZE)) / lnp.asarray(numpy.zeros(LARGE_SIZE))
        with lnp.errstate(divide="call", call=lambda kind, flag: seen_large_b.append(kind)):
            r_b = lnp.asarray(numpy.ones(LARGE_SIZE)) / lnp.asarray(numpy.zeros(LARGE_SIZE))

        assert r_a._node.pending and r_b._node.pending
        got_small, got_a, got_b = hotkernels.lazy.gather(r_small, r_a, r_b)

        assert numpy.all(numpy.isposinf(got_small))
        assert numpy.all(numpy.isposinf(got_a))
        assert numpy.all(numpy.isposinf(got_b))
        assert seen_small == ["divide by zero"]
        assert seen_large_a == ["divide by zero"]
        assert seen_large_b == ["divide by zero"]
        assert numpy.geterrcall() is outer_sentinel
    finally:
        numpy.seterrcall(prev_call)


def test_bug3_errstate_call_small_deferred_plain(plain_env: tuple[Any, str]) -> None:
    """Exact 4-element Bug 3 repro stays deferred in plain mode and invokes `call` on `.gather()`.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    seen: list[str] = []
    with lnp.errstate(divide="call", call=lambda kind, flag: seen.append(kind)):
        r = lnp.asarray(numpy.ones(4)) / lnp.asarray(numpy.zeros(4))
    assert r._node.pending
    got = r.gather()
    assert numpy.all(numpy.isposinf(got))
    assert seen == ["divide by zero"]


def test_bug3_errstate_log_gathered_outside_block(plain_env: tuple[Any, str]) -> None:
    """Gathering an operation outside `np.errstate(divide='log', call=logger)` logs via that logger.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    messages: list[str] = []

    class _Writer:
        """Minimal writeable handler accepted by `np.errstate(divide='log', call=...)`."""

        def write(self, msg: str) -> None:
            """Record NumPy's floating-point error log message.

            Args:
                msg: Formatted message from NumPy.
            """
            messages.append(msg)

    writer = _Writer()
    with lnp.errstate(divide="log", call=writer):
        r = lnp.asarray(numpy.ones(LARGE_SIZE)) / lnp.asarray(numpy.zeros(LARGE_SIZE))
    r.gather()
    assert any("divide by zero" in msg for msg in messages)


def test_bug3_errstate_call_callback_not_retained_in_caches(fused_env: tuple[Any, str]) -> None:
    """An `errstate(call=...)` callback and any large array it captures are collected after gather.

    Regression test ensuring neither `fuse._watched` nor `graph._last_errstate`
    pins `_ErrState.call` closures across tests or pool runs.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env

    def run_once() -> tuple[weakref.ref[Any], weakref.ref[Any]]:
        """Create a callback capturing a large array, gather under it, and return weakrefs."""
        captured = numpy.ones(LEND_SIZE, dtype=numpy.float64)
        seen: list[int] = []

        def callback(kind: str, flag: int) -> None:
            """Reference `captured` so retaining `callback` would pin the array."""
            seen.append(captured.size)

        with numpy.errstate(divide="call", call=callback):
            out = (lnp.asarray(numpy.ones(LARGE_SIZE)) / lnp.asarray(numpy.zeros(LARGE_SIZE))).gather()
        assert numpy.all(numpy.isposinf(out))
        assert seen == [LEND_SIZE]
        return weakref.ref(callback), weakref.ref(captured)

    cb_ref, arr_ref = run_once()
    gc.collect()
    assert cb_ref() is None, "errstate callback leaked in module cache"
    assert arr_ref() is None, "array captured by errstate callback leaked in module cache"


# ---------------------------------------------------------------------------
# Bug 4: Caught `FloatingPointError` must not leak dead pending siblings
# ---------------------------------------------------------------------------


def test_bug4_caught_fpe_does_not_leak_to_later_line(fused_env: tuple[Any, str]) -> None:
    """Dead sibling pending nodes are freed immediately when a `FloatingPointError` is caught.

    Runs with cyclic GC disabled to verify no reference cycle keeps dead nodes
    alive in `graph._pending`.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    load = numpy.arange(LARGE_SIZE, dtype=numpy.float64) + 1.0
    cap = numpy.arange(LARGE_SIZE, dtype=numpy.float64)

    def ratio() -> Any:
        """Evaluate two failing divisions under `divide='raise'` and catch the error."""
        try:
            with numpy.errstate(divide="raise"):
                return (lnp.asarray(load) / cap + 2.0 / lnp.asarray(cap)).gather()
        except FloatingPointError:
            return None

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        assert ratio() is None
        got = numpy.asarray(lnp.asarray(load) * 2.0)
        assert numpy.array_equal(got[:3], numpy.array([2.0, 4.0, 6.0]))
    finally:
        if was_enabled:
            gc.enable()

    # Re-gathering a held failed lazy array still raises the same FloatingPointError with its note.
    with numpy.errstate(divide="raise"):
        bad = lnp.asarray(load) / cap
    with pytest.raises(FloatingPointError) as first:
        bad.gather()
    with pytest.raises(FloatingPointError) as second:
        bad.gather()
    assert first.value is second.value
    assert getattr(first.value, "__notes__", None) == getattr(second.value, "__notes__", None)


# ---------------------------------------------------------------------------
# Bug 5: Forking while another thread evaluates lazily does not hang the child
# ---------------------------------------------------------------------------


def _fork_child_entry(mode: str, fused: bool, result_queue: Any) -> None:
    """Run lazy evaluation in a forked child process and report the sum over `result_queue`.

    Args:
        mode: `"python"` or `"c"`.
        fused: Whether `fuse.enable()` is active.
        result_queue: Multiprocessing queue receiving the child's computed float.
    """
    xp = get_lazy()
    arr = numpy.ones(LARGE_SIZE, dtype=numpy.float64)
    a = xp.asarray(arr)
    out = numpy.asarray((a * 2.0 + 1.0) * a)
    result_queue.put(float(out.sum()))


@pytest.mark.skipif(sys.platform == "win32", reason="os.fork is unavailable on Windows")
@pytest.mark.parametrize("use_fuse", [False, True])
def test_bug5_fork_while_background_thread_evaluates(plain_env: tuple[Any, str], use_fuse: bool) -> None:
    """A child forked while a background thread evaluates lazily finishes without hanging.

    Args:
        plain_env: Plain lazy namespace and core mode.
        use_fuse: Whether to also enable `fuse.enable()` during the test.
    """
    xp, mode = plain_env
    if use_fuse:
        assert fuse.enable()
    x = numpy.random.default_rng(0).random(LEND_SIZE)
    stop = threading.Event()
    started = threading.Event()

    def background() -> None:
        """Continuously evaluate lazy expressions until `stop` is set."""
        while not stop.is_set():
            a = xp.asarray(x)
            _ = numpy.asarray((a * 2.0 + 1.0) * a)
            started.set()

    worker = threading.Thread(target=background, daemon=True)
    worker.start()
    assert started.wait(timeout=5.0)
    try:
        ctx = mp.get_context("fork")
        q: Any = ctx.Queue()
        proc = ctx.Process(target=_fork_child_entry, args=(mode, use_fuse, q))
        proc.start()
        proc.join(FORK_TIMEOUT_S)
        alive = proc.is_alive()
        if alive:
            proc.kill()
            proc.join()
        assert not alive, "forked child hung during lazy evaluation"
        assert proc.exitcode == 0
        assert q.get(timeout=2.0) == float(LARGE_SIZE * 3.0)
    finally:
        stop.set()
        worker.join(timeout=5.0)
        if use_fuse:
            fuse.disable()


# ---------------------------------------------------------------------------
# Bug 6: One thread's valid line must not raise another thread's pending error
# ---------------------------------------------------------------------------


def test_bug6_thread_isolated_compute_pending(fused_env: tuple[Any, str]) -> None:
    """`numpy.asarray(z)` on one thread does not compute another thread's pending failing node.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    wrote = threading.Event()
    done = threading.Event()
    worker_result: list[str] = []

    def other_thread() -> None:
        """Create a pending failing sqrt node and gather it only after the main thread finishes."""
        with lnp.errstate(invalid="raise"):
            y = lnp.sqrt(lnp.asarray(numpy.linspace(-1.0, 1.0, LARGE_SIZE)))
            assert y._node.pending
            wrote.set()
            done.wait(timeout=5.0)
        try:
            y.gather()
            worker_result.append("no_error")
        except FloatingPointError:
            worker_result.append("fpe")

    # Keep worker threads daemon so a failure never hangs process exit.
    thread = threading.Thread(target=other_thread, daemon=True)
    thread.start()
    assert wrote.wait(timeout=5.0)
    try:
        z = lnp.asarray(numpy.ones(LARGE_SIZE)) * 2.0
        total = float(numpy.asarray(z).sum())
        assert total == float(LARGE_SIZE * 2.0)
    finally:
        done.set()
        thread.join(timeout=5.0)

    assert worker_result == ["fpe"]


def test_bug6_cross_thread_array_sharing_still_works(plain_env: tuple[Any, str]) -> None:
    """An array created on Thread A can still be consumed and gathered on Thread B.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    shared: list[Any] = []

    def producer() -> None:
        """Create two pending lazy arrays on a worker thread."""
        base = lnp.asarray(numpy.arange(LARGE_SIZE, dtype=numpy.float64))
        shared.append(base + 1.0)
        shared.append(base * 3.0)

    thread = threading.Thread(target=producer)
    thread.start()
    thread.join(timeout=5.0)

    a, b = shared
    assert a._node.pending and b._node.pending
    # Consuming `a` in a new expression on the main thread and flushing via `numpy.asarray`.
    c = a * 2.0
    got_c = numpy.asarray(c)
    assert numpy.array_equal(got_c, (numpy.arange(LARGE_SIZE, dtype=numpy.float64) + 1.0) * 2.0)
    # Directly converting `b` (created on Thread A) via `numpy.asarray` on the main thread.
    got_b = numpy.asarray(b)
    assert numpy.array_equal(got_b, numpy.arange(LARGE_SIZE, dtype=numpy.float64) * 3.0)


# ---------------------------------------------------------------------------
# Bug 7: Low `memory_watermark` with several threads
# ---------------------------------------------------------------------------


def test_bug7_low_watermark_multithreaded_stress(plain_env: tuple[Any, str]) -> None:
    """Concurrent multi-threaded gathers under a 1 MB watermark raise zero errors and stay exact.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    orig_wm = graph.MEMORY_WATERMARK
    orig_interval = sys.getswitchinterval()
    assert fuse.enable(memory_watermark=LOW_WATERMARK_BYTES)
    source = numpy.random.default_rng(0).random((STRESS_SIDE, STRESS_SIDE))

    expected = numpy.zeros((STRESS_SIDE, STRESS_SIDE))
    for _ in range(MOMENTUM_STEPS):
        expected *= 0.9
        expected += 0.1 * source

    errors: list[BaseException] = []
    gathers = [0]
    counter_lock = threading.Lock()
    stop_at = time.monotonic() + STRESS_DURATION_S

    def work() -> None:
        """Repeatedly run a deferred smoothing loop and gather under watermark pressure."""
        local_count = 0
        while time.monotonic() < stop_at:
            try:
                a = lnp.asarray(source)
                w = lnp.zeros((STRESS_SIDE, STRESS_SIDE))
                for _ in range(MOMENTUM_STEPS):
                    w *= 0.9
                    w += 0.1 * a
                got = w.gather()
                if not numpy.array_equal(got, expected):
                    errors.append(AssertionError("mismatch in multithreaded watermark gather"))
                    return
                local_count += 1
            except Exception as error:
                errors.append(error)
                return
        with counter_lock:
            gathers[0] += local_count

    sys.setswitchinterval(1e-4)
    try:
        threads = [threading.Thread(target=work, daemon=True) for _ in range(STRESS_THREADS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
    finally:
        sys.setswitchinterval(orig_interval)
        fuse.disable()
        graph.MEMORY_WATERMARK = orig_wm

    assert not errors, f"multithreaded low-watermark errors: {errors!r}"
    assert gathers[0] > 0


# ---------------------------------------------------------------------------
# Bug 8: Warnings deduplication and multi-thread warning isolation
# ---------------------------------------------------------------------------


_BUG8_SUBPROCESS_SCRIPT = """
import sys, warnings, numpy, hotkernels
from hotkernels.lazy import array
mode = sys.argv[1]
core_mode = sys.argv[2]
if core_mode == "python":
    array.use_core(None)
if mode == "fused":
    hotkernels.fuse.enable()
np = numpy if mode == "numpy" else hotkernels.get_lazy()
x = np.asarray(numpy.linspace(0.0, 1.0, {size}))
def helper():
    warnings.warn("tol is ignored")
for step in range({steps}):
    helper()
    loss = float(np.sum(1.0 / x + step))
"""


@pytest.mark.parametrize("mode", ["lazy", "fused"])
@pytest.mark.parametrize("core_mode", CORE_MODES)
def test_bug8_warnings_shown_once_in_loop(mode: str, core_mode: str) -> None:
    """Lazy gathers do not reset `__warningregistry__`; both lazy and user warnings show once.

    Args:
        mode: `"lazy"` or `"fused"`.
        core_mode: `"python"` or `"c"`.
    """
    script = _BUG8_SUBPROCESS_SCRIPT.format(size=LARGE_SIZE, steps=WARN_LOOP_STEPS)
    proc = subprocess.run(
        [sys.executable, "-c", script, mode, core_mode],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert proc.stderr.count("RuntimeWarning: divide by zero") == 1, proc.stderr
    assert proc.stderr.count("UserWarning: tol is ignored") == 1, proc.stderr


def test_bug8_warnings_outer_catch_and_error_filter(fused_env: tuple[Any, str]) -> None:
    """Outer `catch_warnings(record=True)` and `simplefilter('error')` still work on lazy warnings.

    Args:
        fused_env: Fused lazy namespace and core mode.
    """
    lnp, _ = fused_env
    x = lnp.asarray(numpy.linspace(0.0, 1.0, LARGE_SIZE))

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        _ = float(lnp.sum(1.0 / x))
    assert any(issubclass(w.category, RuntimeWarning) and "divide by zero" in str(w.message) for w in recorded)
    assert all(w.filename == __file__ for w in recorded)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="divide by zero"):
            _ = float(lnp.sum(1.0 / x))


def test_bug8_other_thread_warnings_not_hijacked_or_lost(plain_env: tuple[Any, str]) -> None:
    """Warnings emitted on Thread B during Thread A's lazy gathers are neither lost nor misattributed.

    Args:
        plain_env: Plain lazy namespace and core mode.
    """
    lnp, _ = plain_env
    stop = threading.Event()

    def lazy_worker() -> None:
        """Repeatedly gather a lazy operation that emits RuntimeWarning."""
        zeros = numpy.zeros(LARGE_SIZE, dtype=numpy.float64)
        ones = numpy.ones(LARGE_SIZE, dtype=numpy.float64)
        while not stop.is_set():
            _ = (lnp.asarray(ones) / lnp.asarray(zeros)).gather()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        worker = threading.Thread(target=lazy_worker, daemon=True)
        worker.start()
        try:
            expected_count = 30
            for idx in range(expected_count):
                warnings.warn(f"bg-msg-{idx}", UserWarning)
                time.sleep(0.001)
        finally:
            stop.set()
            worker.join(timeout=5.0)

    user_msgs = [w for w in recorded if str(w.message).startswith("bg-msg-")]
    assert len(user_msgs) == expected_count
    assert all(w.filename == __file__ for w in user_msgs)
