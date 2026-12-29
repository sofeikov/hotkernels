"""Regression tests for `install()`, `enabled()`, `uninstall()`, and `report()` lifecycle bugs (#675).

Covers:
1. `install(inexact=True)` under `np.seterr(all="raise")` and transactional rollback on mid-install errors.
2. Concurrent `scipy.special` / `bottleneck` import vs `enabled()` without deadlock.
3. `os.fork()` while another thread is inside `enabled()`.
4. Repeated `with hotkernels.enabled():` reusing verified self-tests and `ufunc.call` calibration.
5. Overlapping `enabled()` blocks across asyncio tasks, threads, and nested scopes.
6. Propagation of `KeyboardInterrupt` and time-limit exceptions out of `install()`.
7. `importlib.reload(hotkernels)` preserving live state, `uninstall()`, and `report()`.
8. Deferred-module self-test probes omitted from `report()` "Left to NumPy" counts.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import threading
import time
from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import _binding
from hotkernels.environment import unsupported_reason

pytestmark = pytest.mark.skipif(unsupported_reason() is not None, reason="hotkernels does not install here")

# Subprocess timeout in seconds for deadlock and signal tests.
SUBPROCESS_TIMEOUT_S = 30
# Upper bound in milliseconds for warm repeated `with hotkernels.enabled():` entries.
WARM_ENABLED_MAX_MS = 25.0
# Array size used to verify exact NumPy equivalence and temporary elision.
CHECK_N = 10_001
# Array size above `cumsum` minimum threshold for overlapping `enabled(inexact=True)` test.
CUMSUM_N = 50_000
# Number of fork iterations in the multi-threaded fork regression test.
FORK_ITERATIONS = 5
# Number of timer sweeps for signal propagation tests.
SIGNAL_SWEEP_STEPS = 40
# Small array size for checking temporary elision after cached re-install.
ELIDE_N = 8


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Start and finish every in-process test with hotkernels uninstalled."""
    hotkernels.uninstall()
    yield
    hotkernels.uninstall()


def _run_python(script: str, timeout: int = SUBPROCESS_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    """Execute a snippet in a clean Python subprocess.

    Args:
        script: Dedented Python source code to run with `-c`.
        timeout: Maximum wall time in seconds before failing.

    Returns:
        The completed subprocess result.
    """
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _applied_count() -> int:
    """Return the number of binding hooks currently applied."""
    return sum(_binding.applied(name) for name in _binding.hooks())


def test_install_inexact_under_seterr_raise() -> None:
    """`install(inexact=True)` succeeds under `np.seterr(all='raise')` without changing errstate."""
    x = np.linspace(-3.0, 3.0, CHECK_N)
    exact = np.sin(x)
    previous = np.seterr(all="raise")
    try:
        hotkernels.install(inexact=True)
        rep = hotkernels.report()
        assert rep.installed
        assert not rep.problems
        assert np.geterr() == {"divide": "raise", "over": "raise", "under": "raise", "invalid": "raise"}
        hotkernels.uninstall()
        assert _applied_count() == 0
        assert np.array_equal(np.sin(x), exact)
    finally:
        np.seterr(**previous)


def test_install_rollback_on_mid_install_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected exception raised mid-`install(inexact=True)` rolls back every hook cleanly."""

    class TimeLimit(Exception):
        """Synthetic time-limit exception raised during install."""

    x = np.linspace(-3.0, 3.0, CHECK_N)
    exact = np.sin(x)

    def boom(*_args, **_kwargs) -> bool:
        """Raise `TimeLimit` from inside ULP verification."""
        raise TimeLimit("time limit reached")

    monkeypatch.setattr(hotkernels, "_arrays_within_ulp", boom)
    with pytest.raises(TimeLimit, match="time limit reached"):
        hotkernels.install(inexact=True)

    assert not hotkernels.report().installed
    assert _applied_count() == 0
    assert np.array_equal(np.sin(x), exact)
    hotkernels.uninstall()
    assert _applied_count() == 0


def test_no_deadlock_on_concurrent_scipy_special_import() -> None:
    """Importing `scipy.special` concurrently with `enabled()` does not deadlock."""
    script = """
    import faulthandler, sys, threading, time
    import numpy, hotkernels
    from hotkernels.hooks import SCIPY_HOOKS

    hotkernels.install(inexact=True)
    faulthandler.dump_traceback_later(15, exit=True)

    def load():
        import scipy.special

    def switch():
        while "scipy.special" not in sys.modules:
            time.sleep(0.001)
        with hotkernels.enabled(inexact=True, bottleneck=False):
            pass

    threads = [threading.Thread(target=fn) for fn in (load, switch)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    rep = hotkernels.report()
    assert rep.installed
    assert not rep.problems, rep.problems
    from hotkernels import _binding
    assert all(_binding.applied(h) for h in SCIPY_HOOKS)
    hotkernels.uninstall()
    print("ok")
    """
    done = _run_python(script, timeout=25)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


def test_no_deadlock_on_concurrent_bottleneck_import() -> None:
    """Importing `bottleneck` concurrently with `enabled()` does not deadlock."""
    pytest.importorskip("bottleneck")
    script = """
    import faulthandler, sys, threading, time
    import numpy, hotkernels
    from hotkernels.hooks import BOTTLENECK_HOOKS

    hotkernels.install()
    faulthandler.dump_traceback_later(15, exit=True)

    def load():
        import bottleneck

    def switch():
        while "bottleneck.reduce" not in sys.modules:
            time.sleep(0.001)
        with hotkernels.enabled(inexact=True, bottleneck=True):
            pass

    threads = [threading.Thread(target=fn) for fn in (load, switch)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    rep = hotkernels.report()
    assert rep.installed
    assert not rep.problems, rep.problems
    from hotkernels import _binding
    assert all(_binding.applied(h) for h in BOTTLENECK_HOOKS)
    hotkernels.uninstall()
    print("ok")
    """
    done = _run_python(script, timeout=25)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork() not available")
def test_fork_during_concurrent_enabled_does_not_hang() -> None:
    """Children forked while another thread toggles `enabled()` can call `install()` without hanging."""
    script = f"""
    import os, signal, threading, time, hotkernels

    stop = threading.Event()

    def switch():
        while not stop.is_set():
            with hotkernels.enabled():
                pass

    thread = threading.Thread(target=switch)
    thread.start()
    time.sleep(0.02)
    try:
        for _ in range({FORK_ITERATIONS}):
            pid = os.fork()
            if pid == 0:
                signal.alarm(5)
                hotkernels.install()
                assert hotkernels.report().installed
                hotkernels.uninstall()
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            assert status == 0, f"child exited with wait status {{status}}"
            time.sleep(0.005)
    finally:
        stop.set()
        thread.join()
    print("ok")
    """
    done = _run_python(script, timeout=SUBPROCESS_TIMEOUT_S)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


def test_repeated_enabled_reuses_calibration_and_self_test() -> None:
    """Subsequent `with hotkernels.enabled():` entries are fast and keep temporary elision active."""
    script = f"""
    import time, numpy as np, hotkernels

    def rank(x):
        with hotkernels.enabled():
            return np.argsort(x, kind="stable")

    x = np.random.default_rng(0).random(1000)
    rank(x)  # Cold install + self-tests + elide calibration.
    elapsed_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        rank(x)
        elapsed_ms.append((time.perf_counter() - t0) * 1e3)
    assert max(elapsed_ms) < {WARM_ENABLED_MAX_MS}, f"warm enabled() too slow: {{elapsed_ms}}"

    # Verify temporary elision remains enabled after uninstall() + cached install().
    with hotkernels.enabled():
        addrs = []
        def fresh():
            arr = np.full({ELIDE_N}, 4.0)
            addrs.append(arr.ctypes.data)
            return arr
        out = fresh() + 1.0
        assert out.ctypes.data == addrs[0], "temporary elision lost after re-install"

    # Verify toggling inexact inside install() is fast after warmup.
    hotkernels.install()
    with hotkernels.enabled(inexact=True):
        pass
    t0 = time.perf_counter()
    with hotkernels.enabled(inexact=True):
        pass
    toggle_ms = (time.perf_counter() - t0) * 1e3
    assert toggle_ms < 2 * {WARM_ENABLED_MAX_MS}, f"warm enabled(inexact=True) toggle too slow: {{toggle_ms}}"
    hotkernels.uninstall()
    print("ok")
    """
    done = _run_python(script, timeout=SUBPROCESS_TIMEOUT_S)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


def test_overlapping_enabled_asyncio_stays_active_until_last_exits() -> None:
    """Overlapping asyncio tasks keep `enabled(inexact=True)` active until the last task exits."""
    x = np.random.default_rng(0).random(CUMSUM_N)
    exact = np.cumsum(x)
    seen: list[tuple[bool, bool]] = []

    async def main() -> None:
        """Launch two overlapping tasks where the first closes before the second."""
        first_exited = asyncio.Event()

        async def first() -> None:
            """Enter `enabled(inexact=True)` and exit while `second` is still inside."""
            with hotkernels.enabled(inexact=True):
                await asyncio.sleep(0.01)
            first_exited.set()

        async def second() -> None:
            """Verify hooks remain active after `first` exits."""
            with hotkernels.enabled(inexact=True):
                await first_exited.wait()
                rep = hotkernels.report()
                seen.append((rep.installed, rep.inexact))

        await asyncio.gather(first(), second())

    asyncio.run(main())
    assert seen == [(True, True)]
    assert not hotkernels.report().installed
    assert np.array_equal(np.cumsum(x), exact)


def test_overlapping_enabled_threads_and_nested_base() -> None:
    """Out-of-order thread exits keep `enabled()` active until the last block closes."""
    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exited = threading.Event()
    b_state_after_a: list[tuple[bool, bool]] = []

    def task_a() -> None:
        """Enter first and exit before `task_b`."""
        with hotkernels.enabled(inexact=True):
            a_entered.set()
            b_entered.wait()
        a_exited.set()

    def task_b() -> None:
        """Enter second, inspect after `task_a` exits, then exit last."""
        a_entered.wait()
        with hotkernels.enabled(inexact=True):
            b_entered.set()
            a_exited.wait()
            rep = hotkernels.report()
            b_state_after_a.append((rep.installed, rep.inexact))

    ta = threading.Thread(target=task_a)
    tb = threading.Thread(target=task_b)
    ta.start()
    tb.start()
    ta.join()
    tb.join()

    assert b_state_after_a == [(True, True)]
    assert not hotkernels.report().installed

    # Overlapping enabled(inexact=True) inside top-level install() restores inexact=False only at end.
    hotkernels.install()
    gen_a = _overlapping_gen()
    gen_b = _overlapping_gen()
    next(gen_a)
    next(gen_b)
    assert hotkernels.report().installed and hotkernels.report().inexact
    with pytest.raises(StopIteration):
        next(gen_a)
    assert hotkernels.report().installed and hotkernels.report().inexact
    with pytest.raises(StopIteration):
        next(gen_b)
    assert hotkernels.report().installed and not hotkernels.report().inexact


def _overlapping_gen():
    """Yield once while holding `hotkernels.enabled(inexact=True)`."""
    with hotkernels.enabled(inexact=True):
        yield


def test_install_propagates_keyboard_interrupt_and_time_limit() -> None:
    """Signal-raised `KeyboardInterrupt`, `TimeoutError`, and custom exceptions escape `install()`."""
    script = f"""
    import signal, time, hotkernels
    from hotkernels import _binding

    def applied_count():
        return sum(_binding.applied(h) for h in _binding.hooks())

    class TimeLimit(Exception):
        pass

    for exc_cls in (KeyboardInterrupt, TimeoutError, TimeLimit):
        rang = False
        def ring(*_args):
            nonlocal_flag["rang"] = True
            raise exc_cls("boom")
        nonlocal_flag = {{"rang": False}}
        signal.signal(signal.SIGALRM, ring)
        # Measure a clean cold install time in a fresh helper? Here just sweep tight intervals.
        t0 = time.perf_counter()
        hotkernels.install()
        dur = max(time.perf_counter() - t0, 0.005)
        hotkernels.uninstall()
        out = lost = 0
        for k in range({SIGNAL_SWEEP_STEPS}):
            nonlocal_flag["rang"] = False
            try:
                signal.setitimer(signal.ITIMER_REAL, dur * (k + 0.5) / {SIGNAL_SWEEP_STEPS})
                hotkernels.install()
                lost += nonlocal_flag["rang"]
                signal.setitimer(signal.ITIMER_REAL, 0)
            except exc_cls:
                signal.setitimer(signal.ITIMER_REAL, 0)
                out += 1
                assert not hotkernels.report().installed
                assert applied_count() == 0, f"left {{applied_count()}} hooks on {{exc_cls.__name__}}"
                hotkernels.install()
            hotkernels.uninstall()
        assert lost == 0, f"{{exc_cls.__name__}}: left={{out}}, lost={{lost}}"

    hotkernels.install()
    assert hotkernels.report().installed and not hotkernels.report().problems
    hotkernels.uninstall()
    print("ok")
    """
    # Wrap the loop in a function so `signal.setitimer` triggers cleanly inside cold calibration too.
    cold_script = """
    import signal, hotkernels
    from hotkernels import _binding

    class TimeLimit(Exception):
        pass

    def run_case(exc_cls, delay):
        fired = [False]
        def ring(*_args):
            fired[0] = True
            raise exc_cls("interrupt")
        signal.signal(signal.SIGALRM, ring)
        try:
            signal.setitimer(signal.ITIMER_REAL, delay)
            hotkernels.install()
            signal.setitimer(signal.ITIMER_REAL, 0)
            assert not fired[0], f"{exc_cls.__name__} was swallowed at delay={delay}"
        except exc_cls:
            signal.setitimer(signal.ITIMER_REAL, 0)
            assert not hotkernels.report().installed
            left = sum(_binding.applied(h) for h in _binding.hooks())
            assert left == 0, f"{exc_cls.__name__} left {left} hooks applied"
        hotkernels.install()
        assert hotkernels.report().installed and not hotkernels.report().problems
        hotkernels.uninstall()
        print("ok")
    """
    # Test cold calibration interrupts across several delays in fresh subprocesses.
    base_cold = textwrap.dedent(cold_script)
    for exc_name in ("KeyboardInterrupt", "TimeoutError", "TimeLimit"):
        for delay in (0.005, 0.015, 0.03):
            prog = f"{base_cold}\nrun_case({exc_name}, {delay})\n"
            done = _run_python(prog, timeout=SUBPROCESS_TIMEOUT_S)
            assert done.returncode == 0, f"{exc_name} delay={delay}:\nstdout={done.stdout}\nstderr={done.stderr}"
            assert done.stdout.strip() == "ok"

    # Also run a warm sweep in one subprocess.
    done = _run_python(script, timeout=SUBPROCESS_TIMEOUT_S)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


def test_reload_preserves_state_uninstall_and_report() -> None:
    """`importlib.reload(hotkernels)` keeps active state, `uninstall()`, and `report()` working."""
    script = """
    import importlib, sys, hotkernels
    from hotkernels import _binding

    hotkernels.install()
    importlib.reload(hotkernels)
    assert hotkernels.report().installed
    hotkernels.uninstall()
    assert sum(_binding.applied(h) for h in _binding.hooks()) == 0
    assert not hotkernels.report().installed
    assert not any(type(f).__name__ == "_DeferredModuleFinder" for f in sys.meta_path)

    # Reload before deferred module import as well.
    hotkernels.install()
    importlib.reload(hotkernels)
    import bottleneck
    rep = hotkernels.report()
    assert rep.installed
    hotkernels.uninstall()
    assert sum(_binding.applied(h) for h in _binding.hooks()) == 0
    print("ok")
    """
    done = _run_python(script, timeout=SUBPROCESS_TIMEOUT_S)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    assert done.stdout.strip() == "ok"


def test_deferred_import_probes_not_counted_as_left_to_numpy() -> None:
    """Deferred self-tests for `bottleneck` and `scipy.special` do not leak into `left_to_numpy`."""
    pytest.importorskip("bottleneck")
    bn_script = """
    import hotkernels

    def left_counts(rep):
        return {k.numpy_call: k.left_to_numpy for k in rep.kernels if k.left_to_numpy}

    hotkernels.install(bottleneck=False)
    import bottleneck
    baseline = left_counts(hotkernels.report())
    hotkernels.uninstall()

    print(baseline)
    """
    # Compare fresh subprocesses with bottleneck=False vs bottleneck=True.
    base_run = _run_python(bn_script, timeout=SUBPROCESS_TIMEOUT_S)
    assert base_run.returncode == 0, base_run.stderr

    with_bn = """
    import hotkernels
    hotkernels.install(bottleneck=True)
    import bottleneck
    print({k.numpy_call: k.left_to_numpy for k in hotkernels.report().kernels if k.left_to_numpy})
    """
    bn_run = _run_python(with_bn, timeout=SUBPROCESS_TIMEOUT_S)
    assert bn_run.returncode == 0, bn_run.stderr
    assert bn_run.stdout.strip() == base_run.stdout.strip(), (bn_run.stdout, base_run.stdout)

    # Also verify pandas import when both pandas and bottleneck are present.
    pandas_base = """
    import hotkernels
    hotkernels.install(bottleneck=False)
    import pandas
    print({k.numpy_call: k.left_to_numpy for k in hotkernels.report().kernels if k.left_to_numpy})
    """
    pandas_bn = """
    import hotkernels
    hotkernels.install(bottleneck=True)
    import pandas
    print({k.numpy_call: k.left_to_numpy for k in hotkernels.report().kernels if k.left_to_numpy})
    """
    p_base = _run_python(pandas_base, timeout=SUBPROCESS_TIMEOUT_S)
    p_bn = _run_python(pandas_bn, timeout=SUBPROCESS_TIMEOUT_S)
    assert p_base.returncode == 0, p_base.stderr
    assert p_bn.returncode == 0, p_bn.stderr
    assert p_bn.stdout.strip() == p_base.stdout.strip(), (p_bn.stdout, p_base.stdout)

    # Verify scipy.special deferred probes leave zero calls and zero left_to_numpy.
    sp_script = """
    import hotkernels
    hotkernels.install(inexact=True, bottleneck=False)
    import scipy.special
    rep = hotkernels.report()
    scipy_rows = [k for k in rep.kernels if "scipy.special" in k.numpy_call]
    assert scipy_rows
    for row in scipy_rows:
        assert row.calls == 0, row
        assert not row.left_to_numpy, row
    hotkernels.uninstall()
    print("ok")
    """
    sp_run = _run_python(sp_script, timeout=SUBPROCESS_TIMEOUT_S)
    assert sp_run.returncode == 0, sp_run.stderr
    assert sp_run.stdout.strip() == "ok"
