"""Regression tests for GitHub issue #689 (`fuse.enable()` settings, CPU check, and `async_dispatch`).

Covers all five bugs from issue #689 across both pure-Python and C-core lazy modes:
1. `async_dispatch=True` lazy slice/in-place updates (`u[0] *= 0.5`, `u[1:-1] += 1.0`)
   on both unexposed (`np.array`) and exposed (`np.asarray`) lazy arrays while background
   jobs read the array, without breaking read-only errors on genuinely read-only arrays.
2. Multi-threaded `async_dispatch=True` concurrency under a short thread switch interval
   (`sys.setswitchinterval(1e-5)`) completing with zero `RuntimeError`/`IndexError`/`TypeError`.
3. Processor / environment gating in `fuse.ensure_library()`, `fuse.enable()`, and
   `replay.supported()` / `replay.unsupported_reason()` / `replay.enable()` when
   `environment.unsupported_reason()` reports an unsupported CPU (e.g. x86-64 without AVX2).
4. Second `fuse.enable()` updating `inexact` and `threads` on an already-active installation
   (whether installed by an earlier `fuse.enable()` or by `hotkernels.install()`).
5. `fuse.disable()` preserving a package installation created or modified by user code
   (`hotkernels.install(...)`), including across `importlib.reload(hotkernels)`.
"""
from __future__ import annotations

import collections
import importlib
import sys
import threading
import time
from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import environment
from hotkernels.lazy import array, fuse

# Grid shape large enough to trigger async dispatch (> DEFAULT_ASYNC_MIN_ELEMENTS = 32,768).
GRID_SHAPE = (300, 300)
# 1D array length above `inexact` math threshold for `np.exp` verification.
INEXACT_N = 100_000
# Number of worker threads for the Bug 2 concurrency stress test.
CONCURRENCY_THREADS = 4
# Duration in seconds for the Bug 2 race stress test.
CONCURRENCY_DURATION_S = 1.5
# Thread switch interval in seconds to amplify scheduling interleavings.
SHORT_SWITCH_INTERVAL_S = 1e-5
# Simulated x86-64 missing-AVX2 reason string matching `environment.unsupported_reason()`.
NO_AVX2_REASON = "needs a processor with the x86-64-v3 instruction sets, and this one lacks avx2"


@pytest.fixture(autouse=True)
def _clean_lifecycle() -> Iterator[None]:
    """Reset fusion, replay, and package installation state around each test."""
    hotkernels.replay.disable()
    hotkernels.replay.clear()
    fuse.disable()
    hotkernels.uninstall()
    yield
    hotkernels.replay.disable()
    hotkernels.replay.clear()
    fuse.disable()
    hotkernels.uninstall()


@pytest.fixture
def core_mode(request: pytest.FixtureRequest) -> Iterator[str]:
    """Run a lazy test with either the pure-Python node builder or the C core.

    Args:
        request: Pytest fixture request supplying `"python"` or `"c"`.

    Yields:
        The active core mode name.
    """
    mode = request.param
    before = array._core
    if mode == "c":
        if before is None:
            pytest.skip("hotkernels._core is not built")
        array.use_core(before)
    else:
        array.use_core(None)
    try:
        yield mode
    finally:
        array.use_core(before)


# ---------------------------------------------------------------------------
# Bug 1: async_dispatch slice/in-place updates while background job reads array
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug1_stencil_and_monitor_slice_inplace_unexposed(core_mode: str) -> None:
    """Unexposed `np.array` supports `u[0] *= 0.5` and `u[1:-1] += 1.0` during async flight."""
    del core_mode
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(async_dispatch=True)
    lnp = hotkernels.get_lazy()

    # Repro 1.1: stencil store reading `u`, then boundary-row in-place scale on `u`.
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal(GRID_SHAPE)
    u = lnp.array(u0)
    v = lnp.array(u)
    v[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    u[0] *= 0.5

    ref_u = u0.copy()
    ref_v = u0.copy()
    ref_v[1:-1, 1:-1] = 0.25 * (ref_u[:-2, 1:-1] + ref_u[2:, 1:-1] + ref_u[1:-1, :-2] + ref_u[1:-1, 2:])
    ref_u[0] *= 0.5
    np.testing.assert_array_equal(u.gather(), ref_u)
    np.testing.assert_array_equal(v.gather(), ref_v)

    # Repro 1.2: deferred reduction monitor reading `u`, then slice in-place add on `u`.
    u2_init = np.ones(GRID_SHAPE) * 2.0
    u2 = lnp.array(u2_init)
    energy = lnp.sum(u2 * u2)
    u2[1:-1] += 1.0
    assert float(energy) == float(np.sum(u2_init * u2_init))
    ref_u2 = u2_init.copy()
    ref_u2[1:-1] += 1.0
    np.testing.assert_array_equal(u2.gather(), ref_u2)


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug1_exposed_lazy_slice_inplace_and_true_readonly(core_mode: str) -> None:
    """Exposed `np.asarray(raw)` allows lazy slice updates; genuinely read-only arrays still raise."""
    del core_mode
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(async_dispatch=True)
    lnp = hotkernels.get_lazy()

    # Exposed writable array: async reduction guards raw_a, yet lazy slice writes drain and succeed.
    raw_a = np.ones(GRID_SHAPE) * 2.0
    u = lnp.asarray(raw_a)
    energy = lnp.sum(u * u)
    assert raw_a.flags.writeable is False
    u[1:-1] += 1.0
    assert raw_a.flags.writeable is True
    assert float(energy) == float(np.sum((np.ones(GRID_SHAPE) * 2.0) ** 2))
    expected = np.ones(GRID_SHAPE) * 2.0
    expected[1:-1] += 1.0
    np.testing.assert_array_equal(raw_a, expected)

    # Exposed array with view taken BEFORE async reduction and updated AFTER.
    raw_b = np.ones(GRID_SHAPE) * 3.0
    ub = lnp.asarray(raw_b)
    sub_b = ub[1:-1]
    energy_b = lnp.sum(ub * ub)
    assert raw_b.flags.writeable is False
    sub_b += 2.0
    assert raw_b.flags.writeable is True
    assert float(energy_b) == float(np.sum((np.ones(GRID_SHAPE) * 3.0) ** 2))
    expected_b = np.ones(GRID_SHAPE) * 3.0
    expected_b[1:-1] += 2.0
    np.testing.assert_array_equal(raw_b, expected_b)

    # Exposed array with view taken DURING flight and gathered directly stays writable.
    raw_c = np.ones(GRID_SHAPE) * 4.0
    uc = lnp.asarray(raw_c)
    energy_c = lnp.sum(uc * uc)
    assert raw_c.flags.writeable is False
    view_c = uc[1:-1]
    got_view_c = view_c.gather()
    assert got_view_c.flags.writeable is True
    assert float(energy_c) == float(np.sum((np.ones(GRID_SHAPE) * 4.0) ** 2))

    # Genuinely read-only array MUST still raise ValueError on in-place slice update.
    raw_ro = np.ones(GRID_SHAPE) * 5.0
    raw_ro.flags.writeable = False
    uro = lnp.asarray(raw_ro)
    energy_ro = lnp.sum(uro * uro)
    with pytest.raises(ValueError, match="read-only"):
        uro[1:-1] += 1.0
    assert float(energy_ro) == float(np.sum(raw_ro * raw_ro))
    assert raw_ro.flags.writeable is False

    # Genuinely read-only view of a writable base MUST still raise ValueError.
    raw_base = np.ones(GRID_SHAPE) * 6.0
    ro_view = raw_base[1:-1]
    ro_view.flags.writeable = False
    uv = lnp.asarray(ro_view)
    with pytest.raises(ValueError, match="read-only"):
        uv[1:-1] += 1.0
    assert ro_view.flags.writeable is False


# ---------------------------------------------------------------------------
# Bug 2: multi-threaded async_dispatch=True concurrency race
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug2_multithreaded_async_dispatch_no_races(core_mode: str) -> None:
    """Four threads building independent expressions under `async_dispatch=True` hit zero races."""
    del core_mode
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(async_dispatch=True)
    lnp = hotkernels.get_lazy()

    prev_interval = sys.getswitchinterval()
    sys.setswitchinterval(SHORT_SWITCH_INTERVAL_S)
    source = np.random.default_rng(0).random((200, 200)) + 0.5
    ref_0 = float(((source - 1.0) * source + 2.0).sum())
    ref_2 = float(np.sqrt(source * 2.0 + 1.0).mean())
    seen: collections.Counter[str] = collections.Counter()
    errors: list[BaseException] = []
    stop = time.monotonic() + CONCURRENCY_DURATION_S

    def once() -> list[np.ndarray]:
        """Build and materialize three expressions using async background dispatch."""
        x = lnp.asarray(source)
        return [
            np.asarray(v)
            for v in (((x - 1.0) * x + 2.0).sum(), x * x - x, lnp.sqrt(x * 2.0 + 1.0).mean())
        ]

    def work() -> None:
        """Loop `once()` until `stop`, recording any exception."""
        while time.monotonic() < stop:
            seen["programs"] += 1
            try:
                out = once()
                assert float(out[0]) == ref_0
                assert float(out[2]) == ref_2
            except BaseException as exc:  # pragma: no cover - asserted empty below
                seen[f"{type(exc).__name__}: {exc}"[:80]] += 1
                if len(errors) < 5:
                    errors.append(exc)

    try:
        threads = [threading.Thread(target=work) for _ in range(CONCURRENCY_THREADS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(prev_interval)

    assert seen["programs"] > 0
    assert not errors, f"Unexpected errors: {dict(seen)}"
    assert set(seen) == {"programs"}, f"Unexpected errors: {dict(seen)}"


# ---------------------------------------------------------------------------
# Bug 3: processor check (x86-64 without AVX2) in fuse and replay
# ---------------------------------------------------------------------------

def test_bug3_unsupported_cpu_blocks_fuse_and_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """When `environment.unsupported_reason()` is non-empty, `fuse.enable()` and `replay.enable()` refuse."""
    monkeypatch.setattr(environment, "unsupported_reason", lambda: NO_AVX2_REASON)
    monkeypatch.setattr(hotkernels, "unsupported_reason", lambda: NO_AVX2_REASON)

    assert fuse.ensure_library() is False
    assert fuse.enable() is False
    assert fuse.is_enabled() is False

    rep = hotkernels.report()
    assert rep.installed is False
    assert rep.unsupported == NO_AVX2_REASON

    assert hotkernels.replay.supported() is False
    assert hotkernels.replay.unsupported_reason() == NO_AVX2_REASON
    assert hotkernels.replay.enable() is False
    assert hotkernels.replay.is_enabled() is False

    # Lazy operations still run cleanly via plain NumPy with zero fused kernel calls.
    fuse.STATS.reset()
    lnp = hotkernels.get_lazy()
    w = lnp.asarray(np.ones(50_000))
    g = lnp.asarray(np.full(50_000, 2.0))
    got = (w - 0.1 * g).gather()
    np.testing.assert_array_equal(got, np.full(50_000, 0.8))
    assert fuse.STATS.calls == {}


# ---------------------------------------------------------------------------
# Bug 4: second fuse.enable() updates package settings (inexact, threads)
# ---------------------------------------------------------------------------

def test_bug4_second_fuse_enable_updates_inexact_and_threads() -> None:
    """`fuse.enable()` applies new `inexact` and `threads` settings even when already installed."""
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")

    x = np.linspace(-3.0, 3.0, INEXACT_N)
    exact = np.exp(x)

    # 1. `fuse.enable(inexact=True)` followed by `fuse.enable(inexact=False)`.
    assert fuse.enable(inexact=True)
    assert hotkernels.report().installed is True
    assert hotkernels.report().inexact is True
    assert fuse._fused.get_inexact() is True

    assert fuse.enable(inexact=False)
    rep = hotkernels.report()
    assert rep.installed is True
    assert rep.inexact is False
    assert fuse._fused.get_inexact() is False
    assert int((np.exp(x) != exact).sum()) == 0
    fuse.disable()
    assert hotkernels.report().installed is False

    # 2. `install()` followed by `fuse.enable(inexact=True)`: both eager and lazy become inexact,
    # and `fuse.disable()` keeps the user's installation and restores `inexact=False`.
    hotkernels.install()
    assert hotkernels.report().installed is True
    assert hotkernels.report().inexact is False

    assert fuse.enable(inexact=True)
    assert hotkernels.report().installed is True
    assert hotkernels.report().inexact is True
    assert fuse._fused.get_inexact() is True
    eager_inexact = np.exp(x)
    lnp = hotkernels.get_lazy()
    lazy_inexact = lnp.exp(lnp.asarray(x)).gather()
    np.testing.assert_array_equal(lazy_inexact.view(np.uint64), eager_inexact.view(np.uint64))

    fuse.disable()
    rep_after = hotkernels.report()
    assert rep_after.installed is True
    assert rep_after.inexact is False
    assert int((np.exp(x) != exact).sum()) == 0
    hotkernels.uninstall()

    # 3. `threads=` updates propagate on a second `fuse.enable()`.
    assert fuse.enable(threads=2)
    assert hotkernels.report().threads == 2
    assert fuse.get_threads() == 2
    assert fuse.enable(threads=1)
    assert hotkernels.report().threads == 1
    assert fuse.get_threads() == 1
    fuse.disable()
    assert hotkernels.report().installed is False


# ---------------------------------------------------------------------------
# Bug 5: fuse.disable() preserves user-owned install()
# ---------------------------------------------------------------------------

def test_bug5_fuse_disable_preserves_user_install_and_survives_reload() -> None:
    """`fuse.disable()` does not uninstall or revert a `hotkernels.install()` made by user code."""
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")

    # 1. Exact repro from issue #689: `fuse.enable(); install(inexact=True); fuse.disable()`.
    assert fuse.enable()
    hotkernels.install(inexact=True)
    fuse.disable()
    rep = hotkernels.report()
    assert rep.installed is True
    assert rep.inexact is True
    hotkernels.uninstall()

    # 2. Same default args: `fuse.enable(); install(); fuse.disable()` keeps user install.
    assert fuse.enable()
    hotkernels.install()
    fuse.disable()
    assert hotkernels.report().installed is True
    hotkernels.uninstall()

    # 3. User `install(bottleneck=False)` before `fuse.enable(inexact=True)` preserves bottleneck=False.
    hotkernels.install(bottleneck=False)
    assert fuse.enable(inexact=True)
    rep_inexact = hotkernels.report()
    assert rep_inexact.inexact is True
    bn_rows = [k for k in rep_inexact.kernels if "bottleneck=False" in k.note]
    assert bn_rows and all(not k.installed for k in bn_rows)
    fuse.disable()
    rep_restored = hotkernels.report()
    assert rep_restored.installed is True
    assert rep_restored.inexact is False
    bn_rows_after = [k for k in rep_restored.kernels if "bottleneck=False" in k.note]
    assert len(bn_rows_after) == len(bn_rows) and all(not k.installed for k in bn_rows_after)
    hotkernels.uninstall()

    # 4. `importlib.reload(hotkernels)` preserves install_generation ownership tracking.
    assert fuse.enable()
    importlib.reload(hotkernels)
    hotkernels.install(inexact=True)
    fuse.disable()
    rep_reload = hotkernels.report()
    assert rep_reload.installed is True
    assert rep_reload.inexact is True
    hotkernels.uninstall()

    # 5. `fuse.enable()` -> `uninstall()` -> `fuse.disable()` stays cleanly uninstalled.
    assert fuse.enable()
    hotkernels.uninstall()
    fuse.disable()
    assert hotkernels.report().installed is False

    # 6. `fuse.enable()` / `fuse.disable()` inside `with hotkernels.enabled(inexact=True):`
    # restores the active scope immediately and does not leak into `_runtime.base`.
    with hotkernels.enabled(inexact=True):
        assert hotkernels.report().inexact is True
        assert fuse.enable(inexact=False)
        assert hotkernels.report().inexact is False
        fuse.disable()
        rep_in_scope = hotkernels.report()
        assert rep_in_scope.installed is True
        assert rep_in_scope.inexact is True
    assert hotkernels.report().installed is False

    # 7. Pre-existing `install()` + `with hotkernels.enabled(inexact=True):` + `fuse.enable/disable`.
    hotkernels.install(inexact=False)
    with hotkernels.enabled(inexact=True):
        assert hotkernels.report().inexact is True
        assert fuse.enable(inexact=False)
        assert hotkernels.report().inexact is False
        fuse.disable()
        rep_in_scope2 = hotkernels.report()
        assert rep_in_scope2.installed is True
        assert rep_in_scope2.inexact is True
    rep_outside = hotkernels.report()
    assert rep_outside.installed is True
    assert rep_outside.inexact is False
    hotkernels.uninstall()
