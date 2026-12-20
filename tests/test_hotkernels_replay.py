"""Tests for shipping PEP 523 replay and loop IR inside `hotkernels`."""
from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import hotkernels


def _array_bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Return True when two arrays match in shape, dtype, and raw bit pattern."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return bool(np.array_equal(left.view(np.uint8), right.view(np.uint8)))


def test_install_replay_report_and_uninstall() -> None:
    """`install(replay=True)` enables replay, updates `report()`, and `uninstall()` restores state."""
    hotkernels.uninstall()
    try:
        hotkernels.install(replay=True)
        rep = hotkernels.report()
        assert rep.installed
        assert not rep.problems
        if hotkernels.replay.supported():
            assert rep.replay is True
            assert rep.replay_unsupported is None
            assert rep.replay_stats is not None
            assert "Replay: enabled (" in str(rep)
        else:
            assert rep.replay is False
            assert rep.replay_unsupported
            assert "Replay: unavailable (" in str(rep)
    finally:
        hotkernels.uninstall()
    assert not hotkernels.replay.is_enabled()


def test_enabled_context_restores_replay_state() -> None:
    """`enabled(replay=...)` restores the previous replay setting on exit."""
    if not hotkernels.replay.supported():
        pytest.skip("PEP 523 replay not supported on this Python build")
    hotkernels.uninstall()
    try:
        with hotkernels.enabled(replay=True):
            assert hotkernels.replay.is_enabled()
        assert not hotkernels.replay.is_enabled()
        hotkernels.install(replay=False)
        with hotkernels.enabled(replay=True):
            assert hotkernels.replay.is_enabled()
        assert not hotkernels.replay.is_enabled()
    finally:
        hotkernels.uninstall()


def test_install_replay_fuses_unmodified_numpy_f64_and_f32() -> None:
    """Unmodified NumPy functions replay bit-identically for float64 and float32 expressions."""
    if not hotkernels.replay.supported():
        pytest.skip("PEP 523 replay not supported on this Python build")

    def expr_f64(x: np.ndarray, y: np.ndarray, a: float) -> np.ndarray:
        return (a * x + y) - np.minimum(x, y)

    def expr_f32(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x * np.float32(0.5) + y) * np.float32(2.0)

    def counted_loop(x: np.ndarray, y: np.ndarray, steps: int) -> np.ndarray:
        out = x.copy()
        for _ in range(steps):
            out = out + y * 0.25
        return out

    rng = np.random.default_rng(123)
    x64 = rng.standard_normal(512)
    y64 = rng.standard_normal(512)
    x32 = rng.standard_normal(512).astype(np.float32)
    y32 = rng.standard_normal(512).astype(np.float32)

    ref64 = expr_f64(x64, y64, 1.5)
    ref32 = expr_f32(x32, y32)
    ref_loop = counted_loop(x64, y64, 8)

    hotkernels.replay.clear()
    with hotkernels.enabled(replay=True):
        for _ in range(6):
            assert _array_bits_equal(expr_f64(x64, y64, 1.5), ref64)
            assert _array_bits_equal(expr_f32(x32, y32), ref32)
            assert _array_bits_equal(counted_loop(x64, y64, 8), ref_loop)
        stats = hotkernels.replay.stats()
        assert stats["tapes_compiled"] >= 1
        assert stats["hits"] >= 1


def test_replay_coexists_with_settrace_setprofile_and_hotkernels_profile() -> None:
    """Replay must return exact results alongside `sys.settrace`, `sys.setprofile`, and `hotkernels.profile()`."""
    if not hotkernels.replay.supported():
        pytest.skip("PEP 523 replay not supported on this Python build")

    def work(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x + y) * (x - y)

    rng = np.random.default_rng(7)
    x = rng.standard_normal(64)
    y = rng.standard_normal(64)
    expected = work(x, y)

    with hotkernels.enabled(replay=True):
        for _ in range(5):
            assert _array_bits_equal(work(x, y), expected)

        prev_trace = sys.gettrace()
        sys.settrace(lambda frame, event, arg: None)
        try:
            assert _array_bits_equal(work(x, y), expected)
        finally:
            sys.settrace(prev_trace)

        prev_profile = sys.getprofile()
        sys.setprofile(lambda frame, event, arg: None)
        try:
            assert _array_bits_equal(work(x, y), expected)
        finally:
            sys.setprofile(prev_profile)

        with hotkernels.profile() as prof:
            assert _array_bits_equal(work(x, y), expected)
        assert prof.usage is not None


def test_unsupported_replay_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """When replay is unavailable, `install(replay=True)` keeps standard hooks and reports the reason."""
    monkeypatch.setattr(hotkernels.replay, "supported", lambda: False)
    monkeypatch.setattr(hotkernels.replay, "is_enabled", lambda: False)
    monkeypatch.setattr(hotkernels.replay, "unsupported_reason", lambda: "simulated Python 3.11")
    hotkernels.uninstall()
    try:
        hotkernels.install(replay=True)
        rep = hotkernels.report()
        assert rep.installed
        assert rep.replay is False
        assert rep.replay_unsupported == "simulated Python 3.11"
        assert "Replay: unavailable (simulated Python 3.11)" in str(rep)
    finally:
        hotkernels.uninstall()


def test_cli_replay_flag(tmp_path) -> None:
    """`python -m hotkernels --replay --report` runs a script and prints replay status."""
    script = tmp_path / "prog.py"
    script.write_text(textwrap.dedent("""
        import numpy as np
        def step(x, y):
            return x * 2.0 + y
        a = np.arange(32, dtype=np.float64)
        b = np.ones(32, dtype=np.float64)
        for _ in range(5):
            out = step(a, b)
        assert np.array_equal(out, a * 2.0 + b)
    """))
    proc = subprocess.run(
        [sys.executable, "-m", "hotkernels", "--replay", "--report", str(script)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Replay: " in proc.stderr
