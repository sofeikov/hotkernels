"""Regression tests for lazy `replay` and `lazy` imports in `hotkernels` (#677 Bug 5)."""
from __future__ import annotations

import subprocess
import sys
import textwrap

# Subprocess timeout in seconds for isolated import checks.
SUBPROCESS_TIMEOUT_S = 30
# Public names lazily re-exported from `hotkernels.lazy`.
LAZY_EXPORTS = (
    "LazyArray",
    "NotGathered",
    "explain",
    "fuse",
    "gather",
    "get_lazy",
    "lazy_report",
    "record_graphs",
)
# Modules that must not be imported during a plain `import hotkernels`.
IMPORT_FORBIDDEN_MODULES = (
    "hotkernels.replay",
    "hotkernels.lazy",
    "hotkernels._pool",
    "shaperules",
    "numpy.random",
)
# Modules that must not be imported during the default `install()` / `report()` / `uninstall()` lifecycle.
# (`install()` legitimately loads `hotkernels._pool` for eager threading and `numpy.random` for self-test probes.)
LIFECYCLE_FORBIDDEN_MODULES = (
    "hotkernels.replay",
    "hotkernels.lazy",
    "shaperules",
)


def _run_python(script: str) -> subprocess.CompletedProcess[str]:
    """Run a Python snippet in a clean subprocess.

    Args:
        script: Python source code to execute via `python -c`.

    Returns:
        The completed subprocess result.
    """
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )


def test_plain_import_does_not_load_lazy_or_replay() -> None:
    """Plain `import hotkernels` does not import `replay`, `lazy`, or their heavy dependencies."""
    script = f"""
    import sys
    import hotkernels

    forbidden = {IMPORT_FORBIDDEN_MODULES!r}
    loaded = [name for name in forbidden if name in sys.modules]
    loaded_lazy = [name for name in sys.modules if name.startswith("hotkernels.lazy.")]
    assert not loaded, f"unexpectedly loaded: {{loaded}}"
    assert not loaded_lazy, f"unexpectedly loaded lazy submodules: {{loaded_lazy}}"
    assert set(hotkernels.__all__).issubset(dir(hotkernels))
    assert "lazy" in dir(hotkernels)
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_default_lifecycle_does_not_load_lazy_or_replay() -> None:
    """Default `install()`, `enabled()`, `report()`, thread APIs, `dir()`, and `uninstall()` stay lazy."""
    script = f"""
    import sys
    import hotkernels

    hotkernels.install()
    rep = hotkernels.report()
    assert rep.replay is False
    assert rep.replay_stats is None
    _ = hotkernels.get_threads()
    _ = hotkernels.set_threads(1)
    with hotkernels.enabled():
        assert hotkernels.report().replay is False
    hotkernels.install(inexact=True)
    assert hotkernels.report().replay is False
    hotkernels.uninstall()
    names = dir(hotkernels)
    assert set(hotkernels.__all__).issubset(names)
    assert "lazy" in names

    forbidden = {LIFECYCLE_FORBIDDEN_MODULES!r}
    loaded = [name for name in forbidden if name in sys.modules]
    loaded_lazy = [name for name in sys.modules if name.startswith("hotkernels.lazy.")]
    assert not loaded, f"unexpectedly loaded: {{loaded}}"
    assert not loaded_lazy, f"unexpectedly loaded lazy submodules: {{loaded_lazy}}"
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_deferred_attribute_and_from_imports() -> None:
    """Attribute access, `from` imports, wildcard imports, and unknown attributes match PEP 562."""
    script = f"""
    import sys
    import hotkernels
    from hotkernels import fuse, get_lazy, replay

    assert replay is sys.modules["hotkernels.replay"]
    assert hotkernels.replay is replay
    assert fuse is hotkernels.lazy.fuse
    assert get_lazy is hotkernels.lazy.get_lazy
    for name in {LAZY_EXPORTS!r}:
        assert getattr(hotkernels, name) is getattr(hotkernels.lazy, name), name

    try:
        _ = hotkernels.definitely_missing_attr_677
    except AttributeError:
        pass
    else:
        raise AssertionError("expected AttributeError for missing attribute")
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_star_import_exports_all() -> None:
    """`from hotkernels import *` resolves every entry in `__all__`."""
    script = """
    import hotkernels

    namespace = {}
    exec("from hotkernels import *", namespace)
    for name in hotkernels.__all__:
        assert name in namespace, f"missing {name} from star import"
        assert namespace[name] is getattr(hotkernels, name), name
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_reload_preserves_lazy_and_loaded_replay_behavior() -> None:
    """`importlib.reload(hotkernels)` stays lazy when unloaded and preserves loaded `replay`."""
    lazy_reload = """
    import importlib, sys
    import hotkernels

    importlib.reload(hotkernels)
    assert "hotkernels.replay" not in sys.modules
    assert "hotkernels.lazy" not in sys.modules
    assert "replay" in dir(hotkernels)
    assert "fuse" in dir(hotkernels)
    """
    proc_lazy = _run_python(lazy_reload)
    assert proc_lazy.returncode == 0, f"stdout={proc_lazy.stdout}\nstderr={proc_lazy.stderr}"

    loaded_reload = """
    import importlib
    import hotkernels

    replay_before = hotkernels.replay
    hotkernels.install(replay=True)
    importlib.reload(hotkernels)
    assert hotkernels.replay is replay_before
    rep = hotkernels.report()
    if replay_before.supported():
        assert rep.replay is True
    else:
        assert rep.replay is False
    hotkernels.uninstall()
    assert not replay_before.is_enabled()
    """
    proc_loaded = _run_python(loaded_reload)
    assert proc_loaded.returncode == 0, f"stdout={proc_loaded.stdout}\nstderr={proc_loaded.stderr}"


def test_direct_submodule_import_is_seen_by_report_install_and_uninstall() -> None:
    """Importing `hotkernels.replay` directly is detected via `sys.modules` by lifecycle hooks."""
    script = """
    import hotkernels
    import hotkernels.replay as replay_mod

    cleared = []
    enabled = [True]
    orig_is_enabled = replay_mod.is_enabled
    orig_stats = replay_mod.stats
    orig_clear = replay_mod.clear
    replay_mod.is_enabled = lambda: enabled[0]
    replay_mod.stats = lambda: {"tapes_compiled": 0, "hits": 0}
    replay_mod.clear = lambda: cleared.append(True)
    try:
        # Remove the cached package attribute so `_loaded_replay()` must fall back to `sys.modules`.
        delattr(hotkernels, "replay")
        rep = hotkernels.report()
        assert rep.replay is True
        hotkernels.install(inexact=True, replay=False)
        assert len(cleared) == 1
        hotkernels.uninstall()
        assert len(cleared) == 2
        assert enabled[0] is True
    finally:
        replay_mod.is_enabled = orig_is_enabled
        replay_mod.stats = orig_stats
        replay_mod.clear = orig_clear
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_install_with_replay_true_loads_replay() -> None:
    """`install(replay=True)` loads `hotkernels.replay` and reports its real state."""
    script = """
    import sys
    import hotkernels

    hotkernels.install(replay=True)
    assert "hotkernels.replay" in sys.modules
    rep = hotkernels.report()
    assert rep.replay is hotkernels.replay.supported()
    hotkernels.uninstall()
    assert not hotkernels.replay.is_enabled()
    """
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
