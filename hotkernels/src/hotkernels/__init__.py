"""hotkernels: faster kernels for NumPy operations, installed with one line.

    import hotkernels
    hotkernels.install()

`install()` points a handful of function pointers inside NumPy at kernels that
were checked against NumPy and timed against it. Existing NumPy code then
runs faster with no other change. A call a kernel does not handle goes to
NumPy exactly as it was written. `uninstall()` puts every pointer back, and
`report()` shows what is installed and how often each kernel ran.
`profile()` records which NumPy calls a block of code makes, and why each
hooked call that no kernel took was left to NumPy, in a file that can be
attached to an issue.

Importing this package changes nothing. Only `install()` does, and it covers
the whole process: every thread and every library that calls NumPy.

It also serves five functions of bottleneck, `nanmean`, `nanstd`, `nanmin`,
`nanmax` and `nanmedian`, which libraries such as pandas, empyrical and
Astropy call in place of NumPy's. Those hooks are applied only once bottleneck is imported; hotkernels
never imports it, and `install(bottleneck=False)` leaves them out.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.abc
import importlib.metadata
import logging
import os
import sys
import threading
import weakref
from typing import Iterator

import numpy as np

from ._runtime import RUNTIME as _runtime, _Config, _EnabledScope, _State
from ._threads import DEFAULT_THREADS, THREADS_ENV, resolve_threads as _resolve_threads
from .environment import BINDING_MODULE, unsupported_reason
from .hooks import BOTTLENECK_HOOKS, BOTTLENECK_MODULE, HOOKS, SCIPY_HOOKS, SCIPY_SPECIAL_MODULE, Hook, Probe, describe
from .usage import Profile, Usage

# Import the submodule via importlib so `importlib.reload(hotkernels)` does not
# pick up the `report()` function that shadows the submodule attribute.
_report = importlib.import_module(f"{__name__}.report")
Report = _report.Report

__all__ = [
    "install", "uninstall", "enabled", "report", "profile", "replay",
    "set_threads", "get_threads",
    "get_lazy", "fuse", "gather", "LazyArray", "NotGathered",
    "record_graphs", "lazy_report", "explain",
    "Report", "Profile", "Usage", "__version__",
]

# The installed release, from the package metadata; meson.build is its source.
# Fall back cleanly when imported from source during isolated sdist generation.
try:
    __version__ = importlib.metadata.version(__name__)
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0+uninstalled"

log = logging.getLogger(__name__)


# Exceptions treated as a hook failing to apply (never swallowing signals such
# as KeyboardInterrupt, SystemExit, or custom time-limit exceptions).
_HOOK_APPLY_ERRORS = (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError)
# Exceptions treated as a single probe failing (never swallowing signals or
# custom time-limit exceptions).
_PROBE_ERRORS = (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError)

# Submodule names loaded on demand so plain `import hotkernels` stays fast.
_REPLAY_MODULE = f"{__name__}.replay"
_LAZY_MODULE = f"{__name__}.lazy"
# Public symbols re-exported lazily from `hotkernels.lazy`.
_LAZY_EXPORTS = frozenset({
    "LazyArray",
    "NotGathered",
    "explain",
    "fuse",
    "gather",
    "get_lazy",
    "lazy_report",
    "record_graphs",
})
# All attributes resolved through PEP 562 `__getattr__` and advertised by `__dir__`.
_DEFERRED_ATTRS = frozenset({"replay", "lazy"}) | _LAZY_EXPORTS

# Persistent installation state shared across reloads. Never rebind `_state`;
# mutate it in place so callers holding a reference see updates. Always read
# `_runtime.lock` dynamically so forked children use the reset lock.
_state: _State = _runtime.state


def _loaded_replay():
    """Return the `hotkernels.replay` module if already loaded, else None.

    Checks the module dict first so tests that monkeypatch `hotkernels.replay`
    are respected, then falls back to `sys.modules` so direct
    `import hotkernels.replay` is also seen without triggering a new import.

    Returns:
        The loaded `replay` module object, or None when it is not yet loaded.
    """
    mod = globals().get("replay")
    if mod is not None:
        return mod
    return sys.modules.get(_REPLAY_MODULE)


def _load_replay():
    """Import and cache `hotkernels.replay` on demand.

    Returns:
        The loaded `hotkernels.replay` module (or a monkeypatched replacement).
    """
    mod = _loaded_replay()
    if mod is None:
        mod = importlib.import_module(_REPLAY_MODULE)
        globals()["replay"] = mod
    return mod


def __getattr__(name: str):
    """Lazily import `replay`, `lazy`, and public lazy exports (PEP 562).

    Args:
        name: Attribute name requested on the `hotkernels` package module.

    Returns:
        The requested submodule or re-exported symbol.

    Raises:
        AttributeError: When `name` is not a deferred attribute of `hotkernels`.
    """
    if name == "replay":
        return _load_replay()
    if name == "lazy":
        mod = sys.modules.get(_LAZY_MODULE)
        if mod is None:
            mod = importlib.import_module(_LAZY_MODULE)
        globals()["lazy"] = mod
        return mod
    if name in _LAZY_EXPORTS:
        lazy_mod = importlib.import_module(_LAZY_MODULE)
        value = getattr(lazy_mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return module attributes including deferred `replay` and `lazy` exports.

    Returns:
        Sorted list of attribute names available on `hotkernels`.
    """
    return sorted(set(globals()) | _DEFERRED_ATTRS)


def _load_binding():
    """Return the extension module that switches pointers and counts calls."""
    return importlib.import_module(BINDING_MODULE)


def _active_probes(hook: Hook, inexact: bool) -> tuple[Probe, ...]:
    """Return the probes of a hook that install() runs.

    Args:
        hook: The hook.
        inexact: Whether kernels that are not bit-identical to NumPy were
            asked for. Their probes are left out otherwise, and probes marked
            `exact_only` are left out when `inexact` is True.

    Returns:
        The probes, in the hook's order.
    """
    return tuple(probe for probe in hook.probes if (not probe.exact_only if inexact else not probe.inexact))


def _answer(probe: Probe) -> object | None:
    """Run one probe's calls and return its described or raw answer.

    Args:
        probe: The probe to run.

    Returns:
        The raw return value when `probe.ulp` or `probe.rel_l2` is set (so
        `_probe_passes` can compare arrays within that tolerance), the
        `describe` tuple otherwise, or None when the call raised.
    """
    try:
        value = probe.call()
        return value if (probe.ulp is not None or probe.rel_l2 is not None) else describe(value)
    except _PROBE_ERRORS:  # A probe that raises has failed; signals and time limits propagate.
        log.debug("probe for %s raised", probe.kernel, exc_info=True)
        return None


def _arrays_within_rel_l2(got: object, expected: object, rel_l2: float) -> bool:
    """Compare two probe results recursively, allowing `rel_l2` relative L2 error on float/complex arrays.

    Args:
        got: Result returned with the hook applied.
        expected: Result returned by plain NumPy.
        rel_l2: Maximum allowed relative L2 error `||got - expected||_2 / ||expected||_2`.

    Returns:
        True when every array matches within `rel_l2` and all metadata agree.
    """
    if type(got) is not type(expected):
        return False
    if isinstance(got, (list, tuple)):
        return len(got) == len(expected) and all(_arrays_within_rel_l2(g, e, rel_l2) for g, e in zip(got, expected))
    if isinstance(got, np.ndarray) and got.dtype.kind in ("f", "c"):
        flags_g = (got.flags.c_contiguous, got.flags.f_contiguous, got.flags.writeable)
        flags_e = (expected.flags.c_contiguous, expected.flags.f_contiguous, expected.flags.writeable)
        if got.shape != expected.shape or got.dtype != expected.dtype or flags_g != flags_e:
            return False
        if got.dtype.kind == "c":
            f_dt = np.dtype(f"f{got.dtype.itemsize // 2}")
            g = np.ascontiguousarray(got).view(f_dt).ravel()
            e = np.ascontiguousarray(expected).view(f_dt).ravel()
        else:
            g = np.ascontiguousarray(got).ravel()
            e = np.ascontiguousarray(expected).ravel()
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(e))):
            return False
        with np.errstate(all="ignore"):
            max_e = float(np.max(np.abs(e))) if e.size else 0.0
            if max_e == 0.0:
                return bool(np.all(g == 0.0))
            err = float(np.linalg.norm((g - e) / max_e))
            ref = float(np.linalg.norm(e / max_e))
        return err <= rel_l2 * ref
    return describe(got) == describe(expected)


def _arrays_within_ulp(got: object, expected: object, ulp: int) -> bool:
    """Compare two probe results recursively, allowing `ulp` ULP on finite floats.

    Args:
        got: Result returned with the hook applied.
        expected: Result returned by plain NumPy.
        ulp: Maximum allowed difference in units in the last place on finite
            floating-point elements; zeros, infinities and NaNs must match.

    Returns:
        True when every element matches within `ulp` and all metadata agree.
    """
    if type(got) is not type(expected):
        return False
    if isinstance(got, (list, tuple)):
        return len(got) == len(expected) and all(_arrays_within_ulp(g, e, ulp) for g, e in zip(got, expected))
    if isinstance(got, np.ndarray) and got.dtype.kind == "f":
        if got.shape != expected.shape or got.dtype != expected.dtype:
            return False
        special = ~np.isfinite(expected) | ~np.isfinite(got)
        zero = (expected == 0) | (got == 0)
        raw_g = np.ascontiguousarray(got).view(f"u{got.dtype.itemsize}")
        raw_e = np.ascontiguousarray(expected).view(f"u{expected.dtype.itemsize}")
        exact_special = (raw_g == raw_e) | (np.isnan(got) & np.isnan(expected))
        with np.errstate(all="ignore"):
            mag = np.maximum(np.abs(got), np.abs(expected))
            close = np.abs(got - expected) <= ulp * np.spacing(mag)
        return bool(np.where(special | zero, exact_special, close).all())
    return describe(got) == describe(expected)


def _expected(hook: Hook, inexact: bool) -> tuple[object | None, ...]:
    """Run a hook's probes before the hook is applied: the answers it must give.

    Args:
        hook: The hook, not applied.
        inexact: As for `_active_probes`.

    Returns:
        One answer per probe that install() runs, in order; None for one
        that raised.
    """
    with np.errstate(all="ignore"):
        return tuple(_answer(probe) for probe in _active_probes(hook, inexact))


def _probe_passes(binding, probe: Probe, expected: object | None) -> bool:
    """Run one self-test call and say whether its kernel took it and answered as NumPy did.

    Args:
        binding: The extension module.
        probe: The call to make and the kernel that should take it.
        expected: The probe's answer with the hook not applied, from
            `_expected`, or None when that run raised.

    Returns:
        True when the answer matches plain NumPy (exact bytes, or within
        `probe.ulp` ULP when set) and the kernel's call counter moved.
    """
    if expected is None:
        return False
    before = binding.counters()[0][probe.kernel]
    answer = _answer(probe)
    if answer is None or binding.counters()[0][probe.kernel] <= before:
        return False
    if probe.ulp is not None:
        return _arrays_within_ulp(answer, expected, probe.ulp)
    if probe.rel_l2 is not None:
        return _arrays_within_rel_l2(answer, expected, probe.rel_l2)
    return answer == expected


def _apply(binding, hook: Hook, inexact: bool, expected: tuple[object | None, ...]) -> str | None:
    """Apply one hook and keep it only if every probe passes.

    A hook with no active probes under the requested `inexact` mode (for
    example `loop.arctan2.f64` on x86-64 when `inexact=False`) is left
    unapplied with no problem.

    Args:
        binding: The extension module.
        hook: The hook to apply.
        inexact: Whether kernels that are not bit-identical to NumPy were
            asked for. Their probes are skipped otherwise.
        expected: The answers of the hook's probes before it was applied,
            from `_expected` with the same `inexact`.

    Returns:
        None when the hook is in place (or intentionally left off), otherwise
        a line saying why it is not. NumPy is as it was in that case.
    """
    probes = _active_probes(hook, inexact)
    if not probes:
        return None
    try:
        with np.errstate(all="ignore"):
            binding.apply(hook.name)
    except _HOOK_APPLY_ERRORS as error:  # Any failure here means NumPy is not shaped as expected.
        return f"{hook.name}: could not be applied ({error})"
    with np.errstate(all="ignore"):
        for probe, answer in zip(probes, expected):
            if not _probe_passes(binding, probe, answer):
                binding.remove(hook.name)
                return f"{hook.name}: removed again, its self-test for {probe.kernel} failed"
    return None


# Default probe helpers, compared by identity so tests that monkeypatch them
# bypass the process-wide verified-hook cache.
_DEFAULT_ANSWER = _answer
_DEFAULT_EXPECTED = _expected
_DEFAULT_PROBE_PASSES = _probe_passes
_DEFAULT_APPLY = _apply
_DEFAULT_WITHIN_ULP = _arrays_within_ulp
_DEFAULT_WITHIN_REL_L2 = _arrays_within_rel_l2


def _probes_unpatched() -> bool:
    """Return True when none of the probe helper functions have been monkeypatched."""
    return (_answer is _DEFAULT_ANSWER and _expected is _DEFAULT_EXPECTED
            and _probe_passes is _DEFAULT_PROBE_PASSES and _apply is _DEFAULT_APPLY
            and _arrays_within_ulp is _DEFAULT_WITHIN_ULP
            and _arrays_within_rel_l2 is _DEFAULT_WITHIN_REL_L2)


def _is_hook_verified(hook: Hook, probes: tuple[Probe, ...]) -> bool:
    """Return True when `hook` has already passed `probes` in this process.

    For deferred hooks targeting an optional module (`bottleneck.reduce`,
    `scipy.special`), the cached weak reference must still match the live
    module object in `sys.modules`.

    Args:
        hook: The hook being checked.
        probes: Active probes for the requested `inexact` mode.

    Returns:
        True if the hook's self-test can be skipped on re-apply.
    """
    key = (hook.name, probes)
    if key not in _runtime.verified:
        return False
    if hook.module is None:
        return True
    ref = _runtime.verified[key]
    mod = sys.modules.get(hook.module)
    return mod is not None and ref is not None and ref() is mod


def _mark_hook_verified(hook: Hook, probes: tuple[Probe, ...]) -> None:
    """Record that `hook` passed `probes` in this process.

    Args:
        hook: The hook that passed its probes.
        probes: Active probes for the requested `inexact` mode.
    """
    key = (hook.name, probes)
    if hook.module is None:
        _runtime.verified[key] = None
        return
    mod = sys.modules.get(hook.module)
    if mod is not None:
        try:
            _runtime.verified[key] = weakref.ref(mod)
        except TypeError:
            pass


def _apply_cached(binding, hook: Hook) -> str | None:
    """Apply a hook whose self-test already passed in this process.

    Args:
        binding: The extension module.
        hook: The hook to apply.

    Returns:
        None when the hook is in place, or a line saying why it could not be applied.
    """
    try:
        with np.errstate(all="ignore"):
            binding.apply(hook.name)
    except _HOOK_APPLY_ERRORS as error:
        return f"{hook.name}: could not be applied ({error})"
    return None


def _apply_all(binding, hooks: list[Hook], inexact: bool) -> list[str]:
    """Apply hooks in order, proving each unverified hook against NumPy before any of `hooks` was applied.

    The probes all run first, with none of `hooks` applied, so each hook is
    compared with NumPy as it was, not with NumPy and the hooks before it.
    Hooks already verified in this process are re-applied without re-running
    their probes unless the probe helpers have been monkeypatched.

    Args:
        binding: The extension module.
        hooks: The hooks, none of them applied.
        inexact: As for `_apply`.

    Returns:
        One line per hook that is not in place.
    """
    can_cache = _probes_unpatched()
    expected_by_name: dict[str, tuple[object | None, ...]] = {}
    probes_by_name: dict[str, tuple[Probe, ...]] = {}
    for hook in hooks:
        probes = _active_probes(hook, inexact)
        probes_by_name[hook.name] = probes
        if not probes:
            continue
        if not (can_cache and _is_hook_verified(hook, probes)):
            expected_by_name[hook.name] = _expected(hook, inexact)
    problems: list[str] = []
    for hook in hooks:
        probes = probes_by_name[hook.name]
        if not probes:
            continue
        if hook.name not in expected_by_name:
            problem = _apply_cached(binding, hook)
        else:
            problem = _apply(binding, hook, inexact, expected_by_name[hook.name])
            if problem is None and can_cache:
                _mark_hook_verified(hook, probes)
        if problem:
            problems.append(problem)
    return problems


class _DeferredModuleLoader(importlib.abc.Loader):
    """Loads a target module with its own loader, then applies its deferred hooks."""

    def __init__(self, loader, fullname: str) -> None:
        """Wrap the loader the import system found.

        Args:
            loader: The loader of the target module's spec.
            fullname: Dotted module name being loaded.
        """
        self.loader = loader
        self.fullname = fullname

    def create_module(self, spec):
        """Create the module as its own loader does.

        Args:
            spec: The module's spec.

        Returns:
            The module, or None for the default.
        """
        return self.loader.create_module(spec)

    def exec_module(self, module) -> None:
        """Run the module as its own loader does, then apply its deferred hooks.

        Args:
            module: The module, already in sys.modules.
        """
        _begin_deferred_load(self.fullname)
        try:
            self.loader.exec_module(module)
        except BaseException:
            _finish_deferred_load(self.fullname)
            raise
        callback = _runtime.on_deferred_import or _deferred_module_imported
        callback(self.fullname)

    def __getattr__(self, name: str):
        """Answer anything else as the module's own loader does."""
        return getattr(self.loader, name)


class _DeferredModuleFinder(importlib.abc.MetaPathFinder):
    """Notices imports of deferred hook target modules (`bottleneck.reduce`, `scipy.special`).

    It finds nothing itself. For a watched module name it asks the finders
    after it, and wraps the loader of the spec they return.
    """

    def __init__(self, targets: set[str]) -> None:
        """Create a finder watching `targets`.

        Args:
            targets: Dotted module names to hook once imported.
        """
        self.targets = set(targets)

    def find_spec(self, fullname: str, path, target=None):
        """Return the spec the other finders give a watched module, with a wrapped loader.

        Args:
            fullname: The module being imported.
            path: The parent package's search path.
            target: The module being reloaded, or None.

        Returns:
            The spec, or None for any module not currently watched.
        """
        if fullname not in self.targets:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None)
            if finder is self or find is None:
                continue
            spec = find(fullname, path, target)
            if spec is None:
                continue
            if spec.loader is not None:
                spec.loader = _DeferredModuleLoader(spec.loader, fullname)
            return spec
        return None


def _begin_deferred_load(fullname: str) -> None:
    """Mark `fullname` as currently executing inside its deferred loader.

    Args:
        fullname: Dotted module name starting execution.
    """
    with _runtime.loading_lock:
        _runtime.loading_counts[fullname] = _runtime.loading_counts.get(fullname, 0) + 1


def _finish_deferred_load(fullname: str) -> None:
    """Mark one active execution of `fullname` as finished.

    Args:
        fullname: Dotted module name leaving execution.
    """
    with _runtime.loading_lock:
        remaining = _runtime.loading_counts.get(fullname, 0) - 1
        if remaining > 0:
            _runtime.loading_counts[fullname] = remaining
        else:
            _runtime.loading_counts.pop(fullname, None)


def _module_ready(fullname: str) -> bool:
    """Return True when `fullname` is in `sys.modules` and not mid-load.

    Args:
        fullname: Dotted module name to check.

    Returns:
        False if the module is absent or currently inside `_DeferredModuleLoader.exec_module`.
    """
    if fullname not in sys.modules:
        return False
    with _runtime.loading_lock:
        return _runtime.loading_counts.get(fullname, 0) == 0


def _add_finder(targets: set[str]) -> None:
    """Ensure the deferred finder is in `sys.meta_path` watching `targets`.

    Args:
        targets: Dotted module names to watch.
    """
    if not targets:
        _drop_finder()
        return
    if _runtime.finder is None:
        _runtime.finder = _DeferredModuleFinder(targets)
        sys.meta_path.insert(0, _runtime.finder)
    else:
        _runtime.finder.targets = set(targets)


def _drop_finder() -> None:
    """Take the finder out of sys.meta_path, if it is there."""
    if _runtime.finder is not None:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(_runtime.finder)
        _runtime.finder = None


def _apply_bottleneck(binding) -> list[str]:
    """Apply the hooks in bottleneck, each proved by its probe against bottleneck's own answer.

    bottleneck must be in sys.modules. A hook whose function is not shaped as
    the binding expects, or whose probe fails, is left off.

    Args:
        binding: The extension module.

    Returns:
        One line per hook that is not in place.
    """
    return _apply_all(binding, [hook for hook in HOOKS if hook.name in BOTTLENECK_HOOKS], False)


def _apply_scipy(binding) -> list[str]:
    """Apply the hooks in scipy.special, each proved by its probe against scipy.special itself.

    `scipy.special` must be in `sys.modules`. A hook whose attribute is not a
    ufunc or whose probe fails is left off.

    Args:
        binding: The extension module.

    Returns:
        One line per hook that is not in place.
    """
    return _apply_all(binding, [hook for hook in HOOKS if hook.name in SCIPY_HOOKS], True)


def _forget_probe_calls(binding, before_taken: dict[str, int], before_passed: dict[str, int]) -> None:
    """Subtract calls recorded by deferred probes from both taken and passed counters.

    Args:
        binding: The extension module.
        before_taken: Kernel call counter snapshot before running deferred probes.
        before_passed: Passed-on operation counter snapshot before running deferred probes.
    """
    after_taken, after_passed = binding.counters()
    for kernel, calls in after_taken.items():
        if calls > before_taken[kernel]:
            binding.forget(kernel, calls - before_taken[kernel])
    for op, calls in after_passed.items():
        if calls > before_passed[op]:
            binding.forget_passed(op, calls - before_passed[op])


def _deferred_module_imported(fullname: str) -> None:
    """Apply deferred hooks when a watched module is imported after `install()`.

    Never raises for hook-application errors: an import must not fail because
    of hotkernels.

    Args:
        fullname: The dotted module name that just finished loading.
    """
    with _runtime.lock:
        _finish_deferred_load(fullname)
        if _runtime.finder is not None:
            _runtime.finder.targets.discard(fullname)
            if not _runtime.finder.targets:
                _drop_finder()
        if not _state.installed:
            return
        if fullname == BOTTLENECK_MODULE and not _state.bottleneck:
            return
        if fullname == SCIPY_SPECIAL_MODULE and not _state.inexact:
            return
        binding = None
        before_taken: dict[str, int] = {}
        before_passed: dict[str, int] = {}
        try:
            binding = _load_binding()
            before_taken, before_passed = binding.counters()
            if fullname == BOTTLENECK_MODULE:
                hooks = [hook for hook in HOOKS if hook.name in BOTTLENECK_HOOKS and not binding.applied(hook.name)]
                problems = _apply_all(binding, hooks, False)
            elif fullname == SCIPY_SPECIAL_MODULE:
                hooks = [hook for hook in HOOKS if hook.name in SCIPY_HOOKS and not binding.applied(hook.name)]
                problems = _apply_all(binding, hooks, True)
            else:
                problems = []
        except _HOOK_APPLY_ERRORS as error:  # Never let the user's import fail.
            problems = [f"{fullname} hooks: could not be applied ({error})"]
        finally:
            if binding is not None and before_taken:
                _forget_probe_calls(binding, before_taken, before_passed)
        _state.problems.extend(problems)
        for problem in problems:
            log.warning("hotkernels: %s", problem)


_runtime.on_deferred_import = _deferred_module_imported


def _remove_all(binding) -> list[str]:
    """Remove every hook that is in place, in reverse order.

    Args:
        binding: The extension module.

    Returns:
        One line per hook whose pointer had been changed by something else
        since install() and was therefore left alone.
    """
    problems = []
    for hook in reversed(HOOKS):
        if binding.applied(hook.name) and not binding.remove(hook.name):
            problems.append(f"{hook.name}: left in place, something else changed it after install()")
    return problems


def _set_fused_inexact(inexact: bool) -> None:
    """Update `_fused`'s inexact math gate if the extension is loaded."""
    fused = sys.modules.get("hotkernels._fused")
    if fused is not None and hasattr(fused, "set_inexact"):
        fused.set_inexact(bool(inexact))


def _is_inexact() -> bool:
    """Return True when `install(inexact=True)` is currently active."""
    return bool(_state.installed and _state.inexact)


def _set_fused_threads(threads: int) -> None:
    """Update `_fused`'s configured thread count if the extension is loaded."""
    fused = sys.modules.get("hotkernels._fused")
    if fused is not None and hasattr(fused, "set_threads"):
        fused.set_threads(threads)


def _get_fused_threads() -> int | None:
    """Return `_fused`'s configured thread count if the extension is loaded."""
    fused = sys.modules.get("hotkernels._fused")
    if fused is not None and hasattr(fused, "get_threads"):
        return int(fused.get_threads())
    return None


def set_threads(threads: int) -> int:
    """Configure the worker thread count for multi-core eager execution.

    Args:
        threads: Positive thread count, or `0` to pick automatically while
            respecting `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and
            `MKL_NUM_THREADS`.

    Returns:
        The active thread count reported by `_binding`, or `1` when the
        extension is not installed or unavailable.
    """
    resolved = _resolve_threads(threads)
    with _runtime.lock:
        if unsupported_reason():
            return DEFAULT_THREADS
        binding = _load_binding()
        active = int(binding.set_threads(resolved))
        if _state.installed:
            _state.threads = active
            if _state.replay_owned:
                _set_fused_threads(active)
            if not _runtime.scopes and _runtime.base is not None:
                _runtime.base = _Config(_runtime.base.inexact, _runtime.base.bottleneck, _runtime.base.replay, active)
        return active


def get_threads() -> int:
    """Return the active worker thread count for multi-core eager execution.

    Returns:
        The thread count configured in `_binding`, or `1` when the extension
        is unavailable.
    """
    with _runtime.lock:
        if unsupported_reason():
            return DEFAULT_THREADS
        binding = _load_binding()
        return int(binding.get_threads())


def _apply_install(inexact: bool, bottleneck: bool, replay: bool, resolved_threads: int) -> None:
    """Apply installation state for the requested configuration (caller holds `_runtime.lock`).

    Rolls back all hooks, finder entries, flags, and owned replay state if an
    unexpected exception (such as `KeyboardInterrupt` or a time limit) escapes
    before installation finishes.

    Args:
        inexact: Whether kernels that are not bit-identical to NumPy are requested.
        bottleneck: Whether bottleneck hooks are requested.
        replay: Whether PEP 523 replay is requested.
        resolved_threads: Resolved positive worker thread count.
    """
    if (_state.installed and _state.inexact == inexact and _state.bottleneck == bottleneck
            and _state.replay == replay):
        if _state.threads != resolved_threads:
            binding = _load_binding()
            active = int(binding.set_threads(resolved_threads))
            _state.threads = active
            if _state.replay_owned:
                _set_fused_threads(active)
        return
    reason = unsupported_reason()
    if reason:
        replay_reason = _load_replay().unsupported_reason() if replay else None
        _state.reset(replay=replay, replay_unsupported=replay_reason, unsupported=reason)
        log.info("hotkernels is not installed: %s", reason)
        return
    binding = _load_binding()
    replay_mod = _loaded_replay()
    replay_owned = _state.replay_owned
    replay_prev_fused_threads = _state.replay_prev_fused_threads
    prev_inexact = _state.inexact
    replay_reason = None
    try:
        _remove_all(binding)
        _drop_finder()
        binding.set_inexact(inexact)
        active_threads = int(binding.set_threads(resolved_threads))
        problems = _apply_all(binding, [hook for hook in HOOKS if hook.module is None], inexact)
        waiting_targets: set[str] = set()
        if bottleneck and _module_ready(BOTTLENECK_MODULE):
            problems += _apply_bottleneck(binding)
        elif bottleneck:
            waiting_targets.add(BOTTLENECK_MODULE)
        if inexact and _module_ready(SCIPY_SPECIAL_MODULE):
            problems += _apply_scipy(binding)
        elif inexact:
            waiting_targets.add(SCIPY_SPECIAL_MODULE)
        if waiting_targets:
            _add_finder(waiting_targets)
        if replay:
            replay_mod = _load_replay()
            if replay_mod.supported():
                if not replay_mod.is_enabled():
                    replay_prev_fused_threads = _get_fused_threads()
                    replay_mod.enable()
                    replay_owned = True
                if replay_owned:
                    _set_fused_threads(active_threads)
            else:
                replay_reason = replay_mod.unsupported_reason()
        elif replay_owned:
            if replay_mod is None:
                replay_mod = _load_replay()
            replay_mod.disable()
            if replay_prev_fused_threads is not None:
                _set_fused_threads(replay_prev_fused_threads)
            replay_owned = False
            replay_prev_fused_threads = None
        _set_fused_inexact(inexact)
        if prev_inexact != inexact and replay_mod is not None and (replay_owned or replay_mod.is_enabled()):
            replay_mod.clear()
        binding.reset_counters()
        _state.set_installed(
            inexact=inexact,
            bottleneck=bottleneck,
            replay=replay,
            replay_owned=replay_owned,
            replay_prev_fused_threads=replay_prev_fused_threads,
            threads=active_threads,
            replay_unsupported=replay_reason,
            problems=problems,
        )
    except BaseException:
        _drop_finder()
        _remove_all(binding)
        binding.set_inexact(False)
        _set_fused_inexact(False)
        binding.set_threads(DEFAULT_THREADS)
        if replay_owned and replay_mod is not None:
            replay_mod.disable()
            if replay_prev_fused_threads is not None:
                _set_fused_threads(replay_prev_fused_threads)
        _state.reset()
        raise
    for problem in problems:
        log.warning("hotkernels: %s", problem)
    log.info("hotkernels installed: %d of %d hooks", len(HOOKS) - len(problems), len(HOOKS))


def _apply_uninstall() -> None:
    """Remove all applied hooks and reset state to uninstalled (caller holds `_runtime.lock`)."""
    replay_mod = _loaded_replay()
    binding = sys.modules.get(BINDING_MODULE)
    if not _state.installed and (binding is None or not any(binding.applied(hook.name) for hook in HOOKS)):
        return
    if binding is None:
        binding = _load_binding()
    _drop_finder()
    problems = _remove_all(binding)
    binding.set_inexact(False)
    _set_fused_inexact(False)
    binding.set_threads(DEFAULT_THREADS)
    if replay_mod is not None:
        if _state.inexact and (_state.replay_owned or replay_mod.is_enabled()):
            replay_mod.clear()
        if _state.replay_owned:
            replay_mod.disable()
            if _state.replay_prev_fused_threads is not None:
                _set_fused_threads(_state.replay_prev_fused_threads)
    _state.reset(problems=problems)
    for problem in problems:
        log.warning("hotkernels: %s", problem)
    log.info("hotkernels uninstalled")


def _reconcile() -> None:
    """Apply the configuration implied by active `enabled()` scopes or `base` (caller holds `_runtime.lock`)."""
    target = _runtime.scopes[-1].config if _runtime.scopes else _runtime.base
    if target is None:
        _apply_uninstall()
    else:
        _apply_install(target.inexact, target.bottleneck, target.replay, target.threads)


def install(inexact: bool = False, bottleneck: bool = True, replay: bool = False,
            threads: int | None = None) -> None:
    """Make NumPy use the kernels, for the whole process.

    Does nothing on a platform, Python build or NumPy that is not supported,
    and never raises because of one; `report()` then says why. Calling it
    again with the same arguments does nothing. Changing only `threads`
    updates the active worker count without re-applying hooks or resetting
    counters.

    Args:
        inexact: Also install the kernels whose results are not bit-identical
            to NumPy's. Today those are the float32 and float64 `cumsum`
            kernels (which regroup the additions and are not monotonic for
            non-negative input), the clean-room float64 math kernels
            `atan2_inexact_f64`, `cos_inexact_f64`, `sin_inexact_f64`,
            `exp_inexact_f64`, `cbrt_inexact_f64`, `pow_int_inexact_f64`, and
            `pow_inexact_f64` for `np.arctan2`, `np.cos`, `np.sin`, `np.exp`,
            `np.cbrt`, and `np.power` / `**` (within 1 ULP of exact on both
            ARM64 and x86-64), the clean-room float32 math kernels
            `cos_inexact_f32`, `sin_inexact_f32`, `exp_inexact_f32`,
            `log_inexact_f32`, `tanh_inexact_f32`, and `arctan2_inexact_f32`
            for `np.cos`, `np.sin`, `np.exp`, `np.log`, `np.tanh`, and
            `np.arctan2` on `float32` (within 1 ULP of exact on both
            architectures), and the clean-room power-of-two FFT
            kernel `fft_inexact_c128` for `np.fft.fft`, `np.fft.ifft`,
            `np.fft.rfft`, and `np.fft.irfft` on `complex128`/`float64`
            (within relative L2 error `16 * eps * max(1, log2(n))` on both
            architectures), and the clean-room `scipy.special` kernels for
            `scipy.special.erf`, `scipy.special.erfc`, and
            `scipy.special.expit` on `float64` and `float32` (hooked lazily
            once `scipy.special` is imported; hotkernels never imports `scipy`).
        bottleneck: Also serve bottleneck's `nanmean`, `nanstd`, `nanmin`,
            `nanmax` and `nanmedian`, bit-identical to bottleneck's own
            results. If bottleneck
            is not imported yet, they are served from when it is; hotkernels
            never imports it.
        replay: Also enable PEP 523 trace replay and loop IR lowering for
            unmodified NumPy code on CPython 3.12, 3.13 and 3.14 GIL builds.
            A function is replayed only when everything it does repeats exactly;
            any other function, such as one that prints, changes a list or a
            global, or catches exceptions, runs as it would without replay.
            On unsupported builds this is a clean no-op and `report()` records
            why replay is inactive.
        threads: Worker thread count for compute-bound eager execution (`1` =
            single-threaded, `0` = auto bounded by `AUTO_MAX_THREADS` and
            BLAS/OpenMP env vars). None consults `HOTKERNELS_THREADS` and
            otherwise defaults to `1`.
    """
    resolved_threads = _resolve_threads(threads)
    with _runtime.lock:
        _apply_install(inexact, bottleneck, replay, resolved_threads)
        if _state.installed:
            _runtime.base = _Config(_state.inexact, _state.bottleneck, _state.replay, _state.threads)
        else:
            _runtime.base = None
        _runtime.install_generation += 1


def uninstall() -> None:
    """Put every pointer back, so NumPy is as it was before `install()`.

    Does nothing when hotkernels is not installed.
    """
    with _runtime.lock:
        _runtime.base = None
        _runtime.scopes.clear()
        _apply_uninstall()
        _runtime.install_generation += 1


def _fuse_configure_install(
    inexact: bool,
    threads: int | None,
    owner_gen: int | None,
    installed_here: bool,
    prev_config: _Config | None,
) -> tuple[int | None, bool, _Config | None]:
    """Install or update package settings on behalf of `fuse.enable()` without claiming user installs.

    Does not increment `_runtime.install_generation`, so a later direct user call to
    `install()` or `uninstall()` supersedes `fuse`'s ownership cleanly. When hotkernels
    is already installed by user code, preserves the user's `bottleneck` and `replay`
    settings (and their `threads` when `threads is None` and `HOTKERNELS_THREADS` is unset)
    and returns their prior `_Config` so `fuse.disable()` can restore it without uninstalling.

    Args:
        inexact: Desired `inexact` mode for eager hooks.
        threads: Explicit `threads` passed to `fuse.enable()`, or None.
        owner_gen: Generation previously owned by `fuse`, or None.
        installed_here: Whether `fuse` originally installed the package for `owner_gen`.
        prev_config: User `_Config` saved before `fuse` modified an existing install, or None.

    Returns:
        Updated `(owner_gen, installed_here, prev_config)` tuple for `fuse` to store.
    """
    with _runtime.lock:
        gen = _runtime.install_generation
        still_owned = owner_gen is not None and owner_gen == gen
        if not _state.installed:
            resolved = _resolve_threads(threads)
            _apply_install(inexact, True, False, resolved)
            if _state.installed:
                if not _runtime.scopes:
                    _runtime.base = _Config(_state.inexact, _state.bottleneck, _state.replay, _state.threads)
                    return gen, True, None
                return gen, False, None
            if not _runtime.scopes:
                _runtime.base = None
            return None, False, None
        if still_owned:
            next_installed_here = installed_here
            next_prev = prev_config
        elif _runtime.scopes:
            # Inside an active `with hotkernels.enabled():` scope: do not modify or capture `_runtime.base`.
            next_installed_here = False
            next_prev = None
        else:
            next_installed_here = False
            next_prev = (
                _runtime.base
                if _runtime.base is not None
                else _Config(_state.inexact, _state.bottleneck, _state.replay, _state.threads)
            )
        if threads is not None or os.environ.get(THREADS_ENV):
            target_threads = _resolve_threads(threads)
        elif still_owned and installed_here:
            target_threads = _resolve_threads(None)
        else:
            target_threads = _state.threads
        _apply_install(inexact, _state.bottleneck, _state.replay, target_threads)
        if _state.installed and not _runtime.scopes:
            _runtime.base = _Config(_state.inexact, _state.bottleneck, _state.replay, _state.threads)
        return gen, next_installed_here, next_prev


def _fuse_release_install(
    owner_gen: int | None,
    installed_here: bool,
    prev_config: _Config | None,
) -> None:
    """Undo package changes made by `fuse.enable()` if the program has not taken ownership.

    Args:
        owner_gen: Generation recorded when `fuse.enable()` configured the package, or None.
        installed_here: True when `fuse.enable()` installed the package itself.
        prev_config: Prior user `_Config` to restore when `fuse.enable()` modified a user install.
    """
    with _runtime.lock:
        if owner_gen is None or _runtime.install_generation != owner_gen:
            return
        if installed_here:
            _runtime.base = None
        elif prev_config is not None:
            _runtime.base = prev_config
        _reconcile()


def _fuse_record_unsupported() -> None:
    """Record an unsupported-environment reason on package state without installing hooks."""
    with _runtime.lock:
        if _state.installed:
            return
        reason = unsupported_reason()
        if reason:
            _state.reset(unsupported=reason)
            log.info("hotkernels is not installed: %s", reason)


@contextlib.contextmanager
def enabled(inexact: bool = False, bottleneck: bool = True, replay: bool = False,
            threads: int | None = None) -> Iterator[None]:
    """Install hotkernels for the duration of a `with` block.

    The kernels are installed for the whole process while the block runs, not
    only for the thread that entered it. Overlapping blocks (across threads,
    asyncio tasks, or interleaved generators) keep hotkernels installed until
    every open block leaves, restoring the top-level `install()` configuration
    (or uninstalling) when the last block closes. Each hook's self-test runs
    once per process, so re-entering `enabled()` only re-applies pointers.
    A block whose arguments differ from the installation it finds re-applies
    every hook on entering and on leaving, which starts `report()`'s counts
    again, as `install()` with new arguments does.

    Args:
        inexact: As for `install()`.
        bottleneck: As for `install()`.
        replay: As for `install()`.
        threads: As for `install()`.

    Returns:
        A context manager that yields nothing.
    """
    resolved_threads = _resolve_threads(threads)
    scope = _EnabledScope(_Config(inexact, bottleneck, replay, resolved_threads), threading.get_ident())
    with _runtime.lock:
        _runtime.scopes.append(scope)
        try:
            _reconcile()
        except BaseException:
            if scope in _runtime.scopes:
                _runtime.scopes.remove(scope)
            raise
    try:
        yield
    finally:
        with _runtime.lock:
            if scope in _runtime.scopes:
                _runtime.scopes.remove(scope)
            _reconcile()


def report() -> Report:
    """Say what is installed and how often each kernel has run.

    Returns:
        A `Report`. Printing it gives a table with one row per kernel: the
        NumPy call it serves, whether it is assembly or C, whether it is
        bit-identical to NumPy, how many calls it took, and how many calls
        reached its hook and were left to NumPy.
    """
    replay_mod = _loaded_replay()
    with _runtime.lock:
        taken: dict[str, int] = {}
        passed: dict[str, int] = {}
        applied: frozenset[str] = frozenset()
        isa: str | None = None
        isa_note: str | None = None
        if _state.installed:
            binding = _load_binding()
            taken, passed = binding.counters()
            applied = frozenset(hook.name for hook in HOOKS if binding.applied(hook.name))
            if hasattr(binding, "isa_info"):
                info = binding.isa_info()
                if info.get("arch") == "x86_64":
                    isa = info.get("label") or None
                    isa_note = info.get("note") or None
        replay_active = replay_mod.is_enabled() if replay_mod is not None else False
        replay_stats = replay_mod.stats() if replay_active and replay_mod is not None else None
        return _report.build(__version__, _state.installed, _state.unsupported, _state.inexact, np.__version__,
                             applied, taken, passed, tuple(_state.problems), _pending_hooks(),
                             replay=replay_active, replay_unsupported=_state.replay_unsupported,
                             replay_stats=replay_stats, threads=_state.threads, isa=isa, isa_note=isa_note)


def profile() -> Profile:
    """Record the NumPy calls a `with` block makes, and what hotkernels did with each.

        with hotkernels.profile() as p:
            run_my_code()
        p.save("numpy-usage.json")
        print(p)

    For each NumPy function, method and ufunc called from Python code: the
    number of calls and their time, by the first argument's element type,
    size range and memory layout, and whether a kernel took them. For every
    hooked call left to NumPy, operators and indexing among them, the
    conditions it did not meet. What is recorded holds no array values and no
    file names, so the saved file can be attached to an issue as it is.

    It records calls from every thread. It does not install hotkernels; call
    `install()` first, or calls are recorded as NumPy's alone. Calls are
    watched with `sys.monitoring`, which Python 3.12 brought; on 3.11 only the
    hooked calls are recorded, and the profile says so.

    Returns:
        A `Profile`, to use as a context manager. After the block its `usage`
        holds what was recorded, and `save()` writes it.

    Raises:
        RuntimeError: On entering the block, when another profile runs.
    """
    return Profile()


def _pending_hooks() -> dict[str, str]:
    """Say why each deferred hook that is not applied is not, when that is by design.

    Returns:
        Hook name -> the reason, for bottleneck hooks left out by
        `install(bottleneck=False)` or waiting for bottleneck to be imported,
        and `scipy.special` hooks waiting for `scipy.special` under
        `install(inexact=True)`. A hook that failed is not here: install()
        lists it as a problem.
    """
    if not _state.installed:
        return {}
    pending: dict[str, str] = {}
    if not _state.bottleneck:
        pending.update(dict.fromkeys(BOTTLENECK_HOOKS, _report.LEFT_OUT))
    elif _runtime.finder is not None and BOTTLENECK_MODULE in _runtime.finder.targets:
        pending.update(dict.fromkeys(BOTTLENECK_HOOKS, _report.WAITING))
    if _state.inexact and _runtime.finder is not None and SCIPY_SPECIAL_MODULE in _runtime.finder.targets:
        pending.update(dict.fromkeys(SCIPY_HOOKS, _report.WAITING_SCIPY))
    return pending
