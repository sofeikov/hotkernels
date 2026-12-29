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
import sys
import threading
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from . import replay
from . import report as _report
from ._threads import DEFAULT_THREADS, resolve_threads as _resolve_threads
from .environment import BINDING_MODULE, unsupported_reason
from .hooks import BOTTLENECK_HOOKS, BOTTLENECK_MODULE, HOOKS, SCIPY_HOOKS, SCIPY_SPECIAL_MODULE, Hook, Probe, describe
from .lazy import (
    LazyArray,
    NotGathered,
    explain,
    fuse,
    gather,
    get_lazy,
    lazy_report,
    record_graphs,
)
from .report import Report
from .usage import Profile, Usage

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


@dataclass
class _State:
    """What install() has done in this process."""

    # Whether install() is in effect.
    installed: bool = False
    # Whether kernels that are not bit-identical to NumPy were asked for.
    inexact: bool = False
    # Whether the hooks in bottleneck were asked for.
    bottleneck: bool = True
    # Whether PEP 523 replay was asked for.
    replay: bool = False
    # Whether install() itself enabled replay (so uninstall() disables it).
    replay_owned: bool = False
    # Previous `_fused` thread count to restore when replay-owned threads are released.
    replay_prev_fused_threads: int | None = None
    # Active worker thread count configured on `_binding`.
    threads: int = DEFAULT_THREADS
    # Why replay could not be enabled when requested; None otherwise.
    replay_unsupported: str | None = None
    # Why install() did nothing, when it did nothing.
    unsupported: str | None = None
    # One line per hook that could not be installed or removed cleanly.
    problems: list[str] = field(default_factory=list)


# The one installation state of the process, and the lock that guards it.
_state = _State()
_lock = threading.RLock()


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
    except Exception:  # A probe that raises has failed, whatever it raised.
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
        with np.errstate(invalid="ignore", over="ignore"):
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
        binding.apply(hook.name)
    except Exception as error:  # Any failure here means NumPy is not shaped as expected.
        return f"{hook.name}: could not be applied ({error})"
    for probe, answer in zip(probes, expected):
        if not _probe_passes(binding, probe, answer):
            binding.remove(hook.name)
            return f"{hook.name}: removed again, its self-test for {probe.kernel} failed"
    return None


def _apply_all(binding, hooks: list[Hook], inexact: bool) -> list[str]:
    """Apply hooks in order, each proved by its probes against the answers given before any of them was applied.

    The probes all run first, with none of `hooks` applied, so each hook is
    compared with NumPy as it was, not with NumPy and the hooks before it.

    Args:
        binding: The extension module.
        hooks: The hooks, none of them applied.
        inexact: As for `_apply`.

    Returns:
        One line per hook that is not in place.
    """
    expected = [_expected(hook, inexact) for hook in hooks]
    problems = (_apply(binding, hook, inexact, answers) for hook, answers in zip(hooks, expected))
    return [problem for problem in problems if problem]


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
        self.loader.exec_module(module)
        _deferred_module_imported(self.fullname)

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


# The finder that waits for optional modules, while it is in sys.meta_path.
_finder: _DeferredModuleFinder | None = None


def _add_finder(targets: set[str]) -> None:
    """Ensure the deferred finder is in `sys.meta_path` watching `targets`.

    Args:
        targets: Dotted module names to watch.
    """
    global _finder
    if not targets:
        _drop_finder()
        return
    if _finder is None:
        _finder = _DeferredModuleFinder(targets)
        sys.meta_path.insert(0, _finder)
    else:
        _finder.targets = set(targets)


def _drop_finder() -> None:
    """Take the finder out of sys.meta_path, if it is there."""
    global _finder
    if _finder is not None:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(_finder)
        _finder = None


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


def _forget_probe_calls(binding, before: dict[str, int]) -> None:
    """Subtract calls recorded by deferred probes from the binding counters.

    Args:
        binding: The extension module.
        before: Counter snapshot captured before running the deferred probes.
    """
    after = binding.counters()[0]
    for kernel, calls in after.items():
        if calls > before[kernel]:
            binding.forget(kernel, calls - before[kernel])


def _deferred_module_imported(fullname: str) -> None:
    """Apply deferred hooks when a watched module is imported after `install()`.

    Never raises: an import must not fail because of hotkernels.

    Args:
        fullname: The dotted module name that just finished loading.
    """
    with _lock:
        if _finder is not None:
            _finder.targets.discard(fullname)
            if not _finder.targets:
                _drop_finder()
        if not _state.installed:
            return
        if fullname == BOTTLENECK_MODULE and not _state.bottleneck:
            return
        if fullname == SCIPY_SPECIAL_MODULE and not _state.inexact:
            return
        try:
            binding = _load_binding()
            before = binding.counters()[0]
            if fullname == BOTTLENECK_MODULE:
                problems = _apply_bottleneck(binding)
            elif fullname == SCIPY_SPECIAL_MODULE:
                problems = _apply_scipy(binding)
            else:
                problems = []
            _forget_probe_calls(binding, before)
        except Exception as error:  # Never let the user's import fail.
            problems = [f"{fullname} hooks: could not be applied ({error})"]
        _state.problems.extend(problems)
        for problem in problems:
            log.warning("hotkernels: %s", problem)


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
    with _lock:
        if unsupported_reason():
            return DEFAULT_THREADS
        binding = _load_binding()
        active = int(binding.set_threads(resolved))
        if _state.installed:
            _state.threads = active
            if _state.replay_owned:
                _set_fused_threads(active)
        return active


def get_threads() -> int:
    """Return the active worker thread count for multi-core eager execution.

    Returns:
        The thread count configured in `_binding`, or `1` when the extension
        is unavailable.
    """
    with _lock:
        if unsupported_reason():
            return DEFAULT_THREADS
        binding = _load_binding()
        return int(binding.get_threads())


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
    global _state
    resolved_threads = _resolve_threads(threads)
    replay_mod = globals()["replay"]
    with _lock:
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
            replay_reason = replay_mod.unsupported_reason() if replay else None
            _state = _State(replay=replay, replay_unsupported=replay_reason, unsupported=reason)
            log.info("hotkernels is not installed: %s", reason)
            return
        binding = _load_binding()
        _remove_all(binding)
        _drop_finder()
        binding.set_inexact(inexact)
        active_threads = int(binding.set_threads(resolved_threads))
        problems = _apply_all(binding, [hook for hook in HOOKS if hook.module is None], inexact)
        waiting_targets: set[str] = set()
        if bottleneck and BOTTLENECK_MODULE in sys.modules:
            problems += _apply_bottleneck(binding)
        elif bottleneck:
            waiting_targets.add(BOTTLENECK_MODULE)
        if inexact and SCIPY_SPECIAL_MODULE in sys.modules:
            problems += _apply_scipy(binding)
        elif inexact:
            waiting_targets.add(SCIPY_SPECIAL_MODULE)
        if waiting_targets:
            _add_finder(waiting_targets)
        replay_owned = _state.replay_owned
        replay_prev_fused_threads = _state.replay_prev_fused_threads
        prev_inexact = _state.inexact
        replay_reason = None
        if replay:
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
            replay_mod.disable()
            if replay_prev_fused_threads is not None:
                _set_fused_threads(replay_prev_fused_threads)
            replay_owned = False
            replay_prev_fused_threads = None
        _set_fused_inexact(inexact)
        if prev_inexact != inexact and (replay_owned or replay_mod.is_enabled()):
            replay_mod.clear()
        binding.reset_counters()
        _state = _State(installed=True, inexact=inexact, bottleneck=bottleneck, replay=replay,
                        replay_owned=replay_owned, replay_prev_fused_threads=replay_prev_fused_threads,
                        threads=active_threads, replay_unsupported=replay_reason, problems=problems)
        for problem in problems:
            log.warning("hotkernels: %s", problem)
        log.info("hotkernels installed: %d of %d hooks", len(HOOKS) - len(problems), len(HOOKS))


def uninstall() -> None:
    """Put every pointer back, so NumPy is as it was before `install()`.

    Does nothing when hotkernels is not installed.
    """
    global _state
    replay_mod = globals()["replay"]
    with _lock:
        if not _state.installed:
            return
        binding = _load_binding()
        _drop_finder()
        problems = _remove_all(binding)
        binding.set_inexact(False)
        _set_fused_inexact(False)
        binding.set_threads(DEFAULT_THREADS)
        if _state.inexact and (_state.replay_owned or replay_mod.is_enabled()):
            replay_mod.clear()
        if _state.replay_owned:
            replay_mod.disable()
            if _state.replay_prev_fused_threads is not None:
                _set_fused_threads(_state.replay_prev_fused_threads)
        _state = _State(problems=problems)
        for problem in problems:
            log.warning("hotkernels: %s", problem)
        log.info("hotkernels uninstalled")


@contextlib.contextmanager
def enabled(inexact: bool = False, bottleneck: bool = True, replay: bool = False,
            threads: int | None = None) -> Iterator[None]:
    """Install hotkernels for the duration of a `with` block.

    The kernels are installed for the whole process while the block runs, not
    only for the thread that entered it. On leaving the block hotkernels is as
    it was on entering it: not installed if it was not, and installed with the
    same arguments if it was. So `enabled(inexact=True)` inside an
    `install()` turns the inexact kernels on for the block only. A block whose
    arguments differ from the installation it finds re-applies every hook on
    entering and on leaving, which starts `report()`'s counts again, as
    `install()` with new arguments does.

    Args:
        inexact: As for `install()`.
        bottleneck: As for `install()`.
        replay: As for `install()`.
        threads: As for `install()`.

    Returns:
        A context manager that yields nothing.
    """
    with _lock:
        # The arguments of the installation the block finds, or None when it finds none.
        found = (_state.inexact, _state.bottleneck, _state.replay, _state.threads) if _state.installed else None
        install(inexact, bottleneck, replay, threads)
    try:
        yield
    finally:
        if found is None:
            uninstall()
        else:
            install(*found)


def report() -> Report:
    """Say what is installed and how often each kernel has run.

    Returns:
        A `Report`. Printing it gives a table with one row per kernel: the
        NumPy call it serves, whether it is assembly or C, whether it is
        bit-identical to NumPy, how many calls it took, and how many calls
        reached its hook and were left to NumPy.
    """
    replay_mod = globals()["replay"]
    with _lock:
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
        replay_active = replay_mod.is_enabled()
        replay_stats = replay_mod.stats() if replay_active else None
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
    elif _finder is not None and BOTTLENECK_MODULE in _finder.targets:
        pending.update(dict.fromkeys(BOTTLENECK_HOOKS, _report.WAITING))
    if _state.inexact and _finder is not None and SCIPY_SPECIAL_MODULE in _finder.targets:
        pending.update(dict.fromkeys(SCIPY_HOOKS, _report.WAITING_SCIPY))
    return pending
