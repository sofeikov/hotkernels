"""Persistent process-wide runtime state for `hotkernels` installation lifecycle.

Kept in its own module so `importlib.reload(hotkernels)` preserves the live
installation state, lock, active `enabled()` scopes, deferred finder, and
verified-hook cache instead of resetting them and losing track of applied hooks.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Callable

from ._threads import DEFAULT_THREADS


@dataclass
class _State:
    """What `install()` has done in this process."""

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

    def reset(
        self,
        *,
        problems: list[str] | None = None,
        replay: bool = False,
        replay_unsupported: str | None = None,
        unsupported: str | None = None,
    ) -> None:
        """Reset this state object in place to uninstalled defaults.

        Args:
            problems: Hook problems to record, or None for an empty list.
            replay: Whether replay was requested in an unsupported environment.
            replay_unsupported: Why replay could not be enabled, or None.
            unsupported: Why `install()` did nothing, or None.
        """
        self.installed = False
        self.inexact = False
        self.bottleneck = True
        self.replay = replay
        self.replay_owned = False
        self.replay_prev_fused_threads = None
        self.threads = DEFAULT_THREADS
        self.replay_unsupported = replay_unsupported
        self.unsupported = unsupported
        self.problems = list(problems) if problems is not None else []

    def set_installed(
        self,
        *,
        inexact: bool,
        bottleneck: bool,
        replay: bool,
        replay_owned: bool,
        replay_prev_fused_threads: int | None,
        threads: int,
        replay_unsupported: str | None,
        problems: list[str],
    ) -> None:
        """Update this state object in place to reflect an active installation.

        Args:
            inexact: Whether inexact kernels are installed.
            bottleneck: Whether bottleneck hooks are requested.
            replay: Whether PEP 523 replay is requested.
            replay_owned: Whether `install()` enabled replay itself.
            replay_prev_fused_threads: Previous `_fused` thread count, or None.
            threads: Active worker thread count configured on `_binding`.
            replay_unsupported: Why replay could not be enabled, or None.
            problems: Lines describing hooks not in place.
        """
        self.installed = True
        self.inexact = inexact
        self.bottleneck = bottleneck
        self.replay = replay
        self.replay_owned = replay_owned
        self.replay_prev_fused_threads = replay_prev_fused_threads
        self.threads = threads
        self.replay_unsupported = replay_unsupported
        self.unsupported = None
        self.problems = list(problems)


@dataclass(frozen=True)
class _Config:
    """Normalized configuration requested by `install()` or `enabled()`."""

    # Whether kernels that are not bit-identical to NumPy are requested.
    inexact: bool
    # Whether hooks in bottleneck are requested.
    bottleneck: bool
    # Whether PEP 523 replay is requested.
    replay: bool
    # Resolved worker thread count (>= 1).
    threads: int


class _EnabledScope:
    """Identity-compared record of one open `with hotkernels.enabled():` block."""

    def __init__(self, config: _Config, thread_id: int) -> None:
        """Create a scope record for a single `enabled()` entry.

        Args:
            config: Configuration requested by the block.
            thread_id: `threading.get_ident()` of the thread that entered it.
        """
        self.config = config
        self.thread_id = thread_id


class _Runtime:
    """Process-wide state and synchronization shared across reloads of `hotkernels`."""

    def __init__(self) -> None:
        """Initialize fresh runtime state and locks."""
        self.state = _State()
        self.lock = threading.RLock()
        # Leaf lock guarding `loading_counts`; never held across any other lock or callback.
        self.loading_lock = threading.Lock()
        self.loading_counts: dict[str, int] = {}
        self.finder: object | None = None
        self.base: _Config | None = None
        self.scopes: list[_EnabledScope] = []
        # `(hook.name, active_probes)` -> None for NumPy hooks or weakref to the module.
        self.verified: dict[tuple[str, tuple], object | None] = {}
        self.on_deferred_import: Callable[[str], None] | None = None
        # Monotonic generation bumped on every direct user `install()` or `uninstall()` call.
        # Used by `fuse` to avoid uninstalling or reverting an installation the program owns.
        self.install_generation: int = 0


# The single process-wide runtime container.
RUNTIME = _Runtime()


def _atfork_before() -> None:
    """Acquire runtime locks in strict order before `fork()`."""
    RUNTIME.lock.acquire()
    RUNTIME.loading_lock.acquire()


def _atfork_parent() -> None:
    """Release runtime locks in reverse order in the parent after `fork()`."""
    RUNTIME.loading_lock.release()
    RUNTIME.lock.release()


def _atfork_child() -> None:
    """Replace inherited locks and drop dead-thread state in the child after `fork()`."""
    RUNTIME.lock = threading.RLock()
    RUNTIME.loading_lock = threading.Lock()
    RUNTIME.loading_counts = {}
    current_tid = threading.get_ident()
    RUNTIME.scopes = [scope for scope in RUNTIME.scopes if scope.thread_id == current_tid]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_atfork_before,
        after_in_parent=_atfork_parent,
        after_in_child=_atfork_child,
    )
