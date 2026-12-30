"""The graph: one node per deferred operation, and the list of nodes not computed yet.

A node is either pending (it has an operation and no value), computed (it has
a value and has dropped its operands) or failed (computing it raised). A leaf
is a node born computed. Nodes refer to their operands; nothing refers to a
node except its consumers and the `LazyArray` a user holds, so an
intermediate nobody holds disappears when its consumer has been computed.
"""
from __future__ import annotations

import itertools
import logging
import operator
import os
import signal
import sys
import threading
import warnings
import weakref
from dataclasses import dataclass, field
from types import CodeType, FrameType
from typing import Any, Callable, Protocol

import numpy as np

from .compressed import Bitmask, RepKind, is_compressed



class _NoRecord:
    """Stands where NumPy's record of the error settings stands, on a NumPy that keeps none this layer knows of."""

    @staticmethod
    def get() -> object:
        """Return an object no earlier call returned, so that no remembered settings are taken for the ones in effect."""
        return object()


try:
    # Where NumPy 2 keeps the error settings in effect: a context variable whose
    # value is replaced, never changed, by `np.seterr` and `np.errstate`. It is
    # private to NumPy; without it `np.geterr()` is asked for every node.
    from numpy._core.umath import _extobj_contextvar as _error_settings
except ImportError:  # A NumPy that keeps them elsewhere.
    _error_settings = _NoRecord

# A frame in one of these directories is the layer's own code or NumPy's, never
# the line a user wrote. The layer's directory is matched exactly, so that the
# example programs in its `programs/` subdirectory count as user code.
_LAYER_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
_NUMPY_DIRECTORY = os.path.dirname(os.path.abspath(np.__file__)) + os.sep

# Pending nodes above which everything pending is computed before another is
# added, so a long loop that never gathers cannot hold an unbounded graph.
PENDING_LIMIT = 100_000

# Approximate pending memory above which closed subgraphs are flushed
# synchronously. Default is 256 MiB (half of `fuse.POOL_CAP_BYTES = 512 MiB`);
# 0 disables watermark flushing.
MEMORY_WATERMARK = 256 * 1024 * 1024
# Smallest array or estimated output buffer tracked toward the watermark
# (matches `evaluate.LEND_BYTES` and `_fused.c`'s `POOL_MIN_BYTES`).
WATERMARK_MIN_BYTES = 256 * 1024
# Hard-watermark multiplier for write-free loops, non-fusable boundaries, and
# unheld-leaf backstops (default 512 MiB, matching `fuse.POOL_CAP_BYTES`).
WATERMARK_HARD_MULTIPLIER = 2
# Trigger `call` text recorded for watermark flushes.
WATERMARK_TRIGGER_CALL = "the memory watermark"
# Operation count threshold matching `fuse.MOST_DEPTH` for Tier 3 backstop.
WATERMARK_DEPTH_CUT = 200
# Rule kind strings duplicated here so `graph.py` does not import `rules.py`.
_WRITE_KIND = "write"
_VIEW_KIND = "view"
_STACK_KIND = "stack"
# Elementwise callables that fuse into registers and therefore are not
# treated as non-fusable boundaries for watermark byte accounting.
_FUSABLE_OPERATIONS: frozenset[Any] = frozenset({
    np.add, np.subtract, np.multiply, np.divide, np.true_divide,
    np.maximum, np.minimum, np.negative, np.sqrt, np.where,
    np.greater, np.greater_equal, np.less, np.less_equal, np.equal, np.not_equal,
    np.radians, np.degrees, np.absolute, np.square, operator.pow, np.power,
})

# Guards every evaluation. Re-entrant, because computing everything pending
# computes nodes one by one under the same lock. Making a node does not take
# it: a node joins the pending set in one step, and the set is read as a whole.
LOCK = threading.RLock()
# Node numbers currently executing on the evaluating thread (guarded by `LOCK`).
# Read by `evaluate.py` and `_core.c` to detect and reject re-entrant cycles
# when a callback or signal handler evaluates a lazy array during a gather.
_in_progress: set[int] = set()
# `np.errstate` modes that use NumPy's `errcall` callback or logger.
_ERR_CALL_MODES = frozenset(("call", "log"))
# Thread identifier of the main thread, the only thread that runs Python signal handlers.
_MAIN_THREAD_ID = threading.main_thread().ident
# Async signals deferred across in-place buffer mutations + node settlement and `finally:` teardown.
_DEFER_SIGNALS: tuple[int, ...] = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGALRM", "SIGVTALRM", "SIGPROF", "SIGTERM", "SIGHUP", "SIGUSR1", "SIGUSR2")
    if hasattr(signal, name)
)
# Ref-counted depth of active `enter_signal_guard()` scopes on the main thread.
_signal_guard_depth = 0
# Ref-counted depth of active `defer_signals()` critical sections on the main thread.
_signal_defer_depth = 0
# Original Python signal handlers `{signum: handler}` saved while `_signal_guard_depth > 0`.
_saved_signal_handlers: dict[int, Any] = {}
# Signals caught by `_deferred_signal_handler` while `_signal_defer_depth > 0`.
_deferred_signals: list[int] = []


def _deferred_signal_handler(signum: int, frame: FrameType | None) -> None:
    """Queue `signum` during an atomic commit or teardown, else dispatch immediately.

    Unlike `signal.pthread_sigmask` (which only masks the calling thread and
    breaks whenever any background thread exists to receive process signals),
    intercepting at the Python signal-handler layer works with any number of
    threads and on every platform.

    Args:
        signum: Signal number delivered by CPython.
        frame: Interrupted Python frame.
    """
    if _signal_defer_depth > 0:
        _deferred_signals.append(signum)
        return
    orig = _saved_signal_handlers.get(signum)
    if callable(orig):
        orig(signum, frame)


def _replay_signal_pairs(pairs: list[tuple[int, Any]], frame: FrameType | None) -> None:
    """Invoke saved signal handlers for queued signals in arrival order.

    Args:
        pairs: `(signum, handler)` entries captured while signals were deferred.
        frame: Python frame passed to each handler.
    """
    for signum, handler in pairs:
        if callable(handler):
            handler(signum, frame)


def _install_signal_handlers(installed: list[tuple[int, Any]]) -> None:
    """Install `_deferred_signal_handler` for every callable signal in `_DEFER_SIGNALS`.

    Kept as a helper outside `enter_signal_guard`'s `try:` so CPython 3.13/3.14
    never emits an uncovered `JUMP_BACKWARD` inside a `try:` block.

    Args:
        installed: Output list recording each `(signum, handler)` replaced so far.
    """
    for sig in _DEFER_SIGNALS:
        handler = signal.getsignal(sig)
        if callable(handler) and handler is not _deferred_signal_handler:
            _saved_signal_handlers[sig] = handler
            signal.signal(sig, _deferred_signal_handler)
            installed.append((sig, handler))


def _unwind_signal_handlers(installed: list[tuple[int, Any]]) -> None:
    """Restore partially installed handlers if `enter_signal_guard` was interrupted.

    Args:
        installed: `(signum, handler)` entries already replaced before unwinding.
    """
    for sig, handler in installed:
        if signal.getsignal(sig) is _deferred_signal_handler:
            signal.signal(sig, handler)
        _saved_signal_handlers.pop(sig, None)


def _restore_signal_handlers(saved: list[tuple[int, Any]]) -> None:
    """Restore original handlers saved by `enter_signal_guard`.

    Kept as a helper outside `leave_signal_guard`'s `try:` so CPython 3.13/3.14
    never emits an uncovered `JUMP_BACKWARD` inside a `try:` block.

    Args:
        saved: `(signum, handler)` entries to restore when still owned by this guard.
    """
    for sig, handler in saved:
        if signal.getsignal(sig) is _deferred_signal_handler:
            signal.signal(sig, handler)


def enter_signal_guard() -> bool:
    """Install `_deferred_signal_handler` for callable async signals on the main thread.

    Entered once per `compute()` / `compute_pending()` (ref-counted for
    re-entrancy) so inner `defer_signals()` / `restore_signals()` pairs are
    plain integer counter updates with zero syscalls.

    Returns:
        True when this call incremented `_signal_guard_depth`, False on worker threads.
    """
    global _signal_guard_depth
    if threading.get_ident() != _MAIN_THREAD_ID:
        return False
    if _signal_guard_depth > 0:
        _signal_guard_depth += 1
        return True
    installed: list[tuple[int, Any]] = []
    try:
        _install_signal_handlers(installed)
    except BaseException:
        _unwind_signal_handlers(installed)
        raise
    _signal_guard_depth = 1
    return True


def leave_signal_guard(suppressing_error: bool = False, *, collect: bool = False) -> list[tuple[int, Any]]:
    """Decrement `_signal_guard_depth`, restoring original signal handlers when it reaches 0.

    Args:
        suppressing_error: When True, queued signals are not replayed as exceptions.
        collect: When True, return queued `(signum, handler)` pairs instead of
            replaying them immediately so the caller can finish warning reissue first.

    Returns:
        Queued `(signum, handler)` pairs when `collect=True`, else an empty list.
    """
    global _signal_guard_depth, _signal_defer_depth
    if threading.get_ident() != _MAIN_THREAD_ID or _signal_guard_depth <= 0:
        return []
    _signal_guard_depth -= 1
    if _signal_guard_depth > 0:
        return []
    saved = list(_saved_signal_handlers.items())
    _saved_signal_handlers.clear()
    _signal_defer_depth += 1
    try:
        _restore_signal_handlers(saved)
    finally:
        _signal_defer_depth -= 1
    if not _deferred_signals or _signal_defer_depth > 0:
        return []
    queued_sigs = list(_deferred_signals)
    _deferred_signals.clear()
    saved_map = dict(saved)
    pairs = [(sig, saved_map.get(sig)) for sig in queued_sigs]
    if collect:
        return pairs
    if not suppressing_error:
        _replay_signal_pairs(pairs, sys._getframe(1))
    return []


def finish_signal_guard(sig_token: int, guard_depth: int) -> list[tuple[int, Any]]:
    """Atomically leave `compute()`/`compute_pending()`'s signal guard and deferral scope.

    Restores original signal handlers and decrements `_signal_guard_depth`
    BEFORE dropping `_signal_defer_depth` for `sig_token`, so a signal arriving
    during `finally:` cannot invoke `_deferred_signal_handler` at defer depth 0
    and abort `leave_signal_guard()`.

    Args:
        sig_token: Token returned by `defer_signals()` for the teardown section.
        guard_depth: Value of `_signal_guard_depth` saved before entering `try:`.

    Returns:
        Queued `(signum, handler)` pairs to replay once warning reissue finishes,
        or an empty list when nested or when no signals were queued.
    """
    global _signal_guard_depth, _signal_defer_depth
    if threading.get_ident() != _MAIN_THREAD_ID:
        return []
    saved_map: dict[int, Any] | None = None
    try:
        if _signal_guard_depth > guard_depth:
            _signal_guard_depth = guard_depth
            if _signal_guard_depth == 0:
                saved = list(_saved_signal_handlers.items())
                _saved_signal_handlers.clear()
                saved_map = dict(saved)
                _restore_signal_handlers(saved)
    finally:
        if sig_token and _signal_defer_depth > 0:
            _signal_defer_depth -= 1
        if _signal_guard_depth == 0:
            _signal_defer_depth = 0
    if _signal_defer_depth > 0 or not _deferred_signals:
        return []
    queued_sigs = list(_deferred_signals)
    _deferred_signals.clear()
    lookup = saved_map if saved_map is not None else _saved_signal_handlers
    return [(sig, lookup.get(sig)) for sig in queued_sigs]


def defer_signals() -> int:
    """Defer Python signal handler execution on the main thread until `restore_signals`.

    Prevents a pending `KeyboardInterrupt` (or other signal handler) from firing
    between an in-place C buffer mutation (`operator.imul`, `ufunc(..., out=...)`,
    `_fused.run_compiled`) and settling the node, even when background threads
    are present in the process.

    Returns:
        Token to pass to `restore_signals()`: `0` on worker threads (no-op),
        `1` when inside an active `enter_signal_guard()`, or `2` when this call
        installed a temporary guard.
    """
    global _signal_defer_depth
    if threading.get_ident() != _MAIN_THREAD_ID:
        return 0
    if _signal_guard_depth == 0:
        enter_signal_guard()
        _signal_defer_depth += 1
        return 2
    _signal_defer_depth += 1
    return 1


def restore_signals(token: int, suppressing_error: bool = False) -> None:
    """End a `defer_signals()` critical section and replay any queued signals at depth 0.

    Args:
        token: Token returned by `defer_signals()`.
        suppressing_error: When True, do not replay queued signals (an exception
            is already propagating or the caller will replay after leaving the guard).
    """
    global _signal_defer_depth
    if not token:
        return
    if _signal_defer_depth > 0:
        _signal_defer_depth -= 1
    if token == 2:
        leave_signal_guard(suppressing_error=suppressing_error)
        return
    if _signal_defer_depth == 0 and _deferred_signals and not suppressing_error:
        queued_sigs = list(_deferred_signals)
        _deferred_signals.clear()
        pairs = [(sig, _saved_signal_handlers.get(sig)) for sig in queued_sigs]
        _replay_signal_pairs(pairs, sys._getframe(1))
# Optional C-core fork reset callback registered by `array.use_core`, or None.
reset_core_after_fork: Callable[[], None] | None = None
# Additional fork hooks registered by sibling modules (e.g. `evaluate.py`, `fuse.py`)
# so all locks follow one strict order on `os.fork()`: `graph.LOCK` -> `_WARN_HOOK_LOCK` -> sibling locks.
_before_fork_hooks: list[Callable[[], None]] = []
_after_fork_parent_hooks: list[Callable[[], None]] = []
_after_fork_hooks: list[Callable[[], None]] = []
# Lock guarding installation and teardown of the thread-scoped warning capture hook.
_WARN_HOOK_LOCK = threading.Lock()
# Per-thread stacks of active `_WarningCapture` handles.
_WARN_CAPTURERS: dict[int, list["_WarningCapture"]] = {}
# Original `warnings._showwarnmsg` present at import time, used as a safe fallback.
_BASE_SHOWWARNMSG: Callable[[warnings.WarningMessage], None] = getattr(
    warnings, "_showwarnmsg", warnings._showwarnmsg_impl
)
# The `warnings._showwarnmsg` active immediately before `_dispatch_warnmsg` was installed.
_ORIG_SHOWWARNMSG: Callable[[warnings.WarningMessage], None] | None = None


class _ErrState(dict):
    """Cached `np.geterr()` mapping paired with its `np.geterrcall()` callback.

    Subclasses `dict` so `np.seterr(**errstate)`, `errstate.get(...)`, and
    comparisons against plain `np.geterr()` dicts keep working unchanged,
    while two `_ErrState` instances with different callbacks compare unequal.
    """

    __slots__ = ("call", "has_call")

    def __init__(self, modes: dict[str, str], call: Any = None) -> None:
        """Store NumPy error modes and their associated `errcall` handler.

        Args:
            modes: Mapping returned by `np.geterr()`.
            call: Callback or logger returned by `np.geterrcall()`, or None.
        """
        super().__init__(modes)
        self.call = call
        self.has_call = "call" in modes.values()

    def __eq__(self, other: object) -> bool:
        """Compare modes, plus callback identity when `other` is also an `_ErrState`.

        Args:
            other: Object to compare against.

        Returns:
            True when modes match (and callbacks match by identity for `_ErrState`).
        """
        if type(other) is _ErrState:
            return dict.__eq__(self, other) and self.call is other.call
        return dict.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        """Return the logical negation of `__eq__`.

        Args:
            other: Object to compare against.

        Returns:
            True when `self` and `other` are not equal.
        """
        return not self.__eq__(other)


def _active_warning_filters() -> list[Any]:
    """Return the warnings filter list active for this thread or context."""
    getter = getattr(warnings, "_get_filters", None)
    return warnings.filters if getter is None else getter()


def _dispatch_warnmsg(msg: warnings.WarningMessage) -> None:
    """Route a warning to the current thread's active capture list, or forward it.

    Args:
        msg: Recorded warning details from Python's warnings machinery.
    """
    stack = _WARN_CAPTURERS.get(threading.get_ident())
    if stack:
        top = stack[-1]
        if top.active:
            top.caught.append(msg)
            return
    orig = _ORIG_SHOWWARNMSG
    (orig if orig is not None else _BASE_SHOWWARNMSG)(msg)


class _ThreadWarningMatcher:
    """Filter matcher that matches warnings emitted on one specific thread."""

    __slots__ = ("thread_id", "active", "capturing")

    def __init__(self, thread_id: int, capturing: bool = False) -> None:
        """Create a thread-scoped warning matcher.

        Args:
            thread_id: `threading.get_ident()` of the owning thread.
            capturing: When True, consults only the topmost active `_WarningCapture`
                on `thread_id` so paused inner reissues are not recaptured by an outer one.
        """
        self.thread_id = thread_id
        self.active = True
        self.capturing = capturing

    def match(self, _text: str) -> bool:
        """Return True when this matcher should intercept the current warning.

        Args:
            _text: Warning message string supplied by Python's warnings module.

        Returns:
            True only on `self.thread_id` while active.
        """
        if not self.active or threading.get_ident() != self.thread_id:
            return False
        if self.capturing:
            stack = _WARN_CAPTURERS.get(self.thread_id)
            return bool(stack and stack[-1].active)
        return True


class suppress_warnings:
    """Suppress warnings on the current thread without clearing warning registries.

    Inserting and removing a thread-scoped `"ignore"` filter directly avoids
    incrementing `_warnings._filters_version`, so `__warningregistry__` entries
    throughout the process stay intact and other threads are unaffected.
    """

    __slots__ = ("_entry", "_filters", "_matcher")

    def __enter__(self) -> "suppress_warnings":
        """Install the thread-scoped ignore filter."""
        self._matcher = _ThreadWarningMatcher(threading.get_ident(), capturing=False)
        self._entry = ("ignore", self._matcher, Warning, None, 0)
        self._filters = _active_warning_filters()
        self._filters.insert(0, self._entry)
        return self

    def __exit__(self, _kind: Any, _error: Any, _traceback: Any) -> None:
        """Deactivate and remove the thread-scoped ignore filter."""
        self._matcher.active = False
        try:
            self._filters.remove(self._entry)
        except ValueError:
            pass


def _remove_capturer_locked(capture: "_WarningCapture") -> None:
    """Remove `capture` from `_WARN_CAPTURERS` and restore `_showwarnmsg` when empty.

    Must be called while `_WARN_HOOK_LOCK` is held. Kept as a helper outside
    `_WarningCapture.stop()`'s `with`/`try` blocks so CPython 3.13/3.14 never
    emits an uncovered `JUMP_BACKWARD` inside `with`.

    Args:
        capture: The `_WarningCapture` instance being stopped.
    """
    global _ORIG_SHOWWARNMSG
    stack = _WARN_CAPTURERS.get(capture._tid)
    if stack is not None:
        for idx in range(len(stack) - 1, -1, -1):
            if stack[idx] is capture:
                del stack[idx]
                break
        if not stack:
            del _WARN_CAPTURERS[capture._tid]
    if not _WARN_CAPTURERS and getattr(warnings, "_showwarnmsg", None) is _dispatch_warnmsg:
        if _ORIG_SHOWWARNMSG is not None:
            warnings._showwarnmsg = _ORIG_SHOWWARNMSG
            _ORIG_SHOWWARNMSG = None


class _WarningCapture:
    """Thread-scoped warning capturer that preserves global warning deduplication.

    Installs a thread-scoped `"always"` filter entry without mutating
    `_warnings._filters_version` and routes captured warnings for this thread
    into `caught` while forwarding all other threads' warnings unchanged.
    """

    __slots__ = ("caught", "active", "_tid", "_matcher", "_entry", "_filters", "_started")

    def __init__(self, caught: list[warnings.WarningMessage] | None = None) -> None:
        """Prepare a warning capture handle.

        Args:
            caught: Optional list to append captured `WarningMessage` objects into;
                a new list is created when omitted.
        """
        self.caught: list[warnings.WarningMessage] = [] if caught is None else caught
        self.active = False
        self._tid = threading.get_ident()
        self._matcher = _ThreadWarningMatcher(self._tid, capturing=True)
        self._entry = ("always", self._matcher, Warning, None, 0)
        self._filters: list[Any] | None = None
        self._started = False

    def start(self) -> list[warnings.WarningMessage]:
        """Begin capturing warnings on the current thread.

        Returns:
            The list receiving captured `WarningMessage` instances.
        """
        global _ORIG_SHOWWARNMSG
        if self._started:
            self.active = True
            return self.caught
        sig_mask = defer_signals()
        try:
            self._tid = threading.get_ident()
            self._matcher.thread_id = self._tid
            self._matcher.active = True
            self.active = True
            try:
                with _WARN_HOOK_LOCK:
                    stack = _WARN_CAPTURERS.get(self._tid)
                    if stack is None:
                        _WARN_CAPTURERS[self._tid] = [self]
                    else:
                        stack.append(self)
                    current = getattr(warnings, "_showwarnmsg", None)
                    if current is not _dispatch_warnmsg:
                        _ORIG_SHOWWARNMSG = current
                        warnings._showwarnmsg = _dispatch_warnmsg
                    self._started = True
                filters = _active_warning_filters()
                self._filters = filters
                filters.insert(0, self._entry)
            except BaseException:
                self.stop()
                raise
        finally:
            restore_signals(sig_mask)
        return self.caught

    def pause(self) -> None:
        """Temporarily suspend capturing so reissued warnings use the user's filters."""
        self.active = False

    def resume(self) -> None:
        """Resume capturing after a `pause()`."""
        if self._started:
            self.active = True

    def stop(self) -> None:
        """Stop capturing and uninstall the thread-scoped filter and dispatcher hook."""
        global _ORIG_SHOWWARNMSG
        sig_token = defer_signals()
        try:
            self.active = False
            self._matcher.active = False
            self._started = False
            filters = self._filters
            if filters is not None:
                self._filters = None
                try:
                    filters.remove(self._entry)
                except ValueError:
                    pass
            with _WARN_HOOK_LOCK:
                _remove_capturer_locked(self)
        finally:
            restore_signals(sig_token)

    def __enter__(self) -> list[warnings.WarningMessage]:
        """Start capturing warnings and return the list of captured messages."""
        return self.start()

    def __exit__(self, _kind: Any, _error: Any, _traceback: Any) -> None:
        """Stop capturing warnings on block exit."""
        self.stop()


def capture_warnings(caught: list[warnings.WarningMessage] | None = None) -> _WarningCapture:
    """Create a thread-scoped warning capture context manager.

    Args:
        caught: Optional list to append captured warnings into.

    Returns:
        A `_WarningCapture` context manager that does not reset `__warningregistry__`.
    """
    return _WarningCapture(caught)

# Lines of the user's code remembered at most, before the memory is emptied
# and starts again. A program has as many as it has places that write an
# operation; the bound is for one that compiles code as it runs.
ORIGIN_MEMORY_LIMIT = 4096
# Shapes with their element types remembered at most, before that memory and
# the answers of `rules.plan` that were found through it are emptied.
SPEC_MEMORY_LIMIT = 8192
# The name a module's dictionary keeps Python's record of shown warnings under.
_REGISTRY_NAME = "__warningregistry__"
# What a line is said to be in when its dictionary of globals has no `__name__`.
_UNKNOWN_MODULE = "<unknown>"

# Hands out node numbers. Operands are always numbered below their consumer.
_numbers = itertools.count()

# A length that is not known until a mask is computed: how many elements the
# mask selects. This prototype stands it in, inside a shape, as an integer no
# array on this machine can have (2**40 elements of one byte are a terabyte):
# this floor plus the mask's node number. NumPy's own shape arithmetic then
# carries it through broadcasting, products and reductions, and two
# selections by the same mask have the same length. The package is to have a
# type of its own for it.
UNKNOWN_FLOOR = 2 ** 40
# Node numbers stay below this, so a stand-in is below the floor plus this.
# Twice a stand-in, which a reshape could produce, is not: it stands for nothing.
UNKNOWN_SPAN = 2 ** 32
# A length worked out from one that is not known, three times what a mask selects for one, has a stand-in of
# its own from here up, with its formula kept in `_formulas`. Those end below twice the floor, which is the least
# that NumPy's arithmetic on two stand-ins can give, so an integer that such arithmetic produced is never one.
DERIVED_FLOOR = UNKNOWN_FLOOR + UNKNOWN_SPAN
DERIVED_CEILING = 2 * UNKNOWN_FLOOR
# Formulas kept at most. When there are more, all are forgotten. A stand-in whose formula is gone is still a
# length equal to itself and to no other, since no integer is given out twice, and the rules go on treating it
# so; what is lost is what only its formula could prove, and such a call is made at once.
FORMULA_MEMORY_LIMIT = 4096
# What a length that is not known is written as, for a reader.
UNKNOWN_TEXT = "?"

# The package this module is in: "hotkernels.lazy" once it is in the package.
_PACKAGE = __name__.rpartition(".")[0]
# Two loggers, so that standard logging configuration chooses what is seen.
# A call the layer could not defer, which NumPy made at once: logged at INFO.
eager_log = logging.getLogger(f"{_PACKAGE}.eager")
# A graph computed early, by a write into a lazy array or because a value was
# needed without `gather()`: logged at DEBUG. So the package's logger at INFO
# shows the eager calls alone, and at DEBUG the cuts as well.
cut_log = logging.getLogger(f"{_PACKAGE}.cut")

# What can make the layer compute: the kinds of `Trigger`.
GATHER, AT_ONCE, WRITE, NEEDED, LIMIT, PENDING = "gather", "at once", "write", "needed", "limit", "pending"

# One line of the log: what happened, the call, the file's name and the line.
_FALLBACK_LINE = "%s: %s at %s:%d"
# The word a fallback of each kind starts its line with.
FALLBACK_WORDS = {AT_ONCE: "eager", WRITE: "write", NEEDED: "needed"}


class NotGathered(TypeError):
    """Raised when something needs the values of a strict lazy array and `gather()` was not called.

    A `TypeError`, because that is what Python raises when an object cannot
    be turned into the number or the array that was asked for.
    """


@dataclass(frozen=True, slots=True)
class Origin:
    """The line of the user's code that wrote an operation.

    With slots, so that the C core can make one for a line it has not met.
    """

    # File of the user's code.
    filename: str
    # Line in that file.
    lineno: int
    # Name of the module the line is in, which the warnings machinery reports.
    module: str
    # That module's `__warningregistry__`, where Python remembers which
    # warnings it has already shown for a line.
    registry: dict = field(compare=False, repr=False)


@dataclass(frozen=True)
class Trigger:
    """What made the layer compute."""

    # One of GATHER, AT_ONCE (a call outside the deferred set), WRITE (a write
    # into a lazy array), NEEDED (something needed values and `gather()` was
    # not called), LIMIT (too many nodes pending) and PENDING (nothing did: the
    # nodes are not computed).
    kind: str
    # The call as a reader would name it: "gather", "np.argmax", "x[index] = v".
    call: str


class Observer(Protocol):
    """Something that is told what the layer does: the recording mode of `record.py`."""

    def made(self, node: "Node", source: str) -> None:
        """Hear that a node was made.

        Args:
            node: The node, pending or a leaf.
            source: For a leaf, what made the array: "array", "np.zeros", "np.argmax".
        """

    def computing(self, nodes: list["Node"]) -> None:
        """Hear which nodes are about to be computed, while they still have their operands.

        Args:
            nodes: The pending nodes one computation will compute.
        """

    def fell_back(self, kind: str, call: str, origin: "Origin") -> None:
        """Hear that the layer computed without being asked.

        Args:
            kind: AT_ONCE, WRITE or NEEDED.
            call: The call as a reader would name it.
            origin: The line of the user's code where it happened.
        """

    def computed(self, numbers: list[int], failed: set[int], roots: list[int], trigger: Trigger,
                 fusion: Any = None) -> None:
        """Hear that one computation is over.

        Args:
            numbers: Numbers of the nodes it computed or failed, in the order it took them.
            failed: The numbers among them whose computation raised.
            roots: Numbers of the nodes whose values were asked for.
            trigger: What made the layer compute.
            fusion: Plain-data summary of what the fusion planner planned and ran, or None when fusion was off.
        """


# The observer in effect, or None. One at a time; `record.py` sets it for the
# length of a `with` block.
observer: Observer | None = None
# Optional callback invoked after a new pending node is registered (and, for a write,
# after the target cell points to the new node so the old node's refcount is exact).
# `fuse.enable(async_dispatch=True)` sets this; None adds zero overhead when disabled.
on_deferred: Callable[["Node"], None] | None = None


@dataclass(eq=False, slots=True, weakref_slot=True)
class Node:
    """One operation of the graph, or an array that already exists."""

    # A count that rises with every node. Ascending order is a valid order of
    # evaluation, and it is the order the eager program would have run in.
    number: int
    # What `explain()` and error messages call the operation: "add", "matmul",
    # "getitem", or "array" for a leaf.
    name: str
    # The NumPy callable this node stands for. None once the node is computed
    # or has failed, and for a leaf.
    operation: Callable[..., Any] | None
    # Positional arguments of the call. A `Node` is an operand in the graph; an
    # `ndarray` is held by reference; a Python number, an index or an axis is
    # kept exactly as written, so NumPy applies its own rules to it.
    args: tuple
    # Keyword arguments of the call, none of them a `Node`.
    kwargs: dict
    # Shape of the result, known when the node is made. One length may be a
    # stand-in (`unknown_length`) until the node is computed: how many
    # elements a pending mask selects.
    shape: tuple[int, ...]
    # Element type of the result, known when the node is made.
    dtype: np.dtype
    # Where the user wrote the operation. None for a leaf.
    origin: Origin | None = None
    # The `np.errstate` in effect when the operation was written. None for a leaf.
    errstate: dict | None = None
    # The result: an `ndarray`, or a NumPy scalar where NumPy returns one.
    # Meaningful only when `operation` and `failure` are both None.
    value: Any = None
    # The exception computing this node raised, or inherited from an operand.
    failure: BaseException | None = None
    # For a deferred operation, its kind as `rules` names it: "elementwise",
    # "matmul", "reduction", "view" and the others there. For a leaf, AT_ONCE when it is the
    # result of a call made at once, and empty for an array from outside.
    kind: str = ""
    # True for an array that refuses to give its values without `gather()`:
    # one made by a strict stand-in, or computed from such an array.
    strict: bool = False
    # True when the memory of the value may be known outside the layer: an
    # `ndarray` the user handed in, one `gather()` handed out, one that a call
    # made at once may have kept a view of. A write into such memory has to
    # happen in that memory, at once; a write into any other can be deferred.
    exposed: bool = False
    # A number that stands for the shape and the element type together, as
    # `spec` gives it: two nodes with one number have the same shape and the
    # same `dtype` object. 0 while it has not been asked for, and for a shape
    # with a length that is not known. It is what `rules.plan` remembers its
    # answers by; nothing else reads it.
    spec: int = 0
    # Physical representation tag (`compressed.RepKind` integer value).
    # `0` (`RepKind.DENSE`) means `value` is an unwrapped `np.ndarray` or
    # `np.generic`; non-zero marks a `CompressedValue` or a pending hint.
    rep: int = 0
    # Thread identifier (`threading.get_ident()`) that created this pending node; 0 for leaves.
    thread_id: int = 0

    @property
    def pending(self) -> bool:
        """Whether the node still has to be computed."""
        return self.operation is not None

    @property
    def state(self) -> str:
        """One word for the node: "pending", "computed" or "failed"."""
        if self.failure is not None:
            return "failed"
        return "pending" if self.pending else "computed"


@dataclass(slots=True)
class Counts:
    """What the layer has done, for the tests and for a later report."""

    # Operations added to the graph.
    deferred: int = 0
    # Calls made at once and writes into lazy arrays, by the call's name.
    at_once: dict[str, int] = field(default_factory=dict)
    # Times values were needed without `gather()`, by what needed them.
    needed: dict[str, int] = field(default_factory=dict)

    def reset(self) -> None:
        """Start counting from nothing."""
        self.deferred = 0
        self.at_once = {}
        self.needed = {}
        SITES.clear()


# The one set of counters of the process.
COUNTS = Counts()

# Every node that has no value yet, held weakly: pending work that the program
# drops without gathering is forgotten, never computed. A set of weak
# references, each of which takes itself out of the set when its node dies.
# That is what `weakref.WeakSet` is; this one is kept by hand because both
# steps, adding a reference and dropping a dead one, are then single calls
# into C, and a node is made and dropped once per operation of the program.
_pending: set[weakref.ref] = set()
# The same set under a name other modules may read the length of, which is
# what `pending_count()` returns: the check against PENDING_LIMIT is made for
# every node, and this spares it a call.
NOT_COMPUTED = _pending
# Called with the reference of a node that has died.
_forget = _pending.discard
# The C core's `release_pending`, while the core is in use: see `release_pending` below.
release: Callable[[], bool] | None = None
# Bound by `evaluate.py` to `evaluate.compute_pending` to avoid a circular import.
flush_pending: Callable[[Trigger], None] | None = None
# Bound by `array.py` when `_core` is active so C counters stay synchronized.
sync_watermark_bytes: Callable[[int, int, int], None] | None = None
# Bound by `array.py` when `_core` is active so Python byte deltas update C's combined counters.
add_watermark_bytes: Callable[[int, int], tuple[int, int]] | None = None
# Bound by `array.py` when `_core` is active so C mirrors `_flush_armed`.
set_flush_armed: Callable[[bool], None] | None = None
# Optional callback registered by `fuse.py` returning
# `(extra_base_refs, extra_views, extra_boundary_bytes, skip_boundary_nodes)`
# so `pending_memory_audit()` sees true unheld refcounts, eager outputs, and
# already-committed async writes.
async_audit_hook: Callable[[], tuple[dict[int, int], dict[int, set[int]], int, set[int]]] | None = None

# Approximate pending byte counters (plain ints only: zero object retention).
_approx_leaf_bytes = 0
_approx_boundary_bytes = 0
# Next approximate byte total at which `maybe_flush_watermark` may re-audit.
_audit_cooldown_bytes = 0
# Set when a watermark check decides to flush; cleared and executed on the next
# lazy entry so the current statement's RHS is no longer on CPython's stack.
_flush_armed = False
# Re-entrancy guard: thread IDs currently inside a watermark flush (guarded by `LOCK`).
_in_watermark_flush: set[int] = set()
# Lifetime counters for `watermark_stats()`.
_watermark_flushes = 0
_watermark_audits = 0


def _count_ref(obj: Any) -> int:
    """Return `sys.getrefcount(obj)` through one fixed call shape for calibration."""
    return sys.getrefcount(obj)


def _calibrate_dict_alone() -> int:
    """Measure `_count_ref(d[k])` for an object held only as a dict value."""
    sample = {0: object()}
    return _count_ref(sample[0])


# Expected refcount of an object held only in a local dict when passed via `d[k]`.
_DICT_ALONE = _calibrate_dict_alone()

# Whether each file seen on the stack is the layer's own code or NumPy's, by
# the name its code objects carry. A name that is not a path (`<stdin>`) is
# judged against the working directory the first time it is seen.
_internal_files: dict[str, bool] = {}
# The lines of the user's code found so far, by the identity of the code
# object and the offset of the instruction running in it. An entry holds the
# code object, so that the identity stays its own; the line; and the line's
# registry of warnings and module name again, which are compared on every
# use. `_core.c` reads an entry in this order.
_origins: dict[tuple[int, int], tuple[CodeType, "Origin", dict, str]] = {}
# The error settings last seen and the dictionary `np.geterr()` gave for them.
_last_errstate: tuple[Any, dict] = (None, {})
# The number of each shape and element type met so far, by the shape and the
# identity of the `dtype` object. An entry holds the `dtype`, so that the
# identity stays its own.
_specs: dict[tuple[tuple[int, ...], int], tuple[int, np.dtype]] = {}
# Hands out those numbers, from 1. One is never given twice, so a number a
# node still carries after the memory was emptied can match no later entry.
_spec_numbers = itertools.count(1)
# Called when the memory of shapes is emptied: `rules` empties its own, whose
# entries were found by the numbers that are now forgotten.
spec_memory_emptied: list[Callable[[], None]] = []


# The fallbacks already logged, as (kind, call, file, line): each line of the
# user's code is reported once, however often it runs.
_logged: set[tuple[str, str, str, int]] = set()
# How often the layer computed without being asked, by (kind, call, file,
# line): every occurrence, for `report.lazy_report`.
SITES: dict[tuple[str, str, str, int], int] = {}


def fallback(kind: str, call: str) -> None:
    """Count one time the layer computed without being asked, and log it once per line of the user's code.

    Args:
        kind: AT_ONCE, WRITE or NEEDED.
        call: The call as a reader would name it: "np.argmax", "x[index] = v", "float()".
    """
    counts = COUNTS.needed if kind == NEEDED else COUNTS.at_once
    counts[call] = counts.get(call, 0) + 1
    origin = caller()
    site = (kind, call, origin.filename, origin.lineno)
    SITES[site] = SITES.get(site, 0) + 1
    if observer is not None:
        observer.fell_back(kind, call, origin)
    logger, level = (eager_log, logging.INFO) if kind == AT_ONCE else (cut_log, logging.DEBUG)
    if logger.isEnabledFor(level) and site not in _logged:
        _logged.add(site)
        logger.log(level, _FALLBACK_LINE, FALLBACK_WORDS[kind], call, os.path.basename(origin.filename), origin.lineno)


def leaf(value: Any, source: str = "array", kind: str = "", strict: bool = False, exposed: bool = False,
         origin: "Origin | None" = None, rep: int = 0) -> Node:
    """Make a node for an array or NumPy scalar that already exists.

    Args:
        value: An `ndarray`, a NumPy scalar, or a `CompressedValue`. It is held by reference, not copied.
        source: What made the array, for an observer: "array" for one that
            came from outside, or the call's name, such as "np.zeros".
        kind: AT_ONCE for the result of a call made at once; empty otherwise.
        strict: Whether the array refuses to give its values without `gather()`.
        exposed: Whether the array's memory may be known outside the layer.
        origin: The line that wrote the operation, for a view that was taken at once; None otherwise.
        rep: Physical representation tag (`compressed.RepKind`), `0` for dense.

    Returns:
        A computed node with that value.
    """
    node = Node(next(_numbers), "array", None, (), {}, value.shape, value.dtype, origin, None, value, None, kind, strict,
                exposed, 0, int(rep), 0)
    if observer is not None:
        observer.made(node, source)
    return node


def notify_deferred(node: Node) -> None:
    """Invoke the registered `on_deferred` callback for a newly created pending node.

    Args:
        node: The pending node that was just registered (and attached to its cell for writes).
    """
    callback = on_deferred
    if callback is not None:
        callback(node)


def deferred(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict,
             shape: tuple[int, ...], dtype: np.dtype, kind: str, strict: bool = False,
             origin: "Origin | None" = None, spec: int = 0, frame: FrameType | None = None,
             rep: int = 0) -> Node:
    """Make a pending node and add it to the pending list.

    Args:
        operation: The NumPy callable to make later.
        name: What to call it in `explain()` and in messages.
        args: Its positional arguments, with `Node`s for operands in the graph.
        kwargs: Its keyword arguments.
        shape: Shape of the result.
        dtype: Element type of the result.
        kind: The kind of deferred operation, as `rules` names it.
        strict: Whether the array refuses to give its values without `gather()`.
        origin: The line that wrote the operation, when it is not the line
            running now: a view is made again, after a write, for the line
            that first made it. None for the caller's line.
        spec: The number of the shape and element type, when the caller has
            it already; 0 leaves it to be worked out if it is ever asked for.
        frame: A frame to look for the caller's line from: the one that
            called into the layer, when the caller has it at hand. Every
            frame between it and this one is the layer's own, so the line
            found is the same and fewer frames are walked. None to look from here.

    Returns:
        The node. It remembers the line and the `np.errstate` in effect.
    """
    remembered = _last_errstate
    node = Node(next(_numbers), name, operation, args, kwargs, shape, dtype,
                origin or caller(frame or sys._getframe(1)),
                remembered[1] if remembered[0] is _error_settings.get() else errstate(),
                None, None, kind, strict, False, spec, int(rep), threading.get_ident())
    _pending.add(weakref.ref(node, _forget))
    COUNTS.deferred += 1
    if MEMORY_WATERMARK > 0:
        note_pending_bytes(node)
    if observer is not None:
        observer.made(node, name)
    if kind != "write" and on_deferred is not None:
        on_deferred(node)
    return node


def unknown_length(mask: Node) -> int:
    """Return the stand-in for the number of elements a pending mask selects.

    The same stand-in serves for how many elements of any node are not zero
    (`np.flatnonzero(a)`), which for a mask is the number it selects.

    Args:
        mask: The node of a boolean array, or of any array whose elements that are not zero are counted.

    Returns:
        An integer at or above UNKNOWN_FLOOR: the same one each time for the
        same node, and a different one for every other node.
    """
    return UNKNOWN_FLOOR + mask.number


def is_known(shape: tuple[int, ...]) -> bool:
    """Say whether every length of a shape is known.

    Args:
        shape: A node's shape.

    Returns:
        False when a length is a stand-in for one that depends on values.
    """
    for length in shape:
        if length >= UNKNOWN_FLOOR:
            return False
    return True


def is_issued(length: int) -> bool:
    """Say whether an integer is a stand-in that `unknown_length` or `derived_length` gave.

    Args:
        length: A length at or above UNKNOWN_FLOOR.

    Returns:
        False for an integer that arithmetic on a stand-in produced, which stands for nothing.
    """
    return UNKNOWN_FLOOR <= length < _derived_given[0]


# One more than the last stand-in `derived_length` gave, in a list so that it is changed in place. It only
# grows, so no integer stands for two formulas in turn.
_derived_given = [DERIVED_FLOOR]
# The formula of each stand-in `derived_length` gave, and the stand-in of each formula. A formula is whatever
# `sizes.py` hands in: a size of the shaperules package, which this module does not read, only compares and hashes.
_formulas: dict[int, Any] = {}
_derived: dict[Any, int] = {}


def derived_length(formula: Any) -> int | None:
    """Return the stand-in for a length that is a formula over lengths that are not known.

    Args:
        formula: The formula, in a form that is equal and hashes alike for equal formulas.

    Returns:
        An integer from DERIVED_FLOOR up: the same one each time for the same
        formula while it is remembered, and a different one for every other.
        None when the stand-ins have run out, which a process does not reach.
    """
    found = _derived.get(formula)
    if found is None:
        if len(_formulas) >= FORMULA_MEMORY_LIMIT:
            _formulas.clear()
            _derived.clear()
        found = _derived_given[0]
        if found >= DERIVED_CEILING:
            return None
        _derived_given[0] = found + 1
        _formulas[found] = formula
        _derived[formula] = found
    return found


def formula_of(length: int) -> Any | None:
    """Return the formula a stand-in of `derived_length` stands for.

    Args:
        length: A length at or above DERIVED_FLOOR.

    Returns:
        The formula, or None when the integer is no such stand-in or its formula was forgotten.
    """
    return _formulas.get(length)


def shown(shape: tuple[int, ...]) -> tuple[int | None, ...]:
    """Return a shape as it is shown and recorded.

    Args:
        shape: A node's shape.

    Returns:
        The same lengths, with None for each that is not known.
    """
    return tuple(length if length < UNKNOWN_FLOOR else None for length in shape)


def shape_text(shape: tuple[int, ...]) -> str:
    """Write a shape for a reader.

    Args:
        shape: A node's shape.

    Returns:
        The shape as Python writes a tuple, with `?` for a length that is not known: "(?, 2)".
    """
    lengths = [UNKNOWN_TEXT if length is None else str(length) for length in shown(shape)]
    return f"({lengths[0]},)" if len(lengths) == 1 else f"({', '.join(lengths)})"


def errstate() -> dict:
    """Return the `np.errstate` in effect, as `np.geterr()` plus `np.geterrcall()`.

    Returns:
        An `_ErrState` dictionary shared by every node written under the same
        settings (must not be mutated). NumPy replaces its record of the
        settings whenever `np.seterr`, `np.seterrcall`, or `np.errstate`
        changes them, so the cached object stays valid for as long as that
        record is in effect.
    """
    global _last_errstate
    settings = _error_settings.get()
    seen, found = _last_errstate
    if seen is not settings:
        modes = np.geterr()
        call = np.geterrcall() if any(mode in _ERR_CALL_MODES for mode in modes.values()) else None
        found = _ErrState(modes, call)
        # Never cache callback-bearing settings globally so user closures and captured arrays can be freed.
        if call is None:
            _last_errstate = (settings, found)
    return found


def spec(node: Node) -> int:
    """Return the number that stands for a node's shape and element type, working it out the first time.

    Args:
        node: Any node.

    Returns:
        The same number for every node of that shape whose element type is
        that `dtype` object, and for no other. 0 when a length of the shape
        is not known: such a node has no number until it is computed.
    """
    found = node.spec
    if not found:
        found = node.spec = spec_of(node.shape, node.dtype)
    return found


def spec_of(shape: tuple[int, ...], dtype: np.dtype) -> int:
    """Return the number that stands for a shape and an element type.

    Args:
        shape: A shape.
        dtype: An element type. It is told from others by which object it
            is, not by what it equals: two `dtype` objects that compare
            equal can still differ, in metadata for one, and NumPy's answers
            may carry the difference.

    Returns:
        The number, or 0 when a length of the shape is not known.
    """
    key = (shape, id(dtype))
    found = _specs.get(key)
    if found is not None:
        return found[0]
    if not is_known(shape):
        return 0
    if len(_specs) >= SPEC_MEMORY_LIMIT:
        _specs.clear()
        for emptied in spec_memory_emptied:
            emptied()
    number = next(_spec_numbers)
    _specs[key] = (number, dtype)
    return number


def caller(frame: FrameType | None = None) -> Origin:
    """Find the line of the user's code that is running.

    Args:
        frame: Where to start looking; None for the frame that called this function.

    Returns:
        The innermost frame, from there outwards, that belongs neither to
        this layer nor to NumPy: `np.sum(x)` reaches the layer through
        NumPy's own Python. A line that was found before is returned as the
        same object.
    """
    if frame is None:
        frame = sys._getframe(1)
    # Only a frame of the user's code is ever remembered, so one that is found here is the answer
    # without a look at its file: the case of an operator, which the user's line calls directly.
    origin = _remembered(frame)
    if origin is not None:
        return origin
    walked = frame
    while True:
        filename = walked.f_code.co_filename
        internal = _internal_files.get(filename)
        if internal is None:
            internal = _internal_files[filename] = is_internal(filename)
        if not internal:
            break
        outer = walked.f_back
        if outer is None:
            break
        walked = outer
    if walked is not frame:
        origin = _remembered(walked)
        if origin is not None:
            return origin
    code, names = walked.f_code, walked.f_globals
    origin = Origin(code.co_filename, walked.f_lineno, names.get("__name__", _UNKNOWN_MODULE),
                    names.setdefault(_REGISTRY_NAME, {}))
    if not internal:
        # A stack that is the layer's and NumPy's all the way up ends at a frame that is not the user's: not remembered.
        if len(_origins) >= ORIGIN_MEMORY_LIMIT:
            _origins.clear()
        _origins[(id(code), walked.f_lasti)] = (code, origin, origin.registry, origin.module)
    return origin


def _remembered(frame: FrameType) -> Origin | None:
    """Return the line a frame is at, if it was found before and still describes the frame.

    Args:
        frame: Any frame.

    Returns:
        The `Origin` made for the same instruction of the same code object,
        which fixes the file and the line. The module's name and its
        registry of warnings are looked up again, since a program may
        replace either, and the same code may run under other globals. None
        when nothing is remembered or one of them differs.
    """
    found = _origins.get((id(frame.f_code), frame.f_lasti))
    if found is not None:
        names = frame.f_globals
        if names.get(_REGISTRY_NAME) is found[2] and names.get("__name__", _UNKNOWN_MODULE) == found[3]:
            return found[1]
    return None


def is_internal(filename: str) -> bool:
    """Say whether a file is the layer's own code or NumPy's.

    Args:
        filename: A code object's file name.

    Returns:
        True for a module directly in this directory and for any file of NumPy.
    """
    path = os.path.abspath(filename)
    return os.path.dirname(path) == _LAYER_DIRECTORY or path.startswith(_NUMPY_DIRECTORY)


def pending_count() -> int:
    """Return how many nodes are waiting to be computed."""
    return len(_pending)


def _pending_nodes_locked(thread_id: int | None) -> list[Node]:
    """Collect pending nodes while `LOCK` is held.

    Args:
        thread_id: Optional thread filter (`None` for all pending nodes).

    Returns:
        Pending nodes sorted by descending `node.number`.
    """
    if not _pending:
        # Nothing to copy, and the table of a set that was large goes back.
        release_pending()
        return []
    # `list()` copies the set in one step, so a node that dies or is made
    # while the copy is read changes nothing here.
    alive = (reference() for reference in list(_pending))
    if thread_id is None:
        return sorted((node for node in alive if node is not None and node.pending),
                      key=lambda node: node.number, reverse=True)
    return sorted(
        (node for node in alive
         if node is not None and node.pending and getattr(node, "thread_id", 0) in (0, thread_id)),
        key=lambda node: node.number,
        reverse=True,
    )


def pending_nodes(thread_id: int | None = None) -> list[Node]:
    """Return the nodes waiting to be computed, the newest first.

    Args:
        thread_id: When given, return only pending nodes created by that thread
            (or nodes with `thread_id == 0`). When None, return all pending nodes.

    Returns:
        A list in descending number, so that `pop()` yields them in the order
        they were written.
    """
    with LOCK:
        return _pending_nodes_locked(thread_id)


def release_pending() -> None:
    """Give back the memory of the pending set once nothing is pending.

    A set keeps the table of its largest moment: taking references out
    never shrinks it, and reading the set walks the whole table. After one
    graph of 44,000 nodes, each later look at what is pending, which every
    write made at once begins with, walked a table of 131,072 places to
    find nothing: 28 µs a write, and a program of small arrays that took
    3.1 ms took 8.8 ms. `clear()` on the empty set lets the table go, and
    the set stays the same object, which the C core holds.

    Only the C core does it (`release`). Finding the set empty and clearing
    it have to be one step: a node another thread writes between the two
    would be taken out of the set, and a write made after it would not
    compute it first. In Python they are two steps, so without the core the
    table is kept, and an empty set is still answered without a walk.
    """
    with LOCK:
        if release is not None:
            release()
        if not _pending:
            reset_pending_bytes()


def is_boundary_operation(operation: Any, kind: str) -> bool:
    """Return whether a deferred operation acts as a watermark boundary.

    Args:
        operation: The node's callable.
        kind: The node's rule kind (e.g. "write", "view", "elementwise").

    Returns:
        True for writes and for non-view operations outside `_FUSABLE_OPERATIONS`.
    """
    if kind == _WRITE_KIND:
        return True
    if kind == _VIEW_KIND or kind == _STACK_KIND:
        return False
    return operation not in _FUSABLE_OPERATIONS


def _shape_nbytes(shape: tuple[int, ...], dtype: np.dtype, rep: int = 0) -> int:
    """Estimate the output buffer size in bytes for a node with a known shape.

    Args:
        shape: Result shape, possibly containing unknown-length stand-ins.
        dtype: Element type of the result.
        rep: Physical representation tag (`compressed.RepKind`).

    Returns:
        Estimated physical size in bytes, or 0 when the shape contains an unknown length.
    """
    if rep == RepKind.BITMASK:
        elements = 1
        for length in shape:
            if length >= UNKNOWN_FLOOR:
                return 0
            elements *= length
        return (elements + 7) // 8
    size = dtype.itemsize
    for length in shape:
        if length >= UNKNOWN_FLOOR:
            return 0
        size *= length
    return size


def _array_base_nbytes(value: np.ndarray) -> int:
    """Return the backing allocation size of an `ndarray` or a view of one.

    Args:
        value: An `ndarray` operand.

    Returns:
        `nbytes` of `value.base` when `value` is a view of another `ndarray`,
        otherwise `value.nbytes`.
    """
    base = value.base
    return base.nbytes if isinstance(base, np.ndarray) else value.nbytes


def note_pending_bytes(node: Node) -> None:
    """Add a newly created pending node's approximate pinned and boundary bytes.

    Only plain integers are updated; no references to nodes or arrays are kept.

    Args:
        node: A pending node created on the Python path.
    """
    global _approx_leaf_bytes, _approx_boundary_bytes
    leaf_add = 0
    for arg in node.args:
        if type(arg) is Node and arg.operation is None:
            value = arg.value
            if isinstance(value, np.ndarray) and value.nbytes >= WATERMARK_MIN_BYTES:
                leaf_add += _array_base_nbytes(value)
            elif is_compressed(value) and value.physical_nbytes >= WATERMARK_MIN_BYTES:
                leaf_add += value.physical_nbytes
        elif isinstance(arg, np.ndarray) and arg.nbytes >= WATERMARK_MIN_BYTES:
            leaf_add += _array_base_nbytes(arg)
    boundary_add = 0
    if is_boundary_operation(node.operation, node.kind):
        out_bytes = _shape_nbytes(node.shape, node.dtype, node.rep)
        if out_bytes >= WATERMARK_MIN_BYTES:
            boundary_add = out_bytes
    if not leaf_add and not boundary_add:
        return
    adder = add_watermark_bytes
    if adder is not None:
        _approx_leaf_bytes, _approx_boundary_bytes = adder(leaf_add, boundary_add)
    else:
        if leaf_add:
            _approx_leaf_bytes += leaf_add
        if boundary_add:
            _approx_boundary_bytes += boundary_add


def note_extra_boundary_bytes(nbytes: int) -> None:
    """Add eagerly allocated output bytes (such as async `Result.ARRAY` buffers) to boundary counters.

    Args:
        nbytes: Size in bytes of the eagerly allocated output buffer.
    """
    global _approx_leaf_bytes, _approx_boundary_bytes
    if nbytes < WATERMARK_MIN_BYTES:
        return
    adder = add_watermark_bytes
    if adder is not None:
        _approx_leaf_bytes, _approx_boundary_bytes = adder(0, nbytes)
    else:
        _approx_boundary_bytes += nbytes


def reset_pending_bytes() -> None:
    """Clear approximate watermark byte counters and armed flag in Python and C."""
    global _approx_leaf_bytes, _approx_boundary_bytes, _audit_cooldown_bytes, _flush_armed
    _approx_leaf_bytes = 0
    _approx_boundary_bytes = 0
    _audit_cooldown_bytes = 0
    _flush_armed = False
    arm = set_flush_armed
    if arm is not None:
        arm(False)
    sync = sync_watermark_bytes
    if sync is not None:
        sync(0, 0, 0)


def run_armed_flush() -> bool:
    """Execute a previously armed watermark flush at a clean statement boundary.

    Running on the next lazy entry (after the triggering statement has returned)
    ensures CPython's bytecode stack holds no spare reference to the RHS, so
    `fuse.held_among()` still fuses the RHS directly into the write.

    Returns:
        True when a watermark flush ran, False otherwise.
    """
    global _flush_armed, _watermark_flushes
    if not _flush_armed or flush_pending is None:
        return False
    tid = threading.get_ident()
    with LOCK:
        if not _flush_armed or tid in _in_watermark_flush or flush_pending is None:
            return False
        _flush_armed = False
        arm = set_flush_armed
        if arm is not None:
            arm(False)
        if len(_pending) < 2:
            if not _pending:
                reset_pending_bytes()
            return False
        try:
            _in_watermark_flush.add(tid)
            flush_pending(Trigger(LIMIT, WATERMARK_TRIGGER_CALL))
            _watermark_flushes += 1
            reset_pending_bytes()
            return True
        finally:
            _in_watermark_flush.discard(tid)


def pending_memory_audit() -> tuple[int, int, int]:
    """Audit live pending nodes to measure deduplicated pinned and boundary bytes.

    Acquires `LOCK` so concurrent evaluation on another thread cannot mutate
    pending nodes or array references mid-audit. All temporary references are
    local and released when this function returns.

    Returns:
        `(pinned_bytes, unheld_pinned_bytes, boundary_bytes)` across all live
        pending nodes, counting only arrays and boundary outputs at or above
        `WATERMARK_MIN_BYTES`.
    """
    with LOCK:
        return _pending_memory_audit_locked()


def _pending_memory_audit_locked() -> tuple[int, int, int]:
    """Run the pending memory audit while `LOCK` is held.

    Returns:
        `(pinned_bytes, unheld_pinned_bytes, boundary_bytes)` across all live
        pending nodes.
    """
    live = [node for ref in list(_pending) if (node := ref()) is not None and node.pending]
    audit_hook = async_audit_hook
    if audit_hook is not None:
        extra_refs, extra_views, extra_boundary, skip_boundary_nodes = audit_hook()
    else:
        extra_refs, extra_views, extra_boundary, skip_boundary_nodes = {}, {}, 0, set()

    # Deduplicate chained in-place writes so N updates to the same target count once.
    live_writes = {node.number: node for node in live if node.kind == _WRITE_KIND}
    write_readers: dict[int, int] = {}
    if live_writes:
        for node in live:
            for arg in node.args:
                if type(arg) is Node and arg.number in live_writes:
                    num = arg.number
                    write_readers[num] = write_readers.get(num, 0) + 1
    superseded_writes: set[int] = set()
    for node in live_writes.values():
        if node.args and type(node.args[0]) is Node:
            prev = node.args[0]
            pnum = prev.number
            if pnum in live_writes and write_readers.get(pnum, 0) == 1 and not prev.exposed:
                superseded_writes.add(pnum)
    # Drop write-tracking dicts holding `Node` objects before refcount checks below.
    live_writes = prev = None

    node_refs: dict[int, int] = {}
    leaf_map: dict[int, Node] = {}
    base_map: dict[int, np.ndarray] = {}
    base_bytes: dict[int, int] = {}
    base_node_ids: dict[int, set[int]] = {}
    base_direct_raw: dict[int, int] = {}
    base_view_ids: dict[int, set[int]] = {}
    node_value_refs: dict[int, int] = {}
    boundary_bytes = extra_boundary

    for node in live:
        if (node.number not in superseded_writes and node.number not in skip_boundary_nodes
                and is_boundary_operation(node.operation, node.kind)):
            out_bytes = _shape_nbytes(node.shape, node.dtype, node.rep)
            if out_bytes >= WATERMARK_MIN_BYTES:
                boundary_bytes += out_bytes
        for arg in node.args:
            if type(arg) is Node and arg.operation is None:
                number = arg.number
                node_refs[number] = node_refs.get(number, 0) + 1
                value = arg.value
                if type(value) is Bitmask:
                    backing = value.words
                    if backing.nbytes >= WATERMARK_MIN_BYTES:
                        leaf_map[number] = arg
                        base = backing.base if isinstance(backing.base, np.ndarray) else backing
                        bid = id(base)
                        if bid not in base_map:
                            base_map[bid] = base
                            base_bytes[bid] = base.nbytes
                        holders = base_node_ids.get(bid)
                        if holders is None:
                            base_node_ids[bid] = {number}
                        else:
                            holders.add(number)
                        if backing is base:
                            node_value_refs[bid] = node_value_refs.get(bid, 0) + 1
                        else:
                            views = base_view_ids.get(bid)
                            if views is None:
                                base_view_ids[bid] = {id(backing)}
                            else:
                                views.add(id(backing))
                elif isinstance(value, np.ndarray) and value.nbytes >= WATERMARK_MIN_BYTES:
                    leaf_map[number] = arg
                    base = value.base if isinstance(value.base, np.ndarray) else value
                    bid = id(base)
                    if bid not in base_map:
                        base_map[bid] = base
                        base_bytes[bid] = base.nbytes
                    holders = base_node_ids.get(bid)
                    if holders is None:
                        base_node_ids[bid] = {number}
                    else:
                        holders.add(number)
                    if value is base:
                        node_value_refs[bid] = node_value_refs.get(bid, 0) + 1
                    else:
                        views = base_view_ids.get(bid)
                        if views is None:
                            base_view_ids[bid] = {id(value)}
                        else:
                            views.add(id(value))
            elif isinstance(arg, np.ndarray) and arg.nbytes >= WATERMARK_MIN_BYTES:
                base = arg.base if isinstance(arg.base, np.ndarray) else arg
                bid = id(base)
                if bid not in base_map:
                    base_map[bid] = base
                    base_bytes[bid] = base.nbytes
                if arg is base:
                    base_direct_raw[bid] = base_direct_raw.get(bid, 0) + 1
                else:
                    views = base_view_ids.get(bid)
                    if views is None:
                        base_view_ids[bid] = {id(arg)}
                    else:
                        views.add(id(arg))

    # Drop loop locals so they do not inflate `_count_ref` below.
    node = arg = value = backing = base = None
    # Calibrate per audit so PEP 523 frame evaluators (e.g. `replay`) cannot skew `_DICT_ALONE`.
    dict_alone = _calibrate_dict_alone()
    pinned_bytes = 0
    unheld_bytes = 0
    for bid, nbytes in base_bytes.items():
        pinned_bytes += nbytes
        node_ids = base_node_ids.get(bid)
        unheld = True
        if node_ids:
            for number in node_ids:
                # A computed leaf node held only by `live` (once per arg slot) and `leaf_map`.
                if _count_ref(leaf_map[number]) > node_refs[number] + dict_alone:
                    unheld = False
                    break
        if unheld:
            merged_views = base_view_ids.get(bid)
            async_views = extra_views.get(bid)
            if merged_views and async_views:
                view_count = len(merged_views | async_views)
            elif async_views:
                view_count = len(async_views)
            elif merged_views:
                view_count = len(merged_views)
            else:
                view_count = 0
            expected = (
                node_value_refs.get(bid, 0)
                + base_direct_raw.get(bid, 0)
                + view_count
                + extra_refs.get(bid, 0)
                + dict_alone
            )
            if _count_ref(base_map[bid]) <= expected:
                unheld_bytes += nbytes

    return pinned_bytes, unheld_bytes, boundary_bytes


def maybe_flush_watermark(is_write: bool, is_boundary: bool) -> bool:
    """Audit live pending memory and flush pending nodes if the watermark policy triggers.

    Policy tiers (with `wm = MEMORY_WATERMARK`, `hard = WATERMARK_HARD_MULTIPLIER * wm`,
    and `reclaimable = unheld + boundary`):
    - Tier 1 (`is_write=True`): flush when `reclaimable >= wm`.
    - Tier 2 (`is_boundary=True, is_write=False`): flush when `reclaimable >= hard`.
    - Tier 3 (elementwise/view): flush when `unheld >= hard`, or when
      `len(_pending) >= WATERMARK_DEPTH_CUT` and `reclaimable >= hard`.

    Using `unheld` rather than `pinned` avoids flushing early when large
    user-held inputs remain pinned outside the graph regardless of a flush.

    Args:
        is_write: True when called immediately after a deferred write replaced `cell.node`.
        is_boundary: True when the triggering node is a write or non-fusable boundary.

    Returns:
        True when a watermark flush was armed for the next lazy entry, False otherwise.
    """
    global _approx_leaf_bytes, _approx_boundary_bytes, _audit_cooldown_bytes
    global _flush_armed, _watermark_audits
    wm = MEMORY_WATERMARK
    if wm <= 0 or _flush_armed or flush_pending is None:
        return False
    tid = threading.get_ident()
    with LOCK:
        if wm <= 0 or tid in _in_watermark_flush or _flush_armed or len(_pending) < 2 or flush_pending is None:
            return False
        _watermark_audits += 1
        _pinned, unheld, boundary = _pending_memory_audit_locked()
        reclaimable = unheld + boundary
        hard = WATERMARK_HARD_MULTIPLIER * wm
        should_flush = False
        if is_write:
            should_flush = reclaimable >= wm
        elif is_boundary:
            should_flush = reclaimable >= hard
        else:
            should_flush = unheld >= hard or (len(_pending) >= WATERMARK_DEPTH_CUT and reclaimable >= hard)

        if not should_flush:
            cooldown = reclaimable + max(wm // 2, WATERMARK_MIN_BYTES)
            _approx_leaf_bytes = unheld
            _approx_boundary_bytes = boundary
            _audit_cooldown_bytes = cooldown
            sync = sync_watermark_bytes
            if sync is not None:
                sync(unheld, boundary, cooldown)
            return False

        _flush_armed = True
        arm = set_flush_armed
        if arm is not None:
            arm(True)
        return True


def watermark_stats() -> dict[str, int]:
    """Return watermark flush and audit counters alongside current approximate bytes.

    Returns:
        Mapping with `flushes`, `audits`, `approx_leaf_bytes`,
        `approx_boundary_bytes`, and `watermark_bytes`.
    """
    adder = add_watermark_bytes
    if adder is not None:
        approx_leaf, approx_boundary = adder(0, 0)
    else:
        approx_leaf, approx_boundary = _approx_leaf_bytes, _approx_boundary_bytes
    return {
        "flushes": _watermark_flushes,
        "audits": _watermark_audits,
        "approx_leaf_bytes": approx_leaf,
        "approx_boundary_bytes": approx_boundary,
        "watermark_bytes": MEMORY_WATERMARK,
    }


def reset_watermark_stats() -> None:
    """Reset lifetime watermark flush and audit counters."""
    global _watermark_flushes, _watermark_audits
    _watermark_flushes = 0
    _watermark_audits = 0


def settle(node: Node) -> None:
    """Take a node off the pending list and drop its operands.

    Args:
        node: A node that has just been computed or has failed.
    """
    node.operation, node.args, node.kwargs = None, (), {}
    # A reference to a living node is equal to any other reference to it.
    _pending.discard(weakref.ref(node))


def _atfork_before() -> None:
    """Acquire evaluation, warning, and sibling locks in strict order before `fork()`."""
    LOCK.acquire()
    _WARN_HOOK_LOCK.acquire()
    for hook in _before_fork_hooks:
        hook()


def _atfork_parent() -> None:
    """Release sibling, warning, and evaluation locks in reverse order in the parent after `fork()`."""
    for hook in reversed(_after_fork_parent_hooks):
        hook()
    _WARN_HOOK_LOCK.release()
    LOCK.release()


def _atfork_child() -> None:
    """Reset inherited locks and dead-thread state in the child after `fork()`."""
    global LOCK, _WARN_HOOK_LOCK, _flush_armed, _ORIG_SHOWWARNMSG, _MAIN_THREAD_ID
    global _signal_guard_depth, _signal_defer_depth
    current_tid = threading.get_ident()
    _MAIN_THREAD_ID = current_tid
    # Restore any signal handler replaced by the parent's guard if the child is starting fresh.
    for sig, handler in list(_saved_signal_handlers.items()):
        if signal.getsignal(sig) is _deferred_signal_handler:
            signal.signal(sig, handler)
    _saved_signal_handlers.clear()
    _deferred_signals.clear()
    _signal_guard_depth = 0
    _signal_defer_depth = 0
    # Keep only any active warning capturer belonging to the surviving thread.
    surviving = _WARN_CAPTURERS.get(current_tid)
    _WARN_CAPTURERS.clear()
    if surviving:
        _WARN_CAPTURERS[current_tid] = surviving
    elif getattr(warnings, "_showwarnmsg", None) is _dispatch_warnmsg:
        if _ORIG_SHOWWARNMSG is not None:
            warnings._showwarnmsg = _ORIG_SHOWWARNMSG
            _ORIG_SHOWWARNMSG = None
    _WARN_HOOK_LOCK = threading.Lock()
    try:
        LOCK.release()
    except RuntimeError:
        LOCK = threading.RLock()
    _in_progress.clear()
    _in_watermark_flush.clear()
    _flush_armed = False
    arm = set_flush_armed
    if arm is not None:
        arm(False)
    if reset_core_after_fork is not None:
        reset_core_after_fork()
    for hook in _after_fork_hooks:
        hook()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_atfork_before,
        after_in_parent=_atfork_parent,
        after_in_child=_atfork_child,
    )
