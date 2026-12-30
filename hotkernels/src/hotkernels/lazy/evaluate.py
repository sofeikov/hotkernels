"""Computing nodes: one at a time, each with the NumPy call it stands for.

Left alone, this makes exactly the calls the eager program would have made,
on the same operands, in the order they were written, so the results are
NumPy's by construction. Two things are done differently from the letter
of the graph, and give the same values: a write, which is defined as a copy
of the array with the write made into it, is made into the array's own
memory when nothing will read what the array held before (`reusable`); and
a call element by element writes its result into the memory of an operand
that nothing else reads, as NumPy reuses a temporary's (`_lendable`).

Two things can be put in from outside, and both are empty unless something
sets them. `planner` is asked, before a computation starts, which of its
nodes one kernel call can compute together: `fuse.py` sets it, and a
computation it plans is held to the same results. `meter` is told how long
each call took, for the tools that measure a program.
"""
from __future__ import annotations

import operator
import sys
import threading
import time
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol

import numpy as np

from . import compressed, graph, rules, sizes
from .graph import Node, Trigger


class Plan(Protocol):
    """What a planner answers with: which nodes of one computation are computed together, and how."""

    # The numbers of the nodes that are computed inside a group and have no value of their own afterwards.
    inner: set[int]
    # The groups, by the number of the node each gives the value of.
    groups: dict[int, Any]

    def run(self, group: Any, node: Node, quiet: Any = None) -> bool:
        """Compute a group's node from what the group reads.

        Args:
            group: A value of `groups`.
            node: The pending node it is under.
            quiet: The active `_Quiet` context manager for warning/errstate handling during tail replay, or None.

        Returns:
            True when the node has its value and is settled. False when the
            group could not be computed that way; the node and the nodes
            inside the group are then computed one by one.
        """

    def members(self, group: Any) -> list[Node]:
        """Return the nodes inside a group, oldest first, without its own node."""


# Asked for a plan of each computation: called with the pending nodes about to be computed, newest first, it
# returns a `Plan`, or None to have every node computed by its own call. None unless `fuse.enable()` has set it.
planner: Callable[[list[Node]], Plan | None] | None = None
# Told what each call took: called with the node, after it has its value, and the nanoseconds. None unless a
# measuring tool has set it.
meter: Callable[[Node, int], None] | None = None
# Optional evaluator hook for nodes with a non-dense `rep` or non-dense operand.
# `fuse.enable()` sets this when bitpacked boolean masks are active.
compressed_eval: Callable[[Node, "_Quiet"], bool] | None = None
# The C core's way of computing one node whose call is plain, or None: `array.use_core` sets it. It does what
# `_compute_one` does for a node that is no write, has no keyword and reads values that are there, and says
# False, having done nothing, for any other.
compute_plain: Callable[[Node], bool] | None = None
# The C core's loop over the nodes of a computation, or None: `array.use_core` sets it. It takes the nodes in the
# order `compute` and `compute_pending` take them, notes a node inside a group, computes a plain one, and hands
# every other to the Python that takes one node. Not used while a meter times each call.
run_nodes: Callable[..., None] | None = None
# The C core's `_needed`, or None.
needed: Callable[[list[Node]], list[Node]] | None = None
# Whether `compute` and `compute_pending` install the 512-byte result-placement allocator (`hotkernels_lazy_align`)
# when NumPy's default allocator is active (issue 339). Default on Linux, where glibc's 16-byte chunk header puts
# consecutive MiB-multiple arrays +16 bytes apart mod 1 MiB; default off on macOS, where libmalloc already aligns
# allocations >= 4 KiB to at least 1,024 bytes (and >= 16 KiB to 16 KiB pages).
PLACE: bool = sys.platform == "linux"
# The C core's result-placement enter/leave pair, or None: `array.use_core` sets them.
place_enter: Callable[[], Any] | None = None
place_leave: Callable[[Any], None] | None = None
# Optional async-dispatch safety hooks registered by `fuse.set_async_dispatch(True)`;
# None when async dispatch is disabled so the synchronous path pays zero overhead.
before_write: Callable[[], None] | None = None
before_expose: Callable[[Any], None] | None = None
before_view_compute: Callable[[list[Node]], None] | None = None
has_async_reader: Callable[[np.ndarray], bool] | None = None


@dataclass
class Clock:
    """How much computing the layer has done, for the tools that measure a program."""

    # Computations that took at least one node, the nodes they took, and the most one of them took.
    computations: int = 0
    nodes: int = 0
    largest: int = 0
    # Nanoseconds spent inside `compute` and `compute_pending`: planning, the calls, and what an observer does.
    ns: int = 0
    # How many of the two functions are running, one inside another. Time is counted by the outermost.
    depth: int = 0

    def reset(self) -> None:
        """Start counting from nothing."""
        self.computations = self.nodes = self.largest = self.ns = 0

    def enter(self, nodes: int) -> int:
        """Note that a computation starts.

        Args:
            nodes: How many nodes it is about to take.

        Returns:
            The time it started, for `leave`.
        """
        started = time.perf_counter_ns()
        if nodes:
            self.computations += 1
            self.nodes += nodes
            self.largest = max(self.largest, nodes)
        self.depth += 1
        return started

    def leave(self, started: int) -> None:
        """Note that a computation is over.

        Args:
            started: What `enter` returned for it.
        """
        self.depth -= 1
        if not self.depth:
            self.ns += time.perf_counter_ns() - started


# The one clock of the process.
CLOCK = Clock()


@dataclass
class _Progress:
    """What one computation has done so far, for an observer. Numbers only: it must not keep a node alive."""

    # Numbers of the nodes taken so far, in the order they were taken.
    numbers: list[int] = field(default_factory=list)
    # The numbers among them that failed.
    failed: set[int] = field(default_factory=set)


# Physical representation tag for a dense `np.ndarray` or NumPy scalar.
_DENSE_REP = int(compressed.RepKind.DENSE)
# Error message raised when a callback or signal handler triggers a cyclic re-entrant gather.
_REENTRANT_ERROR = "cannot evaluate a lazy array while an operation it depends on is already being evaluated"
# In-place operator builtins keyed by node name, invoked directly without a Python closure frame.
_IN_PLACE_BUILTINS: dict[str, Callable[[Any, Any], Any]] = {
    "+=": operator.iadd,
    "-=": operator.isub,
    "*=": operator.imul,
    "/=": operator.itruediv,
    "//=": operator.ifloordiv,
    "%=": operator.imod,
    "**=": operator.ipow,
    "<<=": operator.ilshift,
    ">>=": operator.irshift,
    "&=": operator.iand,
    "^=": operator.ixor,
    "|=": operator.ior,
}


class _Quiet:
    """What the calls of one computation run under: their warnings caught, and NumPy's error settings as each wants.

    A node's call runs under the `np.errstate` (and `np.geterrcall()` handler)
    its operation was written under, and a warning NumPy issues in it would
    name a line of this file, so it is caught and issued again at the line
    that wrote the operation. Capturing uses `graph.capture_warnings()`, which
    inserts a thread-scoped filter entry without mutating
    `_warnings._filters_version` so Python's per-line deduplication registries
    stay intact and warnings on other threads are untouched.
    """

    __slots__ = ("_capture", "caught", "found", "outer", "_outer_call", "_active_call", "_errcall_changed", "active")

    def __enter__(self) -> "_Quiet":
        """Start thread-scoped warning capture, and note the error settings in effect."""
        # The warnings caught and not yet given a line.
        self.caught: list[warnings.WarningMessage] = []
        # The warnings waiting to be issued again: (warning, the line that wrote the operation).
        self.found: list[tuple[warnings.WarningMessage, graph.Origin]] = []
        # The error settings and callback before the computation, and the ones in effect now.
        # `self.active` starts as the cached `graph.errstate()` object so `_core.c`'s pointer
        # identity check matches nodes written under the same settings on the hot path.
        self.outer = np.geterr()
        self._outer_call = np.geterrcall()
        self._active_call = self._outer_call
        self._errcall_changed = False
        self.active = graph.errstate()
        self._capture = graph.capture_warnings(self.caught)
        self._capture.start()
        return self

    def under(self, errstate: dict | None) -> None:
        """Put NumPy's error settings and error callback as a node wants them.

        Args:
            errstate: The settings the node's operation was written under; None for a node that has none.
        """
        if errstate is None:
            return
        if errstate != self.active:
            if not dict.__eq__(errstate, self.active):
                np.seterr(**errstate)
            if any(mode in graph._ERR_CALL_MODES for mode in errstate.values()):
                want_call = getattr(errstate, "call", None)
                if want_call is not self._active_call:
                    np.seterrcall(want_call)
                    self._active_call = want_call
                    self._errcall_changed = True
        self.active = errstate

    def note(self, origin: graph.Origin) -> None:
        """Give the warnings just caught the line of the node whose call issued them.

        Args:
            origin: Where the user wrote that node's operation.
        """
        self.found.extend((warning, origin) for warning in self.caught)
        self.caught.clear()

    def issue(self) -> None:
        """Issue the warnings found so far again, each at its line, and go on catching.

        The user's own filters apply, so this is done with capture paused:
        a filter that makes a warning an error raises here, with the
        computation stopped at the node that warned, as it used to be.

        Raises:
            Warning: A warning the user's filters turn into an error.
        """
        found, self.found = self.found, []
        self._capture.pause()
        try:
            _reissue_all(found, suppressing_error=False)
        finally:
            self._capture.resume()

    def stop_and_restore(self) -> list[tuple[warnings.WarningMessage, graph.Origin]]:
        """Stop warning capture and restore NumPy's `errstate` and `errcall`.

        Does not reissue pending warnings yet so callers can finish all
        `finally:` teardown (`place_leave`, `_end`, `CLOCK.leave`) before any
        reissued warning can raise under `warnings.simplefilter("error")`.

        Returns:
            List of `(warning, origin)` pairs waiting to be reissued.
        """
        capture = getattr(self, "_capture", None)
        if capture is not None:
            capture.stop()
        outer = getattr(self, "outer", None)
        active = getattr(self, "active", None)
        if outer is not None and active is not None and not dict.__eq__(active, outer):
            np.seterr(**outer)
            self.active = outer
        if getattr(self, "_errcall_changed", False):
            np.seterrcall(self._outer_call)
            self._errcall_changed = False
        found = getattr(self, "found", None)
        if found:
            self.found = []
            return found
        return []

    def close(self, suppressing_error: bool = False) -> None:
        """Stop capturing, restore error settings and callback, and issue what was found.

        Safe to call from a `finally:` block even if `__enter__` was interrupted
        partway by `KeyboardInterrupt`.

        Args:
            suppressing_error: True when unwinding from an active exception, so a
                reissued warning turned into an error does not mask it.

        Raises:
            Warning: A warning the user's filters turn into an error, unless `suppressing_error` is True.
        """
        found = self.stop_and_restore()
        _reissue_all(found, suppressing_error=suppressing_error)

    def __exit__(self, kind: Any, error: Any, traceback: Any) -> None:
        """Stop capturing, restore error settings and callback, and issue what was found.

        Raises:
            Warning: A warning the user's filters turn into an error, unless the computation is already raising.
        """
        self.close(suppressing_error=error is not None)


def _reissue_all(found: list[tuple[warnings.WarningMessage, graph.Origin]],
                 suppressing_error: bool = False) -> None:
    """Reissue collected warnings at their originating lines after teardown completes.

    Args:
        found: `(warning, origin)` pairs returned by `_Quiet.stop_and_restore`.
        suppressing_error: When True, a warning escalated to an error is suppressed
            so it does not mask an already-active exception.

    Raises:
        Warning: A warning turned into an error by the user's filters, unless `suppressing_error` is True.
    """
    for warning, origin in found:
        try:
            _reissue(warning, origin)
        except Warning:
            if not suppressing_error:
                raise


def _propagate_failure(todo: list[Node]) -> None:
    """Fail remaining nodes in `todo` that depend on an already-failed operand.

    Settling doomed dependents drops their `.args` immediately so uncomputed
    sibling branches (such as the RHS of `a / 0 + 2 / 0`) are not kept alive
    in `graph._pending` through `LazyArray.gather`'s traceback frame.

    Args:
        todo: Remaining uncomputed nodes of a computation, newest first.
    """
    for pending in reversed(todo):
        if pending.pending:
            inherited = _inherited_failure(pending)
            if inherited is not None:
                _fail(pending, inherited)


def _raise_first_failure(roots: list[Node]) -> None:
    """Raise the failure of the first failed root in `roots`, if any.

    Args:
        roots: Root nodes to inspect.

    Raises:
        BaseException: `root.failure` for the first root that failed.
    """
    for root in roots:
        if root.failure is not None:
            raise root.failure


def _has_in_progress(todo: list[Node]) -> bool:
    """Return True when any node in `todo` is currently executing on this thread.

    Args:
        todo: Pending nodes to check against `graph._in_progress`.

    Returns:
        True if a cyclic re-entrant dependency exists.
    """
    active = graph._in_progress
    for node in todo:
        if node.number in active:
            return True
    return False


def _filter_in_progress(todo: list[Node]) -> list[Node]:
    """Drop nodes in `todo` that are in progress or depend on an in-progress node.

    Args:
        todo: Pending nodes sorted newest-first.

    Returns:
        Filtered pending nodes sorted newest-first.
    """
    blocked: set[int] = set(graph._in_progress)
    filtered: list[Node] = []
    for candidate in reversed(todo):
        if (candidate.number in blocked
                or any(type(arg) is Node and arg.number in blocked for arg in candidate.args)):
            blocked.add(candidate.number)
        else:
            filtered.append(candidate)
    filtered.reverse()
    return filtered


def _collect_skipped(todo: list[Node], plan: Plan | None) -> list[weakref.ref]:
    """Build weak references to nodes placed inside `plan.inner`.

    Args:
        todo: Pending nodes about to be computed.
        plan: Active fusion plan, or None.

    Returns:
        List of weakrefs to inner nodes, or an empty list when `plan` is None.
    """
    if plan is None:
        return []
    return [weakref.ref(item) for item in todo if item.number in plan.inner]


def _run_compute_loop(todo: list[Node], take: Callable[[Node], None], quiet: _Quiet) -> None:
    """Drain `todo` in evaluation order outside `compute()`'s `try:`/`with:` blocks.

    Keeping loops out of `try:`/`with:` avoids a CPython 3.13/3.14 bytecode
    compiler bug that can drop a loop-back `JUMP_BACKWARD` out of
    `co_exceptiontable`, bypassing `finally:` and `LOCK.__exit__` on signals.

    Args:
        todo: Pending nodes, newest first.
        take: Per-node evaluator returned by `_taker`.
        quiet: Active `_Quiet` warning/errstate handler.
    """
    while todo:
        # pop() drops the list's reference, so an intermediate is freed as
        # soon as its last consumer has been computed.
        node = todo.pop()
        if not node.pending:
            continue
        take(node)
        if quiet.found:
            quiet.issue()


def _run_pending_loop(todo: list[Node], skipped: list[weakref.ref],
                      take: Callable[[Node], None], quiet: _Quiet) -> None:
    """Drain `todo` and any surviving `skipped` inner nodes outside `compute_pending()`'s `try:`.

    Args:
        todo: Pending nodes, newest first.
        skipped: Weak references to inner nodes of planned groups.
        take: Per-node evaluator returned by `_pending_taker`.
        quiet: Active `_Quiet` warning/errstate handler.
    """
    while todo:
        node = todo.pop()
        if not node.pending:
            continue
        take(node)
        if quiet.found:
            quiet.issue()
    node = None  # The loop's last node must not be kept alive by this name while the skipped ones are looked at.
    pending_skipped = [alive for reference in skipped if (alive := reference()) is not None and alive.pending]
    pending_skipped.sort(key=lambda item: item.number)
    for node in pending_skipped:
        if node.pending:
            _compute_one(node, quiet)


def _ensure_deferred_signals() -> tuple[int, BaseException | None]:
    """Acquire a `graph.defer_signals()` token even if a signal is already pending.

    Kept out of `finally:` so `compute()` and `compute_pending()` have no loops
    inside `try:`/`finally:`/`with:`.

    Returns:
        `(sig_token, pending_sig)` where `pending_sig` is any signal exception
        caught while acquiring the deferral token.
    """
    pending_sig: BaseException | None = None
    while True:
        try:
            return graph.defer_signals(), pending_sig
        except BaseException as exc:
            pending_sig = exc


def _run_planned_members(members: list[Node], quiet: _Quiet) -> None:
    """Compute declined group members oldest-first outside `_planned()`'s `try:` block.

    Args:
        members: Group member nodes reversed (oldest at the end for `pop()`).
        quiet: Active `_Quiet` warning/errstate handler.
    """
    while members:
        member = members.pop()
        if member.pending:
            _measured(member, quiet)


def compute(roots: Iterable[Node], trigger: Trigger) -> None:
    """Compute some nodes and whatever they need.

    Args:
        roots: The nodes whose values are wanted.
        trigger: What asked for them, for an observer.

    Raises:
        RuntimeError: When a re-entrant evaluation depends on an operation
            already mid-execution on this thread.
        Exception: What computing a needed node raised, now or at an earlier attempt.
    """
    roots = list(roots)
    with graph.LOCK:
        todo = needed(roots) if needed is not None else _needed(roots)
        if not todo:
            # Nothing to compute: the commonest case by far, a value asked for of an array that has it.
            _raise_first_failure(roots)
            return
        if graph._in_progress and _has_in_progress(todo):
            todo.clear()
            raise RuntimeError(_REENTRANT_ERROR)
        started: int | None = None
        clock_depth = CLOCK.depth
        guard_depth = graph._signal_guard_depth
        progress = _begin(todo)
        root_numbers = _node_numbers(roots)
        plan: Plan | None = None
        placed: Any = False
        failed_out = False
        quiet: _Quiet | None = None
        sig_token = 0
        try:
            graph.enter_signal_guard()
            setup_token = graph.defer_signals()
            try:
                started = CLOCK.enter(len(todo))
                placed = place_enter() if PLACE and place_enter is not None else False
                quiet = _Quiet()
                quiet.__enter__()
            finally:
                graph.restore_signals(setup_token)
            if before_view_compute is not None:
                before_view_compute(todo)
            plan = planner(todo) if planner is not None else None
            if graph.observer is not None and plan is not None and hasattr(plan, "snapshot"):
                plan.snapshot(todo)
            has_unknown = plan is not None and getattr(plan, "has_unknown", False)
            known: dict[int, int] | None = {} if has_unknown else None
            names: dict[str, int] | None = {} if has_unknown else None
            take = _taker(plan, progress, quiet, todo, known, names)
            if run_nodes is not None and meter is None:
                run_nodes(todo, None if plan is None else plan.inner, None if plan is None else plan.groups, quiet,
                          progress.numbers, take, _failer(progress), False)
            _run_compute_loop(todo, take, quiet)
            sig_token = graph.defer_signals()
        except Exception:
            failed_out = True
            _propagate_failure(todo)
            raise
        except BaseException:
            failed_out = True
            raise
        finally:
            pending_sig: BaseException | None = None
            if not sig_token:
                sig_token, pending_sig = _ensure_deferred_signals()
            pending_warnings: list[tuple[warnings.WarningMessage, graph.Origin]] = []
            queued_signals: list[tuple[int, Any]] = []
            try:
                try:
                    if quiet is not None:
                        pending_warnings = quiet.stop_and_restore()
                finally:
                    try:
                        todo.clear()
                        if failed_out:
                            roots.clear()
                    finally:
                        try:
                            if placed is not False and place_leave is not None:
                                place_leave(placed)
                        finally:
                            try:
                                _end(progress, root_numbers, trigger, plan)
                                plan = None
                            finally:
                                if started is not None:
                                    CLOCK.leave(started)
                                elif CLOCK.depth > clock_depth:
                                    CLOCK.depth = clock_depth
            finally:
                queued_signals = graph.finish_signal_guard(sig_token, guard_depth)
            if pending_warnings:
                _reissue_all(pending_warnings, suppressing_error=failed_out or pending_sig is not None)
            if queued_signals and not failed_out and pending_sig is None:
                graph._replay_signal_pairs(queued_signals, sys._getframe(0))
            if pending_sig is not None and not failed_out:
                raise pending_sig
        _raise_first_failure(roots)


def _node_numbers(nodes: Iterable[Node]) -> list[int]:
    """Return `[node.number for node in nodes]` outside `with`/`try` blocks.

    Args:
        nodes: Iterable of nodes.

    Returns:
        List of node numbers.
    """
    return [node.number for node in nodes]


def compute_pending(trigger: Trigger) -> None:
    """Compute everything pending for the calling thread, in the order it was written.

    Only nodes created by the calling thread (and their transitive pending
    dependencies, even if created on another thread) are evaluated, so one
    thread's valid call never raises another thread's pending error. When
    entered re-entrantly from a callback or signal handler, nodes currently
    in progress (and their dependents) are skipped rather than re-run.

    Args:
        trigger: What made the layer compute, for an observer.

    Raises:
        Exception: What computing a node raised.
    """
    with graph.LOCK:
        thread_roots = graph.pending_nodes(thread_id=threading.get_ident())
        if not thread_roots:
            return
        todo = needed(thread_roots) if needed is not None else _needed(thread_roots)
        thread_roots.clear()
        if not todo:
            return
        if graph._in_progress:
            todo = _filter_in_progress(todo)
            if not todo:
                return
        started: int | None = None
        clock_depth = CLOCK.depth
        guard_depth = graph._signal_guard_depth
        progress = _begin(todo)
        plan: Plan | None = None
        skipped: list[weakref.ref] = []
        placed: Any = False
        failed_out = False
        quiet: _Quiet | None = None
        sig_token = 0
        try:
            graph.enter_signal_guard()
            setup_token = graph.defer_signals()
            try:
                started = CLOCK.enter(len(todo))
                placed = place_enter() if PLACE and place_enter is not None else False
                quiet = _Quiet()
                quiet.__enter__()
            finally:
                graph.restore_signals(setup_token)
            if before_view_compute is not None:
                before_view_compute(todo)
            plan = planner(todo) if planner is not None else None
            if graph.observer is not None and plan is not None and hasattr(plan, "snapshot"):
                plan.snapshot(todo)
            # The nodes a plan computes inside a group have no value afterwards. Nothing should hold one, or the
            # plan would not have put it inside; if something does, it is computed below, since after this
            # function nothing may be pending.
            skipped = _collect_skipped(todo, plan)
            has_unknown = plan is not None and getattr(plan, "has_unknown", False)
            known: dict[int, int] | None = {} if has_unknown else None
            names: dict[str, int] | None = {} if has_unknown else None
            take = _pending_taker(plan, progress, quiet, todo, skipped, known, names)
            if run_nodes is not None and meter is None:
                run_nodes(todo, None if plan is None else plan.inner, None if plan is None else plan.groups, quiet,
                          progress.numbers, take, _failer(progress), True)
            _run_pending_loop(todo, skipped, take, quiet)
            sig_token = graph.defer_signals()
        except Exception:
            failed_out = True
            _propagate_failure(todo)
            raise
        except BaseException:
            failed_out = True
            raise
        finally:
            pending_sig: BaseException | None = None
            if not sig_token:
                sig_token, pending_sig = _ensure_deferred_signals()
            pending_warnings: list[tuple[warnings.WarningMessage, graph.Origin]] = []
            queued_signals: list[tuple[int, Any]] = []
            try:
                try:
                    if quiet is not None:
                        pending_warnings = quiet.stop_and_restore()
                finally:
                    try:
                        todo.clear()
                        skipped.clear()
                    finally:
                        try:
                            if placed is not False and place_leave is not None:
                                place_leave(placed)
                        finally:
                            try:
                                _end(progress, [], trigger, plan)
                                plan = None
                            finally:
                                if started is not None:
                                    CLOCK.leave(started)
                                elif CLOCK.depth > clock_depth:
                                    CLOCK.depth = clock_depth
            finally:
                queued_signals = graph.finish_signal_guard(sig_token, guard_depth)
            if pending_warnings:
                _reissue_all(pending_warnings, suppressing_error=failed_out or pending_sig is not None)
            if queued_signals and not failed_out and pending_sig is None:
                graph._replay_signal_pairs(queued_signals, sys._getframe(0))
            if pending_sig is not None and not failed_out:
                raise pending_sig


def _learn_lengths(old_shape: tuple[int, ...], new_shape: tuple[int, ...],
                   known: dict[int, int], names: dict[str, int]) -> bool:
    """Record concrete lengths learned when a node whose shape had stand-ins is computed.

    Args:
        old_shape: The node's shape before it was computed, containing at least one stand-in.
        new_shape: The node's real concrete shape after it was computed.
        known: Stand-in integer -> concrete length learned so far during this computation.
        names: Mask stand-in name (such as `"k12"`) -> concrete length learned so far.

    Returns:
        True when at least one new stand-in length was learned.
    """
    if len(old_shape) != len(new_shape):
        return False
    learned = False
    for old_len, new_len in zip(old_shape, new_shape):
        if old_len >= graph.UNKNOWN_FLOOR and graph.is_issued(old_len) and old_len not in known:
            known[old_len] = new_len
            if old_len < graph.DERIVED_FLOOR:
                names[f"{sizes.MASK_NAME}{old_len - graph.UNKNOWN_FLOOR}"] = new_len
            learned = True
    return learned


def _resolve_pending(todo: list[Node], known: dict[int, int], names: dict[str, int]) -> bool:
    """Substitute newly-known stand-in lengths into the shapes of remaining pending nodes.

    Kept as its own function so its loop variable holds no reference to any node in `todo`
    when the planner counts references afterwards (`fuse.held_among`).

    Args:
        todo: Remaining pending nodes of this computation.
        known: Stand-in integer -> concrete length learned so far.
        names: Mask stand-in name -> concrete length learned so far.

    Returns:
        True when at least one pending node's shape transitioned from unknown to fully known.
    """
    became_known = False
    for pending in todo:
        shape = pending.shape
        if graph.is_known(shape):
            continue
        resolved = sizes.resolve_shape(shape, known, names)
        if resolved is not None:
            pending.shape = resolved
            if graph.is_known(resolved):
                became_known = True
    return became_known


def _after_step(node: Node, old_shape: tuple[int, ...], plan: Any, todo: list[Node],
                known: dict[int, int], names: dict[str, int],
                skipped: list[weakref.ref] | None = None) -> None:
    """Resolve downstream unknown shapes and replan remaining nodes after a selection is computed.

    Args:
        node: The node that just finished computing.
        old_shape: Its shape before it was computed.
        plan: The active computation plan, supporting `replan(todo, record=...)`.
        todo: Remaining pending nodes of this computation, newest first.
        known: Stand-in integer -> concrete length learned so far.
        names: Mask stand-in name -> concrete length learned so far.
        skipped: In `compute_pending`, weak references to inner nodes; gains newly planned ones.
    """
    if graph.is_known(old_shape) or node.pending or node.failure is not None:
        return
    if not _learn_lengths(old_shape, node.shape, known, names):
        return
    if not _resolve_pending(todo, known, names):
        return
    added = plan.replan(todo, record=graph.observer is not None)
    if skipped is not None and added:
        skipped.extend(weakref.ref(pending) for pending in todo if pending.number in added)


def _taker(plan: Plan | None, progress: _Progress, quiet: _Quiet, todo: list[Node],
           known: dict[int, int] | None, names: dict[str, int] | None) -> Callable[[Node], None]:
    """Build what takes one node of `compute`'s loop, for the C core's loop and Python's loop alike.

    Args:
        plan: The computation's plan, or None.
        progress: The computation's record.
        quiet: What the computation's calls run under.
        todo: Remaining pending nodes of this computation, newest first.
        known: Stand-in integer -> concrete length learned so far, or None when no shapes are unknown.
        names: Mask stand-in name -> concrete length learned so far, or None when no shapes are unknown.

    Returns:
        A function of the node that does what one turn of the loop does but for the look at warnings found.
    """
    def take(node: Node) -> None:
        """Take one node: the plan's way if it has one, by its own call otherwise."""
        old_shape = node.shape if known is not None else None
        if plan is None or not _planned(plan, node, progress, quiet):
            _step(node, progress, quiet)
        if old_shape is not None and todo and plan is not None and plan.has_unknown:
            _after_step(node, old_shape, plan, todo, known, names)
    return take


def _pending_taker(plan: Plan | None, progress: _Progress, quiet: _Quiet, todo: list[Node],
                   skipped: list[weakref.ref], known: dict[int, int] | None,
                   names: dict[str, int] | None) -> Callable[[Node], None]:
    """Build what takes one node of `compute_pending`'s loop, for the C core's loop and Python's loop alike.

    Args:
        plan: The computation's plan, or None.
        progress: The computation's record.
        quiet: What the computation's calls run under.
        todo: Remaining pending nodes of this computation, newest first.
        skipped: Weak references to inner nodes of this computation; gains newly planned ones.
        known: Stand-in integer -> concrete length learned so far, or None when no shapes are unknown.
        names: Mask stand-in name -> concrete length learned so far, or None when no shapes are unknown.

    Returns:
        A function of the node that does what one turn of that loop does but for the look at warnings found.
    """
    def take(node: Node) -> None:
        """Take one node that is still pending: failed with its operand, the plan's way, or by its own call."""
        inherited = _inherited_failure(node)
        if inherited is not None:
            _fail(node, inherited)
            progress.numbers.append(node.number)
            progress.failed.add(node.number)
        else:
            old_shape = node.shape if known is not None else None
            if plan is None or not _planned(plan, node, progress, quiet):
                _step(node, progress, quiet)
            if old_shape is not None and todo and plan is not None and plan.has_unknown:
                _after_step(node, old_shape, plan, todo, known, names, skipped)
    return take


def _failer(progress: _Progress) -> Callable[[Node, BaseException], None]:
    """Build what the C core's loop calls with a node whose plain call raised.

    Args:
        progress: The computation's record.

    Returns:
        A function of the node and the error that does what `_compute_one` and `_step` do with one: the error
        gets a note of the line, the node is failed for good, and the record has its number among the failed.
    """
    def failed(node: Node, error: BaseException) -> None:
        """Note the line on the error and fail the node."""
        error.add_note(f"in the lazy operation '{node.name}' written at {node.origin.filename}:{node.origin.lineno}")
        _fail(node, error)
        progress.failed.add(node.number)
    return failed


def _planned(plan: Plan, node: Node, progress: _Progress, quiet: _Quiet) -> bool:
    """Take one node of a planned computation the plan's way, if the plan has one for it.

    Args:
        plan: The computation's plan.
        node: The next pending node, in the order written.
        progress: The computation's record, which gains the node's number if it is taken here.
        quiet: What the computation's calls run under.

    Returns:
        True when nothing is left to do for the node: it is inside a group,
        whose own node will give what it would have, or it is a group's node
        and has its value. False when the node is to be computed by its own
        call: it is in no group, or its group could not be computed
        together, in which case the nodes inside the group have been
        computed one by one first.

    Raises:
        Exception: What computing a node inside a group raised, one by one.
    """
    number = node.number
    if number in plan.inner:
        progress.numbers.append(number)
        return True
    group = plan.groups.get(number)
    if group is None:
        return False
    started = time.perf_counter_ns() if meter is not None else 0
    # Read `group.members` non-destructively (`plan.members(group)` clears `group.sources`).
    group_numbers = [number, *(member.number for member in getattr(group, "members", ()))]
    try:
        graph._in_progress.update(group_numbers)
        ran = plan.run(group, node, quiet)
    finally:
        graph._in_progress.difference_update(group_numbers)
    if ran:
        progress.numbers.append(number)
        if meter is not None:
            meter(node, time.perf_counter_ns() - started)
        return True
    members = plan.members(group)
    members.reverse()
    try:
        _run_planned_members(members, quiet)
    except Exception as error:
        members.clear()
        if node.pending:
            _fail(node, error)
        raise
    return False


def _begin(todo: list[Node]) -> _Progress:
    """Start one computation, telling the observer what it will take.

    Args:
        todo: The pending nodes about to be computed.

    Returns:
        An empty record of progress.
    """
    if graph.observer is not None and todo:
        graph.observer.computing(todo)
    return _Progress()


def _step(node: Node, progress: _Progress, quiet: _Quiet) -> None:
    """Compute one node of a computation and note it.

    Args:
        node: A pending node whose operands are computed or failed.
        progress: The computation's record, which gains the node's number.
        quiet: What the computation's calls run under.

    Raises:
        Exception: What computing the node raised, or the failure of an operand.
    """
    progress.numbers.append(node.number)
    try:
        if meter is None:
            _compute_one(node, quiet)
        else:
            _measured(node, quiet)
    except Exception:
        progress.failed.add(node.number)
        raise


def _measured(node: Node, quiet: _Quiet) -> None:
    """Compute one node, telling the meter what it took if there is one.

    Args:
        node: A pending node whose operands are computed or failed.
        quiet: What the computation's calls run under.

    Raises:
        Exception: What computing the node raised, or the failure of an operand.
    """
    if meter is None:
        _compute_one(node, quiet)
        return
    started = time.perf_counter_ns()
    _compute_one(node, quiet)
    meter(node, time.perf_counter_ns() - started)


def _end(progress: _Progress, root_numbers: list[int], trigger: Trigger, plan: Plan | None = None) -> None:
    """Finish one computation, telling the observer what it took.

    Args:
        progress: The computation's record.
        root_numbers: Numbers of the nodes whose values were asked for.
        trigger: What made the layer compute.
        plan: The computation's fusion plan, or None when fusion was off or planned nothing.
    """
    if graph.observer is not None and progress.numbers:
        fusion = plan.finish_recording(progress.failed) if plan is not None and hasattr(plan, "finish_recording") else None
        graph.observer.computed(progress.numbers, progress.failed, root_numbers, trigger, fusion)
    graph.release_pending()


def _needed(roots: Iterable[Node]) -> list[Node]:
    """Collect the pending nodes some roots depend on, themselves included.

    Args:
        roots: The nodes whose values are wanted.

    Returns:
        The pending nodes, in descending number, so that `pop()` yields them
        in the order they were written. Found with a stack, not by recursion:
        a loop of a thousand steps makes a graph a thousand nodes deep.
    """
    found: dict[int, Node] = {}
    stack = [root for root in roots if root.operation is not None]
    while stack:
        node = stack.pop()
        number = node.number
        if number not in found:
            found[number] = node
            for arg in node.args:
                if type(arg) is Node and arg.operation is not None:
                    stack.append(arg)
    if len(found) < 2:
        return list(found.values())
    return [found[number] for number in sorted(found, reverse=True)]


def _old_contents(write: Node) -> tuple[int, int]:
    """Count the references to what a write's array held before it: to the node, and to the node's array.

    Args:
        write: A node whose first operand is a computed node with a value.

    Returns:
        (`sys.getrefcount` of the node, the same of its value), this
        function's own references among them.
    """
    old = write.args[0]
    return sys.getrefcount(old), sys.getrefcount(old.value)


def _view_counts(write: Node, memory: np.ndarray) -> list[tuple[int, int]]:
    """Count the references to each operand of a write that is a view of the array written into.

    Args:
        write: A write's node.
        memory: The array the write's first operand holds.

    Returns:
        For each different operand after the first that is a computed node
        whose value is a view made directly of `memory`: (references to the
        node, less one for each place the write has it at; references to
        its value), this function's own among them.
    """
    counts = []
    seen: set[int] = set()
    for arg in write.args[1:]:
        if type(arg) is Node and arg.number not in seen:
            seen.add(arg.number)
            value = arg.value
            if type(value) is np.ndarray and value.base is memory:
                del value
                places = sum(1 for other in write.args if other is arg)
                counts.append((sys.getrefcount(arg) - places, sys.getrefcount(arg.value)))
    return counts


def _view_operands(write: Node, memory: np.ndarray) -> int:
    """Count the operands of a write that are views of the array written into and that the write alone reads.

    `p[:, -1] = p[:, -2]` reads a view of the array it writes. The view's
    array refers to the array it is a view of, which is one of the
    references `_old_contents` counts; it is the write's own.

    Args:
        write: A write's node.
        memory: The array the write's first operand holds.

    Returns:
        How many of the views `_view_counts` lists have no reference to the node or to its value but the write's.
    """
    return sum(1 for nodes, arrays in _view_counts(write, memory) if nodes <= _VIEW_ALONE[0] and arrays <= _VIEW_ALONE[1])


def _calibrated() -> tuple[tuple[int, int], tuple[int, int]]:
    """Measure what the counts above report for objects nothing else refers to.

    Measured, not assumed: an interpreter may count its own references
    differently, and the counts depend on how the functions are written.

    Returns:
        (`_old_contents` of a write whose old contents nothing else refers
        to, `_view_counts` of a view operand that the write alone reads).
    """
    kind = np.dtype(np.float64)
    write = Node(0, "write", None, (Node(0, "array", None, (), {}, (2,), kind, value=np.zeros(2)),), {}, (2,), kind)
    alone = _old_contents(write)
    memory = write.args[0].value
    write.args = (write.args[0], Node(1, "view", None, (), {}, (1,), kind, value=memory[:1]))
    return alone, _view_counts(write, memory)[0]


# What `_old_contents` reports when the write is the only reader, and what `_view_operands` sees for a view
# that the write alone reads.
_VIEW_ALONE: tuple[int, int] = (0, 0)
_ALONE, _VIEW_ALONE = _calibrated()
# Counts of writes made in place and of writes that copied, for the tools that measure a program.
WRITES = {"in_place": 0, "copied": 0}
# The fewest bytes an operand must have for `_lendable` to lend its memory: NumPy's own threshold for reusing a
# temporary (`NPY_MIN_ELIDE_BYTES`, 256 KiB). Below it a new array is memory the allocator has just had back. The
# C core's `LEND_BYTES` is the same.
LEND_BYTES = 256 * 1024
# Calls computed by Python that wrote into an operand's memory (`_lendable`); the core counts its own (`lent_count`).
LENT = {"python": 0}


def _lend_counts(node: Node, place: int) -> tuple[int, int]:
    """Count the references to one operand of a node, and to its value.

    Args:
        node: A pending node.
        place: Where the operand is among the node's operands. It is a computed node.

    Returns:
        (`sys.getrefcount` of the operand, less one for each place the node has it at; the same of its value),
        this function's own references among them.
    """
    operand = node.args[place]
    return sys.getrefcount(operand) - _places(node.args, operand), sys.getrefcount(operand.value)


def _places(args: tuple, operand: Node) -> int:
    """Count the places of one operand among a node's operands.

    Args:
        args: The node's operands.
        operand: One of them.

    Returns:
        How many of them are that object.
    """
    return sum(1 for arg in args if arg is operand)


def _calibrated_lending() -> tuple[int, int]:
    """Measure what `_lend_counts` reports for an operand that nothing but the node reads.

    Returns:
        `_lend_counts` of the only operand of a node that nothing else refers to.
    """
    kind = np.dtype(np.float64)
    node = Node(1, "negative", np.negative, (Node(0, "array", None, (), {}, (2,), kind, value=np.zeros(2)),), {}, (2,), kind)
    return _lend_counts(node, 0)


# What `_lend_counts` reports for an operand that the node alone reads.
_LENT_ALONE = _calibrated_lending()


# Side length of the square float64 probe array (200 * 200 * 8 = 320 KiB > `LEND_BYTES`).
_ELIDE_PROBE_SIDE = 200


def _probe_numpy_elides_f_order() -> bool:
    """Detect whether NumPy's temporary elision preserves Fortran order on this runtime.

    Returns:
        True when NumPy reuses a large Fortran-ordered temporary combined with
        a C-ordered operand (as on Python <= 3.13); False when it allocates a
        C-ordered output instead (as on Python 3.14).
    """
    a = np.zeros((_ELIDE_PROBE_SIDE, _ELIDE_PROBE_SIDE), dtype=np.float64, order="F")
    b = np.zeros((_ELIDE_PROBE_SIDE, _ELIDE_PROBE_SIDE), dtype=np.float64, order="C")
    return bool((a * 0.5 + b).flags.f_contiguous)


# Whether NumPy's own temporary elision reuses Fortran-ordered intermediates on this runtime.
_NUMPY_ELIDES_F_ORDER = _probe_numpy_elides_f_order()


def _lendable(node: Node) -> Node | None:
    """Return the operand whose memory a node's call may write its result into, as NumPy reuses a temporary's.

    NumPy computes `a * b + c` by writing the sum into the memory of
    `a * b`, a temporary nothing else holds, and frees each temporary as
    soon as it is read, so the next array of that size is pages already in
    use. A graph's intermediates are each held by a node until their last
    reader has run, and were each a new array: computed node by node,
    pvlib's solar position took 1.05x the eager program's time, and takes
    0.95x with this (docs/lazy-codebases-findings.md). The result is the same when it is written into an operand's memory
    with `out=`: an operation element by element reads each element before
    it writes it. That is done when all of this holds:

    - the call is a ufunc of one output, with an operand for each input and
      no keyword, element by element;
    - when `_NUMPY_ELIDES_F_ORDER` is False (as on Python 3.14), every array
      operand lies in C order or has no dimensions, so that NumPy's result
      out of place is in C order, as the operand lent is;
    - when `_NUMPY_ELIDES_F_ORDER` is True (matching NumPy's `temp_elide.c`
      on Python <= 3.13), operands may be in C, Fortran, or strided order,
      and the lent temporary itself must be in C or Fortran order;
    - the operand lent is a computed node, its value an `ndarray` that owns
      its memory and can be written, in C order (or Fortran order when
      `_NUMPY_ELIDES_F_ORDER` is True), of the result's shape and element
      type, of `LEND_BYTES` or more, and not exposed;
    - nothing else reads it: a pending node holds its operands and a lazy
      array its node, so a reference to it beyond this node's is a reader
      or a name the user holds; and nothing but the node refers to its
      value, so no view of it is alive.

    CPython counts references exactly. Where a count is higher than it has
    to be the call makes a new array, which is always right.

    Args:
        node: A pending node whose operands are computed.

    Returns:
        The operand to lend its memory, or None.
    """
    operation, args = node.operation, node.args
    if (type(operation) is not np.ufunc or node.kwargs or operation.nout != 1 or operation.nin != len(args)
            or node.kind != rules.ELEMENTWISE):
        return None
    if not _NUMPY_ELIDES_F_ORDER:
        for arg in args:
            value = arg.value if type(arg) is Node else arg
            if type(value) is np.ndarray and value.ndim and not value.flags.c_contiguous:
                return None
        value = None
    for place in range(len(args)):
        arg = args[place]
        if type(arg) is not Node or arg.operation is not None or arg.failure is not None or arg.exposed or arg.rep != 0:
            continue
        memory = arg.value
        if (type(memory) is not np.ndarray or memory.base is not None or not memory.flags.writeable
                or memory.dtype != node.dtype or memory.shape != node.shape or memory.nbytes < LEND_BYTES):
            continue
        if not memory.flags.c_contiguous and not (_NUMPY_ELIDES_F_ORDER and memory.flags.f_contiguous):
            continue
        memory = arg = None
        if _lend_counts(node, place) == _LENT_ALONE:
            return args[place]
    return None


def reusable(write: Node, held: int = 0, apart: int = 0) -> bool:
    """Say whether a write may be made into the memory its array already has, instead of into a copy.

    A write is defined as a copy of what the array held with the write
    made into it, so that an operation written before the write still reads
    the old contents whenever it is computed. The copy is not needed when
    nothing will read the old contents again, and then the write is what
    NumPy does: into the memory, in place. That is so when all of this holds:

    - the old contents are computed, in an array that owns its memory and
      that nothing outside the layer can know;
    - no pending node reads them: a pending node refers to its operands,
      and a computed one has let go of them, so a reference to the old
      node beyond the write's own is a reader, or a lazy array that still
      stands for the old contents;
    - no computed view of them is alive: a view's array refers to the
      array it views. The views the write itself reads are its own; NumPy
      takes care of a source that overlaps its destination.

    CPython counts references exactly. Where a count is higher than it has
    to be the write copies, which is always right.

    Args:
        write: A pending node of kind WRITE.
        held: References to the old contents' node that the caller knows of and that read nothing after the
            write: a plan's own record of what it computes together with the write.
        apart: Computed views of the old contents that the caller knows to lie wholly outside the part the
            write changes. Such a view shows the same elements before the write and after it, whoever reads it
            and whenever, so its reference to the array is no reader's.

    Returns:
        True when the write's first operand may be overwritten.
    """
    args = write.args
    old = args[0] if args else None
    if type(old) is not Node or old.operation is not None or old.failure is not None or old.exposed or old.rep != 0:
        return False
    memory = old.value
    if type(memory) is not np.ndarray or memory.base is not None or not memory.flags.writeable:
        return False
    if has_async_reader is not None and has_async_reader(memory):
        return False
    del old
    nodes, arrays = _old_contents(write)
    # `memory` is one more reference to the array than the calibration had.
    spare = arrays - 1 - _ALONE[1]
    if nodes - held > _ALONE[0] or spare < 0:
        return False
    return spare == 0 or spare == _view_operands(write, memory) + apart


def _compute_one(node: Node, quiet: _Quiet) -> None:
    """Compute one node whose operands are all computed or failed.

    Args:
        node: A pending node.
        quiet: What the computation's calls run under.

    Raises:
        Exception: The failure of an operand, or what the NumPy call raised,
            with a note naming the line that wrote the operation.
    """
    if not node.pending:
        return
    node_number = node.number
    try:
        graph._in_progress.add(node_number)
        _compute_one_body(node, quiet)
    finally:
        graph._in_progress.discard(node_number)


def _compute_one_body(node: Node, quiet: _Quiet) -> None:
    """Execute one pending node's operation while `node.number` is in `graph._in_progress`.

    Kept as a helper outside `_compute_one`'s `try: ... finally:` so its operand
    loops and generator expressions cannot produce uncovered `JUMP_BACKWARD`
    instructions on CPython 3.13/3.14.

    Args:
        node: A pending node.
        quiet: What the computation's calls run under.
    """
    has_call = getattr(node.errstate, "has_call", False)
    has_compressed = (node.rep != 0 or any(type(arg) is Node and arg.rep != 0 for arg in node.args)
                      or node.name == "getitem" or node.operation is np.repeat)
    if has_compressed and compressed_eval is not None:
        if node.errstate is not quiet.active:
            quiet.under(node.errstate)
        origin = node.origin
        try:
            done = compressed_eval(node, quiet)
        except Exception as error:
            error.add_note(f"in the lazy operation '{node.name}' written at {origin.filename}:{origin.lineno}")
            _fail(node, error)
            raise
        if done:
            if quiet.caught:
                quiet.note(origin)
            return
    if not has_compressed and not has_call and compute_plain is not None and node.errstate is quiet.active:
        origin = node.origin
        try:
            done = compute_plain(node)
        except Exception as error:
            error.add_note(f"in the lazy operation '{node.name}' written at {origin.filename}:{origin.lineno}")
            _fail(node, error)
            raise
        if done:
            if quiet.caught:
                quiet.note(origin)
            return
    operation, moved, out = node.operation, None, {}
    direct_write: tuple[Any, tuple] | None = None
    if node.kind == rules.WRITE:
        in_place = getattr(operation, "in_place", None)
        if not has_call and in_place is not None and reusable(node):
            moved = node.args[0]
            steps = getattr(operation, "steps", None)
            perform = getattr(operation, "perform", None)
            if steps is not None and perform is not None:
                direct_write = (perform, steps)
            else:
                operation = in_place
            WRITES["in_place"] += 1
        else:
            WRITES["copied"] += 1
    elif not has_call:
        moved = _lendable(node)
        if moved is not None:
            out = {"out": moved.value}
            LENT["python"] += 1
    if (node.kind == rules.VIEW and node.operation is not operator.getitem
            and node.operation not in rules.SURE_VIEWS
            and node.args and type(node.args[0]) is Node and node.args[0].rep != 0):
        # Materialize the compressed base in place for doubtful views (reshape/ravel)
        # so NumPy's view shares memory with `base.value`.
        compressed.materialize_node(node.args[0], expose=False)
    values = []
    for place, arg in enumerate(node.args):
        if type(arg) is Node:
            if arg.failure is not None:
                _fail(node, arg.failure)
                raise arg.failure
            if (place == 0 and node.kind == rules.WRITE
                    and getattr(operation, "reads_old", True) is False and arg.value is None):
                # A preceding `out=` write may have been fused into another group's `plan.inner`
                # and never stored its own value. Follow the unread chain to any live buffer, or
                # pass None so `_WholeCall` allocates from `(shape, dtype)`.
                cur: Any = arg
                while (type(cur) is Node and cur.value is None and cur.failure is None
                       and getattr(cur.operation, "reads_old", True) is False and cur.args):
                    cur = cur.args[0]
                arg = compressed.materialize_value(cur.value) if type(cur) is Node else None
            else:
                arg = compressed.materialize_value(arg.value)
        values.append(arg)
    if node.errstate is not quiet.active:
        quiet.under(node.errstate)
    origin = node.origin
    if direct_write is not None:
        perform, steps = direct_write
        value = values[0]
        view = value
        for step in steps:
            view = step.of(view)
        extra = values[1:]
        assign_index = getattr(perform, "index", None)
        into_fn = getattr(perform, "function", None)
        builtin_inplace = _IN_PLACE_BUILTINS.get(node.name) if len(extra) == 1 else None
        sig_token = graph.defer_signals()
        failed_op = False
        try:
            if assign_index is not None and len(extra) == 1:
                view[assign_index] = extra[0]
            elif into_fn is not None:
                into_fn(*extra, out=view)
            elif builtin_inplace is not None:
                builtin_inplace(view, extra[0])
            else:
                perform(view, *extra)
            # Commit before restoring signals so a deferred KeyboardInterrupt
            # never leaves `node` pending over an already-mutated buffer.
            node.value = value
            node.rep = _DENSE_REP
            node.operation = None
            node.args = ()
            node.kwargs = {}
            moved.value = None
        except Exception as error:
            failed_op = True
            error.add_note(f"in the lazy operation '{node.name}' written at {origin.filename}:{origin.lineno}")
            _fail(node, error)
            raise
        except BaseException as error:
            failed_op = True
            if node.operation is not None:
                moved.value = None
                _fail(node, error)
            raise
        finally:
            graph.restore_signals(sig_token, suppressing_error=failed_op)
        graph._pending.discard(weakref.ref(node))
        if quiet.caught:
            quiet.note(origin)
        return
    sig_token = graph.defer_signals() if moved is not None else 0
    failed_op = False
    try:
        value = operation(*values, **node.kwargs, **out)
        if moved is not None:
            # Commit before restoring signals so a deferred KeyboardInterrupt
            # never leaves `node` pending over an already-mutated buffer.
            node.value = value
            node.rep = _DENSE_REP
            node.operation = None
            node.args = ()
            node.kwargs = {}
            moved.value = None
    except Exception as error:
        failed_op = True
        error.add_note(f"in the lazy operation '{node.name}' written at {origin.filename}:{origin.lineno}")
        _fail(node, error)
        raise
    except BaseException as error:
        failed_op = True
        if moved is not None and node.operation is not None:
            moved.value = None
            _fail(node, error)
        raise
    finally:
        graph.restore_signals(sig_token, suppressing_error=failed_op)
    if moved is not None:
        if not graph.is_known(node.shape):
            node.shape = np.shape(value)
        graph._pending.discard(weakref.ref(node))
    else:
        node.value = value
        node.rep = _DENSE_REP
        if not graph.is_known(node.shape):
            node.shape = np.shape(value)  # The length a mask selected is known now.
        graph.settle(node)
    if quiet.caught:
        quiet.note(origin)


def _reissue(warning: warnings.WarningMessage, origin: graph.Origin) -> None:
    """Issue a recorded warning again, at the line that wrote the operation.

    The user's own filters apply, and the module's registry makes Python show
    a warning once per line, as it would have for the eager program.

    Args:
        warning: A warning NumPy issued while a node was computed.
        origin: Where the user wrote that node's operation.
    """
    warnings.warn_explicit(warning.message, warning.category, origin.filename, origin.lineno,
                           module=origin.module, registry=origin.registry)


def _inherited_failure(node: Node) -> BaseException | None:
    """Return the failure of one of a node's operands, if any has failed.

    Args:
        node: A pending node.

    Returns:
        The exception of the first failed operand, or None.
    """
    return next((arg.failure for arg in node.args if isinstance(arg, Node) and arg.failure is not None), None)


def _fail(node: Node, error: BaseException) -> None:
    """Mark a node as failed for good.

    Args:
        node: The node.
        error: What to raise whenever the node is gathered.
    """
    node.failure = error
    graph.settle(node)


def _reset_after_fork() -> None:
    """Reset process-local evaluation nesting state in a forked child."""
    CLOCK.depth = 0


# Register `compute_pending` and child-fork cleanup on `graph` without circular imports.
graph.flush_pending = compute_pending
graph._after_fork_hooks.append(_reset_after_fork)
