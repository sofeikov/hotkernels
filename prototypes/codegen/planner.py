"""The planner that computes regions of the graph with generated loops.

    from prototypes.codegen import planner
    with planner.enabled(threads=4):
        program(get_lazy())

`plan` stands where `fuse.plan` stands, in `evaluate.planner`. It has
`fuse.plan` plan the computation first, and then replaces its groups by a
generated loop wherever that makes fewer passes over memory. Everything
else is computed as it is without this module.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from hotkernels import _binding
from hotkernels.lazy import compressed, evaluate, fuse, graph
from hotkernels.lazy.graph import Node

from . import compiler, regions
from .emit import ALIGNED, BLOCK, MOST_BUFFERS, MOST_STEPS, Body, Layout, Step, Way, write
from .regions import CALL, Reads, Region

# The processor's exception bits in MXCSR, by the names `np.errstate` has for them.
EXCEPTION_BITS = {"invalid": 0x01, "divide": 0x04, "over": 0x08, "under": 0x10}
# What `np.errstate` calls doing nothing about an exception.
IGNORED = "ignore"
# Compiled loops kept, and graphs remembered as having no use for one. When there are more, all are dropped.
MOST_LOOPS, MOST_BARREN = 256, 4096
# The groups a generated loop may take the place of: programs of kernels, and the calls that make or read packed masks.
REPLACED = (fuse._Group, fuse._BitmaskRangeGroup, fuse._BitmaskCmpGroup, fuse._BitmaskOpGroup)
# Why a region is declined whose result NumPy might lay out in one order or another.
UNCERTAIN = "the order of the result's axes is not certain"
# What the layer's records call a group computed by a generated loop.
NAME = "generated loop"


@dataclass
class Stats:
    """What the module has done since `reset`."""

    # Regions found.
    found: int = 0
    # Regions computed by a generated loop.
    ran: int = 0
    # Nodes computed inside generated loops.
    nodes: int = 0
    # The most nodes computed inside one.
    largest: int = 0
    # Loops compiled.
    compiled: int = 0
    # Seconds spent writing them.
    writing: float = 0.0
    # Seconds spent compiling them.
    compiling: float = 0.0
    # Seconds spent finding regions and choosing among them.
    planning: float = 0.0
    # Results dropped because an exception was raised that NumPy reports.
    flagged: int = 0
    # Regions given up before their loop ran.
    declined: int = 0
    # The reasons for declining, with how often each was met.
    reasons: dict[str, int] = field(default_factory=dict)


STATS = Stats()
# The compiled loops, by what their code depends on.
_loops: dict[tuple[Body, Layout], compiler.Loop] = {}
# Lines whose region raised an exception NumPy reports. They are left to the kernels and NumPy from then on.
_flagged: set[Any] = set()
# For each graph in which no region was given a loop, by `_likeness`, and each line whose region was declined when it
# was about to run, by its origin: how many times it was met since. It is forgotten when a loop is used after all.
_barren: dict[Any, int] = {}
# Whether a region is computed by a generated loop even where that saves no pass, for measuring.
_always = False


def reset() -> None:
    """Forget every compiled loop and every flagged line, and count from nothing."""
    global STATS
    STATS = Stats()
    _loops.clear()
    _flagged.clear()
    _barren.clear()


@contextmanager
def enabled(threads: int | None = None, always: bool = False, install: bool = True,
            keep_pool: bool = False) -> Iterator[None]:
    """Compute with generated loops inside a `with` block, with fusion on for everything else.

    Args:
        threads: As for `fuse.enable`.
        always: Whether to generate a loop for every region of two operations or more.
        install: Whether `hotkernels.install()` is in effect as well.
        keep_pool: As for `fuse.disable`: whether freed arrays are kept for the next block.

    Raises:
        RuntimeError: Generated loops cannot run here, or fusion cannot.
    """
    global _always
    reason = compiler.unsupported()
    if not reason and not fuse.enable(install=install, threads=threads):
        reason = "fusion is not available"
    if reason:
        raise RuntimeError(reason)
    before, _always = _always, always
    evaluate.planner = plan
    try:
        yield
    finally:
        _always = before
        fuse.disable(keep_pool=keep_pool)


def plan(todo: list[Node]) -> fuse.Plan | None:
    """Plan one computation.

    Args:
        todo: The pending nodes about to be computed, newest first. The caller's one list of them.

    Returns:
        The plan of `fuse.plan`, with generated loops in place of some of its groups.
    """
    likeness = _likeness(todo)
    if _skipped(likeness):
        return fuse.plan(todo)
    # Before `fuse.plan`: the groups it makes refer to nodes, and references are counted to find what is held.
    started = time.perf_counter()
    found = regions.find(todo, fuse.MIN_ELEMENTS)
    STATS.found += len(found)
    STATS.planning += time.perf_counter() - started
    planned = fuse.plan(todo)
    started = time.perf_counter()
    taken = 0
    if found and not (planned is not None and planned.has_unknown):
        chosen = planned if planned is not None else fuse.Plan()
        # For each node inside a group of the kernels, the group's root.
        inside = {member.number: root for root, group in chosen.groups.items() if type(group) in REPLACED
                  for member in group.members}
        nodes = {node.number: node for node in todo}
        taken = sum(_consider(region, chosen, inside, nodes) for region in found)
    if taken:
        planned = chosen
        _barren.pop(likeness, None)
    else:
        _note_barren(likeness)
    STATS.planning += time.perf_counter() - started
    return planned


def _likeness(todo: list[Node]) -> tuple:
    """Describe a graph by what is quick to read: its length, its newest and oldest lines, and its newest shape and type.

    Two graphs that differ can have the same description. It decides only whether regions are looked for, never
    what is computed.

    Args:
        todo: The pending nodes about to be computed, newest first.

    Returns:
        The description.
    """
    return _always, len(todo), todo[0].origin, todo[-1].origin, todo[0].shape, todo[0].dtype


def _note_barren(key: Any) -> None:
    """Note that a graph or a line had no use for a loop, unless that is noted already.

    Args:
        key: A key of `_barren`.
    """
    if len(_barren) >= MOST_BARREN:
        _barren.clear()
    _barren.setdefault(key, 1)


def _skipped(key: Any) -> bool:
    """Say whether to leave a graph or a line alone because it had no use for a loop before.

    Looking takes tens of microseconds, and a program that steps through time makes the same small graph hundreds
    of times. One like it is looked at again the second, fourth, eighth time and so on, in case it has changed.

    Args:
        key: A key of `_barren`.

    Returns:
        True to leave it to `fuse.plan`.
    """
    met = _barren.get(key)
    if met is None:
        return False
    _barren[key] = met + 1
    return (met + 1) & met != 0


def _consider(region: Region, planned: fuse.Plan, inside: dict[int, int], nodes: dict[int, Node]) -> bool:
    """Give a region a generated loop, if that makes fewer passes.

    Args:
        region: The region.
        planned: The plan so far, which is changed.
        inside: For each node inside a group of the kernels, the group's root.
        nodes: The computation's nodes by number.

    Returns:
        Whether it was given one.
    """
    root = nodes[region.root]
    if root.origin in _flagged or len(region.nodes) > MOST_STEPS:
        return False
    touched = {inside.get(number, number) for number in region.nodes}
    # A node that is inside something else, a sum along rows or a write it was joined with, is left there.
    if any(number in planned.inner and number not in inside for number in region.nodes) \
            or any(type(planned.groups[number]) not in REPLACED for number in touched if number in planned.groups):
        return False
    # Nodes of the touched groups that are not in the region would get a call of NumPy's each.
    freed = {number for group_root in touched if group_root in planned.groups
             for number in (group_root, *(member.number for member in planned.groups[group_root].members))} - region.nodes
    if not _always and 1 + len(freed) >= len(touched):
        return False
    if _skipped(root.origin):
        return False
    group = RegionGroup(root, [nodes[number] for number in sorted(region.nodes)])
    # Whatever is known to stand in the way is found here, while the kernels still have their groups.
    if len(group.body.buffered()) > MOST_BUFFERS or group.unfit():
        return False
    for group_root in touched:
        planned.groups.pop(group_root, None)
    planned.inner -= freed | region.nodes
    planned.inner |= region.nodes - {region.root}
    planned.groups[region.root] = group
    return True


class RegionGroup:
    """A region as one group of a plan: what `fuse.Plan` and `evaluate` ask of a group, computed by a generated loop."""

    kind = fuse.KIND_PROGRAM
    names = (NAME,)
    ran_names = None

    def __init__(self, root: Node, members: list[Node]) -> None:
        """Read a region.

        Args:
            root: The node it gives the value of.
            members: All its nodes, oldest first; the last is `root`.
        """
        # The nodes inside, without the root, and where a write would go: `fuse.Plan.members` clears all three.
        self.members, self.target = members[:-1], None
        self.shape = root.shape
        self.body, self.sources, self.functions = _read(members)
        # The exceptions NumPy would report for any of the nodes, as the processor's bits.
        self.watched = 0
        for node in members:
            for name, bit in EXCEPTION_BITS.items():
                if (node.errstate or {}).get(name, IGNORED) != IGNORED:
                    self.watched |= bit
        self.status, self.reason, self.detail = fuse.STATUS_PLANNED, "", ""

    def run(self, node: Node, quiet: Any = None) -> bool:
        """Compute the region.

        Args:
            node: The pending node the group gives the value of.
            quiet: Not used: a loop that would warn is given up, and NumPy's calls warn.

        Returns:
            True when the node has its value. False when the region is left to NumPy's calls.
        """
        values = self._values()
        if values is None:
            return self._decline(node, "an operand is missing")
        if self.unfit():
            return self._decline(node)
        arranged = _arrange(self.shape, [value for value in values if type(value) is np.ndarray])
        if arranged is None:
            return self._decline(node, UNCERTAIN)
        out, lengths, arrays = arranged
        pointers = [compiler.ufunc_loop(function) for function in self.functions]
        layout = Layout(len(lengths), tuple(_way(strides[-1], width) for _, strides, width in arrays))
        threads = fuse.get_threads() if fuse._parallel_eligible(self.shape) else 1
        memory, buffers = buffers_for(self.body, threads)
        context = layout.pack(lengths, [(address, strides) for address, strides, _ in arrays],
                              [value for value in values if type(value) is float], pointers, buffers)
        if compiler.run(_loop(self.body, layout), context, threads) & self.watched:
            STATS.flagged += 1
            if len(_flagged) >= fuse.FLAGGED_LIMIT:
                _flagged.clear()
            _flagged.add(node.origin)
            self.status, self.reason = fuse.STATUS_GIVEN_UP, fuse.REASON_EXCEPTION
            return False
        node.value = out
        _barren.pop(node.origin, None)
        graph.settle(node)
        STATS.ran += 1
        STATS.nodes += len(self.members) + 1
        STATS.largest = max(STATS.largest, len(self.members) + 1)
        self.status = fuse.STATUS_RAN
        self.sources, self.members = [], []
        return True

    def unfit(self) -> bool:
        """Say whether something already known rules a loop out, and note what.

        Returns:
            True when a function would use the pool, or when the operands that have their values by now leave the
            order of the result's axes open. Operands that get theirs later cannot settle it again.
        """
        reason = ""
        # A kernel that `hotkernels.install()` put in place of a function's loop may itself divide its work among the
        # pool's threads, and would then wait for the job it is called from. By default none does for a block.
        if self.functions and 0 < _binding.get_parallel_threshold() <= BLOCK:
            reason = "a function would use the worker pool"
        else:
            values = [source.value if type(source) is Node and source.operation is None else source
                      for source, reads in zip(self.sources, self.body.operands) if reads != Reads.NUMBER]
            arrays = [value for value in values if type(value) is np.ndarray]
            if _order(self.shape, [_spread_strides(array, self.shape) for array in arrays]) is None:
                reason = UNCERTAIN
        if reason:
            self._note(reason)
        return bool(reason)

    def _note(self, reason: str) -> None:
        """Count a region that is not given a loop.

        Args:
            reason: Why, for `STATS` and the layer's records.
        """
        STATS.declined += 1
        STATS.reasons[reason] = STATS.reasons.get(reason, 0) + 1
        self.status, self.reason = fuse.STATUS_GIVEN_UP, reason

    def _decline(self, node: Node, reason: str = "") -> bool:
        """Leave the region to NumPy's calls this time, and the line to the kernels for some of the next.

        Args:
            node: The region's root.
            reason: Why, if it is not noted already.

        Returns:
            False, what `run` returns for a region it did not compute.
        """
        if reason:
            self._note(reason)
        _note_barren(node.origin)
        return False

    def _values(self) -> list[np.ndarray | float] | None:
        """Collect what the loop reads, in the order of the body's operands.

        Returns:
            Arrays and numbers, or None when an operand failed or was not computed.
        """
        values = []
        for source, reads in zip(self.sources, self.body.operands, strict=True):
            if type(source) is Node:
                if source.operation is not None or source.failure is not None:
                    return None
                source = compressed.materialize_value(source.value)
            if reads == Reads.NUMBER:
                source = float(source)
            elif type(source) is not np.ndarray:
                return None
            values.append(source)
        return values


def buffers_for(body: Body, threads: int) -> tuple[np.ndarray, int]:
    """Make the buffers of a body.

    Args:
        body: The body.
        threads: How many threads its loop will run on.

    Returns:
        (what owns their memory, the address to give `emit.Layout.pack`).
    """
    memory = np.empty(threads * body.buffer_bytes() + ALIGNED, np.uint8)
    address = memory.__array_interface__["data"][0]
    return memory, address + -address % ALIGNED


def _read(members: list[Node]) -> tuple[Body, list, list[np.ufunc]]:
    """Turn the nodes of a region into a body.

    Args:
        members: The nodes, oldest first.

    Returns:
        (the body, what each of its operands is, the functions it calls).
    """
    places: dict[int, int] = {}
    kinds: list[Reads] = []
    sources: list = []
    steps: list[Step] = []
    functions: list[np.ufunc] = []

    def place_of(arg: Any) -> int:
        """Return the place of an operand, giving it one the first time."""
        if id(arg) not in places:
            places[id(arg)] = len(sources)
            sources.append(arg)
            kinds.append(regions.reads_as(arg))
        return places[id(arg)]

    for node in members:
        op, args, function = regions.operation_of(node)
        called = -1
        if op == CALL:
            called = len(functions)
            functions.append(function)
        steps.append(Step(str(op), tuple(place_of(arg) for arg in args), node.dtype == regions.BOOLEAN, called))
        places[id(node)] = -len(steps)
    return Body(tuple(kinds), tuple(steps), len(functions)), sources, functions


def _order(shape: tuple[int, ...], spread: list[tuple[int, ...]]) -> list[int] | None:
    """Find the order of axes in which NumPy would lay out the result of a region, if that is certain.

    NumPy lays out the result of each operation by the strides of its operands, and takes C order where they do not
    settle it. An intermediate can so lie in another order than the arrays it came from, and the result in yet
    another. Two cases need no following of that. When no operand asks for another order than C, no operation has a
    reason to leave it. When every operand asks for the same order, along every axis, so does every intermediate.

    Args:
        shape: The shape of the result.
        spread: The strides of each operand, 0 along an axis it is repeated on.

    Returns:
        The axes longer than one element, from the one with the longest steps to the innermost, or None when the
        order depends on the operations.
    """
    axes = [axis for axis in range(len(shape)) if shape[axis] != 1]
    if all(_falls([abs(strides[axis]) for axis in axes if strides[axis]]) for strides in spread):
        return axes
    if len(axes) < len(shape):
        return None  # What NumPy gives as the stride of the other axes depends on the operations as well.
    axes.sort(key=lambda axis: -abs(spread[0][axis]))
    steps = [[abs(strides[axis]) for axis in axes] for strides in spread]
    settled = all(0 not in own and len(set(own)) == len(own) and _falls(own) for own in steps)
    return axes if settled else None


def _falls(steps: list[int]) -> bool:
    """Say whether no step is longer than the one before it.

    Args:
        steps: Lengths in bytes, none negative.

    Returns:
        True when they only fall or stay.
    """
    return all(a >= b for a, b in zip(steps, steps[1:]))


def _arrange(shape: tuple[int, ...], operands: list[np.ndarray]) -> tuple[np.ndarray, list[int], list] | None:
    """Make the array of the result, and say how to walk it and the operands together.

    Args:
        shape: The shape of the result.
        operands: The arrays read, each of which NumPy would broadcast to `shape`.

    Returns:
        (the new array, the length of each axis of the loop, for the new array and then each operand its (address,
        strides in bytes, bytes of an element)), or None when it is not certain how NumPy would lay out the result.
    """
    spread = [_spread_strides(operand, shape) for operand in operands]
    order = _order(shape, spread)
    if order is None:
        return None
    # An operand that asks for another order than C has the result's shape: an axis it lacks would leave it unsettled.
    out = np.empty(shape) if order == sorted(order) else np.empty_like(operands[0], dtype=np.float64)
    walked = [(array.__array_interface__["data"][0], strides, array.itemsize)
              for array, strides in zip((out, *operands), (out.strides, *spread))]
    lengths: list[int] = []
    kept: list[list[int]] = [[] for _ in walked]
    for axis in order:
        if lengths and all(own[-1] == strides[axis] * shape[axis] for own, (_, strides, _) in zip(kept, walked)):
            # The axis goes on where the one before it left off, in every array: the two are walked as one.
            lengths[-1] *= shape[axis]
            for own, (_, strides, _) in zip(kept, walked):
                own[-1] = strides[axis]
        else:
            lengths.append(shape[axis])
            for own, (_, strides, _) in zip(kept, walked):
                own.append(strides[axis])
    return out, lengths, [(address, own, width) for own, (address, _, width) in zip(kept, walked)]


def _spread_strides(array: np.ndarray, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Find the strides of an array broadcast to a shape.

    Args:
        array: The array.
        shape: A shape it broadcasts to.

    Returns:
        Its stride in bytes along each axis of `shape`, 0 along one it is repeated on.
    """
    missing = len(shape) - array.ndim
    return (0,) * missing + tuple(0 if length == 1 else stride for length, stride in zip(array.shape, array.strides))


def _way(stride: int, width: int) -> Way:
    """Say how an array is read along the innermost axis.

    Args:
        stride: Its stride along that axis, in bytes.
        width: The bytes of one element.

    Returns:
        The way.
    """
    return {width: Way.RUN, 0: Way.SAME}.get(stride, Way.STEP)


def _loop(body: Body, layout: Layout) -> compiler.Loop:
    """Return the compiled loop of a body for a layout, compiling it the first time.

    Args:
        body: What to compute.
        layout: How its arrays lie.

    Returns:
        The loop.
    """
    loop = _loops.get((body, layout))
    if loop is None:
        started = time.perf_counter()
        text = write(body, layout)
        STATS.writing += time.perf_counter() - started
        loop = compiler.compile_loop(text)
        STATS.compiling += loop.seconds
        STATS.compiled += 1
        if len(_loops) >= MOST_LOOPS:
            _loops.clear()
        _loops[body, layout] = loop
    return loop
