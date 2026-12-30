"""Finding the parts of a pending graph that one loop can compute.

A region is a result and everything that only that result needs. Its
inner nodes may be read many times, as long as every reader is inside:
then no path through the graph leaves the region and comes back, and one
loop over the elements can compute all of it.

`find` works on node numbers and keeps no reference to a node, because
`fuse.held_among` counts references to learn what the program still holds.
"""
from __future__ import annotations

import enum
import operator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hotkernels.lazy import fuse, graph, rules
from hotkernels.lazy.graph import Node

FLOAT64 = np.dtype(np.float64)
BOOLEAN = np.dtype(np.bool_)


class Reads(enum.StrEnum):
    """What an operand of an operation is."""

    # A float64 array.
    ARRAY = enum.auto()
    # An array of booleans.
    MASK = enum.auto()
    # A number, the same for every element.
    NUMBER = enum.auto()


class Logic(enum.StrEnum):
    """The operations on masks, which `fuse.Op` has no names for."""

    AND = enum.auto()
    OR = enum.auto()
    NOT = enum.auto()


# How a callable on masks is written in a loop.
LOGIC = {np.logical_and: Logic.AND, np.bitwise_and: Logic.AND, operator.and_: Logic.AND,
         np.logical_or: Logic.OR, np.bitwise_or: Logic.OR, operator.or_: Logic.OR,
         np.logical_not: Logic.NOT, np.invert: Logic.NOT, operator.invert: Logic.NOT}
# The functions a loop calls NumPy's own inner loop for. All of them have one for float64 alone. `np.power` is not
# here: NumPy answers some exponents by another function.
CALLS = frozenset({np.log, np.exp, np.sin, np.cos, np.tan, np.tanh, np.arcsin, np.arccos, np.arctan, np.sinh,
                   np.cosh, np.log2, np.log10, np.log1p, np.expm1, np.exp2, np.cbrt, np.arctan2, np.hypot})
# The operations of `fuse.Op` a loop has an instruction for.
INSTRUCTIONS = frozenset({fuse.Op.ADD, fuse.Op.SUB, fuse.Op.MUL, fuse.Op.DIV, fuse.Op.MAX, fuse.Op.MIN, fuse.Op.NEG,
                          fuse.Op.ABS, fuse.Op.SQRT, fuse.Op.SQ, fuse.Op.FLOOR, fuse.Op.FRAC, fuse.Op.WHERE,
                          *fuse.MASKS})
# Name of the operation of a node that calls a function.
CALL = "call"


@dataclass
class Region:
    """One result and the nodes only it needs, by number."""

    # The number of the node the region gives the value of.
    root: int
    # The numbers of all its nodes, the root's among them.
    nodes: set[int] = field(default_factory=set)


def reads_as(arg: Any) -> Reads | None:
    """Say how a loop reads an operand.

    Args:
        arg: An operand as a node has it: a node, an `ndarray` or a number.

    Returns:
        A member of `Reads`, or None for what a loop does not read.
    """
    if fuse._is_number(arg, FLOAT64):
        return Reads.NUMBER
    if type(arg) is not Node and type(arg) is not np.ndarray:
        return None
    if not arg.shape:
        return Reads.NUMBER if arg.dtype == FLOAT64 or fuse.is_whole_number(arg, FLOAT64) else None
    if not graph.is_known(arg.shape) or not arg.dtype.isnative:
        return None
    return {FLOAT64: Reads.ARRAY, BOOLEAN: Reads.MASK}.get(arg.dtype)


def operation_of(node: Node) -> tuple[str, tuple, Any] | None:
    """Read a node as one operation of a loop, if it is one.

    Args:
        node: A pending node.

    Returns:
        (its name, its operands, the ufunc for a function that is called and None otherwise), or None.
    """
    if node.kind != rules.ELEMENTWISE or node.kwargs or not node.shape or not graph.is_known(node.shape):
        return None
    if node.dtype != FLOAT64 and node.dtype != BOOLEAN:
        return None
    logic = LOGIC.get(node.operation)
    if logic is not None:
        return (logic, node.args, None) if all(reads_as(arg) == Reads.MASK for arg in node.args) else None
    if node.operation in CALLS:
        name, args, function = CALL, node.args, node.operation
    else:
        found = fuse.operation_of(node, inexact=False)
        if found is None or found[0] not in INSTRUCTIONS:
            return None
        (name, args), function = found, None
    values = args
    if name == fuse.Op.WHERE:
        if len(args) != 3 or reads_as(args[0]) != Reads.MASK:
            return None
        values = args[1:]
    return (name, args, function) if all(reads_as(arg) in (Reads.ARRAY, Reads.NUMBER) for arg in values) else None


def find(todo: list[Node], fewest: int) -> list[Region]:
    """Find the regions of one computation.

    An inner node has the shape of its region: one of fewer elements would
    be computed again for every element it is spread over.

    Args:
        todo: The pending nodes about to be computed, newest first. The caller's one list of them.
        fewest: The fewest elements a region runs over.

    Returns:
        The regions of two operations or more, newest root first.
    """
    unread: dict[int, int] = {}
    uses = fuse.count_uses(todo, unread)
    held = fuse.held_among(todo, uses, unread)
    regions: dict[int, Region] = {}
    shapes: dict[int, tuple[int, ...]] = {}
    # For each node read so far, the regions of its readers; None among them for a reader in no region.
    readers: dict[int, set[int | None]] = {}
    for node in todo:
        number, home = node.number, None
        if operation_of(node) is not None:
            homes = readers.get(number, set())
            if number not in held and number not in unread and len(homes) == 1:
                (home,) = homes
                if home is not None and shapes[home] != node.shape:
                    home = None
            if home is None and node.dtype == FLOAT64 and fuse._elements(node.shape) >= fewest:
                home = number
                regions[home], shapes[home] = Region(home), node.shape
        if home is not None:
            regions[home].nodes.add(number)
        for arg in node.args:
            if type(arg) is Node:
                readers.setdefault(arg.number, set()).add(home)
    return [region for region in regions.values() if len(region.nodes) > 1]
