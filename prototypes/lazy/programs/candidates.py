"""Measures what each law the layer does not have could take of the corpus's time.

    uv run --group apps --group workloads python -m prototypes.lazy.programs.candidates --size large

docs/lazy-laws-design.md lists seven laws of the fusion literature that the
layer does not apply. A law is adopted with three things: its check, its
share of the corpus's time, and a timing of the layer with it. This tool is
the second. Each program of `corpus.py` is run with the lazy stand-in,
computed one node at a time with every call timed, as `mine.py` runs it.
Before each computation the nodes are looked at for the shape each law
would apply to, and the time NumPy then spends on the passes the law would
remove is counted under the law.

What is counted is a ceiling. It is the whole time of every pass a law could
fuse or leave out, as if doing so cost nothing, and a pass is counted under
every law that could take it. A law with next to nothing here has nothing to
gain on these programs; a law with something has that much at most.

Timings are only meaningful on a machine that is doing nothing else.
"""
from __future__ import annotations

import enum
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prototypes.lazy import evaluate, fuse, get_lazy, graph, rules
from prototypes.lazy.array import LazyArray
from prototypes.lazy.graph import Node
from prototypes.lazy.programs import corpus
from prototypes.lazy.programs.mine import _values

log = logging.getLogger(__name__)

# Where the layer keeps its templates, and the template of this tool's report.
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
REPORT_TEMPLATE = "candidates.txt.j2"
# Nanoseconds in a millisecond.
NS_PER_MS = 1e6
# How many of a program's lines a law applies on are listed under it.
PLACES_SHOWN = 3


class Candidate(enum.StrEnum):
    """A law of the literature that the layer does not apply, by the name the design gives it."""

    # A producer read twice is computed once, in the loop that serves both readers.
    TWO_READERS = "two-readers"
    # An array of one value is a number to a kernel.
    CONSTANT_ARRAY = "constant-array"
    # `np.arange` and `np.linspace` are never written to memory.
    INDEX_PRODUCER = "index-producer"
    # Of an expression that is then indexed, only the elements asked for are computed.
    ON_DEMAND = "on-demand"
    # A running total of an expression is one pass.
    MAP_SCAN = "map-scan"
    # A sum of an expression along an axis is one pass.
    AXIS_FOLD = "axis-fold"
    # A selection between two results of one function is made before the function is called.
    SELECT_FIRST = "select-first"


# The stand-in's functions that give an array of one value, and those that give evenly spaced values.
CONSTANT_MAKERS = frozenset({"zeros", "ones", "full", "zeros_like", "ones_like", "full_like"})
INDEX_MAKERS = frozenset({"arange", "linspace"})
# The reductions a fold along an axis would take, by the node's name.
FOLDS = frozenset({fuse.Op.SUM, fuse.Op.MEAN})


@dataclass
class Stake:
    """What one law could take of one program."""

    # How many times its shape was met.
    count: int = 0
    # Nanoseconds NumPy spent on the passes the law would remove.
    ns: float = 0.0
    # The lines it was met on, as "file.py:12" -> nanoseconds.
    places: dict[str, float] = field(default_factory=dict)


@dataclass
class ProgramStakes:
    """What mining one program found."""

    # The program.
    name: str
    # Nanoseconds spent computing all of its nodes.
    total_ns: int = 0
    # What each law could take.
    stakes: dict[Candidate, Stake] = field(default_factory=lambda: {each: Stake() for each in Candidate})

    def share(self, candidate: Candidate) -> float:
        """Return one law's ceiling as a share of the program's computing time, in percent.

        Args:
            candidate: The law.

        Returns:
            The share.
        """
        return 100.0 * self.stakes[candidate].ns / self.total_ns if self.total_ns else 0.0


class _Tagging:
    """The stand-in for `numpy` with its makers of constant and of evenly spaced arrays watched."""

    def __init__(self, module: Any, made: dict[int, Candidate]) -> None:
        """Wrap the lazy stand-in.

        Args:
            module: The lazy stand-in for `numpy`.
            made: Filled with the number of each node such a maker gives -> the law that would not write it.
        """
        self._module = module
        self._made = made

    def __getattr__(self, name: str) -> Any:
        """Give the stand-in's attribute, a maker wrapped so that what it makes is noted.

        Args:
            name: The attribute's name.

        Returns:
            The attribute.
        """
        found = getattr(self._module, name)
        if name in CONSTANT_MAKERS:
            return self._noting(found, Candidate.CONSTANT_ARRAY)
        if name in INDEX_MAKERS:
            return self._noting(found, Candidate.INDEX_PRODUCER)
        return found

    def _noting(self, maker: Any, candidate: Candidate) -> Any:
        """Wrap a maker.

        Args:
            maker: The stand-in's function.
            candidate: The law that would not write what it makes.

        Returns:
            A function that calls the maker and notes the node of the array it gives.
        """
        def make(*args: Any, **kwargs: Any) -> Any:
            """Call the maker and note its result."""
            result = maker(*args, **kwargs)
            if isinstance(result, LazyArray):
                self._made[result._node.number] = candidate
            return result
        return make


class _Miner:
    """Watches one program's computations: the planner and the meter of `evaluate` for the length of its run."""

    def __init__(self, name: str, made: dict[int, Candidate]) -> None:
        """Start on one program.

        Args:
            name: The program's name.
            made: Node number -> the law that would not write that array, as `_Tagging` fills it.
        """
        self.found = ProgramStakes(name)
        self._made = made
        # For each node about to be computed, the laws that would take its pass, each with the share of the pass.
        self._claims: dict[int, list[tuple[Candidate, float]]] = {}

    def plan(self, todo: list[Node]) -> None:
        """Look at one computation's nodes for the shapes the laws apply to, and plan nothing.

        Args:
            todo: The pending nodes about to be computed.
        """
        self._claims = {}
        uses = fuse.count_uses(todo)
        held = fuse.held_among(todo, uses)
        taking = {node.number for node in todo}
        readers: dict[int, list[Node]] = {}
        for node in todo:
            for arg in node.args:
                if type(arg) is Node:
                    readers.setdefault(arg.number, []).append(node)
        for node in todo:
            self._look(node, uses, held, taking, readers)

    def _claim(self, node: Node, candidate: Candidate, share: float = 1.0) -> None:
        """Note that a law would take a node's pass.

        Args:
            node: The node whose call NumPy would not have to make by itself.
            candidate: The law.
            share: The part of the pass it would take, from 0 to 1.
        """
        self._claims.setdefault(node.number, []).append((candidate, share))

    def _look(self, node: Node, uses: dict[int, int], held: set[int], taking: set[int],
              readers: dict[int, list[Node]]) -> None:
        """Note the laws that would take one node's pass, or the pass of what it reads.

        Args:
            node: A node about to be computed.
            uses: Node number -> how often the computation's nodes read it.
            held: The numbers of the nodes something outside the computation will want.
            taking: The numbers of the nodes about to be computed.
            readers: Node number -> the nodes of the computation that read it.
        """
        if _kernels(node):
            if uses.get(node.number, 0) >= 2 and any(_kernels(reader) and reader.shape == node.shape
                                                    for reader in readers.get(node.number, ())):
                self._claim(node, Candidate.TWO_READERS)
            for arg in node.args:
                made = self._made.get(arg.number) if type(arg) is Node else None
                if made is not None and arg.shape and arg.shape[-1] == node.shape[-1]:
                    self._claim(node, made)
        source = node.args[0] if node.args and type(node.args[0]) is Node else None
        once = source is not None and source.number in taking and uses.get(source.number) == 1 and _kernels(source)
        alone = once and source.number not in held
        # A view's node refers to the node it is a view of, so what a view reads always counts as held: whether
        # the program holds it too cannot be told here, and it is counted as if not, which a ceiling may.
        if (once and node.kind in (rules.INDEXING, rules.VIEW) and graph.is_known(node.shape)
                and _elements(node.shape) < _elements(source.shape)):
            self._claim(source, Candidate.ON_DEMAND, 1.0 - _elements(node.shape) / _elements(source.shape))
        if alone and node.kind == rules.SCAN and node.dtype == fuse.FLOAT64:
            self._claim(source, Candidate.MAP_SCAN)
        if (alone and node.kind == rules.REDUCTION and node.name in FOLDS and node.dtype == fuse.FLOAT64
                and node.shape and not fuse._summed_along_short_rows(node)):
            self._claim(source, Candidate.AXIS_FOLD)
        if node.operation is np.where and len(node.args) == 3:
            first, second = node.args[1], node.args[2]
            if (type(first) is Node and type(second) is Node and first.number in taking and second.number in taking
                    and first.operation is second.operation and first.operation is not None
                    and first.kind == rules.ELEMENTWISE and len(first.args) == 1 and len(second.args) == 1
                    and uses.get(first.number) == 1 and uses.get(second.number) == 1
                    and first.number not in held and second.number not in held):
                self._claim(first, Candidate.SELECT_FIRST)

    def measure(self, node: Node, ns: int) -> None:
        """Count the time of one call under every law that would take its pass.

        Args:
            node: The node, computed.
            ns: Nanoseconds its call took.
        """
        self.found.total_ns += ns
        for candidate, share in self._claims.get(node.number, ()):
            stake = self.found.stakes[candidate]
            stake.count += 1
            stake.ns += ns * share
            if node.origin is not None:
                place = f"{Path(node.origin.filename).name}:{node.origin.lineno}"
                stake.places[place] = stake.places.get(place, 0.0) + ns * share


def _kernels(node: Node) -> bool:
    """Say whether a node is an operation a fused kernel makes, on a float64 array.

    Args:
        node: A pending node.

    Returns:
        True for an operation of a pattern that gives a float64 array with a dimension.
    """
    return bool(node.shape) and node.dtype == fuse.FLOAT64 and fuse.operation_of(node) is not None


def _elements(shape: tuple[int, ...]) -> int:
    """Count the elements of a shape.

    Args:
        shape: A shape whose lengths are all known.

    Returns:
        The product of its lengths, and 1 for no dimension.
    """
    count = 1
    for length in shape:
        count *= length
    return count


def stakes_of(program: corpus.Program, size: str) -> ProgramStakes:
    """Run one program lazily, node by node, and count what each law could take.

    Args:
        program: The program.
        size: `corpus.SMALL` or `corpus.LARGE`.

    Returns:
        What was found.
    """
    inputs = program.make(size)
    made: dict[int, Candidate] = {}
    miner = _Miner(program.name, made)
    planner, meter = evaluate.planner, evaluate.meter
    evaluate.planner, evaluate.meter = miner.plan, miner.measure
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for value in _values(program.run(_Tagging(get_lazy(), made), inputs)):
                if isinstance(value, LazyArray):
                    value.gather()
    finally:
        evaluate.planner, evaluate.meter = planner, meter
    return miner.found


def render(found: list[ProgramStakes], size: str) -> str:
    """Write the report as text.

    Args:
        found: What mining each program found.
        size: The size the programs were run at.

    Returns:
        A table of each law's ceiling in each program, and the lines each law was met on most.
    """
    places = {candidate: sorted(((f"{each.name} {place}", ns) for each in found
                                 for place, ns in each.stakes[candidate].places.items()),
                                key=lambda item: item[1], reverse=True)[:PLACES_SHOWN]
              for candidate in Candidate}
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                              lstrip_blocks=True)
    return environment.get_template(REPORT_TEMPLATE).render(
        found=found, size=size, candidates=list(Candidate), places=places, ns_per_ms=NS_PER_MS).strip("\n")


def main(size: str = typer.Option(corpus.LARGE, help="The size the programs are run at: small or large."),
         program: list[str] = typer.Option(None, help="A program to mine; may be given several times. Default: all.")) -> None:
    """Mine the corpus for the laws the layer does not have, and print what each could take.

    Args:
        size: The size the programs are run at.
        program: The names of the programs to mine, or none for all of them.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asked = corpus.by_name(list(program) if program else None)
    for each in asked:
        if not each.available:
            log.info("skipped %s: it needs %s (uv run --group apps ...)", each.name, ", ".join(each.requires))
    log.info("%s", render([stakes_of(each, size) for each in asked if each.available], size))


if __name__ == "__main__":
    typer.run(main)
