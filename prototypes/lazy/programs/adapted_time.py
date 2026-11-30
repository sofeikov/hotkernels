"""Times each adapted program against the program as published, six ways in turn.

    uv run --group apps --group workloads --group codebases python -m prototypes.lazy.programs.adapted_time --size large

For each module of `adapted/`, the original program and its adapted version
are each run three ways: on plain NumPy, eagerly under `hotkernels.install()`,
and lazily with fusion under `install()`. The headline is the adapted fused
run against the original on plain NumPy: what a user gets who adapts the
program and runs it with the package. Beside it stand the original fused
run, which is what the program gains as published, and the adapted program
on plain NumPy, which says how much of the gain the adaptation is worth
without the package.

Before anything is timed, the adapted program's results are compared bit for
bit with the original's: on plain NumPy, eagerly under `install()`, and
fused under `install()` against the original's eager run under `install()`.
The run stops if any differ.

The six ways are timed in turn, round after round, and the quickest run of
each counts, as `fusion_time` does; which of the two versions runs first
changes every round. Timings are only meaningful on a machine that is doing
nothing else.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prototypes.lazy import fuse
from prototypes.lazy.programs import corpus
from prototypes.lazy.programs.adapted import Adaptation, adaptations
from prototypes.lazy.programs.fusion_time import (FUSED, NUMPY, PACKAGE, TEMPLATES, Timing, _quicker, _run, _same,
                                                  quickest)

log = logging.getLogger(__name__)

# The template of this tool's tables, among the layer's templates.
TABLE_TEMPLATE = "adapted_time.txt.j2"
# Nanoseconds in a millisecond.
NS_PER_MS = 1e6
# The eager run under `hotkernels.install()`, as a key of `Row.original` and `Row.adapted`.
INSTALLED = "installed"
# The three ways each version is timed, in the order of a round: plain NumPy, then the two under `install()`.
WAYS = (NUMPY, INSTALLED, FUSED)

app = typer.Typer(add_completion=False)


@dataclass
class Row:
    """Everything measured for one program and its adapted version."""

    # The program's name and one line on its size.
    name: str
    size: str
    # The changes made, one line each.
    changes: tuple[str, ...]
    # The quickest run of the original and of the adapted program, by NUMPY, INSTALLED and FUSED.
    original: dict[str, Timing] = field(default_factory=dict)
    adapted: dict[str, Timing] = field(default_factory=dict)

    def gain(self, timings: dict[str, Timing], way: str) -> float:
        """Return how many times quicker one run is than the original on plain NumPy.

        Args:
            timings: `self.original` or `self.adapted`.
            way: NUMPY, INSTALLED or FUSED.

        Returns:
            The original's NumPy time over that run's time.
        """
        return self.original[NUMPY].total_ns / timings[way].total_ns


def _once(program: corpus.Program, inputs: tuple, way: str, enabled: Callable[[], Any]) -> Timing:
    """Time one run of a program one way.

    Args:
        program: The program, original or adapted.
        inputs: What the original's `make` returned.
        way: NUMPY, INSTALLED or FUSED.
        enabled: `hotkernels.enabled`: a block inside which the single-operation kernels are installed.

    Returns:
        The run's times.
    """
    if way == NUMPY:
        return quickest(program, inputs, NUMPY, 1)
    with enabled():
        return quickest(program, inputs, NUMPY if way == INSTALLED else FUSED, 1)


def check(adaptation: Adaptation, inputs: tuple, enabled: Callable[[], Any]) -> None:
    """Hold the adapted program's results to the original's, bit for bit, every way.

    Args:
        adaptation: The program and its adapted version.
        inputs: What the original's `make` returned.
        enabled: `hotkernels.enabled`.

    Raises:
        AssertionError: When a run of the adapted program does not give the original's results.
    """
    original, adapted = adaptation.original, adaptation.adapted
    expected = _run(original, inputs, NUMPY)
    assert _same(expected, _run(adapted, inputs, NUMPY)), f"{adapted.name}: on plain NumPy the results are not the original's"
    del expected
    with enabled():
        served = _run(original, inputs, NUMPY)
        assert _same(served, _run(adapted, inputs, NUMPY)), f"{adapted.name}: under install() the results are not the original's"
        assert _same(served, _run(adapted, inputs, FUSED)), f"{adapted.name}: fused under install() the results are not the original's"
        assert _same(served, _run(original, inputs, FUSED)), f"{original.name}: fused under install() the results are not the eager program's"


def measure(adaptation: Adaptation, size: str, runs: int, enabled: Callable[[], Any]) -> Row:
    """Check one adapted program and time it and its original, six ways in turn.

    Args:
        adaptation: The program and its adapted version.
        size: `corpus.SMALL` or `corpus.LARGE`.
        runs: How many rounds; each times every way of both versions once.
        enabled: `hotkernels.enabled`.

    Returns:
        The program's row.
    """
    original, adapted = adaptation.original, adaptation.adapted
    inputs = original.make(size)
    check(adaptation, inputs, enabled)
    row = Row(original.name, original.sizes[size], adaptation.changes)
    versions = [(original, row.original), (adapted, row.adapted)]
    for round_ in range(runs):
        # Which version goes first changes every round. Run always second, an unchanged copy of `veros_eos` read
        # 1.06x quicker fused than the original it copies: the run just after another of the same program finds
        # the process and its allocator in the state the first left.
        order = versions if round_ % 2 == 0 else versions[::-1]
        for way in WAYS:
            for program, timings in order:
                timings[way] = _quicker(timings.get(way), _once(program, inputs, way, enabled))
    return row


def render(rows: list[Row], size: str, runs: int) -> str:
    """Write the table as text.

    Args:
        rows: One row per program.
        size: The size the programs were run at.
        runs: How many rounds each timing is the quickest of.

    Returns:
        The table and the changes made.
    """
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                              lstrip_blocks=True)
    return environment.get_template(TABLE_TEMPLATE).render(
        rows=rows, size=size, runs=runs, ns_per_ms=NS_PER_MS, numpy=NUMPY, installed=INSTALLED, fused=FUSED).strip("\n")


@app.command()
def main(size: str = typer.Option(corpus.LARGE, help="The size the programs are run at: small or large."),
         program: list[str] = typer.Option(None, help="An original program's name; may be given several times. "
                                                      "Default: every program that has an adapted version."),
         runs: int = typer.Option(5, help="How many rounds; the quickest run of each way counts.")) -> None:
    """Check and time the adapted programs against the originals, and print the table.

    Args:
        size: The size the programs are run at.
        program: The names of the original programs, or none for all that have an adapted version.
        runs: How many rounds.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(PACKAGE).setLevel(logging.WARNING)
    if not fuse.enable(install=False):
        log.error("the fused kernels are not built: uv run python -m prototypes.lazy.build_fused")
        raise typer.Exit(1)
    fuse.disable()
    import hotkernels
    chosen = []
    for adaptation in adaptations(list(program) if program else None):
        if adaptation.original.available:
            chosen.append(adaptation)
        else:
            log.info("skipped %s: it needs %s", adaptation.original.name, ", ".join(adaptation.original.requires))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = [measure(each, size, runs, hotkernels.enabled) for each in chosen]
    log.info("%s", render(rows, size, runs))


if __name__ == "__main__":
    app()
