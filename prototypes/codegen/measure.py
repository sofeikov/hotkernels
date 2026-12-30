"""Times programs of the lazy layer's corpus with and without generated loops.

    uv run --group codegen python -m prototypes.codegen.measure veros_eos hdiff --threads 4

The ways are timed in turn, each round running the program once every way,
and the quickest run of each way counts, as in
`prototypes/lazy/programs/fusion_time.py`, whose docstring says why. Before
anything is timed the results are compared with NumPy's bit for bit.

Timings are only meaningful on a machine that is doing nothing else.
"""
from __future__ import annotations

import gc
import logging
import platform
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import typer

import hotkernels
from hotkernels.lazy import fuse, get_lazy
from prototypes.lazy.programs import corpus

from . import compiler, planner

log = logging.getLogger(__name__)

# The ways a program is run, as the keys of `Row.ms`.
NUMPY, KERNELS, LOOPS, EVERY = "numpy", "kernels", "loops", "every"
# Runs of each way before the first that is timed, which fill the buffer pool and the memory of plans.
WARM_UP = 3
# First runs that are timed, each with an empty cache of loops.
FIRST_RUNS = 5
# The programs with a region that takes more than one pass without a generated loop.
PROGRAMS = ("veros_eos", "veros_tke", "hdiff", "veros_isoneutral", "black_scholes", "attention")
TEMPLATES = Path(__file__).parent / "templates"
NANOSECONDS = 1e6  # in a millisecond

app = typer.Typer(add_completion=False)


@dataclass
class Row:
    """What was measured for one program."""

    # The program's name.
    name: str
    # Milliseconds of the quickest run, by way.
    ms: dict[str, float]
    # Milliseconds of the quickest first run with generated loops.
    first: float
    # Generated loops that ran in one run.
    ran: int
    # Operations computed in them.
    nodes: int

    @property
    def pays_in(self) -> str:
        """After how many runs compiling has cost less than it saved, or a dash when nothing is saved."""
        saved = self.ms[KERNELS] - self.ms[LOOPS]
        return f"{(self.first - self.ms[LOOPS]) / saved:.1f}" if self.ran and saved > 0 else "-"


def _flat(result: Any) -> list[np.ndarray]:
    """Compute every array of a program's results.

    Args:
        result: Arrays, lazy or not, in any nesting of tuples and lists.

    Returns:
        The arrays, one after another.
    """
    if isinstance(result, (tuple, list)):
        return [array for part in result for array in _flat(part)]
    return [np.asarray(result)]


def _way(way: str, threads: int) -> AbstractContextManager[Any]:
    """Return the block a way of running is in effect in.

    Args:
        way: One of `NUMPY`, `KERNELS`, `LOOPS` and `EVERY`.
        threads: How many threads may compute.

    Returns:
        A context manager.
    """
    if way == NUMPY:
        return nullcontext()
    if way == KERNELS:
        return _kernels(threads)
    return planner.enabled(threads=threads, always=way == EVERY, install=False, keep_pool=True)


class _kernels:
    """A block in which fusion is on and nothing is generated."""

    def __init__(self, threads: int) -> None:
        """Note how the block is to compute.

        Args:
            threads: How many threads may.
        """
        self.threads = threads

    def __enter__(self) -> None:
        """Turn fusion on."""
        if not fuse.enable(install=False, threads=self.threads):
            raise RuntimeError("fusion is not available")

    def __exit__(self, *error: object) -> None:
        """Turn it off, and keep freed arrays for the next block.

        Args:
            error: The exception that ends the block, if one does: not used.
        """
        fuse.disable(keep_pool=True)


def _time(program: corpus.Program, inputs: tuple, way: str, threads: int) -> float:
    """Run a program once.

    Args:
        program: The program.
        inputs: Its inputs.
        way: One of `NUMPY`, `KERNELS`, `LOOPS` and `EVERY`.
        threads: How many threads may compute.

    Returns:
        The milliseconds until all its results are computed.
    """
    with nullcontext() if way == NUMPY else hotkernels.enabled(), _way(way, threads):
        gc.collect()
        started = time.perf_counter_ns()
        _flat(program.run(np if way == NUMPY else get_lazy(), inputs))
        return (time.perf_counter_ns() - started) / NANOSECONDS


def _same(one: np.ndarray, other: np.ndarray) -> bool:
    """Say whether two arrays have the same bits, or the same values where they hold Python objects.

    Args:
        one: An array.
        other: Another.

    Returns:
        True when they do, and have the same type and shape.
    """
    if one.dtype != other.dtype or one.shape != other.shape:
        return False
    return one.tolist() == other.tolist() if one.dtype.hasobject else one.tobytes() == other.tobytes()


def _check(program: corpus.Program, size: str, threads: int) -> None:
    """Stop unless every way gives NumPy's bits.

    Raises:
        AssertionError: One does not.

    Args:
        program: The program.
        size: The size of its inputs.
        threads: How many threads may compute.
    """
    wanted = _flat(program.run(np, program.make(size)))
    for way in (KERNELS, LOOPS, EVERY):
        with hotkernels.enabled(), _way(way, threads):
            got = _flat(program.run(get_lazy(), program.make(size)))
        if len(got) != len(wanted) or not all(map(_same, got, wanted)):
            raise AssertionError(f"{program.name}: '{way}' does not give NumPy's results")


def measure(program: corpus.Program, size: str, threads: int, rounds: int) -> Row:
    """Time one program every way.

    Args:
        program: The program.
        size: The size of its inputs, `corpus.SMALL` or `corpus.LARGE`.
        threads: How many threads may compute.
        rounds: How many runs of each way are timed.

    Returns:
        What was measured.
    """
    _check(program, size, threads)
    inputs = program.make(size)
    firsts = []
    for _ in range(FIRST_RUNS):
        planner.reset()
        firsts.append(_time(program, inputs, LOOPS, threads))
    ran, nodes = planner.STATS.ran, planner.STATS.nodes
    times: dict[str, list[float]] = {way: [] for way in (NUMPY, KERNELS, LOOPS, EVERY)}
    for _ in range(WARM_UP + rounds):
        for way, taken in times.items():
            taken.append(_time(program, inputs, way, threads))
    return Row(program.name, {way: min(taken[WARM_UP:]) for way, taken in times.items()}, min(firsts), ran, nodes)


def _processor() -> str:
    """Return the processor's name, as Linux gives it."""
    found: Callable[[str], bool] = lambda line: line.startswith("model name")
    lines = filter(found, Path("/proc/cpuinfo").read_text().splitlines())
    return next(lines, f": {platform.machine()}").split(":", 1)[1].strip()


@app.command()
def main(names: list[str] = typer.Argument(None, help="Programs of the corpus. The ones with regions by default."),
         size: str = typer.Option(corpus.LARGE, help="The size of the inputs: small or large."),
         threads: int = typer.Option(1, help="How many threads may compute."),
         rounds: int = typer.Option(20, help="How many runs of each way are timed.")) -> None:
    """Time programs with NumPy, with the kernels, and with generated loops.

    Args:
        names: The programs' names, or none for `PROGRAMS`.
        size: The size of their inputs.
        threads: How many threads may compute.
        rounds: How many runs of each way are timed.
    """
    logging.basicConfig(format="%(message)s")
    log.setLevel(logging.INFO)
    if reason := compiler.unsupported():
        raise typer.BadParameter(reason)
    rows = [measure(program, size, threads, rounds) for program in corpus.by_name(list(names or PROGRAMS))]
    environment = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), undefined=jinja2.StrictUndefined,
                                     trim_blocks=False, lstrip_blocks=True)
    log.info(environment.get_template("measure.txt.j2").render(
        processor=_processor(), size=size, threads=threads, rounds=rounds, rows=rows))


if __name__ == "__main__":
    app()
