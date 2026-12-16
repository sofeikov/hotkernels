"""Times corpus programs with PEP 523 tape replay beside NumPy, eager install, and lazy fusion.

    uv run --group apps --group workloads python -m prototypes.lazy.programs.replay_time --size large

Each program is timed four ways, in alternating rounds, and the quickest run
of each way counts:

- **NumPy** is the program with plain `numpy` and nothing installed.
- **Installed** is the same eager program under `hotkernels.install()`.
- **Lazy + fuse** is the lazy stand-in with `fuse.enable()` under `hotkernels.install()`.
- **Replay** is the same lazy + fused run with `replay.enable()` as well.

Every way's result is verified bit for bit against plain NumPy before timing,
and the run stops if one differs. Replay is cleared at the start of each
program, and the warm-up runs needed to compile its tapes are not timed.

Timings are only meaningful on a native machine that is doing nothing else.
"""
from __future__ import annotations

import gc
import logging
import platform
import time
import warnings
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prototypes.lazy import array, fuse, get_lazy, replay
from prototypes.lazy.programs import corpus

log = logging.getLogger(__name__)

# Where the layer keeps its templates, and the template of this tool's table.
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
TABLE_TEMPLATE = "replay_time.txt.j2"
# Nanoseconds in a millisecond.
NS_PER_MS = 1e6
# The ways a program is timed.
NUMPY, INSTALLED, LAZY_FUSED, REPLAY = "numpy", "installed", "lazy_fused", "replay"
# The package's logger, silenced while installing and uninstalling per round.
PACKAGE = "hotkernels"

app = typer.Typer(add_completion=False)


@dataclass
class Row:
    """Everything measured for one program."""

    # The program's name and one line on its size.
    name: str
    size: str
    # Quickest run of each way, in nanoseconds, by the way's key.
    timings: dict[str, int] = field(default_factory=dict)
    # Replay hits and tapes compiled during the timed rounds of the replay way.
    replay_hits: int = 0
    replay_tapes: int = 0
    # Nanoseconds spent in the two replay warm-up runs that trace/compile tapes.
    warmup_ns: int = 0
    # Tape ops across the tapes compiled during warm-up.
    tape_ops: int = 0
    # Whether every way's result matched plain NumPy bit for bit.
    bit_exact: bool = False

    def ratio(self, slower: str, faster: str) -> float:
        """Return how many times quicker one way is than another.

        Args:
            slower: Key of the slower way.
            faster: Key of the faster way.

        Returns:
            The slower time divided by the faster time.
        """
        return self.timings[slower] / self.timings[faster]


def _values(result: Any) -> Iterator[Any]:
    """Yield the arrays and numbers in a program's result.

    Args:
        result: What a program returned.

    Yields:
        Each array or number, flattening tuples and lists.
    """
    if isinstance(result, (tuple, list)):
        for item in result:
            yield from _values(item)
    else:
        yield result


def _finish(result: Any) -> list[Any]:
    """Gather every lazy array in a result together, as the timing tools do.

    Args:
        result: What a program returned.

    Returns:
        The values as arrays and numbers.
    """
    return list(array.gather(*_values(result)))


def _same(first: list[Any], second: list[Any]) -> bool:
    """Say whether two runs gave the same results in type, shape, dtype, and bits.

    Args:
        first: One run's values.
        second: The other's.

    Returns:
        True when every value matches.
    """
    if len(first) != len(second):
        return False
    for one, other in zip(first, second):
        left, right = numpy.asarray(one), numpy.asarray(other)
        if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
            return False
    return True


def _run_way(program: corpus.Program, inputs: tuple[Any, ...], way: str, lazy_np: Any) -> list[Any]:
    """Run a program one way and return its values.

    The caller holds `hotkernels.enabled()` around every way except `NUMPY`.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        way: One of NUMPY, INSTALLED, LAZY_FUSED, or REPLAY.
        lazy_np: The stand-in namespace reused for every lazy run of the program,
            as a caller who writes `np = get_lazy()` once would reuse it.

    Returns:
        The program's results.
    """
    if way in (NUMPY, INSTALLED):
        return _finish(program.run(numpy, inputs))
    if way == LAZY_FUSED:
        fuse.enable(install=False)
        try:
            return _finish(program.run(lazy_np, inputs))
        finally:
            fuse.disable(keep_pool=True)
    if way == REPLAY:
        fuse.enable(install=False)
        replay.enable()
        try:
            return _finish(program.run(lazy_np, inputs))
        finally:
            replay.disable()
            fuse.disable(keep_pool=True)
    raise ValueError(f"unknown way {way!r}")


def measure(
    program: corpus.Program,
    size: str,
    runs: int,
    enabled: Callable[[], Any],
) -> Row:
    """Verify and time one program four ways in alternating rounds.

    Args:
        program: The program.
        size: The corpus size, SMALL or LARGE.
        runs: Number of alternating rounds; the quickest run of each way counts.
        enabled: Context-manager factory installing hotkernels for a block.

    Returns:
        The measured row.

    Raises:
        AssertionError: When a way's result differs from plain NumPy.
    """
    inputs = program.make(size)
    lazy_np = get_lazy()
    row = Row(program.name, program.sizes[size])
    replay.clear()
    try:
        expected = _finish(program.run(numpy, inputs))
        with enabled():
            for way in (INSTALLED, LAZY_FUSED):
                got = _run_way(program, inputs, way, lazy_np)
                assert _same(expected, got), f"{program.name}: {way} differs from plain NumPy"
                del got
            # Two replay warm-up runs compile the tapes before timing starts.
            before_warmup = replay.stats()
            for _ in range(2):
                started = time.perf_counter_ns()
                got = _run_way(program, inputs, REPLAY, lazy_np)
                row.warmup_ns += time.perf_counter_ns() - started
                assert _same(expected, got), f"{program.name}: replay differs from plain NumPy"
                del got
            after_warmup = replay.stats()
            row.tape_ops = after_warmup.get("tape_ops", 0) - before_warmup.get("tape_ops", 0)
            row.bit_exact = True
        del expected

        before = replay.stats()
        for _ in range(runs):
            gc.collect()
            started = time.perf_counter_ns()
            values = _run_way(program, inputs, NUMPY, lazy_np)
            taken = time.perf_counter_ns() - started
            del values
            if NUMPY not in row.timings or taken < row.timings[NUMPY]:
                row.timings[NUMPY] = taken
            with enabled():
                for way in (INSTALLED, LAZY_FUSED, REPLAY):
                    gc.collect()
                    started = time.perf_counter_ns()
                    values = _run_way(program, inputs, way, lazy_np)
                    taken = time.perf_counter_ns() - started
                    del values
                    if way not in row.timings or taken < row.timings[way]:
                        row.timings[way] = taken
        after = replay.stats()
        row.replay_hits = after["hits"] - before["hits"]
        row.replay_tapes = after["tapes_compiled"] - before["tapes_compiled"]
    finally:
        replay.disable()
        fuse.disable()
        fuse.clear_pool()
    return row


def render(rows: list[Row], size: str, runs: int) -> str:
    """Write the timing table as text.

    Args:
        rows: One row per measured program.
        size: The corpus size.
        runs: Number of alternating rounds.

    Returns:
        The rendered table.
    """
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return environment.get_template(TABLE_TEMPLATE).render(
        rows=rows,
        size=size,
        runs=runs,
        python=platform.python_version(),
        numpy_version=numpy.__version__,
        machine=platform.machine(),
        ns_per_ms=NS_PER_MS,
        numpy_way=NUMPY,
        installed=INSTALLED,
        lazy_fused=LAZY_FUSED,
        replay_way=REPLAY,
    ).strip("\n")


@app.command()
def main(
    size: str = typer.Option(corpus.LARGE, help="The size the programs are run at: small or large."),
    program: Optional[list[str]] = typer.Option(None, help="A program to time; may be given several times. Default: all."),
    runs: int = typer.Option(5, help="How many alternating rounds; the quickest run of each way counts."),
) -> None:
    """Time corpus programs with NumPy, installed, lazy fusion, and PEP 523 replay.

    Args:
        size: The corpus size to run at.
        program: The names of programs to time, or None for all available eager programs.
        runs: Number of alternating rounds per program.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(PACKAGE).setLevel(logging.WARNING)
    if not replay.supported():
        log.error("PEP 523 replay is not supported on this Python build")
        raise typer.Exit(1)
    if not fuse.enable(install=False):
        log.error("the fused kernels are not built: uv run python -m prototypes.lazy.build_fused")
        raise typer.Exit(1)
    fuse.disable()
    import hotkernels

    asked = corpus.by_name(list(program) if program else None)
    for each in asked:
        if not each.available:
            log.info("skipped %s: it needs %s (uv run --group apps ...)", each.name, ", ".join(each.requires))
    chosen = [each for each in asked if each.eager and each.available]
    enabled = partial(hotkernels.enabled)
    rows: list[Row] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for each in chosen:
            rows.append(measure(each, size, runs, enabled))
    log.info("%s", render(rows, size, runs))


if __name__ == "__main__":
    app()
