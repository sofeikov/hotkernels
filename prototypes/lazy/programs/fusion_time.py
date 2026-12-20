"""Times each program of the corpus four ways: NumPy, and with hotkernels installed eagerly, lazily and fused.

    uv run --group apps python -m prototypes.lazy.programs.fusion_time --size large

`hotkernels.install()` is in effect for everything but the first way, since
that is how the package is used: each NumPy call it has a kernel for is
served by the kernel. For each program:

- **NumPy** is the program as it is, with `import numpy as np` and nothing
  installed. It is what every other way is measured against.
- **Installed** is the same eager program after `hotkernels.install()`, one
  operation at a time, with no graph. It is what the package gives today,
  and what a lazy run has to beat to be worth its graph.
- **Lazy** is the same program with the stand-in for `np`, its graph
  computed one node at a time, each with the call the program wrote.
- **Fused** is the lazy run with `fuse.enable()` (and `replay.enable()` by
  default when supported, controlled by `--replay/--no-replay`): expressions
  the library has kernels for are computed by one kernel call each, and hot
  functions/loops are replayed through PEP 523 tapes. Its time against
  NumPy's is the figure the layer is judged by.

The results of the three installed ways are compared bit for bit before
anything is printed, and the run stops if they differ.

A lazy run's time is split in two. *Computing* is the time inside the
layer's two computing functions: NumPy's calls or the kernels', and for a
fused run the planning before them, which is given by itself as well.
*Building* is everything else: the program's own Python, writing the nodes,
and whatever NumPy computes at once. With `--plain` the lazy and the fused
run are also timed with nothing installed, which says what the graph and
its kernels do by themselves.

A second table says what the graphs were: how many, how large, how many
expressions were found in them, how many nodes a kernel computed in place of
a NumPy call, how many calls and writes the fused run made at once instead
of writing a node, how many deferred writes it made in place, and how many
bytes of results were written to memory each way.

The ways are timed in turn: each round runs the program once every way, in
the order above, and the quickest run of each way counts. Timed one way
after another, whatever lasts a few seconds falls on all the runs of one
way and none of the next: a slow stretch of a machine that is doing
something else, or a state of the process, which made the way timed first,
NumPy's, the slowest by 5% to 14% on some programs of large temporaries.
`--one-after-another` asks for that order, every run of one way before the
first of the next; it is how the tables taken before issue 323 were timed.

Nothing of a program's results is kept while a run is timed. On Linux the C
library gives freed memory back to the system, and a program of large
temporaries spends a quarter of its time on new pages; one array left alive
above the rest keeps the memory under it, and every run after that is as
much quicker. docs/lazy-codebases-findings.md has the figures.

With `--history DIR` the run is also written to
`DIR/fusion-history/<machine>/`, one file per run, for the `perf-history`
branch and the site's "Over time" page (docs/fusion-history-design.md). A
program whose results differ is then recorded as such and the others are
still timed; the tool exits with an error once the file is written.

Timings are only meaningful on a machine that is doing nothing else.
"""
from __future__ import annotations

import gc
import importlib
import json
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from delivery import history as H
from delivery import timing as T
from prototypes.lazy import array, evaluate, fuse, get_lazy, graph, replay, rules
from prototypes.lazy.graph import Node
from prototypes.lazy.programs import corpus
from prototypes.lazy.programs import memory as mem

log = logging.getLogger(__name__)

# Where the layer keeps its templates, and the template of this tool's tables.
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
TABLE_TEMPLATE = "fusion_time.txt.j2"
# Nanoseconds in a millisecond, and bytes in a megabyte.
NS_PER_MS, BYTES_PER_MB = 1e6, 1e6
# The ways a program is run: eagerly, lazily node by node, and lazily with fusion.
NUMPY, LAZY, FUSED = "numpy", "lazy", "fused"
# The eager run under `hotkernels.install()`, as a key of `Row.timings`.
INSTALLED = "installed"
# The package's logger. It says at INFO that it was installed and uninstalled, which timing in turn does once a
# round for every program; the tool lets only its warnings through.
PACKAGE = "hotkernels"
# The file name a machine gets when its processor's name gives none.
UNKNOWN_MACHINE = "unknown-machine"
# Exit status when a program's lazy or fused results differed from the eager program's.
EXIT_DIFFERED = 1

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class Timing:
    """The quickest of several runs of a program one way."""

    # Nanoseconds from the start of the program to its last result.
    total_ns: int
    # Of that, nanoseconds inside the layer's computing functions. 0 for NumPy.
    computing_ns: int = 0
    # Of that, nanoseconds planning the computations. 0 unless fused.
    planning_ns: int = 0

    @property
    def building_ns(self) -> int:
        """Nanoseconds outside the computing functions: the program's Python, the nodes, calls made at once."""
        return self.total_ns - self.computing_ns


@dataclass
class Shape:
    """What a program's graphs were, from one run that is not timed."""

    # Operations deferred, computations made, the nodes of the largest computation.
    deferred: int = 0
    graphs: int = 0
    largest_graph: int = 0
    # The elements of the largest array a node gave.
    largest_node: int = 0
    # Bytes of new arrays the nodes' calls wrote: results that own their memory. A write into an array that
    # exists is not counted: its node holds that array, whether it was written in place or copied first.
    written: int = 0
    # Calls and writes made as the program wrote them, without a node (`array.at_once_below`).
    at_once: int = 0
    written_at_once: int = 0
    # Deferred writes computed into the array's own memory, and into a copy of it.
    in_place: int = 0
    copied: int = 0


@dataclass
class Row:
    """Everything measured for one program."""

    # The program's name and one line on its size.
    name: str
    size: str
    # The quickest run each way, by NUMPY, INSTALLED, LAZY and FUSED: the last three under `hotkernels.install()`.
    timings: dict[str, Timing] = field(default_factory=dict)
    # The lazy ways with nothing installed, by LAZY and FUSED, when asked for.
    plain: dict[str, Timing] = field(default_factory=dict)
    # What the graphs were, node by node and fused.
    lazy: Shape = field(default_factory=Shape)
    fused: Shape = field(default_factory=Shape)
    # What fusion did in the fused run that was not timed.
    stats: fuse.Stats = field(default_factory=fuse.Stats)
    # Replay hits recorded across the timed rounds of the fused run.
    replay_hits: int = 0

    def ratio(self, slower: str, faster: str) -> float:
        """Return how many times quicker one way is than another."""
        return self.timings[slower].total_ns / self.timings[faster].total_ns


def _values(result: Any) -> Iterator[Any]:
    """List the arrays and numbers in a program's result, whatever tuples and lists they are in.

    Args:
        result: What a program returned.

    Yields:
        Each array or number.
    """
    if isinstance(result, (tuple, list)):
        for item in result:
            yield from _values(item)
    else:
        yield result


def _finish(result: Any) -> list:
    """Gather every lazy array of a program's result, all in one walk of the graph.

    One walk and not one for each array: a write into an array is made in
    place only when nothing still waits to read what the array held, and
    with the results asked for one at a time the operations behind a later
    result are still waiting while an earlier one is computed.

    Args:
        result: What a program returned.

    Returns:
        The values, as `ndarray`s and numbers.
    """
    return list(array.gather(*_values(result)))


def _run(program: corpus.Program, inputs: tuple, way: str, keep_pool: bool = False,
         lazy_np: Any = None, use_replay: bool = False, threads: int | None = None) -> list:
    """Run a program one way, to its values.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        way: NUMPY, LAZY or FUSED.
        keep_pool: Whether to keep the fused buffer pool warm when disabling
            fusion at the end of a fused run, for alternating rounds of one
            program.
        lazy_np: Optional `LazyNumPy` stand-in to reuse across runs, preserving
            object identity for PEP 523 replay module guards.
        use_replay: Whether to enable PEP 523 tape replay during a FUSED run.
        threads: Optional worker thread count forwarded to `fuse.enable`.

    Returns:
        Its results as `ndarray`s and numbers.
    """
    if way == NUMPY:
        return _finish(program.run(numpy, inputs))
    stand_in = get_lazy() if lazy_np is None else lazy_np
    if way == FUSED:
        fuse.enable(install=False, threads=threads)  # `measure` sees to what is installed for each way.
        if use_replay:
            replay.enable()
    try:
        return _finish(program.run(stand_in, inputs))
    finally:
        if way == FUSED:
            if use_replay:
                replay.disable()
            fuse.disable(keep_pool=keep_pool)


def _same(first: list, second: list) -> bool:
    """Say whether two runs gave the same results, in type, shape and bits.

    Args:
        first: One run's values.
        second: The other's.

    Returns:
        True when they match value for value.
    """
    if len(first) != len(second):
        return False
    for one, other in zip(first, second):
        one, other = numpy.asarray(one), numpy.asarray(other)
        if one.dtype != other.dtype or one.shape != other.shape or one.tobytes() != other.tobytes():
            return False
    return True


def quickest(program: corpus.Program, inputs: tuple, way: str, runs: int, *,
             lazy_np: Any = None, use_replay: bool = False) -> Timing:
    """Time a program one way several times and keep the quickest run.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        way: NUMPY, LAZY or FUSED.
        runs: How many times to run it.
        lazy_np: Optional `LazyNumPy` stand-in to reuse across runs.
        use_replay: Whether to enable PEP 523 tape replay during a FUSED run.

    Returns:
        The quickest run's times.
    """
    best: Timing | None = None
    for _ in range(runs):
        gc.collect()
        evaluate.CLOCK.reset()
        fuse.STATS.reset()
        started = time.perf_counter_ns()
        values = _run(program, inputs, way, keep_pool=True, lazy_np=lazy_np, use_replay=use_replay)
        taken = Timing(time.perf_counter_ns() - started, evaluate.CLOCK.ns, fuse.STATS.planning_ns)
        del values
        if best is None or taken.total_ns < best.total_ns:
            best = taken
    assert best is not None
    return best


def _time_one(program: corpus.Program, inputs: tuple, way: str, runs: int,
              lazy_np: Any, use_replay: bool) -> Timing:
    """Call `quickest` with its four-argument signature unless lazy stand-in or replay options are set.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        way: NUMPY, LAZY or FUSED.
        runs: How many times to run it.
        lazy_np: Optional `LazyNumPy` stand-in to reuse across runs.
        use_replay: Whether to enable PEP 523 tape replay during the run.

    Returns:
        The quickest run's times.
    """
    # Keep the 4-positional-argument call when neither option is set so test_lazy_timing's monkeypatch works.
    if lazy_np is None and not use_replay:
        return quickest(program, inputs, way, runs)
    return quickest(program, inputs, way, runs, lazy_np=lazy_np, use_replay=use_replay)


def shape_of(program: corpus.Program, inputs: tuple, way: str,
             lazy_np: Any = None, use_replay: bool = False) -> tuple[Shape, fuse.Stats, list]:
    """Run a program lazily once, not timed, and note what its graphs were.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        way: LAZY or FUSED.
        lazy_np: Optional `LazyNumPy` stand-in to reuse across runs.
        use_replay: Whether to enable PEP 523 tape replay during a FUSED run.

    Returns:
        (what the graphs were, what fusion did, the program's values).
    """
    shape = Shape()

    def note(node: Node, _ns: int) -> None:
        """Count what one call wrote."""
        value = node.value
        if isinstance(value, numpy.ndarray):
            shape.largest_node = max(shape.largest_node, value.size)
            if value.flags.owndata and node.kind != rules.WRITE:
                shape.written += value.nbytes

    evaluate.CLOCK.reset()
    fuse.STATS.reset()
    evaluate.WRITES.update(in_place=0, copied=0)
    made, wrote = array.at_once_counts()
    before, evaluate.meter = graph.COUNTS.deferred, note
    try:
        values = _run(program, inputs, way, keep_pool=True, lazy_np=lazy_np, use_replay=use_replay)
    finally:
        evaluate.meter = None
    shape.deferred = graph.COUNTS.deferred - before
    shape.at_once, shape.written_at_once = array.at_once_counts()[0] - made, array.at_once_counts()[1] - wrote
    shape.in_place, shape.copied = evaluate.WRITES["in_place"], evaluate.WRITES["copied"]
    shape.graphs, shape.largest_graph = evaluate.CLOCK.computations, evaluate.CLOCK.largest
    stats = fuse.Stats(**vars(fuse.STATS))
    stats.calls = dict(stats.calls)
    return shape, stats, values


def _quicker(first: Timing | None, second: Timing) -> Timing:
    """Return the quicker of two runs.

    Args:
        first: A run, or None when there is none yet.
        second: Another run.

    Returns:
        `second` when it took less time or there is no `first`.
    """
    return second if first is None or second.total_ns < first.total_ns else first


def alternately(program: corpus.Program, inputs: tuple, runs: int, enabled: Callable[[], Any],
                plain: bool, *, lazy_np: Any = None, use_replay: bool = False) -> tuple[dict[str, Timing], dict[str, Timing]]:
    """Time a program every way in turn, round after round, and keep the quickest run of each way.

    Timed one way after another, whatever lasts a few seconds falls on all the runs of one way: a slow stretch
    of a machine that is doing something else, or a state of the process and its allocator. The way timed first,
    NumPy's, was 5% to 14% slower for it on prysm's program and on `veros_tke`, and the eager program read as
    gaining from kernels that took none of its calls (docs/lazy-codebases-findings.md, "Issue 323"). In turn,
    every way meets the same machine and the same process in every round.

    Args:
        program: The program.
        inputs: What `program.make` returned.
        runs: How many rounds; each times every way once.
        enabled: `hotkernels.enabled`: a block inside which the single-operation kernels are installed.
        plain: Whether to time the lazy ways with nothing installed as well.
        lazy_np: Optional `LazyNumPy` stand-in to reuse across runs.
        use_replay: Whether to enable PEP 523 tape replay during the FUSED way.

    Returns:
        (the quickest run by NUMPY, INSTALLED, LAZY and FUSED, the last three installed; the quickest by LAZY and
        FUSED with nothing installed, empty unless `plain`).
    """
    timings: dict[str, Timing] = {}
    bare: dict[str, Timing] = {}
    for _ in range(runs):
        timings[NUMPY] = _quicker(timings.get(NUMPY), _time_one(program, inputs, NUMPY, 1, None, False))
        with enabled():
            timings[INSTALLED] = _quicker(timings.get(INSTALLED), _time_one(program, inputs, NUMPY, 1, None, False))
            for way in (LAZY, FUSED):
                timings[way] = _quicker(timings.get(way),
                                        _time_one(program, inputs, way, 1, lazy_np, use_replay and way == FUSED))
        for way in (LAZY, FUSED) if plain else ():
            bare[way] = _quicker(bare.get(way),
                                 _time_one(program, inputs, way, 1, lazy_np, use_replay and way == FUSED))
    return timings, bare


def measure(program: corpus.Program, size: str, runs: int, enabled: Callable[[], Any], plain: bool,
            alternate: bool = True, use_replay: bool = True) -> Row:
    """Measure one program every way.

    Args:
        program: The program.
        size: `corpus.SMALL` or `corpus.LARGE`.
        runs: How many times each way is timed; the quickest counts.
        enabled: `hotkernels.enabled`: a block inside which the single-operation kernels are installed.
        plain: Whether to time the lazy ways with nothing installed as well.
        alternate: Whether the ways are timed in turn, round after round (`alternately`), and not one after another.
        use_replay: Whether to enable PEP 523 tape replay during the FUSED way when supported.

    Returns:
        The program's row.

    Raises:
        AssertionError: When a lazy run's results are not the eager program's bit for bit, with the kernels
            installed or without.
    """
    inputs = program.make(size)
    row = Row(program.name, program.sizes[size])
    active_replay = use_replay and replay.supported()
    lazy_np = get_lazy()
    if active_replay:
        replay.clear()
    try:
        if not alternate:
            row.timings[NUMPY] = quickest(program, inputs, NUMPY, runs)
        with enabled():
            served = _run(program, inputs, NUMPY)
            row.lazy, _, lazily = shape_of(program, inputs, LAZY, lazy_np=lazy_np)
            row.fused, row.stats, fused = shape_of(program, inputs, FUSED, lazy_np=lazy_np, use_replay=active_replay)
            assert _same(served, lazily), f"{program.name}: under hotkernels.install() the lazy run does not give the eager program's results"
            assert _same(served, fused), f"{program.name}: under hotkernels.install() the fused run does not give the eager program's results"
            if active_replay:
                # A second warm-up call reaches DEFAULT_WARMUP = 2 for functions called once per program run.
                tapes_before = replay.stats()["tapes_compiled"]
                warm = _run(program, inputs, FUSED, keep_pool=True, lazy_np=lazy_np, use_replay=True)
                assert _same(served, warm), f"{program.name}: under hotkernels.install() the replay warm-up run does not give the eager program's results"
                del warm
                if replay.stats()["tapes_compiled"] > tapes_before:
                    verified = _run(program, inputs, FUSED, keep_pool=True, lazy_np=lazy_np, use_replay=True)
                    assert _same(served, verified), f"{program.name}: under hotkernels.install() the replayed tape does not give the eager program's results"
                    del verified
            del served, lazily, fused  # As for `expected` below: no result is held while a run is timed.
            before_hits = replay.stats()["hits"] if active_replay else 0
            if not alternate:
                row.timings[INSTALLED] = quickest(program, inputs, NUMPY, runs)
                for way in (LAZY, FUSED):
                    row.timings[way] = quickest(program, inputs, way, runs,
                                                lazy_np=lazy_np, use_replay=active_replay and way == FUSED)
        if plain:
            expected = _run(program, inputs, NUMPY)
            for way in (LAZY, FUSED):
                assert _same(expected, _run(program, inputs, way, keep_pool=True,
                                            lazy_np=lazy_np, use_replay=active_replay and way == FUSED)), (
                    f"{program.name}: the {way} run does not give NumPy's results"
                )
            # Nothing of a result is held while a run is timed. An array still alive lies above the memory the next
            # runs take and free, and the C library's allocator gives the top of its heap back to the system only:
            # with a result held, every later run reused the memory under it and took no new pages, 20% to 28% less
            # time on a program of large temporaries, and the ways timed before the result was made did not.
            del expected
            for way in (LAZY, FUSED) if not alternate else ():
                row.plain[way] = quickest(program, inputs, way, runs,
                                          lazy_np=lazy_np, use_replay=active_replay and way == FUSED)
        if alternate:
            row.timings, row.plain = alternately(program, inputs, runs, enabled, plain,
                                                 lazy_np=lazy_np, use_replay=active_replay)
        if active_replay:
            row.replay_hits = replay.stats()["hits"] - before_hits
    finally:
        if active_replay:
            replay.disable()
            replay.clear()
        fuse.clear_pool()
    return row


def _library_versions(programs: list[corpus.Program]) -> dict[str, str | None]:
    """Return the version of each library the programs need, by the name it is imported by.

    The corpus names a program's libraries by import name (`Program.requires`), and a history file keys its
    versions the same way, so that `Run.versions` finds them. A library with no `__version__` is recorded as None.

    Args:
        programs: The programs run.

    Returns:
        Each library's version, by import name.
    """
    names = sorted({name for program in programs for name in program.requires})
    return {name: getattr(importlib.import_module(name), "__version__", None) for name in names}


def history_row(program: corpus.Program, size: str, row: Row | None) -> dict:
    """Describe one program's result for a history file.

    Args:
        program: The program.
        size: The size it ran at.
        row: Its measurements, or None when its lazy or fused results differed from the eager program's.

    Returns:
        The program's name, title, size and libraries, whether its results were identical, the quickest time of
        each way in nanoseconds (0 when not timed), and what the fused run spent outside computing and planning,
        the nodes a kernel computed and the calls made at once.
    """
    timings = row.timings if row else {}
    fused = timings.get(FUSED, Timing(0))
    return {
        "program": program.name, "title": program.title, "described": program.sizes[size],
        "requires": list(program.requires), "identical": row is not None,
        **{f"{way}_ns": timings[way].total_ns if row else 0 for way in (NUMPY, INSTALLED, LAZY, FUSED)},
        "fused_building_ns": fused.building_ns, "fused_planning_ns": fused.planning_ns,
        "kernel_nodes": row.stats.fused_nodes if row else 0, "at_once": row.fused.at_once if row else 0,
        "replay_hits": row.replay_hits if row else 0,
    }


def write_history(directory: Path, meta: dict, programs: list[corpus.Program], rows: list[dict], size: str,
                  runs: int, source: str, started: datetime, kept_rows: list[dict] | None = None,
                  use_replay: bool = False) -> Path:
    """Write one run's history file under DIR/fusion-history/<machine>/.

    Args:
        directory: The directory given to --history.
        meta: The machine's description, `delivery.timing.describe_machine()`, taken when the run started.
        programs: The programs run, for the versions of their libraries.
        rows: One row per program, as `history_row` makes them, from the default memory state.
        size: The size the programs ran at.
        runs: How many rounds each time is the quickest of.
        source: What started the run, one of `delivery.history.SOURCES`.
        started: When the run started, in UTC.
        kept_rows: Optional rows timed with glibc keeping freed memory, recorded beside `rows`.
        use_replay: Whether PEP 523 tape replay was enabled during the fused run.

    Returns:
        The file written.
    """
    import hotkernels
    full = H.run_meta(meta, [size], source, started, hotkernels.__version__)
    full.update(load_average_end=T.load_average(), libraries=_library_versions(programs), runs=runs,
                core=array.core_in_use(),
                fused_kernels=len({kernel.name for kernel in (*fuse.LIBRARY.values(), *fuse.LIBRARY_F32.values())}),
                replay=use_replay)
    path = H.run_path(directory, H.slug(meta["cpu"]) or UNKNOWN_MACHINE, started, full["commit"], H.FUSION_DIR)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"meta": full, "rows": rows}
    if kept_rows is not None:
        payload["kept_rows"] = kept_rows
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def render(rows: list[Row], size: str, runs: int, alternate: bool,
           kept_rows: list[Row] | None = None,
           memory_state: mem.MemoryState = mem.MemoryState.DEFAULT,
           use_replay: bool = False) -> str:
    """Write the tables as text.

    Args:
        rows: One row per program from the primary memory state.
        size: The size the programs were run at.
        runs: How many runs each timing is the quickest of.
        alternate: Whether the ways were timed in turn and not one after another.
        kept_rows: Optional second set of rows timed with glibc keeping freed memory.
        memory_state: The allocator state `rows` were timed in (`DEFAULT` or `KEPT`).
        use_replay: Whether PEP 523 tape replay was enabled during the fused run.

    Returns:
        The tables.
    """
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                              lstrip_blocks=True)
    calls: dict[str, int] = {}
    for row in rows:
        for name, count in row.stats.calls.items():
            calls[name] = calls.get(name, 0) + count
    return environment.get_template(TABLE_TEMPLATE).render(
        rows=rows, kept_rows=kept_rows or [], memory_label=mem.describe(memory_state),
        kept_label=mem.describe(mem.MemoryState.KEPT),
        size=size, runs=runs, alternate=alternate, ns_per_ms=NS_PER_MS, bytes_per_mb=BYTES_PER_MB, core=array.core_in_use(),
        replay=use_replay, numpy=NUMPY, installed=INSTALLED, lazy=LAZY, fused=FUSED,
        calls=sorted(calls.items(), key=lambda item: item[1], reverse=True),
        kernels=len({kernel.name for kernel in (*fuse.LIBRARY.values(), *fuse.LIBRARY_F32.values())})).strip("\n")


def _measure_all(chosen: list[corpus.Program], size: str, runs: int, enabled: Callable[[], Any], plain: bool,
                 alternate: bool, keep_going: bool, use_replay: bool = True) -> list[Row | None]:
    """Measure every chosen program in order, optionally continuing past bit-identity failures.

    Args:
        chosen: Programs to measure.
        size: `corpus.SMALL` or `corpus.LARGE`.
        runs: Rounds per program.
        enabled: Context manager installing `hotkernels`.
        plain: Whether to time the plain lazy ways too.
        alternate: Whether to time the ways in turn.
        keep_going: When True (history mode), log `AssertionError`s and append None instead of stopping.
        use_replay: Whether to enable PEP 523 tape replay during the fused run when supported.

    Returns:
        Measured rows aligned with `chosen` (None where a program differed under `keep_going`).
    """
    measured: list[Row | None] = []
    for each in chosen:
        if not keep_going:
            measured.append(measure(each, size, runs, enabled, plain, alternate, use_replay=use_replay))
            continue
        # A history run keeps going past a program whose results differ: that is a result too.
        try:
            measured.append(measure(each, size, runs, enabled, plain, alternate, use_replay=use_replay))
        except AssertionError as error:
            log.error("%s", error)
            measured.append(None)
    return measured


@app.command()
def main(size: str = typer.Option(corpus.LARGE, help="The size the programs are run at: small or large."),
         program: list[str] = typer.Option(None, help="A program to time; may be given several times. Default: all."),
         runs: int = typer.Option(5, help="How many times each way is timed; the quickest counts."),
         plain: bool = typer.Option(False, help="Also time the lazy ways with nothing installed."),
         inexact: bool = typer.Option(False, help="Install hotkernels with inexact=True for the installed, lazy and fused ways."),
         replay_enabled: bool = typer.Option(True, "--replay/--no-replay",
                                             help="Also enable PEP 523 tape replay during the fused run when supported on this Python build."),
         threads: Optional[int] = typer.Option(None, help="Worker thread count for fused execution (0 = auto, None = HOTKERNELS_THREADS or 1)."),
         alternate: bool = typer.Option(True, "--alternate/--one-after-another",
                                        help="Time the ways in turn, round after round, so that each meets the "
                                             "process in the same state; or every run of one way before the next."),
         memory: mem.MemoryState = typer.Option(mem.MemoryState.BOTH,
                                                help="Allocator state on Linux/glibc: both (default, prints both "
                                                     "tables), default (pages given back), or kept (glibc keeps "
                                                     "freed memory via mallopt). On other platforms only the system "
                                                     "allocator is timed."),
         history: Optional[Path] = typer.Option(None, help="Also write the run to DIR/fusion-history/<machine>/, for "
                                                "the data branch. Large size only; refused from a dirty tree."),
         source: str = typer.Option(H.MANUAL, help="What started the run, as the history records it: "
                                    + ", ".join(H.SOURCES) + ".")) -> None:
    """Time the corpus four ways and print the tables.

    Args:
        size: The size the programs are run at.
        program: The names of the programs to time, or none for all of them that run with NumPy.
        runs: How many times each way is timed.
        plain: Whether to time the lazy and the fused run with nothing installed as well.
        inexact: Whether to pass `inexact=True` to `hotkernels.enabled()` for the installed, lazy and fused ways.
        replay_enabled: Whether to enable PEP 523 tape replay during the fused run when supported.
        threads: Optional worker thread count for fused execution.
        alternate: Whether the ways are timed in turn and not one after another.
        memory: Which allocator state(s) to time (`both`, `default`, or `kept`).
        history: Directory to write a history file under, or None.
        source: What started the run: nightly, manual or backfill.
    """
    if source not in H.SOURCES:
        raise typer.BadParameter(f"source must be one of {', '.join(H.SOURCES)}", param_hint="--source")
    if memory == mem.MemoryState.KEPT and not mem.can_keep_memory():
        raise typer.BadParameter("glibc mallopt is not available on this platform", param_hint="--memory")
    if history is not None and memory == mem.MemoryState.KEPT:
        raise typer.BadParameter("a history run must include the default memory state", param_hint="--memory")
    if history is not None and size != corpus.LARGE:
        # The history pairs a program that is a workload with the workloads' size M, the corpus's large size.
        raise typer.BadParameter(f"a history run is at size {corpus.LARGE}", param_hint="--history")
    # A history file names the commit it timed; with changes in tracked files it would not say what ran.
    if history is not None and H.is_dirty():
        raise typer.BadParameter("tracked files differ from the commit; commit or stash them first",
                                 param_hint="--history")
    started = H.now_utc()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(PACKAGE).setLevel(logging.WARNING)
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
    use_replay = replay_enabled and replay.supported()
    if replay_enabled and not use_replay:
        log.warning("PEP 523 replay is not supported on this Python build; running without replay")
    meta = T.describe_machine() if history is not None else {}
    enabled = partial(hotkernels.enabled, inexact=inexact)
    states = mem.states_for(memory)
    primary_state = states[0]
    measured: list[Row | None] = []
    kept_measured: list[Row | None] | None = None
    previous_threads = os.environ.get(fuse.THREADS_ENV)
    if threads is not None:
        os.environ[fuse.THREADS_ENV] = str(threads)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if primary_state == mem.MemoryState.KEPT:
                mem.keep_memory()
            measured = _measure_all(chosen, size, runs, enabled, plain, alternate, history is not None, use_replay=use_replay)
            if len(states) > 1 and states[1] == mem.MemoryState.KEPT:
                mem.keep_memory()
                kept_measured = _measure_all(chosen, size, runs, enabled, plain, alternate, history is not None,
                                             use_replay=use_replay)
    finally:
        if threads is not None:
            if previous_threads is None:
                os.environ.pop(fuse.THREADS_ENV, None)
            else:
                os.environ[fuse.THREADS_ENV] = previous_threads
    primary_rows = [row for row in measured if row]
    kept_rows = [row for row in kept_measured if row] if kept_measured is not None else None
    log.info("%s", render(primary_rows, size, runs, alternate, kept_rows=kept_rows, memory_state=primary_state,
                          use_replay=use_replay))
    if history is not None:
        rows = [history_row(each, size, row) for each, row in zip(chosen, measured)]
        kept_hist = ([history_row(each, size, row) for each, row in zip(chosen, kept_measured)]
                     if kept_measured is not None else None)
        log.info("history in %s", write_history(history, meta, chosen, rows, size, runs, source, started, kept_hist,
                                                use_replay=use_replay))
        if any(row is None for row in measured) or (kept_measured is not None and any(row is None for row in kept_measured)):
            raise typer.Exit(EXIT_DIFFERED)


if __name__ == "__main__":
    app()
