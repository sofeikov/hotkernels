"""Native benchmark driver for temporal blocking of 2D affine stencil loops.

    uv run python -m prototypes.lazy.bench_temporal --rounds 5

Compares plain NumPy, baseline replay (`t=1` and `t=4`, temporal blocking off),
and temporal-blocked replay (`t=1` and `t=4`) across `wave`, `gray_scott`,
`cavity_flow` (including L2-spilling `512x512` and `1024x1024` grids), and
optional non-stencil controls. Every mode is verified bit-for-bit against plain
NumPy (`.tobytes()`) before timing.
"""
from __future__ import annotations

import contextlib
import gc
import logging
import os
import platform
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

import hotkernels
from prototypes.lazy import array, fuse, get_lazy, replay
from prototypes.lazy.programs import corpus, gray_scott, loop_bench, wave
from prototypes.lazy.programs.vendor.npbench import cavity_flow_numpy

log = logging.getLogger(__name__)

# Template directory and report template name.
TEMPLATES = Path(__file__).resolve().parent / "templates"
TABLE_TEMPLATE = "bench_temporal.txt.j2"
# Nanoseconds in one millisecond.
NS_PER_MS = 1e6
# Thread counts timed for both baseline replay and temporal-blocked replay.
THREAD_ONE = 1
THREAD_FOUR = 4
# Warm-up calls before timing compiled replay tapes.
REPLAY_WARMUP_CALLS = 1
# Default alternating measurement rounds.
DEFAULT_ROUNDS = 5
# Package logger name silenced while toggling hooks.
PACKAGE_LOGGER = "hotkernels"
# Environment toggle read when disabling temporal blocking for A/B ablation.
TEMPORAL_ENV_VAR = "HOTKERNELS_TEMPORAL_BLOCKING"

# Timing mode keys stored on `BenchmarkRow.timings`.
NUMPY = "numpy"
BASE_T1 = "base_t1"
BASE_T4 = "base_t4"
TEMP_T1 = "temp_t1"
TEMP_T4 = "temp_t4"

# Workload suites selectable via `--suite`.
SUITE_STENCILS = "stencils"
SUITE_CONTROLS = "controls"
SUITE_ALL = "all"

# Non-stencil / excluded control names from `loop_bench` and `loops`.
CONTROL_LOOP_BENCH_NAMES: tuple[str, ...] = (
    "double_buffered_step",
    "stencil_2d",
    "independent_elementwise",
)
CONTROL_CORPUS_NAMES: tuple[str, ...] = ("seidel_2d",)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class WorkloadSpec:
    """One stencil or control benchmark configuration."""

    # Short table label including shape and step parameters.
    name: str
    # Builds deterministic plain-NumPy input tuple for the benchmark.
    make: Callable[[], tuple[Any, ...]]
    # Runs the benchmark given `(np_module_or_lazy, inputs)`.
    run: Callable[[Any, tuple[Any, ...]], Any]


@dataclass
class BenchmarkRow:
    """Measured best-of-rounds timings and metadata for one benchmark."""

    # Workload display name.
    name: str
    # Best elapsed time in nanoseconds keyed by mode (`NUMPY`, `BASE_T1`, ...).
    timings: dict[str, int] = field(default_factory=dict)
    # Number of loops temporal-blocked when compiled with temporal blocking on.
    temporal_loops_tiled: int = 0
    # Nanoseconds spent warming/compiling the temporal-blocked tape.
    temp_warmup_ns: int = 0
    # Nanoseconds spent warming/compiling the baseline replay tape.
    base_warmup_ns: int = 0
    # True when every tested mode matched plain NumPy bit-for-bit.
    bit_exact: bool = False


def _values(result: Any) -> Iterator[Any]:
    """Yield flattened array or scalar items from nested tuples/lists.

    Args:
        result: Return value from a workload runner.

    Yields:
        Individual leaves.
    """
    if isinstance(result, (tuple, list)):
        for item in result:
            yield from _values(item)
    else:
        yield result


def _finish(result: Any) -> list[Any]:
    """Gather all lazy leaves in a workload result into concrete values.

    Args:
        result: Return value from a workload runner.

    Returns:
        List of gathered arrays and scalars.
    """
    return list(array.gather(*_values(result)))


def _same_bits(first: list[Any], second: list[Any]) -> bool:
    """Return True when two gathered result lists match in shape, dtype, and exact bytes.

    Args:
        first: Reference value list.
        second: Candidate value list.

    Returns:
        True when every leaf is bit-identical.
    """
    if len(first) != len(second):
        return False
    for one, other in zip(first, second):
        left, right = numpy.asarray(one), numpy.asarray(other)
        if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
            return False
    return True


@contextlib.contextmanager
def _temporal_blocking_mode(enabled: bool) -> Iterator[None]:
    """Temporarily toggle temporal blocking for baseline vs temporal A/B comparison.

    Uses `replay.set_temporal_blocking` when present and mirrors the setting in
    `HOTKERNELS_TEMPORAL_BLOCKING` for implementations checking the env var.

    Args:
        enabled: True to enable temporal blocking, False for baseline replay.

    Yields:
        Nothing.
    """
    setter = getattr(replay, "set_temporal_blocking", None)
    getter = getattr(replay, "is_temporal_blocking_enabled", None)
    prev_env = os.environ.get(TEMPORAL_ENV_VAR)
    prev_flag = getter() if callable(getter) else None
    os.environ[TEMPORAL_ENV_VAR] = "1" if enabled else "0"
    if callable(setter):
        setter(enabled)
    try:
        yield
    finally:
        if callable(setter):
            setter(True if prev_flag is None else bool(prev_flag))
        if prev_env is None:
            os.environ.pop(TEMPORAL_ENV_VAR, None)
        else:
            os.environ[TEMPORAL_ENV_VAR] = prev_env


def _make_wave_spec(side: int, steps: int) -> WorkloadSpec:
    """Build a `WorkloadSpec` for `wave.solve` on a `side x side` grid.

    Args:
        side: Grid edge length including zero boundary rows/columns.
        steps: Time steps after the first step.

    Returns:
        Configured `WorkloadSpec`.
    """
    def make() -> tuple[Any, ...]:
        """Construct the Gaussian bump initial condition matching `corpus.py`."""
        x = numpy.linspace(0.0, 1.0, side)
        field_arr = numpy.exp(-((x[:, None] - 0.5) ** 2 + (x[None, :] - 0.5) ** 2) / (2 * corpus.WAVE_WIDTH ** 2))
        field_arr[0, :] = field_arr[-1, :] = field_arr[:, 0] = field_arr[:, -1] = 0.0
        return field_arr, x[1] - x[0], steps

    def run(np_mod: Any, inputs: tuple[Any, ...]) -> Any:
        """Execute `wave.solve` with `np_mod`."""
        return wave.solve(np_mod, *inputs)

    return WorkloadSpec(f"wave_{side}x{side}_s{steps}", make, run)


def _make_gray_scott_spec(side: int, steps: int) -> WorkloadSpec:
    """Build a `WorkloadSpec` for `gray_scott.simulate` on a `side x side` array.

    Args:
        side: Total field edge length including 1-cell border (`interior = side - 2`).
        steps: Simulation time steps.

    Returns:
        Configured `WorkloadSpec`.
    """
    interior = side - 2

    def make() -> tuple[Any, ...]:
        """Construct initial Gray-Scott `(U, V, steps)` fields."""
        rng = numpy.random.default_rng(corpus.SEED)
        (square_u, square_v), (rest_u, rest_v) = corpus.GRAY_SCOTT_U, corpus.GRAY_SCOTT_V
        u_arr = numpy.zeros((side, side))
        v_arr = numpy.zeros((side, side))
        u_arr[1:-1, 1:-1], v_arr[1:-1, 1:-1] = rest_u, rest_v
        half_sq = min(corpus.GRAY_SCOTT_SQUARE, interior // 4)
        mid = slice(interior // 2 - half_sq + 1, interior // 2 + half_sq + 1)
        u_arr[mid, mid], v_arr[mid, mid] = square_u, square_v
        u_arr[1:-1, 1:-1] += corpus.GRAY_SCOTT_NOISE * rng.uniform(-1.0, 1.0, (interior, interior))
        v_arr[1:-1, 1:-1] += corpus.GRAY_SCOTT_NOISE * rng.uniform(-1.0, 1.0, (interior, interior))
        return u_arr, v_arr, steps

    def run(np_mod: Any, inputs: tuple[Any, ...]) -> Any:
        """Execute `gray_scott.simulate` on fresh copies of `(U, V)`."""
        u_in, v_in, n_steps = inputs
        return gray_scott.simulate(np_mod, np_mod.array(u_in), np_mod.array(v_in), n_steps)

    return WorkloadSpec(f"gs_{side}x{side}_s{steps}", make, run)


def _make_cavity_spec(side: int, nt: int, nit: int) -> WorkloadSpec:
    """Build a `WorkloadSpec` for `cavity_flow` on a `side x side` grid.

    Args:
        side: Grid points per side.
        nt: Outer Navier-Stokes steps.
        nit: Inner `pressure_poisson` iterations per step.

    Returns:
        Configured `WorkloadSpec`.
    """
    def make() -> tuple[Any, ...]:
        """Construct lid-driven cavity flow initial state."""
        u_arr, v_arr, p_arr = (numpy.zeros((side, side)) for _ in range(3))
        spacing = 2.0 / (side - 1)
        dt = 0.1 / ((side - 1) * (side - 1))
        return (
            side, side, nt, nit, u_arr, v_arr, dt, spacing, spacing, p_arr,
            corpus.CAVITY_DENSITY, corpus.CAVITY_VISCOSITY,
        )

    def run(np_mod: Any, inputs: tuple[Any, ...]) -> Any:
        """Execute `cavity_flow` on fresh copies of `(u, v, p)`."""
        nx, ny, n_t, n_it, u_in, v_in, dt, dx, dy, p_in, rho, nu = inputs
        u_cur, v_cur, p_cur = np_mod.array(u_in), np_mod.array(v_in), np_mod.array(p_in)
        with corpus.numpy_of(np_mod, cavity_flow_numpy):
            cavity_flow_numpy.cavity_flow(nx, ny, n_t, n_it, u_cur, v_cur, dt, dx, dy, p_cur, rho, nu)
        return u_cur, v_cur, p_cur

    return WorkloadSpec(f"cf_{side}x{side}_nt{nt}_nit{nit}", make, run)


def _make_loop_bench_spec(case: loop_bench.LoopCase) -> WorkloadSpec:
    """Build a control `WorkloadSpec` from a `loop_bench.LoopCase`.

    Args:
        case: Loop microbenchmark descriptor.

    Returns:
        Configured `WorkloadSpec` running at `corpus.LARGE`.
    """
    def make() -> tuple[Any, ...]:
        """Construct `corpus.LARGE` inputs for the loop case."""
        return case.make(corpus.LARGE)

    def run(np_mod: Any, inputs: tuple[Any, ...]) -> Any:
        """Execute the loop case under `np_mod`."""
        return loop_bench.run_inputs(case, np_mod, inputs)[0]

    return WorkloadSpec(case.name, make, run)


def _make_corpus_control_spec(program: corpus.Program) -> WorkloadSpec:
    """Build a control `WorkloadSpec` from a `corpus.Program`.

    Args:
        program: Corpus program descriptor.

    Returns:
        Configured `WorkloadSpec` running at `corpus.LARGE`.
    """
    def make() -> tuple[Any, ...]:
        """Construct `corpus.LARGE` inputs for the corpus program."""
        return program.make(corpus.LARGE)

    def run(np_mod: Any, inputs: tuple[Any, ...]) -> Any:
        """Execute the corpus program under `np_mod`."""
        return program.run(np_mod, inputs)

    return WorkloadSpec(program.name, make, run)


def _make_control_specs() -> list[WorkloadSpec]:
    """Build non-stencil and excluded control workloads from `loop_bench` and `loops`.

    Returns:
        List of control `WorkloadSpec` entries.
    """
    specs: list[WorkloadSpec] = []
    by_case = {each.name: each for each in loop_bench.cases()}
    for name in CONTROL_LOOP_BENCH_NAMES:
        specs.append(_make_loop_bench_spec(by_case[name]))
    for program in corpus.by_name(list(CONTROL_CORPUS_NAMES)):
        specs.append(_make_corpus_control_spec(program))
    return specs


def stencil_workloads() -> list[WorkloadSpec]:
    """Return the full stencil benchmark matrix for native ARM64 and x86-64 gating.

    Returns:
        Ordered list of `wave`, `gray_scott`, and `cavity_flow` configurations.
    """
    return [
        _make_wave_spec(200, 500),
        _make_wave_spec(512, 100),
        _make_wave_spec(1024, 30),
        _make_gray_scott_spec(258, 200),
        _make_gray_scott_spec(512, 50),
        _make_gray_scott_spec(1024, 20),
        _make_cavity_spec(61, 25, 5),
        _make_cavity_spec(401, 20, 10),
        _make_cavity_spec(513, 10, 20),
        _make_cavity_spec(513, 5, 50),
    ]


def _record_best(timings: dict[str, int], key: str, elapsed_ns: int) -> None:
    """Keep the smallest elapsed nanosecond count for `key`.

    Args:
        timings: Timing dictionary mutated in place.
        key: Mode key.
        elapsed_ns: Measured duration in nanoseconds.
    """
    if key not in timings or elapsed_ns < timings[key]:
        timings[key] = elapsed_ns


def _time_once(fn: Callable[[], Any]) -> int:
    """Collect garbage and time one callable in nanoseconds.

    Args:
        fn: Zero-argument callable executing one benchmark round.

    Returns:
        Elapsed nanoseconds.
    """
    gc.collect()
    started = time.perf_counter_ns()
    out = fn()
    elapsed = time.perf_counter_ns() - started
    del out
    return elapsed


def _measure_replay_phase(
    spec: WorkloadSpec,
    inputs: tuple[Any, ...],
    expected: list[Any],
    lazy_np: Any,
    temporal_enabled: bool,
    rounds: int,
    row: BenchmarkRow,
) -> None:
    """Verify bit-exactness, compile once, and time `t=1` and `t=4` beside NumPy.

    Args:
        spec: Workload configuration.
        inputs: Pre-built plain NumPy inputs.
        expected: Reference gathered outputs from plain NumPy.
        lazy_np: Reused lazy stand-in namespace.
        temporal_enabled: Whether temporal blocking is active for this phase.
        rounds: Number of alternating timing rounds.
        row: Output `BenchmarkRow` populated in place.
    """
    t1_key = TEMP_T1 if temporal_enabled else BASE_T1
    t4_key = TEMP_T4 if temporal_enabled else BASE_T4

    replay.disable()
    replay.clear()
    with _temporal_blocking_mode(temporal_enabled):
        with hotkernels.enabled():
            assert fuse.enable(install=False, threads=THREAD_ONE)
            replay.enable(warmup=REPLAY_WARMUP_CALLS)
            try:
                before_stats = replay.stats()
                warmup_ns = 0
                for _ in range(REPLAY_WARMUP_CALLS + 1):
                    started = time.perf_counter_ns()
                    got = _finish(spec.run(lazy_np, inputs))
                    warmup_ns += time.perf_counter_ns() - started
                    assert _same_bits(got, expected), f"{spec.name}: {t1_key} differs from NumPy"
                    del got
                after_stats = replay.stats()
                if temporal_enabled:
                    row.temp_warmup_ns = warmup_ns
                    row.temporal_loops_tiled = int(
                        after_stats.get("temporal_loops_tiled", 0)
                        - before_stats.get("temporal_loops_tiled", 0)
                    )
                else:
                    row.base_warmup_ns = warmup_ns

                # Verify `t=4` on the compiled tape before timing rounds.
                fuse.set_threads(THREAD_FOUR)
                got_t4 = _finish(spec.run(lazy_np, inputs))
                assert _same_bits(got_t4, expected), f"{spec.name}: {t4_key} differs from NumPy"
                del got_t4
            finally:
                replay.disable()
                fuse.disable(keep_pool=True)

        # Run alternating timing rounds across NumPy, t=1, and t=4.
        for _ in range(rounds):
            _record_best(row.timings, NUMPY, _time_once(lambda: _finish(spec.run(numpy, inputs))))
            with hotkernels.enabled():
                assert fuse.enable(install=False, threads=THREAD_ONE)
                replay.enable(warmup=REPLAY_WARMUP_CALLS)
                try:
                    _record_best(row.timings, t1_key, _time_once(lambda: _finish(spec.run(lazy_np, inputs))))
                    fuse.set_threads(THREAD_FOUR)
                    _record_best(row.timings, t4_key, _time_once(lambda: _finish(spec.run(lazy_np, inputs))))
                finally:
                    replay.disable()
                    fuse.disable(keep_pool=True)


def measure(spec: WorkloadSpec, rounds: int) -> BenchmarkRow:
    """Measure one workload across NumPy, baseline replay (`t=1,4`), and temporal replay (`t=1,4`).

    Args:
        spec: Workload configuration to measure.
        rounds: Number of alternating timing rounds per phase.

    Returns:
        Completed `BenchmarkRow` with minimum times and bit-exact flag.
    """
    inputs = spec.make()
    lazy_np = get_lazy()
    row = BenchmarkRow(name=spec.name)
    try:
        expected = _finish(spec.run(numpy, inputs))
        _measure_replay_phase(spec, inputs, expected, lazy_np, False, rounds, row)
        _measure_replay_phase(spec, inputs, expected, lazy_np, True, rounds, row)
        row.bit_exact = True
    finally:
        replay.disable()
        replay.clear()
        fuse.disable()
        fuse.clear_pool()
    return row


def render(
    rows: list[BenchmarkRow],
    control_rows: list[BenchmarkRow],
    rounds: int,
) -> str:
    """Render the temporal blocking benchmark table via Jinja template.

    Args:
        rows: Stencil workload benchmark rows.
        control_rows: Non-stencil / excluded control rows.
        rounds: Number of alternating rounds measured.

    Returns:
        Formatted report text.
    """
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return environment.get_template(TABLE_TEMPLATE).render(
        rows=rows,
        control_rows=control_rows,
        rounds=rounds,
        python=platform.python_version(),
        numpy_version=numpy.__version__,
        machine=platform.machine(),
        system=platform.system(),
        ns_per_ms=NS_PER_MS,
        numpy_way=NUMPY,
        base_t1=BASE_T1,
        base_t4=BASE_T4,
        temp_t1=TEMP_T1,
        temp_t4=TEMP_T4,
    ).strip("\n")


@app.command()
def main(
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Alternating rounds per phase; quickest run counts."),
    suite: str = typer.Option(SUITE_ALL, help="Suite to run: stencils, controls, or all."),
    workload: Optional[list[str]] = typer.Option(None, help="Filter by workload name prefix or exact name."),
) -> None:
    """Run native temporal-blocking benchmarks with bit-exact verification.

    Args:
        rounds: Number of alternating timing rounds per phase.
        suite: Workload group (`stencils`, `controls`, or `all`).
        workload: Optional list of workload names or prefixes to run.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger(PACKAGE_LOGGER).setLevel(logging.WARNING)
    if not replay.supported():
        log.error("PEP 523 replay is not supported on this Python build")
        raise typer.Exit(1)
    if not fuse.enable(install=False):
        log.error("the fused kernels are not built: uv run python -m prototypes.lazy.build_fused")
        raise typer.Exit(1)
    fuse.disable()

    if suite not in (SUITE_STENCILS, SUITE_CONTROLS, SUITE_ALL):
        log.error("unknown suite %r (expected stencils, controls, or all)", suite)
        raise typer.Exit(2)

    stencil_specs = stencil_workloads() if suite in (SUITE_STENCILS, SUITE_ALL) else []
    control_specs = _make_control_specs() if suite in (SUITE_CONTROLS, SUITE_ALL) else []
    if workload:
        prefixes = tuple(workload)
        stencil_specs = [s for s in stencil_specs if s.name.startswith(prefixes) or s.name in prefixes]
        control_specs = [s for s in control_specs if s.name.startswith(prefixes) or s.name in prefixes]

    rows: list[BenchmarkRow] = []
    control_rows: list[BenchmarkRow] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for spec in stencil_specs:
            rows.append(measure(spec, rounds))
        for spec in control_specs:
            control_rows.append(measure(spec, rounds))

    log.info("%s", render(rows, control_rows, rounds))


if __name__ == "__main__":
    app()
