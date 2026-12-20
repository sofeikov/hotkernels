"""Benchmark 1-bit packed boolean masks in `prototypes/lazy/` (issue 594).

Measures comparison-to-logic, comparison-to-reduction, comparison-to-selection,
and corpus target/guard workloads comparing eager NumPy, `fuse.enable(bitmasks=False)`,
and `fuse.enable(bitmasks=True)`. Verifies bit-exactness against eager NumPy on
every workload before reporting timings.

Run with:
    uv run --group apps --group codebases python -m prototypes.lazy.programs.bitmask_bench
"""
from __future__ import annotations

import logging
import platform
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import typer
from jinja2 import Environment, FileSystemLoader

from prototypes.lazy import array, compressed, fuse, get_lazy
from prototypes.lazy.programs import codebases, corpus

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Directory holding Jinja templates.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
# Template file formatting the benchmark output.
TEMPLATE_NAME = "bitmask_bench.txt"
# Default timed rounds per mode; best (minimum) time is reported.
DEFAULT_ROUNDS = 5
# Sizes from L1 through DRAM.
MICRO_SIZES = (4_096, 65_536, 1_048_576, 16_000_000)
# Standard-normal threshold for ~0.5% selectivity (upper tail).
THRESH_0P5 = 2.575829
# Standard-normal threshold for ~5% selectivity (upper tail).
THRESH_5 = 1.644854
# Standard-normal threshold for ~50% selectivity (upper tail).
THRESH_50 = 0.0
# Deterministic RNG seed.
RNG_SEED = 594
# Corpus targets and dense mask-free guards.
CORPUS_TARGETS = (
    ("azimint_naive", "target"),
    ("mandelbrot2", "target"),
    ("dlfs_convnet", "target"),
    ("veros_eos", "guard"),
    ("pvlib_solar", "guard"),
    ("hdiff", "guard"),
    ("cavity_flow", "guard"),
)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class MicroRow:
    """One row in the microbenchmark summary table."""

    # Short workload name.
    name: str
    # Logical array length.
    size: int
    # Best eager NumPy runtime in milliseconds.
    numpy_ms: float
    # Best `fuse.enable(bitmasks=False)` runtime in milliseconds.
    dense_ms: float
    # Best `fuse.enable(bitmasks=True)` runtime in milliseconds.
    packed_ms: float

    @property
    def vs_numpy(self) -> float:
        """Speedup of packed masks over eager NumPy."""
        return self.numpy_ms / self.packed_ms if self.packed_ms > 0 else 0.0

    @property
    def vs_dense(self) -> float:
        """Speedup of packed masks over dense fusion."""
        return self.dense_ms / self.packed_ms if self.packed_ms > 0 else 0.0


@dataclass(frozen=True)
class CorpusRow:
    """One row in the corpus target/guard summary table."""

    # Program name in `corpus` or `codebases`.
    name: str
    # "target" or "guard".
    role: str
    # Best eager NumPy runtime in milliseconds.
    numpy_ms: float
    # Best `fuse.enable(bitmasks=False)` runtime in milliseconds.
    dense_ms: float
    # Best `fuse.enable(bitmasks=True)` runtime in milliseconds.
    packed_ms: float

    @property
    def vs_numpy(self) -> float:
        """Speedup of packed masks over eager NumPy."""
        return self.numpy_ms / self.packed_ms if self.packed_ms > 0 else 0.0

    @property
    def vs_dense(self) -> float:
        """Speedup of packed masks over dense fusion."""
        return self.dense_ms / self.packed_ms if self.packed_ms > 0 else 0.0


def _gather_tree(value: Any) -> Any:
    """Recursively gather any `LazyArray` inside tuples or lists.

    Args:
        value: A `LazyArray`, tuple, list, or already-materialized value.

    Returns:
        The value with every nested `LazyArray` replaced by its NumPy result.
    """
    if isinstance(value, array.LazyArray):
        return value.gather()
    if isinstance(value, tuple):
        return tuple(_gather_tree(item) for item in value)
    if isinstance(value, list):
        return [_gather_tree(item) for item in value]
    return value


def _assert_same(expected: Any, got: Any, label: str) -> None:
    """Assert bit-exact agreement between NumPy and lazy outputs.

    Args:
        expected: Reference output from eager NumPy.
        got: Output gathered from the lazy layer.
        label: Workload identifier included in any assertion message.
    """
    if isinstance(expected, tuple):
        assert isinstance(got, tuple) and len(expected) == len(got), label
        for e, g in zip(expected, got):
            _assert_same(e, g, label)
        return
    if isinstance(expected, list):
        assert isinstance(got, list) and len(expected) == len(got), label
        for e, g in zip(expected, got):
            _assert_same(e, g, label)
        return
    ea = np.asarray(expected)
    ga = np.asarray(got)
    if ea.shape != ga.shape or ea.dtype != ga.dtype or ea.tobytes() != ga.tobytes():
        raise AssertionError(f"{label}: mismatch shape={ea.shape}/{ga.shape} dtype={ea.dtype}/{ga.dtype}")


def _time_best(fn: Callable[[], Any], rounds: int) -> tuple[float, Any]:
    """Warm up once and return `(best_ms, last_result)` across `rounds` runs.

    Args:
        fn: Zero-argument callable performing one benchmark iteration.
        rounds: Number of timed iterations to run after warm-up.

    Returns:
        Pair of minimum elapsed time in milliseconds and the last result.
    """
    result = fn()
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best, result


def _settle_mask(mod: Any, expr: Callable[[], Any], packed: bool) -> Any:
    """Create a comparison mask and settle it before timing mask-only pipelines.

    Args:
        mod: NumPy or lazy module.
        expr: Zero-argument callable building the boolean mask expression.
        packed: When True, assert the settled lazy node holds a `Bitmask`.

    Returns:
        Settled boolean array (NumPy) or `LazyArray` (dense or `Bitmask`).
    """
    m = expr()
    if packed:
        # Trigger mask consumer so the planner stores a 1-bit `Bitmask` on `m._node`.
        _ = _gather_tree(mod.count_nonzero(m))
        if m._node.rep != compressed.RepKind.BITMASK:
            raise AssertionError(f"expected RepKind.BITMASK, got {m._node.rep}")
    elif mod is not np:
        m = mod.asarray(_gather_tree(m))
    return m


def _micro_workloads(size: int) -> list[tuple[str, Callable[[Any], Any], Callable[[Any, bool], tuple[Any, ...]] | None]]:
    """Build deterministic microbenchmark callables for one array size.

    Args:
        size: Logical 1-D element count for the generated input arrays.

    Returns:
        Ordered list of `(name, fn, setup)` tuples. When `setup` is provided,
        `setup(mod, packed)` runs once per mode outside the timed loop and its
        returned tuple is unpacked into `fn(mod, *state)`.
    """
    rng = np.random.default_rng(RNG_SEED)
    x = rng.standard_normal(size)
    y = rng.standard_normal(size)
    a = rng.standard_normal(size)
    b = rng.standard_normal(size)

    def range_and_count(mod: Any) -> Any:
        lx, ly = mod.asarray(x), mod.asarray(y)
        return _gather_tree(mod.count_nonzero((lx >= -0.5) & (lx < 0.5) & (ly > 0.0)))

    def bit_chain_count(mod: Any) -> Any:
        lx, ly, la, lb = mod.asarray(x), mod.asarray(y), mod.asarray(a), mod.asarray(b)
        m1, m2, m3, m4 = lx > 0.0, ly > 0.0, la > 0.0, lb > 0.0
        return _gather_tree(mod.count_nonzero(((m1 & m2) | (m3 ^ ~m4)) & (m1 | m3)))

    def setup_four_masks(mod: Any, packed: bool) -> tuple[Any, ...]:
        lx, ly, la, lb = mod.asarray(x), mod.asarray(y), mod.asarray(a), mod.asarray(b)
        return (
            _settle_mask(mod, lambda: lx > 0.0, packed),
            _settle_mask(mod, lambda: ly > 0.0, packed),
            _settle_mask(mod, lambda: la > 0.0, packed),
            _settle_mask(mod, lambda: lb > 0.0, packed),
        )

    def mask_chain_count(mod: Any, m1: Any, m2: Any, m3: Any, m4: Any) -> Any:
        return _gather_tree(mod.count_nonzero(((m1 & m2) | (m3 ^ ~m4)) & (m1 | m3)))

    def setup_mask_0p5(mod: Any, packed: bool) -> tuple[Any, ...]:
        lx = mod.asarray(x)
        return (_settle_mask(mod, lambda: lx > THRESH_0P5, packed), mod.asarray(a))

    def setup_mask_5(mod: Any, packed: bool) -> tuple[Any, ...]:
        lx = mod.asarray(x)
        return (_settle_mask(mod, lambda: lx > THRESH_5, packed),)

    def mask_nonzero_0p5(mod: Any, m: Any, _a: Any) -> Any:
        return _gather_tree(mod.flatnonzero(m))

    def mask_nonzero_5(mod: Any, m: Any) -> Any:
        return _gather_tree(mod.flatnonzero(m))

    def mask_compress_0p5(mod: Any, m: Any, la: Any) -> Any:
        return _gather_tree(la[m])

    def chain_any(mod: Any) -> Any:
        lx, ly = mod.asarray(x), mod.asarray(y)
        return _gather_tree(mod.any((lx > 10.0) & (ly < -10.0)))

    def cmp_sum(mod: Any) -> Any:
        lx = mod.asarray(x)
        return _gather_tree(mod.sum((lx >= -0.5) & (lx < 0.5)))

    def nonzero_0p5(mod: Any) -> Any:
        return _gather_tree(mod.flatnonzero(mod.asarray(x) > THRESH_0P5))

    def nonzero_5(mod: Any) -> Any:
        return _gather_tree(mod.flatnonzero(mod.asarray(x) > THRESH_5))

    def nonzero_50(mod: Any) -> Any:
        return _gather_tree(mod.flatnonzero(mod.asarray(x) > THRESH_50))

    def compress_0p5(mod: Any) -> Any:
        return _gather_tree(mod.asarray(a)[mod.asarray(x) > THRESH_0P5])

    def compress_5(mod: Any) -> Any:
        return _gather_tree(mod.asarray(a)[mod.asarray(x) > THRESH_5])

    def compress_50(mod: Any) -> Any:
        return _gather_tree(mod.asarray(a)[mod.asarray(x) > THRESH_50])

    def where_f64(mod: Any) -> Any:
        lx, la, lb = mod.asarray(x), mod.asarray(a), mod.asarray(b)
        return _gather_tree(mod.where((lx >= -0.5) & (lx < 0.5), la, lb))

    def maskfill_f64(mod: Any) -> Any:
        out = mod.array(a)
        out[mod.asarray(x) > THRESH_5] = 0.0
        return _gather_tree(out)

    return [
        ("range_and_count", range_and_count, None),
        ("bit_chain_count", bit_chain_count, None),
        ("mask_chain_count", mask_chain_count, setup_four_masks),
        ("chain_any", chain_any, None),
        ("cmp_sum", cmp_sum, None),
        ("nonzero_0p5", nonzero_0p5, None),
        ("nonzero_5", nonzero_5, None),
        ("nonzero_50", nonzero_50, None),
        ("mask_nonzero_0p5", mask_nonzero_0p5, setup_mask_0p5),
        ("mask_nonzero_5", mask_nonzero_5, setup_mask_5),
        ("compress_0p5", compress_0p5, None),
        ("compress_5", compress_5, None),
        ("compress_50", compress_50, None),
        ("mask_compress_0p5", mask_compress_0p5, setup_mask_0p5),
        ("where_f64", where_f64, None),
        ("maskfill_f64", maskfill_f64, None),
    ]


def _run_micro(sizes: list[int], rounds: int) -> list[MicroRow]:
    """Run all microbenchmarks across the requested sizes.

    Args:
        sizes: Array lengths to benchmark.
        rounds: Timed iterations per mode for each workload.

    Returns:
        Collected timing rows for all `(size, workload)` pairs.
    """
    rows: list[MicroRow] = []
    lnp = get_lazy()
    for size in sizes:
        for name, fn, setup in _micro_workloads(size):
            fuse.disable()
            if setup is None:
                np_ms, expected = _time_best(lambda f=fn: f(np), rounds)
                fuse.enable(bitmasks=False)
                dense_ms, dense_out = _time_best(lambda f=fn: f(lnp), rounds)
                _assert_same(expected, dense_out, f"{name}@{size} dense")
                fuse.enable(bitmasks=True)
                packed_ms, packed_out = _time_best(lambda f=fn: f(lnp), rounds)
                _assert_same(expected, packed_out, f"{name}@{size} packed")
            else:
                np_state = setup(np, False)
                np_ms, expected = _time_best(lambda f=fn, s=np_state: f(np, *s), rounds)
                fuse.enable(bitmasks=False)
                dense_state = setup(lnp, False)
                dense_ms, dense_out = _time_best(lambda f=fn, s=dense_state: f(lnp, *s), rounds)
                _assert_same(expected, dense_out, f"{name}@{size} dense")
                fuse.enable(bitmasks=True)
                # Pre-built bitmasks require `size >= fuse.MIN_ELEMENTS`; fall back cleanly on tiny sizes.
                if size >= fuse.MIN_ELEMENTS:
                    packed_state = setup(lnp, True)
                else:
                    packed_state = setup(lnp, False)
                packed_ms, packed_out = _time_best(lambda f=fn, s=packed_state: f(lnp, *s), rounds)
                _assert_same(expected, packed_out, f"{name}@{size} packed")
            fuse.disable()
            rows.append(MicroRow(name, size, np_ms, dense_ms, packed_ms))
    return rows


def _run_corpus(rounds: int) -> list[CorpusRow]:
    """Run corpus target and dense guard programs at `large` size.

    Args:
        rounds: Timed iterations per mode for each program.

    Returns:
        Collected timing rows for available corpus targets and guards.
    """
    registry = {p.name: p for p in list(corpus.programs()) + list(codebases.programs())}
    lnp = get_lazy()
    rows: list[CorpusRow] = []
    for name, role in CORPUS_TARGETS:
        prog = registry.get(name)
        if prog is None or not prog.available:
            continue
        inputs = prog.make(corpus.LARGE)
        fuse.disable()
        np_ms, expected = _time_best(lambda p=prog, inp=inputs: p.run(np, inp), rounds)
        fuse.enable(bitmasks=False)
        dense_ms, dense_out = _time_best(lambda p=prog, inp=inputs: _gather_tree(p.run(lnp, inp)), rounds)
        _assert_same(expected, dense_out, f"{name} dense")
        fuse.enable(bitmasks=True)
        packed_ms, packed_out = _time_best(lambda p=prog, inp=inputs: _gather_tree(p.run(lnp, inp)), rounds)
        _assert_same(expected, packed_out, f"{name} packed")
        fuse.disable()
        rows.append(CorpusRow(name, role, np_ms, dense_ms, packed_ms))
    return rows


@app.command()
def main(
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per mode (best time kept)."),
    skip_corpus: bool = typer.Option(False, help="Skip corpus target/guard programs."),
) -> None:
    """Run bitpacked boolean mask microbenchmarks and corpus benchmarks.

    Args:
        rounds: Timed rounds per mode; the minimum time is reported.
        skip_corpus: When True, run only the synthetic microbenchmarks.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore")
    micro_rows = _run_micro(list(MICRO_SIZES), rounds)
    corpus_rows = [] if skip_corpus else _run_corpus(rounds)
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    text = env.get_template(TEMPLATE_NAME).render(
        host=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        rounds=rounds,
        micro_rows=micro_rows,
        corpus_rows=corpus_rows,
    )
    log.info("%s", text)


if __name__ == "__main__":
    app()
