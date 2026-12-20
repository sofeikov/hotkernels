"""Benchmark symbolic array representations in `prototypes/lazy/` (issue 595).

Measures 16M microbenchmarks and corpus targets/guards comparing eager NumPy,
`fuse.enable(symbolic=False)`, and `fuse.enable(symbolic=True)`. Checks
bit-exactness against eager NumPy before timing and tracks peak RSS delta.

Run with:
    uv run --group apps --group codebases python -m prototypes.lazy.programs.symbolic_bench
"""
from __future__ import annotations

import json
import logging
import platform
import resource
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import typer
from jinja2 import Environment, FileSystemLoader

from prototypes.lazy import fuse, get_lazy
from prototypes.lazy.programs import codebases, corpus

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Directory holding Jinja templates.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
# Template file formatting the benchmark output.
TEMPLATE_NAME = "symbolic_bench.txt"
# Default timed rounds per mode; best (minimum) time is reported.
DEFAULT_ROUNDS = 5
# Microbenchmark element count (128 MiB float64 / int64).
MICRO_N = 16_000_000
# Deterministic RNG seed.
RNG_SEED = 595
# Corpus targets and dense regression guards.
CORPUS_TARGETS = (
    ("perlin_noise", "target"),
    ("speech_mfcc", "target"),
    ("dlfs_convnet", "target"),
    ("prysm_zernike", "target"),
    ("veros_tke", "target"),
    ("veros_eos", "guard"),
    ("pvlib_solar", "guard"),
    ("hdiff", "guard"),
)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class MicroRow:
    """One microbenchmark timing row."""

    # Workload name.
    name: str
    # Best eager NumPy runtime in milliseconds.
    numpy_ms: float
    # Best `fuse.enable(symbolic=False)` runtime in milliseconds.
    dense_ms: float
    # Best `fuse.enable(symbolic=True)` runtime in milliseconds.
    sym_ms: float

    @property
    def vs_dense(self) -> float:
        """Speedup of symbolic over dense fusion."""
        return self.dense_ms / self.sym_ms if self.sym_ms > 0 else 0.0

    @property
    def vs_numpy(self) -> float:
        """Speedup of symbolic over eager NumPy."""
        return self.numpy_ms / self.sym_ms if self.sym_ms > 0 else 0.0


@dataclass(frozen=True)
class CorpusRow:
    """One corpus benchmark timing and peak RSS row."""

    # Program name.
    name: str
    # Role: "target" or "guard".
    role: str
    # Best eager NumPy runtime in milliseconds.
    numpy_ms: float
    # Best `fuse.enable(symbolic=False)` runtime in milliseconds.
    dense_ms: float
    # Best `fuse.enable(symbolic=True)` runtime in milliseconds.
    sym_ms: float
    # Peak RSS during dense run in MiB.
    dense_rss_mb: float
    # Peak RSS during symbolic run in MiB.
    sym_rss_mb: float

    @property
    def vs_dense(self) -> float:
        """Speedup of symbolic over dense fusion."""
        return self.dense_ms / self.sym_ms if self.sym_ms > 0 else 0.0


def _rss_mb() -> float:
    """Return process peak RSS in MiB (platform-normalized)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _gather_all(value: Any) -> Any:
    """Recursively gather any `LazyArray` values returned by a program."""
    if hasattr(value, "gather"):
        return value.gather()
    if isinstance(value, tuple):
        return tuple(_gather_all(item) for item in value)
    if isinstance(value, list):
        return [_gather_all(item) for item in value]
    return value


def _same_bits(expected: Any, got: Any) -> bool:
    """Check bit-exact equality between NumPy and gathered outputs."""
    if isinstance(expected, tuple):
        return isinstance(got, tuple) and len(expected) == len(got) and all(
            _same_bits(a, b) for a, b in zip(expected, got)
        )
    ea = np.asarray(expected)
    ga = np.asarray(got)
    if ea.dtype != ga.dtype or ea.shape != ga.shape:
        return False
    if ea.dtype.kind == "f":
        return bool(np.array_equal(ea.view(f"u{ea.dtype.itemsize}"), ga.view(f"u{ga.dtype.itemsize}")))
    return bool(np.array_equal(ea, ga))


def _time_best(fn: Callable[[], Any], rounds: int) -> float:
    """Run `fn()` `rounds` times and return the minimum duration in milliseconds."""
    best = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn()
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            fn()
            best = min(best, (time.perf_counter_ns() - t0) / 1e6)
    return best


def _run_microbenchmarks(n: int, rounds: int) -> list[MicroRow]:
    """Run 16M symbolic microbenchmarks across eager NumPy, dense fusion, and symbolic fusion."""
    rng = np.random.default_rng(RNG_SEED)
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    base_bc = rng.standard_normal(1000)
    base_rp = rng.standard_normal(1000)
    rep_factor = n // 1000
    rows_bc = n // 1000

    cases: list[tuple[str, Callable[[Any], Any]]] = [
        ("x + arange(N, f64)", lambda lib: lib.asarray(x) + lib.arange(n, dtype=np.float64)),
        ("x * full(N, 0.5) + y", lambda lib: lib.asarray(x) * lib.full(n, 0.5, dtype=np.float64) + lib.asarray(y)),
        ("zeros(N).sum()", lambda lib: lib.sum(lib.zeros(n, dtype=np.float64))),
        ("arange(N, i64).sum()", lambda lib: lib.sum(lib.arange(n, dtype=np.int64))),
        ("x + broadcast_to(1K)", lambda lib: lib.asarray(x) + lib.broadcast_to(lib.asarray(base_bc), (rows_bc, 1000)).reshape(n)),
        ("x + repeat(1K, 16K)", lambda lib: lib.asarray(x) + lib.repeat(lib.asarray(base_rp), rep_factor)),
    ]

    results: list[MicroRow] = []
    for name, fn in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = fn(np)
        numpy_ms = _time_best(lambda f=fn: f(np), rounds)

        fuse.enable(symbolic=False, bitmasks=True)
        try:
            lz = get_lazy()
            got_dense = _gather_all(fn(lz))
            if not _same_bits(expected, got_dense):
                log.warning("dense mismatch on %s", name)
            dense_ms = _time_best(lambda f=fn, l=lz: _gather_all(f(l)), rounds)
        finally:
            fuse.disable()

        fuse.enable(symbolic=True, bitmasks=True)
        try:
            lz = get_lazy()
            got_sym = _gather_all(fn(lz))
            if not _same_bits(expected, got_sym):
                raise AssertionError(f"bit-exact mismatch on {name}")
            sym_ms = _time_best(lambda f=fn, l=lz: _gather_all(f(l)), rounds)
        finally:
            fuse.disable()

        results.append(MicroRow(name, numpy_ms, dense_ms, sym_ms))
    return results


def _load_programs() -> dict[str, Any]:
    """Load corpus and codebase programs by name."""
    all_progs: dict[str, Any] = {}
    for prog in corpus.by_name():
        all_progs[prog.name] = prog
    for prog in codebases.programs():
        all_progs[prog.name] = prog
    return all_progs


def _measure_single_subprocess(name: str, mode: str, rounds: int) -> tuple[float, float]:
    """Run one `(program, mode)` in a fresh subprocess to isolate its true peak RSS."""
    cmd = [sys.executable, "-m", "prototypes.lazy.programs.symbolic_bench",
           "--single", name, "--mode", mode, "--rounds", str(rounds)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            data = json.loads(line[len("RESULT_JSON:"):])
            return float(data["ms"]), float(data["rss_mb"])
    raise RuntimeError(f"missing RESULT_JSON from subprocess for {name}/{mode}: {proc.stdout}\n{proc.stderr}")


def _run_corpus(rounds: int) -> list[CorpusRow]:
    """Run corpus targets and dense regression guards with isolated per-mode peak RSS."""
    registry = _load_programs()
    rows: list[CorpusRow] = []
    for name, role in CORPUS_TARGETS:
        prog = registry.get(name)
        if prog is None or not prog.available:
            log.info("skipping %s (unavailable)", name)
            continue
        numpy_ms, _ = _measure_single_subprocess(name, "numpy", rounds)
        dense_ms, dense_rss = _measure_single_subprocess(name, "dense", rounds)
        sym_ms, sym_rss = _measure_single_subprocess(name, "sym", rounds)
        rows.append(CorpusRow(name, role, numpy_ms, dense_ms, sym_ms, dense_rss, sym_rss))
    return rows


@app.command()
def main(
    n: int = typer.Option(MICRO_N, help="Element count for microbenchmarks."),
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per workload (best kept)."),
    skip_corpus: bool = typer.Option(False, help="Run only microbenchmarks."),
    single: str = typer.Option("", help="Internal: measure a single corpus program in isolation."),
    mode: str = typer.Option("sym", help="Internal: mode for --single (numpy, dense, sym)."),
) -> None:
    """Run symbolic array benchmarks and print a summary table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if single:
        registry = _load_programs()
        prog = registry[single]
        inputs = prog.make(corpus.LARGE)
        if mode == "numpy":
            ms = _time_best(lambda p=prog, inp=inputs: p.run(np, inp), rounds)
        else:
            fuse.enable(symbolic=(mode == "sym"), bitmasks=True)
            try:
                lz = get_lazy()
                ms = _time_best(lambda p=prog, inp=inputs, l=lz: _gather_all(p.run(l, inp)), rounds)
            finally:
                fuse.disable()
        sys.stdout.write(f"RESULT_JSON:{json.dumps({'ms': ms, 'rss_mb': _rss_mb()})}\n")
        return
    micro_rows = _run_microbenchmarks(n, rounds)
    corpus_rows = [] if skip_corpus else _run_corpus(rounds)
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    report = env.get_template(TEMPLATE_NAME).render(
        arch=platform.machine(),
        python=platform.python_version(),
        numpy_version=np.__version__,
        rounds=rounds,
        micro_n=n,
        micro_rows=micro_rows,
        corpus_rows=corpus_rows,
    )
    log.info("%s", report.strip())


if __name__ == "__main__":
    app()
