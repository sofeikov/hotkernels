"""Benchmark opt-in async background dispatch of closed fused groups (issue 590).

Measures realistic target workloads where non-NumPy host work runs between large
provably closed fused expressions, comparing eager NumPy, synchronous fusion
(`threads=1` and `threads=4`), and async background dispatch (`threads=1` and
`threads=4`). Verifies bit-exactness against eager NumPy on every workload before
reporting timings.

Run with:
    uv run python -m prototypes.lazy.programs.async_bench
"""
from __future__ import annotations

import json
import logging
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import typer
from jinja2 import Environment, FileSystemLoader

from prototypes.lazy import fuse, get_lazy
from prototypes.lazy.programs import corpus

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Directory holding Jinja templates for lazy-layer tools.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
# Template file formatting the benchmark summary table.
TEMPLATE_NAME = "async_bench.txt"
# Default number of timed rounds per mode; the minimum (best) time is kept.
DEFAULT_ROUNDS = 5
# 2D grid shape for the stencil + checkpoint compression workload (1M elements).
STENCIL_SHAPE = (1024, 1024)
# Number of stencil steps per round.
STENCIL_STEPS = 12
# Slice length (floats) compressed per stencil step for the balanced checkpoint workload (~18 ms on x86-64).
CHECKPOINT_FLOATS = 12_000
# Slice length (floats) for the small-host-work crossover check (~5 ms on x86-64).
SMALL_CHECKPOINT_FLOATS = 4_000
# Compression level used for zlib checkpoint serialization.
CHECKPOINT_LEVEL = 1
# Vector length for the data-pipeline batch-decode and GIL-held orchestration workloads.
VECTOR_SIZE = 1_000_000
# Number of steps per round for the batch-decode workload.
PIPELINE_STEPS = 12
# Number of JSON objects per decoded batch.
JSON_BATCH_ITEMS = 4_000
# Number of steps per round for the pure-Python GIL-held orchestration workload.
ORCHESTRATION_STEPS = 12
# Loop iterations in the pure-Python bookkeeping function holding the GIL.
PYTHON_LOOP_ITERS = 45_000
# Random seed for deterministic input generation.
RNG_SEED = 590


@dataclass
class BenchRow:
    """Timing and counter summary for one target workload."""

    # Workload display name.
    name: str
    # Best elapsed time for eager NumPy in milliseconds.
    numpy_ms: float
    # Best elapsed time for synchronous fusion at threads=1 in milliseconds.
    t1_sync_ms: float
    # Best elapsed time for synchronous fusion at threads=4 in milliseconds.
    t4_sync_ms: float
    # Best elapsed time for async dispatch at threads=1 in milliseconds.
    t1_async_ms: float
    # Best elapsed time for async dispatch at threads=4 in milliseconds.
    t4_async_ms: float
    # Speedup of t1_async relative to t1_sync.
    t1_gain: float
    # Speedup of t4_async relative to t4_sync.
    t4_gain: float
    # Async jobs submitted during the best t1_async round.
    submitted: int
    # Async jobs accepted at gather during the best t1_async round.
    completed: int
    # Total milliseconds spent waiting in `async_wait` during the best t1_async round.
    waited_ms: float


@dataclass
class ZeroOverheadRow:
    """Sanity-check timing for pure-NumPy corpus workloads with async disabled."""

    # Corpus workload name.
    name: str
    # Best elapsed time at threads=1 with async_dispatch=False in milliseconds.
    t1_ms: float
    # Number of async jobs submitted (must be 0).
    submitted: int


def _assert_bit_equal(label: str, actual: Any, expected: Any) -> None:
    """Assert exact dtype, shape, and raw IEEE-754 bits against eager NumPy.

    Args:
        label: Workload name for failure reporting.
        actual: Output produced by the lazy layer.
        expected: Reference output produced by eager NumPy.

    Raises:
        AssertionError: When bits, dtype, or shape differ.
    """
    got = np.asarray(actual)
    ref = np.asarray(expected)
    assert got.dtype == ref.dtype, f"{label}: dtype mismatch {got.dtype} vs {ref.dtype}"
    assert got.shape == ref.shape, f"{label}: shape mismatch {got.shape} vs {ref.shape}"
    assert np.array_equal(got.view(np.uint64), ref.view(np.uint64)), f"{label}: bit mismatch"


def _make_stencil_workload(checkpoint_floats: int = CHECKPOINT_FLOATS,
                           ignore_err: bool = False) -> Callable[[Any, bool], tuple[np.ndarray, int]]:
    """Build a 2D stencil update interleaved with zlib checkpoint compression (`Result.STORE`).

    Args:
        checkpoint_floats: Number of float64 elements compressed per step.
        ignore_err: When True, run under `np.errstate(all='ignore')`.

    Returns:
        Callable taking `(xp, is_lazy)` and returning `(final_array, host_checksum)`.
    """
    rng = np.random.default_rng(RNG_SEED)
    a0 = rng.standard_normal(STENCIL_SHAPE)
    b0 = rng.standard_normal(STENCIL_SHAPE)
    c0 = rng.standard_normal(STENCIL_SHAPE)
    d0 = rng.standard_normal(STENCIL_SHAPE)
    u0 = rng.standard_normal(STENCIL_SHAPE)
    ckpt = a0.ravel()[:checkpoint_floats].tobytes()

    def run(xp: Any, is_lazy: bool) -> tuple[np.ndarray, int]:
        """Run `STENCIL_STEPS` stencil assignments interleaved with zlib compression."""
        la, lb, lc, ld = xp.asarray(a0), xp.asarray(b0), xp.asarray(c0), xp.asarray(d0)
        lu = xp.array(u0)
        checksum = 0
        if ignore_err:
            with np.errstate(all="ignore"):
                for step in range(STENCIL_STEPS):
                    if step % 2 == 0:
                        lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
                    else:
                        lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
                    checksum += len(zlib.compress(ckpt, level=CHECKPOINT_LEVEL))
                return (lu.gather() if is_lazy else lu), checksum
        for step in range(STENCIL_STEPS):
            if step % 2 == 0:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] + lb[2:, 1:-1] + lc[1:-1, :-2] + ld[1:-1, 2:])
            else:
                lu[1:-1, 1:-1] = 0.25 * (la[:-2, 1:-1] - lb[2:, 1:-1] + lc[1:-1, :-2] - ld[1:-1, 2:])
            # Non-NumPy checkpoint compression overlapped with the closed Result.STORE step.
            checksum += len(zlib.compress(ckpt, level=CHECKPOINT_LEVEL))
        return (lu.gather() if is_lazy else lu), checksum

    return run


def _make_pipeline_workload() -> Callable[[Any, bool], tuple[np.ndarray, int]]:
    """Build a feature-transform pipeline interleaved with JSON batch decoding (`np.exp`).

    Returns:
        Callable taking `(xp, is_lazy)` and returning `(final_array, host_checksum)`.
    """
    rng = np.random.default_rng(RNG_SEED + 1)
    a0 = rng.standard_normal(VECTOR_SIZE)
    b0 = rng.standard_normal(VECTOR_SIZE)
    c0 = rng.standard_normal(VECTOR_SIZE)
    d0 = rng.standard_normal(VECTOR_SIZE)
    payload = json.dumps([{"id": i, "x": i * 0.125, "tag": "batch"} for i in range(JSON_BATCH_ITEMS)])

    def run(xp: Any, is_lazy: bool) -> tuple[np.ndarray, int]:
        """Run `PIPELINE_STEPS` fused transforms ending in `np.exp` interleaved with JSON decoding."""
        la, lb, lc, ld = xp.asarray(a0), xp.asarray(b0), xp.asarray(c0), xp.asarray(d0)
        checksum = 0
        last = None
        for step in range(PIPELINE_STEPS):
            scale = 1.0 + 0.01 * step
            out = xp.exp(
                (((la * scale + lb * 0.25) * (lc - ld * 0.75) + xp.sqrt(xp.abs(la * lb) + 1.0)) * 0.5
                 + (lc * lc - ld * 0.1))
                * 0.05
            )
            # Non-NumPy JSON decoding of the next batch runs on the main thread while the fused arg executes.
            checksum += len(json.loads(payload))
            last = out.gather() if is_lazy else out
        assert last is not None
        return last, checksum

    return run


def _make_orchestration_workload() -> Callable[[Any, bool], tuple[np.ndarray, int]]:
    """Build a fused scalar-loss reduction interleaved with pure-Python GIL-held bookkeeping (`np.sum`).

    Returns:
        Callable taking `(xp, is_lazy)` and returning `(final_scalar, host_checksum)`.
    """
    rng = np.random.default_rng(RNG_SEED + 2)
    a0 = rng.standard_normal(VECTOR_SIZE)
    b0 = rng.standard_normal(VECTOR_SIZE)
    c0 = rng.standard_normal(VECTOR_SIZE)
    d0 = rng.standard_normal(VECTOR_SIZE)

    def run(xp: Any, is_lazy: bool) -> tuple[np.ndarray, int]:
        """Run `ORCHESTRATION_STEPS` fused reductions interleaved with a pure-Python loop holding the GIL."""
        la, lb, lc, ld = xp.asarray(a0), xp.asarray(b0), xp.asarray(c0), xp.asarray(d0)
        checksum = 0
        total = np.float64(0.0)
        for step in range(ORCHESTRATION_STEPS):
            scale = 0.5 + 0.05 * step
            loss = xp.sum(((la * scale + lb * 0.25) * (lc - ld * 0.75) + (lc * lc - ld * 0.1)) * 0.25)
            # Pure-Python host work holding the GIL runs while the GIL-free C worker reduces `loss`.
            acc = 0
            for idx in range(PYTHON_LOOP_ITERS):
                acc += (idx * 17 + 3) % 97
            checksum += acc
            total = np.float64(loss.gather() if is_lazy else loss)
        return np.asarray(total), checksum

    return run


def _time_mode(
    fn: Callable[[Any, bool], tuple[np.ndarray, int]],
    ref: np.ndarray,
    label: str,
    rounds: int,
    use_lazy: bool,
    threads: int,
    async_dispatch: bool,
) -> tuple[float, int, int, float]:
    """Measure one execution mode across `rounds`, verifying bit-exactness against `ref`.

    Args:
        fn: Workload callable returning `(result_array, checksum)`.
        ref: Eager NumPy reference array.
        label: Workload name for assertion messages.
        rounds: Number of timed rounds to run.
        use_lazy: Whether to use `get_lazy()` and `fuse.enable()`.
        threads: Worker thread count for `fuse.enable(threads=...)`.
        async_dispatch: Whether to enable async background dispatch.

    Returns:
        Tuple `(best_ms, submitted, completed, waited_ms)`.
    """
    if use_lazy:
        assert fuse.enable(install=False, threads=threads, async_dispatch=async_dispatch)
        xp = get_lazy()
    else:
        fuse.disable()
        xp = np
    best_ms = float("inf")
    best_sub = 0
    best_cmp = 0
    best_wait = 0.0
    try:
        # Warm up once before timing.
        warm, _ = fn(xp, use_lazy)
        _assert_bit_equal(label, warm, ref)
        for _ in range(rounds):
            if use_lazy:
                fuse.reset_async_stats()
            t0 = time.perf_counter()
            got, _ = fn(xp, use_lazy)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            _assert_bit_equal(label, got, ref)
            if dt_ms < best_ms:
                best_ms = dt_ms
                if use_lazy:
                    st = fuse.async_stats()
                    best_sub = st.submitted
                    best_cmp = st.completed
                    best_wait = st.waited_ns / 1_000_000.0
    finally:
        if use_lazy:
            fuse.disable()
    return best_ms, best_sub, best_cmp, best_wait


def _gather_all(value: Any) -> None:
    """Recursively gather any lazy arrays returned by a corpus program.

    Args:
        value: Return value of `prog.run(lnp, data)`.
    """
    if hasattr(value, "gather"):
        value.gather()
    elif isinstance(value, (tuple, list)):
        for item in value:
            _gather_all(item)


def _check_zero_overhead(rounds: int) -> list[ZeroOverheadRow]:
    """Run pure-NumPy corpus workloads with `async_dispatch=False` to confirm zero submissions.

    Args:
        rounds: Number of timed rounds per workload.

    Returns:
        List of `ZeroOverheadRow` measurements.
    """
    rows: list[ZeroOverheadRow] = []
    for prog in corpus.by_name(["veros_eos", "cavity_flow"]):
        if not prog.available:
            continue
        assert fuse.enable(install=False, threads=1, async_dispatch=False)
        try:
            lnp = get_lazy()
            data = prog.make("large")
            _gather_all(prog.run(lnp, data))
            best_ms = float("inf")
            for _ in range(rounds):
                fuse.reset_async_stats()
                t0 = time.perf_counter()
                _gather_all(prog.run(lnp, data))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if dt_ms < best_ms:
                    best_ms = dt_ms
            rows.append(ZeroOverheadRow(name=prog.name, t1_ms=best_ms, submitted=fuse.async_stats().submitted))
        finally:
            fuse.disable()
    return rows


def main(rounds: int = typer.Option(DEFAULT_ROUNDS, "--rounds", "-r", min=1, help="Timed rounds per mode.")) -> None:
    """Run all async-dispatch benchmarks and log the Jinja-rendered summary table.

    Args:
        rounds: Number of timed rounds per mode (best time is reported).
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    workloads = [
        ("stencil_ckpt (STORE+zlib 12k)", _make_stencil_workload(CHECKPOINT_FLOATS)),
        ("stencil_ckpt_sm (STORE+zlib 4k)", _make_stencil_workload(SMALL_CHECKPOINT_FLOATS)),
        ("pipeline_decode (exp+json)", _make_pipeline_workload()),
        ("py_orchestration (sum+GIL loop)", _make_orchestration_workload()),
    ]
    rows: list[BenchRow] = []
    for name, fn in workloads:
        ref, _ = fn(np, False)
        np_ms, _, _, _ = _time_mode(fn, ref, name, rounds, False, 1, False)
        t1_sync, _, _, _ = _time_mode(fn, ref, name, rounds, True, 1, False)
        t4_sync, _, _, _ = _time_mode(fn, ref, name, rounds, True, 4, False)
        t1_async, sub, cmp, wait_ms = _time_mode(fn, ref, name, rounds, True, 1, True)
        t4_async, _, _, _ = _time_mode(fn, ref, name, rounds, True, 4, True)
        rows.append(
            BenchRow(
                name=name,
                numpy_ms=np_ms,
                t1_sync_ms=t1_sync,
                t4_sync_ms=t4_sync,
                t1_async_ms=t1_async,
                t4_async_ms=t4_async,
                t1_gain=t1_sync / t1_async if t1_async > 0 else 0.0,
                t4_gain=t4_sync / t4_async if t4_async > 0 else 0.0,
                submitted=sub,
                completed=cmp,
                waited_ms=wait_ms,
            )
        )
    zero_overhead = _check_zero_overhead(rounds)
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), keep_trailing_newline=True)
    rendered = env.get_template(TEMPLATE_NAME).render(rounds=rounds, rows=rows, zero_overhead=zero_overhead)
    log.info("%s", rendered.rstrip())


if __name__ == "__main__":
    typer.run(main)
