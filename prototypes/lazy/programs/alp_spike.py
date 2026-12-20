"""Time-boxed ALP lossless float64 spike benchmark (issue 597b).

Evaluates compression ratio, encode cost, exact IEEE-754 round-trip fidelity,
and fused L1-decode scan speed (`sum`, `argmax`, scalar comparison to `Bitmask`)
against dense `hotkernels` and plain NumPy on 16M decimal `float64` columns.

Run with:
    uv run python -m prototypes.lazy.programs.alp_spike --threads 1
    uv run python -m prototypes.lazy.programs.alp_spike --threads 4
"""
from __future__ import annotations

import logging
import platform
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import hotkernels
import numpy as np
import typer
from jinja2 import Environment, FileSystemLoader

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Template directory and filename.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
TEMPLATE_NAME = "alp_spike.txt"
# Default element count and rounds.
DEFAULT_N = 16_000_000
DEFAULT_ROUNDS = 5
RNG_SEED = 5972

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class OpRow:
    """One ALP kernel measurement row."""

    # Operation name (`sum`, `argmax`, `cmp_bitmask`).
    op: str
    # Best plain NumPy runtime in milliseconds.
    numpy_ms: float
    # Best dense `hotkernels` runtime in milliseconds.
    hk_ms: float
    # Best ALP fused runtime in milliseconds.
    alp_ms: float
    # Whether the ALP result matches dense NumPy bit-exactly (or exact index/mask).
    exact: bool

    @property
    def speedup_vs_hk(self) -> float:
        """Speedup of ALP fused execution over dense `hotkernels`."""
        return self.hk_ms / self.alp_ms if self.alp_ms > 0 else 0.0

    @property
    def speedup_vs_np(self) -> float:
        """Speedup of ALP fused execution over plain NumPy."""
        return self.numpy_ms / self.alp_ms if self.alp_ms > 0 else 0.0


@dataclass(frozen=True)
class DatasetReport:
    """Compression metrics and op timings for one synthetic decimal dataset."""

    # Dataset identifier.
    name: str
    # Physical compression ratio (`dense_nbytes / alp_physical_bytes`).
    ratio: float
    # Time to encode the full array in milliseconds.
    encode_ms: float
    # Whether full decode matches input bit-for-bit.
    bit_exact: bool
    # Per-operation benchmark rows.
    rows: list[OpRow]


def _time_best(fn: Callable[[], Any], rounds: int) -> float:
    """Warm up once and return best runtime of `rounds` iterations in ms."""
    best = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn()
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            fn()
            best = min(best, (time.perf_counter_ns() - t0) / 1e6)
    return best


def _build_datasets(n: int) -> list[tuple[str, np.ndarray]]:
    """Build price (2-decimal) and sensor (3-decimal) arrays at 0% and 2% exceptions."""
    rng = np.random.default_rng(RNG_SEED)
    price0 = np.round(rng.uniform(1.0, 500.0, size=n), 2)
    price2 = price0.copy()
    idx_p = rng.choice(n, size=max(1, n // 50), replace=False)
    price2[idx_p] += 1.234567890123e-5

    sensor0 = np.round(rng.uniform(-100.0, 100.0, size=n), 3)
    sensor2 = sensor0.copy()
    idx_s = rng.choice(n, size=max(1, n // 50), replace=False)
    sensor2[idx_s] += 9.876543210987e-6

    return [
        ("price_2dec_0exc", price0),
        ("price_2dec_2exc", price2),
        ("sensor_3dec_0exc", sensor0),
        ("sensor_3dec_2exc", sensor2),
    ]


def _bench_op(op: str, np_fn: Callable[[], Any], alp_fn: Callable[[], Any],
              exact: bool, rounds: int) -> OpRow:
    """Time one operation under plain NumPy, dense `hotkernels`, and ALP."""
    hotkernels.uninstall()
    np_ms = _time_best(np_fn, rounds)
    hotkernels.install()
    hk_ms = _time_best(np_fn, rounds)
    alp_ms = _time_best(alp_fn, rounds)
    return OpRow(op=op, numpy_ms=np_ms, hk_ms=hk_ms, alp_ms=alp_ms, exact=exact)


def main(
    n: int = typer.Option(DEFAULT_N, help="Number of float64 elements."),
    threads: int = typer.Option(1, help="Worker thread count for ALP kernels (1 or 4)."),
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per case (best kept)."),
) -> None:
    """Run the ALP lossless float64 spike and render the report."""
    from prototypes.lazy import _fused

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not hasattr(_fused, "alp_encode_f64"):
        raise RuntimeError("_fused was built without ALP spike bindings")

    datasets: list[DatasetReport] = []
    for name, arr in _build_datasets(n):
        t0 = time.perf_counter_ns()
        cap = _fused.alp_encode_f64(arr)
        encode_ms = (time.perf_counter_ns() - t0) / 1e6
        phys = _fused.alp_physical_bytes(cap)
        ratio = arr.nbytes / phys if phys > 0 else 0.0
        decoded = _fused.alp_decode_f64(cap)
        bit_exact = bool(np.array_equal(decoded.view(np.uint64), arr.view(np.uint64)))

        ref_sum = float(np.sum(arr))
        got_sum = float(_fused.alp_sum_f64(cap, threads))
        sum_exact = bool(got_sum == ref_sum)

        ref_argmax = int(np.argmax(arr))
        got_argmax = int(_fused.alp_argmax_f64(cap, threads))
        argmax_exact = (got_argmax == ref_argmax)

        threshold = float(arr[n // 2])
        ref_mask = arr > threshold
        words = _fused.alp_cmp_bitmask_f64(cap, 0, threshold, threads)
        got_mask = np.unpackbits(words.view(np.uint8), bitorder="little")[:n].astype(np.bool_)
        cmp_exact = bool(np.array_equal(got_mask, ref_mask))

        rows = [
            _bench_op("sum", lambda a=arr: np.sum(a), lambda c=cap: _fused.alp_sum_f64(c, threads), sum_exact, rounds),
            _bench_op("argmax", lambda a=arr: np.argmax(a), lambda c=cap: _fused.alp_argmax_f64(c, threads), argmax_exact, rounds),
            _bench_op("cmp_bitmask", lambda a=arr, t=threshold: a > t,
                      lambda c=cap, t=threshold: _fused.alp_cmp_bitmask_f64(c, 0, t, threads), cmp_exact, rounds),
        ]
        datasets.append(DatasetReport(name=name, ratio=ratio, encode_ms=encode_ms, bit_exact=bit_exact, rows=rows))

    hotkernels.uninstall()
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    text = env.get_template(TEMPLATE_NAME).render(
        arch=platform.machine(),
        python=platform.python_version(),
        numpy_version=np.__version__,
        n=n,
        threads=threads,
        rounds=rounds,
        datasets=datasets,
    )
    log.info("%s", text)


if __name__ == "__main__":
    typer.run(main)
