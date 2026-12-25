"""Benchmark bit-packed decimal `float64` comparisons without decoding (issue 662).

Measures per-scan micro-benchmarks (comparison, fused range comparison, decode)
plus end-to-end multi-comparison programs that include `encode_decimal` inside
the timed region. Compares against plain NumPy (`np`), eager `hotkernels` (`hk`),
and dense lazy with fused bitmask predicates (`lz`).

Run with:
    uv run python -m prototypes.lazy.programs.decimal_bench --rounds 5
"""
from __future__ import annotations

import logging
import math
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

from prototypes.lazy import compressed, encode_decimal, fuse, get_lazy

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Template location.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
TEMPLATE_NAME = "decimal_bench.txt"
# Default benchmark size and timing rounds.
DEFAULT_N = 16_000_000
DEFAULT_ROUNDS = 5
RNG_SEED = 662
# Sweep counts evaluated in end-to-end threshold programs (encoding included).
SWEEP_COUNTS: tuple[int, ...] = (10, 20, 32, 50)
# Price bands for the lognormal sales-table program (20 contiguous bands).
PRICE_BAND_EDGES: tuple[float, ...] = tuple(
    round(float(x), 2) for x in np.geomspace(1.0, 400.0, 21)
)
PRICE_THRESHOLDS: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0, 200.0, 500.0)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class OpRow:
    """One per-operation benchmark row."""

    # Dataset name.
    name: str
    # Physical compression ratio (`dense_nbytes / compressed_nbytes`).
    ratio: float
    # Best `encode_decimal` time in ms.
    encode_ms: float
    # Operation label.
    op: str
    # Best plain NumPy time in ms.
    numpy_ms: float
    # Best eager dense `hotkernels` time in ms.
    hk_ms: float
    # Best dense lazy (`bitmasks=True`) time in ms.
    lz_ms: float
    # Best bit-packed decimal time in ms.
    dec_ms: float

    @property
    def vs_np(self) -> float:
        """Speedup over plain NumPy."""
        return self.numpy_ms / self.dec_ms if self.dec_ms > 0 else 0.0

    @property
    def vs_hk(self) -> float:
        """Speedup over eager dense `hotkernels`."""
        return self.hk_ms / self.dec_ms if self.dec_ms > 0 else 0.0

    @property
    def vs_lz(self) -> float:
        """Speedup over dense lazy with fused bitmask predicates."""
        return self.lz_ms / self.dec_ms if self.dec_ms > 0 else 0.0

    @property
    def breakeven_lz(self) -> str:
        """Scans needed to repay encoding against dense lazy, or '-' if never."""
        saved = self.lz_ms - self.dec_ms
        if saved <= 0:
            return "-"
        return f"{math.ceil(self.encode_ms / saved)}"


@dataclass(frozen=True)
class ProgRow:
    """One end-to-end multi-comparison program row (encoding included)."""

    # Program name.
    name: str
    # Number of comparison scans executed after encoding.
    scans: int
    # Best plain NumPy time in ms.
    numpy_ms: float
    # Best eager dense `hotkernels` time in ms.
    hk_ms: float
    # Best dense lazy (`bitmasks=True`) time in ms.
    lz_ms: float
    # Best `encode_decimal` + compressed scans time in ms.
    dec_ms: float

    @property
    def vs_np(self) -> float:
        """Speedup over plain NumPy."""
        return self.numpy_ms / self.dec_ms if self.dec_ms > 0 else 0.0

    @property
    def vs_hk(self) -> float:
        """Speedup over eager dense `hotkernels`."""
        return self.hk_ms / self.dec_ms if self.dec_ms > 0 else 0.0

    @property
    def vs_lz(self) -> float:
        """Speedup over dense lazy with fused bitmask predicates."""
        return self.lz_ms / self.dec_ms if self.dec_ms > 0 else 0.0


def _time_best(fn: Callable[[], Any], rounds: int) -> float:
    """Warm up once and return best runtime of `rounds` calls in milliseconds."""
    best = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn()
        for _ in range(rounds):
            t0 = time.perf_counter_ns()
            fn()
            best = min(best, (time.perf_counter_ns() - t0) / 1e6)
    return best


def _g(val: Any) -> Any:
    """Gather a `LazyArray`, or return an already-computed value."""
    return val.gather() if hasattr(val, "gather") else val


def _make_datasets(n: int) -> list[tuple[str, np.ndarray, float, float, float]]:
    """Build representative decimal `float64` datasets at size `n`.

    Returns:
        List of `(name, array, cmp_thr, range_lo, range_hi)`.
    """
    rng = np.random.default_rng(RNG_SEED)
    prices_500 = np.round(rng.uniform(0.0, 500.0, size=n), 2)
    prices_5000 = np.round(rng.uniform(0.0, 5000.0, size=n), 2)
    prices_5000_exc = prices_5000.copy()
    exc_mask = rng.random(n) < 0.02
    exc_idx = np.flatnonzero(exc_mask)
    prices_5000_exc[exc_idx[::3]] = np.nan
    prices_5000_exc[exc_idx[1::3]] = np.inf
    prices_5000_exc[exc_idx[2::3]] = rng.random(exc_idx[2::3].size) * 5000.0
    lognorm_sales = np.round(rng.lognormal(2.5, 1.0, size=n), 2)
    sensor_3dec = np.round(rng.normal(20.0, 5.0, size=n), 3)
    return [
        ("price_500_2dec", prices_500, 250.0, 100.0, 300.0),
        ("price_5000_2dec", prices_5000, 2500.0, 1000.0, 3000.0),
        ("price_5000_2dec_2exc", prices_5000_exc, 2500.0, 1000.0, 3000.0),
        ("lognormal_sales_2dec", lognorm_sales, 20.0, 10.0, 50.0),
        ("sensor_3dec", sensor_3dec, 20.0, 15.0, 25.0),
    ]


def _bench_quad(np_fn: Callable[[], Any], lz_fn: Callable[[], Any],
                dec_fn: Callable[[], Any], rounds: int) -> tuple[float, float, float, float]:
    """Time plain NumPy, eager `hotkernels`, dense lazy (`bitmasks=True`), and decimal."""
    hotkernels.uninstall()
    fuse.disable()
    np_ms = _time_best(np_fn, rounds)
    hotkernels.install()
    hk_ms = _time_best(np_fn, rounds)
    hotkernels.uninstall()
    fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    lz_ms = _time_best(lz_fn, rounds)
    dec_ms = _time_best(dec_fn, rounds)
    fuse.disable()
    return np_ms, hk_ms, lz_ms, dec_ms


def _run_op_suite(datasets: list[tuple[str, np.ndarray, float, float, float]], rounds: int) -> list[OpRow]:
    """Measure per-operation timings and break-even counts."""
    lz = get_lazy()
    rows: list[OpRow] = []
    for name, arr, thr, lo, hi in datasets:
        fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
        enc_ms = _time_best(lambda a=arr: encode_decimal(a, max_bit_width=64.0), rounds)
        dec = encode_decimal(arr, max_bit_width=64.0)
        assert dec._node.rep == compressed.RepKind.ALP_FLOAT, f"{name} did not encode as ALP_FLOAT"
        ratio = arr.nbytes / dec._node.value.physical_nbytes
        dense_lz = lz.asarray(arr)

        # Correctness assertions before timing.
        exp_cmp = int(np.count_nonzero(arr > thr))
        exp_rng = int(np.count_nonzero((arr >= lo) & (arr < hi)))
        assert int(_g(lz.count_nonzero(dec > thr))) == exp_cmp
        assert int(_g(lz.count_nonzero(dense_lz > thr))) == exp_cmp
        assert int(_g(lz.count_nonzero((dec >= lo) & (dec < hi)))) == exp_rng
        assert int(_g(lz.count_nonzero((dense_lz >= lo) & (dense_lz < hi)))) == exp_rng
        np.testing.assert_array_equal(dec._node.value.materialize().view(np.uint64), arr.view(np.uint64))
        fuse.disable()

        for op_name, np_fn, lz_fn, dec_fn in (
            ("cmp", lambda a=arr, t=thr: np.count_nonzero(a > t),
             lambda d=dense_lz, t=thr: _g(lz.count_nonzero(d > t)),
             lambda d=dec, t=thr: _g(lz.count_nonzero(d > t))),
            ("range", lambda a=arr, l=lo, h=hi: np.count_nonzero((a >= l) & (a < h)),
             lambda d=dense_lz, l=lo, h=hi: _g(lz.count_nonzero((d >= l) & (d < h))),
             lambda d=dec, l=lo, h=hi: _g(lz.count_nonzero((d >= l) & (d < h)))),
            ("decode", lambda a=arr: a.copy(),
             lambda a=arr: a.copy(),
             lambda d=dec: d._node.value.materialize()),
        ):
            np_ms, hk_ms, lz_ms, dec_ms = _bench_quad(np_fn, lz_fn, dec_fn, rounds)
            rows.append(OpRow(name=name, ratio=ratio, encode_ms=enc_ms, op=op_name,
                              numpy_ms=np_ms, hk_ms=hk_ms, lz_ms=lz_ms, dec_ms=dec_ms))
    return rows


def _price_band_program_np(arr: np.ndarray) -> list[int]:
    """Count rows in 20 lognormal price bands plus 10 threshold counts using NumPy."""
    counts = [int(np.count_nonzero((arr >= PRICE_BAND_EDGES[i]) & (arr < PRICE_BAND_EDGES[i + 1])))
              for i in range(len(PRICE_BAND_EDGES) - 1)]
    counts.extend(int(np.count_nonzero(arr > t)) for t in PRICE_THRESHOLDS)
    return counts


def _price_band_program_lz(arr: np.ndarray) -> list[int]:
    """Count rows in 20 price bands plus 10 thresholds on dense lazy (`bitmasks=True`)."""
    lz = get_lazy()
    d = lz.asarray(arr)
    counts = [int(_g(lz.count_nonzero((d >= PRICE_BAND_EDGES[i]) & (d < PRICE_BAND_EDGES[i + 1]))))
              for i in range(len(PRICE_BAND_EDGES) - 1)]
    counts.extend(int(_g(lz.count_nonzero(d > t))) for t in PRICE_THRESHOLDS)
    return counts


def _price_band_program_dec(arr: np.ndarray) -> list[int]:
    """Encode `arr` and count rows in 20 price bands plus 10 thresholds without decoding."""
    lz = get_lazy()
    dec = encode_decimal(arr)
    counts = [int(_g(lz.count_nonzero((dec >= PRICE_BAND_EDGES[i]) & (dec < PRICE_BAND_EDGES[i + 1]))))
              for i in range(len(PRICE_BAND_EDGES) - 1)]
    counts.extend(int(_g(lz.count_nonzero(dec > t))) for t in PRICE_THRESHOLDS)
    return counts


def _sweep_np(arr: np.ndarray, thresholds: list[float]) -> list[int]:
    """Count rows >= each threshold using NumPy."""
    return [int(np.count_nonzero(arr >= t)) for t in thresholds]


def _sweep_lz(arr: np.ndarray, thresholds: list[float]) -> list[int]:
    """Count rows >= each threshold on dense lazy (`bitmasks=True`)."""
    lz = get_lazy()
    d = lz.asarray(arr)
    return [int(_g(lz.count_nonzero(d >= t))) for t in thresholds]


def _sweep_dec(arr: np.ndarray, thresholds: list[float]) -> list[int]:
    """Encode `arr` and count rows >= each threshold without decoding."""
    lz = get_lazy()
    dec = encode_decimal(arr)
    return [int(_g(lz.count_nonzero(dec >= t))) for t in thresholds]


def _run_programs(datasets: list[tuple[str, np.ndarray, float, float, float]], rounds: int) -> list[ProgRow]:
    """Time end-to-end multi-comparison programs with `encode_decimal` included."""
    by_name = {name: arr for name, arr, *_ in datasets}
    prog_rows: list[ProgRow] = []

    sales = by_name["lognormal_sales_2dec"]
    fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    exp = _price_band_program_np(sales)
    assert _price_band_program_lz(sales) == exp
    assert _price_band_program_dec(sales) == exp
    fuse.disable()
    np_ms, hk_ms, lz_ms, dec_ms = _bench_quad(
        lambda a=sales: _price_band_program_np(a),
        lambda a=sales: _price_band_program_lz(a),
        lambda a=sales: _price_band_program_dec(a),
        rounds,
    )
    prog_rows.append(ProgRow("lognormal_sales price bands + thresholds", 30, np_ms, hk_ms, lz_ms, dec_ms))

    for ds_name, lo, hi in (("price_500_2dec", 10.0, 490.0), ("price_5000_2dec_2exc", 100.0, 4900.0)):
        arr = by_name[ds_name]
        for k in SWEEP_COUNTS:
            thrs = [round(float(x), 2) for x in np.linspace(lo, hi, k)]
            fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
            exp = _sweep_np(arr, thrs)
            assert _sweep_lz(arr, thrs) == exp
            assert _sweep_dec(arr, thrs) == exp
            fuse.disable()
            np_ms, hk_ms, lz_ms, dec_ms = _bench_quad(
                lambda a=arr, ts=thrs: _sweep_np(a, ts),
                lambda a=arr, ts=thrs: _sweep_lz(a, ts),
                lambda a=arr, ts=thrs: _sweep_dec(a, ts),
                rounds,
            )
            prog_rows.append(ProgRow(f"{ds_name} threshold sweep", k, np_ms, hk_ms, lz_ms, dec_ms))
    return prog_rows


def main(
    n: int = typer.Option(DEFAULT_N, help="Number of float64 elements."),
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per case (best kept)."),
) -> None:
    """Run the decimal float64 comparison benchmark suite and render the report."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    datasets = _make_datasets(n)
    op_rows = _run_op_suite(datasets, rounds)
    prog_rows = _run_programs(datasets, rounds)

    rng = np.random.default_rng(RNG_SEED + 1)
    noisy = rng.random(n)
    fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    probe_ms = _time_best(lambda a=noisy: encode_decimal(a), rounds)
    probe_rep = compressed.REP_NAMES[int(encode_decimal(noisy)._node.rep)]
    fuse.disable()

    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    text = env.get_template(TEMPLATE_NAME).render(
        arch=platform.machine(),
        python=platform.python_version(),
        numpy_version=np.__version__,
        n=n,
        rounds=rounds,
        op_rows=op_rows,
        prog_rows=prog_rows,
        probe_name="uniform_random_f64",
        probe_ms=probe_ms,
        probe_rep=probe_rep,
    )
    log.info("%s", text)


if __name__ == "__main__":
    typer.run(main)
