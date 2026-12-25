"""Benchmark SIMD bitpacked integers (FOR/DELTA) against dense hotkernels and NumPy (issue 597).

Measures `sum`, `argmin`, `argmax`, scalar comparison to `Bitmask`, `clip`,
`searchsorted` and decoding for blocks of both forms. Decoding is compared with a
copy of the dense array. Width 13 stands for the widths that are not a multiple of 4.
Then it times `sum`, comparison, `argmax`, decoding and encoding of 7-bit values and
of a clock, with a share of outliers.
Last, the same scans and decoding of `int32` arrays, whose dense form is half as large.
One of them counts up and starts again: its differences are packed, and no block's bounds
decide a comparison.

Run with:
    uv run python -m prototypes.lazy.programs.bitpacked_bench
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

from prototypes.lazy import encode_bitpacked_int, fuse, get_lazy

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Template directory and filename.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
TEMPLATE_NAME = "bitpacked_bench.txt"
# Default benchmark sizes, bit widths, and timing rounds.
DEFAULT_SIZES: tuple[int, ...] = (4_096, 65_536, 1_000_000, 16_000_000)
DEFAULT_WIDTHS: tuple[int, ...] = (8, 13, 16, 20)
DEFAULT_ROUNDS = 5
SEARCH_NEEDLES = 10_000
# Bit widths of the `int32` cases.
INT32_WIDTHS: tuple[int, ...] = (4, 8, 12, 16, 20, 24)
# Values before the repeating `int32` case starts again.
INT32_PERIOD = 1000
# Outliers: their shares of the data, and the value that stands for a missing one.
OUTLIER_SHARES: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05)
MISSING = np.iinfo(np.int64).min
# The other values lie below this one, and a comparison splits them in the middle.
SMALL_VALUES = 100
# The clock, in microseconds: where it starts (in 2025), its tick, the noise on a tick, and the
# minute that passes where ticks were lost.
CLOCK_START = 1_750_000_000_000_000
CLOCK_TICK = 1000
CLOCK_NOISE = 8
CLOCK_GAP = 60_000_000
# Values in a block of `BitpackedInt`.
BLOCK = 1024
RNG_SEED = 597

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class BenchRow:
    """One bitpacked integer benchmark row."""

    # Human-readable label (`mode/op w=.. n=..`).
    label: str
    # Best plain NumPy runtime in milliseconds.
    numpy_ms: float
    # Best dense `hotkernels`-accelerated NumPy runtime in milliseconds.
    hk_ms: float
    # Best bitpacked lazy runtime in milliseconds.
    bp_ms: float
    # Physical compression ratio (`dense_nbytes / bitpacked_nbytes`).
    ratio: float

    @property
    def speedup_vs_hk(self) -> float:
        """Speedup of bitpacked execution over dense `hotkernels`."""
        return self.hk_ms / self.bp_ms if self.bp_ms > 0 else 0.0

    @property
    def speedup_vs_np(self) -> float:
        """Speedup of bitpacked execution over plain NumPy."""
        return self.numpy_ms / self.bp_ms if self.bp_ms > 0 else 0.0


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


def _make_for_data(rng: np.random.Generator, n: int, width: int) -> np.ndarray:
    """Generate uniform `int64` FOR data spanning `width` bits above a nonzero base."""
    hi = (1 << width) - 1
    return rng.integers(0, hi, size=n, dtype=np.int64, endpoint=True) + np.int64(1_000_000)


def _make_delta_data(rng: np.random.Generator, n: int, width: int) -> np.ndarray:
    """Generate strictly non-decreasing `int64` DELTA data with `width`-bit gaps."""
    max_d = (1 << width) - 1
    deltas = rng.integers(1, max(1, max_d), size=n - 1, dtype=np.int64, endpoint=True)
    out = np.empty(n, dtype=np.int64)
    out[0] = 1_000_000
    out[1:] = out[0] + np.cumsum(deltas, dtype=np.int64)
    return out


def _bench_pair(label: str, np_fn: Callable[[], Any], bp_fn: Callable[[], Any],
                ratio: float, rounds: int) -> BenchRow:
    """Measure one operation under plain NumPy, dense `hotkernels`, and bitpacked lazy."""
    hotkernels.uninstall()
    np_ms = _time_best(np_fn, rounds)
    hotkernels.install()
    hk_ms = _time_best(np_fn, rounds)
    fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    try:
        bp_ms = _time_best(bp_fn, rounds)
    finally:
        fuse.disable()
    return BenchRow(label=label, numpy_ms=np_ms, hk_ms=hk_ms, bp_ms=bp_ms, ratio=ratio)


def _run_suite(sizes: tuple[int, ...], widths: tuple[int, ...], rounds: int) -> list[BenchRow]:
    """Run FOR and DELTA benchmarks across all requested `(size, width)` pairs."""
    rng = np.random.default_rng(RNG_SEED)
    lz = get_lazy()
    rows: list[BenchRow] = []
    for n in sizes:
        size_tag = f"{n // 1_000_000}M" if n >= 1_000_000 and n % 1_000_000 == 0 else f"{n // 1024}K"
        for width in widths:
            for_arr = _make_for_data(rng, n, width)
            delta_arr = _make_delta_data(rng, n, width)
            # Sorted data with the same width in every block.
            sorted_arr = (for_arr - 1_000_000) + (np.arange(n) // BLOCK << width)
            sorted_arr = np.sort(sorted_arr, kind="stable")
            near = sorted_arr[rng.integers(0, n, size=min(SEARCH_NEEDLES, n))]
            mid_delta = int(delta_arr[n // 2])
            mid_for = int(1_000_000 + (1 << (width - 1)))
            lo_for = int(1_000_000 + (1 << (width - 2)))
            hi_for = int(1_000_000 + (3 << (width - 2)))
            needles = rng.integers(int(delta_arr[0]), int(delta_arr[-1]),
                                   size=min(SEARCH_NEEDLES, n), dtype=np.int64, endpoint=True)

            fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
            bp_for = encode_bitpacked_int(for_arr, mode="for", max_bit_width=64)
            bp_delta = encode_bitpacked_int(delta_arr, mode="delta", max_bit_width=64)
            bp_sorted = encode_bitpacked_int(sorted_arr, mode="for", max_bit_width=64)
            ratio_for = for_arr.nbytes / bp_for._node.value.physical_nbytes
            ratio_delta = delta_arr.nbytes / bp_delta._node.value.physical_nbytes
            fuse.disable()

            rows.append(_bench_pair(f"for/sum w={width:<2} n={size_tag}",
                                    lambda a=for_arr: np.sum(a),
                                    lambda b=bp_for: _g(lz.sum(b)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/argmin w={width:<2} n={size_tag}",
                                    lambda a=for_arr: np.argmin(a),
                                    lambda b=bp_for: _g(lz.argmin(b)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/argmax w={width:<2} n={size_tag}",
                                    lambda a=for_arr: np.argmax(a),
                                    lambda b=bp_for: _g(lz.argmax(b)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/cmp w={width:<2} n={size_tag}",
                                    lambda a=for_arr, s=mid_for: np.count_nonzero(a > s),
                                    lambda b=bp_for, s=mid_for: _g(lz.count_nonzero(b > s)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/clip w={width:<2} n={size_tag}",
                                    lambda a=for_arr, lo=lo_for, hi=hi_for: np.clip(a, lo, hi),
                                    lambda b=bp_for, lo=lo_for, hi=hi_for: _g(lz.clip(b, lo, hi)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/decode w={width:<2} n={size_tag}",
                                    lambda a=for_arr: a.copy(),
                                    lambda b=bp_for: b._node.value.materialize(),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"for/search w={width:<2} n={size_tag}",
                                    lambda a=sorted_arr, v=near: np.searchsorted(a, v),
                                    lambda b=bp_sorted, v=near: _g(lz.searchsorted(b, v)),
                                    ratio_for, rounds))
            rows.append(_bench_pair(f"delta/cmp w={width:<2} n={size_tag}",
                                    lambda a=delta_arr, s=mid_delta: np.count_nonzero(a > s),
                                    lambda b=bp_delta, s=mid_delta: _g(lz.count_nonzero(b > s)),
                                    ratio_delta, rounds))
            rows.append(_bench_pair(f"delta/decode w={width:<2} n={size_tag}",
                                    lambda a=delta_arr: a.copy(),
                                    lambda b=bp_delta: b._node.value.materialize(),
                                    ratio_delta, rounds))
            rows.append(_bench_pair(f"delta/sum w={width:<2} n={size_tag}",
                                    lambda a=delta_arr: np.sum(a),
                                    lambda b=bp_delta: _g(lz.sum(b)),
                                    ratio_delta, rounds))
            rows.append(_bench_pair(f"delta/search w={width:<2} n={size_tag}",
                                    lambda a=delta_arr, v=needles: np.searchsorted(a, v),
                                    lambda b=bp_delta, v=needles: _g(lz.searchsorted(b, v)),
                                    ratio_delta, rounds))
    return rows


def _run_outliers(n: int, rounds: int) -> list[BenchRow]:
    """Time scans, decoding and encoding of data with a share of outliers.

    Args:
        n: Element count.
        rounds: Timed rounds per case.

    Returns:
        Rows for 7-bit values with a sentinel far below them, and for a clock that loses ticks.
    """
    rng = np.random.default_rng(RNG_SEED)
    lz = get_lazy()
    rows: list[BenchRow] = []
    for share in OUTLIER_SHARES:
        chosen = rng.random(n) < share
        small = np.where(chosen, MISSING, rng.integers(0, SMALL_VALUES, size=n))
        ticks = np.where(chosen, CLOCK_GAP, CLOCK_TICK) + rng.integers(0, CLOCK_NOISE, size=n)
        clock = CLOCK_START + np.cumsum(ticks)
        for name, arr, limit in (("small", small, SMALL_VALUES // 2), ("clock", clock, int(clock[n // 2]))):
            fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
            packed = encode_bitpacked_int(arr, max_bit_width=64)
            ratio = arr.nbytes / packed._node.value.physical_nbytes
            fuse.disable()
            tag = f"{name}/{{}} {share:.1%}"
            rows.append(_bench_pair(tag.format("sum"), lambda a=arr: np.sum(a),
                                    lambda b=packed: _g(lz.sum(b)), ratio, rounds))
            rows.append(_bench_pair(tag.format("cmp"), lambda a=arr, s=limit: np.count_nonzero(a > s),
                                    lambda b=packed, s=limit: _g(lz.count_nonzero(b > s)), ratio, rounds))
            rows.append(_bench_pair(tag.format("argmax"), lambda a=arr: np.argmax(a),
                                    lambda b=packed: _g(lz.argmax(b)), ratio, rounds))
            rows.append(_bench_pair(tag.format("decode"), lambda a=arr: a.copy(),
                                    lambda b=packed: b._node.value.materialize(), ratio, rounds))
            rows.append(_bench_pair(tag.format("encode"), lambda a=arr: a.copy(),
                                    lambda a=arr: encode_bitpacked_int(a, max_bit_width=64), ratio, rounds))
    return rows


def _run_int32(n: int, widths: tuple[int, ...], rounds: int) -> list[BenchRow]:
    """Time scans and decoding of `int32` arrays.

    Args:
        n: Element count.
        widths: Bits of the values.
        rounds: Timed rounds per case.

    Returns:
        Rows for each width, and for a sequence that repeats.
    """
    rng = np.random.default_rng(RNG_SEED)
    lz = get_lazy()
    rows: list[BenchRow] = []
    cases = [(f"w={width}", rng.integers(0, 1 << width, size=n, dtype=np.int32), "for", 1 << (width - 1))
             for width in widths]
    cases.append(("repeating", (np.arange(n) % INT32_PERIOD).astype(np.int32), "auto", INT32_PERIOD // 2))
    for case, arr, mode, middle in cases:
        fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
        packed = encode_bitpacked_int(arr, mode=mode, max_bit_width=64)
        ratio = arr.nbytes / packed._node.value.physical_nbytes
        fuse.disable()
        rows.append(_bench_pair(f"int32/sum {case}", lambda a=arr: np.sum(a),
                                lambda b=packed: _g(lz.sum(b)), ratio, rounds))
        rows.append(_bench_pair(f"int32/cmp {case}", lambda a=arr, s=middle: np.count_nonzero(a > s),
                                lambda b=packed, s=middle: _g(lz.count_nonzero(b > s)), ratio, rounds))
        rows.append(_bench_pair(f"int32/argmax {case}", lambda a=arr: np.argmax(a),
                                lambda b=packed: _g(lz.argmax(b)), ratio, rounds))
        rows.append(_bench_pair(f"int32/decode {case}", lambda a=arr: a.copy(),
                                lambda b=packed: b._node.value.materialize(), ratio, rounds))
    return rows


def main(
    sizes: str = typer.Option("16000000", help="Comma-separated element counts."),
    widths: str = typer.Option(",".join(map(str, DEFAULT_WIDTHS)), help="Comma-separated bit widths."),
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per case (best kept)."),
    int32: bool = typer.Option(True, help="Also run the `int32` cases, at the largest size."),
    outliers: bool = typer.Option(True, help="Also run the cases with outliers, at the largest size."),
) -> None:
    """Run the bitpacked integer benchmark suite and render the report."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    size_tuple = tuple(int(s.strip()) for s in sizes.split(",") if s.strip())
    width_tuple = tuple(int(w.strip()) for w in widths.split(",") if w.strip())
    rows = _run_suite(size_tuple, width_tuple, rounds) if width_tuple else []
    if outliers:
        rows += _run_outliers(max(size_tuple), rounds)
    if int32:
        rows += _run_int32(max(size_tuple), INT32_WIDTHS, rounds)
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    text = env.get_template(TEMPLATE_NAME).render(
        arch=platform.machine(),
        python=platform.python_version(),
        numpy_version=np.__version__,
        rounds=rounds,
        sizes=[f"{s:,}" for s in size_tuple],
        widths=[str(w) for w in width_tuple],
        rows=rows,
    )
    log.info("%s", text)


if __name__ == "__main__":
    typer.run(main)
