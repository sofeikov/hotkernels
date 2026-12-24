"""Benchmark Dictionary and RLE compressed execution on tabular workloads (issue 596).

Mirrors `delivery/apps/pandas_sales.py` columns at 16M rows plus RLE reductions,
`cumsum`, and high-cardinality / high-run-count fallback overhead checks.

Run with:
    uv run python -m prototypes.lazy.programs.tabular_bench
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

from prototypes.lazy import (
    encode_dictionary,
    encode_rle,
    from_dictionary,
    from_rle,
    fuse,
    get_lazy,
)

# Logger configured by the CLI entry point.
log = logging.getLogger(__name__)
# Template directory and filename.
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
TEMPLATE_NAME = "tabular_bench.txt"
# Default element count and rounds.
DEFAULT_N = 16_000_000
DEFAULT_ROUNDS = 5
RNG_SEED = 596
# Dictionary sizes that need `uint16` codes: within, and past, the table lookup of the ARM64 mask kernel.
WIDE_CARDS = (1_000, 5_000)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class BenchRow:
    """One tabular benchmark result row."""

    # Workload name.
    name: str
    # Best eager NumPy runtime in milliseconds.
    numpy_ms: float
    # Best compressed lazy runtime in milliseconds.
    comp_ms: float
    # Short note describing representation or caveat.
    note: str

    @property
    def speedup(self) -> float:
        """Speedup of compressed execution over eager NumPy."""
        return self.numpy_ms / self.comp_ms if self.comp_ms > 0 else 0.0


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


def _g(val: Any) -> Any:
    """Gather a `LazyArray`, or return an already-computed value."""
    return val.gather() if hasattr(val, "gather") else val


def _wide_cases(lz: Any, ids: dict[int, np.ndarray], dense: dict[int, np.ndarray],
                encoded: dict[int, Any]) -> list[tuple[str, Callable[[], Any], Callable[[], Any], str]]:
    """Return the mask cases on `uint16` codes, for each dictionary size.

    Args:
        lz: The lazy namespace.
        ids: Sorted palette of each dictionary size.
        dense: Decoded column of each dictionary size.
        encoded: Dictionary-encoded column of each dictionary size.

    Returns:
        Name, eager call, compressed call and note of each case.
    """
    cases = []
    for card in WIDE_CARDS:
        pivot, some = int(ids[card][card // 2]), ids[card][::3]
        cases.append((f"dict count(x > c) (|D|={card})",
                      lambda x=dense[card], c=pivot: np.count_nonzero(x > c),
                      lambda d=encoded[card], c=pivot: _g(lz.count_nonzero(lz.greater(d, c))),
                      "contiguous codes"))
        cases.append((f"dict isin (|D|={card}, a third)",
                      lambda x=dense[card], t=some: np.count_nonzero(np.isin(x, t)),
                      lambda d=encoded[card], t=some: _g(lz.count_nonzero(lz.isin(d, t))),
                      "scattered codes"))
    return cases


def _run_all(n: int, rounds: int) -> list[BenchRow]:
    """Run all Dictionary, RLE, and fallback-threshold benchmarks."""
    rng = np.random.default_rng(RNG_SEED)
    # `category`: 30 categories (float64 palette + uint8 codes).
    cat_pal = np.linspace(0.1, 3.0, 30, dtype=np.float64)
    cat_codes = rng.integers(0, 30, size=n, dtype=np.uint8)
    cat_dense = cat_pal[cat_codes]

    # `store`: 200 integer stores (int64 palette + uint8 codes).
    store_pal = np.arange(1000, 1200, dtype=np.int64)
    store_codes = rng.integers(0, 200, size=n, dtype=np.uint8)
    store_dense = store_pal[store_codes]

    # `quantity`: 9 values (-1..7), a palette small enough to sum in one byte-shuffle pass.
    qty_pal = np.arange(-1, 8, dtype=np.int64)
    qty_codes = rng.integers(0, 9, size=n, dtype=np.uint8)
    qty_dense = qty_pal[qty_codes]

    # `product`: 1,000 and 5,000 integer identifiers (int64 palette + uint16 codes).
    ids = {card: np.arange(card, dtype=np.int64) * 7 + 100_000 for card in WIDE_CARDS}
    id_codes = {card: rng.integers(0, card, size=n, dtype=np.uint16) for card in WIDE_CARDS}
    id_dense = {card: ids[card][id_codes[card]] for card in WIDE_CARDS}

    # RLE with R = 16,000 (mean run length = 1,000 at 16M rows, R / N = 0.001).
    num_runs = max(1, n // 1000)
    rle_vals = rng.integers(-50, 50, size=num_runs, dtype=np.int64)
    rle_lens = np.full(num_runs, n // num_runs, dtype=np.int64)
    rle_lens[-1] += n - int(rle_lens.sum())
    rle_ends = np.cumsum(rle_lens, dtype=np.int64)
    rle_dense = np.repeat(rle_vals, rle_lens)

    # High-cardinality fallback check.
    high_card = rng.standard_normal(n)

    fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    try:
        lz = get_lazy()
        d_cat = from_dictionary(cat_codes, cat_pal, palette_exact=True, sorted_palette=True)
        d_store = from_dictionary(store_codes, store_pal, palette_exact=True, sorted_palette=True)
        d_qty = from_dictionary(qty_codes, qty_pal, palette_exact=True, sorted_palette=True)
        d_ids = {card: from_dictionary(id_codes[card], ids[card], palette_exact=True, sorted_palette=True)
                 for card in WIDE_CARDS}
        r_col = from_rle(rle_vals, rle_ends)

        cases: list[tuple[str, Callable[[], Any], Callable[[], Any], str]] = [
            ("dict exp(x)*2+1 (unmat, |D|=30)",
             lambda: np.exp(cat_dense) * 2.0 + 1.0,
             lambda: lz.exp(d_cat) * 2.0 + 1.0,
             "palette only"),
            ("dict exp(x)*2+1 (mat, |D|=30)",
             lambda: np.exp(cat_dense) * 2.0 + 1.0,
             lambda: (lz.exp(d_cat) * 2.0 + 1.0).gather(),
             "includes materialize"),
            ("dict unique (|D|=30)",
             lambda: np.unique(cat_dense),
             lambda: _g(lz.unique(d_cat)),
             "O(|D|) sorted"),
            ("dict isin (|D|=30)",
             lambda: np.isin(cat_dense, cat_pal[:5]),
             lambda: _g(lz.count_nonzero(lz.isin(d_cat, cat_pal[:5]))),
             "palette + bitmask"),
            ("dict count(x > c) (|D|=200)",
             lambda: np.count_nonzero(store_dense > 1100),
             lambda: _g(lz.count_nonzero(lz.greater(d_store, 1100))),
             "contiguous codes"),
            ("dict count(x != c) (|D|=200)",
             lambda: np.count_nonzero(store_dense != 1100),
             lambda: _g(lz.count_nonzero(lz.not_equal(d_store, 1100))),
             "all but one code"),
            *_wide_cases(lz, ids, id_dense, d_ids),
            ("dict int64 sum (|D|=9, first)",
             lambda: np.sum(qty_dense),
             lambda: _g(lz.sum(from_dictionary(qty_codes, qty_pal, palette_exact=True, sorted_palette=True))),
             "byte shuffle"),
            ("dict int64 sum (|D|=200, first)",
             lambda: np.sum(store_dense),
             lambda: _g(lz.sum(from_dictionary(store_codes, store_pal, palette_exact=True, sorted_palette=True))),
             "bincount"),
            ("dict int64 sum (|D|=200, again)",
             lambda: np.sum(store_dense),
             lambda: _g(lz.sum(d_store)),
             "cached counts"),
            ("rle sum (int64, R/N=0.001)",
             lambda: np.sum(rle_dense),
             lambda: _g(lz.sum(r_col)),
             "O(R)"),
            ("rle min+max (R/N=0.001)",
             lambda: (np.min(rle_dense), np.max(rle_dense)),
             lambda: (_g(lz.min(r_col)), _g(lz.max(r_col))),
             "O(R)"),
            ("rle unique (R/N=0.001)",
             lambda: np.unique(rle_dense),
             lambda: _g(lz.unique(r_col)),
             "O(R log R)"),
            ("rle cumsum (unmat, R/N=0.001)",
             lambda: np.cumsum(rle_dense),
             lambda: lz.cumsum(r_col),
             "RLELinear O(R)"),
            ("rle cumsum (mat, R/N=0.001)",
             lambda: np.cumsum(rle_dense),
             lambda: _g(lz.cumsum(r_col)),
             "includes linear fill"),
            ("fallback encode_dict (high card)",
             lambda: high_card,
             lambda: _g(encode_dictionary(high_card)),
             "prefix probe reject"),
            ("fallback encode_rle (high runs)",
             lambda: high_card,
             lambda: _g(encode_rle(high_card)),
             "prefix probe reject"),
        ]

        rows: list[BenchRow] = []
        for name, np_fn, comp_fn, note in cases:
            np_ms = _time_best(np_fn, rounds)
            comp_ms = _time_best(comp_fn, rounds)
            rows.append(BenchRow(name, np_ms, comp_ms, note))
        return rows
    finally:
        fuse.disable()


@app.command()
def main(
    n: int = typer.Option(DEFAULT_N, help="Number of tabular rows."),
    rounds: int = typer.Option(DEFAULT_ROUNDS, help="Timed rounds per workload (best kept)."),
) -> None:
    """Run Dictionary and RLE benchmarks and print a summary table."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = _run_all(n, rounds)
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), trim_blocks=True, lstrip_blocks=True)
    report = env.get_template(TEMPLATE_NAME).render(
        arch=platform.machine(),
        python=platform.python_version(),
        numpy_version=np.__version__,
        n=n,
        rounds=rounds,
        rows=rows,
    )
    log.info("%s", report.strip())


if __name__ == "__main__":
    app()
