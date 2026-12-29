"""Deterministic structural budget tests for lazy fusion and replay (issue #646).

Wall-clock timings are too noisy on shared CI runners, but graph-shape,
write-reuse, materialization, and replay-hit counters are exact. Each program
in `BUDGETS` runs at `corpus.LARGE` under the production C core in three passes:

- **cold:** all lazy caches cleared before `fusion_time.shape_of(..., FUSED)`.
- **warm:** preceded by `fusion_time.shape_of(..., LAZY)` to populate
  `rules._plans` and `_core.c`'s `fitting` cache before `FUSED`.
- **replay:** when `min_replay_hits > 0` and PEP 523 replay is supported,
  runs warmup calls and one hot call under `replay.enable()` and checks hits
  and zero runtime fallbacks.

Bounds are directional (`<=` for cost counters, `>=` for reuse counters) so
improvements continue to pass while regressions fail immediately with the
program, pass, counter name, observed value, and budget limit.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import hotkernels
import numpy as np
import pytest

from prototypes.lazy import array, compressed, fuse, get_lazy, graph, replay
from prototypes.lazy.programs import corpus, fusion_time

# Only the production C-core path uses `at_once_below` and matches `fusion_time`.
CORE_MODE = "c"
# Pass labels reported in assertion messages.
COLD_PASS = "cold"
WARM_PASS = "warm"
REPLAY_PASS = "replay"
# Warmup calls issued before measuring replay hits on the next hot call.
# Two make a function that is called once per program hot (`DEFAULT_WARMUP`). The call that is recorded is then
# computed as usual, so that a lazy program returns a lazy array from it. A function that is called on its own
# result, as `attention.block` is, sees that array once more, and a real one only from the third run on.
REPLAY_WARMUP_CALLS = 3
# Exact counter key names inside `compressed.MATERIALIZATIONS`.
MAT_COUNT_KEY = "count"
MAT_TRANSIENT_KEY = "transient"
# Expected runtime fallbacks on the hot replayed call.
MAX_RUNTIME_FALLBACKS = 0


@dataclass(frozen=True)
class Budget:
    """Directional structural bounds for one corpus program at `corpus.LARGE`."""

    # Maximum number of deferred graph nodes recorded by `shape_of`.
    max_deferred: int
    # Maximum number of graph computations executed by `evaluate`.
    max_graphs: int
    # Minimum number of calls or writes performed directly via `at_once_below`.
    min_at_once: int
    # Maximum bytes written to newly allocated dense result arrays.
    max_written: int
    # Maximum deferred writes that copied their target array instead of mutating in place.
    max_copied: int
    # Minimum deferred writes performed in place into the target array's own buffer.
    min_in_place: int
    # Minimum graph nodes absorbed into fused kernel calls.
    min_fused_nodes: int
    # Maximum fused kernel calls given up (`stats.declined + stats.flagged`).
    max_given_up: int
    # Maximum in-place compressed-to-dense node materializations (`materialize_node`).
    max_materializations: int
    # Maximum temporary compressed-to-dense value materializations (`materialize_value`).
    max_transient_mats: int
    # Minimum replay hits on the hot call after warmup (0 disables the replay check).
    min_replay_hits: int = 0


# Checked-in directional budgets measured on `origin/main` at `corpus.LARGE`
# with default `fuse.enable()` settings and the C core active.
# Updating a row in a PR makes any structural tradeoff explicit during review.
BUDGETS: dict[str, Budget] = {
    "example": Budget(
        max_deferred=5, max_graphs=2, min_at_once=8,
        max_written=23_984_784, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "flame": Budget(
        max_deferred=9, max_graphs=3, min_at_once=1_166,
        max_written=10_118_448, max_copied=1, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=2, max_transient_mats=2,
    ),
    "azimint_naive": Budget(
        max_deferred=5_000, max_graphs=1_000, min_at_once=1,
        max_written=1_599_992, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=1,
    ),
    "azimint_hist": Budget(
        max_deferred=0, max_graphs=0, min_at_once=0,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "mandelbrot1": Budget(
        max_deferred=602, max_graphs=151, min_at_once=300,
        max_written=412_088_640, max_copied=1, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=150, max_transient_mats=2,
        min_replay_hits=1,
    ),
    "mandelbrot2": Budget(
        max_deferred=880, max_graphs=160, min_at_once=82,
        max_written=710_086_720, max_copied=1, min_in_place=79,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=80, max_transient_mats=1,
        # It assigns to `.shape`, of which NumPy warns from version 2.5 on. A call that warns is not replayed.
        min_replay_hits=0,
    ),
    "make_decision": Budget(
        max_deferred=0, max_graphs=0, min_at_once=163_840,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=1,
    ),
    "regression": Budget(
        max_deferred=83, max_graphs=20, min_at_once=81,
        max_written=59_200_000, max_copied=0, min_in_place=0,
        min_fused_nodes=41, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "attention": Budget(
        max_deferred=202, max_graphs=8, min_at_once=9,
        max_written=140_341_248, max_copied=0, min_in_place=0,
        min_fused_nodes=19, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=4,
    ),
    "perceptron": Budget(
        max_deferred=4, max_graphs=2, min_at_once=946,
        max_written=2_368_000, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=190,
    ),
    "char_rnn": Budget(
        max_deferred=0, max_graphs=0, min_at_once=11_865,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=30,
    ),
    "particle_filter": Budget(
        max_deferred=2_015, max_graphs=141, min_at_once=120,
        max_written=651_277_344, max_copied=0, min_in_place=197,
        min_fused_nodes=500, max_given_up=0,
        max_materializations=19, max_transient_mats=98,
    ),
    "veros_eos": Budget(
        max_deferred=363, max_graphs=1, min_at_once=0,
        max_written=553_992_192, max_copied=0, min_in_place=0,
        min_fused_nodes=299, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "veros_isoneutral": Budget(
        max_deferred=513, max_graphs=9, min_at_once=5,
        max_written=912_581_248, max_copied=12, min_in_place=29,
        min_fused_nodes=285, max_given_up=10,
        max_materializations=7, max_transient_mats=8,
    ),
    "cavity_flow": Budget(
        max_deferred=6_043, max_graphs=21, min_at_once=43,
        max_written=304_622_696, max_copied=1, min_in_place=1_195,
        min_fused_nodes=2_980, max_given_up=0,
        max_materializations=1, max_transient_mats=0,
        min_replay_hits=1,
    ),
    "hdiff": Budget(
        max_deferred=29, max_graphs=1, min_at_once=0,
        max_written=422_056_960, max_copied=0, min_in_place=1,
        min_fused_nodes=15, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "gray_scott": Budget(
        max_deferred=4_200, max_graphs=400, min_at_once=0,
        max_written=524_288_000, max_copied=0, min_in_place=0,
        min_fused_nodes=3_200, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=1,
    ),
    "wave": Budget(
        max_deferred=11_030, max_graphs=250, min_at_once=0,
        max_written=235_224_000, max_copied=2, min_in_place=1_253,
        min_fused_nodes=6_765, max_given_up=0,
        max_materializations=2, max_transient_mats=502,
        min_replay_hits=1,
    ),
    "seidel_2d": Budget(
        max_deferred=0, max_graphs=0, min_at_once=0,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=1,
    ),
    "syrk": Budget(
        max_deferred=0, max_graphs=0, min_at_once=0,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "local_maxima": Budget(
        max_deferred=0, max_graphs=0, min_at_once=0,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
    ),
    "wdist": Budget(
        max_deferred=0, max_graphs=0, min_at_once=0,
        max_written=0, max_copied=0, min_in_place=0,
        min_fused_nodes=0, max_given_up=0,
        max_materializations=0, max_transient_mats=0,
        min_replay_hits=1,
    ),
}


# Small float64 vector length used to trigger `_core.c`'s one-time elision probe.
CALIBRATION_SIZE = 8


def _calibrate_core_elision() -> None:
    """Trigger `_core.c`'s one-time temporary-elision calibration outside any graph.

    The first call to a `call_loop` binary op in a fresh process runs
    `_local_check` inside `_core.c`. If that fires while `graph._pending` is
    non-empty (for example, when `attention` runs first in a fresh xdist
    worker), `_local_check` triggers one extra `evaluate.compute()` call.
    Running it once here keeps `attention`'s `graphs` count deterministic
    before `_clear_lazy_caches()` empties all shape, plan, and fitting caches.
    """
    fuse.enable(install=False)
    try:
        array.bare_arrays(False)
        lazy_np = get_lazy()
        sample = lazy_np.asarray(np.ones(CALIBRATION_SIZE, dtype=np.float64))
        _ = sample + 1.0
    finally:
        fuse.disable()


def _clear_lazy_caches() -> None:
    """Clear all shape, plan, fitting, and replay caches before a cold or replay pass."""
    graph._specs.clear()
    for callback in graph.spec_memory_emptied:
        callback()
    replay.clear()


def _reset_materializations() -> None:
    """Reset both persistent and transient compressed materialization counters."""
    compressed.MATERIALIZATIONS[MAT_COUNT_KEY] = 0
    compressed.MATERIALIZATIONS[MAT_TRANSIENT_KEY] = 0


def _check_shape_budget(
    name: str,
    pass_name: str,
    shape: fusion_time.Shape,
    stats: fuse.Stats,
    mat_count: int,
    mat_transient: int,
    budget: Budget,
) -> None:
    """Assert every graph-shape and materialization bound for one pass.

    Args:
        name: Corpus program name.
        pass_name: Pass label (`cold` or `warm`).
        shape: Graph shape counters recorded by `fusion_time.shape_of`.
        stats: Fusion statistics recorded by `fusion_time.shape_of`.
        mat_count: Observed `compressed.MATERIALIZATIONS["count"]`.
        mat_transient: Observed `compressed.MATERIALIZATIONS["transient"]`.
        budget: Directional bounds to enforce.
    """
    given_up = stats.declined + stats.flagged
    assert shape.deferred <= budget.max_deferred, (
        f"{name} [{pass_name}]: deferred={shape.deferred} > max_deferred={budget.max_deferred}"
    )
    assert shape.graphs <= budget.max_graphs, (
        f"{name} [{pass_name}]: graphs={shape.graphs} > max_graphs={budget.max_graphs}"
    )
    assert shape.at_once >= budget.min_at_once, (
        f"{name} [{pass_name}]: at_once={shape.at_once} < min_at_once={budget.min_at_once}"
    )
    assert shape.written <= budget.max_written, (
        f"{name} [{pass_name}]: written={shape.written} > max_written={budget.max_written}"
    )
    assert shape.copied <= budget.max_copied, (
        f"{name} [{pass_name}]: copied={shape.copied} > max_copied={budget.max_copied}"
    )
    assert shape.in_place >= budget.min_in_place, (
        f"{name} [{pass_name}]: in_place={shape.in_place} < min_in_place={budget.min_in_place}"
    )
    assert stats.fused_nodes >= budget.min_fused_nodes, (
        f"{name} [{pass_name}]: fused_nodes={stats.fused_nodes} < min_fused_nodes={budget.min_fused_nodes}"
    )
    assert given_up <= budget.max_given_up, (
        f"{name} [{pass_name}]: given_up={given_up} > max_given_up={budget.max_given_up}"
    )
    assert mat_count <= budget.max_materializations, (
        f"{name} [{pass_name}]: materializations={mat_count} > max_materializations={budget.max_materializations}"
    )
    assert mat_transient <= budget.max_transient_mats, (
        f"{name} [{pass_name}]: transient_mats={mat_transient} > max_transient_mats={budget.max_transient_mats}"
    )


def _check_replay_budget(name: str, prog: corpus.Program, inputs: tuple, budget: Budget) -> None:
    """Run warmup plus one hot call with PEP 523 replay enabled and assert hits.

    Args:
        name: Corpus program name.
        prog: Corpus program entry.
        inputs: Pre-built `corpus.LARGE` inputs for `prog`.
        budget: Directional bounds containing `min_replay_hits`.
    """
    _clear_lazy_caches()
    lazy_np = get_lazy()
    fuse.enable(install=False)
    replay.enable()
    try:
        for _ in range(REPLAY_WARMUP_CALLS):
            fusion_time._finish(prog.run(lazy_np, inputs))
        before = replay.stats()
        fusion_time._finish(prog.run(lazy_np, inputs))
        after = replay.stats()
    finally:
        replay.disable()
        replay.clear()
        fuse.disable()
    hits = after["hits"] - before["hits"]
    fallbacks = after["runtime_fallbacks"] - before["runtime_fallbacks"]
    assert hits >= budget.min_replay_hits, (
        f"{name} [{REPLAY_PASS}]: replay_hits={hits} < min_replay_hits={budget.min_replay_hits}"
    )
    assert fallbacks <= MAX_RUNTIME_FALLBACKS, (
        f"{name} [{REPLAY_PASS}]: runtime_fallbacks={fallbacks} > max_runtime_fallbacks={MAX_RUNTIME_FALLBACKS}"
    )


@pytest.mark.parametrize("name", list(BUDGETS))
def test_program_structural_budgets(name: str, lazy_core: str) -> None:
    """Enforce cold, warm, and replay structural budgets for `name` at `corpus.LARGE`.

    Args:
        name: Name of the corpus program in `BUDGETS`.
        lazy_core: Core backend fixture supplied by `tests/conftest.py`.
    """
    if lazy_core != CORE_MODE:
        pytest.skip("structural budgets measure the production C-core path")
    if not fuse.enable(install=False):
        pytest.skip("fused kernels not built")
    fuse.disable()

    budget = BUDGETS[name]
    prog = corpus.by_name([name])[0]
    inputs = prog.make(corpus.LARGE)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with hotkernels.enabled():
                # Run `_core.c`'s one-time elision self-check outside any pending graph.
                _calibrate_core_elision()
                # Cold pass: empty shape, plan, fitting, and replay caches.
                _clear_lazy_caches()
                _reset_materializations()
                cold_shape, cold_stats, _ = fusion_time.shape_of(prog, inputs, fusion_time.FUSED)
                cold_mat = compressed.MATERIALIZATIONS[MAT_COUNT_KEY]
                cold_transient = compressed.MATERIALIZATIONS[MAT_TRANSIENT_KEY]
                _check_shape_budget(
                    name, COLD_PASS, cold_shape, cold_stats, cold_mat, cold_transient, budget,
                )

                # Warm pass: populate `rules._plans` and `_core.c`'s `fitting` cache via `LAZY`.
                _reset_materializations()
                fusion_time.shape_of(prog, inputs, fusion_time.LAZY)
                _reset_materializations()
                warm_shape, warm_stats, _ = fusion_time.shape_of(prog, inputs, fusion_time.FUSED)
                warm_mat = compressed.MATERIALIZATIONS[MAT_COUNT_KEY]
                warm_transient = compressed.MATERIALIZATIONS[MAT_TRANSIENT_KEY]
                _check_shape_budget(
                    name, WARM_PASS, warm_shape, warm_stats, warm_mat, warm_transient, budget,
                )

                if budget.min_replay_hits > 0 and replay.supported():
                    _check_replay_budget(name, prog, inputs, budget)
    finally:
        replay.disable()
        replay.clear()
        fuse.clear_pool()
        fuse.disable()
