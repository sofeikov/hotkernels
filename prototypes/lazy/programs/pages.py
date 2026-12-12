"""Writes the page of recorded graphs for the example programs, a fusion showcase, or any corpus program.

    uv run python -m prototypes.lazy.programs.pages --out lazy-graphs.html
    uv run python -m prototypes.lazy.programs.pages --program fusion --fuse --out lazy-fusion.html --show
    uv run python -m prototypes.lazy.programs.pages --program veros_eos --fuse --out veros-eos.html --show

By default (`--program examples`) it runs the three example programs in one
recorded block: the regression, the transformer block, and the regression that
reports its loss. `--program fusion` runs a curated showcase illustrating
multi-kernel fusion, L1 intermediate elimination, short-row sums, in-place
slice stores, given-up groups (floating-point exception and copy-heavy strided
layout), unfused operations (unsupported op, multi-reader intermediate,
float32), a pending-graph fusion preview, and small arrays running at once.
Any name accepted by `corpus.by_name` (such as `veros_eos`, `hdiff`,
`cavity_flow`, `black_scholes`, `seidel_2d`) can also be passed to `--program`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy
import typer

from prototypes.lazy import fuse, gather, get_lazy, record_graphs
from prototypes.lazy.programs import attention, corpus, monitor, regression

log = logging.getLogger(__name__)

# Seed of the random data, so the page is the same from run to run.
SEED = 0
# Examples and features of the two regressions.
EXAMPLES, FEATURES = 20_000, 30
# Tokens, width and heads of the transformer block. Its feed-forward layer is WIDENING times as wide.
TOKENS, WIDTH, HEADS, WIDENING = 64, 96, 4, 4
# Built-in program selectors beside corpus names.
PROGRAM_EXAMPLES = "examples"
PROGRAM_FUSION = "fusion"
# Array dimensions for the fusion showcase: large enough (>= 32,768 elements) to fuse.
SHOWCASE_SIDE = 256
SHOWCASE_ROWS, SHOWCASE_COLS = 32_768, 3
SHOWCASE_STRIDED = 131_072
SHOWCASE_SMALL = 16
# Index where the floating-point-exception demo places a zero denominator.
ZERO_AT = 1024

app = typer.Typer(add_completion=False)


def block_parameters(rng: numpy.random.Generator) -> dict[str, numpy.ndarray]:
    """Draw float32 weights for one transformer block.

    Args:
        rng: The generator to draw from.

    Returns:
        Parameter name -> array, in the shapes `attention.block` expects.
    """
    shapes = {"gain_1": (WIDTH,), "bias_1": (WIDTH,), "gain_2": (WIDTH,), "bias_2": (WIDTH,),
              "w_qkv": (WIDTH, 3 * WIDTH), "b_qkv": (3 * WIDTH,), "w_out": (WIDTH, WIDTH), "b_out": (WIDTH,),
              "w_up": (WIDTH, WIDENING * WIDTH), "b_up": (WIDENING * WIDTH,),
              "w_down": (WIDENING * WIDTH, WIDTH), "b_down": (WIDTH,)}
    return {name: rng.standard_normal(shape).astype(numpy.float32) for name, shape in shapes.items()}


def _run_examples(lazy: Any, rng: numpy.random.Generator, steps: int) -> None:
    """Run the three default example programs inside an active recording.

    Args:
        lazy: The lazy NumPy stand-in.
        rng: Generator for reproducible inputs.
        steps: Gradient steps of the two regressions.
    """
    features = rng.standard_normal((EXAMPLES, FEATURES))
    targets = features @ rng.standard_normal(FEATURES) + 0.1 * rng.standard_normal(EXAMPLES)
    tokens = rng.standard_normal((TOKENS, WIDTH)).astype(numpy.float32)
    parameters = block_parameters(rng)
    weights, intercept, losses = regression.fit(lazy, features, targets, steps)
    gather(weights, intercept, *losses)
    attention.block(lazy.asarray(tokens), parameters, HEADS).gather()
    monitor.fit(lazy, features, targets, steps)


def _run_fusion_showcase(lazy: Any, rng: numpy.random.Generator) -> list[Any]:
    """Run a curated multi-graph showcase exercising every fusion outcome for debugging and demos.

    Args:
        lazy: The lazy NumPy stand-in.
        rng: Generator for reproducible inputs.

    Returns:
        List containing the still-pending lazy array left un-gathered so the recording
        captures a pending-graph fusion preview when the `with` block exits.
    """
    shape = (SHOWCASE_SIDE, SHOWCASE_SIDE)
    a = lazy.asarray(rng.standard_normal(shape))
    b = lazy.asarray(rng.standard_normal(shape))
    c = lazy.asarray(rng.standard_normal(shape))
    d = lazy.asarray(rng.standard_normal(shape))
    f32_a = lazy.asarray(rng.standard_normal(shape).astype(numpy.float32))

    # 1. Deep multi-op fusion (7 ops → 1 pass), an unfused `exp` cut, a second fused group,
    #    a multi-reader intermediate (`shared`), and a `float32` op fed from a pending node.
    energy = lazy.sqrt(lazy.maximum(((a * b - c) * 0.5 + d) ** 2 + a, 0.0))
    scaled = lazy.exp(energy * 0.1)
    norm = (scaled - 1.0) / (scaled + 1.0)
    shared = a + b
    left_branch = shared * 2.0 + c
    right_branch = shared * 3.0 - d
    as_f32 = norm.astype(numpy.float32) * 2.0 + f32_a
    gather(norm, left_branch, right_branch, as_f32)

    # 2. Short-row sum of products + deferred in-place 2D stencil store.
    u = lazy.asarray(rng.standard_normal((SHOWCASE_ROWS, SHOWCASE_COLS)))
    v = lazy.asarray(rng.standard_normal((SHOWCASE_ROWS, SHOWCASE_COLS)))
    row_dots = lazy.sum(u * v, axis=-1)
    grid = lazy.zeros(shape) + a
    grid[1:-1, 1:-1] = 0.25 * (grid[:-2, 1:-1] + grid[2:, 1:-1]) + 0.25 * (grid[1:-1, :-2] + grid[1:-1, 2:])
    gather(row_dots, grid)

    # 3. Given-up group (floating-point exception: division by zero under errstate warn).
    denom_raw = rng.uniform(0.5, 2.0, SHOWCASE_SIDE * SHOWCASE_SIDE)
    denom_raw[ZERO_AT] = 0.0
    x_vec = lazy.asarray(rng.standard_normal(SHOWCASE_SIDE * SHOWCASE_SIDE))
    denom = lazy.asarray(denom_raw)
    with numpy.errstate(divide="warn", invalid="warn"):
        ratio = (x_vec * 2.0 + 1.0) / denom
        ratio.gather()

    # 4. Given-up group (too many copies on non-contiguous strided slices).
    s1 = lazy.asarray(rng.standard_normal(SHOWCASE_STRIDED)[::2])
    s2 = lazy.asarray(rng.standard_normal(SHOWCASE_STRIDED)[::2])
    strided_out = s1 * 2.0 + s2
    strided_out.gather()

    # 5. Small-array operations that run immediately below `AT_ONCE_BELOW` when fusion is enabled.
    tiny = lazy.arange(float(SHOWCASE_SMALL))
    for _ in range(4):
        tiny = tiny * 1.5 + 0.5
    tiny.gather()

    # 6. Pending expression left un-gathered so the last graph previews what fusion would plan.
    pending_preview = (a * 0.25 - b) * (c + 1.0) + d
    return [pending_preview]


def _run_corpus_program(name: str, size: str, lazy: Any) -> Any:
    """Run one named program from `corpus.py` (including codebases and loops) on the lazy stand-in.

    Args:
        name: Program name recognised by `corpus.by_name`.
        size: `corpus.SMALL` or `corpus.LARGE`.
        lazy: The lazy NumPy stand-in.

    Returns:
        The program's return value (held until after recording closes if needed).
    """
    (selected,) = corpus.by_name([name])
    inputs = selected.make(size)
    result = selected.run(lazy, inputs)
    # Gather any still-pending lazy outputs so the recording captures the computed graph.
    if hasattr(result, "gather"):
        result.gather()
    elif isinstance(result, tuple):
        pending = [item for item in result if hasattr(item, "gather")]
        if pending:
            gather(*pending)
    return result


@app.command()
def main(out: Path = typer.Option(Path("lazy-graphs.html"), help="Where to write the page."),
         program: str = typer.Option(PROGRAM_EXAMPLES, help="Program to record: 'examples', 'fusion', or any corpus name (e.g. veros_eos, hdiff, cavity_flow)."),
         size: str = typer.Option(corpus.LARGE, help="Input size for corpus programs: 'small' or 'large'."),
         fuse_enabled: bool = typer.Option(False, "--fuse/--no-fuse", help="Run with fuse.enable() so the page shows fused groups, kernels, and given-up reasons."),
         steps: int = typer.Option(50, help="Gradient steps of the two regressions (when --program examples)."),
         show: bool = typer.Option(False, help="Open the page in the browser when it is written.")) -> None:
    """Run programs under a recording and write the interactive HTML page of their graphs.

    Args:
        out: Where to write the page.
        program: Which workload to run: `examples`, `fusion`, or any name accepted by `corpus.by_name`.
        size: `small` or `large`, used for corpus programs.
        fuse_enabled: Whether to enable fusion (`fuse.enable()`) during the recording.
        steps: Gradient steps of the two regressions when `program == "examples"`.
        show: Whether to open the page in the browser.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = numpy.random.default_rng(SEED)
    lazy = get_lazy()
    was_enabled = fuse.is_enabled()
    if fuse_enabled and not was_enabled:
        fuse.enable()
    elif not fuse_enabled and was_enabled:
        fuse.disable()
    held: Any = None
    try:
        with record_graphs() as recording:
            if program == PROGRAM_EXAMPLES:
                _run_examples(lazy, rng, steps)
            elif program == PROGRAM_FUSION:
                held = _run_fusion_showcase(lazy, rng)
            else:
                held = _run_corpus_program(program, size, lazy)
    finally:
        if fuse_enabled and not was_enabled:
            fuse.disable()
        elif not fuse_enabled and was_enabled:
            fuse.enable()
    del held
    written = recording.save(out)
    fused_groups = sum(len(each.fusion) for each in recording.graphs)
    given_up = sum(1 for each in recording.graphs for group in each.fusion if group.status == fuse.STATUS_GIVEN_UP)
    log.info("wrote %s: %d graphs, %d fused groups (%d given up)", written, len(recording.graphs), fused_groups, given_up)
    if show:
        recording.show()


if __name__ == "__main__":
    app()
