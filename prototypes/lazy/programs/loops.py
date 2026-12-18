"""Loops on small arrays and single elements: the programs the fused run is furthest behind on.

Four programs written here after published code, each a Python loop whose
turns are a few NumPy calls on a row, a column or one element. They are four
of the programs of issue 298, the ones `docs/lazy-fusion-design.md` found the
fused run furthest behind the eager program on, and they are what
`docs/lazy-replay-design.md` is measured by. With fusion on none of them
writes a graph: every call is small and is made where the program wrote it.

- `seidel_2d`: the Gauss-Seidel stencil of PolyBench as NPBench carries it
  (https://github.com/spcl/npbench at f2d7f27d87ba4881991e62c18a607aa6ba52b260,
  `npbench/benchmarks/polybench/seidel_2d/`): a row updated from its
  neighbours, then each element of it from the one before.
- `syrk`: the symmetric rank-k update of the same suite
  (`npbench/benchmarks/polybench/syrk/`): a row scaled in place, then a
  number times a column added to it, for each column.
- `local_maxima`: the search for local maxima of numpy-benchmarks
  (https://github.com/serge-sans-paille/numpy-benchmarks at
  deef91c2db87b682d7670f5d4a8a6e8ae29ebdd9, `benchmarks/local_maxima.py`):
  one element compared with one neighbour at a time.
- `wdist`: the weighted distance between columns of the same collection
  (`benchmarks/wdist.py`): arithmetic on two columns, a sum and a square
  root, for each pair.

The loops and their NumPy calls are the sources'; the inputs are built as
each suite builds them. A program is run by `Program.run(np, inputs)` like
those of `corpus.py`. These four programs are part of the default corpus
(`corpus.programs()`), and the timing tools also select all four together
with `--program loops`.
"""
from __future__ import annotations

from typing import Any

import numpy

from prototypes.lazy.programs.corpus import LARGE, SMALL, Program, _described

# The name the tools take for all four.
SET = "loops"

# Gauss-Seidel: (time steps, points along a side) by size. A run makes `steps - 1` sweeps.
SEIDEL = {SMALL: (5, 40), LARGE: (15, 100)}
# What each element is divided by: itself and its eight neighbours.
SEIDEL_POINTS = 9.0
# Symmetric rank update: (columns of the factor, rows of both) by size.
SYRK = {SMALL: (20, 30), LARGE: (100, 200)}
# Its two weights, as NPBench sets them; they reach the program as NumPy's float64.
SYRK_ALPHA, SYRK_BETA = 1.5, 1.2
# Local maxima: the shape of the array by size. Every element is compared with every offset of a window that large.
MAXIMA = {SMALL: (2, 3, 4, 5), LARGE: (3, 4, 5, 6)}
# Weighted distance: (elements of a column, columns of each matrix) by size.
WDIST = {SMALL: (10, 20), LARGE: (70, 60)}
# Seed of the weighted distance's matrices.
SEED = 0


def seidel_2d(np: Any, steps: int, points: int, A: Any) -> Any:
    """Sweep a grid `steps - 1` times, each element taking the mean of itself and its neighbours as they then are.

    Args:
        np: The `numpy` module or the lazy stand-in. Not called: the program is operators and indices.
        steps: Time steps; one fewer sweeps are made.
        points: Points along a side of the grid.
        A: The grid, written into.

    Returns:
        `A`.
    """
    for _ in range(0, steps - 1):
        for i in range(1, points - 1):
            A[i, 1:-1] += (A[i - 1, :-2] + A[i - 1, 1:-1] + A[i - 1, 2:] + A[i, 2:] + A[i + 1, :-2] + A[i + 1, 1:-1]
                           + A[i + 1, 2:])
            for j in range(1, points - 1):
                A[i, j] += A[i, j - 1]
                A[i, j] /= SEIDEL_POINTS
    return A


def syrk(np: Any, alpha: Any, beta: Any, C: Any, A: Any) -> Any:
    """Update the lower triangle of `C` to `beta * C + alpha * A @ A.T`, a row and a column at a time.

    Args:
        np: The `numpy` module or the lazy stand-in. Not called.
        alpha: Weight of the product.
        beta: Weight of what `C` held.
        C: The square matrix, written into.
        A: The factor, one row for each row of `C`.

    Returns:
        `C`.
    """
    for i in range(A.shape[0]):
        C[i, :i + 1] *= beta
        for k in range(A.shape[1]):
            C[i, :i + 1] += alpha * A[i, k] * A[:i + 1, k]
    return C


def _wrap(position: int, offset: int, bound: int) -> int:
    """Return a neighbour's index along one axis, going round at the edges."""
    return (position + offset) % bound


def local_maxima(np: Any, data: Any) -> Any:
    """Mark the elements no element of the window around them exceeds, the window as large as the array.

    Args:
        np: The `numpy` module or the lazy stand-in.
        data: The array.

    Returns:
        A boolean array of `data`'s shape.
    """
    window = data.shape
    result = np.ones(data.shape, bool)
    for position in np.ndindex(data.shape):
        value = data[position]
        for offset in np.ndindex(window):
            neighbour = tuple(_wrap(p, o - w // 2, w) for (p, o, w) in zip(position, offset, window))
            result[position] &= (data[neighbour] <= value)
    return result


def wdist(np: Any, A: Any, B: Any, W: Any) -> Any:
    """Return the distance between each column of `A` and each column of `B`, weighted by `W`'s column.

    Args:
        np: The `numpy` module or the lazy stand-in.
        A: One matrix.
        B: The other, with as many rows.
        W: The weights, of `A`'s shape.

    Returns:
        A matrix with a row for each column of `A` and a column for each of `B`.
    """
    _, m = A.shape
    _, n = B.shape
    D = np.zeros((m, n))
    for ii in range(m):
        for jj in range(n):
            wdiff = (A[:, ii] - B[:, jj]) / W[:, ii]
            D[ii, jj] = np.sqrt((wdiff ** 2).sum())
    return D


def _seidel_data(size: str) -> tuple:
    """Build the Gauss-Seidel grid as NPBench's `initialize` does.

    Args:
        size: SMALL or LARGE.

    Returns:
        (time steps, points along a side, the grid).
    """
    steps, points = SEIDEL[size]
    grid = numpy.fromfunction(lambda i, j: (i * (j + 2) + 2) / points, (points, points), dtype=numpy.float64)
    return steps, points, grid


def _run_seidel(np: Any, inputs: tuple) -> Any:
    """Run the stencil on a copy of its grid, made with the module it runs with."""
    steps, points, grid = inputs
    return seidel_2d(np, steps, points, np.array(grid))


def _syrk_data(size: str) -> tuple:
    """Build the rank update's matrices as NPBench's `initialize` does.

    Args:
        size: SMALL or LARGE.

    Returns:
        (alpha, beta, the square matrix, the factor), the weights NumPy's float64.
    """
    columns, rows = SYRK[size]
    C = numpy.fromfunction(lambda i, j: ((i * j + 2) % rows) / columns, (rows, rows), dtype=numpy.float64)
    A = numpy.fromfunction(lambda i, j: ((i * j + 1) % rows) / rows, (rows, columns), dtype=numpy.float64)
    return numpy.float64(SYRK_ALPHA), numpy.float64(SYRK_BETA), C, A


def _run_syrk(np: Any, inputs: tuple) -> Any:
    """Run the rank update on copies of its matrices, made with the module it runs with."""
    alpha, beta, C, A = inputs
    return syrk(np, alpha, beta, np.array(C), np.array(A))


def _maxima_data(size: str) -> tuple:
    """Build the array the maxima are looked for in: the whole numbers in order, as the benchmark's setup has them.

    Args:
        size: SMALL or LARGE.

    Returns:
        (the array,).
    """
    shape = MAXIMA[size]
    return (numpy.arange(numpy.prod(shape), dtype=numpy.float64).reshape(shape),)


def _run_maxima(np: Any, inputs: tuple) -> Any:
    """Run the search on a copy of its array, made with the module it runs with."""
    return local_maxima(np, np.array(inputs[0]))


def _wdist_data(size: str) -> tuple:
    """Draw the weighted distance's three matrices uniformly, as the benchmark's setup does.

    Args:
        size: SMALL or LARGE.

    Returns:
        (A, B, W).
    """
    elements, columns = WDIST[size]
    generator = numpy.random.default_rng(SEED)
    return tuple(generator.random((elements, columns)) for _ in range(3))


def _run_wdist(np: Any, inputs: tuple) -> Any:
    """Run the weighted distance on copies of its matrices, made with the module it runs with."""
    return wdist(np, *(np.array(matrix) for matrix in inputs))


def programs() -> list[Program]:
    """Return the four programs, in the order their tables are written."""
    here = "prototypes/lazy/programs/loops.py"
    return [
        Program("seidel_2d", "Gauss-Seidel stencil, an element at a time (after NPBench)", here, _seidel_data, _run_seidel,
                _described(SEIDEL, "{0} steps on a grid of {1} × {1}")),
        Program("syrk", "Symmetric rank-k update, a row and a column at a time (after NPBench)", here, _syrk_data,
                _run_syrk, _described(SYRK, "a factor of {1} × {0}")),
        Program("local_maxima", "Local maxima, one neighbour at a time (after numpy-benchmarks)", here, _maxima_data,
                _run_maxima, {size: "an array of " + " × ".join(str(length) for length in shape)
                              for size, shape in MAXIMA.items()}),
        Program("wdist", "Weighted distance between columns (after numpy-benchmarks)", here, _wdist_data, _run_wdist,
                _described(WDIST, "columns of {0} elements, {1} columns each")),
    ]
