"""NPBench's mandelbrot2, adapted: the points still iterating tracked by one flat position, escapes by index.

Copied from delivery/workloads/vendor/npbench/mandelbrot2_numpy.py. The
original keeps a row and a column for every point still iterating, `Xi` and
`Yi`, and on every iteration selects both through the mask of escaped points
twice, once for each array it writes into, and again through the mask of the
points that go on: four passes over all the points that are left, and two
writes indexed by a row and a column, which NumPy makes slowly. The adapted
program keeps one position in the flattened grid instead (the row times the
number of columns plus the column, which is what the pair addresses), finds
the few escaped points once by `np.flatnonzero` (a call hotkernels serves) and
writes them through flat views of the two results. The same elements are read
and written, in the same order, and the complex arithmetic is untouched.
"""
from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np

from prototypes.lazy.programs import corpus

PROGRAM = "mandelbrot2"
CHANGES = (
    "The escaped points are found once, `J = np.flatnonzero(I)`, and read by those few indices, in place of "
    "selecting `Xi[I]` and `Yi[I]` through the mask twice and `Z[I]` once, each a pass over every point left.",
    "One flat position per point still iterating, `P`, in place of the pair `Xi`, `Yi`: one array selected "
    "through the mask of the points that go on instead of two, and the escapes written through flat views of "
    "`N_` and `Z_` by one index instead of by a row and a column, which NumPy writes slowly.",
)


def mandelbrot(xmin, xmax, ymin, ymax, xn, yn, itermax, horizon=2.0):
    """Compute the escape-time Mandelbrot set on a grid.

    Args:
        xmin: The real part at the grid's first column.
        xmax: The real part at its last.
        ymin: The imaginary part at the grid's first row.
        ymax: The imaginary part at its last.
        xn: Points along the real axis.
        yn: Points along the imaginary axis.
        itermax: Iterations at most.
        horizon: The modulus beyond which a point has escaped.

    Returns:
        (the value of z at each point's escape, the iteration it escaped at; 0 for a point that never did),
        each of shape (yn, xn).
    """
    # Adapted from
    # https://thesamovar.wordpress.com/2009/03/22/fast-fractals-with-python-and-numpy/
    Xi, Yi = np.mgrid[0:xn, 0:yn]
    X = np.linspace(xmin, xmax, xn, dtype=np.float64)[Xi]
    Y = np.linspace(ymin, ymax, yn, dtype=np.float64)[Yi]
    C = X + Y * 1j
    N_ = np.zeros(C.shape, dtype=np.int64)
    Z_ = np.zeros(C.shape, dtype=np.complex128)
    C.shape = xn * yn  # adapted: `Xi` and `Yi` are no longer needed flat
    P = np.arange(xn * yn)  # adapted: each point's position in the flattened grid, `Xi * yn + Yi`
    N_flat, Z_flat = N_.reshape(-1), Z_.reshape(-1)  # adapted: views of the results, written by that position

    Z = np.zeros(C.shape, np.complex128)
    for i in range(itermax):
        if not len(Z):
            break

        # Compute for relevant points only
        np.multiply(Z, Z, Z)
        np.add(Z, C, Z)

        # Failed convergence
        I = abs(Z) > horizon
        J = np.flatnonzero(I)  # adapted: the few escaped points, found once
        p = P[J]  # adapted: their positions, for both writes
        N_flat[p] = i + 1  # adapted: was `N_[Xi[I], Yi[I]] = i + 1`
        Z_flat[p] = Z[J]  # adapted: was `Z_[Xi[I], Yi[I]] = Z[I]`

        # Keep going with those who have not diverged yet
        np.logical_not(I, I)  # np.negative(I, I) not working any longer
        Z = Z[I]
        P = P[I]  # adapted: was `Xi, Yi = Xi[I], Yi[I]`
        C = C[I]
    return Z_.T, N_.T


def run(np: Any, inputs: tuple) -> tuple:
    """Compute the set once, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the workload's `make_data` returned: the region, the grid's sides, the iterations and the
            horizon, all numbers.

    Returns:
        (final values of z, escape iteration of each point), as NPBench returns them.
    """
    with corpus.numpy_of(np, sys.modules[__name__]):
        # The program reshapes `C` by setting `.shape`, which NumPy 2.5 deprecates, as the original's run says.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return mandelbrot(*corpus._handed(np, inputs))
