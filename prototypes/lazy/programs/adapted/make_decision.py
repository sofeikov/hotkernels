"""numpy-benchmarks' make_decision, adapted: the loop over samples written as one call on a matrix.

Copied from delivery/workloads/vendor/numpy_benchmarks/make_decision.py. The
original takes one sample at a time: its distance to each of the 32 symbols,
then `np.argmin` of those 32. Each statement is a call on 32 elements, below
the size at which the lazy layer writes anything down, so the fused run is the
eager program with a lazy array around every value, and behind it. Written for
every sample at once, the same distances are one matrix of samples by symbols,
and `np.argmin(..., axis=1)` takes each row's first smallest exactly as the
call on that row alone does; that is the call hotkernels serves along the rows
of a matrix.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from prototypes.lazy.programs import corpus

PROGRAM = "make_decision"
CHANGES = (
    "The loop over samples is one statement on a samples-by-symbols matrix, `E[:, None] - symbols`: the same "
    "subtraction, `abs` and square of each pair, so the layer sees arrays of 2.6 million elements instead of "
    "81,920 statements of six calls on 32 each.",
    "`np.argmin(..., axis=1)` in place of one `np.argmin` per row: the first smallest of each row, as before, "
    "and the call hotkernels serves along the rows of a float64 matrix.",
)


#pythran export make_decision(complex128[], complex128[])
def make_decision(E, symbols):
    """Pick the nearest constellation symbol for each received sample.

    Args:
        E: The received samples, complex128, one dimension.
        symbols: The constellation, complex128, one dimension.

    Returns:
        For each sample, the symbol at the smallest squared distance; the first of them on a tie.
    """
    im = np.argmin(abs(E[:, None] - symbols)**2, axis=1)  # adapted: every sample at once, the first smallest of each row
    syms_out = symbols[im].astype(E.dtype, copy=False)  # adapted: one selection in place of a write per sample, in the type the original's `np.zeros(L, dtype=E.dtype)` had
    return syms_out


def run(np: Any, inputs: tuple) -> tuple:
    """Run the adapted benchmark, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the workload's `make_data` returned: (received samples, symbols), both complex128.

    Returns:
        A one-element tuple: the symbol chosen for each sample.
    """
    received, symbols = corpus._handed(np, inputs)
    with corpus.numpy_of(np, sys.modules[__name__]):
        return (make_decision(received, symbols),)
