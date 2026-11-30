"""NPBench's naive azimuthal integration, adapted: each bin's edge compared with the radii once, not twice.

Copied from delivery/workloads/vendor/npbench/azimint_naive_numpy.py. The
original compares every radius with both edges of every bin: `r1 <= radius`
and `radius < r2`, two passes over all the radii per bin, which are most of
its time. A bin's upper edge `r2` is the next bin's lower edge `r1`, the same
expression `rmax * (i + 1) / npt` to the bit, and `radius < r2` is
`~(r2 <= radius)` for every radius but NaN, which `r1 <= radius` already
excludes. So each edge is compared once, and the mask of a bin is the
comparison with its lower edge and not with its upper one: the same mask,
the same selection and the same mean.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from prototypes.lazy.programs import corpus

PROGRAM = "azimint_naive"
CHANGES = (
    "Each bin edge is compared with the radii once, `r2 <= radius`, and kept for the next bin, whose `r1` it is "
    "to the bit; the bin's mask is `inside & ~outside` in place of `(r1 <= radius) & (radius < r2)`: the same mask "
    "(a NaN radius fails `r1 <= radius` either way), one comparison of the 200,000 radii per bin instead of two.",
)


def azimint_naive(data, radius, npt):
    """Average the data in each of `npt` rings of equal width.

    Args:
        data: Intensity of each pixel, float64.
        radius: Radius of each pixel, float64.
        npt: Number of radial bins.

    Returns:
        The mean intensity of the pixels in each ring, float64; NaN for an empty ring.
    """
    rmax = radius.max()
    res = np.zeros(npt, dtype=np.float64)
    inside = (rmax * 0 / npt <= radius)  # adapted: the first bin's `r1 <= radius`
    for i in range(npt):
        r2 = rmax * (i + 1) / npt
        outside = (r2 <= radius)  # adapted: not `radius < r2`, and the next bin's `r1 <= radius`
        mask_r12 = np.logical_and(inside, ~outside)  # adapted: `(r1 <= radius) & (radius < r2)`, bit for bit
        values_r12 = data[mask_r12]
        res[i] = values_r12.mean()
        inside = outside  # adapted: the next bin's lower edge is this one's upper edge
    return res


def run(np: Any, inputs: tuple) -> tuple:
    """Integrate once, as the corpus runs the original.

    Args:
        np: The `numpy` module or the lazy stand-in.
        inputs: What the workload's `make_data` returned: data, radius and the number of bins.

    Returns:
        A one-element tuple: the mean of each bin.
    """
    data, radius, npt = corpus._handed(np, inputs)
    with corpus.numpy_of(np, sys.modules[__name__]):
        return (azimint_naive(data, radius, npt),)
