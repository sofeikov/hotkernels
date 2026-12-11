"""Indices of the True elements of a boolean array, counted from `start`: `np.nonzero(mask)[0] + start`.

The kernel is `nonzero_bool` with one more argument: the index of the first
mask byte. A caller that runs it on a piece of a larger mask, `mask + start`,
gets the indices of the whole array, and needs no second pass to add
`start` to them. The binding does that for `np.nonzero` on a one-dimensional
mask: it counts the mask first, allocates the result at its final size, and
gives the kernel as many mask bytes at a time as the result has room for
(docs/nonzero-from-design.md).

NumPy takes any non-zero byte of a boolean array as True. A kernel may accept
bytes above 1 as True or decline (`SIZE_MAX`) when `mask` holds one.

The kernel is defined for `start + n <= 2**63`: every index it writes fits
an int64.

`out` has room for `n` indices and is scratch, as `nonzero_bool`'s is: the
kernel may write anywhere inside it, and only the reported indices are
compared.
"""
import numpy as np

from judge.draws import log_uniform_int
from judge.spec import USED_RETURN, Declines, In, Kernel, Out, Scalar, ScalarSet, Size

# Share of mask elements that are True in each timing distribution, as for
# nonzero_bool.
HALF_SELECTED = 0.5
FEW_SELECTED = 0.05

# The first index in the default scalar set: the start of the array, where
# the kernel is nonzero_bool.
START = 0

# Further starts that are checked. The time does not depend on the start, so
# none is timed: one, an index with bits in every byte of its low half, an
# index past 2**32 and the largest start the judge's largest size allows.
SCALAR_SETS = [
    ScalarSet("start_one", {"start": 1}),
    ScalarSet("start_mixed", {"start": 0x5A5A5A5A}),
    ScalarSet("start_past_32_bits", {"start": 3 << 32}),
    ScalarSet("start_near_top", {"start": 2**63 - 2**25}),
]

# Range of a drawn start: from 0 to a start that leaves room for an array of
# 2**25 elements below 2**63, more than the judge's largest size.
DRAWN_START = (0, 2**63 - 2**25)


def oracle(mask, start):
    """The indices where mask is True, ascending, plus start, as int64."""
    return np.nonzero(mask)[0] + np.int64(start)


def _masked(fraction):
    """Return a timing distribution in which `fraction` of the mask is True."""
    def make(rng, n):
        """Build a random mask for one timing input."""
        return {"mask": rng.random(n) < fraction}
    return make


def draw_scalars(rng):
    """Draw a start at random, by scale from 0 to DRAWN_START[1].

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"start": index}.
    """
    return {"start": log_uniform_int(rng, *DRAWN_START)}


def _dirty_mask(mask, start):
    """Report whether the mask holds any boolean byte above 1.

    Args:
        mask: Boolean mask array.
        start: Starting index offset (unused).

    Returns:
        True when any raw byte of `mask` is in 2..255.
    """
    del start
    return bool(np.any(mask.view(np.uint8) > 1))


KERNEL = Kernel(
    name="nonzero_from_bool",
    returns="usize",  # number of indices written
    args=[
        In("mask", "bool"),
        # Scratch: see compress_f32. Only the returned count of indices is compared.
        Out("out", "i64", used=USED_RETURN, scratch=True),
        Size("n"),
        Scalar("start", "usize", START),
    ],
    oracle=oracle,
    declines=Declines(when=_dirty_mask, why="a mask byte above 1"),
    scalar_sets=SCALAR_SETS,
    distributions={"half_selected": _masked(HALF_SELECTED), "few_selected": _masked(FEW_SELECTED)},
    draw_scalars=draw_scalars,
)
