"""Indices of the True elements of a boolean array: `np.nonzero(mask)[0]`.

NumPy takes any non-zero byte of a boolean array as True. A kernel may accept
bytes above 1 as True or decline (`SIZE_MAX`) when `mask` holds one.
"""
import numpy as np

from judge.spec import USED_RETURN, Declines, In, Kernel, Out, Size

# Share of mask elements that are True in each timing distribution.
HALF_SELECTED = 0.5
FEW_SELECTED = 0.05


def oracle(mask):
    """The indices where mask is True, ascending, as int64."""
    return np.nonzero(mask)[0]


def _masked(fraction):
    """Return a timing distribution in which `fraction` of the mask is True."""
    def make(rng, n):
        """Build a random mask for one timing input."""
        return {"mask": rng.random(n) < fraction}
    return make


def _dirty_mask(mask, **_):
    """Report whether the mask holds any boolean byte above 1.

    Args:
        mask: Boolean mask array.

    Returns:
        True when any raw byte of `mask` is in 2..255.
    """
    return bool(np.any(mask.view(np.uint8) > 1))


KERNEL = Kernel(
    name="nonzero_bool",
    returns="usize",  # number of indices written
    args=[
        In("mask", "bool"),
        # Scratch: see compress_f32. Only the returned count of indices is compared.
        Out("out", "i64", used=USED_RETURN, scratch=True),
        Size("n"),
    ],
    oracle=oracle,
    declines=Declines(when=_dirty_mask, why="a mask byte above 1"),
    distributions={"half_selected": _masked(HALF_SELECTED), "few_selected": _masked(FEW_SELECTED)},
)
