"""Boolean mask selection: `x[mask]` for float32 data.

NumPy takes any non-zero byte of a boolean array as True. A kernel may accept
bytes above 1 as True or decline (`SIZE_MAX`) when `mask` holds one.

The elements are moved and never computed with, so each has the bits it had
in `x`. The judge holds it to that with NaNs of a payload, negative NaNs and
signalling NaNs in `x`.
"""
import numpy as np

from judge.spec import NAN_PATTERNS, USED_RETURN, Declines, In, Kernel, Out, Size

# Share of mask elements that are True in each timing distribution.
HALF_SELECTED = 0.5
FEW_SELECTED = 0.05


def oracle(x, mask):
    """The elements of x where mask is True, as NumPy selects them."""
    return x[mask]


def _masked(fraction):
    """Return a timing distribution in which `fraction` of the mask is True."""
    def make(rng, n):
        """Build random data and a random mask for one timing input."""
        return {"x": rng.standard_normal(n).astype("float32"), "mask": rng.random(n) < fraction}
    return make


def _dirty_mask(x, mask):
    """Report whether the mask holds any boolean byte above 1.

    Args:
        x: Input data array (unused).
        mask: Boolean mask array.

    Returns:
        True when any raw byte of `mask` is in 2..255.
    """
    del x
    return bool(np.any(mask.view(np.uint8) > 1))


KERNEL = Kernel(
    name="compress_f32",
    returns="usize",  # number of elements written
    args=[
        In("x", "f32", nan_patterns=NAN_PATTERNS),
        In("mask", "bool"),
        # Scratch: the kernel may store more than it keeps, anywhere inside the
        # n-element capacity. Only the returned count of elements is compared.
        Out("out", "f32", used=USED_RETURN, scratch=True),
        Size("n"),
    ],
    oracle=oracle,
    declines=Declines(when=_dirty_mask, why="a mask byte above 1"),
    # NumPy's `x[mask]` takes branches that depend on the data, and on the judge's few timing inputs
    # the processor learns them, so NumPy is timed on fresh inputs (docs/numpy-pool-design.md).
    numpy_branches=True,
    distributions={"half_selected": _masked(HALF_SELECTED), "few_selected": _masked(FEW_SELECTED)},
)
