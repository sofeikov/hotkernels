"""Fixture kernel: tests the judge on a kernel that may decline dirty masks.

The spec widens the boolean mask domain with `dirty_*` bytes and lets the
kernel decline when any mask byte exceeds 1. Its variants prove the judge:

- accepts a kernel that declines on dirty masks (`kernel.s`) and one that
  serves them without declining (`passing/accepts_dirty.s`);
- rejects a kernel that declines a clean mask (`broken/declines_clean.s`);
- catches a kernel that writes past its output before declining
  (`broken/write_past_then_decline.s`);
- catches a kernel that mishandles dirty bytes (`broken/low_bit_only.s`).
"""
import numpy as np

from judge.spec import USED_RETURN, Declines, In, Kernel, Out, Size

# Cap the fixed sweep so the selftest stays quick; fresh cases reach up to 5,000.
CHECK_MAX_N = 257


def oracle(x, mask):
    """The elements of x where mask is True, as NumPy selects them.

    Args:
        x: Input float32 array.
        mask: Boolean mask of the same length, possibly with bytes above 1.

    Returns:
        Selected elements of `x`.
    """
    return x[mask]


def has_dirty_mask(x, mask):
    """Return whether `mask` contains any byte above 1.

    Args:
        x: Input float32 array, unused.
        mask: Boolean mask of the same length.

    Returns:
        True when any byte of `mask` is in [2, 255].
    """
    return bool((mask.view(np.uint8) > 1).any())


KERNEL = Kernel(
    name="compress_decline_f32",
    returns="usize",
    args=[
        In("x", "f32"),
        In("mask", "bool"),
        Out("out", "f32", used=USED_RETURN),
        Size("n"),
    ],
    oracle=oracle,
    check_max_n=CHECK_MAX_N,
    declines=Declines(when=has_dirty_mask, why="a mask byte above 1"),
)
