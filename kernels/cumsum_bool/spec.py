"""Running count of True: `np.cumsum(mask)` for boolean data, which NumPy accumulates as int64.

Any non-zero mask byte counts once, matching NumPy.
"""
import numpy as np

from judge.spec import In, Kernel, Out, Size


def oracle(mask):
    """How many elements of mask up to and including each position are True."""
    return np.cumsum(mask)


KERNEL = Kernel(
    name="cumsum_bool",
    returns="void",
    args=[In("mask", "bool"), Out("out", "i64"), Size("n")],
    oracle=oracle,
)
