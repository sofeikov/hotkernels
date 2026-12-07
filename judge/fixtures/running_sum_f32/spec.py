"""Fixture kernel: tests the judge on a kernel compared within a tolerance.

The spec is `cumsum_f32`'s: a running sum may add in any order, so its output
is allowed an error that grows with the position and the size of the terms.
From some tens of thousands of float32 elements that allowance is wider than
an element of random data, and a sum that leaves one out passes. On data whose
every partial sum is exact, the `exact_sum` class, any order gives the same
bits, and the spec asks for an exact comparison there.
"""
import numpy as np

from judge.spec import TOLERANCE_EXACT_ON, TOLERANCE_SCALE, TOLERANCE_ULP, In, Kernel, Out, Size

# Allowed difference from NumPy, in units in the last place of `error_scale`;
# as for cumsum_f32, whose spec explains the figure.
ALLOWED_ULP = 4
# The value classes on which any order of additions gives NumPy's bits.
EXACT_CLASSES = ("exact_sum",)


def oracle(x):
    """The running sum of x, accumulated left to right in float32."""
    return np.cumsum(x)


def error_scale(x):
    """The magnitude the allowed error of each output element is measured at.

    Args:
        x: The input array.

    Returns:
        Per element i, (i + 1) * (|x[0]| + ... + |x[i]|) as float64.
    """
    magnitudes = np.cumsum(np.abs(x.astype(np.float64)))
    return magnitudes * np.arange(1, len(x) + 1)


KERNEL = Kernel(
    name="running_sum_f32",
    returns="void",
    args=[In("x", "f32"), Out("out", "f32"), Size("n")],
    oracle=oracle,
    mode={TOLERANCE_ULP: ALLOWED_ULP, TOLERANCE_SCALE: error_scale, TOLERANCE_EXACT_ON: EXACT_CLASSES},
)
