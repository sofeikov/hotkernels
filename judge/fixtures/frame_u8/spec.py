"""Fixture kernel: tests the stack rule on a kernel that ships as C.

It has no kernel.s on either architecture, so the judge checks its naive
reference as the kernel, and the stack rule reads the compiler's listing of
it. Its frame is eight pages and it branches through a jump table inside the
frame: with the judge's flags it must pass, and the selftest compiles it again
without the compiler's stack probes, which the rule must catch. See
naive.c for what it computes, and docs/stack-probe-design.md.
"""
import numpy as np

from judge.spec import In, Kernel, Out, Size

# A uint8 has this many values, and the kernel counts each of them.
VALUES = 256
# The kernel's switch takes the low four bits of each element: its case.
CASES = 16
# Each element v of case c adds 3c + 1 to the count of v ^ 7c ...
_WEIGHT_STEP, _WEIGHT_BASE, _XOR_STEP = 3, 1, 7
# ... and one to the count of v >> 1.
_HALF_SHIFT = 1


def oracle(x):
    """The counts naive.c makes: per value, the weights of the elements that land on it."""
    v = x.astype(np.int64)
    c = v % CASES
    weighted = np.bincount(v ^ (_XOR_STEP * c), weights=_WEIGHT_STEP * c + _WEIGHT_BASE, minlength=VALUES)
    halves = np.bincount(v >> _HALF_SHIFT, minlength=VALUES)
    return weighted.astype(np.int64) + halves


KERNEL = Kernel(
    name="frame_u8",
    returns="void",
    args=[In("x", "u8"), Out("counts", "i64", capacity=VALUES), Size("n")],
    oracle=oracle,
)
