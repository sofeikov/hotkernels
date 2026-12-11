"""Fixture kernel: tests the judge on an output that may alias its input.

The kernel reverses a float32 array. A naive forward copy is right whenever
`out != x` and clobbers unread elements when `out == x` (`broken/wrong_in_place.s`),
so it is caught only if the judge runs `alias=true` cases.
"""
from judge.spec import In, Kernel, Out, Size

# Cap the fixed sweep so the selftest stays quick; fresh cases reach up to 5,000.
CHECK_MAX_N = 257


def oracle(x):
    """Return a reversed copy of `x`.

    Args:
        x: Input float32 array.

    Returns:
        `x` in reverse order, as a contiguous float32 array.
    """
    return x[::-1].copy()


KERNEL = Kernel(
    name="reverse_f32",
    returns="void",
    args=[
        In("x", "f32"),
        Out("out", "f32", alias="x"),
        Size("n"),
    ],
    oracle=oracle,
    check_max_n=CHECK_MAX_N,
)
