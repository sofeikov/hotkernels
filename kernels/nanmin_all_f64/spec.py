"""bottleneck's `nanmin(a)` on contiguous float64 data: every element, in memory order.

bottleneck reduces an array with `axis=None`, and a one-dimensional array
along its axis, with one loop over every element (`nanmin_all_float64`). For
an array that is contiguous in C or in Fortran order the loop visits the
elements in the order they sit in memory, so the kernel takes the `n`
elements of `a` as they are. pandas' `Series.min()` and empyrical's
statistics of one series send such calls.

The kernel returns bottleneck's result bit for bit. bottleneck starts from
+inf and takes each element `ai` in order for which `ai <= extreme`, so among
equal elements the last wins: a zero result has the sign of the last zero of
`a`. Every other result has one bit pattern among the elements equal to it,
so the order matters for nothing else. When no element is a number the result
is NaN (the positive quiet NaN), with no warning; elements of +inf and NaN
give +inf. bottleneck raises on an empty array, so the kernel is never called
with one. The oracle is bottleneck itself. See docs/bottleneck-design.md.
"""
import numpy as np

from judge.spec import In, Kernel, Size


def oracle(a):
    """bottleneck's smallest element of a, skipping NaN.

    Args:
        a: The n elements, at least one.

    Returns:
        The minimum as a float64 scalar; NaN when no element is a number.
    """
    import bottleneck

    return np.float64(bottleneck.nanmin(a))


def numpy_call(a):
    """NumPy's own `np.nanmin(a)`, timed as NumPy: the call a user without bottleneck makes."""
    return np.nanmin(a)


KERNEL = Kernel(
    name="nanmin_all_f64",
    returns="f64",
    args=[In("a", "f64"), Size("n")],
    oracle=oracle,
    numpy=numpy_call,
    # bottleneck raises on an empty array, and the binding leaves it to bottleneck.
    min_n=1,
)
