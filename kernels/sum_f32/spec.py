"""Sum of a float32 array: `np.sum(x)`, NumPy's result bit for bit.

NumPy adds the elements of a contiguous array in a fixed order, its pairwise
summation (`pairwise_sum` in `numpy/_core/src/umath/loops_utils.h.src`, the
same in NumPy 2.3 to 2.5), so a kernel that makes the same additions gives
the same bits, and the spec is exact:

- Fewer than 8 elements are added one after another into a sum that starts
  at +0.0.
- Up to 128 elements are added into eight running sums, element i into sum
  i mod 8, which are combined as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) +
  (r6 + r7)); the last n mod 8 elements are added to that one after another.
- More than 128 elements are split at n / 2 rounded down to a multiple of 8,
  and the sums of the two halves are added.
- The reduction starts from +0.0: the result is 0 + pairwise(x, n), so a sum
  of negative zeros is +0.0, and the sum of no elements is +0.0.

The operands of each addition may be swapped, since a float addition of
finite values is commutative, but no addition may be fused, reassociated or
done at a higher precision.

**The domain** is the inputs whose sum in that order is finite. Once one
addition gives an infinity or a NaN, every later one does too, so these are
the inputs whose additions are all finite. Outside it the result depends on
things that are not the order of the additions: which NaN of two an addition
returns, which the compiler decides by the order it put the operands in, and
NumPy's warning on overflow. The binding sends a call to NumPy whenever the
kernel's result is not finite, so a kernel only has to give a result that is
not finite there too, which any kernel making the same additions does.
Signed zeros, denormals and the largest finite values are in the domain.

`x` is passed through `_finite_sum` before every call the judge makes, which
leaves an input in the domain as it is and brings any other into it.

The judge sweeps every size to 65 and then powers of two and their
neighbours. The tree's shape depends on n in an irregular way, so a kernel
should also be compared with `np.sum` at every size to a few thousand and at
random sizes to several million; the judge's fresh cases reach 5,000.
"""
import numpy as np

from judge.spec import Declines, In, Kernel, Out, Size


def oracle(x):
    """The sum of the elements of x.

    Args:
        x: The input array, float32, any length.

    Returns:
        The sum as a float32 scalar, added in NumPy's pairwise order.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sum(x)


def _not_finite(x):
    """Return whether NumPy's sum of `x` is not finite (an infinity or a NaN).

    Args:
        x: A generated float32 array.

    Returns:
        True when the pairwise sum is infinite or NaN, so the kernel may
        decline and let NumPy produce its warning and NaN bits.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return not bool(np.isfinite(np.sum(x)))


KERNEL = Kernel(
    name="sum_f32",
    returns="usize",
    args=[In("x", "f32"), Out("result", "f32", capacity=1), Size("n")],
    oracle=oracle,
    declines=Declines(when=_not_finite, why="a non-finite sum"),
)
