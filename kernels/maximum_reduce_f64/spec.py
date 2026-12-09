"""Maximum that propagates NaN: `np.maximum.reduce(x)` for float64 data.

The kernel behind `np.maximum.reduceat(x, starts)`, which is this reduction
once per run: NumPy gives a run of `reduceat` the bits it gives the same
elements in `np.maximum.reduce`. It differs from `fmax_reduce_f64` only in
NaN: the result is a NaN as soon as one element is.

The result is the largest element of `x` when no element is a NaN, and a NaN
when one is.

**The domain** is what the binding passes to the kernel for one run; it sends
every other call to NumPy (the guards of the reduceat hook in
`hotkernels/src/hotkernels/_binding/hook_method.c`, shared with
`fmax_reduce_f64`):

- **No negative zero at a zero maximum.** If the maximum is a zero, no
  element of `x` is `-0.0`. A `-0.0` below a larger maximum is in the domain.
- **One NaN.** If an element of `x` is a NaN, every NaN in `x` has the same
  bit pattern.
- **No signaling NaN.** Every NaN in `x` is a quiet one, as every NaN that
  arithmetic produces is. Which NaN NumPy returns for a signaling one, quieted
  or not, depends on the loop that meets it.

`x` is passed through `_no_negative_zero_at_a_zero_maximum` before every call
the judge checks, which makes every `-0.0` a `+0.0` when the maximum is a
zero. The judge also tries `x` with quiet NaNs that have a payload and with
negative ones (`nan_patterns`), and holds the kernel to NumPy's bits on them;
its value classes put one NaN pattern in an array and never a signaling NaN,
so the other two conditions hold of every generated input as it is.

On this domain every correct maximum gives NumPy's result bit for bit, on
every architecture, whatever order it takes the elements in. Outside it
NumPy's answer for the sign of a zero maximum, and for which NaN a run with
NaNs of several patterns returns, depends on its build, which is why the
binding leaves those calls to NumPy. NumPy's ARM64 build is the `fmax`
instruction, which gives `+0.0` for zeros of both signs in either order.
"""
import numpy as np

from judge.spec import NAN_NEGATIVE, NAN_PAYLOAD, In, Kernel, Size

# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05


def oracle(x):
    """The maximum of x, a NaN if any element is one.

    Args:
        x: The input array, at least one element.

    Returns:
        The maximum as a float64 scalar.
    """
    return np.maximum.reduce(x)


def _no_negative_zero_at_a_zero_maximum(x):
    """Make an input satisfy the domain: every `-0.0` becomes `+0.0` when the maximum is a zero.

    The binding sends a call to NumPy when a run's maximum is a zero and the
    array holds a negative zero. Where the maximum is not a zero the array is
    left as it is, so a `-0.0` below the maximum is still checked.

    Args:
        x: A generated float64 array, at least one element.

    Returns:
        `x` itself when its maximum is not a zero, and otherwise a new array
        equal to `x` except that every zero is `+0.0`.
    """
    if x.size == 0 or np.maximum.reduce(x) != 0:
        return x
    return np.where(x == 0, 0.0, x)


def _random(rng, n):
    """Build one timing input of random values.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"x": rng.standard_normal(n)}


def _some_nan(rng, n):
    """Build one timing input of random values with NAN_SHARE of them NaN.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    x = rng.standard_normal(n)
    x[rng.random(n) < NAN_SHARE] = np.nan
    return {"x": x}


KERNEL = Kernel(
    name="maximum_reduce_f64",
    returns="f64",
    args=[In("x", "f64", prepare=_no_negative_zero_at_a_zero_maximum, nan_patterns=(NAN_PAYLOAD, NAN_NEGATIVE)),
          Size("n")],
    oracle=oracle,
    min_n=1,  # np.maximum.reduce raises on empty input; the kernel is never called with n = 0
    distributions={"random": _random, "some_nan": _some_nan},
)
