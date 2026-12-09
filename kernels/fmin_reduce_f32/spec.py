"""Minimum that ignores NaN: `np.fmin.reduce(x)` for float32 data.

The kernel behind `np.fmin.reduceat(x, starts)` on float32, which is this
reduction once per run: NumPy gives a run of `reduceat` the bits it gives the
same elements in `np.fmin.reduce`. It is `fmin_reduce_f64` for float32.

The result is the smallest element of `x` that is not a NaN, and a NaN only if
every element is one.

**The domain** is what the binding passes to the kernel for one run; it sends
every other call to NumPy (the guards of the reduceat hook in
`hotkernels/src/hotkernels/_binding/hook_method.c`, those of
`fmin_reduce_f64` on float32 elements):

- **No negative zero at a zero minimum.** If the minimum is a zero, no
  element of `x` is `-0.0`. A `-0.0` above a smaller minimum is in the domain.
- **One NaN when all are NaN.** If every element of `x` is a NaN, they all
  have the same bit pattern.
- **No signaling NaN.** Every NaN in `x` is a quiet one, as every NaN that
  arithmetic produces is. Whether NumPy ignores a signaling NaN depends on
  the loop that meets it.

`x` is passed through `_no_negative_zero_at_a_zero_minimum` before every call
the judge checks, which makes every `-0.0` a `+0.0` when the minimum is a
zero. The judge also tries `x` with quiet NaNs that have a payload and with
negative ones (`nan_patterns`), and holds the kernel to NumPy's bits on them;
its value classes put one NaN pattern in an array and never a signaling NaN,
so the other two conditions hold of every generated input as it is.

On this domain every correct minimum gives NumPy's result bit for bit, on
every architecture, whatever order it takes the elements in. Outside it
NumPy's answer for the sign of a zero minimum, and for which NaN an all-NaN
array returns, depends on its build, which is why the binding leaves those
calls to NumPy. NumPy's ARM64 build gives `-0.0` for a zero minimum if any
`-0.0` is present, as `fminnm` does.
"""
import numpy as np

from judge.spec import NAN_NEGATIVE, NAN_PAYLOAD, In, Kernel, Size

# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05


def oracle(x):
    """The minimum of x over the elements that are not NaN.

    Args:
        x: The input array, at least one element.

    Returns:
        The minimum as a float32 scalar, a NaN if every element is one.
    """
    return np.fmin.reduce(x)


def _no_negative_zero_at_a_zero_minimum(x):
    """Make an input satisfy the domain: every `-0.0` becomes `+0.0` when the minimum is a zero.

    The binding sends a call to NumPy when a run's minimum is a zero and the
    array holds a negative zero. Where the minimum is not a zero the array is
    left as it is, so a `-0.0` above the minimum is still checked.

    Args:
        x: A generated float32 array, at least one element.

    Returns:
        `x` itself when its minimum is not a zero, and otherwise a new float32
        array equal to `x` except that every zero is `+0.0`.
    """
    if x.size == 0 or np.fmin.reduce(x) != 0:
        return x
    return np.where(x == 0, np.float32(0.0), x)


def _random(rng, n):
    """Build one timing input of random values.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"x": rng.standard_normal(n, dtype=np.float32)}


def _some_nan(rng, n):
    """Build one timing input of random values with NAN_SHARE of them NaN.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    x = rng.standard_normal(n, dtype=np.float32)
    x[rng.random(n) < NAN_SHARE] = np.nan
    return {"x": x}


KERNEL = Kernel(
    name="fmin_reduce_f32",
    returns="f32",
    args=[In("x", "f32", prepare=_no_negative_zero_at_a_zero_minimum, nan_patterns=(NAN_PAYLOAD, NAN_NEGATIVE)),
          Size("n")],
    oracle=oracle,
    min_n=1,  # np.fmin.reduce raises on empty input; the kernel is never called with n = 0
    distributions={"random": _random, "some_nan": _some_nan},
)
