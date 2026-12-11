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

A signalling NaN is outside the fast path rather than outside the spec: the
kernel receives arrays with signalling NaNs and may decline them (returning
`HK_KERNEL_DECLINED`) so NumPy answers the call. Whether NumPy ignores a
signalling NaN depends on the loop that meets it.

`x` is passed through `_no_negative_zero_at_a_zero_minimum` before every call
the judge checks, which makes every `-0.0` a `+0.0` when the minimum is a
zero. The judge tries `x` with signalling NaNs, quiet NaNs that have a payload
and negative ones (`NAN_PATTERNS`), and holds the kernel to NumPy's bits on
quiet NaNs and to declining or matching on signalling ones.

On this domain every correct minimum gives NumPy's result bit for bit, on
every architecture, whatever order it takes the elements in. Outside it
NumPy's answer for the sign of a zero minimum, and for which NaN an all-NaN
array returns, depends on its build, which is why the binding leaves those
calls to NumPy. NumPy's ARM64 build gives `-0.0` for a zero minimum if any
`-0.0` is present, as `fminnm` does.
"""
import numpy as np

from judge.spec import Declines, In, Kernel, Out, Size

# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05
# Quiet bit of an IEEE 754 float32 NaN: clear for a signalling NaN.
F32_QUIET_BIT = 0x00400000


def _has_signalling_nan(x):
    """Return whether any element of `x` is a signalling NaN.

    Args:
        x: A float32 array.

    Returns:
        True when at least one element is a NaN with its quiet bit clear.
    """
    bits = x.view(np.uint32)
    return bool(np.any(np.isnan(x) & ((bits & F32_QUIET_BIT) == 0)))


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
    returns="usize",
    args=[In("x", "f32", prepare=_no_negative_zero_at_a_zero_minimum),
          Out("result", "f32", capacity=1), Size("n")],
    oracle=oracle,
    min_n=1,  # np.fmin.reduce raises on empty input; the kernel is never called with n = 0
    declines=Declines(when=_has_signalling_nan, why="a signalling NaN"),
    distributions={"random": _random, "some_nan": _some_nan},
)
