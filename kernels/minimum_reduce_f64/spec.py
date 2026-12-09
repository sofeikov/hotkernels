"""Minimum that propagates NaN: `np.minimum.reduce(x)` for float64 data.

The kernel behind `np.minimum.reduceat(x, starts)`, which is this reduction
once per run: NumPy gives a run of `reduceat` the bits it gives the same
elements in `np.minimum.reduce`. It differs from `fmin_reduce_f64` only in
NaN: the result is a NaN as soon as one element is.

The result is the smallest element of `x` when no element is a NaN, and a NaN
when one is.

**The domain** is what the binding passes to the kernel for one run; it sends
every other call to NumPy (the guards of the reduceat hook in
`hotkernels/src/hotkernels/_binding/hook_method.c`, shared with
`fmax_reduce_f64`):

- **No negative zero at a zero minimum.** If the minimum is a zero, no
  element of `x` is `-0.0`. A `-0.0` above a smaller minimum is in the domain.
- **One NaN.** If an element of `x` is a NaN, every NaN in `x` has the same
  bit pattern.
- **No signaling NaN.** Every NaN in `x` is a quiet one, as every NaN that
  arithmetic produces is. Which NaN NumPy returns for a signaling one, quieted
  or not, depends on the loop that meets it.
- **On x86-64, only NumPy's default NaN.** There every NaN in `x` is
  `0x7ff8000000000000`, the positive quiet NaN with no payload. NumPy's
  x86-64 loop returns that NaN of its own when a NaN is among the elements its
  vector loop reads, and the NaN's own bits when the first NaN is among the
  leftovers after it: with NumPy 2.5.5's AVX2 loop, the default NaN when one
  of x[0] and the next 4 * ((n - 1) // 4) elements is a NaN (n at least 2).
  Its loop for AVX-512 machines reads eight lanes, so the line moves with the
  machine. The binding sends every call whose array holds a NaN to NumPy on
  x86-64 (`reduceat_declines_nan` in
  `hotkernels/src/hotkernels/_binding/hook_method.c`), so the kernel's NaN
  bits never reach a caller there, and on the default NaN every rule gives the
  same bits.

`x` is passed through `_domain` before every call the judge checks, which
makes every `-0.0` a `+0.0` when the minimum is a zero, and on x86-64 every NaN
the default one. The judge also tries `x` with quiet NaNs that have a payload
and with negative ones (`nan_patterns`), and holds the kernel to NumPy's bits
on them, on ARM64 as generated; its value classes put one NaN pattern in an
array and never a signaling NaN, so the second and third conditions hold of
every generated input as it is.

On this domain every correct minimum gives NumPy's result bit for bit, on
every architecture, whatever order it takes the elements in. Outside it
NumPy's answer for the sign of a zero minimum, and for which NaN a run with
NaNs of several patterns returns, depends on its build, which is why the
binding leaves those calls to NumPy. NumPy's ARM64 build is the `fmin`
instruction, which gives `-0.0` for zeros of both signs in either order.
"""
import platform

import numpy as np

from judge.spec import NAN_NEGATIVE, NAN_PAYLOAD, In, Kernel, Size

# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05
# What platform.machine() gives on x86-64: Linux's name and Windows'.
X86_64_MACHINES = ("x86_64", "AMD64")
# NumPy's default NaN, the positive quiet NaN with no payload, which its
# x86-64 loop returns in place of a NaN's own bits.
DEFAULT_NAN_BITS = 0x7FF8000000000000


def oracle(x):
    """The minimum of x, a NaN if any element is one.

    Args:
        x: The input array, at least one element.

    Returns:
        The minimum as a float64 scalar.
    """
    return np.minimum.reduce(x)


def _no_negative_zero_at_a_zero_minimum(x):
    """Make an input satisfy the domain: every `-0.0` becomes `+0.0` when the minimum is a zero.

    The binding sends a call to NumPy when a run's minimum is a zero and the
    array holds a negative zero. Where the minimum is not a zero the array is
    left as it is, so a `-0.0` above the minimum is still checked.

    Args:
        x: A generated float64 array, at least one element.

    Returns:
        `x` itself when its minimum is not a zero, and otherwise a new array
        equal to `x` except that every zero is `+0.0`.
    """
    if x.size == 0 or np.minimum.reduce(x) != 0:
        return x
    return np.where(x == 0, 0.0, x)


def _default_nans(x):
    """Make every NaN of an input NumPy's default NaN.

    On x86-64 the binding sends every call whose result holds a NaN to
    NumPy, whose loop there returns the default NaN or the NaN's own bits by
    where the NaN sits. On the default NaN the two agree.

    Args:
        x: A generated float64 array.

    Returns:
        `x` itself when it holds no NaN, and otherwise a new array equal to
        `x` except that every NaN has the bits DEFAULT_NAN_BITS.
    """
    nan = np.isnan(x)
    if not nan.any():
        return x
    bits = x.view(np.uint64).copy()
    bits[nan] = DEFAULT_NAN_BITS
    return bits.view(np.float64)


def _domain(x):
    """Make an input satisfy the domain on the machine the judge runs on.

    Args:
        x: A generated float64 array, at least one element.

    Returns:
        `x` through `_no_negative_zero_at_a_zero_minimum`, and on x86-64 through
        `_default_nans` as well.
    """
    x = _no_negative_zero_at_a_zero_minimum(x)
    if platform.machine() in X86_64_MACHINES:
        x = _default_nans(x)
    return x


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
    name="minimum_reduce_f64",
    returns="f64",
    args=[In("x", "f64", prepare=_domain, nan_patterns=(NAN_PAYLOAD, NAN_NEGATIVE)),
          Size("n")],
    oracle=oracle,
    min_n=1,  # np.minimum.reduce raises on empty input; the kernel is never called with n = 0
    distributions={"random": _random, "some_nan": _some_nan},
)
