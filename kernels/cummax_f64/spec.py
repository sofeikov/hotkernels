"""Running maximum that propagates NaN: `np.maximum.accumulate(x)` for float64 data.

`out[i]` is the largest of `x[0]` to `x[i]`, and a NaN from the first NaN
in `x` on. `out` does not overlap `x`. It is `cumfmax_f64` with NaN
propagated rather than ignored, and `cummax_i64` for float64.

**The domain** is what the binding passes to the kernel; it sends every other
array to NumPy (the guard of `np.fmax.accumulate`, which serves both,
`fmax_accumulate_left_to_numpy` in
`hotkernels/src/hotkernels/_binding/hook_method.c`):

- **No negative zero.** No element of `x` is `-0.0`.
- **One NaN.** Every NaN in `x` has the same bit pattern.

A signalling NaN is outside the fast path rather than outside the spec: the
kernel receives arrays with signalling NaNs and may decline them (returning
`HK_KERNEL_DECLINED`) so NumPy answers the call. Whether NumPy's output is the
signalling NaN or a quiet one made from it depends on the loop that meets it.

`x` is passed through `_no_negative_zero` before every call the judge checks,
which makes every `-0.0` a `+0.0`. The judge tries `x` with signalling NaNs,
quiet NaNs that have a payload and negative ones (`NAN_PATTERNS`), and holds
the kernel to NumPy's bits on quiet NaNs and to declining or matching on
signalling ones.

On this domain every correct running maximum gives NumPy's output bit for
bit, on every architecture: up to the first NaN the output is the maximum so
far, and from it on that NaN, sign and payload included. Outside it NumPy's
builds differ, which is why the binding leaves those arrays to NumPy: which
zero a running maximum of zeros of both signs is, and which NaN follows a
second NaN of another pattern. NumPy's ARM64 build is one `fmax` per element,
so `+0.0` beats `-0.0`.
"""
import numpy as np

from judge.spec import Declines, In, Kernel, Out, Size

# Where the one NaN of the `late_nan` timing distribution may fall, as a share
# of the array: anywhere from the middle to the end.
LATE_NAN_FROM = 0.5
# Quiet bit of an IEEE 754 float64 NaN: clear for a signalling NaN.
F64_QUIET_BIT = 0x0008000000000000


def _has_signalling_nan(x):
    """Return whether any element of `x` is a signalling NaN.

    Args:
        x: A float64 array.

    Returns:
        True when at least one element is a NaN with its quiet bit clear.
    """
    bits = x.view(np.uint64)
    return bool(np.any(np.isnan(x) & ((bits & F64_QUIET_BIT) == 0)))


def oracle(x):
    """The running maximum of x, a NaN from the first NaN on."""
    return np.maximum.accumulate(x)


def _no_negative_zero(x):
    """Make an input satisfy the domain: every `-0.0` becomes `+0.0`.

    The binding sends an array that holds a negative zero to NumPy, so the
    kernel is never called with one.

    Args:
        x: A generated float64 array.

    Returns:
        A new array equal to `x` except that every zero is `+0.0`.
    """
    return np.where(x == 0, 0.0, x)


def _random(rng, n):
    """Build one timing input of random values.

    The maximum changes about ln(n) times, nearly all of them early.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"x": rng.standard_normal(n)}


def _rising(rng, n):
    """Build one timing input sorted ascending, where every element is a new maximum.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"x": np.sort(rng.standard_normal(n))}


def _late_nan(rng, n):
    """Build one timing input of random values with one NaN in its second half.

    The output is the running maximum up to the NaN and the NaN after it.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    x = rng.standard_normal(n)
    x[rng.integers(int(n * LATE_NAN_FROM), n)] = np.nan
    return {"x": x}


KERNEL = Kernel(
    name="cummax_f64",
    returns="usize",
    args=[In("x", "f64", prepare=_no_negative_zero), Out("out", "f64"), Size("n")],
    oracle=oracle,
    declines=Declines(when=_has_signalling_nan, why="a signalling NaN"),
    distributions={"random": _random, "rising": _rising, "late_nan": _late_nan},
)
