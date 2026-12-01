"""bottleneck's `nanmean(a)` on contiguous float64 data: every element, in memory order.

bottleneck reduces an array with `axis=None`, and a one-dimensional array
along its axis, with one loop over every element (`nanmean_all_float64`). For
an array that is contiguous in C or in Fortran order the loop visits the
elements in the order they sit in memory, so the kernel takes the `n`
elements of `a` as they are. pandas' `Series` reductions, empyrical's
statistics of one series and Astropy's `sigma_clip` send such calls.

The kernel returns the mean of the elements that are not NaN, bottleneck's bit
for bit: those elements summed in order from +0.0, divided by their count
converted to a double; NaN (the positive quiet NaN) when there is none. The
order is the whole result: one chain of additions, each waiting for the one
before, so a kernel can take the NaN test off the chain but cannot shorten
it. The oracle is bottleneck itself. See docs/bottleneck-design.md.
"""
import numpy as np

from judge.spec import In, Kernel, Size

# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05


def oracle(a):
    """bottleneck's mean of the elements of a, skipping NaN.

    Args:
        a: The n elements, at least one.

    Returns:
        The mean as a float64 scalar; NaN when every element is one.
    """
    import bottleneck

    return np.float64(bottleneck.nanmean(a))


def numpy_call(a):
    """NumPy's own `np.nanmean(a)`, timed as NumPy: the call a user without bottleneck makes."""
    return np.nanmean(a)


def _random(rng, n):
    """Build one timing input of random values.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    return {"a": rng.standard_normal(n)}


def _some_nan(rng, n):
    """Build one timing input of random values with NAN_SHARE of them NaN.

    Args:
        rng: The judge's NumPy random generator.
        n: Element count.

    Returns:
        The kernel's input arrays by argument name.
    """
    a = rng.standard_normal(n)
    a[rng.random(n) < NAN_SHARE] = np.nan
    return {"a": a}


KERNEL = Kernel(
    name="nanmean_all_f64",
    returns="f64",
    args=[In("a", "f64"), Size("n")],
    oracle=oracle,
    numpy=numpy_call,
    # The binding leaves an empty array to bottleneck.
    min_n=1,
    distributions={"random": _random, "some_nan": _some_nan},
)
