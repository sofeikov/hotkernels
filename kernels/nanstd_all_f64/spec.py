"""bottleneck's `nanstd(a, ddof=ddof)` on contiguous float64 data: every element, in memory order.

bottleneck reduces an array with `axis=None`, and a one-dimensional array
along its axis, with one loop over every element (`nanstd_all_float64`). For
an array that is contiguous in C or in Fortran order the loop visits the
elements in the order they sit in memory, so the kernel takes the `n`
elements of `a` as they are. pandas' `Series.std()`, empyrical's statistics of
one series and Astropy's `sigma_clip` send such calls.

The kernel returns the standard deviation of the elements that are not NaN,
bottleneck's bit for bit, in two passes in order: the sum of those elements
from +0.0 and their count; then, when the count exceeds `ddof`, the mean
`sum / count` and, from +0.0, the sum of `(v - mean) * (v - mean)` over the
same elements, giving `sqrt(sum / (count - ddof))`; NaN (the positive quiet
NaN) otherwise. `ddof` is any int64, and `count - ddof` is formed in int64 and
converted to a double. Each pass is one chain of additions, each waiting for
the one before.

Whether the square and the add are rounded once or twice is bottleneck's
build's choice: its ARM64 build fuses them, an x86-64 build for the baseline
instruction set cannot. The oracle is bottleneck itself, on the machine the
judge runs on, so each architecture's reference is checked against that
architecture's bottleneck. See docs/bottleneck-design.md.
"""
import numpy as np

from judge.draws import signed_log_uniform_int
from judge.spec import In, Kernel, Scalar, ScalarSet, Size

# Degrees of freedom of the default set: pandas', the sample deviation.
DEFAULT_DDOF = 1
# Further values of ddof: the population deviation (Astropy's and NumPy's
# default), more than one, a negative one (bottleneck takes any int), and one
# above every count the sweep makes, which gives NaN everywhere.
CHECKED_DDOF = (0, 2, -1, 1_000_000)
# The value of ddof timed beside the default: Astropy's `sigma_clip`.
TIMED_DDOF = 0
# Share of NaN in the `some_nan` timing distribution.
NAN_SHARE = 0.05


def scalar_sets():
    """Return one scalar set per further value of ddof."""
    return [ScalarSet(f"ddof_{d}".replace("-", "minus_"), {"ddof": d}, timed=d == TIMED_DDOF)
            for d in CHECKED_DDOF]


def oracle(a, ddof):
    """bottleneck's standard deviation of the elements of a, skipping NaN.

    Args:
        a: The n elements, at least one.
        ddof: Delta degrees of freedom: the divisor is the count less this.

    Returns:
        The standard deviation as a float64 scalar; NaN when the count does
        not exceed ddof.
    """
    import bottleneck

    return np.float64(bottleneck.nanstd(a, ddof=ddof))


def numpy_call(a, ddof):
    """NumPy's own `np.nanstd(a, ddof=ddof)`, timed as NumPy: the call a user without bottleneck makes."""
    return np.nanstd(a, ddof=ddof)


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


# The values of ddof a drawn set takes: any C int, which is what bottleneck accepts.
DRAWN_DDOF = (-(2**31), 2**31 - 1)


def draw_scalars(rng):
    """Draw a ddof at random: any C int, by scale and of either sign.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"ddof": delta degrees of freedom}.
    """
    return {"ddof": signed_log_uniform_int(rng, *DRAWN_DDOF)}


KERNEL = Kernel(
    name="nanstd_all_f64",
    returns="f64",
    args=[In("a", "f64"), Size("n"), Scalar("ddof", "i64", DEFAULT_DDOF)],
    oracle=oracle,
    numpy=numpy_call,
    # The binding leaves an empty array to bottleneck.
    min_n=1,
    distributions={"random": _random, "some_nan": _some_nan},
    scalar_sets=scalar_sets(),
    draw_scalars=draw_scalars,
)
