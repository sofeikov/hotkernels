"""Masked assignment of a scalar: `x[mask] = VALUE` on float32, in place.

Every mask byte is 0 or 1. NumPy takes any non-zero byte of a boolean array
as True; a caller that may hold other bytes checks for them before the call,
and the binding sends such a mask to NumPy.

The judge checks the values in SCALAR_SETS as well as the default one, and a
few it draws at random on every run (`draw_scalars`), and times the default.

The elements the mask leaves keep their bits. The judge holds it to that with
NaNs of a payload, negative NaNs and signalling NaNs in `x` (`nan_patterns`).
"""
import numpy as np

from judge.draws import any_float
from judge.spec import NAN_PATTERNS, In, InOut, Kernel, Scalar, ScalarSet, Size

VALUE = 0.0

# Further values to assign. The kernel must store the value's bits unchanged,
# so the ones here are those an arithmetic shortcut would get wrong.
SCALAR_SETS = [
    ScalarSet("negative_zero", {"value": -0.0}),
    ScalarSet("ordinary", {"value": 1.5}),
    ScalarSet("nan", {"value": float("nan")}),
    ScalarSet("infinity", {"value": float("-inf")}),
    # The smallest positive float32 denormal, 2**-149.
    ScalarSet("denormal", {"value": 2.0**-149}),
]

# Share of mask elements that are True in each timing distribution.
HALF_SELECTED = 0.5
FEW_SELECTED = 0.05


def draw_scalars(rng):
    """Draw a value to assign at random: any f32, of every magnitude, or a special one, `np.nan` included.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"value": value}, exact in f32.
    """
    return {"value": any_float(rng, np.float32, nan=True)}


def oracle(x, mask, value):
    """A copy of x with value written wherever mask is True."""
    result = x.copy()
    result[mask] = value
    return result


def assign(x, mask, value):
    """The statement a user writes, timed as NumPy. Applying it twice changes nothing."""
    x[mask] = value


def _masked(fraction):
    """Return a timing distribution in which `fraction` of the mask is True."""
    def make(rng, n):
        """Build random data and a random mask for one timing input."""
        return {"x": rng.standard_normal(n).astype("float32"), "mask": rng.random(n) < fraction}
    return make


KERNEL = Kernel(
    name="maskfill_f32",
    returns="void",
    args=[InOut("x", "f32", nan_patterns=NAN_PATTERNS), In("mask", "bool"), Size("n"),
          Scalar("value", "f32", VALUE)],
    oracle=oracle,
    numpy=assign,
    # NumPy's `x[mask] = value` takes branches that depend on the data, and on the judge's few
    # timing inputs the processor learns them, so NumPy is timed on fresh inputs (docs/numpy-pool-
    # design.md).
    numpy_branches=True,
    scalar_sets=SCALAR_SETS,
    draw_scalars=draw_scalars,
    distributions={"half_selected": _masked(HALF_SELECTED), "few_selected": _masked(FEW_SELECTED)},
)
