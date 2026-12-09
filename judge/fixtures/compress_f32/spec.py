"""Fixture kernel: tests the judge on a kernel that writes variable-length output.

It also moves NaNs of every pattern the judge has (`nan_patterns`), so that
two broken variants that are right on `np.nan` and wrong on other NaNs show
those classes are really tried and compared bit for bit.
"""
from judge.spec import NAN_PATTERNS, USED_RETURN, In, Kernel, Out, Size

# Share of mask elements that are True in each timing distribution.
HALF_SELECTED = 0.5
FEW_SELECTED = 0.05


def oracle(x, mask):
    """The elements of x where mask is True, as NumPy selects them."""
    return x[mask]


def _masked(fraction):
    """Return a timing distribution in which `fraction` of the mask is True."""
    def make(rng, n):
        """Build random data and a random mask for one timing input."""
        return {"x": rng.standard_normal(n).astype("float32"), "mask": rng.random(n) < fraction}
    return make


KERNEL = Kernel(
    name="compress_f32",
    returns="usize",  # number of elements written
    args=[
        In("x", "f32", nan_patterns=NAN_PATTERNS),
        In("mask", "bool"),
        Out("out", "f32", used=USED_RETURN),
        Size("n"),
    ],
    oracle=oracle,
    distributions={"half_selected": _masked(HALF_SELECTED), "few_selected": _masked(FEW_SELECTED)},
)
