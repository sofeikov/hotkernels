"""Binary search on float32 from the right: `np.searchsorted(a, v, side='right')` for n sorted float32 values and any number of float32 needles.

The twin of `searchsorted_f32`, which is the left side, and of
`searchsorted_right_f64` for float32. The two sides differ only for a needle
that equals an element, where this one answers the index after the last equal
element, and for a NaN needle, which goes after everything: its answer is n.
"""
import numpy as np

from judge.draws import log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

# Needles in the default scalar set: one full group of the widest path that
# works inside the cache. This set gets the full sweep and is timed.
NEEDLES = 64
# Needles in the second timed set: several groups and a leftover in every
# path (1,000 is not a multiple of 16 or of any larger power of two).
MANY_NEEDLES = 1000
# A kernel searches for several needles at once, four to a vector register
# and in groups of up to a few hundred, and handles leftovers apart, so the
# counts either side of each power of two are the ones that matter.
# Set name -> number of needles.
BOUNDARY_NEEDLES = {
    "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "k7": 7, "k8": 8, "k9": 9,
    "k15": 15, "k16": 16, "k17": 17,
    "k31": 31, "k33": 33,
    "k63": 63, "k65": 65,
    "k127": 127, "k128": 128, "k129": 129,
    "k255": 255, "k257": 257,
    "k511": 511, "k513": 513,
}


def oracle(a, v, needles):
    """For each needle, the last index at which it could be inserted to keep `a` sorted."""
    return np.searchsorted(a, v, side="right")


# Needle counts a drawn set takes, by scale: none to five times the timed set's.
DRAWN_NEEDLES = (0, 5000)


def draw_scalars(rng):
    """Draw a number of needles at random, by scale from none to DRAWN_NEEDLES[1].

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"needles": count}.
    """
    return {"needles": log_uniform_int(rng, *DRAWN_NEEDLES)}


KERNEL = Kernel(
    name="searchsorted_right_f32",
    returns="void",
    args=[
        # NumPy sorts NaN last and searches with the same ordering, so a sorted
        # array may end in NaNs and the answer is still unique.
        # NumPy does not check that a is sorted, and neither does the binding,
        # so it is also tried as generated: the kernel must stay inside its
        # buffers whatever it returns.
        In("a", "f32", prepare=np.sort, unprepared=True),
        # Drawn from `a` as well as random: a needle equal to an element is
        # where the two sides of the search differ, and random data never
        # gives one.
        In("v", "f32", len="needles", draws_from="a"),
        Out("out", "i64", capacity="needles"),
        # The length of a. It selects the kernel's code path and the depth of
        # the search, so it is the size that is swept.
        Size("n"),
        Scalar("needles", "usize", NEEDLES),
    ],
    oracle=oracle,
    # NumPy's `np.searchsorted(a, v, side="right")` takes branches that depend on the data, and on
    # the judge's few timing inputs the processor learns them, so NumPy is timed on fresh inputs
    # (docs/numpy-pool-design.md).
    numpy_branches=True,
    scalar_sets=[ScalarSet(name, {"needles": count}) for name, count in BOUNDARY_NEEDLES.items()]
    + [ScalarSet("many", {"needles": MANY_NEEDLES}, timed=True)],
    draw_scalars=draw_scalars,
)
