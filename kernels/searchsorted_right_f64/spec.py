"""Binary search from the right: `np.searchsorted(a, v, side='right')` for n sorted values and any number of needles.

The twin of `searchsorted_f64`, which is the left side. The two differ only for a
needle that equals an element, where this one answers the index after the last
equal element, and for a NaN needle, which goes after everything: its answer is n.
"""
import numpy as np

from judge.draws import log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

# Needles in the default scalar set: one full group of the widest path that
# works inside the cache. This set gets the full sweep and is timed.
NEEDLES = 64
# Needles in the second timed set: several groups and a leftover in every
# path (1,000 leaves 8 over groups of 16, 40 over 64 and 104 over 128).
MANY_NEEDLES = 1000
# Needles in the third timed set: fewer than the narrowest group of the main
# paths, sixteen, so the two sets above never reach the path that takes them.
# On x86-64 that is three vectors of four and the last four again. On arm64
# it is the narrow path described in the kernel's header: one needle at a
# time, or eight at once with the seven left over covered by redoing the last
# eight, as in searchsorted_f64. 15 is the most needles that path takes, so it
# is the count where a faster way of searching a few needles shows most.
FEW_NEEDLES = 15
# The kernel searches for 16, 64 or 128 needles at once and handles leftovers
# by redoing the last full group, so the counts either side of each width are
# the ones that matter. Below sixteen a group is narrower: vectors of four on
# x86-64, with three or fewer done one at a time; on arm64 a group of eight
# where the kernel searches several needles at once, as searchsorted_f64
# does, a group of fewer padded by repeating the last needle with only the
# real results stored. Every count from 2 to 7 is checked, so each lane count
# of a padded group and a single vector of four is called (16 calls whole
# groups of eight); a store to the wrong lane in one of them is invisible
# otherwise. They are checked, not timed. Set name -> number of needles. 15 is
# the timed set "k15" below.
BOUNDARY_NEEDLES = {
    "none": 0, "one": 1,
    "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6, "k7": 7,
    "k16": 16, "k17": 17,
    "k63": 63, "k65": 65,
    "k127": 127, "k128": 128, "k129": 129,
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
    name="searchsorted_right_f64",
    returns="void",
    args=[
        # NumPy sorts NaN last and searches with the same ordering, so a sorted
        # array may end in NaNs and the answer is still unique.
        # NumPy does not check that a is sorted, and neither does the binding,
        # so it is also tried as generated: the kernel must stay inside its
        # buffers whatever it returns.
        In("a", "f64", prepare=np.sort, unprepared=True),
        # Drawn from `a` as well as random: a needle equal to an element is
        # where the two sides of the search differ, and random data never
        # gives one.
        In("v", "f64", len="needles", draws_from="a"),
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
    + [ScalarSet("k15", {"needles": FEW_NEEDLES}, timed=True),
       ScalarSet("many", {"needles": MANY_NEEDLES}, timed=True)],
    draw_scalars=draw_scalars,
)
