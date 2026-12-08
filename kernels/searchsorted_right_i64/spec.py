"""Binary search on integers from the right: `np.searchsorted(a, v, side='right')` for n sorted int64 values and any number of int64 needles.

The twin of `searchsorted_i64`, which is the left side. The two differ only
for a needle that equals an element, where this one answers the index after
the last equal element.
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
# A kernel searches for several needles at once, in groups of 4, 16, 64 or
# 128, and handles leftovers apart, so the counts either side of each width
# are the ones that matter. Set name -> number of needles.
BOUNDARY_NEEDLES = {
    "none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "k15": 15, "k16": 16, "k17": 17,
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
    name="searchsorted_right_i64",
    returns="void",
    args=[
        # The integer value classes, sorted: runs of equal elements (`small`,
        # `equal`), and the type's minimum and maximum at the ends
        # (`extremes`, `min_at`, `max_at`).
        # NumPy does not check that a is sorted, and neither does the binding,
        # so it is also tried as generated: the kernel must stay inside its
        # buffers whatever it returns.
        In("a", "i64", prepare=np.sort, unprepared=True),
        # Drawn from `a` as well as random: a needle equal to an element is
        # where the two sides of the search differ, and random data never
        # gives one. The other classes give needles below and above every
        # element, and the type's extremes as needles.
        In("v", "i64", len="needles", draws_from="a"),
        Out("out", "i64", capacity="needles"),
        # The length of a. It selects the kernel's code path and the depth of
        # the search, so it is the size that is swept.
        Size("n"),
        Scalar("needles", "usize", NEEDLES),
    ],
    oracle=oracle,
    scalar_sets=[ScalarSet(name, {"needles": count}) for name, count in BOUNDARY_NEEDLES.items()]
    + [ScalarSet("many", {"needles": MANY_NEEDLES}, timed=True)],
    draw_scalars=draw_scalars,
)
