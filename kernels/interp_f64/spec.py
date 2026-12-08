"""Linear interpolation: `np.interp(x, xp, fp)` for n sample points and any number of queries."""
import numpy as np

from judge.draws import log_uniform_int
from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

# One past a power of two, so the block boundary just below it is still tested.
CHECK_MAX_N = 65537
# Queries in the default scalar set: one full group. This set gets the full
# sweep and is timed.
QUERIES = 64
# Queries in the second timed set: several groups and a leftover in both
# paths (1,000 leaves 8 over groups of 16 and 40 over 64).
MANY_QUERIES = 1000
# Queries in the third timed set: fewer than the narrowest group of the main
# paths, sixteen, so the two sets above never reach the path that takes them.
# On arm64 that path handles eight queries at once and covers the seven left
# over by redoing the last eight; on x86-64 it is three vectors of four and the
# last four again. 15 is the most queries that path takes, so it is the count
# where a faster way of handling a few queries shows most.
FEW_QUERIES = 15
# Queries in the fourth timed set, which times them in order (the `asc`
# class): a signal resampled onto a grid, or a gap in one filled, passes
# increasing positions. NumPy then starts each search from the previous
# query's interval, and is fast. Twenty queries per sample point at 1,024
# points, the ratio of a million queries against 50,000 points (issue #237);
# the sweep of sample points takes it from 1,250 per point down to one per
# 839 (16 to 16,777,216 points). The class sorts the random queries, so they
# follow the sample points' own distribution: about as many in each interval.
# Kept to tens of thousands: the set is checked like any other, and each
# of its cases builds and interpolates this many queries. Not a whole number
# of groups of 64, so the leftover path is timed in order too.
ORDERED_QUERIES = 20000
# The kernel handles 16 or 64 queries at once and covers leftovers by redoing
# the last full group, so the counts either side of each width are the ones
# that matter. Below sixteen a group is narrower. On arm64 two to four queries
# have a copy of their own, four lanes wide, and five to seven a group of
# eight; a group of fewer is padded by repeating the last query and only the
# real results are stored. On x86-64 it is vectors of four, with three or
# fewer done one at a time. Every count from 2 to 7 is checked, so each lane
# count of a padded group and a single vector of four is called (16 calls whole
# groups of eight); a store to the wrong lane in one of them is invisible
# otherwise. They are checked, not timed. Set name -> number of queries. 15 is
# the timed set "k15" below.
BOUNDARY_QUERIES = {
    "none": 0, "one": 1,
    "k2": 2, "k3": 3, "k4": 4, "k5": 5, "k6": 6, "k7": 7,
    "k16": 16, "k17": 17,
    "k63": 63, "k65": 65,
}


def oracle(x, xp, fp, queries):
    """The piecewise-linear interpolant through (xp, fp), evaluated at x."""
    return np.interp(x, xp, fp)


def _sample_points(values):
    """Make an array usable as `xp`: ascending, without NaN.

    NumPy documents interp only for increasing sample points. Repeated values
    and infinities still have one well-defined answer, and are kept. A NaN among
    the sample points does not: the result then depends on which elements the
    search happens to probe, so NaNs are replaced by zero before sorting.
    """
    return np.sort(_without_nan(values))


def _without_nan(values):
    """Make an array a caller can pass as `xp` unchecked: NaNs replaced by zero, order kept.

    NumPy does not check that the sample points are increasing, and neither
    does the binding. It does read them for NaN and sends such a call to NumPy,
    so a kernel never sees one.
    """
    return np.where(np.isnan(values), 0.0, values)


# Query counts a drawn set takes, by scale: none to five times the timed set's.
DRAWN_QUERIES = (0, 5000)


def draw_scalars(rng):
    """Draw a number of queries at random, by scale from none to DRAWN_QUERIES[1].

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"queries": count}.
    """
    return {"queries": log_uniform_int(rng, *DRAWN_QUERIES)}


KERNEL = Kernel(
    name="interp_f64",
    returns="void",
    args=[
        # Drawn from `xp` as well as random: a query on a sample point, and
        # on a repeated one, is where the search's comparison decides which
        # value is returned, and random data never gives one.
        In("x", "f64", len="queries", draws_from="xp"),
        # Also tried unsorted: the kernel must stay inside its buffers on
        # sample points that are not increasing, whatever it returns.
        In("xp", "f64", prepare=_sample_points, unprepared=_without_nan),
        In("fp", "f64"),
        Out("out", "f64", capacity="queries"),
        # The number of sample points: the length of xp and of fp. It selects
        # the kernel's code path and the depth of the search, so it is the
        # size that is swept.
        Size("n"),
        Scalar("queries", "usize", QUERIES),
    ],
    oracle=oracle,
    min_n=1,  # np.interp raises when the sample points are empty
    # The full sweep stops at 65,537 sample points. Above that its cases cost
    # what building and placing arrays of millions of elements costs, in nine
    # scalar sets, and would double the time of the check. np.interp itself
    # is fast there (0.2 ms on four million points and 64 queries).
    check_max_n=CHECK_MAX_N,
    # Above the cap, a thin compared sweep: random and drawn queries at
    # every size either side of a power of two up to 4,194,305, in every
    # scalar set, which covers the paths from 262,144 (x86-64) and 1,048,576
    # (arm64) sample points.
    large_checks=True,
    scalar_sets=[ScalarSet(name, {"queries": count}) for name, count in BOUNDARY_QUERIES.items()]
    + [ScalarSet("k15", {"queries": FEW_QUERIES}, timed=True),
       ScalarSet("many", {"queries": MANY_QUERIES}, timed=True),
       ScalarSet("ordered", {"queries": ORDERED_QUERIES}, timed=True, timed_classes={"x": "asc"})],
    draw_scalars=draw_scalars,
)
