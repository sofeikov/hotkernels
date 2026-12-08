"""Fixture kernel: tests the judge on scalar sets, drawn and listed, and on an output sized by a scalar."""
import numpy as np

from judge.spec import In, Kernel, Out, Scalar, ScalarSet, Size

# Bucket count in the default scalar set. A power of two, so a kernel that
# hard-codes it can use a mask and still pass every default case.
BUCKETS = 16
# The other scalar sets. `more` comes first: a kernel that assumes BUCKETS
# stays inside the larger table and gives wrong counts. `fewer` makes the table
# smaller than the default one, so a kernel that clears BUCKETS entries
# regardless writes past it.
MORE_BUCKETS = 24
FEWER_BUCKETS = 5
# The bucket counts a drawn scalar set takes, uniformly: beyond any the spec
# lists, as a combination nobody wrote down would be. Each draw lands at 32 or
# below once in 32 tries, so the four drawn sets of a run all stay there about
# once in a million runs: a kernel right only up to 32 buckets is caught by the
# others.
DRAWN_BUCKETS = (1, 1024)


def draw_scalars(rng):
    """Draw a bucket count for one more scalar set.

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"nbuckets": count}, the count uniform over DRAWN_BUCKETS, both ends included.
    """
    return {"nbuckets": int(rng.integers(*DRAWN_BUCKETS, endpoint=True))}


def oracle(x, nbuckets):
    """How many elements of x leave each remainder when divided by nbuckets.

    The remainder is taken in int64: a bucket count above 255 is not a uint8,
    and NumPy refuses to mix the two.
    """
    return np.bincount(x.astype(np.int64) % nbuckets, minlength=nbuckets)


KERNEL = Kernel(
    name="tally_u8",
    returns="void",
    args=[
        In("x", "u8"),
        Out("counts", "i64", capacity="nbuckets"),
        Size("n"),
        Scalar("nbuckets", "usize", BUCKETS),
    ],
    oracle=oracle,
    scalar_sets=[
        ScalarSet("more", {"nbuckets": MORE_BUCKETS}),
        ScalarSet("fewer", {"nbuckets": FEWER_BUCKETS}),
    ],
    draw_scalars=draw_scalars,
)
