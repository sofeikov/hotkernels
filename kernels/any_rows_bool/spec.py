"""Whether each row of a boolean matrix holds a True: `m.any(axis=1)` for a two-dimensional array.

`m` holds `n` elements: `n // cols` whole rows of `cols` elements in C order,
and possibly a partial row after them, which is ignored. The kernel writes one
result per whole row and returns how many rows there were. When `cols` is
larger than `n` there are no rows: it returns 0 and writes nothing.

The kernel is defined for `cols >= 1`. Every byte of `m` is 0 or 1; a caller
that may hold other non-zero bytes checks for them before the call. Every byte
written is exactly 0 or 1.

The judge sweeps `n` for each width in the scalar sets, so no rows, one row
and a partial last row are covered at every width. It times the default width
and the sets marked `timed`.
"""
import numpy as np

from judge.draws import log_uniform_int
from judge.spec import USED_RETURN, In, Kernel, Out, Scalar, ScalarSet, Size

# Row width in the default scalar set: the shape the kernel was asked for, and
# one that is neither a power of two nor a divisor of a vector width.
DEFAULT_COLS = 22

# Further row widths that are checked and not timed: the widths either side
# of each vector and block size a kernel may work in (8, 16, 32 and 64 bytes),
# and one several vectors long.
CHECKED_COLS = (2, 3, 7, 9, 15, 16, 17, 31, 32, 33, 63, 65, 100)
# Row widths that are timed as well, so that `compare` sees each path a kernel
# is likely to have: rows of one, where the result is the matrix itself and
# NumPy copies it; a narrow row, where the work per row is everything; a row
# of one general register; one of two 32-byte vectors; and a long row, where
# a kernel may stop at a row's first True as NumPy's reduction does.
TIMED_COLS = (1, 4, 8, 64)
# The long row. Timed with the kernel's distributions, sparse and dense, and
# with all-False rows, which no exit shortens.
LONG_COLS = 1000

# Share of elements that are True in each timing distribution. With the sparse
# share most rows of the default width hold no True and must be read to the
# end to find that out; a row of LONG_COLS holds its first True about 33
# elements in, and a dense one within its first few.
SPARSE_SHARE = 0.03
DENSE_SHARE = 0.5


def _all_false(rng, n):
    """Timing input of the long row: every element False, so every row is read to its end.

    Args:
        rng: The judge's NumPy random generator; not used.
        n: Element count.

    Returns:
        {"m": n False elements}.
    """
    return {"m": np.zeros(n, dtype=bool)}


def _scalar_sets():
    """Return one scalar set per row width, named `cols_<width>`, ascending by width.

    Returns:
        A list of ScalarSet: the widths of CHECKED_COLS checked, those of
        TIMED_COLS timed, and LONG_COLS timed with all-False rows as well.
    """
    widths = sorted(CHECKED_COLS + TIMED_COLS)
    sets = [ScalarSet(f"cols_{width}", {"cols": width}, timed=width in TIMED_COLS) for width in widths]
    sets.append(ScalarSet(f"cols_{LONG_COLS}", {"cols": LONG_COLS}, timed=True,
                          timed_distributions={"all_false": _all_false}))
    return sets


def oracle(m, cols):
    """Whether each whole row of `cols` elements of m holds a True.

    Args:
        m: The boolean elements, row after row.
        cols: Elements per row, at least 1.

    Returns:
        One boolean per whole row: an array of `len(m) // cols` elements,
        empty when m is shorter than one row.
    """
    rows = len(m) // cols
    return m[:rows * cols].reshape(rows, cols).any(axis=1)


def _filled(share):
    """Return a timing distribution in which `share` of the elements are True.

    Args:
        share: Probability that an element is True, from 0 to 1.

    Returns:
        A function of a random generator and an element count that builds the
        input of one timed call.
    """
    def make(rng, n):
        """Build one random matrix, as its n elements in C order."""
        return {"m": rng.random(n) < share}
    return make


# Row widths a drawn set takes, by scale: from one to far more than any array
# the judge makes, where there are no rows.
DRAWN_COLS = (1, 2**40)


def draw_scalars(rng):
    """Draw a row width at random, by scale from one to DRAWN_COLS[1].

    Args:
        rng: The judge's NumPy random generator for this set.

    Returns:
        {"cols": width}.
    """
    return {"cols": log_uniform_int(rng, *DRAWN_COLS)}


KERNEL = Kernel(
    name="any_rows_bool",
    returns="usize",  # number of rows, which is the number of results written
    args=[
        In("m", "bool"),
        Out("out", "bool", used=USED_RETURN),
        Size("n"),
        Scalar("cols", "usize", DEFAULT_COLS),
    ],
    oracle=oracle,
    # NumPy's `m.any(axis=1)` takes branches that depend on the data, and on the judge's few timing
    # inputs the processor learns them, so NumPy is timed on fresh inputs (docs/numpy-pool-
    # design.md).
    numpy_branches=True,
    scalar_sets=_scalar_sets(),
    distributions={"sparse": _filled(SPARSE_SHARE), "dense": _filled(DENSE_SHARE)},
    draw_scalars=draw_scalars,
)
