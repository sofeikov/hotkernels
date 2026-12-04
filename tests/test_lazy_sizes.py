"""Tests of the lazy layer's shapes as formulas, prototypes/lazy/sizes.py: docs/lazy-shapes-design.md, held to NumPy.

A call on what a pending mask selected is deferred where the shaperules
package proves its shape for every number the mask may select, and every
result is compared with what the same lines give with the real `numpy`
module. Run with `uv run --group dev pytest tests/test_lazy_sizes.py`.
"""
from __future__ import annotations

import numpy
import pytest

from prototypes.lazy import get_lazy, graph, rules, sizes

# Seed of every random array in these tests.
SEED = 0
# Rows and columns of the array the masks select from.
ROWS, COLUMNS = 40, 3
# Thresholds on a standard normal column that select no row, some rows and every row.
NOTHING, SOME, EVERYTHING = 99.0, 0.0, -99.0
# Programs the random test draws, and the most steps one has.
PROGRAMS, STEPS = 60, 5

lazy = get_lazy()

pytestmark = pytest.mark.skipif(not sizes.available(), reason="the shaperules package is not installed")


def same(expected, got) -> bool:
    """Say whether two results are the same in type, element type, shape and bits.

    Args:
        expected: What eager NumPy returned.
        got: What `gather()` returned.

    Returns:
        True when nothing distinguishes them.
    """
    return (type(expected) is type(got) and expected.dtype == got.dtype and expected.shape == got.shape
            and expected.tobytes() == got.tobytes())


def raised(call) -> BaseException:
    """Make a call that must raise, and return what it raised.

    Args:
        call: A function of no arguments.

    Returns:
        The exception.
    """
    with pytest.raises(Exception) as caught:
        call()
    return caught.value


def arrays() -> tuple:
    """Make the array the masks select from, lazy and plain.

    Returns:
        (a pending lazy array, the `ndarray` with the same values).
    """
    data = numpy.random.default_rng(SEED).standard_normal((ROWS, COLUMNS))
    return lazy.asarray(data) + 0, data + 0


def one_row_threshold(plain: numpy.ndarray) -> float:
    """Return a threshold on the first column that selects exactly one row.

    Args:
        plain: The array of `arrays`.

    Returns:
        A value between the largest and the second largest of the column.
    """
    largest = numpy.sort(plain[:, 0])[-2:]
    return float(largest.mean())


def test_a_new_shape_of_what_a_mask_selects_is_deferred():
    """x[mask].ravel() and a reshape with -1 are nodes whose length is a formula, with NumPy's result for any number selected."""
    x, plain = arrays()
    for threshold in (NOTHING, one_row_threshold(plain), SOME, EVERYTHING):
        cases = {
            "its elements in one dimension": lambda a: a[a[:, 0] > threshold].ravel(),
            "a new shape of one dimension": lambda a: a[a[:, 0] > threshold].reshape(-1),
            "a new shape with a column": lambda a: a[a[:, 0] > threshold, 0].reshape(-1, 1),
            "one dimension and back": lambda a: a[a[:, 0] > threshold].ravel().reshape(-1, COLUMNS),
            "arithmetic on it": lambda a: a[a[:, 0] > threshold].ravel() * 2 + 1,
            "a running total of every element": lambda a: a[a[:, 0] > threshold].cumsum(),
            "a sum of the new shape": lambda a: a[a[:, 0] > threshold].reshape(-1).sum(),
        }
        graph.COUNTS.reset()
        for name, program in cases.items():
            got = program(x)
            assert got._node.pending, name
            assert same(program(plain), got.gather()), (name, threshold)
        assert graph.COUNTS.at_once == {} and graph.COUNTS.needed == {}


def test_the_function_and_its_keyword_are_deferred_too():
    """np.reshape(x[mask], shape=(-1,)) is the method's call; with an order it is NumPy's, at once."""
    x, plain = arrays()
    got = lazy.reshape(x[x[:, 0] > SOME], shape=(-1,))
    assert got._node.pending and same(numpy.reshape(plain[plain[:, 0] > SOME], shape=(-1,)), got.gather())
    ordered = lazy.reshape(x[x[:, 0] > SOME], (-1,), order="F")
    assert not ordered._node.pending and same(numpy.reshape(plain[plain[:, 0] > SOME], (-1,), order="F"), ordered.gather())


def test_two_selections_of_one_mask_have_one_length_in_any_shape():
    """Two arrays made from one mask's selection by the same formula are known to have one length."""
    x, plain = arrays()
    mask, plain_mask = x[:, 0] > SOME, plain[:, 0] > SOME
    first, second = x[mask].ravel(), (x[mask] * 2).ravel()
    assert first._node.shape == second._node.shape and not graph.is_known(first._node.shape)
    total = first + second
    assert total._node.pending and same(plain[plain_mask].ravel() + (plain[plain_mask] * 2).ravel(), total.gather())


def test_two_masks_in_one_shape_are_deferred():
    """A column of one selection against a row of another has two lengths that are not known, and stays a node."""
    x, plain = arrays()
    for first, second in ((SOME, SOME), (NOTHING, SOME), (SOME, EVERYTHING)):
        cases = {
            "a table": lambda a: a[a[:, 0] > first, 0][:, None] * a[a[:, 1] > second, 1],
            "a table turned": lambda a: (a[a[:, 0] > first, 0][:, None] * a[a[:, 1] > second, 1]).T,
            "a table summed along one": lambda a: (a[a[:, 0] > first, 0][:, None] + a[a[:, 1] > second, 1]).sum(axis=0),
            "a table in one dimension": lambda a: (a[a[:, 0] > first, 0][:, None] - a[a[:, 1] > second, 1]).ravel(),
        }
        for name, program in cases.items():
            got = program(x)
            assert got._node.pending, name
            assert same(program(plain), got.gather()), (name, first, second)


def test_selections_of_one_mask_side_by_side_are_deferred():
    """np.dstack of two selections by one mask is a node: one name proves them of one shape. Of two masks it is NumPy's."""
    x, plain = arrays()
    for threshold in (NOTHING, one_row_threshold(plain), SOME, EVERYTHING):
        def chosen(a):
            """The mask of one program: written once, so that its selections share a length."""
            return a[:, 0] > threshold
        cases = {
            "two selections": lambda np, a, m: np.dstack((a[m], a[m] * 2)),
            "summed along the new axis": lambda np, a, m: np.sum(np.dstack((a[m], a[m])) * 0.5, 2),
            "of a new shape": lambda np, a, m: np.dstack((a[m].reshape(-1, 1), a[m].reshape(-1, 1))),
        }
        for name, program in cases.items():
            got = program(lazy, x, chosen(x))
            assert got._node.pending, name
            assert same(program(numpy, plain, chosen(plain)), got.gather()), (name, threshold)
    def of_two_masks(np, a):
        """Selections of two masks, which have one shape only if the masks select as many."""
        return np.dstack((a[a[:, 0] > SOME], a[a[:, 1] > SOME]))
    assert str(raised(lambda: of_two_masks(lazy, x))) == str(raised(lambda: of_two_masks(numpy, plain)))
    def of_two_equal_masks(np, a):
        """Selections of two masks that select the same rows: NumPy's call, made at once, and right."""
        return np.dstack((a[a[:, 0] > SOME], a[a[:, 0] * 2 > SOME]))
    got = of_two_equal_masks(lazy, x)
    assert not got._node.pending and same(of_two_equal_masks(numpy, plain), got.gather())


def test_what_depends_on_the_length_is_still_left_to_numpy():
    """Where no shape holds for every length, the call is made at once and the result or the exception is NumPy's."""
    x, plain = arrays()
    cases = {
        "part of the new shape": lambda a: a[a[:, 0] > SOME].ravel()[:4],
        "one element of it": lambda a: a[a[:, 0] > SOME].ravel()[0],
        "axes of length one dropped": lambda a: numpy.squeeze(a[a[:, 0] > SOME]) if a is plain else lazy.squeeze(a[a[:, 0] > SOME]),
    }
    for name, program in cases.items():
        got = program(x)
        assert not got._node.pending and same(program(plain), got.gather()), name
    refused = {
        "a shape the elements do not fill": lambda a: a[a[:, 0] > SOME].reshape(-1, 2),
        "two selections of different masks": lambda a: a[a[:, 0] > SOME].ravel() + a[a[:, 1] > SOME].ravel(),
    }
    for name, program in refused.items():
        assert str(raised(lambda: program(x))) == str(raised(lambda: program(plain))), name


def test_a_formula_has_one_stand_in_and_a_forgotten_one_is_still_a_length():
    """Equal formulas share a stand-in, different ones do not; with its formula gone a stand-in equals itself and proves no more."""
    import shaperules

    three, two = shaperules.dims.mul(3, shaperules.sym("k1")), shaperules.dims.mul(2, shaperules.sym("k1"))
    first = graph.derived_length(three)
    assert first == graph.derived_length(shaperules.dims.mul(shaperules.sym("k1"), 3)) != graph.derived_length(two)
    assert graph.DERIVED_FLOOR <= first < graph.DERIVED_CEILING and graph.is_issued(first)
    assert not graph.is_issued(2 * graph.UNKNOWN_FLOOR + 6) and not graph.is_issued(graph._derived_given[0])
    assert sizes.length_of(sizes.size_of(first)) == first
    assert sizes.length_of(shaperules.sym("k7")) == graph.UNKNOWN_FLOOR + 7 and sizes.length_of(shaperules.ANY) is None
    x, plain = arrays()
    pending = x[x[:, 0] > SOME].ravel()
    graph._formulas.clear()
    graph._derived.clear()
    assert graph.is_issued(first) and sizes.size_of(first) is None
    # Equal to itself still, so arithmetic on it is a node; back to rows of three needs the formula, and is made at once.
    doubled = pending * 2 + pending
    assert doubled._node.pending and doubled._node.shape == pending._node.shape
    rows = pending.reshape(-1, COLUMNS)
    assert not rows._node.pending and same(plain[plain[:, 0] > SOME], rows.gather())
    assert same(plain[plain[:, 0] > SOME].ravel() * 3, doubled.gather())
    assert graph.derived_length(three) != first


def test_an_answer_for_a_formula_is_not_remembered_for_another():
    """A call on a formula's stand-in is worked out each time: its answer may hold for that formula alone."""
    x, _ = arrays()
    flat = x[x[:, 0] > SOME].ravel()
    rules._plans.clear()
    assert (flat * 2)._node.pending and (flat * 2)._node.pending
    assert not rules._plans


def test_without_shaperules_the_calls_are_made_at_once(monkeypatch: pytest.MonkeyPatch):
    """With the package missing nothing is answered here, and the layer does what it did: NumPy's call, at once."""
    monkeypatch.setattr(sizes, "shaperules", None)
    x, plain = arrays()
    assert not sizes.available()
    flat = x[x[:, 0] > SOME].ravel()
    assert not flat._node.pending and same(plain[plain[:, 0] > SOME].ravel(), flat.gather())


def step(rng: numpy.random.Generator, value, np):
    """Apply one randomly drawn operation to an array.

    Args:
        rng: The generator the operation is drawn from.
        value: A lazy array or an `ndarray` of one or two dimensions.
        np: The module the functions are taken from: `numpy` or the stand-in.

    Returns:
        The result of the operation, of one or two dimensions.
    """
    choice = int(rng.integers(7))
    if choice == 0:
        return value.ravel()
    if choice == 1:
        return value.reshape(-1, 1)
    if choice == 2:
        return value.T
    if choice == 3:
        return value * 2 - 1
    if choice == 4:
        return np.cumsum(value)
    if choice == 5 and value.ndim == 2:
        return value.sum(axis=1)
    return np.reshape(value, (-1,)) + value.ravel()


def test_random_programs_on_what_masks_select_are_numpys():
    """Programs of views, new shapes and arithmetic drawn at random on a selection give NumPy's arrays."""
    x, plain = arrays()
    for program in range(PROGRAMS):
        results = []
        for np, array in ((lazy, x), (numpy, plain)):
            rng = numpy.random.default_rng(program)
            threshold = (NOTHING, SOME, EVERYTHING)[int(rng.integers(3))]
            value = array[array[:, 0] > threshold]
            for _ in range(int(rng.integers(1, STEPS + 1))):
                value = step(rng, value, np)
            results.append(value)
        assert same(results[1], results[0].gather()), program


def test_shaperules_and_the_layer_agree_on_the_programs_of_the_corpus():
    """Every shape and element type shaperules proves for a call of the corpus is the one the layer works out."""
    from prototypes.lazy.programs import corpus, shadow

    programs = [program for program in corpus.programs() if not program.requires]
    found = shadow.shadow(programs, corpus.SMALL)
    assert found.differences == []
    assert found.ruled > 0 and found.of(rules.ELEMENTWISE, shadow.SHAPE, shadow.AGREED) > 0
    # shaperules 0.6.0 has a rule for every kind of call the layer defers here but the running totals' element type.
    assert found.of(rules.INDEXING, shadow.SHAPE, shadow.AGREED) > 0
    assert all(found.of(kind, shadow.SHAPE, shadow.NO_RULE) == 0 for kind in found.kinds)
    assert "Answers that differ: 0" in shadow.render(found, corpus.SMALL)


def test_a_proof_of_another_answer_is_a_difference():
    """A verdict is a difference only for a proof: of another result, or of an error for a call NumPy made."""
    import shaperules

    from prototypes.lazy.programs import shadow

    assert shadow.verdict(None, (3,)) == shadow.NO_RULE
    assert shadow.verdict(shaperules.broadcast((3,), (1,)), (3,)) == shadow.AGREED
    assert shadow.verdict(shaperules.broadcast((3,), (1,)), (4,)) == shadow.DIFFERS
    assert shadow.verdict(shaperules.broadcast((3,), (4,)), (4,)) == shadow.DIFFERS
    assert shadow.verdict(shaperules.broadcast(("n",), (4,)), (4,)) == shadow.NO_ANSWER
