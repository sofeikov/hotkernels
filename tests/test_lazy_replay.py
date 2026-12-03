"""Tests of the lazy layer's quick roads for loops on small arrays (docs/lazy-replay-design.md).

Each road makes what NumPy would make by a shorter way, so each is held to
NumPy's result bit for bit, and to its warnings word for word:

- a small call of a ufunc made by the loop NumPy would run for it
  (`array.call_loops`).

The roads are the C core's, so the tests of them are skipped without it; each
runs once with the package's kernels installed and once without, since
`hotkernels.install()` changes which loop a ufunc's table holds and puts a
road of its own in front of NumPy's call.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Iterator

import numpy
import pytest

import hotkernels
from prototypes.lazy import array, fuse, get_lazy
from prototypes.lazy.programs import corpus, loops

lazy = get_lazy()
# Seed of every random array in these tests.
SEED = 0
# A limit under which every array of these tests is small, and the one the layer starts with.
EVERYTHING, NOTHING = 1_000_000, 0
# The element types a call is made by its loop on, and two it must leave to NumPy.
LOOP_TYPES = (numpy.float64, numpy.complex128, numpy.float32)
OTHER_TYPES = (numpy.int64, numpy.float16)
# The values a ufunc has an edge at, beside ordinary ones: not a number, the infinities, the two zeros, a denormal,
# the largest number, and numbers either side of the domains of the logarithm and the inverse functions.
EDGES = (numpy.nan, numpy.inf, -numpy.inf, 0.0, -0.0, 1.5, -2.5, 5e-324, 1.7976931348623157e308, 0.25, -1.0, 1.0)
# How many ordinary values follow the edges in an array of these tests.
ORDINARY = 21
# The numbers written beside an array: Python's and NumPy's, whole and not, one a double cannot hold, one complex.
NUMBERS = (2.0, -0.5, 3, 0, 2, 2 ** 60, numpy.float64(1.5), numpy.float32(1.5), 1.5 + 2j, numpy.complex128(2j), True)
# The step a column of these tests is taken with, and how many columns its matrix has.
COLUMN_STEP, COLUMNS = 3, 5


@pytest.fixture(params=(False, True), ids=("plain", "installed"))
def by_loop(request: pytest.FixtureRequest) -> Iterator[None]:
    """Have small calls made at once and by their loops for the length of a test, with or without the package's kernels.

    Skipped without the C core, which makes them.
    """
    if not array.core_in_use():
        pytest.skip("calls are made by their loop by the C core only")
    was_enabled = hotkernels.enabled()
    if request.param and not was_enabled:
        hotkernels.install()
    array.at_once_below(EVERYTHING)
    array.call_loops(array.BY_LOOP)
    try:
        yield
    finally:
        array.call_loops(None)
        array.at_once_below(NOTHING)
        if request.param and not was_enabled:
            hotkernels.uninstall()


def same(expected: Any, got: Any) -> bool:
    """Say whether two results are the same in element type, shape and bits."""
    expected, got = numpy.asarray(expected), numpy.asarray(got)
    return expected.dtype == got.dtype and expected.shape == got.shape and expected.tobytes() == got.tobytes()


def values(dtype: type, turn: int = 0) -> numpy.ndarray:
    """Make an array of one dimension that begins with the EDGES and goes on with ordinary values.

    Args:
        dtype: The element type. A complex array has the edges in both parts, the imaginary ones a place on.
        turn: By how many places the values are turned, so that two arrays meet each edge with another value.

    Returns:
        A new array of `len(EDGES) + ORDINARY` elements.
    """
    rng = numpy.random.default_rng(SEED + turn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real = numpy.roll(numpy.concatenate([EDGES, rng.standard_normal(ORDINARY) * 3]), turn)
        if numpy.issubdtype(dtype, numpy.complexfloating):
            return (real + 1j * numpy.roll(real, 1)).astype(dtype)
        return real.astype(dtype)


def outcome(call: Callable[[], Any]) -> tuple:
    """Run a call with every floating-point report a warning, and say what came of it.

    Args:
        call: The call, of no argument. A lazy result is gathered.

    Returns:
        (the result as NumPy's array or None, the error's type and words or None, the warnings' types and words).
    """
    with warnings.catch_warnings(record=True) as caught, numpy.errstate(all="warn"):
        warnings.simplefilter("always")
        try:
            result, error = call(), None
            if isinstance(result, array.LazyArray):
                result = array.gather(result)[0]
        except Exception as raised:  # noqa: BLE001 - whatever NumPy raises is what the layer must raise.
            result, error = None, (type(raised), str(raised))
    return result, error, [(warning.category, str(warning.message)) for warning in caught]


def agree(theirs: tuple, ours: tuple) -> bool:
    """Say whether two outcomes are one: the same bits and type, the same error, the same warnings in order."""
    if theirs[1] != ours[1] or theirs[2] != ours[2]:
        return False
    return theirs[0] is None and ours[0] is None or same(theirs[0], ours[0])


def operand_sets(ufunc: numpy.ufunc, dtype: type) -> Iterator[tuple[str, tuple]]:
    """List the operands a ufunc is tried on for one element type.

    Arrays of one shape in C order, an array beside each of NUMBERS on
    either side, columns taken with a step from a matrix, a matrix, and
    arrays that NumPy has to broadcast or convert, which are its to make.

    Args:
        ufunc: The ufunc, of one or two inputs.
        dtype: The element type of the arrays.

    Yields:
        (a name for the failure message, the operands as NumPy's arrays and numbers).
    """
    first, second = values(dtype), values(dtype, 5)
    matrix = numpy.ascontiguousarray(numpy.stack([values(dtype, turn) for turn in range(COLUMNS)], axis=1))
    if ufunc.nin == 1:
        yield "array", (first,)
        yield "column", (matrix[::COLUMN_STEP, 1],)
        yield "backwards", (first[::-1],)
        yield "matrix", (matrix,)
        yield "transposed", (matrix.T,)
        return
    yield "arrays", (first, second)
    yield "the array twice", (first, first)
    yield "columns", (matrix[::COLUMN_STEP, 1], matrix[::COLUMN_STEP, 3])
    yield "column and array", (matrix[:, 2], first)
    yield "matrices", (matrix, matrix[:, ::-1].copy())
    yield "matrix and its transpose", (matrix[:COLUMNS], matrix[:COLUMNS].T)
    yield "matrix and row", (matrix, matrix[0])
    yield "another type", (first, values(numpy.float32 if dtype is not numpy.float32 else numpy.float64, 5))
    for number in NUMBERS:
        yield f"array and {number!r}", (first, number)
        yield f"{number!r} and array", (number, first)


@pytest.mark.parametrize("dtype", LOOP_TYPES + OTHER_TYPES, ids=lambda dtype: dtype.__name__)
def test_a_call_made_by_its_loop_is_numpys_call(by_loop: None, dtype: type):
    """Every ufunc the layer names gives NumPy's bits, type, warnings and errors, on every kind of operand."""
    for ufunc in sorted(array.BY_LOOP, key=lambda each: each.__name__):
        for name, operands in operand_sets(ufunc, dtype):
            theirs = outcome(lambda: ufunc(*operands))
            ours = outcome(lambda: ufunc(*(lazy.asarray(each) if isinstance(each, numpy.ndarray) else each
                                           for each in operands)))
            assert agree(theirs, ours), (ufunc.__name__, name, theirs, ours)


@pytest.mark.parametrize("dtype", LOOP_TYPES, ids=lambda dtype: dtype.__name__)
def test_an_operator_made_by_its_loop_is_numpys_operator(by_loop: None, dtype: type):
    """The operators, `x ** e` and `abs(x)` among them, give what NumPy's give on arrays and beside numbers."""
    first, second = values(dtype), values(dtype, 5)
    binary = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y, "/": lambda x, y: x / y,
              "**": lambda x, y: x ** y, "<": lambda x, y: x < y, ">=": lambda x, y: x >= y, "==": lambda x, y: x == y,
              "!=": lambda x, y: x != y}
    for sign, operator in binary.items():
        for other in (second, *NUMBERS):
            for swap in (False, True):
                def call(np_first: Any, np_other: Any) -> Any:
                    """Apply the operator to the two, the number first when `swap` says so."""
                    return operator(np_other, np_first) if swap else operator(np_first, np_other)
                theirs = outcome(lambda: call(first, other))
                wrapped = lazy.asarray(other) if isinstance(other, numpy.ndarray) else other
                ours = outcome(lambda: call(lazy.asarray(first), wrapped))
                assert agree(theirs, ours), (sign, other, swap, theirs, ours)
    for sign, operator in {"-x": lambda x: -x, "+x": lambda x: +x, "abs": abs}.items():
        assert agree(outcome(lambda: operator(first)), outcome(lambda: operator(lazy.asarray(first)))), sign


def test_calls_on_small_arrays_of_one_type_are_made_by_their_loops(by_loop: None):
    """The calls the road is for take it, and the ones that are NumPy's do not."""
    rng = numpy.random.default_rng(SEED)
    plain = rng.random((6, 4)) + 0.5
    first, second = lazy.asarray(plain), lazy.asarray(plain * 2)
    spread = lazy.asarray(plain + 1j)
    taken = {
        "x + y": lambda: first + second,
        "x * 2.0": lambda: first * 2.0,
        "3 - x": lambda: 3 - first,
        "x ** 2": lambda: first ** 2,
        "np.tanh(x)": lambda: lazy.tanh(first),
        "x < y": lambda: first < second,
        "a column less a column": lambda: first[:, 1] - second[:, 2],
        "abs(z - 2j) ** 2": lambda: abs(spread - 2j) ** 2,
        "x * np.float64(2)": lambda: first * numpy.float64(2),
    }
    for name, call in taken.items():
        before = array.loop_count()
        array.gather(call())
        assert array.loop_count() > before, name
    left = {
        "x + a row": lambda: first + first[0],
        "x.T + y.T": lambda: first.T + second.T,
        "x + 2 ** 60": lambda: first + 2 ** 60,
        "x + z": lambda: first + spread,
        "x ** 3": lambda: first ** 3,
        "x / 0.0": lambda: first / 0.0,
        "np.add(x, y, out=...)": lambda: lazy.add(first, second, out=lazy.asarray(numpy.empty((6, 4)))),
        "np.arange(4) + 1": lambda: lazy.asarray(numpy.arange(4)) + 1,
    }
    for name, call in left.items():
        before = array.loop_count()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            array.gather(call())
        assert array.loop_count() == before, name


def test_an_error_setting_is_numpys_when_a_call_is_made_by_its_loop(by_loop: None):
    """`np.errstate(divide="raise")` raises NumPy's error at the call, and "ignore" says nothing."""
    plain = numpy.array([1.0, 0.0, -1.0])
    with numpy.errstate(divide="raise"), pytest.raises(FloatingPointError) as theirs:
        1.0 / plain
    with numpy.errstate(divide="raise"), pytest.raises(FloatingPointError) as ours:
        1.0 / lazy.asarray(plain)
    assert str(theirs.value) == str(ours.value)
    with numpy.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert same(numpy.log(plain), array.gather(lazy.log(lazy.asarray(plain)))[0])


def test_a_kernel_put_in_a_ufuncs_table_is_the_loop_called():
    """A loop replaced after the core found its place is the one called: the place is kept, not the function."""
    if not array.core_in_use():
        pytest.skip("calls are made by their loop by the C core only")
    plain = numpy.linspace(-3.0, 3.0, 33)
    array.at_once_below(EVERYTHING)
    array.call_loops(array.BY_LOOP)
    was_enabled = hotkernels.enabled()
    try:
        if was_enabled:
            hotkernels.uninstall()
        before = array.gather(lazy.maximum(lazy.asarray(plain), 0.5))[0]
        hotkernels.install()
        count = array.loop_count()
        after = array.gather(lazy.maximum(lazy.asarray(plain), 0.5))[0]
        assert array.loop_count() == count + 1
        assert same(numpy.maximum(plain, 0.5), after) and same(before, after)
    finally:
        if not was_enabled:
            hotkernels.uninstall()
        elif not hotkernels.enabled():
            hotkernels.install()
        array.call_loops(None)
        array.at_once_below(NOTHING)


def _values(result: Any) -> Iterator[Any]:
    """List the arrays and numbers in a program's result, whatever tuples and lists they are in."""
    if isinstance(result, (tuple, list)):
        for item in result:
            yield from _values(item)
    else:
        yield result


@pytest.mark.parametrize("name", [program.name for program in loops.programs()])
def test_a_loop_program_gives_numpys_results_as_it_is_run_for_speed(name: str):
    """Each program of loops, run as `fusion_time` runs it fused, gives NumPy's result bit for bit."""
    program = corpus.by_name([name])[0]
    if not fuse.enable():
        pytest.skip("the fused kernels are not built")
    try:
        inputs = program.make(corpus.SMALL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = list(_values(program.run(numpy, inputs)))
            got = array.gather(*_values(program.run(lazy, inputs)))
    finally:
        fuse.disable()
    assert len(expected) == len(got)
    for theirs, ours in zip(expected, got):
        assert same(theirs, ours)

