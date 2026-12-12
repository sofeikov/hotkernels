"""Tests of the lazy layer's quick roads for loops on small arrays (docs/lazy-replay-design.md).

Each road makes what NumPy would make by a shorter way, so each is held to
NumPy's result bit for bit, and to its warnings word for word:

- a small call of a ufunc made by the loop NumPy would run for it
  (`array.call_loops`);
- one element read or written, and arithmetic and comparisons on two
  numbers, made by the C core itself, with the numbers handed to the program
  as NumPy's scalars (`array.quick_numbers`);
- a view of a part of an array made directly, a part updated in place by a
  ufunc's loop, and a part assigned to where it already is, left there.

The roads are the C core's, so the tests of them are skipped without it; each
runs once with the package's kernels installed and once without, since
`hotkernels.install()` changes which loop a ufunc's table holds and puts a
road of its own in front of NumPy's call.
"""
from __future__ import annotations

import operator
import warnings
from typing import Any, Callable, Iterator

import numpy
import pytest

import hotkernels
from prototypes.lazy import LazyArray, NotGathered, array, fuse, get_lazy, record_graphs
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
# Length wide enough to enter NumPy's SIMD float32 `exp` loop, and values that trigger its overflow and underflow paths.
SIMD_FLOAT32_LENGTH = 32
FLOAT32_EXP_OVERFLOW, FLOAT32_EXP_UNDERFLOW = 100.0, -100.0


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


def test_simd_float32_exp_flags_are_numpys_when_made_by_loop(by_loop: None):
    """Vectorised float32 `exp` overflow and underflow match NumPy, including glibc's x87-only flags on x86-64."""
    for value, setting in ((FLOAT32_EXP_OVERFLOW, "over"), (FLOAT32_EXP_UNDERFLOW, "under")):
        plain = numpy.full(SIMD_FLOAT32_LENGTH, value, dtype=numpy.float32)
        theirs = outcome(lambda: numpy.exp(plain))
        ours = outcome(lambda: lazy.exp(lazy.asarray(plain)))
        assert agree(theirs, ours), (value, theirs, ours)
        assert theirs[2], f"expected warning for exp({value})"
        with numpy.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as np_err:
            numpy.exp(plain)
        with numpy.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as lz_err:
            lazy.exp(lazy.asarray(plain))
        assert str(np_err.value) == str(lz_err.value)


def test_in_place_part_update_reports_every_floating_point_flag(quick: bool):
    """An in-place row update reports invalid, divide-by-zero, overflow and underflow, and leaves flags clear after."""
    cases = (
        ("invalid", "invalid", numpy.array([[0.0, 1.0], [0.0, 2.0]]), operator.itruediv),
        ("divide", "divide", numpy.array([[0.0, 1.0], [1.0, 2.0]]), operator.itruediv),
        ("over", "over", numpy.array([[1e308, 1.0], [1e308, 2.0]]), operator.imul),
        ("under", "under", numpy.array([[1e-308, 1.0], [1e-308, 2.0]]), operator.imul),
    )
    for name, setting, plain, op in cases:
        np_grid = plain.copy()
        lz_grid = lazy.asarray(plain.copy())

        def run_np(grid: numpy.ndarray = np_grid, apply: Callable = op) -> numpy.ndarray:
            """Apply the in-place row update on NumPy's array."""
            apply(grid[1, :], grid[0, :])
            return grid

        def run_lz(grid: LazyArray = lz_grid, apply: Callable = op) -> LazyArray:
            """Apply the in-place row update on the lazy array."""
            apply(grid[1, :], grid[0, :])
            return grid

        theirs = outcome(run_np)
        ours = outcome(run_lz)
        assert agree(theirs, ours), (name, theirs, ours)
        assert theirs[2], f"expected warning for {name}"
        np_raise = plain.copy()
        lz_raise = lazy.asarray(plain.copy())
        with numpy.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as np_err:
            op(np_raise[1, :], np_raise[0, :])
        with numpy.errstate(**{setting: "raise"}), pytest.raises(FloatingPointError) as lz_err:
            op(lz_raise[1, :], lz_raise[0, :])
        assert str(np_err.value) == str(lz_err.value)
        # Subsequent clean update must not see a stale flag from the failing one.
        clean = lazy.asarray(numpy.ones((2, 4)))
        with numpy.errstate(all="raise"):
            clean[1, :] += clean[0, :]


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


# ---- Single elements and numbers (`array.quick_numbers`). ----

# The numbers an element is combined with and written from: the EDGES as NumPy's float64, as Python's floats, and
# whole numbers, truth values and other types of both, which are NumPy's to make of what it will.
ELEMENT_NUMBERS = tuple(numpy.float64(edge) for edge in EDGES) + (2.5, -0.0, float("inf"), float("nan"), 1e-320, 3, 0, -7,
                                                                  2 ** 60, True, False, numpy.True_, numpy.False_,
                                                                  numpy.float32(1.5), numpy.int64(3), 1j)
# The indices an element of a 4 × 5 array is asked for by: whole numbers from either end, and what is not one element
# or not inside the array.
ELEMENT_INDICES = ((0, 0), (3, 4), (-1, -1), (-4, -5), (2, -3), (4, 0), (0, 5), (-5, 0), (1,), 1, (1, 2, 3), (True, 1),
                   (numpy.int64(1), 2), (slice(None), 1), (1, None))
# The shape of the arrays those indices are for.
ELEMENT_SHAPE = (4, 5)


@pytest.fixture(params=((False, False), (False, True), (True, True)), ids=("plain-held", "plain-bare", "installed-bare"))
def quick(request: pytest.FixtureRequest) -> Iterator[bool]:
    """Have calls made at once, and elements and numbers by the core's own roads.

    Run with the numbers those roads make held in lazy arrays and handed
    over as NumPy's scalars, and with the package's kernels installed.
    Skipped without the C core, which has those roads.

    Yields:
        Whether numbers are handed over as NumPy's scalars.
    """
    if not array.core_in_use():
        pytest.skip("elements and numbers are the C core's only")
    install, bare = request.param
    was_enabled = hotkernels.enabled()
    if install and not was_enabled:
        hotkernels.install()
    array.at_once_below(EVERYTHING)
    array.call_loops(array.BY_LOOP)
    array.quick_numbers(True, bare)
    try:
        yield bare
    finally:
        array.quick_numbers(False)
        array.call_loops(None)
        array.at_once_below(NOTHING)
        if install and not was_enabled:
            hotkernels.uninstall()


def told(call: Callable[[], Any]) -> tuple:
    """Run a call as `outcome` does, and say the result's Python type as well.

    Args:
        call: The call, of no argument.

    Returns:
        (the type of the result once gathered, then what `outcome` gives).
    """
    kinds = []

    def noted() -> Any:
        """Make the call and note the type of what it gave, a lazy result's once gathered."""
        result = call()
        if isinstance(result, array.LazyArray):
            result = array.gather(result)[0]
        kinds.append(type(result))
        return result

    return (kinds, *outcome(noted))


def tell_same(theirs: tuple, ours: tuple) -> bool:
    """Say whether two results of `told` are one: the same Python type, bits, error and warnings."""
    return theirs[0] == ours[0] and agree(theirs[1:], ours[1:])


def element_arrays() -> dict[str, numpy.ndarray]:
    """Make the arrays elements are read from and written to: float64 and bool, whole and as views with steps."""
    rng = numpy.random.default_rng(SEED)
    floats = rng.standard_normal(ELEMENT_SHAPE)
    floats[0, :3] = (numpy.nan, numpy.inf, -0.0)
    wide = rng.standard_normal((ELEMENT_SHAPE[0] * 2, ELEMENT_SHAPE[1] * 2))
    return {"float64": floats, "bool": floats > 0, "a view with steps": wide[::2, ::-2], "transposed": wide[:5, :4].T,
            "int64": numpy.arange(20).reshape(ELEMENT_SHAPE), "float32": floats.astype(numpy.float32)}


def test_an_element_read_is_numpys(quick: bool):
    """`a[i, j]` gives NumPy's scalar or raises NumPy's error, for every array and index."""
    for name, plain in element_arrays().items():
        ours_array = lazy.asarray(plain)
        for index in ELEMENT_INDICES:
            theirs, ours = told(lambda: plain[index]), told(lambda: ours_array[index])
            assert tell_same(theirs, ours), (name, index, theirs, ours)
    line = numpy.linspace(0.0, 1.0, 7)
    for index in (0, 6, -1, -7, 7, -8, (3,), True):
        theirs, ours = told(lambda: line[index]), told(lambda: lazy.asarray(line)[index])
        assert tell_same(theirs, ours), (index, theirs, ours)


def test_arithmetic_on_numbers_is_numpys(quick: bool):
    """Every operator on an element and a number gives NumPy's scalar, its type, its warnings and its errors."""
    operators = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y, "/": lambda x, y: x / y,
                 "<": lambda x, y: x < y, "<=": lambda x, y: x <= y, ">": lambda x, y: x > y, ">=": lambda x, y: x >= y,
                 "==": lambda x, y: x == y, "!=": lambda x, y: x != y, "&": lambda x, y: x & y, "|": lambda x, y: x | y,
                 "^": lambda x, y: x ^ y, "//": lambda x, y: x // y, "%": lambda x, y: x % y}
    for kind in (numpy.float64, numpy.bool_):
        elements = numpy.array([kind(number) for number in ELEMENT_NUMBERS if isinstance(number, (kind, float))][:14])
        held = lazy.asarray(elements)
        for place in range(len(elements)):
            for other in ELEMENT_NUMBERS:
                for sign, operator in operators.items():
                    for swap in (False, True):
                        if swap and isinstance(other, complex) and sign in ("==", "!="):
                            # Python's complex answers these itself for NumPy's float64, which is a `float`, and
                            # not for a lazy array: so it was before these roads, and it is nothing of theirs.
                            continue

                        def call(source: Any) -> Any:
                            """Apply the operator to an element of `source` and the number, in the order `swap` says."""
                            first = source[place]
                            return operator(other, first) if swap else operator(first, other)

                        theirs, ours = told(lambda: call(elements)), told(lambda: call(held))
                        assert tell_same(theirs, ours), (kind, elements[place], other, sign, swap, theirs, ours)


def test_two_elements_combine_as_numpys(quick: bool):
    """An operator on two elements read from arrays gives NumPy's scalar: both operands are the layer's then."""
    plain = numpy.array(EDGES + (2.5, -3.0, 1e-200, 1e200, 4.9e-324))
    held = lazy.asarray(plain)
    flags, held_flags = plain > 0, lazy.asarray(plain > 0)
    arithmetic = (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y, lambda x, y: x < y,
                  lambda x, y: x <= y, lambda x, y: x == y, lambda x, y: x != y, lambda x, y: x > y, lambda x, y: x >= y)
    logic = (lambda x, y: x & y, lambda x, y: x | y, lambda x, y: x ^ y, lambda x, y: x + y, lambda x, y: x == y)
    for first in range(len(plain)):
        for second in range(len(plain)):
            for number, operator in enumerate(arithmetic):
                theirs = told(lambda: operator(plain[first], plain[second]))
                ours = told(lambda: operator(held[first], held[second]))
                assert tell_same(theirs, ours), (plain[first], plain[second], number, theirs, ours)
            for number, operator in enumerate(logic):
                theirs = told(lambda: operator(flags[first], flags[second]))
                ours = told(lambda: operator(held_flags[first], held_flags[second]))
                assert tell_same(theirs, ours), (first, second, number, theirs, ours)


def test_an_element_written_is_numpys(quick: bool):
    """`a[i, j] = v` leaves the array NumPy leaves, or raises NumPy's error, for every array, index and number."""
    for name, plain in element_arrays().items():
        for index in ELEMENT_INDICES:
            for number in ELEMENT_NUMBERS:
                theirs_array = plain.copy()
                ours_array = lazy.asarray(plain.copy())

                def write(target: Any) -> Any:
                    """Write the number at the index and give the array back."""
                    target[index] = number
                    return target

                theirs, ours = told(lambda: write(theirs_array)), told(lambda: write(ours_array))
                assert theirs[2] == ours[2] and theirs[3] == ours[3], (name, index, number, theirs, ours)
                assert same(theirs_array, array.gather(ours_array)[0]), (name, index, number)


def test_an_element_updated_in_place_is_numpys(quick: bool):
    """`a[i, j] += a[i, j - 1]`, `a[i, j] /= 9.0` and `r[p] &= c` leave what NumPy leaves, through views as well."""
    rng = numpy.random.default_rng(SEED)
    plain = rng.standard_normal((6, 7))
    plain[2, 3] = 0.0

    def sweep(np: Any, grid: Any) -> Any:
        """Update a grid an element at a time, as the Gauss-Seidel stencil does, and through a row and a column."""
        marks = np.ones(grid.shape, bool)
        for i in range(1, grid.shape[0] - 1):
            row = grid[i]
            column = grid[:, i]
            for j in range(1, grid.shape[1] - 1):
                grid[i, j] += grid[i, j - 1]
                grid[i, j] /= 9.0
                row[j] -= grid[i - 1, -j] * 2
                column[-1] *= row[j]
                marks[i, j] &= (grid[i, j] <= grid[i - 1, j])
                marks[i, -j] |= marks[i, j] ^ True
                grid[i, j] /= grid[2, 3]
        return grid, marks

    theirs, ours = told(lambda: sweep(numpy, plain.copy())), told(lambda: array.gather(*sweep(lazy, lazy.asarray(plain.copy()))))
    assert theirs[2] == ours[2] and theirs[3] == ours[3]
    for mine, yours in zip(theirs[1], ours[1]):
        assert same(mine, yours)


def test_elements_and_numbers_take_the_cores_own_roads(quick: bool):
    """What the roads are for takes them: the counts go up by what the statements read, wrote and made."""
    grid = lazy.asarray(numpy.arange(12.0).reshape(3, 4) + 1)
    marks = lazy.asarray(numpy.ones((3, 4), bool))
    read, written, made = array.quick_counts()[:3]
    value = grid[1, 2]
    grid[1, 3] = value + grid[0, 0]
    grid[2, 2] /= 4.0
    marks[1, 1] &= grid[0, 1] <= value
    # Handed over as NumPy's scalars, the numbers are added and compared by NumPy with nothing of the layer's called.
    assert array.quick_counts()[:3] == (read + 5, written + 3, made + (0 if quick else 4))
    assert same(array.gather(grid)[0][1:, 2:], numpy.array([[7.0, 8.0], [2.75, 12.0]]))
    assert array.gather(marks)[0].all()
    read, written, made = array.quick_counts()[:3]
    with numpy.errstate(all="ignore"):
        array.gather(grid[1, 2] * 1e308 * 1e308, grid[0, 0] - numpy.float64("inf"), grid[0, 0] * 1e-320)
    assert array.quick_counts()[2] == made


def test_a_number_is_handed_over_as_numpys_scalar_unless_it_must_wait(quick: bool):
    """A known number is NumPy's own scalar; one of a strict array, or made while recording, stays a lazy array."""
    plain = numpy.arange(12.0).reshape(3, 4) + 0.5
    held = lazy.asarray(plain)
    element, total = held[1, 2], held[1, 2] + held[0, 0]
    if quick:
        assert type(element) is numpy.float64 and type(total) is numpy.float64
        assert type(held[1, 2] < held[0, 0]) is numpy.bool_
    else:
        assert isinstance(element, LazyArray) and isinstance(total, LazyArray)
    assert same(plain[1, 2], array.gather(element)[0]) and same(plain[1, 2] + plain[0, 0], array.gather(total)[0])
    strict = get_lazy(strict=True).asarray(plain)
    refusing = strict[1, 2]
    assert isinstance(refusing, LazyArray) and isinstance(refusing * 2.0, LazyArray)
    with pytest.raises(NotGathered):
        float(refusing)
    into = lazy.asarray(plain.copy())
    into[0, 0] = refusing  # An element written from something strict makes the array strict.
    with pytest.raises(NotGathered):
        numpy.asarray(into)
    assert same(plain[1, 2], into.gather()[0, 0])
    with record_graphs() as recording:
        recorded = held[2, 3] * 3.0
        assert isinstance(recorded, LazyArray)
    assert same(plain[2, 3] * 3.0, array.gather(recorded)[0]) and recording is not None


def test_a_number_handed_over_still_joins_a_graph(quick: bool):
    """NumPy's scalar beside a lazy array that waits is an operand of its node like any number of the program's."""
    plain = numpy.linspace(0.0, 1.0, 9)
    small = lazy.asarray(plain)
    scale = small[3] + small[4]
    array.at_once_below(NOTHING)  # Everything waits from here on.
    try:
        waiting = lazy.asarray(plain * 2)
        first, second = scale * waiting, waiting - scale
        assert isinstance(first, LazyArray) and isinstance(second, LazyArray)
        got = array.gather(first, second)
    finally:
        array.at_once_below(EVERYTHING)
    expected = plain[3] + plain[4]
    assert same(expected * (plain * 2), got[0]) and same(plain * 2 - expected, got[1])


# ---- Parts of an array: views, a part assigned to itself, and a part updated in place by its loop. ----

# The indices a part of a 6 × 7 array is asked for by: whole numbers and slices, with steps and from either end,
# and what names no view of that kind or lies outside the array.
PART_INDICES = ((2, slice(1, -1)), (slice(None, 4), 3), (slice(1, None), slice(None, None, 2)), slice(2, None), 3, -1,
                (slice(None, None, -1), 0), (0, slice(5, 1, -2)), (slice(4, 2), slice(None)), (5, slice(-3, None)),
                (slice(None),), (slice(10, 20), 1), (-6, slice(None, -7)), (6, slice(None)), (0, slice(None, None, 0)),
                (Ellipsis, 1), (None, 2), (slice(numpy.int64(1), 3), 2), ([1, 2], slice(None)), (1, 2, slice(None)),
                (True, slice(None)))
# The shape of the arrays those indices are for.
PART_SHAPE = (6, 7)
# What a row is updated by: rows of its length, laid out in every way, and numbers.
UPDATE_NUMBERS = (2.0, -0.5, 3, 0, 1e308, 5e-324, numpy.float64(1.5), numpy.inf, numpy.nan, 2 ** 60, 1j, True)


def part_arrays() -> dict[str, numpy.ndarray]:
    """Make the arrays parts are taken of: float64 and bool, whole, with steps, transposed, read-only, and other types."""
    rng = numpy.random.default_rng(SEED)
    floats = rng.standard_normal(PART_SHAPE)
    wide = rng.standard_normal((PART_SHAPE[0] * 2, PART_SHAPE[1] * 2))
    frozen = floats.copy()
    frozen.flags.writeable = False
    return {"float64": floats, "bool": floats > 0, "with steps": wide[::2, ::-2], "transposed": wide[:7, :6].T,
            "read-only": frozen, "complex128": floats + 1j, "int64": numpy.arange(42).reshape(PART_SHAPE)}


def described(value: Any) -> tuple:
    """Say everything about an array that a view could differ in: type, shape, steps, flags, and whose memory it is."""
    value = numpy.asarray(value)
    flags = value.flags
    return (value.dtype, value.shape, value.strides, flags.c_contiguous, flags.f_contiguous, flags.writeable,
            flags.aligned, flags.owndata, value.base is None, value.tobytes())


def test_a_part_read_is_numpys_view(quick: bool):
    """`a[i, 1:-1]` and its like are NumPy's view, laid out and flagged as NumPy's, or raise NumPy's error."""
    for name, plain in part_arrays().items():
        held = lazy.asarray(plain)
        for index in PART_INDICES:
            theirs, ours = told(lambda: plain[index]), told(lambda: held[index])
            assert tell_same(theirs, ours), (name, index, theirs, ours)
            if theirs[1] is not None and isinstance(theirs[1], numpy.ndarray):
                got = array.gather(held[index])[0]
                assert described(plain[index]) == described(got), (name, index)
                assert numpy.shares_memory(got, plain) == numpy.shares_memory(plain[index], plain), (name, index)
    line = numpy.linspace(0.0, 1.0, 9)
    for index in (slice(2, 7), slice(None, None, -2), slice(8, 2), (slice(1, None),), slice(None, None, 0)):
        theirs, ours = told(lambda: line[index]), told(lambda: lazy.asarray(line)[index])
        assert tell_same(theirs, ours), (index, theirs, ours)


def test_a_view_of_a_view_is_written_through_to_the_array(quick: bool):
    """A part of a part shares the array's memory: what is written through it is in the array, as with NumPy."""
    plain = numpy.arange(42.0).reshape(PART_SHAPE)

    def through(np: Any, grid: Any) -> Any:
        """Write into an array through views of views, and read it through others."""
        row = grid[2, 1:-1]
        inner = row[1:4]
        inner[0] = -1.0
        inner += grid[3, 2:5]
        row[::2] *= 2.0
        column = grid[1:, 3]
        column[1:3] -= row[:2]
        return grid, row + 0.0, column.sum()

    expected = through(numpy, plain.copy())
    got = array.gather(*through(lazy, lazy.asarray(plain.copy())))
    for theirs, ours in zip(expected, got):
        assert same(theirs, ours)


def test_a_part_updated_in_place_is_numpys(quick: bool):
    """`row += other`, `row *= s` and their like leave what NumPy leaves, with its warnings, for every kind of operand."""
    rng = numpy.random.default_rng(SEED)
    for dtype in LOOP_TYPES + (numpy.int64,):
        grid = (rng.standard_normal(PART_SHAPE) * 3).astype(dtype)
        grid[0, :4] = (0.0, numpy.inf, numpy.nan, -0.0) if dtype is not numpy.int64 else (0, 1, 2, 3)
        updates = {"+=": lambda x, y: x.__iadd__(y), "-=": lambda x, y: x.__isub__(y), "*=": lambda x, y: x.__imul__(y),
                   "/=": lambda x, y: x.__itruediv__(y)}
        parts = {"a row": lambda a: a[2, 1:-1], "the whole": lambda a: a, "a column": lambda a: a[1:, 3],
                 "a row backwards": lambda a: a[3, ::-1], "every other": lambda a: a[4, ::2]}
        for part_name, part in parts.items():
            def beside(grid_row: int) -> Callable[[Any], Any]:
                """Give what takes, of an array, an operand of the part's shape: a row's start, or the whole array."""
                return lambda a: a[grid_row, :part(a).size] if part(a).ndim == 1 else a + 0

            operands = {"itself": part, "the first row": beside(0), "a row that may overlap": beside(2),
                        "of float32": lambda a: numpy.asarray(beside(1)(numpy.asarray(a))).astype(numpy.float32)}
            others = [(name, make) for name, make in operands.items()] + [(repr(number), number) for number in UPDATE_NUMBERS]
            for sign, update in updates.items():
                for other_name, other in others:
                    def run(np: Any, target: Any) -> Any:
                        """Update one part of an array by one operand and give the array back."""
                        update(part(target), other(target) if callable(other) else other)
                        return target

                    theirs = told(lambda: run(numpy, grid.copy()))
                    ours = told(lambda: run(lazy, lazy.asarray(grid.copy())))
                    assert tell_same(theirs, ours), (dtype, part_name, sign, other_name, theirs, ours)


def test_an_update_that_raises_is_numpys(quick: bool):
    """Under `np.errstate(divide="raise")` an update in place raises NumPy's error and leaves what NumPy leaves."""
    plain = numpy.array([[1.0, 0.0, -1.0, 4.0], [2.0, 2.0, 0.0, 1.0]])

    def divided(np: Any, grid: Any) -> tuple:
        """Divide one row by another that holds a zero, and say what was raised and what the array then holds."""
        try:
            with numpy.errstate(divide="raise", invalid="raise"):
                grid[1, :] /= grid[0, :]
        except FloatingPointError as error:
            return str(error), grid
        return None, grid

    theirs = divided(numpy, plain.copy())
    ours = divided(lazy, lazy.asarray(plain.copy()))
    assert theirs[0] == ours[0] and theirs[0] is not None
    assert same(theirs[1], array.gather(ours[1])[0])


def test_parts_take_the_cores_own_roads(quick: bool):
    """A view, an update of it, and its assignment to where it is are each made by the core, and counted."""
    grid = lazy.asarray(numpy.arange(42.0).reshape(PART_SHAPE))
    before = array.quick_counts()
    grid[2, 1:-1] += grid[3, 1:-1]
    grid[1:, 0] *= 0.5
    after = array.quick_counts()
    assert [now - then for now, then in zip(after[3:], before[3:])] == [3, 2, 2]
    plain = numpy.arange(42.0).reshape(PART_SHAPE)
    plain[2, 1:-1] += plain[3, 1:-1]
    plain[1:, 0] *= 0.5
    assert same(plain, array.gather(grid)[0])
    before = array.quick_counts()
    grid[2, 1:-1] = grid[3, 1:-1]  # Another part: NumPy's copy.
    grid[1, 2:] += grid[1, :-2]  # The operand overlaps the part: NumPy's update, and the part then left where it is.
    assert array.quick_counts()[4:] == (before[4] + 1, before[5])
    plain[2, 1:-1] = plain[3, 1:-1]
    plain[1, 2:] += plain[1, :-2]
    assert same(plain, array.gather(grid)[0])


def test_a_number_from_a_call_made_at_once_is_numpys_scalar(quick: bool):
    """`x.sum()` is NumPy's float64 when numbers are handed over, and `np.sqrt` of it is NumPy's square root."""
    plain = numpy.linspace(0.5, 3.0, 11)
    held = lazy.asarray(plain)
    total = (held ** 2).sum()
    assert (type(total) is numpy.float64) == quick
    for number in (plain.sum(), numpy.float64(0.0), numpy.float64(-0.0), numpy.float64(2.0), numpy.float64(5e-324),
                   numpy.float64(-1.0), numpy.float64(numpy.inf), numpy.float64(numpy.nan), 2.0, 4, numpy.float32(2.0)):
        theirs, ours = told(lambda: numpy.sqrt(number)), told(lambda: lazy.sqrt(number))
        assert tell_same(theirs, ours), (number, theirs, ours)
    theirs = told(lambda: numpy.sqrt((plain ** 2).sum()))
    ours = told(lambda: lazy.sqrt((held ** 2).sum()))
    assert tell_same(theirs, ours)
    strict = get_lazy(strict=True).asarray(plain)
    assert isinstance(strict.sum(), LazyArray)


# ---- Operators on numbers, on every road: the scalar's own operator, as NumPy's scalars have it. ----

# The operators written between a number of the layer's and a number of the program's.
NUMBER_OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
                    "//": operator.floordiv, "%": operator.mod, "**": operator.pow, "==": operator.eq,
                    "!=": operator.ne, "<": operator.lt, ">=": operator.ge, "&": operator.and_}
# The numbers of the program's on either side: Python's, whole and not, large enough to overflow, and complex.
PROGRAM_NUMBERS = (1e200, -0.5, 0.0, 2, 0, True, 1j, 1e200 + 1j)
# The arrays the layer's numbers are read from, by element type: with a zero to divide by and a number to overflow.
NUMBER_SOURCES = {"float64": numpy.array([1e200, 0.0, -2.0]), "int64": numpy.array([3, 0]),
                  "bool": numpy.array([True, False]), "float32": numpy.array([1.5, 0.0], dtype=numpy.float32),
                  "complex128": numpy.array([1e200 + 1j, 0j])}
# How the layer's number is had: from a lazy array, from a strict one, and while graphs are recorded.
NUMBER_MAKINGS = ("lazy", "strict", "recorded")


@pytest.fixture(params=("graph", "quick", "fused-held", "fused-bare"))
def number_road(request: pytest.FixtureRequest) -> Iterator[str]:
    """Put the layer on one of the roads an operator on numbers can take, for the length of a test.

    "graph" writes every operator as a node, computed at the gather;
    "quick" makes small calls at once, with numbers held in lazy arrays;
    the fused roads are `fuse.enable()`, with numbers held and handed over.
    The quick road is the C core's, and the fused ones need the fused
    kernels built: each is skipped where it is not there.

    Yields:
        The road's name.
    """
    road = request.param
    if road == "quick":
        if not array.core_in_use():
            pytest.skip("elements and numbers are the C core's only")
        array.at_once_below(EVERYTHING)
        array.call_loops(array.BY_LOOP)
        array.quick_numbers(True, False)
    bare = fuse.BARE_NUMBERS
    if road.startswith("fused"):
        fuse.BARE_NUMBERS = road == "fused-bare"
        if not fuse.enable():
            fuse.BARE_NUMBERS = bare
            pytest.skip("the fused kernels are not built")
    try:
        yield road
    finally:
        if road.startswith("fused"):
            fuse.disable()
            fuse.BARE_NUMBERS = bare
        elif road == "quick":
            array.quick_numbers(False)
            array.call_loops(None)
            array.at_once_below(NOTHING)


def operated(source: Any, place: int, other: Any, sign: str, swap: bool, making: str) -> Callable[[], Any]:
    """Make the call of an operator on an element of `source` and a number, as `making` says it is had.

    Args:
        source: The array, NumPy's or the layer's.
        place: The element's index.
        other: The program's number.
        sign: The operator, a key of NUMBER_OPERATORS.
        swap: True to write the program's number on the left.
        making: One of NUMBER_MAKINGS; "recorded" makes the call inside `record_graphs()`.

    Returns:
        A call of no argument, for `told`.
    """
    function = NUMBER_OPERATORS[sign]

    def call() -> Any:
        """Read the element and apply the operator, in the order `swap` says."""
        element = source[place]
        return function(other, element) if swap else function(element, other)

    def recorded() -> Any:
        """Make the call while graphs are recorded."""
        with record_graphs():
            return call()

    return recorded if making == "recorded" and not isinstance(source, numpy.ndarray) else call


def test_an_operator_on_numbers_is_numpys_scalar_operator(number_road: str):
    """An operator between a number of the layer's and one of the program's is NumPy's scalar operator.

    The same type, bits, error and warnings, in NumPy's words: `1e200 ** x`
    warns of "scalar power" and `1 / x` of "scalar divide", which the ufunc
    would call "power" and "divide"; `1j + x` on a float64 is Python's
    complex, as Python's complex answers it before NumPy is asked. On every
    road, for a number of a strict array, and while graphs are recorded.
    """
    strict_lazy = get_lazy(strict=True)
    for making in NUMBER_MAKINGS:
        maker = strict_lazy if making == "strict" else lazy
        for kind, plain in NUMBER_SOURCES.items():
            held = maker.asarray(plain)
            for place in range(len(plain)):
                for other in PROGRAM_NUMBERS:
                    for sign in NUMBER_OPERATORS:
                        for swap in (False, True):
                            if swap and isinstance(other, complex) and sign in ("==", "!=") and kind == "float64":
                                # Python's complex answers `1j == x` itself for NumPy's float64, which is a `float`;
                                # the layer is asked as for `x == 1j` (docs/lazy-design.md, "What differs from NumPy").
                                continue
                            theirs = told(operated(plain, place, other, sign, swap, making))
                            ours = told(operated(held, place, other, sign, swap, making))
                            assert tell_same(theirs, ours), (number_road, making, kind, plain[place], other, sign,
                                                             swap, theirs, ours)


# How many times the C core is taken away and put back before `x[i]` is read: CPython 3.13 gives a class a thousand
# version tags, and the class is given a new one about once each time.
CORE_CHANGES = 1000
# How many times an instruction runs before CPython specialises it, at least.
WARMED = 100


def element_of(x: Any) -> Any:
    """Read the first element of an array: the `x[i]` the interpreter specialises."""
    return x[0]


def test_an_element_read_takes_the_cores_road_after_the_class_changed_often():
    """`x[i]` that ran while the Python method stood is the core's road once the core is back: NumPy's scalar.

    The interpreter calls a Python `__getitem__` from a cache it keeps on
    the class, and a class changed often enough no longer empties it
    (`array._unspecialise`). Issue 427: the read gave a lazy array.
    """
    if not array.core_in_use():
        pytest.skip("the road is the C core's")
    core = array._core
    held = lazy.asarray(numpy.array([1.5, 2.5]))
    for _ in range(CORE_CHANGES):
        array.use_core(None)
        array.use_core(core)
    array.use_core(None)
    for _ in range(WARMED):
        element_of(held)
    array.use_core(core)
    array.at_once_below(EVERYTHING)
    array.quick_numbers(True, True)
    try:
        assert type(element_of(held)) is numpy.float64
    finally:
        array.quick_numbers(False)
        array.at_once_below(NOTHING)


def test_two_numbers_of_the_layer_combine_as_numpys_scalars(number_road: str):
    """An operator on two numbers of the layer's, read or computed, is NumPy's scalar operator too."""
    plain = numpy.array([1e200, 0.0, -2.0, numpy.inf])
    held = lazy.asarray(plain)
    for first in range(len(plain)):
        for second in range(len(plain)):
            for sign, function in NUMBER_OPERATORS.items():
                if sign == "&":
                    continue
                theirs = told(lambda: function(plain[first] * 2.0, plain[second]))
                ours = told(lambda: function(held[first] * 2.0, held[second]))
                assert tell_same(theirs, ours), (number_road, plain[first], plain[second], sign, theirs, ours)


def test_an_operator_on_a_number_without_dimensions_or_an_array_stays_the_ufuncs(number_road: str):
    """An array without dimensions is no number: `1e200 ** a` warns as NumPy's ufunc does, of "power"."""
    for plain in (numpy.array(1e200), numpy.array([1e200, 0.0])):
        held = lazy.asarray(plain)
        for function in (lambda a: 1e200 ** a, lambda a: a * 1e200, lambda a: 1 / (a * 0.0), lambda a: 1j + a):
            theirs, ours = told(lambda: function(plain)), told(lambda: function(held))
            assert tell_same(theirs, ours), (number_road, plain, theirs, ours)


def test_a_complex_compared_with_a_float64_number_is_numpys_bool(number_road: str):
    """`1j == x` is Python's bool in NumPy and NumPy's in the layer, of the same value.

    Python's complex answers the comparison itself for NumPy's float64,
    which is a `float`, and for a lazy array asks it, which is then asked as
    for `x == 1j`. Listed in docs/lazy-design.md under "What differs from NumPy".
    """
    plain = numpy.array([1e200, 0.0])
    held = lazy.asarray(plain)
    for place in range(len(plain)):
        element = held[place]
        # A number handed over is NumPy's float64, which Python's complex answers for, as it does in NumPy.
        kind = numpy.bool_ if isinstance(element, LazyArray) else bool
        for function in (operator.eq, operator.ne):
            theirs = function(1j, plain[place])
            ours = function(1j, element)
            ours = array.gather(ours)[0] if isinstance(ours, LazyArray) else ours
            assert type(theirs) is bool and type(ours) is kind and theirs == ours


def test_a_python_complex_with_a_float64_number_is_pythons_complex(number_road: str):
    """`1j + x` on a float64 number is Python's complex, and combines with an array as a number of the program's.

    Python's complex answers it before NumPy is asked, so it is no array a
    lazy one could stand for: the layer makes the call on the line, and
    `(1j + x) * z` of a complex64 `z` is complex64, as NumPy has it.
    """
    plain = numpy.array([2.5, -3.0])  # Not zero: `1j / 0.0` is Python's ZeroDivisionError, which the test above holds.
    held = lazy.asarray(plain)
    wide = numpy.arange(4, dtype=numpy.complex64)
    for place in range(len(plain)):
        for function in (operator.add, operator.sub, operator.mul, operator.truediv, operator.pow):
            theirs, ours = told(lambda: function(1j, plain[place])), told(lambda: function(1j, held[place]))
            assert tell_same(theirs, ours) and theirs[0] == [complex], (number_road, plain[place], function, ours)
            theirs = told(lambda: function(1j, plain[place]) * wide)
            ours = told(lambda: function(1j, held[place]) * lazy.asarray(wide))
            assert tell_same(theirs, ours), (number_road, plain[place], function, theirs, ours)


# ---- Bare small arrays (`array.bare_arrays`). ----

# Element limit used by the bare-array tests: small arrays stay under it, large arrays exceed it.
BARE_LIMIT = 128
# Shape of a small array (below BARE_LIMIT) and a large array (at or above BARE_LIMIT).
BARE_SMALL_SHAPE = (8,)
BARE_LARGE_SHAPE = (32, 8)
# Number of random seeds tested with mixed bare small and large pending arrays.
BARE_FUZZ_SEEDS = 20


@pytest.fixture
def bare_small() -> Iterator[None]:
    """Turn on `at_once_below(BARE_LIMIT)` and `bare_arrays(True)` for one test, then restore both."""
    if not array.core_in_use():
        pytest.skip("bare small arrays require the C core")
    array.at_once_below(BARE_LIMIT)
    array.bare_arrays(True)
    try:
        yield
    finally:
        array.bare_arrays(False)
        array.at_once_below(NOTHING)


def test_bare_small_arrays_hand_over_plain_ndarrays_and_keep_large_arrays_lazy(bare_small: None):
    """Fresh arrays below the limit are plain `ndarray`s; large arrays and small-to-large results stay lazy."""
    small = lazy.zeros(BARE_SMALL_SHAPE)
    large = lazy.ones(BARE_LARGE_SHAPE)
    assert type(small) is numpy.ndarray
    assert isinstance(large, LazyArray)
    # Stand-in calls on small bare arrays return plain `ndarray`s or scalars directly.
    prod = lazy.dot(small, small)
    assert type(prod) is numpy.float64
    clipped = lazy.clip(small, -1.0, 1.0, out=small)
    assert clipped is small and type(clipped) is numpy.ndarray
    probs = numpy.full(BARE_SMALL_SHAPE, 1.0 / BARE_SMALL_SHAPE[0])
    chosen = lazy.random.choice(range(BARE_SMALL_SHAPE[0]), p=probs.ravel())
    assert isinstance(chosen, (int, numpy.integer))
    # Small-to-large growth through the stand-in wraps the large result as a LazyArray.
    col = lazy.ones((BARE_LIMIT - 1, 1))
    row = lazy.ones((1, 2))
    assert type(col) is numpy.ndarray and type(row) is numpy.ndarray
    grown = lazy.add(col, row)
    assert isinstance(grown, LazyArray) and same(numpy.full((BARE_LIMIT - 1, 2), 2.0), grown.gather())
    outer = lazy.outer(lazy.arange(16, dtype=numpy.float64), lazy.arange(16, dtype=numpy.float64))
    assert isinstance(outer, LazyArray) and outer.size >= BARE_LIMIT
    # A small fresh result computed from a large array (e.g. a reduction) is handed over bare.
    reduced = large.sum(axis=0)
    assert type(reduced) is numpy.ndarray and same(numpy.full(BARE_SMALL_SHAPE, float(BARE_LARGE_SHAPE[0])), reduced)


def test_bare_small_arrays_keep_views_of_large_lazy_arrays_lazy(bare_small: None):
    """A small slice of a large `LazyArray` remains lazy so it never exposes the large array's memory."""
    large = lazy.zeros(BARE_LARGE_SHAPE)
    row = large[0]
    assert isinstance(large, LazyArray) and isinstance(row, LazyArray)
    # A deferred write into `large` must still be visible through `row` and never corrupt pending reads.
    pending = large * 2.0 + 1.0
    row += 5.0
    expected_pending = numpy.ones(BARE_LARGE_SHAPE)
    expected_large = numpy.zeros(BARE_LARGE_SHAPE)
    expected_large[0] += 5.0
    assert same(expected_pending, pending.gather())
    assert same(expected_large, large.gather())
    assert same(expected_large[0], row.gather())


def test_bare_small_arrays_stay_lazy_when_strict_or_recorded(bare_small: None):
    """Strict stand-ins and active graph recordings never hand out bare small arrays."""
    strict_np = get_lazy(strict=True)
    strict_small = strict_np.zeros(BARE_SMALL_SHAPE)
    assert isinstance(strict_small, LazyArray)
    with pytest.raises(NotGathered):
        float(strict_small[0])
    with record_graphs() as recording:
        recorded = lazy.zeros(BARE_SMALL_SHAPE)
        summed = recorded + 1.0
    assert isinstance(recorded, LazyArray) and isinstance(summed, LazyArray)
    assert recording.report() is not None
    assert same(numpy.ones(BARE_SMALL_SHAPE), summed.gather())


def test_bare_small_array_mutated_after_entering_pending_graph_keeps_snapshot(bare_small: None):
    """Mutating a bare small `ndarray` after a pending large op reads it cannot corrupt the pending result."""
    for use_c_core in (True, False):
        core = array._core
        if not use_c_core:
            # Exercise the Python defer path while keeping `_bare_arrays` and `_at_once_limit` active.
            array._core = None
        try:
            # 1. Elementwise op reading a bare small array.
            bias = lazy.zeros(BARE_SMALL_SHAPE)
            assert type(bias) is numpy.ndarray
            large = lazy.ones(BARE_LARGE_SHAPE)
            y = large + bias
            bias += 7.0
            assert same(numpy.ones(BARE_LARGE_SHAPE), y.gather())

            # 2. Deferred in-place write reading a bare small array.
            step = lazy.ones(BARE_SMALL_SHAPE)
            acc = lazy.zeros(BARE_LARGE_SHAPE) + 1.0
            acc += step
            step *= 10.0
            assert same(numpy.full(BARE_LARGE_SHAPE, 2.0), acc.gather())

            # 3. Deferred fancy indexing and assignment with a bare small index array.
            idx = lazy.arange(4)
            assert type(idx) is numpy.ndarray
            src = lazy.arange(BARE_LARGE_SHAPE[0] * BARE_LARGE_SHAPE[1], dtype=numpy.float64).reshape(BARE_LARGE_SHAPE)
            pending_src = src + 1.0
            selected = pending_src[idx, :]
            pending_dst = src * 2.0
            pending_dst[idx] = -1.0
            idx += 5
            expected_base = numpy.arange(BARE_LARGE_SHAPE[0] * BARE_LARGE_SHAPE[1], dtype=numpy.float64).reshape(BARE_LARGE_SHAPE)
            assert same((expected_base + 1.0)[numpy.arange(4), :], selected.gather())
            expected_dst = expected_base * 2.0
            expected_dst[numpy.arange(4)] = -1.0
            assert same(expected_dst, pending_dst.gather())
        finally:
            array._core = core


def test_bare_small_arrays_preserve_errstate_and_random_programs(bare_small: None):
    """Warnings, errors and randomized mixed small/large programs match NumPy bit-for-bit with bare small arrays."""
    zeros = lazy.zeros(BARE_SMALL_SHAPE)
    ones = lazy.ones(BARE_SMALL_SHAPE)
    assert type(zeros) is numpy.ndarray and type(ones) is numpy.ndarray
    ours = outcome(lambda: lazy.divide(ones, zeros))
    theirs = outcome(lambda: numpy.divide(numpy.ones(BARE_SMALL_SHAPE), numpy.zeros(BARE_SMALL_SHAPE)))
    assert same(theirs[0], ours[0]) and ours[1:] == theirs[1:]
    with numpy.errstate(divide="raise"):
        with pytest.raises(FloatingPointError):
            lazy.divide(ones, zeros)

    from tests.test_lazy_at_once import library_program, random_program
    for seed in range(BARE_FUZZ_SEEDS):
        with numpy.errstate(all="ignore"):
            expected_lib = library_program(numpy, seed)
            got_lib = array.gather(*library_program(lazy, seed))
            expected_rnd = random_program(numpy, seed)
            got_rnd = array.gather(*random_program(lazy, seed))
        for theirs, ours in zip(expected_lib, got_lib):
            assert same(theirs, ours), ("library", seed)
        for theirs, ours in zip(expected_rnd, got_rnd):
            assert same(theirs, ours), ("random", seed)


# ---- Temporary-array elision for small compound expressions (issue 403). ----

# Element count below NumPy's 256 KiB elision threshold (NPY_MIN_ELIDE_BYTES) and below the ufunc lane's 16,384-element
# limit: 4,096 float64 elements occupy 32 KiB, large enough to dominate tracemalloc peak memory cleanly.
ELIDE_TEST_LENGTH = 4_096
# Byte size of one ELIDE_TEST_LENGTH float64 array, and the peak ceiling that proves at most one array was allocated.
ELIDE_ARRAY_BYTES = ELIDE_TEST_LENGTH * numpy.dtype(numpy.float64).itemsize
ELIDE_PEAK_CEILING = int(ELIDE_ARRAY_BYTES * 1.5)
# Small element count used for adversarial correctness and errstate tests.
ELIDE_SMALL_LENGTH = 32


def test_small_temporary_elision_reuses_buffer_under_install():
    """Compound small-array statements under `hotkernels.install()` allocate one array and match NumPy bit for bit."""
    import tracemalloc

    a = numpy.linspace(1.0, 2.0, ELIDE_TEST_LENGTH, dtype=numpy.float64)
    b = numpy.linspace(0.5, 1.5, ELIDE_TEST_LENGTH, dtype=numpy.float64)
    expressions: tuple[tuple[str, Callable[[], numpy.ndarray]], ...] = (
        ("(a + b) * a - b", lambda: (a + b) * a - b),
        ("7-way sum", lambda: a + b + a + b + a + b + a),
        ("(a + b) ** 2", lambda: (a + b) ** 2),
        ("(a + b) ** 0.5", lambda: (a + b) ** 0.5),
        ("(a + b) ** 3.0", lambda: (a + b) ** 3.0),
        ("2.0 * (a + b)", lambda: 2.0 * (a + b)),
        ("a - (b * a)", lambda: a - (b * a)),
        ("-(a + b)", lambda: -(a + b)),
        ("abs(a + b)", lambda: abs(a + b)),
        ("np.sqrt(a + b)", lambda: numpy.sqrt(a + b)),
    )
    was_enabled = hotkernels.enabled()
    if was_enabled:
        hotkernels.uninstall()
    try:
        expected_results = [(label, call()) for label, call in expressions]
        hotkernels.install()
        for (label, call), (_, expected) in zip(expressions, expected_results):
            # Warm once so any ufunc-lane entry is resolved before measuring peak allocations.
            first = call()
            assert same(expected, first), label
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                got = call()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert same(expected, got), label
            assert peak < ELIDE_PEAK_CEILING, (label, peak, ELIDE_PEAK_CEILING)
    finally:
        if was_enabled and not hotkernels.enabled():
            hotkernels.install()
        elif not was_enabled and hotkernels.enabled():
            hotkernels.uninstall()


def test_small_temporary_elision_reuses_buffer_in_core(by_loop: None):
    """Compound small-array `LazyArray` expressions elide intermediate arrays and match NumPy bit for bit."""
    core = array._core
    assert core is not None
    a_np = numpy.linspace(1.0, 2.0, ELIDE_SMALL_LENGTH, dtype=numpy.float64)
    b_np = numpy.linspace(0.5, 1.5, ELIDE_SMALL_LENGTH, dtype=numpy.float64)
    a = lazy.asarray(a_np)
    b = lazy.asarray(b_np)
    z1_np = a_np + 1j * b_np
    z2_np = b_np - 1j * a_np
    z1 = lazy.asarray(z1_np)
    z2 = lazy.asarray(z2_np)

    # Trigger one-time calibration before checking exact elision counts.
    _ = (a + b) * a - b

    cases: tuple[tuple[str, int, Callable[[], Any], numpy.ndarray], ...] = (
        ("(a + b) * a - b", 2, lambda: (a + b) * a - b, (a_np + b_np) * a_np - b_np),
        ("7-way sum", 5, lambda: a + b + a + b + a + b + a, a_np + b_np + a_np + b_np + a_np + b_np + a_np),
        ("(a + b) ** 2", 1, lambda: (a + b) ** 2, (a_np + b_np) ** 2),
        ("2.0 * (a + b)", 1, lambda: 2.0 * (a + b), 2.0 * (a_np + b_np)),
        ("a - (b * a)", 1, lambda: a - (b * a), a_np - (b_np * a_np)),
        ("-(a + b)", 1, lambda: -(a + b), -(a_np + b_np)),
        ("complex (z1 + z2) * z1", 1, lambda: (z1 + z2) * z1, (z1_np + z2_np) * z1_np),
    )
    for label, expected_elides, call, expected in cases:
        before = core.elide_count()
        got = call()
        after = core.elide_count()
        assert after - before == expected_elides, (label, after - before, expected_elides)
        assert same(expected, got.gather() if isinstance(got, LazyArray) else got), label


def test_small_temporary_elision_never_mutates_live_or_aliased_arrays(by_loop: None):
    """Object arrays, C callers, views, read-only arrays, type changes and errstate are never corrupted by elision."""
    import ctypes

    a_np = numpy.linspace(1.0, 4.0, ELIDE_SMALL_LENGTH, dtype=numpy.float64)
    b_np = numpy.linspace(0.5, 2.0, ELIDE_SMALL_LENGTH, dtype=numpy.float64)

    # 1. Object array whose element has refcount 1 (NumPy's OBJECT loop passes it with refcnt == 1).
    for as_lazy in (False, True):
        x = lazy.asarray(a_np) if as_lazy else a_np
        y = lazy.asarray(b_np) if as_lazy else b_np
        obj = numpy.empty(1, dtype=object)
        tmp = x + y
        obj[0] = tmp
        del tmp
        orig = numpy.array(obj[0]).copy()
        for op in (lambda o: o + 1.0, lambda o: o * 2.0, lambda o: -o, lambda o: o ** 2):
            res = op(obj)
            assert res[0] is not obj[0], ("object array aliased", as_lazy)
            assert same(orig, numpy.array(obj[0])), ("object array mutated", as_lazy)

    # 2. Direct C-API `PyNumber_Add` caller with a refcount-1 operand must never overwrite it.
    py_number_add = ctypes.pythonapi.PyNumber_Add
    py_number_add.argtypes = [ctypes.py_object, ctypes.py_object]
    py_number_add.restype = ctypes.py_object
    for as_lazy in (False, True):
        x = lazy.asarray(a_np) if as_lazy else a_np
        y = lazy.asarray(b_np) if as_lazy else b_np
        # Pass a temporary refcount-1 array directly from C via a tiny helper without keeping it on Python's stack.
        t = py_number_add(x, y)
        orig = numpy.array(t).copy()
        u = py_number_add(t, 1.0)
        assert u is not t and same(orig, numpy.array(t)) and same(orig + 1.0, numpy.array(u))

    # 3. Temporary views (`refcnt == 1`, `owndata == False`) must never mutate their base array.
    base_np = numpy.arange(ELIDE_SMALL_LENGTH * 2, dtype=numpy.float64)
    base_copy = base_np.copy()
    _ = base_np[:ELIDE_SMALL_LENGTH] + 10.0
    _ = base_np[::2] * 3.0
    assert same(base_copy, base_np)
    base_lz = lazy.asarray(base_np.copy())
    _ = base_lz[:ELIDE_SMALL_LENGTH] + 10.0
    assert same(base_copy, base_lz.gather())

    # 4. Read-only array and dtype/shape-changing compound operations stay exact.
    ro = a_np.copy()
    ro.flags.writeable = False
    assert same(a_np + 1.0, ro + 1.0)
    assert same((a_np + b_np) > 2.5, (lazy.asarray(a_np) + lazy.asarray(b_np)) > 2.5)
    matrix = numpy.ones((4, ELIDE_SMALL_LENGTH), dtype=numpy.float64)
    assert same((a_np + b_np) + matrix, (lazy.asarray(a_np) + lazy.asarray(b_np)) + lazy.asarray(matrix))

    # 5. Floating-point warnings and errors under `np.errstate` match NumPy when elision triggers.
    zeros_np = numpy.zeros(ELIDE_SMALL_LENGTH, dtype=numpy.float64)
    huge_np = numpy.full(ELIDE_SMALL_LENGTH, 1e308, dtype=numpy.float64)
    for err_fn_np, err_fn_lz in (
        (lambda: (a_np + b_np) / zeros_np, lambda: (lazy.asarray(a_np) + lazy.asarray(b_np)) / lazy.asarray(zeros_np)),
        (lambda: (huge_np + 0.0) * 10.0, lambda: (lazy.asarray(huge_np) + 0.0) * 10.0),
    ):
        with numpy.errstate(all="warn"):
            theirs = outcome(err_fn_np)
            ours = outcome(err_fn_lz)
        assert same(theirs[0], ours[0]) and ours[1:] == theirs[1:], (theirs, ours)
        with numpy.errstate(all="raise"):
            with pytest.raises(FloatingPointError):
                err_fn_np()
            with pytest.raises(FloatingPointError):
                err_fn_lz()

    # 6. Live local variables inside a function (`LOAD_FAST_BORROW` on CPython 3.14 passes them with refcnt == 1)
    # must never be overwritten by subsequent arithmetic, both for plain arrays under install() and LazyArrays.
    def _local_plain(src: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Run arithmetic on a refcount-1 local ndarray and return it alongside the derived results."""
        local = src.copy()
        scaled = local * 2.0
        shifted = local + 1.0
        return local, scaled, shifted

    def _local_lazy(src: LazyArray) -> tuple[LazyArray, LazyArray, LazyArray]:
        """Run arithmetic on a refcount-1 local LazyArray and return it alongside the derived results."""
        local = src + 0.0
        scaled = local * 2.0
        shifted = local + 1.0
        return local, scaled, shifted

    was_enabled = hotkernels.enabled()
    if not was_enabled:
        hotkernels.install()
    try:
        loc_np, sc_np, sh_np = _local_plain(a_np)
        assert loc_np is not sc_np and loc_np is not sh_np
        assert same(a_np, loc_np) and same(a_np * 2.0, sc_np) and same(a_np + 1.0, sh_np)
    finally:
        if not was_enabled:
            hotkernels.uninstall()

    loc_lz, sc_lz, sh_lz = _local_lazy(lazy.asarray(a_np))
    assert loc_lz is not sc_lz and loc_lz is not sh_lz
    assert same(a_np, loc_lz.gather()) and same(a_np * 2.0, sc_lz.gather()) and same(a_np + 1.0, sh_lz.gather())


# NumPy scalar values tested on the left of a `LazyArray` (issue 404).
LEFT_SCALARS = (
    numpy.float64(2.5),
    numpy.float64(0.0),
    numpy.float64(-0.0),
    numpy.float64(numpy.nan),
    numpy.float64(numpy.inf),
    numpy.float64(1e308),
    numpy.float64(1e-308),
    numpy.bool_(True),
    numpy.bool_(False),
    numpy.float32(1.5),
    numpy.int32(3),
    numpy.int64(-2),
    numpy.uint8(5),
    numpy.complex128(1.5 - 2.0j),
)
# Operators routed through NumPy scalar type slots (`tp_as_number` and `tp_richcompare`).
LEFT_SCALAR_OPERATORS: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
}
# Matrix shape large enough to stay a `LazyArray` under `BARE_ARRAYS`, and row width sliced from it.
LEFT_SCALAR_MATRIX_SHAPE = (200, 200)
LEFT_SCALAR_ROW_WIDTH = 38


def _gather_if_lazy(value: Any) -> Any:
    """Gather a `LazyArray` result, leaving plain `ndarray`s and scalars as they are.

    Args:
        value: A `LazyArray`, `ndarray`, or scalar returned by an operator.

    Returns:
        The concrete NumPy value.
    """
    return value.gather() if isinstance(value, LazyArray) else value


def _scalar_left_call(op: Callable[[Any, Any], Any], scalar: Any, target: Any) -> tuple[Any, list[tuple[type, str]], type | None]:
    """Run `op(scalar, target)` under `all="warn"` and return its concrete result, warnings, and error type.

    Args:
        op: Binary operator from `LEFT_SCALAR_OPERATORS`.
        scalar: NumPy scalar placed on the left.
        target: NumPy array or `LazyArray` placed on the right.

    Returns:
        `(value, warnings, error_type)` where `value` is gathered when lazy and None on error.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with numpy.errstate(all="warn"):
            try:
                value = _gather_if_lazy(op(scalar, target))
            except Exception as error:
                return None, [(w.category, str(w.message)) for w in caught], type(error)
    return value, [(w.category, str(w.message)) for w in caught], None


def test_numpy_scalar_on_left_of_lazy_array_matches_numpy():
    """A NumPy scalar on the left of a `LazyArray` matches NumPy across operators, dtypes, views, large, strict, and recorded."""
    if not array.core_in_use():
        pytest.skip("scalar slot hooks are the C core's")
    if not fuse.enable():
        pytest.skip("fusion kernels not built")
    try:
        rng = numpy.random.default_rng(SEED)
        large_f64 = rng.uniform(-3.0, 3.0, size=LEFT_SCALAR_MATRIX_SHAPE)
        large_f64[1, 0] = 0.0
        large_f64[1, 1] = numpy.nan
        large_f64[1, 2] = numpy.inf
        large_bool = large_f64 > 0.0
        large_i64 = rng.integers(-4, 5, size=LEFT_SCALAR_MATRIX_SHAPE, dtype=numpy.int64)
        large_f32 = large_f64.astype(numpy.float32)

        lazy_f64 = lazy.asarray(large_f64)
        lazy_bool = lazy.asarray(large_bool)
        lazy_i64 = lazy.asarray(large_i64)
        lazy_f32 = lazy.asarray(large_f32)
        strict_f64 = get_lazy(strict=True).asarray(large_f64[1, :LEFT_SCALAR_ROW_WIDTH])

        cases = (
            ("row_f64", large_f64[1, :LEFT_SCALAR_ROW_WIDTH], lazy_f64[1, :LEFT_SCALAR_ROW_WIDTH]),
            ("col_f64", large_f64[:LEFT_SCALAR_ROW_WIDTH, 1], lazy_f64[:LEFT_SCALAR_ROW_WIDTH, 1]),
            ("row_bool", large_bool[1, :LEFT_SCALAR_ROW_WIDTH], lazy_bool[1, :LEFT_SCALAR_ROW_WIDTH]),
            ("row_i64", large_i64[1, :LEFT_SCALAR_ROW_WIDTH], lazy_i64[1, :LEFT_SCALAR_ROW_WIDTH]),
            ("row_f32", large_f32[1, :LEFT_SCALAR_ROW_WIDTH], lazy_f32[1, :LEFT_SCALAR_ROW_WIDTH]),
            ("strict_row", large_f64[1, :LEFT_SCALAR_ROW_WIDTH], strict_f64),
            ("large_f64", large_f64, lazy_f64),
            ("pending_f64", large_f64 + 1.0, lazy_f64 + 1.0),
        )
        for label, plain, held in cases:
            assert isinstance(held, LazyArray), label
            for scalar in LEFT_SCALARS:
                for sign, op in LEFT_SCALAR_OPERATORS.items():
                    theirs = _scalar_left_call(op, scalar, plain)
                    ours = _scalar_left_call(op, scalar, held)
                    assert ours[2] == theirs[2], (label, type(scalar).__name__, scalar, sign, theirs, ours)
                    if theirs[2] is None:
                        assert same(theirs[0], ours[0]), (label, type(scalar).__name__, scalar, sign)
                        assert ours[1] == theirs[1], (label, type(scalar).__name__, scalar, sign, theirs[1], ours[1])

        # Non-numeric `LazyArray`s (`str` and structured `void`) fall back to NumPy's `==` / `!=` semantics.
        str_arr = numpy.tile(numpy.array(["a", "b"]), 20_000)
        void_arr = numpy.zeros(40_000, dtype=[("a", "f8")])
        held_str = lazy.asarray(str_arr)
        held_void = lazy.asarray(void_arr)
        assert isinstance(held_str, LazyArray) and isinstance(held_void, LazyArray)
        for scalar in (numpy.float64(2.0), numpy.bool_(True)):
            for sign in ("==", "!=", "<"):
                op = LEFT_SCALAR_OPERATORS[sign]
                theirs = _scalar_left_call(op, scalar, str_arr)
                ours = _scalar_left_call(op, scalar, held_str)
                assert ours[2] == theirs[2], ("str", scalar, sign, theirs, ours)
                if theirs[2] is None:
                    assert same(theirs[0], ours[0]), ("str", scalar, sign)
                ours_void = _scalar_left_call(op, scalar, held_void)
                assert ours_void[2] is not None and issubclass(ours_void[2], TypeError), ("void", scalar, sign, ours_void)

        # `errstate(all="raise")` raises NumPy's FloatingPointError on scalar-left division by zero.
        with numpy.errstate(divide="raise"):
            with pytest.raises(FloatingPointError):
                numpy.float64(1.0) / lazy_f64[1, :LEFT_SCALAR_ROW_WIDTH]

        # Active recordings still capture every scalar-left operation identically.
        with record_graphs() as recording:
            recorded_out = numpy.float64(2.5) * lazy_f64 + numpy.float64(1.0)
        assert recording.report() is not None
        assert same(numpy.float64(2.5) * large_f64 + numpy.float64(1.0), recorded_out.gather())
    finally:
        fuse.disable()


def test_numpy_scalar_on_left_bypasses_array_ufunc_and_restores_cleanly(monkeypatch: pytest.MonkeyPatch):
    """Scalar-left operations bypass `__array_ufunc__`, ignore subclasses, and restore scalar slots on disable."""
    if not array.core_in_use():
        pytest.skip("scalar slot hooks are the C core's")
    if not fuse.enable():
        pytest.skip("fusion kernels not built")
    try:
        large_f64 = numpy.arange(40_000, dtype=numpy.float64).reshape(200, 200)
        large_bool = large_f64 > 100.0
        lazy_f64 = lazy.asarray(large_f64)
        lazy_bool = lazy.asarray(large_bool)
        row_f64 = lazy_f64[1, :LEFT_SCALAR_ROW_WIDTH]
        row_bool = lazy_bool[1, :LEFT_SCALAR_ROW_WIDTH]
        assert isinstance(row_f64, LazyArray) and isinstance(row_bool, LazyArray)

        def forbidden_ufunc(self: Any, *args: Any, **kwargs: Any) -> Any:
            """Fail if NumPy's `__array_ufunc__` detour is taken for a hooked scalar-left operator."""
            raise AssertionError(f"unexpected __array_ufunc__ call: {args}")

        monkeypatch.setattr(LazyArray, "__array_ufunc__", forbidden_ufunc)
        s = numpy.float64(2.5)
        b = numpy.bool_(True)
        # Small views of large lazy arrays and deferred large lazy arrays must all bypass `__array_ufunc__`.
        assert same(s * large_f64[1, :LEFT_SCALAR_ROW_WIDTH], _gather_if_lazy(s * row_f64))
        assert same(s - large_f64[1, :LEFT_SCALAR_ROW_WIDTH], _gather_if_lazy(s - row_f64))
        assert same(s < large_f64[1, :LEFT_SCALAR_ROW_WIDTH], _gather_if_lazy(s < row_f64))
        assert same(b & large_bool[1, :LEFT_SCALAR_ROW_WIDTH], _gather_if_lazy(b & row_bool))
        deferred_prod = s * lazy_f64
        deferred_cmp = s < lazy_f64
        assert isinstance(deferred_prod, LazyArray) and isinstance(deferred_cmp, LazyArray)
        assert same(s * large_f64, deferred_prod.gather())
        assert same(s < large_f64, deferred_cmp.gather())

        # Three-argument `pow` falls back cleanly to NumPy's `TypeError`.
        with pytest.raises(TypeError):
            pow(s, row_f64, 3)

        # A subclass of `np.float64` keeps its own operator untouched.
        class TaggedFloat(numpy.float64):
            """A float64 subclass whose multiplication returns a sentinel."""

            def __mul__(self, other: Any) -> str:
                """Return a tag proving the subclass operator was not bypassed."""
                return "tagged"

        assert TaggedFloat(2.5) * row_f64 == "tagged"
    finally:
        fuse.disable()

    # Toggling the core off and on restores NumPy's original scalar slots cleanly.
    core = array._core
    array.use_core(None)
    try:
        assert numpy.float64(2.0) * numpy.float64(3.0) == numpy.float64(6.0)
        assert (numpy.float64(2.0) < numpy.float64(3.0)) is numpy.bool_(True)
    finally:
        array.use_core(core)
    assert numpy.float64(2.0) * numpy.float64(3.0) == numpy.float64(6.0)

