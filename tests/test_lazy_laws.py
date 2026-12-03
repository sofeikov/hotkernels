"""Tests of the laws of fusion, prototypes/lazy/laws.py: every record held to NumPy the same way.

A record of the registry is an equation between what a program writes and
what the layer computes for it. These tests hold each one, by its kind:

- A reading or a matching law: its two sides have the same bits in plain
  NumPy; on lazy arrays they are read as one pattern; and the layer computes
  the left side with kernels, to NumPy's bits.
- A fusion law: each of its programs has NumPy's bits through the layer, the
  ones it fuses are fused, and the ones in which its condition fails are not.
- A rejected equation, and a law on an architecture it does not hold on: its
  two sides still differ on its counterexample, and the layer gives the left
  side's bits there.
- A candidate, a law that is true and not applied: its two sides have the
  same bits in plain NumPy, and where its warnings are not NumPy's, the
  operands that show it still do. The one that is built is run with its
  switch off and on: NumPy's bits both ways, and applied only when on.

The operands are the judge's value classes at every length to 65, every
tuple of the special values, and every number at the values where an
operation's result changes in kind. Run with
`uv run --group dev pytest tests/test_lazy_laws.py`; the design is
docs/lazy-laws-design.md.

As in test_lazy_fusion.py, no lazy expression is written inside an `assert`:
pytest keeps every value of an asserted expression, and the layer does not
compute past a value something holds.
"""
from __future__ import annotations

import itertools
import subprocess
import warnings
from typing import Any, Callable, Iterator

import numpy
import pytest

from judge import cases
from prototypes.lazy import LazyArray, array, evaluate, fuse, get_lazy, laws
from prototypes.lazy.programs import candidates, corpus

# Seed of every random array in these tests.
SEED = 0
# The judge's name for float64, and its value classes for it.
FLOAT64 = "f64"
CLASSES = [name for group in cases.classes(FLOAT64) for name in group]
# The longest array an equation is tried at in plain NumPy, as the judge tries a kernel at every length to it.
# The equations are element by element, so the lengths are not for the arithmetic: NumPy's loops take their
# operands one way in blocks and another in the elements left over, and a law has to be true of both.
LONGEST = 65
# The lengths at which the layer's own computation of an equation is tried: either side of a kernel's step.
LAYER_LENGTHS = (1, 7, 8, 9, 64, 65)
# How far apart in the list of classes the arrays of one case are, so that two arrays of a case differ in class.
CLASS_STEP = 5
# The values that make floating-point arithmetic do something unusual.
SPECIAL = (0.0, -0.0, numpy.inf, -numpy.inf, laws.DEFAULT_NAN, 1e308, -1e308, 5e-324, 1e-310, 1.5)
# The value a number has unless it is being tried at another, by its place.
NUMBERS = (0.37, -1.9)
# The values every number is also tried at: where an operation's result changes in kind, as `make_kernel.py`
# tries the numbers of a kernel it writes.
NUMBER_TRIALS = (0.0, -0.0, 1e300, 1e-310, numpy.inf, -numpy.inf, laws.DEFAULT_NAN)
# The share of a fusion program's elements given a value of SPECIAL when it is run on special values.
SPECIAL_SHARE = 0.1
# How often a counterexample's values are repeated in its arrays: past a block of NumPy's loops and into the
# elements left over, so that the two sides differ whichever of its loops NumPy runs.
REPEATS = 17
# The records by what is held of them.
SIDED = [law.name for law in laws.LAWS if law.kind in (laws.Kind.READING, laws.Kind.MATCHING)]
FUSION = [law.name for law in laws.LAWS if law.kind is laws.Kind.FUSION]
WITH_COUNTEREXAMPLE = [law.name for law in laws.LAWS if law.counterexample is not None]
CANDIDATES = [law.name for law in laws.LAWS if law.kind is laws.Kind.CANDIDATE]
CANDIDATES_SIDED = [name for name in CANDIDATES if laws.by_name(name).written is not None]
CANDIDATES_BUILT = [name for name in CANDIDATES if laws.by_name(name).switch is not None]
CANDIDATES_FLAGGED = [name for name in CANDIDATES if laws.by_name(name).flagged is not None]
# The floating-point flags a side of a candidate may raise, each made an error to see which side raises one.
RAISED = {"over": "raise", "invalid": "raise", "divide": "raise"}

lazy = get_lazy()


@pytest.fixture(scope="session")
def built_kernels() -> Any:
    """Build the fused kernels and the module that calls them, once for the whole run.

    Returns:
        None, or the reason they could not be built, as a string.
    """
    from prototypes.lazy import build_fused
    try:
        build_fused.build()
    except build_fused.NoCompiler as error:
        return str(error)
    except subprocess.CalledProcessError as error:
        return f"the fused kernels do not build here: {error.stderr}"
    return None


@pytest.fixture(autouse=True)
def fusing(built_kernels: Any) -> Iterator[None]:
    """Have every computation of a test planned for fusion, and none afterwards.

    Args:
        built_kernels: Why the kernels could not be built, or None.
    """
    if built_kernels is not None:
        pytest.skip(built_kernels)
    assert fuse.enable()
    fuse.STATS.reset()
    fuse._flagged.clear()
    # The tests are of what is true, on arrays of every length; what is worth fusing is the laws' limits, which
    # are held to exist and not tried here. So no floor, and no small call made at once in place of a node.
    floor, fuse.MIN_ELEMENTS = fuse.MIN_ELEMENTS, 1
    array.at_once_below(0)
    try:
        with numpy.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        fuse.MIN_ELEMENTS = floor
        fuse.disable()


def same(expected: Any, got: Any) -> bool:
    """Say whether two results are the same in type, element type, shape and bits.

    Args:
        expected: What NumPy returned.
        got: What the other side, or the layer, returned.

    Returns:
        True when nothing distinguishes them. Two tuples are the same when their members are, in order.
    """
    if isinstance(expected, tuple):
        return (isinstance(got, tuple) and len(expected) == len(got)
                and all(same(one, other) for one, other in zip(expected, got)))
    return (type(expected) is type(got) and expected.dtype == got.dtype and expected.shape == got.shape
            and expected.tobytes() == got.tobytes())


def one_nan(values: numpy.ndarray) -> numpy.ndarray:
    """Bring an array into the laws' domain: every NaN in it the NaN this processor's invalid operations give.

    Args:
        values: A float64 array.

    Returns:
        A copy with every NaN replaced by `laws.DEFAULT_NAN`.
    """
    result = values.copy()
    result[numpy.isnan(result)] = laws.DEFAULT_NAN
    return result


def class_arrays(count: int, length: int, turn: int) -> list[numpy.ndarray]:
    """Build the arrays of one case from the judge's value classes.

    Args:
        count: How many arrays.
        length: Their length.
        turn: Which class the first array is of; each further array is of the class `CLASS_STEP` on.

    Returns:
        The arrays, each with its interesting element, where its class has one, in the middle.
    """
    made = []
    for place in range(count):
        name, argument = CLASSES[(turn + CLASS_STEP * place) % len(CLASSES)], f"a{place}"
        base = cases.base(FLOAT64, length, SEED, argument)
        made.append(one_nan(cases.make(FLOAT64, name, length // 2, length, SEED, argument, base)))
    return made


def special_arrays(count: int) -> list[numpy.ndarray]:
    """Build arrays that hold, between them, every tuple of the special values.

    Args:
        count: How many arrays.

    Returns:
        The arrays: element `i` of each is one member of the `i`th tuple.
    """
    columns = numpy.array(list(itertools.product(SPECIAL, repeat=count)), dtype=numpy.float64).T
    return [numpy.ascontiguousarray(column) for column in columns]


def operands(law: laws.Law, lengths: Iterator[int] | tuple[int, ...]) -> Iterator[tuple[list[numpy.ndarray], list[float]]]:
    """List the operands one law's sides are tried on.

    Args:
        law: A law with two sides.
        lengths: The lengths to build arrays of the judge's classes at.

    Returns:
        (arrays, numbers) for each case: every class at every length with the numbers at their usual values;
        every tuple of the special values; and those again with each number, in turn, at each of its trial values.
    """
    usual = list(NUMBERS[:law.numbers])
    for length in lengths:
        for turn in range(len(CLASSES)):
            yield class_arrays(law.arrays, length, turn), usual
    yield special_arrays(law.arrays), usual
    for place in range(law.numbers):
        for trial in NUMBER_TRIALS:
            yield special_arrays(law.arrays), usual[:place] + [trial] + usual[place + 1:]


def plain(side: Callable[..., Any], arrays: list[numpy.ndarray], numbers: list[float]) -> Any:
    """Run one side of a law, or a program, on the real NumPy.

    Args:
        side: The function.
        arrays: Its arrays, which are copied first: a side may write into them.
        numbers: Its numbers.

    Returns:
        What it gives.
    """
    return side(*(values.copy() for values in arrays), *numbers)


def gathered(result: Any) -> Any:
    """Compute what a side gave on lazy arrays.

    Args:
        result: A lazy array, or a tuple of them.

    Returns:
        Its value, or the tuple of their values, each computed in turn while the others are still pending.
    """
    if isinstance(result, tuple):
        return tuple(gathered(one) for one in result)
    return result.gather() if isinstance(result, LazyArray) else result


def through_the_layer(side: Callable[..., Any], arrays: list[numpy.ndarray], numbers: list[float]) -> Any:
    """Run one side of a law, or a program, on lazy arrays, and compute it.

    Args:
        side: The function.
        arrays: Its arrays. Each is given as a copy the layer owns (`lazy.array`), as an array a program made
            with the stand-in is: a write into memory the program handed in is made at once, and one into the
            layer's own waits and can be fused.
        numbers: Its numbers.

    Returns:
        What the layer gives for it.
    """
    return gathered(side(*(lazy.array(values) for values in arrays), *numbers))


def pattern(side: Callable[..., Any], law: laws.Law) -> str | None:
    """Read the pattern one side of a law writes on lazy arrays.

    Args:
        side: The function.
        law: The law, for how many arrays and numbers the side takes.

    Returns:
        The name of the shape of the one expression the side's result is the top of, or None when its result is
        the top of none.
    """
    arrays = [lazy.array(numpy.full(LAYER_LENGTHS[-1], 1.0 + place)) for place in range(law.arrays)]
    result = side(*arrays, *NUMBERS[:law.numbers])
    if not isinstance(result, LazyArray) or not result._node.pending:
        return None
    root = result._node
    todo = evaluate._needed([root])
    # As `fuse.plan` does before it reads: a write into a whole array becomes its one call.
    fuse._rewrite_writes(todo, 1)
    found, _ = fuse.find(todo, alone=True)
    tops = [expression for expression in found if expression.root is root]
    return fuse.whole_shape(tops[0]).name if tops else None


def laws_named(side: Callable[..., Any], law: laws.Law) -> set[str]:
    """Name the reading laws by which the nodes one side of a law writes are read.

    Args:
        side: The function.
        law: The law, for how many arrays and numbers the side takes.

    Returns:
        The names `fuse.laws_of` gives the pending nodes the side's result is computed from, after the writes
        among them have become their one call, as when a computation is planned.
    """
    arrays = [lazy.array(numpy.full(LAYER_LENGTHS[-1], 1.0 + place)) for place in range(law.arrays)]
    todo = evaluate._needed([side(*arrays, *NUMBERS[:law.numbers])._node])
    before = {name for node in todo for name in fuse.laws_of(node)}
    fuse._rewrite_writes(todo, 1)
    return before | {name for node in todo for name in fuse.laws_of(node)}


def counterexample(law: laws.Law, flags: bool = False) -> tuple[list[numpy.ndarray], list[float]]:
    """Build the operands on which a law's two sides differ.

    Args:
        law: A record with a counterexample, or with operands on which its sides' flags differ.
        flags: Whether to build the second of those and not the first.

    Returns:
        (arrays, numbers), each array its values repeated `REPEATS` times.
    """
    values = law.flagged if flags else law.counterexample
    arrays = [numpy.tile(numpy.array(one, dtype=numpy.float64), REPEATS) for one in values[:law.arrays]]
    return arrays, list(values[law.arrays:])


def program_arrays(program: laws.Program, shapes: tuple[tuple[int, ...], ...], special: bool) -> list[numpy.ndarray]:
    """Draw the arrays one program of a fusion law is run on.

    Args:
        program: The program.
        shapes: The shape of each of its arrays.
        special: Whether to put a value of SPECIAL into about a tenth of the elements.

    Returns:
        The arrays.
    """
    rng = numpy.random.default_rng(SEED + sum(map(sum, shapes)) + program.arrays)
    drawn = [rng.standard_normal(shape) for shape in shapes]
    if special:
        for values in drawn:
            places = rng.random(values.shape) < SPECIAL_SHARE
            values[places] = rng.choice(SPECIAL, int(places.sum()))
    return drawn


def computed_by_the_layer() -> bool:
    """Say whether the layer computed anything itself since `fuse.STATS` was last reset.

    Returns:
        True when a node was computed inside a kernel call or a loop of the module's own, or a kernel was called
        at all: one operation by itself, where it is a kernel's, is a call that has no node inside it.
    """
    return fuse.STATS.fused_nodes > 0 or sum(fuse.STATS.calls.values()) > 0


def shapes_of(program: laws.Program) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """List the shapes one program is run at.

    Args:
        program: A program of a fusion law.

    Returns:
        Its own shapes, or for a program with none every length of `laws.AROUND_STEPS` for each of its arrays.
    """
    return program.shapes or tuple(((length,),) * program.arrays for length in laws.AROUND_STEPS)


@pytest.mark.parametrize("name", SIDED)
def test_the_two_sides_of_a_law_have_the_same_bits_in_numpy(name: str):
    """Where a law holds, what the program writes and what the layer computes for it are one result in NumPy."""
    law = laws.by_name(name)
    if not laws.holds_here(law):
        pytest.skip(f"{name} does not hold on this machine")
    for arrays, numbers in operands(law, range(1, LONGEST + 1)):
        assert same(plain(law.written, arrays, numbers), plain(law.computed, arrays, numbers)), (
            name, len(arrays[0]), numbers)


@pytest.mark.parametrize("name", CANDIDATES_SIDED)
def test_the_two_sides_of_a_candidate_have_the_same_bits_in_numpy(name: str):
    """A law that is not applied is true all the same: its two sides are one result in NumPy, on either architecture.

    Nothing of the layer is asked: it does not compute by the law. What is kept is that the equation holds, so
    that building the law starts from there.
    """
    law = laws.by_name(name)
    for arrays, numbers in operands(law, range(1, LONGEST + 1)):
        assert same(plain(law.written, arrays, numbers), plain(law.computed, arrays, numbers)), (
            name, len(arrays[0]), numbers)


def raises_a_flag(side: Callable[..., Any], arrays: list[numpy.ndarray], numbers: list[float]) -> bool:
    """Say whether one side of a law raises a floating-point flag in plain NumPy.

    Args:
        side: The function.
        arrays: Its arrays.
        numbers: Its numbers.

    Returns:
        True when NumPy reports an overflow, an invalid operation or a division by zero while computing it.
    """
    with numpy.errstate(**RAISED):
        try:
            plain(side, arrays, numbers)
        except FloatingPointError:
            return True
    return False


@pytest.mark.parametrize("name", CANDIDATES_FLAGGED)
def test_a_candidate_whose_warnings_are_not_numpys_still_differs_in_them(name: str):
    """What the program wrote warns, what the law would compute does not, and the values are the same.

    This is why such a law could be applied only where nothing is reported. If the two sides have come to
    warn alike, the condition on the record is to be looked at again.
    """
    law = laws.by_name(name)
    arrays, numbers = counterexample(law, flags=True)
    assert same(plain(law.written, arrays, numbers), plain(law.computed, arrays, numbers))
    assert raises_a_flag(law.written, arrays, numbers) and not raises_a_flag(law.computed, arrays, numbers)


@pytest.mark.parametrize("name", CANDIDATES_BUILT)
def test_a_candidate_that_is_built_is_numpys_and_is_applied_only_when_switched_on(name: str):
    """Each program of a built candidate has NumPy's bits with its switch off and on, and the law is applied only
    when it is on, to the programs its condition holds in."""
    law = laws.by_name(name)
    before = getattr(fuse, law.switch.name)
    try:
        for switched in (False, True):
            setattr(fuse, law.switch.name, switched)
            for program in law.programs:
                for shapes in shapes_of(program):
                    for special in (False, True):
                        arrays = program_arrays(program, shapes, special)
                        numbers = list(NUMBERS[:program.numbers])
                        fuse.STATS.reset()
                        got = through_the_layer(program.run, arrays, numbers)
                        assert same(plain(program.run, arrays, numbers), got), (program.name, shapes, special)
                        assert (fuse.STATS.shared > 0) == (switched and program.fused), (program.name, shapes, switched)
                        assert fuse.STATS.flagged == 0
    finally:
        setattr(fuse, law.switch.name, before)


def test_a_candidate_is_off_unless_the_tests_were_asked_to_turn_it_on(request: pytest.FixtureRequest):
    """Every switch of a built candidate exists in `fuse.py`, and is off in a run of the tests that did not ask for it."""
    for switch in laws.Switch:
        assert getattr(fuse, switch.name) is bool(request.config.getoption("--two-readers")), switch


def test_the_candidates_are_the_laws_the_miner_measures():
    """`programs/candidates.py` measures what each candidate could take, under the name its record has."""
    assert sorted(CANDIDATES) == sorted(candidates.Candidate)
    assert not any(laws.holds_here(laws.by_name(name)) for name in CANDIDATES)


@pytest.mark.parametrize("name", SIDED)
def test_the_layer_reads_both_sides_of_a_law_as_one_pattern(name: str):
    """Where a law holds its two sides are one pattern to the layer, with either reader; elsewhere they are two."""
    law = laws.by_name(name)
    written, computed = pattern(law.written, law), pattern(law.computed, law)
    assert written is not None and computed is not None
    assert (written == computed) == laws.holds_here(law), (written, computed)


@pytest.mark.parametrize("name", SIDED)
def test_the_layer_computes_what_a_law_reads_with_numpys_bits(name: str):
    """The left side of a law, computed by the layer, is NumPy's bit for bit, and is computed by kernels.

    Not at every length: a program of two kernels on fewer than sixteen elements is left to NumPy, which is
    one of the limits and no failure, so what is held is that kernels computed some of the cases.
    """
    law = laws.by_name(name)
    for arrays, numbers in operands(law, LAYER_LENGTHS):
        got = through_the_layer(law.written, arrays, numbers)
        assert same(plain(law.written, arrays, numbers), got), (name, len(arrays[0]), numbers)
    assert fuse.STATS.fused_nodes > 0 and fuse.STATS.flagged == 0


@pytest.mark.parametrize("name", WITH_COUNTEREXAMPLE)
def test_an_equation_that_does_not_hold_still_does_not(name: str):
    """A rejected equation's sides differ on its counterexample, and the layer gives what the program wrote.

    So does a law's on an architecture it does not hold on. If the two sides have come to agree, NumPy or its
    compiler has changed, and the record is to be looked at again.
    """
    law = laws.by_name(name)
    if laws.holds_here(law):
        pytest.skip(f"{name} holds on this machine")
    arrays, numbers = counterexample(law)
    expected = plain(law.written, arrays, numbers)
    assert not same(expected, plain(law.computed, arrays, numbers))
    assert same(expected, through_the_layer(law.written, arrays, numbers))


@pytest.mark.parametrize("name", FUSION)
def test_a_fusion_law_is_numpys_and_is_applied_only_where_its_condition_holds(name: str):
    """Each program of a fusion law has NumPy's bits; the ones it fuses are fused, and the others are not."""
    law = laws.by_name(name)
    for program in law.programs:
        for shapes in shapes_of(program):
            for special in (False, True):
                arrays = program_arrays(program, shapes, special)
                numbers = list(NUMBERS[:program.numbers])
                fuse.STATS.reset()
                got = through_the_layer(program.run, arrays, numbers)
                assert same(plain(program.run, arrays, numbers), got), (program.name, shapes, special)
                assert computed_by_the_layer() == program.fused, (program.name, shapes, special)


@pytest.mark.parametrize("name", [law.name for law in laws.LAWS if law.kind is laws.Kind.READING])
def test_a_node_is_named_by_the_law_it_is_read_by(name: str):
    """`fuse.laws_of` names each reading law on a node of what the law's left side writes, and on none of its right."""
    law = laws.by_name(name)
    assert name in laws_named(law.written, law)
    assert name not in laws_named(law.computed, law)


def test_an_operation_written_as_the_pattern_names_it_is_read_by_no_law():
    """`a + s * b` is two operations of a pattern as they stand, and a call no kernel makes is none."""
    a, b = (lazy.array(numpy.full(LAYER_LENGTHS[-1], 1.0 + place)) for place in range(2))
    plain_sum, other = a + 0.37 * b, numpy.exp(a)
    assert [fuse.laws_of(node) for node in evaluate._needed([plain_sum._node])] == [(), ()]
    assert fuse.laws_of(other._node) == ()


def test_every_entry_of_a_table_is_a_law():
    """The tables the readers take are the registry's, entry for entry: none has a key no law gives it."""
    for table in laws.Table:
        if table is laws.Table.COMMUTATIVE:
            continue
        for key in getattr(fuse, table.name):
            assert laws.owner(table, key) is not None, (table, key)
    # The laws name the ufuncs whose operands may change places, and the table has their names in a pattern.
    commuting = laws.members(laws.Table.COMMUTATIVE)
    assert fuse.COMMUTATIVE == {fuse.ARITHMETIC[ufunc] for ufunc in commuting}
    assert all(laws.owner(laws.Table.COMMUTATIVE, ufunc) is not None for ufunc in commuting)
    assert set(fuse.SCALED.values()) == {fuse.RADIANS, fuse.DEGREES}
    assert [type(exponent) for exponent in fuse.SQUARE_EXPONENTS] == [int, float]


def test_a_law_names_limits_that_exist():
    """Every limit names a constant of `fuse.py`, and a law that the layer applies has limits or a reason for none."""
    for limit in laws.Limit:
        assert isinstance(getattr(fuse, limit.name), int), limit
    for law in laws.LAWS:
        assert all(type(limit) is laws.Limit for limit in law.limits), law.name
        if law.kind in laws.APPLIED:
            assert bool(law.limits) != bool(law.unlimited), law.name


def test_a_record_that_cannot_be_checked_is_refused():
    """The registry refuses a record with no counterexample, no limit, no program or a name used twice."""
    known = laws.by_name("add-zero")
    fusion = laws.by_name("map-map")
    sided = laws.by_name("square")
    for bad in (laws.Law(name="no-counterexample", kind=laws.Kind.REJECTED, statement="", condition="",
                         holds_on=frozenset(), written=known.written, computed=known.computed, arrays=1),
                laws.Law(name="no-limit", kind=laws.Kind.FUSION, statement="", condition="", programs=fusion.programs),
                laws.Law(name="no-program", kind=laws.Kind.FUSION, statement="", condition="", limits=fusion.limits),
                laws.Law(name="one-side", kind=laws.Kind.READING, statement="", condition="", written=sided.written,
                         arrays=2, unlimited=laws.SAME_INSTRUCTION),
                laws.Law(name="one-architecture", kind=laws.Kind.MATCHING, statement="", condition="",
                         holds_on=frozenset({laws.Architecture.ARM64}), written=sided.written, computed=sided.computed,
                         arrays=2, unlimited=laws.SAME_INSTRUCTION)):
        with pytest.raises(laws.BadLaw):
            laws._checked((bad,))
    built = laws.by_name("two-readers")
    for bad in (laws.Law(name="one-sided", kind=laws.Kind.CANDIDATE, statement="", condition="",
                         written=sided.written, arrays=2),
                laws.Law(name="with-a-limit", kind=laws.Kind.CANDIDATE, statement="", condition="",
                         written=sided.written, computed=sided.computed, arrays=2, limits=fusion.limits),
                laws.Law(name="built-with-no-switch", kind=laws.Kind.CANDIDATE, statement="", condition="",
                         programs=built.programs),
                laws.Law(name="a-switch-with-no-program", kind=laws.Kind.CANDIDATE, statement="", condition="",
                         written=sided.written, computed=sided.computed, arrays=2, switch=laws.Switch.SHARE),
                laws.Law(name="a-law-with-a-switch", kind=laws.Kind.READING, statement="", condition="",
                         written=sided.written, computed=sided.computed, arrays=2, unlimited=laws.SAME_INSTRUCTION,
                         switch=laws.Switch.SHARE)):
        with pytest.raises(laws.BadLaw):
            laws._checked((bad,))
    with pytest.raises(laws.BadLaw):
        laws._checked((known, known))
    with pytest.raises(laws.BadLaw):
        laws._checked((sided, laws.Law(name="again", kind=laws.Kind.READING, statement="", condition="",
                                       written=sided.written, computed=sided.computed, arrays=2,
                                       table=sided.table, entries=sided.entries, unlimited=sided.unlimited)))


# The shape of the arrays of the program below: rows longer than the layer adds from the left.
MINED_SHAPE = (40, 50)


def _every_candidate(np: Any, inputs: tuple) -> tuple:
    """Write one line for each law the layer does not have, as a program of the corpus is written.

    Args:
        np: The `numpy` module or a stand-in for it.
        inputs: Four arrays of `MINED_SHAPE`.

    Returns:
        The seven results, in the order of `candidates.Candidate`.
    """
    a, b, c, d = (np.asarray(each) for each in inputs)
    product = a * b
    twice = (product + c) * (product - d)
    constant = a * np.full(MINED_SHAPE, 0.5) + b
    index = np.arange(MINED_SHAPE[-1]) * 0.1 + a
    demand = (a + b * c)[3]
    scan = np.cumsum(a * b + c, axis=1)
    fold = np.sum(a * b + c, axis=0)
    select = np.where(a > 0, np.sqrt(np.abs(b) + 1.0), np.sqrt(np.abs(c) + 1.0))
    return twice, constant, index, demand, scan, fold, select


def test_the_miner_of_candidates_meets_each_law_where_a_program_writes_its_shape():
    """`programs/candidates.py` counts a pass under each law the layer does not have, in a program with all seven."""
    rng = numpy.random.default_rng(SEED)
    program = corpus.Program("every_candidate", "one line for each law", "tests/test_lazy_laws.py",
                             lambda size: tuple(rng.standard_normal(MINED_SHAPE) for _ in range(4)), _every_candidate,
                             {corpus.SMALL: "40 x 50", corpus.LARGE: "40 x 50"})
    found = candidates.stakes_of(program, corpus.SMALL)
    assert {candidate: stake.count for candidate, stake in found.stakes.items()} == dict.fromkeys(candidates.Candidate, 1)
    assert all(0.0 < found.share(candidate) < 100.0 for candidate in candidates.Candidate)
    text = candidates.render([found], corpus.SMALL)
    assert all(candidate in text for candidate in candidates.Candidate)


def test_the_listing_names_every_law():
    """`python -m prototypes.lazy.laws` prints a line for each record."""
    text = laws.render()
    for law in laws.LAWS:
        assert law.name in text
