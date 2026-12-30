"""Holds the generated loops of `prototypes/codegen` to NumPy: its bits, its layout, its warnings and its errors.

A graph is drawn at random, computed by NumPy and by a generated loop, and
compared. Every test asserts that a generated loop did the computing: a
planner that gave everything back to NumPy would otherwise pass them all.
"""
from __future__ import annotations

import ctypes
import gc
import mmap
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from hotkernels.lazy import get_lazy
from prototypes.codegen import compiler, emit, planner, regions
from prototypes.lazy.programs import corpus

pytestmark = pytest.mark.skipif(bool(compiler.unsupported()), reason=compiler.unsupported() or "supported")

# Shapes above the layer's floor of 32,768 elements: one axis, rows that vectors of four do and do not divide, rows
# shorter than a vector, rows longer than a block, and lengths of one.
SHAPES = [(32_771,), (40_000,), (181, 190), (11_003, 3), (9, 4_099), (37, 30, 31), (1, 200, 1, 170), (8_200, 4)]
# Seeds of random graphs for each shape.
SEEDS = range(24)
# Values where operations differ: both zeros, infinities, NaN, the largest and smallest numbers, a subnormal one.
SPECIAL = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 1.7976931348623157e308, 2.2250738585072014e-308, 5e-324, 0.5])
# Two-operand arithmetic, comparisons and one-operand operations a graph is drawn from, by name in the namespace.
BINARY = ("add", "subtract", "multiply", "true_divide", "maximum", "minimum")
COMPARISONS = ("greater", "greater_equal", "less", "less_equal", "equal", "not_equal")
UNARY = ("negative", "absolute", "sqrt", "square", "floor")
CALLED = ("log", "exp", "sin", "tanh", "arctan", "cbrt")


def data(rng: np.random.Generator, shape: tuple[int, ...], special: bool) -> np.ndarray:
    """Draw an array, a tenth of it special values if asked for."""
    drawn = rng.standard_normal(shape) * 10.0 ** rng.integers(-3, 4)
    if special:
        drawn = np.where(rng.random(shape) < 0.1, rng.choice(SPECIAL, shape), drawn)
    return drawn


def operand(rng: np.random.Generator, shape: tuple[int, ...], special: bool, order: str) -> np.ndarray:
    """Draw an operand that broadcasts to `shape`: whole, repeated along some axes, reversed, or at a step."""
    kind = rng.integers(0, 6)
    if kind == 1:
        shape = tuple(1 if rng.random() < 0.5 else length for length in shape)
    elif kind == 2:
        shape = shape[int(rng.integers(0, len(shape))):]
    elif kind == 3:
        wide = data(rng, (*shape[:-1], shape[-1] * 3), special)
        return wide[..., 1::3]
    elif kind == 4:
        return data(rng, shape, special)[..., ::-1]
    drawn = data(rng, shape, special)
    return np.asfortranarray(drawn) if order == "F" and kind in (0, 5) else drawn


def graph(seed: int, shape: tuple[int, ...], special: bool = True, functions: bool = True,
          order: str = "C") -> tuple[Callable[[Any], Any], list[np.ndarray]]:
    """Draw a graph with one result, intermediates that are read several times, masks and numbers.

    Args:
        seed: What to draw from.
        shape: The shape of the result.
        special: Whether inputs hold special values.
        functions: Whether functions that a loop calls are among the operations.
        order: How inputs of the whole shape lie.

    Returns:
        (the program, which takes a namespace, and its inputs).
    """
    rng = np.random.default_rng([seed, *shape])
    inputs = [np.asfortranarray(data(rng, shape, special)) if order == "F" else data(rng, shape, special)]
    inputs += [operand(rng, shape, special, order) for _ in range(rng.integers(1, 5))]
    count, plan = int(rng.integers(3, 40)), []
    for _ in range(count):
        kinds = ["binary", "binary", "binary", "unary", "where", "logic", "number", "power"] + ["called"] * functions
        plan.append((rng.choice(kinds), rng.integers(0, 2 ** 31, 6), float(rng.choice([0.0, 2.0, -1.5, 1e-3, 1e10]))))

    def program(np_: Any) -> Any:
        """Run the drawn operations. Only the result outlives the call."""
        values = [np_.asarray(array) for array in inputs]
        # The first operation has the whole shape, so what follows can.
        whole = [np_.add(values[0], values[-1])]
        for kind, draw, number in plan:
            pool = whole[-6:] + values
            a, b, c = whole[draw[0] % len(whole)], pool[draw[1] % len(pool)], pool[draw[2] % len(pool)]
            if draw[5] % 2:
                a, b = (b, a) if b.shape == a.shape else (a, b)
            if kind == "binary":
                made = getattr(np_, BINARY[draw[3] % len(BINARY)])(a, b)
            elif kind == "unary":
                made = getattr(np_, UNARY[draw[3] % len(UNARY)])(a)
            elif kind == "called":
                made = getattr(np_, CALLED[draw[3] % len(CALLED)])(a)
            elif kind == "number":
                made = getattr(np_, BINARY[draw[3] % len(BINARY)])(*((a, number) if draw[4] % 2 else (number, a)))
            elif kind == "power":
                made = a ** 2 if draw[3] % 2 else a % 1.0
            else:
                mask = getattr(np_, COMPARISONS[draw[3] % len(COMPARISONS)])(a, b)
                if kind == "logic":
                    other = getattr(np_, COMPARISONS[draw[4] % len(COMPARISONS)])(a, number)
                    mask = [mask & other, mask | ~other, np_.logical_and(mask, other)][draw[4] % 3]
                made = np_.where(mask, c, number if draw[4] % 4 == 0 else a)
            whole.append(made)
        result = whole[0]
        for value in whole[1:]:
            result = np_.subtract(value, np_.multiply(result, 0.5))
        return result

    return program, inputs


def same(got: np.ndarray, want: np.ndarray) -> None:
    """Assert that two arrays have the same bits and layout. Of two NaNs, only that both are NaN."""
    assert got.dtype == want.dtype and got.shape == want.shape and got.strides == want.strides
    assert np.array_equal(np.isnan(got), np.isnan(want))
    numbers = ~np.isnan(want)
    assert np.array_equal(got[numbers].view(np.int64), want[numbers].view(np.int64))


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    """Start each test with no compiled loop and no counts."""
    planner.reset()
    yield


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_random_graphs_have_numpys_bits(shape: tuple[int, ...], threads: int) -> None:
    """Random graphs on special values, with every floating-point exception ignored."""
    for seed in SEEDS:
        program, _ = graph(seed, shape)
        planner.reset()
        with np.errstate(all="ignore"):
            want = program(np)
            with planner.enabled(threads=threads, always=True, install=False):
                got = np.asarray(program(get_lazy()))
        assert planner.STATS.ran == 1 and planner.STATS.flagged == 0, (seed, planner.STATS)
        same(got, want)


def test_random_graphs_in_fortran_order() -> None:
    """The result lies as NumPy's does, whether a loop made it or declined to."""
    ran = 0
    for seed in SEEDS:
        program, _ = graph(seed, (181, 190), order="F")
        planner.reset()
        with np.errstate(all="ignore"):
            want = program(np)
            with planner.enabled(threads=1, always=True, install=False):
                got = np.asarray(program(get_lazy()))
        ran += planner.STATS.ran
        same(got, want)
    assert ran


def outcome(program: Callable[[Any], Any], np_: Any) -> tuple[str, Any, list[tuple[type, str]]]:
    """Run a program, and return the error it raised, its result, and what it warned of, in order."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            error, result = "", np.asarray(program(np_))
        except FloatingPointError as raised:
            error, result = str(raised), None
    return error, result, [(warning.category, str(warning.message)) for warning in caught]


@pytest.mark.parametrize("action", ["warn", "raise"])
def test_warnings_and_errors_are_numpys(action: str) -> None:
    """The same warnings, or an error where NumPy raises one, whether or not a value raises any.

    Their order is not compared, nor which of several errors comes first: with fusion on, the layer makes calls on
    small arrays while the graph is still being written, so those warn before anything a loop or a kernel computes.
    """
    raised = 0
    for seed in SEEDS:
        program, _ = graph(seed, (181, 190), special=bool(seed % 2))
        # A failed program leaves its later nodes pending until they are collected, and they would raise in this one.
        gc.collect()
        planner.reset()
        with np.errstate(all=action):
            want = outcome(program, np)
            with planner.enabled(threads=1, always=True, install=False):
                got = outcome(program, get_lazy())
        assert planner.STATS.ran + planner.STATS.flagged or want[0], seed
        assert bool(got[0]) == bool(want[0]) and sorted(map(str, got[2])) == sorted(map(str, want[2])), seed
        if want[1] is not None:
            same(got[1], want[1])
        raised += bool(want[0] or want[2])
    assert 0 < raised < len(SEEDS)


def one_operation(name: str) -> Callable[[Any, Any, Any], Any]:
    """Return a function of a namespace and two arrays that makes one operation, by the name it has in the tests."""
    if name in COMPARISONS:
        return lambda np_, a, b: np_.where(getattr(np_, name)(a, b), a, 3.0)
    if name in UNARY or name in CALLED:
        return lambda np_, a, b: getattr(np_, name)(a)
    if name == "remainder":
        return lambda np_, a, b: a % 1.0
    return lambda np_, a, b: getattr(np_, name)(a, b)


@pytest.mark.parametrize("length", [32_771, 40_000])
@pytest.mark.parametrize("name", [*BINARY, *COMPARISONS, *UNARY, *CALLED, "remainder", "arctan2", "hypot"])
def test_each_operation_on_every_pair_of_special_values(name: str, length: int) -> None:
    """One operation and a change of sign, which keeps the sign of a zero: a longer graph's sums would lose it.

    The inputs are multiplied by one first, because the layer calls a function on an array of the program's at once.
    """
    first, second = (np.resize(values, length) for values in np.meshgrid(SPECIAL, SPECIAL))
    operation = one_operation(name)
    with np.errstate(all="ignore"), planner.enabled(threads=1, always=True, install=False):
        np_ = get_lazy()
        got = np.asarray(np_.negative(operation(np_, np_.asarray(first) * 1.0, np_.asarray(second) * 1.0)))
    assert planner.STATS.ran == 1
    with np.errstate(all="ignore"):
        same(got, np.negative(operation(np, first, second)))


def test_a_region_of_too_many_calls_is_left_to_numpy() -> None:
    """A loop keeps a block of each call's result on the stack, so there is a limit, and it is no error to meet it."""
    x = np.linspace(1.0, 2.0, 50_000)

    def program(np_: Any) -> Any:
        """Call a function twice for each buffer there may be."""
        a = np_.asarray(x)
        total = a * 1.0
        for turn in range(emit.MOST_BUFFERS):
            total = total + np_.log(a + float(turn))
        return total

    with planner.enabled(always=True, install=False):
        got = np.asarray(program(get_lazy()))
    assert planner.STATS.found == 1 and planner.STATS.ran == 0
    same(got, program(np))


@pytest.mark.parametrize("function", sorted(regions.CALLS, key=lambda function: function.__name__), ids=lambda f: f.__name__)
def test_a_function_does_not_lose_an_exception(function: np.ufunc) -> None:
    """A division by zero before a call is still reported after it: NumPy's loop for `tanh` clears the flags."""
    x = np.linspace(0.5, 0.9, 50_000)
    with_zero = x.copy()
    with_zero[100] = 0.0

    def program(np_: Any) -> Any:
        """Divide by zero, and then call the function on harmless values."""
        a, divided = np_.asarray(x), 1.0 / np_.asarray(with_zero)
        harmless = np_.minimum(divided, 0.7)
        return getattr(np_, function.__name__)(*((harmless, a) if function.nin == 2 else (harmless,))) + divided

    with planner.enabled(always=True, install=False):
        got = outcome(program, get_lazy())
    assert planner.STATS.flagged == 1
    assert [message for _, message in got[2]] == ["divide by zero encountered in divide"]
    same(got[1], outcome(program, np)[1])


def test_a_computation_without_exceptions_is_not_given_up() -> None:
    """With NumPy's default settings a loop's result is kept when nothing was raised."""
    x = np.linspace(1.0, 2.0, 50_000)

    def program(np_: Any) -> Any:
        """Compute with numbers that raise nothing."""
        a = np_.asarray(x)
        b = np_.maximum(a * 2.0, a + 0.5)
        return np_.where(b > 2.5, np_.sqrt(b) / a, np_.log(b)) - b * a

    with planner.enabled(always=True, install=False):
        got = np.asarray(program(get_lazy()))
    assert planner.STATS.ran == 1 and planner.STATS.flagged == 0
    same(got, program(np))


def test_a_value_the_program_holds_is_kept() -> None:
    """An intermediate with a name is no inner node, and has its value afterwards."""
    x = np.linspace(1.0, 2.0, 50_000)
    with planner.enabled(always=True, install=False):
        np_ = get_lazy()
        held = np_.asarray(x) * 3.0 + 1.0
        result = np.asarray((held + 1.0) * held)
        assert planner.STATS.ran == 2
        same(np.asarray(held), x * 3.0 + 1.0)
    same(result, (x * 3.0 + 1.0 + 1.0) * (x * 3.0 + 1.0))


def test_a_write_after_a_read_is_not_seen() -> None:
    """A region reads what an array held when the program read it, not what was written into it later."""
    x = np.linspace(1.0, 2.0, 50_000)

    def program(np_: Any) -> Any:
        """Read an array, write into it, and read it again."""
        a = np_.asarray(x) + 0.0
        before = a * 2.0 - 1.0
        a[10:-10] = 7.0
        a *= 3.0
        return before / a + a

    with planner.enabled(always=True, install=False):
        got = np.asarray(program(get_lazy()))
    assert planner.STATS.ran
    same(got, program(np))


def guarded(count: int, width: int, at_end: bool) -> tuple[np.ndarray, mmap.mmap]:
    """Make an array of float64 or bytes that touches a page nothing may read.

    Args:
        count: How many elements.
        width: Bytes of one: 8 for float64, 1 for a boolean.
        at_end: Whether the page is after the array or before it.

    Returns:
        (the array, what owns its memory).
    """
    page = mmap.PAGESIZE
    size = -(-count * width // page) * page
    memory = mmap.mmap(-1, size + 2 * page)
    base = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    protect = ctypes.CDLL(None, use_errno=True).mprotect
    protect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for edge in (base, base + page + size):
        assert protect(edge, page, 0) == 0
    offset = page + (size - count * width if at_end else 0)
    return np.frombuffer(memory, np.float64 if width == 8 else np.bool_, count, offset), memory


@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 7, 8, 1023, 1024, 1025, 1027, 4099])
def test_nothing_is_read_or_written_outside_the_arrays(length: int, at_end: bool) -> None:
    """The loop itself, on arrays that end or begin at a page that cannot be read, divided among more threads than rows."""
    # where(mask, log(a * b), a) + b, which has two stages, a mask and a value kept from one stage to the next.
    body = emit.Body((regions.Reads.ARRAY, regions.Reads.ARRAY, regions.Reads.MASK), (
        emit.Step("mul", (0, 1), False), emit.Step(regions.CALL, (-1,), False, 0),
        emit.Step("where", (2, -2, 0), False), emit.Step("add", (-3, 1), False)), 1)
    (a, _a), (b, _b), (out, _out) = (guarded(length, 8, at_end) for _ in range(3))
    mask, _mask = guarded(length, 1, at_end)
    a[:], b[:], mask[:] = np.linspace(1, 2, length), np.linspace(2, 3, length), np.arange(length) % 3 == 0
    layout = emit.Layout(1, (emit.Way.RUN,) * 4)
    loop = compiler.compile_loop(emit.write(body, layout))
    for threads in (1, 3):
        out[:] = -1.0
        compiler.run(loop, layout.pack([length], [(array.ctypes.data, [array.itemsize]) for array in (out, a, b, mask)],
                                       [], [compiler.ufunc_loop(np.log)]), threads)
        same(out.copy(), np.where(mask, np.log(a * b), a) + b)


@pytest.mark.parametrize("name", ["veros_eos", "veros_tke", "veros_isoneutral", "hdiff", "black_scholes", "gray_scott", "wave",
                                  "cavity_flow"])
@pytest.mark.parametrize("always", [False, True])
def test_programs_have_numpys_bits(name: str, always: bool) -> None:
    """Whole programs of the corpus at their small size."""
    program, = corpus.by_name([name])

    def values(result: Any) -> list[np.ndarray]:
        """Flatten a program's results."""
        return [array for part in result for array in values(part)] if isinstance(result, (tuple, list)) else [np.asarray(result)]

    want = values(program.run(np, program.make("small")))
    with planner.enabled(threads=4, always=always, install=False):
        got = values(program.run(get_lazy(), program.make("small")))
    assert len(got) == len(want)
    for one, other in zip(got, want):
        assert one.tobytes() == other.tobytes()


def test_a_graph_without_regions_is_not_searched_each_time() -> None:
    """A program that makes the same small graph many times is searched on the first few, and again when it changed."""
    x = np.linspace(1.0, 2.0, 50_000)
    searches: list[int] = []
    real = regions.find

    def counted(*args: Any) -> list[regions.Region]:
        """Count the searches."""
        searches.append(len(args[0]))
        return real(*args)

    with pytest.MonkeyPatch.context() as patch, planner.enabled(install=False):
        patch.setattr(regions, "find", counted)
        np_ = get_lazy()
        for _ in range(100):
            np.asarray(np_.asarray(x) * 2.0)
    assert len(searches) == 7
