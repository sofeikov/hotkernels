"""A call with `replay=True` gives what the plain call gives, in every way a program can see.

Each function here once gave a wrong answer under replay. A test calls it with
and without replay on equal arguments and compares the results, the arguments
afterwards, the exceptions and the warnings. It also fixes whether the
function is replayed or left to NumPy, so that a change of either is noticed.

The rules are in `docs/replay-safety-design.md`. Programs made at random are
in `replay_programs.py`.
"""
from __future__ import annotations

import collections
import copy
import math
import operator
import threading
import types
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import replay_programs
from hotkernels import replay

pytestmark = pytest.mark.skipif(not replay.supported(), reason="replay needs a supported CPython build")

# Calls that are compared: the first is plain, the second is recorded, the rest can replay.
CALLS = 6
# Random programs of one test, and the number of tests.
PROGRAMS, BLOCKS = 150, 8
# Arrays, constants and containers that the functions below read as globals.
TABLE = np.array([10.0, 20.0, 30.0])
RATES = [0.1, 0.1, 0.1, 0.01, 0.01, 0.01]
SCALE = 2.0
CACHE: dict[str, Any] = {}
LOG: list[Any] = []
Moments = collections.namedtuple("Moments", "mean spread")


@pytest.fixture(autouse=True)
def fresh_replay() -> Iterator[None]:
    """Start each test without tapes, and leave replay off."""
    replay.clear()
    CACHE.clear()
    LOG.clear()
    yield
    replay.disable()
    replay.clear()


def _outcome(fn: Callable[..., Any], args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Call a function and describe everything that a caller can see of it.

    Args:
        fn: The function.
        args: Its arguments, which it may change.

    Returns:
        The result or the exception, the arguments afterwards, and the warnings.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = ("returned", _describe(fn(*args)))
        except Exception as error:  # noqa: BLE001 - an exception is a result here
            result = ("raised", type(error), str(error))
    return result, _describe(args), [(item.category, str(item.message)) for item in caught]


def _describe(value: Any) -> Any:
    """Describe a value to the bit, with the containers a random program does not use.

    Args:
        value: A result or an argument.

    Returns:
        An object that is equal only for values a caller cannot tell apart.
    """
    if isinstance(value, dict):
        return (type(value), [(key, _describe(item)) for key, item in value.items()])
    if isinstance(value, (tuple, list)):
        return (type(value), [_describe(item) for item in value])
    return replay_programs.describe(value)


def _twin(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Copy a function with a code object of its own, which replay has never seen.

    Args:
        fn: The function.

    Returns:
        The copy, which reads the same globals.
    """
    return types.FunctionType(fn.__code__.replace(co_name=fn.__name__ + "_plain"), fn.__globals__, fn.__name__,
                              fn.__defaults__)


def _compare(fn: Callable[..., Any], make: Callable[[int], tuple[Any, ...]], replayed: bool | None) -> None:
    """Compare replayed calls of a function with plain ones.

    Args:
        fn: The function.
        make: Makes the arguments of a call from its number. The same number gives equal arguments.
        replayed: Whether a tape must run, must not run, or may do either.
    """
    plain = _twin(fn)
    for call in range(CALLS):
        replay.disable()
        want = _outcome(plain, make(call))
        replay.enable()
        got = _outcome(fn, make(call))
        assert got == want, f"{fn.__name__}, call {call}"
    if replayed is not None:
        assert (replay.stats()["hits"] > 0) == replayed, replay.stats()


def _vector(call: int) -> tuple[np.ndarray]:
    """Make one vector whose values differ from call to call."""
    return (np.arange(6.0) + call + 0.25,)


def _two_vectors(call: int) -> tuple[np.ndarray, np.ndarray]:
    """Make two vectors whose values differ from call to call."""
    return np.arange(6.0) - 1.5 * call, np.linspace(-1.0, 2.0, 6) * (call + 1)


def _matrix(call: int) -> tuple[np.ndarray]:
    """Make one matrix whose values differ from call to call."""
    return (np.arange(20.0).reshape(4, 5) * 0.5 - call,)


# ---------------------------------------------------------------------------
# Functions that a tape holds: they replay, and give what NumPy gives.
# ---------------------------------------------------------------------------

def descend(w: np.ndarray, g: np.ndarray) -> None:
    """Subtract a scaled gradient in place (bug 1)."""
    w -= 0.1 * g


def normalise(x: np.ndarray) -> np.ndarray:
    """Divide by a sum that went through `float` (bug 2)."""
    return x * float(x.sum()) + 1.0


def running_total(x: np.ndarray) -> Any:
    """Add up rows with a running scalar (bugs 6 and 14)."""
    total = 0.0
    for i in range(x.shape[0]):
        total += x[i].sum()
    return total


def row_sums(x: np.ndarray) -> list[Any]:
    """Collect one scalar for each row in a list (bug 7)."""
    return [np.sum(x[i]) for i in range(x.shape[0])]


def last_row(x: np.ndarray) -> np.ndarray:
    """Return what the last iteration of a loop computed (bug 7)."""
    for i in range(x.shape[0]):
        row = x[i] * 2.0
    return row


def count_positive(x: np.ndarray) -> tuple[Any, Any]:
    """Return the length of a selection, which depends on the data (bug 8)."""
    chosen = x[x > 1.0]
    return len(chosen), chosen.shape[0]


def like_transposed(x: np.ndarray) -> np.ndarray:
    """Make an array in the memory order of a transposed one (bugs 9 and 28)."""
    out = np.zeros_like(x.T)
    out[0] = x[:, 0]
    return out + x.T


def choose_column(x: np.ndarray) -> np.ndarray:
    """Broadcast a column inside `np.where` (bug 10)."""
    return np.where(x > 0, x, x[:, :1])


def fibonacci(x: np.ndarray) -> Any:
    """Rotate two running scalars (bug 14)."""
    a, b = x[0], x[1]
    for _ in range(10):
        a, b = b, a + b
    return b


def shrink(x: np.ndarray) -> Any:
    """Keep the previous value of a running scalar (bug 14)."""
    old = np.sum(x * x)
    ratio = old
    for _ in range(6):
        x *= 0.7
        new = np.sum(x * x)
        ratio = new - old
        old = new
    return ratio


def square_in_place(x: np.ndarray) -> None:
    """Raise an argument to a power in place (bug 18)."""
    x **= 2


def step_by_milestones(w: np.ndarray, g: np.ndarray) -> None:
    """Use a Python number that changes in the middle of a loop (bug 23)."""
    rate = 0.1
    milestones = {3, 5}
    for t in range(6):
        if t in milestones:
            rate *= 0.1
        w -= rate * g


def add_identity_if_same(x: np.ndarray) -> np.ndarray:
    """Pass one array twice to a helper that asks whether they are one (bug 24)."""
    return x * 2.0 + x


def powers(x: np.ndarray) -> tuple[Any, ...]:
    """Use the exponents that NumPy has shortcuts for (bug 30)."""
    return x ** 2, x ** 0.5, x ** -1, x ** 3, x ** 2.0


def look_up(x: np.ndarray) -> np.ndarray:
    """Read a global array and a global constant."""
    return x[:3] * TABLE + SCALE


def sorted_reduction(x: np.ndarray) -> np.ndarray:
    """Reduce a transposed array with its axes kept, in the memory order NumPy chooses."""
    return np.max(x.T, axis=-1, keepdims=True) + x.T


def scatter_gradient(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Subtract one from the chosen class of each row, through a gathered copy."""
    chosen = p[np.arange(4), y]
    chosen -= 1.0
    p[np.arange(4), y] = chosen
    return p


REPLAYED = [
    (descend, _two_vectors), (normalise, _vector), (running_total, _matrix), (row_sums, _matrix),
    (last_row, _matrix), (count_positive, _vector), (like_transposed, _matrix), (choose_column, _matrix),
    (fibonacci, _vector), (shrink, _vector), (square_in_place, _vector), (step_by_milestones, _two_vectors),
    (add_identity_if_same, _vector), (powers, lambda call: (np.arange(1.0, 7.0) + call,)), (look_up, _vector),
    (sorted_reduction, _matrix),
    (scatter_gradient, lambda call: (np.full((4, 3), 0.25 * call), np.array([0, 2, 1, call % 3]))),
]


@pytest.mark.parametrize(("fn", "make"), REPLAYED, ids=[fn.__name__ for fn, _ in REPLAYED])
def test_function_replays_and_agrees(fn: Callable[..., Any], make: Callable[[int], tuple[Any, ...]]) -> None:
    """A function that a tape can hold runs from the tape, bit for bit."""
    _compare(fn, make, replayed=True)


# ---------------------------------------------------------------------------
# Functions that a tape cannot hold: they run as they would without replay.
# ---------------------------------------------------------------------------

def record_call(x: np.ndarray) -> np.ndarray:
    """Append to a global list (bug 3)."""
    LOG.append(float(x[0]))
    return x * 2.0


def fill_cache(x: np.ndarray) -> np.ndarray:
    """Write to a global dictionary (bug 3)."""
    CACHE["last"] = x[0] + 1.0
    return x * 2.0


def count_calls(x: np.ndarray) -> np.ndarray:
    """Assign to a global variable (bug 3)."""
    global SCALE
    SCALE = SCALE + 0.0
    return x * SCALE


def take_logarithm(x: np.ndarray) -> np.ndarray:
    """Give a value from the data to the `math` module (bug 2)."""
    return x * math.sqrt(x.sum())


def advance(state: dict[str, np.ndarray], dt: float) -> None:
    """Replace an array in a dictionary argument (bug 11)."""
    state["x"] = state["x"] + dt * state["v"]


def extend(parts: list[int], x: np.ndarray) -> np.ndarray:
    """Append to a list argument (bug 11)."""
    parts.append(1)
    return x * 2.0


def swallow(x: np.ndarray) -> np.ndarray:
    """Catch every exception around NumPy calls (bug 12)."""
    try:
        return np.linalg.norm(x) * x
    except Exception:  # noqa: BLE001
        return x * 0.0


def describe_mean(x: np.ndarray) -> str:
    """Print a value into a string (bug 20)."""
    return f"{x.mean():.3f} {x[0]}"


def moments(x: np.ndarray) -> Moments:
    """Return a named tuple (bug 20)."""
    return Moments(x.mean(), x.max() - x.min())


def add_if_same(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ask whether two arguments are one array (bug 24)."""
    if x is y:
        return x + 1.0
    return x + y


def branch_on_data(x: np.ndarray) -> np.ndarray:
    """Choose a branch by the data."""
    if x.sum() > 40.0:
        return x * 2.0
    return x + 1.0


def keep_in_attribute(x: np.ndarray, holder: Any) -> np.ndarray:
    """Set an attribute of an argument (bug 3)."""
    holder.last = x
    return x * 2.0


def compare_before_write(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Use a comparison after its array has changed (bug 15)."""
    mask = x <= 0.0
    x -= y
    return mask


def step_by_table(w: np.ndarray, g: np.ndarray) -> None:
    """Read a global list, whose contents no guard covers (bug 23)."""
    for t in range(6):
        w -= RATES[t] * g


def call_library(x: np.ndarray) -> Any:
    """Pass an array to a function of the standard library (bug 25)."""
    return copy.copy(x) * operator.itemgetter(0)(x)


LEFT_ALONE = [
    (record_call, _vector), (fill_cache, _vector), (count_calls, _vector), (take_logarithm, _vector),
    (advance, lambda call: ({"x": np.zeros(2) + call, "v": np.ones(2)}, 0.5)),
    (extend, lambda call: ([1, 2], np.ones(3) * call)), (swallow, _vector), (describe_mean, _vector),
    (moments, _vector), (add_if_same, _two_vectors), (branch_on_data, _vector),
    (compare_before_write, _two_vectors), (step_by_table, _two_vectors), (call_library, _vector),
]


@pytest.mark.parametrize(("fn", "make"), LEFT_ALONE, ids=[fn.__name__ for fn, _ in LEFT_ALONE])
def test_function_is_left_to_numpy(fn: Callable[..., Any], make: Callable[[int], tuple[Any, ...]]) -> None:
    """A function that a tape cannot hold keeps every effect it has without replay."""
    _compare(fn, make, replayed=False)


def test_side_effects_happen_once_for_each_call() -> None:
    """The body runs once for each call, also in the call that is recorded (bugs 3 and 4)."""
    replay.enable()
    for call in range(CALLS):
        record_call(np.ones(3) * call)
        fill_cache(np.ones(3) * call)
    assert LOG == [float(call) for call in range(CALLS)]
    assert CACHE["last"] == CALLS


def test_attribute_of_an_argument_is_the_array() -> None:
    """No recording object is left in an object that the function was given (bug 20)."""
    holder = types.SimpleNamespace(last=None)
    replay.enable()
    for _ in range(CALLS):
        x = np.ones(3)
        keep_in_attribute(x, holder)
        assert holder.last is x


def test_arguments_do_not_change_when_recording_fails() -> None:
    """A recording that stops half way has written to nothing."""
    def half(x: np.ndarray) -> Any:
        x += 1.0
        return x.tolist()

    _compare(half, _vector, replayed=False)


# ---------------------------------------------------------------------------
# Guards: what changes between two calls.
# ---------------------------------------------------------------------------

def test_dictionary_with_another_key() -> None:
    """A key added after the recording is seen by a function that goes through the dictionary."""
    def total(parts: dict[str, np.ndarray]) -> Any:
        out = np.zeros(3)
        for part in parts.values():
            out = out + part
        return out

    def make(call: int) -> tuple[dict[str, np.ndarray]]:
        names = "ab" if call < 3 else ("abc" if call < 5 else "ba")
        return ({name: np.arange(3.0) * (index + call) for index, name in enumerate(names)},)

    _compare(total, make, replayed=True)


def test_dictionary_in_another_order() -> None:
    """The order of the keys counts, since a sum of floats depends on it."""
    def total(parts: dict[str, np.ndarray]) -> Any:
        out = np.zeros(1)
        for part in parts.values():
            out = out + part
        return out

    values = {"a": np.array([1e16]), "b": np.array([1.0]), "c": np.array([-1e16])}

    def make(call: int) -> tuple[dict[str, np.ndarray]]:
        return ({name: values[name] for name in ("abc" if call < 3 else "acb")},)

    _compare(total, make, replayed=True)


def test_trip_count_beyond_the_array() -> None:
    """A larger count raises NumPy's error, and zero iterations are allowed (bug 16)."""
    def running(a: np.ndarray, n: int) -> np.ndarray:
        s = np.zeros(a.shape[1])
        for k in range(n):
            s += a[k]
        return s

    counts = (4, 4, 4, 3, 12, 0)
    _compare(running, lambda call: (np.ones((8, 5)) * call, counts[call]), replayed=True)


def test_loop_without_an_iteration() -> None:
    """A name that only the loop binds is unbound after no iteration, whatever the tape would answer."""
    def last_minimum(x: np.ndarray, n: int) -> Any:
        for _ in range(n):
            low = (x + 0.5).min()
        kept = low  # noqa: F841
        return x * 2.0

    def add_up(x: np.ndarray, n: int) -> np.ndarray:
        for _ in range(n):
            x += 1.0
        return x

    for fn in (last_minimum, add_up):
        replay.clear()
        counts = [3, 3, 3, 0, 2, 0]
        _compare(fn, lambda call: (np.arange(4.0) + call, counts[call]), replayed=True)


def lag_product(x: np.ndarray) -> Any:
    """Read the element at an index saved in the iteration before."""
    total, prev = 0.0, 0
    for i in range(6):
        total += x[i] * x[prev]
        prev = i
    return total


def first_index(x: np.ndarray) -> tuple[np.ndarray, Any]:
    """Keep the index of the first iteration, and return it as well."""
    first, out = None, np.zeros(6)
    for i in range(6):
        if first is None:
            first = i
        out[i] = x[i] - x[first]
    return out, first


def next_index(x: np.ndarray) -> np.ndarray:
    """Use an expression of the index in the iteration after."""
    out, j = np.zeros(6), 0
    for i in range(5):
        out[i] = x[j] + 1.0
        j = i + 1
    return out


def index_in_tuple(x: np.ndarray) -> np.ndarray:
    """Keep the index in a tuple and as the default of a function."""
    out, kept, read = np.zeros(6), (0,), lambda k=0: k
    for i in range(6):
        out[i] = x[kept[0]] + x[read()]
        kept = (i,)
        read = lambda k=i: k  # noqa: E731
    return out


def index_of_outer_loop(x: np.ndarray) -> np.ndarray:
    """Save the index of an inner loop for the next outer iteration."""
    out, prev = np.zeros(6), 0
    for i in range(4):
        for j in range(5):
            out[j] += x[prev] * x[i]
            prev = j
    return out


def first_row_kept(x: np.ndarray) -> np.ndarray:
    """Keep a view of the first row."""
    a = x.reshape(3, 2).copy()
    first = None
    for i in range(3):
        if first is None:
            first = a[i]
        a[i] = first + 1.0
    return a


def first_row_sum(x: np.ndarray) -> Any:
    """Keep a view of the first row beside a running scalar."""
    a, first, total = x.reshape(3, 2), None, 0.0
    for i in range(3):
        if first is None:
            first = a[i]
        total += (a[i] * first).sum()
    return total


def first_result_kept(x: np.ndarray) -> np.ndarray:
    """Keep the temporary array of the first iteration."""
    a, out, first = x.reshape(3, 2), np.zeros((3, 2)), None
    for i in range(3):
        row = a[i] * 2.0
        if first is None:
            first = row
        out[i] = row + first
    return out


def last_row_read(x: np.ndarray) -> np.ndarray:
    """Read the row of the iteration before."""
    a, out = x.reshape(3, 2), np.zeros((3, 2))
    before = a[0]
    for i in range(3):
        row = a[i]
        out[i] = row - before
        before = row
    return out


@pytest.mark.parametrize("fn", [
    lag_product, first_index, next_index, index_in_tuple, index_of_outer_loop, first_row_kept, first_row_sum,
    first_result_kept, last_row_read], ids=lambda fn: fn.__name__)
def test_value_kept_from_an_earlier_iteration(fn: Callable[..., Any]) -> None:
    """An index, a view or a temporary of an earlier iteration is not read as that of the current one."""
    _compare(fn, _vector, replayed=True)


def select_and_halve(x: np.ndarray) -> np.ndarray:
    """Select from an array and compute on the selection, again and again."""
    kept = x * 1.0
    for _ in range(3):
        kept = kept[kept > 0.1] * 0.5
    return kept


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_selection_made_in_a_loop_has_its_own_length(dtype: type) -> None:
    """A selection returned after a loop has the selected elements and nothing behind them."""
    _compare(select_and_halve, lambda call: (np.random.default_rng(call).standard_normal(12).astype(dtype),),
             replayed=True)


@pytest.mark.parametrize("fn", [
    lambda x: np.isnan(x[:, :3].T), lambda x: np.isfinite(x[:, :3].T), lambda x: np.isinf(x[:, :3].T),
    lambda x: np.signbit(x[:, :3].T), lambda x: np.isnan(x.T), lambda x: x[:, :3].T > 0.0],
    ids=["isnan", "isfinite", "isinf", "signbit", "dense", "greater"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_predicate_of_a_transposed_block(fn: Callable[..., Any], dtype: type) -> None:
    """A mask of an array with gaps, walked across its rows, marks the right elements."""
    def make(call: int) -> tuple[np.ndarray]:
        x = np.random.default_rng(call).standard_normal((41, 5)).astype(dtype)
        x[x > 1.0], x[x < -1.5] = np.nan, np.inf
        return (x,)

    _compare(fn, make, replayed=True)


@pytest.mark.parametrize("fn", [
    lambda x: x.sum(axis=0), lambda x: x.mean(axis=0), lambda x: x.var(axis=0), lambda x: x.T.sum(axis=1)],
    ids=["sum", "mean", "var", "transposed"])
@pytest.mark.parametrize("shape", [(1000, 1), (1000, 2), (1, 1000)])
def test_sum_of_one_column(fn: Callable[..., Any], shape: tuple[int, int]) -> None:
    """A single column is added pairwise, as NumPy does once it has dropped the axis of length 1."""
    _compare(fn, lambda call: (np.random.default_rng(call).standard_normal(shape),), replayed=True)


@pytest.mark.parametrize("fn", [
    lambda a, b: (a.T * 2.0) - b, lambda a, b: b + (a.T * 2.0), lambda a, b: ((a.T * 2.0) - b).sum()],
    ids=["left", "right", "sum"])
@pytest.mark.parametrize("size", [181, 182])
def test_memory_order_of_a_reused_temporary(fn: Callable[..., Any], size: int) -> None:
    """From 256 KiB on NumPy computes in the memory of a temporary, whose order the result then has."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(call)
        return rng.standard_normal((size, size)), rng.standard_normal((size, size))

    # On some builds of CPython 3.14 NumPy reuses temporaries only while a frame evaluator is installed, so the
    # calls to compare with are made with replay on, before anything is recorded.
    replay.enable(warmup=CALLS)
    want = [_outcome(fn, make(call)) for call in range(CALLS)]
    assert [_outcome(fn, make(call)) for call in range(CALLS)] == want


def dot_outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply a column by a row with `np.dot`."""
    return np.dot(a[:, None], b[None, :])


@pytest.mark.parametrize("fn", [
    lambda a, b: a[:, None] @ b[None, :], dot_outer, lambda a, b: a.sum() + (a[:, None] @ b[None, :])], ids=["matmul", "dot", "beside_a_sum"])
@pytest.mark.parametrize("tiny", [1e-200, 1.0])
def test_outer_product_that_underflows(fn: Callable[..., Any], tiny: float) -> None:
    """A negative product too small for a double has the sign that BLAS gives its zero."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = np.arange(1.0, 6.0) + call, -np.arange(1.0, 8.0)
        a[1] *= tiny
        b[2] *= tiny
        return a, b

    # BLAS may give the zeros of this small `np.dot` different signs, and then nothing is recorded.
    recorded = None if fn.__name__ == "dot_outer" else True
    _compare(fn, make, replayed=recorded if tiny == 1.0 else False)


@pytest.mark.parametrize("fn", [
    lambda x: (lambda t: (t, t))((x + 1.0).T), lambda x: (lambda t: [t, t])(x.sum()),
    lambda x: (lambda t: {"a": t, "b": t})(x[0]), lambda x: (lambda t: (t, t))(x + 1.0), lambda x: (x.T, x.T)],
    ids=["view", "scalar", "dictionary", "array", "two_views"])
def test_one_object_returned_twice(fn: Callable[..., Any]) -> None:
    """Two places of a result hold one object exactly when they do in plain NumPy."""
    def same(x: np.ndarray) -> bool:
        result = fn(x)
        first, second = result.values() if isinstance(result, dict) else result
        return first is second

    want = same(np.ones((3, 4)))
    replay.enable()
    assert [same(np.ones((3, 4)) * call) for call in range(CALLS)] == [want] * CALLS


@pytest.mark.parametrize("dtype", [np.complex128, np.float64, np.float32])
def test_selection_by_a_mask_that_is_packed_into_bits(dtype: type) -> None:
    """A two-dimensional mask computed from a view with steps still replays."""
    def select(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x[y.real > 2.5]

    _compare(select, lambda call: (np.ones((4, 5), dtype) * call, np.arange(20.0).reshape(4, 5) + 0j), replayed=True)


def power_into(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Overwrite an array with a power of itself."""
    x[...] = x ** e
    return x


@pytest.mark.parametrize("fn", [lambda x, e: x ** e, lambda x, e: x ** e + 1, power_into], ids=["last", "used", "written"])
def test_integer_to_a_negative_power(fn: Callable[..., Any]) -> None:
    """The `ValueError` of a negative exponent reaches the caller, and the arrays stay as they were."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        exponents = np.arange(6)
        if call >= CALLS - 2:
            exponents[3] = -1
        return np.arange(2, 8) + call, exponents

    _compare(fn, make, replayed=True)


FACTOR = np.float32(1e30)


@pytest.mark.parametrize("fn", [
    lambda x: x * 1e39, lambda x: np.clip(x, 0.0, 1e39), lambda x: np.where(x > 1e39, x, 0.0),
    lambda x: x * (FACTOR * FACTOR)], ids=["times", "clip", "compare", "computed"])
def test_error_of_a_constant_that_was_ignored_while_recording(fn: Callable[..., Any]) -> None:
    """A tape recorded where overflow is ignored does not serve a call that wants to hear of it."""
    x = np.arange(1, 7, dtype=np.float32)
    plain = _twin(fn)
    replay.enable()
    with np.errstate(over="ignore"):
        for _ in range(CALLS):
            fn(x)
        replayed = replay.stats()["hits"]
    with np.errstate(over="raise"):
        for _ in range(CALLS):
            assert _outcome(fn, (x,)) == _outcome(plain, (x,))
    assert replayed > 0


def pad(x: np.ndarray) -> np.ndarray:
    """Write to the elements behind the eighth."""
    x[8:] = 0.0
    return x * 2.0


def test_empty_slice_of_a_read_only_array() -> None:
    """A write to no elements of a read-only array raises, as in NumPy."""
    def make(call: int) -> tuple[np.ndarray]:
        x = np.arange(8.0) + call
        x.flags.writeable = call < CALLS - 2
        return (x,)

    _compare(pad, make, replayed=True)


@pytest.mark.parametrize("fn", [
    lambda x: x[:, :5].reshape(-1), lambda x: x[:, :5].T.reshape(-1), lambda x: x[:, :5].reshape(5, 4) + 1.0],
    ids=["block", "transposed", "used"])
def test_reshape_that_copies(fn: Callable[..., Any]) -> None:
    """A reshape that has to copy returns a view of the copy, which has the old shape."""
    replay.enable()
    for call in range(CALLS):
        x = np.arange(24.0).reshape(4, 6) + call
        want, got = _twin(fn)(x), fn(x)
        assert got.flags.owndata == want.flags.owndata
        assert (got.base is None) == (want.base is None)
        assert got.base is None or got.base.shape == want.base.shape
        assert np.array_equal(got, want)
    assert replay.stats()["hits"] > 0


def scale_one_selected(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multiply the only element that a mask selects."""
    x[y.real > 0.5] *= y[0]
    return x


def scale_one_element(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multiply an array of one element in place."""
    x[:1] *= y[:1]
    return x


def assign_one_product(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute a product of one element and then write it over an operand."""
    x[:1] = x[:1] * y[:1]
    return x


@pytest.mark.parametrize("fn", [
    scale_one_selected, scale_one_element, assign_one_product, lambda x, y: x[:1] * y[:1], lambda x, y: x[:1] * y[0],
    lambda x, y: x[:1, None] * y[:1], lambda x, y: x[:1, None] * y[:1, None], lambda x, y: x[y.real > 0.5] * y[0],
    lambda x, y: x[:1] * y[:1] * x[1:2]],
    ids=["selected", "in_place", "assigned", "arrays", "scalar", "broadcast", "matrices", "selection", "chain"])
def test_complex_product_of_one_element(fn: Callable[..., Any]) -> None:
    """NumPy's loops round a run of one complex element in a way of their own."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(call)
        y = rng.uniform(-1.0, 0.0, 9) + 1j * rng.standard_normal(9)
        y[call] += 1.6
        return rng.standard_normal(9) + 1j * rng.standard_normal(9), y

    _compare(fn, make, replayed=True)


def test_integer_argument_keeps_its_type() -> None:
    """An integer beside an array is a Python number, for every element type (bug 21)."""
    def scale(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        return x + n, n * x

    for dtype in (np.float32, np.uint8, np.int64, np.float64):
        replay.clear()
        _compare(scale, lambda call, dtype=dtype: (np.array([1, 2, 5], dtype) + dtype(call), 3), replayed=True)


def test_scalar_argument_of_every_type() -> None:
    """A scalar argument is guarded by its type and its bits (bug 5)."""
    def shift(x: np.ndarray, c: Any) -> np.ndarray:
        return x * c + c

    scalars = (1, True, 1.0, np.float32(1.0), -0.0, 0.0)
    _compare(shift, lambda call: (np.array([1.0, -2.0, 0.0], np.float32), scalars[call]), replayed=None)


def test_unused_result_still_warns() -> None:
    """A warning or an error of a result that nobody uses is given (bug 27)."""
    def ignored(x: np.ndarray) -> np.ndarray:
        x / (x - x)
        np.negative(x)
        return x + 1.0

    def make(call: int) -> tuple[np.ndarray]:
        return (np.array([1.0, 2.0, 3.0]) + call,)

    _compare(ignored, make, replayed=None)
    with np.errstate(all="ignore"):
        replay.clear()
        _compare(ignored, make, replayed=True)
    replay.enable()
    with np.errstate(all="raise"), pytest.raises(FloatingPointError):
        ignored(np.ones(3))


@pytest.mark.parametrize("fn", [
    lambda x: np.clip(x, -1.0, 2.0), lambda x: np.where(x > 0, x, 1.0), lambda x: x.max(), lambda x: x > 0.5,
    lambda x: np.fmax(x, 0.5), lambda x: np.abs(-x)], ids=["clip", "where", "max", "greater", "fmax", "abs"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nan_in_the_data_still_replays(fn: Callable[..., Any], dtype: type) -> None:
    """An operation that NumPy never warns about runs from the tape when its input holds a NaN."""
    values = np.array([1.5, -2.0, np.nan, 4.0, np.inf, -np.inf, 0.0, -0.0] * 3, dtype)
    _compare(fn, lambda call: (np.roll(values, call),), replayed=True)


def scale_selected(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multiply the elements that a mask selects."""
    x[y.real > -0.5] *= y[0, 0]
    return x


@pytest.mark.parametrize("fn", [
    lambda x, y: np.square(x), lambda x, y: x * y, lambda x, y: x / y, lambda x, y: x * y[0], lambda x, y: y[:, :1] * x,
    lambda x, y: x[::-1] * y, lambda x, y: x[:, ::2] * y[:, 1::2] if x.shape[1] % 2 == 0 else x + y,
    lambda x, y: np.abs(x), lambda x, y: np.exp(x), scale_selected],
    ids=["square", "multiply", "divide", "row", "column", "reversed", "steps", "abs", "exp", "selected"])
@pytest.mark.parametrize("order", ["CC", "FF", "CF"])
@pytest.mark.parametrize("shape", [(4, 5), (3, 17), (6, 4)])
def test_elements_are_divided_into_runs_as_numpy_does(
        fn: Callable[..., Any], order: str, shape: tuple[int, int]) -> None:
    """A complex result has NumPy's last bit, which can depend on where the element lies in its run.

    On x86-64 some of NumPy's loops round one way with vector instructions and another way in the elements left
    over, so an engine that gave the loop each row by itself was wrong in the last digit.
    """
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(call)
        return tuple(np.array(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), order=o)
                     for o in order)

    _compare(fn, make, replayed=True)


@pytest.mark.parametrize("fn", [
    lambda x: x.max(), lambda x: x.min(), lambda x: x.max(axis=0), lambda x: x.min(axis=0), lambda x: x.max(axis=1),
    lambda x: x.min(axis=1), lambda x: x.max(axis=1, keepdims=True), lambda x: np.fmax(x, x[::-1]),
    lambda x: np.fmin(x, x[::-1]), lambda x: np.maximum(x, x[::-1])],
    ids=["max", "min", "max0", "min0", "max1", "min1", "max1k", "fmax", "fmin", "maximum"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("shape", [(4, 5), (3, 17), (6, 40)])
def test_sign_of_a_zero_maximum(fn: Callable[..., Any], dtype: type, order: str, shape: tuple[int, int]) -> None:
    """Of zeros of both signs, the maximum is the one that NumPy's own loop picks."""
    def make(call: int) -> tuple[np.ndarray]:
        rng = np.random.default_rng(call)
        return (np.array(np.where(rng.random(shape) < 0.5, -0.0, 0.0), dtype, order=order),)

    _compare(fn, make, replayed=True)


def test_one_array_as_two_arguments() -> None:
    """A write to one argument is seen through the other."""
    def move(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x += 1.0
        return y * 2.0

    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.arange(4.0) + call
        return (x, x) if call % 2 else (x, x.copy())

    _compare(move, make, replayed=None)


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

def test_threads_see_no_recording_objects() -> None:
    """Functions that share a global array record and replay in several threads at once (bug 13)."""
    # Rows of the shared arrays and threads that fill them.
    rows, workers = 200, 4
    data = np.random.default_rng(0).random((rows, 50))
    want = np.sqrt((data * data).sum(axis=1))
    for _ in range(10):
        out = np.zeros(rows)
        names: dict[str, Any] = {"np": np, "data": data, "out": out}
        exec(  # noqa: S102 - a function with globals of its own, seen by every thread
            "def row(i):\n    return np.sqrt(np.sum(data[i] * data[i]))\n"
            "def work(lo, hi):\n    for i in range(lo, hi):\n        out[i] = row(i)\n", names)
        replay.clear()
        replay.enable()
        size = rows // workers
        threads = [threading.Thread(target=names["work"], args=(k * size, k * size + size)) for k in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert names["data"] is data and names["out"] is out
        np.testing.assert_allclose(out, want, rtol=1e-12)


@pytest.fixture
def second_thread() -> Iterator[None]:
    """Keep another thread alive, so that a tape writes back only what it changed."""
    done = threading.Event()
    thread = threading.Thread(target=done.wait)
    thread.start()
    yield
    done.set()
    thread.join()


@pytest.mark.usefixtures("second_thread")
def test_changed_elements_are_written_back() -> None:
    """Writes to a part of an array, and to all of it, arrive in every memory layout."""
    def update(x: np.ndarray, y: np.ndarray) -> None:
        x[1:, 0] = y[1:, 0] * 2.0
        x[0] += 1.0
        y -= 0.5

    layouts: list[Callable[[np.ndarray], np.ndarray]] = [
        lambda x: x, lambda x: x.T.copy().T, lambda x: x[::-1], lambda x: x[:, ::-2], lambda x: x[::2, 1:]]
    for layout in layouts:
        replay.clear()

        def make(call: int, layout: Callable[[np.ndarray], np.ndarray] = layout) -> tuple[np.ndarray, np.ndarray]:
            # The second axis is longer than one block of the comparison.
            x = np.arange(8.0 * 300).reshape(8, 300) - call
            return layout(x), layout(x * 0.5)

        _compare(update, make, replayed=True)


def test_other_thread_keeps_what_it_writes_to_the_same_array() -> None:
    """A tape that fills one row does not put back old values of a row that another thread fills."""
    # Elements of a row, enough for NumPy to release the interpreter lock for a while, and rounds.
    size, rounds = 400_000, 250
    out = np.zeros((2, size))
    values = np.random.default_rng(0).random(size) + 1.0
    small = np.arange(8.0)

    def fill(out: np.ndarray, x: np.ndarray) -> None:
        out[0, :8] = x * 2.0

    done = threading.Event()

    def keep_filling() -> None:
        while not done.is_set():
            fill(out, small)

    replay.enable()
    for _ in range(CALLS):
        fill(out, small)
    before = replay.stats()["hits"]
    assert before > 0
    thread = threading.Thread(target=keep_filling)
    thread.start()
    lost = 0
    for _ in range(rounds):
        out[1] = 0.0
        np.sqrt(values, out=out[1])
        lost += int(np.any(out[1] == 0.0))
    done.set()
    thread.join()
    assert lost == 0
    assert replay.stats()["hits"] > before


# ---------------------------------------------------------------------------
# Random programs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block", range(BLOCKS))
def test_random_programs_agree(block: int) -> None:
    """Random functions give the same under replay, whether or not a tape holds them."""
    mode = ("warn", "ignore", "raise", "warn")[block % 4]
    hits = 0
    for seed in range(block * PROGRAMS, (block + 1) * PROGRAMS):
        source = replay_programs.ProgramWriter(seed).write()
        pair = []
        for _ in range(2):
            names: dict[str, Any] = {"np": np, "Pair": replay_programs.Pair}
            exec(source, names)  # noqa: S102 - source from the generator
            pair.append(names["f"])
        replay.clear()
        with np.errstate(all=mode):
            for call in range(CALLS):
                replay.disable()
                want = _outcome(pair[0], replay_programs.make_arguments(seed, call))
                replay.enable()
                got = _outcome(pair[1], replay_programs.make_arguments(seed, call))
                assert got == want, f"program {seed}, call {call}, errstate {mode}\n{source}"
        hits += replay.stats()["hits"]
    assert hits > PROGRAMS // 4, "the generator writes hardly any program that replays"
