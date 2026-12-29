"""What replay admits, what its guards compare, and what a trace may do to the program around it.

Each function here once gave another result under replay than without it, or
its trace could be seen from outside. The tests compare a replayed function
with a twin that replay has never seen, call by call. Beside each function
that is left to NumPy there is a common one like it that must still replay.

The rules are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import contextlib
import gc
import signal
import sys
import threading
import time
import types
import warnings
import weakref
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import numpy as np
import pytest

import replay_programs
from hotkernels import lazy, replay
from hotkernels.lazy import fuse, replay_opt
from hotkernels.lazy.replay_surroundings import Surroundings, pass_on_foreign

pytestmark = pytest.mark.skipif(not replay.supported(), reason="replay needs a supported CPython build")

# Calls that are compared: the first is plain, the second is recorded, the rest can replay.
CALLS = 8
# The call before which a test changes something that a tape depends on.
CHANGE = 4
# Seconds after which the alarm of a test goes off. The functions it interrupts run longer.
ALARM_SECONDS = 0.02
# Iterations of a loop that a tape runs for about a tenth of a second.
LONG_TRIPS = 1_000_000
# Repetitions of a test that depends on which addresses new objects get.
ADDRESS_ROUNDS = 10
# Additions of a thread to an array that a tape changes too.
THREAD_ADDITIONS = 10
# Number of the tool that a test registers with `sys.monitoring`. Debuggers, coverage and profilers use others.
MONITORING_TOOL = 3
# NumPy's version as numbers, for what later versions deprecate.
NUMPY_VERSION = tuple(int(part) for part in np.__version__.split(".")[:2])
# Globals that the functions below read. Tests that change one restore it with `monkeypatch`.
NAN = float("nan")
OTHER_NAN = NAN
ZERO = 0.0
UNITS = np.dtype("f8", metadata={"unit": "m"})
LABELLED = np.arange(4.0).astype(UNITS)
imported_sum = np.sum


@pytest.fixture(autouse=True)
def fresh_replay() -> Iterator[None]:
    """Start each test without tapes, and leave replay off."""
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def _describe(value: Any) -> Any:
    """Describe a value to the bit, with the metadata of its dtype.

    Args:
        value: A result or an argument.

    Returns:
        An object that is equal only for values a caller cannot tell apart.
    """
    if isinstance(value, (tuple, list)):
        return (type(value), [_describe(item) for item in value])
    metadata = str(value.dtype.metadata) if isinstance(value, np.ndarray) else None
    return replay_programs.describe(value), metadata


def _outcome(fn: Callable[..., Any], args: tuple[Any, ...], replayed: bool = True) -> tuple[Any, ...]:
    """Call a function and describe everything that a caller can see of it.

    Args:
        fn: The function.
        args: Its arguments, which it may change.
        replayed: Whether replay is on for the call. It is off for all else, so that only `fn` has tapes.

    Returns:
        The result or the exception, the arguments afterwards, and the warnings.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if replayed:
                replay.enable()
            try:
                value = fn(*args)
            finally:
                replay.disable()
            result = ("returned", _describe(value))
        except Exception as error:  # noqa: BLE001 - an exception is a result here
            result = ("raised", type(error), str(error))
    return result, _describe(args), [(item.category, str(item.message), item.filename) for item in caught]


def _compare(fn: Callable[..., Any], make: Callable[[int], tuple[Any, ...]], replayed: bool | None,
             change: Callable[[], None] | None = None, around: Callable[[int], Any] | None = None) -> None:
    """Compare replayed calls of a function with plain ones.

    Args:
        fn: The function.
        make: Makes the arguments of a call from its number. The same number gives equal arguments.
        replayed: Whether a tape must run, must not run, or may do either.
        change: Called once before call `CHANGE`, to alter what the function depends on.
        around: Gives the context manager that a call runs in, from its number.
    """
    plain = types.FunctionType(fn.__code__.replace(co_name=fn.__name__ + "_plain"), fn.__globals__, fn.__name__,
                               fn.__defaults__)
    around = around or (lambda call: np.errstate())
    for call in range(CALLS):
        if call == CHANGE and change is not None:
            change()
        with around(call):
            want = _outcome(plain, make(call), replayed=False)
            got = _outcome(fn, make(call))
        assert got == want, f"{fn.__name__}, call {call}"
    if replayed is not None:
        assert (replay.stats()["hits"] > 0) == replayed, replay.stats()


def _vector(call: int) -> tuple[np.ndarray]:
    """Make one vector whose values differ from call to call."""
    return (np.arange(4.0) + call + 0.25,)


# ---------------------------------------------------------------------------
# Functions as values
# ---------------------------------------------------------------------------

def relu(x: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """Clip an array from below."""
    y = x * 1.0
    y[y < floor] = floor
    return y


def tanh(x: np.ndarray) -> np.ndarray:
    """Give the hyperbolic tangent."""
    return np.tanh(x)


ACTIVATION = relu


def _same_code_as(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Make a second function with the code of another."""
    return types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__)


@pytest.mark.parametrize("fn", [
    lambda x: (relu or tanh)(x),
    lambda x: (relu and tanh)(x),
    lambda x: tanh(x) if tanh else x,
    lambda x: (np.tanh or relu)(x),
    lambda x: x if not np.mean else np.mean(x) * x,
])
def test_a_function_is_true(fn: Callable[..., Any]) -> None:
    """`act = relu or tanh` replays as one tape of the function itself, not only as one of `relu`."""
    _compare(fn, _vector, replayed=True)
    assert replay.stats()["trace_rejects"] == 0


@pytest.mark.parametrize("fn", [
    lambda x: x * (2.0 if ACTIVATION == relu else 3.0),
    lambda x: x * (2.0 if ACTIVATION != relu else 3.0),
    lambda x: x * (2.0 if ACTIVATION in (tanh, relu) else 3.0),
    lambda x: x * {relu: 2.0}.get(ACTIVATION, 3.0),
    lambda x: x * (2.0 if (ACTIVATION, 1) == (relu, 1) else 3.0),
])
def test_two_names_of_one_function_are_equal(fn: Callable[..., Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """A comparison of two global functions gives what it gives for the functions themselves."""
    monkeypatch.setitem(globals(), "ACTIVATION", relu)
    _compare(fn, _vector, replayed=False)
    replay.clear()
    monkeypatch.setitem(globals(), "ACTIVATION", _same_code_as(relu))
    _compare(fn, _vector, replayed=False, change=lambda: monkeypatch.setitem(globals(), "ACTIVATION", relu))


def test_a_function_that_is_only_called_replays() -> None:
    """A helper that is called under two names is on the tape."""
    def fn(x: np.ndarray) -> np.ndarray:
        """Call one function under both of its names."""
        return ACTIVATION(x) + relu(x, floor=1.0)

    _compare(_module_level(fn), _vector, replayed=True)


def test_text_of_a_function_is_that_of_the_real_one() -> None:
    """`str` of a helper shows the address of the helper, not of the recorder's copy."""
    _compare(_module_level(lambda x: (str(relu), x + 1.0)), _vector, replayed=False)


@pytest.mark.parametrize(("fn", "replayed"), [
    (lambda x, pick: np.sum(x) if pick == np.sum else np.mean(x), None),
    (lambda x: x * (2.0 if np.sum == np.sum else 3.0), True),
    (lambda x: x * {np.sum: 2.0, np.mean: 3.0}[np.mean], True),
    (lambda x: x * (2.0 if imported_sum == np.sum else 3.0), True),
    (lambda x: x * (2.0 if imported_sum in (np.mean, np.exp) else 3.0), True),
])
def test_numpy_functions_compare_by_identity(fn: Callable[..., Any], replayed: bool | None) -> None:
    """NumPy's functions can be compared and looked up in a function that is replayed."""
    takes_function = fn.__code__.co_argcount == 2
    _compare(fn, lambda call: (*_vector(call), np.sum) if takes_function else _vector(call), replayed)


def _module_level(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return a function as it is, after checking that it closes over nothing: such a function is not traced."""
    assert fn.__closure__ is None
    return fn


# ---------------------------------------------------------------------------
# A helper that is changed in place
# ---------------------------------------------------------------------------

def _make_helper(source: str, **names: Any) -> dict[str, Any]:
    """Run source in a module of its own.

    Args:
        source: Definitions of `h` and of `f`, which calls it.
        **names: Further globals.

    Returns:
        The globals.
    """
    scope = {"np": np, "__name__": "made_helper", **names}
    exec(source, scope)  # noqa: S102
    return scope


def _set_code(scope: dict[str, Any]) -> None:
    """Give the helper another body, as a tool that reloads a module does."""
    scope["h"].__code__ = _make_helper("def h(x, s=2.0, *, k=1.0): return x - 7.0")["h"].__code__


@pytest.mark.parametrize("change", [
    lambda scope: setattr(scope["h"], "__defaults__", (5.0,)),
    lambda scope: setattr(scope["h"], "__kwdefaults__", {"k": 9.0}),
    lambda scope: scope["h"].__kwdefaults__.update(k=9.0),
    _set_code,
])
@pytest.mark.parametrize("body", ["return h(x) + 1", "return g(x) * 2"])
@pytest.mark.parametrize("attribute", [False, True])
def test_change_of_a_helper_in_place_is_noticed(change: Callable[[dict[str, Any]], None], body: str,
                                                attribute: bool) -> None:
    """Assigning the code or the defaults of a helper takes effect at the next call, also of an inner helper."""
    scope = _make_helper("def h(x, s=2.0, *, k=1.0): return x * s + k\n"
                         "def g(x): return h(x) - 1.0\n"
                         f"def f(x): {body}")
    if attribute:
        scope["h"].note = "a function with an attribute"
    _compare(scope["f"], _vector, replayed=True, change=lambda: change(scope))
    taped = replay.stats()["hits"]
    _outcome(scope["f"], _vector(0))
    assert replay.stats()["hits"] > taped, "the changed helper replays as well"


def test_helper_with_a_numpy_default_is_guarded() -> None:
    """A default that is a NumPy scalar is compared like any other."""
    scope = _make_helper("def h(x, s=np.float64(2.0)): return x * s\ndef f(x): return h(x) + 1")
    _compare(scope["f"], _vector, replayed=True,
             change=lambda: setattr(scope["h"], "__defaults__", (np.float64(5.0),)))


def test_function_that_calls_itself_is_freed() -> None:
    """The guard of a helper does not keep the function alive that owns the tape."""
    scope = _make_helper("def f(x, n=1): return x * 2.0 if n == 0 else f(x, 0) + 1.0")
    _compare(scope["f"], _vector, replayed=True)
    replay.clear()
    code = weakref.ref(scope["f"].__code__)
    for call in range(CALLS):
        scope["f"](*_vector(call))
    scope.clear()
    # The cache of tapes by content holds the tape, but not the code.
    gc.collect()
    assert code() is None


# ---------------------------------------------------------------------------
# A NumPy function that is replaced
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("name", "replacement", "fn"), [
    ("sum", lambda x: 1000.0, lambda x: np.sum(x) * x),
    ("sum", np.mean, lambda x: np.sum(x) * x),
    ("exp", np.sqrt, lambda x: np.exp(x) + 1.0),
    ("pi", 3.0, lambda x: x * np.pi),
    ("zeros_like", np.ones_like, lambda x: np.zeros_like(x) + x),
])
def test_replaced_numpy_attribute_is_used(name: str, replacement: Any, fn: Callable[..., Any],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement in `numpy` is called, whether it is made after the trace or before the first call."""
    _compare(fn, _vector, replayed=True, change=lambda: monkeypatch.setattr(np, name, replacement))
    replay.clear()
    _compare(fn, _vector, replayed=False, change=monkeypatch.undo)
    replay.clear()
    _compare(fn, _vector, replayed=True)


def test_mocked_numpy_function_is_called_each_time() -> None:
    """A spy counts one call for each call of the function, and none for the trace."""
    def fn(x: np.ndarray) -> Any:
        """Sum an array and scale by it."""
        return x * np.sum(x)

    replay.enable()
    for _ in range(CHANGE):
        fn(np.ones(3))
    assert replay.stats()["hits"] > 0
    with mock.patch("numpy.sum", side_effect=np.sum) as spy:
        for _ in range(CALLS):
            fn(np.ones(3))
    assert spy.call_count == CALLS


def test_replaced_function_does_not_matter_to_its_importer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name imported from `numpy` earlier keeps the original function."""
    _compare(lambda x: imported_sum(x) * x, _vector, replayed=True,
             change=lambda: monkeypatch.setattr(np, "sum", np.mean))


def test_unrelated_replacement_leaves_functions_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A program that wraps `np.load` keeps its tapes and gets new ones."""
    monkeypatch.setattr(np, "load", lambda *args: None)
    _compare(lambda x: np.sum(x) * x, _vector, replayed=True)


def test_old_alias_of_a_type_leaves_functions_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Programs written for old versions of NumPy set `np.bool = bool`, which no recorded operation reads."""
    monkeypatch.setattr(np, "bool", bool)
    _compare(lambda x: np.sum(x) * x, _vector, replayed=True)
    _compare(lambda x: x.astype(np.bool), _vector, replayed=None)


def test_alias_that_changes_later_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A function that reads `np.bool` itself is guarded by what the name holds."""
    _compare(lambda x: x.astype(np.bool), _vector, replayed=None, change=lambda: monkeypatch.setattr(np, "bool", int))


def test_another_buffer_size_is_left_to_numpy() -> None:
    """NumPy divides a sum that converts its elements by its buffer, and so rounds by the buffer's size."""
    def make(call: int) -> tuple[np.ndarray]:
        """Make numbers whose sum depends on the order of the additions."""
        return (np.random.default_rng(call).random(30_000, dtype=np.float32),)

    def around(call: int) -> Any:
        """Set another size from the call `CHANGE` on."""
        return _buffer_of(16 if call >= CHANGE else np.getbufsize())

    _compare(lambda x: x.sum(dtype=np.float64), make, replayed=True, around=around)


@contextlib.contextmanager
def _buffer_of(size: int) -> Iterator[None]:
    """Give NumPy a buffer of another size for a while.

    Args:
        size: Its size in elements.
    """
    before = np.setbufsize(size)
    try:
        yield
    finally:
        np.setbufsize(before)


def test_ufunc_of_the_program_is_called_each_time() -> None:
    """A ufunc made with `np.frompyfunc` may have effects, so it is never called in a trace."""
    calls = []

    def note(low: float, high: float) -> float:
        """Count a call."""
        calls.append(low)
        return len(calls) + high

    scope = _make_helper("def f(x): return x + draw(0.0, 1.0)", draw=np.frompyfunc(note, 2, 1))
    replay.enable()
    for call in range(CALLS):
        assert scope["f"](np.zeros(2)).tolist() == [call + 2.0] * 2
    assert len(calls) == CALLS
    _compare(lambda x: x + np.hypot(3.0, 4.0), _vector, replayed=True)


# ---------------------------------------------------------------------------
# Tests of identity
# ---------------------------------------------------------------------------

def _pair_and_flag(call: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Make two arguments that are the same array, and a flag."""
    x = np.arange(3.0) + call
    return x, x, True


@pytest.mark.parametrize("fn", [
    lambda x, y, flag: x + 1.0 if x is (y if flag else None) else x * 3.0,
    lambda x, y, flag: x + 1.0 if x is not (y if flag else None) else x * 3.0,
    lambda x, y, flag: x + 1.0 if (x is (y if flag else True)) == flag else x * 3.0,
])
def test_identity_with_a_conditional_object(fn: Callable[..., Any]) -> None:
    """`x is (y if flag else None)` compares two arrays, although the last constant before it is `None`."""
    _compare(fn, _pair_and_flag, replayed=False)


def test_identity_with_none_replays() -> None:
    """The usual test for a missing argument stays on the tape."""
    scope = _make_helper("def h(x, scale=None): return x * (2.0 if scale is None else scale)\n"
                         "def f(x): return h(x) + h(x, 3.0) if x is not None else 0.0")
    _compare(scope["f"], _vector, replayed=True)


@pytest.mark.parametrize("fn", [
    lambda x, a, b: x * (2.0 if a in (b,) else 3.0),
    lambda x, a, b: x * (2.0 if (a,) == (b,) else 3.0),
    lambda x, a, b: x * (2.0 if [a].count(b) else 3.0),
])
@pytest.mark.parametrize("make_nan", [
    lambda: float("nan"), lambda: complex(0.0, float("nan")), lambda: np.float64("nan"), lambda: np.float32("nan"),
])
def test_containers_tell_one_nan_from_another(fn: Callable[..., Any], make_nan: Callable[[], Any]) -> None:
    """`a in (b,)` is true for one NaN object and false for two, so a guard compares which object it is."""
    one = make_nan()
    _compare(fn, lambda call: (np.ones(2) + call, one, one if call < CHANGE else make_nan()), replayed=None)
    _compare(lambda x, a, b: x * a + b, lambda call: (np.ones(2) + call, one, one), replayed=True)


def test_a_new_nan_on_every_call_replays() -> None:
    """Arithmetic does not show which object a NaN is, so a guard compares only that it is one."""
    _compare(lambda x, a: x * a + x[0], lambda call: (np.ones(2) + call, float("nan")), replayed=True)
    _compare(lambda x, a: _scaled(x, a), lambda call: (np.ones(2) + call, float("nan")), replayed=True)
    _compare(lambda x, a: _scaled_if_listed(x, a), lambda call: (np.ones(2) + call, float("nan")), replayed=None)


def _scaled(x: np.ndarray, factor: float) -> np.ndarray:
    """Multiply an array by a number.

    Args:
        x: The array.
        factor: The number.

    Returns:
        The product.
    """
    return x * factor


def _scaled_if_listed(x: np.ndarray, factor: float) -> np.ndarray:
    """Multiply by a number if it is the very NaN of this module.

    Args:
        x: The array.
        factor: The number.

    Returns:
        The product, or the array plus one.
    """
    return x * factor if factor in (NAN,) else x + 1.0


def test_global_nan_is_compared_by_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard of a global number tells two NaN objects apart as well."""
    _compare(lambda x: x * (2.0 if NAN in (OTHER_NAN,) else 3.0), _vector, replayed=True,
             change=lambda: monkeypatch.setitem(globals(), "OTHER_NAN", float("nan")))


# ---------------------------------------------------------------------------
# Floating-point flags of operations that leave nothing on the tape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["warn", "raise"])
@pytest.mark.parametrize("fn", [
    lambda x, n: x * np.divide(1.0, n),
    lambda x, n: x + np.log(ZERO),
    lambda x, n: x * (np.float64(1.0) / n),
    lambda x, n: x * n * np.float32(1e300),
])
def test_flag_of_a_constant_is_not_forgotten(fn: Callable[..., Any], mode: str) -> None:
    """An operation between constants warns or raises again once the caller stops ignoring it."""
    _compare(fn, lambda call: (*_vector(call), np.float64(0.0)), replayed=True,
             around=lambda call: np.errstate(all="ignore" if call < CHANGE else mode))


def test_ignored_flag_does_not_end_replay() -> None:
    """A caller who ignores a category all the time gets replays, and so does one who ignores underflow."""
    _compare(lambda x: x / (x - x), _vector, replayed=True, around=lambda call: np.errstate(all="ignore"))
    replay.clear()
    _compare(lambda x: x * 1e-200 * 1e-200, _vector, replayed=True)


# ---------------------------------------------------------------------------
# What is left of a trace
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("fn", "wrap"), [
    (lambda x: x * 2.0, lambda x: x),
    (lambda x: x[1:], lambda x: x),
    (lambda x: float(x.sum()) * x, lambda x: x),
    (lambda d: d["w"] * 2.0, lambda x: {"w": x}),
])
def test_argument_is_free_after_the_trace(fn: Callable[..., Any], wrap: Callable[[np.ndarray], Any]) -> None:
    """The caller can resize an array after any call, and the array dies with its last user."""
    gc.disable()
    try:
        replay.enable()
        for _ in range(CALLS):
            x = np.arange(4.0)
            fn(wrap(x))
            x.resize(8)
            alive = weakref.ref(x)
            del x
            assert alive() is None
        assert replay.stats()["hits"] > 0
    finally:
        gc.enable()


@pytest.mark.parametrize("make", [lambda: np.array(["a", "b"]), lambda: np.zeros(5_000_000),
                                  lambda: np.array([None, 1], dtype=object)])
def test_global_array_that_is_not_used_can_be_resized(make: Callable[[], np.ndarray]) -> None:
    """A tape refers in no way to a global array that the trace did not look at, not even weakly."""
    scope = _make_helper("def f(x, use=False):\n    if use or LABELS is None: return LABELS[0]\n    return x * 2.0",
                         LABELS=make())
    _compare(scope["f"], _vector, replayed=True)
    scope["LABELS"].resize(8, refcheck=False)
    assert weakref.getweakrefcount(scope["LABELS"]) == 0
    replay.clear()
    _compare(scope["f"], _vector, replayed=True, change=lambda: scope.update(LABELS=None))


# ---------------------------------------------------------------------------
# Metadata of a dtype
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    lambda x: x[1:], lambda x: x.copy(), lambda x: np.zeros_like(x), lambda x: x + 1.0, lambda x: x.reshape(2, 2),
])
def test_metadata_of_an_argument_is_kept(fn: Callable[..., Any]) -> None:
    """An array whose dtype has metadata is left to NumPy, also when a tape exists for plain arrays."""
    _compare(fn, lambda call: (_vector(call)[0].astype(UNITS),), replayed=False)
    replay.clear()
    _compare(fn, _vector, replayed=True)
    before = replay.stats()["hits"]
    labelled = _vector(0)[0].astype(UNITS)
    assert _outcome(fn, (labelled,)) == _outcome(fn, (labelled,), replayed=False)
    assert replay.stats()["hits"] == before


@pytest.mark.parametrize("fn", [
    lambda x: LABELLED[1:], lambda x: x + LABELLED.copy(), lambda x: x.astype(UNITS), lambda x: np.zeros(3, UNITS),
    lambda x: np.array(x, dtype=UNITS),
])
def test_metadata_of_a_global_is_kept(fn: Callable[..., Any]) -> None:
    """A global array or dtype with metadata is left to NumPy too."""
    _compare(fn, _vector, replayed=False)


# ---------------------------------------------------------------------------
# Exceptions from outside
# ---------------------------------------------------------------------------

class Timeout(Exception):
    """Raised by the alarm of a test."""


def _on_alarm(signum: int, frame: Any) -> None:
    """End whatever runs."""
    raise Timeout("time is up")


def _on_alarm_value_error(signum: int, frame: Any) -> None:
    """End whatever runs with an exception that NumPy raises as well."""
    raise ValueError("time is up")


def _busy(x: np.ndarray) -> np.ndarray:
    """Run for much longer than the alarm waits, since the alarm of a busy machine comes late."""
    for _ in range(1_000_000):
        x = np.sqrt(x * x + 1.0)
    return x


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs an interval timer")
@pytest.mark.skipif(threading.current_thread() is not threading.main_thread(), reason="signals need the main thread")
@pytest.mark.parametrize("handler", [_on_alarm, _on_alarm_value_error])
def test_exception_of_a_signal_handler_reaches_the_caller(handler: Callable[..., None]) -> None:
    """A call that is ended by an alarm ends, also while it is recorded."""
    def calls() -> list[str]:
        """Give the message that each call ends with."""
        ends = []
        for _ in range(CHANGE):
            signal.setitimer(signal.ITIMER_REAL, ALARM_SECONDS)
            try:
                _busy(np.arange(8.0))
                ends.append("returned")
            except (Timeout, ValueError) as error:
                ends.append(str(error))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        return ends

    before = signal.signal(signal.SIGALRM, handler)
    try:
        replay.enable()
        assert calls() == ["time is up"] * CHANGE
        assert replay.stats()["traces"] > 0
    finally:
        signal.signal(signal.SIGALRM, before)


@pytest.mark.parametrize("own", [False, True])
def test_clause_of_the_recorder_passes_on_what_a_handler_raises(own: bool) -> None:
    """An `except` clause of the recorder keeps an error of NumPy and gives back one of the program."""
    def outside() -> None:
        """Raise what a signal handler of the program raises."""
        _on_alarm_value_error(0, None)

    try:
        np.broadcast_shapes((2,), (3,)) if own else outside()
    except ValueError as error:
        # The clause is in this module, which is not the recorder's. Only the frames below it count here.
        caught = error.with_traceback(error.__traceback__.tb_next)
    if own:
        pass_on_foreign(caught)
    else:
        with pytest.raises(ValueError, match="time is up"):
            pass_on_foreign(caught)


def test_alarm_during_the_planning_of_a_tape(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorder tries plans that may be refused. A handler's exception there is not such a refusal."""
    def interrupted(*args: Any) -> Any:
        """Stand for a handler that runs while a plan is compiled."""
        _on_alarm_value_error(0, None)

    monkeypatch.setattr(replay_opt._fused, "compile_program", interrupted)
    x = np.arange(100.0)
    replay.enable()
    assert np.array_equal(_plan_of_three(x), x * 2.0 + x * x - 0.5)
    with pytest.raises(ValueError, match="time is up"):
        _plan_of_three(x)
    replay.disable()


def _plan_of_three(x: np.ndarray) -> np.ndarray:
    """Compute an expression that replay fuses into one program."""
    return x * 2.0 + x * x - 0.5


def test_error_of_a_trace_is_not_taken_for_one_from_outside() -> None:
    """A function that raises gives its own exception, also when it is called while another one is handled."""
    def fn(x: np.ndarray) -> np.ndarray:
        """Add arrays of different lengths."""
        return x + x[1:]

    def call_in_handler(x: np.ndarray) -> Any:
        """Call the function from an `except` block of the program."""
        try:
            raise Timeout("an earlier problem")
        except Timeout:
            return fn(x)

    replay.enable()
    for call in range(CALLS):
        with pytest.raises(ValueError, match="could not be broadcast"):
            call_in_handler(*_vector(call))


# ---------------------------------------------------------------------------
# Objects that run code when they are looked at
# ---------------------------------------------------------------------------

class Watchful:
    """An object that notes each look at it, as a lazily imported module would notice it."""

    # What was asked, in order.
    seen: list[str] = []

    def __getattr__(self, name: str) -> Any:
        """Note an attribute that the object lacks."""
        Watchful.seen.append(name)
        raise AttributeError(name)

    @property
    def __class__(self) -> type:  # type: ignore[override]
        """Note a question for the type, as `isinstance` asks it."""
        Watchful.seen.append("__class__")
        return dict


@pytest.mark.parametrize("as_argument", [False, True])
def test_object_is_not_touched_by_the_trace(as_argument: bool) -> None:
    """An object that the function does not use is not asked for anything."""
    Watchful.seen.clear()
    scope = _make_helper("def f(x, other=1.0):\n    return x * OBJECT.w if x is None else x * 2.0", OBJECT=Watchful())
    replay.enable()
    for call in range(CALLS):
        scope["f"](*_vector(call), *([Watchful()] if as_argument else []))
    assert Watchful.seen == []
    assert (replay.stats()["hits"] > 0) != as_argument


# ---------------------------------------------------------------------------
# Warnings that are not about floating-point numbers
# ---------------------------------------------------------------------------

def set_shape(x: np.ndarray) -> np.ndarray:
    """Set the shape of a new array."""
    y = x * 2.0
    y.shape = (2, 2)
    return y


def invert_flag(x: np.ndarray) -> np.ndarray:
    """Invert a Python truth value, which Python deprecates."""
    flag = x is not None
    return x * ~flag


def drop_imaginary_part(x: np.ndarray) -> np.ndarray:
    """Store complex numbers in a real array."""
    y = np.zeros(4)
    y[:] = x * 1j
    return y


def mean_of_nothing(x: np.ndarray) -> Any:
    """Average an empty selection."""
    return np.mean(x[4:]), x + 1.0


@pytest.mark.parametrize("fn", [set_shape, invert_flag, drop_imaginary_part, mean_of_nothing])
def test_call_gives_its_warnings_once(fn: Callable[..., Any]) -> None:
    """Each call warns as the plain one does, with the user's file, and none of it comes from the trace."""
    quiet = fn is set_shape and NUMPY_VERSION < (2, 5)
    _compare(fn, _vector, replayed=quiet, around=lambda call: np.errstate(all="ignore"))


@pytest.mark.parametrize("fn", [set_shape, invert_flag, drop_imaginary_part, mean_of_nothing])
@pytest.mark.parametrize("before", ["ignore", "default"])
def test_warning_can_become_an_error_later(fn: Callable[..., Any], before: str) -> None:
    """A filter that is set after the first calls applies, even if the warning was shown or ignored before."""
    if fn is set_shape and NUMPY_VERSION < (2, 5):
        pytest.skip("this NumPy gives no warning here")
    replay.enable()
    with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(before)
        for call in range(CALLS):
            fn(*_vector(call))
        assert len(caught) == (0 if before == "ignore" else 1)
        warnings.simplefilter("error")
        for call in range(CALLS):
            with pytest.raises(Warning):
                fn(*_vector(call))


def test_trace_leaves_the_warnings_of_the_process_alone() -> None:
    """During a trace another thread warns as before, and afterwards the filters are what they were."""
    arguments = _vector(0)
    replay.enable()
    filters = warnings.filters
    items = list(filters)
    seen: list[Any] = []

    def look() -> None:
        """Give a warning of NumPy's kind from another thread."""
        with_filters = list(warnings.filters)
        try:
            warnings.warn("from another thread", RuntimeWarning, stacklevel=1)
            seen.append("shown")
        except RuntimeWarning:
            seen.append("raised")
        seen.append(len(with_filters))

    real_record = replay._record

    def record(*args: Any) -> Any:
        """Let the other thread run in the middle of a trace."""
        spec = real_record(*args)
        other = threading.Thread(target=look)
        other.start()
        other.join()
        return spec

    with mock.patch.object(replay, "_record", record), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inner = list(warnings.filters)
        x, = arguments
        for _ in range(CALLS):
            _doubled(x)
        assert warnings.filters == inner
    assert seen == ["shown", len(inner) + 1]
    assert [str(item.message) for item in caught] == ["from another thread"]
    assert warnings.filters is filters and list(filters) == items
    assert replay.stats()["hits"] > 0


def _doubled(x: np.ndarray) -> np.ndarray:
    """Double an array."""
    return x * 2.0


def test_shown_warnings_stay_noted_after_a_trace() -> None:
    """A warning that NumPy's modules showed once is not shown again because of a trace."""
    notes = np._core.fromnumeric.__dict__.setdefault("__warningregistry__", {"version": 0})
    notes["marker"] = True
    try:
        with Surroundings():
            assert "marker" not in np._core.fromnumeric.__warningregistry__
        assert np._core.fromnumeric.__warningregistry__ is notes
        assert notes["marker"]
    finally:
        notes.pop("marker")


def test_lazy_stand_in_of_a_submodule_is_not_numpy() -> None:
    """`lazy.np.linalg` is not taken for `numpy`, whose functions of the same name differ."""
    stand_in = lazy.get_lazy()
    scope = _make_helper("def f(x): return LINALG.outer(x, x) + 0.0", LINALG=stand_in.linalg)
    replay.enable()
    for call in range(CALLS):
        x, = _vector(call)
        assert np.array_equal(np.asarray(scope["f"](x)), np.outer(x, x))
    assert replay.stats()["hits"] == 0


# ---------------------------------------------------------------------------
# Order, identity and surroundings that equal values can hide
# ---------------------------------------------------------------------------

def _run_calls(source: str, arguments: Callable[[int], tuple[Any, ...]], **names: Any) -> tuple[list[Any], int]:
    """Call the function `f` of a new module, with and without replay, and check that nothing differs.

    Args:
        source: Source of the module.
        arguments: Makes the arguments of a call from its number.
        **names: Other globals of the module.

    Returns:
        The results, and how many of the calls were replayed.
    """
    results = []
    for replayed in (False, True):
        scope = {"np": np, **names}
        exec(source, scope)  # noqa: S102 - the source is written in this file
        results.append([_outcome(scope["f"], arguments(call), replayed) for call in range(CALLS)])
    assert results[0] == results[1]
    return results[0], replay.stats()["hits"]


SET_LOOP = "def {name}(x):\n    for k in {{{items}}}:\n        x = x * 0.5 + k\n    return x\n"


def test_two_modules_whose_sets_differ_in_order() -> None:
    """Equal set literals that are iterated in another order make another function."""
    (first, _), (second, hits) = (_run_calls(SET_LOOP.format(name="f", items=items), _vector)
                                  for items in ("0, 8, 16", "16, 8, 0"))
    assert hits > 0
    assert first != second, "the test needs two sets with another order"


def test_helper_defined_again_with_its_set_in_another_order() -> None:
    """A helper with the same set in another order is another helper."""
    results = []
    for replayed in (False, True):
        scope: dict[str, Any] = {"np": np}
        exec(SET_LOOP.format(name="h", items="0, 8, 16") + "def f(x): return h(x * 1.0)", scope)  # noqa: S102
        outcomes = []
        for call in range(CALLS):
            if call == CHANGE:
                exec(SET_LOOP.format(name="h", items="16, 8, 0"), scope)  # noqa: S102
            outcomes.append(_outcome(scope["f"], _vector(call), replayed))
        results.append(outcomes)
    assert results[0] == results[1]
    assert replay.stats()["hits"] > 0


def test_loop_that_turns_a_set_round() -> None:
    """A loop is not recorded once when each iteration sees the same set in another order."""
    source = """
def f(x):
    s = {0, 8, 16}
    for i in range(12):
        x[:] = x * 0.5 + (1.0 if list(s)[0] == 16 else 2.0)
        s = set(list(s)[1:] + list(s)[:1])
    return x
"""
    _, hits = _run_calls(source, _vector)
    assert hits > 0


def test_loop_in_which_nan_objects_change_places() -> None:
    """Two NaNs with the same bits are two states of a loop that looks for them in a container."""
    source = """
def f(x):
    a, b, c = NANS
    third = c
    for i in range(12):
        x[:] = x * 0.5 + (1.0 if a in (third,) else 2.0)
        a, b, c = b, c, a
    return x
"""
    _, hits = _run_calls(source, _vector, NANS=tuple(float("nan") for _ in range(3)))
    assert hits > 0


@pytest.mark.parametrize("result", ["fill", "min(fill, 2.0)", "h(fill)"])
def test_returned_nan_is_the_argument(result: str) -> None:
    """A NaN that a function hands back is the object of this call, which `in` finds in a list."""
    fresh = [float("nan") for _ in range(CALLS)]
    source = f"def h(v): return v\ndef f(x, fill, known):\n    x += 1.0\n    return {result}"
    for objects, replayed in ((fresh, False), ([NAN] * CALLS, True)):
        replay.clear()
        scope: dict[str, Any] = {"np": np}
        exec(source, scope)  # noqa: S102 - the source is written in this file
        replay.enable()
        got = [scope["f"](*_vector(call), objects[call], 1.0) in [objects[call]] for call in range(CALLS)]
        replay.disable()
        assert got == [True] * CALLS
        assert (replay.stats()["hits"] > 0) == replayed


def test_returned_nan_that_the_function_made() -> None:
    """A function that makes a NaN makes another one on each call."""
    scope: dict[str, Any] = {"np": np}
    exec("def f(x, v):\n    x += 1.0\n    return -v", scope)  # noqa: S102 - the source is written in this file
    replay.enable()
    results = [scope["f"](*_vector(call), NAN) for call in range(CALLS)]
    replay.disable()
    assert len({id(value) for value in results}) == CALLS
    # The usual constant stays one object.
    exec("def g(x):\n    x += 1.0\n    return np.nan", scope)  # noqa: S102 - the source is written in this file
    replay.enable()
    assert all(scope["g"](*_vector(call)) is np.nan for call in range(CALLS))
    replay.disable()
    assert replay.stats()["hits"] > 0


def test_loop_that_takes_from_a_set_and_puts_back() -> None:
    """`pop` goes round a set whose order of iteration stays the same, so no two iterations need be equal."""
    source = """
def f(x):
    todo = {2, 4, 5}
    for i in range(12):
        k = todo.pop()
        x[:] = x * 0.5 + (1.0 if k % 2 else 2.0)
        todo.add(k)
        k = None
    return x
"""
    _, hits = _run_calls(source, _vector)
    assert hits > 0


@pytest.mark.parametrize("body", [
    "values[1] = -(values[1] * 1.0); x[i] = values[0]; values[1] = values[1] * 1.0; "
    "values[0] = values[1]; values[0] = -values[0]",
    "x[i] = values[0]; values[0] = -values[0]",
    "x[i] = values[0]; values[0] = -(values[0] * 1.0); values[1] = values[0] * 1.0",
])
def test_nan_that_a_loop_makes_anew(body: str) -> None:
    """A NaN of one iteration may lie where that of the iteration before lay, and still have another sign."""
    source = f"def f(x, v):\n    values = [-v, -v]\n    for i in range(12):\n        {body}\n    return x"
    for _ in range(ADDRESS_ROUNDS):
        replay.clear()
        _, hits = _run_calls(source, lambda call: (np.arange(14.0) + call, NAN))
        assert hits > 0


@pytest.mark.parametrize("result", ["low", "min(low, 1.0)", "(low, 1.0)[0]"])
def test_one_nan_passed_for_two_parameters(result: str) -> None:
    """The trace got one NaN object twice. A later call with two objects gets back the right one."""
    scope: dict[str, Any] = {"np": np}
    exec(f"def f(x, low, high):\n    x += 1.0\n    return {result}", scope)  # noqa: S102 - written in this file
    replay.enable()
    for call in range(CALLS):
        low = NAN if call < CHANGE else float("nan")
        assert scope["f"](*_vector(call), low, NAN) is low
    assert replay.stats()["hits"] > 0


def test_nan_inside_a_returned_frozenset() -> None:
    """Each call of a function that puts a NaN of its own into a set gives another set."""
    scope: dict[str, Any] = {"np": np}
    exec("def f(x, v): return x * 2.0, frozenset((-v,))", scope)  # noqa: S102 - the source is written in this file
    replay.enable()
    results = [scope["f"](*_vector(call), NAN)[1] for call in range(CALLS)]
    assert all(one != other for one, other in zip(results, results[1:]))


def test_slices_with_a_nan() -> None:
    """Python compares two slices as tuples, and so finds one NaN object equal to itself."""
    source = "def f(x, a, b): return x * (1.0 if slice(a) == slice(b) else 2.0)"
    other = float("nan")
    _, hits = _run_calls(source, lambda call: (*_vector(call), NAN, NAN if call < CHANGE else other))
    assert hits > 0


def test_helper_with_other_builtins_than_its_caller() -> None:
    """A helper that was made under other builtins uses those."""
    results = []
    for replayed in (False, True):
        names = {"abs": abs, "float": float}
        scope: dict[str, Any] = {"np": np, "__builtins__": names}
        helper = "def h(x): return x * float(abs(-2.0))\n"
        exec(helper + "def f(x): return h(x) + 1.0", scope)  # noqa: S102 - the source is written in this file
        outcomes = []
        for call in range(CALLS):
            if call == CHANGE:
                scope["__builtins__"] = {**names, "abs": lambda value: 5.0}
                exec(helper, scope)  # noqa: S102 - the source is written in this file
            outcomes.append(_outcome(scope["f"], _vector(call), replayed))
        results.append(outcomes)
    assert results[0] == results[1]
    assert results[0][0] != results[0][-1]
    assert replay.stats()["hits"] > 0


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("first", [0, CHANGE])
def test_monitoring_of_one_function(first: int, nested: bool) -> None:
    """A tool that watches only a helper, or a function inside the hot one, gets each event once."""
    monitoring = sys.monitoring
    source = ("def f(x):\n    h = lambda v: v * 2.0\n    return h(x) + 1.0" if nested else
              "def h(x): return x * 2.0\ndef f(x): return h(x) + 1.0")
    counts = []
    for replayed in (False, True):
        scope: dict[str, Any] = {"np": np}
        exec(source, scope)  # noqa: S102 - the source is written in this file
        watched = (next(c for c in scope["f"].__code__.co_consts if isinstance(c, types.CodeType)) if nested
                   else scope["h"].__code__)
        seen: list[str] = []
        monitoring.use_tool_id(MONITORING_TOOL, "test")
        try:
            monitoring.register_callback(MONITORING_TOOL, monitoring.events.PY_START,
                                         lambda code, offset: seen.append(code.co_name))
            for call in range(CALLS):
                if call == first:
                    monitoring.set_local_events(MONITORING_TOOL, watched, monitoring.events.PY_START)
                _outcome(scope["f"], _vector(call), replayed)
            monitoring.set_local_events(MONITORING_TOOL, watched, 0)
        finally:
            monitoring.free_tool_id(MONITORING_TOOL)
        counts.append(len(seen))
    assert counts == [CALLS - first] * 2


def _long_loop(x: np.ndarray, n: int) -> np.ndarray:
    """Update two elements many times, which a tape does without running Python."""
    for _ in range(n):
        x[0] = x[0] * 0.5 + 1.0
        x[1] = x[0] + x[1] * 0.5
    return x


def _time_of_long_loop() -> float:
    """Record `_long_loop` and give the seconds of one replayed call."""
    replay.enable()
    for _ in range(3):
        started = time.perf_counter()
        _long_loop(np.ones(8), LONG_TRIPS)
    assert replay.stats()["hits"] > 0
    return time.perf_counter() - started


def test_signal_handler_ends_a_long_loop_of_a_tape() -> None:
    """A handler runs while a tape is in a loop, and what it raises ends the call."""
    whole = _time_of_long_loop()
    previous = signal.signal(signal.SIGALRM, _on_alarm)
    x = np.ones(8)
    try:
        started = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, whole / 20)
        with pytest.raises(Timeout):
            _long_loop(x, LONG_TRIPS)
        took = time.perf_counter() - started
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert took < whole / 2


def _count_and_work(total: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    """Add one to a shared counter, then work for long on another array."""
    total[0] += 1.0
    for _ in range(n):
        x[0] = x[0] * 0.5 + 1.0
        x[1] = x[0] + x[1] * 0.5
    return x


def test_writes_of_another_thread_during_a_long_loop_are_kept() -> None:
    """What another thread adds to an argument while a tape runs is not overwritten when the tape ends."""
    replay.enable()
    for _ in range(3):
        _count_and_work(np.zeros(2), np.ones(8), LONG_TRIPS)
    total, hits = np.zeros(2), replay.stats()["hits"]

    def add() -> None:
        """Add to the counter, again and again, while the calls run."""
        for _ in range(THREAD_ADDITIONS):
            time.sleep(0.005)
            total[0] += 1.0

    thread = threading.Thread(target=add)
    thread.start()
    calls = 0
    while thread.is_alive():
        _count_and_work(total, np.ones(8), LONG_TRIPS)
        calls += 1
    thread.join()
    assert replay.stats()["hits"] == hits + calls
    assert total[0] == calls + THREAD_ADDITIONS


def test_planning_grows_with_the_length_of_a_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The work of planning an unrolled loop does not grow with the square of its length."""
    source = """
def f(w, g):
    lr = 0.1
    for t in range(STEPS):
        lr = lr * 0.99
        w = w * 0.999 - lr * g
    return w
"""
    planned: list[int] = []
    plan = fuse.plan_for_outer

    def count(todo: list[Any], **options: Any) -> Any:
        """Note how many operations are planned together, and plan them."""
        planned.append(len(todo))
        return plan(todo, **options)

    monkeypatch.setattr(fuse, "plan_for_outer", count)
    work = {}
    for size in (4, 100):
        for steps in (60, 240):
            planned.clear()
            _, hits = _run_calls(source, lambda call, size=size: (np.ones(size) + call, np.ones(size)), STEPS=steps)
            assert hits > 0
            work[steps] = sum(planned)
        assert 0 < work[240] <= 5 * work[60]
