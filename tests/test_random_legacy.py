"""Exact values, exact `get_state()`, and hook safety for the legacy `np.random.rand` and `np.random.randn`."""
from __future__ import annotations

import pickle
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import hotkernels
from test_random_hooks import LOCK_LIMIT, LOCK_WAIT, _Interrupted, _lock_held

# Draw count of the long streams, odd so that `randn` leaves a value behind.
STREAM_N = 10_000_001
STREAM_SEED = 645
# Fewest elements the hooks take (LEGACY_RANDOM_SAMPLE_MIN_N and
# LEGACY_STANDARD_NORMAL_MIN_N in hook_random.c).
MIN_N = 256
# Words of MT19937's state, and what `pos` is when all are used.
STATE_WORDS = 624
SAMPLE = "legacy_random_sample_f64"
NORMAL = "legacy_standard_normal_f64"
# The hooked methods as users call them, with the loop that serves each.
METHODS = (("rand", SAMPLE), ("randn", NORMAL))
# Element counts around the threshold, and around one and two blocks of state for
# either method: 312 doubles, or about 245 normal values.
EDGE_SIZES = (*range(MIN_N - 2, MIN_N + 10), 311, 312, 313, 623, 624, 625, 1023, 4099)
# What a state can keep for the next normal draw: nothing, a value, a negative
# zero, and two states that only `set_state` makes, a value that is not flagged
# and a flag other than 0 and 1.
KEPT = ((0, 0.0), (1, 0.75), (1, -0.0), (0, 0.5), (2, 0.25))
# Threads, draws of each, and elements of a draw in the test of a shared generator.
THREAD_COUNT = 4
THREAD_REPS = 64
THREAD_DRAW_SIZE = 501

# A generator's state: the words, the position, and the kept normal value.
State = tuple[bytes, int, int, bytes]
# A call on a `RandomState`.
Call = Callable[[np.random.RandomState], object]


@pytest.fixture(autouse=True)
def _keep_global_state() -> Iterator[None]:
    """Give the global `np.random` its generator and state back after each test."""
    generator = np.random.get_bit_generator()
    state = np.random.get_state(legacy=False)
    yield
    np.random.set_bit_generator(generator)
    np.random.set_state(state)


def _state(generator: np.random.RandomState) -> State:
    """Return the whole state of a generator on MT19937, comparable with `==`.

    Args:
        generator: The generator.
    """
    _, key, pos, has_gauss, gauss = generator.get_state()
    return key.tobytes(), pos, has_gauss, np.float64(gauss).tobytes()


def _generator(seed: int, odd: bool = False) -> np.random.RandomState:
    """Return a seeded generator.

    Args:
        seed: The seed.
        odd: Whether to start at an odd word, 623, as `np.random` does until it is
            seeded. Then one double in each block straddles a twist.
    """
    return np.random.RandomState(np.random.MT19937(seed) if odd else seed)


def _describe(result: object) -> tuple[object, ...]:
    """Return the type, layout, and bytes of what a draw returned.

    Args:
        result: An array or a scalar.
    """
    array = np.asarray(result)
    return type(result), array.dtype, array.shape, array.strides, array.tobytes()


def _run(call: Call, generator: np.random.RandomState) -> tuple[object, object]:
    """Run `call` and describe its result or error, and the state after it.

    Args:
        call: The call.
        generator: What it draws from.
    """
    try:
        outcome = _describe(call(generator))
    except Exception as error:  # NumPy's own error is the expected outcome of some calls.
        outcome = (type(error), str(error))
    state = generator.get_state(legacy=False)
    return outcome, repr({**state, "state": {name: np.asarray(value).tolist() for name, value in state["state"].items()}})


def _served() -> dict[str, int]:
    """Return how many calls each of the two loops has served."""
    counts = {row.name: row.calls for row in hotkernels.report().kernels}
    return {name: counts[name] for name in (SAMPLE, NORMAL)}


def _check_calls(checks: list[tuple[str, Call, str | None]],
                 make: Callable[[bool], np.random.RandomState] = lambda odd: _generator(STREAM_SEED, odd)) -> None:
    """Compare calls with and without hotkernels, from an even and an odd position.

    Args:
        checks: For each call its name, the call, and the loop that must serve it,
            or None when it is NumPy's.
        make: Returns the generator, given whether it starts at an odd position.
    """
    hotkernels.uninstall()
    expected = {(name, odd): _run(call, make(odd)) for name, call, _ in checks for odd in (False, True)}
    with hotkernels.enabled():
        for name, call, kernel in checks:
            for odd in (False, True):
                before = _served()
                assert _run(call, make(odd)) == expected[name, odd], (name, odd)
                after = _served()
                assert {key for key in after if after[key] > before[key]} == ({kernel} if kernel else set()), (name, odd)


@pytest.mark.parametrize(("method", "kernel"), METHODS)
@pytest.mark.parametrize("odd", (False, True))
def test_long_streams(method: str, kernel: str, odd: bool) -> None:
    """Verify values and state of 10 million elements in one call, and of short draws after it.

    Args:
        method: `"rand"` or `"randn"`.
        kernel: The loop that must serve it.
        odd: Whether the generator starts at an odd position.
    """
    def draw() -> tuple[np.ndarray, State, np.ndarray, State]:
        """Return the draw, the state after it, a draw that uses the kept value, and the last state."""
        generator = _generator(STREAM_SEED, odd)
        values = getattr(generator, method)(STREAM_N)
        after = _state(generator)
        return values, after, generator.randn(3), _state(generator)

    hotkernels.uninstall()
    expected = draw()
    with hotkernels.enabled():
        got = draw()
        assert _served()[kernel] == 1
    assert np.array_equal(got[0].view(np.uint64), expected[0].view(np.uint64))
    assert got[1] == expected[1]
    assert got[2].tobytes() == expected[2].tobytes()
    assert got[3] == expected[3]


@pytest.mark.parametrize(("method", "kernel"), METHODS)
def test_every_position_and_kept_value(method: str, kernel: str) -> None:
    """Verify draws from each of the 625 positions, with every kind of kept value.

    Args:
        method: `"rand"` or `"randn"`.
        kernel: The loop that must serve every draw.
    """
    key = np.random.RandomState(STREAM_SEED).get_state()[1]
    sizes = (MIN_N, MIN_N + 1, 700)

    def draw() -> list[tuple[bytes, State]]:
        """Return the bytes of each draw, and the state after it."""
        generator = np.random.RandomState(0)
        results = []
        for pos in range(STATE_WORDS + 1):
            for has_gauss, gauss in KEPT:
                for n in sizes:
                    generator.set_state(("MT19937", key, pos, has_gauss, gauss))
                    values = getattr(generator, method)(n)
                    results.append((values.tobytes(), _state(generator)))
        return results

    hotkernels.uninstall()
    expected = draw()
    with hotkernels.enabled():
        got = draw()
        assert _served()[kernel] == len(got)
    for index, (one, other) in enumerate(zip(got, expected, strict=True)):
        assert one == other, (index // (len(KEPT) * len(sizes)), KEPT[index // len(sizes) % len(KEPT)], index % len(sizes))


def test_sizes_around_the_threshold() -> None:
    """Verify values and state at sizes around the threshold and around whole blocks."""
    _check_calls([(f"{method}({n})", lambda g, m=method, n=n: getattr(g, m)(n), kernel if n >= MIN_N else None)
                  for method, kernel in METHODS for n in EDGE_SIZES])


@pytest.mark.parametrize("seed", (0, 1, 42, 645))
def test_chains_of_mixed_draws(seed: int) -> None:
    """Verify a chain of served draws, draws that NumPy makes, and changes of the state.

    Args:
        seed: Seed of the generator, and of the order of the steps.
    """
    steps: tuple[Call, ...] = (
        lambda g: g.rand(257), lambda g: g.randn(301), lambda g: g.randn(16, 20), lambda g: g.rand(2, 3, 50),
        lambda g: g.randn(), lambda g: g.rand(), lambda g: g.randn(5), lambda g: g.rand(1000), lambda g: g.randn(1000),
        lambda g: g.randint(0, 10, 7), lambda g: g.randint(0, 2**32, 3, dtype=np.uint32), lambda g: g.normal(1.0, 2.0, 301),
        lambda g: g.uniform(-1.0, 1.0, 300), lambda g: g.permutation(50), lambda g: g.standard_exponential(33),
        lambda g: g.standard_gamma(2.5, 40), lambda g: g.bytes(5), lambda g: g.seed(seed + 1),
        lambda g: g.set_state(g.get_state()), lambda g: g.set_state(pickle.loads(pickle.dumps(g)).get_state()),
    )

    def run() -> list[tuple[object, object]]:
        """Return what each step returned and left behind."""
        order = np.random.default_rng(seed).integers(0, len(steps), 300).tolist()
        generator = _generator(seed, odd=seed % 2 == 1)
        return [_run(steps[index], generator) for index in order]

    hotkernels.uninstall()
    expected = run()
    with hotkernels.enabled():
        assert run() == expected
        assert all(_served().values())


# Spellings that reach a loop.
SPELLINGS: dict[str, tuple[Call, str]] = {
    "rand": (lambda g: g.rand(500), SAMPLE),
    "rand, 2D": (lambda g: g.rand(20, 25), SAMPLE),
    "random": (lambda g: g.random(500), SAMPLE),
    "random, size=": (lambda g: g.random(size=(20, 25)), SAMPLE),
    "random_sample": (lambda g: g.random_sample(500), SAMPLE),
    "random_sample, size=": (lambda g: g.random_sample(size=(5, 10, 10)), SAMPLE),
    "random_sample, unbound": (lambda g: np.random.RandomState.random_sample(g, 500), SAMPLE),
    "randn": (lambda g: g.randn(501), NORMAL),
    "randn, 2D": (lambda g: g.randn(20, 25), NORMAL),
    "standard_normal": (lambda g: g.standard_normal(500), NORMAL),
    "standard_normal, size=": (lambda g: g.standard_normal(size=(20, 25)), NORMAL),
    "standard_normal, unbound": (lambda g: np.random.RandomState.standard_normal(g, 501), NORMAL),
    "choice with p": (lambda g: g.choice(1000, 500, p=np.arange(1.0, 1001.0) / 500500.0), SAMPLE),
}

# Calls NumPy must serve, results and errors alike.
CALLS_LEFT: dict[str, Call] = {
    "rand()": lambda g: g.rand(),
    "randn()": lambda g: g.randn(),
    "random_sample, size=None": lambda g: g.random_sample(None),
    "random_sample, size=()": lambda g: g.random_sample(()),
    "standard_normal, size=()": lambda g: g.standard_normal(()),
    "random_sample, size=0": lambda g: g.random_sample(0),
    "standard_normal, size=(0, 300)": lambda g: g.standard_normal((0, 300)),
    "rand, negative": lambda g: g.rand(-1),
    "randn, two negatives": lambda g: g.randn(-2, -200),
    "random_sample, list": lambda g: g.random_sample([20, 20]),
    "standard_normal, list": lambda g: g.standard_normal([20, 20]),
    "random_sample, NumPy integer": lambda g: g.random_sample(np.int64(500)),
    "rand, float": lambda g: g.rand(500.0),
    "randn, str": lambda g: g.randn("500"),
    "random_sample, True": lambda g: g.random_sample(True),
    "rand, too large to index": lambda g: g.rand(2**32, 2**32),
    "randn, too large to allocate": lambda g: g.randn(2**58),
    "random_sample, unknown argument": lambda g: g.random_sample(500, dtype=np.float32),
    "standard_normal, out=": lambda g: g.standard_normal(500, out=np.empty(500)),
    "random_sample, two arguments": lambda g: g.random_sample(500, 500),
    "random_sample, given twice": lambda g: g.random_sample(500, size=500),
    "normal": lambda g: g.normal(size=500),
    "uniform": lambda g: g.uniform(size=500),
    "choice": lambda g: g.choice(1000, 500),
}


def test_spellings() -> None:
    """Verify which loop serves each spelling, its values, and its state."""
    _check_calls([(name, call, kernel) for name, (call, kernel) in SPELLINGS.items()])


def test_calls_left_to_numpy() -> None:
    """Verify each declined call gives NumPy's own result or error, and its state."""
    _check_calls([(name, call, None) for name, call in CALLS_LEFT.items()])


class _RandomStateSubclass(np.random.RandomState):
    """A subclass of RandomState, which the hooks must leave to NumPy."""


class _MT19937Subclass(np.random.MT19937):
    """A subclass of MT19937, which the hooks must leave to NumPy."""


# The bit generators that `_replaced` took the last reference from. The
# generator still draws from their memory.
ORIGINALS: list[np.random.MT19937] = []


def _replaced(odd: bool) -> np.random.RandomState:
    """Return a generator whose public attribute names another MT19937 than the one it draws from.

    Args:
        odd: Whether the other generator starts at an odd position too.
    """
    generator = _generator(STREAM_SEED, odd)
    ORIGINALS.append(generator._bit_generator)
    generator._bit_generator = np.random.MT19937(1)
    return generator


@pytest.mark.parametrize("make", (
    lambda odd: _RandomStateSubclass(np.random.MT19937(3) if odd else 3),
    lambda odd: np.random.RandomState(_MT19937Subclass(3)),
    lambda odd: np.random.RandomState(np.random.PCG64(3)),
    lambda odd: np.random.RandomState(np.random.SFC64(3)),
    lambda odd: np.random.RandomState(np.random.Philox(3)),
    _replaced,
), ids=("subclass", "MT19937 subclass", "PCG64", "SFC64", "Philox", "replaced attribute"))
def test_other_generators_left_to_numpy(make: Callable[[bool], np.random.RandomState]) -> None:
    """Verify that only an exact RandomState that draws from an exact MT19937 is taken.

    Args:
        make: Returns the generator, given whether it starts at an odd position.
    """
    _check_calls([(method, lambda g, m=method: (getattr(g, m)(500), getattr(g, m)(501))[1], None)
                  for method, _ in METHODS], make)


@pytest.mark.parametrize("method", [method for method, _ in METHODS])
def test_signal_while_waiting_for_the_lock(method: str) -> None:
    """Verify an exception from a signal handler ends a draw that waits for the lock, as in NumPy.

    Args:
        method: The method that draws.
    """

    def interrupt(signum: int, frame: object) -> None:
        """Raise, as Python's own handler of Ctrl-C does."""
        raise _Interrupted

    generator = _generator(STREAM_SEED)
    before = _state(generator)
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        with hotkernels.enabled(), _lock_held(generator._bit_generator.lock) as release:
            # If the exception is lost, the draw returns once the lock is free.
            fallback = threading.Timer(5 * LOCK_WAIT, release.set)
            fallback.start()
            signal.setitimer(signal.ITIMER_REAL, LOCK_WAIT)
            with pytest.raises(_Interrupted):
                getattr(generator, method)(MIN_N)
            fallback.cancel()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert _state(generator) == before


@pytest.mark.parametrize("method", [method for method, _ in METHODS])
def test_uninstall_while_a_draw_waits_for_the_lock(method: str) -> None:
    """Verify a draw that declines after `uninstall()` still reaches NumPy.

    The global generator is replaced while the draw waits, so the hook declines
    once it has the lock, and NumPy draws from the new one.

    Args:
        method: The function of `np.random` that draws.
    """
    hotkernels.uninstall()
    expected = getattr(_generator(STREAM_SEED, odd=True), method)(MIN_N)
    np.random.set_bit_generator(np.random.MT19937(STREAM_SEED + 1))
    with ThreadPoolExecutor(max_workers=1) as pool:
        hotkernels.install()
        try:
            with _lock_held(np.random.get_bit_generator().lock):
                draw = pool.submit(getattr(np.random, method), MIN_N)
                time.sleep(LOCK_WAIT)
                np.random.set_bit_generator(np.random.MT19937(STREAM_SEED))
                hotkernels.uninstall()
        finally:
            hotkernels.uninstall()
        got = draw.result(LOCK_LIMIT)
    assert got.tobytes() == expected.tobytes()


def _global_program() -> list[tuple[object, ...]]:
    """Use the global `np.random` the way old programs do, and return what every step gave."""
    results = []

    def record(value: object) -> None:
        """Note a value and the global state after it."""
        state = np.random.get_state(legacy=False)
        results.append((_describe(value), state["bit_generator"], repr(state["state"]), state["has_gauss"], state["gauss"]))

    np.random.seed(42)
    for function in (np.random.rand, np.random.random, np.random.random_sample, np.random.ranf, np.random.sample,
                     np.random.randn, np.random.standard_normal, np.random.randn):
        record(function(333))
    saved = np.random.get_state()
    record(np.random.randn(301))
    record(np.random.randn(301))
    np.random.set_state(saved)
    record(np.random.randn(20, 20))
    # Seeding drops the kept value.
    record(np.random.randn(301))
    np.random.seed(7)
    record(np.random.randn(300))
    # Another MT19937, one that is not, and the first again.
    first = np.random.get_bit_generator()
    np.random.set_bit_generator(np.random.MT19937(5))
    record(np.random.randn(301))
    np.random.set_bit_generator(np.random.PCG64(5))
    record(np.random.randn(301))
    record(np.random.rand(301))
    np.random.set_bit_generator(first)
    record(np.random.rand(301))
    # A generator that shares the global one's bits.
    record(np.random.Generator(first).random(300))
    record(np.random.randn(301))
    copied = pickle.loads(pickle.dumps(np.random.mtrand._rand))
    record(copied.randn(301))
    record(np.random.randn(301))
    return results


def test_global_generator() -> None:
    """Verify `seed`, `get_state`, `set_state`, `set_bit_generator` and pickling between draws of `np.random`."""
    hotkernels.uninstall()
    captured = np.random.randn
    expected = _global_program()
    np.random.seed(3)
    expected_captured = captured(400).tobytes()
    with hotkernels.enabled():
        assert _global_program() == expected
        counts = _served()
        assert counts == {SAMPLE: 6, NORMAL: 12}
        np.random.seed(3)
        # A bound method from before install().
        assert captured(400).tobytes() == expected_captured
        assert _served()[NORMAL] == counts[NORMAL] + 1


def test_install_leaves_the_global_state_alone() -> None:
    """Verify that the layout check and the probes of `install()` do not draw from `np.random`."""
    hotkernels.uninstall()
    np.random.seed(1)
    np.random.randn(3)
    before = np.random.get_state(legacy=False)
    with hotkernels.enabled():
        hotkernels.report()
    after = np.random.get_state(legacy=False)
    assert repr(before) == repr(after)


@pytest.mark.parametrize(("method", "kernel"), METHODS)
def test_threads_share_a_generator(method: str, kernel: str) -> None:
    """Verify that draws of several threads from one generator are whole pieces of its stream.

    Args:
        method: `"rand"` or `"randn"`.
        kernel: The loop that must serve every draw.
    """
    hotkernels.uninstall()
    total = THREAD_COUNT * THREAD_REPS
    reference = np.random.RandomState(STREAM_SEED)
    pieces = [getattr(reference, method)(THREAD_DRAW_SIZE).tobytes() for _ in range(total)]
    shared = np.random.RandomState(STREAM_SEED)

    def worker(_: int) -> list[bytes]:
        """Return the bytes of each draw of one thread."""
        return [getattr(shared, method)(THREAD_DRAW_SIZE).tobytes() for _ in range(THREAD_REPS)]

    with hotkernels.enabled():
        with ThreadPoolExecutor(max_workers=THREAD_COUNT) as pool:
            drawn = [piece for pieces_of_one in pool.map(worker, range(THREAD_COUNT)) for piece in pieces_of_one]
        assert _served()[kernel] == total
    assert sorted(drawn) == sorted(pieces)
    assert _state(shared) == _state(reference)
