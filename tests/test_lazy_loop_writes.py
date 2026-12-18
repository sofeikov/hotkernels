"""Transactional writes and writable views for PEP 523 loop replay (#543)."""
from __future__ import annotations

import gc
import sys
import warnings
from typing import Any, Callable, Iterator

import numpy as np
import pytest

from prototypes.lazy import fuse, replay
from prototypes.lazy.programs import corpus

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="transactional loop replay needs a CPython 3.12-3.14 GIL build",
)


@pytest.fixture(autouse=True)
def _clean_replay() -> Iterator[None]:
    """Keep replay clean before and after every test."""
    replay.disable()
    replay.clear()
    fuse.disable()
    yield
    replay.disable()
    replay.clear()
    fuse.disable()


def _same(actual: Any, expected: Any) -> bool:
    """Compare values in type, shape, dtype and exact bytes.

    Args:
        actual: Value from replay.
        expected: Value from plain NumPy.

    Returns:
        True when they match bit-for-bit.
    """
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
                and actual.shape == expected.shape and actual.tobytes() == expected.tobytes())
    if isinstance(expected, tuple):
        return (isinstance(actual, tuple) and len(actual) == len(expected)
                and all(_same(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_same(a, e) for a, e in zip(actual, expected)))
    if isinstance(expected, np.generic):
        return (type(actual) is type(expected)
                and np.asarray(actual).tobytes() == np.asarray(expected).tobytes())
    return type(actual) is type(expected) and actual == expected


def _assert_same(actual: Any, expected: Any, where: str) -> None:
    """Assert two values match bit-for-bit with a context message."""
    assert _same(actual, expected), f"{where}: {actual!r} != {expected!r}"


def test_input_root_mutation_and_return_identity() -> None:
    """Mutating a caller array in place replays bit-exactly and returns the same object."""
    def bump(x: np.ndarray) -> np.ndarray:
        x[0] = x[0] + 5.0
        return x

    base = np.arange(8.0)
    expected_input = base.copy()
    expected = bump(expected_input)
    replay.enable()
    try:
        got = None
        inp = None
        for _ in range(4):
            inp = base.copy()
            got = bump(inp)
            _assert_same(got, expected, "bump result")
            _assert_same(inp, expected_input, "bump input")
            assert got is inp
        st = replay.stats()
        assert st["tapes_compiled"] == 1
        assert st["hits"] >= 2
    finally:
        replay.disable()


def test_mutation_with_none_return_and_global_array() -> None:
    """Mutating loops returning None or mutating a module global commit the staged shadow."""
    def add_inplace(x: np.ndarray) -> None:
        x += 1.0
        return None

    base = np.arange(6.0)
    expected_input = base + 1.0
    replay.enable()
    try:
        for _ in range(4):
            inp = base.copy()
            assert add_inplace(inp) is None
            _assert_same(inp, expected_input, "add_inplace input")
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()

    ns: dict[str, object] = {"np": np, "G": np.arange(4.0)}

    exec(
        "def bump_global(x):\n"
        "    G[0] = G[0] + x[0]\n"
        "    return G\n",
        ns,
    )
    bump_global: Callable[[np.ndarray], np.ndarray] = ns["bump_global"]  # type: ignore[assignment]
    replay.clear()
    replay.enable()
    try:
        for _ in range(4):
            ns["G"][:] = (0.0, 1.0, 2.0, 3.0)
            got = bump_global(np.ones(4))
            assert got is ns["G"]
            _assert_same(got, np.array([1.0, 1.0, 2.0, 3.0]), "global result")
        assert replay.stats()["hits"] >= 2
    finally:
        replay.disable()


def test_writable_strided_offset_and_scalar_views() -> None:
    """In-place updates through static row, strided and N-D scalar views replay bit-exactly."""
    def row_update(a: np.ndarray) -> np.ndarray:
        a[1, 1:-1] += 3.0
        return a

    def strided_update(a: np.ndarray) -> np.ndarray:
        view = a[::2]
        view[1:] *= 2.0
        return a

    def scalar_nd(a: np.ndarray) -> np.ndarray:
        a[1, 1] += a[0, 0]
        a[1, 1] /= 2.0
        return a

    cases = (
        (row_update, np.arange(16.0).reshape(4, 4)),
        (strided_update, np.arange(12.0)),
        (scalar_nd, np.arange(16.0).reshape(4, 4)),
    )
    for func, base in cases:
        replay.clear()
        expected_input = base.copy()
        expected = func(expected_input)
        replay.enable()
        try:
            for _ in range(4):
                inp = base.copy()
                got = func(inp)
                _assert_same(got, expected, f"{func.__name__} result")
                _assert_same(inp, expected_input, f"{func.__name__} input")
            assert replay.stats()["tapes_compiled"] == 1, func.__name__
            assert replay.stats()["hits"] >= 2, func.__name__
        finally:
            replay.disable()


def test_overlapping_views_and_aliased_inputs_fall_back_safely() -> None:
    """Overlapping shifts/reversed views replay bit-exactly while aliased/zero-stride roots fall back."""
    def shift(a: np.ndarray) -> np.ndarray:
        a[1:] += a[:-1]
        return a

    base = np.arange(6.0)
    expected_input = base.copy()
    expected = shift(expected_input)
    replay.enable()
    try:
        for _ in range(4):
            inp = base.copy()
            got = shift(inp)
            _assert_same(got, expected, "shift result")
            _assert_same(inp, expected_input, "shift input")
        assert replay.stats()["hits"] >= 1
    finally:
        replay.disable()

    def set_first(a: np.ndarray, b: np.ndarray) -> float:
        a[0] = 9.0
        return float(b[0])

    replay.clear()
    replay.enable()
    try:
        for _ in range(3):
            a, b = np.zeros(4), np.arange(4.0)
            assert set_first(a, b) == 0.0
            _assert_same(a, np.array([9.0, 0.0, 0.0, 0.0]), "distinct a")
        assert replay.stats()["tapes_compiled"] == 1
        hits_before = replay.stats()["hits"]
        shared = np.arange(4.0)
        got = set_first(shared, shared)
        assert got == 9.0
        _assert_same(shared, np.array([9.0, 1.0, 2.0, 3.0]), "aliased input mutated once")
        assert replay.stats()["hits"] == hits_before
    finally:
        replay.disable()

    # A non-contiguous or reversed input root is shadowed transactionally via strided shadow copy.
    def bump(x: np.ndarray) -> np.ndarray:
        x[0] = x[0] + 1.0
        return x

    replay.clear()
    replay.enable()
    try:
        for _ in range(4):
            rev = np.arange(5.0)[::-1]
            expected_rev = np.arange(5.0)[::-1]
            expected_rev[0] = 5.0
            got = bump(rev)
            _assert_same(got, expected_rev, "reverse result")
            _assert_same(rev, expected_rev, "reverse input")
        assert replay.stats()["hits"] >= 1
    finally:
        replay.disable()

    # A writeable zero-stride broadcast view cannot be shadowed safely and falls back to NumPy.
    def fill_view(x: np.ndarray) -> np.ndarray:
        x[:] = 7.0
        return x

    replay.clear()
    replay.enable()
    try:
        for _ in range(3):
            backing = np.zeros(1, dtype=np.float64)
            zero_stride = np.lib.stride_tricks.as_strided(backing, shape=(4,), strides=(0,), writeable=True)
            got = fill_view(zero_stride)
            _assert_same(got, np.full(4, 7.0), "zero-stride view")
            _assert_same(backing, np.array([7.0]), "zero-stride backing")
        assert replay.stats()["hits"] == 0
    finally:
        replay.disable()


def _capture_call(func: Callable[..., Any], *args: Any) -> tuple[Any, tuple[Any, ...], list[tuple[type, str]], tuple[type, str] | None]:
    """Call a function capturing warnings, exception and mutated arguments."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        error: tuple[type, str] | None = None
        result: Any = None
        try:
            result = func(*args)
        except Exception as exc:  # noqa: BLE001 - contract compares exact exception
            error = (type(exc), str(exc))
    return result, args, [(w.category, str(w.message)) for w in caught], error


def test_mid_loop_warning_exception_rollback_on_compiled_tape() -> None:
    """A compiled mutating tape rolls back on a watched divide flag under warn and raise."""
    def mutate_divide(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        for i in range(x.shape[0]):
            x[i] = x[i] + 1.0
            x[i] = x[i] / y[i]
        return x

    n = 16
    clean = (np.linspace(0.5, 2.0, n), np.ones(n))
    bad = clean[0].copy(), np.ones(n)
    bad[1][n // 2] = 0.0

    replay.enable()
    try:
        for _ in range(2):
            x, y = clean[0].copy(), clean[1].copy()
            mutate_divide(x, y)
        st = replay.stats()
        assert st["tapes_compiled"] == 1
        fpb = st["fp_fallbacks"]
        hits_before = st["hits"]
        assert hits_before == 0  # warm-up calls are before the first hit

        for action in ("warn", "raise"):
            expected_x = bad[0].copy()
            expected_y = bad[1].copy()
            with np.errstate(divide=action):
                exp_res, _, exp_warn, exp_err = _capture_call(mutate_divide, expected_x, expected_y)

            got_x = bad[0].copy()
            got_y = bad[1].copy()
            with np.errstate(divide=action):
                got_res, _, got_warn, got_err = _capture_call(mutate_divide, got_x, got_y)

            assert got_err == exp_err
            if exp_err is None:
                _assert_same(got_res, exp_res, f"{action} result")
            _assert_same(got_x, expected_x, f"{action} input x")
            _assert_same(got_y, expected_y, f"{action} input y")
            assert got_warn == exp_warn
            assert replay.stats()["fp_fallbacks"] > fpb
            fpb = replay.stats()["fp_fallbacks"]
    finally:
        replay.disable()


def test_exception_during_tracing_does_not_double_mutate() -> None:
    """An exception raised while tracing reruns the original call with inputs untouched."""
    def mutate_then_fail(x: np.ndarray) -> np.ndarray:
        x[0] = x[0] + 10.0
        raise FloatingPointError("boom")

    base = np.arange(4.0)
    expected_input = base.copy()
    with pytest.raises(FloatingPointError, match="boom"):
        mutate_then_fail(expected_input)

    replay.enable()
    try:
        for _ in range(3):
            inp = base.copy()
            with pytest.raises(FloatingPointError, match="boom"):
                mutate_then_fail(inp)
            _assert_same(inp, expected_input, "partial input after raise")
    finally:
        replay.disable()


def test_input_refcount_after_transactional_replays() -> None:
    """Repeated mutating replays leave no leaked references to the input or function."""
    def bump(x: np.ndarray) -> np.ndarray:
        x[0] = x[0] + 1.0
        return x

    x = np.zeros(8)
    replay.enable()
    try:
        bump(x)
        bump(x)
        gc.collect()
        rc_x = sys.getrefcount(x)
        rc_f = sys.getrefcount(bump)
        for _ in range(500):
            bump(x)
            x[:] = 0.0
        gc.collect()
        assert sys.getrefcount(x) == rc_x
        assert sys.getrefcount(bump) == rc_f
        assert replay.stats()["hits"] >= 500
    finally:
        replay.disable()


def test_loops_programs_replay_eligible_and_bit_exact() -> None:
    """The `loops.py` programs replay where their loop kinds allow and stay bit-exact."""
    eligible = {"seidel_2d", "syrk", "wdist"}
    for name in ("seidel_2d", "syrk", "wdist", "local_maxima"):
        program = corpus.by_name([name])[0]
        inputs = program.make("small")
        expected = program.run(np, inputs)
        replay.clear()
        replay.enable()
        try:
            got = None
            for _ in range(3):
                got = program.run(np, inputs)
            st = replay.stats()
        finally:
            replay.disable()
        _assert_same(got, expected, name)
        if name in eligible:
            assert st["hits"] > 0, f"{name} did not hit replay: {st}"
            assert st["tapes_compiled"] > 0


def test_dict_input_alternating_dicts_no_stale_cache() -> None:
    """Alternating dict arguments never read or return a stale cached array pointer."""
    def add_one(d: dict[str, np.ndarray]) -> np.ndarray:
        return d["x"] + 1.0

    def bump_and_return(d: dict[str, np.ndarray]) -> np.ndarray:
        d["x"][0] += 1.0
        return d["x"]

    d1 = {"x": np.array([1.0, 2.0, 3.0])}
    d2 = {"x": np.array([100.0, 200.0, 300.0])}
    replay.enable(warmup=1)
    try:
        _assert_same(add_one(d1), np.array([2.0, 3.0, 4.0]), "d1 warmup")
        _assert_same(add_one(d2), np.array([101.0, 201.0, 301.0]), "d2 miss")
        del d2
        gc.collect()
        _assert_same(add_one(d1), np.array([2.0, 3.0, 4.0]), "d1 after d2")

        replay.clear()
        d1b = {"x": np.array([1.0, 2.0, 3.0])}
        d2b = {"x": np.array([100.0, 200.0, 300.0])}
        r1 = bump_and_return(d1b)
        assert r1 is d1b["x"]
        _assert_same(r1, np.array([2.0, 2.0, 3.0]), "d1b mut")
        r2 = bump_and_return(d2b)
        assert r2 is d2b["x"]
        _assert_same(r2, np.array([101.0, 200.0, 300.0]), "d2b mut")
        del r2, d2b
        gc.collect()
        r3 = bump_and_return(d1b)
        assert r3 is d1b["x"]
        _assert_same(r3, np.array([3.0, 2.0, 3.0]), "d1b mut after d2b")
    finally:
        replay.disable()
