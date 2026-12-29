"""Safety of the replay engine: a tape may stand in for a call only when the result is NumPy's.

Each test compares a replayed call bit for bit with plain NumPy, and reads the replay counters to
prove that the tape ran, or that it stood aside. The rules are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import builtins
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import hotkernels
import hotkernels.replay as hk_replay
from hotkernels.lazy import replay_admission

pytestmark = pytest.mark.skipif(
    not hotkernels.replay.supported(),
    reason="PEP 523 replay targets CPython 3.12-3.14 GIL builds",
)

_replay = hk_replay._replay

# Calls that warm a function up and have it traced: the second call is the one that is traced.
WARM_CALLS = 3
# Seconds to wait for another thread before a test gives up.
THREAD_TIMEOUT = 60.0
# Seconds before a subprocess that stresses the threads counts as stuck.
SUBPROCESS_TIMEOUT = 240.0
# Settings of the allocators of macOS and glibc that overwrite freed memory, so that a use after a
# free ends the process instead of reading the old contents.
FREED_MEMORY_IS_OVERWRITTEN = {"MallocScribble": "1", "MALLOC_PERTURB_": "85"}
# An index that no array of these tests holds, but whose byte offset still fits in 64 bits.
FAR_INDEX = 1 << 40

SpecEdit = Callable[[dict[str, Any]], None]


@pytest.fixture(autouse=True)
def _clean_replay() -> Iterator[None]:
    """Start and end every test without hooks and without tapes.

    Yields:
        Nothing; the test runs in between.
    """
    hotkernels.uninstall()
    hotkernels.replay.clear()
    yield
    hotkernels.uninstall()
    hotkernels.replay.clear()


def _assert_same(actual: Any, expected: Any) -> None:
    """Assert that two results have the same type, dtype, shape and bits.

    Args:
        actual: Result of the replayed call.
        expected: Result of plain NumPy.
    """
    if isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_same(a, e)
        return
    assert type(actual) is type(expected)
    if isinstance(expected, (np.ndarray, np.generic)):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    else:
        assert repr(actual) == repr(expected)


def _hits() -> int:
    """Return the number of calls that a tape has answered."""
    return hotkernels.replay.stats()["hits"]


def _warm(fn: Callable[..., Any], make_args: Callable[[], tuple[Any, ...]]) -> None:
    """Call `fn` until a tape answers it, and assert that one does.

    Args:
        fn: Function to trace; replay must be enabled.
        make_args: Builds new arguments for each call.
    """
    for _ in range(WARM_CALLS):
        fn(*make_args())
    args = make_args()  # built before the count: a tape can answer `make_args` too
    before = _hits()
    fn(*args)
    assert _hits() == before + 1, f"no tape answered {fn.__name__}: {hotkernels.replay.stats()}"


def _check_replayed(fn: Callable[..., Any], *args: Any) -> None:
    """Compare the calls that a tape answers with plain NumPy.

    Args:
        fn: Function to trace.
        *args: Its arguments; the function must not change them.
    """
    want = fn(*args)
    with hotkernels.enabled(replay=True):
        _warm(fn, lambda: args)
        before = _hits()
        _assert_same(fn(*args), want)
        assert _hits() == before + 1


def _edit_specs(monkeypatch: pytest.MonkeyPatch, edit: SpecEdit) -> list[bool]:
    """Change every tape specification on its way to the engine.

    Args:
        monkeypatch: Pytest fixture that undoes the change.
        edit: Changes a private copy of the specification in place.

    Returns:
        List that receives the engine's answer to each registration.
    """
    register = _replay.register_tape
    answers: list[bool] = []

    def _register(code: Any, spec: dict[str, Any]) -> bool:
        """Edit `spec` and register it.

        Args:
            code: Code object of the traced function.
            spec: Tape specification from the tracer.

        Returns:
            True when the engine accepted the tape.
        """
        own = dict(spec)
        for part in ("bufs", "inputs", "ops", "rets"):
            own[part] = [dict(item) for item in spec[part]]
        edit(own)
        answers.append(register(code, own))
        return answers[-1]

    monkeypatch.setattr(_replay, "register_tape", _register)
    return answers


# --------------------------------------------------------------------------------------------------
# Scalars are read in their own type
# --------------------------------------------------------------------------------------------------

X64 = np.array([5.0, 6.0, 7.5, -2.0])


def _sub_right(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Subtract a traced scalar from an array."""
    return x - y.min()


def _sub_left(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Subtract an array from a traced scalar."""
    return y.min() - x


def _fused_two(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Use a traced scalar in an expression that is fused."""
    return (x - y.min()) * x + x


def _fill(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fill an array with a traced scalar."""
    out = np.zeros_like(x)
    out[:] = y.max()
    return out


def _set_one(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Store a traced scalar in one element."""
    out = x.copy()
    out[1] = y.max()
    return out


def _add_one(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Add a traced scalar to one element."""
    out = x.copy()
    out[1] += y.max()
    return out


def _where(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Choose between an array and a traced scalar."""
    return np.where(x > 0.0, x, y.min())


def _masked(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compare with a traced scalar and assign through the mask."""
    out = x.copy()
    out[out > y.min()] = 0.0
    return out


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8, np.float32, np.bool_])
@pytest.mark.parametrize(
    "fn", [_sub_right, _sub_left, _fused_two, _fill, _set_one, _add_one, _where, _masked],
)
def test_scalar_slot_is_converted_from_its_type(fn: Callable[..., Any], dtype: type) -> None:
    """A scalar that a tape computes in another type than float64 keeps its value in the next operation."""
    _check_replayed(fn, X64, np.array([3, 5, 7]).astype(dtype))


@pytest.mark.parametrize("size", [8, 40_000])
def test_integer_scalar_reaches_a_fused_expression(size: int) -> None:
    """An integer minimum is used by its value in small and in large fused expressions."""
    x = np.random.default_rng(1).standard_normal(size)
    labels = np.arange(5, 5 + size)
    _check_replayed(_sub_right, x, labels)
    hotkernels.replay.clear()
    _check_replayed(_sub_left, x, labels)
    hotkernels.replay.clear()
    _check_replayed(_fused_two, x, labels)


# --------------------------------------------------------------------------------------------------
# Views follow the dynamic indices
# --------------------------------------------------------------------------------------------------


def test_view_follows_a_constant_dynamic_index() -> None:
    """Rows that a loop reads at a constant position are the rows of that position."""
    def total(rows: np.ndarray) -> float:
        """Sum the rows one at a time."""
        s = 0.0
        for i in range(len(rows)):
            s += rows[i].sum()
        return s

    _check_replayed(total, np.arange(6.0).reshape(3, 2))


def test_view_follows_nested_loops_and_an_early_row() -> None:
    """Views that depend on two loop variables move with both of them."""
    def blocks(a: np.ndarray) -> np.ndarray:
        """Accumulate rows of a 3-D array into the row of the outer index."""
        out = np.zeros((a.shape[0], a.shape[2]))
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                out[i] += a[i, j] * (j + 1.0)
            out[i] -= a[i, 0]
        return out

    _check_replayed(blocks, np.random.default_rng(2).standard_normal((4, 5, 3)))


def test_view_follows_an_index_that_a_search_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """A view that depends on the result of `argmin` moves as soon as the position is known.

    The tracer does not record such a view, so the test makes the first row depend on the position.
    """
    def nearest(points: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.floating]:
        """Return the first row doubled, and the smallest distance."""
        smallest = dist[dist.argmin()]
        return points[0] * 2.0, smallest

    def _first_row_moves(spec: dict[str, Any]) -> None:
        """Make the view of the first row follow the slot that `argmin` writes."""
        slot = _op(spec, _replay.OP_ARGMIN)["dyn_idx"]
        view = _buf_of(spec, _replay.BUF_VIEW)
        view["dyn_terms"] = ((slot, spec["bufs"][view["parent"]]["strides"][0]),)

    points = np.arange(12.0).reshape(4, 3) ** 2
    answers = _edit_specs(monkeypatch, _first_row_moves)
    with hotkernels.enabled(replay=True):
        _warm(nearest, lambda: (points, np.arange(4.0)))
        for k in range(4):
            dist = np.roll(np.arange(4.0), k)
            before = _hits()
            got = nearest(points, dist)
            assert _hits() == before + 1
            _assert_same(got, (points[k] * 2.0, np.float64(0.0)))
    assert answers == [True]


def _running(a: np.ndarray, n: int) -> np.ndarray:
    """Sum the first `n` rows of `a` with a loop whose count is an argument."""
    s = np.zeros(a.shape[1])
    for k in range(n):
        s += a[k]
    return s


def test_view_that_leaves_its_array_is_never_read() -> None:
    """A loop that runs past the array raises NumPy's error; the engine does not read there."""
    a = np.ones((8, 5))
    with hotkernels.enabled(replay=True):
        _warm(_running, lambda: (a, 8))
        before = _hits()
        # A tape may run fewer iterations than were recorded, and never more.
        _assert_same(_running(a, 4), np.full(5, 4.0))
        assert _hits() == before + 1
        with pytest.raises(IndexError, match="index 8 is out of bounds for axis 0 with size 8"):
            _running(a, 12)
        assert _hits() == before + 1


@pytest.mark.parametrize("index", [FAR_INDEX, -FAR_INDEX, np.iinfo(np.int64).max, np.iinfo(np.int64).min])
def test_far_dynamic_index_gives_the_call_back(monkeypatch: pytest.MonkeyPatch, index: int) -> None:
    """A dynamic index far outside the array, or one whose byte offset overflows, never reaches a kernel."""
    a = np.arange(40.0).reshape(8, 5)
    want = _running(a, 4)

    def _move_start(spec: dict[str, Any]) -> None:
        """Start every loop at `index`."""
        for op in spec["ops"]:
            if op["opcode"] in (_replay.OP_LOOP_BEGIN, _replay.OP_SET_DYN_CONST):
                op["m"] = index

    answers = _edit_specs(monkeypatch, _move_start)
    with hotkernels.enabled(replay=True):
        for _ in range(WARM_CALLS + 2):
            _assert_same(_running(a, 4), want)
        assert answers == [True]
        assert _hits() == 0
        assert hotkernels.replay.stats()["runtime_fallbacks"] > 0


# --------------------------------------------------------------------------------------------------
# Returned arrays have the recorded memory order
# --------------------------------------------------------------------------------------------------


def _diffs(a: np.ndarray) -> np.ndarray:
    """Differences of consecutive rows, written into slices of a `zeros_like` array."""
    d = np.zeros_like(a)
    d[1:] = a[1:] - a[:-1]
    return d


def _edge_rows(a: np.ndarray) -> np.ndarray:
    """Write single rows, a column and one element of an `empty_like` array."""
    d = np.empty_like(a)
    d[...] = 1.5
    d[0] = a[1]
    d[:, 1] = 7.0
    d[2, 0] = a[0, 0]
    return d


@pytest.mark.parametrize("fn", [_diffs, _edge_rows])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
@pytest.mark.parametrize("axes", [(1, 0), (0, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0)])
def test_output_keeps_the_recorded_axis_order(
    fn: Callable[..., Any], dtype: type, axes: tuple[int, ...],
) -> None:
    """An output like a transposed array has that array's strides, and the engine writes to them."""
    base = np.arange(6 * 5 * 4 if len(axes) == 3 else 30).reshape((6, 5, 4)[: len(axes)])
    a = base.astype(dtype).transpose(axes)
    want = fn(a)
    with hotkernels.enabled(replay=True):
        _warm(fn, lambda: (a,))
        before = _hits()
        got = fn(a)
        assert _hits() == before + 1
    _assert_same(got, want)
    assert got.strides == want.strides
    assert got.flags.owndata


def test_returned_view_of_a_fortran_order_output() -> None:
    """A view of an output shares the memory order of that output."""
    def tail(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return an output and a slice of it."""
        d = np.zeros_like(a)
        d[1:] = a[:-1] * 2.0
        return d, d[2:]

    a = np.asfortranarray(np.arange(15.0).reshape(5, 3))
    want = tail(a)
    with hotkernels.enabled(replay=True):
        _warm(tail, lambda: (a,))
        before = _hits()
        got = tail(a)
        assert _hits() == before + 1
    _assert_same(got, want)
    assert np.shares_memory(got[0], got[1])
    assert got[1].strides == want[1].strides


def _keep_dense(a: Any, dtype: Any = None) -> np.ndarray:
    """Keep an array without gaps as it is, whatever the order of its axes.

    Args:
        a: Array to make contiguous.
        dtype: Element type of the result, or None to keep it.

    Returns:
        `a` itself when it is C- or F-contiguous, otherwise a C-ordered copy.
    """
    a = np.asarray(a, dtype=dtype)
    return a if a.flags.forc else np.array(a, order="C")


@pytest.mark.parametrize(
    "fn",
    [
        lambda a, b: a.T * 2.0,
        lambda a, b: 2.0 - a.T,
        lambda a, b: a.T + b.T,
        lambda a, b: a.T + b[:5, :1],
        lambda a, b: -a.T,
        lambda a, b: (a.T * 2.0).sum(),
        lambda a, b: (a.T * b.T).sum(axis=0),
        lambda a, b: (a.T * b.T).sum(axis=1),
        lambda a, b: (a.T * 2.0).max(axis=1),
        lambda a, b: (a.T * 2.0).argmax(),
        lambda a, b: (a.T * 2.0) @ b,
        lambda a, b: a.T - a.T.mean(axis=0),
        lambda a, b: a.T > 0.0,
        lambda a, b: (a.T * 2.0 + 1.0).reshape(-1),
    ],
)
def test_engine_computes_in_the_recorded_axis_order(
    monkeypatch: pytest.MonkeyPatch, fn: Callable[..., Any],
) -> None:
    """Results that NumPy keeps in Fortran order are computed, summed and returned in that order.

    The tracer converts most results to C order before it records them, so the test has it keep them.
    """
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((200, 5)), rng.standard_normal((200, 5))
    want = fn(a, b)
    monkeypatch.setattr(np, "ascontiguousarray", _keep_dense)
    # A trace refuses a NumPy with a replaced function, unless it takes the replacement for NumPy's own.
    monkeypatch.setitem(replay_admission.GENUINE_NUMPY, "ascontiguousarray", _keep_dense)
    with hotkernels.enabled(replay=True):
        _warm(fn, lambda: (a, b))
        before = _hits()
        got = fn(a, b)
        assert _hits() == before + 1
    _assert_same(got, want)
    if isinstance(want, np.ndarray):
        assert got.strides == want.strides


def test_cast_and_constant_into_fortran_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cast and a constant payload land on the right elements of an output that is not C-ordered."""
    const = np.arange(12.0).reshape(3, 4)

    def mixed(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a cast of `a`, and the array to replace by a constant."""
        return a.astype(np.float32), a * 2.0

    def _to_fortran(spec: dict[str, Any]) -> None:
        """Give both outputs Fortran strides, and make the second one a constant."""
        for buf in spec["bufs"]:
            if buf["kind"] == _replay.BUF_OUTPUT:
                item = buf["strides"][-1]
                buf["strides"] = (item, item * buf["shape"][0])
        for i, op in enumerate(spec["ops"]):
            if op["opcode"] == _replay.OP_UFUNC_BINARY:
                spec["ops"][i] = {
                    "opcode": _replay.OP_CONST_BYTES, "out": op["out"], "data": const.tobytes(),
                }

    a = np.random.default_rng(4).standard_normal((3, 4))
    answers = _edit_specs(monkeypatch, _to_fortran)
    with hotkernels.enabled(replay=True):
        _warm(mixed, lambda: (a,))
        before = _hits()
        cast, payload = mixed(a)
        assert _hits() == before + 1
    assert answers == [True]
    _assert_same(cast, a.astype(np.float32))
    _assert_same(payload, const)
    assert cast.flags.f_contiguous and payload.flags.f_contiguous


# --------------------------------------------------------------------------------------------------
# Guards on the inputs
# --------------------------------------------------------------------------------------------------


def _limit_dynamic_ints(limit: int | None) -> SpecEdit:
    """Return an edit that gives every dynamic integer argument the maximum `limit`.

    Args:
        limit: Largest accepted value, or None for no limit.

    Returns:
        Function for `_edit_specs`.
    """
    def _edit(spec: dict[str, Any]) -> None:
        """Set `max_val` on the dynamic integers."""
        dynamic = [item for item in spec["inputs"] if item["kind"] == _replay.IN_DYN_INT]
        assert dynamic, "the tracer recorded no dynamic integer"
        for item in dynamic:
            item["max_val"] = limit
    return _edit


def test_dynamic_integer_above_its_maximum_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """`max_val` is the largest value that the tape accepts; one more and plain NumPy runs."""
    a = np.arange(40.0).reshape(8, 5)
    want = {n: _running(a, n) for n in (0, 5, 6, 7)}
    _edit_specs(monkeypatch, _limit_dynamic_ints(6))
    with hotkernels.enabled(replay=True):
        _warm(_running, lambda: (a, 4))
        before = hotkernels.replay.stats()
        for n in (5, 6):
            _assert_same(_running(a, n), want[n])
        after = hotkernels.replay.stats()
        assert after["hits"] == before["hits"] + 2
        assert after["misses"] == before["misses"]
        _assert_same(_running(a, 7), want[7])
        assert hotkernels.replay.stats()["misses"] == before["misses"] + 1
        with pytest.raises(IndexError, match="index 8 is out of bounds for axis 0 with size 8"):
            _running(a, 12)


def test_dynamic_integer_without_a_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    """`max_val` of None means that there is no maximum."""
    a = np.arange(40.0).reshape(8, 5)
    want = _running(a, 8)
    _edit_specs(monkeypatch, _limit_dynamic_ints(None))
    with hotkernels.enabled(replay=True):
        _warm(_running, lambda: (a, 4))
        before = _hits()
        _assert_same(_running(a, 8), want)
        assert _hits() == before + 1


def _read_only(values: np.ndarray) -> np.ndarray:
    """Return `values` with its writeable flag cleared."""
    values.flags.writeable = False
    return values


def test_read_only_argument_raises_numpy_error() -> None:
    """A tape that writes an argument does not write a read-only one."""
    def inc(x: np.ndarray) -> None:
        """Add one in place."""
        x += 1.0

    with hotkernels.enabled(replay=True):
        _warm(inc, lambda: (np.zeros(4),))
        a = _read_only(np.zeros(4))
        with pytest.raises(ValueError, match="output array is read-only"):
            inc(a)
    _assert_same(a, np.zeros(4))


def test_read_only_dictionary_array_raises_numpy_error() -> None:
    """A tape that writes a dictionary's array does not write a read-only one, old or new."""
    def step(params: dict[str, np.ndarray]) -> None:
        """Scale one parameter in place."""
        params["w"] *= 0.5

    params = {"w": np.ones(4)}
    with hotkernels.enabled(replay=True):
        _warm(step, lambda: (params,))
        params["w"].flags.writeable = False
        value = params["w"].copy()
        with pytest.raises(ValueError, match="output array is read-only"):
            step(params)
        _assert_same(params["w"], value)
        other = {"w": _read_only(np.ones(4))}
        with pytest.raises(ValueError, match="output array is read-only"):
            step(other)
        _assert_same(other["w"], np.ones(4))


GLOBAL_STATE = np.zeros(4)


def _bump_global() -> None:
    """Add one to a module-level array through a slice."""
    GLOBAL_STATE[1:] += 1.0


def test_read_only_global_array_raises_numpy_error() -> None:
    """A tape that writes a module-level array does not write it once it is read-only."""
    GLOBAL_STATE.flags.writeable = True
    GLOBAL_STATE[:] = 0.0
    try:
        with hotkernels.enabled(replay=True):
            _warm(_bump_global, tuple)
            GLOBAL_STATE.flags.writeable = False
            value = GLOBAL_STATE.copy()
            with pytest.raises(ValueError, match="read-only"):
                _bump_global()
        _assert_same(GLOBAL_STATE, value)
    finally:
        GLOBAL_STATE.flags.writeable = True


def test_read_only_array_that_is_only_read_still_replays() -> None:
    """The writeable flag matters only for the arrays that the tape writes."""
    def scale(x: np.ndarray) -> np.ndarray:
        """Double an array."""
        return x * 2.0

    with hotkernels.enabled(replay=True):
        _warm(scale, lambda: (np.arange(4.0),))
        before = _hits()
        _assert_same(scale(_read_only(np.arange(4.0))), np.arange(4.0) * 2.0)
        assert _hits() == before + 1


def test_write_that_numpy_warns_about_still_warns() -> None:
    """An array of `np.broadcast_arrays` warns on its first write, also after the function is traced."""
    def inc(x: np.ndarray) -> None:
        """Add one in place."""
        x += 1.0

    # The kernel that `install()` puts in the place of `x += 1.0` does not give this warning, so only replay is on.
    hotkernels.replay.enable()
    try:
        a, _ = np.broadcast_arrays(np.zeros((2, 3)), np.zeros((1, 1, 1)))
        like = np.zeros((1, 2, 3))
        same_layout = np.lib.stride_tricks.as_strided(like, a.shape, a.strides)
        _warm(inc, lambda: (same_layout,))
        with pytest.warns(DeprecationWarning) as caught:
            inc(a)
        assert len(caught) == 1
    finally:
        hotkernels.replay.disable()


def _swapped(values: np.ndarray) -> np.ndarray:
    """Return `values` in the byte order that is not the machine's."""
    return values.astype(values.dtype.newbyteorder("S"))


def _misaligned(values: np.ndarray) -> np.ndarray:
    """Return a copy of `values` that starts at an odd address."""
    raw = np.zeros(values.nbytes + 1, dtype=np.uint8)
    out = raw[1:].view(values.dtype).reshape(values.shape)
    out[...] = values
    assert not out.flags.aligned
    return out


@pytest.mark.parametrize("change", [_swapped, _misaligned])
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.int32])
def test_foreign_layout_of_an_argument_is_refused(change: Callable[..., Any], dtype: type) -> None:
    """An argument in the other byte order, or at an odd address, never reaches the kernels."""
    def scale(x: np.ndarray) -> np.ndarray:
        """Double an array."""
        return x * 2 + x

    native = np.arange(1, 9).astype(dtype)
    other = change(native)
    want = scale(other)
    with hotkernels.enabled(replay=True):
        _warm(scale, lambda: (native,))
        before = _hits()
        _assert_same(scale(other), want)
        assert _hits() == before
        _assert_same(scale(native), native * 2 + native)


@pytest.mark.parametrize("change", [_swapped, _misaligned])
def test_foreign_layout_in_a_dictionary_is_refused(change: Callable[..., Any]) -> None:
    """A dictionary value in the other byte order, or at an odd address, never reaches the kernels."""
    def scale(params: dict[str, np.ndarray]) -> np.ndarray:
        """Double a parameter."""
        return params["w"] * 2.0

    native = np.arange(1.0, 9.0)
    other = {"w": change(native)}
    want = scale(other)
    with hotkernels.enabled(replay=True):
        _warm(scale, lambda: ({"w": native},))
        before = _hits()
        _assert_same(scale(other), want)
        assert _hits() == before


GLOBAL_WEIGHTS = np.arange(1.0, 9.0)


def _scale_global() -> np.ndarray:
    """Double a module-level array."""
    return GLOBAL_WEIGHTS * 2.0


@pytest.mark.parametrize("change", [_swapped, _misaligned])
def test_foreign_layout_of_a_global_is_refused(
    monkeypatch: pytest.MonkeyPatch, change: Callable[..., Any],
) -> None:
    """A module-level array replaced by one in another layout never reaches the kernels."""
    with hotkernels.enabled(replay=True):
        _warm(_scale_global, tuple)
        other = change(np.arange(1.0, 9.0))
        monkeypatch.setitem(globals(), "GLOBAL_WEIGHTS", other)
        before = _hits()
        _assert_same(_scale_global(), other * 2.0)
        assert _hits() == before


# --------------------------------------------------------------------------------------------------
# Builtins
# --------------------------------------------------------------------------------------------------


def _add_builtin_guards(names: tuple[str, ...]) -> SpecEdit:
    """Return an edit that lists `names` as the builtins that the function uses.

    Args:
        names: Names in the builtins dictionary; an absent one is guarded as absent.

    Returns:
        Function for `_edit_specs`.
    """
    def _edit(spec: dict[str, Any]) -> None:
        """Set `builtin_guards`."""
        spec["builtin_guards"] = [(name, spec["builtins"].get(name, NotImplemented)) for name in names]
    return _edit


def _add_rows(a: np.ndarray) -> np.ndarray:
    """Sum the rows of an array with a loop that uses `range` and `len`."""
    s = np.zeros(a.shape[1])
    for i in range(len(a)):
        s = s + a[i]
    return s


def test_other_builtin_does_not_stop_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tape that names its builtins lives on when another one changes, as `_` does at a prompt."""
    _edit_specs(monkeypatch, _add_builtin_guards(("range", "len")))
    a = np.arange(12.0).reshape(4, 3)
    want = _add_rows(a)
    with hotkernels.enabled(replay=True):
        _warm(_add_rows, lambda: (a,))
        monkeypatch.setattr(builtins, "_", None, raising=False)
        before = _hits()
        got = []
        for value in range(5):
            builtins._ = value
            got.append(_add_rows(a))
        assert _hits() == before + 5
    for result in got:
        _assert_same(result, want)


def test_replaced_builtin_stops_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tape stands aside while a builtin that it names is another object, and when an absent one appears."""
    _edit_specs(monkeypatch, _add_builtin_guards(("range", "len", "hk_absent_name")))
    a = np.arange(12.0).reshape(4, 3)
    want = _add_rows(a)
    with hotkernels.enabled(replay=True):
        _warm(_add_rows, lambda: (a,))
        before = _hits()
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "len", lambda obj: 2)
            got = _add_rows(a)
        _assert_same(got, a[0] + a[1])
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "hk_absent_name", 1, raising=False)
            _assert_same(_add_rows(a), want)
        assert _hits() == before


def test_without_builtin_guards_any_change_stops_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tape that does not name its builtins stands aside for every change of the dictionary."""
    def _drop(spec: dict[str, Any]) -> None:
        """Remove the list of builtins."""
        spec.pop("builtin_guards", None)

    _edit_specs(monkeypatch, _drop)
    a = np.arange(12.0).reshape(4, 3)
    with hotkernels.enabled(replay=True):
        _warm(_add_rows, lambda: (a,))
        before = _hits()
        monkeypatch.setattr(builtins, "_", 1, raising=False)
        _assert_same(_add_rows(a), a.sum(axis=0))
        assert _hits() == before


# --------------------------------------------------------------------------------------------------
# What changes between the trace and the registration
# --------------------------------------------------------------------------------------------------


def test_dictionary_changed_before_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dictionary value replaced between the trace and the registration is read from the dictionary."""
    def scale(params: dict[str, np.ndarray]) -> np.ndarray:
        """Double a parameter."""
        return params["w"] * 2.0

    params = {"w": np.arange(1.0, 9.0)}

    def _replace(spec: dict[str, Any]) -> None:
        """Replace the array that the tracer saw."""
        params["w"] = np.arange(11.0, 19.0)

    _edit_specs(monkeypatch, _replace)
    with hotkernels.enabled(replay=True):
        for _ in range(2):
            scale(params)
        before = _hits()
        _assert_same(scale(params), np.arange(11.0, 19.0) * 2.0)
        assert _hits() == before + 1


def test_global_changed_before_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A module-level array replaced between the trace and the registration is read from the module."""
    monkeypatch.setitem(globals(), "GLOBAL_WEIGHTS", np.arange(1.0, 9.0))

    def _replace(spec: dict[str, Any]) -> None:
        """Replace the array that the tracer saw."""
        monkeypatch.setitem(globals(), "GLOBAL_WEIGHTS", np.arange(11.0, 19.0))

    _edit_specs(monkeypatch, _replace)
    with hotkernels.enabled(replay=True):
        for _ in range(2):
            _scale_global()
        _assert_same(_scale_global(), np.arange(11.0, 19.0) * 2.0)


# --------------------------------------------------------------------------------------------------
# Threads and lifetimes
# --------------------------------------------------------------------------------------------------


def _run_script(body: str) -> str:
    """Run Python code in a process of its own, because the defect it looks for ends the process.

    Args:
        body: Source of the script.

    Returns:
        What the script printed.
    """
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", textwrap.dedent(body)],
        capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT, check=False,
        env=os.environ | FREED_MEMORY_IS_OVERWRITTEN,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_tape_survives_a_clear_while_it_runs() -> None:
    """`clear()` and a mode switch in one thread do not free the tape that another thread runs."""
    out = _run_script("""
        import threading, time
        import numpy as np, hotkernels

        SECONDS = 3.0
        x = np.random.default_rng(0).random(200_000)

        def f(x):
            return (x * 2.0 + 1.0) * x - x * 0.5

        want = f(x).tobytes()
        wrong = []
        hotkernels.install(replay=True, threads=4)
        end = time.time() + SECONDS

        def work():
            while time.time() < end:
                if f(x).tobytes() != want:
                    wrong.append(1)

        worker = threading.Thread(target=work)
        worker.start()
        hits = 0
        while time.time() < end:
            hits += hotkernels.replay.stats()["hits"]
            hotkernels.replay.clear()
            time.sleep(0.003)
        worker.join()
        print("wrong", len(wrong), "replayed", hits > 0)
    """)
    assert out.split() == ["wrong", "0", "replayed", "True"]


def test_dictionary_array_survives_a_rebind_while_the_tape_runs() -> None:
    """A dictionary entry that another thread replaces stays alive until the kernel is done with it."""
    out = _run_script("""
        import threading, time
        import numpy as np, hotkernels

        SECONDS = 3.0
        SIZE = 200_000

        def f(params):
            w = params["w"]
            return (w * 2.0 + 1.0) * w - w * 0.5

        ones, twos = np.ones(SIZE), np.full(SIZE, 2.0)
        allowed = {float(f({"w": ones})[0]), float(f({"w": twos})[0])}
        params = {"w": ones.copy()}
        wrong = []
        hotkernels.install(replay=True, threads=4)
        end = time.time() + SECONDS

        def work():
            while time.time() < end:
                got = np.unique(f(params))
                if len(got) != 1 or float(got[0]) not in allowed:
                    wrong.append(got)

        worker = threading.Thread(target=work)
        worker.start()
        turn = 0
        while time.time() < end:
            turn += 1
            params["w"] = np.full(SIZE, 1.0 + turn % 2)
            time.sleep(0.0005)
        worker.join()
        print("wrong", len(wrong), "replayed", hotkernels.replay.stats()["hits"] > 0)
    """)
    assert out.split() == ["wrong", "0", "replayed", "True"]


@pytest.mark.parametrize("arguments", ["threads=4", "inexact=True", "inexact=True, threads=4"])
def test_install_options_do_not_change_what_replay_gives(arguments: str) -> None:
    """Kernels on several threads, and those that are not NumPy's bits, give under replay what they give without it."""
    out = _run_script(f"""
        import types
        import numpy as np, hotkernels

        CALLS = 6

        def update(w, g):
            w -= g * 0.1
            w[::2] -= g[::2] * 0.3
            w[1:] += w[:-1] * 0.5 + g[1:]
            return (w,)

        def chain(w, g):
            return ((w * 2.0 + g) * w - g * 0.5,)

        def columns(w, g):
            t = w[: w.size // 9 * 9].reshape(-1, 9)
            return np.exp(t[:, 1:8]), np.tanh(t[:, ::2]) * 2.0, np.exp(t).sum(axis=0)

        def outcomes(**options):
            hotkernels.uninstall()
            hotkernels.install(**options)
            seen, replayed = [], 0
            for dtype in (np.float64, np.float32):
                for size in (99, 4000 * 9, 250_000):
                    rng = np.random.default_rng(size)
                    w0, g = (rng.standard_normal(size).astype(dtype) for _ in range(2))
                    for fn in (update, chain, columns):
                        # Equal code shares its tapes, of which there are at most four.
                        hotkernels.replay.clear()
                        twin = types.FunctionType(fn.__code__.replace(), globals())
                        hits = hotkernels.replay.stats()["hits"]
                        w = w0.copy()
                        for _ in range(CALLS):
                            result = twin(w, g)
                            seen.append((w.tobytes(), [part.tobytes() for part in result]))
                        replayed += hotkernels.replay.stats()["hits"] > hits
            return seen, replayed

        want, _ = outcomes({arguments})
        got, replayed = outcomes({arguments}, replay=True)
        wrong = sum(one != other for one, other in zip(want, got, strict=True))
        print("wrong", wrong, "replayed", replayed)
    """)
    assert out.split() == ["wrong", "0", "replayed", "18"]


def test_tape_that_holds_the_last_reference_to_its_function() -> None:
    """Dropping such a tape frees the function's own list of tapes, while `clear()` walks that list."""
    out = _run_script("""
        import numpy as np, hotkernels

        class Marker:
            # No weak references, so a guard on this object holds the object itself.
            __slots__ = ("fn",)

        SOURCE = "def f(x):\\n    return x * scale\\n"
        hotkernels.install(replay=True)
        register = hotkernels.replay._replay.register_tape

        def guarded(code, spec):
            if "marker" in spec["globals"]:
                spec["global_guards"] = list(spec["global_guards"]) + [("marker", spec["globals"]["marker"])]
            return register(code, spec)

        hotkernels.replay._replay.register_tape = guarded
        x = np.arange(4.0)
        hits = 0
        for turn in range(50):
            for part in range(4):
                space = {"np": np, "scale": float(turn), "marker": Marker()}
                exec(SOURCE, space)
                space["marker"].fn = space["f"]
                for _ in range(4):
                    assert (space["f"](x) == x * turn).all()
                space.clear()
            hits += hotkernels.replay.stats()["hits"]
            hotkernels.replay.clear()
        print("replayed", hits > 0)
    """)
    assert out.split() == ["replayed", "True"]


def test_only_the_tracing_thread_is_treated_as_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """While one thread traces, another one replays its tapes, starts no trace, and is traced later."""
    def ready(x: np.ndarray) -> np.ndarray:
        """Function with a tape."""
        return x * 2.0

    def slow(x: np.ndarray) -> np.ndarray:
        """Function that is traced while the other thread works."""
        return x + 1.0

    def late(x: np.ndarray) -> np.ndarray:
        """Function that becomes due for a trace while the other one is traced."""
        return x - 1.0

    x = np.arange(8.0)
    entered, leave = threading.Event(), threading.Event()
    register = _replay.register_tape

    def _wait_in_trace(code: Any, spec: dict[str, Any]) -> bool:
        """Stay inside the trace of `slow` until the other thread is done.

        Args:
            code: Code object of the traced function.
            spec: Tape specification from the tracer.

        Returns:
            True when the engine accepted the tape.
        """
        if code is slow.__code__:
            entered.set()
            assert leave.wait(THREAD_TIMEOUT)
        return register(code, spec)

    monkeypatch.setattr(_replay, "register_tape", _wait_in_trace)
    with hotkernels.enabled(replay=True):
        _warm(ready, lambda: (x,))
        traced: list[np.ndarray] = []
        tracer = threading.Thread(target=lambda: traced.extend(slow(x) for _ in range(WARM_CALLS)))
        tracer.start()
        try:
            assert entered.wait(THREAD_TIMEOUT)
            before = hotkernels.replay.stats()
            for _ in range(4):
                _assert_same(ready(x), x * 2.0)
                _assert_same(late(x), x - 1.0)
            during = hotkernels.replay.stats()
        finally:
            leave.set()
            tracer.join(THREAD_TIMEOUT)
        assert during["hits"] == before["hits"] + 4
        assert during["traces"] == before["traces"]
        for got in traced:
            _assert_same(got, x + 1.0)
        _warm(late, lambda: (x,))
        _warm(slow, lambda: (x,))


# --------------------------------------------------------------------------------------------------
# Tapes that could leave their buffers are refused
# --------------------------------------------------------------------------------------------------


def _op(spec: dict[str, Any], opcode: int) -> dict[str, Any]:
    """Return the first instruction with `opcode`.

    Args:
        spec: Tape specification.
        opcode: One of `_replay.OP_*`.

    Returns:
        The instruction, which the caller may change.
    """
    found = [op for op in spec["ops"] if op["opcode"] == opcode]
    assert found, f"no opcode {opcode} in {[op['opcode'] for op in spec['ops']]}"
    return found[0]


def _buf_of(spec: dict[str, Any], kind: int) -> dict[str, Any]:
    """Return the first buffer of `kind`.

    Args:
        spec: Tape specification.
        kind: One of `_replay.BUF_*`.

    Returns:
        The buffer, which the caller may change.
    """
    found = [buf for buf in spec["bufs"] if buf["kind"] == kind]
    assert found, f"no buffer of kind {kind}"
    return found[0]


IDX = np.array([2, 0, 1])
A34 = np.arange(12.0).reshape(3, 4)
A34.flags.writeable = False


def _shrink_output(spec: dict[str, Any]) -> None:
    """Take one row from the output."""
    buf = _buf_of(spec, _replay.BUF_OUTPUT)
    buf["shape"] = (buf["shape"][0] - 1, *buf["shape"][1:])


def _input_out_of_range(spec: dict[str, Any]) -> None:
    """Name a buffer that does not exist."""
    spec["ops"][0]["in_bufs"] = (len(spec["bufs"]), -1)


def _output_out_of_range(spec: dict[str, Any]) -> None:
    """Write to a buffer that does not exist."""
    spec["ops"][0]["out"] = len(spec["bufs"])


def _scalar_out_of_range(spec: dict[str, Any]) -> None:
    """Read a scalar slot that does not exist."""
    _op(spec, _replay.OP_UFUNC_BINARY)["in_scalar1"] = spec["n_scalars"]


def _view_past_the_end(spec: dict[str, Any]) -> None:
    """Move a view one row past its array."""
    view = _buf_of(spec, _replay.BUF_VIEW)
    view["offset"] = view["offset"] + 2 * abs(view["strides"][0])


def _view_before_the_start(spec: dict[str, Any]) -> None:
    """Move a view before its array."""
    _buf_of(spec, _replay.BUF_VIEW)["offset"] = -8


def _view_of_a_later_buffer(spec: dict[str, Any]) -> None:
    """Make a view its own parent."""
    view = _buf_of(spec, _replay.BUF_VIEW)
    view["parent"] = spec["bufs"].index(view)


def _write_unmarked_input(spec: dict[str, Any]) -> None:
    """Write to an input that has no private copy."""
    spec["ops"][0]["out"] = 0


def _overflowing_shape(spec: dict[str, Any]) -> None:
    """Give the output a size that does not fit in 64 bits."""
    buf = _buf_of(spec, _replay.BUF_OUTPUT)
    buf["shape"], buf["strides"] = (1 << 40, 1 << 40), (8 << 40, 8)


def _output_with_gaps(spec: dict[str, Any]) -> None:
    """Give the output strides that skip elements."""
    buf = _buf_of(spec, _replay.BUF_OUTPUT)
    buf["strides"] = tuple(2 * stride for stride in buf["strides"])


def _input_type_differs(spec: dict[str, Any]) -> None:
    """Let the input's guard accept another type than its buffer has."""
    item = next(item for item in spec["inputs"] if "typenum" in item)
    item["typenum"] = _replay.NPY_FLOAT


def _input_shape_differs(spec: dict[str, Any]) -> None:
    """Let the input's guard accept a smaller array than its buffer describes."""
    item = next(item for item in spec["inputs"] if "shape" in item)
    item["shape"] = (1, *item["shape"][1:])


def _input_missing(spec: dict[str, Any]) -> None:
    """Leave an input buffer without an input."""
    spec["inputs"] = []


def _argument_out_of_range(spec: dict[str, Any]) -> None:
    """Read an argument that the function does not have."""
    next(item for item in spec["inputs"] if "typenum" in item)["arg_idx"] = 7


def _index_type_differs(spec: dict[str, Any]) -> None:
    """Declare a float array as the index array."""
    take = _op(spec, _replay.OP_TAKE_AXIS)
    take["in_bufs"] = (take["in_bufs"][0], take["in_bufs"][0])


def _take_other_axis(spec: dict[str, Any]) -> None:
    """Take along an axis that does not exist."""
    _op(spec, _replay.OP_TAKE_AXIS)["m"] = 5


def _matmul_shapes(spec: dict[str, Any]) -> None:
    """Multiply two matrices whose shapes do not fit."""
    product = _op(spec, _replay.OP_MATMUL)
    product["in_bufs"] = (product["in_bufs"][1], product["in_bufs"][0])


def _loop_jumps_out(spec: dict[str, Any]) -> None:
    """Send the loop to an instruction that does not exist."""
    _op(spec, _replay.OP_LOOP_BEGIN)["k"] = len(spec["ops"]) + 5


def _dynamic_slot_out_of_range(spec: dict[str, Any]) -> None:
    """Move a view by a dynamic slot that does not exist."""
    view = next(buf for buf in spec["bufs"] if buf.get("dyn_terms"))
    view["dyn_terms"] = ((spec["n_dyn_ints"], 8),)


def _return_out_of_range(spec: dict[str, Any]) -> None:
    """Return a buffer that does not exist."""
    spec["rets"][spec["ret_root"]]["slot"] = len(spec["bufs"])


def _return_root_out_of_range(spec: dict[str, Any]) -> None:
    """Return a node that does not exist."""
    spec["ret_root"] = len(spec["rets"])


def _scale34(a: np.ndarray) -> np.ndarray:
    """Double a matrix."""
    return a * 2.0


def _tail34(a: np.ndarray) -> np.ndarray:
    """Negate the last rows of a matrix."""
    return -a[1:]


def _take34(a: np.ndarray) -> np.ndarray:
    """Pick rows with an index array."""
    return a[IDX]


def _product34(a: np.ndarray) -> np.ndarray:
    """Multiply a matrix by a slice of itself."""
    return a @ a.T[:, :2]


def _loop34(a: np.ndarray) -> np.ndarray:
    """Sum the rows with a loop."""
    return _add_rows(a)


@pytest.mark.parametrize(
    ("fn", "edit"),
    [
        (_scale34, _shrink_output), (_scale34, _input_out_of_range), (_scale34, _output_out_of_range),
        (_scale34, _scalar_out_of_range), (_scale34, _write_unmarked_input), (_scale34, _overflowing_shape),
        (_scale34, _output_with_gaps), (_scale34, _input_type_differs), (_scale34, _input_shape_differs),
        (_scale34, _input_missing), (_scale34, _argument_out_of_range), (_scale34, _return_out_of_range),
        (_scale34, _return_root_out_of_range),
        (_tail34, _view_past_the_end), (_tail34, _view_before_the_start), (_tail34, _view_of_a_later_buffer),
        (_take34, _index_type_differs), (_take34, _take_other_axis), (_take34, _shrink_output),
        (_product34, _matmul_shapes), (_product34, _shrink_output),
    ],
)
def test_unsound_tape_is_refused(
    monkeypatch: pytest.MonkeyPatch, fn: Callable[..., Any], edit: SpecEdit,
) -> None:
    """The engine refuses a tape that could leave its buffers, and the function runs in plain NumPy."""
    want = fn(A34)
    answers = _edit_specs(monkeypatch, edit)
    with hotkernels.enabled(replay=True):
        for _ in range(WARM_CALLS + 1):
            _assert_same(fn(A34), want)
        assert _hits() == 0
    assert answers and not any(answers)


@pytest.mark.parametrize("edit", [_loop_jumps_out, _dynamic_slot_out_of_range])
def test_unsound_loop_is_refused(monkeypatch: pytest.MonkeyPatch, edit: SpecEdit) -> None:
    """The engine refuses a loop with a jump or a dynamic slot that does not exist."""
    a = np.arange(40.0).reshape(8, 5)
    want = _running(a, 4)
    answers = _edit_specs(monkeypatch, edit)
    with hotkernels.enabled(replay=True):
        for _ in range(WARM_CALLS + 1):
            _assert_same(_running(a, 4), want)
        assert _hits() == 0
    assert answers and not any(answers)


@pytest.mark.parametrize(
    "fn", [_scale34, _tail34, _take34, _product34, _add_rows],
)
def test_same_functions_replay_without_the_edit(fn: Callable[..., Any]) -> None:
    """The functions of the refusal tests do replay when nobody edits their tapes."""
    _check_replayed(fn, A34)


def test_index_array_with_a_dynamic_length() -> None:
    """An index array whose length depends on the data never makes the engine write past the result."""
    def pick(x: np.ndarray, table: np.ndarray) -> np.ndarray:
        """Look up the positions where `x` is positive."""
        return table[np.nonzero(x > 0.0)[0]]

    table = np.arange(64.0)
    rng = np.random.default_rng(5)
    inputs = [rng.standard_normal(64) for _ in range(4)] + [np.ones(64), -np.ones(64)]
    want = [pick(x, table) for x in inputs]
    with hotkernels.enabled(replay=True):
        for _ in range(WARM_CALLS):
            for x, expected in zip(inputs, want):
                _assert_same(pick(x, table), expected)


def test_view_of_a_buffer_with_a_dynamic_length() -> None:
    """A fixed element of a compressed array is not read from beyond the elements that are there."""
    def first(x: np.ndarray) -> np.ndarray:
        """Return the first two positive elements."""
        return x[x > 0.0][:2] * 1.0

    inputs = [np.array([1.0, -1.0, 2.0, 3.0]), np.array([-1.0, -1.0, 2.0, -3.0]), -np.ones(4)]
    want = [first(x) for x in inputs]
    with hotkernels.enabled(replay=True):
        for _ in range(WARM_CALLS):
            for x, expected in zip(inputs, want):
                _assert_same(first(x), expected)
