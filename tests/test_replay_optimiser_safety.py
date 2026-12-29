"""The replay optimiser gives NumPy's bits, flags and errors (`docs/replay-safety-design.md`).

Each test runs a function on plain NumPy and then under replay, and compares every result and every argument bit for
bit. The replay statistics must show that the later calls ran the tape, so a test cannot pass by falling back.
"""
from __future__ import annotations

import mmap
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from hotkernels.lazy import loop_transforms, replay_ir, replay_opt
from prototypes.lazy import replay

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="PEP 523 replay targets CPython 3.12-3.14 GIL builds",
)

_replay = replay_ir._replay

# Calls of one function under replay: two that warm up and record, the others run the tape.
CALLS = 5
# Calls of `CALLS` that must run the tape.
MIN_HITS = 3
# Lengths around the blocks of 8 and 16 elements of a fused kernel, and past the 4,096 elements of a program's run.
IN_PLACE_LENGTHS = (1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 31, 33, 40, 100, 257, 4096, 4099)
# Element types that have fused kernels.
FLOAT_TYPES = (np.float32, np.float64)
# Step and scale of the update tests. Neither is a power of two, so a second application changes the bits.
STEP = 0.3
# Flag of `mmap` for addresses without memory behind them. Python names it from 3.13 on; Linux needs it before that,
# where the value is 0x4000, because it refuses a mapping larger than the machine's memory. macOS does not.
NO_RESERVE = getattr(mmap, "MAP_NORESERVE", 0x4000 if sys.platform == "linux" else 0)
# Elements of the arrays that lie far apart.
FAR_ELEMENTS = 100
# Random programs of the differential test, in batches that report on their own.
FUZZ_BATCHES = 8
FUZZ_PROGRAMS = 100
# Least share of the random programs whose tape must run.
FUZZ_MIN_REPLAYED = 0.7


@pytest.fixture(autouse=True)
def _clean_replay() -> Iterator[None]:
    """Leave replay off and without tapes before and after every test."""
    replay.disable()
    replay.clear()
    yield
    replay.disable()
    replay.clear()


@pytest.fixture
def tapes(monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, Any]]]:
    """Record the optimised ops of every tape that is compiled during the test."""
    seen: list[list[dict[str, Any]]] = []
    register = _replay.register_tape

    def _spy(code: Any, spec: dict[str, Any]) -> Any:
        """Note the ops of a tape and register it."""
        seen.append(spec["ops"])
        return register(code, spec)

    monkeypatch.setattr(_replay, "register_tape", _spy)
    return seen


def _opcodes(tapes: list[list[dict[str, Any]]]) -> list[int]:
    """Return the opcodes of the last recorded tape."""
    return [op["opcode"] for op in tapes[-1]]


def _bits(value: Any) -> Any:
    """Return what must be equal of a result: type, shape, element type and bytes, with a tuple taken apart.

    Args:
        value: An array, a NumPy scalar, None, or a tuple of them.

    Returns:
        A nested tuple. All NaNs are written as one, since which of two NaNs an operation gives is not specified.
    """
    if isinstance(value, tuple):
        return tuple(_bits(item) for item in value)
    if value is None:
        return None
    array = np.array(value)
    if array.dtype.kind == "f":
        array[np.isnan(array)] = np.nan
    return type(value).__name__, array.shape, array.dtype.str, array.tobytes()


def _call(func: Callable[..., Any], args: tuple[Any, ...], errstate: str) -> tuple[Any, Any]:
    """Call a function on copies of its arguments.

    Args:
        func: The function.
        args: Its arguments.
        errstate: What NumPy does about floating-point flags, as `np.errstate(all=...)` takes it.

    Returns:
        `(result bits, argument bits)`, or `(exception name, None)` when it raised.
    """
    copies = tuple(np.copy(a, order="K") if isinstance(a, np.ndarray) else a for a in args)
    try:
        with np.errstate(all=errstate):
            result = func(*copies)
    except (FloatingPointError, IndexError, ValueError) as exc:
        return type(exc).__name__, None
    return _bits(result), _bits(copies)


def _assert_replays(func: Callable[..., Any], *args: Any, last: tuple[Any, ...] | None = None,
                    errstate: str = "ignore") -> None:
    """Assert that the tape of a function gives what NumPy gives.

    Args:
        func: The function.
        args: The arguments of each call.
        last: Arguments of one more call, after the tape has run. The tape may hand this call back to NumPy.
        errstate: What NumPy does about floating-point flags, in every call.
    """
    calls = [args] * CALLS + ([last] if last is not None else [])
    replay.disable()
    expected = [_call(func, call, errstate) for call in calls]
    # The engine gives up on a function after a number of shapes, so each set of arguments starts afresh.
    replay.clear()
    replay.enable()
    hits_before = replay.stats()["hits"]
    for index, call in enumerate(calls):
        if index == CALLS:
            assert replay.stats()["hits"] - hits_before >= MIN_HITS, replay.stats()
        assert _call(func, call, errstate) == expected[index], f"call {index}"
    assert replay.stats()["hits"] - hits_before >= MIN_HITS, replay.stats()


def _numbers(shape: int | tuple[int, ...], dtype: Any = np.float64, seed: int = 0) -> np.ndarray:
    """Return standard normal numbers of a shape and element type."""
    return np.random.default_rng(seed).standard_normal(shape).astype(dtype)


# ---------------------------------------------------------------------------
# Fused kernels whose output is an input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", FLOAT_TYPES)
def test_in_place_update_is_applied_once(dtype: Any, tapes: list[list[dict[str, Any]]]) -> None:
    """`w -= lr * g` stays fused, and changes every element once at every length."""
    def update(w: np.ndarray, g: np.ndarray, lr: Any) -> None:
        """Take one step of gradient descent."""
        w -= lr * g

    for n in IN_PLACE_LENGTHS:
        _assert_replays(update, _numbers(n, dtype), _numbers(n, dtype, 1), dtype(STEP))
        fused = {_replay.OP_FUSED_ELEM, _replay.OP_FUSED_PROGRAM}
        assert fused & set(_opcodes(tapes)), n


@pytest.mark.parametrize("dtype", FLOAT_TYPES)
def test_strided_arrays_that_lie_far_apart(dtype: Any) -> None:
    """Two arrays are taken for columns of one table by their distance, which does not fit in 32 bits here."""
    size = np.dtype(dtype).itemsize
    distance = (2**32 - FAR_ELEMENTS) * size
    # Memory that is never touched costs nothing but addresses.
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANON | NO_RESERVE
    memory = mmap.mmap(-1, distance + FAR_ELEMENTS * size, flags=flags)
    low, high = (np.frombuffer(memory, dtype, FAR_ELEMENTS, offset) for offset in (0, distance))
    low[:], high[:] = _numbers(FAR_ELEMENTS, dtype), _numbers(FAR_ELEMENTS, dtype, 1)

    def combine(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Read every second element of both arrays."""
        return x[::2] * y[::2] + STEP

    for args in ((low, high), (high, low)):
        want = combine(*args)
        replay.clear()
        replay.enable()
        got = [combine(*args) for _ in range(CALLS)]
        assert replay.stats()["hits"] >= MIN_HITS
        replay.disable()
        assert all(np.array_equal(each, want) for each in got)


@pytest.mark.parametrize("dtype", FLOAT_TYPES)
@pytest.mark.parametrize("n", (18, 34, 100, 4100))
def test_in_place_update_through_views(dtype: Any, n: int) -> None:
    """The output is a slice, a row, a strided view, or overlaps the input by part."""
    def slice_target(w: np.ndarray, g: np.ndarray) -> None:
        """Update all but the first element."""
        w[1:] -= g[1:] * STEP

    def shifted(w: np.ndarray, g: np.ndarray) -> None:
        """Read one element before the one written."""
        w[1:] += w[:-1] * STEP + g[1:]

    def shifted_back(w: np.ndarray, g: np.ndarray) -> None:
        """Read one element after the one written."""
        w[:-1] += w[1:] * STEP + g[1:]

    def strided(w: np.ndarray, g: np.ndarray) -> None:
        """Update every second element."""
        w[::2] -= g[::2] * STEP

    def read_twice(w: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Use the target twice in its own update, and read it again afterwards."""
        w *= w * STEP + g
        return w + 1.0

    def scratch_target(w: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Update a temporary array in place."""
        t = w * 1.0
        t -= t * g + STEP
        return t

    for func in (slice_target, shifted, shifted_back, strided, read_twice, scratch_target):
        _assert_replays(func, _numbers(n, dtype), _numbers(n, dtype, 1))


@pytest.mark.parametrize("dtype", FLOAT_TYPES)
def test_in_place_update_of_a_row(dtype: Any) -> None:
    """Rows of one array are the output and an input, in a loop and out of it."""
    def rows(a: np.ndarray) -> None:
        """Add a multiple of one row to another."""
        a[1] += a[0] * STEP
        a[2] -= a[2] * a[1]

    def every_row(a: np.ndarray, g: np.ndarray) -> None:
        """Update each row in a loop."""
        for i in range(4):
            a[i] -= g * STEP

    _assert_replays(rows, _numbers((4, 21), dtype))
    _assert_replays(every_row, _numbers((4, 21), dtype), _numbers(21, dtype, 1))


def test_fused_expression_reads_a_scalar_before_it_changes() -> None:
    """A fused expression is not computed after the scalar it reads was written again."""
    def running(x: np.ndarray) -> np.ndarray:
        """Scale by a running sum that the loop replaces."""
        s = np.sum(x)
        out = x * 0.0
        for _ in range(4):
            out += (x * s) * STEP
            s = np.sum(out)
        return out

    _assert_replays(running, _numbers(33))


def test_fused_expression_keeps_a_mask_apart_from_numbers() -> None:
    """A mask read by a fused `np.where` is not taken for an array of numbers."""
    def pick(m: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Select inside an expression."""
        return np.where(m, x, y) * STEP + x

    for n in (33, 5000):
        x = _numbers(n)
        _assert_replays(pick, x > 0.0, x, _numbers(n, seed=1))


# ---------------------------------------------------------------------------
# Bit masks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", FLOAT_TYPES)
def test_where_on_a_mask_broadcasts_its_branches(dtype: Any) -> None:
    """A row, a column or a single element as a branch of `np.where` is repeated over the result."""
    def left(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Broadcast the first branch."""
        return np.where(x > 0.0, b, x)

    def right(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Broadcast the second branch."""
        return np.where(x > 0.0, x, b)

    def filled(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Broadcast one branch, with a number for the other."""
        return np.where(x > 0.0, b, 1.5)

    x = _numbers((6, 9), dtype)
    for shape in ((9,), (1, 9), (6, 1), (1, 1), (1,), (6, 9)):
        for func in (left, right, filled):
            _assert_replays(func, x, _numbers(shape, dtype, 1))


def test_where_on_a_mask_with_other_layouts_and_types() -> None:
    """Strided, transposed and wider branches of `np.where` are read as they are."""
    def strided(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Take every second element as a branch."""
        return np.where(x > 0.0, b[::2], x)

    def transposed(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Take a transposed array as a branch."""
        return np.where(x > 0.0, b.T, x)

    def mixed(x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Take a float32 branch beside a float64 one."""
        return np.where(x > 0.0, b, x)

    _assert_replays(strided, _numbers(20), _numbers(40, seed=1))
    _assert_replays(transposed, _numbers((5, 7)), _numbers((7, 5), seed=1))
    _assert_replays(mixed, _numbers(20), _numbers(20, np.float32, 1))


def test_range_of_a_mask_sees_writes_through_a_view() -> None:
    """Two comparisons are not joined into a range when their operand changed between them."""
    def between(x: np.ndarray) -> np.ndarray:
        """Write a slice of the operand between two comparisons of it."""
        t = x * 1.0
        low = (t > 0.0) | (x > 9.0)
        t[1:9] = 3.0
        high = (t < 2.0) | (x > 9.0)
        return np.where(low & high, t, -1.0)

    def direct(x: np.ndarray) -> np.ndarray:
        """Compare, write a slice, compare again."""
        t = x * 1.0
        low = t > 0.0
        t[1:9] = 3.0
        high = t < 4.0
        return np.where(low & high, t, -1.0)

    for func in (between, direct):
        _assert_replays(func, _numbers(13))


# ---------------------------------------------------------------------------
# Lifetimes of temporaries
# ---------------------------------------------------------------------------

def test_mask_from_before_a_loop_outlives_the_masks_inside() -> None:
    """A mask made before a loop and one made in it do not share memory."""
    def wall(u: np.ndarray, solid: np.ndarray) -> np.ndarray:
        """Hold cells of a fixed mask at zero and clip the others by a new mask each step."""
        fixed = solid > 0.0
        u = u * 1.0
        for _ in range(4):
            u[fixed] = 0.0
            u += 0.25
            u[u > 0.6] = 0.35
        return u

    def nested(u: np.ndarray, solid: np.ndarray) -> np.ndarray:
        """Use masks of three loop levels in the innermost loop."""
        outer = solid > 0.0
        u = u * 1.0
        for _ in range(3):
            middle = u > 0.5
            for _ in range(3):
                u[outer] += STEP
                u[middle] -= STEP
                u[u > 1.0] *= 0.5
        return u

    def after(u: np.ndarray, solid: np.ndarray) -> np.ndarray:
        """Read the first mask only after the loop."""
        first = solid > 0.0
        u = u * 1.0
        for _ in range(3):
            u[u > 0.5] -= STEP
        u[first] = 7.0
        return u

    for func in (wall, nested, after):
        for shape in (6, 70, (5, 13)):
            _assert_replays(func, _numbers(shape), _numbers(shape, seed=1))


def test_array_from_before_a_loop_outlives_the_arrays_inside() -> None:
    """The same rule for arrays of numbers, with a buffer swap and a read after the loop."""
    def relax(u: np.ndarray) -> np.ndarray:
        """Swap two arrays each step and add a fixed one."""
        source = np.square(u)
        for _ in range(5):
            new = np.tanh(u) * STEP
            new = new + source
            u = new
        return u + source

    def nested(u: np.ndarray) -> np.ndarray:
        """Make temporaries at two loop levels."""
        source = np.sqrt(np.abs(u))
        total = u * 0.0
        for _ in range(3):
            level = np.tanh(total) + source
            for _ in range(2):
                total += np.exp(-np.abs(total)) * level
            total -= np.square(level)
        return total * source

    for func in (relax, nested):
        _assert_replays(func, _numbers(33))


def test_selection_that_is_returned_is_not_overwritten() -> None:
    """A selection stays in the arena until the last op, however early it was made."""
    def pick(x: np.ndarray) -> tuple[Any, ...]:
        """Return a selection made before other temporaries."""
        chosen = x[x > 0.0]
        tripled = np.sum(x * 3.0)
        return chosen, tripled, np.sum(np.sqrt(np.abs(x)))

    _assert_replays(pick, _numbers(40))


def test_temporaries_with_views_share_memory_safely() -> None:
    """A temporary whose memory is used again is still resolved before its views."""
    def views(x: np.ndarray) -> np.ndarray:
        """Write slices of three temporaries, one after the other."""
        total = 0.0
        for scale in (1.0, 2.0, 3.0):
            t = np.tanh(x * scale)
            u = np.square(t)
            u[2:5] = t[1:4]
            total = total + np.sum(u)
        return x * total

    _assert_replays(views, _numbers((9, 4)))


def _buffer(kind: int, **fields: Any) -> replay_ir._BufInfo:
    """Return the metadata of a contiguous buffer of eight float64 elements.

    Args:
        kind: Role of the buffer, a `BUF_*` constant.
        fields: Other values of `_BufInfo`, in place of the defaults.

    Returns:
        A new `_BufInfo`.
    """
    base = {"typenum": _replay.NPY_DOUBLE, "shape": (8,), "strides": (8,), "contiguous": True}
    return replay_ir._BufInfo(kind=kind, **(base | fields))


def _negate(source: int, out: int) -> dict[str, Any]:
    """Return an op that reads one buffer and writes another in full."""
    return {"opcode": _replay.OP_UFUNC_UNARY, "ufunc": np.negative, "in_bufs": (source,), "out": out, "n": 8}


def test_shared_memory_has_a_lower_number_than_its_views() -> None:
    """The engine computes addresses in the order of the numbers, so a parent must come before its views."""
    scratch = _replay.BUF_SCRATCH
    bufs = [
        _buffer(_replay.BUF_INPUT), _buffer(scratch), _buffer(_replay.BUF_VIEW, parent=1),
        _buffer(_replay.BUF_OUTPUT), _buffer(scratch), _buffer(_replay.BUF_OUTPUT),
    ]
    # Buffer 4 is free again when buffer 1, which has a view, is first written.
    ops = [_negate(0, 4), _negate(4, 5), _negate(0, 1), _negate(2, 3)]
    replay_opt._optimize_tape(ops, bufs, {3, 5})
    assert all(b.parent < bid for bid, b in enumerate(bufs))


def test_expression_is_not_fused_across_a_write_of_its_scalar() -> None:
    """An op whose scalar slot is written again before the end of the expression stays where it is."""
    double = _replay.NPY_DOUBLE
    bufs = [_buffer(_replay.BUF_INPUT), _buffer(_replay.BUF_SCRATCH), _buffer(_replay.BUF_OUTPUT),
            _buffer(_replay.BUF_INPUT)]
    typed = {"in_typenums": (double, double), "out_typenum": double}
    scale = {"opcode": _replay.OP_UFUNC_BINARY, "ufunc": np.multiply, "subop": _replay.BCAST_SCALAR_R, "n": 8,
             "in_bufs": (0, -1), "in_scalar1": 0, "out": 1, **typed}
    change = {"opcode": _replay.OP_UFUNC_SCALAR, "ufunc": np.add, "subop": 2, "in_scalar0": 0, "in_scalar1": 0,
              "out": 0, **typed}
    add = {"opcode": _replay.OP_UFUNC_BINARY, "ufunc": np.add, "subop": _replay.BCAST_CONTIG, "n": 8,
           "in_bufs": (1, 3), "out": 2, **typed}
    together = [op["opcode"] for op in replay_opt._optimize_tape([dict(scale), dict(add)], list(bufs), {2})]
    assert together == [_replay.OP_FUSED_ELEM]
    apart = [op["opcode"] for op in replay_opt._optimize_tape([scale, change, add], list(bufs), {2})]
    assert apart == [_replay.OP_UFUNC_BINARY, _replay.OP_UFUNC_SCALAR, _replay.OP_UFUNC_BINARY]


def test_unread_selection_stays_when_its_length_is_returned() -> None:
    """A selection that nothing reads still counts its elements for the slot that is returned."""
    ops = [
        {"opcode": _replay.OP_BM_COMPRESS, "in_bufs": (0, 1), "out": 2, "dyn_idx": 0},
        _negate(0, 3),
    ]
    bufs = [_buffer(_replay.BUF_INPUT), _buffer(_replay.BUF_INPUT, typenum=_replay.NPY_BOOL, strides=(1,)),
            _buffer(_replay.BUF_SCRATCH, len_dyn_idx=0), _buffer(_replay.BUF_OUTPUT)]
    compress = {_replay.OP_BM_COMPRESS}
    kept = replay_opt._optimize_tape([dict(op) for op in ops], list(bufs), {3}, live_dyn_slots={0})
    assert compress <= {op["opcode"] for op in kept}
    dropped = replay_opt._optimize_tape([dict(op) for op in ops], list(bufs), {3})
    assert not compress & {op["opcode"] for op in dropped}


def test_compaction_in_place_respects_a_break() -> None:
    """A loop that ends between a selection and the buffer swap leaves the array as it was."""
    def _tape(after: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[replay_ir._BufInfo]]:
        """Return a loop that shrinks buffer 1 through buffer 2, followed by some ops."""
        bufs = [_buffer(_replay.BUF_INPUT), _buffer(_replay.BUF_SCRATCH), _buffer(_replay.BUF_SCRATCH),
                _buffer(_replay.BUF_BITMASK, typenum=_replay.NPY_BOOL, strides=(1,)), _buffer(_replay.BUF_OUTPUT)]
        marker = {"dyn_idx": 1, "n": 4, "m": 0, "k": 0, "count_dyn_idx": -1, "loop_id": 1}
        return [
            _negate(0, 1),
            {"opcode": _replay.OP_LOOP_BEGIN, **marker},
            {"opcode": _replay.OP_BM_CMP_SCALAR, "subop": _replay.BM_CMP_GT, "in_bufs": (1,), "out": 3,
             "c0": 0.0, "in_scalar0": -1},
            {"opcode": _replay.OP_BM_COMPRESS, "in_bufs": (1, 3), "out": 2, "dyn_idx": 0},
            {"opcode": _replay.OP_LOOP_BREAK_IF_ZERO, "dyn_idx": 0},
            {"opcode": _replay.OP_ROTATE, "from_bufs": (2, 1), "to_bufs": (1, 2)},
            {"opcode": _replay.OP_LOOP_END, **marker},
            *after,
        ], bufs

    ops, bufs = _tape([_negate(1, 4)])
    kept = replay_opt._optimize_tape(ops, bufs, {4})
    assert _replay.OP_ROTATE in {op["opcode"] for op in kept}
    ops, bufs = _tape([_negate(0, 4)])
    folded = replay_opt._optimize_tape(ops, bufs, {4})
    assert _replay.OP_ROTATE not in {op["opcode"] for op in folded}


def test_live_ranges_cover_masks_and_loops_that_may_not_run() -> None:
    """A buffer written in a loop that can end early keeps its value from one outer iteration to the next."""
    begin = {"opcode": _replay.OP_LOOP_BEGIN, "n": 3, "count_dyn_idx": -1}
    end = {"opcode": _replay.OP_LOOP_END}

    masks = [_buffer(_replay.BUF_INPUT), _buffer(_replay.BUF_BITMASK), _buffer(_replay.BUF_SCRATCH)]
    ops = [
        {"opcode": _replay.OP_BM_NOT, "in_bufs": (1,), "out": 1},
        begin,
        {"opcode": _replay.OP_BM_MASKFILL, "in_bufs": (1, 0, -1), "out": 2},
        _negate(0, 2),
        end,
    ]
    ranges = replay_opt._live_ranges(ops, masks, set())
    assert ranges.last[1] == 4

    # The inner loop's count is read at run time, so its write may not happen in some outer iteration.
    maybe = {**begin, "count_dyn_idx": 0}
    bufs = [_buffer(_replay.BUF_INPUT), _buffer(_replay.BUF_SCRATCH), _buffer(_replay.BUF_OUTPUT)]
    ops = [begin, maybe, _negate(0, 1), end, _negate(1, 2), end]
    ranges = replay_opt._live_ranges(ops, bufs, set())
    assert (ranges.first[1], ranges.last[1]) == (0, 5)
    ops = [begin, begin, _negate(0, 1), end, _negate(1, 2), end]
    ranges = replay_opt._live_ranges(ops, bufs, set())
    assert ranges.first[1] >= 1 and ranges.last[1] == 4


# ---------------------------------------------------------------------------
# Operations whose result is not used
# ---------------------------------------------------------------------------

def _dead_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Divide, and return something else."""
    ratio = a / b  # noqa: F841
    return b + 1.0


def _dead_sqrt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Take a square root that is not used."""
    root = np.sqrt(b)  # noqa: F841
    return a + 1.0


def _dead_exp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute an exponential that is not used."""
    power = np.exp(b)  # noqa: F841
    return a + 1.0


def _dead_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a product that is not used."""
    square = b * b  # noqa: F841
    return a + 1.0


def _dead_cast(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Convert to a narrower type without using the result."""
    narrow = b.astype(np.float32)  # noqa: F841
    return a + 1.0


def _dead_chain(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Use a quotient only in an array that is not used."""
    mask = (a / b) > 1.0  # noqa: F841
    return a + 1.0


def _dead_in_place(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Divide an unused temporary in place."""
    t = a * 1.0
    t /= b
    return a + 1.0


@pytest.mark.parametrize("func, value", [
    (_dead_divide, 0.0), (_dead_sqrt, -1.0), (_dead_exp, 1e4), (_dead_product, 1e200), (_dead_product, 1e-200),
    (_dead_cast, 1e200), (_dead_chain, 0.0), (_dead_in_place, 0.0),
], ids=["divide", "invalid", "exp", "overflow", "underflow", "cast", "chain", "in-place"])
def test_unused_operation_still_raises_its_flag(func: Callable[..., Any], value: float) -> None:
    """An operation that can raise a flag is computed even if its result is dropped."""
    a, b = np.ones(9), np.ones(9)
    bad = b.copy()
    bad[4] = value
    replay.disable()
    assert _call(func, (a, bad), "raise")[0] == "FloatingPointError"
    _assert_replays(func, a, b, last=(a, bad), errstate="raise")


def test_unused_operation_warns_once_like_numpy() -> None:
    """The warning names the operation, as NumPy's does."""
    a, zero = np.ones(9), np.zeros(9)
    replay.enable()
    for _ in range(CALLS):
        _dead_divide(a, a)
    assert replay.stats()["hits"] >= MIN_HITS
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _dead_divide(a, zero)
    assert [str(w.message) for w in caught] == ["divide by zero encountered in divide"]


def test_unused_lookup_still_checks_its_index() -> None:
    """An index out of bounds is an error even if the rows are not used."""
    def lookup(x: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Take rows and drop them."""
        rows = x[i]  # noqa: F841
        return x + 1.0

    x = _numbers((5, 3))
    _assert_replays(lookup, x, np.array([0, 4, 2]), last=(x, np.array([0, 5, 2])))


def test_unused_silent_operations_are_dropped(tapes: list[list[dict[str, Any]]]) -> None:
    """What can neither raise a flag nor fail is left out when nothing reads it."""
    def silent(x: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Negate, compare, and add whole numbers without using the results."""
        minus = -x
        larger = np.maximum(minus, x)  # noqa: F841
        total = k + k  # noqa: F841
        return x * 2.0

    _assert_replays(silent, _numbers(9), np.arange(9))
    assert len(tapes[-1]) == 1


def test_row_update_by_index_stays_fused(tapes: list[list[dict[str, Any]]]) -> None:
    """`d[np.arange(n), y] -= 1.0` needs the scatter only, and still checks the index."""
    def scores(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Subtract one from the score of the right class."""
        d = np.exp(s)
        d[np.arange(4), y] -= 1.0
        return d / 4.0

    s = _numbers((4, 3))
    _assert_replays(scores, s, np.array([0, 1, 2, 0]), last=(s, np.array([0, 3, 2, 0])))
    assert _replay.OP_SCATTER in _opcodes(tapes)
    assert _replay.OP_GATHER_2D not in _opcodes(tapes)


# ---------------------------------------------------------------------------
# Other rewrites
# ---------------------------------------------------------------------------

def test_equal_calls_are_computed_once_only_when_neither_result_changes(
        tapes: list[list[dict[str, Any]]]) -> None:
    """Two equal calls share a result, unless one result or the operand is written."""
    def shared(x: np.ndarray) -> np.ndarray:
        """Compute the same tanh twice."""
        return np.tanh(x) * 2.0 + np.square(np.tanh(x))

    def result_changes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Change the first result after the second call."""
        a, b = np.tanh(x), np.tanh(x)
        a += 1.0
        return b * 2.0, a * 2.0

    def slice_changes(x: np.ndarray) -> np.ndarray:
        """Change a slice of the first result after the second call."""
        a, b = np.tanh(x), np.tanh(x)
        a[2:5] = 0.0
        return b * 2.0

    def operand_changes(x: np.ndarray) -> np.ndarray:
        """Change the operand between the calls."""
        t = x * 1.0
        a = np.tanh(t)
        t[1:4] += 1.0
        return a - np.tanh(t)

    _assert_replays(shared, _numbers(33))
    assert [op.get("ufunc") for op in tapes[-1]].count(np.tanh) == 1
    for func in (result_changes, slice_changes, operand_changes):
        _assert_replays(func, _numbers(33))


def test_sum_of_squares_with_options() -> None:
    """Only a sum of all elements without `initial` becomes the sum-of-squares kernel."""
    def plain(x: np.ndarray) -> Any:
        """Sum the squares."""
        return np.sum(np.square(x))

    def initial(x: np.ndarray) -> Any:
        """Start the sum at five."""
        return np.sum(np.square(x), initial=5.0)

    def by_axis(x: np.ndarray) -> Any:
        """Sum the squares of each row."""
        return np.sum(np.square(x), axis=1)

    for func in (plain, initial, by_axis):
        _assert_replays(func, _numbers((5, 13)))


def test_constants_keep_their_sign_and_type() -> None:
    """Zeros of both signs, NaN and infinity as constants, beside scalars computed in the function."""
    def zeros(x: np.ndarray) -> tuple[Any, ...]:
        """Add and multiply by zeros of both signs."""
        return (x + 0.0) * -0.0, (x + -0.0) * 0.0, np.where(x > 0.0, -0.0, 0.0)

    def special(x: np.ndarray) -> tuple[Any, ...]:
        """Use NaN and infinity in expressions."""
        return x * np.nan + 1.0, np.minimum(x, np.inf) - 1.0

    def scalars(x: np.ndarray) -> np.ndarray:
        """Use a computed scalar beside constants of about its size."""
        s = np.max(x)
        return (x * s + 1.0) * 2.0 - s

    x = _numbers(19)
    x[[3, 7]] = 0.0, -0.0
    for dtype in FLOAT_TYPES:
        for func in (zeros, special, scalars):
            _assert_replays(func, x.astype(dtype))


def _element_loop() -> tuple[list[dict[str, Any]], list[replay_ir._BufInfo]]:
    """Return the tape of `for i in range(9): t = x[i] * 2.0; y[i] = t`, with `t` in scalar slot 1."""
    double = _replay.NPY_DOUBLE
    bufs = [
        replay_ir._BufInfo(kind=kind, typenum=double, shape=(9,), strides=(8,), contiguous=True)
        for kind in (_replay.BUF_INPUT, _replay.BUF_OUTPUT)
    ]
    marker = {"dyn_idx": 0, "n": 9, "m": 0, "k": 0, "count_dyn_idx": -1, "loop_id": 1}
    ops = [
        {"opcode": _replay.OP_LOOP_BEGIN, **marker},
        {"opcode": _replay.OP_GET_ELEM, "in_bufs": (0,), "out": 0, "dyn_idx": 0, "n": 9, "k": 1, "m": 0},
        {"opcode": _replay.OP_UFUNC_SCALAR, "ufunc": np.multiply, "subop": 2, "out": 1,
         "in_typenums": (double, double), "out_typenum": double, "in_scalar0": 0,
         "c1v": np.float64(2.0).tobytes(), "c1_typenum": double},
        {"opcode": _replay.OP_SET_ELEM, "out": 1, "in_scalar0": 1, "idx_exprs": ((0, ((0, 1),)),)},
        {"opcode": _replay.OP_LOOP_END, **marker},
    ]
    return ops, bufs


def test_batched_loop_leaves_the_scalars_that_are_read_later() -> None:
    """A loop is not turned into array operations when a scalar of its last iteration is still needed."""
    from hotkernels.lazy import dependences

    def _lower(extra: list[dict[str, Any]], **live: Any) -> list[str]:
        """Lower the loop, followed by `extra` ops."""
        ops, bufs = _element_loop()
        ops += extra
        return loop_transforms.lower_loops(ops, bufs, dependences.classify_tape_loops(ops, bufs), **live)

    fill = {"opcode": _replay.OP_FILL, "out": 1, "in_scalar0": 1}
    other = {"opcode": _replay.OP_FILL, "out": 1, "in_scalar0": 7}
    assert _lower([]) == [loop_transforms.SCALAR_ELEMENTWISE_BATCH]
    assert _lower([other]) == [loop_transforms.SCALAR_ELEMENTWISE_BATCH]
    assert _lower([fill]) == [loop_transforms.FUSED_SCALAR_LOOP]
    assert _lower([], live_scalars={1}) == [loop_transforms.FUSED_SCALAR_LOOP]


def test_row_sums_in_a_loop_keep_their_options() -> None:
    """`initial=` of a sum inside a loop is not lost when the loop becomes one reduction."""
    def rows(a: np.ndarray) -> np.ndarray:
        """Sum the squares of each row, starting at five."""
        y = np.zeros(20)
        for i in range(20):
            y[i] = np.sum(a[i] * a[i], initial=5.0)
        return y

    _assert_replays(rows, _numbers((20, 9)))


# ---------------------------------------------------------------------------
# Random programs
# ---------------------------------------------------------------------------

class _ProgramWriter:
    """Writes one random function of two arrays, as Python source."""

    # Numbers that appear in the expressions. The zeros of both signs are different constants.
    CONSTANTS = ("0.0", "-0.0", "1.0", "0.3", "2.0", "-1.5")
    # Lengths of the first axis, around the blocks of the fused kernels.
    LENGTHS = (5, 8, 13, 16, 17, 33, 70)
    # Functions of one array.
    UNARY = ("-", "np.negative", "np.abs", "np.square", "np.exp", "np.tanh")
    # Operators between two arrays.
    BINARY = ("+", "-", "*", "/")

    def __init__(self, seed: int) -> None:
        """Choose the shape and element type of the arguments.

        Args:
            seed: Seed of every choice.
        """
        self.rng = np.random.default_rng(seed)
        n = int(self.rng.choice(self.LENGTHS))
        self.shape: tuple[int, ...] = (n,) if self.rng.random() < 0.7 else (n, 3)
        self.dtype = str(self.rng.choice(["float64", "float64", "float32"]))
        self.arrays = ["x", "y"]
        self.masks: list[str] = []
        self.scalars: list[str] = []
        self.lines: list[str] = []
        self.count = 0

    def pick(self, options: Any) -> str:
        """Return one of `options` at random."""
        return options[int(self.rng.integers(len(options)))]

    def name(self, prefix: str) -> str:
        """Return a new variable name that starts with `prefix`."""
        self.count += 1
        return f"{prefix}{self.count}"

    def operand(self) -> str:
        """Return an array, a scalar computed before, or a constant."""
        chance = self.rng.random()
        if chance < 0.7:
            return self.pick(self.arrays)
        return self.pick(self.scalars if self.scalars and chance < 0.82 else self.CONSTANTS)

    def expression(self, depth: int = 2) -> str:
        """Return an elementwise expression that is an array.

        Args:
            depth: How many operations may be nested.

        Returns:
            Python source.
        """
        chance = self.rng.random()
        if depth == 0 or chance < 0.12:
            return self.pick(self.arrays)
        left = self.expression(depth - 1)
        if chance < 0.35:
            return f"{self.pick(self.UNARY)}({left})"
        right = self.operand() if self.rng.random() < 0.6 else self.expression(depth - 1)
        if self.rng.random() < 0.3:
            left, right = right, left
        if chance < 0.45:
            return f"{self.pick(('np.maximum', 'np.minimum'))}({left}, {right})"
        return f"({left} {self.pick(self.BINARY)} {right})"

    def two_slices(self) -> tuple[str, str]:
        """Return two slices of one length, which may overlap."""
        n = self.shape[0]
        length = int(self.rng.integers(2, n + 1))
        starts = self.rng.integers(0, n - length + 1, 2)
        return f"{starts[0]}:{starts[0] + length}", f"{starts[1]}:{starts[1] + length}"

    def loop(self, indent: int) -> None:
        """Write a loop whose body is a few statements, each of which may use what the last one left."""
        self.lines.append(f"{'    ' * indent}for {self.name('i')} in range({self.pick('235')}):")
        before = list(self.arrays), list(self.masks), list(self.scalars)
        for _ in range(int(self.rng.integers(1, 5))):
            self.statement(indent + 1)
        # A scalar that is assigned only inside a loop is the tracer's matter, so it is not read after the loop.
        self.scalars = before[2]
        if self.rng.random() < 0.4:
            self.arrays, self.masks = before[:2]

    def statement(self, indent: int = 1) -> None:
        """Write one statement, or a loop.

        Args:
            indent: Indentation levels of the statement. A loop is written up to a nesting of two.
        """
        chance = self.rng.random()
        target = self.pick(self.arrays[2:] or self.arrays)
        if chance < 0.25:
            line = f"{self.name('a')} = {self.expression()} * 1.0"
            self.arrays.append(line.split(" ", 1)[0])
        elif chance < 0.42:
            line = f"{target} {self.pick(('+=', '-=', '*='))} {self.expression()}"
        elif chance < 0.55:
            to, source = self.two_slices()
            origin = target if self.rng.random() < 0.5 else self.pick(self.arrays)
            factor = self.pick((*self.CONSTANTS, f"{self.pick(self.arrays)}[{to}]"))
            line = f"{target}[{to}] {self.pick(('=', '+=', '-='))} {origin}[{source}] * {factor}"
        elif chance < 0.66 or (chance < 0.84 and not self.masks):
            # The comparison reads a temporary, so that when the tracer records it does not matter.
            made = f"({self.pick(self.arrays)} * 1.0) {self.pick(('<', '>', '<=', '>=', '!='))} {self.operand()}"
            if self.masks and self.rng.random() < 0.4:
                made = self.pick((f"~{self.pick(self.masks)}", f"{self.pick(self.masks)} & {self.pick(self.masks)}",
                                  f"{self.pick(self.masks)} | ({made})"))
            line = f"{self.name('m')} = {made}"
            self.masks.append(line.split(" ", 1)[0])
        elif chance < 0.75:
            branches = [self.operand(), self.pick(self.arrays)]
            if len(self.shape) > 1 and self.rng.random() < 0.4:
                branches[0] = f"{self.pick(self.arrays)}[0]"
            self.rng.shuffle(branches)
            line = f"{self.name('a')} = np.where({self.pick(self.masks)}, {branches[0]}, {branches[1]})"
            self.arrays.append(line.split(" ", 1)[0])
        elif chance < 0.84:
            line = f"{target}[{self.pick(self.masks)}] {self.pick(('=', '*=', '+='))} {self.pick(self.CONSTANTS)}"
        elif chance < 0.92 or indent > 2:
            line = f"{self.name('s')} = np.{self.pick(('sum', 'max', 'min', 'mean'))}({self.expression(1)})"
            self.scalars.append(line.split(" ", 1)[0])
        else:
            self.loop(indent)
            return
        self.lines.append("    " * indent + line)

    def function(self) -> str:
        """Write the whole function.

        Returns:
            Source of `def program(x, y)`, which returns up to three of the values it computed.
        """
        for _ in range(int(self.rng.integers(3, 10))):
            self.statement()
        made = self.arrays[2:] + self.scalars + self.masks or ["x + 0.0"]
        size = min(len(made), int(self.rng.integers(1, 4)))
        results = ", ".join(self.rng.choice(made, size, replace=False))
        return "\n".join(["def program(x, y):", *self.lines, f"    return {results}"]) + "\n"


def _program_calls(writer: _ProgramWriter, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the arguments of each call of a random program: new numbers every time, special values at the end."""
    rng = np.random.default_rng([seed, 1])
    calls = [tuple(rng.standard_normal(writer.shape).astype(writer.dtype) for _ in range(2)) for _ in range(CALLS)]
    for array in calls[-1]:
        array[rng.integers(writer.shape[0])] = rng.choice([np.inf, np.nan, 0.0, -0.0])
    return calls


@pytest.mark.parametrize("batch", range(FUZZ_BATCHES))
def test_random_programs_match_numpy(batch: int) -> None:
    """Random functions of updates, overlapping slices, masks, `np.where`, sums and loops give NumPy's bits."""
    replayed = 0
    for seed in range(batch * FUZZ_PROGRAMS, (batch + 1) * FUZZ_PROGRAMS):
        writer = _ProgramWriter(seed)
        source = writer.function()
        namespace: dict[str, Any] = {"np": np}
        exec(compile(source, "<program>", "exec"), namespace)  # noqa: S102 - the source is written above
        program = namespace["program"]
        calls = _program_calls(writer, seed)
        replay.disable()
        expected = [_call(program, call, "ignore") for call in calls]
        replay.clear()
        replay.enable()
        hits_before = replay.stats()["hits"]
        for index, call in enumerate(calls):
            assert _call(program, call, "ignore") == expected[index], f"seed {seed}, call {index}\n{source}"
        replayed += replay.stats()["hits"] > hits_before
    assert replayed >= FUZZ_MIN_REPLAYED * FUZZ_PROGRAMS, replayed
