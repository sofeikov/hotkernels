"""Assignments, views, ownership and element types are the same with `replay=True` as without.

Each test calls functions with and without replay on equal arguments. It compares
the values, the type numbers, the strides, the owner of the memory, which results
and arguments are the same object or share memory, the arguments afterwards, the
exceptions and the warnings. It also fixes whether a function is replayed, so that
a limit cannot refuse a common form without notice.

The rules are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import types
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from hotkernels import replay

pytestmark = pytest.mark.skipif(not replay.supported(), reason="replay needs a supported CPython build")

# Calls that are compared: the first is plain, the second is recorded, the rest can replay.
CALLS = 6
# Number of the first call whose arguments differ in kind, after a tape exists.
LATE = 4
# Slices of the overlap test: the length of the array, its steps, and the length of each selection.
OVERLAP_LENGTH, OVERLAP_STEPS, OVERLAP_COUNT = 9, (-2, -1, 1, 2), 3

Function = Callable[..., Any]
Arguments = Callable[[int], tuple[Any, ...]]


@pytest.fixture(autouse=True)
def fresh_replay() -> Iterator[None]:
    """Start each test without tapes, and leave replay off."""
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def _describe(value: Any, seen: list[np.ndarray]) -> Any:
    """Describe a value with everything a caller can see of it.

    Args:
        value: A result, an argument, or a part of one.
        seen: Arrays described before, to which this one is compared. The value is added.

    Returns:
        An object that is equal only for values a caller cannot tell apart.
    """
    if isinstance(value, np.ndarray):
        base = value.base
        relations = [(value is other, base is other, np.shares_memory(value, other)) for other in seen]
        seen.append(value)
        flags = value.flags
        # The padding of a long double is not part of its value.
        contents = repr(value.tolist()) if value.dtype.char == "g" else value.tobytes()
        owner = None if base is None else (type(base), getattr(base, "shape", None), getattr(base, "strides", None))
        return ("array", value.dtype.num, value.dtype.str, value.shape, value.strides, contents,
                flags.owndata, flags.writeable, owner, relations)
    if isinstance(value, np.generic):
        return ("scalar", value.dtype.num, value.tobytes())
    if isinstance(value, (tuple, list)):
        return (type(value), [_describe(item, seen) for item in value])
    return (type(value), repr(value))


def _outcome(fn: Function, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Call a function and describe the call.

    Args:
        fn: The function.
        args: Its arguments, which it may change.

    Returns:
        The arguments afterwards, the result or the exception, and the warnings.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = ("returned", fn(*args))
        except Exception as error:  # noqa: BLE001 - an exception is a result here
            result = ("raised", (type(error).__name__, str(error)))
    seen: list[np.ndarray] = []
    return (_describe(args, seen), result[0], _describe(result[1], seen),
            [(item.category, str(item.message)) for item in caught])


def _compare(fn: Function, make: Arguments, replayed: bool | None) -> None:
    """Compare replayed calls of a function with plain ones.

    Args:
        fn: The function.
        make: Makes the arguments of a call from its number. The same number gives equal arguments.
        replayed: Whether a tape must run, must not run, or may do either.
    """
    replay.clear()
    plain = types.FunctionType(fn.__code__.replace(co_name=fn.__name__ + "_plain"), fn.__globals__, fn.__name__)
    for call in range(CALLS):
        replay.disable()
        want = _outcome(plain, make(call))
        replay.enable()
        got = _outcome(fn, make(call))
        assert got == want, f"{fn.__name__}, call {call}"
    if replayed is not None:
        assert (replay.stats()["hits"] > 0) == replayed, (fn.__name__, replay.stats())


def _compile(body: str, arguments: str) -> Function:
    """Make a function from its text.

    Args:
        body: Its statements, separated by semicolons or lines.
        arguments: Its parameter list.

    Returns:
        The function, which reads `np` as its only global.
    """
    lines = body.split("\n")
    namespace: dict[str, Any] = {"np": np}
    exec(f"def f({arguments}):\n" + "\n".join("    " + line for line in lines), namespace)  # noqa: S102
    return namespace["f"]


def _matrix(call: int) -> tuple[np.ndarray, np.ndarray]:
    """Make a matrix whose values differ from call to call, and two column numbers."""
    return np.arange(12.0).reshape(3, 4) + call, np.array([0, 2])


def _square(call: int) -> tuple[np.ndarray, np.ndarray]:
    """Make a square matrix, and positions that are all zero in the calls before `LATE`."""
    return np.arange(36.0).reshape(6, 6) + call, np.array([2, 1, 0]) * (call >= LATE)


def _flags(call: int) -> tuple[np.ndarray]:
    """Make a matrix of booleans that differ from call to call."""
    return (((np.arange(36) + call) % 3 == 0).reshape(6, 6),)


# ---- Element types.


@pytest.mark.parametrize("body", [
    "return i.astype(np.longlong)",
    "return i.astype(np.longlong, copy=False)",
    "return np.asarray(i, dtype=np.longlong)",
    "return np.array(i, dtype=np.longlong)",
    "return np.zeros(3, dtype=np.longlong)",
    "return np.full(3, 1, dtype=np.longlong)",
    "return i + np.longlong(3)",
    "return i.sum(dtype=np.longlong)",
    "return a.astype(np.longdouble)",
])
def test_a_type_that_only_equals_a_supported_one_keeps_its_number(body: str) -> None:
    """`np.longlong` and `np.int64` are equal and hash alike, but their elements have different types."""
    _compare(_compile(body, "a, i"), _matrix, None)


def test_the_usual_types_are_replayed() -> None:
    """The check of the type number does not refuse the types that replay supports."""
    for name in ("bool", "int8", "uint16", "int32", "int64", "float16", "float32", "float64", "complex128"):
        _compare(_compile(f"return a.astype(np.{name}), np.zeros(3, dtype=np.{name})", "a, i"), _matrix, True)


@pytest.mark.parametrize("body", [
    "return np.full(3, z[0], dtype=np.float64)",
    "return np.full_like(z.real, z[0])",
    "return np.linspace(0.0, 1.0 + 1.0j, 3, dtype=np.float64) + z.real",
])
def test_a_complex_number_made_real_warns_on_every_call(body: str) -> None:
    """NumPy gives a `ComplexWarning` for a fill and for `np.linspace`, as for `astype`."""
    _compare(_compile(body, "z"), lambda call: ((np.arange(3.0) + call) * (1 + 1j),), False)


# ---- Views and ownership.


def test_the_real_part_of_a_real_array_is_the_array_itself() -> None:
    """`x.real` makes a view for a complex array only."""
    _compare(_compile("return np.real(a * 2.0), (a + 1.0).real", "a, i"), _matrix, True)
    _compare(_compile("b = np.real(a)\nb += 1.0\nreturn b, a.T.real", "a, i"), _matrix, True)
    _compare(_compile("z = a * 1j\nreturn z.real, z.imag", "a, i"), _matrix, True)


def test_np_array_without_a_needed_copy_returns_the_argument() -> None:
    """`np.array(a, copy=None)` is `a`, so that a write to the result changes the argument."""
    _compare(_compile("b = np.array(a, copy=None)\nb[0] = 99.0\nreturn a", "a, i"), _matrix, True)
    _compare(_compile("b = np.array(a, copy=None)\nb += 1.0\nreturn b", "a, i"), _matrix, True)
    _compare(_compile("return np.array(a, copy=None, dtype=np.float32)", "a, i"), _matrix, True)
    _compare(_compile("return np.array(a, copy=True)", "a, i"), _matrix, True)
    _compare(_compile("return np.array(a, copy=0) + 1.0", "a, i"), _matrix, None)


@pytest.mark.parametrize("body", [
    "return np.linspace(0.0, 1.0, 5)",
    "return np.linspace([0, 1], [2, 3], 4, axis=1)",
    "return np.linspace(0, 10, 5, dtype=np.int64), np.linspace(0.0, 1.0, 0)",
    "return a.T.reshape(-1), a.T.reshape(4, 3)",
    "return (a * 2.0).T.reshape(2, 6)[1:]",
    "return (a + 1.0).T.T, a.T.T",
    "return a[:, i]",
    "return a[..., i][1:], a[i]",
    "b = a[:, i]\nb += 1.0\nreturn b, a",
    "return np.mgrid[0:2, 0:3][1]",
    "rows, columns = np.mgrid[0:2, 0:3]\nreturn rows, columns",
    "return np.flatnonzero(a[0] > 2.0)",
    "return np.nonzero(a[0] > 2.0)",
    "k = np.flatnonzero(a[0] > 2.0)\nk += 1\nreturn k",
    "return np.tri(3), a[a > 3.0]",
])
def test_a_view_of_an_array_that_nobody_else_sees_does_not_own_its_data(body: str) -> None:
    """Some of NumPy's functions fill a new array and return a view of it."""
    _compare(_compile(body, "a, i"), _matrix, True)


@pytest.mark.parametrize("body", [
    "return a[:, 1:], a.reshape(-1), a[:], a.T",
    "return (a * 2.0)[:, 1:], (a * 2.0).reshape(-1)",
    "return a.T.reshape(-1), a[:, i]",
])
def test_a_slice_of_an_array_without_elements_is_a_view(body: str) -> None:
    """No two arrays without elements overlap, but a slice still has the argument as its base."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        """Make a read-only matrix without rows."""
        empty = np.zeros((0, 3))
        empty.flags.writeable = False
        return empty, np.zeros(1, dtype=np.int64)

    _compare(_compile(body, "a, i"), make, True)


def test_an_empty_slice_of_an_array_with_elements_is_a_view() -> None:
    """The view has no elements, its base has."""
    _compare(_compile("return a[1:1], a[3:], (a * 2.0)[0:0], (a * 2.0)[:, 4:]", "a, i"), _matrix, True)


def test_one_view_returned_twice_is_one_object() -> None:
    """The two results are the same object, not two views of the same memory."""
    _compare(_compile("v = a[1:]\nreturn v, v", "a, i"), _matrix, None)
    _compare(_compile("v = a.T\nreturn v, v", "a, i"), _matrix, None)
    _compare(_compile("v = a + 1.0\nreturn v, v, v[1:], v[1:], a, a", "a, i"), _matrix, True)


@pytest.mark.filterwarnings("ignore:Setting the shape")
def test_an_array_with_a_new_shape_still_owns_its_data() -> None:
    """`x.shape = s` changes the array where it is. From version 2.5 on NumPy warns of it, which stops the trace."""
    _compare(_compile("b = a + 1.0\nb.shape = (4, 3)\nreturn b", "a, i"), _matrix, None)
    fn = _compile("b = a + 1.0\nb.shape = (4, 3)\nreturn b.sum(axis=0)", "a, i")
    want = [fn(*_matrix(call)) for call in range(CALLS)]
    replay.clear()
    replay.enable()
    for call in range(CALLS):
        assert np.array_equal(fn(*_matrix(call)), want[call])
    assert (replay.stats()["hits"] > 0) == (np.lib.NumpyVersion(np.__version__) < "2.5.0")


@pytest.mark.parametrize("body", [
    "return np.var(a, axis=0), np.var(a, axis=1), np.var(a, axis=2)",
    "return np.var(a, axis=2, keepdims=True), np.var(a, axis=())",
    "return np.var(a, axis=(0, 2)), np.var(a, axis=1, mean=np.mean(a, axis=1, keepdims=True))",
])
def test_var_keeps_the_memory_order_of_its_input(body: str) -> None:
    """`np.var` of a transposed array is in Fortran order where NumPy's is."""
    def make(call: int) -> tuple[np.ndarray]:
        """Make an array in Fortran order."""
        return ((np.arange(24.0).reshape(2, 3, 4) ** 2 + call).transpose(2, 1, 0),)

    _compare(_compile(body, "a"), make, True)


@pytest.mark.parametrize("body", [
    "return a.T.sum(axis=0, keepdims=True), a.T.max(axis=1, keepdims=True), a.T.mean(axis=0, keepdims=True)",
    "return np.copy(a.T[:1]), np.array(a.T[:1]), a.T[:1].astype(np.float32), np.zeros_like(a.T[:1])",
])
def test_an_axis_of_length_one_has_the_stride_that_numpy_gives_it(body: str) -> None:
    """Such a stride moves no element, but a program can read it."""
    _compare(_compile(body, "a, i"), _matrix, True)


# ---- Assignments within one array.


@pytest.mark.parametrize("body", [
    "x[::2] = x[:5]",
    "x[1:6] = x[::2]",
    "x[::-2] = x[4::-1]",
])
def test_an_overlapping_copy_with_two_strides_reads_what_it_wrote(body: str) -> None:
    """NumPy makes no copy of a one-dimensional source that runs in the same direction as the target."""
    _compare(_compile(body + "\nreturn x", "x"), lambda call: (np.arange(9.0) + call,), False)


@pytest.mark.parametrize("body", ["x[:5] = x[::2]", "x[:3] = x[::3]", "x[8:2:-2] = x[5:2:-1]", "x[4:] = x[::2]"])
def test_an_overlapping_copy_that_reads_ahead_of_its_writes_is_replayed(body: str) -> None:
    """Each element is read before it is written over, in the direction in which NumPy copies."""
    _compare(_compile(body + "\nreturn x", "x"), lambda call: (np.arange(9.0) + call,), True)


def test_every_pair_of_slices_of_one_array_is_copied_as_numpy_does() -> None:
    """Equal strides, opposite strides and slices that do not overlap give NumPy's bits, with a tape or without."""
    slices = [slice(first, None if first + step * OVERLAP_COUNT < 0 else first + step * OVERLAP_COUNT, step)
              for step in OVERLAP_STEPS for first in range(OVERLAP_LENGTH)
              if 0 <= first + step * (OVERLAP_COUNT - 1) < OVERLAP_LENGTH]
    replays = 0
    for target in slices[::2]:
        for source in slices:
            body = (f"x[{target.start}:{target.stop}:{target.step}] = x[{source.start}:{source.stop}:{source.step}]\n"
                    "return x")
            _compare(_compile(body, "x"), lambda call: (np.arange(float(OVERLAP_LENGTH)) + call,), None)
            replays += replay.stats()["hits"] > 0
    assert replays > len(slices) * len(slices[::2]) // 2


@pytest.mark.parametrize("body", [
    "for k in range(6):\n    a[k] = a[:, 5 - k]",
    "for k in range(6):\n    r = a[k]\n    r[::2] = r[0:3]",
    "a[1] = a[:, 4]",
])
def test_a_row_made_of_a_column_that_crosses_it_is_left_to_numpy(body: str) -> None:
    """In a loop the overlap may begin at an iteration that was not recorded."""
    _compare(_compile(body + "\nreturn a", "a, p"), _square, False)


@pytest.mark.parametrize("body", [
    "for k in range(1, 6):\n    a[k] = a[k - 1]",
    "for k in range(6):\n    a[k] = a[:, k]",
    "for k in range(6):\n    r = a[k]\n    r[1:5] = r[0:4]",
    "a[0] = a[:, 0]\na[1:] = a[:-1]\na[:] = a.T\na[:, 0] = a[0, 3:4]",
    "u = a[0]\nu[1:] = u[:-1]\nu[::-1] = u",
])
def test_a_harmless_copy_within_one_array_is_replayed(body: str) -> None:
    """Equal strides, two dimensions, or an element that is only written over itself."""
    _compare(_compile(body + "\nreturn a", "a, p"), _square, True)


def test_part_of_a_row_from_a_loop_may_overlap_in_a_later_iteration() -> None:
    """A slice of `a[k]` moves with the loop as `a[k]` does."""
    _compare(_compile("for k in range(6):\n    r = a[k]\n    r[1:3] += a[4][0:2]\nreturn a", "a, p"), _square, True)
    _compare(_compile("for k in range(6):\n    r = a[k]\n    r[1:3] = a[4][0:2]\nreturn a", "a, p"), _square, True)


@pytest.mark.parametrize("body", [
    "r = m[0]\nr[r[::-1]] = False",
    "r = m[0]\nq = r[::-1]\nr[q] = q[q]",
    "r = m[0]\nr[r[::-1]] += True",
])
def test_a_mask_that_overlaps_its_target_changes_while_it_is_read(body: str) -> None:
    """NumPy does not copy such a mask."""
    _compare(_compile(body + "\nreturn m", "m"), _flags, False)


def test_a_mask_that_is_the_target_or_does_not_overlap_it_is_replayed() -> None:
    """An element of the mask is read before it is written, or never written."""
    _compare(_compile("m[m] = False\nreturn m", "m"), _flags, True)
    _compare(_compile("m[0][m[1]] = False\nreturn m", "m"), _flags, True)
    _compare(_compile("r = m[0]\nr[~r[::-1]] = False\nreturn m", "m"), _flags, True)


@pytest.mark.parametrize("body", [
    "a[p[0]] = a[0]",
    "a[:, p[0]] = a[:, 0]",
    "a[p[0]:p[0] + 2] = a[0:2]",
    "a[len(p[p > 1]):2] = a[0:2]",
])
def test_a_row_copied_to_a_computed_position_is_not_lost(body: str) -> None:
    """In the traced call the row is copied onto itself; a later call copies it elsewhere."""
    _compare(_compile(body + "\nreturn a", "a, p"), _square, False)


def test_an_augmented_assignment_is_replayed() -> None:
    """Python assigns the changed view back to its own place, which writes nothing."""
    _compare(_compile("a[0] += 1.0\na[1:3] *= 2.0\na[:, 1] -= 1.0\nreturn a", "a, p"), _square, True)
    _compare(_compile("for k in range(1, 6):\n    a[k] += a[k - 1]\nreturn a", "a, p"), _square, True)


@pytest.mark.parametrize("body", [
    "a[:] = a",
    "a[...] = a",
    "a[0] = a[0]",
    "m = a > 3.0\na[m] = a[m]",
    "a[1] += 1.0",
])
def test_an_assignment_to_a_read_only_array_raises(body: str) -> None:
    """The writeable flag is guarded also where the assignment changes no element."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        """Make a matrix that is read-only from call `LATE` on."""
        a, p = _square(call)
        a.flags.writeable = call < LATE
        return a, p

    _compare(_compile(body + "\nreturn a.sum()", "a, p"), make, True)


# ---- Errors that a value of a later call causes.


@pytest.mark.parametrize("body", [
    "return i ** p",
    "return np.power(i, p)",
    "x += 1.0\ni **= p\nx += 1.0\nreturn x",
    "x += 1.0\nunused = i ** p\nreturn x",
    "for k in range(3):\n    x += i ** p\nreturn x",
    "m = x > 1.0\nreturn np.power(i[m], p[m])",
    "return i.reshape(2, 3).T ** p.reshape(3, 2)",
])
def test_a_negative_integer_exponent_raises_value_error(body: str) -> None:
    """The error of NumPy's loop reaches the caller, and nothing of the call is kept but what NumPy did."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Make bases and exponents, with a negative exponent from call `LATE` on."""
        return np.arange(6.0) + call, np.arange(1, 7), np.array([1, 2, 3, 2, 1, -2 if call >= LATE else 2])

    _compare(_compile(body, "x, i, p"), make, True)


@pytest.mark.parametrize("target", ["int8", "int16", "int32", "int64", "uint8", "uint32", "uint64"])
@pytest.mark.parametrize("body", [
    "a[0] = s.sum()\nreturn a",
    "a[1:] = s.sum()\nreturn a",
    "for k in range(3):\n    a[k] = s[k]\nreturn a",
    "b = np.zeros_like(a)\nb[0] = s[0]\nreturn a + a",
    "a[a == 0] = s[0]\nreturn a",
    "return np.full_like(a, s[0])",
])
def test_an_integer_that_does_not_fit_raises_or_wraps_as_in_numpy(body: str, target: str) -> None:
    """NumPy raises `OverflowError` for an element or slice of a signed type and wraps the integer elsewhere."""
    for large in (300, -70_000, 6 * 10**10, np.iinfo(np.int64).min + 1):
        _compare(_compile(body, "a, s"), lambda call, large=large: (
            np.zeros(3, dtype=target), np.array([large if call >= LATE else 7, 0, 0])), True)
    _compare(_compile(body, "a, s"), lambda call: (
        np.zeros(3, dtype=target), np.array([2**63 + 5 if call >= LATE else 7, 0, 0], dtype=np.uint64)), True)


# ---- Arrays whose own elements share memory, selections that are dropped, and indices of nothing.


def _windows(call: int) -> tuple[np.ndarray]:
    """Make the overlapping windows of a vector."""
    return (np.lib.stride_tricks.sliding_window_view(np.arange(8.0) + call, 3, writeable=True),)


def _frames(call: int) -> tuple[np.ndarray]:
    """Make overlapping frames whose rows are in reverse, over a vector."""
    base = np.arange(12.0) + call
    return (np.lib.stride_tricks.as_strided(base, (4, 4), (16, 8))[::-1],)


@pytest.mark.parametrize("make", [_windows, _frames])
@pytest.mark.parametrize(("body", "replayed"), [
    ("x += 1.0; return x", False),
    ("x *= x * 0.5 + 1; return x", False),
    ("np.sqrt(x, out=x); return x", False),
    ("x[1:] += x[:-1]; return x", False),
    ("x[0] = 5.0; return x", False),
    ("x -= x.mean(axis=0); return x", False),
    ("for i in range(3): x *= 1.5\nreturn x", False),
    ("return x * 2.0 + x.sum(axis=1, keepdims=True)", True),
])
def test_an_array_whose_elements_share_memory(make: Arguments, body: str, replayed: bool) -> None:
    """NumPy computes every element before it stores one. Such an array can be read in a tape, not written."""
    _compare(_compile(body, "x"), make, replayed=replayed)


def test_ordinary_views_can_be_written() -> None:
    """The columns, the rows in reverse and the transpose of an array share no memory among their elements."""
    for view in (np.s_[:, ::2], np.s_[::-1], np.s_[::2, 1:3]):
        _compare(_compile("x += 1.0; return x", "x"), lambda call, view=view: (_matrix(call)[0][view],), replayed=True)
    _compare(_compile("x += 1.0; return x", "x"), lambda call: (_matrix(call)[0].T,), replayed=True)


@pytest.mark.parametrize(("body", "dtype"), [
    ("t = x[x > 0]; t *= 0.5; return x[1:]", "i8"),
    ("t = x[x > 0]; t += 300; return x[1:]", "i1"),
    ("t = x[x > 0]; t /= 0; return x[1:]", "f8"),
    ("t = x[x > 0]; t *= 1e200; return x[1:]", "f8"),
    ("t = x[x > 0]; t -= 1.0; return x.sum(), t", "f8"),
])
def test_changed_selection_that_is_dropped(body: str, dtype: str) -> None:
    """The error or warning of an operation on `x[mask]` is given also if the selection is not stored back."""
    def make(call: int) -> tuple[np.ndarray]:
        """Make an array with gaps, whose last calls overflow."""
        x = (np.arange(24.0).reshape(4, 6) - 3 + call).astype(dtype)
        if call >= LATE and dtype == "f8":
            x[2, 2] = 1e200
        return (x[:, ::2],)

    _compare(_compile(body, "x"), make, replayed=False)


def test_changed_selection_that_is_stored_replays() -> None:
    """`x[mask] *= s` is on the tape."""
    _compare(_compile("x[x > 3] *= 0.5; return x", "x"), lambda call: (_matrix(call)[0][:, ::2],), replayed=True)


@pytest.mark.parametrize("body", [
    "q = x[x > 0][y[y > 0] > 1]; return x * 2",
    "j = np.flatnonzero(y > 0); q = x[j > 1]; x[0] = 5.0; return x",
])
def test_mask_of_another_length_than_its_target(body: str) -> None:
    """Two selections that have one length in the traced call need not have it later."""
    def make(call: int) -> tuple[np.ndarray, np.ndarray]:
        """Make two vectors with as many positive elements, until the late calls."""
        x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])
        if call >= LATE:
            y[0] = -1.0
        return x, y

    _compare(_compile(body, "x, y"), make, replayed=False)


@pytest.mark.parametrize(("body", "shape"), [
    ("return np.take(x, i, axis=0)", (3, 0)),
    ("return x[i]", (3, 0, 2)),
    ("return x[:, i]", (0, 3)),
])
def test_index_out_of_range_in_an_empty_array(body: str, shape: tuple[int, ...]) -> None:
    """An index is checked also where it selects no elements."""
    _compare(_compile(body, "x, i"), lambda call: (np.ones(shape), np.array([0, 1, 2 if call < LATE else 7])),
             replayed=True)


def test_small_view_of_a_large_table_is_not_recorded() -> None:
    """A recording copies the gaps of a view as well, so it refuses one that spans too much memory."""
    # Pages that nothing touches take no memory.
    table = np.zeros((1000, 40_000))
    _compare(_compile("return x[:, 3] * 2.0", "x"), lambda call: (table[:, :8],), replayed=False)
    _compare(_compile("return x[:, 3] * 2.0", "x"), lambda call: (table[:100, :8],), replayed=True)
