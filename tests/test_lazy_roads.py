"""Every road by which a value can leave a lazy array without `gather()`: docs/lazy-design.md, "Every road out".

A lenient array gives NumPy's answer on each road, and the log and the
counters name the road; a strict array raises `NotGathered` with nothing
computed. Roads that need no value compute nothing for either kind. The
lists the layer keeps of NumPy's functions and methods are held to NumPy
itself. Like every `test_lazy_*` module, it runs once in Python alone and
once with the C core.
"""
from __future__ import annotations

import collections.abc
import copy
import inspect
import math
import operator
import pickle
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy
import pytest

from prototypes.lazy import LazyArray, NotGathered, array, get_lazy, graph

lazy = get_lazy()
# A stand-in whose arrays refuse to give their values without gather().
strict = get_lazy(strict=True)
# The values every road is taken with: an array of two dimensions, and the sum of it.
DATA = numpy.arange(6.0).reshape(2, 3) + 0.25
# A road: given the module the program uses, an array, the array's sum and a file to write, what the program gets.
Road = Callable[[Any, Any, Any, Path], Any]

# Each road out, by what the log and the counters call it. The array is pending when a road is taken.
ROADS: dict[str, Road] = {
    "float()": lambda np, x, total, path: float(total),
    "int()": lambda np, x, total, path: int(total),
    "complex()": lambda np, x, total, path: complex(total),
    "A truth test (if, while, and, or, not)": lambda np, x, total, path: bool(total > 0),
    "Use as an index or in range()": lambda np, x, total, path: list(range((x > 2).sum())),
    "The in operator": lambda np, x, total, path: 2.25 in x,
    "Formatting with '.3f'": lambda np, x, total, path: f"{total:.3f}",
    "round()": lambda np, x, total, path: round(total, 1),
    "math.trunc()": lambda np, x, total, path: math.trunc(total),
    "Conversion to an ndarray": lambda np, x, total, path: numpy.asarray(x).copy(),
    "The attribute .flat": lambda np, x, total, path: list(x.flat),
    "The attribute .strides": lambda np, x, total, path: x.strides,
    "ndarray.tolist": lambda np, x, total, path: x.tolist(),
    "ndarray.item": lambda np, x, total, path: x.item(4),
    "ndarray.tobytes": lambda np, x, total, path: x.tobytes(),
    "ndarray.dumps": lambda np, x, total, path: pickle.loads(x.dumps()),
    "ndarray.tofile": lambda np, x, total, path: (x.tofile(path), path.read_bytes())[1],
    "ndarray.dump": lambda np, x, total, path: (x.dump(path), numpy.load(path, allow_pickle=True))[1],
    "np.save": lambda np, x, total, path: (numpy.save(path.with_suffix(".npy"), x),
                                           numpy.load(path.with_suffix(".npy")))[1],
    "np.savez": lambda np, x, total, path: (np.savez(path.with_suffix(".npz"), x=x),
                                            numpy.load(path.with_suffix(".npz"))["x"])[1],
    "np.savez_compressed": lambda np, x, total, path: (np.savez_compressed(path.with_suffix(".npz"), x=x),
                                                       numpy.load(path.with_suffix(".npz"))["x"])[1],
    "np.savetxt": lambda np, x, total, path: (np.savetxt(path, x), path.read_text())[1],
    "np.allclose": lambda np, x, total, path: np.allclose(x, x + 1e-12),
    "np.array_equal": lambda np, x, total, path: np.array_equal(x, x),
    "np.array_equiv": lambda np, x, total, path: np.array_equiv(x, x[0]),
    "np.array2string": lambda np, x, total, path: np.array2string(x),
    "np.array_repr": lambda np, x, total, path: np.array_repr(x),
    "np.array_str": lambda np, x, total, path: np.array_str(x),
    "np.shares_memory": lambda np, x, total, path: np.shares_memory(x, x[0]),
    "np.may_share_memory": lambda np, x, total, path: np.may_share_memory(x, x[0]),
    "Pickling": lambda np, x, total, path: pickle.loads(pickle.dumps(x)),
    "DLPack export (np.from_dlpack and the like)": lambda np, x, total, path: numpy.from_dlpack(x).copy(),
    "float64.is_integer": lambda np, x, total, path: total.is_integer(),
    "float64.as_integer_ratio": lambda np, x, total, path: total.as_integer_ratio(),
    "float64.hex": lambda np, x, total, path: total.hex(),
}


def settled(value: Any) -> Any:
    """Make what a road gave comparable with what the same line gives with NumPy.

    Args:
        value: What the road gave.

    Returns:
        The gathered value for a lazy array; anything else as it is.
    """
    return value.gather() if isinstance(value, LazyArray) else value


def agree(expected: Any, got: Any) -> bool:
    """Say whether a road gave what NumPy gives: the same type and, for an array, the same element type and bits.

    Args:
        expected: What the line gave with NumPy.
        got: What it gave with the stand-in, settled.

    Returns:
        True when nothing distinguishes them.
    """
    if isinstance(expected, numpy.ndarray):
        return (type(got) is numpy.ndarray and got.dtype == expected.dtype and got.shape == expected.shape
                and got.tobytes() == expected.tobytes())
    return type(got) is type(expected) and got == expected


@pytest.mark.parametrize("road", ROADS)
def test_each_road_out_gives_numpys_answer_and_is_counted(road: str, tmp_path: Path):
    """A pending lenient array gives on each road what NumPy gives, and the count names the road."""
    take = ROADS[road]
    plain = DATA * 2
    expected = take(numpy, plain, plain.sum(), tmp_path / "numpy")
    x = lazy.asarray(DATA.copy()) * 2
    total = x.sum()
    graph.COUNTS.reset()
    got = settled(take(lazy, x, total, tmp_path / "lazy"))
    assert agree(expected, got), road
    assert graph.COUNTS.needed.get(road, 0) >= 1, (road, graph.COUNTS.needed)


@pytest.mark.parametrize("road", ROADS)
def test_each_road_out_of_a_strict_array_refuses_with_nothing_computed(road: str, tmp_path: Path):
    """A pending strict array raises NotGathered on each road, before anything is computed or written."""
    x = strict.asarray(DATA.copy()) * 2
    total = x.sum()
    written = tmp_path / "strict"
    with pytest.raises(NotGathered):
        ROADS[road](strict, x, total, written)
    assert x._node.pending and total._node.pending, road
    assert not list(tmp_path.iterdir()), road


def test_a_strict_array_refuses_even_with_its_values():
    """A strict array that was gathered still refuses every road: the program does not depend on what ran before."""
    x = strict.asarray(DATA.copy()) * 2
    total = x.sum()
    x.gather(), total.gather()
    for road, take in ROADS.items():
        with pytest.raises(NotGathered):
            take(strict, x, total, Path("never-written"))


@pytest.mark.parametrize("kind", [lazy, strict], ids=["lenient", "strict"])
def test_roads_that_need_no_value_compute_nothing(kind):
    """Questions answered from the shape and element type, and NumPy's refusals that follow from them, compute nothing."""
    x = kind.asarray(DATA.copy()) * 2
    graph.COUNTS.reset()
    plain = DATA * 2
    assert numpy.result_type(x, 1) == numpy.result_type(plain, 1)
    assert numpy.can_cast(x, numpy.float32) == numpy.can_cast(plain, numpy.float32)
    assert numpy.common_type(x) is numpy.common_type(plain)
    assert numpy.iscomplexobj(x) is numpy.iscomplexobj(plain) and numpy.isrealobj(x) is numpy.isrealobj(plain)
    assert numpy.einsum_path("ij,kj", x, x) == numpy.einsum_path("ij,kj", plain, plain)
    assert numpy.dtype(x) == plain.dtype and x.device == plain.device
    assert x.__dlpack_device__() == plain.__dlpack_device__()
    # NumPy refuses these for any array with a dimension, whatever its values, and so does the layer.
    for name, way in {"index": operator.index, "round": round, "trunc": math.trunc}.items():
        assert str(raised(lambda: way(x))) == str(raised(lambda: way(plain))), name
    assert str(raised(lambda: x.__delitem__(0))) == str(raised(lambda: plain.__delitem__(0)))
    copied, deep = copy.copy(x), copy.deepcopy(x)
    assert x._node.pending and graph.COUNTS.needed == {} and graph.COUNTS.at_once == {}
    assert agree(plain, copied.gather()) and agree(plain, deep.gather())


@pytest.mark.parametrize("kind", [lazy, strict], ids=["lenient", "strict"])
def test_closed_roads_stay_closed(kind):
    """The buffer protocol, the array interface, the array namespace and NumPy's private methods are not answered."""
    x = kind.asarray(DATA.copy()) * 2
    assert isinstance(raised(lambda: memoryview(x)), TypeError)
    # Python 3.12 and later know a buffer by `__buffer__`; a lazy array does not claim to be one.
    assert not isinstance(x, getattr(collections.abc, "Buffer", ()))
    for name in ("__array_interface__", "__array_struct__", "__array_namespace__", "__array_priority__",
                 "__array_wrap__", "__setstate__", "_set_shape", "_set_dtype"):
        assert not hasattr(x, name), name
    assert x.__getstate__() is None
    assert x._node.pending


def raised(call: Callable[[], Any]) -> BaseException:
    """Make a call that must raise, and return what it raised.

    Args:
        call: A function of no arguments.

    Returns:
        The exception.
    """
    with pytest.raises(Exception) as caught:
        call()
    return caught.value


def test_a_copy_is_an_array_of_its_own():
    """copy.copy and copy.deepcopy give an array a write into which never reaches the original, laid out as NumPy lays it out."""
    x = lazy.arange(4.0) * 1
    shallow, deep = copy.copy(x), copy.deepcopy(x)
    shallow += 10
    deep[0] = -1
    assert agree(numpy.arange(4.0), x.gather())
    assert agree(numpy.arange(4.0) + 10, shallow.gather())
    fortran = numpy.asfortranarray(DATA)
    assert copy.copy(lazy.asarray(fortran) * 1).gather().flags.f_contiguous == copy.copy(fortran).flags.f_contiguous
    total, plain_total = (lazy.asarray(DATA) * 2).sum(), (DATA * 2).sum()
    assert agree(copy.copy(plain_total), copy.copy(total).gather())
    objects = numpy.array([[1], [2]], dtype=object)
    copied = copy.deepcopy(lazy.asarray(objects))
    assert copied.gather()[0] == [1] and copied.gather()[0] is not objects[0]


@pytest.mark.parametrize("protocol", range(2, pickle.HIGHEST_PROTOCOL + 1))
def test_pickling_gives_a_lazy_array_with_the_values(protocol: int):
    """pickle.loads gives a lazy array that has the values; out of band, its memory counts as known outside."""
    x = lazy.asarray(DATA.copy()) * 2
    back = pickle.loads(pickle.dumps(x, protocol=protocol))
    assert type(back) is LazyArray and not back._node.pending and agree(DATA * 2, back.gather())
    total = pickle.loads(pickle.dumps(x.sum(), protocol=protocol))
    assert agree((DATA * 2).sum(), total.gather())
    if protocol >= array.OUT_OF_BAND_PROTOCOL:
        buffers: list = []
        y = lazy.asarray(DATA.copy()) * 2
        shared = pickle.loads(pickle.dumps(y, protocol=protocol, buffer_callback=buffers.append), buffers=buffers)
        assert y._node.exposed and shared._node.exposed
        assert numpy.shares_memory(shared.gather(), y.gather())


def test_pickling_a_pending_array_hands_out_only_what_it_needs_before_protocol_five():
    """Before protocol 5 the values are copied, so only the array asked is computed; from it, everything pending."""
    x = lazy.asarray(DATA.copy()) * 2
    other = lazy.asarray(DATA.copy()) + 1
    pickle.dumps(x, protocol=4)
    assert other._node.pending and not x._node.exposed
    pickle.dumps(x, protocol=5)
    assert not other._node.pending and x._node.exposed


def test_a_write_into_an_ndarray_by_put_along_axis_computes_what_reads_it_first():
    """np.put_along_axis into a plain ndarray is a write: what reads that ndarray is computed before it changes."""
    plain = numpy.zeros((2, 2))
    reader = lazy.asarray(plain) + 1
    numpy.put_along_axis(plain, numpy.zeros((2, 1), int), lazy.ones((2, 1)) * 5, 1)
    assert agree(numpy.ones((2, 2)), reader.gather())
    assert agree(numpy.array([[5.0, 0.0], [5.0, 0.0]]), plain)
    untouched = numpy.zeros((2, 2))
    with pytest.raises(NotGathered):
        numpy.put_along_axis(untouched, numpy.zeros((2, 1), int), strict.ones((2, 1)), 1)
    assert not untouched.any()


def test_setflags_is_kept_for_later_writes():
    """After x.setflags(write=False) a write into x is refused on its line, as NumPy refuses it."""
    x = lazy.zeros(3) + 1
    x.setflags(write=False)
    with pytest.raises(ValueError, match="read-only"):
        x[0] = 5
    assert agree(numpy.ones(3), x.gather())


def test_the_attributes_of_a_number_are_numpys_scalars():
    """A lazy number answers what NumPy's scalar answers and ndarray lacks; an array does not."""
    for data in (numpy.arange(5.0), numpy.arange(5), numpy.arange(5, dtype=numpy.float32)):
        total, plain = lazy.asarray(data).sum(), data.sum()
        names = sorted(name for name in set(dir(type(plain))) - set(dir(numpy.ndarray)) if not name.startswith("_"))
        for name in names:
            expected = getattr(plain, name)
            got = getattr(total, name)
            if callable(expected) and not inspect.isclass(expected):
                try:
                    expected, got = expected(), got()
                except TypeError:
                    continue
            assert agree(expected, settled(got)), (data.dtype, name)
    assert isinstance(raised(lambda: lazy.arange(3.0).is_integer), AttributeError)


def dispatched(module: Any) -> list[tuple[str, Callable[..., Any]]]:
    """List the functions of a NumPy module that NumPy hands to `__array_function__`.

    Args:
        module: `numpy` or one of its submodules.

    Returns:
        (name, function) for each.
    """
    return [(name, function) for name in sorted(dir(module))
            if type(function := getattr(module, name)).__name__ == "_ArrayFunctionDispatcher"]


def answer_on_small_arrays(function: Callable[..., Any]) -> tuple[bool, Any]:
    """Call a NumPy function on small arrays, trying the argument lists most functions accept.

    Args:
        function: A NumPy function.

    Returns:
        (True, the answer) for the first list it accepts; (False, None) when it accepts none.
    """
    vector, matrix = numpy.arange(1.0, 5.0), numpy.arange(1.0, 5.0).reshape(2, 2) + numpy.eye(2)
    for args in ((vector,), (vector, vector), (matrix,), (matrix, matrix), (vector, 0), (vector, 1.0)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return True, function(*args)
        except Exception:
            continue
    return False, None


# Functions that answer a Python value for some arguments and an array or a NumPy scalar for others:
# `np.linalg.matrix_rank` of a vector is a Python int. Made at once; such an answer is counted as needed then,
# and a strict array refuses it once its operands are computed (`array._made_lazy`).
AT_ONCE_PLAIN = {numpy.linalg.matrix_rank}


def test_the_lists_of_numpys_functions_are_numpys():
    """Every dispatched function that takes a file, or answers small arrays with None or a Python value, is in a list."""
    known = (array.SENDING_FUNCTIONS | array.WRITING_FUNCTIONS | array.TYPE_QUESTIONS | set(array.SHAPE_QUESTIONS)
             | AT_ONCE_PLAIN)
    arrays = (numpy.ndarray, numpy.generic, numpy.dtype)
    missing = []
    for module in (numpy, numpy.linalg, numpy.fft):
        for name, function in dispatched(module):
            parameters = list(inspect.signature(function).parameters)
            if parameters[:1] in (["file"], ["fname"]):
                assert function in array.SENDING_FUNCTIONS, name
                continue
            answered, answer = answer_on_small_arrays(function)
            plain = answer is None or not (isinstance(answer, arrays) or hasattr(answer, "_fields")
                                           or (isinstance(answer, (tuple, list))
                                               and all(isinstance(item, arrays + (tuple, list)) for item in answer)))
            if answered and plain and function not in known:
                missing.append(name)
    assert missing == []
    for function in known:
        assert type(function).__name__ == "_ArrayFunctionDispatcher", function


def test_the_lists_of_ndarrays_methods_are_numpys():
    """Every method of ndarray that answers with no argument and gives neither an array nor a number is in a list."""
    listed = array.VALUE_METHODS | array.WRITING_METHODS | array.MEMORY_METHODS
    for name in dir(numpy.ndarray):
        if name.startswith("_") or not callable(getattr(numpy.ndarray, name)):
            continue
        try:
            answer = getattr(numpy.arange(4.0), name)()
        except Exception:
            continue
        if not isinstance(answer, (numpy.ndarray, numpy.generic)) and not (
                isinstance(answer, tuple) and all(isinstance(item, numpy.ndarray) for item in answer)):
            assert name in listed, name
    for name in listed - {"itemset"}:
        assert callable(getattr(numpy.ndarray, name)), name
