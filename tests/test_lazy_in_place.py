"""Every operator `ndarray` has, on a lazy array: docs/lazy-design.md, "Writes" and "The deferred set".

An in-place operator writes into the array, so another name for it and the
array a view was taken of see the new contents, as in NumPy; Python's way
of falling back to the binary operator and binding the name again is never
taken. Each operator gives NumPy's result, element type, error and warnings,
for a lazy array, a strict one and while graphs are recorded, on the graph
road, the C core's road for small calls, and with fusion. Like every
`test_lazy_*` module, it runs once in Python alone and once with the C core.
"""
from __future__ import annotations

import operator
import warnings
from typing import Any, Callable, Iterator

import numpy
import pytest

from prototypes.lazy import LazyArray, array, fuse, get_lazy, graph, record_graphs

lazy = get_lazy()
# A stand-in whose arrays refuse to give their values without gather().
strict = get_lazy(strict=True)
# A limit under which every array of these tests is small, and the one the layer starts with.
EVERYTHING, NOTHING = 1_000_000, 0

# The operators of two operands of Python's data model, by the function of `operator` for each in-place one: the
# functions whose name is another's with an "i" before it, `operator.iadd` for `+=` beside `operator.add` for `+`
# (`operator.and_` for `&`). `operator.iconcat` is a sequence's, which `ndarray` lacks.
IN_PLACE_FUNCTIONS = {name: getattr(operator, name) for name in dir(operator)
                      if name.startswith("i") and (hasattr(operator, name[1:]) or hasattr(operator, f"{name[1:]}_"))}
# The method of each, and of its binary and reflected operator: `__iadd__`, `__add__`, `__radd__`; `divmod()`,
# which has no in-place form, beside them.
BINARY_NAMES = sorted({name[1:].rstrip("_") for name in IN_PLACE_FUNCTIONS} | {"divmod"})


def binary_function(name: str) -> Callable[[Any, Any], Any]:
    """Give the function a program calls for a binary operator, by the operator's name.

    Args:
        name: The name in the operator's method, "add" for `__add__`; "divmod" for `divmod()`.

    Returns:
        `operator.add` and its like (`operator.and_` for "and"), or the builtin `divmod`.
    """
    if name == "divmod":
        return divmod
    return getattr(operator, name, None) or getattr(operator, f"{name}_")


def operator_calls() -> dict[str, Callable[[Any, Any], Any]]:
    """List every operator `ndarray` has, as the call a program writes for it.

    Returns:
        By the method's name, a call of the array and the other operand:
        `x + y` for `__add__`, `y + x` for `__radd__`, `x += y` for
        `__iadd__`. The array is on the left of each, as the method has it.
    """
    calls = {}
    for name in BINARY_NAMES:
        function = binary_function(name)
        calls[f"__{name}__"] = function
        calls[f"__r{name}__"] = lambda x, y, function=function: function(y, x)
        if f"i{name}" in IN_PLACE_FUNCTIONS:
            calls[f"__i{name}__"] = IN_PLACE_FUNCTIONS[f"i{name}"]
    return {name: call for name, call in calls.items() if hasattr(numpy.ndarray, name)}


# What every operator `ndarray` has is written as.
OPERATORS = operator_calls()
# The in-place ones among them.
IN_PLACE = {name: call for name, call in OPERATORS.items() if name.startswith("__i")}

# The arrays operators are tried on, by element type: of two dimensions, so that `@` takes them, with a zero to
# divide by, negative numbers for the remainder and the shifts, and a number that overflows when raised.
VALUES = {
    "int64": numpy.array([[-3, 0], [5, 7]]),
    "uint8": numpy.array([[0, 1], [200, 255]], dtype=numpy.uint8),
    "bool": numpy.array([[True, False], [True, True]]),
    "float64": numpy.array([[-1.5, 0.0], [2.5, 1e200]]),
    "float32": numpy.array([[-1.5, 0.0], [2.5, 3e38]], dtype=numpy.float32),
    "complex128": numpy.array([[1 + 2j, 0j], [-1j, 3.0]]),
}


def others(plain: numpy.ndarray) -> list[Any]:
    """List the right-hand sides an operator is tried with on an array.

    Args:
        plain: The array on the left.

    Returns:
        Python's numbers, whole, negative, not whole, true and complex; an
        array of the same element type; an array of float64 that NumPy
        broadcasts, and one of shapes that do not fit, for an error.
    """
    return [2, -1, 0, 1.5, True, 2j, plain[::-1].copy(), numpy.array([0.5, 2.0]), numpy.ones((2, 3))]


@pytest.fixture(params=("graph", "quick", "fused"))
def road(request: pytest.FixtureRequest) -> Iterator[str]:
    """Put the layer on one of the roads an operator can take, for the length of a test.

    "graph" writes every operator that can wait as a node, computed at the
    gather; "quick" makes small calls and writes at once, by the C core,
    with numbers held in lazy arrays; "fused" is `fuse.enable()`. The quick
    road is skipped without the C core, and the fused one where its
    kernels are not built.

    Yields:
        The road's name.
    """
    name = request.param
    if name == "quick":
        if not array.core_in_use():
            pytest.skip("small calls are made at once by the C core only")
        array.at_once_below(EVERYTHING)
        array.call_loops(array.BY_LOOP)
        array.quick_numbers(True, False)
    if name == "fused" and not fuse.enable():
        pytest.skip("the fused kernels are not built")
    try:
        yield name
    finally:
        if name == "fused":
            fuse.disable()
        elif name == "quick":
            array.quick_numbers(False)
            array.call_loops(None)
            array.at_once_below(NOTHING)


def settled(value: Any) -> Any:
    """Gather a lazy array, or each lazy array of a tuple, and leave anything else as it is.

    Args:
        value: What an operator gave, or an array a test reads.

    Returns:
        NumPy's value, for a lazy array; the same tuple with its arrays gathered, for a tuple.
    """
    if isinstance(value, tuple):
        return tuple(settled(item) for item in value)
    return array.gather(value)[0] if isinstance(value, LazyArray) else value


def outcome(call: Callable[[], Any]) -> tuple:
    """Run a call with every floating-point report a warning, and say what came of it.

    Args:
        call: The call, of no argument. What it returns is gathered by `settled`.

    Returns:
        (what it gave, each array as its type, element type, shape and bits;
        the error's type and words, or None; the warnings' types and words).
    """
    with warnings.catch_warnings(record=True) as caught, numpy.errstate(all="warn"):
        warnings.simplefilter("always")
        try:
            result, error = described(settled(call())), None
        except Exception as raised:  # noqa: BLE001 - whatever NumPy raises is what the layer must raise.
            result, error = None, (type(raised), str(raised))
    return result, error, [(warning.category, str(warning.message)) for warning in caught]


def described(value: Any) -> Any:
    """Write a value down so that two are equal only when nothing tells them apart.

    Args:
        value: A gathered value: an array, a number, or a tuple of them.

    Returns:
        A tuple of the Python type, then for an array or NumPy's number its
        element type, shape and bytes; for a tuple, each item so written.
    """
    if isinstance(value, tuple):
        return tuple(described(item) for item in value)
    if isinstance(value, (numpy.ndarray, numpy.generic)):
        return type(value), value.dtype, value.shape, value.tobytes()
    return type(value), value


def made(maker: Any, plain: numpy.ndarray, own: bool) -> Any:
    """Give the array a test writes into: NumPy's own copy, or the layer's.

    Args:
        maker: `numpy`, the lenient stand-in or the strict one.
        plain: The values.
        own: True for an array whose memory only the layer knows, which a
            write may wait in; False for an `ndarray` handed in, which a write
            is made at once into.

    Returns:
        A new array with the values.
    """
    if maker is numpy:
        return plain.copy()
    return maker.asarray(plain).copy() if own else maker.asarray(plain.copy())


def maker_of(making: str) -> Any:
    """Give the stand-in a way of making arrays uses: the strict one for "strict", the lenient one otherwise."""
    return strict if making == "strict" else lazy


def run(making: str, call: Callable[[], Any]) -> Callable[[], Any]:
    """Wrap a call so that it is made as `making` says: inside `record_graphs()` for "recorded", as it is otherwise."""
    def recorded() -> Any:
        """Make the call, and gather what it gave, while graphs are recorded."""
        with record_graphs():
            return settled(call())
    return recorded if making == "recorded" else call


# The ways the layer's arrays are had: lenient, strict, and lenient while graphs are recorded.
MAKINGS = ("lazy", "strict", "recorded")


def test_a_lazy_array_has_every_operator_ndarray_has():
    """Each operator method of `ndarray`, in-place, binary and reflected, is a method of `LazyArray` of its own."""
    assert set(IN_PLACE) >= {f"__i{name}__" for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow",
                                                          "matmul", "and", "or", "xor", "lshift", "rshift")}
    missing = [name for name in OPERATORS if name not in vars(LazyArray)]
    assert not missing


def test_each_operator_gives_numpys_answer(road: str):
    """An operator on an array gives NumPy's result, element type, error and warnings, and so does the second name.

    For an in-place operator what is compared is what the name is bound to
    afterwards and what another name for the array holds; for the others,
    the result.
    """
    for name, call in OPERATORS.items():
        each_operator_gives_numpys_answer(name, call)


def each_operator_gives_numpys_answer(name: str, call: Callable[[Any, Any], Any]) -> None:
    """Hold one operator to NumPy on every array, right-hand side and way of making the layer's arrays.

    Args:
        name: The operator's method, a key of OPERATORS.
        call: How a program writes it.
    """
    in_place = name in IN_PLACE
    for making in MAKINGS:
        maker = maker_of(making)
        for kind, plain in VALUES.items():
            for own in (True, False):
                for index, other in enumerate(others(plain)):
                    def operate(module: Any) -> Any:
                        """Write the operator with the arrays of `module`, and give what the program then sees."""
                        x = made(module, plain, own)
                        y = made(module, other, own) if isinstance(other, numpy.ndarray) else other
                        if not in_place:
                            return call(x, y)
                        second = x
                        x = call(x, y)
                        return x, second
                    theirs = outcome(lambda: operate(numpy))
                    ours = outcome(run(making, lambda: operate(maker)))
                    assert theirs == ours, (name, making, kind, own, index, theirs, ours)


def test_an_in_place_operator_reaches_the_array_through_a_view(road: str):
    """`x[2:] op= y` and `x[:2].T op= y` write into `x`, seen through another name for it, as NumPy has them."""
    for name, call in IN_PLACE.items():
        reaches_the_array_through_a_view(name, call)


def reaches_the_array_through_a_view(name: str, call: Callable[[Any, Any], Any]) -> None:
    """Hold one in-place operator through a view to NumPy, on every array and right-hand side.

    Args:
        name: The operator's method, a key of IN_PLACE.
        call: How a program writes it.
    """
    for making in MAKINGS:
        maker = maker_of(making)
        for kind, values in VALUES.items():
            plain = numpy.concatenate([values, values[::-1]])
            for own in (True, False):
                for index, other in enumerate(others(values)):
                    def through_rows(module: Any) -> Any:
                        """Write the operator on the last two rows of an array, and give the array by another name."""
                        x = made(module, plain, own)
                        second = x
                        y = made(module, other, own) if isinstance(other, numpy.ndarray) else other
                        x[2:] = call(x[2:], y)
                        return second

                    def through_transpose(module: Any) -> Any:
                        """Write the operator on a view of the first two rows turned over, and give the array."""
                        x = made(module, plain, own)
                        view = x[:2].T
                        y = made(module, other, own) if isinstance(other, numpy.ndarray) else other
                        call(view, y)
                        return x
                    for way in (through_rows, through_transpose):
                        theirs = outcome(lambda: way(numpy))
                        ours = outcome(run(making, lambda: way(maker)))
                        assert theirs == ours, (name, way.__name__, making, kind, own, index, theirs, ours)


def test_an_in_place_operator_on_a_number_gives_a_new_number(road: str):
    """`s op= v` on one element read or a sum is NumPy's scalar operator: a new number, the array left as it was."""
    for name, call in IN_PLACE.items():
        on_a_number_gives_a_new_number(name, call)


def on_a_number_gives_a_new_number(name: str, call: Callable[[Any, Any], Any]) -> None:
    """Hold one in-place operator on a number to NumPy, for every element type and right-hand side.

    Args:
        name: The operator's method, a key of IN_PLACE.
        call: How a program writes it.
    """
    for making in MAKINGS:
        maker = maker_of(making)
        for kind, plain in VALUES.items():
            for other in (2, 1.5, True, 2j, plain[0, ::-1].copy()):
                for read in (lambda x: x[1, 0], lambda x: x.sum()):
                    def operate(module: Any) -> Any:
                        """Apply the operator to a number of an array, and give the number and the array."""
                        x = made(module, plain, True)
                        number = read(x)
                        return call(number, other), x
                    theirs = outcome(lambda: operate(numpy))
                    ours = outcome(run(making, lambda: operate(maker)))
                    assert theirs == ours, (name, making, kind, other, theirs, ours)


# The in-place operators the deferred set has the ufunc of, which wait in the graph as writes.
DEFERRED_IN_PLACE = sorted(set(IN_PLACE) - {"__imatmul__"})


def test_an_in_place_operator_on_the_layers_array_waits_in_the_graph():
    """On an array only the layer knows, every in-place operator but `@=` is a write node, and nothing is computed."""
    for name in DEFERRED_IN_PLACE:
        call, symbol = IN_PLACE[name], array.IN_PLACE_OPERATORS[name][1]
        # `/=` gives floats, which an integer array cannot take; the bitwise operators and the shifts take integers.
        plain = numpy.arange(1, 7, dtype=numpy.float64 if name == "__itruediv__" else numpy.int64).reshape(2, 3)
        x = lazy.asarray(plain).copy()
        graph.COUNTS.reset()
        second = x
        x = call(x, 2)
        assert x is second and x._node.pending and x._node.name == symbol, name
        assert not graph.COUNTS.at_once and not graph.COUNTS.needed, name
        expected = plain.copy()
        call(expected, 2)
        assert numpy.array_equal(second.gather(), expected), name


def test_matrix_product_in_place_is_made_at_once_with_numpys_shape_rules():
    """`x @= y` computes what is pending and writes into the array, and raises NumPy's error for shapes it refuses."""
    plain = numpy.arange(4.0).reshape(2, 2)
    x = lazy.asarray(plain).copy() * 2
    second = x
    graph.COUNTS.reset()
    x @= lazy.asarray(plain)
    assert x is second and not x._node.pending
    assert graph.COUNTS.at_once == {array.MATMUL_IN_PLACE: 1}
    assert numpy.array_equal(second.gather(), (plain * 2) @ plain)
    for left, right in (((2, 2), (2,)), ((2, 2), (2, 3)), ((3,), (3,)), ((2, 3), (2, 2))):
        theirs = outcome(lambda: operator.imatmul(numpy.ones(left), numpy.ones(right)))
        ours = outcome(lambda: operator.imatmul(lazy.ones(left), lazy.ones(right)))
        assert theirs[1] is not None and theirs == ours, (left, right, theirs, ours)


def test_floor_division_in_place_of_floats_into_integers_is_numpys_error():
    """`a //= 1.5` on an integer array raises NumPy's casting error on its line, and `a` stays as it was."""
    plain = numpy.arange(4)
    for maker in (lazy, strict):
        theirs = outcome(lambda: operator.ifloordiv(plain.copy(), 1.5))
        x = maker.asarray(plain).copy()
        ours = outcome(lambda: operator.ifloordiv(x, 1.5))
        assert theirs[1] is not None and theirs == ours
        assert numpy.array_equal(x.gather(), plain)


def test_divmod_and_the_shifts_give_numpys_answer_on_numbers(road: str):
    """`divmod`, `<<` and `>>` between a number of the layer's and one of the program's are NumPy's scalar operators."""
    for making in MAKINGS:
        shifts_and_divmod_on_numbers(making)


def shifts_and_divmod_on_numbers(making: str) -> None:
    """Hold `divmod`, `<<` and `>>` on numbers to NumPy, for one way of making the layer's arrays.

    Args:
        making: One of MAKINGS.
    """
    maker = maker_of(making)
    for kind, plain in VALUES.items():
        for other in (2, -1, 0, 1.5, True, numpy.int64(3), numpy.float64(0.5)):
            for name in ("__divmod__", "__rdivmod__", "__lshift__", "__rlshift__", "__rshift__", "__rrshift__"):
                if name.startswith("__r") and isinstance(other, numpy.generic):
                    # NumPy's scalar on the left hands a lazy number to the ufunc, which the layer is called as
                    # (docs/lazy-design.md, "What differs from NumPy", the seventh): its words are the ufunc's.
                    continue
                call = OPERATORS[name]
                theirs = outcome(lambda: call(plain[1, 0], other))
                ours = outcome(run(making, lambda: call(maker.asarray(plain)[1, 0], other)))
                assert theirs == ours, (name, making, kind, other, theirs, ours)
