"""Scalar arithmetic and reductions give the same with `replay=True` as without, to the last bit and warning.

A function under replay runs the loops of NumPy's ufuncs. Two things may differ from the plain call then: the
arithmetic of NumPy's scalars, which is code of its own, and the order in which a reduction visits its elements.
The tests of single functions each name one such case. The sweeps compare every operator over all pairs of
element types, and reductions over memory layouts.

The rules are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from hotkernels import replay

pytestmark = pytest.mark.skipif(not replay.supported(), reason="replay needs a supported CPython build")

# Calls that are compared: the first is plain, the second is recorded, the rest can replay.
CALLS = 6
# More elements than NumPy's iterator holds in its buffer.
LONG = 20_000
# Element types of the scalar sweep.
SCALAR_TYPES = ("bool", "int8", "uint8", "int64", "uint64", "float16", "float32", "float64", "complex64", "complex128")
# Operators between two scalars.
OPERATORS = ("+", "-", "*", "/", "//", "%", "**", "&", "|", "^", "<<", ">>", "<", "<=", ">", ">=", "==", "!=")
# Python numbers and NumPy scalars that stand beside a scalar of each type.
CONSTANTS = ("True", "3", "-1", "0", "2.0", "0.5", "-0.0", "1e300", "1j", "np.float32(1.5)", "np.float64(-1)",
             "np.int64(3)", "np.uint8(200)", "np.complex64(1 - 2j)", "np.float16(0)")
# A shape without a repeated length, and the layouts that `_lay_out` makes.
SHAPE = (7, 5, 9)
LAYOUTS = ("C", "F", "stepped", "reversed", "moved", "repeated")
# Axes of a three-dimensional array that a reduction may take.
AXES = (None, 0, 1, 2, (0, 1), (0, 2), (1, 2))


@pytest.fixture(autouse=True)
def fresh_replay() -> Iterator[None]:
    """Start each test without tapes, and leave replay off."""
    replay.clear()
    yield
    replay.disable()
    replay.clear()


def _describe(value: Any) -> Any:
    """Describe a value so that two descriptions are equal only if no caller can tell the values apart.

    Args:
        value: A result, an argument, or a part of one.

    Returns:
        Its type and bits, and for an array also its strides and whether it owns its memory.
    """
    if isinstance(value, np.ndarray):
        return "array", value.dtype.str, value.shape, value.strides, value.flags.owndata, value.tobytes()
    if isinstance(value, np.generic):
        return type(value), value.tobytes()
    if isinstance(value, (tuple, list)):
        return type(value), *(_describe(item) for item in value)
    if isinstance(value, complex):
        return complex, np.complex128(value).tobytes()
    return type(value), repr(value)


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


def _function(source: str) -> Callable[..., Any]:
    """Compile a function of its own from source, so that nothing is known of it yet.

    Args:
        source: Python source of one function `f`.

    Returns:
        The function.
    """
    namespace: dict[str, Any] = {"np": np}
    exec(source, namespace)  # noqa: S102 - the source is written in this file
    return namespace["f"]


def _compare(source: str, calls: list[tuple[Any, ...]]) -> int:
    """Call a function with and without replay on equal arguments, and check that nothing differs.

    Args:
        source: Python source of one function `f`.
        calls: Arguments of each call. Each side gets copies with the same memory order.

    Returns:
        How many of the calls were replayed.
    """
    plain, replayed = _function(source), _function(source)
    want = [_outcome(plain, _copies(args)) for args in calls]
    arguments = [_copies(args) for args in calls]
    replay.clear()
    replay.enable()
    try:
        got = [_outcome(replayed, args) for args in arguments]
    finally:
        replay.disable()
    for number, (one, other) in enumerate(zip(want, got, strict=True)):
        assert one == other, f"call {number} of\n{source}\nplain    {one}\nreplayed {other}"
    return replay.stats()["hits"]


def _copies(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Copy the arrays among some arguments, a view together with the array it is a view of.

    Args:
        args: The arguments.

    Returns:
        The arguments with new arrays that have the same strides.
    """
    result = []
    for value in args:
        if not isinstance(value, np.ndarray):
            result.append(value)
            continue
        base = value if value.base is None else value.base
        fresh = base.copy(order="K")
        offset = value.__array_interface__["data"][0] - base.__array_interface__["data"][0]
        result.append(np.ndarray(value.shape, value.dtype, fresh, offset, value.strides))
    return tuple(result)


def _random(shape: tuple[int, ...], dtype: str, seed: int) -> np.ndarray:
    """Make an array whose sum depends on the order of the additions.

    Args:
        shape: Its shape.
        dtype: Its element type.
        seed: Seed of the values.

    Returns:
        A new array in C order.
    """
    rng = np.random.default_rng([seed, *shape])
    kind = np.dtype(dtype).kind
    if kind == "b":
        return rng.random(shape) < 0.7
    if kind in "iu":
        limits = np.iinfo(dtype)
        return rng.integers(limits.min, limits.max, size=shape, dtype=dtype, endpoint=True)
    values = rng.normal(size=shape) * 10.0 ** rng.integers(-2, 3, size=shape)
    return (values + 1j * rng.normal(size=shape) if kind == "c" else values).astype(dtype)


def _lay_out(shape: tuple[int, ...], dtype: str, layout: str, seed: int) -> np.ndarray:
    """Make a random array with a given order of its elements in memory.

    Args:
        shape: Its shape, of two axes or more.
        dtype: Its element type.
        layout: One of `LAYOUTS`.
        seed: Seed of the values.

    Returns:
        The array, a view for every layout but C and F.
    """
    if layout == "F":
        return np.asfortranarray(_random(shape, dtype, seed))
    if layout == "stepped":
        return _random((*shape[:-1], 2 * shape[-1]), dtype, seed)[..., ::2]
    if layout == "reversed":
        return _random(shape, dtype, seed)[::-1]
    if layout == "moved":
        return np.moveaxis(_random((*shape[1:], shape[0]), dtype, seed), -1, 0)
    if layout == "repeated":
        return np.broadcast_to(_random((1, *shape[1:]), dtype, seed), shape)
    return _random(shape, dtype, seed)


def _scalars(dtype: str) -> list[np.ndarray]:
    """Give one-element arrays with the values at which arithmetic is unusual.

    Args:
        dtype: The element type.

    Returns:
        The arrays, an ordinary value first.
    """
    kind = np.dtype(dtype).kind
    if kind == "b":
        values: list[Any] = [True, False]
    elif kind in "iu":
        limits = np.iinfo(dtype)
        values = [1, 0, 3, limits.max, limits.min, limits.max // 3] + ([-1, -7] if kind == "i" else [])
    else:
        limits = np.finfo(dtype)
        values = [1.5, 0.0, -0.0, -1.0, 2.0, 0.5, 1 / 3, -2.3, np.inf, -np.inf, np.nan, limits.max, limits.tiny]
        if kind == "c":
            parts = (1.5, 0.0, -0.0, -2.3, np.inf, np.nan)
            values = [complex(real, imag) for real, imag in itertools.product(parts, parts)]
    return [np.array([value], dtype=dtype) for value in values]


def _warmed(calls: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Put two harmless calls in front, of which the second is recorded.

    Args:
        calls: The calls, a harmless one first.

    Returns:
        The calls to make.
    """
    return [calls[0], calls[0], *calls]


# Scalar operators.


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_magnitude_of_a_complex_scalar(dtype: str) -> None:
    """`abs(z)` of a complex scalar is another routine than `np.abs(z)`, with another last digit."""
    calls = [(_random((3,), dtype, seed),) for seed in range(30)]
    assert _compare("def f(z):\n    return abs(z.sum())", calls) == 0
    assert _compare("def f(z):\n    return np.abs(z.sum())", calls) > 0


@pytest.mark.parametrize("expression", ["x[0] * x[1]", "x[0] * 1.1", "np.complex64(1 + 1j) * x[0]"])
def test_product_of_complex_scalars(expression: str) -> None:
    """A product of complex scalars rounds differently from `np.multiply` on some processors."""
    calls = [(_random((2,), "complex128", seed),) for seed in range(CALLS)]
    assert _compare(f"def f(x):\n    return {expression}", calls) == 0
    assert _compare("def f(x):\n    return x[0] + x[1] - 1", calls) > 0
    assert _compare("def f(x):\n    return x[0] / x[1] / 1.1", calls) > 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("exponent", ["0.5", "-1", "-1.0", "2", "np.float32(0.5)", "x[1]"])
def test_power_that_an_array_computes_in_another_way(exponent: str, dtype: str) -> None:
    """`np.power` takes a square root for the exponent 0.5, and so on, where `**` of scalars calls `pow`.

    The loop of `np.float_power` calls it too, so that a `float64` is replayed.
    """
    calls = [(np.array([value, 0.5], dtype=dtype),) for value in (2.0, 2.0, -0.0, 0.1, 3.7, -0.0, 1e-30)]
    hits = _compare(f"def f(x):\n    return x[0] ** {exponent}", calls)
    assert (hits > 0) == (dtype == "float64" and not exponent.startswith("np."))


def test_power_with_a_numpy_scalar_on_the_left() -> None:
    """`np.float64(2) ** x[0]` depends on the exponent in the data, which can be 0.5."""
    calls = [(np.array([value]),) for value in (1.5, 1.5, 0.5, -1.0, 2.0, 0.5)]
    assert _compare("def f(x):\n    return np.float64(1.2345678901234567) ** x[0]", calls) == 0


def test_ordinary_power_is_replayed() -> None:
    """A `float32` stays on the tape where NumPy has no vector loop for `pow`, and a `float64` always does."""
    from hotkernels.lazy import replay_array

    for dtype, replayed in (("float64", True), ("float32", replay_array._power_is_libm())):
        calls = [(_random((8,), dtype, seed) ** 2,) for seed in range(CALLS)]
        hits = _compare("def f(x):\n    return x.sum() ** 3 + x[0] ** 1.5", calls)
        assert (hits > 0) == replayed


@pytest.mark.parametrize("operator", ["<", "<=", ">", ">="])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_order_of_complex_scalars_with_a_nan(operator: str, dtype: str) -> None:
    """`z < 2.0` looks at the real parts first, also when the imaginary part is NaN."""
    calls = _warmed([(np.array([value], dtype=dtype),) for value in (0.5 + 1j, complex(0.5, np.nan), 2 + 0j)])
    assert _compare(f"def f(z):\n    return z[0] {operator} 2.0", calls) == 0
    assert _compare("def f(z):\n    return z[0] == 2.0, z[0] != 2.0", calls) > 0


@pytest.mark.parametrize("expression", ["1j * x.sum()", "1j + x.sum()", "2j - x[0]", "1j / x[0]", "1j ** x[0]",
                                        "1j == x[0]", "1j != x[0]", "abs(1j - x.sum())"])
def test_python_complex_beside_a_float64_scalar(expression: str) -> None:
    """A `float64` is a Python float, so `1j * x.sum()` is a Python `complex` and not a NumPy scalar."""
    calls = [(np.arange(1.0, 4.0) + seed,) for seed in range(CALLS)]
    assert _compare(f"def f(x):\n    return {expression}", calls) == 0
    assert _compare("def f(x):\n    return x.sum() + 1j, 2 * x.sum()", calls) > 0


def test_python_complex_beside_a_float32_scalar_is_replayed() -> None:
    """A `float32` is no Python float, and NumPy adds it to a complex number itself."""
    calls = [(np.arange(1.0, 4.0, dtype="float32") + seed,) for seed in range(CALLS)]
    assert _compare("def f(x):\n    return 1j + x.sum()", calls) > 0


@pytest.mark.parametrize("dtype", ["int64", "uint8"])
@pytest.mark.parametrize("operator", ["+", "-", "*"])
def test_integer_overflow_with_a_numpy_scalar_on_the_left(operator: str, dtype: str) -> None:
    """`np.int64(3) * x.max()` warns when it overflows, as `x.max() * np.int64(3)` does."""
    limits = np.iinfo(dtype)
    calls = _warmed([(np.array([value], dtype=dtype),) for value in (1, limits.max, limits.min, 1)])
    assert _compare(f"def f(x):\n    return np.{dtype}(3) {operator} x.max()", calls) == 0
    assert _compare(f"def f(x):\n    return np.{dtype}(3) & x.max(), x.max() > np.{dtype}(3)", calls) > 0


@pytest.mark.parametrize("operator", ["%", "//"])
def test_division_of_float16_scalars_warns(operator: str) -> None:
    """The `float16` loops of `np.remainder` and `np.floor_divide` lose warnings that the operators give."""
    calls = _warmed([(np.array(pair, dtype="float16"),) for pair in ((7, 2), (1, 0), (np.inf, 2), (0, 0))])
    assert _compare(f"def f(x):\n    return x[0] {operator} x[1]", calls) == 0
    calls = [(array.astype("float32"),) for (array,) in calls]
    assert _compare(f"def f(x):\n    return x[0] {operator} x[1]", calls) > 0


@pytest.mark.parametrize("expression", [
    "np.minimum(a, float(b.sum()))", "np.maximum(float(b.sum()), a)", "a <= float(b.sum())", "a != float(b.sum())",
    "np.clip(a, 0, float(b.sum()))", "np.where(a > float(b.sum()), a, 0)", "a[a < float(b.sum())]",
    "a[(a > 0) & (a < float(b.sum()))]", "np.count_nonzero(a < float(b.sum()))", "a[0] < float(b.sum())",
])
@pytest.mark.parametrize("size", [50, LONG])
def test_overflow_of_a_number_beside_float32(expression: str, size: int) -> None:
    """A Python number too large for `float32` warns in the conversion, also where the operation never does."""
    a = _random((size,), "float32", 1)
    calls = [(a, np.array([value])) for value in (1.0, 1.0, 2.0, 1e300, 3.0, -1e300)]
    source = f"def f(a, b):\n    return {expression}"
    assert _compare(source, calls) > 0
    strict = f"def f(a, b):\n    with np.errstate(over='raise'):\n        return {expression}"
    _compare(strict, calls)


def test_overflow_of_a_number_in_an_unused_comparison() -> None:
    """A comparison whose result is not used still gives the warning of its conversion."""
    a = _random((50,), "float32", 1)
    calls = [(a, np.array([value])) for value in (1.0, 1.0, 2.0, 1e300, 3.0, 1.0)]
    assert _compare("def f(a, b):\n    a < float(b.sum())\n    return a + 1", calls) > 0


@pytest.mark.parametrize("expression", [
    "np.full(3, z[0], dtype=float)", "np.full_like(x, z[0])", "np.full_like(x, 1j)",
    "np.sum(x, out=np.zeros(()), initial=z[0])",
])
def test_complex_to_real_warns_once(expression: str) -> None:
    """A complex number put into a real array warns once in every call, also in the call that is recorded."""
    calls = [(_random((2,), "complex128", seed), np.arange(4.0)) for seed in range(CALLS)]
    assert _compare(f"def f(z, x):\n    return {expression}", calls) == 0


def test_filling_with_a_number_is_replayed() -> None:
    """`np.full` with a number that fits the element type stays on the tape."""
    calls = [(_random((4,), "float64", seed),) for seed in range(CALLS)]
    source = "def f(x):\n    return np.full(3, x[0]), np.full_like(x, x[1]), np.full(2, x[0], dtype=complex)"
    assert _compare(source, calls) > 0


# Reductions.


def _growing_numbers(shape: tuple[int, ...], dtype: str, seed: int) -> np.ndarray:
    """Make numbers of both signs that are small in the first calls, so that nothing overflows while they are recorded.

    Args:
        shape: Shape of the array.
        dtype: Its element type.
        seed: Number of the call.

    Returns:
        A new array. The integers of a late call overflow when they are added.
    """
    if np.dtype(dtype).kind == "f":
        return _random(shape, dtype, seed)
    bound = 12 if seed < CALLS // 2 else 2**62
    return np.random.default_rng(seed).integers(-bound // 4, bound, size=shape, dtype=dtype)


@pytest.mark.parametrize(("operation", "source_type", "out_type", "shape"), [
    ("max", "int64", "uint32", (2, 6)), ("min", "int64", "uint32", (2, 6)), ("sum", "int64", "float32", (40, 6)),
    ("mean", "int64", "int64", (40, 6)), ("mean", "float16", "float16", (40, 6)), ("var", "float16", "int32", (6, 40)),
    ("var", "float16", "float16", (6, 40)), ("sum", "float64", "float32", (100_000,)),
    ("mean", "float64", "float32", (100_000,)),
])
def test_out_of_another_type(operation: str, source_type: str, out_type: str, shape: tuple[int, ...]) -> None:
    """The type of `out` decides the type in which NumPy adds, or in which it keeps the running value."""
    calls = [(_growing_numbers(shape, source_type, seed), np.zeros(shape[1:], dtype=out_type))
             for seed in range(CALLS)]
    _compare(f"def f(x, out):\n    return np.{operation}(x, axis=0, out=out)", calls)


@pytest.mark.parametrize(("operation", "source_type", "out_type"), [
    ("max", "int64", "int64"), ("sum", "float64", "float64"), ("mean", "float64", "float64"),
    ("sum", "int32", "int64"), ("var", "float32", "float32"),
])
def test_out_of_the_same_type_is_replayed(operation: str, source_type: str, out_type: str) -> None:
    """A reduction into an `out` of its own type stays on the tape."""
    calls = [(_random((40, 6), source_type, seed), np.zeros(6, dtype=out_type)) for seed in range(CALLS)]
    assert _compare(f"def f(x, out):\n    return np.{operation}(x, axis=0, out=out)", calls) > 0


@pytest.mark.parametrize("operation", ["sum", "mean", "var"])
@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize(("layout", "mask_layout"), [("F", "C"), ("C", "F"), ("F", "F"), ("C", "C")])
def test_masked_sum_takes_the_order_of_array_and_mask(operation: str, axis: int | None, layout: str,
                                                      mask_layout: str) -> None:
    """NumPy orders the axes by the array and the mask together, and C order wins."""
    calls = [(_lay_out((17, 33), "float64", layout, seed), _lay_out((17, 33), "bool", mask_layout, seed))
             for seed in range(CALLS)]
    hits = _compare(f"def f(x, m):\n    return np.{operation}(x, axis={axis}, where=m)", calls)
    if layout == mask_layout:
        assert hits > 0


@pytest.mark.parametrize("layout", ["C", "F"])
def test_sum_takes_the_order_of_out(layout: str) -> None:
    """The memory order of `out` counts for the order of the additions too."""
    calls = [(_lay_out((7, 40, 9), "float64", "F", seed), np.zeros((7, 9), order=layout)) for seed in range(CALLS)]
    assert _compare("def f(x, out):\n    return np.sum(x, axis=1, out=out)", calls) > 0


@pytest.mark.parametrize("operation", ["sum", "mean", "var"])
def test_sum_into_a_part_of_its_own_array(operation: str) -> None:
    """The copy that an overlap needs has the memory order of the array."""
    calls = [(_lay_out((9, 9), "float64", "F", seed),) for seed in range(CALLS)]
    assert _compare(f"def f(a):\n    b = a + a\n    np.{operation}(b, axis=0, out=b[0])\n    return b", calls) > 0


@pytest.mark.parametrize("operation", ["min", "max"])
def test_minimum_of_complex_numbers_with_several_nans(operation: str) -> None:
    """The first NaN in NumPy's order is the minimum of a complex array."""
    rows = np.array([[1, complex(2, np.nan), 3], [complex(1, np.nan), 0, 2]])
    x = np.asfortranarray(rows)
    calls = [(x, np.ones((2, 3), dtype=bool))] * CALLS
    assert _compare(f"def f(x, m):\n    return x.{operation}(where=m, initial=3)", calls) > 0


@pytest.mark.parametrize("operation", ["sum", "mean", "var"])
def test_reduction_of_a_column(operation: str) -> None:
    """A matrix of one column is one run of elements along axis 0, which NumPy adds pairwise."""
    calls = [(_random((1000, 1), "float64", seed),) for seed in range(CALLS)]
    assert _compare(f"def f(x):\n    return x.{operation}(axis=0)", calls) > 0


@pytest.mark.parametrize("operation", ["max", "min"])
def test_long_maximum_into_a_wider_out(operation: str) -> None:
    """A maximum along a short axis starts each of its results once, however many there are."""
    calls = [(_random((3, LONG), "float32", seed), np.full(LONG, 1e30)) for seed in range(CALLS)]
    assert _compare(f"def f(x, out):\n    return np.{operation}(x, axis=0, out=out)", calls) > 0


@pytest.mark.parametrize("operation", ["sum", "mean", "max", "var"])
@pytest.mark.parametrize("layout", ["C", "F", "moved"])
def test_strides_of_a_result(operation: str, layout: str) -> None:
    """A result has the strides that NumPy gives it, those of axes of length 1 included."""
    calls = [(_lay_out(SHAPE, "float64", layout, seed),) for seed in range(CALLS)]
    source = f"def f(x):\n    return x.{operation}(axis=1), x.{operation}(axis=0, keepdims=True)"
    assert _compare(source, calls) > 0


def test_masked_conversion_warns() -> None:
    """NumPy converts the elements that a mask leaves out too, and warns when they do not fit."""
    x = np.array([[1.0, 1e300], [2.0, 3.0]])
    calls = [(np.ones((2, 2)), x != 1e300)] * 2 + [(x, x != 1e300)] * 4
    _compare("def f(x, m):\n    return np.sum(x, axis=1, where=m, dtype='float32')", calls)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("expression", ["x.var(mean=x.mean(dtype=np.float64))", "x.var(mean=np.float64(0.1))"])
def test_var_around_a_mean_of_a_wider_type(expression: str, dtype: str) -> None:
    """The mean decides the type of the result, as an operand does."""
    calls = [(_random((50,), dtype, seed),) for seed in range(CALLS)]
    _compare(f"def f(x):\n    return {expression}", calls)
    assert _compare("def f(x):\n    return x.var(mean=0.25)", calls) > 0


@pytest.mark.parametrize("operation", ["max", "min"])
def test_initial_value_of_a_wider_type_warns(operation: str) -> None:
    """NumPy converts `initial` to the type of the elements, and tells of an overflow."""
    calls = [(np.ones(6, np.float32), np.array([value])) for value in (1.0, 1.0, 2.0, 1e300, 3.0)]
    _compare(f"def f(x, y):\n    return np.{operation}(x, initial=y[0])", calls)


def test_initial_integer_that_does_not_fit() -> None:
    """`initial=300` of an `int8` array is an `OverflowError`, not 44."""
    calls = [(np.arange(6, dtype=np.int8), np.array([value])) for value in (1, 1, 2, 300, 3)]
    _compare("def f(x, y):\n    return np.max(x, initial=y[0])", calls)
    _compare("def f(x, y):\n    return np.max(x, initial=int(y.max()))", calls)
    _compare("def f(x, y):\n    return np.max(x, initial=300)", calls)


@pytest.mark.parametrize("ufunc", ["logical_and", "logical_or", "logical_xor"])
@pytest.mark.parametrize("dtype", ["float16", "float32", "complex64", "float64"])
def test_truth_of_a_number_too_small_for_the_array(ufunc: str, dtype: str) -> None:
    """`1e-320` is not zero, but is as a `float32`."""
    calls = [(np.array([0.0, 1.0, 2.0], dtype=dtype), np.array([value])) for value in (1.0, 1.0, 0.0, 1e-320, -0.0)]
    _compare(f"def f(x, y):\n    return np.{ufunc}(x, float(y[0])), np.{ufunc}(y[0], x)", calls)
    _compare(f"def f(x, y):\n    return np.{ufunc}(x, 1e-320), np.{ufunc}(1e-320, x)", calls)
    assert _compare(f"def f(x, y):\n    return np.{ufunc}(x, x[::-1]), np.{ufunc}(x, True)", calls) > 0


@pytest.mark.parametrize("function", ["float", "int", "np.float64", "np.float32"])
def test_real_number_made_of_a_complex_argument(function: str) -> None:
    """The conversion warns on every call that NumPy computes."""
    calls = [(np.arange(3.0), np.complex128(1.5 + 2j)) for _ in range(CALLS)]
    _compare(f"def f(x, z):\n    return x * {function}(z)", calls)


def test_var_of_real_numbers_around_a_complex_mean() -> None:
    """`np.var` with a complex `mean` of a real array gives what NumPy gives, warning included."""
    calls = [(_random((8,), "float64", seed), np.array([1 + 1j])) for seed in range(CALLS)]
    _compare("def f(x, m):\n    return np.var(x, mean=m)", calls)


# Sweeps.


@pytest.mark.parametrize("left", SCALAR_TYPES)
def test_every_operator_between_two_scalars(left: str) -> None:
    """Every operator gives the plain result for unusual values of each pair of element types."""
    hits = 0
    for right in SCALAR_TYPES:
        calls = _warmed([(a, b) for a in _scalars(left) for b in _scalars(right)])
        for operator in OPERATORS:
            hits += _compare(f"def f(x, y):\n    return x[0] {operator} y[0]", calls)
    assert hits > 0


@pytest.mark.parametrize("dtype", SCALAR_TYPES)
def test_every_operator_beside_a_constant(dtype: str) -> None:
    """Every operator gives the plain result with a Python number or a NumPy scalar on either side."""
    hits = 0
    calls = _warmed([(array,) for array in _scalars(dtype)])
    for operator, constant in itertools.product(OPERATORS, CONSTANTS):
        hits += _compare(f"def f(x):\n    return x[0] {operator} {constant}", calls)
        hits += _compare(f"def f(x):\n    return {constant} {operator} x[0]", calls)
    assert hits > 0


@pytest.mark.parametrize("operator", OPERATORS)
def test_every_operator_of_a_python_float(operator: str) -> None:
    """`float(x[0])` behaves as the Python float that it is, beside numbers, scalars and arrays."""
    values = _scalars("float64")
    alone = _warmed([(array,) for array in values])
    for constant in CONSTANTS:
        _compare(f"def f(x):\n    return float(x[0]) {operator} {constant}", alone)
        _compare(f"def f(x):\n    return {constant} {operator} float(x[0])", alone)
    for dtype in SCALAR_TYPES:
        others = _scalars(dtype)
        pairs = _warmed([(a, b) for a in values for b in others])
        _compare(f"def f(x, y):\n    return float(x[0]) {operator} y[0]", pairs)
        _compare(f"def f(x, y):\n    return y[0] {operator} float(x[0])", pairs)
        # Long enough for the vector part of a loop.
        array = np.resize(np.concatenate(others), 40)
        beside = _warmed([(a, array) for a in values])
        _compare(f"def f(x, y):\n    return float(x[0]) {operator} y", beside)
        _compare(f"def f(x, y):\n    return y {operator} float(x[0])", beside)


@pytest.mark.parametrize("operation", ["sum", "mean", "var", "max", "min"])
@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "complex128", "int32"])
def test_reductions_over_layouts(operation: str, dtype: str) -> None:
    """A reduction gives the plain result for every layout, axis and mask, and keeps its strides."""
    hits = 0
    initial = ", initial=0" if operation in ("max", "min") else ""
    for layout, axis in itertools.product(LAYOUTS, AXES):
        calls = [(_lay_out(SHAPE, dtype, layout, seed),) for seed in range(4)]
        hits += _compare(f"def f(x):\n    return x.{operation}(axis={axis}, keepdims=True)", calls)
        for mask_layout in ("C", "F", "repeated"):
            masked = [(x, _lay_out(SHAPE, "bool", mask_layout, seed)) for seed, (x,) in enumerate(calls)]
            source = f"def f(x, m):\n    return np.{operation}(x, axis={axis}, where=m{initial})"
            hits += _compare(source, masked)
    assert hits > 0


# ---- Arguments that NumPy refuses, `clip` with a bound for each row, and `argmax` of one number.


@pytest.mark.parametrize("call", [
    "x.var(correction=1)",
    "x.max(axis=0, keepdims=np.True_)",
    "x.min(axis=0, keepdims=None)",
    "x.mean(axis=0, keepdims=1.0)",
    "x.sum(axis=0, keepdims=[])",
    "x.var(axis=0, keepdims=None)",
    "(x > 0).any(keepdims=None)",
    "np.argmax(x, 0, None, True)",
    "x.astype(np.float32, False)",
    "x.swapaxes(axis1=0, axis2=1)",
    "np.full((2, 2), 1.0, None, 'C', 3) + x.sum()",
    "np.mean(x, axes=0)",
])
def test_call_that_numpy_refuses_keeps_raising(call: str) -> None:
    """A call with arguments that NumPy does not take raises on every call, also once it is hot."""
    source = f"def f(x):\n    return {call}"
    calls = [(_random((4, 4), "f8", seed),) for seed in range(CALLS)]
    assert _compare(source, calls) == 0
    with pytest.raises(TypeError):
        _function(source)(*calls[0])


@pytest.mark.parametrize("call", ["np.var(x, correction=1)", "np.var(x, axis=0, ddof=1)", "x.max(axis=0, keepdims=1)",
                                  "np.argmax(x, axis=0, keepdims=True)", "x.astype(np.float32, copy=False)"])
def test_call_with_other_spellings_replays(call: str) -> None:
    """The forms beside the refused ones are on the tape."""
    assert _compare(f"def f(x):\n    return {call}", [(_random((4, 4), "f8", seed),) for seed in range(CALLS)]) > 0


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
@pytest.mark.parametrize("body", ["np.clip(x, 0, high)", "np.clip(x, -high, high)", "np.clip(x, -high, high, out=x)"])
@pytest.mark.parametrize("shape", [(6, 1), (1, 6), (6,), (6, 6)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_clip_picks_the_zero_that_numpy_picks(dtype: str, body: str, shape: tuple[int, ...], order: str) -> None:
    """Of two zeros with different signs, `clip` takes one that depends on how its elements are divided into runs."""
    random = np.random.default_rng(3)
    calls = [(np.asarray(np.round(random.normal(size=(6, 6))), dtype, order=order),
              random.integers(0, 2, shape).astype(dtype)) for _ in range(CALLS)]
    assert _compare(f"def f(x, high):\n    return {body}", calls) > 0


@pytest.mark.parametrize(("shape", "axes"), [((4, 2, 1), (2, 1, 0)), ((1, 4, 2), (2, 1, 0)), ((4, 1, 2), (2, 1, 0)),
                                             ((4, 2, 3), (2, 1, 0)), ((4, 2, 3), (1, 0, 2))])
@pytest.mark.parametrize("body", ["np.clip(x, low, high)", "np.clip(x, low, high, out=x)"])
def test_clip_of_arrays_in_one_other_memory_order(shape: tuple[int, ...], axes: tuple[int, ...], body: str) -> None:
    """An axis of length one is not a run of its own."""
    random = np.random.default_rng(5)
    calls = [tuple(random.choice([0.0, -0.0], [shape[axis] for axis in axes]).transpose(np.argsort(axes))
                   for _ in range(3)) for _ in range(CALLS)]
    assert calls[0][0].shape == shape
    assert _compare(f"def f(x, low, high):\n    return {body}", calls) > 0


@pytest.mark.parametrize(("shape", "bound", "dtype", "replayed"), [
    ((), (), "f8", False),
    ((1,), (1,), "f8", False),
    ((1, 1), (1, 1), "f4", False),
    ((2, 8), (2, 1), "f4", False),
    ((8, 2), (1, 2), "i4", False),
    ((2, 8), (2, 1), "f8", True),
    ((2, 8), (2, 8), "f4", True),
])
@pytest.mark.parametrize("order", ["C", "F"])
def test_clip_with_bounds_that_numpy_converts(shape: tuple[int, ...], bound: tuple[int, ...], dtype: str,
                                              replayed: bool, order: str) -> None:
    """The zero that `clip` picks also depends on where NumPy converts a bound, and on arrays of one element."""
    values = [0.0, -0.0, 1.0, -1.0] if dtype != "i4" else [0, 1, -1]
    calls = [(np.full(shape, x, order=order), np.full(bound, low, dtype), np.full(bound, high, dtype))
             for x, low, high in itertools.product((0.0, -0.0), values, values)]
    assert (_compare("def f(x, low, high):\n    return np.clip(x, low, high)", calls) > 0) == replayed


@pytest.mark.parametrize("name", ["argmax", "argmin"])
def test_position_in_an_array_of_no_dimensions(name: str) -> None:
    """`argmax(keepdims=True)` of an array without dimensions is a scalar."""
    assert _compare(f"def f(x):\n    return x.{name}(keepdims=True)", [(np.array(2.5),)] * CALLS) > 0
