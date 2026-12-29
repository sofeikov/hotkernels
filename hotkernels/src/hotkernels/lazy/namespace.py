"""The stand-in for the `numpy` module: the same names, and every array it makes is lazy.

    np = get_lazy()             # where `import numpy as np` stood
    x = np.zeros(1000)          # a lazy array
    y = np.exp(x) + 1           # deferred

A lazy array already makes `np.exp(x)` lazy when `np` is the real module,
because NumPy passes the call to it. What the real module cannot do is make
an array lazy when no lazy array is among the arguments: `np.zeros(3)`,
`np.arange(10)`, `np.array(data)`. That is all the stand-in adds.

An `ndarray` that exists already enters through it too, held by reference:

    x = np.asarray(existing_ndarray)

`get_lazy(strict=True)` gives a stand-in whose arrays, and everything computed
from them, raise `NotGathered` where a value is needed and `gather()` was not
called, instead of computing.

Nothing is patched: `get_lazy()` returns an object, the line above binds a
name in the module that wrote it, and `sys.modules["numpy"]` and NumPy's own
functions are as they were. Another module's `import numpy as np` is the real
module, and its calls still reach a lazy array that is handed to them.
"""
from __future__ import annotations

from types import ModuleType
from typing import Any, Callable

import numpy as np

from . import array, compressed, graph
from .array import LazyArray, _at_once, wrap, wrap_compressed

# Default minimum byte size for creating zero-byte / small-descriptor symbolic arrays (issue 595).
SYMBOLIC_MIN_BYTES = 32_768
# Runtime flag and byte floor configured by `fuse.enable(symbolic=...)`.
_symbolic_enabled = False
_symbolic_min_bytes = SYMBOLIC_MIN_BYTES
# Constructors intercepted by `LazyNumPy._answer` (plain closures so `_core.c`'s `standin_call` never bypasses them).
SYMBOLIC_MAKERS = frozenset({
    "zeros", "ones", "full", "zeros_like", "ones_like", "full_like",
    "arange", "broadcast_to", "repeat",
})
# NumPy dtypes accepted for `Arange` symbolic descriptors (exact length & SIMD kernel coverage).
_ARANGE_DTYPES = frozenset({
    np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.uint64), np.dtype(np.uint32),
    np.dtype(np.float64), np.dtype(np.float32),
})


def set_symbolic(enabled: bool, min_bytes: int = SYMBOLIC_MIN_BYTES) -> None:
    """Enable or disable symbolic constructor interception on `get_lazy()`.

    Args:
        enabled: When True, large `zeros`/`ones`/`full`/`arange`/`broadcast_to`/`repeat`
            calls return immutable `Symbolic` descriptors instead of allocating memory.
        min_bytes: Minimum logical byte size (`nbytes`) required to stay symbolic.
    """
    global _symbolic_enabled, _symbolic_min_bytes
    _symbolic_enabled = bool(enabled)
    _symbolic_min_bytes = int(min_bytes)


def _normalize_shape(shape: Any) -> tuple[int, ...] | None:
    """Normalize a constructor shape argument, validating non-negative integer dimensions.

    Args:
        shape: Shape integer or sequence of integers.

    Returns:
        Concrete tuple of non-negative ints, or None if not a simple shape.

    Raises:
        ValueError: If any dimension is negative (matching NumPy).
        TypeError: If a dimension cannot be interpreted as an integer.
    """
    if isinstance(shape, (int, np.integer)) and not isinstance(shape, bool):
        dim = int(shape)
        if dim < 0:
            raise ValueError("negative dimensions are not allowed")
        return (dim,)
    if isinstance(shape, (tuple, list)):
        dims = []
        for item in shape:
            if not isinstance(item, (int, np.integer)) or isinstance(item, bool):
                return None
            dim = int(item)
            if dim < 0:
                raise ValueError("negative dimensions are not allowed")
            dims.append(dim)
        return tuple(dims)
    return None


def _shape_size(shape: tuple[int, ...]) -> int:
    """Return the total number of elements in a concrete shape tuple."""
    total = 1
    for dim in shape:
        total *= dim
    return total


def _is_symbolic_order(order: Any) -> bool:
    """Return True when `order` permits a C-order logical constant/arange descriptor."""
    return order is None or order in ("C", "c", "K", "k", "A", "a")


def _try_make_symbolic_constant(name: str, args: tuple, kwargs: dict,
                                strict: bool) -> LazyArray | None:
    """Attempt to construct a `Constant` symbolic `LazyArray` for `zeros`/`ones`/`full` and `*_like`.

    Falls back to None (calling eager NumPy) for non-scalar fills, unsupported orders,
    exotic dtypes, or arrays smaller than `_symbolic_min_bytes`.
    """
    if not _symbolic_enabled:
        return None
    if name in ("zeros", "ones", "full"):
        if name in ("zeros", "ones"):
            if not args and "shape" not in kwargs:
                return None
            raw_shape = args[0] if args else kwargs["shape"]
            dtype_arg = args[1] if len(args) > 1 else kwargs.get("dtype", None)
            order = args[2] if len(args) > 2 else kwargs.get("order", "C")
            extra_ok = set(kwargs).issubset({"shape", "dtype", "order"})
            if not extra_ok or len(args) > 3 or not _is_symbolic_order(order):
                return None
            shape = _normalize_shape(raw_shape)
            if shape is None:
                return None
            dtype = np.dtype(np.float64 if dtype_arg is None else dtype_arg)
            if dtype.kind not in ("f", "i", "u", "b"):
                return None
            fill = 0 if name == "zeros" else 1
        else:
            if len(args) < 2 and not ("shape" in kwargs or "fill_value" in kwargs):
                return None
            raw_shape = args[0] if len(args) >= 1 else kwargs.get("shape")
            fill_arg = args[1] if len(args) >= 2 else kwargs.get("fill_value")
            if raw_shape is None or fill_arg is None:
                return None
            dtype_arg = args[2] if len(args) >= 3 else kwargs.get("dtype", None)
            order = args[3] if len(args) >= 4 else kwargs.get("order", "C")
            extra_ok = set(kwargs).issubset({"shape", "fill_value", "dtype", "order"})
            if not extra_ok or len(args) > 4 or not _is_symbolic_order(order):
                return None
            if not isinstance(fill_arg, (int, float, bool, np.number, np.bool_)):
                return None
            if isinstance(fill_arg, (complex, np.complexfloating)):
                return None
            shape = _normalize_shape(raw_shape)
            if shape is None:
                return None
            dtype = np.asarray(fill_arg).dtype if dtype_arg is None else np.dtype(dtype_arg)
            if dtype.kind not in ("f", "i", "u", "b"):
                return None
            fill = fill_arg
        size = _shape_size(shape)
        if size * dtype.itemsize < _symbolic_min_bytes:
            return None
        return wrap_compressed(compressed.Constant(fill, shape, dtype, size), f"np.{name}", strict=strict)

    # `zeros_like`, `ones_like`, `full_like`: read shape/dtype without materializing input.
    if not args and "a" not in kwargs:
        return None
    ref = args[0] if args else kwargs["a"]
    if not isinstance(ref, (LazyArray, np.ndarray)):
        return None
    if isinstance(ref, LazyArray):
        if not graph.is_known(ref._node.shape):
            return None
        ref_shape = ref._node.shape
        ref_dtype = ref._node.dtype
    else:
        ref_shape = ref.shape
        ref_dtype = ref.dtype
    if name in ("zeros_like", "ones_like"):
        if set(kwargs) - {"a", "dtype", "order", "subok", "shape"} or len(args) > 5:
            return None
        dtype_arg = args[1] if len(args) >= 2 else kwargs.get("dtype", None)
        order = args[2] if len(args) >= 3 else kwargs.get("order", "K")
        shape_arg = args[4] if len(args) >= 5 else kwargs.get("shape", None)
        fill = 0 if name == "zeros_like" else 1
    else:
        if len(args) < 2 and "fill_value" not in kwargs:
            return None
        if set(kwargs) - {"a", "fill_value", "dtype", "order", "subok", "shape"} or len(args) > 6:
            return None
        fill_arg = args[1] if len(args) >= 2 else kwargs["fill_value"]
        if not isinstance(fill_arg, (int, float, bool, np.number, np.bool_)):
            return None
        if isinstance(fill_arg, (complex, np.complexfloating)):
            return None
        dtype_arg = args[2] if len(args) >= 3 else kwargs.get("dtype", None)
        order = args[3] if len(args) >= 4 else kwargs.get("order", "K")
        shape_arg = args[5] if len(args) >= 6 else kwargs.get("shape", None)
        fill = fill_arg
    if not _is_symbolic_order(order):
        return None
    shape = ref_shape if shape_arg is None else _normalize_shape(shape_arg)
    if shape is None:
        return None
    dtype = ref_dtype if dtype_arg is None else np.dtype(dtype_arg)
    if dtype.kind not in ("f", "i", "u", "b"):
        return None
    size = _shape_size(shape)
    if size * dtype.itemsize < _symbolic_min_bytes:
        return None
    # Keep `*_like(small_bare_ndarray)` dense when `at_once_below` is active so
    # in-place updates on scratch accumulators stay on `_core.c`'s fast path.
    if type(ref) is np.ndarray and array._at_once_limit > 0 and size < array._at_once_limit:
        return None
    return wrap_compressed(compressed.Constant(fill, shape, dtype, size), f"np.{name}", strict=strict)


def _try_make_symbolic_arange(args: tuple, kwargs: dict, strict: bool) -> LazyArray | None:
    """Attempt to construct an `Arange` symbolic `LazyArray` matching `np.arange` exactly."""
    if not _symbolic_enabled:
        return None
    if set(kwargs) - {"start", "stop", "step", "dtype"} or len(args) > 4:
        return None
    dtype_arg = args[3] if len(args) >= 4 else kwargs.get("dtype", None)
    if len(args) == 1 and "start" not in kwargs and "stop" not in kwargs:
        start, stop, step = 0, args[0], kwargs.get("step", 1)
    elif len(args) == 2:
        start, stop, step = args[0], args[1], kwargs.get("step", 1)
    elif len(args) >= 3:
        start, stop, step = args[0], args[1], args[2]
    else:
        if "stop" not in kwargs:
            return None
        start = kwargs.get("start", 0)
        stop = kwargs["stop"]
        step = kwargs.get("step", 1)
    if step is None:
        step = 1
    if not all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
               for v in (start, stop, step)):
        return None
    # Reject non-finite values and zero step via eager NumPy so exact exceptions match.
    if step == 0:
        raise ZeroDivisionError("division by zero")
    if isinstance(start, (float, np.floating)) and not np.isfinite(start):
        return None
    if isinstance(stop, (float, np.floating)) and not np.isfinite(stop):
        return None
    if isinstance(step, (float, np.floating)) and not np.isfinite(step):
        return None
    if dtype_arg is None:
        # Match NumPy's arange dtype resolution on a tiny probe without allocating the range.
        if all(isinstance(v, (int, np.integer)) for v in (start, stop, step)):
            dtype = np.dtype(np.int64)
        else:
            dtype = np.result_type(start, stop, step)
    else:
        dtype = np.dtype(dtype_arg)
    if dtype not in _ARANGE_DTYPES:
        return None
    # Compute exact length matching NumPy's `_get_arange_length` for integer and float bounds.
    if dtype.kind in ("i", "u"):
        try:
            s_i = int(start)
            e_i = int(stop)
            st_i = int(step)
            if isinstance(start, (float, np.floating)) or isinstance(stop, (float, np.floating)) or isinstance(step, (float, np.floating)):
                return None
            if st_i == 0:
                raise ZeroDivisionError("division by zero")
            span = e_i - s_i
            if (st_i > 0 and span <= 0) or (st_i < 0 and span >= 0):
                length = 0
            else:
                abs_span = abs(span)
                abs_step = abs(st_i)
                length = (abs_span + abs_step - 1) // abs_step
        except (OverflowError, ValueError):
            return None
        # Ensure endpoints fit in target integer dtype without wrap surprises.
        info = np.iinfo(dtype)
        if length > 0:
            last = s_i + (length - 1) * st_i
            if s_i < info.min or s_i > info.max or last < info.min or last > info.max:
                return None
    else:
        try:
            f_start = float(start)
            f_stop = float(stop)
            f_step = float(step)
            delta = (f_stop - f_start) / f_step
            if not np.isfinite(delta) or delta <= 0.0:
                length = 0
            else:
                length = int(np.ceil(delta))
        except (OverflowError, ValueError, ZeroDivisionError):
            return None
        # Verify float32 cast safety (fall back to eager NumPy if float64/float32 rounding could differ at boundary).
        if dtype == np.dtype(np.float32):
            return None
    if length * dtype.itemsize < _symbolic_min_bytes:
        return None
    return wrap_compressed(compressed.Arange(start, stop, step, (length,), dtype), "np.arange", strict=strict)


def _try_make_symbolic_broadcast(args: tuple, kwargs: dict, strict: bool) -> LazyArray | None:
    """Attempt to construct a `Broadcast` (or `Constant`) symbolic `LazyArray` for `np.broadcast_to`."""
    if not _symbolic_enabled or kwargs or len(args) != 2:
        return None
    arr, raw_shape = args
    shape = _normalize_shape(raw_shape)
    if shape is None:
        return None
    if isinstance(arr, LazyArray):
        if arr._node.pending or arr._node.failure is not None:
            return None
        val = arr._node.value
        arr_strict = arr._node.strict or strict
    elif type(arr) is np.ndarray:
        val = arr
        arr_strict = strict
    else:
        return None
    if type(val) is compressed.Constant:
        # Validate broadcast compatibility via NumPy's shape rules before keeping Constant.
        if len(shape) < len(val.shape):
            return None
        try:
            out_shape = np.broadcast_shapes(val.shape, shape)
        except ValueError:
            return None
        if out_shape != shape:
            return None
        size = _shape_size(shape)
        if size * val.dtype.itemsize < _symbolic_min_bytes:
            return None
        ro_const = compressed.Constant(val.fill_value, shape, val.dtype, size, read_only=True)
        if isinstance(arr, LazyArray):
            view_node = graph.leaf(ro_const, "np.broadcast_to", strict=arr_strict, exposed=arr._node.exposed,
                                   rep=int(compressed.RepKind.SYMBOLIC))
            step = array._Step(np.broadcast_to, "broadcast_to", (shape,), {}, shape, val.dtype, view_node.origin,
                               plain=True)
            return LazyArray(view_node, arr._cell, arr._steps + (step,))
        return wrap_compressed(ro_const, "np.broadcast_to", strict=arr_strict)
    if type(val) is not np.ndarray:
        return None
    size = _shape_size(shape)
    if size * val.dtype.itemsize < _symbolic_min_bytes or val.size >= size:
        return None
    try:
        view = np.broadcast_to(val, shape)
    except ValueError:
        return None
    bcast = compressed.Broadcast(val, view.shape)
    if isinstance(arr, LazyArray):
        view_node = graph.leaf(bcast, "np.broadcast_to", strict=arr_strict, exposed=arr._node.exposed,
                               rep=int(compressed.RepKind.SYMBOLIC))
        step = array._Step(np.broadcast_to, "broadcast_to", (view.shape,), {}, view.shape, val.dtype, view_node.origin,
                           plain=True)
        return LazyArray(view_node, arr._cell, arr._steps + (step,))
    return wrap_compressed(bcast, "np.broadcast_to", strict=arr_strict)


def _try_make_symbolic_repeat(args: tuple, kwargs: dict, strict: bool) -> LazyArray | None:
    """Attempt to construct a `Repeat` (or `Constant`) symbolic `LazyArray` for uniform `np.repeat`."""
    if not _symbolic_enabled:
        return None
    if set(kwargs) - {"a", "repeats", "axis"} or len(args) > 3:
        return None
    if len(args) < 2 and not ("a" in kwargs or "repeats" in kwargs):
        return None
    arr = args[0] if len(args) >= 1 else kwargs.get("a")
    repeats = args[1] if len(args) >= 2 else kwargs.get("repeats")
    axis = args[2] if len(args) >= 3 else kwargs.get("axis", None)
    if arr is None or not isinstance(repeats, (int, np.integer)) or isinstance(repeats, bool):
        return None
    rep_i = int(repeats)
    if rep_i < 2:
        return None
    if isinstance(arr, LazyArray):
        if arr._node.pending or arr._node.failure is not None:
            return None
        val = arr._node.value
        arr_strict = arr._node.strict or strict
    elif type(arr) is np.ndarray:
        val = arr
        arr_strict = strict
    else:
        return None
    if axis is not None:
        if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
            return None
        ax_i = int(axis)
        ndim = val.ndim if type(val) is np.ndarray else len(val.shape)
        if ax_i < 0:
            ax_i += ndim
        if ax_i < 0 or ax_i >= ndim:
            return None
        norm_axis: int | None = ax_i
    else:
        norm_axis = None
    if type(val) is compressed.Constant:
        if norm_axis is None:
            out_shape = (val.size * rep_i,)
        else:
            out_shape = val.shape[:norm_axis] + (val.shape[norm_axis] * rep_i,) + val.shape[norm_axis + 1:]
        size = _shape_size(out_shape)
        if size * val.dtype.itemsize < _symbolic_min_bytes:
            return None
        return wrap_compressed(val.with_shape(out_shape), "np.repeat", strict=arr_strict)
    if type(val) is not np.ndarray:
        return None
    if norm_axis is None:
        out_shape = (val.size * rep_i,)
    else:
        out_shape = val.shape[:norm_axis] + (val.shape[norm_axis] * rep_i,) + val.shape[norm_axis + 1:]
    size = _shape_size(out_shape)
    if size * val.dtype.itemsize < _symbolic_min_bytes:
        return None
    return wrap_compressed(compressed.Repeat(val.copy(order=array.KEPT_ORDER), rep_i, norm_axis, out_shape),
                           "np.repeat", strict=arr_strict)

# Functions that turn their first argument into an array and have no protocol
# through which a lazy array could answer: NumPy would ask the lazy array for
# its values. The stand-in answers them itself.
CONVERTERS = frozenset({"array", "asarray", "asanyarray", "ascontiguousarray", "asfortranarray"})
# The converters that return their argument unchanged when it is an array already.
PASS_THROUGH = frozenset({"asarray", "asanyarray"})
# The function that asks whether its argument is a number and not an array. It is plain Python that looks at the
# argument's type, so NumPy never asks a lazy array, and one type serves a lazy number and a lazy array alike:
# `numpy.isscalar` says False of both. The stand-in answers it itself. Its parameter's name, for a call by keyword.
SCALAR_QUESTION, SCALAR_QUESTION_PARAMETER = "isscalar", "element"
# NumPy's random generators, whose methods make arrays out of the module's sight.
RANDOM_GENERATORS = (np.random.Generator, np.random.RandomState)
# The objects of the module that make arrays when they are indexed, not called: `np.mgrid[0:4, 0:3]`,
# `np.r_[1:4, 0.5]`.
INDEXERS = frozenset({"mgrid", "ogrid", "r_", "c_"})
# Types of an argument that is no array and holds none: a call's arguments are mostly these and arrays.
NO_ARRAY = frozenset({int, float, bool, complex, str, type(None)})


def get_lazy(strict: bool = False) -> "LazyNumPy":
    """Return the stand-in for the `numpy` module. NumPy itself is not changed.

    Args:
        strict: Whether the arrays it makes refuse to give their values
            without `gather()`. By default a value that is needed is
            computed, and the log says so.

    Returns:
        The stand-in.
    """
    return LazyNumPy(np, strict)


def _lifted(arg: Any, strict: bool, source: str = "array") -> Any:
    """Make the `ndarray`s of an argument lazy.

    Args:
        arg: One argument of a call made through the stand-in.
        strict: Whether an `ndarray` made lazy here is strict.
        source: Source tag passed to `wrap` (use `array._BARE_INPUT` for bare inputs).

    Returns:
        A lazy array for an exact `ndarray`; a list or tuple with its
        `ndarray`s made lazy; anything else unchanged. A subclass of `ndarray`
        is left alone: what NumPy does with it is NumPy's business.
    """
    if type(arg) is np.ndarray:
        wrapped = wrap(arg, strict=strict)
        if source is array._BARE_INPUT:
            wrapped._node.name = array._BARE_INPUT
        return wrapped
    if isinstance(arg, (list, tuple)) and any(type(item) is np.ndarray for item in arg):
        return type(arg)(_lifted(item, strict, source) for item in arg)
    return arg


def _holds_arrays(arguments: Any) -> bool:
    """Say whether a call's arguments hold an array, at any depth of lists, tuples and dicts.

    Args:
        arguments: Arguments of a call made through the stand-in.

    Returns:
        True for an `ndarray` or a lazy array among them. A function called
        with none has just made whatever array it returns, so nothing
        outside the layer knows that array's memory.
    """
    if isinstance(arguments, (np.ndarray, LazyArray)):
        return True
    if isinstance(arguments, dict):
        arguments = tuple(arguments.values())
    return isinstance(arguments, (list, tuple)) and any(_holds_arrays(item) for item in arguments)


def _made_lazy(result: Any, source: str, strict: bool, owned: bool = False) -> Any:
    """Make the arrays a function returned lazy.

    Args:
        result: What the NumPy function returned.
        source: The function as a reader would name it, such as "np.zeros",
            so a recording can say where an array entered.
        strict: Whether an `ndarray` made lazy here is strict.
        owned: Whether the function has just made the array, from no array:
            a write into it can then be deferred. See `array.wrap`.

    Returns:
        A lazy array for an exact `ndarray`; a tuple or list with its
        `ndarray`s made lazy; anything else unchanged, a NumPy scalar
        included: `np.sqrt(2.0)` stays an `np.float64`.
    """
    if type(result) is np.ndarray:
        if array._hand_bare_array(result, strict):
            return result
        return wrap(result, source, strict, owned)
    if type(result) in (list, tuple) and any(type(item) is np.ndarray for item in result):
        return type(result)(_made_lazy(item, source, strict, owned) for item in result)
    if isinstance(result, RANDOM_GENERATORS):
        return LazyRandom(result, strict)
    return result


def _scalar_question(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap `np.isscalar`, so that it says of a lazy array what NumPy says of the value it stands for.

    Args:
        function: `numpy.isscalar`.

    Returns:
        A function that answers False for a lazy array with a dimension,
        from its shape, with nothing computed. For one without dimensions
        the answer is NumPy's for the value: True for a number, as the mean
        of an array is, and False for an array without dimensions. Which of
        the two a pending result is, is known for certain only once it is
        computed, so it is computed, as `float(x)` computes it: the log and
        `lazy_report()` say so, and a strict array raises `NotGathered`.
        Anything that is not a lazy array is NumPy's to answer.
    """
    def isscalar(*args: Any, **kwargs: Any) -> bool:
        """Say whether the argument is a number, as `np.isscalar` does."""
        element = args[0] if args else kwargs.get(SCALAR_QUESTION_PARAMETER)
        if not isinstance(element, LazyArray):
            return function(*args, **kwargs)
        if len(args) + len(kwargs) != 1:
            return function(*args, **kwargs)  # Not a call the function has: NumPy's error.
        if element._node.shape != ():
            return False
        return _at_once(function, f"np.{SCALAR_QUESTION}", args, kwargs)
    return isscalar


class LazyCallable:
    """A NumPy function or ufunc whose `ndarray` arguments and results are made lazy.

    Calling it makes the `ndarray` arguments lazy and calls the real one.
    NumPy then passes the call to the lazy arrays, which defer it or make it
    at once; with no array among the arguments (`np.zeros(3)`) NumPy just
    makes the array, which is made lazy. A ufunc keeps its methods:
    `np.add.reduce` is wrapped the same way.
    """

    # Slots, so that the C core can read them where it stands in for `__call__`.
    __slots__ = ("_function", "_strict", "_source", "_facts")

    def __init__(self, function: Callable[..., Any], strict: bool) -> None:
        """Wrap one callable.

        Args:
            function: The function or ufunc of the real module.
            strict: Whether the arrays it makes lazy are strict.
        """
        self._function = function
        self._strict = strict
        # The function as a reader would name it, for a recording.
        self._source = f"np.{getattr(function, '__name__', 'function')}"
        # What the C core's road found out about the function, which sets of the layer hold it, kept for its next
        # call; None until the first. Python does not read it.
        self._facts: int | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the NumPy function with lazy arrays in place of `ndarray`s.

        Args:
            *args: Positional arguments as written.
            **kwargs: Keyword arguments as written.

        Returns:
            The result, with any `ndarray` in it made lazy.
        """
        strict = self._strict
        # The commonest call: lazy arrays and plain values by position, plain values by keyword. Nothing
        # has to be made lazy, so the arguments go to NumPy as they came.
        owned = True
        for arg in args:
            kind = type(arg)
            if kind is LazyArray:
                owned = False
            elif kind not in NO_ARRAY:
                break
        else:
            for arg in kwargs.values():
                if type(arg) not in NO_ARRAY:
                    break
            else:
                result = self._function(*args, **kwargs)
                if type(result) is LazyArray:
                    return result
                return _made_lazy(result, self._source, strict, owned)
        # Whether no array is among the arguments (`_holds_arrays`), found in the pass that makes the
        # `ndarray`s lazy (`_lifted`). The commonest arguments are told by their type, without a call.
        bare_src = array._BARE_INPUT if array._bare_arrays else "array"
        owned = True
        lifted = []
        for arg in args:
            kind = type(arg)
            if kind is LazyArray:
                owned = False
            elif kind is np.ndarray:
                owned = False
                arg = wrap(arg, strict=strict)
                if bare_src is array._BARE_INPUT:
                    arg._node.name = array._BARE_INPUT
            elif kind not in NO_ARRAY:
                owned = owned and not _holds_arrays(arg)
                arg = _lifted(arg, strict, bare_src)
            lifted.append(arg)
        for key, arg in kwargs.items():
            kind = type(arg)
            if kind not in NO_ARRAY:
                owned = owned and not _holds_arrays(arg)
                lifted_one = _lifted(arg, strict, "array" if key == "out" else bare_src)
                if lifted_one is not arg:
                    kwargs = {**kwargs, key: lifted_one}  # A dictionary of the same order; `kwargs.items()` goes on over the old one.
        result = self._function(*lifted, **kwargs)
        if type(result) is LazyArray:
            return result  # Deferred: the commonest answer, and already what `_made_lazy` would return.
        return _made_lazy(result, self._source, strict, owned)

    def __repr__(self) -> str:
        """Say which function this wraps."""
        return f"<lazy {self._function!r}>"

    def __getattr__(self, name: str) -> Any:
        """Answer an attribute of the function: a ufunc's method, wrapped, or anything else as it is.

        Args:
            name: The attribute asked for.

        Returns:
            `np.add.reduce` as another wrapped callable; `np.add.nin` as the number it is.
        """
        attribute = getattr(self._function, name)
        return LazyCallable(attribute, self._strict) if callable(attribute) else attribute


class LazyIndexer:
    """Stands where one of NumPy's objects that make arrays by an index stands, and makes those arrays lazy.

    `np.mgrid[0:n, 0:m]` is no call, so the stand-in for the module never
    sees it made. Without this the grids are plain `ndarray`s, and whatever
    the program does with them is outside the layer: `grid[mask]` with a
    lazy mask is then NumPy's own indexing of an `ndarray` by an object it
    has to convert first, which no kernel of the package is asked about.
    """

    __slots__ = ("_indexer", "_strict", "_source")

    def __init__(self, indexer: Any, name: str, strict: bool) -> None:
        """Stand in for one of them.

        Args:
            indexer: `np.mgrid`, `np.ogrid`, `np.r_` or `np.c_`.
            name: Its name in the module.
            strict: Whether the arrays it makes are strict.
        """
        self._indexer = indexer
        self._strict = strict
        self._source = f"np.{name}[...]"

    def __repr__(self) -> str:
        """Say which object this stands in for."""
        return f"<lazy stand-in for {self._indexer!r}>"

    def __getitem__(self, key: Any) -> Any:
        """Make what NumPy's object makes for an index, lazy.

        Args:
            key: The index as written: slices and numbers, and for `np.r_` and `np.c_` arrays as well.

        Returns:
            NumPy's result with its `ndarray`s made lazy. A lazy array in the
            index reaches NumPy's own functions, which defer to it, and what
            comes back is lazy already.
        """
        return _made_lazy(self._indexer[key], self._source, self._strict, not _holds_arrays(key))

    def __getattr__(self, name: str) -> Any:
        """Answer any other attribute as NumPy's object does."""
        return getattr(self._indexer, name)


class LazyRandom:
    """Stands where one of NumPy's random generators stands, and makes the arrays it draws lazy.

    `np.random.default_rng()` returns an object of NumPy's, whose methods the
    stand-in for the module never sees. Without this, `rng.standard_normal(n)`
    is a plain `ndarray`, and a program that takes its data and its weights
    from a generator computes most of its arithmetic outside any graph.
    """

    def __init__(self, generator: Any, strict: bool) -> None:
        """Stand in for one generator.

        Args:
            generator: A `numpy.random.Generator` or `numpy.random.RandomState`.
            strict: Whether the arrays it draws are strict.
        """
        self._generator = generator
        self._strict = strict

    def __repr__(self) -> str:
        """Say which generator this stands in for."""
        return f"<lazy stand-in for {self._generator!r}>"

    def __getattr__(self, name: str) -> Any:
        """Answer an attribute of the generator.

        Args:
            name: The attribute asked for.

        Returns:
            A method wrapped so that the arrays it returns are lazy;
            anything else (`bit_generator`) as it is.
        """
        attribute = getattr(self._generator, name)
        return LazyCallable(attribute, self._strict) if callable(attribute) else attribute


class LazyNumPy:
    """Stands where a NumPy module stands, and answers every name the module has."""

    # Slots, so that the C core can read them where it stands in for `__getattr__`.
    __slots__ = ("_module", "_strict", "_answers", "__weakref__")

    def __init__(self, module: ModuleType, strict: bool) -> None:
        """Stand in for one module.

        Args:
            module: `numpy`, or one of its submodules such as `numpy.linalg`.
            strict: Whether the arrays it makes refuse to give their values without `gather()`.
        """
        self._module = module
        self._strict = strict
        # What `__getattr__` answered for each name, with the module's attribute it answered for.
        self._answers: dict[str, tuple[Any, Any]] = {}

    def __repr__(self) -> str:
        """Say which module this stands in for."""
        return f"<lazy stand-in for {self._module.__name__}>"

    def __dir__(self) -> list[str]:
        """List the module's names, so completion in a prompt works."""
        return dir(self._module)

    def __getattr__(self, name: str) -> Any:
        """Look a name up in the module.

        Args:
            name: The attribute asked for.

        Returns:
            Another stand-in for a submodule (`np.linalg`); the object itself
            for a type or a constant (`np.float32`, `np.pi`, `np.newaxis`,
            `np.errstate`); a wrapped function for a function.

        Raises:
            AttributeError: For a name the module lacks.
        """
        if graph._flush_armed:
            graph.run_armed_flush()
        attribute = getattr(self._module, name)
        answered = self._answers.get(name)
        if answered is not None and answered[0] is attribute:
            return answered[1]  # The module still has what it had: the same answer, not another wrapper.
        answer = self._answer(attribute, name)
        self._answers[name] = (attribute, answer)
        return answer

    def _answer(self, attribute: Any, name: str) -> Any:
        """Work out what stands in for one attribute of the module.

        Args:
            attribute: What the module has under the name.
            name: The name.

        Returns:
            What `__getattr__` returns for it.
        """
        if isinstance(attribute, ModuleType):
            return LazyNumPy(attribute, self._strict)
        if self._module is np and name in INDEXERS:
            return LazyIndexer(attribute, name, self._strict)
        if isinstance(attribute, type) or not callable(attribute):
            return attribute
        if self._module is np and name in CONVERTERS:
            return self._converter(attribute, name)
        if self._module is np and name in SYMBOLIC_MAKERS:
            return self._symbolic_maker(attribute, name)
        if self._module is np and name == SCALAR_QUESTION:
            return _scalar_question(attribute)
        return LazyCallable(attribute, self._strict)

    def _symbolic_maker(self, function: Callable[..., Any], name: str) -> Callable[..., Any]:
        """Wrap a constructor that may return a symbolic `LazyArray` when enabled.

        Args:
            function: The real NumPy function.
            name: Function name (`zeros`, `ones`, `full`, `*_like`, `arange`, `broadcast_to`, `repeat`).

        Returns:
            A plain callable (not `LazyCallable`, so `_core.c`'s `standin_call` never bypasses it).
        """
        strict = self._strict
        fallback = LazyCallable(function, strict)
        source = f"np.{name}"

        def make(*args: Any, **kwargs: Any) -> Any:
            """Return a symbolic `LazyArray` when eligible, otherwise delegate normally."""
            if _symbolic_enabled:
                if name == "arange":
                    sym = _try_make_symbolic_arange(args, kwargs, strict)
                elif name == "broadcast_to":
                    sym = _try_make_symbolic_broadcast(args, kwargs, strict)
                elif name == "repeat":
                    sym = _try_make_symbolic_repeat(args, kwargs, strict)
                else:
                    sym = _try_make_symbolic_constant(name, args, kwargs, strict)
                if sym is not None:
                    return sym
            return fallback(*args, **kwargs)
        make.__name__ = name
        make.__qualname__ = source
        return make

    def _converter(self, function: Callable[..., Any], name: str) -> Callable[..., Any]:
        """Wrap `np.array`, `np.asarray` and their like.

        Args:
            function: The function of the real module.
            name: Its name.

        Returns:
            A function that returns a lazy array unchanged for `np.asarray(x)`,
            makes the conversion at once on a lazy array's values otherwise
            (`np.array(x)` copies, as in NumPy), and wraps the result for
            anything that is not lazy.
        """
        def convert(*args, **kwargs):
            """Convert to a lazy array."""
            if name in PASS_THROUGH and len(args) == 1 and not kwargs:
                if isinstance(args[0], LazyArray):
                    return args[0]
                if type(args[0]) is np.ndarray and array._hand_bare_array(args[0], self._strict):
                    return args[0]
            if args and isinstance(args[0], LazyArray):
                return _at_once(function, f"np.{name}", args, kwargs)
            # `np.array` copies unless told not to; the others return an array they are given as it is.
            owned = not _holds_arrays((args, kwargs)) or (name == "array" and kwargs.get("copy", True) is True)
            return _made_lazy(function(*args, **kwargs), f"np.{name}", self._strict, owned)
        return convert


# The roads the C core can stand on: see `array.use_core`. While calls are made at once (`array.at_once_below`)
# the road of `__call__` also makes three kinds of call itself, on values, that the method above makes by making
# every plain array lazy and handing the call to NumPy, which hands it back through its protocols: a ufunc or a
# function that gives a new array on plain `ndarray`s, a ufunc that names its output with `out=` when nothing is
# pending, and a function of `array.NEVER_DEFERRED`. The method is the definition of each.
LazyCallable.__call__.road = ("standin_call", _made_lazy, NO_ARRAY)
LazyNumPy.__getattr__.road = ("standin_name",)

# Every class a road can stand on exists now: take the C core if it is built.
array.use_core(array._built_core)
