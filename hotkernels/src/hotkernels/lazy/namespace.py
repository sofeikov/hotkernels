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

import copy
import importlib
from types import ModuleType
from typing import Any, Callable, Iterable

import numpy as np

from . import array, compressed, evaluate, graph
from .array import LazyArray, Trigger, _at_once, wrap, wrap_compressed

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
# Largest integer magnitude representable exactly in IEEE-754 float64.
_F64_EXACT_INT = 1 << 53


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
        # Match NumPy's arange dtype resolution across all scalar kinds without allocating.
        try:
            dtype = np.result_type(start, stop, step, np.dtype(np.int_))
        except (TypeError, OverflowError, ValueError):
            return None
        # NumPy subtracts uint64 endpoints with wrapping before dividing by a negative step.
        if (step < 0
                and any(isinstance(v, np.unsignedinteger) and v.dtype == np.dtype(np.uint64)
                        for v in (start, stop, step))):
            return None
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
        # Fall back when any scalar arg has a different floating dtype (e.g. float16,
        # float32, longdouble) or an integer outside exact float64 precision so NumPy
        # computes the exact progression length.
        for v in (start, stop, step):
            if isinstance(v, np.floating) and v.dtype != dtype:
                return None
            if isinstance(v, (int, np.integer)) and abs(int(v)) > _F64_EXACT_INT:
                return None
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
# In-place random shuffle method name and keyword parameter name on `Generator.shuffle` / `RandomState.shuffle`.
SHUFFLE_NAME, SHUFFLE_TARGET_PARAMETER = "shuffle", "x"
# Source label for `LazyGenerator.shuffle` write triggers.
GENERATOR_SHUFFLE_SOURCE = "np.random.Generator.shuffle"
# Attributes read directly off `LazyGenerator` without wrapping as a `LazyCallable`.
_GENERATOR_OWN_ATTRS = frozenset({
    "_exact", "_strict", "_bit_generator", "bit_generator", "shuffle", "spawn",
})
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


def _rebuild_sequence(seq: list | tuple, items: Iterable[Any]) -> list | tuple:
    """Rebuild a list, tuple, or `NamedTuple` with transformed items.

    Args:
        seq: Original sequence container whose type should be preserved.
        items: Transformed elements matching the length and order of `seq`.

    Returns:
        A `list` for exact lists, a `tuple` for exact tuples, a reconstructed
        `NamedTuple` via `_make` when `seq` is a tuple subclass exposing
        `_fields` and `_make`, `type(seq)(items)` for list subclasses, or a
        plain `tuple` for other tuple subclasses.
    """
    if type(seq) is list:
        return list(items)
    if type(seq) is tuple:
        return tuple(items)
    if isinstance(seq, tuple) and hasattr(type(seq), "_fields") and hasattr(type(seq), "_make"):
        return type(seq)._make(items)
    if isinstance(seq, list):
        return type(seq)(items)
    return tuple(items)


def _lifted(arg: Any, strict: bool, source: str = "array") -> Any:
    """Make the `ndarray`s of an argument lazy.

    Args:
        arg: One argument of a call made through the stand-in.
        strict: Whether an `ndarray` made lazy here is strict.
        source: Source tag passed to `wrap` (use `array._BARE_INPUT` for bare inputs).

    Returns:
        A lazy array for an exact `ndarray`; a list, tuple, or `NamedTuple`
        with its `ndarray`s made lazy at any nesting depth; anything else
        unchanged. A subclass of `ndarray` is left alone: what NumPy does with
        it is NumPy's business.
    """
    if type(arg) is np.ndarray:
        wrapped = wrap(arg, strict=strict)
        if source is array._BARE_INPUT:
            wrapped._node.name = array._BARE_INPUT
        return wrapped
    if isinstance(arg, (list, tuple)):
        items = [_lifted(item, strict, source) for item in arg]
        if any(new is not old for new, old in zip(items, arg)):
            return _rebuild_sequence(arg, items)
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
    if isinstance(result, (list, tuple)):
        items = [_made_lazy(item, source, strict, owned) for item in result]
        if any(new is not old for new, old in zip(items, result)):
            return _rebuild_sequence(result, items)
    if isinstance(result, LazyGenerator):
        if strict and not object.__getattribute__(result, "_strict"):
            return LazyGenerator(result.bit_generator, strict=True)
        return result
    if type(result) is np.random.Generator:
        return LazyGenerator(result.bit_generator, strict=strict)
    if isinstance(result, RANDOM_GENERATORS):
        return LazyRandom(result, strict)
    return result


def _is_random_shuffle(function: Callable[..., Any]) -> bool:
    """Say whether `function` is a NumPy random generator's in-place `shuffle` method.

    Args:
        function: Callable attribute retrieved from a NumPy module or generator.

    Returns:
        True when `function` is `Generator.shuffle` or `RandomState.shuffle`
        (including `numpy.random.shuffle`).
    """
    return (
        getattr(function, "__name__", None) == SHUFFLE_NAME
        and isinstance(getattr(function, "__self__", None), RANDOM_GENERATORS)
    )


def _call_shuffle(function: Callable[..., Any], source: str, args: tuple, kwargs: dict) -> Any:
    """Run NumPy's in-place `shuffle` without exposing lazy row views to Python fallback swapping.

    NumPy's `shuffle` uses a fast C loop on real `ndarray`s (copying a row into a temporary
    buffer on 2-D+ arrays), but falls back to `x[i], x[j] = x[j], x[i]` for non-`ndarray`
    objects. Because lazy row indexing returns views, that fallback overwrites rows before
    reading them. Passing a `LazyArray` through `array._write` materializes its backing
    buffer and hands NumPy the real `ndarray`; passing a plain `ndarray` or Python sequence
    directly avoids lifting it into a `LazyArray`.

    Args:
        function: Bound `Generator.shuffle` or `RandomState.shuffle` method.
        source: Operation label recorded on write triggers.
        args: Positional arguments passed to `shuffle`.
        kwargs: Keyword arguments passed to `shuffle`.

    Returns:
        Whatever NumPy's `shuffle` returns (`None`).
    """
    target = args[0] if args else kwargs.get(SHUFFLE_TARGET_PARAMETER)
    if isinstance(target, LazyArray):
        array._write(function, source, args, kwargs, (target,))
        return None
    if isinstance(target, np.ndarray) and graph._pending:
        # Pending lazy operations may still read `target`; flush them before mutating it in place.
        if graph._flush_armed:
            graph.run_armed_flush()
        evaluate.compute_pending(Trigger(graph.WRITE, source))
    return function(*args, **kwargs)


def _rebuild_lazy_callable(function: Callable[..., Any], strict: bool) -> "LazyCallable":
    """Reconstruct a `LazyCallable` during unpickling.

    Args:
        function: Wrapped NumPy callable.
        strict: Strictness flag for arrays produced by the callable.

    Returns:
        A `LazyCallable` wrapping `function`.
    """
    return LazyCallable(function, strict)


def _rebuild_lazy_shuffle(function: Callable[..., Any], strict: bool) -> "_LazyShuffle":
    """Reconstruct a `_LazyShuffle` during unpickling.

    Args:
        function: Bound NumPy `shuffle` method.
        strict: Strictness flag of the stand-in that produced the wrapper.

    Returns:
        A `_LazyShuffle` wrapping `function`.
    """
    return _LazyShuffle(function, strict)


def _rebuild_lazy_converter(function: Callable[..., Any], name: str, strict: bool) -> "_LazyConverter":
    """Reconstruct a `_LazyConverter` during unpickling.

    Args:
        function: NumPy conversion function (`np.array`, `np.asarray`, etc.).
        name: Name of the function on the `numpy` module.
        strict: Strictness flag for arrays produced by the converter.

    Returns:
        A `_LazyConverter` wrapping `function`.
    """
    return _LazyConverter(function, name, strict)


def _rebuild_lazy_symbolic_maker(function: Callable[..., Any], name: str, strict: bool) -> "_LazySymbolicMaker":
    """Reconstruct a `_LazySymbolicMaker` during unpickling.

    Args:
        function: NumPy array constructor (`np.zeros`, `np.arange`, etc.).
        name: Name of the function on the `numpy` module.
        strict: Strictness flag for arrays produced by the constructor.

    Returns:
        A `_LazySymbolicMaker` wrapping `function`.
    """
    return _LazySymbolicMaker(function, name, strict)


def _rebuild_lazy_scalar_question(function: Callable[..., Any]) -> "_LazyScalarQuestion":
    """Reconstruct a `_LazyScalarQuestion` during unpickling.

    Args:
        function: `numpy.isscalar`.

    Returns:
        A `_LazyScalarQuestion` wrapping `function`.
    """
    return _LazyScalarQuestion(function)


def _rebuild_lazy_indexer(indexer: Any, name: str, strict: bool) -> "LazyIndexer":
    """Reconstruct a `LazyIndexer` during unpickling.

    Args:
        indexer: NumPy indexer object (`np.mgrid`, `np.ogrid`, `np.r_`, `np.c_`).
        name: Name of the indexer on the `numpy` module.
        strict: Strictness flag for arrays produced by the indexer.

    Returns:
        A `LazyIndexer` wrapping `indexer`.
    """
    return LazyIndexer(indexer, name, strict)


def _rebuild_lazy_generator(bit_generator: Any, strict: bool) -> "LazyGenerator":
    """Reconstruct a `LazyGenerator` during `copy`, `deepcopy`, or unpickling.

    Args:
        bit_generator: Underlying NumPy `BitGenerator` instance.
        strict: Strictness flag for arrays drawn from the generator.

    Returns:
        A `LazyGenerator` backed by `bit_generator`.
    """
    return LazyGenerator(bit_generator, strict=strict)


def _rebuild_lazy_random(generator: Any, strict: bool) -> "LazyRandom":
    """Reconstruct a `LazyRandom` during unpickling.

    Args:
        generator: Wrapped NumPy random generator.
        strict: Strictness flag for arrays drawn from the generator.

    Returns:
        A `LazyRandom` wrapping `generator`.
    """
    return LazyRandom(generator, strict)


def _rebuild_lazy_module(module_name: str, strict: bool) -> "LazyNumPy":
    """Reconstruct a `LazyNumPy` stand-in during unpickling.

    Args:
        module_name: Importable dotted name of the wrapped NumPy module.
        strict: Strictness flag of the stand-in.

    Returns:
        A `LazyNumPy` wrapping the imported module.
    """
    return LazyNumPy(importlib.import_module(module_name), strict)


class _LazyScalarQuestion:
    """Picklable wrapper around `np.isscalar` for lazy arrays.

    Answers False for a lazy array with a dimension from its shape without
    computing, evaluates a 0-D lazy array at once (honoring `strict`), and
    delegates all non-lazy inputs directly to `numpy.isscalar`.
    """

    __slots__ = ("_function",)

    def __init__(self, function: Callable[..., Any]) -> None:
        """Wrap `numpy.isscalar`.

        Args:
            function: `numpy.isscalar`.
        """
        self._function = function

    def __call__(self, *args: Any, **kwargs: Any) -> bool:
        """Say whether the argument is a number, as `np.isscalar` does.

        Args:
            *args: Positional arguments forwarded to `np.isscalar`.
            **kwargs: Keyword arguments forwarded to `np.isscalar`.

        Returns:
            True if the argument is a scalar, False otherwise.
        """
        element = args[0] if args else kwargs.get(SCALAR_QUESTION_PARAMETER)
        if not isinstance(element, LazyArray):
            return self._function(*args, **kwargs)
        if len(args) + len(kwargs) != 1:
            return self._function(*args, **kwargs)  # Not a call the function has: NumPy's error.
        if element._node.shape != ():
            return False
        return _at_once(self._function, f"np.{SCALAR_QUESTION}", args, kwargs)

    def __repr__(self) -> str:
        """Say which function this wraps."""
        return f"<lazy {self._function!r}>"

    def __getattr__(self, name: str) -> Any:
        """Forward attribute lookups to `numpy.isscalar`.

        Args:
            name: Attribute name requested.

        Returns:
            The corresponding attribute on `numpy.isscalar`.
        """
        try:
            function = object.__getattribute__(self, "_function")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(function, name)

    def __copy__(self) -> "_LazyScalarQuestion":
        """Return `self`, matching `copy.copy(numpy.isscalar)`."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "_LazyScalarQuestion":
        """Return `self`, matching `copy.deepcopy(numpy.isscalar)`.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            This wrapper unchanged.
        """
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of `get_lazy().isscalar`."""
        return (_rebuild_lazy_scalar_question, (self._function,))

    def __eq__(self, other: object) -> bool:
        """Compare equal to another `_LazyScalarQuestion` wrapping the same function.

        Args:
            other: Object to compare against.

        Returns:
            True when `other` wraps the same function, False or NotImplemented otherwise.
        """
        if type(other) is _LazyScalarQuestion:
            return self._function == other._function
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by class and wrapped function."""
        return hash((_LazyScalarQuestion, self._function))


class _LazyShuffle:
    """Picklable wrapper for `np.random.shuffle` and `RandomState.shuffle`.

    Not a `LazyCallable` instance so `_core.c`'s `standin_call` never bypasses
    the in-place `LazyArray` write handling.
    """

    __slots__ = ("_function", "_strict", "_source")

    def __init__(self, function: Callable[..., Any], strict: bool) -> None:
        """Wrap one NumPy `shuffle` callable.

        Args:
            function: Bound `Generator.shuffle` or `RandomState.shuffle`.
            strict: Strictness flag of the stand-in that exposed `function`.
        """
        self._function = function
        self._strict = strict
        self._source = f"np.random.{getattr(function, '__name__', SHUFFLE_NAME)}"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Shuffle an array or sequence in place cleanly.

        Args:
            *args: Positional arguments forwarded to NumPy's `shuffle`.
            **kwargs: Keyword arguments forwarded to NumPy's `shuffle`.

        Returns:
            Whatever NumPy's `shuffle` returns (`None`).
        """
        return _call_shuffle(self._function, self._source, args, kwargs)

    def __repr__(self) -> str:
        """Say which shuffle method this wraps."""
        return f"<lazy {self._function!r}>"

    def __getattr__(self, name: str) -> Any:
        """Forward attribute lookups to the underlying `shuffle` method.

        Args:
            name: Attribute name requested.

        Returns:
            The corresponding attribute on the underlying method.
        """
        try:
            function = object.__getattribute__(self, "_function")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(function, name)

    def __copy__(self) -> "_LazyShuffle":
        """Shallow-copy the wrapper and underlying bound method."""
        copied = copy.copy(self._function)
        return self if copied is self._function else _LazyShuffle(copied, self._strict)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_LazyShuffle":
        """Deep-copy the wrapper and underlying bound method.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            A deep copy preserving strictness.
        """
        copied = copy.deepcopy(self._function, memo)
        return self if copied is self._function else _LazyShuffle(copied, self._strict)

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of wrapped `shuffle` methods."""
        return (_rebuild_lazy_shuffle, (self._function, self._strict))

    def __eq__(self, other: object) -> bool:
        """Compare equal to another `_LazyShuffle` wrapping the same method and strictness.

        Args:
            other: Object to compare against.

        Returns:
            True when equal, False or NotImplemented otherwise.
        """
        if type(other) is _LazyShuffle:
            return self._function == other._function and self._strict == other._strict
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by class, wrapped method, and strictness."""
        return hash((_LazyShuffle, self._function, self._strict))


class _LazyConverter:
    """Picklable wrapper for `np.array`, `np.asarray`, `np.asanyarray`, and contiguous converters.

    Not a `LazyCallable` instance so `_core.c`'s `standin_call` never bypasses it.
    """

    __slots__ = ("_function", "_name", "_strict")

    def __init__(self, function: Callable[..., Any], name: str, strict: bool) -> None:
        """Wrap one NumPy converter function.

        Args:
            function: The function on the real `numpy` module.
            name: Its name in `CONVERTERS`.
            strict: Whether arrays produced by this converter are strict.
        """
        self._function = function
        self._name = name
        self._strict = strict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Convert to a lazy array, passing through existing lazy arrays for `asarray`/`asanyarray`.

        Args:
            *args: Positional arguments forwarded to the NumPy converter.
            **kwargs: Keyword arguments forwarded to the NumPy converter.

        Returns:
            A `LazyArray` (or bare `ndarray` when `bare_arrays` hands small arrays back directly).
        """
        if self._name in PASS_THROUGH and len(args) == 1 and not kwargs:
            if isinstance(args[0], LazyArray):
                return args[0]
            if type(args[0]) is np.ndarray and array._hand_bare_array(args[0], self._strict):
                return args[0]
        if args and isinstance(args[0], LazyArray):
            return _at_once(self._function, f"np.{self._name}", args, kwargs)
        # `np.array` copies unless told not to; the others return an array they are given as it is.
        owned = not _holds_arrays((args, kwargs)) or (self._name == "array" and kwargs.get("copy", True) is True)
        return _made_lazy(self._function(*args, **kwargs), f"np.{self._name}", self._strict, owned)

    def __repr__(self) -> str:
        """Say which converter this wraps."""
        return f"<lazy {self._function!r}>"

    def __getattr__(self, name: str) -> Any:
        """Forward attribute lookups to the underlying converter function.

        Args:
            name: Attribute name requested.

        Returns:
            The corresponding attribute on the wrapped function.
        """
        try:
            function = object.__getattribute__(self, "_function")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(function, name)

    def __copy__(self) -> "_LazyConverter":
        """Return `self`, matching `copy.copy` on NumPy module functions."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "_LazyConverter":
        """Return `self`, matching `copy.deepcopy` on NumPy module functions.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            This wrapper unchanged.
        """
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of lazy converter functions."""
        return (_rebuild_lazy_converter, (self._function, self._name, self._strict))

    def __eq__(self, other: object) -> bool:
        """Compare equal to another `_LazyConverter` with identical target and strictness.

        Args:
            other: Object to compare against.

        Returns:
            True when equal, False or NotImplemented otherwise.
        """
        if type(other) is _LazyConverter:
            return (
                self._function == other._function
                and self._name == other._name
                and self._strict == other._strict
            )
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by class, wrapped function, name, and strictness."""
        return hash((_LazyConverter, self._function, self._name, self._strict))


class _LazySymbolicMaker:
    """Picklable wrapper for constructors that may return symbolic `LazyArray` descriptors.

    Not a `LazyCallable` instance so `_core.c`'s `standin_call` never bypasses
    symbolic descriptor interception.
    """

    __slots__ = ("_function", "_name", "_strict", "_fallback")

    def __init__(self, function: Callable[..., Any], name: str, strict: bool) -> None:
        """Wrap one symbolic-eligible NumPy constructor.

        Args:
            function: The real NumPy constructor function.
            name: Its name in `SYMBOLIC_MAKERS`.
            strict: Whether arrays produced by this constructor are strict.
        """
        self._function = function
        self._name = name
        self._strict = strict
        self._fallback = LazyCallable(function, strict)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Return a symbolic `LazyArray` when eligible, otherwise delegate normally.

        Args:
            *args: Positional arguments forwarded to the constructor.
            **kwargs: Keyword arguments forwarded to the constructor.

        Returns:
            A symbolic `LazyArray`, a dense `LazyArray`, or a bare `ndarray`.
        """
        if _symbolic_enabled:
            if self._name == "arange":
                sym = _try_make_symbolic_arange(args, kwargs, self._strict)
            elif self._name == "broadcast_to":
                sym = _try_make_symbolic_broadcast(args, kwargs, self._strict)
            elif self._name == "repeat":
                sym = _try_make_symbolic_repeat(args, kwargs, self._strict)
            else:
                sym = _try_make_symbolic_constant(self._name, args, kwargs, self._strict)
            if sym is not None:
                return sym
        return self._fallback(*args, **kwargs)

    def __repr__(self) -> str:
        """Say which constructor this wraps."""
        return f"<lazy {self._function!r}>"

    def __getattr__(self, name: str) -> Any:
        """Forward attribute lookups to the underlying NumPy constructor.

        Args:
            name: Attribute name requested.

        Returns:
            The corresponding attribute on the wrapped function.
        """
        try:
            function = object.__getattribute__(self, "_function")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(function, name)

    def __copy__(self) -> "_LazySymbolicMaker":
        """Return `self`, matching `copy.copy` on NumPy module functions."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "_LazySymbolicMaker":
        """Return `self`, matching `copy.deepcopy` on NumPy module functions.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            This wrapper unchanged.
        """
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of symbolic-capable lazy constructors."""
        return (_rebuild_lazy_symbolic_maker, (self._function, self._name, self._strict))

    def __eq__(self, other: object) -> bool:
        """Compare equal to another `_LazySymbolicMaker` with identical target and strictness.

        Args:
            other: Object to compare against.

        Returns:
            True when equal, False or NotImplemented otherwise.
        """
        if type(other) is _LazySymbolicMaker:
            return (
                self._function == other._function
                and self._name == other._name
                and self._strict == other._strict
            )
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by class, wrapped function, name, and strictness."""
        return hash((_LazySymbolicMaker, self._function, self._name, self._strict))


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
        try:
            function = object.__getattribute__(self, "_function")
            strict = object.__getattribute__(self, "_strict")
        except AttributeError:
            raise AttributeError(name) from None
        attribute = getattr(function, name)
        return LazyCallable(attribute, strict) if callable(attribute) else attribute

    def __copy__(self) -> "LazyCallable":
        """Shallow-copy the callable, returning `self` for immutable module functions and ufuncs."""
        copied = copy.copy(self._function)
        return self if copied is self._function else LazyCallable(copied, self._strict)

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazyCallable":
        """Deep-copy the callable, returning `self` when the wrapped callable is immutable.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            `self` for immutable NumPy functions/ufuncs, or a new `LazyCallable`
            around the deep-copied callable (e.g. a bound generator method).
        """
        copied = copy.deepcopy(self._function, memo)
        return self if copied is self._function else LazyCallable(copied, self._strict)

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling (including `multiprocessing.Pool` and `functools.partial`)."""
        return (_rebuild_lazy_callable, (self._function, self._strict))

    def __eq__(self, other: object) -> bool:
        """Compare equal to another `LazyCallable` wrapping the same function and strictness.

        Args:
            other: Object to compare against.

        Returns:
            True when equal, False or NotImplemented otherwise.
        """
        if type(other) is LazyCallable:
            return self._function == other._function and self._strict == other._strict
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by class, wrapped function, and strictness."""
        return hash((LazyCallable, self._function, self._strict))


class LazyIndexer:
    """Stands where one of NumPy's objects that make arrays by an index stands, and makes those arrays lazy.

    `np.mgrid[0:n, 0:m]` is no call, so the stand-in for the module never
    sees it made. Without this the grids are plain `ndarray`s, and whatever
    the program does with them is outside the layer: `grid[mask]` with a
    lazy mask is then NumPy's own indexing of an `ndarray` by an object it
    has to convert first, which no kernel of the package is asked about.
    """

    __slots__ = ("_indexer", "_name", "_strict", "_source")

    def __init__(self, indexer: Any, name: str, strict: bool) -> None:
        """Stand in for one of them.

        Args:
            indexer: `np.mgrid`, `np.ogrid`, `np.r_` or `np.c_`.
            name: Its name in the module.
            strict: Whether the arrays it makes are strict.
        """
        self._indexer = indexer
        self._name = name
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
        """Answer any other attribute as NumPy's object does.

        Args:
            name: Attribute name requested.

        Returns:
            The corresponding attribute on the wrapped indexer.
        """
        try:
            indexer = object.__getattribute__(self, "_indexer")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(indexer, name)

    def __copy__(self) -> "LazyIndexer":
        """Shallow-copy the lazy indexer."""
        copied = copy.copy(self._indexer)
        return self if copied is self._indexer else LazyIndexer(copied, self._name, self._strict)

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazyIndexer":
        """Deep-copy the lazy indexer.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            A deep copy of the lazy indexer.
        """
        copied = copy.deepcopy(self._indexer, memo)
        return self if copied is self._indexer else LazyIndexer(copied, self._name, self._strict)

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of lazy indexers (`np.mgrid`, `np.r_`, etc.)."""
        return (_rebuild_lazy_indexer, (self._indexer, self._name, self._strict))


class LazyGenerator(np.random.Generator):
    """A `numpy.random.Generator` subclass whose array draws are lazy.

    Inheriting directly from `numpy.random.Generator` keeps
    `isinstance(rng, np.random.Generator)` True, lets `np.random.default_rng(rng)`
    return `rng`, and satisfies SciPy, pandas, `copy`, and `pickle` wherever
    NumPy's `Generator` is expected.
    """

    def __init__(self, bit_generator: Any, strict: bool = False) -> None:
        """Initialize a lazy generator backed by `bit_generator`.

        Args:
            bit_generator: A NumPy `BitGenerator` (such as `PCG64`).
            strict: Whether the arrays it draws are strict.
        """
        super().__init__(bit_generator)
        # Keep an exact `Generator` sharing the same `bit_generator` so calls
        # match `hotkernels.install()`'s exact-type PCG64 hooks while advancing
        # the identical underlying bit-generator state.
        object.__setattr__(self, "_exact", np.random.Generator(bit_generator))
        object.__setattr__(self, "_strict", strict)

    def shuffle(self, *args: Any, **kwargs: Any) -> None:
        """Shuffle an array or sequence in place without aliasing lazy row views.

        Args:
            *args: Positional arguments (`x`, optional `axis`).
            **kwargs: Keyword arguments (`x`, `axis`).
        """
        exact = object.__getattribute__(self, "_exact")
        _call_shuffle(exact.shuffle, GENERATOR_SHUFFLE_SOURCE, args, kwargs)

    def spawn(self, n_children: int) -> list["LazyGenerator"]:
        """Create independent child lazy generators, matching `Generator.spawn`.

        Args:
            n_children: Number of child generators to spawn.

        Returns:
            List of `LazyGenerator` instances sharing this generator's strictness.
        """
        exact = object.__getattribute__(self, "_exact")
        strict = object.__getattribute__(self, "_strict")
        return [LazyGenerator(child.bit_generator, strict=strict) for child in exact.spawn(n_children)]

    def __getattribute__(self, name: str) -> Any:
        """Wrap `Generator` draw methods in `LazyCallable` while leaving state and dunders direct.

        Args:
            name: The attribute asked for.

        Returns:
            A `LazyCallable` around the exact `Generator` method for draw methods,
            or the attribute itself for properties, own overrides, and dunders.
        """
        if name in _GENERATOR_OWN_ATTRS or (name.startswith("__") and name.endswith("__")):
            return object.__getattribute__(self, name)
        attribute = object.__getattribute__(self, name)
        if callable(attribute):
            exact = object.__getattribute__(self, "_exact")
            exact_attr = getattr(exact, name, None)
            if exact_attr is not None:
                return LazyCallable(exact_attr, object.__getattribute__(self, "_strict"))
        return attribute

    def __reduce__(self) -> tuple[Any, ...]:
        """Support `copy.copy`, `copy.deepcopy`, and `pickle` while preserving laziness and strictness."""
        return (_rebuild_lazy_generator, (self.bit_generator, object.__getattribute__(self, "_strict")))


class LazyRandom:
    """Stands where a legacy `RandomState` (or custom generator) stands, making its draws lazy.

    `np.random.default_rng()` returns a `LazyGenerator` subclassing `Generator`;
    this wrapper remains for `RandomState` and any non-exact `Generator` subclass
    returned from a NumPy call.
    """

    __slots__ = ("_generator", "_strict")

    def __init__(self, generator: Any, strict: bool) -> None:
        """Stand in for one generator.

        Args:
            generator: A `numpy.random.RandomState` or custom `Generator` subclass.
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
            A method wrapped so that the arrays it returns are lazy (with `shuffle`
            routed through `_LazyShuffle`); anything else (`bit_generator`) as it is.
        """
        try:
            generator = object.__getattribute__(self, "_generator")
            strict = object.__getattribute__(self, "_strict")
        except AttributeError:
            raise AttributeError(name) from None
        attribute = getattr(generator, name)
        if callable(attribute):
            if name == SHUFFLE_NAME:
                return _LazyShuffle(attribute, strict)
            return LazyCallable(attribute, strict)
        return attribute

    def __copy__(self) -> "LazyRandom":
        """Shallow-copy the generator wrapper."""
        return LazyRandom(copy.copy(self._generator), self._strict)

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazyRandom":
        """Deep-copy the generator wrapper and its underlying generator.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            A deep copy preserving strictness.
        """
        return LazyRandom(copy.deepcopy(self._generator, memo), self._strict)

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of `LazyRandom`."""
        return (_rebuild_lazy_random, (self._generator, self._strict))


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
        try:
            module = object.__getattribute__(self, "_module")
            answers = object.__getattribute__(self, "_answers")
        except AttributeError:
            raise AttributeError(name) from None
        attribute = getattr(module, name)
        answered = answers.get(name)
        if answered is not None and answered[0] is attribute:
            return answered[1]  # The module still has what it had: the same answer, not another wrapper.
        answer = self._answer(attribute, name)
        answers[name] = (attribute, answer)
        return answer

    def __copy__(self) -> "LazyNumPy":
        """Return `self`, matching `copy.copy` on module objects."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazyNumPy":
        """Return `self`, matching `copy.deepcopy` on module objects.

        Args:
            memo: Memo dictionary passed by `copy.deepcopy`.

        Returns:
            This stand-in unchanged.
        """
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        """Support pickling of a `LazyNumPy` stand-in by module name and strictness."""
        return (_rebuild_lazy_module, (self._module.__name__, self._strict))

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
            return _LazyConverter(attribute, name, self._strict)
        if self._module is np and name in SYMBOLIC_MAKERS:
            return _LazySymbolicMaker(attribute, name, self._strict)
        if self._module is np and name == SCALAR_QUESTION:
            return _LazyScalarQuestion(attribute)
        if _is_random_shuffle(attribute):
            return _LazyShuffle(attribute, self._strict)
        return LazyCallable(attribute, self._strict)


# The roads the C core can stand on: see `array.use_core`. While calls are made at once (`array.at_once_below`)
# the road of `__call__` also makes three kinds of call itself, on values, that the method above makes by making
# every plain array lazy and handing the call to NumPy, which hands it back through its protocols: a ufunc or a
# function that gives a new array on plain `ndarray`s, a ufunc that names its output with `out=` when nothing is
# pending, and a function of `array.NEVER_DEFERRED`. The method is the definition of each.
LazyCallable.__call__.road = ("standin_call", _made_lazy, NO_ARRAY)
LazyNumPy.__getattr__.road = ("standin_name",)

# Every class a road can stand on exists now: take the C core if it is built.
array.use_core(array._built_core)
