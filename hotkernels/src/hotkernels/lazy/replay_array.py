"""Dual-execution NumPy array, scalar, mask, and module proxies for PEP 523 replay."""
from __future__ import annotations

import functools
import inspect
import math
import operator
from typing import Any

import numpy as np

from .replay_admission import GENUINE_NUMPY, FailClosed, RecordedType, is_immutable_value, is_numpy_ufunc
from .replay_ir import (
    LEGACY_F64_BINARY_UFUNCS,
    LEGACY_F64_UNARY_UFUNCS,
    MAX_DIM_TERMS,
    MAX_DIMS,
    SUPPORTED_BINARY_UFUNCS,
    SUPPORTED_DTYPES,
    SUPPORTED_UNARY_UFUNCS,
    _TraceAbort,
    _LoopCaptureFailed,
    _cast_scalar,
    _dtype_to_typenum,
    _is_plain_number,
    _is_plain_scalar,
    _replay,
    _resolve_scalar_typenum,
    _resolve_ufunc_types,
    _typenum_to_dtype,
    _ufunc_loop_index,
)
from .replay_surroundings import pass_on_foreign
from .replay_tracer import (
    RecordedNumber,
    RecordedValue,
    _TracedArange,
    _TracedInt,
    _TracedLen,
    _Tracer,
    _unwrap_plain,
)

# Sentinel distinguishing omitted reduction keyword arguments from explicit None/False.
_NO_VALUE = object()

# Reduction subop -> (NumPy function, binary combine ufunc) for OP_REDUCE.
_REDUCE_GEN_SPEC: dict[int, tuple[Any, Any]] = (
    {
        _replay.RED_SUM: (np.sum, np.add),
        _replay.RED_MAX: (np.max, np.maximum),
        _replay.RED_MIN: (np.min, np.minimum),
    }
    if _replay is not None
    else {}
)


# Types that a Python integer from a loop may take beside an array: every index fits in them.
_INDEX_TYPES = (np.dtype(np.int64), np.dtype(np.float32), np.dtype(np.float64))

# Integer arithmetic that NumPy's scalars check for overflow.
_OVERFLOWING_UFUNCS = frozenset({
    np.add, np.subtract, np.multiply, np.power, np.negative, np.absolute, np.floor_divide, np.remainder,
})

# Operators of complex scalars whose ufunc computes the same. The others differ in the last digit of a product
# or a magnitude, or in the order of numbers with a NaN.
_SAME_FOR_COMPLEX = frozenset({
    np.add, np.subtract, np.true_divide, np.negative, np.positive, np.equal, np.not_equal,
})
# Exponents for which `np.power` calls another routine than the C library's `pow`, which `**` between scalars calls.
_SPECIAL_EXPONENTS = (-1.0, 0.5, 2.0)

# Which ufunc `a ** b` calls, by `(dtype, 0-d array?, exponent type, exponent, in place?)`.
_POWER_UFUNCS: dict[tuple[Any, ...], tuple[Any, int]] = {}

# First version of NumPy that warns of `array.shape = ...`.
_SHAPE_WARNING_VERSION = "2.5.0"

# Position of `dtype` among the arguments of `np.linspace`.
_LINSPACE_DTYPE = 5


# The binary ufuncs that look only at whether an element is zero.
LOGICAL_UFUNCS = frozenset({np.logical_and, np.logical_or, np.logical_xor})
# From this size on, NumPy's operators reuse the memory of an operand that is a temporary (`NPY_MIN_ELIDE_BYTES`).
ELIDED_BYTES = 256 * 1024
# The operators for which NumPy reuses a temporary on the right as well.
COMMUTATIVE_OPERATORS = frozenset({np.add, np.multiply, np.bitwise_and, np.bitwise_or, np.bitwise_xor})


@functools.cache
def _power_is_libm() -> bool:
    """Say whether NumPy's loops of `np.power` call the C library for each element, as its scalars do.

    On a processor with AVX-512 they use vector routines, which round differently.

    Returns:
        True when the loops in use are the ones that NumPy runs on every processor of this architecture.
    """
    loops = np.lib.introspect.opt_func_info(func_name="^power$").get("power", {})
    return bool(loops) and all(loop["current"].startswith("baseline") for loop in loops.values())


def _is_float64_beside_float64(operand: Any) -> bool:
    """Say whether a scalar operand enters an operator as `float64` when the other operand has that type.

    Args:
        operand: A traced or plain number.

    Returns:
        True for a `float64`, and for a Python integer or float, which take the type of the other operand.
    """
    value = _unwrap_plain(operand)
    return type(value) in (int, float, np.float64)


def _check_scalar_operator(ufunc: Any, operands: tuple[Any, ...]) -> None:
    """Check that an operator between scalars gives what the ufunc gives, with the same warnings.

    NumPy's scalars have arithmetic of their own, which is not that of the ufuncs in every case.

    Args:
        ufunc: The ufunc that is to be recorded.
        operands: The operands of the operator, plain or traced, as many as the ufunc has.

    Raises:
        _TraceAbort: When the operator and the ufunc may differ in value, type or warnings.
    """
    values = [_unwrap_plain(operand) for operand in operands]
    dtypes = [np.asarray(value).dtype for value in values]
    kinds = {dtype.kind for dtype in dtypes}
    if "c" in kinds:
        if ufunc not in _SAME_FOR_COMPLEX:
            raise _TraceAbort("an operator of complex scalars that is not its ufunc")
        # A `float64` is a Python `float` too, and Python's own operator takes it before NumPy is asked.
        # `1j == x` and `x == 1j` arrive here in the same form.
        python_first = type(values[0]) is complex or ufunc in (np.equal, np.not_equal)
        if python_first and complex in map(type, values) and any(isinstance(value, float) for value in values):
            raise _TraceAbort("a Python complex beside a float64 scalar")
    if kinds <= {"i", "u", "b"} and ufunc in _OVERFLOWING_UFUNCS:
        raise _TraceAbort("integer scalar arithmetic that may overflow")
    if ufunc is np.power:
        exponent = operands[1]
        if not _is_plain_number(exponent) or exponent in _SPECIAL_EXPONENTS or not _power_is_libm():
            raise _TraceAbort("a power of a scalar that NumPy computes in another way for arrays")
    if ufunc in (np.remainder, np.floor_divide) and np.dtype(np.float16) in dtypes:
        raise _TraceAbort("float16 scalar division, whose loop reports fewer warnings")


def _dtype_of(value: Any) -> Any:
    """Give NumPy the real type for a dtype argument.

    Args:
        value: A dtype argument, which is a recording object when the program wrote `float`.

    Returns:
        The argument with a recorded builtin type replaced by the real one.
    """
    return value.real if isinstance(value, RecordedType) else value


def _is_type_of(dtype: Any, value: np.ndarray) -> bool:
    """Say whether an array has a type already, so that a conversion to it changes nothing.

    Args:
        dtype: The type asked for, or None for the array's own.
        value: The array.

    Returns:
        False also for a type that only equals the array's, as `np.longlong` equals `np.int64`.
    """
    if dtype is None:
        return True
    asked = np.dtype(dtype)
    return asked == value.dtype and asked.num == value.dtype.num


def _owner_of(value: np.ndarray) -> Any:
    """Follow the chain of bases of an array to the object that holds its memory.

    Args:
        value: An array.

    Returns:
        The array itself when it owns its data.
    """
    owner: Any = value
    while getattr(owner, "base", None) is not None:
        owner = owner.base
    return owner


def _new_base(tracer: _Tracer, value: np.ndarray) -> TracedArray:
    """Allocate the array behind a result that NumPy returns as a view of a new array.

    `np.linspace` and `a[:, idx]` fill an array that nobody else sees and return a view of it, so the result
    does not own its data. The tape does the same.

    Args:
        tracer: Active trace recorder.
        value: NumPy's own result, whose `base` is that array.

    Returns:
        A recording array for the base, to be written by the next instruction.
    """
    base = value.base
    if type(base) is not np.ndarray or base.base is not None or base.dtype.num != value.dtype.num:
        raise _TraceAbort("a result that is a view of an unknown object")
    return _new_result(tracer, base)


def _new_constant(tracer: _Tracer, value: np.ndarray) -> TracedArray:
    """Record an array whose elements are the same on every call.

    Args:
        tracer: Active trace recorder.
        value: NumPy's own result.

    Returns:
        The recorded array, a view of its base when `value` is one.
    """
    _dtype_to_typenum(value.dtype)
    owner = _new_result(tracer, value) if value.base is None else _new_base(tracer, value)
    _check_c_order(owner._val)
    tracer.emit({"opcode": _replay.OP_CONST_BYTES, "out": owner._buf_id, "data": owner._val.tobytes()})
    return owner if value.base is None else owner._typed_view(value)


def _reads_what_it_wrote(target: np.ndarray, source: np.ndarray) -> bool:
    """Say whether an element-by-element copy may read an element that it has already written.

    Args:
        target: One-dimensional array that is written.
        source: Array of one dimension or none that is read, broadcast to the target.

    Returns:
        False when each element of the source is read before a target element that shares a byte with it is
        written, as in `x[:3] = x[:6:2]`.
    """
    count = target.size
    if count <= 1:
        return False
    step, read_step = target.strides[0], source.strides[0] if source.size > 1 else 0
    offset = source.__array_interface__["data"][0] - target.__array_interface__["data"][0]
    position = np.arange(count)
    # First byte of each source element, counted from the first byte of the target.
    read = offset + position * read_step
    if step < 0:
        # Count from the other end, so that the target runs forward.
        read = read[::-1] - (count - 1) * step
        step = -step
        offset, read_step = int(read[0]), -read_step
    first = np.maximum((read - target.itemsize) // step + 1, 0)
    last = np.minimum((read + source.itemsize - 1) // step, count - 1)
    # NumPy copies from the last element to the first if the source starts before the target and reaches it.
    backward = offset < 0 and offset + count * read_step > 0
    written_before = last > position if backward else first < position
    return bool(np.any((first <= last) & written_before))


def _check_real_target(source: np.dtype, target: np.dtype) -> None:
    """Stop the trace at a conversion that NumPy warns about.

    Args:
        source: Type of the values.
        target: Type they are converted to.
    """
    if (np.issubdtype(source, np.complexfloating) and not np.issubdtype(target, np.complexfloating)
            and target != np.dtype(np.bool_)):
        raise _TraceAbort("complex to real conversion emits ComplexWarning")


def _check_c_order(value: Any) -> Any:
    """Check that a result NumPy allocated has the memory order the engine gives it.

    Args:
        value: NumPy's result.

    Returns:
        The same value.

    Raises:
        _TraceAbort: When the array is not in C order.
    """
    if isinstance(value, np.ndarray) and not value.flags.c_contiguous:
        raise _TraceAbort("a result whose memory order is not C order")
    return value


def _refuse_if_elided(tracer: _Tracer, ufunc: Any, lhs: Any, rhs: Any, result: np.ndarray) -> None:
    """Stop the trace where NumPy's operator may put the result into the memory of a temporary operand.

    NumPy does this for a large operand that nothing else refers to, as the product in `a.T * 2.0 - b`, and the
    result then has the memory order of that operand. The recorder holds a reference to every array, so it never
    sees this, and it cannot tell a temporary from a variable. It matters only if the orders differ.

    Args:
        tracer: The recorder of the traced call.
        ufunc: The ufunc of the operator.
        lhs: Left operand.
        rhs: Right operand.
        result: The result, as computed without this.

    Raises:
        _TraceAbort: When the result's memory order may be another one.
    """
    if result.nbytes < ELIDED_BYTES:
        return
    for operand, reused in ((lhs, True), (rhs, ufunc in COMMUTATIVE_OPERATORS)):
        # A temporary owns its memory, so it is neither an argument nor a view.
        if (reused and isinstance(operand, TracedArray) and not operand._transposed
                and tracer.bufs[operand._buf_id].kind == _replay.BUF_SCRATCH
                and operand._val.shape == result.shape and operand._val.dtype == result.dtype
                and operand._val.strides != result.strides):
            raise _TraceAbort("the memory order depends on whether an operand is a temporary")


def _is_dense(value: np.ndarray) -> bool:
    """Say whether the elements of an array fill one block of memory, with its axes in any order.

    Args:
        value: An array.

    Returns:
        False for an array with gaps, or one that runs backwards along an axis.
    """
    axes = sorted(range(value.ndim), key=lambda axis: -value.strides[axis])
    return bool(value.flags.c_contiguous or value.transpose(axes).flags.c_contiguous)


def _new_result(tracer: _Tracer, value: np.ndarray) -> TracedArray:
    """Allocate the buffer of an elementwise result, in the memory order NumPy chose.

    NumPy gives `a.T + 1` the order of `a.T`, and so does the engine.

    Args:
        tracer: Active trace recorder.
        value: NumPy's own result.

    Returns:
        A recording array for the result, to be written by the next instruction.
    """
    if not _is_dense(value):
        raise _TraceAbort("a result with gaps in memory")
    return TracedArray(value, tracer, tracer.new_buf(_replay.BUF_SCRATCH, value))


def _in_numpy_order(result: TracedArray, real: Any) -> TracedArray:
    """Give a result the strides that NumPy chose for it.

    A reduction keeps the order of its input. With `keepdims=True` that shows in the
    strides of the axes of length 1 as well. A result that was made in another order takes a copy.

    Args:
        result: The recorded result.
        real: NumPy's own result.

    Returns:
        `result`, or a copy of it with the other strides.
    """
    if not isinstance(real, np.ndarray):
        return result
    if real.dtype != result._val.dtype:
        # The result is still in the type of the running value and is converted later.
        size, real_size = result._val.itemsize, real.itemsize
        if any(stride % real_size for stride in real.strides):
            raise _TraceAbort("a reduction with strides that are not whole elements")
        wide = np.ndarray(real.shape, result._val.dtype, strides=[s // real_size * size for s in real.strides])
        wide[...] = result._val
        real = wide
    if real.strides == result._val.strides:
        return result
    if (real.flags.c_contiguous and result._val.flags.c_contiguous
            and not result._view and not result._transposed):
        # The elements are in the same places. Only the stride of an axis of length one differs.
        result._tracer.bufs[result._buf_id].strides = tuple(int(stride) for stride in real.strides)
        return TracedArray(real, result._tracer, result._buf_id)
    ordered = _new_result(result._tracer, real)
    result._tracer.emit({"opcode": _replay.OP_COPY, "in_bufs": (result._buf_id,), "out": ordered._buf_id})
    return ordered


class _PowerProbe(np.ndarray):
    """Array that reports which ufunc an operator calls."""

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Return the ufunc and its number of inputs, without calling it.

        Args:
            ufunc: The ufunc NumPy chose.
            method: How it is called.
            *inputs: Its inputs.
            **kwargs: Its keyword arguments.

        Returns:
            The pair `(ufunc, number of inputs)`.
        """
        return ufunc, len(inputs)


def _power_ufunc(dtype: np.dtype, scalar_array: bool, exponent: Any, inplace: bool) -> tuple[Any, int]:
    """Ask NumPy which ufunc `a ** exponent` calls: `np.square` for some exponents, `np.power` for others.

    Args:
        dtype: Type of the array.
        scalar_array: True for an array without dimensions.
        exponent: The exponent, a number.
        inplace: True for `a **= exponent`.

    Returns:
        The ufunc and its number of inputs.
    """
    key = (dtype, scalar_array, type(exponent), exponent, inplace)
    known = _POWER_UFUNCS.get(key)
    if known is None:
        probe = np.ones(() if scalar_array else (1,), dtype).view(_PowerProbe)
        known = operator.ipow(probe, exponent) if inplace else operator.pow(probe, exponent)
        _POWER_UFUNCS[key] = known
    return known


def _plain_ufunc(ufunc: Any, method: str, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Call a ufunc on real values, while a loop runs its remaining iterations.

    Args:
        ufunc: The ufunc.
        method: How it is called, such as `__call__` or `reduce`.
        inputs: Its inputs, which may be recording objects.
        kwargs: Its keyword arguments.

    Returns:
        NumPy's result.
    """
    return getattr(ufunc, method)(*[_unwrap_plain(i) for i in inputs],
                                  **{k: _unwrap_plain(v) for k, v in kwargs.items()})


def _normalize_reduce_axes(ndim: int, axis: Any) -> tuple[int, ...]:
    """Normalize a NumPy reduction `axis` argument into unique non-negative axes.

    Args:
        ndim: Input array rank.
        axis: `None`, an integer axis, or a tuple of integer axes.

    Returns:
        Tuple of unique normalized axes in `[0, ndim)`.
    """
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, (int, np.integer)) and not isinstance(axis, bool):
        ax = int(axis)
        if ax < 0:
            ax += ndim
        if not (0 <= ax < ndim):
            raise _TraceAbort(f"reduction axis {axis} out of bounds for ndim {ndim}")
        return (ax,)
    if isinstance(axis, tuple):
        out: list[int] = []
        seen: set[int] = set()
        for item in axis:
            if not isinstance(item, (int, np.integer)) or isinstance(item, bool):
                raise _TraceAbort("unsupported non-integer axis element")
            ax = int(item)
            if ax < 0:
                ax += ndim
            if not (0 <= ax < ndim) or ax in seen:
                raise _TraceAbort(f"invalid or duplicate reduction axis {axis}")
            seen.add(ax)
            out.append(ax)
        return tuple(out)
    raise _TraceAbort(f"unsupported reduction axis type {type(axis)}")


def _wrap_where_mask(
    tracer: _Tracer,
    where: Any,
    target_shape: tuple[int, ...],
) -> tuple[TracedArray | None, bool]:
    """Validate and wrap a reduction `where` mask into a `TracedArray` or constant flag.

    Args:
        tracer: Active trace recorder.
        where: `True`, `False`, a bool `TracedArray`/`_TracedMask`, or a bool `np.ndarray`.
        target_shape: Shape of the input array being reduced.

    Returns:
        Pair `(where_ta, where_false)` where `where_false=True` means `where is False`.
    """
    if where is True:
        return None, False
    if where is False:
        return None, True
    if isinstance(where, _TracedMask):
        where = where._materialize()
    if isinstance(where, TracedArray):
        w_ta = where._as_view()
    elif isinstance(where, np.ndarray):
        if where.dtype != np.dtype(np.bool_):
            raise _TraceAbort("reduction where mask must have bool dtype")
        w_arr = np.array(where, order="C")
        w_buf = tracer.new_buf(_replay.BUF_SCRATCH, w_arr)
        tracer.emit({
            "opcode": _replay.OP_CONST_BYTES,
            "out": w_buf,
            "data": w_arr.tobytes(),
        })
        w_ta = TracedArray(w_arr, tracer, w_buf)
    else:
        raise _TraceAbort(f"unsupported reduction where argument {type(where)}")
    if w_ta._val.dtype != np.dtype(np.bool_):
        raise _TraceAbort("reduction where mask must have bool dtype")
    if w_ta._val.ndim > MAX_DIMS:
        raise _TraceAbort("reduction where mask exceeds MAX_DIMS")
    try:
        bshape = np.broadcast_shapes(target_shape, w_ta._val.shape)
    except ValueError:
        raise _TraceAbort("reduction where mask not broadcastable") from None
    if bshape != target_shape:
        raise _TraceAbort("reduction where mask expands input shape")
    return w_ta, False


def _reduction_dtype(ufunc: Any, in_dtype: np.dtype, dtype: np.dtype | None, out_dtype: np.dtype | None) -> np.dtype:
    """Find the type in which NumPy reduces, and check that the engine can do the same.

    NumPy chooses the loop from the types of `out` and of the input. It keeps the running value in `out` and
    converts it each time a buffer of elements is done, so an `out` of another type rounds, or wraps, on the way.

    Args:
        ufunc: `np.add`, `np.maximum` or `np.minimum`.
        in_dtype: Type of the elements.
        dtype: The caller's `dtype`, or None.
        out_dtype: Type of the caller's `out`, or None.

    Returns:
        The type of the running value.

    Raises:
        _TraceAbort: When `out` has another type and the result depends on when NumPy converts.
    """
    if dtype is None and out_dtype is None:
        # A sum of small integers is made in the widest integer type of their kind.
        wide = {"b": np.int64, "i": np.int64, "u": np.uint64}.get(in_dtype.kind) if ufunc is np.add else None
        return in_dtype if wide is None else np.dtype(wide)
    fixed = {} if dtype is None else {"signature": (dtype, None, None)}
    loop = ufunc.resolve_dtypes((out_dtype, in_dtype, None), casting="unsafe", reduction=True, **fixed)[0]
    if out_dtype is not None and out_dtype != loop:
        _check_real_target(loop, out_dtype)
        # Sums of integers are exact in the lowest bits, whichever type holds them on the way.
        if ufunc is not np.add or loop.kind not in "iu" or out_dtype.kind not in "iu":
            raise _TraceAbort(f"a reduction in {loop} into an array of {out_dtype}")
    return loop


def _check_visiting_order(src: np.ndarray, mask: np.ndarray | None, out: np.ndarray | None,
                          axes: tuple[int, ...]) -> None:
    """Check that the engine reduces the elements in the order in which NumPy does.

    NumPy's iterator orders the axes by the strides of all its arrays, and the engine does the same. With `out`
    the iterator may also walk backwards along an axis, which the engine does not.

    Args:
        src: The array.
        mask: The `where` mask, or None.
        out: The caller's `out`, or None.
        axes: The reduced axes.

    Raises:
        _TraceAbort: When the order may differ.
    """
    if out is None:
        return
    arrays = [src] if mask is None else [src, np.broadcast_to(mask, src.shape)]
    if any(array.strides[axis] < 0 for array in arrays for axis in axes if src.shape[axis] > 1):
        raise _TraceAbort("a reduction into `out` of an array that NumPy reads backwards")


def _check_runs(src: np.ndarray, mask: np.ndarray | None, out: np.ndarray | None, axes: tuple[int, ...]) -> None:
    """Check that the engine divides the elements of a sum into the runs that NumPy makes.

    A loop of NumPy takes a run of elements at once, and adds floats pairwise within it. Where the reduced axes
    are not one run in memory, or runs of True could go on from one row to the next, the iterator may copy
    elements into a buffer and make longer runs of them. Whether it does depends on the sizes. A maximum does
    not depend on the runs, only on the order.

    Args:
        src: The array.
        mask: The `where` mask, or None.
        out: The caller's `out`, or None.
        axes: The reduced axes.

    Raises:
        _TraceAbort: When the runs may differ.
    """
    long_axes = [axis for axis in range(src.ndim) if src.shape[axis] > 1]
    reduced = [axis for axis in axes if src.shape[axis] > 1]
    if not reduced or len(long_axes) == 1 or (len(reduced) == 1 and mask is None):
        return
    arrays = [src] if mask is None else [src, np.broadcast_to(mask, src.shape)]
    if all(array.flags.c_contiguous for array in arrays):
        return
    if all(array.flags.f_contiguous for array in arrays) and (out is None or out.flags.f_contiguous):
        return
    # One array in C order is enough for the axes to stay in that order.
    in_c_order = mask is not None and any(array.flags.c_contiguous for array in arrays)
    if not in_c_order or (len(reduced) > 1 and long_axes[-1] in reduced):
        raise _TraceAbort("a sum whose runs of elements depend on NumPy's buffer")


def _emit_checked_cast_to(
    tracer: _Tracer,
    src_ta: TracedArray,
    dst_dtype: np.dtype,
    out_ta: TracedArray | None = None,
) -> TracedArray:
    """Cast `src_ta` to `dst_dtype` (or into `out_ta`), rejecting complex narrowing."""
    _check_real_target(src_ta._val.dtype, dst_dtype)
    src = src_ta._as_view()
    src_t = _dtype_to_typenum(src._val.dtype)
    dst_t = _dtype_to_typenum(dst_dtype)
    if out_ta is not None:
        out_ta = out_ta._as_view()
        if src._buf_id == out_ta._buf_id and src_t == dst_t:
            return out_ta
        if src_t == dst_t and src._val.shape == out_ta._val.shape:
            src = src._materialize_if_overlapping(out_ta, allow_identical_view=True)
            tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (src._buf_id,),
                "out": out_ta._buf_id,
                "n": int(out_ta._val.nbytes),
            })
            return out_ta
        src = src._materialize_if_overlapping(out_ta, allow_identical_view=False)
        tracer.emit({
            "opcode": _replay.OP_CAST,
            "in_bufs": (src._buf_id,),
            "out": out_ta._buf_id,
            "in_typenums": (src_t,),
            "out_typenum": dst_t,
        })
        return out_ta
    if src_t == dst_t:
        return src
    res = _new_result(tracer, src._val.astype(dst_dtype, copy=True))
    tracer.emit({
        "opcode": _replay.OP_CAST,
        "in_bufs": (src._buf_id,),
        "out": res._buf_id,
        "in_typenums": (src_t,),
        "out_typenum": dst_t,
    })
    return res


def _dyn_int_to_scalar(tracer: _Tracer, expr: _TracedInt, target_typenum: int | None = None) -> _TracedScalar:
    """Materialize a traced affine integer into a typed scalar slot.

    Args:
        tracer: Active trace recorder.
        expr: Traced integer expression over `dyn_ints` slots.
        target_typenum: Optional NumPy typenum to cast to (defaults to `NPY_INT64`).

    Returns:
        A `_TracedScalar` backed by a fresh scalar slot populated via `OP_DYN_TO_SCALAR`.
    """
    tn = _replay.NPY_INT64 if target_typenum is None else int(target_typenum)
    sid = tracer.new_scalar()
    tracer.emit({
        "opcode": _replay.OP_DYN_TO_SCALAR,
        "out": sid,
        "out_typenum": tn,
        "idx_exprs": ((int(expr._const), tuple(expr._terms)),),
    })
    return _TracedScalar(_typenum_to_dtype(tn).type(expr._concrete()), tracer, sid)


def _index_operand(tracer: _Tracer, expr: _TracedInt, dtype: np.dtype) -> _TracedScalar:
    """Turn a traced integer into the operand NumPy makes of it beside an array.

    A Python integer takes the type of the array; NumPy's `int64` keeps its own.

    Args:
        tracer: Active trace recorder.
        expr: The traced integer.
        dtype: Type of the other operand, or of the array written to.

    Returns:
        A traced scalar of the resolved type.

    Raises:
        _LoopCaptureFailed: When the value may not fit the type, which NumPy reports.
    """
    if expr._np_scalar:
        return _dyn_int_to_scalar(tracer, expr)
    target = np.result_type(dtype, 0)
    if target not in _INDEX_TYPES:
        raise _LoopCaptureFailed(f"a Python integer beside {dtype}")
    return _dyn_int_to_scalar(tracer, expr, _dtype_to_typenum(target))


class _TracedGrid(FailClosed):
    """Result of `np.mgrid[...]`, which the program may only take apart into its two arrays."""

    def __init__(self, parts: tuple[TracedArray, TracedArray]) -> None:
        """Hold the two arrays.

        Args:
            parts: Row numbers and column numbers.
        """
        self._parts = parts

    def __iter__(self) -> Any:
        """Unpack the grid."""
        return iter(self._parts)

    def __getitem__(self, key: Any) -> TracedArray:
        """Return one of the two arrays."""
        if type(key) is not int:
            raise _TraceAbort("unsupported index of np.mgrid")
        return self._parts[key]


class _TracedMGrid(FailClosed):
    """Proxy for `np.mgrid[0:xn, 0:yn]` emitting `OP_MGRID_2D` for 2D integer grids."""

    def __init__(self, tracer: _Tracer) -> None:
        """Initialise the tracing `mgrid` proxy."""
        self._tracer = tracer

    def __getitem__(self, key: Any) -> Any:
        """Record a 2D integer `np.mgrid[s0:e0:d0, s1:e1:d1]`."""
        if self._tracer.current_mode() == "plain":
            return np.mgrid[_unwrap_plain(key)]
        if not isinstance(key, tuple) or len(key) != 2:
            raise _TraceAbort("only 2D np.mgrid is supported")
        s0, s1 = key
        if not isinstance(s0, slice) or not isinstance(s1, slice):
            raise _TraceAbort("np.mgrid requires slice arguments")
        for s in (s0, s1):
            for part in (s.start, s.stop, s.step):
                if part is None:
                    continue
                if isinstance(part, _TracedInt) or not isinstance(part, (int, np.integer)):
                    raise _TraceAbort("np.mgrid requires static integer slice bounds")
        real_x, real_y = np.mgrid[s0, s1]
        if real_x.size == 0:
            raise _TraceAbort("empty np.mgrid")
        if real_x.dtype != np.int64 or real_y.dtype != np.int64:
            raise _TraceAbort("np.mgrid requires int64 output")
        start0 = int(s0.start or 0)
        step0 = int(1 if s0.step is None else s0.step)
        start1 = int(s1.start or 0)
        step1 = int(1 if s1.step is None else s1.step)
        both = _new_base(self._tracer, real_x)
        rows, columns = both._typed_view(real_x), both._typed_view(real_y)
        self._tracer.emit({
            "opcode": _replay.OP_MGRID_2D,
            "subop": 0,
            "out": rows._buf_id,
            "n": start0,
            "m": step0,
        })
        self._tracer.emit({
            "opcode": _replay.OP_MGRID_2D,
            "subop": 1,
            "out": columns._buf_id,
            "n": start1,
            "m": step1,
        })
        return _TracedGrid((rows, columns))


def _scalar_or_array_return(
    tracer: _Tracer,
    res_ta: TracedArray,
    return_scalar: bool,
) -> TracedArray | _TracedScalar:
    """Return `res_ta` directly or wrap a 0-D buffer as `_TracedScalar`."""
    if not return_scalar:
        return res_ta
    sid = tracer.new_scalar()
    tracer.emit({
        "opcode": _replay.OP_BUF_TO_SCALAR,
        "in_bufs": (res_ta._buf_id,),
        "out": sid,
    })
    return _TracedScalar(res_ta._val.dtype.type(res_ta._val.item()), tracer, sid)


class _TracedFloat(RecordedNumber):
    """Python `float` that the program made from an array's data, such as `float(x.sum())`.

    Its sums, differences and products are IEEE operations, as NumPy's are.
    Beside an array it takes the array's type, as a Python number does. A
    division by it stops the trace, since Python raises where NumPy warns.
    """

    __array_priority__ = 1000.0

    def __init__(self, val: Any, tracer: _Tracer, scalar_id: int) -> None:
        """Create a traced Python float.

        Args:
            val: Value in the traced call.
            tracer: Active trace recorder.
            scalar_id: Tape scalar slot ID, of type `float64`.
        """
        self._val = float(val)
        self._tracer = tracer
        self._scalar_id = scalar_id

    def _state(self) -> tuple:
        """Name the slot, for the comparison of two iterations."""
        return (self._scalar_id,)

    def _as_scalar(self) -> _TracedScalar:
        """Return the same slot as a NumPy `float64`."""
        return _TracedScalar(np.float64(self._val), self._tracer, self._scalar_id)

    def _arith(self, ufunc: Any, other: Any, reverse: bool = False) -> Any:
        """Record an operation between two Python numbers, or leave it to a NumPy operand.

        Args:
            ufunc: NumPy's form of the operation.
            other: The other operand.
            reverse: True when `other` is on the left.

        Returns:
            A traced float, or `NotImplemented` for an operand that records the operation itself.
        """
        if self._tracer.current_mode() == "plain":
            left, right = self._val, _unwrap_plain(other)
            return ufunc(right, left).item() if reverse else ufunc(left, right).item()
        if type(other) in (int, float):
            operand: Any = np.float64(other)
        elif isinstance(other, _TracedFloat):
            operand = other._as_scalar()
        elif isinstance(other, RecordedValue):
            return NotImplemented
        else:
            raise _TraceAbort(f"arithmetic between float and {type(other).__name__}")
        operands = (operand, self._as_scalar()) if reverse else (self._as_scalar(), operand)
        res = operands[0 if isinstance(operands[0], _TracedScalar) else 1]._emit_scalar_ufunc(ufunc, operands)
        return _TracedFloat(res._val, self._tracer, res._scalar_id)

    def __add__(self, other: Any) -> Any:
        """Record `self + other`."""
        return self._arith(np.add, other)

    def __radd__(self, other: Any) -> Any:
        """Record `other + self`."""
        return self._arith(np.add, other, reverse=True)

    def __sub__(self, other: Any) -> Any:
        """Record `self - other`."""
        return self._arith(np.subtract, other)

    def __rsub__(self, other: Any) -> Any:
        """Record `other - self`."""
        return self._arith(np.subtract, other, reverse=True)

    def __mul__(self, other: Any) -> Any:
        """Record `self * other`."""
        return self._arith(np.multiply, other)

    def __rmul__(self, other: Any) -> Any:
        """Record `other * self`."""
        return self._arith(np.multiply, other, reverse=True)

    def __truediv__(self, other: Any) -> Any:
        """Record `self / other` for a divisor that is fixed and not zero."""
        if self._tracer.current_mode() == "plain":
            return self._val / _unwrap_plain(other)
        if isinstance(other, RecordedValue) and not isinstance(other, _TracedFloat):
            return NotImplemented
        if type(other) not in (int, float) or other == 0:
            raise _TraceAbort("division of a float by a value that may be zero")
        return self._arith(np.true_divide, other)

    def __rtruediv__(self, other: Any) -> Any:
        """Stop the trace: Python raises an error for a divisor of zero."""
        if self._tracer.current_mode() == "plain":
            return _unwrap_plain(other) / self._val
        raise _TraceAbort("division by a float that may be zero")

    def __neg__(self) -> Any:
        """Record `-self`."""
        if self._tracer.current_mode() == "plain":
            return -self._val
        res = self._as_scalar()._emit_scalar_ufunc(np.negative, (self._as_scalar(),))
        return _TracedFloat(res._val, self._tracer, res._scalar_id)

    def __pos__(self) -> Any:
        """Return the float itself."""
        return self

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Record a ufunc whose operands are this float and other scalars or arrays."""
        if self._tracer.current_mode() == "plain":
            return _plain_ufunc(ufunc, method, inputs, kwargs)
        for item in inputs:
            if isinstance(item, (TracedArray, _TracedMask, _TracedScalar)):
                return item.__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if any(isinstance(item, np.generic) and np.result_type(item.dtype, 1.0) != np.result_type(item.dtype, np.float64)
               for item in inputs):
            raise _TraceAbort("a Python float beside a scalar with less precision")
        # Beside other Python floats, or NumPy scalars of that precision, it counts as a float64.
        return self._as_scalar().__array_ufunc__(
            ufunc, method, *[i._as_scalar() if isinstance(i, _TracedFloat) else i for i in inputs], **kwargs)


def record_float(value: Any = 0.0) -> Any:
    """Recording form of `float(value)`.

    Args:
        value: The argument.

    Returns:
        A traced float for a `float64` scalar of the tape, or the plain float of a plain value.
    """
    if isinstance(value, _TracedFloat):
        return value
    if isinstance(value, RecordedValue):
        if value._tracer.current_mode() == "plain":
            return float(value._val)
        if isinstance(value, _TracedScalar) and value._val.dtype == np.float64:
            return _TracedFloat(value._val, value._tracer, value._scalar_id)
        raise _TraceAbort(f"float() of {type(value).__name__}")
    return float(value)


def record_int(value: Any = 0, *args: Any) -> Any:
    """Recording form of `int(value)`.

    Args:
        value: The argument.
        *args: The base, for a string.

    Returns:
        A traced integer for the result of `argmax` or an index, or the plain integer of a plain value.
    """
    if isinstance(value, _TracedInt) and value._tracer.current_mode() != "plain" and not args:
        return _TracedInt(value._concrete(), value._tracer, const=value._const, terms=value._terms)
    if isinstance(value, RecordedValue) and value._tracer.current_mode() == "plain":
        value = value._val
    return int(value, *args)


def record_bool(value: Any = False) -> Any:
    """Recording form of `bool(value)`, which is always a test of the data.

    Args:
        value: The argument.

    Returns:
        The plain result for a plain value.
    """
    if isinstance(value, RecordedValue) and value._tracer.current_mode() == "plain":
        value = value._val
    return bool(value)


def record_len(value: Any) -> Any:
    """Recording form of `len(value)`.

    Args:
        value: The argument.

    Returns:
        The length, traced when it depends on the data.
    """
    if isinstance(value, (TracedArray, _TracedMask)):
        return value.shape[0] if value.ndim else len(value._val)
    if isinstance(value, RecordedValue) and value._tracer.current_mode() == "plain":
        value = value._val
    return len(value)


def record_isinstance(value: Any, classinfo: Any) -> bool:
    """Recording form of `isinstance(value, classinfo)`.

    Args:
        value: The object to test.
        classinfo: A type or a tuple of types, which may be recording forms.

    Returns:
        The answer for the real object.

    Raises:
        _TraceAbort: When the traced call does not know the real type.
    """
    parts = classinfo if isinstance(classinfo, tuple) else (classinfo,)
    if any(isinstance(part, tuple) for part in parts):
        return any(record_isinstance(value, part) for part in parts)
    types = tuple(part.real if isinstance(part, RecordedType) else part for part in parts)
    if not all(isinstance(part, type) for part in types):
        raise _TraceAbort("isinstance with an unknown type")
    if isinstance(value, TracedArray):
        if value._tracer.root_buf(value._buf_id) in value._tracer.lazy_inputs:
            raise _TraceAbort("isinstance of a lazy array")
        return issubclass(np.ndarray, types)
    if isinstance(value, _TracedMask):
        return issubclass(np.ndarray, types)
    if isinstance(value, (_TracedScalar, _TracedFloat, _TracedInt)):
        return isinstance(value._val, types)
    if isinstance(value, FailClosed):
        raise _TraceAbort(f"isinstance of {type(value).__name__}")
    return isinstance(value, types)


class _TracedMask(RecordedValue):
    """Symbolic comparison mask `cond <= threshold` used in `dst[cond <= thr] = c`."""

    __array_priority__ = 1000.0

    def __init__(self, val: np.ndarray, tracer: _Tracer, cond_buf: int, op: str, threshold: float) -> None:
        """Initialise the traced mask.

        Args:
            val: Real boolean NumPy array.
            tracer: Active trace recorder.
            cond_buf: Source float64 buffer ID.
            op: Comparison operator string (currently `'le'`).
            threshold: Scalar comparison threshold.
        """
        self._val = val
        self._tracer = tracer
        self._cond_buf = cond_buf
        self._cond_writes = tracer.writes_to(cond_buf)
        self._op = op
        self._threshold = float(threshold)
        self._materialized: TracedArray | None = None

    def _state(self) -> tuple:
        """Name the comparison, for the comparison of two iterations."""
        done = self._materialized
        return (self._cond_buf, self._threshold.hex(), None if done is None else done._state(),
                self._cond_writes == self._tracer.writes_to(self._cond_buf))

    def _check_current(self) -> None:
        """Check that the compared array still holds what it held at the comparison."""
        if self._cond_writes != self._tracer.writes_to(self._cond_buf):
            raise _TraceAbort("a comparison used after its array was changed")

    @property
    def shape(self) -> tuple[int, ...]:
        """Return concrete mask shape."""
        return self._val.shape

    @property
    def ndim(self) -> int:
        """Return concrete mask rank."""
        return self._val.ndim

    @property
    def size(self) -> int:
        """Return concrete mask element count."""
        return self._val.size

    @property
    def dtype(self) -> np.dtype:
        """Return concrete bool dtype."""
        return self._val.dtype

    def _materialize(self) -> TracedArray:
        """Materialize this symbolic mask into a boolean `TracedArray`."""
        if self._materialized is not None:
            return self._materialized
        self._check_current()
        out_val = self._val
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        in_t = _dtype_to_typenum(np.dtype(np.float64))
        loop_in0, loop_in1, loop_out = _resolve_ufunc_types(np.less_equal, (in_t, in_t))
        self._tracer.emit({
            "opcode": _replay.OP_UFUNC_BINARY,
            "ufunc": np.less_equal,
            "in_bufs": (self._cond_buf, -1),
            "out": out_buf,
            "c1v": _cast_scalar(self._threshold, loop_in1),
            "c1_typenum": loop_in1,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": loop_out,
        })
        self._materialized = TracedArray(out_val, self._tracer, out_buf)
        return self._materialized

    def _operand(self) -> Any:
        """Return the mask as an operand: a recording array, or the real one in plain mode."""
        return self._val if self._tracer.current_mode() == "plain" else self._materialize()

    def __getitem__(self, key: Any) -> Any:
        """Record `mask[key]` on the boolean array."""
        return self._operand()[_unwrap_plain(key) if self._tracer.current_mode() == "plain" else key]

    def __invert__(self) -> TracedArray:
        """Record `~mask`."""
        return ~self._operand()

    def __and__(self, other: Any) -> TracedArray:
        """Record `mask & other`."""
        return self._operand() & other

    def __rand__(self, other: Any) -> TracedArray:
        """Record `other & mask`."""
        return self._operand().__rand__(other)

    def __or__(self, other: Any) -> TracedArray:
        """Record `mask | other`."""
        return self._operand() | other

    def __ror__(self, other: Any) -> TracedArray:
        """Record `other | mask`."""
        return self._operand().__ror__(other)

    def __xor__(self, other: Any) -> TracedArray:
        """Record `mask ^ other`."""
        return self._operand() ^ other

    def __rxor__(self, other: Any) -> TracedArray:
        """Record `other ^ mask`."""
        return self._operand().__rxor__(other)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Delegate ufuncs on a symbolic mask to its materialized boolean array."""
        if self._tracer.current_mode() == "plain":
            return _plain_ufunc(ufunc, method, inputs, kwargs)
        mat_inputs = [x._materialize() if isinstance(x, _TracedMask) else x for x in inputs]
        return self._materialize().__array_ufunc__(ufunc, method, *mat_inputs, **kwargs)

    def __array_function__(self, func: Any, types_tuple: Any, args: tuple, kwargs: dict) -> Any:
        """Delegate NumPy array functions to `_dispatch_traced_np_func`."""
        return _dispatch_traced_np_func(self._tracer, func, args, kwargs)


def _check_keepdims(keepdims: Any) -> None:
    """Stop the trace for a `keepdims` that NumPy may refuse, such as `None` or `np.True_`.

    Args:
        keepdims: What the function passed.

    Raises:
        _TraceAbort: When it is neither a Python boolean nor an integer.
    """
    if type(keepdims) not in (bool, int):
        raise _TraceAbort("keepdims that is not a boolean")


def _record_masked_update(target: TracedArray, mask: TracedArray, ufunc: Any, other: Any) -> bool:
    """Record `target[mask] op= scalar` as one instruction.

    Args:
        target: The array written to. Its real values are changed too.
        mask: The boolean array.
        ufunc: The binary ufunc of the operator.
        other: The scalar operand.

    Returns:
        False when the operation cannot be one instruction; nothing is recorded then.
    """
    tracer = target._tracer
    traced = isinstance(other, (_TracedScalar, _TracedFloat))
    if mask._val.shape != target._val.shape or not (traced or _is_plain_scalar(other)):
        return False
    if mask._buf_id != target._buf_id and tracer.root_buf(mask._buf_id) == tracer.root_buf(target._buf_id):
        # NumPy may read an element of the mask that it has just written.
        return False
    dst_dtype = target._val.dtype
    dst_t = _dtype_to_typenum(dst_dtype)
    loop_in0, loop_in1, loop_out = _resolve_ufunc_types(ufunc, (dst_t, _scalar_typenum(dst_dtype, other)))
    if loop_in0 != dst_t or loop_out != dst_t:
        return False
    _ufunc_loop_index(ufunc, (loop_in0, loop_in1), loop_out)
    tracer.check_writable(target._buf_id)
    target._val[mask._val] = ufunc(target._val[mask._val], _unwrap_plain(other))
    op_dict: dict[str, Any] = {
        "opcode": _replay.OP_MASK_ASSIGN,
        "subop": _replay.MASK_UFUNC,
        "ufunc": ufunc,
        "in_bufs": (mask._buf_id,),
        "out": target._buf_id,
        "in_typenums": (loop_in0, loop_in1),
        "out_typenum": loop_out,
    }
    if traced:
        op_dict["in_scalar0"] = other._scalar_id
    else:
        op_dict["in_scalar0"] = -1
        op_dict["c0v"] = _cast_scalar(other, loop_in1)
        op_dict["c0_typenum"] = loop_in1
    tracer.emit(op_dict)
    return True


class _TracedMaskedSlice(RecordedValue):
    """Selection `arr[mask]` that the tape cannot hold as an array of its own.

    It can only be assigned back: `a[m] = b[m]`, or the last step of `a[m] += s`,
    for which the operation waits in `_pending`.
    """

    __array_priority__ = 1000.0

    def __init__(self, val: np.ndarray, target: TracedArray, mask: TracedArray) -> None:
        """Initialise the masked slice proxy.

        Args:
            val: Real 1D NumPy array produced by `target._val[mask._val]`.
            target: Target `TracedArray` being indexed.
            mask: Boolean `TracedArray` mask.
        """
        self._val = val
        self._tracer = target._tracer
        self._target = target
        self._mask = mask
        self._writes = (self._tracer.writes_to(target._buf_id), self._tracer.writes_to(mask._buf_id))
        self._pending: tuple[Any, Any] | None = None
        # Whether the operation is on the tape.
        self._stored = False

    def _state(self) -> tuple:
        """Name the selection, for the comparison of two iterations."""
        return (self._target._state(), self._mask._state(), self._pending is None, self._is_current())

    def _is_current(self) -> bool:
        """Say whether the array and the mask are unchanged since the selection."""
        return self._writes == (self._tracer.writes_to(self._target._buf_id),
                                self._tracer.writes_to(self._mask._buf_id))

    def _masked_inplace(self, ufunc: Any, other: Any) -> _TracedMaskedSlice:
        """Remember `selection op= scalar` until the selection is assigned back.

        Args:
            ufunc: Binary NumPy ufunc.
            other: Scalar operand.

        Returns:
            `self`.
        """
        if self._tracer.current_mode() == "plain":
            ufunc(self._val, _unwrap_plain(other), out=self._val)
            return self
        if self._pending is not None:
            raise _TraceAbort("two operations on a masked selection")
        # On a copy, for the errors and warnings only: the selection may never be assigned back.
        ufunc(self._val, _unwrap_plain(other), out=self._val.copy())
        self._pending = (ufunc, other)
        self._tracer.masked_slices.append(self)
        return self

    def check_stored(self) -> None:
        """Stop the trace if the changed selection was dropped.

        The tape would do nothing, and NumPy may warn or raise for the data of a later call.

        Raises:
            _TraceAbort: When the operation waits for an assignment that never came.
        """
        if not self._stored:
            raise _TraceAbort("an operation on a masked selection that is not assigned back")

    def __iadd__(self, other: Any) -> _TracedMaskedSlice:
        """Record `arr[mask] += scalar`."""
        return self._masked_inplace(np.add, other)

    def __isub__(self, other: Any) -> _TracedMaskedSlice:
        """Record `arr[mask] -= scalar`."""
        return self._masked_inplace(np.subtract, other)

    def __imul__(self, other: Any) -> _TracedMaskedSlice:
        """Record `arr[mask] *= scalar`."""
        return self._masked_inplace(np.multiply, other)

    def __itruediv__(self, other: Any) -> _TracedMaskedSlice:
        """Record `arr[mask] /= scalar`."""
        return self._masked_inplace(np.true_divide, other)


class _TracedDynRowView(RecordedValue):
    """Row `arr[i]` of an `(M, 1)` array, which can be changed by a constant."""

    def __init__(self, val: np.ndarray, tracer: _Tracer, parent_buf: int, dyn_idx: int, n_rows: int) -> None:
        """Initialise the single-row dynamic view.

        Args:
            val: Real NumPy view `parent[idx]`.
            tracer: Active trace recorder.
            parent_buf: Backing buffer ID.
            dyn_idx: Symbolic dynamic row index.
            n_rows: Number of rows in the parent array (for negative/bounds normalization).
        """
        self._val = val
        self._tracer = tracer
        self._parent_buf = parent_buf
        self._dyn_idx = dyn_idx
        self._n_rows = n_rows

    def _state(self) -> tuple:
        """Name the row, for the comparison of two iterations."""
        return (self._parent_buf, self._dyn_idx)

    def _add(self, change: float) -> _TracedDynRowView:
        """Record the addition of a constant to the row as `OP_SET_ELEM` (`SET_ADD`).

        Args:
            change: The constant.

        Returns:
            `self`.
        """
        self._tracer.check_writable(self._parent_buf)
        self._val += change
        self._tracer.emit({
            "opcode": _replay.OP_SET_ELEM,
            "subop": _replay.SET_ADD,
            "out": self._parent_buf,
            "dyn_idx": self._dyn_idx,
            "n": self._n_rows,
            "k": 1,
            "m": 0,
            "c0": change,
        })
        return self

    def __isub__(self, other: Any) -> Any:
        """Record `arr[dyn_idx] -= c`."""
        if self._tracer.current_mode() == "plain":
            self._val -= _unwrap_plain(other)
            return self
        if not _is_plain_number(other):
            raise _TraceAbort("unsupported in-place sub on dynamic row view")
        return self._add(-float(other))

    def __iadd__(self, other: Any) -> Any:
        """Record `arr[dyn_idx] += c`."""
        if self._tracer.current_mode() == "plain":
            self._val += _unwrap_plain(other)
            return self
        if not _is_plain_number(other):
            raise _TraceAbort("unsupported in-place add on dynamic row view")
        return self._add(float(other))


def _is_index(part: Any) -> bool:
    """Say whether one part of a key selects a single position.

    Args:
        part: A part of an index key.

    Returns:
        True for an integer, plain or traced, but not for a boolean.
    """
    return isinstance(part, (int, np.integer, _TracedInt)) and not isinstance(part, bool)


def _is_basic_part(part: Any) -> bool:
    """Say whether one part of a key selects a view and not a copy.

    Args:
        part: A part of an index key.

    Returns:
        True for an integer, a slice, an ellipsis and a new axis.
    """
    return part is None or part is Ellipsis or isinstance(part, slice) or _is_index(part)


def _is_fixed_key(key: Any) -> bool:
    """Say whether a key names the same elements on every call.

    Args:
        key: A basic index key.

    Returns:
        False when a part of it is, or holds, a recording object, whose value belongs to this call only.
    """
    if isinstance(key, tuple):
        return all(_is_fixed_key(part) for part in key)
    if isinstance(key, slice):
        return all(_is_fixed_key(bound) for bound in (key.start, key.stop, key.step))
    return key is None or key is Ellipsis or (_is_index(key) and not isinstance(key, _TracedInt))


def _operand_type(operand: Any, dtype: np.dtype) -> tuple[str, Any, int]:
    """Classify one operand of an elementwise instruction.

    Args:
        operand: An array, a traced scalar or a plain scalar.
        dtype: Type of the array it stands beside.

    Returns:
        `(kind, operand, typenum)`, where kind is `array`, `slot` or `const`.
    """
    if isinstance(operand, TracedArray):
        return "array", operand, _dtype_to_typenum(operand._val.dtype)
    kind = "slot" if isinstance(operand, (_TracedScalar, _TracedFloat)) else "const"
    return kind, operand, _scalar_typenum(dtype, operand)


def _check_truth_operand(operand: Any, loop_type: int) -> None:
    """Stop the trace if NumPy takes the truth value of a number before it converts the number.

    `np.logical_and(x, 1e-46)` is about whether the number is zero, and it is not, but as a `float32` it is.

    Args:
        operand: An operand of `np.logical_and`, `np.logical_or` or `np.logical_xor`.
        loop_type: Typenum of the loop's input.

    Raises:
        _TraceAbort: When the conversion may change a number to zero.
    """
    if isinstance(operand, TracedArray):
        return
    value = _unwrap_plain(operand)
    if isinstance(value, (float, complex, np.inexact)) and np.asarray(value).dtype != _typenum_to_dtype(loop_type):
        raise _TraceAbort("the truth value of a number that is converted first")


def _scalar_typenum(dtype: np.dtype, value: Any) -> int:
    """Find the type a scalar operand has beside an array or a scalar.

    Args:
        dtype: Type of the other operand.
        value: A traced or plain scalar.

    Returns:
        Its typenum: a Python number takes the other operand's type where it can.
    """
    if isinstance(value, _TracedFloat):
        return _resolve_scalar_typenum(dtype, 1.0)
    if isinstance(value, _TracedScalar):
        return _dtype_to_typenum(value._val.dtype)
    if _is_plain_scalar(value):
        return _resolve_scalar_typenum(dtype, value)
    raise _TraceAbort(f"unsupported scalar operand {type(value).__name__}")


class _TracedScalar(RecordedNumber):
    """Dual-execution wrapper for a NumPy scalar (e.g., `np.float64`)."""

    __array_priority__ = 1000.0

    def __init__(self, val: Any, tracer: _Tracer, scalar_id: int) -> None:
        """Initialise a traced scalar.

        Args:
            val: Real NumPy scalar value.
            tracer: Active trace recorder.
            scalar_id: Tape scalar slot ID.
        """
        self._val = val if isinstance(val, np.generic) else np.asarray(val)[()]
        self._tracer = tracer
        self._scalar_id = scalar_id

    def _state(self) -> tuple:
        """Name the slot, for the comparison of two iterations."""
        return (self._scalar_id, self._val.dtype.str)

    @property
    def dtype(self) -> np.dtype:
        """Return the scalar's type."""
        return self._val.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of a scalar, `()`."""
        return ()

    @property
    def ndim(self) -> int:
        """Return the rank of a scalar, 0."""
        return 0

    def item(self) -> Any:
        """Record `x.item()`, which is `float(x)` for a `float64`."""
        return record_float(self) if self._val.dtype == np.float64 else self._val.item(*self._plain_only())

    def _plain_only(self) -> tuple[()]:
        """Stop the trace unless the loop runs on real values; return no arguments."""
        if self._tracer.current_mode() != "plain":
            raise _TraceAbort(f"item() of a {self._val.dtype} scalar")
        return ()

    def _compare(self, ufunc: Any, other: Any) -> Any:
        """Record a comparison, or compare real values in plain mode.

        Args:
            ufunc: NumPy's comparison.
            other: The right operand.

        Returns:
            A traced boolean scalar or array.
        """
        if self._tracer.current_mode() == "plain":
            return ufunc(self._val, _unwrap_plain(other))
        if isinstance(other, _TracedMask):
            other = other._materialize()
        if isinstance(other, TracedArray):
            return other._elementwise(ufunc, self, reverse=True)
        if isinstance(other, _TracedInt):
            other = _index_operand(self._tracer, other, self._val.dtype)
        if isinstance(other, (_TracedScalar, _TracedFloat)) or _is_plain_scalar(other):
            _check_scalar_operator(ufunc, (self, other))
            return self._emit_scalar_ufunc(ufunc, (self, other))
        raise _TraceAbort(f"comparison of a scalar with {type(other).__name__}")

    def __lt__(self, other: Any) -> Any:
        """Record scalar `<`."""
        return self._compare(np.less, other)

    def __le__(self, other: Any) -> Any:
        """Record scalar `<=`."""
        return self._compare(np.less_equal, other)

    def __gt__(self, other: Any) -> Any:
        """Record scalar `>`."""
        return self._compare(np.greater, other)

    def __ge__(self, other: Any) -> Any:
        """Record scalar `>=`."""
        return self._compare(np.greater_equal, other)

    def __eq__(self, other: Any) -> Any:
        """Record scalar `==`."""
        return self._compare(np.equal, other)

    def __ne__(self, other: Any) -> Any:
        """Record scalar `!=`."""
        return self._compare(np.not_equal, other)

    def _emit_scalar_ufunc(self, ufunc: Any, operands: tuple[Any, ...]) -> _TracedScalar:
        """Record a typed ufunc call over scalar operands and return a scalar slot.

        Args:
            ufunc: NumPy ufunc object.
            operands: Scalar operands (`_TracedScalar` or Python/NumPy numbers).

        Returns:
            New `_TracedScalar` holding the dual-executed result.
        """
        # A `_TracedFloat` enters as a Python float, which takes the type of the NumPy operand.
        vals = [op._val if isinstance(op, (_TracedScalar, _TracedFloat)) else op for op in operands]
        out_val = ufunc(*vals)
        if isinstance(out_val, np.ndarray) and out_val.ndim != 0:
            raise _TraceAbort("scalar ufunc produced an array")
        if not isinstance(out_val, np.generic):
            out_val = np.asarray(out_val)[()]
        actual_ordered: list[int] = []
        base = next((q._val.dtype for q in operands if isinstance(q, _TracedScalar)), np.dtype(np.float64))
        for op in operands:
            actual_ordered.append(_scalar_typenum(base, op))
        loop_types = _resolve_ufunc_types(ufunc, tuple(actual_ordered))
        loop_out = loop_types[-1]
        if loop_out != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort(f"scalar ufunc output dtype mismatch for {ufunc.__name__}")
        out_sid = self._tracer.new_scalar()
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_UFUNC_SCALAR,
            "ufunc": ufunc,
            "subop": len(operands),
            "out": out_sid,
            "in_typenums": tuple(loop_types[:-1]),
            "out_typenum": loop_out,
        }
        for pos, operand in enumerate(operands):
            if isinstance(operand, (_TracedScalar, _TracedFloat)):
                op_dict[f"in_scalar{pos}"] = operand._scalar_id
            else:
                op_dict[f"c{pos}v"] = _cast_scalar(operand, loop_types[pos])
                op_dict[f"c{pos}_typenum"] = loop_types[pos]
        _ufunc_loop_index(ufunc, tuple(loop_types[:-1]), loop_out)
        self._tracer.emit(op_dict)
        return _TracedScalar(out_val, self._tracer, out_sid)

    def _binop_ufunc(self, ufunc: Any, other: Any, py_op: Any, reverse: bool = False) -> Any:
        """Record a binary ufunc between this scalar and another scalar or array.

        Args:
            ufunc: NumPy binary ufunc.
            other: Right (or left when `reverse=True`) operand.
            py_op: Python operator for plain mode.
            reverse: True when `other` is on the left.

        Returns:
            `_TracedScalar` or `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            left, right = self._val, _unwrap_plain(other)
            if reverse:
                left, right = right, left
            return py_op(left, right)
        if isinstance(other, _TracedMask):
            other = other._materialize()
        if isinstance(other, TracedArray):
            return other._binary_ufunc(ufunc, self, reverse=not reverse)
        if isinstance(other, _TracedInt):
            other = _index_operand(self._tracer, other, self._val.dtype)
        if isinstance(other, (_TracedScalar, _TracedFloat)) or _is_plain_scalar(other):
            operands = (other, self) if reverse else (self, other)
            if ufunc is np.power and all(_is_float64_beside_float64(operand) for operand in operands):
                # `**` of two `float64` numbers calls the C library, as the loop of `np.float_power` does. The
                # loop of `np.power` takes another way for some exponents and on some processors.
                return self._emit_scalar_ufunc(np.float_power, operands)
            _check_scalar_operator(ufunc, operands)
            return self._emit_scalar_ufunc(ufunc, operands)
        raise _TraceAbort(f"unsupported scalar operand {type(other)}")

    def __neg__(self) -> _TracedScalar:
        """Record unary negation, or negate concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return -self._val
        _check_scalar_operator(np.negative, (self,))
        return self._emit_scalar_ufunc(np.negative, (self,))

    def __pos__(self) -> _TracedScalar:
        """Record unary `+x`."""
        if self._tracer.current_mode() == "plain":
            return +self._val
        return self._emit_scalar_ufunc(np.positive, (self,))

    def __abs__(self) -> _TracedScalar:
        """Record `abs(self)`."""
        if self._tracer.current_mode() == "plain":
            return abs(self._val)
        _check_scalar_operator(np.absolute, (self,))
        return self._emit_scalar_ufunc(np.absolute, (self,))

    def __invert__(self) -> _TracedScalar:
        """Record `~self`."""
        if self._tracer.current_mode() == "plain":
            return ~self._val
        return self._emit_scalar_ufunc(np.invert, (self,))

    def __add__(self, other: Any) -> Any:
        """Record scalar addition."""
        return self._binop_ufunc(np.add, other, operator.add)

    def __radd__(self, other: Any) -> Any:
        """Record reflected scalar addition."""
        return self._binop_ufunc(np.add, other, operator.add, reverse=True)

    def __sub__(self, other: Any) -> Any:
        """Record scalar subtraction."""
        return self._binop_ufunc(np.subtract, other, operator.sub)

    def __rsub__(self, other: Any) -> Any:
        """Record reflected scalar subtraction."""
        return self._binop_ufunc(np.subtract, other, operator.sub, reverse=True)

    def __mul__(self, other: Any) -> Any:
        """Record scalar multiplication."""
        return self._binop_ufunc(np.multiply, other, operator.mul)

    def __rmul__(self, other: Any) -> Any:
        """Record reflected scalar multiplication."""
        return self._binop_ufunc(np.multiply, other, operator.mul, reverse=True)

    def __truediv__(self, other: Any) -> Any:
        """Record scalar division."""
        return self._binop_ufunc(np.true_divide, other, operator.truediv)

    def __rtruediv__(self, other: Any) -> Any:
        """Record reflected scalar division."""
        return self._binop_ufunc(np.true_divide, other, operator.truediv, reverse=True)

    def __floordiv__(self, other: Any) -> Any:
        """Record scalar floor division."""
        return self._binop_ufunc(np.floor_divide, other, operator.floordiv)

    def __rfloordiv__(self, other: Any) -> Any:
        """Record reflected scalar floor division."""
        return self._binop_ufunc(np.floor_divide, other, operator.floordiv, reverse=True)

    def __mod__(self, other: Any) -> Any:
        """Record scalar remainder."""
        return self._binop_ufunc(np.remainder, other, operator.mod)

    def __rmod__(self, other: Any) -> Any:
        """Record reflected scalar remainder."""
        return self._binop_ufunc(np.remainder, other, operator.mod, reverse=True)

    def __pow__(self, other: Any) -> Any:
        """Record scalar power."""
        return self._binop_ufunc(np.power, other, operator.pow)

    def __rpow__(self, other: Any) -> Any:
        """Record reflected scalar power."""
        return self._binop_ufunc(np.power, other, operator.pow, reverse=True)

    def __and__(self, other: Any) -> Any:
        """Record scalar bitwise `&`."""
        return self._binop_ufunc(np.bitwise_and, other, operator.and_)

    def __rand__(self, other: Any) -> Any:
        """Record reflected scalar bitwise `&`."""
        return self._binop_ufunc(np.bitwise_and, other, operator.and_, reverse=True)

    def __or__(self, other: Any) -> Any:
        """Record scalar bitwise `|`."""
        return self._binop_ufunc(np.bitwise_or, other, operator.or_)

    def __ror__(self, other: Any) -> Any:
        """Record reflected scalar bitwise `|`."""
        return self._binop_ufunc(np.bitwise_or, other, operator.or_, reverse=True)

    def __xor__(self, other: Any) -> Any:
        """Record scalar bitwise `^`."""
        return self._binop_ufunc(np.bitwise_xor, other, operator.xor)

    def __rxor__(self, other: Any) -> Any:
        """Record reflected scalar bitwise `^`."""
        return self._binop_ufunc(np.bitwise_xor, other, operator.xor, reverse=True)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Intercept NumPy ufuncs applied to a `_TracedScalar`."""
        if self._tracer.current_mode() == "plain":
            return _plain_ufunc(ufunc, method, inputs, kwargs)
        if method != "__call__":
            raise _TraceAbort(f"unsupported scalar ufunc method {ufunc}.{method}")
        mat_inputs = [item._materialize() if isinstance(item, _TracedMask) else item for item in inputs]
        for item in mat_inputs:
            if isinstance(item, TracedArray):
                return item.__array_ufunc__(ufunc, method, *mat_inputs, **kwargs)
        if kwargs:
            raise _TraceAbort(f"unsupported scalar ufunc kwargs {kwargs}")
        if len(mat_inputs) == 1 and ufunc in SUPPORTED_UNARY_UFUNCS:
            return self._emit_scalar_ufunc(ufunc, tuple(mat_inputs))
        if len(mat_inputs) == 2 and ufunc in SUPPORTED_BINARY_UFUNCS:
            if isinstance(mat_inputs[0], np.generic):
                # `np.float64(2) * x` arrives here as `np.multiply(np.float64(2), x)` does.
                _check_scalar_operator(ufunc, tuple(mat_inputs))
            return self._emit_scalar_ufunc(ufunc, tuple(mat_inputs))
        raise _TraceAbort(f"unsupported scalar ufunc {ufunc}")


class TracedArray(RecordedValue):
    """Dual-execution proxy holding a real `np.ndarray` and its tape `buf_id`."""

    __array_priority__ = 1000.0

    def __init__(
        self,
        val: np.ndarray,
        tracer: _Tracer,
        buf_id: int,
        transposed: bool = False,
        gather_meta: tuple[int, int, int, int] | None = None,
        view: bool = False,
        len_dyn_idx: int = -1,
        mask_slice: tuple[TracedArray, TracedArray] | None = None,
    ) -> None:
        """Initialise a traced array.

        Args:
            val: Real NumPy array value.
            tracer: Active trace recorder.
            buf_id: Backing buffer slot ID in `tracer.bufs`.
            transposed: True when this view represents `buf.T` on a 2D array.
            gather_meta: Optional `(src_buf, idx_buf, n_rows, n_cols)` if
                produced by `src[np.arange(n), idx]`, enabling scatter-add fusion.
            view: True when backed by a `BUF_VIEW` slot.
            len_dyn_idx: Dynamic active length slot for 1D dynamic buffers, or -1.
            mask_slice: Optional `(target, mask)` when created by `target[mask]`, so
                that `a[m] += s` and `a[m] = b[m]` can be recorded as one instruction.
        """
        self._val = val
        self._tracer = tracer
        self._buf_id = buf_id
        self._transposed = transposed
        self._gather_meta = gather_meta
        self._mask_slice = mask_slice
        self._view = view or (tracer.bufs[buf_id].kind == _replay.BUF_VIEW)
        self._len_dyn_idx = int(len_dyn_idx) if len_dyn_idx >= 0 else int(tracer.bufs[buf_id].len_dyn_idx)
        # For a selection that may be assigned back: how often its sources had been written
        # when it was made, how often it has been written itself, and by which operation.
        self._source_writes = self._count_source_writes()
        self._own_writes = tracer.writes_to(buf_id)
        self._update: tuple[Any, Any] | None = None
        self._compress_len_cache: tuple[int, int, int] | None = None

    def _static(self) -> np.ndarray:
        """Return the real array, whose shape a new array of the same shape may take.

        Raises:
            _TraceAbort: When the shape depends on the data.
        """
        if self._len_dyn_idx >= 0:
            raise _TraceAbort("an array as long as a selection")
        return self._val

    def _count_source_writes(self) -> tuple[int, ...]:
        """Count the writes to the arrays that a selection was taken from."""
        if self._mask_slice is not None:
            sources = tuple(part._buf_id for part in self._mask_slice)
        elif self._gather_meta is not None:
            sources = self._gather_meta[:2]
        else:
            return ()
        return tuple(self._tracer.writes_to(buf_id) for buf_id in sources)

    def _selection_update(self) -> tuple[bool, tuple[Any, Any] | None]:
        """Say what has happened to a selection since it was made.

        Returns:
            `(usable, update)`. `usable` is False when a source changed, or when
            the selection changed by more than one operation with a scalar.
            `update` is that operation as `(ufunc, scalar)`, or None.
        """
        writes = self._tracer.writes_to(self._buf_id) - self._own_writes
        usable = (self._source_writes == self._count_source_writes()
                  and writes == (0 if self._update is None else 1))
        return usable, self._update

    def _state(self) -> tuple:
        """Name the buffer and what is known about it, for the comparison of two iterations."""
        selection = None
        if self._mask_slice is not None or self._gather_meta is not None:
            usable, update = self._selection_update()
            selection = (usable, update is None)
        return (self._buf_id, self._transposed, self._len_dyn_idx, selection)

    @property
    def _capacity(self) -> int:
        """Return the backing static capacity for 1D dynamic buffers, or `self._val.size`."""
        b = self._tracer.bufs[self._buf_id]
        if b.len_dyn_idx >= 0 and len(b.shape) == 1:
            return int(b.shape[0])
        return int(self._val.size)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape, which holds a traced length when it depends on the data."""
        if self._len_dyn_idx >= 0 and self._tracer.current_mode() != "plain":
            return (_TracedLen(len(self._val), self._tracer, self._len_dyn_idx),)
        return self._val.shape

    @shape.setter
    def shape(self, new_shape: Any) -> None:
        """Handle in-place `arr.shape = new_shape` via a zero-copy `BUF_VIEW`."""
        if self._tracer.current_mode() == "plain":
            self._val.shape = new_shape
            return
        if self._transposed or self._len_dyn_idx >= 0 or not self._val.flags.c_contiguous:
            raise _TraceAbort("in-place shape assignment requires contiguous static array")
        if self._tracer.bufs[self._tracer.root_buf(self._buf_id)].kind == _replay.BUF_INPUT:
            raise _TraceAbort("in-place shape assignment to an argument")
        if np.lib.NumpyVersion(np.__version__) >= _SHAPE_WARNING_VERSION:
            raise _TraceAbort("in-place shape assignment, of which NumPy warns")
        self._tracer.reshaped_roots.add(self._tracer.root_buf(self._buf_id))
        self._val = self._val.reshape(new_shape)
        bid = self._tracer.new_view(self._buf_id, self._val, self._val, 0)
        self._buf_id = bid
        self._view = True
        self._transposed = False

    def __iter__(self) -> Any:
        """Allow static unpacking along axis 0 for small arrays (e.g. `mgrid`)."""
        if self._tracer.current_mode() == "plain":
            return iter(self._val)
        if self._val.ndim < 1 or self._val.shape[0] > 8 or self._len_dyn_idx >= 0:
            raise _TraceAbort("iteration over TracedArray unsupported")
        return (self[i] for i in range(int(self._val.shape[0])))

    @property
    def ndim(self) -> int:
        """Return concrete rank."""
        return self._val.ndim

    @property
    def size(self) -> int:
        """Return the element count, traced when it depends on the data."""
        return self.shape[0] if self._len_dyn_idx >= 0 else self._val.size

    @property
    def dtype(self) -> np.dtype:
        """Return concrete dtype."""
        return self._val.dtype

    @property
    def T(self) -> TracedArray:
        """Return a zero-copy transpose view for 2D arrays (or plain value in plain mode)."""
        if self._tracer.current_mode() == "plain":
            return self._val.T
        if self._val.ndim != 2:
            raise _TraceAbort("transpose only supported on 2D arrays")
        if self._transposed:
            # Back in the order of the first array, but still a view of it.
            src = self._as_view()
            return src._typed_view(src._val.T)
        return TracedArray(self._val.T, self._tracer, self._buf_id, transposed=not self._transposed)

    def _as_view(self) -> TracedArray:
        """Convert a lazy 2D `.T` flag into an explicit `BUF_VIEW` `TracedArray`.

        Returns:
            `self` if not transposed, otherwise a `BUF_VIEW` over `self._buf_id`.
        """
        if not self._transposed:
            return self
        bid = self._tracer.new_view(self._buf_id, self._val, self._val, 0)
        return TracedArray(self._val, self._tracer, bid, view=True)

    @property
    def real(self) -> TracedArray:
        """Return the real part of a complex array as a view, and a real array itself."""
        if self._tracer.current_mode() == "plain":
            return self._val.real
        if not np.issubdtype(self._val.dtype, np.complexfloating):
            return self
        src = self._as_view()
        if isinstance(src._val, np.generic) and np.issubdtype(src._val.dtype, np.complexfloating):
            comp_dt = np.dtype(np.float32 if src._val.dtype == np.dtype(np.complex64) else np.float64)
            arr_val = np.asarray(src._val.real, dtype=comp_dt)
            bid = src._tracer.new_view(src._buf_id, np.asarray(src._val), arr_val, 0)
            return TracedArray(arr_val, src._tracer, bid, view=True)
        return src._typed_view(src._val.real)

    @property
    def imag(self) -> TracedArray:
        """Return the imaginary part of a complex array as a view."""
        if self._tracer.current_mode() == "plain":
            return self._val.imag
        src = self._as_view()
        if np.issubdtype(src._val.dtype, np.complexfloating):
            if isinstance(src._val, np.generic):
                comp_dt = np.dtype(np.float32 if src._val.dtype == np.dtype(np.complex64) else np.float64)
                arr_val = np.asarray(src._val.imag, dtype=comp_dt)
                bid = src._tracer.new_view(src._buf_id, np.asarray(src._val), arr_val, int(comp_dt.itemsize))
                return TracedArray(arr_val, src._tracer, bid, view=True)
            return src._typed_view(src._val.imag)
        raise _TraceAbort("imag of a real array is read-only")

    def _copy_contiguous(self) -> TracedArray:
        """Materialize a contiguous scratch copy of this array."""
        src = self._as_view()
        _dtype_to_typenum(src._val.dtype)
        out_val = src._val.copy(order="C")
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        if src._view or not src._val.flags.c_contiguous:
            src._tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (src._buf_id,),
                "out": out_buf,
            })
        else:
            src._tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (src._buf_id,),
                "out": out_buf,
                "n": out_val.nbytes,
            })
        return TracedArray(out_val, src._tracer, out_buf)

    def _copy_keep_order(self) -> TracedArray:
        """Record a copy in the array's own memory order, as `np.copy` and `astype` make it."""
        src = self._as_view()
        copied = np.copy(src._val)
        if copied.strides == src._val.copy(order="C").strides:
            return src._copy_contiguous()
        res = _new_result(src._tracer, copied)
        src._tracer.emit({"opcode": _replay.OP_COPY, "in_bufs": (src._buf_id,), "out": res._buf_id})
        return res

    def copy(self) -> TracedArray:
        """Record `arr.copy()` into a fresh contiguous scratch buffer."""
        if self._tracer.current_mode() == "plain":
            return self._val.copy()
        return self._copy_contiguous()

    def astype(self, dtype: Any, *, copy: bool = True) -> TracedArray:
        """Record `arr.astype(dtype, copy=...)` with exact checked cast semantics.

        Args:
            dtype: Target NumPy dtype.
            copy: Whether to return a copy when dtype already matches.

        Returns:
            Cast `TracedArray` (or `self` when `copy=False` and dtype matches).
        """
        if self._tracer.current_mode() == "plain":
            return self._val.astype(_dtype_of(dtype), copy=copy)
        if type(copy) is not bool:
            raise _TraceAbort("astype with an unusual copy argument")
        src = self._as_view()
        src_dt = src._val.dtype
        dst_dt = np.dtype(_dtype_of(dtype))
        _check_real_target(src_dt, dst_dt)
        src_t = _dtype_to_typenum(src_dt)
        dst_t = _dtype_to_typenum(dst_dt)
        if src_t == dst_t:
            return src._copy_keep_order() if copy else self
        res = _new_result(src._tracer, src._val.astype(dst_dt, copy=True))
        src._tracer.emit({
            "opcode": _replay.OP_CAST,
            "in_bufs": (src._buf_id,),
            "out": res._buf_id,
            "in_typenums": (src_t,),
            "out_typenum": dst_t,
        })
        return res

    def clip(self, min: Any = None, max: Any = None, out: Any = None) -> TracedArray:
        """Record `arr.clip(min=..., max=..., out=...)`."""
        if self._tracer.current_mode() == "plain":
            return self._val.clip(_unwrap_plain(min), _unwrap_plain(max), out=_unwrap_plain(out))
        kwargs = {"out": out} if out is not None else {}
        return _dispatch_traced_np_func(self._tracer, np.clip, (self, min, max), kwargs)

    def reshape(self, *shape: Any) -> TracedArray:
        """Record `arr.reshape(...)` as a view when possible, else a strided copy.

        Args:
            *shape: New shape arguments accepted by NumPy, or one tuple.

        Returns:
            A `TracedArray` with the reshaped value.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.reshape(*shape)
        src = self._as_view()
        view_val = src._val.reshape(*shape)
        return src._typed_view(view_val)

    def swapaxes(self, axis1: int, axis2: int, /) -> TracedArray:
        """Record `arr.swapaxes(axis1, axis2)` as a strided view.

        Args:
            axis1: First axis to swap.
            axis2: Second axis to swap.

        Returns:
            A `TracedArray` viewing the swapped axes.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.swapaxes(axis1, axis2)
        src = self._as_view()
        view_val = src._val.swapaxes(axis1, axis2)
        return src._typed_view(view_val)

    def transpose(self, *axes: Any) -> TracedArray:
        """Record `arr.transpose(...)` as a strided view.

        Args:
            *axes: Axis order accepted by NumPy.

        Returns:
            A `TracedArray` viewing the transposed axes.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.transpose(*axes)
        src = self._as_view()
        view_val = src._val.transpose(*axes)
        return src._typed_view(view_val)

    def _require_contiguous_f64(self) -> None:
        """Verify this array is C-contiguous float64 and not a view."""
        if self._transposed or self._view or self._val.dtype != np.float64 or not self._val.flags.c_contiguous:
            raise _TraceAbort(f"expected contiguous float64, got dtype={self._val.dtype}, T={self._transposed}")

    def _require_contiguous(self) -> None:
        """Verify this array is C-contiguous, not a transposed or strided view."""
        if self._transposed or self._view or not self._val.flags.c_contiguous:
            raise _TraceAbort(f"expected contiguous array, got dtype={self._val.dtype}, view={self._view}")

    def _typed_view(self, view_val: np.ndarray) -> TracedArray:
        """Return a view buffer for a NumPy view or copy it into scratch if NumPy copied.

        Args:
            view_val: Real NumPy array returned by a view-producing operation.

        Returns:
            A `TracedArray` backed by a `BUF_VIEW` when `view_val` shares memory, else a copy op.
        """
        # The memory of an array without elements overlaps nothing, so its owner decides.
        shares = view_val is self._val or np.may_share_memory(view_val, self._val) or (
            view_val.size == 0 and _owner_of(view_val) is _owner_of(self._val))
        if view_val.dtype != self._val.dtype:
            if not shares or np.dtype(view_val.dtype) not in SUPPORTED_DTYPES:
                raise _TraceAbort("view with changed dtype unsupported")
        if not shares and view_val.base is None:
            out_val = _check_c_order(view_val)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (self._buf_id,),
                "out": out_buf,
            })
            return TracedArray(out_val, self._tracer, out_buf)
        if not shares:
            # `a.T.reshape(-1)` copies `a.T` and returns a view of the copy.
            copied = _new_base(self._tracer, view_val)
            if copied._val.shape != self._val.shape:
                raise _TraceAbort("a copy of another shape behind a view")
            self._tracer.emit({"opcode": _replay.OP_COPY, "in_bufs": (self._buf_id,), "out": copied._buf_id})
            return copied._typed_view(view_val)
        # An array without elements has an address too, inside or at the end of the memory it is a view of.
        delta = int(view_val.__array_interface__["data"][0]) - int(self._val.__array_interface__["data"][0])
        bid = self._tracer.new_view(self._buf_id, self._val, view_val, delta)
        return TracedArray(view_val, self._tracer, bid, view=True)

    def _materialize_if_overlapping(
        self,
        target: TracedArray,
        allow_identical_view: bool = False,
    ) -> TracedArray:
        """Copy this array into scratch if it overlaps `target`'s memory.

        The copy keeps the memory order, on which the last bits of a sum depend.

        Args:
            target: Destination `TracedArray` about to be written.
            allow_identical_view: When True, an exact same-address/shape/stride view
                is treated as safe for elementwise in-place ufuncs.

        Returns:
            `self` (converted via `_as_view()` if needed) or a fresh scratch copy.
        """
        op = self._as_view()
        if self._tracer.root_buf(op._buf_id) != self._tracer.root_buf(target._buf_id):
            return op
        if op._moving_buf() != target._moving_buf():
            return op._copy_keep_order()
        same_view = (
            op._val.dtype == target._val.dtype
            and op._val.shape == target._val.shape
            and op._val.strides == target._val.strides
            and op._val.__array_interface__["data"][0] == target._val.__array_interface__["data"][0]
        )
        if allow_identical_view and same_view:
            return op
        if same_view or np.may_share_memory(op._val, target._val):
            return op._copy_keep_order()
        return op

    def _moving_buf(self) -> int:
        """Find the view that gives this array another place in each iteration of a loop.

        Two arrays with the same answer keep their distance, so that the recorded
        ones show whether they overlap.

        Returns:
            Buffer ID of the nearest view with a loop index in its offset, which
            may be this array, or -1 when no index moves it.
        """
        bufs = self._tracer.bufs
        buf_id = self._buf_id
        while buf_id >= 0 and not bufs[buf_id].dyn_terms:
            buf_id = bufs[buf_id].parent
        return buf_id

    def _refuse_moving(self, reason: str) -> None:
        """Stop the recording of the loop, or the trace outside of one.

        Args:
            reason: What depends on the loop index.
        """
        if self._tracer.capture_loops and self._tracer.loop_frames:
            raise _LoopCaptureFailed(reason)
        raise _TraceAbort(reason)

    def _assignment_source(self, target: TracedArray) -> TracedArray:
        """Return the array that the tape reads for `target[...] = self`.

        NumPy copies a source that overlaps the target first, except when the
        target has one dimension and both run in the same direction. It then
        goes from element to element, and with two different strides it may read
        what it has just written. With equal strides it starts from the end that
        makes this harmless.

        Args:
            target: The array written to.

        Returns:
            This array, or a copy of it when it overlaps the target.

        Raises:
            _TraceAbort or _LoopCaptureFailed: When NumPy may read an element it has written.
        """
        op = self._as_view()
        if self._tracer.root_buf(op._buf_id) != self._tracer.root_buf(target._buf_id):
            return op
        written, read = target._val, op._val
        # One element that is repeated is at most written over itself.
        repeats_itself = read.size == 1 and read.dtype == written.dtype
        if written.ndim == 1 and written.size > 1 and not repeats_itself:
            step = written.strides[0]
            opposite = read.ndim == 1 and step * read.strides[0] < 0
            if not opposite and step != (read.strides[0] if read.size > 1 else 0):
                if op._moving_buf() != target._moving_buf():
                    self._refuse_moving("a copy with two strides within one array that a loop index moves")
                if _reads_what_it_wrote(written, read):
                    raise _TraceAbort("an overlapping copy with two strides")
        return op._materialize_if_overlapping(target)

    def _mask_of_write(self, mask: TracedArray) -> TracedArray:
        """Return the mask that the tape reads for `self[mask] = value`.

        NumPy does not copy a mask that shares memory with the target, so it
        reads mask elements that it has just written.

        Args:
            mask: Boolean array of the same shape.

        Returns:
            The mask, or a copy of it when it is the target itself.

        Raises:
            _TraceAbort or _LoopCaptureFailed: When a write may change another element of the mask.
        """
        tracer = self._tracer
        if mask._buf_id == self._buf_id:
            return mask._copy_contiguous()
        if tracer.root_buf(mask._buf_id) != tracer.root_buf(self._buf_id):
            return mask
        if mask._moving_buf() != self._moving_buf():
            self._refuse_moving("a mask within the array it selects from, moved by a loop index")
        if np.may_share_memory(mask._val, self._val):
            raise _TraceAbort("a mask that overlaps the array it selects from")
        return mask

    def _require_writable(self) -> None:
        """Guard the writeable flag for an assignment that changes no element, such as `a[:] = a`."""
        if not self._tracer.bufs[self._buf_id].mutated:
            self._tracer.check_writable(self._buf_id)

    def _cast_operand(self, target_typenum: int) -> int:
        """Return a buffer ID holding this array cast to `target_typenum`.

        Args:
            target_typenum: Loop input typenum required by the ufunc.

        Returns:
            Buffer ID (a new cast scratch buffer when a cast is needed).
        """
        src_t = _dtype_to_typenum(self._val.dtype)
        if src_t == target_typenum:
            return self._buf_id
        target_dtype = _typenum_to_dtype(target_typenum)
        _check_real_target(self._val.dtype, target_dtype)
        cast_val = self._val.astype(target_dtype, order="C")
        if self._len_dyn_idx >= 0:
            out_buf = self._tracer.new_dynamic_buf(target_typenum, self._capacity, self._len_dyn_idx)
        else:
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, cast_val)
        self._tracer.emit({
            "opcode": _replay.OP_CAST,
            "in_bufs": (self._buf_id,),
            "out": out_buf,
            "in_typenums": (src_t,),
            "out_typenum": target_typenum,
        })
        return out_buf

    def _generic_unary_ufunc(self, ufunc: Any, out_ta: TracedArray | None = None) -> TracedArray:
        """Record a typed unary ufunc on any dtype/contiguous or strided view.

        Args:
            ufunc: Unary NumPy ufunc.
            out_ta: Optional explicit `out=` target array.

        Returns:
            Result `TracedArray` (or `out_ta` when `out_ta` is provided).
        """
        if self._tracer.current_mode() == "plain":
            if out_ta is not None:
                ufunc(self._val, out=out_ta._val)
                return out_ta
            return ufunc(self._val)
        if ufunc not in SUPPORTED_UNARY_UFUNCS:
            raise _TraceAbort(f"unsupported unary ufunc {ufunc}")
        src = self._as_view()
        if out_ta is not None:
            out_ta = out_ta._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            src = src._materialize_if_overlapping(out_ta, allow_identical_view=True)
            out_val = ufunc(src._val, out=out_ta._val)
        else:
            out_val = ufunc(src._val)
        actual_t = _dtype_to_typenum(src._val.dtype)
        loop_types = _resolve_ufunc_types(ufunc, (actual_t,))
        loop_in_t, loop_out_t = loop_types
        in_buf = src._cast_operand(loop_in_t)
        _ufunc_loop_index(ufunc, (loop_in_t,), loop_out_t)
        if self._len_dyn_idx >= 0 and out_ta is None:
            out_buf = self._tracer.new_dynamic_buf(loop_out_t, self._capacity, self._len_dyn_idx)
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_UNARY,
                "ufunc": ufunc,
                "in_bufs": (in_buf,),
                "out": out_buf,
                "in_typenums": (loop_in_t,),
                "out_typenum": loop_out_t,
            })
            return TracedArray(out_val, self._tracer, out_buf, len_dyn_idx=self._len_dyn_idx)
        if out_ta is None:
            if loop_out_t != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")
            res = _new_result(self._tracer, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_UNARY,
                "ufunc": ufunc,
                "in_bufs": (in_buf,),
                "out": res._buf_id,
                "in_typenums": (loop_in_t,),
                "out_typenum": loop_out_t,
            })
            return res
        dst_t = _dtype_to_typenum(out_ta._val.dtype)
        if loop_out_t == dst_t:
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_UNARY,
                "ufunc": ufunc,
                "in_bufs": (in_buf,),
                "out": out_ta._buf_id,
                "in_typenums": (loop_in_t,),
                "out_typenum": loop_out_t,
            })
            return out_ta
        tmp_val = np.empty(out_ta._val.shape, dtype=_typenum_to_dtype(loop_out_t))
        tmp_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, tmp_val)
        self._tracer.emit({
            "opcode": _replay.OP_UFUNC_UNARY,
            "ufunc": ufunc,
            "in_bufs": (in_buf,),
            "out": tmp_buf,
            "in_typenums": (loop_in_t,),
            "out_typenum": loop_out_t,
        })
        cast_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
        self._tracer.emit({
            "opcode": _replay.OP_CAST,
            "in_bufs": (tmp_buf,),
            "out": cast_buf,
            "in_typenums": (loop_out_t,),
            "out_typenum": dst_t,
        })
        self._tracer.emit({
            "opcode": _replay.OP_COPY,
            "in_bufs": (cast_buf,),
            "out": out_ta._buf_id,
        })
        return out_ta

    def _generic_binary_ufunc(
        self,
        ufunc: Any,
        other: Any,
        reverse: bool = False,
        inplace: bool = False,
        out_ta: TracedArray | None = None,
    ) -> TracedArray:
        """Record a typed binary ufunc with arbitrary NumPy broadcasting and views."""
        if self._tracer.current_mode() == "plain":
            a_plain, b_plain = self._val, _unwrap_plain(other)
            if reverse:
                a_plain, b_plain = b_plain, a_plain
            if out_ta is not None:
                ufunc(a_plain, b_plain, out=out_ta._val)
                return out_ta
            if inplace:
                ufunc(a_plain, b_plain, out=self._val)
                return self
            return ufunc(a_plain, b_plain)
        if ufunc not in SUPPORTED_BINARY_UFUNCS:
            raise _TraceAbort(f"unsupported binary ufunc {ufunc}")
        if inplace and out_ta is None:
            if reverse:
                raise _TraceAbort("reverse in-place binary op unsupported")
            out_ta = self
        if isinstance(other, _TracedMask):
            other = other._materialize()
        lhs_raw, rhs_raw = (other, self) if reverse else (self, other)
        if isinstance(lhs_raw, _TracedInt):
            lhs_raw = _index_operand(self._tracer, lhs_raw, self._val.dtype)
        if isinstance(rhs_raw, _TracedInt):
            rhs_raw = _index_operand(self._tracer, rhs_raw, self._val.dtype)
        lhs = lhs_raw._as_view() if isinstance(lhs_raw, TracedArray) else lhs_raw
        rhs = rhs_raw._as_view() if isinstance(rhs_raw, TracedArray) else rhs_raw

        dyn_out_len = -1
        dyn_out_cap = 0
        if out_ta is None:
            l_dyn = lhs._len_dyn_idx if isinstance(lhs, TracedArray) else -1
            r_dyn = rhs._len_dyn_idx if isinstance(rhs, TracedArray) else -1
            if l_dyn >= 0 and r_dyn >= 0:
                if l_dyn != r_dyn:
                    raise _TraceAbort("binary op between arrays with different dynamic lengths")
                dyn_out_len = l_dyn
                dyn_out_cap = min(lhs._capacity, rhs._capacity)
            elif l_dyn >= 0:
                if isinstance(rhs, TracedArray):
                    raise _TraceAbort("binary op mixing dynamic and static arrays")
                dyn_out_len = l_dyn
                dyn_out_cap = lhs._capacity
            elif r_dyn >= 0:
                if isinstance(lhs, TracedArray):
                    raise _TraceAbort("binary op mixing static and dynamic arrays")
                dyn_out_len = r_dyn
                dyn_out_cap = rhs._capacity

        if out_ta is not None:
            out_ta = out_ta._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            if isinstance(lhs, TracedArray):
                lhs = lhs._materialize_if_overlapping(out_ta, allow_identical_view=True)
            if isinstance(rhs, TracedArray):
                rhs = rhs._materialize_if_overlapping(out_ta, allow_identical_view=True)
            out_val = ufunc(_unwrap_plain(lhs), _unwrap_plain(rhs), out=out_ta._val)
        else:
            out_val = ufunc(_unwrap_plain(lhs), _unwrap_plain(rhs))
            _refuse_if_elided(self._tracer, ufunc, lhs, rhs, out_val)

        # Actual operand dtypes (weak scalar resolves against the other array dtype).
        arr_dtype = self._val.dtype
        actual: list[tuple[str, Any, int]] = []
        for operand in (lhs, rhs):
            actual.append(_operand_type(operand, arr_dtype))

        loop_types = _resolve_ufunc_types(ufunc, (actual[0][2], actual[1][2]))
        loop_in = loop_types[:2]
        loop_out = loop_types[2]
        if ufunc in LOGICAL_UFUNCS:
            for (_kind, operand, _actual_t), loop_type in zip(actual, loop_in):
                _check_truth_operand(operand, loop_type)
        _ufunc_loop_index(ufunc, tuple(loop_in), loop_out)

        if out_ta is None:
            if loop_out != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")
            if dyn_out_len >= 0:
                out_buf = self._tracer.new_dynamic_buf(loop_out, dyn_out_cap, dyn_out_len)
                res = TracedArray(out_val, self._tracer, out_buf, len_dyn_idx=dyn_out_len)
            else:
                res = _new_result(self._tracer, out_val)
            target_buf = res._buf_id
            needs_cast_back = False
        else:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            needs_cast_back = (loop_out != dst_t)
            if needs_cast_back:
                tmp_val = np.empty(out_ta._val.shape, dtype=_typenum_to_dtype(loop_out))
                target_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, tmp_val)
            else:
                target_buf = out_ta._buf_id

        cast = needs_cast_back or any(
            kind == "array" and operand._val.dtype != _typenum_to_dtype(loop_in[pos])
            for pos, (kind, operand, _actual_t) in enumerate(actual))
        if (cast and ufunc is np.multiply and _typenum_to_dtype(loop_out).kind == "c"
                and out_val.size == 1 and (out_val.ndim > 1 or out_ta is not None)):
            # NumPy casts these inside its iterator, which hands a single element to the loop in another way,
            # and the loop of a complex product rounds differently then.
            raise _TraceAbort("a complex product of one element that is converted inside a ufunc")

        in_bufs: list[int] = []
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_UFUNC_BINARY,
            "ufunc": ufunc,
            "out": target_buf,
        }
        for pos, (kind, operand, _actual_t) in enumerate(actual):
            if kind == "array":
                in_bufs.append(operand._cast_operand(loop_in[pos]))
            elif kind == "slot":
                in_bufs.append(-1)
                op_dict[f"in_scalar{pos}"] = operand._scalar_id
            else:
                in_bufs.append(-1)
                op_dict[f"c{pos}v"] = _cast_scalar(operand, loop_in[pos])
                op_dict[f"c{pos}_typenum"] = loop_in[pos]
        op_dict["in_bufs"] = tuple(in_bufs)
        op_dict["in_typenums"] = tuple(loop_in)
        op_dict["out_typenum"] = loop_out
        self._tracer.emit(op_dict)

        if out_ta is None:
            return res
        if needs_cast_back:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            cast_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
            self._tracer.emit({
                "opcode": _replay.OP_CAST,
                "in_bufs": (target_buf,),
                "out": cast_buf,
                "in_typenums": (loop_out,),
                "out_typenum": dst_t,
            })
            self._tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (cast_buf,),
                "out": out_ta._buf_id,
            })
        return out_ta

    def _as_returned(self) -> Any:
        """Give an elementwise result the type NumPy returns: a scalar when it has no dimensions."""
        if isinstance(self._val, np.generic):
            return _scalar_or_array_return(self._tracer, self, True)
        return self

    def _elementwise(self, ufunc: Any, other: Any, reverse: bool = False) -> Any:
        """Record a binary ufunc that the program called.

        Args:
            ufunc: Binary NumPy ufunc.
            other: The other operand.
            reverse: True when `other` is on the left.

        Returns:
            A traced array or scalar, or the real result in plain mode.
        """
        res = self._generic_binary_ufunc(ufunc, other, reverse=reverse)
        return res._as_returned() if isinstance(res, TracedArray) else res

    def _clip_one_side(self, ufunc: Any, bound: Any, out_ta: TracedArray | None) -> Any:
        """Record `np.clip` with one bound, which NumPy computes with `np.minimum` or `np.maximum`.

        Args:
            ufunc: The ufunc for the side that is bounded.
            bound: The bound.
            out_ta: Target array, or None.

        Returns:
            The clipped array.
        """
        if out_ta is not None:
            return self._generic_binary_ufunc(ufunc, bound, out_ta=out_ta)
        return self._elementwise(ufunc, bound)

    def _unary_ufunc(self, ufunc: Any) -> Any:
        """Record a contiguous float64 unary ufunc or route to generic typed ufunc."""
        if self._tracer.current_mode() == "plain":
            return ufunc(self._val)
        if ufunc not in SUPPORTED_UNARY_UFUNCS:
            raise _TraceAbort(f"unsupported unary ufunc {ufunc}")
        if (ufunc not in LEGACY_F64_UNARY_UFUNCS or self._view or self._transposed
                or self._len_dyn_idx >= 0 or self._val.ndim == 0
                or self._val.dtype != np.float64 or not self._val.flags.c_contiguous):
            return self._generic_unary_ufunc(ufunc)._as_returned()
        self._require_contiguous_f64()
        out_val = ufunc(self._val)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        self._tracer.emit({
            "opcode": _replay.OP_UFUNC_UNARY,
            "ufunc": ufunc,
            "in_bufs": (self._buf_id,),
            "out": out_buf,
            "n": out_val.size,
        })
        return TracedArray(out_val, self._tracer, out_buf)

    def _binary_ufunc(
        self,
        ufunc: Any,
        other: Any,
        reverse: bool = False,
        inplace: bool = False,
    ) -> TracedArray:
        """Record a float64 binary ufunc with contiguous, scalar, row, or col broadcast.

        Args:
            ufunc: NumPy ufunc object.
            other: Second operand (array, traced scalar, or plain number).
            reverse: True when `other` is on the left (`other op self`).
            inplace: True to write result back into `self._buf_id`.

        Returns:
            Result `TracedArray` (or `self` when `inplace=True`).
        """
        if self._tracer.current_mode() == "plain":
            other_plain = _unwrap_plain(other)
            left, right = (other_plain, self._val) if reverse else (self._val, other_plain)
            if inplace:
                ufunc(left, right, out=self._val)
                return self
            return ufunc(left, right)
        if ufunc not in SUPPORTED_BINARY_UFUNCS:
            raise _TraceAbort(f"unsupported binary ufunc {ufunc}")
        old_compatible = (
            ufunc in LEGACY_F64_BINARY_UFUNCS
            and not self._view and not self._transposed
            and self._len_dyn_idx < 0 and self._val.ndim > 0
            and self._val.dtype == np.float64 and self._val.flags.c_contiguous
        )
        if isinstance(other, TracedArray):
            old_compatible = (
                old_compatible and not other._view and not other._transposed
                and other._len_dyn_idx < 0 and other._val.ndim > 0
                and other._val.dtype == np.float64 and other._val.flags.c_contiguous
            )
        elif isinstance(other, _TracedScalar):
            old_compatible = old_compatible and other._val.dtype == np.float64
        elif isinstance(other, _TracedFloat):
            pass
        elif _is_plain_number(other):
            old_compatible = old_compatible and type(other) in (int, float)
        else:
            old_compatible = False
        if not old_compatible:
            res = self._generic_binary_ufunc(ufunc, other, reverse, inplace)
            return self if inplace else res._as_returned()
        self._require_contiguous_f64()
        if inplace:
            self._tracer.check_writable(self._buf_id)

        # Scalar operand (constant or _TracedScalar)
        if _is_plain_number(other) or isinstance(other, (_TracedScalar, _TracedFloat)):
            is_ts = isinstance(other, (_TracedScalar, _TracedFloat))
            rhs_val = other._val if is_ts else np.float64(float(other))
            if inplace:
                ufunc(self._val, rhs_val, out=self._val)
                out_val = self._val
                out_buf = self._buf_id
            else:
                out_val = ufunc(rhs_val, self._val) if reverse else ufunc(self._val, rhs_val)
                out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            op: dict[str, Any] = {
                "opcode": _replay.OP_UFUNC_BINARY,
                "ufunc": ufunc,
                "out": out_buf,
                "n": out_val.size,
            }
            if reverse:
                op["subop"] = _replay.BCAST_SCALAR_L
                op["in_bufs"] = (-1, self._buf_id)
                if is_ts:
                    op["in_scalar0"] = other._scalar_id
                else:
                    op["c0"] = float(other)
            else:
                op["subop"] = _replay.BCAST_SCALAR_R
                op["in_bufs"] = (self._buf_id, -1)
                if is_ts:
                    op["in_scalar1"] = other._scalar_id
                else:
                    op["c1"] = float(other)
            self._tracer.emit(op)
            return self if inplace else TracedArray(out_val, self._tracer, out_buf)

        if not isinstance(other, TracedArray):
            raise _TraceAbort(f"unsupported binary operand {type(other)}")
        other._require_contiguous_f64()
        lhs, rhs = (other, self) if reverse else (self, other)
        ls, rs = lhs._val.shape, rhs._val.shape

        if inplace:
            ufunc(lhs._val, rhs._val, out=self._val)
            out_val = self._val
            out_buf = self._buf_id
        else:
            out_val = ufunc(lhs._val, rhs._val)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)

        if ls == rs:
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_BINARY,
                "subop": _replay.BCAST_CONTIG,
                "ufunc": ufunc,
                "in_bufs": (lhs._buf_id, rhs._buf_id),
                "out": out_buf,
                "n": out_val.size,
            })
        elif len(ls) == 2 and (rs == (ls[1],) or rs == (1, ls[1])):
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_BINARY,
                "subop": _replay.BCAST_ROW_R,
                "ufunc": ufunc,
                "in_bufs": (lhs._buf_id, rhs._buf_id),
                "out": out_buf,
                "n": ls[0],
                "k": ls[1],
            })
        elif len(rs) == 2 and (ls == (rs[1],) or ls == (1, rs[1])):
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_BINARY,
                "subop": _replay.BCAST_ROW_L,
                "ufunc": ufunc,
                "in_bufs": (lhs._buf_id, rhs._buf_id),
                "out": out_buf,
                "n": rs[0],
                "k": rs[1],
            })
        elif len(ls) == 2 and rs == (ls[0], 1):
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_BINARY,
                "subop": _replay.BCAST_COL_R,
                "ufunc": ufunc,
                "in_bufs": (lhs._buf_id, rhs._buf_id),
                "out": out_buf,
                "n": ls[0],
                "k": ls[1],
            })
        elif len(rs) == 2 and ls == (rs[0], 1):
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_BINARY,
                "subop": _replay.BCAST_COL_L,
                "ufunc": ufunc,
                "in_bufs": (lhs._buf_id, rhs._buf_id),
                "out": out_buf,
                "n": rs[0],
                "k": rs[1],
            })
        else:
            if inplace:
                raise _TraceAbort(f"unsupported broadcast shapes {ls} op {rs}")
            return self._generic_binary_ufunc(ufunc, other, reverse, inplace)
        return self if inplace else TracedArray(out_val, self._tracer, out_buf)

    def _matmul(self, other: Any, keep_zero_sign: bool = False) -> TracedArray:
        """Record matrix multiplication for 2D or batched 3D arrays and any dtype.

        Args:
            other: Right operand.
            keep_zero_sign: True for a product of one column and one row in
                which NumPy stores -0 for a product of -0.

        Returns:
            The product.
        """
        if self._tracer.current_mode() == "plain":
            return self._val @ _unwrap_plain(other)
        if not isinstance(other, TracedArray):
            raise _TraceAbort(f"unsupported matmul operand {type(other)}")
        subop = _replay.MATMUL_KEEP_ZERO_SIGN if keep_zero_sign else _replay.MATMUL_PLUS_ZERO
        if (not self._view and not other._view
                and not self._transposed and not other._transposed
                and self._val.ndim == 2 and other._val.ndim == 2
                and self._val.dtype == np.float64 and other._val.dtype == np.float64):
            out_val = _check_c_order(self._val @ other._val)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            M, K = self._val.shape
            _, N = other._val.shape
            self._tracer.emit({
                "opcode": _replay.OP_MATMUL,
                "subop": subop,
                "in_bufs": (self._buf_id, other._buf_id),
                "out": out_buf,
                "n": M,
                "k": K,
                "m": N,
                "strides": (
                    self._val.strides[0],
                    self._val.strides[1],
                    other._val.strides[0],
                    other._val.strides[1],
                    out_val.strides[0],
                    out_val.strides[1],
                ),
            })
            return TracedArray(out_val, self._tracer, out_buf)
        lhs = self._as_view()
        rhs = other._as_view()
        if lhs._val.ndim not in (2, 3) or rhs._val.ndim != lhs._val.ndim:
            raise _TraceAbort(f"unsupported matmul ranks {lhs._val.ndim}, {rhs._val.ndim}")
        if lhs._val.ndim == 3 and lhs._val.shape[0] != rhs._val.shape[0]:
            raise _TraceAbort("batched matmul broadcast unsupported")
        out_val = lhs._val @ rhs._val
        _check_c_order(out_val)
        t0 = _dtype_to_typenum(lhs._val.dtype)
        t1 = _dtype_to_typenum(rhs._val.dtype)
        loop_types = _resolve_ufunc_types(np.matmul, (t0, t1))
        loop_in0, loop_in1, out_t = loop_types
        if out_t != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort("matmul output dtype mismatch")
        in0 = lhs._cast_operand(loop_in0)
        in1 = rhs._cast_operand(loop_in1)
        _ufunc_loop_index(np.matmul, (loop_in0, loop_in1), out_t)
        out_buf = lhs._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        lhs._tracer.emit({
            "opcode": _replay.OP_MATMUL,
            "subop": subop,
            "ufunc": np.matmul,
            "in_bufs": (in0, in1),
            "out": out_buf,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": out_t,
        })
        return TracedArray(out_val, lhs._tracer, out_buf)

    def _reduce_gen(
        self,
        subop: int,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: Any = _NO_VALUE,
        where: Any = True,
        *,
        keep_array: bool = False,
    ) -> TracedArray | _TracedScalar:
        """Emit `OP_REDUCE` for typed `sum`, `max`, or `min` over arbitrary axes and kwargs.

        Args:
            subop: `_replay.RED_SUM`, `RED_MAX`, or `RED_MIN`.
            axis: Reduction axis or tuple of axes (`None` reduces all axes).
            dtype: Optional accumulator dtype override (`sum` only).
            out: Optional destination `TracedArray`.
            keepdims: Whether to keep reduced dimensions of size 1.
            initial: Optional starting value (`_NO_VALUE` when omitted).
            where: Boolean mask or scalar bool.
            keep_array: When True, always return a `TracedArray` even for 0-D results.

        Returns:
            Destination `out`, a `_TracedScalar` for scalar results, or a `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            func, _ = _REDUCE_GEN_SPEC[subop]
            kw: dict[str, Any] = {"axis": axis, "keepdims": keepdims, "where": _unwrap_plain(where)}
            if subop == _replay.RED_SUM and dtype is not None:
                kw["dtype"] = dtype
            if out is not None:
                kw["out"] = _unwrap_plain(out)
            if initial is not _NO_VALUE:
                kw["initial"] = _unwrap_plain(initial)
            return func(self._val, **kw)

        src = self._as_view()
        if src._val.ndim > MAX_DIMS:
            raise _TraceAbort("reduction input exceeds MAX_DIMS")
        in_dtype = np.dtype(src._val.dtype)
        in_t = _dtype_to_typenum(in_dtype)
        axes = _normalize_reduce_axes(src._val.ndim, axis)
        axis_mask = 0
        for ax in axes:
            axis_mask |= (1 << ax)

        w_ta, where_false = _wrap_where_mask(self._tracer, where, src._val.shape)
        if subop in (_replay.RED_MAX, _replay.RED_MIN) and (w_ta is not None or where_false) and initial is _NO_VALUE:
            raise _TraceAbort("max/min with where requires initial")
        if subop in (_replay.RED_MAX, _replay.RED_MIN) and src._val.size == 0 and initial is _NO_VALUE:
            raise _TraceAbort("zero-size max/min without initial raises ValueError")

        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, TracedArray):
                raise _TraceAbort("reduction out must be a TracedArray")
            out_ta = out._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            if out_ta._val.ndim > MAX_DIMS:
                raise _TraceAbort("reduction out exceeds MAX_DIMS")
            _dtype_to_typenum(out_ta._val.dtype)

        func, combine_ufunc = _REDUCE_GEN_SPEC[subop]
        if dtype is not None:
            if subop != _replay.RED_SUM:
                raise _TraceAbort("max/min does not accept dtype")
            try:
                dtype = np.dtype(dtype)
            except TypeError:
                raise _TraceAbort("invalid reduction dtype") from None
            _dtype_to_typenum(dtype)
        acc_dtype = _reduction_dtype(combine_ufunc, in_dtype, dtype, None if out_ta is None else out_ta._val.dtype)
        _check_real_target(in_dtype, acc_dtype)
        if (w_ta is not None or where_false) and in_dtype.kind in "fc" and not np.can_cast(in_dtype, acc_dtype):
            raise _TraceAbort("NumPy converts, and may warn about, elements that the mask leaves out")

        acc_t = _dtype_to_typenum(acc_dtype)

        if np.issubdtype(acc_dtype, np.inexact) and not where_false:
            mask, target = None if w_ta is None else w_ta._val, None if out_ta is None else out_ta._val
            _check_visiting_order(src._val, mask, target, axes)
            if subop == _replay.RED_SUM:
                _check_runs(src._val, mask, target, axes)

        # Validate initial scalar before emitting anything.
        init_is_traced = False
        init_sid = -1
        init_c0v: Any = None
        if initial is not _NO_VALUE:
            if isinstance(initial, _TracedScalar):
                if (np.issubdtype(initial._val.dtype, np.complexfloating)
                        and not np.issubdtype(acc_dtype, np.complexfloating)):
                    raise _TraceAbort("complex initial for real reduction emits ComplexWarning")
                init_is_traced = True
                if not np.can_cast(initial._val.dtype, acc_dtype, "safe"):
                    raise _TraceAbort("an initial value that its type may not hold")
                init_sid = initial._scalar_id
            elif _is_plain_scalar(initial):
                if isinstance(initial, (complex, np.complexfloating)) and not np.issubdtype(acc_dtype, np.complexfloating):
                    raise _TraceAbort("complex initial for real reduction emits ComplexWarning")
                try:
                    init_c0v = _cast_scalar(initial, acc_t)
                except (OverflowError, TypeError, ValueError):
                    raise _TraceAbort("initial value cannot cast to accumulator dtype") from None
            else:
                raise _TraceAbort(f"unsupported reduction initial type {type(initial)}")

        ref_kw: dict[str, Any] = {
            "axis": axis,
            "keepdims": bool(keepdims),
            "where": w_ta._val if w_ta is not None else (not where_false),
        }
        if subop == _replay.RED_SUM and (dtype is not None or out_ta is not None):
            ref_kw["dtype"] = acc_dtype
        if initial is not _NO_VALUE:
            ref_kw["initial"] = _unwrap_plain(initial)

        # NumPy's own answer, computed without changing `out_ta`. An error here stops the trace.
        ref_val = func(src._val, **ref_kw)

        if out_ta is not None:
            dummy_out = np.empty_like(out_ta._val)
            out_kw = dict(ref_kw)
            out_kw["out"] = dummy_out
            if subop == _replay.RED_SUM and dtype is None:
                out_kw.pop("dtype", None)
            func(src._val, **out_kw)
            src = src._materialize_if_overlapping(out_ta, allow_identical_view=False)
            if w_ta is not None:
                w_ta = w_ta._materialize_if_overlapping(out_ta, allow_identical_view=False)

        flags = 0
        if initial is not _NO_VALUE:
            flags |= _replay.RED_FLAG_HAS_INITIAL
        if keepdims:
            flags |= _replay.RED_FLAG_KEEPDIMS
        if where_false:
            flags |= _replay.RED_FLAG_WHERE_FALSE

        scalar_out = isinstance(ref_val, np.generic)
        ref_arr = np.asarray(ref_val, dtype=acc_dtype)
        if not _is_dense(ref_arr):
            ref_arr = np.array(ref_arr, order="C")

        direct_out = out_ta is not None and np.dtype(out_ta._val.dtype) == acc_dtype
        if direct_out:
            assert out_ta is not None
            dst_buf = out_ta._buf_id
        else:
            dst_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, ref_arr)

        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_REDUCE,
            "subop": subop,
            "ufunc": combine_ufunc,
            "in_bufs": (src._buf_id, w_ta._buf_id if w_ta is not None else -1),
            "out": dst_buf,
            "n": axis_mask,
            "k": flags,
            "in_typenums": (in_t,),
            "out_typenum": acc_t,
        }
        if init_is_traced:
            op_dict["in_scalar0"] = init_sid
        elif initial is not _NO_VALUE:
            op_dict["c0v"] = init_c0v
            op_dict["c0_typenum"] = acc_t
        self._tracer.emit(op_dict)

        if out_ta is not None:
            if not direct_out:
                self._tracer.emit({
                    "opcode": _replay.OP_CAST,
                    "in_bufs": (dst_buf,),
                    "out": out_ta._buf_id,
                    "in_typenums": (acc_t,),
                    "out_typenum": _dtype_to_typenum(out_ta._val.dtype),
                })
            out_ta._val[...] = dummy_out
            return out_ta

        res_ta = _in_numpy_order(TracedArray(ref_arr, self._tracer, dst_buf), ref_val)
        return _scalar_or_array_return(self._tracer, res_ta, scalar_out and not keep_array)

    def _reduce_count(
        self,
        axis: Any,
        keepdims: bool,
        w_ta: TracedArray | None,
        where_false: bool,
        threshold: float,
    ) -> tuple[TracedArray | np.integer, bool]:
        """Compute reduction element count (constant or dynamic `int64` `TracedArray`).

        Args:
            axis: Reduction axis or tuple of axes.
            keepdims: Whether reduced axes remain as size-1 dimensions.
            w_ta: Optional validated bool mask `TracedArray`.
            where_false: True when `where is False`.
            threshold: Minimum valid count is strictly greater than `threshold`.

        Returns:
            Pair `(count_obj, is_dynamic)`.
        """
        if where_false:
            raise _TraceAbort("reduction with where=False has zero count")
        src = self._as_view()
        axes = _normalize_reduce_axes(src._val.ndim, axis)
        if w_ta is None:
            count = 1
            for ax in axes:
                count *= int(src._val.shape[ax])
            if float(count) <= threshold:
                raise _TraceAbort("reduction count <= threshold emits RuntimeWarning")
            return np.intp(count), False
        bval = np.broadcast_to(w_ta._val, src._val.shape)
        if bval.shape == w_ta._val.shape:
            w_bcast = w_ta
        else:
            bid = self._tracer.new_view(w_ta._buf_id, w_ta._val, bval, 0)
            w_bcast = TracedArray(bval, self._tracer, bid, view=True)
        rcount_ta = w_bcast._reduce_gen(
            _replay.RED_SUM, axis=axis, dtype=np.int64, out=None,
            keepdims=keepdims, initial=_NO_VALUE, where=True, keep_array=True,
        )
        assert isinstance(rcount_ta, TracedArray)
        if np.any(rcount_ta._val <= threshold):
            raise _TraceAbort("dynamic where mask has count <= threshold")
        self._tracer.emit({
            "opcode": _replay.OP_CHECK_COUNT,
            "in_bufs": (rcount_ta._buf_id,),
            "c0": float(threshold),
        })
        return rcount_ta, True

    def _mean_gen(
        self,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        keepdims: bool = False,
        where: Any = True,
    ) -> TracedArray | _TracedScalar:
        """Compute typed `mean` matching `numpy._core._methods._mean` exactly."""
        src = self._as_view()
        in_dtype = np.dtype(src._val.dtype)
        _dtype_to_typenum(in_dtype)
        if src._val.ndim > MAX_DIMS:
            raise _TraceAbort("mean input exceeds MAX_DIMS")
        w_ta, where_false = _wrap_where_mask(self._tracer, where, src._val.shape)
        is_f16_res = False
        if dtype is not None:
            try:
                acc_dtype = np.dtype(dtype)
            except TypeError:
                raise _TraceAbort("invalid mean dtype") from None
            _dtype_to_typenum(acc_dtype)
            if not np.issubdtype(acc_dtype, np.inexact):
                raise _TraceAbort("mean with non-inexact dtype uses NumPy fallback")
            if np.issubdtype(in_dtype, np.complexfloating) and not np.issubdtype(acc_dtype, np.complexfloating):
                raise _TraceAbort("complex-to-real mean dtype emits ComplexWarning")
        elif np.issubdtype(in_dtype, np.integer) or in_dtype == np.dtype(np.bool_):
            acc_dtype = np.dtype(np.float64)
        elif in_dtype == np.dtype(np.float16):
            acc_dtype = np.dtype(np.float32)
            is_f16_res = True
        else:
            acc_dtype = in_dtype
        # The `dtype` with which `numpy._core._methods._mean` calls the sum.
        sum_dtype = acc_dtype if dtype is not None or acc_dtype != in_dtype else None

        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, TracedArray):
                raise _TraceAbort("mean out must be a TracedArray")
            out_ta = out._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            _dtype_to_typenum(out_ta._val.dtype)
            # Before NumPy runs on the real values below, where it could warn.
            _reduction_dtype(np.add, in_dtype, sum_dtype, out_ta._val.dtype)

        rcount, _ = self._reduce_count(axis, keepdims, w_ta, where_false, 0.0)
        ref_kw: dict[str, Any] = {
            "axis": axis,
            "keepdims": bool(keepdims),
            "where": w_ta._val if w_ta is not None else True,
        }
        if dtype is not None:
            ref_kw["dtype"] = acc_dtype
        ref_val = np.mean(src._val, **ref_kw)

        dummy_out: np.ndarray | None = None
        if out_ta is not None:
            dummy_out = np.empty_like(out_ta._val)
            out_kw = dict(ref_kw)
            out_kw["out"] = dummy_out
            np.mean(src._val, **out_kw)

        if out_ta is not None:
            assert dummy_out is not None
            # As `numpy._core._methods._mean` does: reduce into `out` and divide there.
            s_ta = src._reduce_gen(
                _replay.RED_SUM, axis=axis, dtype=sum_dtype, out=out_ta,
                keepdims=keepdims, initial=_NO_VALUE,
                where=(w_ta if w_ta is not None else True), keep_array=True,
            )
            assert isinstance(s_ta, TracedArray)
            quot = s_ta._generic_binary_ufunc(np.true_divide, rcount)
            _emit_checked_cast_to(self._tracer, quot, np.dtype(out_ta._val.dtype), out_ta=out_ta)
            out_ta._val[...] = dummy_out
            return out_ta
        s_ta = src._reduce_gen(
            _replay.RED_SUM, axis=axis, dtype=acc_dtype, out=None,
            keepdims=keepdims, initial=_NO_VALUE,
            where=(w_ta if w_ta is not None else True), keep_array=True,
        )
        assert isinstance(s_ta, TracedArray)
        quot = s_ta._generic_binary_ufunc(np.true_divide, rcount)
        ret_dtype = in_dtype if is_f16_res else acc_dtype
        res_ta = _in_numpy_order(_emit_checked_cast_to(self._tracer, quot, ret_dtype), ref_val)
        return _scalar_or_array_return(self._tracer, res_ta, isinstance(ref_val, np.generic))

    def _var_gen(
        self,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        ddof: Any = 0,
        keepdims: bool = False,
        where: Any = True,
        mean: Any = _NO_VALUE,
    ) -> TracedArray | _TracedScalar:
        """Compute typed `var` matching `numpy._core._methods._var` exactly."""
        if isinstance(ddof, bool) or not isinstance(ddof, (int, float, np.integer, np.floating)):
            raise _TraceAbort(f"unsupported var ddof type {type(ddof)}")
        ddof_f = float(ddof)
        if not math.isfinite(ddof_f):
            raise _TraceAbort("non-finite var ddof uses NumPy fallback")
        ddof_val: int | float = int(ddof) if isinstance(ddof, (int, np.integer)) else ddof_f

        src = self._as_view()
        in_dtype = np.dtype(src._val.dtype)
        _dtype_to_typenum(in_dtype)
        if src._val.ndim > MAX_DIMS:
            raise _TraceAbort("var input exceeds MAX_DIMS")
        w_ta, where_false = _wrap_where_mask(self._tracer, where, src._val.shape)
        if dtype is not None:
            try:
                eff_dtype = np.dtype(dtype)
            except TypeError:
                raise _TraceAbort("invalid var dtype") from None
            _dtype_to_typenum(eff_dtype)
            if not np.issubdtype(eff_dtype, np.inexact):
                raise _TraceAbort("var with non-inexact dtype uses NumPy fallback")
            if np.issubdtype(in_dtype, np.complexfloating) and not np.issubdtype(eff_dtype, np.complexfloating):
                raise _TraceAbort("complex-to-real var dtype emits ComplexWarning")
            if in_dtype.kind != "c" and eff_dtype.kind == "c":
                raise _TraceAbort("complex var of real elements")
        elif np.issubdtype(in_dtype, np.integer) or in_dtype == np.dtype(np.bool_):
            eff_dtype = np.dtype(np.float64)
        else:
            eff_dtype = in_dtype

        # The `dtype` with which `numpy._core._methods._var` sums the squares.
        ss_dtype = eff_dtype if dtype is not None or in_dtype.kind in "iub" else None

        # Result dtype for var is real float matching complex component width.
        if np.issubdtype(in_dtype, np.complexfloating) and dtype is None:
            ret_dtype = np.dtype(np.float32) if in_dtype == np.dtype(np.complex64) else np.dtype(np.float64)
        else:
            ret_dtype = eff_dtype

        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, TracedArray):
                raise _TraceAbort("var out must be a TracedArray")
            out_ta = out._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            _dtype_to_typenum(out_ta._val.dtype)
            # Before NumPy runs on the real values below, where it could warn.
            _reduction_dtype(np.add, ret_dtype, ss_dtype, out_ta._val.dtype)

        mean_given = mean is not _NO_VALUE and mean is not None
        mean_arg: Any = None
        if mean_given:
            if isinstance(mean, TracedArray):
                mean_arg = mean._as_view()
            elif isinstance(mean, _TracedScalar) or _is_plain_scalar(mean):
                mean_arg = mean
            else:
                raise _TraceAbort(f"unsupported var mean type {type(mean)}")
            if in_dtype.kind != "c" and np.asarray(_unwrap_plain(mean_arg)).dtype.kind == "c":
                raise _TraceAbort("var of real elements with a complex mean")
            if np.result_type(src._val.dtype, _unwrap_plain(mean_arg)) != np.result_type(src._val.dtype, eff_dtype):
                raise _TraceAbort("var with a mean of a wider type")

        rcount_kd, is_dyn_cnt = self._reduce_count(axis, True, w_ta, where_false, ddof_f)
        ref_kw: dict[str, Any] = {
            "axis": axis,
            "ddof": ddof_val,
            "keepdims": bool(keepdims),
            "where": w_ta._val if w_ta is not None else True,
        }
        if dtype is not None:
            ref_kw["dtype"] = eff_dtype
        if mean_given:
            ref_kw["mean"] = _unwrap_plain(mean_arg)
        ref_val = np.var(src._val, **ref_kw)

        dummy_out: np.ndarray | None = None
        if out_ta is not None:
            dummy_out = np.empty_like(out_ta._val)
            out_kw = dict(ref_kw)
            out_kw["out"] = dummy_out
            np.var(src._val, **out_kw)

        if mean_given:
            arrmean: Any = mean_arg
        else:
            mean_sum = src._reduce_gen(
                _replay.RED_SUM, axis=axis, dtype=eff_dtype, out=None,
                keepdims=True, initial=_NO_VALUE,
                where=(w_ta if w_ta is not None else True), keep_array=True,
            )
            assert isinstance(mean_sum, TracedArray)
            mean_quot = mean_sum._generic_binary_ufunc(np.true_divide, rcount_kd)
            arrmean = _emit_checked_cast_to(self._tracer, mean_quot, eff_dtype)

        diff = src._generic_binary_ufunc(np.subtract, arrmean)
        if np.issubdtype(diff._val.dtype, np.complexfloating):
            re_part = diff.real
            im_part = diff.imag
            sq = re_part._generic_binary_ufunc(np.multiply, re_part)._generic_binary_ufunc(
                np.add, im_part._generic_binary_ufunc(np.multiply, im_part),
            )
        else:
            sq = diff._generic_unary_ufunc(np.square)

        if out_ta is not None:
            assert dummy_out is not None
            # As `numpy._core._methods._var` does: reduce the squared deviations into `out`, and divide there.
            ss_ta = sq._reduce_gen(
                _replay.RED_SUM, axis=axis, dtype=ss_dtype, out=out_ta,
                keepdims=keepdims, initial=_NO_VALUE,
                where=(w_ta if w_ta is not None else True), keep_array=True,
            )
            assert isinstance(ss_ta, TracedArray)
            if is_dyn_cnt:
                assert isinstance(rcount_kd, TracedArray)
                rcount_out = rcount_kd if keepdims else rcount_kd.reshape(ss_ta._val.shape)
                denom: Any = rcount_out._generic_binary_ufunc(np.subtract, ddof_val)
            else:
                denom = rcount_kd - ddof_val
            quot = ss_ta._generic_binary_ufunc(np.true_divide, denom)
            _emit_checked_cast_to(self._tracer, quot, np.dtype(out_ta._val.dtype), out_ta=out_ta)
            out_ta._val[...] = dummy_out
            return out_ta
        ss_ta = sq._reduce_gen(
            _replay.RED_SUM, axis=axis, dtype=ss_dtype, out=None,
            keepdims=keepdims, initial=_NO_VALUE,
            where=(w_ta if w_ta is not None else True), keep_array=True,
        )
        assert isinstance(ss_ta, TracedArray)
        if is_dyn_cnt:
            assert isinstance(rcount_kd, TracedArray)
            rcount_out = rcount_kd if keepdims else rcount_kd.reshape(ss_ta._val.shape)
            denom = rcount_out._generic_binary_ufunc(np.subtract, ddof_val)
        else:
            denom = rcount_kd - ddof_val
        quot = ss_ta._generic_binary_ufunc(np.true_divide, denom)
        res_ta = _in_numpy_order(_emit_checked_cast_to(self._tracer, quot, ret_dtype), ref_val)
        return _scalar_or_array_return(self._tracer, res_ta, isinstance(ref_val, np.generic))

    def _generic_reduce(
        self,
        subop: int,
        axis: int | None,
        keepdims: bool,
    ) -> TracedArray | _TracedScalar:
        """Record a sum, mean or variance over the last axis or all elements of an array or strided view."""
        if self._tracer.current_mode() == "plain":
            func = {
                _replay.RED_SUM: np.sum, _replay.RED_MEAN: np.mean,
                _replay.RED_VAR: np.var,
            }[subop]
            return func(self._val, axis=axis, keepdims=keepdims)
        if self._transposed:
            raise _TraceAbort("reduction on transposed shared-buffer flag unsupported")
        typenum = _dtype_to_typenum(self._val.dtype)
        if self._val.dtype not in (np.float32, np.float64):
            raise _TraceAbort(f"reduction unsupported for dtype {self._val.dtype}")
        if self._val.size == 0:
            raise _TraceAbort("reduction of an empty array")
        if axis is None:
            if not self._val.flags.c_contiguous:
                raise _TraceAbort("all-element reduction on non-contiguous input unsupported")
            func = {
                _replay.RED_SUM: np.sum,
                _replay.RED_MEAN: np.mean,
                _replay.RED_VAR: np.var,
            }[subop]
            out_val = func(self._val, axis=None, keepdims=keepdims)
        else:
            norm = axis + self._val.ndim if axis < 0 else axis
            if norm != self._val.ndim - 1:
                raise _TraceAbort(f"reduction axis {axis} unsupported")
            func = {
                _replay.RED_SUM: np.sum,
                _replay.RED_MEAN: np.mean,
                _replay.RED_VAR: np.var,
            }[subop]
            out_val = func(self._val, axis=axis, keepdims=keepdims)
        scalar_out = isinstance(out_val, np.generic) or (isinstance(out_val, np.ndarray) and out_val.ndim == 0)
        out_arr = np.asarray(out_val, order="C")
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_arr)
        axis_mask = ((1 << self._val.ndim) - 1) if axis is None else (1 << (int(axis) + self._val.ndim if int(axis) < 0 else int(axis)))
        flags = _replay.RED_FLAG_KEEPDIMS if keepdims else 0
        self._tracer.emit({
            "opcode": _replay.OP_REDUCE,
            "subop": subop,
            "in_bufs": (self._buf_id, -1),
            "out": out_buf,
            "n": axis_mask,
            "k": flags,
            "in_typenums": (typenum,),
            "out_typenum": typenum,
        })
        if scalar_out:
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_BUF_TO_SCALAR,
                "in_bufs": (out_buf,),
                "out": sid,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        return _in_numpy_order(TracedArray(out_arr, self._tracer, out_buf), out_val)

    def _argmin(
        self,
        subop: int,
        axis: Any = None,
        out: Any = None,
        keepdims: bool = False,
    ) -> _TracedInt | TracedArray:
        """Record `argmin`/`argmax` over all elements or any single axis."""
        if self._tracer.current_mode() == "plain":
            func = np.argmin if subop == _replay.ARG_MIN else np.argmax
            kw: dict[str, Any] = {"axis": axis, "keepdims": keepdims}
            if out is not None:
                kw["out"] = _unwrap_plain(out)
            return func(self._val, **kw)
        _check_keepdims(keepdims)
        src = self._as_view()
        if src._val.ndim > MAX_DIMS:
            raise _TraceAbort("argmin input exceeds MAX_DIMS")
        typenum = _dtype_to_typenum(src._val.dtype)
        if src._val.size == 0:
            raise _TraceAbort("argmin/argmax on empty array raises ValueError")
        if axis is not None:
            if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
                raise _TraceAbort(f"argmin axis {axis} unsupported")
            norm_axis = int(axis) + src._val.ndim if int(axis) < 0 else int(axis)
            if not (0 <= norm_axis < src._val.ndim):
                raise _TraceAbort(f"argmin axis {axis} out of bounds")
        else:
            norm_axis = -1

        func = np.argmin if subop == _replay.ARG_MIN else np.argmax

        # Scalar fast path preserves `_TracedInt` for dynamic indexing (e.g. `other[a.argmin()]`).
        if out is None and not keepdims and (norm_axis < 0 or src._val.ndim == 1):
            out_val = func(src._val)
            slot = self._tracer.new_dyn_slot(int(src._val.size))
            self._tracer.emit({
                "opcode": _replay.OP_ARGMIN,
                "subop": subop,
                "in_bufs": (src._buf_id,),
                "dyn_idx": slot,
                "k": _replay.ARGMIN_FLAG_DYN_OUT,
                "in_typenums": (typenum,),
            })
            return _TracedInt(int(out_val), self._tracer, slot, np_scalar=True)

        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, TracedArray):
                raise _TraceAbort("argmin out must be a TracedArray")
            out_ta = out._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            _dtype_to_typenum(out_ta._val.dtype)

        ref_val = func(src._val, axis=axis, keepdims=bool(keepdims))

        dummy_out: np.ndarray | None = None
        if out_ta is not None:
            dummy_out = np.empty_like(out_ta._val)
            func(src._val, axis=axis, keepdims=bool(keepdims), out=dummy_out)
            src = src._materialize_if_overlapping(out_ta, allow_identical_view=False)

        ref_arr = np.asarray(ref_val, dtype=np.int64, order="C")

        int64_t = _dtype_to_typenum(np.dtype(np.int64))
        direct_out = out_ta is not None and _dtype_to_typenum(np.dtype(out_ta._val.dtype)) == int64_t
        if direct_out:
            assert out_ta is not None
            dst_buf = out_ta._buf_id
        else:
            dst_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, ref_arr)

        self._tracer.emit({
            "opcode": _replay.OP_ARGMIN,
            "subop": subop,
            "in_bufs": (src._buf_id,),
            "out": dst_buf,
            "n": norm_axis,
            "k": _replay.ARGMIN_FLAG_KEEPDIMS if keepdims else 0,
            "in_typenums": (typenum,),
        })

        if out_ta is not None:
            assert dummy_out is not None
            if not direct_out:
                self._tracer.emit({
                    "opcode": _replay.OP_CAST,
                    "in_bufs": (dst_buf,),
                    "out": out_ta._buf_id,
                    "in_typenums": (int64_t,),
                    "out_typenum": _dtype_to_typenum(np.dtype(out_ta._val.dtype)),
                })
            out_ta._val[...] = dummy_out
            return out_ta
        res = _in_numpy_order(TracedArray(ref_arr, self._tracer, dst_buf), ref_val)
        return _scalar_or_array_return(self._tracer, res, isinstance(ref_val, np.generic))

    def argmin(self, axis: Any = None, out: Any = None, *, keepdims: bool = False) -> _TracedInt | TracedArray:
        """Record `arr.argmin(axis=..., out=..., keepdims=...)`."""
        return self._argmin(_replay.ARG_MIN, axis=axis, out=out, keepdims=keepdims)

    def argmax(self, axis: Any = None, out: Any = None, *, keepdims: bool = False) -> _TracedInt | TracedArray:
        """Record `arr.argmax(axis=..., out=..., keepdims=...)`."""
        return self._argmin(_replay.ARG_MAX, axis=axis, out=out, keepdims=keepdims)

    def _can_use_legacy_reduce_last(self, axis: Any) -> bool:
        """Return True if `self` and `axis` match the existing `FAST_RED_LAST` fast path."""
        if self._transposed or self._val.dtype not in (np.float32, np.float64):
            return False
        if axis is None:
            return bool(self._val.flags.c_contiguous)
        if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
            return False
        norm = int(axis) + self._val.ndim if int(axis) < 0 else int(axis)
        return (
            self._val.ndim > 0
            and norm == self._val.ndim - 1
            and self._val.strides[-1] == self._val.dtype.itemsize
        )

    def sum(
        self,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: Any = _NO_VALUE,
        where: Any = True,
    ) -> TracedArray | _TracedScalar:
        """Record `arr.sum(axis=..., dtype=..., out=..., keepdims=..., initial=..., where=...)`."""
        dtype = _dtype_of(dtype)
        if self._tracer.current_mode() == "plain":
            kw: dict[str, Any] = {"axis": axis, "dtype": dtype, "out": _unwrap_plain(out), "keepdims": keepdims}
            if initial is not _NO_VALUE:
                kw["initial"] = _unwrap_plain(initial)
            if where is not True:
                kw["where"] = _unwrap_plain(where)
            return self._val.sum(**kw)
        _check_keepdims(keepdims)
        if (self._len_dyn_idx >= 0 and axis is None and not keepdims
                and dtype is None and out is None and initial is _NO_VALUE and where is True):
            in_t = _dtype_to_typenum(self._val.dtype)
            out_val = self._val.sum()
            out_t = _dtype_to_typenum(out_val.dtype)
            sid = self._tracer.new_scalar()
            op_d: dict[str, Any] = {
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_SUM,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (in_t,),
                "out_typenum": out_t,
            }
            if out_t != _replay.NPY_DOUBLE:
                op_d["ufunc"] = np.add
            self._tracer.emit(op_d)
            return _TracedScalar(out_val, self._tracer, sid)
        if dtype is not None or out is not None or initial is not _NO_VALUE or where is not True:
            return self._reduce_gen(_replay.RED_SUM, axis, dtype, out, keepdims, initial, where)
        old = (not self._view and not self._transposed and self._val.dtype == np.float64
               and self._val.flags.c_contiguous)
        if not old:
            if self._can_use_legacy_reduce_last(axis):
                return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
            return self._reduce_gen(_replay.RED_SUM, axis, dtype, out, keepdims, initial, where)
        if axis is None:
            if keepdims:
                return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
            self._require_contiguous_f64()
            out_val = self._val.sum()
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_SUM,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": (1 << self._val.ndim) - 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (_replay.NPY_DOUBLE,),
                "out_typenum": _replay.NPY_DOUBLE,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        if (self._val.ndim != 2 or not isinstance(axis, (int, np.integer))
                or isinstance(axis, bool)):
            if self._can_use_legacy_reduce_last(axis):
                return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
            return self._reduce_gen(_replay.RED_SUM, axis, dtype, out, keepdims, initial, where)
        M, N = self._val.shape
        norm_axis = int(axis) + 2 if int(axis) < 0 else int(axis)
        if norm_axis not in (0, 1):
            return self._reduce_gen(_replay.RED_SUM, axis, dtype, out, keepdims, initial, where)
        out_val = self._val.sum(axis=axis, keepdims=keepdims)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        self._tracer.emit({
            "opcode": _replay.OP_REDUCE,
            "subop": _replay.RED_SUM,
            "ufunc": np.add,
            "in_bufs": (self._buf_id, -1),
            "out": out_buf,
            "n": 1 << norm_axis,
            "k": _replay.RED_FLAG_KEEPDIMS if keepdims else 0,
            "in_typenums": (_replay.NPY_DOUBLE,),
            "out_typenum": _replay.NPY_DOUBLE,
        })
        return TracedArray(out_val, self._tracer, out_buf)

    def mean(
        self,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        keepdims: bool = False,
        *,
        where: Any = True,
    ) -> TracedArray | _TracedScalar:
        """Record `arr.mean(axis=..., dtype=..., out=..., keepdims=..., where=...)`."""
        dtype = _dtype_of(dtype)
        if self._tracer.current_mode() == "plain":
            kw: dict[str, Any] = {"axis": axis, "dtype": dtype, "out": _unwrap_plain(out), "keepdims": keepdims}
            if where is not True:
                kw["where"] = _unwrap_plain(where)
            return self._val.mean(**kw)
        _check_keepdims(keepdims)
        if (self._len_dyn_idx >= 0 and axis is None and not keepdims
                and dtype is None and out is None and where is True
                and self._val.dtype in (np.float64, np.float32)):
            in_t = _dtype_to_typenum(self._val.dtype)
            if self._val.size == 0:
                raise _TraceAbort("empty dynamic mean during trace")
            out_val = self._val.mean()
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_MEAN,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (in_t,),
                "out_typenum": in_t,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        if dtype is not None or out is not None or where is not True:
            return self._mean_gen(axis, dtype, out, keepdims, where)
        if (axis is None and not keepdims and not self._view and not self._transposed
                and self._val.dtype == np.float64 and self._val.flags.c_contiguous
                and self._val.size > 0):
            self._require_contiguous_f64()
            out_val = self._val.mean()
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_MEAN,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": (1 << self._val.ndim) - 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (_replay.NPY_DOUBLE,),
                "out_typenum": _replay.NPY_DOUBLE,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        if self._can_use_legacy_reduce_last(axis):
            return self._generic_reduce(_replay.RED_MEAN, axis, keepdims)
        return self._mean_gen(axis, dtype, out, keepdims, where)

    def max(
        self,
        axis: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: Any = _NO_VALUE,
        where: Any = True,
    ) -> TracedArray | _TracedScalar:
        """Record `arr.max(axis=..., out=..., keepdims=..., initial=..., where=...)`."""
        if self._tracer.current_mode() == "plain":
            kw: dict[str, Any] = {"axis": axis, "out": _unwrap_plain(out), "keepdims": keepdims}
            if initial is not _NO_VALUE:
                kw["initial"] = _unwrap_plain(initial)
            if where is not True:
                kw["where"] = _unwrap_plain(where)
            return self._val.max(**kw)
        _check_keepdims(keepdims)
        if (self._len_dyn_idx >= 0 and axis is None and not keepdims
                and out is None and initial is _NO_VALUE and where is True):
            if self._val.size == 0:
                raise _TraceAbort("empty dynamic max during trace")
            in_t = _dtype_to_typenum(self._val.dtype)
            out_val = self._val.max()
            sid = self._tracer.new_scalar()
            op_d = {
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_MAX,
                "ufunc": np.maximum,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (in_t,),
                "out_typenum": in_t,
            }
            self._tracer.emit(op_d)
            return _TracedScalar(out_val, self._tracer, sid)
        return self._reduce_gen(_replay.RED_MAX, axis, None, out, keepdims, initial, where)

    def min(
        self,
        axis: Any = None,
        out: Any = None,
        keepdims: bool = False,
        initial: Any = _NO_VALUE,
        where: Any = True,
    ) -> TracedArray | _TracedScalar:
        """Record `arr.min(axis=..., out=..., keepdims=..., initial=..., where=...)`."""
        if self._tracer.current_mode() == "plain":
            kw: dict[str, Any] = {"axis": axis, "out": _unwrap_plain(out), "keepdims": keepdims}
            if initial is not _NO_VALUE:
                kw["initial"] = _unwrap_plain(initial)
            if where is not True:
                kw["where"] = _unwrap_plain(where)
            return self._val.min(**kw)
        _check_keepdims(keepdims)
        if (self._len_dyn_idx >= 0 and axis is None and not keepdims
                and out is None and initial is _NO_VALUE and where is True):
            if self._val.size == 0:
                raise _TraceAbort("empty dynamic min during trace")
            in_t = _dtype_to_typenum(self._val.dtype)
            out_val = self._val.min()
            sid = self._tracer.new_scalar()
            op_d = {
                "opcode": _replay.OP_REDUCE,
                "subop": _replay.RED_MIN,
                "ufunc": np.minimum,
                "in_bufs": (self._buf_id, -1),
                "out": sid,
                "n": 1,
                "k": _replay.RED_FLAG_SCALAR_OUT,
                "in_typenums": (in_t,),
                "out_typenum": in_t,
            }
            self._tracer.emit(op_d)
            return _TracedScalar(out_val, self._tracer, sid)
        return self._reduce_gen(_replay.RED_MIN, axis, None, out, keepdims, initial, where)

    def var(
        self,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        ddof: Any = 0,
        keepdims: bool = False,
        *,
        where: Any = True,
        mean: Any = _NO_VALUE,
    ) -> TracedArray | _TracedScalar:
        """Record `arr.var(axis=..., dtype=..., out=..., ddof=..., keepdims=..., ...)`."""
        dtype = _dtype_of(dtype)
        if self._tracer.current_mode() == "plain":
            kw: dict[str, Any] = {"axis": axis, "dtype": dtype, "out": _unwrap_plain(out), "ddof": ddof, "keepdims": keepdims}
            if where is not True:
                kw["where"] = _unwrap_plain(where)
            if mean is not _NO_VALUE:
                kw["mean"] = _unwrap_plain(mean)
            return self._val.var(**kw)
        _check_keepdims(keepdims)
        if (dtype is not None or out is not None or ddof != 0 or where is not True
                or mean is not _NO_VALUE):
            return self._var_gen(axis, dtype, out, ddof, keepdims, where, mean)
        if self._can_use_legacy_reduce_last(axis):
            return self._generic_reduce(_replay.RED_VAR, axis, keepdims)
        return self._var_gen(axis, dtype, out, ddof, keepdims, where, mean)

    def __le__(self, other: Any) -> Any:
        """Record `arr <= scalar` as a symbolic mask, or a bool comparison for other dtypes."""
        if self._tracer.current_mode() == "plain":
            return self._val <= _unwrap_plain(other)
        if (not self._view and not self._transposed and self._len_dyn_idx < 0
                and self._val.dtype == np.float64
                and self._val.ndim > 0
                and self._val.flags.c_contiguous and type(other) in (int, float)):
            self._require_contiguous_f64()
            return _TracedMask(self._val <= other, self._tracer, self._buf_id, "le", float(other))
        return self._elementwise(np.less_equal, other)

    def __lt__(self, other: Any) -> Any:
        """Record `arr < other` as a bool array."""
        return self._elementwise(np.less, other)

    def __gt__(self, other: Any) -> Any:
        """Record `arr > other` as a bool array."""
        return self._elementwise(np.greater, other)

    def __ge__(self, other: Any) -> Any:
        """Record `arr >= other` as a bool array."""
        return self._elementwise(np.greater_equal, other)

    def __eq__(self, other: Any) -> Any:
        """Record `arr == other` as a bool array."""
        return self._elementwise(np.equal, other)

    def __ne__(self, other: Any) -> Any:
        """Record `arr != other` as a bool array."""
        return self._elementwise(np.not_equal, other)

    def _check_dyn_index(self, expr: _TracedInt, dim: int) -> None:
        """Prove an affine dynamic index stays in [0, dim) across active loop iterations.

        Args:
            expr: Traced affine index expression.
            dim: Axis length.

        Raises:
            _LoopCaptureFailed or _TraceAbort: When bounds cannot be proven.
        """
        if not expr._terms:
            if not (0 <= expr._const < dim):
                raise _TraceAbort("index out of bounds")
            return
        if expr._concrete() < 0:
            if self._tracer.capture_loops and self._tracer.loop_frames:
                raise _LoopCaptureFailed("negative dynamic index")
            raise _TraceAbort("negative dynamic index unsupported")
        frames = {f.dyn_idx: (f.start, f.count) for f in self._tracer.loop_frames
                  if f.mode in ("record", "validate") and not f.nested}
        # Include nested validation frames too (their start/count are authoritative).
        for f in self._tracer.loop_frames:
            frames[f.dyn_idx] = (f.start, f.count)
        if len(expr._terms) > MAX_DIM_TERMS:
            if self._tracer.capture_loops and self._tracer.loop_frames:
                raise _LoopCaptureFailed("dynamic index exceeds MAX_DIM_TERMS")
            raise _TraceAbort("dynamic index exceeds MAX_DIM_TERMS")
        lo = hi = expr._const
        for slot, coeff in expr._terms:
            span = frames.get(slot)
            if span is None:
                if self._tracer.capture_loops and self._tracer.loop_frames:
                    raise _LoopCaptureFailed("dynamic index not bounded by a loop")
                raise _TraceAbort("dynamic index not bounded by a loop")
            start, count = span
            first, last = start, start + count - 1
            if coeff >= 0:
                lo += coeff * first
                hi += coeff * last
            else:
                lo += coeff * last
                hi += coeff * first
        if lo < 0 or hi >= dim:
            if self._tracer.capture_loops and self._tracer.loop_frames:
                raise _LoopCaptureFailed("dynamic index may leave array bounds")
            raise _TraceAbort("dynamic index may leave array bounds")

    def _index_exprs(self, parts: tuple[Any, ...]) -> tuple[tuple[int, tuple[tuple[int, int], ...]], ...]:
        """Convert static/dynamic integer index parts into `(const, terms)` expressions.

        Args:
            parts: Integer or `_TracedInt` per axis.

        Returns:
            One `(const, terms)` pair per axis.
        """
        out: list[tuple[int, tuple[tuple[int, int], ...]]] = []
        for part, dim in zip(parts, self._val.shape):
            if isinstance(part, _TracedInt):
                self._check_dyn_index(part, int(dim))
                out.append((int(part._const), tuple(part._terms)))
            else:
                idx = int(part)
                if idx < 0:
                    idx += int(dim)
                if not (0 <= idx < int(dim)):
                    raise _TraceAbort("index out of bounds")
                out.append((idx, ()))
        return tuple(out)

    def _dynamic_get(self, key: Any) -> Any:
        """Record dynamic scalar reads or dynamic row/strided views with loop indices.

        Args:
            key: Index key containing at least one `_TracedInt`.

        Returns:
            A `_TracedScalar` for a full N-D element read, or a `TracedArray` view.
        """
        if self._transposed:
            return self._as_view()._dynamic_get(key)
        parts_in = key if isinstance(key, tuple) else (key,)
        if len(parts_in) > self._val.ndim:
            raise _TraceAbort("too many indices")
        parts = list(parts_in) + [slice(None)] * (self._val.ndim - len(parts_in))
        if all(_is_index(p) for p in parts):
            exprs = self._index_exprs(tuple(parts))
            normalized = []
            for part, dim in zip(parts, self._val.shape):
                if isinstance(part, _TracedInt):
                    normalized.append(part._concrete())
                else:
                    idx = int(part)
                    normalized.append(idx + int(dim) if idx < 0 else idx)
            out_val = self._val[tuple(normalized)]
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_GET_ELEM,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "idx_exprs": exprs,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        # Mixed integer/slice indexing produces a strided/offset view whose offset is affine in loop vars.
        concrete_parts = []
        for part, dim in zip(parts, self._val.shape):
            if isinstance(part, slice):
                if any(isinstance(bound, FailClosed) for bound in (part.start, part.stop, part.step)):
                    if self._tracer.capture_loops and self._tracer.loop_frames:
                        raise _LoopCaptureFailed("slice bound depends on loop index")
                    raise _TraceAbort("dynamic slice bounds unsupported")
                concrete_parts.append(part)
            elif isinstance(part, _TracedInt):
                if any(term for _, term in part._terms):
                    self._check_dyn_index(part, int(dim))
                concrete_parts.append(part._concrete())
            elif _is_index(part):
                concrete_parts.append(int(part))
            else:
                raise _TraceAbort(f"unsupported dynamic __getitem__ key part {type(part)}")
        view_val = self._val[tuple(concrete_parts)]
        if not isinstance(view_val, np.ndarray):
            raise _TraceAbort(f"unsupported dynamic __getitem__ result {type(view_val)}")
        offset_const = 0
        term_map: dict[int, int] = {}
        for part, dim, stride in zip(parts, self._val.shape, self._val.strides):
            if isinstance(part, slice):
                start, stop, step = part.indices(int(dim))
                del stop, step
                offset_const += int(start) * int(stride)
            elif isinstance(part, _TracedInt):
                self._check_dyn_index(part, int(dim))
                offset_const += int(part._const) * int(stride)
                for slot, coeff in part._terms:
                    term_map[slot] = term_map.get(slot, 0) + int(coeff) * int(stride)
            else:
                offset_const += (int(part) + (int(dim) if part < 0 else 0)) * int(stride)
        terms = tuple(sorted((slot, coeff) for slot, coeff in term_map.items() if coeff))
        if len(terms) > MAX_DIM_TERMS:
            if self._tracer.capture_loops and self._tracer.loop_frames:
                raise _LoopCaptureFailed("dynamic view exceeds MAX_DIM_TERMS")
            raise _TraceAbort("dynamic view exceeds MAX_DIM_TERMS")
        bid = self._tracer.new_view(self._buf_id, self._val, view_val, offset_const, dyn_terms=terms)
        return TracedArray(view_val, self._tracer, bid, view=True)

    @staticmethod
    def _expand_ellipsis(key: Any, ndim: int) -> tuple[Any, ...]:
        """Expand an `Ellipsis` in a basic-index tuple into `slice(None)` entries.

        Args:
            key: Raw `__getitem__` / `__setitem__` key.
            ndim: Rank of the indexed array.

        Returns:
            Expanded tuple of index parts.
        """
        parts = key if isinstance(key, tuple) else (key,)
        n_ell = sum(1 for p in parts if p is Ellipsis)
        if n_ell == 0:
            return parts
        if n_ell > 1:
            raise _TraceAbort("multiple ellipses unsupported")
        n_axes = sum(1 for p in parts if p is not Ellipsis and p is not None)
        missing = max(ndim - n_axes, 0)
        expanded: list[Any] = []
        for p in parts:
            if p is Ellipsis:
                expanded.extend([slice(None)] * missing)
            else:
                expanded.append(p)
        return tuple(expanded)

    def _take_axis(self, idx: TracedArray, axis: int, indexed: bool = False) -> TracedArray:
        """Record 1-axis integer-array gather `np.take(self, idx, axis=axis)`.

        Args:
            idx: Integer `TracedArray` (`int32` or `int64`) of indices.
            axis: Axis along which elements are gathered.
            indexed: True when the program wrote `a[..., idx]`, whose result
                NumPy may lay out in another memory order.

        Returns:
            Gathered `TracedArray`.
        """
        src = self._as_view()
        if idx._transposed:
            idx = idx._as_view()
        if idx._val.dtype not in (np.int32, np.int64):
            raise _TraceAbort(f"take index dtype {idx._val.dtype} unsupported")
        norm_ax = axis + src._val.ndim if axis < 0 else axis
        if not (0 <= norm_ax < src._val.ndim):
            raise _TraceAbort("take axis out of bounds")
        out_val = _check_c_order(np.take(src._val, idx._val, axis=norm_ax))
        if out_val.ndim > MAX_DIMS:
            raise _TraceAbort("take result exceeds MAX_DIMS")
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        src._tracer.emit({
            "opcode": _replay.OP_TAKE_AXIS,
            "in_bufs": (src._buf_id, idx._buf_id),
            "out": out_buf,
            "m": norm_ax,
        })
        res = TracedArray(out_val, src._tracer, out_buf)
        if indexed:
            real = src._val[(slice(None),) * norm_ax + (idx._val,)]
            if real.base is not None:
                # NumPy puts the axis of the index first and returns a view with the axes in their places.
                view = _new_base(src._tracer, real)._typed_view(real)
                src._tracer.check_writable(view._buf_id)
                src._tracer.emit({"opcode": _replay.OP_COPY, "in_bufs": (out_buf,), "out": view._buf_id})
                return view
            if not real.flags.c_contiguous:
                ordered = _new_result(src._tracer, real)
                src._tracer.emit({"opcode": _replay.OP_COPY, "in_bufs": (out_buf,), "out": ordered._buf_id})
                return ordered
        return res

    def __getitem__(self, key: Any) -> Any:
        """Record supported indexing patterns, masks, integer gathers, and static/strided views."""
        if self._tracer.current_mode() == "plain":
            return self._val[_unwrap_plain(key)]

        # Pattern 1: probs[np.arange(n), y] on contiguous float64 (keeps scatter-add fusion).
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], _TracedArange)
            and isinstance(key[1], TracedArray)
            and not self._view and not self._transposed
            and self._val.dtype == np.float64 and self._val.flags.c_contiguous
            and self._val.ndim == 2
            and key[0]._n == self._val.shape[0]
            and key[1]._val.ndim == 1
            and key[1]._val.dtype == np.int64
            and key[1]._val.shape[0] == self._val.shape[0]
        ):
            self._require_contiguous_f64()
            M, N = self._val.shape
            out_val = self._val[key[0]._val, key[1]._val]
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_GATHER_2D,
                "in_bufs": (self._buf_id, -1, key[1]._buf_id),
                "out": out_buf,
            })
            return TracedArray(
                out_val,
                self._tracer,
                out_buf,
                gather_meta=(self._buf_id, key[1]._buf_id, M, N),
            )
        # Pattern 2: ps[t][targets[t], 0] -> scalar
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], _TracedInt)
            and key[0]._dyn_idx is not None
            and type(key[1]) is int
            and self._val.ndim == 2
            and not self._view and self._val.flags.c_contiguous
        ):
            self._require_contiguous()
            M, N = self._val.shape
            col = key[1] + N if key[1] < 0 else key[1]
            if not (0 <= col < N):
                raise _TraceAbort("column index out of bounds")
            self._tracer.record_dyn_bound(key[0]._dyn_idx, M)
            out_val = self._val[key[0]._concrete(), col]
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_GET_ELEM,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "dyn_idx": key[0]._dyn_idx,
                "n": M,
                "k": N,
                "m": col,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        # Pattern 3: dy[targets[t]] on (M, 1) -> _TracedDynRowView for `dy[k] -= 1`
        if (isinstance(key, _TracedInt) and key._dyn_idx is not None
                and not self._view and self._val.flags.c_contiguous
                and self._val.ndim == 2 and self._val.shape[1] == 1):
            self._require_contiguous_f64()
            self._tracer.record_dyn_bound(key._dyn_idx, self._val.shape[0])
            return _TracedDynRowView(self._val[key._concrete()], self._tracer, self._buf_id,
                                     key._dyn_idx, self._val.shape[0])
        # Pattern 4: symbols[im] on a 1D array -> typed scalar via dynamic index
        if (isinstance(key, _TracedInt) and key._dyn_idx is not None and self._val.ndim == 1
                and not self._view and self._val.flags.c_contiguous):
            self._require_contiguous()
            self._tracer.record_dyn_bound(key._dyn_idx, self._val.shape[0])
            out_val = self._val[key._concrete()]
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_GET_ELEM,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "dyn_idx": key._dyn_idx,
                "n": self._val.shape[0],
                "k": 1,
                "m": 0,
            })
            return _TracedScalar(out_val, self._tracer, sid)

        def _has_dyn(obj: Any) -> bool:
            """Return True when `obj` contains a `_TracedInt` anywhere inside."""
            if isinstance(obj, _TracedInt):
                return True
            if isinstance(obj, tuple):
                return any(_has_dyn(x) for x in obj)
            if isinstance(obj, slice):
                return _has_dyn(obj.start) or _has_dyn(obj.stop) or _has_dyn(obj.step)
            return False

        if _has_dyn(key):
            return self._dynamic_get(key)

        src = self._as_view()

        # Boolean mask indexing -> OP_BM_COMPRESS with dynamic active length.
        if isinstance(key, _TracedMask):
            mask_ta = key._materialize()
            if mask_ta._val.shape != src._val.shape or src._len_dyn_idx != mask_ta._len_dyn_idx:
                raise _TraceAbort("boolean mask shape mismatch")
            if (src._val.flags.c_contiguous and mask_ta._val.flags.c_contiguous
                    and mask_ta._val.shape == src._val.shape
                    and src._len_dyn_idx == mask_ta._len_dyn_idx
                    and src._val.dtype.itemsize in (1, 4, 8, 16)):
                return self._emit_compress(src, mask_ta)
            return _TracedMaskedSlice(src._val[mask_ta._val], src, mask_ta)
        if isinstance(key, TracedArray) and key._val.dtype == np.bool_:
            mask_ta = key._as_view()
            if (mask_ta._val.ndim == 0 or mask_ta._val.shape != src._val.shape
                    or src._len_dyn_idx != mask_ta._len_dyn_idx):
                # Two lengths that depend on the data may be equal in this call only.
                raise _TraceAbort("boolean mask shape mismatch")
            if (src._val.flags.c_contiguous and mask_ta._val.flags.c_contiguous
                    and mask_ta._val.shape == src._val.shape
                    and src._len_dyn_idx == mask_ta._len_dyn_idx
                    and src._val.dtype.itemsize in (1, 4, 8, 16)):
                return self._emit_compress(src, mask_ta)
            return _TracedMaskedSlice(src._val[mask_ta._val], src, mask_ta)

        # 2D paired integer gather: a[row_idx, col_idx] across all dtypes and strides.
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and src._val.ndim == 2
            and isinstance(key[0], (TracedArray, _TracedArange))
            and isinstance(key[1], (TracedArray, _TracedArange))
        ):
            r_raw, c_raw = key
            r_val = r_raw._val
            c_val = c_raw._val
            if (r_val.ndim == 1 and c_val.ndim == 1 and r_val.shape[0] == c_val.shape[0]
                    and r_val.dtype in (np.int32, np.int64) and c_val.dtype in (np.int32, np.int64)):
                if isinstance(r_raw, _TracedArange) and r_raw._n != src._val.shape[0]:
                    raise _TraceAbort("arange row index size mismatch")
                if isinstance(c_raw, _TracedArange) and c_raw._n != src._val.shape[1]:
                    raise _TraceAbort("arange col index size mismatch")
                r_bid = -1 if isinstance(r_raw, _TracedArange) else r_raw._as_view()._buf_id
                c_bid = -1 if isinstance(c_raw, _TracedArange) else c_raw._as_view()._buf_id
                out_val = src._val[r_val, c_val]
                out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
                src._tracer.emit({
                    "opcode": _replay.OP_GATHER_2D,
                    "in_bufs": (src._buf_id, r_bid, c_bid),
                    "out": out_buf,
                })
                return TracedArray(out_val, src._tracer, out_buf)

        # 1-axis integer-array gather: a[idx] or a[:, ..., idx, ..., :].
        if isinstance(key, TracedArray) and key._val.dtype in (np.int32, np.int64):
            return src._take_axis(key, 0, indexed=True)
        if isinstance(key, tuple):
            exp_key = src._expand_ellipsis(key, src._val.ndim)
            arr_positions = [i for i, p in enumerate(exp_key)
                             if isinstance(p, TracedArray) and p._val.dtype in (np.int32, np.int64)]
            if (len(arr_positions) == 1
                    and len(exp_key) <= src._val.ndim
                    and all(i == arr_positions[0] or (isinstance(p, slice) and p == slice(None))
                            for i, p in enumerate(exp_key))):
                ax = arr_positions[0]
                return src._take_axis(exp_key[ax], ax, indexed=True)

        # Generic static basic indexing (including Ellipsis and None/np.newaxis) -> strided view.
        def _basic(part: Any) -> bool:
            """Say whether a key part is basic integer, slice, Ellipsis, or newaxis indexing."""
            return part is Ellipsis or part is None or isinstance(part, slice) or (
                isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_, _TracedInt))
            )

        if isinstance(key, tuple):
            basic = all(_basic(part) for part in key)
        else:
            basic = _basic(key)
        if not basic:
            raise _TraceAbort(f"unsupported __getitem__ key {type(key)}")
        view_val = src._val[key]
        if isinstance(view_val, np.generic):
            exp_parts = src._expand_ellipsis(key, src._val.ndim)
            if len(exp_parts) != src._val.ndim or not all(
                    isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_))
                    for part in exp_parts):
                raise _TraceAbort("static scalar indexing requires one integer per axis")
            if src._val.ndim == 0:
                ta = src
            else:
                slices = []
                for part, dim in zip(exp_parts, src._val.shape):
                    idx = int(part)
                    if idx < 0:
                        idx += dim
                    if not (0 <= idx < dim):
                        raise _TraceAbort("static scalar index out of bounds")
                    slices.append(slice(idx, idx + 1))
                elem_view = src._val[tuple(slices)]
                ta = src._typed_view(elem_view)
            sid = src._tracer.new_scalar()
            src._tracer.emit({
                "opcode": _replay.OP_BUF_TO_SCALAR,
                "in_bufs": (ta._buf_id,),
                "out": sid,
            })
            return _TracedScalar(view_val, src._tracer, sid)
        if not isinstance(view_val, np.ndarray):
            raise _TraceAbort(f"unsupported __getitem__ result {type(view_val)}")
        return src._typed_view(view_val)

    def _emit_compress(self, src: TracedArray, mask_ta: TracedArray) -> TracedArray:
        """Emit `OP_BM_COMPRESS` for `src[mask_ta]`, reusing the mask's cached length slot."""
        tracer = src._tracer
        epoch = tracer.mutation_epoch
        cached = mask_ta._compress_len_cache
        if cached is not None and cached[0] == epoch:
            out_len = cached[1]
        else:
            out_len = tracer.new_dyn_slot(0)
            mask_ta._compress_len_cache = (epoch, out_len, tracer.writes_to(mask_ta._buf_id))
        src_t = _dtype_to_typenum(src._val.dtype)
        out_val = src._val[mask_ta._val]
        out_buf = tracer.new_dynamic_buf(src_t, src._capacity, out_len)
        tracer.emit({
            "opcode": _replay.OP_BM_COMPRESS,
            "in_bufs": (src._buf_id, mask_ta._buf_id),
            "out": out_buf,
            "dyn_idx": int(out_len),
        })
        return TracedArray(
            out_val,
            tracer,
            out_buf,
            len_dyn_idx=out_len,
            mask_slice=(src, mask_ta),
        )

    def _dynamic_set(self, key: Any, value: Any) -> bool:
        """Record a scalar element write with affine loop-dependent indices.

        Args:
            key: Full N-D integer/`_TracedInt` index key.
            value: `_TracedScalar` or plain scalar value.

        Returns:
            True when recorded, False when the key/value is not a full dynamic element write.
        """
        parts = key if isinstance(key, tuple) else (key,)
        if len(parts) != self._val.ndim:
            return False
        if not all(_is_index(p) for p in parts):
            return False
        is_scalar = isinstance(value, _TracedScalar)
        is_plain = _is_plain_scalar(value)
        if not (is_scalar or is_plain):
            return False
        self._tracer.check_writable(self._buf_id)
        exprs = self._index_exprs(tuple(parts))
        concrete = []
        for part, dim in zip(parts, self._val.shape):
            if isinstance(part, _TracedInt):
                concrete.append(part._concrete())
            else:
                idx = int(part)
                concrete.append(idx + int(dim) if idx < 0 else idx)
        value_val = value._val if is_scalar else value
        self._val[tuple(concrete)] = value_val
        if is_scalar:
            self._tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "out": self._buf_id,
                "in_scalar0": value._scalar_id,
                "idx_exprs": exprs,
            })
        else:
            target_t = _dtype_to_typenum(self._val.dtype)
            self._tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "out": self._buf_id,
                "in_scalar0": -1,
                "c0v": _cast_scalar(value, target_t),
                "c0_typenum": target_t,
                "idx_exprs": exprs,
            })
        return True

    def _static_write(self, key: Any, value: Any) -> bool:
        """Record a static scalar assignment on any dtype, including on a strided view or 0-D array.

        Args:
            key: Index expression.
            value: Assigned `_TracedScalar` or plain scalar.

        Returns:
            True when the assignment was recorded, False when it is not a
            static scalar write and should go through the other patterns.
        """
        parts = self._expand_ellipsis(key, self._val.ndim)
        if len(parts) != self._val.ndim or not all(
                isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_, _TracedInt))
                for part in parts):
            return False
        is_scalar = isinstance(value, _TracedScalar)
        is_plain = _is_plain_scalar(value)
        if not (is_scalar or is_plain):
            return False
        if self._val.ndim == 0:
            self._tracer.check_writable(self._buf_id)
            ta = self
        else:
            slices = []
            for part, dim in zip(parts, self._val.shape):
                idx = int(part)
                if idx < 0:
                    idx += dim
                if not (0 <= idx < dim):
                    raise _TraceAbort("static index out of bounds")
                slices.append(slice(idx, idx + 1))
            self._tracer.check_writable(self._buf_id)
            elem_view = self._val[tuple(slices)]
            ta = self._typed_view(elem_view)
        if is_scalar:
            self._val[key] = value._val
            self._tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "in_scalar0": value._scalar_id,
                "out": ta._buf_id,
                "m": 0,
            })
        else:
            self._val[key] = value
            target_t = _dtype_to_typenum(self._val.dtype)
            self._tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "in_scalar0": -1,
                "c0v": _cast_scalar(value, target_t),
                "c0_typenum": target_t,
                "out": ta._buf_id,
                "m": 0,
            })
        return True

    def _is_view_at(self, key: Any, info: Any) -> bool:
        """Say whether a view is `self[key]` for every value of the loop indices.

        Args:
            key: A key that holds a traced integer.
            info: Description of the view (a `replay_ir._BufInfo`).

        Returns:
            True when the two have the same offset expression and layout.
        """
        own = self._dynamic_get(key)
        if not isinstance(own, TracedArray):
            return False
        other = self._tracer.bufs[own._buf_id]
        return ((other.parent, other.offset, other.dyn_terms, other.shape, other.strides)
                == (info.parent, info.offset, info.dyn_terms, info.shape, info.strides))

    def _assign_where(self, mask: TracedArray, source: TracedArray) -> None:
        """Record `self[mask] = source[mask]`.

        Args:
            mask: Boolean array of the same shape.
            source: Array of the same shape.
        """
        self._tracer.check_writable(self._buf_id)
        src = source._materialize_if_overlapping(self, allow_identical_view=True)
        mask = self._mask_of_write(mask)
        dst_t = _dtype_to_typenum(self._val.dtype)
        src_bid = src._cast_operand(dst_t)
        self._val[mask._val] = source._val[mask._val]
        self._tracer.emit({
            "opcode": _replay.OP_WHERE,
            "in_bufs": (mask._buf_id, src_bid, self._buf_id),
            "out": self._buf_id,
            "out_typenum": dst_t,
        })

    def _index_array(self, key: TracedArray) -> TracedArray:
        """Return an index or mask array that a write to this array does not change.

        Args:
            key: The array in the key.

        Returns:
            The array itself, or a copy when it shares memory with this one.
        """
        return key._materialize_if_overlapping(self, allow_identical_view=False)

    def __setitem__(self, key: Any, value: Any) -> None:
        """Record supported in-place indexed assignments."""
        if self._tracer.current_mode() == "plain":
            self._val[_unwrap_plain(key)] = _unwrap_plain(value)
            return
        if self._transposed:
            self._as_view().__setitem__(key, value)
            return
        if self._len_dyn_idx >= 0:
            raise _TraceAbort("assignment into an array whose length depends on the data")
        _check_real_target(np.asarray(_unwrap_plain(value)).dtype, self._val.dtype)
        if isinstance(value, _TracedInt):
            value = _index_operand(self._tracer, value, self._val.dtype)
        if isinstance(value, _TracedFloat):
            if not np.issubdtype(self._val.dtype, np.inexact):
                raise _TraceAbort("a Python float stored as an integer")
            value = value._as_scalar()

        # Masked slice augmented-assignment writeback (`a[m] += s`) or `a[m] = b[m]`.
        if isinstance(value, TracedArray) and value._mask_slice is not None:
            m_target, m_mask = value._mask_slice
            key_mask = key._materialize() if isinstance(key, _TracedMask) else key
            usable, update = value._selection_update()
            if (usable and isinstance(key_mask, TracedArray) and key_mask._val.dtype == np.bool_
                    and not key_mask._transposed and key_mask._buf_id == m_mask._buf_id
                    and m_target._val.shape == self._val.shape):
                same = m_target._buf_id == self._buf_id
                if same and update is None:
                    self._require_writable()
                    return
                if same and _record_masked_update(self, key_mask, *update):
                    return
                if update is None:
                    self._assign_where(key_mask, m_target)
                    return

        if isinstance(value, _TracedMaskedSlice):
            mask_ta = key._materialize() if isinstance(key, _TracedMask) else key
            if (not isinstance(mask_ta, TracedArray) or mask_ta._as_view()._buf_id != value._mask._buf_id
                    or not value._is_current()):
                raise _TraceAbort("a masked selection assigned through another mask")
            same = value._target._buf_id == self._buf_id
            if value._pending is not None:
                if not same or not _record_masked_update(self, value._mask, *value._pending):
                    raise _TraceAbort("unsupported operation on a masked selection")
                value._stored = True
                return
            if same:
                self._require_writable()
                return
            if value._target._val.shape != self._val.shape:
                raise _TraceAbort("shape mismatch in a[m] = b[m]")
            self._assign_where(value._mask, value._target)
            return

        # Augmented assignment writeback (`a[i, 1:-1] += e`) and slice/broadcast/cast copies.
        key_parts = key if isinstance(key, tuple) else (key,)
        has_dyn_key = any(isinstance(p, _TracedInt) for p in key_parts)
        is_mask_key = isinstance(key, _TracedMask) or (
            isinstance(key, TracedArray) and key._val.dtype == np.bool_
        )
        if isinstance(value, TracedArray) and not is_mask_key:
            val_ta = value._as_view()
            try:
                target = self._val[_unwrap_plain(key)]
            except Exception as error:  # noqa: BLE001 - unsupported keys fall through to the patterns below
                pass_on_foreign(error)
                target = None
            val_buf = self._tracer.bufs[val_ta._buf_id]
            # Only a key that is the same on every call names the same elements on every call.
            is_inplace_writeback = (
                (_is_fixed_key(key) and val_ta._moving_buf() == self._moving_buf())
                or (has_dyn_key and bool(val_buf.dyn_terms)
                    and val_buf.parent == self._buf_id and val_buf.mutated)
            )
            if (is_inplace_writeback
                    and isinstance(target, np.ndarray)
                    and target.dtype == val_ta._val.dtype
                    and target.shape == val_ta._val.shape
                    and target.strides == val_ta._val.strides
                    and target.__array_interface__["data"][0] == val_ta._val.__array_interface__["data"][0]
                    and (not has_dyn_key or self._is_view_at(key, val_buf))):
                self._require_writable()
                return
            if isinstance(target, np.ndarray) and all(_is_basic_part(p) for p in key_parts):
                target_ta = self.__getitem__(key)
                if isinstance(target_ta, TracedArray) and target_ta._view:
                    try:
                        bshape = np.broadcast_shapes(target_ta._val.shape, val_ta._val.shape)
                    except ValueError:
                        bshape = None
                    if bshape == target_ta._val.shape:
                        self._tracer.check_writable(target_ta._buf_id)
                        src = val_ta._assignment_source(target_ta)
                        dst_t = _dtype_to_typenum(target_ta._val.dtype)
                        src_bid = src._cast_operand(dst_t)
                        target_ta._val[...] = val_ta._val
                        self._tracer.emit({
                            "opcode": _replay.OP_COPY,
                            "in_bufs": (src_bid,),
                            "out": target_ta._buf_id,
                        })
                        return

        if self._dynamic_set(key, value):
            return
        if self._static_write(key, value):
            return

        # Pattern 1: dhidden[hidden <= 0] = 0 (fast path on contiguous float64)
        if (not self._view and self._val.dtype == np.float64 and self._val.flags.c_contiguous
                and isinstance(key, _TracedMask) and key._op == "le" and _is_plain_number(value)):
            if key._val.shape != self._val.shape:
                raise _TraceAbort("mask shape mismatch")
            key._check_current()
            self._tracer.check_writable(self._buf_id)
            self._val[key._val] = value
            self._tracer.emit({
                "opcode": _replay.OP_MASK_ASSIGN,
                "subop": _replay.MASK_ZERO_LE,
                "in_bufs": (key._cond_buf,),
                "out": self._buf_id,
                "n": self._val.size,
                "c0": key._threshold,
                "c1": float(value),
            })
            return

        # General boolean mask assignment: a[mask] = scalar or compressed array (all dtypes/views).
        if is_mask_key:
            mask_ta = key._materialize() if isinstance(key, _TracedMask) else key._as_view()
            if mask_ta._val.ndim == 0 or mask_ta._val.shape != self._val.shape:
                raise _TraceAbort("mask shape mismatch")
            count = mask_ta._compress_len_cache
            mask_ta = self._mask_of_write(mask_ta)
            if isinstance(value, TracedArray):
                if (not self._val.flags.c_contiguous or not mask_ta._val.flags.c_contiguous
                        or mask_ta._val.shape != self._val.shape
                        or value._len_dyn_idx < 0
                        or self._val.dtype.itemsize not in (1, 4, 8, 16)):
                    raise _TraceAbort("boolean mask assignment with array value unsupported")
                if count is None or count[1] != value._len_dyn_idx or count[2] != self._tracer.writes_to(
                        mask_ta._buf_id):
                    raise _TraceAbort("the mask may select another number of elements than the value has")
                self._tracer.check_writable(self._buf_id)
                dst_t = _dtype_to_typenum(self._val.dtype)
                val_bid = value._cast_operand(dst_t)
                self._val[mask_ta._val] = value._val
                self._tracer.emit({
                    "opcode": _replay.OP_BM_MASKFILL,
                    "subop": _replay.BM_VAL_COMPRESSED,
                    "in_bufs": (mask_ta._buf_id, val_bid),
                    "out": self._buf_id,
                })
                return
            if not (isinstance(value, _TracedScalar) or _is_plain_scalar(value)):
                raise _TraceAbort("boolean mask assignment with non-scalar value unsupported")
            self._tracer.check_writable(self._buf_id)
            val_obj = value._val if isinstance(value, _TracedScalar) else value
            self._val[mask_ta._val] = val_obj
            op_dict: dict[str, Any] = {
                "opcode": _replay.OP_MASK_ASSIGN,
                "subop": _replay.MASK_SET,
                "in_bufs": (mask_ta._buf_id,),
                "out": self._buf_id,
            }
            if isinstance(value, _TracedScalar):
                op_dict["in_scalar0"] = value._scalar_id
            else:
                target_t = _dtype_to_typenum(self._val.dtype)
                op_dict["in_scalar0"] = -1
                op_dict["c0v"] = _cast_scalar(value, target_t)
                op_dict["c0_typenum"] = target_t
            self._tracer.emit(op_dict)
            return

        # 2D paired integer scatter: dst[row_idx, col_idx] = val.
        if (isinstance(key, tuple) and len(key) == 2 and self._val.ndim == 2
                and isinstance(key[0], TracedArray) and isinstance(key[1], TracedArray)
                and key[0]._val.ndim == 1 and key[1]._val.ndim == 1
                and key[0]._val.dtype in (np.int32, np.int64)
                and key[1]._val.dtype in (np.int32, np.int64)):
            row_ta = self._index_array(key[0])
            col_ta = self._index_array(key[1])
            if (row_ta._len_dyn_idx >= 0 or col_ta._len_dyn_idx >= 0):
                if row_ta._len_dyn_idx != col_ta._len_dyn_idx:
                    raise _TraceAbort("2D scatter index dynamic length mismatch")
            elif row_ta._val.shape != col_ta._val.shape:
                raise _TraceAbort("2D scatter index shape mismatch")
            self._tracer.check_writable(self._buf_id)
            dst_t = _dtype_to_typenum(self._val.dtype)
            if isinstance(value, _TracedScalar) or _is_plain_scalar(value):
                val_obj = value._val if isinstance(value, _TracedScalar) else value
                self._val[row_ta._val, col_ta._val] = val_obj
                op_dict = {
                    "opcode": _replay.OP_SCATTER_2D,
                    "in_bufs": (row_ta._buf_id, col_ta._buf_id, -1),
                    "out": self._buf_id,
                }
                if isinstance(value, _TracedScalar):
                    op_dict["in_scalar0"] = value._scalar_id
                else:
                    op_dict["in_scalar0"] = -1
                    op_dict["c0v"] = _cast_scalar(value, dst_t)
                    op_dict["c0_typenum"] = dst_t
                self._tracer.emit(op_dict)
                return
            if isinstance(value, TracedArray) and value._val.ndim == 1:
                if row_ta._len_dyn_idx >= 0 or value._len_dyn_idx >= 0:
                    if value._len_dyn_idx != row_ta._len_dyn_idx:
                        raise _TraceAbort("2D scatter value dynamic length mismatch")
                elif value._val.shape != row_ta._val.shape and value._val.shape != (1,):
                    raise _TraceAbort("2D scatter value shape mismatch")
                src = value._materialize_if_overlapping(self, allow_identical_view=False)
                src_bid = src._cast_operand(dst_t)
                self._val[row_ta._val, col_ta._val] = value._val
                self._tracer.emit({
                    "opcode": _replay.OP_SCATTER_2D,
                    "in_bufs": (row_ta._buf_id, col_ta._buf_id, src_bid),
                    "out": self._buf_id,
                })
                return
            raise _TraceAbort(f"unsupported 2D scatter value {type(value)}")

        # Axis-0 integer-array scatter: a[idx] = val.
        if isinstance(key, TracedArray) and key._val.dtype in (np.int32, np.int64) and key._val.ndim == 1:
            if self._val.ndim < 1:
                raise _TraceAbort("scatter on 0-D array unsupported")
            idx_ta = self._index_array(key)
            self._tracer.check_writable(self._buf_id)
            dst_t = _dtype_to_typenum(self._val.dtype)
            if isinstance(value, _TracedScalar) or _is_plain_scalar(value):
                val_obj = value._val if isinstance(value, _TracedScalar) else value
                self._val[idx_ta._val] = val_obj
                op_dict = {
                    "opcode": _replay.OP_SCATTER,
                    "in_bufs": (idx_ta._buf_id, -1),
                    "out": self._buf_id,
                }
                if isinstance(value, _TracedScalar):
                    op_dict["in_scalar0"] = value._scalar_id
                else:
                    op_dict["in_scalar0"] = -1
                    op_dict["c0v"] = _cast_scalar(value, dst_t)
                    op_dict["c0_typenum"] = dst_t
                self._tracer.emit(op_dict)
                return
            if isinstance(value, TracedArray):
                src = value._materialize_if_overlapping(self, allow_identical_view=False)
                expected_shape = (idx_ta._val.shape[0],) + self._val.shape[1:]
                try:
                    bshape = np.broadcast_shapes(expected_shape, src._val.shape)
                except ValueError as exc:
                    raise _TraceAbort("scatter value shape mismatch") from exc
                if bshape != expected_shape:
                    raise _TraceAbort("scatter value shape expands target")
                src_bid = src._cast_operand(dst_t)
                self._val[idx_ta._val] = value._val
                self._tracer.emit({
                    "opcode": _replay.OP_SCATTER,
                    "in_bufs": (idx_ta._buf_id, src_bid),
                    "out": self._buf_id,
                })
                return
            raise _TraceAbort(f"unsupported scatter value {type(value)}")

        # Basic-index slice scalar fill: a[1::2] = scalar, a[...] = 0.0, etc.
        if (isinstance(value, _TracedScalar) or _is_plain_scalar(value)) and not has_dyn_key:
            def _basic_set(part: Any) -> bool:
                """Say whether a key part is basic slice/int/Ellipsis/None indexing."""
                return part is Ellipsis or part is None or isinstance(part, slice) or (
                    isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_, _TracedInt))
                )
            basic_k = all(_basic_set(p) for p in key) if isinstance(key, tuple) else _basic_set(key)
            if basic_k:
                target_ta = self.__getitem__(key)
                if isinstance(target_ta, TracedArray):
                    self._tracer.check_writable(target_ta._buf_id)
                    val_obj = value._val if isinstance(value, _TracedScalar) else value
                    target_ta._val[...] = val_obj
                    op_dict = {
                        "opcode": _replay.OP_FILL,
                        "out": target_ta._buf_id,
                    }
                    if isinstance(value, _TracedScalar):
                        op_dict["in_scalar0"] = value._scalar_id
                    else:
                        target_t = _dtype_to_typenum(target_ta._val.dtype)
                        op_dict["in_scalar0"] = -1
                        op_dict["c0v"] = _cast_scalar(value, target_t)
                        op_dict["c0_typenum"] = target_t
                    self._tracer.emit(op_dict)
                    return

        if self._view or not self._val.flags.c_contiguous:
            raise _TraceAbort("in-place indexed assignment on view unsupported")
        self._require_contiguous_f64()
        # Pattern 2: xs[t][inputs[t]] = 1 on (M, 1)
        if (isinstance(key, _TracedInt) and key._dyn_idx is not None and _is_plain_number(value) and self._val.ndim == 2 and self._val.shape[1] == 1):
            self._tracer.check_writable(self._buf_id)
            self._tracer.record_dyn_bound(key._dyn_idx, self._val.shape[0])
            self._val[key._concrete()] = value
            self._tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "subop": _replay.SET_STORE,
                "out": self._buf_id,
                "dyn_idx": key._dyn_idx,
                "n": self._val.shape[0],
                "k": 1,
                "m": 0,
                "c0": float(value),
            })
            return
        # Pattern 3: dy[targets[t]] = _TracedDynRowView (tail of `dy[k] -= 1`)
        if isinstance(key, _TracedInt) and isinstance(value, _TracedDynRowView):
            if value._parent_buf == self._buf_id and value._dyn_idx == key._dyn_idx:
                self._require_writable()
                return
            raise _TraceAbort("mismatched dynamic row view writeback")
        # Pattern 4: dscores[np.arange(n), y] = gathered_and_shifted (tail of `dscores[arange(n), y] -= 1`)
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], _TracedArange)
            and isinstance(key[1], TracedArray)
            and isinstance(value, TracedArray)
            and value._gather_meta is not None
        ):
            src_buf, idx_buf, M, N = value._gather_meta
            usable, update = value._selection_update()
            if usable and src_buf == self._buf_id and idx_buf == key[1]._buf_id and key[0]._n == M:
                if update is None:
                    self._require_writable()
                    return
                ufunc, change = update
                if ufunc in (np.add, np.subtract) and type(change) in (int, float):
                    self._tracer.check_writable(self._buf_id)
                    self._val[key[0]._val, key[1]._val] = value._val
                    self._tracer.emit({
                        "opcode": _replay.OP_SCATTER,
                        "subop": _replay.SCATTER_ADD_2D_ARANGE,
                        "in_bufs": (idx_buf,),
                        "out": self._buf_id,
                        "n": M,
                        "k": N,
                        "c0": float(change) if ufunc is np.add else -float(change),
                    })
                    return
        raise _TraceAbort(f"unsupported __setitem__ key={type(key)}, val={type(value)}")

    # Python arithmetic operators
    def __add__(self, other: Any) -> TracedArray:
        """Record `self + other`."""
        return self._binary_ufunc(np.add, other)

    def __radd__(self, other: Any) -> TracedArray:
        """Record `other + self`."""
        return self._binary_ufunc(np.add, other, reverse=True)

    def __sub__(self, other: Any) -> TracedArray:
        """Record `self - other`."""
        return self._binary_ufunc(np.subtract, other)

    def __rsub__(self, other: Any) -> TracedArray:
        """Record `other - self`."""
        return self._binary_ufunc(np.subtract, other, reverse=True)

    def __mul__(self, other: Any) -> TracedArray:
        """Record `self * other`."""
        return self._binary_ufunc(np.multiply, other)

    def __rmul__(self, other: Any) -> TracedArray:
        """Record `other * self`."""
        return self._binary_ufunc(np.multiply, other, reverse=True)

    def __truediv__(self, other: Any) -> TracedArray:
        """Record `self / other`."""
        return self._binary_ufunc(np.true_divide, other)

    def __rtruediv__(self, other: Any) -> TracedArray:
        """Record `other / self`."""
        return self._binary_ufunc(np.true_divide, other, reverse=True)

    def _power(self, other: Any, inplace: bool) -> Any:
        """Record `self ** other` or `self **= other` with the ufunc NumPy calls for it.

        Args:
            other: The exponent.
            inplace: True for `self **= other`.

        Returns:
            The result, or `self`.
        """
        if self._tracer.current_mode() == "plain":
            if inplace:
                self._val **= _unwrap_plain(other)
                return self
            return self._val ** _unwrap_plain(other)
        if isinstance(other, TracedArray) and other._val.ndim > 0:
            return self._inplace(np.power, other) if inplace else self._binary_ufunc(np.power, other)
        if not _is_plain_scalar(other):
            raise _TraceAbort("a power that depends on the data")
        ufunc, n_inputs = _power_ufunc(self._val.dtype, self._val.ndim == 0, other, inplace)
        if n_inputs == 2:
            return self._inplace(ufunc, other) if inplace else self._binary_ufunc(ufunc, other)
        if inplace:
            return self._generic_unary_ufunc(ufunc, out_ta=self)
        return self._unary_ufunc(ufunc)

    def __pow__(self, other: Any) -> Any:
        """Record `self ** other`."""
        return self._power(other, inplace=False)

    def __ipow__(self, other: Any) -> Any:
        """Record `self **= other`."""
        return self._power(other, inplace=True)

    def __rpow__(self, other: Any) -> TracedArray:
        """Record `other ** self`."""
        return self._binary_ufunc(np.power, other, reverse=True)

    def __floordiv__(self, other: Any) -> TracedArray:
        """Record `self // other`."""
        return self._binary_ufunc(np.floor_divide, other)

    def __rfloordiv__(self, other: Any) -> TracedArray:
        """Record `other // self`."""
        return self._binary_ufunc(np.floor_divide, other, reverse=True)

    def __ifloordiv__(self, other: Any) -> TracedArray:
        """Record `self //= other`."""
        return self._inplace(np.floor_divide, other)

    def __mod__(self, other: Any) -> TracedArray:
        """Record `self % other`."""
        return self._binary_ufunc(np.remainder, other)

    def __rmod__(self, other: Any) -> TracedArray:
        """Record `other % self`."""
        return self._binary_ufunc(np.remainder, other, reverse=True)

    def __imod__(self, other: Any) -> TracedArray:
        """Record `self %= other`."""
        return self._inplace(np.remainder, other)

    def __and__(self, other: Any) -> TracedArray:
        """Record `self & other`."""
        return self._binary_ufunc(np.bitwise_and, other)

    def __rand__(self, other: Any) -> TracedArray:
        """Record `other & self`."""
        return self._binary_ufunc(np.bitwise_and, other, reverse=True)

    def __iand__(self, other: Any) -> TracedArray:
        """Record `self &= other`."""
        return self._inplace(np.bitwise_and, other)

    def __or__(self, other: Any) -> TracedArray:
        """Record `self | other`."""
        return self._binary_ufunc(np.bitwise_or, other)

    def __ror__(self, other: Any) -> TracedArray:
        """Record `other | self`."""
        return self._binary_ufunc(np.bitwise_or, other, reverse=True)

    def __ior__(self, other: Any) -> TracedArray:
        """Record `self |= other`."""
        return self._inplace(np.bitwise_or, other)

    def __xor__(self, other: Any) -> TracedArray:
        """Record `self ^ other`."""
        return self._binary_ufunc(np.bitwise_xor, other)

    def __rxor__(self, other: Any) -> TracedArray:
        """Record `other ^ self`."""
        return self._binary_ufunc(np.bitwise_xor, other, reverse=True)

    def __ixor__(self, other: Any) -> TracedArray:
        """Record `self ^= other`."""
        return self._inplace(np.bitwise_xor, other)

    def __lshift__(self, other: Any) -> TracedArray:
        """Record `self << other`."""
        return self._binary_ufunc(np.left_shift, other)

    def __rlshift__(self, other: Any) -> TracedArray:
        """Record `other << self`."""
        return self._binary_ufunc(np.left_shift, other, reverse=True)

    def __ilshift__(self, other: Any) -> TracedArray:
        """Record `self <<= other`."""
        return self._inplace(np.left_shift, other)

    def __rshift__(self, other: Any) -> TracedArray:
        """Record `self >> other`."""
        return self._binary_ufunc(np.right_shift, other)

    def __rrshift__(self, other: Any) -> TracedArray:
        """Record `other >> self`."""
        return self._binary_ufunc(np.right_shift, other, reverse=True)

    def __irshift__(self, other: Any) -> TracedArray:
        """Record `self >>= other`."""
        return self._inplace(np.right_shift, other)

    def __neg__(self) -> TracedArray:
        """Record `-self`."""
        return self._unary_ufunc(np.negative)

    def __pos__(self) -> TracedArray:
        """Record `+self`."""
        return self._unary_ufunc(np.positive)

    def __invert__(self) -> TracedArray:
        """Record `~self`."""
        return self._unary_ufunc(np.invert)

    def __abs__(self) -> TracedArray:
        """Record `abs(self)` via `np.absolute`."""
        return self._unary_ufunc(np.absolute)

    def __matmul__(self, other: Any) -> TracedArray:
        """Record `self @ other`."""
        return self._matmul(other)

    def _emit_bool_reduce(self, bm_subop: int, out_dtype: np.dtype) -> _TracedScalar:
        """Emit `OP_BM_REDUCE` for a contiguous boolean array (count_nonzero/any/all)."""
        src = self._as_view()
        if src._val.dtype != np.dtype(np.bool_) or not src._val.flags.c_contiguous:
            raise _TraceAbort("bitmask reduce requires contiguous bool array")
        out_val = (
            np.int64(np.count_nonzero(src._val)) if bm_subop == _replay.BM_RED_COUNT
            else np.bool_(np.any(src._val)) if bm_subop == _replay.BM_RED_ANY
            else np.bool_(np.all(src._val))
        )
        sid = src._tracer.new_scalar()
        src._tracer.emit({
            "opcode": _replay.OP_BM_REDUCE,
            "subop": int(bm_subop),
            "in_bufs": (src._buf_id,),
            "out": sid,
            "out_typenum": _dtype_to_typenum(out_dtype),
        })
        return _TracedScalar(out_val, src._tracer, sid)

    def any(self, axis: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = True) -> Any:
        """Record `arr.any()` for contiguous boolean arrays (axis=None)."""
        if self._tracer.current_mode() == "plain":
            return self._val.any(axis=axis, out=_unwrap_plain(out), keepdims=keepdims, where=_unwrap_plain(where))
        _check_keepdims(keepdims)
        if (axis is None and out is None and not keepdims and where is True
                and self._val.dtype == np.dtype(np.bool_) and self._val.flags.c_contiguous):
            return self._emit_bool_reduce(_replay.BM_RED_ANY, np.dtype(np.bool_))
        raise _TraceAbort("unsupported any() arguments")

    def all(self, axis: Any = None, out: Any = None, keepdims: bool = False, *, where: Any = True) -> Any:
        """Record `arr.all()` for contiguous boolean arrays (axis=None)."""
        if self._tracer.current_mode() == "plain":
            return self._val.all(axis=axis, out=_unwrap_plain(out), keepdims=keepdims, where=_unwrap_plain(where))
        _check_keepdims(keepdims)
        if (axis is None and out is None and not keepdims and where is True
                and self._val.dtype == np.dtype(np.bool_) and self._val.flags.c_contiguous):
            return self._emit_bool_reduce(_replay.BM_RED_ALL, np.dtype(np.bool_))
        raise _TraceAbort("unsupported all() arguments")

    def _inplace(self, ufunc: Any, other: Any) -> TracedArray:
        """Record `self op= other`, and remember it when this array is a selection.

        Args:
            ufunc: The binary ufunc of the operator.
            other: The right operand.

        Returns:
            `self`.
        """
        is_selection = self._mask_slice is not None or self._gather_meta is not None
        self._binary_ufunc(ufunc, other, inplace=True)
        if is_selection and self._tracer.current_mode() != "plain":
            scalar = isinstance(other, (_TracedScalar, _TracedFloat)) or _is_plain_scalar(other)
            self._update = (ufunc, other) if scalar and self._update is None else None
        return self

    def __iadd__(self, other: Any) -> TracedArray:
        """Record `self += other`."""
        return self._inplace(np.add, other)

    def __isub__(self, other: Any) -> TracedArray:
        """Record `self -= other`."""
        return self._inplace(np.subtract, other)

    def __imul__(self, other: Any) -> TracedArray:
        """Record `self *= other`."""
        return self._inplace(np.multiply, other)

    def __itruediv__(self, other: Any) -> TracedArray:
        """Record `self /= other`."""
        return self._inplace(np.true_divide, other)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Intercept NumPy ufunc calls on `TracedArray`."""
        if self._tracer.current_mode() == "plain":
            out = kwargs.get("out")
            result = _plain_ufunc(ufunc, method, inputs, kwargs)
            if out is not None and len(out) == 1 and isinstance(out[0], TracedArray):
                return out[0]
            return result
        if method != "__call__":
            raise _TraceAbort(f"unsupported ufunc method {ufunc}.{method}")
        out = kwargs.pop("out", None)
        if kwargs:
            raise _TraceAbort(f"unsupported ufunc kwargs {kwargs}")
        if ufunc is np.matmul and out is None and len(inputs) == 2:
            if not isinstance(inputs[0], TracedArray):
                raise _TraceAbort("matmul lhs not traced")
            return inputs[0]._matmul(inputs[1])
        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, tuple) or len(out) != 1 or not isinstance(out[0], TracedArray):
                raise _TraceAbort("unsupported ufunc out= target")
            out_ta = out[0]
        if len(inputs) == 1:
            if out_ta is None:
                return self._unary_ufunc(ufunc)
            return self._generic_unary_ufunc(ufunc, out_ta=out_ta)
        if len(inputs) == 2:
            lhs, rhs = inputs
            if out_ta is None:
                if lhs is self:
                    return self._binary_ufunc(ufunc, rhs)
                return self._binary_ufunc(ufunc, lhs, reverse=True)
            if lhs is self:
                return self._generic_binary_ufunc(ufunc, rhs, out_ta=out_ta)
            return self._generic_binary_ufunc(ufunc, lhs, reverse=True, out_ta=out_ta)
        raise _TraceAbort(f"unsupported ufunc call {ufunc} (out={out is not None})")

    def __array_function__(self, func: Any, types_tuple: Any, args: tuple, kwargs: dict) -> Any:
        """Intercept NumPy array functions (`np.dot`, `np.sum`, `np.copy`, `np.clip`, etc.)."""
        return _dispatch_traced_np_func(self._tracer, func, args, kwargs)


def _dot(left: Any, right: Any) -> TracedArray:
    """Record `np.dot` of two matrices as a matrix product.

    `np.dot` and `@` call the same BLAS routines except when the inner length is 1.

    Args:
        left: Left operand.
        right: Right operand.

    Returns:
        The product.
    """
    if not isinstance(left, TracedArray) or not isinstance(right, TracedArray):
        raise _TraceAbort("unsupported np.dot operands")
    a, b = left._val, right._val
    if a.ndim != 2 or b.ndim != 2:
        raise _TraceAbort("np.dot of arrays that are not matrices")
    if np.issubdtype(a.dtype, np.inexact) or np.issubdtype(b.dtype, np.inexact):
        # Another layout or a mixture of types takes `np.dot` past BLAS.
        plain = all(m.flags.c_contiguous or m.flags.f_contiguous for m in (a, b))
        if a.dtype != b.dtype or not plain:
            raise _TraceAbort("np.dot of matrices that BLAS does not take")
        if a.shape[1] == 1 and 1 in (a.shape[0], b.shape[1]):
            raise _TraceAbort("np.dot of a vector and a single number")
    keep_zero_sign = False
    if a.dtype == np.float64 and a.shape[1] == 1:
        # Some BLAS routines store a * b, which can be -0, where `@` adds it to +0. Which one runs
        # depends on the shapes and the layout.
        negative = np.signbit(np.dot(np.full_like(a, -1.0), np.zeros_like(b)))
        keep_zero_sign = bool(negative.all())
        if negative.any() and not keep_zero_sign:
            raise _TraceAbort("np.dot of a column and a row, whose zeros differ in sign")
    return left._matmul(right, keep_zero_sign)


def _check_clip_runs(actual: list[tuple[str, Any, int]], loop_in: tuple[int, ...] | list[int], result: np.ndarray) -> None:
    """Refuse a `np.clip` whose elements NumPy divides into runs that the tape does not follow.

    The loop of `clip` has one path for a run whose bounds do not change and another for all else, and the two choose
    another zero when a bound and the element are zeros of different sign. NumPy converts a bound inside its iterator,
    in pieces, and a tape does it before. For a single element NumPy gives steps of zero to some shapes only.

    Args:
        actual: Kind, value and type number of the array and the two bounds.
        loop_in: Type numbers that the loop reads.
        result: The clipped array.

    Raises:
        _TraceAbort: When an array is a bound and the runs are not known.
    """
    if all(kind != "array" for kind, _, _ in actual[1:]):
        return
    if result.size == 1:
        raise _TraceAbort("np.clip of one element with an array as a bound")
    arrays = [(operand._val, typenum, wanted) for (kind, operand, typenum), wanted in zip(actual, loop_in)
              if kind == "array"]
    if (any(typenum != wanted for _, typenum, wanted in arrays)
            and any(value.shape != result.shape for value, _, _ in arrays)):
        raise _TraceAbort("np.clip that converts an array and repeats a bound")


def _dispatch_traced_np_func(tracer: _Tracer, func: Any, args: tuple, kwargs: dict) -> Any:
    """Handle high-level NumPy functions during dual execution.

    Args:
        tracer: Active trace recorder.
        func: The NumPy function being called.
        args: Positional arguments.
        kwargs: Keyword arguments.

    Returns:
        Traced result (`TracedArray`, `_TracedScalar`, `_TracedArange`, etc.).
    """
    args = tuple(_dtype_of(a) for a in args)
    kwargs = {k: _dtype_of(v) for k, v in kwargs.items()}
    if tracer.current_mode() == "plain":
        plain_args = tuple(_unwrap_plain(a) for a in args)
        plain_kwargs = {k: _unwrap_plain(v) for k, v in kwargs.items()}
        return func(*plain_args, **plain_kwargs)
    if func is np.array:
        dtype = kwargs.pop("dtype", None)
        copy = kwargs.pop("copy", True)
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.array arguments")
        src = args[0]
        if copy is not None and type(copy) is not bool:
            raise _TraceAbort("np.array with an unusual copy argument")
        if _is_type_of(dtype, src._val):
            # `copy=None` copies only where the type asks for it.
            return src._copy_keep_order() if copy else src
        if copy is False:
            raise _TraceAbort("np.array(copy=False) of another type")
        return src.astype(dtype, copy=True)

    if func is np.asarray:
        dtype = kwargs.pop("dtype", None)
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.asarray arguments")
        src = args[0]
        return src if _is_type_of(dtype, src._val) else src.astype(dtype, copy=False)

    if func is np.dot:
        if kwargs or len(args) != 2:
            raise _TraceAbort("unsupported np.dot signature")
        return _dot(*args)

    if func is np.sum:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.sum arguments")
        return args[0].sum(*args[1:], **kwargs)

    if func is np.mean:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.mean arguments")
        return args[0].mean(*args[1:], **kwargs)

    if func is np.max or func is np.amax:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.max arguments")
        return args[0].max(*args[1:], **kwargs)

    if func is np.min or func is np.amin:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.min arguments")
        return args[0].min(*args[1:], **kwargs)

    if func is np.var:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.var arguments")
        # The function has a second name for `ddof`, which the method does not know.
        if "correction" in kwargs:
            if "ddof" in kwargs or len(args) > 4:
                raise _TraceAbort("np.var with both ddof and correction")
            kwargs["ddof"] = kwargs.pop("correction")
        return args[0].var(*args[1:], **kwargs)

    if func is np.argmin or func is np.argmax:
        if len(args) < 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.argmin arguments")
        return args[0].argmin(*args[1:], **kwargs) if func is np.argmin else args[0].argmax(*args[1:], **kwargs)

    if func is np.count_nonzero:
        axis = kwargs.pop("axis", None)
        keepdims = kwargs.pop("keepdims", False)
        if kwargs or axis is not None or keepdims or len(args) != 1:
            raise _TraceAbort("unsupported np.count_nonzero arguments")
        src = args[0]
        if isinstance(src, _TracedMask):
            src = src._materialize()
        if not isinstance(src, TracedArray) or src._val.dtype != np.dtype(np.bool_):
            raise _TraceAbort("np.count_nonzero requires bool array")
        if not isinstance(np.count_nonzero(src._val), np.generic):
            raise _TraceAbort("np.count_nonzero returns a Python integer in this NumPy")
        return src._emit_bool_reduce(_replay.BM_RED_COUNT, np.dtype(np.int64))

    if func is np.any:
        if len(args) < 1 or not isinstance(args[0], (TracedArray, _TracedMask)):
            raise _TraceAbort("unsupported np.any arguments")
        src = args[0]._materialize() if isinstance(args[0], _TracedMask) else args[0]
        return src.any(*args[1:], **kwargs)

    if func is np.all:
        if len(args) < 1 or not isinstance(args[0], (TracedArray, _TracedMask)):
            raise _TraceAbort("unsupported np.all arguments")
        src = args[0]._materialize() if isinstance(args[0], _TracedMask) else args[0]
        return src.all(*args[1:], **kwargs)

    if func is np.flatnonzero or func is np.nonzero:
        if kwargs or len(args) != 1:
            raise _TraceAbort(f"unsupported {func.__name__} arguments")
        src = args[0]
        if isinstance(src, _TracedMask):
            src = src._materialize()
        if not isinstance(src, TracedArray):
            raise _TraceAbort(f"{func.__name__} requires traced array")
        src = src._as_view()
        if src._val.dtype != np.dtype(np.bool_) or src._val.ndim != 1 or not src._val.flags.c_contiguous:
            raise _TraceAbort(f"{func.__name__} requires 1D contiguous bool array")
        out_val = np.flatnonzero(src._val)
        out_len = tracer.new_dyn_slot(0)
        out_buf = tracer.new_dynamic_buf(_replay.NPY_INT64, src._capacity, out_len)
        tracer.emit({
            "opcode": _replay.OP_BM_NONZERO,
            "in_bufs": (src._buf_id,),
            "out": out_buf,
            "dyn_idx": int(out_len),
        })
        res = TracedArray(out_val, tracer, out_buf, len_dyn_idx=out_len)
        return (res,) if func is np.nonzero else res

    if func is np.compress:
        axis = kwargs.pop("axis", None)
        out = kwargs.pop("out", None)
        if kwargs or out is not None or axis is not None or len(args) != 2:
            raise _TraceAbort("unsupported np.compress arguments")
        cond, arr = args
        if isinstance(cond, _TracedMask):
            cond = cond._materialize()
        if not isinstance(cond, TracedArray) or not isinstance(arr, TracedArray):
            raise _TraceAbort("np.compress requires traced arrays")
        if cond._val.ndim != 1 or arr._val.ndim != 1 or cond._val.dtype != np.dtype(np.bool_):
            raise _TraceAbort("np.compress requires 1D bool mask and 1D array")
        return arr[cond]

    if func is np.linspace:
        if any(isinstance(a, (_TracedInt, _TracedScalar, TracedArray)) for a in args):
            raise _TraceAbort("np.linspace requires static scalar arguments")
        if any(isinstance(v, (_TracedInt, _TracedScalar, TracedArray)) for v in kwargs.values()):
            raise _TraceAbort("np.linspace requires static scalar keyword arguments")
        if kwargs.get("retstep", False):
            raise _TraceAbort("np.linspace(retstep=True) unsupported")
        dtype = kwargs.get("dtype", args[_LINSPACE_DTYPE] if len(args) > _LINSPACE_DTYPE else None)
        for end in (*args[:2], kwargs.get("start"), kwargs.get("stop")):
            if dtype is not None and end is not None:
                _check_real_target(np.asarray(end).dtype, np.dtype(dtype))
        out_val = np.linspace(*args, **kwargs)
        if not isinstance(out_val, np.ndarray):
            raise _TraceAbort("np.linspace did not return an array")
        return _new_constant(tracer, out_val)

    if func is np.tri:
        out_val = np.tri(*args, **kwargs)
        if not isinstance(out_val, np.ndarray):
            raise _TraceAbort("np.tri did not return an array")
        return _new_constant(tracer, out_val)

    if func is np.copy:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.copy arguments")
        return args[0]._copy_keep_order()

    if func is np.real:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.real arguments")
        return args[0].real

    if func is np.imag:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.imag arguments")
        return args[0].imag

    if func is np.take:
        axis = kwargs.pop("axis", None)
        mode = kwargs.pop("mode", "raise")
        out = kwargs.pop("out", None)
        if kwargs or out is not None or mode != "raise" or type(axis) is not int:
            raise _TraceAbort("unsupported np.take arguments")
        if len(args) != 2 or not isinstance(args[0], TracedArray) or not isinstance(args[1], TracedArray):
            raise _TraceAbort("unsupported np.take operands")
        return args[0]._take_axis(args[1], axis)

    if func is np.ndindex:
        if kwargs:
            raise _TraceAbort("unsupported np.ndindex kwargs")
        if any(isinstance(a, (_TracedInt, _TracedScalar, TracedArray)) for a in args):
            raise _TraceAbort("data-dependent np.ndindex")
        return np.ndindex(*args)

    if func is np.ones:
        dtype = np.dtype(kwargs.pop("dtype", np.float64))
        if kwargs or len(args) != 1:
            raise _TraceAbort("unsupported np.ones arguments")
        _dtype_to_typenum(dtype)
        out_val = np.ones(args[0], dtype=dtype)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        t_out = _dtype_to_typenum(dtype)
        tracer.emit({
            "opcode": _replay.OP_FILL,
            "out": out_buf,
            "in_scalar0": -1,
            "c0v": _cast_scalar(1, t_out),
            "c0_typenum": t_out,
        })
        return TracedArray(out_val, tracer, out_buf)

    if func is np.ones_like:
        dtype = kwargs.pop("dtype", None)
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.ones_like arguments")
        src = args[0]
        dt = np.dtype(dtype) if dtype is not None else src._val.dtype
        t_out = _dtype_to_typenum(dt)
        res = _new_result(tracer, np.ones_like(src._static(), dtype=dt))
        tracer.emit({
            "opcode": _replay.OP_FILL,
            "out": res._buf_id,
            "in_scalar0": -1,
            "c0v": _cast_scalar(1, t_out),
            "c0_typenum": t_out,
        })
        return res

    if func is np.full:
        dtype = kwargs.pop("dtype", None)
        if kwargs or len(args) != 2:
            raise _TraceAbort("unsupported np.full arguments")
        shape_arg, fill_val = args
        if isinstance(fill_val, _TracedFloat):
            fill_val = fill_val._as_scalar()
        if not (isinstance(fill_val, _TracedScalar) or _is_plain_scalar(fill_val)):
            raise _TraceAbort("np.full requires scalar fill_value")
        real_fill = fill_val._val if isinstance(fill_val, _TracedScalar) else fill_val
        dt = np.dtype(dtype) if dtype is not None else np.asarray(real_fill).dtype
        _check_real_target(np.asarray(real_fill).dtype, dt)
        t_out = _dtype_to_typenum(dt)
        _check_real_target(np.asarray(real_fill).dtype, dt)
        out_val = np.full(shape_arg, real_fill, dtype=dt)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        op_dict: dict[str, Any] = {"opcode": _replay.OP_FILL, "out": out_buf}
        if isinstance(fill_val, _TracedScalar):
            op_dict["in_scalar0"] = fill_val._scalar_id
        else:
            op_dict["in_scalar0"] = -1
            op_dict["c0v"] = _cast_scalar(fill_val, t_out)
            op_dict["c0_typenum"] = t_out
        tracer.emit(op_dict)
        return TracedArray(out_val, tracer, out_buf)

    if func is np.full_like:
        dtype = kwargs.pop("dtype", None)
        if kwargs or len(args) != 2 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.full_like arguments")
        src, fill_val = args
        if isinstance(fill_val, _TracedFloat):
            fill_val = fill_val._as_scalar()
        if not (isinstance(fill_val, _TracedScalar) or _is_plain_scalar(fill_val)):
            raise _TraceAbort("np.full_like requires scalar fill_value")
        real_fill = fill_val._val if isinstance(fill_val, _TracedScalar) else fill_val
        dt = np.dtype(dtype) if dtype is not None else src._val.dtype
        _check_real_target(np.asarray(real_fill).dtype, dt)
        t_out = _dtype_to_typenum(dt)
        _check_real_target(np.asarray(real_fill).dtype, dt)
        res = _new_result(tracer, np.full_like(src._static(), real_fill, dtype=dt))
        op_dict = {"opcode": _replay.OP_FILL, "out": res._buf_id}
        if isinstance(fill_val, _TracedScalar):
            op_dict["in_scalar0"] = fill_val._scalar_id
        else:
            op_dict["in_scalar0"] = -1
            op_dict["c0v"] = _cast_scalar(fill_val, t_out)
            op_dict["c0_typenum"] = t_out
        tracer.emit(op_dict)
        return res

    if func is np.where:
        if kwargs or len(args) != 3:
            raise _TraceAbort("np.where supports only 3-argument conditional selection")
        cond_raw, x_raw, y_raw = args
        if isinstance(cond_raw, _TracedMask):
            cond_raw = cond_raw._materialize()
        if isinstance(cond_raw, TracedArray):
            cond_ta = cond_raw._as_view()
            cond_bid = cond_ta._cast_operand(_replay.NPY_BOOL)
            c_val = cond_ta._val
        elif isinstance(cond_raw, _TracedScalar):
            c_val = cond_raw._val
            cond_arr = np.empty((), dtype=np.bool_)
            cond_bid = tracer.new_buf(_replay.BUF_SCRATCH, cond_arr)
            tracer.emit({
                "opcode": _replay.OP_SET_ELEM,
                "in_scalar0": cond_raw._scalar_id,
                "out": cond_bid,
                "m": 0,
            })
        elif _is_plain_scalar(cond_raw):
            c_val = bool(cond_raw)
            cond_arr = np.empty((), dtype=np.bool_)
            cond_bid = tracer.new_buf(_replay.BUF_SCRATCH, cond_arr)
            tracer.emit({
                "opcode": _replay.OP_FILL,
                "out": cond_bid,
                "in_scalar0": -1,
                "c0v": _cast_scalar(c_val, _replay.NPY_BOOL),
                "c0_typenum": _replay.NPY_BOOL,
            })
        else:
            raise _TraceAbort(f"unsupported np.where condition {type(cond_raw)}")

        def _unwrap_where_branch(val: Any) -> tuple[Any, Any]:
            """Convert mask/transposed branch operand and return `(traced_or_scalar, concrete)`."""
            if isinstance(val, _TracedMask):
                val = val._materialize()
            if isinstance(val, _TracedInt):
                if not val._np_scalar:
                    raise _LoopCaptureFailed("a Python integer from a loop in np.where")
                val = _dyn_int_to_scalar(tracer, val)
            if isinstance(val, TracedArray):
                ta = val._as_view()
                return ta, ta._val
            if isinstance(val, (_TracedScalar, _TracedFloat)):
                return val, val._val
            if _is_plain_scalar(val):
                return val, val
            raise _TraceAbort(f"unsupported np.where operand {type(val)}")

        x_op, x_val = _unwrap_where_branch(x_raw)
        y_op, y_val = _unwrap_where_branch(y_raw)
        out_val = np.where(c_val, x_val, y_val)
        out_t = _dtype_to_typenum(out_val.dtype)
        res = _new_result(tracer, out_val)
        op_dict = {
            "opcode": _replay.OP_WHERE,
            "out": res._buf_id,
            "out_typenum": out_t,
        }
        in_bufs = [cond_bid]
        for pos, branch in enumerate((x_op, y_op)):
            if isinstance(branch, TracedArray):
                in_bufs.append(branch._cast_operand(out_t))
            elif isinstance(branch, (_TracedScalar, _TracedFloat)):
                in_bufs.append(-1)
                op_dict[f"in_scalar{pos}"] = branch._scalar_id
            else:
                in_bufs.append(-1)
                op_dict[f"c{pos}v"] = _cast_scalar(branch, out_t)
                op_dict[f"c{pos}_typenum"] = out_t
        op_dict["in_bufs"] = tuple(in_bufs)
        tracer.emit(op_dict)
        return res

    if func is np.zeros:
        dtype = np.dtype(np.float64)
        if kwargs:
            dtype = np.dtype(kwargs.get("dtype", np.float64))
            if set(kwargs) - {"dtype"}:
                raise _TraceAbort(f"unsupported np.zeros kwargs {kwargs}")
        if len(args) == 2 and "dtype" not in kwargs:
            dtype = np.dtype(args[1])
        elif len(args) != 1:
            raise _TraceAbort("unsupported np.zeros args")
        _dtype_to_typenum(dtype)
        out_val = np.zeros(args[0], dtype=dtype)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        tracer.emit({
            "opcode": _replay.OP_FILL,
            "out": out_buf,
            "in_scalar0": -1,
            "c0v": _cast_scalar(0, _dtype_to_typenum(out_val.dtype)),
            "c0_typenum": _dtype_to_typenum(out_val.dtype),
        })
        return TracedArray(out_val, tracer, out_buf)

    if func is np.zeros_like:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.zeros_like arguments")
        src = args[0]
        _dtype_to_typenum(src._val.dtype)
        res = _new_result(tracer, np.zeros_like(src._static()))
        tracer.emit({
            "opcode": _replay.OP_FILL,
            "out": res._buf_id,
            "in_scalar0": -1,
            "c0v": _cast_scalar(0, _dtype_to_typenum(src._val.dtype)),
            "c0_typenum": _dtype_to_typenum(src._val.dtype),
        })
        return res

    if func is np.empty:
        dtype = np.dtype(np.float64)
        if kwargs:
            dtype = np.dtype(kwargs.get("dtype", np.float64))
            if set(kwargs) - {"dtype"}:
                raise _TraceAbort(f"unsupported np.empty kwargs {kwargs}")
        _dtype_to_typenum(dtype)
        if len(args) != 1:
            raise _TraceAbort("unsupported np.empty args")
        try:
            out_val = np.empty(args[0], dtype=dtype)
        except (TypeError, ValueError) as exc:
            raise _TraceAbort(f"unsupported np.empty shape: {exc}") from exc
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        return TracedArray(out_val, tracer, out_buf)

    if func is np.empty_like:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.empty_like arguments")
        src = args[0]
        _dtype_to_typenum(src._val.dtype)
        return _new_result(tracer, np.empty_like(src._static()))

    if func is np.arange:
        if kwargs or len(args) != 1 or type(args[0]) is not int:
            raise _TraceAbort("unsupported np.arange arguments")
        n = int(args[0])
        if n < 0:
            raise _TraceAbort("negative arange")
        return _TracedArange(np.arange(n), tracer, n)

    if func is np.clip:
        out = kwargs.pop("out", None)
        if len(args) == 1 and "a_min" in kwargs and "a_max" in kwargs:
            arr = args[0]
            lo = kwargs.pop("a_min")
            hi = kwargs.pop("a_max")
        elif len(args) == 3:
            arr, lo, hi = args
        else:
            raise _TraceAbort("unsupported np.clip signature")
        if kwargs or not isinstance(arr, TracedArray):
            raise _TraceAbort("unsupported np.clip signature")
        out_ta: TracedArray | None = None
        if out is not None:
            if not isinstance(out, TracedArray):
                raise _TraceAbort("unsupported np.clip out= target")
            out_ta = out._as_view()
        if lo is None and hi is None:
            raise _TraceAbort("np.clip without bounds")
        if lo is None:
            return arr._clip_one_side(np.minimum, hi, out_ta)
        if hi is None:
            return arr._clip_one_side(np.maximum, lo, out_ta)

        # Finite-bound contiguous float64 clip fast path selected in `_replay_parse.c`.
        if (not arr._view and not arr._transposed and arr._val.dtype == np.float64 and arr._val.ndim > 0
                and arr._val.flags.c_contiguous and _is_plain_number(lo) and _is_plain_number(hi)
                and not math.isnan(float(lo)) and not math.isnan(float(hi))
                and math.isfinite(float(lo)) and math.isfinite(float(hi))
                and float(lo) <= float(hi) and (out is None or out is arr)):
            if out is arr:
                tracer.check_writable(arr._buf_id)
                np.clip(arr._val, lo, hi, out=arr._val)
                tracer.emit({
                    "opcode": _replay.OP_UFUNC_TERNARY,
                    "subop": 1,
                    "in_bufs": (arr._buf_id, -1, -1),
                    "out": arr._buf_id,
                    "c0": float(lo),
                    "c1": float(hi),
                })
                return arr
            out_val = np.clip(arr._val, lo, hi)
            out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (arr._buf_id,),
                "out": out_buf,
            })
            tracer.emit({
                "opcode": _replay.OP_UFUNC_TERNARY,
                "subop": 1,
                "in_bufs": (out_buf, -1, -1),
                "out": out_buf,
                "c0": float(lo),
                "c1": float(hi),
            })
            return TracedArray(out_val, tracer, out_buf)

        # General typed clip via NumPy's 3-input clip ufunc loop (supports all 14 dtypes & views).
        clip_ufunc = np._core.umath.clip
        ops_raw: list[Any] = [arr, lo, hi]
        ops: list[Any] = []
        for item in ops_raw:
            if isinstance(item, _TracedMask):
                item = item._materialize()
            if isinstance(item, TracedArray):
                item = item._as_view()
            ops.append(item)
        if out_ta is not None:
            tracer.check_writable(out_ta._buf_id)
            ops[0] = ops[0]._materialize_if_overlapping(out_ta, allow_identical_view=True)
            for idx in (1, 2):
                if isinstance(ops[idx], TracedArray):
                    ops[idx] = ops[idx]._materialize_if_overlapping(out_ta, allow_identical_view=False)
            out_val = np.clip(*[_unwrap_plain(o) for o in ops], out=out_ta._val)
        else:
            out_val = np.clip(*[_unwrap_plain(o) for o in ops])

        base_dtype = ops[0]._val.dtype
        actual: list[tuple[str, Any, int]] = []
        for operand in ops:
            actual.append(_operand_type(operand, base_dtype))
        loop_types = _resolve_ufunc_types(clip_ufunc, (actual[0][2], actual[1][2], actual[2][2]))
        loop_in = loop_types[:3]
        loop_out = loop_types[3]
        _check_clip_runs(actual, loop_in, out_val)
        _ufunc_loop_index(clip_ufunc, tuple(loop_in), loop_out)

        if out_ta is None:
            if loop_out != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort("np.clip output dtype mismatch")
            res = _new_result(tracer, out_val)
            target_buf = res._buf_id
            needs_cast_back = False
        else:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            needs_cast_back = (loop_out != dst_t)
            if needs_cast_back:
                tmp_val = np.empty(out_ta._val.shape, dtype=_typenum_to_dtype(loop_out))
                target_buf = tracer.new_buf(_replay.BUF_SCRATCH, tmp_val)
            else:
                target_buf = out_ta._buf_id

        in_bufs: list[int] = []
        op_dict = {
            "opcode": _replay.OP_UFUNC_TERNARY,
            "ufunc": clip_ufunc,
            "out": target_buf,
        }
        for pos, (kind, operand, _actual_t) in enumerate(actual):
            if kind == "array":
                in_bufs.append(operand._cast_operand(loop_in[pos]))
            elif kind == "slot":
                in_bufs.append(-1)
                op_dict[f"in_scalar{pos}"] = operand._scalar_id
            else:
                in_bufs.append(-1)
                op_dict[f"c{pos}v"] = _cast_scalar(operand, loop_in[pos])
                op_dict[f"c{pos}_typenum"] = loop_in[pos]
        op_dict["in_bufs"] = tuple(in_bufs)
        op_dict["in_typenums"] = tuple(loop_in)
        op_dict["out_typenum"] = loop_out
        tracer.emit(op_dict)
        if out_ta is None:
            return res._as_returned()
        if needs_cast_back:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            cast_buf = tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
            tracer.emit({
                "opcode": _replay.OP_CAST,
                "in_bufs": (target_buf,),
                "out": cast_buf,
                "in_typenums": (loop_out,),
                "out_typenum": dst_t,
            })
            tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (cast_buf,),
                "out": out_ta._buf_id,
            })
        return out_ta

    raise _TraceAbort(f"unsupported NumPy function {func}")


def _refuse_call(*args: Any, **kwargs: Any) -> Any:
    """Stop the trace: the call has no recording form.

    Args:
        *args: Positional arguments of the call.
        **kwargs: Keyword arguments of the call.
    """
    raise _TraceAbort("unsupported call")


# Functions of `numpy` that `_dispatch_traced_np_func` records.
RECORDED_FUNCTIONS = frozenset({
    "all", "amax", "amin", "any", "arange", "argmax", "argmin", "array", "asarray", "clip", "compress", "copy",
    "count_nonzero", "dot", "empty", "empty_like", "flatnonzero", "full", "full_like", "imag", "linspace", "max",
    "mean", "min", "ndindex", "nonzero", "ones", "ones_like", "real", "sum", "take", "tri", "var", "where", "zeros",
    "zeros_like",
})


@functools.cache
def _signature(func: Any) -> inspect.Signature | None:
    """Read the signature of one of NumPy's functions, once.

    Args:
        func: The function.

    Returns:
        The signature, or None for a function written in C that does not give one.
    """
    try:
        return inspect.signature(func)
    except (TypeError, ValueError):
        return None


def _check_signature(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Stop the trace where a call does not fit the function, which NumPy answers with a `TypeError`.

    Args:
        func: One of NumPy's functions.
        args: Positional arguments.
        kwargs: Keyword arguments.

    Raises:
        _TraceAbort: When there are too many arguments, or one that the function does not know.
    """
    signature = _signature(func)
    if signature is None:
        return
    try:
        signature.bind(*args, **kwargs)
    except TypeError as exc:
        raise _TraceAbort(f"np.{func.__name__}: {exc}") from None


class _NumPyFunction(FailClosed):
    """Recording form of one of NumPy's functions.

    The guards fix which function a name refers to, so two of these can be
    compared and looked up as the functions themselves can.
    """

    def __init__(self, tracer: _Tracer, func: Any) -> None:
        """Wrap a function.

        Args:
            tracer: Active trace recorder.
            func: NumPy's own function.
        """
        self._tracer = tracer
        self._func = func

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Record a call of the function.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            What the recording form returns.
        """
        if self._tracer.current_mode() != "plain":
            _check_signature(self._func, args, kwargs)
        return _dispatch_traced_np_func(self._tracer, self._func, args, kwargs)

    def __eq__(self, other: Any) -> bool:
        """Compare as the functions do, by identity.

        Args:
            other: Another function or value of the traced call.

        Returns:
            True for the same function.
        """
        if type(other) is _NumPyFunction:
            return self._func is other._func
        if is_numpy_ufunc(other) or is_immutable_value(other):
            return False
        raise _TraceAbort(f"comparison of np.{self._func.__name__} with {type(other).__name__}")

    def __ne__(self, other: Any) -> bool:
        """Compare as `__eq__` does.

        Args:
            other: Another function or value of the traced call.

        Returns:
            False for the same function.
        """
        return not self == other

    def __bool__(self) -> bool:
        """Give the truth value of every function, for `op = op or np.mean`."""
        return True

    def __hash__(self) -> int:
        """Give the hash of the function itself, so that a set has the same order as in the plain call."""
        return hash(self._func)


class _TracedNumPy(FailClosed):
    """Recording form of the `numpy` module in the traced call.

    Attributes:
        guards: What the traced call read from `numpy`, by name.
    """

    def __init__(self, tracer: _Tracer) -> None:
        """Initialise the tracing NumPy proxy.

        Args:
            tracer: Active trace recorder.
        """
        self._tracer = tracer
        self.guards: dict[str, Any] = {}
        # One recording form for each name, so that an iteration of a loop finds what the one before found.
        self._functions: dict[str, _NumPyFunction] = {}
        self._array_type = RecordedType(np.ndarray, _refuse_call)

    def __getattr__(self, name: str) -> Any:
        """Resolve NumPy attributes, wrapping factory/array functions to trace them.

        Args:
            name: The attribute.

        Returns:
            A constant, a type or a ufunc as it is, or the recording form of a function.
        """
        value = vars(np).get(name)
        if name not in GENUINE_NUMPY or value is not GENUINE_NUMPY[name]:
            raise _TraceAbort(f"np.{name} is not a plain attribute of NumPy")
        self.guards[name] = value
        if is_numpy_ufunc(value) or is_immutable_value(value):
            return value
        if value is np.ndarray:
            return self._array_type
        if name in RECORDED_FUNCTIONS:
            return self.recording_function(name)
        if name == "mgrid":
            return value if self._tracer.current_mode() == "plain" else _TracedMGrid(self._tracer)
        raise _TraceAbort(f"unsupported np.{name} access")

    def recording_function(self, name: str) -> _NumPyFunction:
        """Give the recording form of a function, whether or not `numpy` still exports it.

        Args:
            name: The name under which NumPy itself exports the function.

        Returns:
            The recording form, always the same one for a name.
        """
        known = self._functions.get(name)
        if known is None:
            known = self._functions[name] = _NumPyFunction(self._tracer, GENUINE_NUMPY[name])
        return known
