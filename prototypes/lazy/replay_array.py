"""Dual-execution NumPy array, scalar, mask, and module proxies for PEP 523 replay."""
from __future__ import annotations

import math
import operator
import types
from typing import Any

import numpy as np

from .replay_ir import (
    LEGACY_F64_BINARY_UFUNCS,
    LEGACY_F64_UNARY_UFUNCS,
    MAX_DIM_TERMS,
    MAX_DIMS,
    SCALAR_BINARY_OPS,
    SCALAR_UNARY_OPS,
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
from .replay_tracer import _TracedArange, _TracedInt, _Tracer, _concrete_int, _unwrap_plain

class _TracedFloat(float):
    """Concrete Python float returned by `float(traced_scalar)`."""

    def __new__(cls, val: float, tracer: _Tracer, scalar_id: int) -> _TracedFloat:
        """Create a traced float subclass instance.

        Args:
            val: Concrete float value.
            tracer: Active trace recorder.
            scalar_id: Tape scalar slot ID holding this value.

        Returns:
            A `_TracedFloat` behaving as a normal `float`.
        """
        obj = super().__new__(cls, val)
        obj._tracer = tracer
        obj._scalar_id = scalar_id
        return obj


class _TracedMask:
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
        self._op = op
        self._threshold = float(threshold)
        self._materialized: TracedArray | None = None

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
        out_val = np.ascontiguousarray(self._val)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        in_t = _dtype_to_typenum(np.dtype(np.float64))
        loop_in0, loop_in1, loop_out = _resolve_ufunc_types(np.less_equal, (in_t, in_t))
        self._tracer.emit({
            "opcode": _replay.OP_UFUNC_BINARY_GEN,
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

    def __bool__(self) -> bool:
        """Abort tracing on data-dependent boolean branching, or return concrete bool in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val)
        raise _TraceAbort("data-dependent branch on TracedMask")

    def __invert__(self) -> TracedArray:
        """Record `~mask`."""
        return ~self._materialize()

    def __and__(self, other: Any) -> TracedArray:
        """Record `mask & other`."""
        return self._materialize() & other

    def __rand__(self, other: Any) -> TracedArray:
        """Record `other & mask`."""
        return self._materialize().__rand__(other)

    def __or__(self, other: Any) -> TracedArray:
        """Record `mask | other`."""
        return self._materialize() | other

    def __ror__(self, other: Any) -> TracedArray:
        """Record `other | mask`."""
        return self._materialize().__ror__(other)

    def __xor__(self, other: Any) -> TracedArray:
        """Record `mask ^ other`."""
        return self._materialize() ^ other

    def __rxor__(self, other: Any) -> TracedArray:
        """Record `other ^ mask`."""
        return self._materialize().__rxor__(other)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Delegate ufuncs on a symbolic mask to its materialized boolean array."""
        mat_inputs = [x._materialize() if isinstance(x, _TracedMask) else x for x in inputs]
        return self._materialize().__array_ufunc__(ufunc, method, *mat_inputs, **kwargs)

    def __array_function__(self, func: Any, types_tuple: Any, args: tuple, kwargs: dict) -> Any:
        """Delegate NumPy array functions to `_dispatch_traced_np_func`."""
        return _dispatch_traced_np_func(self._tracer, func, args, kwargs)


class _TracedMaskedSlice:
    """Proxy for `arr[mask]`, supporting masked scalar updates and `a[m] = b[m]`."""

    __array_priority__ = 1000.0

    def __init__(self, val: np.ndarray, target: TracedArray, mask: TracedArray) -> None:
        """Initialise the masked slice proxy.

        Args:
            val: Real 1D NumPy array produced by `target._val[mask._val]`.
            target: Target `TracedArray` being indexed.
            mask: Boolean `TracedArray` mask.
        """
        self._val = val
        self._target = target
        self._mask = mask

    def _masked_inplace(self, ufunc: Any, other: Any) -> _TracedMaskedSlice:
        """Record `arr[mask] op= scalar` via `OP_MASK_UFUNC_SCALAR`.

        Args:
            ufunc: Binary NumPy ufunc (`add`, `subtract`, `multiply`, `true_divide`).
            other: Scalar operand.

        Returns:
            `self` for `__setitem__` writeback recognition.
        """
        if self._target._tracer.current_mode() == "plain":
            ufunc(self._val, _unwrap_plain(other), out=self._val)
            return self
        if not (isinstance(other, _TracedScalar) or _is_plain_scalar(other)):
            raise _TraceAbort("masked in-place op requires scalar operand")
        tracer = self._target._tracer
        tracer.check_writable(self._target._buf_id)
        dst_dtype = self._target._val.dtype
        dst_t = _dtype_to_typenum(dst_dtype)
        rhs_t = (_dtype_to_typenum(other._val.dtype) if isinstance(other, _TracedScalar)
                 else _resolve_scalar_typenum(dst_dtype, other))
        loop_in0, loop_in1, loop_out = _resolve_ufunc_types(ufunc, (dst_t, rhs_t))
        if loop_in0 != dst_t or loop_out != dst_t:
            raise _TraceAbort("masked in-place ufunc type promotion unsupported")
        _ufunc_loop_index(ufunc, (loop_in0, loop_in1), loop_out)
        other_val = other._val if isinstance(other, _TracedScalar) else other
        # Evaluate on concrete True positions during dual execution to mirror NumPy warnings/results.
        self._val = ufunc(self._val, other_val)
        self._target._val[self._mask._val] = self._val
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_MASK_UFUNC_SCALAR,
            "ufunc": ufunc,
            "in_bufs": (self._mask._buf_id,),
            "out": self._target._buf_id,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": loop_out,
        }
        if isinstance(other, _TracedScalar):
            op_dict["in_scalar0"] = other._scalar_id
        else:
            op_dict["in_scalar0"] = -1
            op_dict["c0v"] = _cast_scalar(other, loop_in1)
            op_dict["c0_typenum"] = loop_in1
        tracer.emit(op_dict)
        return self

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

    def __bool__(self) -> bool:
        """Abort tracing if a masked slice is tested for truthiness."""
        raise _TraceAbort("data-dependent branch on masked slice")

    def __len__(self) -> int:
        """Abort tracing because `len(arr[mask])` is data-dependent."""
        raise _TraceAbort("data-dependent length of masked slice")

    def __iter__(self) -> Any:
        """Abort tracing on iteration over a data-dependent masked slice."""
        raise _TraceAbort("data-dependent iteration of masked slice")

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """Abort tracing when materializing a variable-length masked selection."""
        raise _TraceAbort("data-dependent boolean mask extraction")

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Abort tracing on ufuncs applied to a variable-length masked selection."""
        raise _TraceAbort("data-dependent boolean mask ufunc")

    def __array_function__(self, func: Any, types_tuple: Any, args: tuple, kwargs: dict) -> Any:
        """Abort tracing on NumPy functions applied to a variable-length masked selection."""
        raise _TraceAbort("data-dependent boolean mask function")


class _TracedDynRowView:
    """Proxy for a 1-element row slice `arr[dyn_idx]` on an `(M, 1)` buffer."""

    def __init__(self, val: np.ndarray, tracer: _Tracer, parent_buf: int, dyn_idx: int, n_rows: int, row_stride: int) -> None:
        """Initialise the single-row dynamic view.

        Args:
            val: Real NumPy view `parent[idx]`.
            tracer: Active trace recorder.
            parent_buf: Backing buffer ID.
            dyn_idx: Symbolic dynamic row index.
            n_rows: Number of rows in the parent array (for negative/bounds normalization).
            row_stride: Element stride per row (1 for `(M, 1)`).
        """
        self._val = val
        self._tracer = tracer
        self._parent_buf = parent_buf
        self._dyn_idx = dyn_idx
        self._n_rows = n_rows
        self._row_stride = row_stride

    def __isub__(self, other: Any) -> _TracedDynRowView:
        """Record `arr[dyn_idx] -= c` as `OP_ADD_DYN_IDX_CONST`."""
        if not _is_plain_number(other) or self._row_stride != 1:
            raise _TraceAbort("unsupported in-place sub on dynamic row view")
        self._tracer.check_writable(self._parent_buf)
        self._val -= other
        self._tracer.emit({
            "opcode": _replay.OP_ADD_DYN_IDX_CONST,
            "out": self._parent_buf,
            "dyn_idx": self._dyn_idx,
            "n": self._n_rows,
            "k": 1,
            "m": 0,
            "c0": -float(other),
        })
        return self

    def __iadd__(self, other: Any) -> _TracedDynRowView:
        """Record `arr[dyn_idx] += c` as `OP_ADD_DYN_IDX_CONST`."""
        if not _is_plain_number(other) or self._row_stride != 1:
            raise _TraceAbort("unsupported in-place add on dynamic row view")
        self._tracer.check_writable(self._parent_buf)
        self._val += other
        self._tracer.emit({
            "opcode": _replay.OP_ADD_DYN_IDX_CONST,
            "out": self._parent_buf,
            "dyn_idx": self._dyn_idx,
            "n": self._n_rows,
            "k": 1,
            "m": 0,
            "c0": float(other),
        })
        return self


class _TracedScalar:
    """Dual-execution wrapper for a float64 scalar value (e.g., `np.float64`)."""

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

    def __bool__(self) -> bool:
        """Abort tracing on data-dependent control flow, or return concrete bool in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val)
        raise _TraceAbort("data-dependent branch on TracedScalar")

    def __int__(self) -> int:
        """Abort tracing if converted to a Python int, or return concrete int in plain mode."""
        if self._tracer.current_mode() == "plain":
            return int(self._val)
        raise _TraceAbort("data-dependent int() on TracedScalar")

    def __index__(self) -> int:
        """Abort tracing if used as a dynamic index, or return concrete int in plain mode."""
        if self._tracer.current_mode() == "plain":
            return int(self._val)
        raise _TraceAbort("data-dependent index on TracedScalar")

    def __float__(self) -> Any:
        """Return a `_TracedFloat` preserving the scalar slot, or a plain float in plain mode."""
        if self._tracer.current_mode() == "plain":
            return float(self._val)
        if self._val.dtype == np.complex128:
            raise _TraceAbort("float() on complex scalar")
        return _TracedFloat(float(self._val), self._tracer, self._scalar_id)

    def __lt__(self, other: Any) -> Any:
        """Record scalar `<`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val < _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.less, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.less, (self, other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __le__(self, other: Any) -> Any:
        """Record scalar `<=`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val <= _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.less_equal, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.less_equal, (self, other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __gt__(self, other: Any) -> Any:
        """Record scalar `>`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val > _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.greater, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.greater, (self, other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __ge__(self, other: Any) -> Any:
        """Record scalar `>=`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val >= _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.greater_equal, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.greater_equal, (self, other))
        raise _TraceAbort("data-dependent scalar comparison")

    __hash__ = object.__hash__

    def __eq__(self, other: Any) -> Any:
        """Record scalar `==`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val == _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.equal, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.equal, (self, other))
        return False

    def __ne__(self, other: Any) -> Any:
        """Record scalar `!=`, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val != _unwrap_plain(other))
        if isinstance(other, TracedArray):
            return other._generic_binary_ufunc(np.not_equal, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            return self._emit_scalar_ufunc(np.not_equal, (self, other))
        return True

    def _emit_scalar_ufunc(self, ufunc: Any, operands: tuple[Any, ...]) -> _TracedScalar:
        """Record a typed ufunc call over scalar operands and return a scalar slot.

        Args:
            ufunc: NumPy ufunc object.
            operands: Scalar operands (`_TracedScalar` or Python/NumPy numbers).

        Returns:
            New `_TracedScalar` holding the dual-executed result.
        """
        vals = [op._val if isinstance(op, _TracedScalar) else op for op in operands]
        out_val = ufunc(*vals)
        if isinstance(out_val, np.ndarray) and out_val.ndim != 0:
            raise _TraceAbort("scalar ufunc produced an array")
        if not isinstance(out_val, np.generic):
            out_val = np.asarray(out_val)[()]
        actual_ordered: list[int] = []
        base = next((q._val.dtype for q in operands if isinstance(q, _TracedScalar)), np.dtype(np.float64))
        for op in operands:
            if isinstance(op, _TracedScalar):
                actual_ordered.append(_dtype_to_typenum(op._val.dtype))
            elif _is_plain_scalar(op):
                actual_ordered.append(_resolve_scalar_typenum(base, op))
            else:
                raise _TraceAbort(f"unsupported scalar operand {type(op)}")
        loop_types = _resolve_ufunc_types(ufunc, tuple(actual_ordered))
        loop_out = loop_types[-1]
        if loop_out != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort(f"scalar ufunc output dtype mismatch for {ufunc.__name__}")
        out_sid = self._tracer.new_scalar()
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_UFUNC_SCALAR_GEN,
            "ufunc": ufunc,
            "subop": len(operands),
            "out": out_sid,
            "in_typenums": tuple(loop_types[:-1]),
            "out_typenum": loop_out,
        }
        for pos, operand in enumerate(operands):
            if isinstance(operand, _TracedScalar):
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
        if isinstance(other, _TracedScalar) or _is_plain_scalar(other):
            operands = (other, self) if reverse else (self, other)
            return self._emit_scalar_ufunc(ufunc, operands)
        raise _TraceAbort(f"unsupported scalar operand {type(other)}")

    def _binop(self, other: Any, subop: int, py_op: Any, reverse: bool = False) -> Any:
        """Record a basic arithmetic binary operation between this scalar and another value.

        Args:
            other: The second operand.
            subop: `_replay.SBIN_*` constant.
            py_op: Python operator for dual execution.
            reverse: True when `other` is on the left.

        Returns:
            `_TracedScalar` or `TracedArray` (if `other` is an array).
        """
        ufunc_map = {
            _replay.SBIN_ADD: np.add,
            _replay.SBIN_SUB: np.subtract,
            _replay.SBIN_MUL: np.multiply,
            _replay.SBIN_DIV: np.true_divide,
        }
        return self._binop_ufunc(ufunc_map[subop], other, py_op, reverse=reverse)

    def __neg__(self) -> _TracedScalar:
        """Record unary negation, or negate concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return -self._val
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
        return self._emit_scalar_ufunc(np.absolute, (self,))

    def __invert__(self) -> _TracedScalar:
        """Record `~self`."""
        if self._tracer.current_mode() == "plain":
            return ~self._val
        return self._emit_scalar_ufunc(np.invert, (self,))

    def __add__(self, other: Any) -> Any:
        """Record scalar addition."""
        return self._binop(other, _replay.SBIN_ADD, operator.add)

    def __radd__(self, other: Any) -> Any:
        """Record reflected scalar addition."""
        return self._binop(other, _replay.SBIN_ADD, operator.add, reverse=True)

    def __sub__(self, other: Any) -> Any:
        """Record scalar subtraction."""
        return self._binop(other, _replay.SBIN_SUB, operator.sub)

    def __rsub__(self, other: Any) -> Any:
        """Record reflected scalar subtraction."""
        return self._binop(other, _replay.SBIN_SUB, operator.sub, reverse=True)

    def __mul__(self, other: Any) -> Any:
        """Record scalar multiplication."""
        return self._binop(other, _replay.SBIN_MUL, operator.mul)

    def __rmul__(self, other: Any) -> Any:
        """Record reflected scalar multiplication."""
        return self._binop(other, _replay.SBIN_MUL, operator.mul, reverse=True)

    def __truediv__(self, other: Any) -> Any:
        """Record scalar division."""
        return self._binop(other, _replay.SBIN_DIV, operator.truediv)

    def __rtruediv__(self, other: Any) -> Any:
        """Record reflected scalar division."""
        return self._binop(other, _replay.SBIN_DIV, operator.truediv, reverse=True)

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
            return ufunc(*[_unwrap_plain(i) for i in inputs], **{k: _unwrap_plain(v) for k, v in kwargs.items()})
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
            return self._emit_scalar_ufunc(ufunc, tuple(mat_inputs))
        raise _TraceAbort(f"unsupported scalar ufunc {ufunc}")

class TracedArray:
    """Dual-execution proxy holding a real `np.ndarray` and its tape `buf_id`."""

    __array_priority__ = 1000.0

    def __init__(
        self,
        val: np.ndarray,
        tracer: _Tracer,
        buf_id: int,
        transposed: bool = False,
        gather_meta: tuple[int, int, int, int, int] | None = None,
        gather_delta: float = 0.0,
        view: bool = False,
    ) -> None:
        """Initialise a traced array.

        Args:
            val: Real NumPy array value.
            tracer: Active trace recorder.
            buf_id: Backing buffer slot ID in `tracer.bufs`.
            transposed: True when this view represents `buf.T` on a 2D array.
            gather_meta: Optional `(src_buf, idx_buf, n_rows, n_cols, op_idx)` if
                produced by `src[np.arange(n), idx]`, enabling scatter-add fusion.
            gather_delta: Cumulative constant added to a gathered slice before
                being written back via `src[np.arange(n), idx] -= c`.
            view: True when backed by a `BUF_VIEW` slot.
        """
        self._val = val
        self._tracer = tracer
        self._buf_id = buf_id
        self._transposed = transposed
        self._gather_meta = gather_meta
        self._gather_delta = gather_delta
        self._view = view or (tracer.bufs[buf_id].kind == _replay.BUF_VIEW)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return concrete shape (guarded by input shape guards)."""
        return self._val.shape

    @property
    def ndim(self) -> int:
        """Return concrete rank."""
        return self._val.ndim

    @property
    def size(self) -> int:
        """Return concrete element count."""
        return self._val.size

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
        """Return the real part view of this array."""
        if self._tracer.current_mode() == "plain":
            return self._val.real
        src = self._as_view()
        return src._typed_view(src._val.real)

    @property
    def imag(self) -> TracedArray:
        """Return the imaginary part view (or zero array for real dtypes)."""
        if self._tracer.current_mode() == "plain":
            return self._val.imag
        src = self._as_view()
        if np.issubdtype(src._val.dtype, np.complexfloating):
            return src._typed_view(src._val.imag)
        out_val = np.zeros_like(src._val)
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        src._tracer.emit({
            "opcode": _replay.OP_ZEROS,
            "out": out_buf,
            "n": out_val.nbytes,
        })
        return TracedArray(out_val, src._tracer, out_buf)

    def _copy_contiguous(self) -> TracedArray:
        """Materialize a contiguous scratch copy of this array."""
        src = self._as_view()
        _dtype_to_typenum(src._val.dtype)
        out_val = np.ascontiguousarray(np.copy(src._val))
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        if src._view or not src._val.flags.c_contiguous:
            src._tracer.emit({
                "opcode": _replay.OP_COPY_STRIDED,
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

    def copy(self) -> TracedArray:
        """Record `arr.copy()` into a fresh contiguous scratch buffer."""
        if self._tracer.current_mode() == "plain":
            return self._val.copy()
        return self._copy_contiguous()

    def astype(self, dtype: Any, copy: bool = True) -> TracedArray:
        """Record `arr.astype(dtype, copy=...)` with exact checked cast semantics.

        Args:
            dtype: Target NumPy dtype.
            copy: Whether to return a copy when dtype already matches.

        Returns:
            Cast `TracedArray` (or `self` when `copy=False` and dtype matches).
        """
        if self._tracer.current_mode() == "plain":
            return self._val.astype(dtype, copy=copy)
        src = self._as_view()
        src_dt = src._val.dtype
        dst_dt = np.dtype(dtype)
        if (np.issubdtype(src_dt, np.complexfloating)
                and not np.issubdtype(dst_dt, np.complexfloating)
                and dst_dt != np.dtype(np.bool_)):
            raise _TraceAbort("complex to real astype preserves ComplexWarning")
        src_t = _dtype_to_typenum(src_dt)
        dst_t = _dtype_to_typenum(dst_dt)
        if src_t == dst_t:
            return src._copy_contiguous() if copy else src
        out_val = np.ascontiguousarray(src._val.astype(dst_dt, copy=True))
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        src._tracer.emit({
            "opcode": _replay.OP_CAST_GEN,
            "in_bufs": (src._buf_id,),
            "out": out_buf,
            "in_typenums": (src_t,),
            "out_typenum": dst_t,
        })
        return TracedArray(out_val, src._tracer, out_buf)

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

    def swapaxes(self, axis1: int, axis2: int) -> TracedArray:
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

    def __bool__(self) -> bool:
        """Abort tracing on data-dependent control flow."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val)
        raise _TraceAbort("data-dependent branch on TracedArray")

    def __len__(self) -> int:
        """Return concrete leading dimension."""
        return len(self._val)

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
        shares = view_val is self._val or np.may_share_memory(view_val, self._val)
        if view_val.dtype != self._val.dtype:
            if not shares or np.dtype(view_val.dtype) not in SUPPORTED_DTYPES:
                raise _TraceAbort("view with changed dtype unsupported")
        if not shares:
            out_val = np.ascontiguousarray(view_val)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_COPY_STRIDED,
                "in_bufs": (self._buf_id,),
                "out": out_buf,
            })
            return TracedArray(out_val, self._tracer, out_buf)
        base_ptr = self._val.__array_interface__["data"][0] if self._val.size else 0
        view_ptr = view_val.__array_interface__["data"][0] if view_val.size else 0
        delta = int(view_ptr) - int(base_ptr)
        bid = self._tracer.new_view(self._buf_id, self._val, view_val, delta)
        return TracedArray(view_val, self._tracer, bid, view=True)

    def _materialize_if_overlapping(
        self,
        target: TracedArray,
        allow_identical_view: bool = False,
    ) -> TracedArray:
        """Copy this array into contiguous scratch if it overlaps `target`'s memory.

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
        op_buf = self._tracer.bufs[op._buf_id]
        tgt_buf = self._tracer.bufs[target._buf_id]
        if op_buf.dyn_terms or tgt_buf.dyn_terms:
            if allow_identical_view and op._buf_id == target._buf_id:
                return op
            return op._copy_contiguous()
        same_view = (
            op._val.dtype == target._val.dtype
            and op._val.shape == target._val.shape
            and op._val.strides == target._val.strides
            and op._val.__array_interface__["data"][0] == target._val.__array_interface__["data"][0]
        )
        if allow_identical_view and same_view:
            return op
        if same_view or np.may_share_memory(op._val, target._val):
            return op._copy_contiguous()
        return op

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
        cast_val = np.ascontiguousarray(self._val.astype(target_dtype, copy=False))
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, cast_val)
        self._tracer.emit({
            "opcode": _replay.OP_CAST_GEN,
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
            if isinstance(out_val, np.ndarray):
                out_val = np.ascontiguousarray(out_val)
        actual_t = _dtype_to_typenum(src._val.dtype)
        loop_types = _resolve_ufunc_types(ufunc, (actual_t,))
        loop_in_t, loop_out_t = loop_types
        in_buf = src._cast_operand(loop_in_t)
        _ufunc_loop_index(ufunc, (loop_in_t,), loop_out_t)
        if out_ta is None:
            if loop_out_t != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_UNARY_GEN,
                "ufunc": ufunc,
                "in_bufs": (in_buf,),
                "out": out_buf,
                "in_typenums": (loop_in_t,),
                "out_typenum": loop_out_t,
            })
            return TracedArray(out_val, self._tracer, out_buf)
        dst_t = _dtype_to_typenum(out_ta._val.dtype)
        if loop_out_t == dst_t:
            self._tracer.emit({
                "opcode": _replay.OP_UFUNC_UNARY_GEN,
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
            "opcode": _replay.OP_UFUNC_UNARY_GEN,
            "ufunc": ufunc,
            "in_bufs": (in_buf,),
            "out": tmp_buf,
            "in_typenums": (loop_in_t,),
            "out_typenum": loop_out_t,
        })
        cast_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
        self._tracer.emit({
            "opcode": _replay.OP_CAST_GEN,
            "in_bufs": (tmp_buf,),
            "out": cast_buf,
            "in_typenums": (loop_out_t,),
            "out_typenum": dst_t,
        })
        self._tracer.emit({
            "opcode": _replay.OP_COPY_VIEW,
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
        lhs = lhs_raw._as_view() if isinstance(lhs_raw, TracedArray) else lhs_raw
        rhs = rhs_raw._as_view() if isinstance(rhs_raw, TracedArray) else rhs_raw

        if out_ta is not None:
            out_ta = out_ta._as_view()
            self._tracer.check_writable(out_ta._buf_id)
            if isinstance(lhs, TracedArray):
                lhs = lhs._materialize_if_overlapping(out_ta, allow_identical_view=True)
            if isinstance(rhs, TracedArray):
                rhs = rhs._materialize_if_overlapping(out_ta, allow_identical_view=True)
            a_val = lhs._val if isinstance(lhs, TracedArray) else (lhs._val if isinstance(lhs, _TracedScalar) else lhs)
            b_val = rhs._val if isinstance(rhs, TracedArray) else (rhs._val if isinstance(rhs, _TracedScalar) else rhs)
            out_val = ufunc(a_val, b_val, out=out_ta._val)
        else:
            a_val = lhs._val if isinstance(lhs, TracedArray) else (lhs._val if isinstance(lhs, _TracedScalar) else lhs)
            b_val = rhs._val if isinstance(rhs, TracedArray) else (rhs._val if isinstance(rhs, _TracedScalar) else rhs)
            out_val = ufunc(a_val, b_val)
            if isinstance(out_val, np.ndarray):
                out_val = np.ascontiguousarray(out_val)

        # Actual operand dtypes (weak scalar resolves against the other array dtype).
        arr_dtype = self._val.dtype
        actual: list[tuple[str, Any, int]] = []
        for operand in (lhs, rhs):
            if isinstance(operand, TracedArray):
                actual.append(("array", operand, _dtype_to_typenum(operand._val.dtype)))
            elif isinstance(operand, _TracedScalar):
                actual.append(("slot", operand, _dtype_to_typenum(operand._val.dtype)))
            elif _is_plain_scalar(operand):
                tn = _resolve_scalar_typenum(arr_dtype, operand)
                actual.append(("const", operand, tn))
            else:
                raise _TraceAbort(f"unsupported binary operand {type(operand)}")

        loop_types = _resolve_ufunc_types(ufunc, (actual[0][2], actual[1][2]))
        loop_in = loop_types[:2]
        loop_out = loop_types[2]
        _ufunc_loop_index(ufunc, tuple(loop_in), loop_out)

        if out_ta is None:
            if loop_out != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            target_buf = out_buf
            needs_cast_back = False
        else:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            needs_cast_back = (loop_out != dst_t)
            if needs_cast_back:
                tmp_val = np.empty(out_ta._val.shape, dtype=_typenum_to_dtype(loop_out))
                target_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, tmp_val)
            else:
                target_buf = out_ta._buf_id

        in_bufs: list[int] = []
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_UFUNC_BINARY_GEN,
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
            return TracedArray(out_val, self._tracer, out_buf)
        if needs_cast_back:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            cast_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
            self._tracer.emit({
                "opcode": _replay.OP_CAST_GEN,
                "in_bufs": (target_buf,),
                "out": cast_buf,
                "in_typenums": (loop_out,),
                "out_typenum": dst_t,
            })
            self._tracer.emit({
                "opcode": _replay.OP_COPY_VIEW,
                "in_bufs": (cast_buf,),
                "out": out_ta._buf_id,
            })
        return out_ta

    def _unary_ufunc(self, ufunc: Any) -> TracedArray:
        """Record a contiguous float64 unary ufunc or route to generic typed ufunc."""
        if self._tracer.current_mode() == "plain":
            return ufunc(self._val)
        if ufunc not in SUPPORTED_UNARY_UFUNCS:
            raise _TraceAbort(f"unsupported unary ufunc {ufunc}")
        if (ufunc not in LEGACY_F64_UNARY_UFUNCS or self._view or self._transposed
                or self._val.dtype != np.float64 or not self._val.flags.c_contiguous):
            return self._generic_unary_ufunc(ufunc)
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
            and self._val.dtype == np.float64 and self._val.flags.c_contiguous
        )
        if isinstance(other, TracedArray):
            old_compatible = (
                old_compatible and not other._view and not other._transposed
                and other._val.dtype == np.float64 and other._val.flags.c_contiguous
            )
        elif isinstance(other, _TracedScalar):
            old_compatible = old_compatible and other._val.dtype == np.float64
        elif _is_plain_number(other):
            old_compatible = old_compatible and type(other) in (int, float)
        else:
            old_compatible = False
        if not old_compatible:
            return self._generic_binary_ufunc(ufunc, other, reverse, inplace)
        self._require_contiguous_f64()
        if inplace:
            self._tracer.check_writable(self._buf_id)

        # Scalar operand (constant or _TracedScalar)
        if _is_plain_number(other) or isinstance(other, _TracedScalar):
            is_ts = isinstance(other, _TracedScalar)
            rhs_val = other._val if is_ts else np.float64(float(other))
            if inplace:
                ufunc(self._val, rhs_val, out=self._val)
                out_val = self._val
                out_buf = self._buf_id
                # Track constant delta for `dscores[arange(n), y] -= 1` fusion!
                if self._gather_meta is not None and not is_ts and not reverse:
                    if ufunc is np.subtract:
                        self._gather_delta -= float(other)
                    elif ufunc is np.add:
                        self._gather_delta += float(other)
                    else:
                        self._gather_meta = None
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
                op["in_bufs"] = (0, self._buf_id)
                if is_ts:
                    op["in_scalar0"] = other._scalar_id
                else:
                    op["c0"] = float(other)
            else:
                op["subop"] = _replay.BCAST_SCALAR_R
                op["in_bufs"] = (self._buf_id, 0)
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
            self._gather_meta = None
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

    def _matmul(self, other: Any) -> TracedArray:
        """Record matrix multiplication for 2D or batched 3D arrays and any dtype."""
        if self._tracer.current_mode() == "plain":
            return self._val @ _unwrap_plain(other)
        if not isinstance(other, TracedArray):
            raise _TraceAbort(f"unsupported matmul operand {type(other)}")
        if (not self._view and not other._view
                and self._val.ndim == 2 and other._val.ndim == 2
                and self._val.dtype == np.float64 and other._val.dtype == np.float64):
            out_val = self._val @ other._val
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            M, K = self._val.shape
            _, N = other._val.shape
            self._tracer.emit({
                "opcode": _replay.OP_MATMUL,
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
        if isinstance(out_val, np.ndarray):
            out_val = np.ascontiguousarray(out_val)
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
            "opcode": _replay.OP_MATMUL_GEN,
            "ufunc": np.matmul,
            "in_bufs": (in0, in1),
            "out": out_buf,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": out_t,
        })
        return TracedArray(out_val, lhs._tracer, out_buf)

    def _generic_reduce(
        self,
        subop: int,
        axis: int | None,
        keepdims: bool,
    ) -> TracedArray | _TracedScalar:
        """Record a typed last-axis or all-element reduction on an array or strided view."""
        if self._tracer.current_mode() == "plain":
            func = {
                _replay.RED_SUM: np.sum, _replay.RED_MEAN: np.mean,
                _replay.RED_MAX: np.max, _replay.RED_MIN: np.min, _replay.RED_VAR: np.var,
            }[subop]
            return func(self._val, axis=axis, keepdims=keepdims)
        if self._transposed:
            raise _TraceAbort("reduction on transposed shared-buffer flag unsupported")
        typenum = _dtype_to_typenum(self._val.dtype)
        if self._val.dtype not in (np.float32, np.float64):
            raise _TraceAbort(f"reduction unsupported for dtype {self._val.dtype}")
        if axis is None:
            if not self._val.flags.c_contiguous:
                raise _TraceAbort("all-element reduction on non-contiguous input unsupported")
            flat = self._val.ravel()
            rowlen = flat.size
            func = {
                _replay.RED_SUM: np.sum,
                _replay.RED_MEAN: np.mean,
                _replay.RED_MAX: np.max,
                _replay.RED_MIN: np.min,
                _replay.RED_VAR: np.var,
            }[subop]
            out_val = func(self._val, axis=None, keepdims=keepdims)
        else:
            norm = axis + self._val.ndim if axis < 0 else axis
            if norm != self._val.ndim - 1:
                raise _TraceAbort(f"reduction axis {axis} unsupported")
            rowlen = self._val.shape[-1]
            func = {
                _replay.RED_SUM: np.sum,
                _replay.RED_MEAN: np.mean,
                _replay.RED_MAX: np.max,
                _replay.RED_MIN: np.min,
                _replay.RED_VAR: np.var,
            }[subop]
            out_val = func(self._val, axis=axis, keepdims=keepdims)
        scalar_out = isinstance(out_val, np.generic) or (isinstance(out_val, np.ndarray) and out_val.ndim == 0)
        out_arr = np.asarray(out_val)
        if not scalar_out:
            out_arr = np.ascontiguousarray(out_arr)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_arr)
        self._tracer.emit({
            "opcode": _replay.OP_REDUCE_LAST,
            "subop": subop,
            "in_bufs": (self._buf_id,),
            "out": out_buf,
            "n": int(rowlen),
            "in_typenums": (typenum,),
        })
        if scalar_out:
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_BUF_TO_SCALAR,
                "in_bufs": (out_buf,),
                "out": sid,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        return TracedArray(out_arr, self._tracer, out_buf)

    def _argmin(self, subop: int, axis: int | None = None) -> _TracedInt:
        """Record argmin/argmax over all elements (or the last axis of 1D) as a dynamic index."""
        if self._tracer.current_mode() == "plain":
            return (np.argmin if subop == _replay.ARG_MIN else np.argmax)(self._val, axis=axis)
        if self._transposed or not self._val.flags.c_contiguous:
            raise _TraceAbort("argmin requires a logically contiguous array")
        if self._view and not self._val.flags.c_contiguous:
            raise _TraceAbort("argmin on non-contiguous view unsupported")
        if self._val.dtype not in (np.float32, np.float64):
            raise _TraceAbort(f"argmin unsupported dtype {self._val.dtype}")
        if axis is not None:
            norm = axis + self._val.ndim if axis < 0 else axis
            if self._val.ndim != 1 or norm != 0:
                raise _TraceAbort(f"argmin axis {axis} unsupported")
        func = np.argmin if subop == _replay.ARG_MIN else np.argmax
        out_val = func(self._val)
        typenum = _dtype_to_typenum(self._val.dtype)
        slot = self._tracer.new_dyn_slot(int(self._val.size))
        self._tracer.emit({
            "opcode": _replay.OP_ARGMIN_LAST,
            "subop": subop,
            "in_bufs": (self._buf_id,),
            "dyn_idx": slot,
            "in_typenums": (typenum,),
        })
        return _TracedInt(int(out_val), self._tracer, slot, np_scalar=True)

    def argmin(self, axis: int | None = None) -> _TracedInt:
        """Record `arr.argmin(...)` over all elements or a 1D last axis."""
        return self._argmin(_replay.ARG_MIN, axis=axis)

    def argmax(self, axis: int | None = None) -> _TracedInt:
        """Record `arr.argmax(...)` over all elements or a 1D last axis."""
        return self._argmin(_replay.ARG_MAX, axis=axis)

    def sum(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        """Record `arr.sum(axis=..., keepdims=...)`."""
        if self._tracer.current_mode() == "plain":
            return self._val.sum(axis=axis, keepdims=keepdims)
        old = (not self._view and not self._transposed and self._val.dtype == np.float64
               and self._val.flags.c_contiguous)
        if not old:
            return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
        if axis is None:
            if keepdims:
                return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
            self._require_contiguous_f64()
            out_val = self._val.sum()
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_SUM_ALL,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "n": self._val.size,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        if self._val.ndim != 2:
            return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
        M, N = self._val.shape
        norm_axis = axis + 2 if axis < 0 else axis
        if norm_axis not in (0, 1):
            return self._generic_reduce(_replay.RED_SUM, axis, keepdims)
        out_val = self._val.sum(axis=axis, keepdims=keepdims)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        if norm_axis == 0:
            self._tracer.emit({
                "opcode": _replay.OP_SUM_AXIS0,
                "in_bufs": (self._buf_id,),
                "out": out_buf,
                "n": M,
                "k": N,
            })
            return TracedArray(out_val, self._tracer, out_buf)
        self._tracer.emit({
            "opcode": _replay.OP_SUM_AXIS1,
            "in_bufs": (self._buf_id,),
            "out": out_buf,
            "n": M,
            "k": N,
        })
        return TracedArray(out_val, self._tracer, out_buf)

    def mean(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        """Record `arr.mean(axis=..., keepdims=...)`.

        Args:
            axis: Optional reduction axis.
            keepdims: Whether to keep reduced dimensions of size 1.

        Returns:
            Reduced `_TracedScalar` or `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.mean(axis=axis, keepdims=keepdims)
        if (axis is None and not keepdims and not self._view and not self._transposed
                and self._val.dtype == np.float64 and self._val.flags.c_contiguous):
            self._require_contiguous_f64()
            out_val = self._val.mean()
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_MEAN_ALL,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "n": self._val.size,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        return self._generic_reduce(_replay.RED_MEAN, axis, keepdims)

    def max(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        """Record `arr.max(axis=..., keepdims=...)`.

        Args:
            axis: Optional reduction axis.
            keepdims: Whether to keep reduced dimensions of size 1.

        Returns:
            Reduced `_TracedScalar` or `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.max(axis=axis, keepdims=keepdims)
        if (not self._view and not self._transposed and self._val.ndim == 2
                and axis in (1, -1) and self._val.dtype == np.float64
                and self._val.flags.c_contiguous):
            self._require_contiguous_f64()
            M, N = self._val.shape
            out_val = self._val.max(axis=axis, keepdims=keepdims)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            self._tracer.emit({
                "opcode": _replay.OP_MAX_AXIS1,
                "in_bufs": (self._buf_id,),
                "out": out_buf,
                "n": M,
                "k": N,
            })
            return TracedArray(out_val, self._tracer, out_buf)
        return self._generic_reduce(_replay.RED_MAX, axis, keepdims)

    def min(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        """Record `arr.min(axis=..., keepdims=...)`.

        Args:
            axis: Optional reduction axis.
            keepdims: Whether to keep reduced dimensions of size 1.

        Returns:
            Reduced `_TracedScalar` or `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.min(axis=axis, keepdims=keepdims)
        return self._generic_reduce(_replay.RED_MIN, axis, keepdims)

    def var(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        """Record `arr.var(axis=..., keepdims=...)`.

        Args:
            axis: Optional reduction axis.
            keepdims: Whether to keep reduced dimensions of size 1.

        Returns:
            Reduced `_TracedScalar` or `TracedArray`.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.var(axis=axis, keepdims=keepdims)
        return self._generic_reduce(_replay.RED_VAR, axis, keepdims)

    def __le__(self, other: Any) -> Any:
        """Record `arr <= scalar` as a symbolic mask, or a bool comparison for other dtypes."""
        if self._tracer.current_mode() == "plain":
            return self._val <= _unwrap_plain(other)
        if (not self._view and not self._transposed and self._val.dtype == np.float64
                and self._val.flags.c_contiguous and _is_plain_number(other)):
            self._require_contiguous_f64()
            return _TracedMask(self._val <= other, self._tracer, self._buf_id, "le", float(other))
        return self._generic_binary_ufunc(np.less_equal, other)

    def __lt__(self, other: Any) -> Any:
        """Record `arr < other` as a bool array."""
        return self._generic_binary_ufunc(np.less, other)

    def __gt__(self, other: Any) -> Any:
        """Record `arr > other` as a bool array."""
        return self._generic_binary_ufunc(np.greater, other)

    def __ge__(self, other: Any) -> Any:
        """Record `arr >= other` as a bool array."""
        return self._generic_binary_ufunc(np.greater_equal, other)

    def __eq__(self, other: Any) -> Any:
        """Record `arr == other` as a bool array."""
        return self._generic_binary_ufunc(np.equal, other)

    def __ne__(self, other: Any) -> Any:
        """Record `arr != other` as a bool array."""
        return self._generic_binary_ufunc(np.not_equal, other)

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
        is_full_ints = all(
            isinstance(p, (int, np.integer)) and not isinstance(p, bool) for p in parts
        )
        if is_full_ints:
            exprs = self._index_exprs(tuple(parts))
            concrete_key = tuple(
                (p._concrete() if isinstance(p, _TracedInt) else _concrete_int(p)) if not isinstance(p, slice) else p
                for p in parts
            )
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
                "opcode": _replay.OP_GET_DYN_ELEM,
                "in_bufs": (self._buf_id,),
                "out": sid,
                "idx_exprs": exprs,
            })
            return _TracedScalar(out_val, self._tracer, sid)
        # Mixed integer/slice indexing produces a strided/offset view whose offset is affine in loop vars.
        concrete_parts = []
        for part, dim in zip(parts, self._val.shape):
            if isinstance(part, slice):
                if isinstance(part.start, _TracedInt) or isinstance(part.stop, _TracedInt) or isinstance(part.step, _TracedInt):
                    if self._tracer.capture_loops and self._tracer.loop_frames:
                        raise _LoopCaptureFailed("slice bound depends on loop index")
                    raise _TraceAbort("dynamic slice bounds unsupported")
                concrete_parts.append(part)
            elif isinstance(part, _TracedInt):
                if any(term for _, term in part._terms):
                    self._check_dyn_index(part, int(dim))
                concrete_parts.append(part._concrete())
            elif isinstance(part, (int, np.integer)) and not isinstance(part, bool):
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

    def _take_axis(self, idx: TracedArray, axis: int) -> TracedArray:
        """Record 1-axis integer-array gather `np.take(self, idx, axis=axis)`.

        Args:
            idx: Integer `TracedArray` (`int32` or `int64`) of indices.
            axis: Axis along which elements are gathered.

        Returns:
            Gathered contiguous `TracedArray`.
        """
        src = self._as_view()
        if idx._transposed:
            idx = idx._as_view()
        if idx._val.dtype not in (np.int32, np.int64):
            raise _TraceAbort(f"take index dtype {idx._val.dtype} unsupported")
        norm_ax = axis + src._val.ndim if axis < 0 else axis
        if not (0 <= norm_ax < src._val.ndim):
            raise _TraceAbort("take axis out of bounds")
        out_val = np.ascontiguousarray(np.take(src._val, idx._val, axis=norm_ax))
        if out_val.ndim > MAX_DIMS:
            raise _TraceAbort("take result exceeds MAX_DIMS")
        out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        src._tracer.emit({
            "opcode": _replay.OP_TAKE_AXIS,
            "in_bufs": (src._buf_id, idx._buf_id),
            "out": out_buf,
            "m": norm_ax,
        })
        return TracedArray(out_val, src._tracer, out_buf)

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
            op_idx = self._tracer.emit({
                "opcode": _replay.OP_GATHER_2D_ARANGE,
                "in_bufs": (self._buf_id, key[1]._buf_id),
                "out": out_buf,
                "n": M,
                "k": N,
            })
            return TracedArray(
                out_val,
                self._tracer,
                out_buf,
                gather_meta=(self._buf_id, key[1]._buf_id, M, N, op_idx),
            )
        # Pattern 2: ps[t][targets[t], 0] -> scalar
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], _TracedInt)
            and key[0]._dyn_idx is not None
            and isinstance(key[1], int)
            and not isinstance(key[1], _TracedInt)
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
                "opcode": _replay.OP_GET_DYN_IDX_SCALAR,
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
                                     key._dyn_idx, self._val.shape[0], 1)
        # Pattern 4: symbols[im] on a 1D array -> typed scalar via dynamic index
        if (isinstance(key, _TracedInt) and key._dyn_idx is not None and self._val.ndim == 1
                and not self._view and self._val.flags.c_contiguous):
            self._require_contiguous()
            self._tracer.record_dyn_bound(key._dyn_idx, self._val.shape[0])
            out_val = self._val[key._concrete()]
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_GET_DYN_IDX_SCALAR,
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

        # Boolean mask indexing -> _TracedMaskedSlice (supports a[m] op= s and a[m] = b[m]).
        if isinstance(key, _TracedMask):
            mask_ta = key._materialize()
            return _TracedMaskedSlice(src._val[mask_ta._val], src, mask_ta)
        if isinstance(key, TracedArray) and key._val.dtype == np.bool_:
            mask_ta = key._as_view()
            if mask_ta._val.ndim > src._val.ndim or mask_ta._val.shape != src._val.shape[:mask_ta._val.ndim]:
                raise _TraceAbort("boolean mask shape mismatch")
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
                out_val = np.ascontiguousarray(src._val[r_val, c_val])
                out_buf = src._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
                src._tracer.emit({
                    "opcode": _replay.OP_GATHER_2D,
                    "in_bufs": (src._buf_id, r_bid, c_bid),
                    "out": out_buf,
                })
                return TracedArray(out_val, src._tracer, out_buf)

        # 1-axis integer-array gather: a[idx] or a[:, ..., idx, ..., :].
        if isinstance(key, TracedArray) and key._val.dtype in (np.int32, np.int64):
            return src._take_axis(key, 0)
        if isinstance(key, tuple):
            exp_key = src._expand_ellipsis(key, src._val.ndim)
            arr_positions = [i for i, p in enumerate(exp_key)
                             if isinstance(p, TracedArray) and p._val.dtype in (np.int32, np.int64)]
            if (len(arr_positions) == 1
                    and len(exp_key) <= src._val.ndim
                    and all(i == arr_positions[0] or (isinstance(p, slice) and p == slice(None))
                            for i, p in enumerate(exp_key))):
                ax = arr_positions[0]
                return src._take_axis(exp_key[ax], ax)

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
        if not all(isinstance(p, (int, np.integer)) and not isinstance(p, bool) for p in parts):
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
                "opcode": _replay.OP_SET_DYN_ELEM,
                "out": self._buf_id,
                "in_scalar0": value._scalar_id,
                "idx_exprs": exprs,
            })
        else:
            target_t = _dtype_to_typenum(self._val.dtype)
            self._tracer.emit({
                "opcode": _replay.OP_SET_DYN_ELEM,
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
                "opcode": _replay.OP_SET_STATIC_IDX_SCALAR,
                "in_scalar0": value._scalar_id,
                "out": ta._buf_id,
                "m": 0,
            })
        else:
            self._val[key] = value
            target_t = _dtype_to_typenum(self._val.dtype)
            self._tracer.emit({
                "opcode": _replay.OP_SET_STATIC_IDX_SCALAR,
                "in_scalar0": -1,
                "c0v": _cast_scalar(value, target_t),
                "c0_typenum": target_t,
                "out": ta._buf_id,
                "m": 0,
            })
        return True

    def __setitem__(self, key: Any, value: Any) -> None:
        """Record supported in-place indexed assignments."""
        if self._tracer.current_mode() == "plain":
            self._val[_unwrap_plain(key)] = _unwrap_plain(value)
            return
        if self._transposed:
            self._as_view().__setitem__(key, value)
            return

        # Masked slice augmented-assignment writeback (`a[m] += s`) or `a[m] = b[m]`.
        if isinstance(value, _TracedMaskedSlice):
            mask_ta = key._materialize() if isinstance(key, _TracedMask) else key
            if not isinstance(mask_ta, TracedArray) or mask_ta._val.dtype != np.bool_:
                raise _TraceAbort("mismatched masked slice assignment key")
            if value._target is self and value._mask is mask_ta:
                return
            if mask_ta._buf_id != value._mask._buf_id:
                raise _TraceAbort("mismatched mask buffers in a[m1] = b[m2]")
            if value._target._val.shape != self._val.shape:
                raise _TraceAbort("shape mismatch in a[m] = b[m]")
            if mask_ta._val.ndim > self._val.ndim or mask_ta._val.shape != self._val.shape[:mask_ta._val.ndim]:
                raise _TraceAbort("mask shape mismatch in a[m] = b[m]")
            self._tracer.check_writable(self._buf_id)
            src = value._target._materialize_if_overlapping(self, allow_identical_view=True)
            dst_t = _dtype_to_typenum(self._val.dtype)
            src_bid = src._cast_operand(dst_t)
            self._val[mask_ta._val] = value._target._val[mask_ta._val]
            self._tracer.emit({
                "opcode": _replay.OP_WHERE,
                "in_bufs": (mask_ta._buf_id, src_bid, self._buf_id),
                "out": self._buf_id,
                "out_typenum": dst_t,
            })
            return

        # Augmented assignment writeback (`a[i, 1:-1] += e`) and slice/broadcast/cast copies.
        has_dyn_key = isinstance(key, _TracedInt) or (
            isinstance(key, tuple) and any(isinstance(p, _TracedInt) for p in key)
        )
        if isinstance(value, TracedArray):
            val_ta = value._as_view()
            try:
                target = self._val[_unwrap_plain(key)]
            except Exception:  # noqa: BLE001 - unsupported keys fall through to the patterns below
                target = None
            val_buf = self._tracer.bufs[val_ta._buf_id]
            is_inplace_writeback = (
                (not has_dyn_key and not val_buf.dyn_terms)
                or (has_dyn_key and bool(val_buf.dyn_terms)
                    and val_buf.parent == self._buf_id and val_buf.mutated)
            )
            if (is_inplace_writeback
                    and isinstance(target, np.ndarray)
                    and target.dtype == val_ta._val.dtype
                    and target.shape == val_ta._val.shape
                    and target.strides == val_ta._val.strides
                    and target.__array_interface__["data"][0] == val_ta._val.__array_interface__["data"][0]):
                return
            if isinstance(target, np.ndarray):
                is_scatter2d = (
                    isinstance(key, tuple)
                    and len(key) == 2
                    and isinstance(key[0], _TracedArange)
                    and isinstance(key[1], TracedArray)
                    and val_ta._gather_meta is not None
                )
                is_fancy_1d = (
                    isinstance(key, TracedArray)
                    and key._val.dtype in (np.int32, np.int64)
                    and key._val.ndim == 1
                )
                if not is_scatter2d and not is_fancy_1d:
                    target_ta = self.__getitem__(key)
                    if isinstance(target_ta, TracedArray) and target_ta._view:
                        try:
                            bshape = np.broadcast_shapes(target_ta._val.shape, val_ta._val.shape)
                        except ValueError:
                            bshape = None
                        if bshape == target_ta._val.shape:
                            self._tracer.check_writable(target_ta._buf_id)
                            src = val_ta._materialize_if_overlapping(target_ta, allow_identical_view=False)
                            dst_t = _dtype_to_typenum(target_ta._val.dtype)
                            src_bid = src._cast_operand(dst_t)
                            target_ta._val[...] = val_ta._val
                            self._tracer.emit({
                                "opcode": _replay.OP_COPY_VIEW,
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
            self._tracer.check_writable(self._buf_id)
            self._val[key._val] = value
            self._tracer.emit({
                "opcode": _replay.OP_MASK_ZERO_LE,
                "in_bufs": (key._cond_buf,),
                "out": self._buf_id,
                "n": self._val.size,
                "c0": key._threshold,
                "c1": float(value),
            })
            return

        # General boolean mask scalar assignment: a[mask] = scalar (all dtypes/views).
        if isinstance(key, _TracedMask) or (isinstance(key, TracedArray) and key._val.dtype == np.bool_):
            mask_ta = key._materialize() if isinstance(key, _TracedMask) else key._as_view()
            if mask_ta._val.ndim > self._val.ndim or mask_ta._val.shape != self._val.shape[:mask_ta._val.ndim]:
                raise _TraceAbort("mask shape mismatch")
            if not (isinstance(value, _TracedScalar) or _is_plain_scalar(value)):
                raise _TraceAbort("boolean mask assignment with non-scalar value unsupported")
            self._tracer.check_writable(self._buf_id)
            val_obj = value._val if isinstance(value, _TracedScalar) else value
            self._val[mask_ta._val] = val_obj
            op_dict: dict[str, Any] = {
                "opcode": _replay.OP_MASK_SET_SCALAR,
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

        # Axis-0 integer-array scatter: a[idx] = val.
        if isinstance(key, TracedArray) and key._val.dtype in (np.int32, np.int64) and key._val.ndim == 1:
            if self._val.ndim < 1:
                raise _TraceAbort("scatter on 0-D array unsupported")
            idx_ta = key._as_view()
            self._tracer.check_writable(self._buf_id)
            dst_t = _dtype_to_typenum(self._val.dtype)
            if isinstance(value, _TracedScalar) or _is_plain_scalar(value):
                val_obj = value._val if isinstance(value, _TracedScalar) else value
                self._val[idx_ta._val] = val_obj
                op_dict = {
                    "opcode": _replay.OP_SCATTER_AXIS,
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
                    "opcode": _replay.OP_SCATTER_AXIS,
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
                        "opcode": _replay.OP_FILL_VIEW,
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
        self._tracer.check_writable(self._buf_id)
        self._require_contiguous_f64()
        # Pattern 2: xs[t][inputs[t]] = 1 on (M, 1)
        if isinstance(key, _TracedInt) and _is_plain_number(value) and self._val.ndim == 2 and self._val.shape[1] == 1:
            self._tracer.record_dyn_bound(key._dyn_idx, self._val.shape[0])
            self._val[int(key)] = value
            self._tracer.emit({
                "opcode": _replay.OP_SET_DYN_IDX_CONST,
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
            src_buf, idx_buf, M, N, _op_idx = value._gather_meta
            if src_buf == self._buf_id and idx_buf == key[1]._buf_id and key[0]._n == M:
                self._val[key[0]._val, key[1]._val] = value._val
                self._tracer.emit({
                    "opcode": _replay.OP_SCATTER_ADD_2D_ARANGE,
                    "in_bufs": (idx_buf,),
                    "out": self._buf_id,
                    "n": M,
                    "k": N,
                    "c0": value._gather_delta,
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

    def __pow__(self, other: Any) -> TracedArray:
        """Record `self ** other` via `np.square` for 2 or `np.power` otherwise."""
        if self._tracer.current_mode() == "plain":
            return self._val ** _unwrap_plain(other)
        if _is_plain_number(other) and float(other) == 2.0 and self._val.dtype == np.float64:
            return self._unary_ufunc(np.square)
        if isinstance(other, (TracedArray, _TracedScalar)) or _is_plain_scalar(other):
            return self._binary_ufunc(np.power, other)
        raise _TraceAbort(f"unsupported power exponent {other}")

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
        return self._binary_ufunc(np.floor_divide, other, inplace=True)

    def __mod__(self, other: Any) -> TracedArray:
        """Record `self % other`."""
        return self._binary_ufunc(np.remainder, other)

    def __rmod__(self, other: Any) -> TracedArray:
        """Record `other % self`."""
        return self._binary_ufunc(np.remainder, other, reverse=True)

    def __imod__(self, other: Any) -> TracedArray:
        """Record `self %= other`."""
        return self._binary_ufunc(np.remainder, other, inplace=True)

    def __and__(self, other: Any) -> TracedArray:
        """Record `self & other`."""
        return self._binary_ufunc(np.bitwise_and, other)

    def __rand__(self, other: Any) -> TracedArray:
        """Record `other & self`."""
        return self._binary_ufunc(np.bitwise_and, other, reverse=True)

    def __iand__(self, other: Any) -> TracedArray:
        """Record `self &= other`."""
        return self._binary_ufunc(np.bitwise_and, other, inplace=True)

    def __or__(self, other: Any) -> TracedArray:
        """Record `self | other`."""
        return self._binary_ufunc(np.bitwise_or, other)

    def __ror__(self, other: Any) -> TracedArray:
        """Record `other | self`."""
        return self._binary_ufunc(np.bitwise_or, other, reverse=True)

    def __ior__(self, other: Any) -> TracedArray:
        """Record `self |= other`."""
        return self._binary_ufunc(np.bitwise_or, other, inplace=True)

    def __xor__(self, other: Any) -> TracedArray:
        """Record `self ^ other`."""
        return self._binary_ufunc(np.bitwise_xor, other)

    def __rxor__(self, other: Any) -> TracedArray:
        """Record `other ^ self`."""
        return self._binary_ufunc(np.bitwise_xor, other, reverse=True)

    def __ixor__(self, other: Any) -> TracedArray:
        """Record `self ^= other`."""
        return self._binary_ufunc(np.bitwise_xor, other, inplace=True)

    def __lshift__(self, other: Any) -> TracedArray:
        """Record `self << other`."""
        return self._binary_ufunc(np.left_shift, other)

    def __rlshift__(self, other: Any) -> TracedArray:
        """Record `other << self`."""
        return self._binary_ufunc(np.left_shift, other, reverse=True)

    def __ilshift__(self, other: Any) -> TracedArray:
        """Record `self <<= other`."""
        return self._binary_ufunc(np.left_shift, other, inplace=True)

    def __rshift__(self, other: Any) -> TracedArray:
        """Record `self >> other`."""
        return self._binary_ufunc(np.right_shift, other)

    def __rrshift__(self, other: Any) -> TracedArray:
        """Record `other >> self`."""
        return self._binary_ufunc(np.right_shift, other, reverse=True)

    def __irshift__(self, other: Any) -> TracedArray:
        """Record `self >>= other`."""
        return self._binary_ufunc(np.right_shift, other, inplace=True)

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

    def __iadd__(self, other: Any) -> TracedArray:
        """Record `self += other`."""
        return self._binary_ufunc(np.add, other, inplace=True)

    def __isub__(self, other: Any) -> TracedArray:
        """Record `self -= other`."""
        return self._binary_ufunc(np.subtract, other, inplace=True)

    def __imul__(self, other: Any) -> TracedArray:
        """Record `self *= other`."""
        return self._binary_ufunc(np.multiply, other, inplace=True)

    def __itruediv__(self, other: Any) -> TracedArray:
        """Record `self /= other`."""
        return self._binary_ufunc(np.true_divide, other, inplace=True)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Intercept NumPy ufunc calls on `TracedArray`."""
        if self._tracer.current_mode() == "plain":
            plain_inputs = [_unwrap_plain(v) for v in inputs]
            out = kwargs.get("out")
            plain_kwargs = {k: _unwrap_plain(v) for k, v in kwargs.items()}
            result = ufunc(*plain_inputs, **plain_kwargs)
            if out is not None and len(out) == 1 and isinstance(out[0], (TracedArray, _TracedScalar)):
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
    if tracer.current_mode() == "plain":
        plain_args = tuple(_unwrap_plain(a) for a in args)
        plain_kwargs = {k: _unwrap_plain(v) for k, v in kwargs.items()}
        return func(*plain_args, **plain_kwargs)
    if func is np.dot:
        if kwargs or len(args) != 2 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.dot signature")
        return args[0]._matmul(args[1])

    if func is np.sum:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.sum arguments")
        return args[0].sum(**kwargs)

    if func is np.mean:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.mean arguments")
        return args[0].mean(**kwargs)

    if func is np.max or func is np.amax:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.max arguments")
        return args[0].max(**kwargs)

    if func is np.min or func is np.amin:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.min arguments")
        return args[0].min(**kwargs)

    if func is np.var:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.var arguments")
        return args[0].var(**kwargs)

    if func is np.argmin or func is np.argmax:
        if len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.argmin arguments")
        subop = _replay.ARG_MIN if func is np.argmin else _replay.ARG_MAX
        return args[0]._argmin(subop, axis=kwargs.pop("axis", None))

    if func is np.tri:
        out_val = np.tri(*args, **kwargs)
        if not isinstance(out_val, np.ndarray):
            raise _TraceAbort("np.tri did not return an array")
        _dtype_to_typenum(out_val.dtype)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        tracer.emit({
            "opcode": _replay.OP_CONST_BYTES,
            "out": out_buf,
            "data": out_val.tobytes(),
        })
        return TracedArray(out_val, tracer, out_buf)

    if func is np.copy:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.copy arguments")
        return args[0]._copy_contiguous()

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
        if kwargs or out is not None or mode != "raise" or axis is None or not isinstance(axis, int):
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
            "opcode": _replay.OP_FILL_VIEW,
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
        out_val = np.ones_like(src._val, dtype=dt)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        tracer.emit({
            "opcode": _replay.OP_FILL_VIEW,
            "out": out_buf,
            "in_scalar0": -1,
            "c0v": _cast_scalar(1, t_out),
            "c0_typenum": t_out,
        })
        return TracedArray(out_val, tracer, out_buf)

    if func is np.full:
        dtype = kwargs.pop("dtype", None)
        if kwargs or len(args) != 2:
            raise _TraceAbort("unsupported np.full arguments")
        shape_arg, fill_val = args
        if not (isinstance(fill_val, _TracedScalar) or _is_plain_scalar(fill_val)):
            raise _TraceAbort("np.full requires scalar fill_value")
        real_fill = fill_val._val if isinstance(fill_val, _TracedScalar) else fill_val
        dt = np.dtype(dtype) if dtype is not None else np.asarray(real_fill).dtype
        t_out = _dtype_to_typenum(dt)
        out_val = np.full(shape_arg, real_fill, dtype=dt)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        op_dict: dict[str, Any] = {"opcode": _replay.OP_FILL_VIEW, "out": out_buf}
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
        if not (isinstance(fill_val, _TracedScalar) or _is_plain_scalar(fill_val)):
            raise _TraceAbort("np.full_like requires scalar fill_value")
        real_fill = fill_val._val if isinstance(fill_val, _TracedScalar) else fill_val
        dt = np.dtype(dtype) if dtype is not None else src._val.dtype
        t_out = _dtype_to_typenum(dt)
        out_val = np.full_like(src._val, real_fill, dtype=dt)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        op_dict = {"opcode": _replay.OP_FILL_VIEW, "out": out_buf}
        if isinstance(fill_val, _TracedScalar):
            op_dict["in_scalar0"] = fill_val._scalar_id
        else:
            op_dict["in_scalar0"] = -1
            op_dict["c0v"] = _cast_scalar(fill_val, t_out)
            op_dict["c0_typenum"] = t_out
        tracer.emit(op_dict)
        return TracedArray(out_val, tracer, out_buf)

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
                "opcode": _replay.OP_SET_STATIC_IDX_SCALAR,
                "in_scalar0": cond_raw._scalar_id,
                "out": cond_bid,
                "m": 0,
            })
        elif _is_plain_scalar(cond_raw):
            c_val = bool(cond_raw)
            cond_arr = np.empty((), dtype=np.bool_)
            cond_bid = tracer.new_buf(_replay.BUF_SCRATCH, cond_arr)
            tracer.emit({
                "opcode": _replay.OP_FILL_VIEW,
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
            if isinstance(val, TracedArray):
                ta = val._as_view()
                return ta, ta._val
            if isinstance(val, _TracedScalar):
                return val, val._val
            if _is_plain_scalar(val):
                return val, val
            raise _TraceAbort(f"unsupported np.where operand {type(val)}")

        x_op, x_val = _unwrap_where_branch(x_raw)
        y_op, y_val = _unwrap_where_branch(y_raw)
        out_val = np.where(c_val, x_val, y_val)
        if not isinstance(out_val, np.ndarray):
            out_val = np.asarray(out_val)
        out_val = np.ascontiguousarray(out_val)
        out_t = _dtype_to_typenum(out_val.dtype)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        op_dict = {
            "opcode": _replay.OP_WHERE,
            "out": out_buf,
            "out_typenum": out_t,
        }
        in_bufs = [cond_bid]
        for pos, branch in enumerate((x_op, y_op)):
            if isinstance(branch, TracedArray):
                in_bufs.append(branch._cast_operand(out_t))
            elif isinstance(branch, _TracedScalar):
                in_bufs.append(-1)
                op_dict[f"in_scalar{pos}"] = branch._scalar_id
            else:
                in_bufs.append(-1)
                op_dict[f"c{pos}v"] = _cast_scalar(branch, out_t)
                op_dict[f"c{pos}_typenum"] = out_t
        op_dict["in_bufs"] = tuple(in_bufs)
        tracer.emit(op_dict)
        return TracedArray(out_val, tracer, out_buf)

    if func is np.zeros:
        dtype = np.dtype(np.float64)
        if kwargs:
            dtype = np.dtype(kwargs.get("dtype", np.float64))
            if set(kwargs) - {"dtype"}:
                raise _TraceAbort(f"unsupported np.zeros kwargs {kwargs}")
        _dtype_to_typenum(dtype)
        if len(args) != 1:
            raise _TraceAbort("unsupported np.zeros args")
        out_val = np.zeros(args[0], dtype=dtype)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        tracer.emit({
            "opcode": _replay.OP_ZEROS,
            "out": out_buf,
            "n": out_val.nbytes,
        })
        return TracedArray(out_val, tracer, out_buf)

    if func is np.zeros_like:
        if kwargs or len(args) != 1 or not isinstance(args[0], TracedArray):
            raise _TraceAbort("unsupported np.zeros_like arguments")
        src = args[0]
        _dtype_to_typenum(src._val.dtype)
        out_val = np.zeros_like(src._val)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        tracer.emit({
            "opcode": _replay.OP_ZEROS,
            "out": out_buf,
            "n": out_val.nbytes,
        })
        return TracedArray(out_val, tracer, out_buf)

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
        out_val = np.empty_like(src._val)
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        return TracedArray(out_val, tracer, out_buf)

    if func is np.arange:
        if kwargs or len(args) != 1 or not isinstance(args[0], int) or isinstance(args[0], _TracedInt):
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
            if out_ta is None:
                return arr._copy_contiguous()
            tracer.check_writable(out_ta._buf_id)
            src = arr._materialize_if_overlapping(out_ta, allow_identical_view=True)
            src_bid = src._cast_operand(_dtype_to_typenum(out_ta._val.dtype))
            out_ta._val[...] = arr._val
            tracer.emit({"opcode": _replay.OP_COPY_VIEW, "in_bufs": (src_bid,), "out": out_ta._buf_id})
            return out_ta
        if lo is None:
            return arr._generic_binary_ufunc(np.minimum, hi, out_ta=out_ta)
        if hi is None:
            return arr._generic_binary_ufunc(np.maximum, lo, out_ta=out_ta)

        # Keep existing OP_CLIP_INPLACE fast path for finite-bound contiguous float64.
        if (not arr._view and not arr._transposed and arr._val.dtype == np.float64
                and arr._val.flags.c_contiguous and _is_plain_number(lo) and _is_plain_number(hi)
                and not math.isnan(float(lo)) and not math.isnan(float(hi))
                and float(lo) <= float(hi) and (out is None or out is arr)):
            if out is arr:
                tracer.check_writable(arr._buf_id)
                np.clip(arr._val, lo, hi, out=arr._val)
                tracer.emit({
                    "opcode": _replay.OP_CLIP_INPLACE,
                    "out": arr._buf_id,
                    "n": arr._val.size,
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
                "n": out_val.nbytes,
            })
            tracer.emit({
                "opcode": _replay.OP_CLIP_INPLACE,
                "out": out_buf,
                "n": out_val.size,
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
            vals = [o._val if isinstance(o, (TracedArray, _TracedScalar)) else o for o in ops]
            out_val = np.clip(*vals, out=out_ta._val)
        else:
            vals = [o._val if isinstance(o, (TracedArray, _TracedScalar)) else o for o in ops]
            out_val = np.ascontiguousarray(np.clip(*vals))

        base_dtype = ops[0]._val.dtype
        actual: list[tuple[str, Any, int]] = []
        for operand in ops:
            if isinstance(operand, TracedArray):
                actual.append(("array", operand, _dtype_to_typenum(operand._val.dtype)))
            elif isinstance(operand, _TracedScalar):
                actual.append(("slot", operand, _dtype_to_typenum(operand._val.dtype)))
            elif _is_plain_scalar(operand):
                actual.append(("const", operand, _resolve_scalar_typenum(base_dtype, operand)))
            else:
                raise _TraceAbort(f"unsupported np.clip operand {type(operand)}")
        loop_types = _resolve_ufunc_types(clip_ufunc, (actual[0][2], actual[1][2], actual[2][2]))
        loop_in = loop_types[:3]
        loop_out = loop_types[3]
        _ufunc_loop_index(clip_ufunc, tuple(loop_in), loop_out)

        if out_ta is None:
            if loop_out != _dtype_to_typenum(out_val.dtype):
                raise _TraceAbort("np.clip output dtype mismatch")
            out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            target_buf = out_buf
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
            "opcode": _replay.OP_UFUNC_TERNARY_GEN,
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
            return TracedArray(out_val, tracer, out_buf)
        if needs_cast_back:
            dst_t = _dtype_to_typenum(out_ta._val.dtype)
            cast_buf = tracer.new_buf(_replay.BUF_SCRATCH, np.empty(out_ta._val.shape, dtype=out_ta._val.dtype))
            tracer.emit({
                "opcode": _replay.OP_CAST_GEN,
                "in_bufs": (target_buf,),
                "out": cast_buf,
                "in_typenums": (loop_out,),
                "out_typenum": dst_t,
            })
            tracer.emit({
                "opcode": _replay.OP_COPY_VIEW,
                "in_bufs": (cast_buf,),
                "out": out_ta._buf_id,
            })
        return out_ta

    raise _TraceAbort(f"unsupported NumPy function {func}")


class _TracedNumPy:
    """Module proxy replacing `np` in `f_globals` during the single tracing call."""

    def __init__(self, tracer: _Tracer) -> None:
        """Initialise the tracing NumPy proxy.

        Args:
            tracer: Active trace recorder.
        """
        self._tracer = tracer

    def __getattr__(self, name: str) -> Any:
        """Resolve NumPy attributes, wrapping factory/array functions to trace them."""
        if self._tracer.current_mode() == "plain":
            return getattr(np, name)
        attr = getattr(np, name)
        if isinstance(attr, np.ufunc):
            return attr
        if isinstance(attr, type) and issubclass(attr, np.generic):
            return attr
        if attr in (np.dot, np.sum, np.mean, np.max, np.amax, np.min, np.amin, np.var,
                    np.argmin, np.argmax, np.copy, np.zeros, np.zeros_like, np.empty, np.empty_like,
                    np.ones, np.ones_like, np.full, np.full_like, np.arange, np.clip, np.tri,
                    np.where, np.take, np.real, np.imag, np.ndindex):
            tracer = self._tracer

            def _wrapper(*args: Any, **kwargs: Any) -> Any:
                """Forward traced `np.<func>` calls through `_dispatch_traced_np_func`."""
                return _dispatch_traced_np_func(tracer, attr, args, kwargs)

            return _wrapper
        if callable(attr) or isinstance(attr, types.ModuleType):
            raise _TraceAbort(f"unsupported np.{name} access")
        return attr

