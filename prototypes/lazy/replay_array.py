"""Dual-execution NumPy array, scalar, mask, and module proxies for PEP 523 replay."""
from __future__ import annotations

import operator
import types
from typing import Any

import numpy as np

from .replay_ir import (
    MAX_DIM_TERMS,
    SCALAR_BINARY_OPS,
    SCALAR_UNARY_OPS,
    SUPPORTED_BINARY_UFUNCS,
    SUPPORTED_UNARY_UFUNCS,
    _TraceAbort,
    _LoopCaptureFailed,
    _cast_scalar,
    _dtype_to_typenum,
    _is_plain_number,
    _replay,
    _resolve_scalar_typenum,
    _resolve_ufunc_types,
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

    def __bool__(self) -> bool:
        """Abort tracing on data-dependent boolean branching."""
        raise _TraceAbort("data-dependent branch on TracedMask")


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

    def __lt__(self, other: Any) -> bool:
        """Abort tracing on data-dependent scalar comparison, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val < _unwrap_plain(other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __le__(self, other: Any) -> bool:
        """Abort tracing on data-dependent scalar comparison, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val <= _unwrap_plain(other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __gt__(self, other: Any) -> bool:
        """Abort tracing on data-dependent scalar comparison, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val > _unwrap_plain(other))
        raise _TraceAbort("data-dependent scalar comparison")

    def __ge__(self, other: Any) -> bool:
        """Abort tracing on data-dependent scalar comparison, or compare concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return bool(self._val >= _unwrap_plain(other))
        raise _TraceAbort("data-dependent scalar comparison")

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
        actual: list[int] = []
        first_scalar_dtype = None
        for op in operands:
            if isinstance(op, _TracedScalar):
                actual.append(_dtype_to_typenum(op._val.dtype))
                if first_scalar_dtype is None:
                    first_scalar_dtype = op._val.dtype
        for op in operands:
            if isinstance(op, _TracedScalar):
                continue
            if not (_is_plain_number(op) or isinstance(op, (bool, complex))):
                raise _TraceAbort(f"unsupported scalar operand {type(op)}")
            if first_scalar_dtype is not None:
                actual.append(_resolve_scalar_typenum(first_scalar_dtype, op))
            else:
                actual.append(_dtype_to_typenum(np.asarray(op).dtype))
        # Keep operand order intact when resolving plain scalars.
        actual_ordered: list[int] = []
        for pos, op in enumerate(operands):
            if isinstance(op, _TracedScalar):
                actual_ordered.append(_dtype_to_typenum(op._val.dtype))
            else:
                base = next((q._val.dtype for q in operands if isinstance(q, _TracedScalar)), np.asarray(op).dtype)
                actual_ordered.append(_resolve_scalar_typenum(base, op))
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

    def _binop(self, other: Any, subop: int, py_op: Any, reverse: bool = False) -> Any:
        """Record a binary operation between this scalar and another value.

        Args:
            other: The second operand.
            subop: `_replay.SBIN_*` constant.
            py_op: Python operator for dual execution (or ufunc for scalar/array).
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
        ufunc = ufunc_map[subop]
        if self._tracer.current_mode() == "plain":
            left, right = self._val, _unwrap_plain(other)
            if reverse:
                left, right = right, left
            return py_op(left, right)
        if isinstance(other, TracedArray):
            if reverse:
                return other._binary_ufunc(ufunc, self, reverse=False)
            return other._binary_ufunc(ufunc, self, reverse=True)
        if isinstance(other, _TracedScalar) or _is_plain_number(other) or isinstance(other, (bool, complex)):
            operands = (other, self) if reverse else (self, other)
            return self._emit_scalar_ufunc(ufunc, operands)
        raise _TraceAbort(f"unsupported scalar operand {type(other)}")

    def __neg__(self) -> _TracedScalar:
        """Record unary negation, or negate concretely in plain mode."""
        if self._tracer.current_mode() == "plain":
            return -self._val
        return self._emit_scalar_ufunc(np.negative, (self,))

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

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Intercept NumPy ufuncs applied to a `_TracedScalar`."""
        if self._tracer.current_mode() == "plain":
            return ufunc(*[_unwrap_plain(i) for i in inputs], **{k: _unwrap_plain(v) for k, v in kwargs.items()})
        if method != "__call__" or kwargs:
            raise _TraceAbort(f"unsupported scalar ufunc method {ufunc}.{method}")
        if any(isinstance(item, TracedArray) for item in inputs):
            raise _TraceAbort("mixed scalar/array ufunc dispatch order unexpected")
        if len(inputs) == 1 and ufunc in SUPPORTED_UNARY_UFUNCS:
            return self._emit_scalar_ufunc(ufunc, inputs)
        if len(inputs) == 2 and ufunc in SUPPORTED_BINARY_UFUNCS:
            return self._emit_scalar_ufunc(ufunc, inputs)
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

    def reshape(self, *shape: Any) -> TracedArray:
        """Record `arr.reshape(...)` as a view when possible, else a strided copy.

        Args:
            *shape: New shape arguments accepted by NumPy, or one tuple.

        Returns:
            A `TracedArray` with the reshaped value.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.reshape(*shape)
        if self._transposed:
            raise _TraceAbort("reshape on transposed shared-buffer flag unsupported")
        view_val = self._val.reshape(*shape)
        return self._typed_view(view_val)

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
        if self._transposed:
            raise _TraceAbort("swapaxes on transposed shared-buffer flag unsupported")
        view_val = self._val.swapaxes(axis1, axis2)
        return self._typed_view(view_val)

    def transpose(self, *axes: Any) -> TracedArray:
        """Record `arr.transpose(...)` as a strided view.

        Args:
            *axes: Axis order accepted by NumPy.

        Returns:
            A `TracedArray` viewing the transposed axes.
        """
        if self._tracer.current_mode() == "plain":
            return self._val.transpose(*axes)
        if self._transposed:
            raise _TraceAbort("transpose on transposed shared-buffer flag unsupported")
        view_val = self._val.transpose(*axes)
        return self._typed_view(view_val)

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
        if view_val.dtype != self._val.dtype:
            raise _TraceAbort("view with changed dtype unsupported")
        shares = view_val is self._val or np.may_share_memory(view_val, self._val)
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

    def _generic_unary_ufunc(self, ufunc: Any) -> TracedArray:
        """Record a typed unary ufunc on any dtype/contiguous or strided view."""
        if self._tracer.current_mode() == "plain":
            return ufunc(self._val)
        if ufunc not in SUPPORTED_UNARY_UFUNCS:
            raise _TraceAbort(f"unsupported unary ufunc {ufunc}")
        if self._transposed:
            raise _TraceAbort("unary ufunc on transposed shared-buffer view unsupported")
        out_val = ufunc(self._val)
        if isinstance(out_val, np.ndarray):
            out_val = np.ascontiguousarray(out_val)
        actual_t = _dtype_to_typenum(self._val.dtype)
        loop_types = _resolve_ufunc_types(ufunc, (actual_t,))
        loop_in_t, loop_out_t = loop_types
        if loop_out_t != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")
        in_buf = self._cast_operand(loop_in_t)
        _ufunc_loop_index(ufunc, (loop_in_t,), loop_out_t)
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

    def _generic_binary_ufunc(
        self,
        ufunc: Any,
        other: Any,
        reverse: bool = False,
        inplace: bool = False,
    ) -> TracedArray:
        """Record a typed binary ufunc with arbitrary NumPy broadcasting and views."""
        if self._tracer.current_mode() == "plain":
            a_plain, b_plain = self._val, _unwrap_plain(other)
            if reverse:
                a_plain, b_plain = b_plain, a_plain
            if inplace:
                ufunc(a_plain, b_plain, out=self._val)
                return self
            return ufunc(a_plain, b_plain)
        if ufunc not in SUPPORTED_BINARY_UFUNCS:
            raise _TraceAbort(f"unsupported binary ufunc {ufunc}")
        if self._transposed:
            raise _TraceAbort("binary ufunc on transposed shared-buffer view unsupported")
        lhs, rhs = (other, self) if reverse else (self, other)
        if isinstance(lhs, TracedArray) and lhs._transposed:
            raise _TraceAbort("binary ufunc left operand is transposed view")
        if isinstance(rhs, TracedArray) and rhs._transposed:
            raise _TraceAbort("binary ufunc right operand is transposed view")
        if inplace:
            if reverse:
                raise _TraceAbort("reverse in-place binary op unsupported")
            self._tracer.check_writable(self._buf_id)
            target_root = self._tracer.root_buf(self._buf_id)
            for operand in (lhs, rhs):
                if not isinstance(operand, TracedArray) or operand is self:
                    continue
                if self._tracer.root_buf(operand._buf_id) != target_root:
                    continue
                same_view = (operand._buf_id == self._buf_id
                             and operand._val.shape == self._val.shape
                             and operand._val.strides == self._val.strides)
                if not same_view:
                    raise _TraceAbort("in-place ufunc with overlapping operand view unsupported")
        a_val = lhs._val if isinstance(lhs, TracedArray) else (lhs._val if isinstance(lhs, _TracedScalar) else lhs)
        b_val = rhs._val if isinstance(rhs, TracedArray) else (rhs._val if isinstance(rhs, _TracedScalar) else rhs)
        if inplace:
            out_val = ufunc(a_val, b_val, out=self._val)
            out_buf = self._buf_id
        else:
            out_val = ufunc(a_val, b_val)
            if isinstance(out_val, np.ndarray):
                out_val = np.ascontiguousarray(out_val)
            out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)

        # Actual operand dtypes (weak scalar resolves against the array dtype).
        arr_dtype = self._val.dtype
        actual: list[tuple[str, Any, int]] = []
        for operand in (lhs, rhs):
            if isinstance(operand, TracedArray):
                actual.append(("array", operand, _dtype_to_typenum(operand._val.dtype)))
            elif isinstance(operand, _TracedScalar):
                actual.append(("slot", operand, _dtype_to_typenum(operand._val.dtype)))
            elif _is_plain_number(operand) or isinstance(operand, (bool, complex)):
                tn = _resolve_scalar_typenum(arr_dtype, operand)
                actual.append(("const", operand, tn))
            else:
                raise _TraceAbort(f"unsupported binary operand {type(operand)}")

        loop_types = _resolve_ufunc_types(ufunc, (actual[0][2], actual[1][2]))
        loop_in = loop_types[:2]
        loop_out = loop_types[2]
        if loop_out != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort(f"ufunc output dtype mismatch for {ufunc.__name__}")

        in_bufs: list[int] = []
        op_dict: dict[str, Any] = {
            "opcode": _replay.OP_UFUNC_BINARY_GEN,
            "ufunc": ufunc,
            "out": out_buf,
        }
        for pos, (kind, operand, _actual_t) in enumerate(actual):
            if kind == "array":
                in_bufs.append(operand._cast_operand(loop_in[pos]))
            elif kind == "slot":
                in_bufs.append(-1)
                op_dict[f"in_scalar{pos}"] = operand._scalar_id
            else:
                in_bufs.append(-1)
                cast = _cast_scalar(operand, loop_in[pos])
                op_dict[f"c{pos}v"] = cast
                op_dict[f"c{pos}_typenum"] = loop_in[pos]
        op_dict["in_bufs"] = tuple(in_bufs)
        op_dict["in_typenums"] = tuple(loop_in)
        op_dict["out_typenum"] = loop_out
        _ufunc_loop_index(ufunc, tuple(loop_in), loop_out)
        self._tracer.emit(op_dict)
        return self if inplace else TracedArray(out_val, self._tracer, out_buf)

    def _unary_ufunc(self, ufunc: Any) -> TracedArray:
        """Record a contiguous float64 unary ufunc."""
        if self._tracer.current_mode() == "plain":
            return ufunc(self._val)
        if ufunc not in SUPPORTED_UNARY_UFUNCS:
            raise _TraceAbort(f"unsupported unary ufunc {ufunc}")
        if (self._view or self._transposed or self._val.dtype != np.float64
                or not self._val.flags.c_contiguous):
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
            not self._view and not self._transposed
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
        if self._transposed or other._transposed:
            raise _TraceAbort("matmul on transposed shared-buffer flag unsupported")
        if self._val.ndim not in (2, 3) or other._val.ndim != self._val.ndim:
            raise _TraceAbort(f"unsupported matmul ranks {self._val.ndim}, {other._val.ndim}")
        if self._val.ndim == 3 and self._val.shape[0] != other._val.shape[0]:
            raise _TraceAbort("batched matmul broadcast unsupported")
        out_val = self._val @ other._val
        if isinstance(out_val, np.ndarray):
            out_val = np.ascontiguousarray(out_val)
        t0 = _dtype_to_typenum(self._val.dtype)
        t1 = _dtype_to_typenum(other._val.dtype)
        loop_types = _resolve_ufunc_types(np.matmul, (t0, t1))
        loop_in0, loop_in1, out_t = loop_types
        if out_t != _dtype_to_typenum(out_val.dtype):
            raise _TraceAbort("matmul output dtype mismatch")
        in0 = self._cast_operand(loop_in0)
        in1 = other._cast_operand(loop_in1)
        _ufunc_loop_index(np.matmul, (loop_in0, loop_in1), out_t)
        out_buf = self._tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        self._tracer.emit({
            "opcode": _replay.OP_MATMUL_GEN,
            "ufunc": np.matmul,
            "in_bufs": (in0, in1),
            "out": out_buf,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": out_t,
        })
        return TracedArray(out_val, self._tracer, out_buf)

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
            raise _TraceAbort("indexing on transposed shared-buffer flag unsupported")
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

    def __getitem__(self, key: Any) -> Any:
        """Record supported indexing patterns and static/strided views."""
        if self._tracer.current_mode() == "plain":
            return self._val[_unwrap_plain(key)]

        # Pattern 1: probs[np.arange(n), y]
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], _TracedArange)
            and isinstance(key[1], TracedArray)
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

        # Generic static basic indexing -> strided view (or strided copy if NumPy copied).
        if self._transposed:
            raise _TraceAbort("indexing on transposed shared-buffer flag unsupported")

        def _basic(part: Any) -> bool:
            """Say whether a key part is basic integer/slice indexing."""
            return isinstance(part, slice) or (
                isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_, _TracedInt))
            )

        if isinstance(key, tuple):
            basic = all(_basic(part) for part in key)
        else:
            basic = _basic(key)
        if not basic:
            raise _TraceAbort(f"unsupported __getitem__ key {type(key)}")
        view_val = self._val[key]
        if isinstance(view_val, np.generic):
            parts = key if isinstance(key, tuple) else (key,)
            if len(parts) != self._val.ndim or not all(
                    isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_)) for part in parts):
                raise _TraceAbort("static scalar indexing requires one integer per axis")
            slices = []
            for part, dim in zip(parts, self._val.shape):
                idx = int(part)
                if idx < 0:
                    idx += dim
                if not (0 <= idx < dim):
                    raise _TraceAbort("static scalar index out of bounds")
                slices.append(slice(idx, idx + 1))
            elem_view = self._val[tuple(slices)]
            ta = self._typed_view(elem_view)
            sid = self._tracer.new_scalar()
            self._tracer.emit({
                "opcode": _replay.OP_BUF_TO_SCALAR,
                "in_bufs": (ta._buf_id,),
                "out": sid,
            })
            return _TracedScalar(view_val, self._tracer, sid)
        if not isinstance(view_val, np.ndarray):
            raise _TraceAbort(f"unsupported __getitem__ result {type(view_val)}")
        return self._typed_view(view_val)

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
        is_plain = _is_plain_number(value) or isinstance(value, (bool, np.bool_))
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
        """Record a static scalar assignment on any dtype, including on a strided view.

        Args:
            key: Index expression.
            value: Assigned `_TracedScalar` or plain number.

        Returns:
            True when the assignment was recorded, False when it is not a
            static scalar write and should go through the other patterns.
        """
        parts = key if isinstance(key, tuple) else (key,)
        if len(parts) != self._val.ndim or not all(
                isinstance(part, (int, np.integer)) and not isinstance(part, (bool, np.bool_, _TracedInt))
                for part in parts):
            return False
        is_scalar = isinstance(value, _TracedScalar)
        is_plain = _is_plain_number(value) or isinstance(value, (bool, np.bool_))
        if not (is_scalar or is_plain):
            return False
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
            raise _TraceAbort("in-place indexed assignment on transposed view unsupported")
        # Augmented assignment to a basic-index view (`a[i, 1:-1] += e`) lowers to
        # `view = a.__getitem__(key); view = view.__iadd__(e); a.__setitem__(key, view)`.
        # The in-place op already updated the view's storage and emitted its tape op;
        # writing the same view back to the same addresses is a no-op.
        has_dyn_key = isinstance(key, _TracedInt) or (
            isinstance(key, tuple) and any(isinstance(p, _TracedInt) for p in key)
        )
        if isinstance(value, TracedArray):
            try:
                target = self._val[_unwrap_plain(key)]
            except Exception:  # noqa: BLE001 - unsupported keys fall through to the patterns below
                target = None
            val_buf = self._tracer.bufs[value._buf_id]
            is_inplace_writeback = (
                (not has_dyn_key and not val_buf.dyn_terms)
                or (has_dyn_key and bool(val_buf.dyn_terms)
                    and val_buf.parent == self._buf_id and val_buf.mutated)
            )
            if (is_inplace_writeback
                    and isinstance(target, np.ndarray)
                    and target.dtype == value._val.dtype
                    and target.shape == value._val.shape
                    and target.strides == value._val.strides
                    and target.__array_interface__["data"][0] == value._val.__array_interface__["data"][0]):
                return
            if (isinstance(target, np.ndarray) and target.dtype == value._val.dtype
                    and target.shape == value._val.shape and not self._transposed):
                target_ta = self.__getitem__(key)
                if (isinstance(target_ta, TracedArray) and target_ta._view
                        and target_ta._val.dtype == value._val.dtype
                        and target_ta._val.shape == value._val.shape):
                    t_buf = self._tracer.bufs[target_ta._buf_id]
                    if self._tracer.root_buf(target_ta._buf_id) == self._tracer.root_buf(value._buf_id):
                        if (t_buf.dyn_terms or val_buf.dyn_terms
                                or np.shares_memory(target_ta._val, value._val)):
                            raise _TraceAbort("overlapping view copy unsupported")
                    self._tracer.check_writable(target_ta._buf_id)
                    target_ta._val[...] = value._val
                    self._tracer.emit({
                        "opcode": _replay.OP_COPY_VIEW,
                        "in_bufs": (value._buf_id,),
                        "out": target_ta._buf_id,
                    })
                    return
        if self._dynamic_set(key, value):
            return
        if self._static_write(key, value):
            return
        if self._view or not self._val.flags.c_contiguous:
            raise _TraceAbort("in-place indexed assignment on view unsupported")
        self._tracer.check_writable(self._buf_id)
        self._require_contiguous_f64()
        # Pattern 1: dhidden[hidden <= 0] = 0
        if isinstance(key, _TracedMask) and key._op == "le" and _is_plain_number(value):
            if key._val.shape != self._val.shape:
                raise _TraceAbort("mask shape mismatch")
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
        if _is_plain_number(other) and float(other) == 2.0:
            return self._unary_ufunc(np.square)
        if _is_plain_number(other) or isinstance(other, _TracedScalar):
            return self._binary_ufunc(np.power, other)
        raise _TraceAbort(f"unsupported power exponent {other}")

    def __neg__(self) -> TracedArray:
        """Record `-self`."""
        return self._unary_ufunc(np.negative)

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
        if len(inputs) == 1 and out is None:
            return self._unary_ufunc(ufunc)
        if len(inputs) == 2 and out is None:
            lhs, rhs = inputs
            if lhs is self:
                return self._binary_ufunc(ufunc, rhs)
            return self._binary_ufunc(ufunc, lhs, reverse=True)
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
        src = args[0]
        _dtype_to_typenum(src._val.dtype)
        out_val = np.ascontiguousarray(np.copy(src._val))
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        if src._view or src._transposed or not src._val.flags.c_contiguous:
            tracer.emit({
                "opcode": _replay.OP_COPY_STRIDED,
                "in_bufs": (src._buf_id,),
                "out": out_buf,
            })
        else:
            tracer.emit({
                "opcode": _replay.OP_COPY,
                "in_bufs": (src._buf_id,),
                "out": out_buf,
                "n": out_val.nbytes,
            })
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
        if kwargs or len(args) != 3:
            raise _TraceAbort("unsupported np.clip signature")
        arr, lo, hi = args
        if not isinstance(arr, TracedArray) or not _is_plain_number(lo) or not _is_plain_number(hi):
            raise _TraceAbort("unsupported np.clip operands")
        arr._require_contiguous_f64()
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
        if out is None:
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
        raise _TraceAbort("np.clip with distinct out= buffer unsupported")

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
                    np.arange, np.clip, np.tri):
            tracer = self._tracer

            def _wrapper(*args: Any, **kwargs: Any) -> Any:
                """Forward traced `np.<func>` calls through `_dispatch_traced_np_func`."""
                return _dispatch_traced_np_func(tracer, attr, args, kwargs)

            return _wrapper
        if callable(attr) or isinstance(attr, types.ModuleType):
            raise _TraceAbort(f"unsupported np.{name} access")
        return attr

