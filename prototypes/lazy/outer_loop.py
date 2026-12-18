"""Explicit outer-loop IR, dependence classification, capture, and C execution.

Converges the loop-aware IR of ``dependences.py`` with the lazy/fused kernel
backend of ``fuse.py`` and ``_fused.c`` for functions whose outer Python
``for`` loops execute elementwise expressions, strided view copies, fills, and
cyclic buffer rotations on large float64 arrays.

When PEP 523 trace compilation in ``replay.py`` declines a loop-bearing
function (for example because it allocates large arrays, mutates strided
views, or calls helpers inside ``for _ in range(steps):``), ``try_compile``
traces one call on shadow buffers using an unindexed ``range`` stand-in,
discovers counted loop nests and cyclic buffer permutations automatically,
classifies each loop conservatively via ``dependences.LoopClassification``,
compiles body expression DAGs with ``fuse.plan_for_outer``, and compiles the
nest into a single ``_fused.compile_loop`` capsule.

Subsequent calls verify input guards, shadow mutated caller arrays, run the
entire loop nest in C via ``_fused.run_loop``, commit shadows only on a clean
exit without watched floating-point flags, and fall back silently to normal
Python execution otherwise.
"""
from __future__ import annotations

import dis
import logging
import operator
import sys
import types
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import array, dependences, fuse, graph, namespace, rules

log = logging.getLogger(__name__)

# Element type and size in bytes supported by `_fused` outer-loop execution.
FLOAT64 = np.dtype(np.float64)
FLOAT64_BYTES = 8
# Maximum number of dimensions in a tracked view (matches `_fused.c` MOST_DIMENSIONS).
MAX_NDIM = 8
# Maximum nested loop depth supported in C (`_fused.c` LOOP_MAX_DEPTH).
MAX_LOOP_DEPTH = 8
# Sentinel distinguishing a missing global binding from None.
_MISSING = object()


def _calibrate_inplace_stack_refs() -> int:
    """Measure extra references CPython's ``+=`` frame holds on ``other`` after ``del other``.

    Returns:
        Number of transient evaluation-stack references held by ``BINARY_OP``.
    """
    class _Temp:
        """Minimal temporary operand target."""

    class _Probe:
        """Minimal in-place target measuring ``other`` refcount after ``del other``."""

        def __init__(self) -> None:
            """Initialize measured count slot."""
            self.extra = 0

        def __iadd__(self, other: Any) -> "_Probe":
            """Record refcount delta of a freshly constructed operand."""
            box = [other]
            del other
            self.extra = fuse._spare_references(box)[0] - fuse._ALONE
            return self

    probe = _Probe()
    probe += _Temp()
    return probe.extra


# Extra references CPython's `+=` opcode holds on `other` while `__iadd__` executes.
_INPLACE_STACK_REFS = _calibrate_inplace_stack_refs()
# Supported elementwise binary operators/ufuncs matching `fuse.py`.
_BINARY_OPS: dict[Any, tuple[Callable[..., Any], str]] = {
    operator.add: (np.add, "add"),
    np.add: (np.add, "add"),
    operator.sub: (np.subtract, "subtract"),
    np.subtract: (np.subtract, "subtract"),
    operator.mul: (np.multiply, "multiply"),
    np.multiply: (np.multiply, "multiply"),
    operator.truediv: (np.true_divide, "true_divide"),
    np.true_divide: (np.true_divide, "true_divide"),
    np.maximum: (np.maximum, "maximum"),
    np.minimum: (np.minimum, "minimum"),
    operator.gt: (np.greater, "greater"),
    np.greater: (np.greater, "greater"),
    operator.ge: (np.greater_equal, "greater_equal"),
    np.greater_equal: (np.greater_equal, "greater_equal"),
    operator.lt: (np.less, "less"),
    np.less: (np.less, "less"),
    operator.le: (np.less_equal, "less_equal"),
    np.less_equal: (np.less_equal, "less_equal"),
    operator.eq: (np.equal, "equal"),
    np.equal: (np.equal, "equal"),
    operator.ne: (np.not_equal, "not_equal"),
    np.not_equal: (np.not_equal, "not_equal"),
}
# Supported elementwise unary operators/ufuncs matching `fuse.py`.
_UNARY_OPS: dict[Any, tuple[Callable[..., Any], str]] = {
    operator.neg: (np.negative, "negative"),
    np.negative: (np.negative, "negative"),
    operator.abs: (np.absolute, "absolute"),
    np.absolute: (np.absolute, "absolute"),
    np.sqrt: (np.sqrt, "sqrt"),
    np.square: (np.square, "square"),
}
# In-place Python operator -> binary NumPy ufunc mapping.
_INPLACE_UFUNC: dict[Any, tuple[Callable[..., Any], str]] = {
    operator.iadd: (np.add, "add"),
    operator.isub: (np.subtract, "subtract"),
    operator.imul: (np.multiply, "multiply"),
    operator.itruediv: (np.true_divide, "true_divide"),
}
# Numeric scalar types accepted as scalar operands during tracing.
_SCALAR_TYPES = (int, float, np.number, np.bool_)
# Global statistics for compiled outer-loop plans (hits are tracked in `_replay.c`).
_STATS: dict[str, int] = {
    "compiles": 0,
    "compile_aborts": 0,
}
# Per-code-object loop classifications and classes for inspection/tests.
_LOOP_CLASSES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LOOP_CLASSIFICATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _OuterAbort(Exception):
    """Internal control-flow signal raised when outer-loop capture cannot represent an operation."""


def clear() -> None:
    """Clear recorded outer-loop statistics and per-code-object classifications."""
    _STATS["compiles"] = 0
    _STATS["compile_aborts"] = 0
    _LOOP_CLASSES.clear()
    _LOOP_CLASSIFICATIONS.clear()


def stats() -> dict[str, int]:
    """Return outer-loop compilation and abort counters.

    Returns:
        Dictionary with ``compiles`` and ``compile_aborts`` counts.
    """
    return dict(_STATS)


def loop_classes(code: types.CodeType) -> tuple[str, ...]:
    """Return dependence class names recorded for outer loops in ``code``.

    Args:
        code: Compiled Python code object.

    Returns:
        Tuple of dependence class names from ``dependences.CLASSES``.
    """
    return _LOOP_CLASSES.get(code, ())


def loop_classifications(code: types.CodeType) -> tuple[dependences.LoopClassification, ...]:
    """Return full ``LoopClassification`` summaries recorded for outer loops in ``code``.

    Args:
        code: Compiled Python code object.

    Returns:
        Tuple of ``dependences.LoopClassification`` objects for ``code``.
    """
    return _LOOP_CLASSIFICATIONS.get(code, ())


# ---- Explicit OuterLoopNode IR ----


@dataclass(frozen=True, slots=True)
class ViewDesc:
    """Static view descriptor relative to a root buffer."""

    # Identifier of the root buffer this view addresses.
    buf_id: int
    # Constant byte offset from the root buffer's base pointer.
    offset_bytes: int
    # Shape of the view in elements.
    shape: tuple[int, ...]
    # Byte strides along each dimension.
    strides: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BufferSpec:
    """Metadata describing one root buffer slot in an outer-loop plan."""

    # Unique buffer slot index in `0 .. n_bufs - 1`.
    buf_id: int
    # `"input"` for a caller argument buffer, `"local"` for an internal allocation.
    kind: str
    # Shape of the root buffer in elements.
    shape: tuple[int, ...]
    # Byte strides of the root buffer.
    strides: tuple[int, ...]
    # True when any step writes to this buffer (or rotates into a written buffer).
    mutated: bool
    # Argument index in `args` when `kind == "input"`, else -1.
    arg_idx: int = -1


@dataclass(frozen=True, slots=True)
class FusedProgramStep:
    """IR step executing one ``_fused`` compiled elementwise program into ``out_view``."""

    # Index of the cached `_fused.compile_program` capsule / steps key.
    steps: tuple
    # Number of array operands read by `steps`.
    n_arrays: int
    # Number of scalar operands read by `steps`.
    n_scalars: int
    # View indices passed as array operands to the program.
    array_view_ids: tuple[int, ...]
    # Scalar descriptors: `(is_view, view_id_or_scalar_idx)` for each scalar slot.
    scalar_refs: tuple[tuple[int, int], ...]
    # Destination view index filled by the program.
    out_view_id: int
    # Block size passed to `_fused.run_compiled`.
    block: int
    # Compiled `_fused` program PyCapsule.
    capsule: Any


@dataclass(frozen=True, slots=True)
class CopyStep:
    """IR step copying all float64 elements from ``src_view_id`` into ``dst_view_id``."""

    # Destination view index.
    dst_view_id: int
    # Source view index.
    src_view_id: int


@dataclass(frozen=True, slots=True)
class FillStep:
    """IR step filling every element of ``dst_view_id`` with a constant float64 scalar."""

    # Destination view index.
    dst_view_id: int
    # Scalar slot index holding the constant fill value.
    scalar_idx: int


@dataclass(frozen=True, slots=True)
class RotateStep:
    """IR step permuting root buffer pointers simultaneously at the end of a loop iteration."""

    # Source buffer ids read before the permutation.
    from_bufs: tuple[int, ...]
    # Destination buffer ids updated simultaneously (`new[to[k]] = old[from[k]]`).
    to_bufs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LoopStep:
    """Structured counted-loop IR node executing ``body`` ``count_slot`` times."""

    # Count slot index supplying the dynamic trip count at runtime.
    count_slot: int
    # Trip count observed during the tracing call.
    trace_count: int
    # Sequence of body IR steps inside the loop.
    body: tuple[Any, ...]
    # Buffer ids allocated fresh inside one iteration of this loop.
    local_buf_ids: tuple[int, ...] = ()
    # Optional cyclic permutation applied at the end of each iteration.
    rotate: RotateStep | None = None


class _CountArg(int):
    """Integer argument wrapper tracking whether a scalar argument is used outside ``range``."""

    def __new__(cls, value: int, arg_idx: int, used_in_expr: set[int]) -> "_CountArg":
        """Create a tagged integer wrapping ``value`` for argument ``arg_idx``."""
        obj = super().__new__(cls, value)
        obj.arg_idx = arg_idx
        obj.used_in_expr = used_in_expr
        return obj

    def _mark_used(self) -> int:
        """Record that this argument's value escaped into arithmetic or shape computation."""
        self.used_in_expr.add(self.arg_idx)
        return int(self)

    def __add__(self, other: Any) -> Any:
        """Forward addition after marking this scalar argument as value-guarded."""
        return int.__add__(self._mark_used(), other)

    def __radd__(self, other: Any) -> Any:
        """Forward reflected addition after marking this scalar argument as value-guarded."""
        return int.__radd__(self._mark_used(), other)

    def __sub__(self, other: Any) -> Any:
        """Forward subtraction after marking this scalar argument as value-guarded."""
        return int.__sub__(self._mark_used(), other)

    def __rsub__(self, other: Any) -> Any:
        """Forward reflected subtraction after marking this scalar argument as value-guarded."""
        return int.__rsub__(self._mark_used(), other)

    def __mul__(self, other: Any) -> Any:
        """Forward multiplication after marking this scalar argument as value-guarded."""
        return int.__mul__(self._mark_used(), other)

    def __rmul__(self, other: Any) -> Any:
        """Forward reflected multiplication after marking this scalar argument as value-guarded."""
        return int.__rmul__(self._mark_used(), other)

    def __truediv__(self, other: Any) -> Any:
        """Forward division after marking this scalar argument as value-guarded."""
        return int.__truediv__(self._mark_used(), other)

    def __rtruediv__(self, other: Any) -> Any:
        """Forward reflected division after marking this scalar argument as value-guarded."""
        return int.__rtruediv__(self._mark_used(), other)

    def __floordiv__(self, other: Any) -> Any:
        """Forward floor division after marking this scalar argument as value-guarded."""
        return int.__floordiv__(self._mark_used(), other)

    def __rfloordiv__(self, other: Any) -> Any:
        """Forward reflected floor division after marking this scalar argument as value-guarded."""
        return int.__rfloordiv__(self._mark_used(), other)


class _OuterIterVal:
    """Opaque loop induction token yielded by ``_OuterRange`` to detect index dependence."""

    __slots__ = ()

    def _abort(self, *_args: Any) -> Any:
        """Abort capture whenever Python inspects or computes with the loop index."""
        raise _OuterAbort("loop induction variable used in computation or indexing")

    __index__ = _abort
    __int__ = _abort
    __float__ = _abort
    __bool__ = _abort
    __add__ = _abort
    __radd__ = _abort
    __sub__ = _abort
    __rsub__ = _abort
    __mul__ = _abort
    __rmul__ = _abort
    __truediv__ = _abort
    __rtruediv__ = _abort
    __lt__ = _abort
    __le__ = _abort
    __gt__ = _abort
    __ge__ = _abort
    __eq__ = _abort
    __ne__ = _abort


@dataclass
class _ExprNode:
    """Pending expression node recorded by ``_TrackedArray`` during outer-loop capture."""

    # Sequential creation id for topological invalidation sorting.
    seq: int
    # NumPy ufunc or operator callable (for example `np.add`, `np.where`).
    op: Callable[..., Any]
    # Operation name matching `fuse.py` conventions.
    name: str
    # Operands (`_TrackedArray` or Python float/int).
    args: tuple[Any, ...]
    # Output shape of the expression.
    shape: tuple[int, ...]
    # Root buffer ids transitively read by this expression.
    dep_bufs: frozenset[int]
    # Elementwise kind matching `rules.ELEMENTWISE`.
    kind: str = rules.ELEMENTWISE


class _TrackedArray:
    """Trace-time array stand-in representing either a concrete view or a pending expression."""

    __slots__ = ("_tracer", "_seq", "_view_id", "_expr", "shape", "dtype", "ndim", "_cell_token", "__weakref__")

    def __init__(self, tracer: "_OuterTracer", shape: tuple[int, ...], view_id: int | None = None,
                 expr: _ExprNode | None = None) -> None:
        """Create a tracked array backed by a concrete view or a pending expression."""
        self._tracer = tracer
        self._seq = tracer.next_seq()
        self._view_id = view_id
        self._expr = expr
        self.shape = shape
        self.dtype = FLOAT64
        self.ndim = len(shape)
        self._cell_token = object() if view_id is not None else None
        if expr is not None:
            tracer.register_live_expr(self)

    @property
    def size(self) -> int:
        """Return total number of elements in this tracked array."""
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def T(self) -> "_TrackedArray":
        """Return transposed view of this array."""
        if self._expr is not None:
            self._tracer.materialize_tracked(self)
        assert self._view_id is not None
        view = self._tracer.views[self._view_id]
        new_view = ViewDesc(view.buf_id, view.offset_bytes, view.shape[::-1], view.strides[::-1])
        return _TrackedArray(self._tracer, new_view.shape, view_id=self._tracer.intern_view(new_view))

    def copy(self) -> "_TrackedArray":
        """Allocate a fresh root buffer and copy this array's contents into it."""
        if self._expr is not None:
            self._tracer.materialize_tracked(self)
        assert self._view_id is not None
        return self._tracer.emit_copy_alloc(self._view_id)

    def gather(self) -> "_TrackedArray":
        """Return self during tracing (materialization happens at outer exit if returned)."""
        return self

    def __bool__(self) -> bool:
        """Reject truth-value testing of tracked arrays."""
        raise _OuterAbort("truth value of tracked array requested")

    def __len__(self) -> int:
        """Return leading dimension length as in NumPy."""
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __getitem__(self, index: Any) -> "_TrackedArray":
        """Return a static slice/integer view of this tracked array."""
        if self._expr is not None:
            self._tracer.materialize_tracked(self)
        assert self._view_id is not None
        new_view = _slice_view(self._tracer.views[self._view_id], index)
        if not new_view.shape:
            raise _OuterAbort("scalar element extraction unsupported in outer loop")
        return _TrackedArray(self._tracer, new_view.shape, view_id=self._tracer.intern_view(new_view))

    def __setitem__(self, index: Any, value: Any) -> None:
        """Emit an assignment into a slice view (or whole array) of this tracked array."""
        if self._expr is not None:
            raise _OuterAbort("cannot assign into an expression result")
        assert self._view_id is not None
        if isinstance(value, _TrackedArray) and value._view_id == self._view_id:
            return
        dst_view = _slice_view(self._tracer.views[self._view_id], index)
        if not dst_view.shape:
            raise _OuterAbort("scalar element assignment unsupported in outer loop")
        dst_view_id = self._tracer.intern_view(dst_view)
        self._tracer.emit_assign(dst_view_id, value)

    def _binary(self, other: Any, op: Any, reverse: bool = False) -> "_TrackedArray":
        """Record a binary elementwise expression node."""
        if op not in _BINARY_OPS:
            raise _OuterAbort(f"unsupported binary op {op}")
        ufunc, name = _BINARY_OPS[op]
        left, right = (other, self) if reverse else (self, other)
        return self._tracer.make_expr(ufunc, name, (left, right))

    def _unary(self, op: Any) -> "_TrackedArray":
        """Record a unary elementwise expression node."""
        if op not in _UNARY_OPS:
            raise _OuterAbort(f"unsupported unary op {op}")
        ufunc, name = _UNARY_OPS[op]
        return self._tracer.make_expr(ufunc, name, (self,))

    def _inplace(self, other: Any, op: Any) -> "_TrackedArray":
        """Emit an in-place elementwise update into this tracked array's view."""
        if self._expr is not None:
            raise _OuterAbort("cannot mutate an expression result in place")
        assert self._view_id is not None
        ufunc, name = _INPLACE_UFUNC[op]
        other_id = id(other) if isinstance(other, _TrackedArray) else -1
        rhs = self._tracer.make_expr(ufunc, name, (self, other))
        del other
        self._tracer.emit_assign(self._view_id, rhs, inplace_other_id=other_id)
        return self

    def __add__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.add)

    def __radd__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.add, reverse=True)

    def __sub__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.sub)

    def __rsub__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.sub, reverse=True)

    def __mul__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.mul)

    def __rmul__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.mul, reverse=True)

    def __truediv__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.truediv, reverse=True)

    def __pow__(self, other: Any) -> "_TrackedArray":
        if type(other) in (int, float) and other in fuse.SQUARE_EXPONENTS:
            return self._tracer.make_expr(np.power, "power", (self, other))
        raise _OuterAbort("unsupported power exponent in outer loop")

    def __neg__(self) -> "_TrackedArray":
        return self._unary(operator.neg)

    def __abs__(self) -> "_TrackedArray":
        return self._unary(operator.abs)

    def __gt__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.gt)

    def __ge__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.ge)

    def __lt__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.lt)

    def __le__(self, other: Any) -> "_TrackedArray":
        return self._binary(other, operator.le)

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return self._binary(other, operator.eq)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return self._binary(other, operator.ne)

    def __iadd__(self, other: Any) -> "_TrackedArray":
        return self._inplace(other, operator.iadd)

    def __isub__(self, other: Any) -> "_TrackedArray":
        return self._inplace(other, operator.isub)

    def __imul__(self, other: Any) -> "_TrackedArray":
        return self._inplace(other, operator.imul)

    def __itruediv__(self, other: Any) -> "_TrackedArray":
        return self._inplace(other, operator.itruediv)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Intercept NumPy ufunc calls such as ``np.sqrt(x)`` or ``2 * x``."""
        if method != "__call__" or kwargs:
            raise _OuterAbort("unsupported ufunc method or kwargs")
        if ufunc in _UNARY_OPS and len(inputs) == 1:
            uf, name = _UNARY_OPS[ufunc]
            return self._tracer.make_expr(uf, name, (inputs[0],))
        if ufunc in _BINARY_OPS and len(inputs) == 2:
            uf, name = _BINARY_OPS[ufunc]
            return self._tracer.make_expr(uf, name, (inputs[0], inputs[1]))
        if ufunc is np.power and len(inputs) == 2 and type(inputs[1]) in (int, float) and inputs[1] in fuse.SQUARE_EXPONENTS:
            return self._tracer.make_expr(np.power, "power", (inputs[0], inputs[1]))
        raise _OuterAbort(f"unsupported ufunc {ufunc}")

    def __array_function__(self, func: Any, types_tuple: Any, args: tuple, kwargs: dict) -> Any:
        """Forward ``np.where`` / ``np.asarray`` / ``np.empty_like`` etc. when called with tracked arrays."""
        if kwargs:
            raise _OuterAbort(f"unsupported kwargs for {func}")
        return self._tracer.tracked_np.dispatch(func, args)


def _normalize_scalar(value: Any) -> float:
    """Convert a Python or NumPy numeric scalar to a Python float, or abort."""
    if isinstance(value, _CountArg):
        value = value._mark_used()
    if type(value) in _SCALAR_TYPES or isinstance(value, _SCALAR_TYPES):
        return float(value)
    raise _OuterAbort(f"unsupported scalar operand {type(value)}")


def _slice_view(view: ViewDesc, index: Any) -> ViewDesc:
    """Compute a static ``ViewDesc`` for integer and positive-step slice indexing.

    Args:
        view: Source view descriptor.
        index: Single index or tuple of ints, slices, and ``Ellipsis``.

    Returns:
        Resulting ``ViewDesc``.

    Raises:
        _OuterAbort: If indexing uses arrays, negative steps, or unsupported objects.
    """
    items = index if type(index) is tuple else (index,)
    if Ellipsis in items:
        if items.count(Ellipsis) > 1:
            raise _OuterAbort("multiple Ellipsis unsupported")
        pos = items.index(Ellipsis)
        non_none = sum(1 for item in items if item is not None and item is not Ellipsis)
        fill = len(view.shape) - non_none
        if fill < 0:
            raise _OuterAbort("too many indices")
        items = items[:pos] + (slice(None),) * fill + items[pos + 1:]
    new_offset = view.offset_bytes
    new_shape: list[int] = []
    new_strides: list[int] = []
    axis = 0
    for item in items:
        if item is None:
            new_shape.append(1)
            new_strides.append(0)
            continue
        if axis >= len(view.shape):
            raise _OuterAbort("too many indices for array")
        dim = view.shape[axis]
        stride = view.strides[axis]
        if isinstance(item, _OuterIterVal):
            raise _OuterAbort("loop index used in array subscript")
        if isinstance(item, _CountArg):
            item = item._mark_used()
        if isinstance(item, (int, np.integer)):
            idx = int(item)
            if idx < 0:
                idx += dim
            if idx < 0 or idx >= dim:
                raise _OuterAbort("index out of bounds")
            new_offset += idx * stride
            axis += 1
        elif type(item) is slice:
            if item.step is not None and item.step != 1:
                raise _OuterAbort("non-unit slice step unsupported")
            start, stop, step = item.indices(dim)
            if step != 1 or start > stop:
                raise _OuterAbort("empty or non-unit slice")
            length = stop - start
            if length == 0:
                raise _OuterAbort("zero-length slice unsupported")
            new_offset += start * stride
            new_shape.append(length)
            new_strides.append(stride)
            axis += 1
        else:
            raise _OuterAbort(f"unsupported index component {type(item)}")
    while axis < len(view.shape):
        new_shape.append(view.shape[axis])
        new_strides.append(view.strides[axis])
        axis += 1
    if len(new_shape) > MAX_NDIM:
        raise _OuterAbort("too many dimensions")
    return ViewDesc(view.buf_id, new_offset, tuple(new_shape), tuple(new_strides))


class _TrackedNumPy:
    """NumPy stand-in active while tracing a candidate outer-loop function."""

    def __init__(self, tracer: "_OuterTracer") -> None:
        """Bind this NumPy stand-in to ``tracer``."""
        self._tracer = tracer

    def _check_dtype(self, dtype: Any) -> None:
        """Abort if an explicit dtype other than float64 is requested."""
        if dtype is not None and np.dtype(dtype) != FLOAT64:
            raise _OuterAbort(f"non-float64 dtype {dtype} unsupported")

    def _normalize_shape(self, shape: Any) -> tuple[int, ...]:
        """Validate and convert a shape specification into a tuple of positive ints."""
        if isinstance(shape, _CountArg):
            shape = (shape._mark_used(),)
        elif isinstance(shape, (int, np.integer)):
            shape = (int(shape),)
        elif isinstance(shape, (tuple, list)):
            out = []
            for dim in shape:
                if isinstance(dim, _CountArg):
                    dim = dim._mark_used()
                if not isinstance(dim, (int, np.integer)):
                    raise _OuterAbort("non-integer shape dimension")
                out.append(int(dim))
            shape = tuple(out)
        else:
            raise _OuterAbort("unsupported shape object")
        if not shape or len(shape) > MAX_NDIM or any(d <= 0 for d in shape):
            raise _OuterAbort("empty or oversized shape")
        return shape

    def asarray(self, obj: Any, dtype: Any = None) -> _TrackedArray:
        """Return a tracked array unchanged or wrap an existing concrete input array."""
        self._check_dtype(dtype)
        if isinstance(obj, _TrackedArray):
            return obj
        raise _OuterAbort("asarray on untracked array")

    def array(self, obj: Any, dtype: Any = None, copy: bool = True) -> _TrackedArray:
        """Allocate a fresh tracked copy of ``obj`` (or return ``obj`` when ``copy=False``)."""
        self._check_dtype(dtype)
        if isinstance(obj, _TrackedArray):
            return obj.copy() if copy else obj
        raise _OuterAbort("array() on untracked object")

    def zeros(self, shape: Any, dtype: Any = None) -> _TrackedArray:
        """Allocate a fresh float64 buffer and emit a zero fill step."""
        self._check_dtype(dtype)
        dims = self._normalize_shape(shape)
        return self._tracer.emit_alloc_fill(dims, 0.0)

    def empty(self, shape: Any, dtype: Any = None) -> _TrackedArray:
        """Allocate an uninitialized fresh float64 buffer."""
        self._check_dtype(dtype)
        dims = self._normalize_shape(shape)
        return self._tracer.emit_alloc_empty(dims)

    def zeros_like(self, proto: Any, dtype: Any = None) -> _TrackedArray:
        """Allocate a fresh zero-filled buffer matching ``proto.shape``."""
        self._check_dtype(dtype)
        if not isinstance(proto, _TrackedArray):
            raise _OuterAbort("zeros_like on untracked array")
        return self._tracer.emit_alloc_fill(proto.shape, 0.0)

    def empty_like(self, proto: Any, dtype: Any = None) -> _TrackedArray:
        """Allocate a fresh buffer matching ``proto.shape``."""
        self._check_dtype(dtype)
        if not isinstance(proto, _TrackedArray):
            raise _OuterAbort("empty_like on untracked array")
        return self._tracer.emit_alloc_empty(proto.shape)

    def where(self, cond: Any, x: Any, y: Any) -> _TrackedArray:
        """Record an elementwise ``np.where`` expression."""
        return self._tracer.make_expr(np.where, "where", (cond, x, y))

    def dispatch(self, func: Any, args: tuple) -> Any:
        """Handle NumPy functions routed through ``__array_function__``."""
        if func is np.asarray and len(args) == 1:
            return self.asarray(args[0])
        if func is np.array and len(args) == 1:
            return self.array(args[0])
        if func is np.empty_like and len(args) == 1:
            return self.empty_like(args[0])
        if func is np.zeros_like and len(args) == 1:
            return self.zeros_like(args[0])
        if func is np.where and len(args) == 3:
            return self.where(args[0], args[1], args[2])
        if func in _UNARY_OPS and len(args) == 1:
            uf, name = _UNARY_OPS[func]
            return self._tracer.make_expr(uf, name, (args[0],))
        if func in _BINARY_OPS and len(args) == 2:
            uf, name = _BINARY_OPS[func]
            return self._tracer.make_expr(uf, name, (args[0], args[1]))
        raise _OuterAbort(f"unsupported NumPy function {func}")

    def __getattr__(self, name: str) -> Any:
        """Provide elementwise ufuncs on ``np.<name>`` and reject unsupported attributes."""
        target = getattr(np, name, None)
        if target in _UNARY_OPS:
            uf, op_name = _UNARY_OPS[target]
            return lambda x: self._tracer.make_expr(uf, op_name, (x,))
        if target in _BINARY_OPS:
            uf, op_name = _BINARY_OPS[target]
            return lambda a, b: self._tracer.make_expr(uf, op_name, (a, b))
        raise _OuterAbort(f"unsupported np.{name}")


class _OuterRange:
    """Counted ``range`` replacement capturing structured ``LoopStep`` nests without annotations."""

    def __init__(self, tracer: "_OuterTracer", *args: Any) -> None:
        """Validate ``range(...)`` bounds and record the trip-count source."""
        if len(args) == 1:
            start, stop = 0, args[0]
        elif len(args) == 2:
            start, stop = args
        else:
            raise _OuterAbort("3-arg range unsupported in outer loop")
        if isinstance(start, _CountArg):
            start = start._mark_used()
        if not isinstance(start, (int, np.integer)) or int(start) != 0:
            raise _OuterAbort("non-zero range start unsupported")
        if isinstance(stop, _CountArg):
            self._count_source: tuple[str, int] = ("arg", stop.arg_idx)
            self._count = int(stop)
        elif isinstance(stop, (int, np.integer)) and not isinstance(stop, bool):
            self._count_source = ("const", int(stop))
            self._count = int(stop)
        else:
            raise _OuterAbort("non-integer range bound")
        if self._count < 0:
            self._count = 0
        self._tracer = tracer

    def __iter__(self) -> "_OuterRangeIter":
        """Begin capturing a counted loop iteration sequence."""
        if self._count < 2:
            raise _OuterAbort("need >= 2 iterations during trace to verify loop body")
        return _OuterRangeIter(self._tracer, self._count_source, self._count)


class _OuterRangeIter:
    """Iterator driving iterations 0, 1 (and 2 on cyclic permutation) and fast-forwarding the rest."""

    def __init__(self, tracer: "_OuterTracer", count_source: tuple[str, int], total_count: int) -> None:
        """Initialize loop-body capture state."""
        self._tracer = tracer
        self._count_source = count_source
        self._total_count = total_count
        self._iter = 0
        self._body0: list[Any] = []
        self._locals0: tuple[int, ...] = ()
        self._body1: list[Any] = []
        self._locals1: tuple[int, ...] = ()
        self._perm: dict[int, int] = {}
        self._need_third = False

    def __iter__(self) -> "_OuterRangeIter":
        """Return self as iterator."""
        return self

    def __next__(self) -> _OuterIterVal:
        """Advance trace capture by one iteration or finalize and fast-forward remaining iterations."""
        if self._iter == 0:
            self._tracer.begin_loop()
            self._iter = 1
            return _OuterIterVal()

        if self._iter == 1:
            self._body0, self._locals0 = self._tracer.end_loop()
            self._tracer.begin_loop()
            self._iter = 2
            return _OuterIterVal()

        if self._iter == 2:
            self._body1, self._locals1 = self._tracer.end_loop()
            matched, perm = self._tracer.match_loop_bodies(self._body0, self._locals0, self._body1, self._locals1)
            if not matched:
                raise _OuterAbort("loop iterations 0 and 1 do not match")
            self._perm = perm
            if perm:
                if self._total_count < 3:
                    raise _OuterAbort("cyclic buffer rotation requires >= 3 iterations during trace")
                self._need_third = True
                self._tracer.begin_loop()
                self._iter = 3
                return _OuterIterVal()
            self._finish_and_fast_forward(2)
            raise StopIteration

        if self._iter == 3 and self._need_third:
            body2, locals2 = self._tracer.end_loop()
            matched2, perm2 = self._tracer.match_loop_bodies(self._body1, self._locals1, body2, locals2)
            if not matched2 or perm2 != self._perm:
                raise _OuterAbort("loop iteration 2 did not preserve buffer permutation")
            self._finish_and_fast_forward(3)
            raise StopIteration

        raise StopIteration

    def _finish_and_fast_forward(self, done_iters: int) -> None:
        """Emit the ``LoopStep`` IR node and execute ``total_count - done_iters`` iterations in C."""
        rotate = None
        if self._perm:
            to_bufs = tuple(sorted(self._perm.keys()))
            from_bufs = tuple(self._perm[b] for b in to_bufs)
            rotate = RotateStep(from_bufs=from_bufs, to_bufs=to_bufs)
        count_slot = self._tracer.intern_count_source(self._count_source, self._total_count)
        step = LoopStep(
            count_slot=count_slot,
            trace_count=self._total_count,
            body=tuple(self._body0),
            local_buf_ids=self._locals0,
            rotate=rotate,
        )
        self._tracer.emit_step(step)
        remaining = self._total_count - done_iters
        if remaining > 0:
            self._tracer.fast_forward_loop(step, remaining)
        self._tracer.record_loop_rotation(step, done_iters)


def _c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Compute C-contiguous byte strides for a float64 array of ``shape``."""
    strides = [0] * len(shape)
    stride = FLOAT64_BYTES
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def _broadcast_shapes(shapes: list[tuple[int, ...]]) -> tuple[int, ...]:
    """Compute NumPy broadcast shape of non-empty shapes, or abort on mismatch."""
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError as exc:
        raise _OuterAbort(f"broadcast error: {exc}") from exc


def _collect_expr_deps(args: tuple[Any, ...]) -> frozenset[int]:
    """Collect root buffer ids transitively read by ``args``."""
    deps: set[int] = set()
    for arg in args:
        if isinstance(arg, _TrackedArray):
            if arg._expr is not None:
                deps.update(arg._expr.dep_bufs)
            elif arg._view_id is not None:
                deps.add(arg._tracer.views[arg._view_id].buf_id)
    return frozenset(deps)


def _convert_expr_item(
    item: Any,
    tracer: "_OuterTracer",
    nodes_by_seq: dict[int, fuse.Node],
    todo: list[fuse.Node],
    leaf_views: dict[int, int],
    counter: list[int],
) -> Any:
    """Recursively convert ``_TrackedArray`` or scalar into a standalone ``fuse.Node`` or float."""
    if not isinstance(item, _TrackedArray):
        return float(item)
    if item._expr is None:
        assert item._view_id is not None
        vid = item._view_id
        view = tracer.views[vid]
        arr = tracer.buf_arrays[view.buf_id]
        counter[0] += 1
        leaf_arr = tracer._view_of_array(arr, view)
        leaf = fuse.Node(counter[0], "array", None, (), {}, view.shape, FLOAT64, value=leaf_arr)
        leaf_views[id(leaf)] = vid
        return leaf
    cached = nodes_by_seq.get(item._seq)
    if cached is not None:
        return cached
    expr = item._expr
    converted_args = tuple(
        _convert_expr_item(arg, tracer, nodes_by_seq, todo, leaf_views, counter)
        for arg in expr.args
    )
    counter[0] += 1
    node = fuse.Node(counter[0], expr.name, expr.op, converted_args, {}, expr.shape, FLOAT64, kind=expr.kind)
    nodes_by_seq[item._seq] = node
    todo.append(node)
    return node


class _OuterTracer:
    """Traces a Python outer-loop function into structured ``LoopStep`` IR and shadow arrays."""

    def __init__(self, n_args: int, watched: int) -> None:
        """Initialize tracing state for a function with ``n_args`` arguments."""
        self.n_args = n_args
        self.watched = watched
        self._seq = 0
        self.tracked_np = _TrackedNumPy(self)
        self.used_in_expr: set[int] = set()
        self.views: list[ViewDesc] = []
        self._view_intern: dict[ViewDesc, int] = {}
        self.buf_specs: list[BufferSpec] = []
        self.buf_arrays: list[np.ndarray] = []
        self.mutated_bufs: set[int] = set()
        self.scalars: list[float] = []
        self._scalar_intern: dict[float, int] = {}
        self.count_sources: list[tuple[str, int]] = []
        self.count_trace_vals: list[int] = []
        self._count_intern: dict[tuple[str, int], int] = {}
        self._loop_stack: list[tuple[list[Any], list[int]]] = []
        self.top_steps: list[Any] = []
        self._live_exprs: list[weakref.ref[_TrackedArray]] = []
        # Tracks each loop step's rotation `(done_iters, rotate_step)` for return slot resolution.
        self.loop_rotations: list[tuple[int, RotateStep]] = []

    def next_seq(self) -> int:
        """Return a monotonically increasing sequence number for created tracked arrays."""
        self._seq += 1
        return self._seq

    def register_live_expr(self, tracked: _TrackedArray) -> None:
        """Register a pending ``_TrackedArray`` for mutation-invalidation checks."""
        self._live_exprs.append(weakref.ref(tracked))

    def intern_view(self, view: ViewDesc) -> int:
        """Deduplicate and return the integer id of ``view``."""
        vid = self._view_intern.get(view)
        if vid is None:
            vid = len(self.views)
            self.views.append(view)
            self._view_intern[view] = vid
        return vid

    def intern_scalar(self, value: float) -> int:
        """Deduplicate and return the scalar slot id of ``value``."""
        # Distinguish -0.0 from +0.0 via sign bit.
        key = value
        sid = self._scalar_intern.get(key)
        if sid is None or np.copysign(1.0, sid_val := self.scalars[sid]) != np.copysign(1.0, value):
            if sid is not None and sid_val == value:
                # Negative zero vs positive zero collision: allocate a distinct slot.
                sid = len(self.scalars)
                self.scalars.append(value)
                return sid
            sid = len(self.scalars)
            self.scalars.append(value)
            self._scalar_intern[key] = sid
        return sid

    def intern_count_source(self, source: tuple[str, int], trace_val: int) -> int:
        """Return the count slot id for ``source`` (`(\"arg\", idx)` or `(\"const\", n)`)."""
        if source[0] == "arg":
            slot = self._count_intern.get(source)
            if slot is None:
                slot = len(self.count_sources)
                self.count_sources.append(source)
                self.count_trace_vals.append(trace_val)
                self._count_intern[source] = slot
            return slot
        slot = len(self.count_sources)
        self.count_sources.append(source)
        self.count_trace_vals.append(trace_val)
        return slot

    def add_input_buffer(self, arg_idx: int, arr: np.ndarray) -> _TrackedArray:
        """Register an input buffer shadow and return its full-array ``_TrackedArray``."""
        buf_id = len(self.buf_specs)
        shadow = arr.copy() if arr.flags.writeable else arr
        self.buf_specs.append(BufferSpec(
            buf_id=buf_id, kind="input", shape=arr.shape, strides=arr.strides, mutated=False, arg_idx=arg_idx,
        ))
        self.buf_arrays.append(shadow)
        vid = self.intern_view(ViewDesc(buf_id, 0, arr.shape, arr.strides))
        return _TrackedArray(self, arr.shape, view_id=vid)

    def add_local_buffer(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """Allocate a fresh local float64 buffer of ``shape`` and return ``(buf_id, full_view_id)``."""
        buf_id = len(self.buf_specs)
        strides = _c_strides(shape)
        self.buf_specs.append(BufferSpec(
            buf_id=buf_id, kind="local", shape=shape, strides=strides, mutated=False, arg_idx=-1,
        ))
        self.buf_arrays.append(np.empty(shape))
        if self._loop_stack:
            self._loop_stack[-1][1].append(buf_id)
        vid = self.intern_view(ViewDesc(buf_id, 0, shape, strides))
        return buf_id, vid

    def emit_step(self, step: Any) -> None:
        """Append an IR step to the innermost open loop body or top-level sequence."""
        if self._loop_stack:
            self._loop_stack[-1][0].append(step)
        else:
            self.top_steps.append(step)

    def begin_loop(self) -> None:
        """Push a new loop-iteration recording frame."""
        self._loop_stack.append(([], []))

    def end_loop(self) -> tuple[list[Any], tuple[int, ...]]:
        """Pop and return ``(body_steps, local_buf_ids)`` for the finished iteration."""
        steps, local_bufs = self._loop_stack.pop()
        return steps, tuple(local_bufs)

    def record_loop_rotation(self, step: LoopStep, done_iters: int) -> None:
        """Remember cyclic rotation metadata so return slots map to pre-loop positions."""
        if step.rotate is not None:
            self.loop_rotations.append((done_iters, step.rotate))

    def make_expr(self, op: Callable[..., Any], name: str, raw_args: tuple[Any, ...]) -> _TrackedArray:
        """Build a pending ``_ExprNode`` after validating shapes and operand types."""
        shapes = []
        norm_args: list[Any] = []
        for arg in raw_args:
            if isinstance(arg, _TrackedArray):
                shapes.append(arg.shape)
                norm_args.append(arg)
            else:
                norm_args.append(_normalize_scalar(arg))
        if not shapes:
            raise _OuterAbort("expression has no tracked array operand")
        out_shape = shapes[0] if len(shapes) == 1 else _broadcast_shapes(shapes)
        if len(out_shape) > MAX_NDIM:
            raise _OuterAbort("broadcast output exceeds MAX_NDIM")
        args_tup = tuple(norm_args)
        expr = _ExprNode(
            seq=self.next_seq(),
            op=op,
            name=name,
            args=args_tup,
            shape=out_shape,
            dep_bufs=_collect_expr_deps(args_tup),
        )
        return _TrackedArray(self, out_shape, expr=expr)

    def _invalidate_dependents(
        self,
        dst_buf_id: int,
        exclude_expr: _TrackedArray | None = None,
        inplace_other_id: int = -1,
    ) -> None:
        """Materialize externally held pending expressions reading ``dst_buf_id`` before mutation."""
        all_live: list[_TrackedArray] = []
        kept_refs: list[weakref.ref[_TrackedArray]] = []
        for ref in self._live_exprs:
            obj = ref()
            if obj is not None and obj._expr is not None:
                kept_refs.append(ref)
                all_live.append(obj)
        obj = None
        self._live_exprs = kept_refs
        if not all_live:
            return

        internal: dict[int, int] = {}
        for item in all_live:
            assert item._expr is not None
            for arg in item._expr.args:
                if isinstance(arg, _TrackedArray) and arg._expr is not None:
                    key = id(arg)
                    internal[key] = internal.get(key, 0) + 1
        item = arg = None

        spare = fuse._spare_references(all_live)
        to_materialize: list[_TrackedArray] = []
        for item, count in zip(all_live, spare):
            if item is exclude_expr:
                continue
            assert item._expr is not None
            if dst_buf_id not in item._expr.dep_bufs:
                continue
            expected = internal.get(id(item), 0)
            if id(item) == inplace_other_id:
                expected += _INPLACE_STACK_REFS
            if count - fuse._ALONE > expected:
                to_materialize.append(item)
        item = None
        all_live.clear()

        to_materialize.sort(key=lambda expr_arr: expr_arr._seq)
        for target in to_materialize:
            if target._expr is not None:
                self.materialize_tracked(target)

    def _build_fuse_dag(self, tracked: _TrackedArray) -> tuple[list[fuse.Node], dict[int, int]]:
        """Convert a ``_TrackedArray`` expression DAG into standalone ``fuse.Node``s newest-first."""
        nodes_by_seq: dict[int, fuse.Node] = {}
        todo: list[fuse.Node] = []
        leaf_views: dict[int, int] = {}
        counter = [0]
        _convert_expr_item(tracked, self, nodes_by_seq, todo, leaf_views, counter)
        todo.reverse()  # Newest first as `fuse.plan_for_outer` expects.
        return todo, leaf_views

    def _view_of_array(self, root_arr: np.ndarray, view: ViewDesc) -> np.ndarray:
        """Build a concrete ndarray view of ``root_arr`` matching ``view``."""
        return np.ndarray(
            shape=view.shape,
            dtype=FLOAT64,
            buffer=root_arr.data,
            offset=view.offset_bytes,
            strides=view.strides,
        )

    def _compile_dag_into_view(self, expr_tracked: _TrackedArray, dst_view_id: int) -> None:
        """Compile ``expr_tracked`` via ``fuse.plan_for_outer`` and execute into ``dst_view_id``."""
        dst_view = self.views[dst_view_id]
        if expr_tracked.shape != dst_view.shape:
            raise _OuterAbort("assignment expression shape mismatch")
        todo, leaf_views = self._build_fuse_dag(expr_tracked)
        root_node = todo[0]
        # Free `nodes_by_seq` inside `_build_fuse_dag` already; only `todo` holds nodes now.
        planned = fuse.plan_for_outer(todo)
        if planned is None:
            raise _OuterAbort("expression could not be planned by fuse")
        # Ensure every node in `todo` is covered by a planned group or inlined into one.
        covered = set(planned.inner) | set(planned.groups.keys())
        if any(node.number not in covered for node in todo):
            raise _OuterAbort("unsupported intermediate operation in outer-loop expression")

        node_to_view: dict[int, int] = {}
        # Emit groups oldest-first so intermediate groups write scratch views before top reads them.
        for node in reversed(todo):
            group = planned.groups.get(node.number)
            if group is None:
                continue
            if group.kernel is not None or group.result in fuse.REDUCTIONS or not group.steps:
                raise _OuterAbort("non-elementwise group unsupported in outer loop body")
            if node is root_node:
                out_vid = dst_view_id
            else:
                _, out_vid = self.add_local_buffer(group.shape)
                node_to_view[node.number] = out_vid

            array_view_ids: list[int] = []
            scalar_refs: list[tuple[int, int]] = []
            for place, src in enumerate(group.sources):
                is_arr = place < group.arrays
                if type(src) is fuse.Node:
                    if id(src) in leaf_views:
                        vid = leaf_views[id(src)]
                    elif src.number in node_to_view:
                        vid = node_to_view[src.number]
                    else:
                        raise _OuterAbort("unmapped node source in fused group")
                    if is_arr:
                        array_view_ids.append(vid)
                    else:
                        scalar_refs.append((1, vid))
                elif type(src) in (int, float) or isinstance(src, (int, float, np.number)):
                    if is_arr:
                        raise _OuterAbort("unexpected scalar in array slot")
                    scalar_refs.append((0, self.intern_scalar(float(src))))
                else:
                    raise _OuterAbort(f"unsupported group source {type(src)}")

            compiled = fuse.compile_steps(group.steps, group.arrays, len(scalar_refs))
            if compiled is None:
                raise _OuterAbort("failed to compile fused program capsule")
            step = FusedProgramStep(
                steps=group.steps,
                n_arrays=group.arrays,
                n_scalars=len(scalar_refs),
                array_view_ids=tuple(array_view_ids),
                scalar_refs=tuple(scalar_refs),
                out_view_id=out_vid,
                block=fuse.BLOCK_ELEMENTS,
                capsule=compiled,
            )
            self.exec_step_live(step)
            self.emit_step(step)

    def materialize_tracked(self, tracked: _TrackedArray) -> int:
        """Materialize a pending ``_TrackedArray`` into a fresh loop-local buffer view."""
        if tracked._expr is None:
            assert tracked._view_id is not None
            return tracked._view_id
        _, vid = self.add_local_buffer(tracked.shape)
        self._compile_dag_into_view(tracked, vid)
        tracked._expr = None
        tracked._view_id = vid
        tracked._cell_token = object()
        return vid

    def emit_alloc_empty(self, shape: tuple[int, ...]) -> _TrackedArray:
        """Allocate a fresh empty local buffer and return its ``_TrackedArray``."""
        _, vid = self.add_local_buffer(shape)
        return _TrackedArray(self, shape, view_id=vid)

    def emit_alloc_fill(self, shape: tuple[int, ...], value: float) -> _TrackedArray:
        """Allocate a fresh local buffer and emit a ``FillStep``."""
        _, vid = self.add_local_buffer(shape)
        step = FillStep(dst_view_id=vid, scalar_idx=self.intern_scalar(value))
        self.exec_step_live(step)
        self.emit_step(step)
        return _TrackedArray(self, shape, view_id=vid)

    def emit_copy_alloc(self, src_view_id: int) -> _TrackedArray:
        """Allocate a fresh local buffer matching ``src_view_id`` shape and emit ``CopyStep``."""
        src_view = self.views[src_view_id]
        _, dst_vid = self.add_local_buffer(src_view.shape)
        step = CopyStep(dst_view_id=dst_vid, src_view_id=src_view_id)
        self.exec_step_live(step)
        self.emit_step(step)
        return _TrackedArray(self, src_view.shape, view_id=dst_vid)

    def _has_shifted_self_alias(self, dst_view: ViewDesc, rhs: _TrackedArray) -> bool:
        """Say whether ``rhs`` reads a view of ``dst_view.buf_id`` with a different layout."""
        stack: list[Any] = [rhs]
        seen: set[int] = set()
        while stack:
            item = stack.pop()
            if not isinstance(item, _TrackedArray) or item._seq in seen:
                continue
            seen.add(item._seq)
            if item._expr is not None:
                stack.extend(item._expr.args)
            elif item._view_id is not None:
                v = self.views[item._view_id]
                if v.buf_id == dst_view.buf_id and (
                    v.offset_bytes != dst_view.offset_bytes
                    or v.shape != dst_view.shape
                    or v.strides != dst_view.strides
                ):
                    return True
        return False

    def emit_assign(self, dst_view_id: int, value: Any, inplace_other_id: int = -1) -> None:
        """Emit an assignment (scalar fill, view copy, or fused expression) into ``dst_view_id``."""
        dst_view = self.views[dst_view_id]
        self.mutated_bufs.add(dst_view.buf_id)
        exclude = value if isinstance(value, _TrackedArray) else None
        self._invalidate_dependents(dst_view.buf_id, exclude_expr=exclude, inplace_other_id=inplace_other_id)

        if not isinstance(value, _TrackedArray):
            scalar = _normalize_scalar(value)
            step = FillStep(dst_view_id=dst_view_id, scalar_idx=self.intern_scalar(scalar))
            self.exec_step_live(step)
            self.emit_step(step)
            return

        if value.shape != dst_view.shape:
            raise _OuterAbort("broadcasting assignment into view unsupported in outer loop")

        if value._expr is None:
            assert value._view_id is not None
            if value._view_id == dst_view_id:
                return
            src_view = self.views[value._view_id]
            if src_view.buf_id == dst_view.buf_id:
                # Copy between views of the same buffer: test disjointness cleanly; abort if overlapping.
                tmp_step = CopyStep(dst_view_id=dst_view_id, src_view_id=value._view_id)
                self.exec_step_live(tmp_step)
                self.emit_step(tmp_step)
                return
            step = CopyStep(dst_view_id=dst_view_id, src_view_id=value._view_id)
            self.exec_step_live(step)
            self.emit_step(step)
            return

        # Shifted self-alias rule: compute into disjoint scratch then CopyStep into dst_view.
        if self._has_shifted_self_alias(dst_view, value):
            _, scratch_vid = self.add_local_buffer(dst_view.shape)
            self._compile_dag_into_view(value, scratch_vid)
            copy_step = CopyStep(dst_view_id=dst_view_id, src_view_id=scratch_vid)
            self.exec_step_live(copy_step)
            self.emit_step(copy_step)
            return

        self._compile_dag_into_view(value, dst_view_id)

    def exec_step_live(self, step: Any) -> None:
        """Execute a single atomic IR step immediately on the tracer's live shadow arrays."""
        raw = _to_raw_step(step)
        views_meta = tuple((v.buf_id, v.offset_bytes, v.shape, v.strides) for v in self.views)
        spec = (len(self.buf_arrays), views_meta, len(self.scalars), 0, (raw,))
        cap = fuse._fused.compile_loop(spec)
        status, _ = fuse._fused.run_loop(cap, self.buf_arrays, self.scalars, (), self.watched)
        if status != 0:
            raise _OuterAbort(f"atomic step declined or raised FP flag {status}")

    def fast_forward_loop(self, step: LoopStep, remaining: int) -> None:
        """Execute ``remaining`` iterations of ``step`` in C on live shadow buffers."""
        if remaining <= 0:
            return
        local_counts = [0] * len(self.count_sources)
        for slot, val in enumerate(self.count_trace_vals):
            local_counts[slot] = val
        local_counts[step.count_slot] = remaining
        raw = _to_raw_step(step)
        views_meta = tuple((v.buf_id, v.offset_bytes, v.shape, v.strides) for v in self.views)
        spec = (len(self.buf_arrays), views_meta, len(self.scalars), len(local_counts), (raw,))
        cap = fuse._fused.compile_loop(spec)
        status, final_perm = fuse._fused.run_loop(cap, self.buf_arrays, self.scalars, local_counts, self.watched)
        if status != 0 or final_perm is None:
            raise _OuterAbort(f"fast-forward loop declined or raised FP flag {status}")
        # Update `buf_arrays` slots to reflect cyclic rotations executed in C.
        old_arrays = list(self.buf_arrays)
        for slot, src_slot in enumerate(final_perm):
            self.buf_arrays[slot] = old_arrays[src_slot]

    def match_loop_bodies(
        self,
        body0: list[Any],
        locals0: tuple[int, ...],
        body1: list[Any],
        locals1: tuple[int, ...],
    ) -> tuple[bool, dict[int, int]]:
        """Check whether ``body1`` matches ``body0`` up to a bijection of external buffers.

        Args:
            body0: Steps captured in iteration 0.
            locals0: Buffer ids allocated inside iteration 0.
            body1: Steps captured in iteration 1.
            locals1: Buffer ids allocated inside iteration 1.

        Returns:
            ``(True, external_perm)`` when ``body1`` is structurally identical to ``body0``
            under a valid permutation ``external_perm[b0] = b1`` (with fixed points omitted),
            else ``(False, {})``.
        """
        if len(body0) != len(body1) or len(locals0) != len(locals1):
            return False, {}
        local0_set = set(locals0)
        local1_set = set(locals1)
        buf_map: dict[int, int] = {}
        for b0, b1 in zip(locals0, locals1):
            if self.buf_specs[b0].shape != self.buf_specs[b1].shape:
                return False, {}
            buf_map[b0] = b1

        def match_view(v0_id: int, v1_id: int) -> bool:
            """Match two view ids up to ``buf_map``."""
            v0, v1 = self.views[v0_id], self.views[v1_id]
            if v0.offset_bytes != v1.offset_bytes or v0.shape != v1.shape or v0.strides != v1.strides:
                return False
            b0, b1 = v0.buf_id, v1.buf_id
            if b0 in local0_set or b1 in local1_set:
                return buf_map.get(b0) == b1
            mapped = buf_map.get(b0)
            if mapped is None:
                if b1 in buf_map.values():
                    return False
                buf_map[b0] = b1
                return True
            return mapped == b1

        def match_steps(seq0: tuple[Any, ...] | list[Any], seq1: tuple[Any, ...] | list[Any]) -> bool:
            """Recursively match two step sequences."""
            if len(seq0) != len(seq1):
                return False
            for s0, s1 in zip(seq0, seq1):
                if type(s0) is not type(s1):
                    return False
                if isinstance(s0, FusedProgramStep):
                    if (s0.steps != s1.steps or s0.n_arrays != s1.n_arrays or s0.n_scalars != s1.n_scalars
                            or len(s0.array_view_ids) != len(s1.array_view_ids)
                            or len(s0.scalar_refs) != len(s1.scalar_refs)
                            or s0.block != s1.block):
                        return False
                    if not all(match_view(a0, a1) for a0, a1 in zip(s0.array_view_ids, s1.array_view_ids)):
                        return False
                    for (is_v0, idx0), (is_v1, idx1) in zip(s0.scalar_refs, s1.scalar_refs):
                        if is_v0 != is_v1:
                            return False
                        if is_v0:
                            if not match_view(idx0, idx1):
                                return False
                        elif self.scalars[idx0] != self.scalars[idx1]:
                            return False
                    if not match_view(s0.out_view_id, s1.out_view_id):
                        return False
                elif isinstance(s0, CopyStep):
                    if not match_view(s0.dst_view_id, s1.dst_view_id) or not match_view(s0.src_view_id, s1.src_view_id):
                        return False
                elif isinstance(s0, FillStep):
                    if self.scalars[s0.scalar_idx] != self.scalars[s1.scalar_idx]:
                        return False
                    if not match_view(s0.dst_view_id, s1.dst_view_id):
                        return False
                elif isinstance(s0, LoopStep):
                    if self.count_sources[s0.count_slot] != self.count_sources[s1.count_slot]:
                        return False
                    if len(s0.local_buf_ids) != len(s1.local_buf_ids):
                        return False
                    for lb0, lb1 in zip(s0.local_buf_ids, s1.local_buf_ids):
                        if self.buf_specs[lb0].shape != self.buf_specs[lb1].shape:
                            return False
                        local0_set.add(lb0)
                        local1_set.add(lb1)
                        buf_map[lb0] = lb1
                    if not match_steps(s0.body, s1.body):
                        return False
                    if s0.rotate is not None or s1.rotate is not None:
                        if s0.rotate is None or s1.rotate is None:
                            return False
                        if len(s0.rotate.to_bufs) != len(s1.rotate.to_bufs):
                            return False
                        for f0, t0, f1, t1 in zip(s0.rotate.from_bufs, s0.rotate.to_bufs,
                                                  s1.rotate.from_bufs, s1.rotate.to_bufs):
                            if buf_map.get(f0, f0) != f1 or buf_map.get(t0, t0) != t1:
                                return False
                else:
                    return False
            return True

        if not match_steps(body0, body1):
            return False, {}

        ext_map = {b0: b1 for b0, b1 in buf_map.items() if b0 not in local0_set}
        if set(ext_map.keys()) != set(ext_map.values()):
            return False, {}
        perm = {b0: b1 for b0, b1 in ext_map.items() if b0 != b1}
        return True, perm


def _to_raw_step(step: Any) -> tuple:
    """Convert an ``OuterLoopNode`` IR step into the raw tuple format expected by ``_fused.compile_loop``."""
    if isinstance(step, FusedProgramStep):
        return (
            fuse._fused.LOOP_OP_PROGRAM,
            step.capsule,
            step.array_view_ids,
            step.scalar_refs,
            step.out_view_id,
            step.block,
        )
    if isinstance(step, CopyStep):
        return (fuse._fused.LOOP_OP_COPY, step.dst_view_id, step.src_view_id)
    if isinstance(step, FillStep):
        return (fuse._fused.LOOP_OP_FILL, step.dst_view_id, step.scalar_idx)
    if isinstance(step, RotateStep):
        return (fuse._fused.LOOP_OP_ROTATE, step.from_bufs, step.to_bufs)
    if isinstance(step, LoopStep):
        body = [_to_raw_step(child) for child in step.body]
        if step.rotate is not None:
            body.append(_to_raw_step(step.rotate))
        return (fuse._fused.LOOP_OP_FOR, step.count_slot, tuple(body))
    raise _OuterAbort(f"unknown IR step {type(step)}")


# ---- Dependence classification reusing `dependences.py` ----


def classify_outer_loop(
    loop_step: LoopStep,
    views: list[ViewDesc],
    buf_specs: list[BufferSpec],
) -> dependences.LoopClassification:
    """Classify a captured ``LoopStep`` conservatively using ``dependences.LoopClassification``.

    Args:
        loop_step: Captured counted loop IR node.
        views: View table referenced by ``loop_step``.
        buf_specs: Buffer specification table.

    Returns:
        A ``dependences.LoopClassification`` summarizing accesses, private scratch
        buffers, cross-iteration dependences, and dependence class.
    """
    accesses: list[dependences.Access] = []
    reads_by_buf: dict[int, set[int]] = {}
    writes_by_buf: dict[int, set[int]] = {}
    scope_slots: list[int] = [loop_step.count_slot]
    local_set = set(loop_step.local_buf_ids)

    def collect(steps: tuple[Any, ...]) -> None:
        """Walk loop body steps recursively to collect buffer reads and writes."""
        for step in steps:
            if isinstance(step, FusedProgramStep):
                for vid in step.array_view_ids:
                    v = views[vid]
                    reads_by_buf.setdefault(v.buf_id, set()).add(vid)
                    accesses.append(dependences.Access(
                        root=v.buf_id, source=vid, mode="read", const=v.offset_bytes,
                        exact=False, op_index=len(accesses),
                    ))
                for is_view, idx in step.scalar_refs:
                    if is_view:
                        v = views[idx]
                        reads_by_buf.setdefault(v.buf_id, set()).add(idx)
                        accesses.append(dependences.Access(
                            root=v.buf_id, source=idx, mode="read", const=v.offset_bytes,
                            exact=False, op_index=len(accesses),
                        ))
                ov = views[step.out_view_id]
                writes_by_buf.setdefault(ov.buf_id, set()).add(step.out_view_id)
                accesses.append(dependences.Access(
                    root=ov.buf_id, source=step.out_view_id, mode="write", const=ov.offset_bytes,
                    exact=False, op_index=len(accesses),
                ))
            elif isinstance(step, CopyStep):
                sv, dv = views[step.src_view_id], views[step.dst_view_id]
                reads_by_buf.setdefault(sv.buf_id, set()).add(step.src_view_id)
                accesses.append(dependences.Access(
                    root=sv.buf_id, source=step.src_view_id, mode="read", const=sv.offset_bytes,
                    exact=False, op_index=len(accesses),
                ))
                writes_by_buf.setdefault(dv.buf_id, set()).add(step.dst_view_id)
                accesses.append(dependences.Access(
                    root=dv.buf_id, source=step.dst_view_id, mode="write", const=dv.offset_bytes,
                    exact=False, op_index=len(accesses),
                ))
            elif isinstance(step, FillStep):
                dv = views[step.dst_view_id]
                writes_by_buf.setdefault(dv.buf_id, set()).add(step.dst_view_id)
                accesses.append(dependences.Access(
                    root=dv.buf_id, source=step.dst_view_id, mode="write", const=dv.offset_bytes,
                    exact=False, op_index=len(accesses),
                ))
            elif isinstance(step, LoopStep):
                scope_slots.append(step.count_slot)
                local_set.update(step.local_buf_ids)
                collect(step.body)

    collect(loop_step.body)
    private_buffers = tuple(sorted(
        buf_id for buf_id in local_set
        if buf_id < len(buf_specs) and buf_specs[buf_id].kind == "local"
    ))
    private_set = set(private_buffers)
    rotated_bufs = set(loop_step.rotate.to_bufs) | set(loop_step.rotate.from_bufs) if loop_step.rotate else set()

    witnesses: list[dependences.Dependence] = []
    reasons: list[str] = []
    has_stencil_offset = False
    has_same_offset_carry = False

    rot_reads = {vid for b in rotated_bufs for vid in reads_by_buf.get(b, ())}
    rot_writes = {vid for b in rotated_bufs for vid in writes_by_buf.get(b, ())}
    rot_read_layouts = {(views[v].offset_bytes, views[v].shape, views[v].strides) for v in rot_reads}
    rot_write_layouts = {(views[v].offset_bytes, views[v].shape, views[v].strides) for v in rot_writes}
    rot_stencil = len(rot_read_layouts) > 1 or bool(rot_read_layouts and rot_write_layouts and rot_read_layouts != rot_write_layouts)

    for buf_id in sorted(writes_by_buf):
        if buf_id in private_set and buf_id not in rotated_bufs:
            continue
        read_vids = reads_by_buf.get(buf_id, set())
        write_vids = writes_by_buf[buf_id]
        if buf_id in rotated_bufs:
            witnesses.append(dependences.Dependence(root=buf_id, source="write", sink="read", distance=None))
            if rot_stencil:
                has_stencil_offset = True
            elif rot_reads:
                has_same_offset_carry = True
            continue
        for w_vid in write_vids:
            wv = views[w_vid]
            for r_vid in read_vids:
                rv = views[r_vid]
                if (rv.offset_bytes, rv.shape, rv.strides) != (wv.offset_bytes, wv.shape, wv.strides):
                    has_stencil_offset = True
                    witnesses.append(dependences.Dependence(root=buf_id, source="write", sink="read", distance=None))
                else:
                    has_same_offset_carry = True
                    witnesses.append(dependences.Dependence(root=buf_id, source="write", sink="read", distance=None))

    if has_stencil_offset:
        kind = dependences.STENCIL
        reasons.append("cross-iteration shifted/neighbour array stencil access")
    elif has_same_offset_carry or rotated_bufs:
        kind = dependences.RECURRENCE
        reasons.append("cross-iteration buffer recurrence or cyclic buffer rotation")
    elif not witnesses:
        kind = dependences.INDEPENDENT
        reasons.append("no cross-iteration non-private buffer dependence")
    else:
        kind = dependences.UNKNOWN
        reasons.append("unclassified cross-iteration buffer dependence")

    return dependences.LoopClassification(
        dyn_idx=loop_step.count_slot,
        start=0,
        count=loop_step.trace_count,
        begin=0,
        end=len(loop_step.body),
        kind=kind,
        reasons=tuple(reasons),
        accesses=tuple(accesses),
        carried_scalars=(),
        dependence=bool(witnesses),
        dependences=tuple(witnesses),
        scope_slots=tuple(scope_slots),
        neighbor_offsets={},
        private_buffers=private_buffers,
    )


# ---- Guarded compiled outer-loop plan ----


@dataclass(frozen=True, slots=True)
class _ArrayArgGuard:
    """Runtime guard metadata for one array argument."""

    arg_idx: int
    buf_id: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    mutated: bool


class OuterLoopPlan:
    """Compiled, guarded outer-loop plan callable directly from ``_replay.c``."""

    def __init__(
        self,
        compiled_loop: Any,
        n_args: int,
        array_guards: tuple[_ArrayArgGuard, ...],
        scalar_guards: tuple[tuple[int, Any], ...],
        count_sources: tuple[tuple[str, int], ...],
        buf_specs: tuple[BufferSpec, ...],
        scalars: tuple[float, ...],
        guarded_globals: tuple[tuple[str, Any, bool], ...],
        return_spec: Any,
        abort_sentinel: Any,
    ) -> None:
        """Store compiled C capsule, input guards, buffer layout, and return reconstruction spec."""
        self.compiled_loop = compiled_loop
        self.n_args = n_args
        self.array_guards = array_guards
        self.scalar_guards = scalar_guards
        self.count_sources = count_sources
        self.buf_specs = buf_specs
        self.scalars = scalars
        self.guarded_globals = guarded_globals
        self.return_spec = return_spec
        self._abort_sentinel = abort_sentinel

    def run(self, args_tup: tuple, f_globals: dict[str, Any], f_builtins: dict[str, Any]) -> Any:
        """Verify guards, run the compiled loop in C transactionally, and return the result.

        Args:
            args_tup: Positional arguments tuple from the intercepted Python frame.
            f_globals: Frame globals dictionary.
            f_builtins: Frame builtins dictionary.

        Returns:
            The function's return value (preserving mutated input identity and lazy
            leaf wrapping), or the replay abort sentinel on any guard miss or watched
            floating-point exception.
        """
        if len(args_tup) != self.n_args:
            return self._abort_sentinel
        if f_globals.get("range", _MISSING) is not _MISSING or f_builtins.get("range", _MISSING) is not range:
            return self._abort_sentinel
        for g_name, g_expected, is_np_module in self.guarded_globals:
            g_val = f_globals.get(g_name, _MISSING)
            if is_np_module:
                if g_val is not np and not isinstance(g_val, namespace.LazyNumPy):
                    return self._abort_sentinel
            elif g_val is not g_expected:
                return self._abort_sentinel

        for arg_idx, expected in self.scalar_guards:
            val = args_tup[arg_idx]
            if type(val) is not type(expected) or val != expected:
                return self._abort_sentinel

        counts: list[int] = []
        for kind, val in self.count_sources:
            if kind == "arg":
                c = args_tup[val]
                if type(c) is not int or c < 0:
                    return self._abort_sentinel
                counts.append(c)
            else:
                counts.append(val)

        # Extract concrete ndarrays without materializing any pending LazyArray.
        extracted: list[np.ndarray | None] = [None] * len(self.buf_specs)
        mutated_orig: list[tuple[int, np.ndarray]] = []
        has_lazy_input = any(isinstance(arg, namespace.LazyNumPy) for arg in args_tup) or any(
            is_np_module and isinstance(f_globals.get(g_name), namespace.LazyNumPy)
            for g_name, _, is_np_module in self.guarded_globals
        )
        seen_arrays: list[tuple[np.ndarray, bool]] = []

        for guard in self.array_guards:
            raw_arg = args_tup[guard.arg_idx]
            if type(raw_arg) is np.ndarray:
                arr = raw_arg
            elif isinstance(raw_arg, array.LazyArray):
                if raw_arg._steps:
                    return self._abort_sentinel
                node = raw_arg._node
                if node.operation is not None or node.failure is not None or type(node.value) is not np.ndarray:
                    return self._abort_sentinel
                if guard.mutated and (graph._pending or node.exposed or raw_arg._cell.shared_in_doubt()):
                    return self._abort_sentinel
                arr = node.value
                has_lazy_input = True
            else:
                return self._abort_sentinel

            if (arr.dtype != FLOAT64 or arr.shape != guard.shape or arr.strides != guard.strides
                    or not arr.flags.aligned):
                return self._abort_sentinel
            if guard.mutated and (not arr.flags.writeable or not arr.flags.c_contiguous):
                return self._abort_sentinel

            for prev_arr, prev_mut in seen_arrays:
                if (guard.mutated or prev_mut) and np.shares_memory(arr, prev_arr, max_work=0):
                    return self._abort_sentinel
            seen_arrays.append((arr, guard.mutated))

            if guard.mutated:
                mutated_orig.append((guard.buf_id, arr))
                extracted[guard.buf_id] = arr.copy()
            else:
                extracted[guard.buf_id] = arr

        bufs: list[np.ndarray] = []
        for spec in self.buf_specs:
            if spec.kind == "input":
                arr_buf = extracted[spec.buf_id]
                assert arr_buf is not None
                bufs.append(arr_buf)
            else:
                bufs.append(np.empty(spec.shape))
        extracted.clear()
        seen_arrays.clear()

        watched = fuse._watched_under(np.geterr())
        status, final_perm = fuse._fused.run_loop(self.compiled_loop, bufs, self.scalars, counts, watched)
        if status != 0 or final_perm is None:
            bufs.clear()
            mutated_orig.clear()
            return self._abort_sentinel

        # Commit mutated shadow arrays back into the caller's buffers only after clean completion.
        for buf_id, orig_arr in mutated_orig:
            np.copyto(orig_arr, bufs[final_perm[buf_id]])

        def resolve_ret(spec: Any) -> Any:
            """Reconstruct returned value from ``final_perm`` or original caller argument."""
            if spec is None:
                return None
            tag = spec[0]
            if tag == "arg":
                return args_tup[spec[1]]
            if tag == "buf":
                res_arr = bufs[final_perm[spec[1]]]
                return array.LazyArray(graph.leaf(res_arr)) if has_lazy_input else res_arr
            if tag == "tuple":
                return tuple(resolve_ret(item) for item in spec[1])
            return None

        result = resolve_ret(self.return_spec)
        bufs.clear()
        mutated_orig.clear()
        return result


# ---- Eligibility & top-level entry point ----


def _code_has_loop(code: types.CodeType, f_globals: dict[str, Any], seen: set[int] | None = None) -> bool:
    """Return True if ``code`` or any same-module helper it references contains a ``FOR_ITER``."""
    if seen is None:
        seen = set()
    if id(code) in seen:
        return False
    seen.add(id(code))
    for instr in dis.get_instructions(code):
        if instr.opname == "FOR_ITER":
            return True
    for const in code.co_consts:
        if isinstance(const, types.CodeType) and _code_has_loop(const, f_globals, seen):
            return True
    for name in code.co_names:
        obj = f_globals.get(name)
        if isinstance(obj, types.FunctionType) and obj.__globals__ is f_globals:
            if _code_has_loop(obj.__code__, f_globals, seen):
                return True
    return False


def _extract_input_ndarray(arg: Any) -> tuple[np.ndarray | None, bool]:
    """Return ``(ndarray, is_lazy)`` for an ndarray or non-pending concrete leaf LazyArray."""
    if type(arg) is np.ndarray:
        return arg, False
    if isinstance(arg, array.LazyArray):
        if arg._steps:
            return None, True
        node = arg._node
        if node.operation is not None or node.failure is not None or type(node.value) is not np.ndarray:
            return None, True
        return node.value, True
    return None, False


def _resolve_initial_slot(buf_id: int, tracer: _OuterTracer) -> int:
    """Map a post-trace ``buf_id`` back to its pre-loop buffer slot across completed rotations."""
    slot = buf_id
    for done_iters, rot in reversed(tracer.loop_rotations):
        inv = {from_b: to_b for from_b, to_b in zip(rot.from_bufs, rot.to_bufs)}
        for _ in range(done_iters):
            slot = inv.get(slot, slot)
    return slot


def try_compile(
    func: types.FunctionType,
    args: tuple,
    f_globals: dict[str, Any],
    f_builtins: dict[str, Any],
    abort_sentinel: Any,
) -> tuple[OuterLoopPlan, Any] | None:
    """Attempt to capture, classify, and compile an outer-loop function on one live call.

    Args:
        func: Python function that PEP 523 tape replay declined.
        args: Positional call arguments.
        f_globals: Function globals dictionary.
        f_builtins: Function builtins dictionary.
        abort_sentinel: Sentinel object returned by ``OuterLoopPlan.run`` on guard miss.

    Returns:
        ``(plan, call_result)`` on successful compilation and clean execution, or None
        when the call is ineligible or aborts silently.
    """
    if fuse._fused is None or not hasattr(fuse._fused, "compile_loop"):
        return None
    if func.__defaults__ is not None or func.__kwdefaults__ is not None or func.__closure__ is not None:
        return None
    code = func.__code__
    if not _code_has_loop(code, f_globals):
        return None

    watched = fuse._watched_under(np.geterr())
    tracer = _OuterTracer(len(args), watched)

    traced_args: list[Any] = []
    array_guards_meta: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] = []
    scalar_values: dict[int, Any] = {}
    has_lazy_input = False
    np_arg_indices: list[int] = []
    seen_real_arrs: list[np.ndarray] = []

    for idx, arg in enumerate(args):
        if arg is np or isinstance(arg, namespace.LazyNumPy):
            traced_args.append(tracer.tracked_np)
            np_arg_indices.append(idx)
            if isinstance(arg, namespace.LazyNumPy):
                has_lazy_input = True
            continue
        arr, is_lazy = _extract_input_ndarray(arg)
        if arr is not None:
            if arr.dtype != FLOAT64 or arr.ndim < 1 or arr.ndim > MAX_NDIM or arr.size == 0 or not arr.flags.aligned:
                return None
            if any(np.shares_memory(arr, prev, max_work=0) for prev in seen_real_arrs):
                return None
            seen_real_arrs.append(arr)
            if is_lazy:
                has_lazy_input = True
            tracked = tracer.add_input_buffer(idx, arr)
            assert tracked._view_id is not None
            buf_id = tracer.views[tracked._view_id].buf_id
            array_guards_meta.append((idx, buf_id, arr.shape, arr.strides))
            traced_args.append(tracked)
            continue
        if isinstance(arg, array.LazyArray):
            # Pending or non-leaf LazyArray: never materialize.
            return None
        if type(arg) is int:
            scalar_values[idx] = arg
            traced_args.append(_CountArg(arg, idx, tracer.used_in_expr))
            continue
        if type(arg) in _SCALAR_TYPES or isinstance(arg, _SCALAR_TYPES):
            scalar_values[idx] = arg
            tracer.used_in_expr.add(idx)
            traced_args.append(arg)
            continue
        return None

    if not array_guards_meta:
        return None

    # Temporarily swap NumPy references and `range` in `f_globals` for this trace call.
    saved_globals: dict[str, Any] = {}
    guarded_globals: list[tuple[str, Any, bool]] = []
    for g_name, g_val in list(f_globals.items()):
        if g_val is np or isinstance(g_val, namespace.LazyNumPy):
            saved_globals[g_name] = g_val
            f_globals[g_name] = tracer.tracked_np
            guarded_globals.append((g_name, g_val, True))
    if "range" in f_globals:
        return None
    f_globals["range"] = lambda *r_args: _OuterRange(tracer, *r_args)

    try:
        raw_result = func(*traced_args)
    except _OuterAbort:
        _STATS["compile_aborts"] += 1
        return None
    except Exception:
        _STATS["compile_aborts"] += 1
        return None
    finally:
        for g_name, orig in saved_globals.items():
            f_globals[g_name] = orig
        f_globals.pop("range", None)

    # Must have captured at least one counted loop.
    loop_steps = [step for step in tracer.top_steps if isinstance(step, LoopStep)]
    if not loop_steps:
        return None

    # Validate mutated input arrays are writable and C-contiguous, and check lazy mutation rules.
    for arg_idx, buf_id, _, _ in array_guards_meta:
        if buf_id in tracer.mutated_bufs:
            orig_arg = args[arg_idx]
            real_arr, is_lazy = _extract_input_ndarray(orig_arg)
            assert real_arr is not None
            if not real_arr.flags.writeable or not real_arr.flags.c_contiguous:
                return None
            if is_lazy and (graph._pending or orig_arg._node.exposed or orig_arg._cell.shared_in_doubt()):
                return None

    has_lazy_input = has_lazy_input or any(isinstance(orig, namespace.LazyNumPy) for orig in saved_globals.values())
    rotated_bufs = {b for _, rot in tracer.loop_rotations for b in (*rot.from_bufs, *rot.to_bufs)}

    # Materialize any pending expression returned directly by the function.
    def build_ret_spec(val: Any) -> tuple[Any, Any]:
        """Build return spec and materialize output arrays from live tracer shadow buffers."""
        if val is None:
            return None, None
        if isinstance(val, _TrackedArray):
            if val._expr is not None:
                tracer.materialize_tracked(val)
            assert val._view_id is not None
            v = tracer.views[val._view_id]
            spec = tracer.buf_specs[v.buf_id]
            if (v.offset_bytes != 0 or v.shape != spec.shape or v.strides != spec.strides):
                raise _OuterAbort("returning sub-view of buffer unsupported")
            if spec.kind == "input" and v.buf_id not in rotated_bufs:
                return ("arg", spec.arg_idx), args[spec.arg_idx]
            init_slot = _resolve_initial_slot(v.buf_id, tracer)
            if spec.kind == "input" and init_slot == v.buf_id and v.buf_id not in rotated_bufs:
                return ("arg", spec.arg_idx), args[spec.arg_idx]
            arr_out = tracer.buf_arrays[v.buf_id]
            wrapped = array.LazyArray(graph.leaf(arr_out)) if has_lazy_input else arr_out
            return ("buf", init_slot), wrapped
        if isinstance(val, tuple):
            specs = []
            items = []
            for item in val:
                s, r = build_ret_spec(item)
                specs.append(s)
                items.append(r)
            return ("tuple", tuple(specs)), tuple(items)
        raise _OuterAbort(f"unsupported return type {type(val)}")

    try:
        return_spec, final_result = build_ret_spec(raw_result)
    except _OuterAbort:
        _STATS["compile_aborts"] += 1
        return None

    # Mark mutated buffer specs (and any buffers rotated with them) before compiling.
    mutated_all = set(tracer.mutated_bufs)
    changed = True
    while changed:
        changed = False
        for _, rot in tracer.loop_rotations:
            for fb, tb in zip(rot.from_bufs, rot.to_bufs):
                if tb in mutated_all and fb not in mutated_all:
                    mutated_all.add(fb)
                    changed = True
    final_specs = tuple(
        BufferSpec(
            buf_id=s.buf_id, kind=s.kind, shape=s.shape, strides=s.strides,
            mutated=(s.buf_id in mutated_all), arg_idx=s.arg_idx,
        )
        for s in tracer.buf_specs
    )

    # Compact unused local buffers (such as validation iteration allocations) and unused views.
    orig_array_guards_meta = list(array_guards_meta)
    top_steps, compact_views, final_specs, array_guards_meta, return_spec = _compact_plan_ir(
        tracer.top_steps, tracer.views, final_specs, array_guards_meta, return_spec,
    )
    loop_steps = [step for step in top_steps if isinstance(step, LoopStep)]

    # Compile full loop structure into C capsule.
    views_meta = tuple((v.buf_id, v.offset_bytes, v.shape, v.strides) for v in compact_views)
    raw_body = tuple(_to_raw_step(step) for step in top_steps)
    spec = (len(final_specs), views_meta, len(tracer.scalars), len(tracer.count_sources), raw_body)
    try:
        compiled_loop = fuse._fused.compile_loop(spec)
    except Exception:
        _STATS["compile_aborts"] += 1
        return None

    # Classify captured loops conservatively via `dependences.LoopClassification`.
    classifications = tuple(classify_outer_loop(ls, compact_views, list(final_specs)) for ls in loop_steps)
    _LOOP_CLASSIFICATIONS[code] = classifications
    _LOOP_CLASSES[code] = tuple(c.kind for c in classifications)

    # Commit mutated shadow arrays from the trace call into the caller's original arrays.
    for arg_idx, orig_buf_id, _, _ in orig_array_guards_meta:
        if orig_buf_id in mutated_all:
            orig_arr, _ = _extract_input_ndarray(args[arg_idx])
            assert orig_arr is not None
            np.copyto(orig_arr, tracer.buf_arrays[orig_buf_id])

    # Build final runtime guards.
    array_guards = tuple(
        _ArrayArgGuard(
            arg_idx=arg_idx,
            buf_id=buf_id,
            shape=shape,
            strides=strides,
            mutated=final_specs[buf_id].mutated,
        )
        for arg_idx, buf_id, shape, strides in array_guards_meta
    )
    count_arg_indices = {val for kind, val in tracer.count_sources if kind == "arg"}
    scalar_guards = tuple(
        (idx, scalar_values[idx])
        for idx in sorted(scalar_values)
        if idx in tracer.used_in_expr or idx not in count_arg_indices
    )

    plan = OuterLoopPlan(
        compiled_loop=compiled_loop,
        n_args=len(args),
        array_guards=array_guards,
        scalar_guards=scalar_guards,
        count_sources=tuple(tracer.count_sources),
        buf_specs=final_specs,
        scalars=tuple(tracer.scalars),
        guarded_globals=tuple(guarded_globals),
        return_spec=return_spec,
        abort_sentinel=abort_sentinel,
    )
    # Also guard positional `np` arguments inside `OuterLoopPlan` if present.
    if np_arg_indices:
        plan = _wrap_np_arg_guard(plan, np_arg_indices)

    _STATS["compiles"] += 1
    tracer.buf_arrays.clear()
    return plan, final_result


def _wrap_np_arg_guard(plan: OuterLoopPlan, np_arg_indices: list[int]) -> OuterLoopPlan:
    """Wrap ``plan.run`` to verify positional ``np`` / ``LazyNumPy`` arguments."""
    orig_run = plan.run
    indices = tuple(np_arg_indices)
    sentinel = plan._abort_sentinel

    def checked_run(args_tup: tuple, f_globals: dict[str, Any], f_builtins: dict[str, Any]) -> Any:
        """Verify positional ``np`` arguments before running ``plan``."""
        if len(args_tup) != plan.n_args:
            return sentinel
        for idx in indices:
            val = args_tup[idx]
            if val is not np and not isinstance(val, namespace.LazyNumPy):
                return sentinel
        return orig_run(args_tup, f_globals, f_builtins)

    plan.run = checked_run  # type: ignore[method-assign]
    return plan


def _compact_plan_ir(
    top_steps: list[Any],
    views: list[ViewDesc],
    buf_specs: tuple[BufferSpec, ...],
    array_guards_meta: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]],
    return_spec: Any,
) -> tuple[list[Any], list[ViewDesc], tuple[BufferSpec, ...], list[tuple[int, int, tuple[int, ...], tuple[int, ...]]], Any]:
    """Prune unreferenced local buffers and views and compact buffer/view ids cleanly."""
    used_views: set[int] = set()
    used_bufs: set[int] = {s.buf_id for s in buf_specs if s.kind == "input"}

    def walk_steps(steps: tuple[Any, ...] | list[Any]) -> None:
        """Collect all view and buffer ids referenced by ``steps``."""
        for step in steps:
            if isinstance(step, FusedProgramStep):
                used_views.update(step.array_view_ids)
                used_views.add(step.out_view_id)
                for is_v, idx in step.scalar_refs:
                    if is_v:
                        used_views.add(idx)
            elif isinstance(step, CopyStep):
                used_views.add(step.dst_view_id)
                used_views.add(step.src_view_id)
            elif isinstance(step, FillStep):
                used_views.add(step.dst_view_id)
            elif isinstance(step, RotateStep):
                used_bufs.update(step.from_bufs)
                used_bufs.update(step.to_bufs)
            elif isinstance(step, LoopStep):
                if step.rotate is not None:
                    used_bufs.update(step.rotate.from_bufs)
                    used_bufs.update(step.rotate.to_bufs)
                walk_steps(step.body)

    def walk_ret(spec: Any) -> None:
        """Collect buffer ids referenced by ``return_spec``."""
        if spec is None:
            return
        if spec[0] == "buf":
            used_bufs.add(spec[1])
        elif spec[0] == "tuple":
            for item in spec[1]:
                walk_ret(item)

    walk_steps(top_steps)
    walk_ret(return_spec)
    for vid in used_views:
        used_bufs.add(views[vid].buf_id)

    sorted_bufs = sorted(used_bufs)
    sorted_views = sorted(used_views)
    buf_remap = {old_b: new_b for new_b, old_b in enumerate(sorted_bufs)}
    view_remap = {old_v: new_v for new_v, old_v in enumerate(sorted_views)}

    new_views = [
        ViewDesc(buf_remap[views[old_v].buf_id], views[old_v].offset_bytes, views[old_v].shape, views[old_v].strides)
        for old_v in sorted_views
    ]
    new_specs = tuple(
        BufferSpec(buf_remap[s.buf_id], s.kind, s.shape, s.strides, s.mutated, s.arg_idx)
        for old_b in sorted_bufs
        for s in (buf_specs[old_b],)
    )

    def remap_steps(steps: tuple[Any, ...] | list[Any]) -> list[Any]:
        """Rewrite view and buffer ids inside ``steps``."""
        out: list[Any] = []
        for step in steps:
            if isinstance(step, FusedProgramStep):
                out.append(FusedProgramStep(
                    steps=step.steps,
                    n_arrays=step.n_arrays,
                    n_scalars=step.n_scalars,
                    array_view_ids=tuple(view_remap[v] for v in step.array_view_ids),
                    scalar_refs=tuple((is_v, view_remap[idx] if is_v else idx) for is_v, idx in step.scalar_refs),
                    out_view_id=view_remap[step.out_view_id],
                    block=step.block,
                    capsule=step.capsule,
                ))
            elif isinstance(step, CopyStep):
                out.append(CopyStep(dst_view_id=view_remap[step.dst_view_id], src_view_id=view_remap[step.src_view_id]))
            elif isinstance(step, FillStep):
                out.append(FillStep(dst_view_id=view_remap[step.dst_view_id], scalar_idx=step.scalar_idx))
            elif isinstance(step, RotateStep):
                out.append(RotateStep(
                    from_bufs=tuple(buf_remap[b] for b in step.from_bufs),
                    to_bufs=tuple(buf_remap[b] for b in step.to_bufs),
                ))
            elif isinstance(step, LoopStep):
                rot = None
                if step.rotate is not None:
                    rot = RotateStep(
                        from_bufs=tuple(buf_remap[b] for b in step.rotate.from_bufs),
                        to_bufs=tuple(buf_remap[b] for b in step.rotate.to_bufs),
                    )
                out.append(LoopStep(
                    count_slot=step.count_slot,
                    trace_count=step.trace_count,
                    body=tuple(remap_steps(step.body)),
                    local_buf_ids=tuple(buf_remap[b] for b in step.local_buf_ids if b in buf_remap),
                    rotate=rot,
                ))
        return out

    def remap_ret(spec: Any) -> Any:
        """Rewrite buffer ids inside ``return_spec``."""
        if spec is None:
            return None
        if spec[0] == "buf":
            return ("buf", buf_remap[spec[1]])
        if spec[0] == "tuple":
            return ("tuple", tuple(remap_ret(item) for item in spec[1]))
        return spec

    new_steps = remap_steps(top_steps)
    new_guards = [(arg_idx, buf_remap[buf_id], shape, strides) for arg_idx, buf_id, shape, strides in array_guards_meta]
    new_ret = remap_ret(return_spec)
    return new_steps, new_views, new_specs, new_guards, new_ret
