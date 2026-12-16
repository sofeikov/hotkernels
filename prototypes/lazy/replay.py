"""Zero-friction PEP 523 straight-line tape replay for small/medium NumPy functions.

    from prototypes.lazy import replay
    replay.enable()

When enabled on CPython 3.12, 3.13 or 3.14 GIL builds with NumPy 2.x, hot
Python functions operating on small/medium NumPy arrays are traced once by dual
execution (computing real NumPy results while recording a flat IR tape),
statically checked for purity, optimised (CSE, AOT fused-kernel matching,
dead-scratch buffer reuse), and compiled into a C tape replayed directly from
the PEP 523 frame hook.

See `docs/lazy-pep523-replay-design.md` and issues #511, #528.
"""
from __future__ import annotations

import dis
import importlib
import logging
import operator
import struct
import subprocess
import sys
import types
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import array as lazy_array
from . import build_fused, build_replay
from .namespace import LazyNumPy

log = logging.getLogger(__name__)

# CPython versions whose internal frame layout the PEP 523 extension supports.
SUPPORTED_PYTHON_VERSIONS = frozenset({(3, 12), (3, 13), (3, 14)})

# Lazily load the CPython 3.12–3.14 PEP 523 extension and AOT fused kernel module.
_replay: Any = None
_fused: Any = None
if sys.version_info[:2] in SUPPORTED_PYTHON_VERSIONS:
    try:
        build_replay.build()
        _replay = importlib.import_module(".lazy._replay", package="prototypes")
    except (build_replay.NoCompiler, subprocess.CalledProcessError, ImportError) as _exc:
        log.debug("PEP 523 replay extension unavailable: %s", _exc)
        _replay = None
    if _replay is not None and _replay.supported():
        try:
            build_fused.build()
            _fused = importlib.import_module(".lazy._fused", package="prototypes")
        except (build_fused.NoCompiler, subprocess.CalledProcessError, ImportError) as _exc:
            log.debug("fused kernel extension unavailable for replay: %s", _exc)
            _fused = None

# Bytecode opnames that can mutate external state or suspend a frame.
IMPURE_OPNAMES = frozenset({
    "STORE_GLOBAL",
    "DELETE_GLOBAL",
    "STORE_DEREF",
    "DELETE_DEREF",
    "YIELD_VALUE",
    "YIELD_FROM",
    "SEND",
    "IMPORT_NAME",
    "IMPORT_FROM",
    "LOAD_BUILD_CLASS",
})

# Elementwise float64 unary ufuncs supported by OP_UFUNC_UNARY.
SUPPORTED_UNARY_UFUNCS = frozenset({
    np.exp,
    np.log,
    np.tanh,
    np.sqrt,
    np.square,
    np.negative,
    np.absolute,
    np.sin,
    np.cos,
})

# Elementwise float64 binary ufuncs supported by OP_UFUNC_BINARY.
SUPPORTED_BINARY_UFUNCS = frozenset({
    np.add,
    np.subtract,
    np.multiply,
    np.true_divide,
    np.maximum,
    np.minimum,
    np.power,
    np.less,
    np.less_equal,
    np.greater,
    np.greater_equal,
    np.equal,
    np.not_equal,
})

# Scalar unary ufunc -> _replay subop mapping.
SCALAR_UNARY_OPS = (
    {
        np.negative: _replay.SUNARY_NEG,
        np.log: _replay.SUNARY_LOG,
        np.exp: _replay.SUNARY_EXP,
        np.sqrt: _replay.SUNARY_SQRT,
        np.tanh: _replay.SUNARY_TANH,
    }
    if _replay is not None
    else {}
)

# Scalar binary ufunc -> _replay subop mapping.
SCALAR_BINARY_OPS = (
    {
        np.add: _replay.SBIN_ADD,
        np.subtract: _replay.SBIN_SUB,
        np.multiply: _replay.SBIN_MUL,
        np.true_divide: _replay.SBIN_DIV,
    }
    if _replay is not None
    else {}
)

# Default number of calls before tracing a hot function.
DEFAULT_WARMUP = 2
# Maximum trace length accepted by the MVP (guards against huge unrolled loops).
MAX_TAPE_OPS = 65_536
# Maximum elements for a single loop-local/scratch array in a small/medium replay tape.
MAX_TAPE_ELEMS = 65_536
# Maximum elements for a base input/output buffer when a counted loop only touches bounded views/rows.
MAX_TAPE_BASE_ELEMS = 4_000_000
# Dependence class names, full classifications and applied lowerings of loop nodes per code object.
_LOOP_CLASSES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LOOP_CLASSIFICATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LOOP_TRANSFORMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _LoopCaptureFailed(Exception):
    """Raised when a counted loop cannot be represented as a loop node; retry unrolled."""

# Cached mapping of AOT fused kernel name -> (capsule, vectors, scalars, reduces).
_FUSED_CAPSULES: dict[str, tuple[Any, int, int, int]] | None = None
# Cache of code objects that passed/failed static bytecode purity check.
_PURITY_CACHE: dict[int, bool] = {}


class _TraceAbort(Exception):
    """Internal control-flow signal raised when an operation cannot be traced."""


def _fused_table() -> dict[str, tuple[Any, int, int, int]]:
    """Load and cache AOT fused kernel pointers from `_fused`."""
    global _FUSED_CAPSULES
    if _FUSED_CAPSULES is None:
        table: dict[str, tuple[Any, int, int, int]] = {}
        if _fused is not None and hasattr(_fused, "kernel_ptr"):
            for idx, (name, vecs, scals, reduces) in enumerate(_fused.kernels()):
                table[name] = (_fused.kernel_ptr(idx), vecs, scals, reduces)
        _FUSED_CAPSULES = table
    return _FUSED_CAPSULES


def _code_is_pure(code: types.CodeType) -> bool:
    """Check once whether a code object's bytecode avoids external state mutations.

    Local cell stores (which CPython emits for variables captured by a nested
    generator expression or comprehension) are allowed when the function has no
    free variables of its own. Nested code objects are checked recursively;
    generator frames may yield during dual-execution tracing.

    Args:
        code: The Python code object to inspect.

    Returns:
        True if no impure bytecode instruction is present.
    """
    key = id(code)
    cached = _PURITY_CACHE.get(key)
    if cached is not None:
        return cached
    ok = True
    local_cells = not code.co_freevars
    is_generator = bool(code.co_flags & 0x20)
    for instr in dis.get_instructions(code):
        opname = instr.opname
        if opname in ("STORE_DEREF", "DELETE_DEREF") and local_cells:
            continue
        if opname in ("YIELD_VALUE", "YIELD_FROM", "SEND") and is_generator:
            continue
        if opname in IMPURE_OPNAMES:
            ok = False
            break
        if isinstance(instr.argval, types.CodeType) and not _code_is_pure(instr.argval):
            ok = False
            break
    _PURITY_CACHE[key] = ok
    return ok


def _is_plain_number(val: Any) -> bool:
    """Return True for Python int/float or NumPy scalar numbers (excluding bool)."""
    return isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, (bool, np.bool_))


def _unwrap_plain(value: Any) -> Any:
    """Unwrap tracing wrappers to plain NumPy/Python values for plain loop iterations.

    Args:
        value: A value or container possibly holding tracing wrappers.

    Returns:
        The underlying concrete value(s).
    """
    if isinstance(value, TracedArray):
        return value._val
    if isinstance(value, _TracedScalar):
        return value._val
    if isinstance(value, _TracedInt):
        return value._concrete()
    if isinstance(value, _TracedFloat):
        return float(value)
    if isinstance(value, tuple):
        return tuple(_unwrap_plain(v) for v in value)
    if isinstance(value, list):
        return [_unwrap_plain(v) for v in value]
    if isinstance(value, slice):
        return slice(_unwrap_plain(value.start), _unwrap_plain(value.stop), _unwrap_plain(value.step))
    return value


def _set_frame_local(frame: Any, name: str, value: Any) -> None:
    """Update a local variable of a frame, including fast locals on CPython 3.12.

    Args:
        frame: Live `types.FrameType`.
        name: Local variable name.
        value: New value.
    """
    frame.f_locals[name] = value
    try:
        import ctypes
        ctypes.pythonapi.PyFrame_LocalsToFast(ctypes.py_object(frame), ctypes.c_int(1))
    except Exception:  # noqa: BLE001 - Python 3.13+ f_locals writes through to fast locals
        pass


def _carried_changes(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    """Return local variable names whose traced wrapper identity changed between iterations.

    Args:
        before: Locals snapshot before the iteration.
        after: Locals snapshot after the iteration.

    Returns:
        Names of variables that appear to carry traced scalar/array state.
    """
    changed: set[str] = set()
    for name, a in after.items():
        if name.startswith(".") or name not in before:
            continue
        b = before[name]
        if isinstance(b, _TracedScalar) and isinstance(a, _TracedScalar):
            if b._scalar_id != a._scalar_id:
                changed.add(name)
        elif isinstance(b, TracedArray) and isinstance(a, TracedArray):
            if b._buf_id != a._buf_id:
                changed.add(name)
        elif not isinstance(b, (TracedArray, _TracedScalar, _TracedInt)) and isinstance(a, (TracedArray, _TracedScalar)):
            changed.add(name)
    return changed


def _rewrite_scalar_ids(ops: list[dict[str, Any]], mapping: dict[int, int]) -> None:
    """Rewrite scalar slot IDs in a list of tape ops according to a carried-state mapping.

    Args:
        ops: Ops to rewrite in place.
        mapping: Old scalar slot -> canonical scalar slot.
    """
    if not mapping:
        return
    scalar_out_names = {
        _replay.OP_UFUNC_SCALAR_GEN, _replay.OP_SCALAR_UNARY, _replay.OP_SCALAR_BINARY,
        _replay.OP_BUF_TO_SCALAR, _replay.OP_GET_DYN_IDX_SCALAR, _replay.OP_GET_DYN_ELEM,
        _replay.OP_FUSED_REDUCE, _replay.OP_SUM_ALL, _replay.OP_MEAN_ALL,
        _replay.OP_REDUCE_LAST,
    }
    for op in ops:
        if "_loop_role" in op:
            continue
        for key in ("in_scalar0", "in_scalar1"):
            if key in op and op[key] in mapping:
                op[key] = mapping[op[key]]
        if op.get("opcode") in scalar_out_names and op.get("out") in mapping:
            op["out"] = mapping[op["out"]]


def _concrete_int(value: Any) -> int:
    """Convert a plain or traced integer expression to its concrete Python int.

    Args:
        value: int or `_TracedInt`.

    Returns:
        The concrete int value.
    """
    return value._concrete() if isinstance(value, _TracedInt) else int(value)


def _dtype_to_typenum(dtype: np.dtype) -> int:
    """Map a supported NumPy dtype to its `_replay` typenum constant.

    Args:
        dtype: NumPy dtype object.

    Returns:
        The corresponding `_replay.NPY_*` typenum.

    Raises:
        _TraceAbort: If the dtype is not supported by the replay engine.
    """
    dtype = np.dtype(dtype)
    if dtype == np.float64:
        return _replay.NPY_DOUBLE
    if dtype == np.int64:
        return _replay.NPY_INT64
    if dtype == np.float32:
        return _replay.NPY_FLOAT
    if dtype == np.complex128:
        return _replay.NPY_CDOUBLE
    if dtype == np.bool_:
        return _replay.NPY_BOOL
    raise _TraceAbort(f"unsupported dtype {dtype}")


def _typenum_to_dtype(typenum: int) -> np.dtype:
    """Return the NumPy dtype for one of the replay engine's typenums.

    Args:
        typenum: A `_replay.NPY_*` type number.

    Returns:
        The matching NumPy dtype.

    Raises:
        _TraceAbort: If the typenum is unknown.
    """
    mapping = {
        _replay.NPY_DOUBLE: np.dtype(np.float64),
        _replay.NPY_INT64: np.dtype(np.int64),
        _replay.NPY_FLOAT: np.dtype(np.float32),
        _replay.NPY_CDOUBLE: np.dtype(np.complex128),
        _replay.NPY_BOOL: np.dtype(np.bool_),
    }
    try:
        return mapping[typenum]
    except KeyError as exc:
        raise _TraceAbort(f"unsupported typenum {typenum}") from exc


def _cast_scalar(value: Any, typenum: int) -> Any:
    """Cast a scalar constant to the resolved loop dtype for a tape constant.

    Args:
        value: Python or NumPy scalar value.
        typenum: Resolved NumPy typenum of the ufunc loop input.

    Returns:
        A Python/NumPy scalar suitable for `_replay` typed constant parsing.
    """
    dtype = _typenum_to_dtype(typenum)
    if dtype == np.dtype(np.complex128):
        return complex(value)
    if dtype == np.dtype(np.bool_):
        return bool(value)
    if dtype == np.dtype(np.int64):
        return int(value)
    if dtype == np.dtype(np.float32):
        return float(np.float32(value))
    return float(value)


def _resolve_scalar_typenum(array_dtype: np.dtype, scalar: Any) -> int:
    """Resolve the ufunc loop input dtype NumPy gives a scalar beside an array.

    Args:
        array_dtype: The dtype of the array operand.
        scalar: The scalar operand (Python weak scalar or NumPy scalar).

    Returns:
        The resolved NumPy typenum.
    """
    if isinstance(scalar, np.generic):
        return _dtype_to_typenum(scalar.dtype)
    result = np.result_type(np.dtype(array_dtype), scalar)
    return _dtype_to_typenum(result)


def _ufunc_loop_index(ufunc: Any, in_typenums: tuple[int, ...], out_typenum: int) -> int:
    """Find the index of the ufunc loop matching exact input/output typenums.

    Args:
        ufunc: NumPy ufunc object.
        in_typenums: Resolved loop input typenums.
        out_typenum: Resolved loop output typenum.

    Returns:
        Index into `ufunc.types` / `ufunc.functions`.

    Raises:
        _TraceAbort: If no matching loop exists.
    """
    chars = {int(t): _typenum_to_dtype(int(t)).char for t in in_typenums}
    out_char = _typenum_to_dtype(out_typenum).char
    for idx, signature in enumerate(ufunc.types):
        if len(signature) < len(in_typenums) + 2:
            continue
        if signature[-2] != ">" or signature[-1] != out_char:
            continue
        if all(signature[i] == chars[t] for i, t in enumerate(in_typenums)):
            return idx
    raise _TraceAbort(f"no {ufunc.__name__} loop for inputs {in_typenums} -> {out_typenum}")


def _resolve_ufunc_types(ufunc: Any, input_typenums: tuple[int, ...]) -> tuple[int, ...]:
    """Resolve the exact ufunc loop input/output typenums via NumPy.

    Args:
        ufunc: NumPy ufunc object.
        input_typenums: Actual operand typenums (already resolved for weak scalars).

    Returns:
        A tuple of `nin + 1` typenums: loop input types followed by output type.

    Raises:
        _TraceAbort: If NumPy cannot resolve or this engine does not support the loop.
    """
    dtypes = tuple(_typenum_to_dtype(t) for t in input_typenums) + (None,)
    resolved = ufunc.resolve_dtypes(dtypes)
    result = []
    for dtype in resolved:
        if dtype is None:
            raise _TraceAbort(f"unresolved dtype for {ufunc.__name__}")
        result.append(_dtype_to_typenum(np.dtype(dtype)))
    return tuple(result)


def _shadow_array(arr: np.ndarray) -> np.ndarray:
    """Copy an input array for tracing, preserving its shape, strides and layout.

    The tracer executes the traced call once on these copies, so an aborted
    trace never leaves the caller's array partly mutated and a mutation that
    is later replayed cannot be applied twice.

    Args:
        arr: The caller's or global array to copy.

    Returns:
        A writable ndarray over private storage with the same shape, dtype and
        byte strides as `arr`.
    """
    itemsize = arr.dtype.itemsize
    min_off = 0
    max_off = 0
    for dim, stride in zip(arr.shape, arr.strides):
        if dim <= 1:
            continue
        if stride < 0:
            min_off += (dim - 1) * stride
        else:
            max_off += (dim - 1) * stride
    span = max(max_off - min_off, 0) + itemsize
    storage = bytearray(span)
    shadow = np.ndarray(arr.shape, dtype=arr.dtype, buffer=storage, offset=-min_off, strides=arr.strides)
    if arr.size:
        shadow[...] = arr
    return shadow


def _value_same(a: Any, b: Any) -> bool:
    """Compare two tape op field values exactly, including NaN payloads and object identity.

    Args:
        a: First value.
        b: Second value.

    Returns:
        True when the two values are the same tape constant/open.
    """
    if a is b:
        return True
    if isinstance(a, float) and isinstance(b, float):
        return struct.pack("=d", a) == struct.pack("=d", b)
    if isinstance(a, (np.generic, np.ndarray)) or isinstance(b, (np.generic, np.ndarray)):
        try:
            return np.asarray(a).dtype == np.asarray(b).dtype and np.asarray(a).tobytes() == np.asarray(b).tobytes()
        except Exception:  # noqa: BLE001
            return False
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_value_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_value_same(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def _same_op(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Compare two tape op dictionaries structurally.

    Args:
        a: Op emitted in the validation iteration.
        b: Template op recorded in the first iteration.

    Returns:
        True when all fields match.
    """
    if a.keys() != b.keys():
        return False
    return all(_value_same(a[k], b[k]) for k in a)


@dataclass
class _BufInfo:
    """Metadata for one buffer slot in the tape being recorded."""

    # Buffer role: BUF_INPUT, BUF_SCRATCH, BUF_OUTPUT, or BUF_VIEW.
    kind: int
    # NumPy typenum: NPY_DOUBLE, NPY_FLOAT, NPY_CDOUBLE, NPY_INT64 or NPY_BOOL.
    typenum: int
    # Concrete array shape.
    shape: tuple[int, ...]
    # Byte strides relative to the buffer/parent pointer.
    strides: tuple[int, ...] = ()
    # Parent buffer id for BUF_VIEW, or -1.
    parent: int = -1
    # Byte offset from parent pointer for BUF_VIEW.
    offset: int = 0
    # Whether this buffer has been mutated after creation.
    mutated: bool = False
    # Whether the concrete array is C-contiguous with positive strides.
    contiguous: bool = False
    # Original caller/global array for a BUF_INPUT root, else None.
    origin: np.ndarray | None = None
    # Dynamic byte-offset terms for a dynamic BUF_VIEW: (dyn_idx, byte_coeff) pairs.
    dyn_terms: tuple[tuple[int, int], ...] = ()


@dataclass
class _LoopTemplate:
    """The recorded body of one counted loop, used to validate later iterations."""

    # Ops of the loop body, excluding the loop's own BEGIN/END markers.
    ops: list[dict[str, Any]]
    # Canonical buffer IDs allocated inside the body in first-iteration order.
    buf_ids: list[int]
    # Canonical scalar slot IDs allocated inside the body.
    scalar_ids: list[int]
    # Canonical dynamic integer slots allocated inside the body.
    dyn_ids: list[int]


@dataclass
class _ValidationState:
    """Cursor state for validating one loop iteration against its body template."""

    # Template body being validated.
    template: _LoopTemplate
    # Next body op index expected.
    op_cursor: int = 0
    # Next canonical buffer ID expected.
    buf_cursor: int = 0
    # Next canonical scalar slot ID expected.
    scalar_cursor: int = 0
    # Next canonical dynamic slot ID expected.
    dyn_cursor: int = 0
    # Nested loop span map: begin op index -> (index after END, child template).
    spans: dict[int, tuple[int, _LoopTemplate]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Index nested loop markers in the template ops."""
        begins: dict[Any, int] = {}
        for pos, op in enumerate(self.template.ops):
            role = op.get("_loop_role")
            if role == "begin":
                begins[op["loop_id"]] = pos
            elif role == "end":
                loop_id = op["loop_id"]
                begin_pos = begins.get(loop_id)
                if begin_pos is not None:
                    child = self.template.ops[begin_pos]["_child_template"]
                    self.spans[begin_pos] = (pos + 1, child)

    def reset(self) -> None:
        """Reset all cursors for the next iteration of the same template."""
        self.op_cursor = 0
        self.buf_cursor = 0
        self.scalar_cursor = 0
        self.dyn_cursor = 0


@dataclass
class _LoopFrame:
    """One active captured counted loop during tracing/validation/plain execution."""

    # Dynamic integer slot holding the induction variable.
    dyn_idx: int
    # First value of range().
    start: int
    # Number of iterations.
    count: int
    # "record" (first iteration), "validate" (next iteration), or "plain".
    mode: str
    # True when this frame validates a nested loop inside another validation.
    nested: bool = False
    # Where the loop body began in tracer.ops/bufs/scalars/dyn_bounds.
    op_start: int = 0
    buf_start: int = 0
    scalar_start: int = 0
    dyn_start: int = 0
    # Template built from the recorded first iteration.
    template: _LoopTemplate | None = None
    # Validation cursors while mode == "validate".
    validation: _ValidationState | None = None
    # Unique id pairing BEGIN/END markers.
    loop_id: int = 0
    # Peeled first-iteration path (scalar-carried loops): True after iteration 0 was kept as prologue.
    peeled: bool = False
    # Start index of the peeled prologue in tracer.ops.
    prologue_start: int = 0
    # Caller frame locals snapshots around template iterations.
    frame_obj: Any = None
    locals_before: dict[str, Any] | None = None
    # Carried scalar locals to re-wrap at loop exit: local name -> canonical scalar slot.
    carried_scalars: dict[str, int] = field(default_factory=dict)


@dataclass
class _Tracer:
    """Records a straight-line tape during a single dual-execution call."""

    # Number of positional parameters of the traced function.
    n_args: int
    # Function globals dictionary (original reference).
    f_globals: dict[str, Any]
    # Function builtins dictionary.
    f_builtins: dict[str, Any]
    # Guard input specifications for `_replay.register_tape`.
    inputs: list[dict[str, Any]] = field(default_factory=list)
    # Buffer slots allocated during tracing.
    bufs: list[_BufInfo] = field(default_factory=list)
    # Recorded tape instructions (dicts ready for C compilation).
    ops: list[dict[str, Any]] = field(default_factory=list)
    # Number of float64 scalar slots allocated.
    n_scalars: int = 0
    # Dynamic integer slot upper bounds (populated when used as an index).
    dyn_bounds: list[int] = field(default_factory=list)
    # Map from IN_INT_LIST input spec index to its (offset, length) in `dyn_bounds`.
    int_list_specs: list[tuple[int, int, int]] = field(default_factory=list)
    # Set of buffer IDs that belong to caller inputs or globals (read-only unless mutated).
    input_buf_ids: set[int] = field(default_factory=set)
    # Private tracing copy for each BUF_INPUT root, keyed by buffer ID.
    input_shadows: dict[int, np.ndarray] = field(default_factory=dict)
    # Set of code objects checked for purity during this trace (including helpers).
    checked_codes: set[int] = field(default_factory=set)
    # Reason string if tracing aborted cleanly.
    abort_reason: str | None = None
    # Whether counted `range` loops may be captured as loop nodes.
    capture_loops: bool = True
    # Stack of active captured loops (innermost last).
    loop_frames: list[_LoopFrame] = field(default_factory=list)
    # Monotonic loop marker id source.
    loop_counter: int = 0
    # Buffer roots whose frame argument is a LazyArray leaf; replay treats them as read-only arrays.
    lazy_inputs: set[int] = field(default_factory=set)

    def current_mode(self) -> str:
        """Return the execution mode of the innermost active loop, or `record`."""
        return self.loop_frames[-1].mode if self.loop_frames else "record"

    def _validate_state(self) -> _ValidationState | None:
        """Return the active validation cursors, if tracing is validating a loop iteration."""
        if self.loop_frames and self.loop_frames[-1].mode == "validate":
            return self.loop_frames[-1].validation
        return None

    def begin_record_loop(self, start: int, count: int) -> _LoopFrame:
        """Start recording the first iteration of a counted loop.

        Args:
            start: First induction value from `range`.
            count: Number of iterations.

        Returns:
            The new active loop frame.
        """
        dyn_idx = self.new_dyn_slot(0)
        self.loop_counter += 1
        frame = _LoopFrame(
            dyn_idx=dyn_idx,
            start=start,
            count=count,
            mode="record",
            op_start=len(self.ops),
            buf_start=len(self.bufs),
            scalar_start=self.n_scalars,
            dyn_start=len(self.dyn_bounds),
            loop_id=self.loop_counter,
        )
        self.loop_frames.append(frame)
        return frame

    def finish_record_step(self, frame: _LoopFrame) -> None:
        """Snapshot the recorded first iteration as the loop body template.

        Args:
            frame: Loop frame whose first iteration just finished.
        """
        template = _LoopTemplate(
            ops=list(self.ops[frame.op_start:]),
            buf_ids=list(range(frame.buf_start, len(self.bufs))),
            scalar_ids=list(range(frame.scalar_start, self.n_scalars)),
            dyn_ids=list(range(frame.dyn_start, len(self.dyn_bounds))),
        )
        frame.template = template

    def prepare_peel(self, frame: _LoopFrame, after0: dict[str, Any]) -> None:
        """Keep the recorded first iteration as a prologue and prepare to record iteration 1 as the template.

        Args:
            frame: Loop frame whose first iteration just finished.
            after0: Frame locals snapshot after iteration 0.
        """
        self.ops.insert(frame.op_start, {
            "opcode": _replay.OP_SET_DYN_CONST,
            "dyn_idx": int(frame.dyn_idx),
            "m": int(frame.start),
        })
        frame.prologue_start = frame.op_start
        frame.op_start = len(self.ops)
        frame.buf_start = len(self.bufs)
        frame.scalar_start = self.n_scalars
        frame.dyn_start = len(self.dyn_bounds)
        frame.locals_before = after0
        frame.peeled = True

    def finish_peel_record(self, frame: _LoopFrame, after1: dict[str, Any]) -> None:
        """Build the template from iteration 1 and canonicalize carried scalar slots.

        Args:
            frame: Peeled loop frame whose template iteration just finished.
            after1: Frame locals snapshot after iteration 1.
        """
        self.finish_record_step(frame)
        local_before = frame.locals_before or {}
        mapping: dict[int, int] = {}
        for name, a in after1.items():
            b = local_before.get(name)
            if isinstance(b, _TracedScalar) and isinstance(a, _TracedScalar):
                if b._scalar_id != a._scalar_id:
                    mapping[b._scalar_id] = a._scalar_id
                    frame.carried_scalars[name] = a._scalar_id
            elif isinstance(b, TracedArray) and isinstance(a, TracedArray) and b._buf_id != a._buf_id:
                raise _LoopCaptureFailed("carried array rebinding unsupported")
        _rewrite_scalar_ids(self.ops[frame.prologue_start:], mapping)
        frame.start += 1
        frame.count -= 1

    def start_validation_step(self, frame: _LoopFrame) -> None:
        """Begin validating the next loop iteration against the frame template.

        Args:
            frame: Loop frame with a built template.
        """
        if frame.template is None:
            self.finish_record_step(frame)
        frame.validation = _ValidationState(frame.template)
        frame.mode = "validate"

    def finish_validation_step(self, frame: _LoopFrame) -> None:
        """Check that the just-validated iteration consumed the whole template.

        Args:
            frame: Loop frame in validate mode.
        """
        val = frame.validation
        template = frame.template
        if val is None or template is None:
            raise _LoopCaptureFailed("validation state missing")
        if (val.op_cursor != len(template.ops)
                or val.buf_cursor != len(template.buf_ids)
                or val.scalar_cursor != len(template.scalar_ids)
                or val.dyn_cursor != len(template.dyn_ids)):
            log.debug("loop validation mismatch: ops %d/%d bufs %d/%d scalars %d/%d dyn %d/%d",
                      val.op_cursor, len(template.ops), val.buf_cursor, len(template.buf_ids),
                      val.scalar_cursor, len(template.scalar_ids), val.dyn_cursor, len(template.dyn_ids))
            raise _LoopCaptureFailed("loop body variation or scalar carry in validated iteration")

    def reset_validation_step(self, frame: _LoopFrame) -> None:
        """Reset validation cursors for another iteration of a nested loop.

        Args:
            frame: Loop frame in validate mode.
        """
        if frame.validation is None:
            raise _LoopCaptureFailed("validation state missing")
        frame.validation.reset()

    def begin_nested_validation(self, start: int, count: int) -> _LoopFrame:
        """Consume a nested loop marker from the parent template and push a child validation frame.

        Args:
            start: First induction value.
            count: Number of iterations.

        Returns:
            The child validation loop frame.
        """
        parent = self.loop_frames[-1] if self.loop_frames else None
        if parent is None or parent.mode != "validate" or parent.validation is None or parent.template is None:
            raise _LoopCaptureFailed("nested loop validation outside a loop template")
        val = parent.validation
        template = parent.template
        idx = val.op_cursor
        if idx >= len(template.ops):
            raise _LoopCaptureFailed("nested loop missing from parent template")
        marker = template.ops[idx]
        if marker.get("_loop_role") != "begin":
            raise _LoopCaptureFailed("nested loop marker missing")
        if marker.get("n") != count or marker.get("m") != start:
            raise _LoopCaptureFailed("nested loop bounds changed between iterations")
        span = val.spans.get(idx)
        if span is None:
            raise _LoopCaptureFailed("nested loop span missing")
        after_end, child = span
        val.op_cursor = after_end
        val.buf_cursor += len(child.buf_ids)
        val.scalar_cursor += len(child.scalar_ids)
        val.dyn_cursor += 1 + len(child.dyn_ids)
        frame = _LoopFrame(
            dyn_idx=int(marker["dyn_idx"]),
            start=start,
            count=count,
            mode="validate",
            nested=True,
            template=child,
            validation=_ValidationState(child),
            loop_id=int(marker["loop_id"]),
        )
        self.loop_frames.append(frame)
        return frame

    def close_loop_frame(self, frame: _LoopFrame, wrap_loop: bool = True) -> None:
        """Pop a finished loop frame and optionally wrap its body ops in loop markers.

        Args:
            frame: The finished loop frame.
            wrap_loop: True to insert BEGIN/END markers for a recorded loop.
        """
        if not self.loop_frames or self.loop_frames[-1] is not frame:
            raise _LoopCaptureFailed("loop frame stack mismatch")
        self.loop_frames.pop()
        if frame.carried_scalars and frame.frame_obj is not None:
            loc = frame.frame_obj.f_locals
            for name, sid in frame.carried_scalars.items():
                if name in loc:
                    concrete = _unwrap_plain(loc[name])
                    _set_frame_local(frame.frame_obj, name, _TracedScalar(concrete, self, sid))
        frame.frame_obj = None
        if not wrap_loop or frame.template is None:
            return
        begin = {
            "opcode": _replay.OP_LOOP_BEGIN,
            "dyn_idx": int(frame.dyn_idx),
            "n": int(frame.count),
            "m": int(frame.start),
            "k": 0,
            "loop_id": frame.loop_id,
            "_loop_role": "begin",
            "_child_template": frame.template,
        }
        end = {
            "opcode": _replay.OP_LOOP_END,
            "dyn_idx": int(frame.dyn_idx),
            "n": int(frame.count),
            "m": int(frame.start),
            "k": 0,
            "loop_id": frame.loop_id,
            "_loop_role": "end",
        }
        self.ops.insert(frame.op_start, begin)
        self.ops.append(end)

    def new_buf(self, kind: int, arr: np.ndarray) -> int:
        """Allocate a buffer slot for an array.

        Args:
            kind: Buffer role (`BUF_INPUT` or `BUF_SCRATCH`).
            arr: Real NumPy array giving concrete shape and dtype.

        Returns:
            Newly allocated buffer ID.
        """
        if arr.ndim > 4 or arr.size > MAX_TAPE_BASE_ELEMS:
            raise _TraceAbort(f"array shape {arr.shape} out of replay limits")
        typenum = _dtype_to_typenum(arr.dtype)
        shape = tuple(int(d) for d in arr.shape)
        strides = tuple(int(s) for s in arr.strides)
        val = self._validate_state()
        if val is not None:
            if val.buf_cursor >= len(val.template.buf_ids):
                raise _LoopCaptureFailed("extra buffer allocation in loop iteration")
            bid = val.template.buf_ids[val.buf_cursor]
            info = self.bufs[bid]
            if (info.kind != kind or info.typenum != typenum or info.shape != shape
                    or info.strides != strides):
                raise _LoopCaptureFailed("buffer shape/dtype changed between loop iterations")
            val.buf_cursor += 1
            return bid
        bid = len(self.bufs)
        self.bufs.append(_BufInfo(
            kind=kind,
            typenum=typenum,
            shape=shape,
            strides=strides,
            contiguous=bool(arr.flags.c_contiguous),
            origin=arr if kind == _replay.BUF_INPUT else None,
        ))
        if kind == _replay.BUF_INPUT:
            self.input_buf_ids.add(bid)
        return bid

    def new_input(self, arr: np.ndarray) -> tuple[int, np.ndarray]:
        """Allocate a BUF_INPUT root and return its private tracing copy.

        Args:
            arr: The caller's or global array to read and potentially mutate.

        Returns:
            `(buf_id, shadow)` where `shadow` has the same shape, strides and
            values as `arr` and is the array tracing writes modify.
        """
        bid = self.new_buf(_replay.BUF_INPUT, arr)
        shadow = _shadow_array(arr)
        self.input_shadows[bid] = shadow
        return bid, shadow

    def root_buf(self, buf_id: int) -> int:
        """Return the root buffer ID of a buffer or nested view.

        Args:
            buf_id: Buffer slot ID.

        Returns:
            The ancestor buffer ID whose parent is -1.
        """
        seen: set[int] = set()
        while self.bufs[buf_id].parent >= 0 and buf_id not in seen:
            seen.add(buf_id)
            buf_id = self.bufs[buf_id].parent
        return buf_id

    def commit_inputs(self) -> None:
        """Copy tracing shadows of mutated input roots back to the caller's arrays."""
        for bid, shadow in self.input_shadows.items():
            info = self.bufs[bid]
            if info.mutated and info.origin is not None and info.origin.size:
                info.origin[...] = shadow

    def new_view(self, parent: int, parent_val: np.ndarray, view: np.ndarray, delta: int,
                 dyn_terms: tuple[tuple[int, int], ...] = ()) -> int:
        """Allocate a strided view buffer referencing an earlier buffer.

        Args:
            parent: Parent buffer slot ID.
            parent_val: Real NumPy array of the parent view for validation.
            view: Real NumPy view giving the new shape and strides.
            delta: Byte offset of `view`'s first element from `parent_val`'s first element.
            dyn_terms: Dynamic byte-offset terms `(dyn_idx, byte_coeff)` for loop views.

        Returns:
            Newly allocated view buffer ID.
        """
        if view.ndim > 4 or view.size > MAX_TAPE_ELEMS:
            raise _TraceAbort(f"array shape {view.shape} out of replay limits")
        typenum = _dtype_to_typenum(view.dtype)
        shape = tuple(int(d) for d in view.shape)
        strides = tuple(int(s) for s in view.strides)
        terms = tuple((int(s), int(c)) for s, c in dyn_terms if c != 0)
        val = self._validate_state()
        if val is not None:
            if val.buf_cursor >= len(val.template.buf_ids):
                raise _LoopCaptureFailed("extra view allocation in loop iteration")
            bid = val.template.buf_ids[val.buf_cursor]
            info = self.bufs[bid]
            if (info.kind != _replay.BUF_VIEW or info.parent != parent
                    or info.typenum != typenum or info.shape != shape or info.strides != strides
                    or info.offset != int(delta) or info.dyn_terms != terms):
                raise _LoopCaptureFailed("view layout changed between loop iterations")
            val.buf_cursor += 1
            return bid
        bid = len(self.bufs)
        self.bufs.append(_BufInfo(
            kind=_replay.BUF_VIEW,
            typenum=typenum,
            shape=shape,
            strides=strides,
            parent=parent,
            offset=int(delta),
            contiguous=bool(view.flags.c_contiguous),
            dyn_terms=terms,
        ))
        return bid

    def new_dyn_slot(self, bound: int = 0) -> int:
        """Allocate a new dynamic integer slot shared by inputs and computed indices.

        Args:
            bound: Optional checked dimension bound (0 means unchecked).

        Returns:
            Slot index in the tape's `dyn_ints[]` array.
        """
        val = self._validate_state()
        if val is not None:
            if val.dyn_cursor >= len(val.template.dyn_ids):
                raise _LoopCaptureFailed("extra dynamic slot in loop iteration")
            idx = val.template.dyn_ids[val.dyn_cursor]
            val.dyn_cursor += 1
            return idx
        idx = len(self.dyn_bounds)
        self.dyn_bounds.append(bound)
        return idx

    def new_scalar(self) -> int:
        """Allocate and return a new float64 scalar slot ID."""
        val = self._validate_state()
        if val is not None:
            if val.scalar_cursor >= len(val.template.scalar_ids):
                raise _LoopCaptureFailed("extra scalar slot in loop iteration")
            sid = val.template.scalar_ids[val.scalar_cursor]
            val.scalar_cursor += 1
            return sid
        sid = self.n_scalars
        self.n_scalars += 1
        return sid

    def emit(self, op: dict[str, Any]) -> int:
        """Append an instruction to the tape.

        Args:
            op: Instruction dictionary with at least an `opcode` key.

        Returns:
            Index of the appended instruction.
        """
        val = self._validate_state()
        if val is not None:
            if val.op_cursor >= len(val.template.ops):
                raise _LoopCaptureFailed("extra op in loop iteration")
            tpl = val.template.ops[val.op_cursor]
            if "_loop_role" in tpl or not _same_op(op, tpl):
                log.debug("op mismatch at %d: got %s tpl %s", val.op_cursor, op, tpl)
                raise _LoopCaptureFailed("op mismatch in loop iteration")
            idx = val.op_cursor
            val.op_cursor += 1
            return idx
        if len(self.ops) >= MAX_TAPE_OPS:
            raise _TraceAbort("tape exceeded MAX_TAPE_OPS")
        idx = len(self.ops)
        self.ops.append(op)
        return idx

    def record_dyn_bound(self, dyn_idx: int, bound: int) -> None:
        """Tighten the checked dimension bound for a dynamic integer input.

        Args:
            dyn_idx: Slot index in `dyn_ints`.
            bound: Dimension length the index must fall within.
        """
        if self._validate_state() is not None:
            return
        cur = self.dyn_bounds[dyn_idx]
        if cur == 0 or bound < cur:
            self.dyn_bounds[dyn_idx] = bound

    def check_writable(self, buf_id: int) -> None:
        """Mark a target (and its input root, if any) as transactionally written.

        Input and global root arrays are allowed to be written now: replay keeps
        a shadow copy of each mutated root, commits it only after a clean run,
        and leaves the caller's arrays untouched on fallback. Non-contiguous
        input roots and aliasing between different input roots are still
        rejected because a whole-root shadow copy cannot stage them exactly.

        Args:
            buf_id: Target buffer slot ID (a root or a strided/offset view).

        Raises:
            _TraceAbort: When the root cannot be shadowed exactly.
        """
        root = self.root_buf(buf_id)
        info = self.bufs[root]
        if root in self.lazy_inputs:
            raise _TraceAbort("in-place mutation of lazy input unsupported")
        if root in self.input_buf_ids:
            if not info.contiguous:
                raise _TraceAbort("in-place mutation of non-contiguous input unsupported")
            if not info.mutated:
                origin = info.origin
                if origin is not None and not origin.flags.writeable:
                    raise _TraceAbort("in-place mutation of readonly input unsupported")
                for other_id in self.input_buf_ids:
                    if other_id == root:
                        continue
                    other = self.bufs[other_id]
                    if origin is not None and other.origin is not None and np.shares_memory(origin, other.origin):
                        raise _TraceAbort("in-place mutation of aliased inputs unsupported")
            info.mutated = True
        self.bufs[buf_id].mutated = True


class _TracedInt(int):
    """Concrete Python int carrying an affine expression over dynamic integer slots."""

    def __new__(cls, val: int, tracer: _Tracer, dyn_idx: int | None = None,
                np_scalar: bool = False, const: int = 0,
                terms: tuple[tuple[int, int], ...] | None = None) -> _TracedInt:
        """Create a traced integer subclass instance.

        Args:
            val: Concrete integer value for dual execution.
            tracer: Active trace recorder.
            dyn_idx: Legacy single dynamic slot (coefficient 1, constant 0).
            np_scalar: True when the value should return as a NumPy `int64` scalar.
            const: Constant part of an affine index expression.
            terms: Affine terms as `(dyn_idx, coefficient)` pairs.

        Returns:
            A `_TracedInt` behaving as a normal `int`.
        """
        if terms is None:
            terms = ((dyn_idx, 1),) if dyn_idx is not None else ()
        merged: dict[int, int] = {}
        for slot, coeff in terms:
            if coeff:
                merged[slot] = merged.get(slot, 0) + coeff
        merged = {slot: coeff for slot, coeff in merged.items() if coeff}
        terms_t = tuple(sorted(merged.items()))
        obj = super().__new__(cls, int(val))
        obj._tracer = tracer
        obj._const = int(const)
        obj._terms = terms_t
        obj._np_scalar = np_scalar
        obj._dyn_idx = terms_t[0][0] if len(terms_t) == 1 and terms_t[0][1] == 1 and const == 0 else None
        return obj

    @property
    def _simple_slot(self) -> int | None:
        """Return the dynamic slot when the expression is exactly one slot with coefficient 1 and const 0."""
        return self._dyn_idx

    def _concrete(self) -> int:
        """Return the concrete Python int value."""
        return int.__int__(self)

    def _plain_or_raise(self) -> int | None:
        """Return concrete int in plain mode, else None."""
        if self._tracer.current_mode() == "plain":
            return self._concrete()
        return None

    def _capture_fail(self, why: str) -> None:
        """Raise loop capture failure when inside capture, or a normal trace abort otherwise."""
        if self._tracer.capture_loops and self._tracer.loop_frames:
            raise _LoopCaptureFailed(why)
        raise _TraceAbort(why)

    def _affine(self, const: int, terms: tuple[tuple[int, int], ...]) -> Any:
        """Build an affine expression result honoring plain mode and Python ints."""
        plain = self._plain_or_raise()
        if plain is not None:
            return plain + const
        return _TracedInt(plain if plain is not None else self._concrete() + const,
                          self._tracer, np_scalar=self._np_scalar, const=const, terms=terms)

    def _bin_arith(self, other: Any, fn: Any, op_name: str, swap: bool = False) -> Any:
        """Evaluate an unsupported arithmetic/bitwise op in plain mode or fail loop capture."""
        plain = self._plain_or_raise()
        if plain is not None:
            rhs = other._concrete() if isinstance(other, _TracedInt) else other
            return fn(rhs, plain) if swap else fn(plain, rhs)
        self._capture_fail(f"{op_name} on loop index unsupported")
        return NotImplemented

    def _unary_op(self, fn: Any, op_name: str) -> Any:
        """Evaluate an unsupported unary op in plain mode or fail loop capture."""
        plain = self._plain_or_raise()
        if plain is not None:
            return fn(plain)
        self._capture_fail(f"{op_name} on loop index unsupported")
        return NotImplemented

    def __add__(self, other: Any) -> Any:
        """Add an integer constant to the affine index expression."""
        if isinstance(other, _TracedInt):
            if self._tracer.current_mode() == "plain":
                return self._concrete() + other._concrete()
            self._capture_fail("sum of two dynamic loop indices unsupported")
        if isinstance(other, int) and not isinstance(other, bool):
            plain = self._plain_or_raise()
            if plain is not None:
                return plain + other
            c = self._const + int(other)
            return _TracedInt(self._concrete() + int(other), self._tracer, np_scalar=self._np_scalar,
                              const=c, terms=self._terms)
        if isinstance(other, (bool, float, complex, np.generic)):
            return self._bin_arith(other, operator.add, "addition")
        return NotImplemented

    def __radd__(self, other: Any) -> Any:
        """Add an integer constant on the left."""
        return self.__add__(other)

    def __sub__(self, other: Any) -> Any:
        """Subtract an integer constant from the affine index expression."""
        if isinstance(other, _TracedInt):
            if self._tracer.current_mode() == "plain":
                return self._concrete() - other._concrete()
            self._capture_fail("difference of two dynamic loop indices unsupported")
        if isinstance(other, int) and not isinstance(other, bool):
            plain = self._plain_or_raise()
            if plain is not None:
                return plain - other
            return _TracedInt(self._concrete() - int(other), self._tracer, np_scalar=self._np_scalar,
                              const=self._const - int(other), terms=self._terms)
        if isinstance(other, (bool, float, complex, np.generic)):
            return self._bin_arith(other, operator.sub, "subtraction")
        return NotImplemented

    def __rsub__(self, other: Any) -> Any:
        """Subtract the affine expression from an integer constant."""
        if isinstance(other, int) and not isinstance(other, bool):
            plain = self._plain_or_raise()
            if plain is not None:
                return other - plain
            neg_terms = tuple((slot, -coeff) for slot, coeff in self._terms)
            return _TracedInt(int(other) - self._concrete(), self._tracer, np_scalar=self._np_scalar,
                              const=int(other) - self._const, terms=neg_terms)
        if isinstance(other, (bool, float, complex, np.generic)):
            return self._bin_arith(other, operator.sub, "subtraction", swap=True)
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        """Multiply an affine index expression by a constant integer."""
        if isinstance(other, _TracedInt):
            if self._tracer.current_mode() == "plain":
                return self._concrete() * other._concrete()
            self._capture_fail("product of two dynamic loop indices unsupported")
        if isinstance(other, int) and not isinstance(other, bool):
            plain = self._plain_or_raise()
            if plain is not None:
                return plain * other
            k = int(other)
            terms = tuple((slot, coeff * k) for slot, coeff in self._terms)
            return _TracedInt(self._concrete() * k, self._tracer, np_scalar=False,
                              const=self._const * k, terms=terms)
        if isinstance(other, (bool, float, complex, np.generic)):
            return self._bin_arith(other, operator.mul, "multiplication")
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        """Multiply an affine index expression by a constant integer on the left."""
        return self.__mul__(other)

    def __neg__(self) -> Any:
        """Negate the affine index expression."""
        plain = self._plain_or_raise()
        if plain is not None:
            return -plain
        return _TracedInt(-self._concrete(), self._tracer, np_scalar=False,
                          const=-self._const, terms=tuple((s, -c) for s, c in self._terms))

    def __pos__(self) -> Any:
        """Unary plus on the affine index expression."""
        plain = self._plain_or_raise()
        if plain is not None:
            return +plain
        return self

    def __abs__(self) -> Any:
        """Absolute value (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(abs, "abs()")

    def __invert__(self) -> Any:
        """Bitwise inversion (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(operator.invert, "~")

    def __float__(self) -> float:
        """Float conversion (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(float, "float()")

    def __trunc__(self) -> int:
        """Truncation (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(int.__trunc__, "trunc()")

    def __floor__(self) -> int:
        """Floor (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(int.__floor__, "floor()")

    def __ceil__(self) -> int:
        """Ceiling (concrete in plain mode, rejects loop capture)."""
        return self._unary_op(int.__ceil__, "ceil()")

    def __round__(self, ndigits: int | None = None) -> Any:
        """Rounding (concrete in plain mode, rejects loop capture)."""
        plain = self._plain_or_raise()
        if plain is not None:
            return round(plain) if ndigits is None else round(plain, ndigits)
        self._capture_fail("round() on loop index unsupported")
        return 0

    def __floordiv__(self, other: Any) -> Any:
        """Floor division (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.floordiv, "//")

    def __rfloordiv__(self, other: Any) -> Any:
        """Reflected floor division (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.floordiv, "//", swap=True)

    def __truediv__(self, other: Any) -> Any:
        """True division (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.truediv, "/")

    def __rtruediv__(self, other: Any) -> Any:
        """Reflected true division (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.truediv, "/", swap=True)

    def __mod__(self, other: Any) -> Any:
        """Modulo (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.mod, "%")

    def __rmod__(self, other: Any) -> Any:
        """Reflected modulo (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.mod, "%", swap=True)

    def __divmod__(self, other: Any) -> Any:
        """Divmod (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, divmod, "divmod()")

    def __rdivmod__(self, other: Any) -> Any:
        """Reflected divmod (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, divmod, "divmod()", swap=True)

    def __pow__(self, other: Any, mod: Any = None) -> Any:
        """Power (concrete in plain mode, rejects loop capture)."""
        if mod is not None:
            plain = self._plain_or_raise()
            if plain is not None:
                return pow(plain, other._concrete() if isinstance(other, _TracedInt) else other, mod)
            self._capture_fail("pow() on loop index unsupported")
        return self._bin_arith(other, operator.pow, "**")

    def __rpow__(self, other: Any) -> Any:
        """Reflected power (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.pow, "**", swap=True)

    def __and__(self, other: Any) -> Any:
        """Bitwise AND (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.and_, "&")

    def __rand__(self, other: Any) -> Any:
        """Reflected bitwise AND (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.and_, "&", swap=True)

    def __or__(self, other: Any) -> Any:
        """Bitwise OR (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.or_, "|")

    def __ror__(self, other: Any) -> Any:
        """Reflected bitwise OR (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.or_, "|", swap=True)

    def __xor__(self, other: Any) -> Any:
        """Bitwise XOR (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.xor, "^")

    def __rxor__(self, other: Any) -> Any:
        """Reflected bitwise XOR (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.xor, "^", swap=True)

    def __lshift__(self, other: Any) -> Any:
        """Bitwise left shift (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.lshift, "<<")

    def __rlshift__(self, other: Any) -> Any:
        """Reflected bitwise left shift (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.lshift, "<<", swap=True)

    def __rshift__(self, other: Any) -> Any:
        """Bitwise right shift (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.rshift, ">>")

    def __rrshift__(self, other: Any) -> Any:
        """Reflected bitwise right shift (concrete in plain mode, rejects loop capture)."""
        return self._bin_arith(other, operator.rshift, ">>", swap=True)

    def __index__(self) -> int:
        """Use concrete value in plain mode; reject Python container/control indexing while capturing."""
        plain = self._plain_or_raise()
        if plain is not None:
            return plain
        if self._tracer.capture_loops and self._tracer.loop_frames:
            raise _LoopCaptureFailed("loop index used as Python container index")
        return self._concrete()

    def __int__(self) -> int:
        """Return concrete int in plain mode; otherwise reject data-dependent use."""
        plain = self._plain_or_raise()
        if plain is not None:
            return plain
        if self._tracer.capture_loops and self._tracer.loop_frames:
            raise _LoopCaptureFailed("int() on loop index unsupported")
        return self._concrete()

    def __bool__(self) -> bool:
        """Reject control flow that depends on a loop induction variable."""
        plain = self._plain_or_raise()
        if plain is not None:
            return bool(plain)
        self._capture_fail("branch on loop index")
        return False

    def _ordered(self, other: Any, op: Any) -> bool:
        """Compare concrete values in plain mode or reject loop-dependent control flow."""
        plain = self._plain_or_raise()
        if plain is not None:
            other_plain = other._concrete() if isinstance(other, _TracedInt) else other
            return op(plain, other_plain)
        if not isinstance(other, (_TracedInt, int)) or isinstance(other, bool):
            return NotImplemented
        self._capture_fail("comparison on loop index")
        return False

    def __lt__(self, other: Any) -> bool:
        """Reject loop-dependent comparison (or compare concretely in plain mode)."""
        return self._ordered(other, operator.lt)

    def __le__(self, other: Any) -> bool:
        """Reject loop-dependent comparison (or compare concretely in plain mode)."""
        return self._ordered(other, operator.le)

    def __gt__(self, other: Any) -> bool:
        """Reject loop-dependent comparison (or compare concretely in plain mode)."""
        return self._ordered(other, operator.gt)

    def __ge__(self, other: Any) -> bool:
        """Reject loop-dependent comparison (or compare concretely in plain mode)."""
        return self._ordered(other, operator.ge)

    def __eq__(self, other: Any) -> bool:
        """Compare identity in plain mode; reject equality comparisons on dynamic indices."""
        if self is other:
            return True
        plain = self._plain_or_raise()
        if plain is not None:
            return plain == (other._concrete() if isinstance(other, _TracedInt) else other)
        if isinstance(other, (_TracedInt, int, float, complex, bool, np.generic)):
            self._capture_fail("equality comparison on loop index")
        return False

    def __ne__(self, other: Any) -> bool:
        """Negation of equality."""
        return not self.__eq__(other)

    def __hash__(self) -> int:
        """Hash as the concrete integer."""
        return int.__hash__(self)


class _TracedRangeIter:
    """Iterator returned by the tracing `range` proxy for counted-loop capture."""

    def __init__(self, tracer: _Tracer, args: tuple[Any, ...]) -> None:
        """Create a range iterator for `range(*args)`.

        Args:
            tracer: Active trace recorder.
            args: range() positional arguments.
        """
        self._tracer = tracer
        self._capture = False
        self._plain_iter: Any = None
        self._frame: _LoopFrame | None = None
        self._start = 0
        self._count = 0
        self._index = 0
        if any(isinstance(a, _TracedInt) for a in args):
            if tracer.current_mode() == "plain":
                pass
            else:
                raise _LoopCaptureFailed("loop bound depends on a loop index")
        plain_args = [_unwrap_plain(a) if isinstance(a, _TracedInt) else a for a in args]
        try:
            real_range = range(*plain_args)
        except TypeError as exc:
            raise _TraceAbort(f"unsupported range arguments: {exc}") from exc
        if not tracer.capture_loops or len(real_range) < 2 or real_range.step != 1:
            self._plain_iter = iter(real_range)
            return
        if tracer.current_mode() == "plain":
            self._plain_iter = iter(real_range)
            return
        self._capture = True
        self._start = real_range.start
        self._count = len(real_range)

    def __iter__(self) -> _TracedRangeIter:
        """Return this iterator."""
        return self

    def _finish_loop(self) -> None:
        """Finalize the active loop frame at normal exhaustion."""
        frame = self._frame
        if frame is None:
            return
        if frame.mode == "record":
            if frame.peeled:
                after = dict(frame.frame_obj.f_locals) if frame.frame_obj is not None else {}
                self._tracer.finish_peel_record(frame, after)
            elif frame.template is None:
                self._tracer.finish_record_step(frame)
            self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        elif frame.mode == "validate":
            self._tracer.finish_validation_step(frame)
            self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        else:
            self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        self._frame = None

    def __next__(self) -> int:
        """Return the next induction value, advancing loop capture states."""
        if not self._capture:
            return next(self._plain_iter)
        tracer = self._tracer
        if self._index >= self._count:
            self._finish_loop()
            raise StopIteration
        idx = self._index
        if idx == 0:
            if tracer.current_mode() == "validate":
                frame = tracer.begin_nested_validation(self._start, self._count)
            elif tracer.current_mode() == "record":
                frame = tracer.begin_record_loop(self._start, self._count)
            else:
                raise _LoopCaptureFailed("loop started in unexpected mode")
            self._frame = frame
            if frame.mode == "record":
                try:
                    frame.frame_obj = sys._getframe(1)
                    frame.locals_before = dict(frame.frame_obj.f_locals)
                except ValueError:
                    frame.frame_obj = None
            self._index = 1
            return _TracedInt(self._start, tracer, frame.dyn_idx)
        frame = self._frame
        if frame is None:
            raise _LoopCaptureFailed("loop frame missing")
        if idx == 1:
            if frame.mode == "record" and not frame.peeled:
                after0 = dict(frame.frame_obj.f_locals) if frame.frame_obj is not None else {}
                if frame.locals_before is not None and _carried_changes(frame.locals_before, after0):
                    tracer.prepare_peel(frame, after0)
                    self._index = 2
                    return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
                tracer.finish_record_step(frame)
                tracer.start_validation_step(frame)
                self._index = 2
                return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
            if frame.mode == "record" and frame.peeled:
                # Iteration 1 just finished as the peeled template.
                after1 = dict(frame.frame_obj.f_locals) if frame.frame_obj is not None else {}
                tracer.finish_peel_record(frame, after1)
                tracer.start_validation_step(frame)
                self._index = 3
                return _TracedInt(self._start + 2, tracer, frame.dyn_idx)
            if frame.mode == "validate":
                tracer.finish_validation_step(frame)
                tracer.reset_validation_step(frame)
                self._index = 2
                return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
            raise _LoopCaptureFailed("unexpected loop mode at second iteration")
        if frame.mode == "record" and frame.peeled:
            after1 = dict(frame.frame_obj.f_locals) if frame.frame_obj is not None else {}
            tracer.finish_peel_record(frame, after1)
            tracer.start_validation_step(frame)
            self._index = 3
            return _TracedInt(self._start + 2, tracer, frame.dyn_idx)
        if frame.mode == "validate":
            tracer.finish_validation_step(frame)
            frame.mode = "plain"
            frame.validation = None
            self._index += 1
            return self._start + idx
        if frame.mode == "plain":
            self._index += 1
            return self._start + idx
        raise _LoopCaptureFailed("unexpected loop mode")


class _TracedRange:
    """Callable replacing `range` in function globals during tracing."""

    def __init__(self, tracer: _Tracer) -> None:
        """Initialise the range proxy.

        Args:
            tracer: Active trace recorder.
        """
        self._tracer = tracer

    def __call__(self, *args: Any) -> _TracedRangeIter:
        """Return a tracing range iterator.

        Args:
            *args: range() arguments.

        Returns:
            A `_TracedRangeIter`.
        """
        return _TracedRangeIter(self._tracer, args)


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


class _TracedArange:
    """Marker for `np.arange(n)` used in 2D fancy indexing `arr[np.arange(n), idx]`."""

    def __init__(self, val: np.ndarray, tracer: _Tracer, n: int) -> None:
        """Initialise the traced arange marker.

        Args:
            val: Real NumPy arange array.
            tracer: Active trace recorder.
            n: Length of `0..n-1`.
        """
        self._val = val
        self._tracer = tracer
        self._n = n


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
        if self._tracer.current_mode() == "plain":
            return self._val.mean(axis=axis, keepdims=keepdims)
        """Record `arr.mean(axis=..., keepdims=...)`."""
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
        if self._tracer.current_mode() == "plain":
            return self._val.max(axis=axis, keepdims=keepdims)
        """Record `arr.max(axis=..., keepdims=...)`."""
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
        if self._tracer.current_mode() == "plain":
            return self._val.min(axis=axis, keepdims=keepdims)
        """Record `arr.min(axis=..., keepdims=...)`."""
        return self._generic_reduce(_replay.RED_MIN, axis, keepdims)

    def var(self, axis: int | None = None, keepdims: bool = False) -> TracedArray | _TracedScalar:
        if self._tracer.current_mode() == "plain":
            return self._val.var(axis=axis, keepdims=keepdims)
        """Record `arr.var(axis=..., keepdims=...)`."""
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
        if attr in (np.dot, np.sum, np.mean, np.max, np.amax, np.min, np.amin, np.var,
                    np.argmin, np.argmax, np.copy, np.zeros, np.zeros_like, np.empty, np.empty_like,
                    np.arange, np.clip, np.tri):
            tracer = self._tracer

            def _wrapper(*args: Any, **kwargs: Any) -> Any:
                return _dispatch_traced_np_func(tracer, attr, args, kwargs)

            return _wrapper
        if callable(attr) or isinstance(attr, types.ModuleType):
            raise _TraceAbort(f"unsupported np.{name} access")
        return attr


# ---------------------------------------------------------------------------
# Tape optimizer: dead-op elimination, CSE, AOT fused kernels, scratch reuse
# ---------------------------------------------------------------------------

def _op_reads_writes(op: dict[str, Any]) -> tuple[list[int], int | None]:
    """Return `(read_bufs, written_buf)` for a tape instruction.

    Args:
        op: Tape instruction dictionary.

    Returns:
        Tuple of buffer IDs read and optional buffer ID written (None for scalar outputs).
    """
    oc = op["opcode"]
    reads: list[int] = []
    if oc == _replay.OP_FUSED_SCALAR_LOOP:
        flap = op.get("flap", {})
        for step in flap.get("steps", ()):
            if int(step.get("kind", -1)) in (_replay.FLAP_LOAD, _replay.FLAP_STORE):
                bid = step.get("buf")
                if isinstance(bid, int) and bid >= 0:
                    reads.append(bid)
        return reads, None
    if oc == _replay.OP_UFUNC_BINARY:
        sub = op["subop"]
        if sub == _replay.BCAST_SCALAR_L:
            reads.append(op["in_bufs"][1])
        elif sub == _replay.BCAST_SCALAR_R:
            reads.append(op["in_bufs"][0])
        else:
            reads.extend(op["in_bufs"][:2])
    elif oc == _replay.OP_UFUNC_BINARY_GEN:
        reads.extend(b for b in op.get("in_bufs", ()) if b >= 0)
    elif oc in (
        _replay.OP_MATMUL,
        _replay.OP_UFUNC_UNARY,
        _replay.OP_FUSED_ELEM,
        _replay.OP_FUSED_REDUCE,
        _replay.OP_SUM_ALL,
        _replay.OP_MEAN_ALL,
        _replay.OP_SUM_AXIS0,
        _replay.OP_SUM_AXIS1,
        _replay.OP_MAX_AXIS1,
        _replay.OP_COPY,
        _replay.OP_GET_DYN_IDX_SCALAR,
        _replay.OP_GATHER_2D_ARANGE,
        _replay.OP_SCATTER_ADD_2D_ARANGE,
        _replay.OP_MASK_ZERO_LE,
        _replay.OP_BUF_TO_SCALAR,
        _replay.OP_OUTER_ADD_K1,
        _replay.OP_UFUNC_UNARY_GEN,
        _replay.OP_MATMUL_GEN,
        _replay.OP_REDUCE_LAST,
        _replay.OP_ARGMIN_LAST,
        _replay.OP_COPY_STRIDED,
        _replay.OP_COPY_VIEW,
        _replay.OP_CAST_GEN,
    ):
        reads.extend(op.get("in_bufs", ()))

    if oc in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END, _replay.OP_SET_DYN_CONST):
        return [], None
    if oc == _replay.OP_GET_DYN_ELEM:
        return list(op.get("in_bufs", ())), None
    if oc == _replay.OP_SET_DYN_ELEM:
        return [], op["out"]

    scalar_out_ops = (
        _replay.OP_FUSED_REDUCE,
        _replay.OP_SUM_ALL,
        _replay.OP_MEAN_ALL,
        _replay.OP_GET_DYN_IDX_SCALAR,
        _replay.OP_SCALAR_UNARY,
        _replay.OP_SCALAR_BINARY,
        _replay.OP_BUF_TO_SCALAR,
        _replay.OP_ARGMIN_LAST,
        _replay.OP_UFUNC_SCALAR_GEN,
    )
    if oc in scalar_out_ops:
        return reads, None
    written = op["out"]
    # In-place read-modify-write ops also read their destination buffer.
    if oc in (
        _replay.OP_ADD_DYN_IDX_CONST,
        _replay.OP_SCATTER_ADD_2D_ARANGE,
        _replay.OP_MASK_ZERO_LE,
        _replay.OP_CLIP_INPLACE,
        _replay.OP_OUTER_ADD_K1,
    ):
        reads.append(written)
    return reads, written


def _finalize_loop_ops(ops: list[dict[str, Any]]) -> None:
    """Resolve loop marker begin/end indices and strip internal validation keys.

    Args:
        ops: Tape ops list (modified in place).
    """
    pairs: dict[Any, dict[str, int]] = {}
    for pos, op in enumerate(ops):
        role = op.get("_loop_role")
        if role == "begin":
            pairs.setdefault(op["loop_id"], {})["begin"] = pos
        elif role == "end":
            pairs.setdefault(op["loop_id"], {})["end"] = pos
    for op in ops:
        role = op.get("_loop_role")
        if role == "begin":
            op["k"] = pairs[op["loop_id"]]["end"]
        elif role == "end":
            op["k"] = pairs[op["loop_id"]]["begin"]
        for key in [k for k in op if isinstance(k, str) and k.startswith("_")]:
            op.pop(key, None)


def _root_of(bufs: list[_BufInfo], bid: int) -> int:
    """Return the root buffer ID of a buffer or nested view.

    Args:
        bufs: Buffer metadata list.
        bid: Buffer slot ID.

    Returns:
        The ancestor buffer ID whose parent is -1.
    """
    seen: set[int] = set()
    while bufs[bid].parent >= 0 and bid not in seen:
        seen.add(bid)
        bid = bufs[bid].parent
    return bid


def _optimize_tape(
    ops: list[dict[str, Any]],
    bufs: list[_BufInfo],
    output_buf_ids: set[int],
) -> list[dict[str, Any]]:
    """Apply bit-exact tape optimisations: CSE, AOT kernel fusion, DCE, and scratch reuse.

    Args:
        ops: Recorded tape instructions.
        bufs: Buffer metadata list (updated in place for scratch reuse).
        output_buf_ids: Buffer IDs returned by the function.

    Returns:
        Optimised list of tape instructions.
    """
    fused = _fused_table()
    side_effect_roots = {
        bid for bid, info in enumerate(bufs)
        if info.kind == _replay.BUF_INPUT and info.mutated
    }

    # Pass 1: Local CSE for pure unary ufuncs on unmodified buffers (e.g., double `np.exp(ys[t])`).
    unary_cache: dict[tuple[Any, int], int] = {}
    remap: dict[int, int] = {}

    def _remap_buf(bid: int) -> int:
        while bid in remap:
            bid = remap[bid]
        return bid

    def _apply_remap(op: dict[str, Any]) -> None:
        if "in_bufs" in op:
            op["in_bufs"] = tuple(_remap_buf(b) for b in op["in_bufs"])

    for op in ops:
        _apply_remap(op)
        reads, written = _op_reads_writes(op)
        if op["opcode"] == _replay.OP_UFUNC_UNARY:
            key = (op["ufunc"], op["in_bufs"][0])
            out_b = op["out"]
            if key in unary_cache and out_b not in output_buf_ids and not bufs[out_b].mutated:
                remap[out_b] = unary_cache[key]
                op["_dead"] = True
                continue
            unary_cache[key] = out_b
        if written is not None:
            # Invalidate any cached unary results depending on `written` or its aliasing views.
            written_root = _root_of(bufs, written)
            stale = [
                k for k, v in unary_cache.items()
                if _root_of(bufs, k[1]) == written_root or _root_of(bufs, v) == written_root
            ]
            for k in stale:
                del unary_cache[k]

    ops = [op for op in ops if not op.get("_dead")]

    # Count buffer reads to identify single-use scratch intermediates for fusion.
    read_counts: dict[int, int] = {}
    for op in ops:
        reads, _ = _op_reads_writes(op)
        for b in reads:
            read_counts[b] = read_counts.get(b, 0) + 1

    # Pass 2: Match AOT fused kernels from `_fused.c` (100% bit-exact IEEE operations).
    i = 0
    fused_ops: list[dict[str, Any]] = []
    while i < len(ops):
        op = ops[i]
        # Pattern A: square(v) -> sum_all(tmp) => fuse_sum_squares_f64(v)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_UNARY
            and op["ufunc"] is np.square
            and ops[i + 1]["opcode"] == _replay.OP_SUM_ALL
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum_squares_f64" in fused
        ):
            cap, n_vecs, n_scals, _ = fused["fuse_sum_squares_f64"]
            fused_ops.append({
                "opcode": _replay.OP_FUSED_REDUCE,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (op["in_bufs"][0],),
                "out": ops[i + 1]["out"],
                "n": op["n"],
            })
            i += 2
            continue

        # Pattern B: mul(s, v1) -> add(v0, tmp) or add(tmp, v0) => fuse_add_scaled_f64(v0, v1, s)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.multiply
            and op["subop"] in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_add_scaled_f64" in fused
        ):
            nxt = ops[i + 1]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            if a_in == op["out"] or b_in == op["out"]:
                v0 = b_in if a_in == op["out"] else a_in
                if op["subop"] == _replay.BCAST_SCALAR_L:
                    v1 = op["in_bufs"][1]
                    s_id = op.get("in_scalar0")
                    s_val = op.get("c0", 0.0)
                else:
                    v1 = op["in_bufs"][0]
                    s_id = op.get("in_scalar1")
                    s_val = op.get("c1", 0.0)
                cap, n_vecs, n_scals, _ = fused["fuse_add_scaled_f64"]
                fused_ops.append({
                    "opcode": _replay.OP_FUSED_ELEM,
                    "fused_cap": cap,
                    "n_vecs": n_vecs,
                    "n_scalars": n_scals,
                    "in_bufs": (v0, v1),
                    "out": nxt["out"],
                    "n": nxt["n"],
                    "in_scalar0": s_id,
                    "c0": s_val,
                })
                i += 2
                continue

        # Pattern C: add(a, b) -> add(tmp, c) => fuse_sum3_f64(a, b, c)
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.add
            and op["subop"] == _replay.BCAST_CONTIG
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and ops[i + 1]["in_bufs"][0] == op["out"]
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
            and "fuse_sum3_f64" in fused
        ):
            nxt = ops[i + 1]
            cap, n_vecs, n_scals, _ = fused["fuse_sum3_f64"]
            # `fuse_sum3_f64(a, b, c)` computes `a + (b + c)`, so pass `(c, a, b)` for `(a + b) + c`.
            fused_ops.append({
                "opcode": _replay.OP_FUSED_ELEM,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (nxt["in_bufs"][1], op["in_bufs"][0], op["in_bufs"][1]),
                "out": nxt["out"],
                "n": nxt["n"],
            })
            i += 2
            continue

        # Pattern D: maximum(s, v) => fuse_max_s_v_f64(v, s) (only when s is finite non-zero or +0.0)
        if (
            op["opcode"] == _replay.OP_UFUNC_BINARY
            and op["ufunc"] is np.maximum
            and op["subop"] in (_replay.BCAST_SCALAR_L, _replay.BCAST_SCALAR_R)
            and _root_of(bufs, op["out"]) not in side_effect_roots
            and "fuse_max_s_v_f64" in fused
        ):
            if op["subop"] == _replay.BCAST_SCALAR_L:
                v0 = op["in_bufs"][1]
                s_id = op.get("in_scalar0")
                s_val = op.get("c0", 0.0)
            else:
                v0 = op["in_bufs"][0]
                s_id = op.get("in_scalar1")
                s_val = op.get("c1", 0.0)
            cap, n_vecs, n_scals, _ = fused["fuse_max_s_v_f64"]
            fused_ops.append({
                "opcode": _replay.OP_FUSED_ELEM,
                "fused_cap": cap,
                "n_vecs": n_vecs,
                "n_scalars": n_scals,
                "in_bufs": (v0,),
                "out": op["out"],
                "n": op["n"],
                "in_scalar0": s_id,
                "c0": s_val,
            })
            i += 1
            continue

        # Pattern E: matmul(K=1 outer product, a, b -> tmp) + add(acc, tmp -> acc) => OP_OUTER_ADD_K1
        if (
            i + 1 < len(ops)
            and op["opcode"] == _replay.OP_MATMUL
            and op["k"] == 1
            and op["strides"][0] == 8
            and op["strides"][3] == 8
            and op["strides"][4] == op["m"] * 8
            and op["strides"][5] == 8
            and ops[i + 1]["opcode"] == _replay.OP_UFUNC_BINARY
            and ops[i + 1]["ufunc"] is np.add
            and ops[i + 1]["subop"] == _replay.BCAST_CONTIG
            and op["out"] not in output_buf_ids
            and not bufs[op["out"]].mutated
            and _root_of(bufs, ops[i + 1]["out"]) not in side_effect_roots
            and read_counts.get(op["out"], 0) == 1
        ):
            nxt = ops[i + 1]
            acc = nxt["out"]
            a_in, b_in = nxt["in_bufs"][0], nxt["in_bufs"][1]
            if (a_in == acc and b_in == op["out"]) or (b_in == acc and a_in == op["out"]):
                if acc != op["in_bufs"][0] and acc != op["in_bufs"][1]:
                    fused_ops.append({
                        "opcode": _replay.OP_OUTER_ADD_K1,
                        "in_bufs": (op["in_bufs"][0], op["in_bufs"][1]),
                        "out": acc,
                        "n": op["n"],
                        "m": op["m"],
                    })
                    i += 2
                    continue

        fused_ops.append(op)
        i += 1
    ops = fused_ops

    def _expand_reads(ids: list[int]) -> list[int]:
        """Expand buffer ids through BUF_VIEW parents for liveness and reuse."""
        out: list[int] = []
        seen: set[int] = set()
        stack = list(ids)
        while stack:
            bid = stack.pop()
            if bid in seen:
                continue
            seen.add(bid)
            out.append(bid)
            parent = bufs[bid].parent
            if parent >= 0:
                stack.append(parent)
        return out

    # Pass 3: Dead buffer-op elimination (e.g., dead gather+sub replaced by OP_SCATTER_ADD_2D_ARANGE).
    changed = True
    while changed:
        changed = False
        live_bufs: set[int] = set(output_buf_ids)
        for op in ops:
            reads, written = _op_reads_writes(op)
            for b in _expand_reads(reads):
                if b != written:
                    live_bufs.add(b)
        kept: list[dict[str, Any]] = []
        for op in ops:
            _, written = _op_reads_writes(op)
            if written is not None:
                written_root = _root_of(bufs, written)
                if (written not in live_bufs and written_root not in live_bufs
                        and written_root not in side_effect_roots):
                    changed = True
                    continue
            kept.append(op)
        ops = kept

    # Pass 4: Linear-scan scratch buffer reuse (keeps working set hot in L1 cache).
    first_use: dict[int, int] = {}
    last_use: dict[int, int] = {}
    for idx, op in enumerate(ops):
        reads, written = _op_reads_writes(op)
        for b in _expand_reads(reads):
            if b not in first_use:
                first_use[b] = idx
            last_use[b] = idx
        if written is not None:
            if written not in first_use:
                first_use[written] = idx
            last_use[written] = idx

    # Map each dead scratch buffer to a reusable canonical scratch slot of identical (typenum, shape).
    scratch_pool: dict[tuple[int, tuple[int, ...]], list[tuple[int, int]]] = {}
    buf_remap: dict[int, int] = {}
    scratch_ids = sorted(
        (bid for bid, b in enumerate(bufs) if b.kind == _replay.BUF_SCRATCH and bid in first_use),
        key=lambda bid: first_use[bid],
    )
    for bid in scratch_ids:
        b = bufs[bid]
        key = (b.typenum, b.shape)
        start = first_use[bid]
        end = last_use[bid]
        reused = None
        candidates = scratch_pool.setdefault(key, [])
        for slot_idx, (canon_id, prev_end) in enumerate(candidates):
            # Strict `<` ensures an op reading `canon_id` and writing `bid` won't alias unless safe.
            if prev_end < start:
                reused = canon_id
                candidates[slot_idx] = (canon_id, end)
                break
        if reused is not None:
            buf_remap[bid] = reused
        else:
            candidates.append((bid, end))

    if buf_remap:
        for op in ops:
            if "in_bufs" in op:
                op["in_bufs"] = tuple(buf_remap.get(b, b) for b in op["in_bufs"])
            _, written = _op_reads_writes(op)
            if written is not None and written in buf_remap:
                op["out"] = buf_remap[written]
        for b in bufs:
            seen: set[int] = set()
            while b.parent in buf_remap and b.parent not in seen:
                seen.add(b.parent)
                b.parent = buf_remap[b.parent]

    return ops


def _build_return_template(
    val: Any,
    rets: list[dict[str, Any]],
    output_bufs: set[int],
) -> tuple[int, Any]:
    """Build C return template nodes and unwrap the real Python return value.

    Args:
        val: Return value produced by dual execution.
        rets: Accumulator list of C return template node dicts.
        output_bufs: Set populated with buffer IDs returned to the caller.

    Returns:
        `(root_node_index, unwrapped_real_value)`.
    """
    if isinstance(val, TracedArray):
        if val._transposed:
            raise _TraceAbort("returning transposed view unsupported in MVP")
        if val._view:
            # Materialize a fresh contiguous array so returning a slice never aliases an input buffer.
            tracer = val._tracer
            out_val = np.ascontiguousarray(val._val)
            out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
            tracer.emit({
                "opcode": _replay.OP_COPY_STRIDED,
                "in_bufs": (val._buf_id,),
                "out": out_buf,
            })
            val = TracedArray(out_val, tracer, out_buf)
        elif val._tracer.bufs[val._buf_id].kind == _replay.BUF_INPUT:
            if val._tracer.root_buf(val._buf_id) in val._tracer.lazy_inputs:
                raise _TraceAbort("returning lazy input array unsupported")
            origin = val._tracer.bufs[val._buf_id].origin
            if origin is None:
                raise _TraceAbort("returning input buffer without origin unsupported")
            idx = len(rets)
            rets.append({"kind": _replay.RET_INPUT_ARRAY, "slot": val._buf_id})
            return idx, origin
        output_bufs.add(val._buf_id)
        idx = len(rets)
        rets.append({"kind": _replay.RET_ARRAY, "slot": val._buf_id})
        return idx, val._val
    if isinstance(val, _TracedFloat):
        idx = len(rets)
        rets.append({"kind": _replay.RET_FLOAT, "slot": val._scalar_id})
        return idx, float(val)
    if isinstance(val, _TracedMask):
        tracer = val._tracer
        out_val = val._val
        out_buf = tracer.new_buf(_replay.BUF_SCRATCH, out_val)
        in_t = _dtype_to_typenum(np.dtype(np.float64))
        loop_types = _resolve_ufunc_types(np.less_equal, (in_t, in_t))
        loop_in0, loop_in1, loop_out = loop_types
        tracer.emit({
            "opcode": _replay.OP_UFUNC_BINARY_GEN,
            "ufunc": np.less_equal,
            "in_bufs": (val._cond_buf, -1),
            "out": out_buf,
            "c1v": float(val._threshold),
            "c1_typenum": loop_in1,
            "in_typenums": (loop_in0, loop_in1),
            "out_typenum": loop_out,
        })
        return _build_return_template(TracedArray(out_val, tracer, out_buf), rets, output_bufs)
    if isinstance(val, _TracedScalar):
        idx = len(rets)
        typenum = _dtype_to_typenum(val._val.dtype)
        rets.append({"kind": _replay.RET_NP_SCALAR, "slot": val._scalar_id, "typenum": typenum})
        return idx, np.asarray(val._val)[()]
    if isinstance(val, _TracedInt):
        idx = len(rets)
        rets.append({
            "kind": _replay.RET_DYN_INT,
            "slot": val._dyn_idx,
            "typenum": _replay.NPY_INT64 if val._np_scalar else 0,
        })
        return idx, (np.int64(int(val)) if val._np_scalar else int(val))
    if isinstance(val, tuple):
        children = []
        unwrapped = []
        for item in val:
            ci, ui = _build_return_template(item, rets, output_bufs)
            children.append(ci)
            unwrapped.append(ui)
        idx = len(rets)
        rets.append({"kind": _replay.RET_TUPLE, "children": tuple(children)})
        return idx, tuple(unwrapped)
    if isinstance(val, list):
        children = []
        unwrapped = []
        for item in val:
            ci, ui = _build_return_template(item, rets, output_bufs)
            children.append(ci)
            unwrapped.append(ui)
        idx = len(rets)
        rets.append({"kind": _replay.RET_LIST, "children": tuple(children)})
        return idx, unwrapped
    if isinstance(val, dict):
        keys = []
        children = []
        unwrapped_dict = {}
        for k, v in val.items():
            if not isinstance(k, str):
                raise _TraceAbort("non-string key in return dict")
            ci, ui = _build_return_template(v, rets, output_bufs)
            keys.append(k)
            children.append(ci)
            unwrapped_dict[k] = ui
        idx = len(rets)
        rets.append({"kind": _replay.RET_DICT, "keys": tuple(keys), "children": tuple(children)})
        return idx, unwrapped_dict
    if val is None or isinstance(val, (bool, int, float, str)):
        idx = len(rets)
        rets.append({"kind": _replay.RET_CONST, "value": val})
        return idx, val
    raise _TraceAbort(f"unsupported return type {type(val)}")


def _unwrap_value(val: Any, tracer: _Tracer | None = None) -> Any:
    """Recursively unwrap any tracing proxies into plain Python/NumPy values.

    Args:
        val: The traced return value to unwrap.
        tracer: Active tracer, when available, so a returned input root maps
            back to the caller's array object rather than its tracing copy.

    Returns:
        The unwrapped Python/NumPy value.
    """
    if isinstance(val, TracedArray):
        if (tracer is not None and not val._view
                and tracer.bufs[val._buf_id].kind == _replay.BUF_INPUT):
            origin = tracer.bufs[val._buf_id].origin
            if origin is not None:
                return origin
        return val._val
    if isinstance(val, _TracedFloat):
        return float(val)
    if isinstance(val, _TracedScalar):
        return np.asarray(val._val)[()]
    if isinstance(val, _TracedArange):
        return val._val
    if isinstance(val, _TracedMask):
        return val._val
    if isinstance(val, _TracedInt):
        return np.int64(int(val)) if val._np_scalar else int(val)
    if isinstance(val, tuple):
        return tuple(_unwrap_value(v, tracer) for v in val)
    if isinstance(val, list):
        return [_unwrap_value(v, tracer) for v in val]
    if isinstance(val, dict):
        return {k: _unwrap_value(v, tracer) for k, v in val.items()}
    return val


def _replay_input_array(arg: Any) -> Any:
    """Return the concrete ndarray behind a replay input argument, without computing pending work.

    Args:
        arg: An exact ndarray, or a LazyArray leaf whose value is already an ndarray.

    Returns:
        The underlying ndarray, or None when the lazy array is pending or not an array leaf.
    """
    if type(arg) is np.ndarray:
        return arg
    if not isinstance(arg, lazy_array.LazyArray):
        return None
    held = getattr(arg, "_held", None)
    if type(held) is lazy_array._Cell:
        node = held.node
        if node.operation is None and node.failure is None:
            value = node.value
            if type(value) is np.ndarray:
                return value
        return None
    if type(held) is np.ndarray:
        return held
    return None


def _wrap_inputs(tracer: _Tracer, args: tuple[Any, ...], proxy_np: Any) -> list[Any]:
    """Wrap incoming function arguments in dual-execution proxies and build guards.

    Args:
        tracer: Active trace recorder.
        args: Bound positional arguments from the intercepted frame.
        proxy_np: Tracing NumPy proxy substituted for a module/stand-in argument.

    Returns:
        List of wrapped arguments to pass into `func(*wrapped)`.
    """
    wrapped: list[Any] = []
    for arg_idx, arg in enumerate(args):
        if arg is np or isinstance(arg, LazyNumPy):
            tracer.inputs.append({
                "kind": _replay.IN_MODULE,
                "arg_idx": arg_idx,
                "module_obj": arg,
            })
            wrapped.append(proxy_np)
        elif type(arg) is np.ndarray:
            bid, shadow = tracer.new_input(arg)
            tracer.inputs.append({
                "kind": _replay.IN_ARG_ARRAY,
                "arg_idx": arg_idx,
                "buf_id": bid,
                "typenum": _dtype_to_typenum(arg.dtype),
                "shape": tuple(int(d) for d in arg.shape),
                "strides": tuple(int(s) for s in arg.strides),
                "key": None,
                "dict_fast_idx": None,
                "cached_arr": None,
            })
            wrapped.append(TracedArray(shadow, tracer, bid))
        elif isinstance(arg, lazy_array.LazyArray):
            concrete = _replay_input_array(arg)
            if concrete is None:
                raise _TraceAbort("pending lazy array argument unsupported")
            bid, shadow = tracer.new_input(concrete)
            tracer.lazy_inputs.add(bid)
            tracer.inputs.append({
                "kind": _replay.IN_LAZY_ARRAY,
                "arg_idx": arg_idx,
                "buf_id": bid,
                "typenum": _dtype_to_typenum(concrete.dtype),
                "shape": tuple(int(d) for d in concrete.shape),
                "strides": tuple(int(s) for s in concrete.strides),
                "key": None,
                "dict_fast_idx": None,
                "cached_arr": None,
                "extract": _replay_input_array,
            })
            wrapped.append(TracedArray(shadow, tracer, bid))
        elif type(arg) is dict and all(isinstance(k, str) and type(v) is np.ndarray for k, v in arg.items()):
            fast_idx = len(tracer.inputs)
            tracer.inputs.append({
                "kind": _replay.IN_DICT_FAST,
                "arg_idx": arg_idx,
                "dict_obj": arg,
            })
            w_dict = {}
            for k, v in arg.items():
                bid, shadow = tracer.new_input(v)
                tracer.inputs.append({
                    "kind": _replay.IN_DICT_ARRAY,
                    "arg_idx": arg_idx,
                    "buf_id": bid,
                    "typenum": _dtype_to_typenum(v.dtype),
                    "shape": tuple(int(d) for d in v.shape),
                    "strides": tuple(int(s) for s in v.strides),
                    "key": k,
                    "dict_fast_idx": fast_idx,
                    "cached_arr": v,
                })
                w_dict[k] = TracedArray(shadow, tracer, bid)
            wrapped.append(w_dict)
        elif type(arg) is list and len(arg) > 0 and all(type(x) is int for x in arg):
            offset = len(tracer.dyn_bounds)
            w_list = []
            for pos, iv in enumerate(arg):
                tracer.dyn_bounds.append(0)
                w_list.append(_TracedInt(iv, tracer, offset + pos))
            spec_idx = len(tracer.inputs)
            tracer.inputs.append({
                "kind": _replay.IN_INT_LIST,
                "arg_idx": arg_idx,
                "list_len": len(arg),
                "dyn_offset": offset,
                "bounds": None,
            })
            tracer.int_list_specs.append((spec_idx, offset, len(arg)))
            wrapped.append(w_list)
        elif type(arg) is int:
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_INT,
                "arg_idx": arg_idx,
                "value": arg,
            })
            wrapped.append(arg)
        elif type(arg) is float:
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_FLOAT,
                "arg_idx": arg_idx,
                "value": arg,
            })
            wrapped.append(arg)
        elif type(arg) is np.float64:
            tracer.inputs.append({
                "kind": _replay.IN_NP_FLOAT64,
                "arg_idx": arg_idx,
                "value": float(arg),
            })
            wrapped.append(arg)
        else:
            raise _TraceAbort(f"unsupported argument type {type(arg)} at pos {arg_idx}")
    return wrapped


def _collect_helper_codes(func: types.FunctionType, f_globals: dict[str, Any]) -> bool:
    """Verify static purity of `func` and any same-module Python functions it names.

    Args:
        func: Top-level function being traced.
        f_globals: Module globals dict of `func`.

    Returns:
        True if `func` and all referenced same-module helpers are statically pure.
    """
    seen: set[int] = set()
    stack = [func.__code__]
    while stack:
        code = stack.pop()
        if id(code) in seen:
            continue
        seen.add(id(code))
        if not _code_is_pure(code):
            return False
        for name in code.co_names:
            obj = f_globals.get(name)
            if isinstance(obj, types.FunctionType) and obj.__globals__ is f_globals:
                stack.append(obj.__code__)
    return True


def _trace_and_compile(
    func: types.FunctionType,
    args: tuple[Any, ...],
    f_globals: dict[str, Any],
    f_builtins: dict[str, Any],
) -> Any:
    """Trace `func(*args)` once, retrying with loop capture disabled if a loop is not capturable.

    Args:
        func: The Python function intercepted at frame entry.
        args: Concrete positional arguments from the frame.
        f_globals: Function globals dictionary.
        f_builtins: Function builtins dictionary.

    Returns:
        The exact real return value of `func(*args)`.
    """
    try:
        return _trace_and_compile_attempt(func, args, f_globals, f_builtins, True)
    except _LoopCaptureFailed as exc:
        log.debug("loop capture failed for %s: %s; retrying unrolled", func.__code__.co_qualname, exc)
        return _trace_and_compile_attempt(func, args, f_globals, f_builtins, False)


def _trace_and_compile_attempt(
    func: types.FunctionType,
    args: tuple[Any, ...],
    f_globals: dict[str, Any],
    f_builtins: dict[str, Any],
    capture_loops: bool,
) -> Any:
    """PEP 523 trace callback: dual-execute `func(*args)` once and register a C tape.

    If tracing aborts for any reason, falls back cleanly to running `func(*args)`
    directly and records a rejection on `func.__code__`.

    Args:
        func: The Python function intercepted at frame entry.
        args: Concrete positional arguments from the frame.
        f_globals: Function globals dictionary.
        f_builtins: Function builtins dictionary.

    Returns:
        The exact real return value of `func(*args)`.
    """
    code = func.__code__
    if func.__closure__ is not None or not isinstance(f_globals, dict) or not isinstance(f_builtins, dict):
        _replay.reject_code(code, True)
        return _replay.TRACE_ABORTED
    if not _collect_helper_codes(func, f_globals):
        _replay.reject_code(code, True)
        return _replay.TRACE_ABORTED

    tracer = _Tracer(n_args=len(args), f_globals=f_globals, f_builtins=f_builtins,
                     capture_loops=capture_loops)
    saved_globals: dict[str, Any] = {}
    added_global_keys: list[str] = []

    try:
        proxy_np = _TracedNumPy(tracer)
        wrapped_args = _wrap_inputs(tracer, args, proxy_np)

        # Wrap NumPy modules and referenced global float64/int64 ndarrays in `f_globals`.
        referenced_names = set(code.co_names)
        for name in list(referenced_names):
            obj = f_globals.get(name)
            if isinstance(obj, types.FunctionType) and obj.__globals__ is f_globals:
                referenced_names.update(obj.__code__.co_names)

        global_array_names: set[str] = set()
        global_guards: list[tuple[str, Any]] = []

        # Capture global guards BEFORE temporarily shadowing `float` / `np` / global arrays.
        for name in sorted(referenced_names):
            if name not in f_globals:
                global_guards.append((name, NotImplemented))
                continue
            val = f_globals[name]
            if val is np or isinstance(val, LazyNumPy):
                global_guards.append((name, val))
                saved_globals[name] = val
                f_globals[name] = proxy_np
            elif type(val) is np.ndarray and val.size <= MAX_TAPE_BASE_ELEMS and val.dtype in (
                    np.float64, np.int64, np.float32, np.complex128, np.bool_):
                global_array_names.add(name)
                bid, shadow = tracer.new_input(val)
                tracer.inputs.append({
                    "kind": _replay.IN_GLOBAL_ARRAY,
                    "arg_idx": -1,
                    "buf_id": bid,
                    "typenum": _dtype_to_typenum(val.dtype),
                    "shape": tuple(int(d) for d in val.shape),
                    "strides": tuple(int(s) for s in val.strides),
                    "key": name,
                    "dict_fast_idx": None,
                    "cached_arr": val,
                })
                saved_globals[name] = val
                f_globals[name] = TracedArray(shadow, tracer, bid)
            else:
                global_guards.append((name, val))

        if "float" not in f_globals:
            def _traced_float(x: Any = 0.0) -> Any:
                if isinstance(x, _TracedScalar):
                    return _TracedFloat(float(x._val), x._tracer, x._scalar_id)
                return float(x)

            f_globals["float"] = _traced_float
            added_global_keys.append("float")
        if capture_loops and "range" not in f_globals:
            f_globals["range"] = _TracedRange(tracer)
            added_global_keys.append("range")

        raw_result = func(*wrapped_args)
        if tracer.loop_frames:
            raise _LoopCaptureFailed("loop exited through break/return")
    except _LoopCaptureFailed:
        for k, v in saved_globals.items():
            f_globals[k] = v
        saved_globals.clear()
        for k in added_global_keys:
            f_globals.pop(k, None)
        added_global_keys.clear()
        raise
    except _TraceAbort as exc:
        log.debug("replay trace aborted for %s: %s", code.co_qualname, exc)
        # Restore globals BEFORE executing the clean fallback call!
        for k, v in saved_globals.items():
            f_globals[k] = v
        saved_globals.clear()
        for k in added_global_keys:
            f_globals.pop(k, None)
        added_global_keys.clear()
        _replay.reject_code(code, False)
        return _replay.TRACE_ABORTED
    except Exception as exc:  # noqa: BLE001 - rerun the original call so exceptions keep NumPy's side effects
        log.debug("replay trace raised for %s: %s", code.co_qualname, exc)
        for k, v in saved_globals.items():
            f_globals[k] = v
        saved_globals.clear()
        for k in added_global_keys:
            f_globals.pop(k, None)
        added_global_keys.clear()
        _replay.reject_code(code, False)
        return _replay.TRACE_ABORTED
    finally:
        for k, v in saved_globals.items():
            f_globals[k] = v
        for k in added_global_keys:
            f_globals.pop(k, None)

    # The traced call completed: apply its staged input/global writes to the caller's arrays.
    tracer.commit_inputs()

    # Finalize return template & optimise tape (with globals already restored!).
    try:
        if not tracer.ops:
            raise _TraceAbort("no NumPy ops recorded")
        rets: list[dict[str, Any]] = []
        output_bufs: set[int] = set()
        ret_root, real_result = _build_return_template(raw_result, rets, output_bufs)

        # Mark returned buffers as BUF_OUTPUT (fresh ndarray per replay).
        for bid in output_bufs:
            if tracer.bufs[bid].kind == _replay.BUF_INPUT:
                raise _TraceAbort("returning input buffer directly unsupported")
            tracer.bufs[bid].kind = _replay.BUF_OUTPUT
        for b in tracer.bufs:
            if b.kind == _replay.BUF_SCRATCH:
                nelems = 1
                for d in b.shape:
                    nelems *= d
                if nelems > MAX_TAPE_ELEMS:
                    raise _TraceAbort("loop-local scratch array too large")

        # Populate bounds arrays for IN_INT_LIST inputs.
        for spec_idx, offset, length in tracer.int_list_specs:
            tracer.inputs[spec_idx]["bounds"] = tuple(tracer.dyn_bounds[offset : offset + length])

        has_loops = any(op.get("opcode") in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END)
                        for op in tracer.ops)
        if has_loops:
            from . import dependences, loop_transforms
            classes = dependences.classify_tape_loops(tracer.ops, tracer.bufs)
            for cls in classes:
                if 0 <= cls.begin < len(tracer.ops):
                    tracer.ops[cls.begin]["loop_class"] = cls.kind
                if 0 <= cls.end < len(tracer.ops):
                    tracer.ops[cls.end]["loop_class"] = cls.kind
            applied = loop_transforms.lower_loops(tracer.ops, tracer.bufs, classes)
            _LOOP_CLASSES[code] = [cls.kind for cls in classes]
            _LOOP_CLASSIFICATIONS[code] = tuple(classes)
            _LOOP_TRANSFORMS[code] = list(applied)
        else:
            _LOOP_CLASSES.pop(code, None)
            _LOOP_CLASSIFICATIONS.pop(code, None)
            _LOOP_TRANSFORMS.pop(code, None)
        _finalize_loop_ops(tracer.ops)
        opt_ops = list(tracer.ops) if has_loops else _optimize_tape(tracer.ops, tracer.bufs, output_bufs)

        # Mark unused scratch buffers so C does not allocate memory for dead/reused slots.
        used_bufs: set[int] = set(output_bufs) | tracer.input_buf_ids
        for op in opt_ops:
            reads, written = _op_reads_writes(op)
            used_bufs.update(reads)
            if written is not None:
                used_bufs.add(written)
        # A view keeps its parent alive and referenced by the tape.
        work = list(used_bufs)
        while work:
            bid = work.pop()
            b = tracer.bufs[bid]
            if b.parent >= 0 and b.parent not in used_bufs:
                used_bufs.add(b.parent)
                work.append(b.parent)

        buf_specs = []
        for bid, b in enumerate(tracer.bufs):
            if bid in used_bufs:
                kind = b.kind
                mutated = bool(b.mutated)
            else:
                kind = _replay.BUF_INPUT
                mutated = False
            buf_specs.append({
                "kind": kind,
                "typenum": b.typenum,
                "shape": b.shape,
                "strides": b.strides,
                "parent": b.parent,
                "offset": b.offset,
                "mutated": mutated,
                "dyn_terms": b.dyn_terms,
            })

        spec = {
            "globals": f_globals,
            "global_guards": global_guards,
            "builtins": f_builtins,
            "n_args": tracer.n_args,
            "n_scalars": tracer.n_scalars,
            "n_dyn_ints": len(tracer.dyn_bounds),
            "bufs": buf_specs,
            "inputs": tracer.inputs,
            "ops": opt_ops,
            "rets": rets,
            "ret_root": ret_root,
        }
        if not _replay.register_tape(code, spec):
            log.debug("replay register_tape rejected tape for %s", code.co_qualname)
            _replay.reject_code(code, False)
    except _TraceAbort as exc:
        log.debug("replay compile aborted for %s: %s", code.co_qualname, exc)
        _replay.reject_code(code, False)
        return _unwrap_value(raw_result, tracer)

    return real_result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def supported() -> bool:
    """Return True if PEP 523 replay is supported on this CPython build."""
    return _replay is not None and bool(_replay.supported())


def enable(warmup: int = DEFAULT_WARMUP) -> bool:
    """Enable zero-friction PEP 523 straight-line tape replay.

    Args:
        warmup: Number of calls before tracing a hot function (default 2).

    Returns:
        True if enabled, False if unsupported on this Python version.
    """
    if _replay is None:
        return False
    return bool(_replay.enable(_trace_and_compile, warmup))


def disable() -> None:
    """Disable PEP 523 frame interception and restore CPython's default evaluator."""
    if _replay is not None:
        _replay.disable()


def clear() -> None:
    """Clear all compiled tapes and reset replay counters."""
    _PURITY_CACHE.clear()
    _LOOP_CLASSES.clear()
    _LOOP_CLASSIFICATIONS.clear()
    _LOOP_TRANSFORMS.clear()
    if _replay is not None:
        _replay.clear()


def loop_classes(code: types.CodeType) -> list[str]:
    """Return the dependence class of each loop node compiled for a code object.

    Args:
        code: The Python code object.

    Returns:
        One class string per loop node in tape order, or an empty list when no loop tape exists.
    """
    return list(_LOOP_CLASSES.get(code, ()))


def loop_classifications(code: types.CodeType) -> list[Any]:
    """Return the full dependence classifications of the loop nodes compiled for a code object.

    Args:
        code: The Python code object.

    Returns:
        One `dependences.LoopClassification` per loop node in tape order, or an
        empty list when no loop tape exists.
    """
    return list(_LOOP_CLASSIFICATIONS.get(code, ()))


def loop_transforms(code: types.CodeType) -> list[str]:
    """Return the names of loop transformations applied while compiling a code object.

    Args:
        code: The Python code object.

    Returns:
        Transformation names in application order, or an empty list.
    """
    return list(_LOOP_TRANSFORMS.get(code, ()))


def is_enabled() -> bool:
    """Return True while the PEP 523 replay hook is installed."""
    return _replay is not None and bool(_replay.is_enabled())


def stats() -> dict[str, int]:
    """Return replay counters (hits, misses, traces, fallbacks, tapes_compiled, tape_ops)."""
    if _replay is None:
        return {
            "hits": 0,
            "misses": 0,
            "traces": 0,
            "trace_rejects": 0,
            "fp_fallbacks": 0,
            "runtime_fallbacks": 0,
            "tapes_compiled": 0,
            "tape_ops": 0,
        }
    return dict(_replay.stats())
