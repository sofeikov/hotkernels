"""Tape IR data structures, C extension loading, and pure helper utilities for PEP 523 replay."""
from __future__ import annotations

import dis
import importlib
import logging
import sys
import sysconfig
import struct
import types
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Maximum dynamic affine index terms supported per axis in C TapeOp / BufSpec.
MAX_DIM_TERMS = 4
# Maximum byte span allowed when transactionally shadowing a strided/reversed input root.
MAX_SHADOW_SPAN_BYTES = 64 * 1024 * 1024

# CPython versions whose internal frame layout the PEP 523 extension supports.
SUPPORTED_PYTHON_VERSIONS = frozenset({(3, 12), (3, 13), (3, 14)})
# Build variable set to 1 on free-threaded CPython builds.
_FREE_THREADED_VAR = "Py_GIL_DISABLED"

# Lazily load the CPython 3.12–3.14 PEP 523 extension and AOT fused kernel module.
_replay: Any = None
_fused: Any = None
_REPLAY_UNSUPPORTED_REASON: str | None = None
if sys.implementation.name != "cpython":
    _REPLAY_UNSUPPORTED_REASON = f"needs CPython, and this is {sys.implementation.name}"
elif sysconfig.get_config_var(_FREE_THREADED_VAR):
    _REPLAY_UNSUPPORTED_REASON = "free-threaded Python is not supported"
elif sys.version_info[:2] not in SUPPORTED_PYTHON_VERSIONS:
    _REPLAY_UNSUPPORTED_REASON = (
        f"needs CPython 3.12, 3.13 or 3.14, and this is {sys.version_info[0]}.{sys.version_info[1]}"
    )
else:
    try:
        _mod = importlib.import_module("hotkernels._replay")
        if callable(getattr(_mod, "supported", None)):
            _replay = _mod
        else:
            _REPLAY_UNSUPPORTED_REASON = "the replay extension module is not built"
    except ImportError as _exc:
        log.debug("PEP 523 replay extension unavailable: %s", _exc)
        _REPLAY_UNSUPPORTED_REASON = f"the replay extension module is not available ({_exc})"
        _replay = None
    if _replay is not None and not _replay.supported():
        _REPLAY_UNSUPPORTED_REASON = "the replay extension reported this Python build is unsupported"
        _replay = None
    if _replay is not None:
        try:
            _fmod = importlib.import_module("hotkernels._fused")
            if callable(getattr(_fmod, "kernels", None)):
                _fused = _fmod
        except ImportError as _exc:
            log.debug("fused kernel extension unavailable for replay: %s", _exc)
            _fused = None

# Maximum array rank supported by the C replay engine.
MAX_DIMS = _replay.MAX_DIMS if _replay is not None else 8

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

# Elementwise float64 unary ufuncs served by the legacy OP_UFUNC_UNARY fast path.
LEGACY_F64_UNARY_UFUNCS = frozenset({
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

# Elementwise float64 binary ufuncs served by the legacy OP_UFUNC_BINARY fast path.
LEGACY_F64_BINARY_UFUNCS = frozenset({
    np.add,
    np.subtract,
    np.multiply,
    np.true_divide,
    np.maximum,
    np.minimum,
    np.power,
})

# All elementwise unary ufuncs supported by the replay engine.
SUPPORTED_UNARY_UFUNCS = LEGACY_F64_UNARY_UFUNCS | frozenset({
    np.positive,
    np.fabs,
    np.sign,
    np.rint,
    np.floor,
    np.ceil,
    np.trunc,
    np.exp2,
    np.expm1,
    np.log2,
    np.log10,
    np.log1p,
    np.cbrt,
    np.reciprocal,
    np.tan,
    np.arcsin,
    np.arccos,
    np.arctan,
    np.sinh,
    np.cosh,
    np.arcsinh,
    np.arccosh,
    np.arctanh,
    np.radians,
    np.degrees,
    np.conjugate,
    np.invert,
    np.logical_not,
    np.isnan,
    np.isinf,
    np.isfinite,
    np.signbit,
})

# All elementwise binary ufuncs supported by the replay engine.
SUPPORTED_BINARY_UFUNCS = LEGACY_F64_BINARY_UFUNCS | frozenset({
    np.less,
    np.less_equal,
    np.greater,
    np.greater_equal,
    np.equal,
    np.not_equal,
    np.floor_divide,
    np.remainder,
    np.fmod,
    np.copysign,
    np.hypot,
    np.arctan2,
    np.fmax,
    np.fmin,
    np.bitwise_and,
    np.bitwise_or,
    np.bitwise_xor,
    np.left_shift,
    np.right_shift,
    np.logical_and,
    np.logical_or,
    np.logical_xor,
})

# Default number of calls before tracing a hot function.
DEFAULT_WARMUP = 2
# Maximum trace length accepted by the MVP (guards against huge unrolled loops).
MAX_TAPE_OPS = 65_536
# Maximum elements for a single loop-local/scratch array in a small/medium replay tape
# (262,144 elements = 1 MiB float32 / 2 MiB float64, fitting L2/L3 cache).
MAX_TAPE_ELEMS = 262_144
# Maximum elements for a base input/output buffer when a counted loop only touches bounded views/rows.
MAX_TAPE_BASE_ELEMS = 4_000_000
# Byte alignment and per-tape scratch arena cap (32 MiB).
SCRATCH_ALIGN = 64
MAX_TAPE_SCRATCH_BYTES = 32 * 1024 * 1024
# Dependence class names, full classifications and applied lowerings of loop nodes per code object.
_LOOP_CLASSES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LOOP_CLASSIFICATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_LOOP_TRANSFORMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _LoopCaptureFailed(Exception):
    """Raised when a counted loop cannot be represented as a loop node; retry unrolled."""

# Cached mapping of AOT fused kernel name -> (capsule, vectors, scalars, reduces, is_f32, is_inexact).
_FUSED_CAPSULES: dict[str, tuple[Any, int, int, int, int, int]] | None = None
_FUSED_EXEC_COMPILED_CAP: Any = None
_FUSED_TILE_CAPS: tuple[Any, Any] | None = None
# Cache of code objects that passed/failed static bytecode purity check.
_PURITY_CACHE: weakref.WeakKeyDictionary[types.CodeType, bool] = weakref.WeakKeyDictionary()


class _TraceAbort(Exception):
    """Internal control-flow signal raised when an operation cannot be traced."""


def _fused_table() -> dict[str, tuple[Any, int, int, int, int, int]]:
    """Load and cache AOT fused kernel pointers from `_fused` (both float64 and float32)."""
    global _FUSED_CAPSULES
    if _FUSED_CAPSULES is None:
        table: dict[str, tuple[Any, int, int, int, int, int]] = {}
        if _fused is not None and hasattr(_fused, "kernel_ptr"):
            for idx, row in enumerate(_fused.kernels()):
                name, vecs, scals, reduces = row[:4]
                is_f32 = row[4] if len(row) > 4 else 0
                is_inexact = row[5] if len(row) > 5 else 0
                table[name] = (_fused.kernel_ptr(idx), vecs, scals, reduces, is_f32, is_inexact)
        _FUSED_CAPSULES = table
    return _FUSED_CAPSULES


def _fused_exec_compiled_cap() -> Any:
    """Load and cache the C-callable `fused_exec_compiled_c` capsule from `_fused`."""
    global _FUSED_EXEC_COMPILED_CAP
    if _FUSED_EXEC_COMPILED_CAP is None and _fused is not None and hasattr(_fused, "exec_compiled_ptr"):
        _FUSED_EXEC_COMPILED_CAP = _fused.exec_compiled_ptr()
    return _FUSED_EXEC_COMPILED_CAP


def _fused_tile_caps() -> tuple[Any, Any] | None:
    """Load and cache the `(exec_tile_ptr, get_threads_ptr)` capsules from `_fused`.

    Returns:
        Tuple `(exec_tile_cap, get_threads_cap)` when `_fused` exports both tile
        execution capsules, otherwise None.
    """
    global _FUSED_TILE_CAPS
    if (
        _FUSED_TILE_CAPS is None
        and _fused is not None
        and hasattr(_fused, "exec_tile_ptr")
        and hasattr(_fused, "get_threads_ptr")
    ):
        _FUSED_TILE_CAPS = (_fused.exec_tile_ptr(), _fused.get_threads_ptr())
    return _FUSED_TILE_CAPS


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
    cached = _PURITY_CACHE.get(code)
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
    _PURITY_CACHE[code] = ok
    return ok


def _is_plain_number(val: Any) -> bool:
    """Return True for Python int/float or real NumPy scalar numbers (excluding bool/complex)."""
    return (isinstance(val, (int, float, np.floating, np.integer))
            and not isinstance(val, (bool, np.bool_, complex, np.complexfloating)))


def _is_plain_scalar(val: Any) -> bool:
    """Return True for any Python or NumPy numeric/boolean/complex scalar value."""
    return isinstance(val, (bool, int, float, complex, np.generic))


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


def _rewrite_scalar_ids(ops: list[dict[str, Any]], mapping: dict[int, int]) -> None:
    """Rewrite scalar slot IDs in a list of tape ops according to a carried-state mapping.

    Args:
        ops: Ops to rewrite in place.
        mapping: Old scalar slot -> canonical scalar slot.
    """
    if not mapping:
        return
    for op in ops:
        if "_loop_role" in op:
            continue
        if "_peeled_scalar_map" in op:
            op["_peeled_scalar_map"] = {
                k: mapping.get(v, v) for k, v in op["_peeled_scalar_map"].items()
            }
        if "_peeled_carried" in op:
            op["_peeled_carried"] = {
                name: mapping.get(sid, sid) for name, sid in op["_peeled_carried"].items()
            }
        for key in ("in_scalar0", "in_scalar1", "in_scalar2"):
            if key in op and op[key] in mapping:
                op[key] = mapping[op[key]]
        if _op_writes_scalar(op) and op.get("out") in mapping:
            op["out"] = mapping[op["out"]]



# Mapping from supported NumPy dtype objects to `_replay` typenum constants.
_DTYPE_TO_TYPENUM: dict[np.dtype, int] = (
    {
        np.dtype(np.bool_): _replay.NPY_BOOL,
        np.dtype(np.int8): _replay.NPY_INT8,
        np.dtype(np.uint8): _replay.NPY_UINT8,
        np.dtype(np.int16): _replay.NPY_INT16,
        np.dtype(np.uint16): _replay.NPY_UINT16,
        np.dtype(np.int32): _replay.NPY_INT32,
        np.dtype(np.uint32): _replay.NPY_UINT32,
        np.dtype(np.int64): _replay.NPY_INT64,
        np.dtype(np.uint64): _replay.NPY_UINT64,
        np.dtype(np.float16): _replay.NPY_HALF,
        np.dtype(np.float32): _replay.NPY_FLOAT,
        np.dtype(np.float64): _replay.NPY_DOUBLE,
        np.dtype(np.complex64): _replay.NPY_CFLOAT,
        np.dtype(np.complex128): _replay.NPY_CDOUBLE,
    }
    if _replay is not None
    else {}
)

# Reverse mapping from `_replay` typenum constants to NumPy dtypes.
_TYPENUM_TO_DTYPE: dict[int, np.dtype] = {tn: dt for dt, tn in _DTYPE_TO_TYPENUM.items()}

# Set of all NumPy dtypes supported by PEP 523 replay.
SUPPORTED_DTYPES = frozenset(_DTYPE_TO_TYPENUM.keys())


def _dtype_to_typenum(dtype: np.dtype) -> int:
    """Map a supported NumPy dtype to its `_replay` typenum constant.

    Args:
        dtype: NumPy dtype object.

    Returns:
        The corresponding `_replay.NPY_*` typenum.

    Raises:
        _TraceAbort: If the dtype is not supported by the replay engine.
    """
    dt = np.dtype(dtype)
    tn = _DTYPE_TO_TYPENUM.get(dt)
    if tn is None:
        raise _TraceAbort(f"unsupported dtype {dt}")
    return tn


def _typenum_to_dtype(typenum: int) -> np.dtype:
    """Return the NumPy dtype for one of the replay engine's typenums.

    Args:
        typenum: A `_replay.NPY_*` type number.

    Returns:
        The matching NumPy dtype.

    Raises:
        _TraceAbort: If the typenum is unknown.
    """
    dt = _TYPENUM_TO_DTYPE.get(typenum)
    if dt is None:
        raise _TraceAbort(f"unsupported typenum {typenum}")
    return dt


def _cast_scalar(value: Any, typenum: int) -> bytes:
    """Cast a scalar constant to exact raw bytes of `typenum` for C tape parsing.

    Args:
        value: Python or NumPy scalar value.
        typenum: Resolved NumPy typenum of the ufunc loop input or target buffer.

    Returns:
        Raw bytes matching `dtype.itemsize` for `_replay` constant parsing.
    """
    dtype = _typenum_to_dtype(typenum)
    return np.asarray(value, dtype=dtype).tobytes()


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
    # Original Python input object for RET_INPUT_ARRAY (preserves LazyArray identity).
    origin_obj: Any = None
    # Dynamic byte-offset terms for a dynamic BUF_VIEW: (dyn_idx, byte_coeff) pairs.
    dyn_terms: tuple[tuple[int, int], ...] = ()
    # Dynamic active length slot for 1D contiguous dynamic buffers, or -1 for static buffers.
    len_dyn_idx: int = -1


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
    # Temporary scalar slot remap active while validating a nested peeled loop's prologue.
    scalar_alias: dict[int, int] = field(default_factory=dict)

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
    # True while validating iteration 0 (the peeled prologue) of a nested peeled loop.
    peel_phase: bool = False
    # Carried scalar remap applied during `finish_peel_record`, saved for nested validation.
    peel_scalar_map: dict[int, int] = field(default_factory=dict)
    # Parent validation's `scalar_alias` saved before entering a nested peeled prologue.
    saved_scalar_alias: dict[int, int] = field(default_factory=dict)
    # Dynamic input slot holding the loop trip count, or -1 for static count.
    count_dyn_idx: int = -1
    # Detected cyclic buffer rotation: local name -> (canonical_slot, next_slot).
    rotations: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Carried dynamic length slots for peeled dynamic-length array loops: canonical_len -> next_len.
    carried_dyn_lens: dict[int, int] = field(default_factory=dict)
    # Loop-local rebound array locals overwritten each iteration: local name -> body buf_id.
    loop_local_rebound: dict[str, int] = field(default_factory=dict)



@dataclass(frozen=True, slots=True)
class OpSpec:
    """Declarative metadata for one canonical `_replay` IR opcode."""

    # C constant name exported by `_replay` (e.g. `"OP_UFUNC_BINARY"`).
    name: str
    # True when `in_bufs` entries >= 0 are read as buffer IDs.
    reads_in_bufs: bool = False
    # True when `out` names a buffer ID written by this op (False for markers/scalar-out).
    writes_out_buf: bool = False
    # True when the op also reads its destination buffer (read-modify-write).
    rmw_out_buf: bool = False
    # True when the op may leave parts of its destination buffer untouched.
    partial_write: bool = False
    # True when `out` always names a scalar slot rather than a buffer ID.
    scalar_out: bool = False
    # True when `out` names a scalar slot iff the op's `k` has `RED_FLAG_SCALAR_OUT`.
    maybe_reduce_scalar_out: bool = False
    # True when the op writes no buffer (either scalar-out or dyn-int-out).
    no_buf_write: bool = False
    # True when this opcode is recognized by `dependences.classify_tape_loops`.
    dep_known: bool = True


# Single source of truth for canonical tape opcode read/write/classification metadata.
OP_SPECS: dict[int, OpSpec] = (
    {
        _replay.OP_MATMUL: OpSpec("OP_MATMUL", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_UFUNC_UNARY: OpSpec("OP_UFUNC_UNARY", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_UFUNC_BINARY: OpSpec("OP_UFUNC_BINARY", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_UFUNC_TERNARY: OpSpec("OP_UFUNC_TERNARY", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_UFUNC_SCALAR: OpSpec("OP_UFUNC_SCALAR", scalar_out=True, no_buf_write=True),
        _replay.OP_REDUCE: OpSpec(
            "OP_REDUCE", reads_in_bufs=True, writes_out_buf=True, maybe_reduce_scalar_out=True,
        ),
        _replay.OP_ARGMIN: OpSpec("OP_ARGMIN", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_COPY: OpSpec("OP_COPY", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_FILL: OpSpec("OP_FILL", writes_out_buf=True, partial_write=True),
        _replay.OP_CAST: OpSpec("OP_CAST", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_CONST_BYTES: OpSpec("OP_CONST_BYTES", writes_out_buf=True),
        _replay.OP_WHERE: OpSpec("OP_WHERE", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_BUF_TO_SCALAR: OpSpec(
            "OP_BUF_TO_SCALAR", reads_in_bufs=True, scalar_out=True, no_buf_write=True,
        ),
        _replay.OP_GET_ELEM: OpSpec(
            "OP_GET_ELEM", reads_in_bufs=True, scalar_out=True, no_buf_write=True,
        ),
        _replay.OP_SET_ELEM: OpSpec("OP_SET_ELEM", writes_out_buf=True, partial_write=True),
        _replay.OP_TAKE_AXIS: OpSpec("OP_TAKE_AXIS", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_GATHER_2D: OpSpec("OP_GATHER_2D", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_SCATTER: OpSpec(
            "OP_SCATTER", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True, partial_write=True,
        ),
        _replay.OP_MASK_ASSIGN: OpSpec(
            "OP_MASK_ASSIGN", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True, partial_write=True,
        ),
        _replay.OP_CHECK_COUNT: OpSpec("OP_CHECK_COUNT", reads_in_bufs=True, no_buf_write=True),
        _replay.OP_SET_DYN_CONST: OpSpec("OP_SET_DYN_CONST", no_buf_write=True),
        _replay.OP_LOOP_BEGIN: OpSpec("OP_LOOP_BEGIN", no_buf_write=True),
        _replay.OP_LOOP_END: OpSpec("OP_LOOP_END", no_buf_write=True),
        _replay.OP_FUSED_ELEM: OpSpec("OP_FUSED_ELEM", reads_in_bufs=True, writes_out_buf=True),
        _replay.OP_FUSED_REDUCE: OpSpec(
            "OP_FUSED_REDUCE", reads_in_bufs=True, scalar_out=True, no_buf_write=True,
        ),
        _replay.OP_OUTER_ADD_K1: OpSpec(
            "OP_OUTER_ADD_K1", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True, partial_write=True,
        ),
        _replay.OP_FUSED_SCALAR_LOOP: OpSpec(
            "OP_FUSED_SCALAR_LOOP", partial_write=True, dep_known=False,
        ),
        _replay.OP_FUSED_PROGRAM: OpSpec(
            "OP_FUSED_PROGRAM", reads_in_bufs=True, writes_out_buf=True,
        ),
        _replay.OP_ROTATE: OpSpec("OP_ROTATE", no_buf_write=True),
        _replay.OP_DYN_TO_SCALAR: OpSpec(
            "OP_DYN_TO_SCALAR", scalar_out=True, no_buf_write=True, dep_known=False,
        ),
        _replay.OP_COPY_DYN: OpSpec("OP_COPY_DYN", no_buf_write=True, dep_known=False),
        _replay.OP_LOOP_BREAK_IF_ZERO: OpSpec(
            "OP_LOOP_BREAK_IF_ZERO", no_buf_write=True, dep_known=False,
        ),
        _replay.OP_MGRID_2D: OpSpec("OP_MGRID_2D", writes_out_buf=True, dep_known=False),
        _replay.OP_SCATTER_2D: OpSpec(
            "OP_SCATTER_2D", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True,
            partial_write=True, dep_known=False,
        ),
        _replay.OP_BM_PACK: OpSpec(
            "OP_BM_PACK", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_UNPACK: OpSpec(
            "OP_BM_UNPACK", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_CMP_SCALAR: OpSpec(
            "OP_BM_CMP_SCALAR", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_CMP_ARRAY: OpSpec(
            "OP_BM_CMP_ARRAY", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_CMP_RANGE: OpSpec(
            "OP_BM_CMP_RANGE", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_UNARY_PRED: OpSpec(
            "OP_BM_UNARY_PRED", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_BINOP: OpSpec(
            "OP_BM_BINOP", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_NOT: OpSpec(
            "OP_BM_NOT", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_REDUCE: OpSpec(
            "OP_BM_REDUCE", reads_in_bufs=True, scalar_out=True, no_buf_write=True, dep_known=False,
        ),
        _replay.OP_BM_NONZERO: OpSpec(
            "OP_BM_NONZERO", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_COMPRESS: OpSpec(
            "OP_BM_COMPRESS", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_WHERE: OpSpec(
            "OP_BM_WHERE", reads_in_bufs=True, writes_out_buf=True, dep_known=False,
        ),
        _replay.OP_BM_MASKFILL: OpSpec(
            "OP_BM_MASKFILL", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True,
            partial_write=True, dep_known=False,
        ),
        _replay.OP_BM_SCATTER_2D: OpSpec(
            "OP_BM_SCATTER_2D", reads_in_bufs=True, writes_out_buf=True, rmw_out_buf=True,
            partial_write=True, dep_known=False,
        ),
        _replay.OP_TEMPORAL_STENCIL: OpSpec(
            "OP_TEMPORAL_STENCIL", reads_in_bufs=True, writes_out_buf=True,
            partial_write=True, dep_known=False,
        ),
    }
    if _replay is not None
    else {}
)

# Derived opcode sets consumed by `replay_opt.py` and `dependences.py`.
PARTIAL_WRITE_OPCODES: tuple[int, ...] = tuple(
    oc for oc, spec in OP_SPECS.items() if spec.partial_write
)
KNOWN_OP_NAMES: tuple[str, ...] = tuple(
    spec.name for spec in OP_SPECS.values() if spec.dep_known
)


def _op_writes_scalar(op: dict[str, Any]) -> bool:
    """Return True when `op` stores its result into a scalar slot (`op['out']`).

    Args:
        op: Tape instruction dictionary.

    Returns:
        True for scalar-writing ops (including `OP_REDUCE` with `RED_FLAG_SCALAR_OUT`).
    """
    spec = OP_SPECS.get(op["opcode"])
    if spec is None:
        return False
    if spec.scalar_out:
        return True
    if spec.maybe_reduce_scalar_out:
        return bool(int(op.get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT)
    return False


def _op_reads_writes(op: dict[str, Any]) -> tuple[list[int], int | None]:
    """Return `(read_bufs, written_buf)` for a tape instruction.

    Args:
        op: Tape instruction dictionary.

    Returns:
        Tuple of buffer IDs read and optional buffer ID written (None for scalar/marker outputs).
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
    if oc == _replay.OP_ROTATE:
        reads.extend(b for b in op.get("from_bufs", ()) if isinstance(b, int) and b >= 0)
        reads.extend(b for b in op.get("to_bufs", ()) if isinstance(b, int) and b >= 0)
        return reads, None
    if oc == _replay.OP_TEMPORAL_STENCIL:
        ts = op.get("temporal_stencil", {})
        seen: set[int] = set()
        for st in ts.get("states", ()):
            for key in ("buf_id", "ping_buf_id"):
                bid = st.get(key, -1)
                if isinstance(bid, int) and bid >= 0 and bid not in seen:
                    seen.add(bid)
                    reads.append(bid)
        rpb = ts.get("rotate_ping_buf", -1)
        if isinstance(rpb, int) and rpb >= 0 and rpb not in seen:
            seen.add(rpb)
            reads.append(rpb)
        for cs in ts.get("consts", ()):
            bid = cs.get("buf_id", -1)
            if isinstance(bid, int) and bid >= 0 and bid not in seen:
                seen.add(bid)
                reads.append(bid)
        for step in ts.get("steps", ()):
            kinds = step.get("scalar_kinds", ())
            slots = step.get("scalar_slots", ())
            for kind, slot in zip(kinds, slots):
                if kind == 2 and isinstance(slot, int) and slot >= 0 and slot not in seen:
                    seen.add(slot)
                    reads.append(slot)
        return reads, None
    spec = OP_SPECS.get(oc)
    if spec is None:
        return reads, op.get("out")
    if spec.reads_in_bufs:
        reads.extend(b for b in op.get("in_bufs", ()) if b >= 0)
    if spec.no_buf_write:
        return reads, None
    if spec.maybe_reduce_scalar_out and (int(op.get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT):
        return reads, None
    if oc == _replay.OP_ARGMIN and (int(op.get("k", 0)) & _replay.ARGMIN_FLAG_DYN_OUT):
        return reads, None
    if not spec.writes_out_buf:
        return reads, None
    written = op["out"]
    if spec.rmw_out_buf or (oc == _replay.OP_SET_ELEM and int(op.get("subop", 0)) == _replay.SET_ADD):
        reads.append(written)
    return reads, written


def _op_writes(op: dict[str, Any]) -> list[int]:
    """Return all buffer IDs written by a tape instruction.

    Args:
        op: Tape instruction dictionary.

    Returns:
        List of destination buffer IDs (including `FLAP_STORE` targets).
    """
    if op["opcode"] == _replay.OP_FUSED_SCALAR_LOOP:
        writes: list[int] = []
        flap = op.get("flap", {})
        for step in flap.get("steps", ()):
            if int(step.get("kind", -1)) == _replay.FLAP_STORE:
                bid = step.get("buf")
                if isinstance(bid, int) and bid >= 0:
                    writes.append(bid)
        return writes
    if op["opcode"] == _replay.OP_ROTATE:
        return [b for b in op.get("to_bufs", ()) if isinstance(b, int) and b >= 0]
    if op["opcode"] == _replay.OP_TEMPORAL_STENCIL:
        ts = op.get("temporal_stencil", {})
        writes: list[int] = []
        seen: set[int] = set()
        for st in ts.get("states", ()):
            for key in ("buf_id", "ping_buf_id"):
                bid = st.get(key, -1)
                if isinstance(bid, int) and bid >= 0 and bid not in seen:
                    seen.add(bid)
                    writes.append(bid)
        rpb = ts.get("rotate_ping_buf", -1)
        if isinstance(rpb, int) and rpb >= 0 and rpb not in seen:
            seen.add(rpb)
            writes.append(rpb)
        return writes
    _reads, written = _op_reads_writes(op)
    return [written] if written is not None else []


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
            op.setdefault("count_dyn_idx", -1)
        elif role == "end":
            op["k"] = pairs[op["loop_id"]]["begin"]
            op.setdefault("count_dyn_idx", -1)
        elif op.get("opcode") == _replay.OP_LOOP_BREAK_IF_ZERO and "loop_id" in op:
            op["k"] = pairs[op["loop_id"]]["end"]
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

