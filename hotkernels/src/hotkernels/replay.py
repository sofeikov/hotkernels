"""Zero-friction PEP 523 straight-line tape replay for small/medium NumPy functions.

    import hotkernels
    hotkernels.install(replay=True)

    # Or directly:
    hotkernels.replay.enable()

When enabled on CPython 3.12, 3.13 or 3.14 GIL builds with NumPy 2.x, hot
Python functions operating on small/medium NumPy arrays are checked for
anything a tape cannot express, run once on private copies of their arrays
while a flat IR tape is recorded, optimised (CSE, AOT fused-kernel matching,
dead-scratch buffer reuse), and compiled into a C tape replayed directly from
the PEP 523 frame hook. The recording run's result is thrown away: the caller
gets the result of the ordinary call.

See `docs/replay-safety-design.md` for what may be replayed, and
`docs/lazy-pep523-replay-design.md` and `docs/lazy-replay-packaging-design.md`
for how.
"""
from __future__ import annotations

import logging
import types
from typing import Any

import numpy as np

from . import environment
from .lazy import array as lazy_array
from .lazy import graph as lazy_graph
from .lazy import replay_admission
from .lazy.replay_admission import (
    ReadOnlyDict,
    ReadOnlyList,
    RecordedType,
    TraceNamespace,
    check_numpy_is_genuine,
    code_facts,
    is_immutable_value,
    numpy_module,
)
from .lazy.replay_array import (
    TracedArray,
    _TracedFloat,
    _TracedMask,
    _TracedNumPy,
    _TracedScalar,
    record_bool,
    record_float,
    record_int,
    record_isinstance,
    record_len,
)
from .lazy.replay_ir import (  # noqa: F401 - the loop passes read `_BufInfo` and `_typenum_to_dtype` here
    DEFAULT_WARMUP,
    MAX_TAPE_BASE_ELEMS,
    MAX_TAPE_ELEMS,
    MAX_TAPE_SCRATCH_BYTES,
    SUPPORTED_DTYPES,
    _LOOP_CLASSES,
    _LOOP_CLASSIFICATIONS,
    _LOOP_TRANSFORMS,
    _REPLAY_UNSUPPORTED_REASON,
    _BufInfo,
    _LoopCaptureFailed,
    _TraceAbort,
    _dtype_to_typenum,
    _finalize_loop_ops,
    _op_reads_writes,
    _op_writes,
    _replay,
    _typenum_to_dtype,
)
from .lazy.replay_opt import _annotate_ops, _optimize_tape, _plan_scratch_arena
from .lazy.replay_surroundings import Surroundings
from .lazy.replay_tracer import _TracedInt, _TracedRange, _Tracer, _TripCount
from .lazy.temporal_blocking import (
    TEMPORAL_STENCIL_TRANSFORM,
    is_temporal_blocking_enabled,
    set_temporal_blocking,
)

log = logging.getLogger(__name__)

# Total number of loops lowered to `OP_TEMPORAL_STENCIL` since the last `clear()`.
_TEMPORAL_LOOPS_TILED = 0


class _ReturnTemplate:
    """Describes to the C engine how to build the function's return value."""

    def __init__(self, tracer: _Tracer) -> None:
        """Start an empty template.

        Args:
            tracer: The recorder of the traced call.
        """
        self._tracer = tracer
        # One description per node, children before their parents.
        self.nodes: list[dict[str, Any]] = []
        # Buffers returned to the caller.
        self.output_bufs: set[int] = set()
        # Views returned to the caller.
        self.view_bufs: set[int] = set()
        # Objects met so far that the engine makes anew at each place, by identity.
        self._built: set[int] = set()

    def _add(self, **node: Any) -> int:
        """Append a node.

        Args:
            **node: The node's fields.

        Returns:
            Its index.
        """
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _build_once(self, val: Any) -> None:
        """Stop the trace if an object is returned in two places, which the engine would fill with two objects.

        Args:
            val: A container, a view or a scalar that the traced call returned.

        Raises:
            _TraceAbort: When it was met before.
        """
        if id(val) in self._built:
            raise _TraceAbort(f"returning one {type(val).__name__} twice")
        self._built.add(id(val))

    def slots(self, *kinds: int) -> set[int]:
        """List the slots that the return value reads.

        Args:
            *kinds: The `RET_*` constants of the nodes to look at.

        Returns:
            Their scalar or dynamic integer slots.
        """
        return {node["slot"] for node in self.nodes if node["kind"] in kinds}

    def add(self, val: Any) -> int:
        """Describe a value that the traced call returned.

        Only exact tuples, lists and dictionaries are rebuilt: a named tuple
        would come back as a plain one.

        Args:
            val: The value, or a part of it.

        Returns:
            Index of its node.

        Raises:
            _TraceAbort: When the engine cannot build the value.
        """
        if isinstance(val, (_TracedMask, _TracedFloat, _TracedScalar)) or (
                isinstance(val, TracedArray) and (val._view or val._transposed)):
            self._build_once(val)
        if isinstance(val, _TracedMask):
            val = val._materialize()
        if isinstance(val, TracedArray):
            return self._add_array(val)
        if isinstance(val, _TracedFloat):
            return self._add(kind=_replay.RET_FLOAT, slot=val._scalar_id)
        if isinstance(val, _TracedScalar):
            return self._add(kind=_replay.RET_NP_SCALAR, slot=val._scalar_id,
                             typenum=_dtype_to_typenum(val._val.dtype))
        if isinstance(val, _TracedInt):
            if not val._terms:
                return self._add(kind=_replay.RET_CONST, value=val._val)
            if val._dyn_idx is None:
                raise _TraceAbort("returning a sum of indices")
            return self._add(kind=_replay.RET_DYN_INT, slot=val._dyn_idx,
                             typenum=_replay.NPY_INT64 if val._np_scalar else 0)
        if type(val) is tuple:
            return self._add(kind=_replay.RET_TUPLE, children=tuple([self.add(item) for item in val]))
        if type(val) in (list, dict):
            self._build_once(val)
        if type(val) is list:
            return self._add(kind=_replay.RET_LIST, children=tuple([self.add(item) for item in val]))
        if type(val) is dict:
            if not all(type(key) is str for key in val):
                raise _TraceAbort("non-string key in return dict")
            children = tuple([self.add(item) for item in val.values()])
            return self._add(kind=_replay.RET_DICT, keys=tuple(val), children=children)
        if is_immutable_value(val):
            self._keep_nans(val)
            return self._add(kind=_replay.RET_CONST, value=val)
        raise _TraceAbort(f"unsupported return type {type(val).__name__}")

    def _keep_nans(self, val: Any) -> None:
        """Guard each NaN in a constant, which a caller can tell from another NaN.

        Args:
            val: A plain value, or a tuple or a frozenset of such values.
        """
        if isinstance(val, (tuple, frozenset)):
            for item in val:
                self._keep_nans(item)
        elif val != val:
            self._tracer.keep_nan(val)

    def _add_array(self, val: TracedArray) -> int:
        """Describe a returned array.

        Args:
            val: The recording array.

        Returns:
            Index of its node.
        """
        bufs = self._tracer.bufs
        val = val._as_view()
        if val._view:
            root = self._tracer.root_buf(val._buf_id)
            if root in self._tracer.reshaped_roots:
                raise _TraceAbort("returning an array whose shape was set in place")
            if root in self._tracer.lazy_inputs:
                raise _TraceAbort("returning view of lazy input array unsupported")
            buf_id = val._buf_id
            while buf_id != root:
                if bufs[buf_id].dyn_terms:
                    raise _LoopCaptureFailed("returning a view that depends on a loop index")
                buf_id = bufs[buf_id].parent
            if bufs[root].kind != _replay.BUF_INPUT:
                self.output_bufs.add(root)
            self.view_bufs.add(val._buf_id)
            return self._add(kind=_replay.RET_VIEW, slot=val._buf_id, base_slot=root)
        if bufs[val._buf_id].kind == _replay.BUF_INPUT:
            return self._add(kind=_replay.RET_INPUT_ARRAY, slot=val._buf_id)
        if val._len_dyn_idx >= 0 and val._buf_id in self.output_bufs:
            raise _TraceAbort("returning one selection twice")
        self.output_bufs.add(val._buf_id)
        if val._len_dyn_idx >= 0 and val._val.base is not None:
            # `np.nonzero` returns a view of a column, which `base_slot` asks for.
            return self._add(kind=_replay.RET_ARRAY, slot=val._buf_id, base_slot=val._buf_id)
        return self._add(kind=_replay.RET_ARRAY, slot=val._buf_id)


def _replay_input_array(arg: Any) -> Any:
    """Return the concrete ndarray behind a replay input argument, without computing pending work.

    Args:
        arg: An exact ndarray, or a non-strict, non-view LazyArray leaf whose value is already an ndarray.

    Returns:
        The underlying ndarray, or None when the lazy array is pending, strict, a view, or not an array leaf.
    """
    return lazy_array.concrete_leaf(arg)


def _lazy_input_is_mutable(arg: lazy_array.LazyArray) -> bool:
    """Return True when a concrete `LazyArray` leaf can be safely mutated in place.

    Called before binding `concrete` so no extra local reference inflates `node.value`'s refcount.

    Args:
        arg: The `LazyArray` input object.

    Returns:
        True when `lazy_array.mutable_concrete_leaf(arg)` succeeds.
    """
    return lazy_array.mutable_concrete_leaf(arg) is not None


def _is_replay_dict(arg: Any) -> bool:
    """Return True when `arg` is a plain `dict` mapping `str` keys to `ndarray` or concrete `LazyArray` leaves."""
    if type(arg) is not dict:
        return False
    for k, v in arg.items():
        if type(k) is not str:
            return False
        if type(v) is np.ndarray:
            continue
        if issubclass(type(v), lazy_array.LazyArray) and _replay_input_array(v) is not None:
            continue
        return False
    return True


def _array_spec(kind: int, arg_idx: int, buf_id: int, arr: np.ndarray, **more: Any) -> dict[str, Any]:
    """Describe the guard of one array input to the C engine.

    Args:
        kind: The `IN_*` constant.
        arg_idx: Position of the argument, or -1 for a global.
        buf_id: Buffer slot of the array.
        arr: The array.
        **more: Fields that only some kinds have.

    Returns:
        The input description.
    """
    spec = {
        "kind": kind,
        "arg_idx": arg_idx,
        "buf_id": buf_id,
        "typenum": _dtype_to_typenum(arr.dtype),
        "shape": tuple(int(d) for d in arr.shape),
        "strides": tuple(int(s) for s in arr.strides),
        "key": None,
        "dict_fast_idx": None,
        "cached_arr": None,
    }
    spec.update(more)
    return spec


def _wrap_array(tracer: _Tracer, arr: Any, kinds: tuple[int, int], arg_idx: int, **more: Any) -> TracedArray | None:
    """Give an array to the traced call as a recording object over a private copy.

    Args:
        tracer: The recorder.
        arr: An exact `ndarray`, or a lazy array.
        kinds: The `IN_*` constants for an `ndarray` and for a lazy array.
        arg_idx: Position of the argument, or -1 for a global.
        **more: Further fields of the guard, such as the dictionary key.

    Returns:
        The recording array, or None for a lazy array that has not been computed.
    """
    if type(arr) is np.ndarray:
        buf_id, shadow = tracer.new_input(arr)
        cached = None if kinds[0] == _replay.IN_ARG_ARRAY else arr
        tracer.inputs.append(_array_spec(kinds[0], arg_idx, buf_id, arr, cached_arr=cached, **more))
        return TracedArray(shadow, tracer, buf_id)
    # Asked before `concrete` is bound, whose reference would count as another user of the value.
    mutable = _lazy_input_is_mutable(arr)
    concrete = _replay_input_array(arr)
    if concrete is None:
        return None
    buf_id, shadow = tracer.new_input(concrete, origin_obj=arr)
    tracer.lazy_inputs.add(buf_id)
    if mutable:
        tracer.mutable_lazy_inputs.add(buf_id)
    if kinds[1] != _replay.IN_LAZY_ARRAY:
        more["cached_lazy_obj"] = arr
    tracer.inputs.append(_array_spec(
        kinds[1], arg_idx, buf_id, concrete, lazy_array_type=lazy_array.LazyArray,
        lazy_cell_type=lazy_array._Cell, lazy_graph_mod=lazy_graph, **more))
    return TracedArray(shadow, tracer, buf_id)


def _wrap_dict(tracer: _Tracer, arg: dict[str, Any], arg_idx: int) -> ReadOnlyDict:
    """Give a dictionary of arrays to the traced call, read-only.

    Args:
        tracer: The recorder.
        arg: The dictionary.
        arg_idx: Position of the argument.

    Returns:
        A dictionary with the same keys and recording arrays.
    """
    fast_idx = len(tracer.inputs)
    tracer.inputs.append({
        "kind": _replay.IN_DICT_FAST,
        "arg_idx": arg_idx,
        "dict_obj": arg,
        # The function may iterate over the dictionary, so its keys and their order are guarded.
        "dict_keys": tuple(arg),
    })
    kinds = (_replay.IN_DICT_ARRAY, _replay.IN_DICT_LAZY_ARRAY)
    return ReadOnlyDict({
        key: _wrap_array(tracer, value, kinds, arg_idx, key=key, dict_fast_idx=fast_idx)
        for key, value in arg.items()
    })


def _wrap_int_list(tracer: _Tracer, arg: list[int], arg_idx: int) -> ReadOnlyList:
    """Give a list of integers to the traced call, whose values may change between calls.

    Args:
        tracer: The recorder.
        arg: The list.
        arg_idx: Position of the argument.

    Returns:
        A read-only list of traced integers.
    """
    offset = len(tracer.dyn_bounds)
    tracer.dyn_bounds.extend([0] * len(arg))
    tracer.int_list_specs.append((len(tracer.inputs), offset, len(arg)))
    tracer.inputs.append({
        "kind": _replay.IN_INT_LIST,
        "arg_idx": arg_idx,
        "list_len": len(arg),
        "dyn_offset": offset,
        "bounds": None,
    })
    return ReadOnlyList([_TracedInt(value, tracer, offset + pos) for pos, value in enumerate(arg)])


def _wrap_int(tracer: _Tracer, arg: int, arg_idx: int, code: types.CodeType) -> Any:
    """Give an integer to the traced call, as a trip count when it is nothing else.

    Args:
        tracer: The recorder.
        arg: The integer.
        arg_idx: Position of the argument.
        code: Code object of the function.

    Returns:
        A `_TripCount`, or the integer, which is then guarded by value.
    """
    spec_idx = len(tracer.inputs)
    tracer.inputs.append({"kind": _replay.IN_SCALAR_INT, "arg_idx": arg_idx, "value": arg})
    if not tracer.capture_loops or arg < 0 or not replay_admission.is_trip_count(code, code.co_varnames[arg_idx]):
        return arg
    trip = _TripCount(arg, arg_idx, spec_idx, len(tracer.dyn_bounds))
    tracer.dyn_bounds.append(0)
    tracer.trip_counts.append(trip)
    return trip


def _wrap_scalar(tracer: _Tracer, arg: Any, arg_idx: int, uses_containers: bool) -> Any:
    """Guard a number by its type and value.

    Args:
        tracer: The recorder.
        arg: The argument.
        arg_idx: Position of the argument.
        uses_containers: Whether the traced code can compare numbers by identity.

    Returns:
        The number itself.

    Raises:
        _TraceAbort: When the argument is not a number the engine can compare.
    """
    # Asked before anything else of the object: an attribute of it may run Python code.
    if not (type(arg) in (bool, float, complex) or issubclass(type(arg), np.generic)):
        raise _TraceAbort(f"unsupported argument type at pos {arg_idx}")
    kinds = {
        bool: _replay.IN_SCALAR_BOOL,
        float: _replay.IN_SCALAR_FLOAT,
        complex: _replay.IN_SCALAR_COMPLEX,
        np.float64: _replay.IN_NP_FLOAT64,
    }
    kind = kinds.get(type(arg))
    if kind is not None:
        value = float(arg) if type(arg) is np.float64 else arg
        spec = {"kind": kind, "arg_idx": arg_idx, "value": value}
    elif np.dtype(arg.dtype) in SUPPORTED_DTYPES:
        spec = {
            "kind": _replay.IN_NP_SCALAR,
            "arg_idx": arg_idx,
            "scalar_type": type(arg),
            "scalar_bytes": arg.tobytes(),
        }
    else:
        raise _TraceAbort(f"unsupported scalar type {type(arg).__name__} at pos {arg_idx}")
    if arg != arg:
        # The same NaN may be passed for several parameters, and the trace cannot tell which of them it uses.
        tracer.nan_inputs.setdefault(id(arg), (arg, []))[1].append(spec)
        if uses_containers:
            # `a in (b,)` is true for one NaN object and false for two.
            tracer.keep_nan(arg)
    tracer.inputs.append(spec)
    return arg


def _wrap_inputs(tracer: _Tracer, args: tuple[Any, ...], namespace: TraceNamespace, proxy_np: Any,
                 code: types.CodeType) -> list[Any]:
    """Turn the arguments into recording objects and build their guards.

    Args:
        tracer: Active trace recorder.
        args: Bound positional arguments from the intercepted frame.
        namespace: The namespace of the traced call, which knows its helpers.
        proxy_np: Recording form of `numpy`, for an argument that is the module.
        code: Code object of the function.

    Returns:
        List of wrapped arguments to pass into the traced call.
    """
    codes = [code, *(helper[1] for helper in namespace.helper_guards)]
    uses_containers = any(code_facts(each).uses_containers for each in codes)
    wrapped: list[Any] = []
    for arg_idx, arg in enumerate(args):
        if numpy_module(arg):
            tracer.inputs.append({"kind": _replay.IN_MODULE, "arg_idx": arg_idx, "module_obj": arg})
            wrapped.append(proxy_np)
        elif type(arg) is np.ndarray or issubclass(type(arg), lazy_array.LazyArray):
            array = _wrap_array(tracer, arg, (_replay.IN_ARG_ARRAY, _replay.IN_LAZY_ARRAY), arg_idx)
            if array is None:
                raise _TraceAbort("pending lazy array argument unsupported")
            wrapped.append(array)
        elif _is_replay_dict(arg):
            wrapped.append(_wrap_dict(tracer, arg, arg_idx))
        elif type(arg) is list and arg and all(type(x) is int for x in arg):
            wrapped.append(_wrap_int_list(tracer, arg, arg_idx))
        elif type(arg) is int:
            wrapped.append(_wrap_int(tracer, arg, arg_idx, code))
        else:
            wrapped.append(_wrap_scalar(tracer, arg, arg_idx, uses_containers))
    return wrapped


def _wrap_globals(tracer: _Tracer, namespace: TraceNamespace, f_globals: dict[str, Any]) -> None:
    """Put recording arrays into the traced call's namespace for the global arrays it can load.

    Args:
        tracer: The recorder.
        namespace: The namespace. An array that cannot be recorded keeps its stand-in there.
        f_globals: The real globals.
    """
    for name in namespace.array_names:
        value = f_globals[name]
        real = value if type(value) is np.ndarray else _replay_input_array(value)
        if (real is None or real.size > MAX_TAPE_BASE_ELEMS or real.dtype not in SUPPORTED_DTYPES
                or real.dtype.metadata is not None):
            # A reference to it, even a weak one, would make `ndarray.resize` fail.
            namespace.bound_guards.append(name)
            continue
        del real
        kinds = (_replay.IN_GLOBAL_ARRAY, _replay.IN_GLOBAL_LAZY_ARRAY)
        namespace.mapping[name] = _wrap_array(tracer, value, kinds, -1, key=name)


def _trace_and_compile(
    func: types.FunctionType,
    args: tuple[Any, ...],
    f_globals: dict[str, Any],
    f_builtins: dict[str, Any],
) -> Any:
    """PEP 523 trace callback: record a tape for a hot function, then make the call.

    The recording run works on private copies in a namespace of its own, so
    nothing it does can be seen from outside, and its result is not used.

    Args:
        func: The Python function intercepted at frame entry.
        args: Concrete positional arguments from the frame.
        f_globals: Function globals dictionary.
        f_builtins: Function builtins dictionary.

    Returns:
        The result of `func(*args)` when a tape was registered, else
        `TRACE_ABORTED`, on which the C hook makes the call.

    Raises:
        BaseException: One that interrupted the trace from outside, such as a
            signal handler's. The function has then not been called.
    """
    code = func.__code__
    if (func.__closure__ is not None or type(f_globals) is not dict or type(f_builtins) is not dict
            or code_facts(code).refusal is not None):
        log.debug("replay does not trace %s: %s", code.co_qualname, code_facts(code).refusal)
        _replay.reject_code(code, True)
        return _replay.TRACE_ABORTED
    interruption: BaseException | None = None
    # Loops are recorded once and proved alike. A loop that fails the proof is recorded unrolled.
    for capture_loops in (True, False):
        tracer = _Tracer(n_args=len(args), f_globals=f_globals, f_builtins=f_builtins,
                         capture_loops=capture_loops)
        surroundings = Surroundings()
        try:
            with surroundings:
                spec = _record(func, args, tracer, surroundings)
                surroundings.check()
                spec["silent_flags"] = surroundings.silent_flags
                registered = bool(_replay.register_tape(code, spec))
                if registered:
                    temporal_count = sum(
                        1 for op in spec["ops"] if op["opcode"] == _replay.OP_TEMPORAL_STENCIL
                    )
                    if temporal_count > 0:
                        global _TEMPORAL_LOOPS_TILED
                        _TEMPORAL_LOOPS_TILED += temporal_count
                        transforms = _LOOP_TRANSFORMS.get(code)
                        if transforms is None:
                            _LOOP_TRANSFORMS[code] = [TEMPORAL_STENCIL_TRANSFORM] * temporal_count
                        else:
                            transforms.extend([TEMPORAL_STENCIL_TRANSFORM] * temporal_count)
        except (_TraceAbort, Exception) as exc:  # noqa: BLE001 - whatever went wrong, the ordinary call decides
            interruption = surroundings.foreign_error(exc)
            # The text only: a handler that keeps its records would keep the exception, and with it the arguments.
            log.debug("replay trace of %s stopped: %s: %s", code.co_qualname, type(exc).__name__, str(exc))
            registered = False
            if capture_loops and tracer.loop_counter and interruption is None:
                continue
        finally:
            _release(tracer, surroundings)
            spec = None
        break
    if not registered:
        _replay.reject_code(code, False)
        if interruption is not None:
            # Raised here, outside the handler, so that it does not get the end of the trace for its context.
            raise interruption
        return _replay.TRACE_ABORTED
    return func(*args)


def _release(tracer: _Tracer, surroundings: Surroundings) -> None:
    """Drop what a finished trace refers to.

    The recording objects refer to each other in circles, so they stay until
    the garbage collector runs. An argument that they still held could not be
    resized, and would not be freed when its last user drops it.

    Args:
        tracer: The recorder.
        surroundings: What the trace ran in.
    """
    tracer.loop_frames.clear()
    tracer.inputs.clear()
    tracer.input_shadows.clear()
    tracer.nan_inputs.clear()
    tracer.masked_slices.clear()
    tracer.bufs.clear()
    tracer.ops.clear()
    surroundings.private.clear()


def _record(func: types.FunctionType, args: tuple[Any, ...], tracer: _Tracer,
            surroundings: Surroundings) -> dict[str, Any]:
    """Run a function on recording objects and compile what it did.

    Args:
        func: The function.
        args: Its real arguments, which are read and never written.
        tracer: An empty recorder.
        surroundings: What the trace runs in. It is told the private namespace.

    Returns:
        The tape's description for `_replay.register_tape`.

    Raises:
        _TraceAbort: When the function did something that cannot be recorded.
    """
    check_numpy_is_genuine()
    proxy_np = _TracedNumPy(tracer)
    namespace = TraceNamespace(func, tracer.f_globals, tracer.f_builtins, proxy_np, {
        "bool": RecordedType(bool, record_bool),
        "float": RecordedType(float, record_float),
        "int": RecordedType(int, record_int),
        "isinstance": record_isinstance,
        "len": record_len,
        "range": _TracedRange(tracer),
    })
    surroundings.private = namespace.mapping
    wrapped = _wrap_inputs(tracer, args, namespace, proxy_np, func.__code__)
    _wrap_globals(tracer, namespace, tracer.f_globals)
    result = namespace.rebind(func)(*wrapped)
    if tracer.loop_frames:
        raise _LoopCaptureFailed("loop exited through break/return")
    for selection in tracer.masked_slices:
        selection.check_stored()
    template = _ReturnTemplate(tracer)
    ret_root = template.add(result)
    if not tracer.ops and not template.view_bufs:
        raise _TraceAbort("no NumPy ops recorded")
    spec = _compile(func.__code__, tracer, namespace, template, ret_root)
    spec["numpy"] = vars(np)
    spec["numpy_guards"] = list(proxy_np.guards.items())
    return spec


def _settle_trip_counts(tracer: _Tracer) -> None:
    """Let an integer argument change between calls when every loop it bounds is on the tape.

    Args:
        tracer: The recorder, after the loops have been transformed.
    """
    surviving = {
        int(op["loop_id"]) for op in tracer.ops
        if op.get("opcode") == _replay.OP_LOOP_BEGIN and int(op.get("count_dyn_idx", -1)) >= 0
    }
    fixed: set[int] = set()
    for trip in tracer.trip_counts:
        if trip.fixed or not trip.loop_ids or not trip.loop_ids <= surviving:
            fixed.add(trip.dyn_idx)
            continue
        tracer.inputs[trip.spec_idx] = {
            "kind": _replay.IN_DYN_INT,
            "arg_idx": trip.arg_idx,
            "dyn_offset": trip.dyn_idx,
            "min_val": trip.min_val,
            # The indices of the loop were checked against the arrays up to this count.
            "max_val": trip.value,
        }
    for op in tracer.ops:
        if op.get("opcode") in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END):
            if int(op.get("count_dyn_idx", -1)) in fixed:
                op["count_dyn_idx"] = -1

def _roots_written_whole(ops: list[dict[str, Any]]) -> set[int]:
    """Find the arrays that every call writes from end to end.

    The engine works on a copy of an array that a tape changes. It may copy such an array back whole;
    from any other it copies only what changed, since another thread may fill the rest meanwhile.

    Args:
        ops: The tape, before it is optimised.

    Returns:
        The buffers that an operation outside every loop writes in full.
    """
    whole = {_replay.OP_UFUNC_UNARY, _replay.OP_UFUNC_BINARY, _replay.OP_UFUNC_TERNARY, _replay.OP_UFUNC_SCALAR,
             _replay.OP_COPY, _replay.OP_FILL}
    depth = 0
    found: set[int] = set()
    for op in ops:
        opcode = op["opcode"]
        if opcode == _replay.OP_LOOP_BEGIN:
            depth += 1
        elif opcode == _replay.OP_LOOP_END:
            depth -= 1
        elif depth == 0 and opcode in whole:
            found.update(_op_writes(op))
    return found


def _compile(
    code: types.CodeType,
    tracer: _Tracer,
    namespace: TraceNamespace,
    template: _ReturnTemplate,
    ret_root: int,
) -> dict[str, Any]:
    """Transform the loops, optimise the tape and lay out its memory.

    Args:
        code: Code object of the traced function.
        tracer: The recorder.
        namespace: The traced call's namespace, for its guards.
        template: Description of the return value.
        ret_root: Index of its outermost node.

    Returns:
        The tape's description for `_replay.register_tape`.
    """
    output_bufs, view_bufs = template.output_bufs, template.view_bufs
    # Mark static returned buffers as BUF_OUTPUT (fresh ndarray per replay).
    # Dynamic-length returned buffers stay BUF_SCRATCH/BUF_LARGE_SCRATCH;
    # `build_return_node` allocates an exact-sized copy at return time.
    static_output_bufs: set[int] = set()
    for bid in output_bufs:
        if tracer.bufs[bid].kind == _replay.BUF_INPUT:
            raise _TraceAbort("returning input buffer directly unsupported")
        if tracer.bufs[bid].len_dyn_idx < 0:
            tracer.bufs[bid].kind = _replay.BUF_OUTPUT
            static_output_bufs.add(bid)

    # Populate bounds arrays for IN_INT_LIST inputs.
    for spec_idx, offset, length in tracer.int_list_specs:
        tracer.inputs[spec_idx]["bounds"] = tuple(tracer.dyn_bounds[offset : offset + length])

    has_loops = any(op.get("opcode") in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END)
                    for op in tracer.ops)
    if not has_loops:
        for b in tracer.bufs:
            if b.kind in (_replay.BUF_SCRATCH, _replay.BUF_VIEW, _replay.BUF_OUTPUT):
                nelems = 1
                for d in b.shape:
                    nelems *= d
                if nelems > MAX_TAPE_ELEMS:
                    raise _TraceAbort("buffer too large for non-loop tape")

    if has_loops:
        from .lazy import dependences, loop_transforms
        classes = dependences.classify_tape_loops(tracer.ops, tracer.bufs)
        for cls in classes:
            if 0 <= cls.begin < len(tracer.ops):
                tracer.ops[cls.begin]["loop_class"] = cls.kind
            if 0 <= cls.end < len(tracer.ops):
                tracer.ops[cls.end]["loop_class"] = cls.kind
        applied = loop_transforms.lower_loops(
            tracer.ops, tracer.bufs, classes,
            live_scalars=template.slots(_replay.RET_FLOAT, _replay.RET_NP_SCALAR),
            live_bufs=output_bufs | view_bufs)
        _LOOP_CLASSES[code] = [cls.kind for cls in classes]
        _LOOP_CLASSIFICATIONS[code] = tuple(classes)
        _LOOP_TRANSFORMS[code] = list(applied)
    elif code not in _LOOP_CLASSES:
        _LOOP_CLASSES.pop(code, None)
        _LOOP_CLASSIFICATIONS.pop(code, None)
        _LOOP_TRANSFORMS.pop(code, None)

    _settle_trip_counts(tracer)
    written_whole = _roots_written_whole(tracer.ops)
    opt_ops = _optimize_tape(tracer.ops, tracer.bufs, output_bufs,
                             live_dyn_slots=template.slots(_replay.RET_DYN_INT))
    _annotate_ops(opt_ops, tracer.bufs)
    _finalize_loop_ops(opt_ops)

    # Temporal-blocked 2D stencils operate on fixed grid bounds independent of the trip count,
    # so trip counts used solely by `OP_TEMPORAL_STENCIL` do not need the traced `max_val` cap.
    ts_dyn = {
        int(op.get("temporal_stencil", {}).get("count_dyn_idx", -1))
        for op in opt_ops
        if op["opcode"] == _replay.OP_TEMPORAL_STENCIL
    } - {-1}
    if ts_dyn:
        loop_dyn = {
            int(op.get("count_dyn_idx", -1))
            for op in opt_ops
            if op["opcode"] in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END)
        } - {-1}
        unbounded_dyn = ts_dyn - loop_dyn
        for inp in tracer.inputs:
            if inp.get("kind") == _replay.IN_DYN_INT and inp.get("dyn_offset") in unbounded_dyn:
                inp["max_val"] = None

    # Promote rotated, temporal-stencil, or oversized loop scratch buffers to per-call BUF_LARGE_SCRATCH.
    # Never promote BUF_BITMASK (it is 8x smaller and always lives in scratch_arena).
    if has_loops:
        rotated_bufs: set[int] = set()
        for op in opt_ops:
            if op["opcode"] == _replay.OP_ROTATE:
                rotated_bufs.update(op.get("from_bufs", ()))
                rotated_bufs.update(op.get("to_bufs", ()))
            elif op["opcode"] == _replay.OP_TEMPORAL_STENCIL:
                ts = op.get("temporal_stencil", {})
                for st in ts.get("states", ()):
                    for key in ("buf_id", "ping_buf_id"):
                        bid = st.get(key, -1)
                        if isinstance(bid, int) and bid >= 0:
                            rotated_bufs.add(bid)
                rpb = ts.get("rotate_ping_buf", -1)
                if isinstance(rpb, int) and rpb >= 0:
                    rotated_bufs.add(rpb)
        for bid, b in enumerate(tracer.bufs):
            if b.kind == _replay.BUF_SCRATCH:
                nelems = 1
                for d in b.shape:
                    nelems *= d
                if bid in rotated_bufs or nelems > MAX_TAPE_ELEMS:
                    b.kind = _replay.BUF_LARGE_SCRATCH
    # Mark unused scratch buffers so C does not allocate memory for dead/reused slots.
    used_bufs: set[int] = set(output_bufs) | view_bufs | tracer.input_buf_ids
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

    scratch_offsets, arena_bytes = _plan_scratch_arena(
        opt_ops, tracer.bufs, static_output_bufs, used_bufs,
    )
    if arena_bytes > MAX_TAPE_SCRATCH_BYTES:
        raise _TraceAbort("tape scratch memory exceeds budget")

    buf_specs = []
    for bid, b in enumerate(tracer.bufs):
        if bid in used_bufs:
            kind = b.kind
            mutated = bool(b.mutated)
        else:
            kind = _replay.BUF_UNUSED
            mutated = False
        buf_specs.append({
            "kind": kind,
            "typenum": b.typenum,
            "shape": b.shape,
            "strides": b.strides,
            "parent": b.parent,
            "offset": b.offset,
            "mutated": mutated,
            "written_whole": bid in written_whole,
            "dyn_terms": b.dyn_terms,
            "len_dyn_idx": b.len_dyn_idx,
            "scratch_offset": scratch_offsets.get(bid, 0),
        })

    return {
        "globals": tracer.f_globals,
        "global_guards": namespace.global_guards,
        "helper_guards": namespace.helper_guards,
        "bound_guards": namespace.bound_guards,
        "builtins": tracer.f_builtins,
        "builtin_guards": namespace.builtin_guards,
        "n_args": tracer.n_args,
        "n_scalars": tracer.n_scalars,
        "n_dyn_ints": len(tracer.dyn_bounds),
        "bufs": buf_specs,
        "scratch_arena_bytes": arena_bytes,
        "inputs": tracer.inputs,
        "ops": opt_ops,
        "rets": template.nodes,
        "ret_root": ret_root,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def unsupported_reason() -> str | None:
    """Say why PEP 523 replay is unavailable in this interpreter, or None when supported."""
    env_reason = environment.unsupported_reason()
    if env_reason is not None:
        return env_reason
    if _replay is not None and bool(_replay.supported()):
        return None
    return _REPLAY_UNSUPPORTED_REASON or "the replay extension module is not available"


def supported() -> bool:
    """Return True if PEP 523 replay is supported on this CPython build and processor."""
    if environment.unsupported_reason() is not None:
        return False
    return _replay is not None and bool(_replay.supported())


def enable(warmup: int = DEFAULT_WARMUP) -> bool:
    """Enable zero-friction PEP 523 straight-line tape replay.

    Args:
        warmup: Number of calls before tracing a hot function (default 2).

    Returns:
        True if enabled, False if unsupported on this Python version or processor.
    """
    if not supported():
        return False
    return bool(_replay.enable(_trace_and_compile, warmup))


def disable() -> None:
    """Disable PEP 523 frame interception and restore CPython's default evaluator."""
    if _replay is not None:
        _replay.disable()


def clear() -> None:
    """Clear all compiled tapes and reset replay counters."""
    global _TEMPORAL_LOOPS_TILED
    _TEMPORAL_LOOPS_TILED = 0
    replay_admission.clear_cache()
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
    """Return replay counters (hits, misses, traces, fallbacks, compilation, and cache)."""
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
            "scratch_bytes": 0,
            "code_cache_hits": 0,
            "code_cache_entries": 0,
            "globals_rebinds": 0,
            "temporal_loops_tiled": _TEMPORAL_LOOPS_TILED,
        }
    out = dict(_replay.stats())
    out["temporal_loops_tiled"] = _TEMPORAL_LOOPS_TILED
    return out
