"""Zero-friction PEP 523 straight-line tape replay for small/medium NumPy functions.

    import hotkernels
    hotkernels.install(replay=True)

    # Or directly:
    hotkernels.replay.enable()

When enabled on CPython 3.12, 3.13 or 3.14 GIL builds with NumPy 2.x, hot
Python functions operating on small/medium NumPy arrays are traced once by dual
execution (computing real NumPy results while recording a flat IR tape),
statically checked for purity, optimised (CSE, AOT fused-kernel matching,
dead-scratch buffer reuse), and compiled into a C tape replayed directly from
the PEP 523 frame hook.

See `docs/lazy-pep523-replay-design.md` and `docs/lazy-replay-packaging-design.md`.
"""
from __future__ import annotations

import logging
import types
from typing import Any

import numpy as np

from .lazy import array as lazy_array
from .lazy import graph as lazy_graph
from .lazy.namespace import LazyNumPy
from .lazy.replay_array import (
    TracedArray,
    _TracedFloat,
    _TracedMask,
    _TracedMaskedSlice,
    _TracedNumPy,
    _TracedScalar,
)
from .lazy.replay_ir import (
    DEFAULT_WARMUP,
    MAX_DIM_TERMS,
    MAX_TAPE_BASE_ELEMS,
    MAX_TAPE_ELEMS,
    MAX_TAPE_OPS,
    MAX_TAPE_SCRATCH_BYTES,
    SUPPORTED_DTYPES,
    _LOOP_CLASSES,
    _LOOP_CLASSIFICATIONS,
    _LOOP_TRANSFORMS,
    _PURITY_CACHE,
    _REPLAY_UNSUPPORTED_REASON,
    _BufInfo,
    _LoopCaptureFailed,
    _TraceAbort,
    _code_is_pure,
    _dtype_to_typenum,
    _finalize_loop_ops,
    _fused,
    _op_reads_writes,
    _replay,
    _resolve_ufunc_types,
    _typenum_to_dtype,
)
from .lazy.replay_opt import _optimize_tape, _plan_scratch_arena
from .lazy.replay_tracer import _CountInt, _TracedArange, _TracedInt, _TracedLen, _TracedRange, _Tracer
from .lazy.temporal_blocking import (
    TEMPORAL_STENCIL_TRANSFORM,
    is_temporal_blocking_enabled,
    set_temporal_blocking,
)

log = logging.getLogger(__name__)

# Total number of loops lowered to `OP_TEMPORAL_STENCIL` since the last `clear()`.
_TEMPORAL_LOOPS_TILED = 0


def _build_return_template(
    val: Any,
    rets: list[dict[str, Any]],
    output_bufs: set[int],
    view_bufs: set[int],
) -> tuple[int, Any]:
    """Build C return template nodes and unwrap the real Python return value.

    Args:
        val: Return value produced by dual execution.
        rets: Accumulator list of C return template node dicts.
        output_bufs: Set populated with buffer IDs returned to the caller.
        view_bufs: Set populated with `RET_VIEW` buffer IDs returned to the caller.

    Returns:
        `(root_node_index, unwrapped_real_value)`.
    """
    if isinstance(val, TracedArray):
        if val._transposed:
            val = val._as_view()
        tracer = val._tracer
        if val._view:
            root_bid = tracer.root_buf(val._buf_id)
            if root_bid in tracer.lazy_inputs:
                raise _TraceAbort("returning view of lazy input array unsupported")
            cur = val._buf_id
            total_off = 0
            while cur != root_bid:
                b = tracer.bufs[cur]
                if b.dyn_terms:
                    raise _TraceAbort("returning dynamic-loop view unsupported")
                total_off += b.offset
                cur = b.parent
            if tracer.bufs[root_bid].kind == _replay.BUF_INPUT:
                origin = tracer.bufs[root_bid].origin
                if origin is None:
                    raise _TraceAbort("returning input view without origin unsupported")
                real_view = _replay.make_view(
                    origin,
                    tuple(int(d) for d in val._val.shape),
                    tuple(int(s) for s in val._val.strides),
                    int(total_off),
                    _dtype_to_typenum(val._val.dtype),
                )
            else:
                output_bufs.add(root_bid)
                real_view = val._val
            view_bufs.add(val._buf_id)
            idx = len(rets)
            rets.append({"kind": _replay.RET_VIEW, "slot": val._buf_id, "base_slot": root_bid})
            return idx, real_view
        elif tracer.bufs[val._buf_id].kind == _replay.BUF_INPUT:
            origin_obj = tracer.bufs[val._buf_id].origin_obj
            if origin_obj is None:
                raise _TraceAbort("returning input buffer without origin unsupported")
            idx = len(rets)
            rets.append({"kind": _replay.RET_INPUT_ARRAY, "slot": val._buf_id})
            return idx, origin_obj
        elif val._len_dyn_idx >= 0:
            output_bufs.add(val._buf_id)
            idx = len(rets)
            rets.append({"kind": _replay.RET_ARRAY, "slot": val._buf_id})
            return idx, val._val
        output_bufs.add(val._buf_id)
        idx = len(rets)
        rets.append({"kind": _replay.RET_ARRAY, "slot": val._buf_id})
        return idx, val._val
    if isinstance(val, _TracedFloat):
        idx = len(rets)
        rets.append({"kind": _replay.RET_FLOAT, "slot": val._scalar_id})
        return idx, float(val)
    if isinstance(val, _TracedMask):
        return _build_return_template(val._materialize(), rets, output_bufs, view_bufs)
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
            ci, ui = _build_return_template(item, rets, output_bufs, view_bufs)
            children.append(ci)
            unwrapped.append(ui)
        idx = len(rets)
        rets.append({"kind": _replay.RET_TUPLE, "children": tuple(children)})
        return idx, tuple(unwrapped)
    if isinstance(val, list):
        children = []
        unwrapped = []
        for item in val:
            ci, ui = _build_return_template(item, rets, output_bufs, view_bufs)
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
            ci, ui = _build_return_template(v, rets, output_bufs, view_bufs)
            keys.append(k)
            children.append(ci)
            unwrapped_dict[k] = ui
        idx = len(rets)
        rets.append({"kind": _replay.RET_DICT, "keys": tuple(keys), "children": tuple(children)})
        return idx, unwrapped_dict
    if isinstance(val, _CountInt):
        val._used_outside_range = True
        idx = len(rets)
        rets.append({"kind": _replay.RET_CONST, "value": int.__int__(val)})
        return idx, int.__int__(val)
    if val is None or isinstance(val, (bool, int, float, complex, str, np.generic)):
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
        if tracer is not None:
            if val._transposed and not val._view:
                val = val._as_view()
            root_bid = tracer.root_buf(val._buf_id)
            if tracer.bufs[root_bid].kind == _replay.BUF_INPUT:
                origin_obj = tracer.bufs[root_bid].origin_obj
                if origin_obj is not None and not isinstance(origin_obj, lazy_array.LazyArray):
                    if not val._view:
                        return origin_obj
                    cur = val._buf_id
                    total_off = 0
                    has_dyn = False
                    while cur != root_bid:
                        b = tracer.bufs[cur]
                        if b.dyn_terms:
                            has_dyn = True
                            break
                        total_off += b.offset
                        cur = b.parent
                    if not has_dyn:
                        return _replay.make_view(
                            origin_obj,
                            tuple(int(d) for d in val._val.shape),
                            tuple(int(s) for s in val._val.strides),
                            int(total_off),
                            _dtype_to_typenum(val._val.dtype),
                        )
                elif origin_obj is not None and not val._view:
                    return origin_obj
        return val._val
    if isinstance(val, _TracedFloat):
        return float(val)
    if isinstance(val, _TracedScalar):
        return np.asarray(val._val)[()]
    if isinstance(val, _TracedArange):
        return val._val
    if isinstance(val, _TracedMask):
        return val._val
    if isinstance(val, _TracedMaskedSlice):
        return val._val
    if isinstance(val, _TracedInt):
        return np.int64(int(val)) if val._np_scalar else int(val)
    if isinstance(val, _CountInt):
        return int.__int__(val)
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
        if not isinstance(k, str):
            return False
        if type(v) is np.ndarray:
            continue
        if isinstance(v, lazy_array.LazyArray) and _replay_input_array(v) is not None:
            continue
        return False
    return True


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
            is_mut = _lazy_input_is_mutable(arg)
            concrete = _replay_input_array(arg)
            if concrete is None:
                raise _TraceAbort("pending lazy array argument unsupported")
            bid, shadow = tracer.new_input(concrete, origin_obj=arg)
            tracer.lazy_inputs.add(bid)
            if is_mut:
                tracer.mutable_lazy_inputs.add(bid)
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
                "lazy_array_type": lazy_array.LazyArray,
                "lazy_cell_type": lazy_array._Cell,
                "lazy_graph_mod": lazy_graph,
            })
            wrapped.append(TracedArray(shadow, tracer, bid))
        elif _is_replay_dict(arg):
            fast_idx = len(tracer.inputs)
            tracer.inputs.append({
                "kind": _replay.IN_DICT_FAST,
                "arg_idx": arg_idx,
                "dict_obj": arg,
            })
            w_dict = {}
            for k, v in arg.items():
                if type(v) is np.ndarray:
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
                else:
                    is_mut = _lazy_input_is_mutable(v)
                    concrete = _replay_input_array(v)
                    assert concrete is not None
                    bid, shadow = tracer.new_input(concrete, origin_obj=v)
                    tracer.lazy_inputs.add(bid)
                    if is_mut:
                        tracer.mutable_lazy_inputs.add(bid)
                    tracer.inputs.append({
                        "kind": _replay.IN_DICT_LAZY_ARRAY,
                        "arg_idx": arg_idx,
                        "buf_id": bid,
                        "typenum": _dtype_to_typenum(concrete.dtype),
                        "shape": tuple(int(d) for d in concrete.shape),
                        "strides": tuple(int(s) for s in concrete.strides),
                        "key": k,
                        "dict_fast_idx": fast_idx,
                        "cached_arr": None,
                        "cached_lazy_obj": v,
                        "lazy_array_type": lazy_array.LazyArray,
                        "lazy_cell_type": lazy_array._Cell,
                        "lazy_graph_mod": lazy_graph,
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
        elif type(arg) is bool:
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_BOOL,
                "arg_idx": arg_idx,
                "value": arg,
            })
            wrapped.append(arg)
        elif type(arg) is int:
            spec_idx = len(tracer.inputs)
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_INT,
                "arg_idx": arg_idx,
                "value": arg,
            })
            if tracer.capture_loops and arg >= 0:
                dyn_idx = len(tracer.dyn_bounds)
                tracer.dyn_bounds.append(0)
                ci = _CountInt(arg, arg_idx, spec_idx, dyn_idx)
                tracer.count_int_candidates.append(ci)
                wrapped.append(ci)
            else:
                wrapped.append(arg)
        elif type(arg) is float:
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_FLOAT,
                "arg_idx": arg_idx,
                "value": arg,
            })
            wrapped.append(arg)
        elif type(arg) is complex:
            tracer.inputs.append({
                "kind": _replay.IN_SCALAR_COMPLEX,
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
        elif isinstance(arg, np.generic) and np.dtype(arg.dtype) in SUPPORTED_DTYPES:
            tracer.inputs.append({
                "kind": _replay.IN_NP_SCALAR,
                "arg_idx": arg_idx,
                "scalar_type": type(arg),
                "scalar_bytes": arg.tobytes(),
            })
            wrapped.append(arg)
        else:
            raise _TraceAbort(f"unsupported argument type {type(arg)} at pos {arg_idx}")
    return wrapped


def _collect_helper_codes_and_names(func: types.FunctionType, f_globals: dict[str, Any]) -> set[str] | None:
    """Verify static purity and collect referenced global names transitively across helpers.

    Args:
        func: Top-level function being traced.
        f_globals: Module globals dict of `func`.

    Returns:
        Set of global/attribute names referenced by `func`, its nested code objects,
        and any transitively reachable same-module helper functions, or None if
        any reachable code object fails static purity.
    """
    seen_funcs: set[types.CodeType] = set()
    func_stack = [func.__code__]
    names: set[str] = set()
    while func_stack:
        code = func_stack.pop()
        if code in seen_funcs:
            continue
        seen_funcs.add(code)
        if not _code_is_pure(code):
            return None
        code_stack = [code]
        seen_inner: set[types.CodeType] = set()
        while code_stack:
            inner = code_stack.pop()
            if inner in seen_inner:
                continue
            seen_inner.add(inner)
            names.update(inner.co_names)
            for const in inner.co_consts:
                if isinstance(const, types.CodeType):
                    code_stack.append(const)
            for name in inner.co_names:
                obj = f_globals.get(name)
                if isinstance(obj, types.FunctionType) and obj.__globals__ is f_globals:
                    if obj.__code__ not in seen_funcs:
                        func_stack.append(obj.__code__)
    return names


def _collect_helper_codes(func: types.FunctionType, f_globals: dict[str, Any]) -> bool:
    """Verify static purity of `func` and any same-module Python functions it names.

    Args:
        func: Top-level function being traced.
        f_globals: Module globals dict of `func`.

    Returns:
        True if `func` and all referenced same-module helpers are statically pure.
    """
    return _collect_helper_codes_and_names(func, f_globals) is not None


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
    referenced_names = _collect_helper_codes_and_names(func, f_globals)
    if referenced_names is None:
        _replay.reject_code(code, True)
        return _replay.TRACE_ABORTED

    tracer = _Tracer(n_args=len(args), f_globals=f_globals, f_builtins=f_builtins,
                     capture_loops=capture_loops)
    saved_globals: dict[str, Any] = {}
    added_global_keys: list[str] = []

    try:
        proxy_np = _TracedNumPy(tracer)
        wrapped_args = _wrap_inputs(tracer, args, proxy_np)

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
            elif type(val) is np.ndarray and val.size <= MAX_TAPE_BASE_ELEMS and val.dtype in SUPPORTED_DTYPES:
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
            elif isinstance(val, lazy_array.LazyArray):
                is_mut = _lazy_input_is_mutable(val)
                concrete = _replay_input_array(val)
                if (concrete is not None and concrete.size <= MAX_TAPE_BASE_ELEMS
                        and concrete.dtype in SUPPORTED_DTYPES):
                    global_array_names.add(name)
                    bid, shadow = tracer.new_input(concrete, origin_obj=val)
                    tracer.lazy_inputs.add(bid)
                    if is_mut:
                        tracer.mutable_lazy_inputs.add(bid)
                    tracer.inputs.append({
                        "kind": _replay.IN_GLOBAL_LAZY_ARRAY,
                        "arg_idx": -1,
                        "buf_id": bid,
                        "typenum": _dtype_to_typenum(concrete.dtype),
                        "shape": tuple(int(d) for d in concrete.shape),
                        "strides": tuple(int(s) for s in concrete.strides),
                        "key": name,
                        "dict_fast_idx": None,
                        "cached_arr": None,
                        "cached_lazy_obj": val,
                        "lazy_array_type": lazy_array.LazyArray,
                        "lazy_cell_type": lazy_array._Cell,
                        "lazy_graph_mod": lazy_graph,
                    })
                    saved_globals[name] = val
                    f_globals[name] = TracedArray(shadow, tracer, bid)
                else:
                    global_guards.append((name, val))
            else:
                global_guards.append((name, val))

        if "float" not in f_globals:
            def _traced_float(x: Any = 0.0) -> Any:
                """Convert `_TracedScalar` to `_TracedFloat` or fall back to builtin `float`."""
                if isinstance(x, _TracedScalar):
                    return _TracedFloat(float(x._val), x._tracer, x._scalar_id)
                return float(x)

            f_globals["float"] = _traced_float
            added_global_keys.append("float")
        if capture_loops and "range" not in f_globals:
            f_globals["range"] = _TracedRange(tracer)
            added_global_keys.append("range")
        if capture_loops and "len" not in f_globals:
            def _traced_len(x: Any) -> Any:
                """Return `_TracedLen` for dynamic-length arrays inside a captured loop."""
                if isinstance(x, TracedArray) and x._len_dyn_idx >= 0 and x._tracer.current_mode() != "plain":
                    return _TracedLen(len(x._val), x._tracer, x._len_dyn_idx)
                return len(x)

            f_globals["len"] = _traced_len
            added_global_keys.append("len")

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

    # Finalize return template & optimise tape BEFORE committing caller inputs.
    view_bufs: set[int] = set()
    try:
        rets: list[dict[str, Any]] = []
        output_bufs: set[int] = set()
        ret_root, real_result = _build_return_template(raw_result, rets, output_bufs, view_bufs)
        if not tracer.ops and not view_bufs:
            raise _TraceAbort("no NumPy ops recorded")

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
            applied = loop_transforms.lower_loops(tracer.ops, tracer.bufs, classes)
            _LOOP_CLASSES[code] = [cls.kind for cls in classes]
            _LOOP_CLASSIFICATIONS[code] = tuple(classes)
            _LOOP_TRANSFORMS[code] = list(applied)
        else:
            _LOOP_CLASSES.pop(code, None)
            _LOOP_CLASSIFICATIONS.pop(code, None)
            _LOOP_TRANSFORMS.pop(code, None)

        # Promote qualifying `_CountInt` args to IN_DYN_INT only when a surviving
        # OP_LOOP_BEGIN in the tape still reads that slot (peeled or lowered loops do not).
        surviving_dyn = {
            int(op.get("count_dyn_idx", -1))
            for op in tracer.ops
            if op.get("opcode") == _replay.OP_LOOP_BEGIN and int(op.get("count_dyn_idx", -1)) >= 0
        }
        disqualified_dyn: set[int] = set()
        min_val_by_dyn: dict[int, int] = {}
        for body_bid, dyn_idx in tracer.rebound_after_dyn_loop:
            if body_bid in output_bufs or body_bid in view_bufs:
                min_val_by_dyn[dyn_idx] = 1
        for ci in tracer.count_int_candidates:
            if (ci._used_as_range_count and not ci._used_outside_range
                    and has_loops and ci._dyn_idx in surviving_dyn):
                tracer.inputs[ci._input_spec_idx] = {
                    "kind": _replay.IN_DYN_INT,
                    "arg_idx": ci._arg_idx,
                    "dyn_offset": ci._dyn_idx,
                    "min_val": min_val_by_dyn.get(ci._dyn_idx, 0),
                }
            else:
                disqualified_dyn.add(ci._dyn_idx)
        if disqualified_dyn:
            for op in tracer.ops:
                if op.get("opcode") in (_replay.OP_LOOP_BEGIN, _replay.OP_LOOP_END):
                    if int(op.get("count_dyn_idx", -1)) in disqualified_dyn:
                        op["count_dyn_idx"] = -1
        opt_ops = _optimize_tape(tracer.ops, tracer.bufs, output_bufs)
        _finalize_loop_ops(opt_ops)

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
                "dyn_terms": b.dyn_terms,
                "len_dyn_idx": b.len_dyn_idx,
                "scratch_offset": scratch_offsets.get(bid, 0),
            })

        spec = {
            "globals": f_globals,
            "global_guards": global_guards,
            "builtins": f_builtins,
            "n_args": tracer.n_args,
            "n_scalars": tracer.n_scalars,
            "n_dyn_ints": len(tracer.dyn_bounds),
            "bufs": buf_specs,
            "scratch_arena_bytes": arena_bytes,
            "inputs": tracer.inputs,
            "ops": opt_ops,
            "rets": rets,
            "ret_root": ret_root,
        }
        temporal_count = sum(1 for op in opt_ops if op["opcode"] == _replay.OP_TEMPORAL_STENCIL)
        if not _replay.register_tape(code, spec):
            log.debug("replay register_tape rejected tape for %s", code.co_qualname)
            _replay.reject_code(code, False)
        elif temporal_count > 0:
            global _TEMPORAL_LOOPS_TILED
            _TEMPORAL_LOOPS_TILED += temporal_count
            transforms = _LOOP_TRANSFORMS.get(code)
            if transforms is None:
                _LOOP_TRANSFORMS[code] = [TEMPORAL_STENCIL_TRANSFORM] * temporal_count
            else:
                transforms.extend([TEMPORAL_STENCIL_TRANSFORM] * temporal_count)
    except _TraceAbort as exc:
        log.debug("replay compile aborted for %s: %s", code.co_qualname, exc)
        if (not tracer.ops and not view_bufs) or tracer.lazy_inputs:
            _replay.reject_code(code, False)
            return _replay.TRACE_ABORTED
        tracer.commit_inputs()
        _replay.reject_code(code, False)
        return _unwrap_value(raw_result, tracer)

    tracer.commit_inputs()
    return real_result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def unsupported_reason() -> str | None:
    """Say why PEP 523 replay is unavailable in this interpreter, or None when supported."""
    if supported():
        return None
    return _REPLAY_UNSUPPORTED_REASON or "the replay extension module is not available"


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
    global _TEMPORAL_LOOPS_TILED
    _TEMPORAL_LOOPS_TILED = 0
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
