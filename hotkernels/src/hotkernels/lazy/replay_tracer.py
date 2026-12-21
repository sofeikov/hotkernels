"""Dual-execution tape tracer and counted-loop induction proxies for PEP 523 replay."""
from __future__ import annotations

import dis
import logging
import operator
import sys
import types
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .replay_ir import (
    MAX_DIM_TERMS,
    MAX_DIMS,
    MAX_SHADOW_SPAN_BYTES,
    MAX_TAPE_BASE_ELEMS,
    MAX_TAPE_ELEMS,
    MAX_TAPE_OPS,
    _BufInfo,
    _LoopCaptureFailed,
    _LoopFrame,
    _LoopTemplate,
    _TraceAbort,
    _ValidationState,
    _dtype_to_typenum,
    _op_reads_writes,
    _replay,
    _rewrite_scalar_ids,
    _root_of,
    _same_op,
    _set_frame_local,
    _shadow_array,
)

log = logging.getLogger(__name__)


class _CountInt(int):
    """Concrete integer positional argument tracking whether it is used outside `range(...)`."""

    def __new__(cls, value: int, arg_idx: int, input_spec_idx: int, dyn_idx: int) -> _CountInt:
        """Create a tagged integer wrapping a non-negative argument.

        Args:
            value: Concrete integer value.
            arg_idx: Positional argument index in the traced function.
            input_spec_idx: Index of the corresponding spec in `tracer.inputs`.
            dyn_idx: Allocated dynamic integer slot in `tracer.dyn_bounds`.

        Returns:
            A `_CountInt` instance behaving as a plain `int`.
        """
        obj = super().__new__(cls, int(value))
        obj._arg_idx = int(arg_idx)
        obj._input_spec_idx = int(input_spec_idx)
        obj._dyn_idx = int(dyn_idx)
        obj._used_outside_range = False
        obj._used_as_range_count = False
        obj._min_val = 0
        return obj

    def _mark(self) -> int:
        """Mark this argument as used outside `range(...)` and return its plain int value."""
        self._used_outside_range = True
        return int.__int__(self)

    def _bin(self, other: Any, fn: Any, swap: bool = False) -> Any:
        """Mark used and apply a binary operator."""
        a = self._mark()
        b = other._mark() if isinstance(other, _CountInt) else other
        return fn(b, a) if swap else fn(a, b)

    def _un(self, fn: Any) -> Any:
        """Mark used and apply a unary operator."""
        return fn(self._mark())

    def __add__(self, o: Any) -> Any:
        """Forward addition after marking value-guarded."""
        return self._bin(o, operator.add)

    def __radd__(self, o: Any) -> Any:
        """Forward reflected addition after marking value-guarded."""
        return self._bin(o, operator.add, swap=True)

    def __sub__(self, o: Any) -> Any:
        """Forward subtraction after marking value-guarded."""
        return self._bin(o, operator.sub)

    def __rsub__(self, o: Any) -> Any:
        """Forward reflected subtraction after marking value-guarded."""
        return self._bin(o, operator.sub, swap=True)

    def __mul__(self, o: Any) -> Any:
        """Forward multiplication after marking value-guarded."""
        return self._bin(o, operator.mul)

    def __rmul__(self, o: Any) -> Any:
        """Forward reflected multiplication after marking value-guarded."""
        return self._bin(o, operator.mul, swap=True)

    def __floordiv__(self, o: Any) -> Any:
        """Forward floor division after marking value-guarded."""
        return self._bin(o, operator.floordiv)

    def __rfloordiv__(self, o: Any) -> Any:
        """Forward reflected floor division after marking value-guarded."""
        return self._bin(o, operator.floordiv, swap=True)

    def __truediv__(self, o: Any) -> Any:
        """Forward true division after marking value-guarded."""
        return self._bin(o, operator.truediv)

    def __rtruediv__(self, o: Any) -> Any:
        """Forward reflected true division after marking value-guarded."""
        return self._bin(o, operator.truediv, swap=True)

    def __mod__(self, o: Any) -> Any:
        """Forward modulo after marking value-guarded."""
        return self._bin(o, operator.mod)

    def __rmod__(self, o: Any) -> Any:
        """Forward reflected modulo after marking value-guarded."""
        return self._bin(o, operator.mod, swap=True)

    def __divmod__(self, o: Any) -> Any:
        """Forward divmod after marking value-guarded."""
        return self._bin(o, divmod)

    def __rdivmod__(self, o: Any) -> Any:
        """Forward reflected divmod after marking value-guarded."""
        return self._bin(o, divmod, swap=True)

    def __pow__(self, o: Any, mod: Any = None) -> Any:
        """Forward exponentiation after marking value-guarded."""
        a = self._mark()
        b = o._mark() if isinstance(o, _CountInt) else o
        return pow(a, b) if mod is None else pow(a, b, mod)

    def __rpow__(self, o: Any) -> Any:
        """Forward reflected exponentiation after marking value-guarded."""
        return self._bin(o, operator.pow, swap=True)

    def __and__(self, o: Any) -> Any:
        """Forward bitwise AND after marking value-guarded."""
        return self._bin(o, operator.and_)

    def __rand__(self, o: Any) -> Any:
        """Forward reflected bitwise AND after marking value-guarded."""
        return self._bin(o, operator.and_, swap=True)

    def __or__(self, o: Any) -> Any:
        """Forward bitwise OR after marking value-guarded."""
        return self._bin(o, operator.or_)

    def __ror__(self, o: Any) -> Any:
        """Forward reflected bitwise OR after marking value-guarded."""
        return self._bin(o, operator.or_, swap=True)

    def __xor__(self, o: Any) -> Any:
        """Forward bitwise XOR after marking value-guarded."""
        return self._bin(o, operator.xor)

    def __rxor__(self, o: Any) -> Any:
        """Forward reflected bitwise XOR after marking value-guarded."""
        return self._bin(o, operator.xor, swap=True)

    def __lshift__(self, o: Any) -> Any:
        """Forward left shift after marking value-guarded."""
        return self._bin(o, operator.lshift)

    def __rlshift__(self, o: Any) -> Any:
        """Forward reflected left shift after marking value-guarded."""
        return self._bin(o, operator.lshift, swap=True)

    def __rshift__(self, o: Any) -> Any:
        """Forward right shift after marking value-guarded."""
        return self._bin(o, operator.rshift)

    def __rrshift__(self, o: Any) -> Any:
        """Forward reflected right shift after marking value-guarded."""
        return self._bin(o, operator.rshift, swap=True)

    def __neg__(self) -> int:
        """Forward negation after marking value-guarded."""
        return self._un(operator.neg)

    def __pos__(self) -> int:
        """Forward unary plus after marking value-guarded."""
        return self._un(operator.pos)

    def __abs__(self) -> int:
        """Forward abs after marking value-guarded."""
        return self._un(abs)

    def __invert__(self) -> int:
        """Forward bitwise inversion after marking value-guarded."""
        return self._un(operator.invert)

    def __float__(self) -> float:
        """Forward float conversion after marking value-guarded."""
        return self._un(float)

    def __int__(self) -> int:
        """Forward int conversion after marking value-guarded."""
        return self._mark()

    def __index__(self) -> int:
        """Forward index conversion after marking value-guarded."""
        return self._mark()

    def __bool__(self) -> bool:
        """Forward truth testing after marking value-guarded."""
        return bool(self._mark())

    def __lt__(self, o: Any) -> bool:
        """Forward less-than after marking value-guarded."""
        return self._bin(o, operator.lt)

    def __le__(self, o: Any) -> bool:
        """Forward less-or-equal after marking value-guarded."""
        return self._bin(o, operator.le)

    def __gt__(self, o: Any) -> bool:
        """Forward greater-than after marking value-guarded."""
        return self._bin(o, operator.gt)

    def __ge__(self, o: Any) -> bool:
        """Forward greater-or-equal after marking value-guarded."""
        return self._bin(o, operator.ge)

    def __eq__(self, o: Any) -> bool:
        """Forward equality after marking value-guarded."""
        return self._bin(o, operator.eq)

    def __ne__(self, o: Any) -> bool:
        """Forward inequality after marking value-guarded."""
        return self._bin(o, operator.ne)

    def __hash__(self) -> int:
        """Hash as the underlying integer."""
        return int.__hash__(self)


def _unwrap_plain(value: Any) -> Any:
    """Unwrap tracing wrappers to plain NumPy/Python values for plain loop iterations.

    Args:
        value: A value or container possibly holding tracing wrappers.

    Returns:
        The underlying concrete value(s).
    """
    from .replay_array import TracedArray, _TracedFloat, _TracedMask, _TracedMaskedSlice, _TracedScalar

    if isinstance(value, (TracedArray, _TracedMask, _TracedMaskedSlice)):
        return value._val
    if isinstance(value, _TracedScalar):
        return value._val
    if isinstance(value, _TracedInt):
        return value._concrete()
    if isinstance(value, _CountInt):
        return int.__int__(value)
    if isinstance(value, _TracedFloat):
        return float(value)
    if isinstance(value, tuple):
        return tuple(_unwrap_plain(v) for v in value)
    if isinstance(value, list):
        return [_unwrap_plain(v) for v in value]
    if isinstance(value, slice):
        return slice(_unwrap_plain(value.start), _unwrap_plain(value.stop), _unwrap_plain(value.step))
    return value


def _carried_changes(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    """Return local variable names whose traced wrapper identity changed between iterations.

    Args:
        before: Locals snapshot before the iteration.
        after: Locals snapshot after the iteration.

    Returns:
        Names of variables that appear to carry traced scalar/array state.
    """
    from .replay_array import TracedArray, _TracedScalar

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


def _concrete_int(value: Any) -> int:
    """Convert a plain or traced integer expression to its concrete Python int.

    Args:
        value: int or `_TracedInt`.

    Returns:
        The concrete int value.
    """
    return value._concrete() if isinstance(value, _TracedInt) else int(value)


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
    # Buffer roots whose frame argument is a LazyArray leaf.
    lazy_inputs: set[int] = field(default_factory=set)
    # Subset of `lazy_inputs` that are unshared, writable, and eligible for transactional in-place mutation.
    mutable_lazy_inputs: set[int] = field(default_factory=set)
    # Candidate integer arguments that may become IN_DYN_INT trip counts.
    count_int_candidates: list[_CountInt] = field(default_factory=list)
    # `(buf_id, count_dyn_idx)` pairs for loop-local rebound buffers live after a dynamic loop.
    rebound_after_dyn_loop: list[tuple[int, int]] = field(default_factory=list)
    # Monotonic counter bumped on every in-place mutation so mask-slice shortcuts stay valid.
    mutation_epoch: int = 0

    def current_mode(self) -> str:
        """Return the execution mode of the innermost active loop, or `record`."""
        return self.loop_frames[-1].mode if self.loop_frames else "record"

    def _validate_state(self) -> _ValidationState | None:
        """Return the active validation cursors, if tracing is validating a loop iteration."""
        if self.loop_frames and self.loop_frames[-1].mode == "validate":
            return self.loop_frames[-1].validation
        return None

    def begin_record_loop(self, start: int, count: int, count_dyn_idx: int = -1) -> _LoopFrame:
        """Start recording the first iteration of a counted loop.

        Args:
            start: First induction value from `range`.
            count: Number of iterations.
            count_dyn_idx: Dynamic input slot for trip count, or -1 for static count.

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
            count_dyn_idx=count_dyn_idx,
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
        from .replay_array import TracedArray, _TracedScalar
        body_read_roots: set[int] = set()
        for op in self.ops[frame.op_start:]:
            reads, _ = _op_reads_writes(op)
            for bid in reads:
                if 0 <= bid < len(self.bufs):
                    body_read_roots.add(_root_of(self.bufs, bid))
        arr_rot_candidates: list[tuple[str, TracedArray, TracedArray]] = []
        for name, a in after1.items():
            if name.startswith("."):
                continue
            b = local_before.get(name)
            if isinstance(b, _TracedScalar) and isinstance(a, _TracedScalar):
                if b._scalar_id != a._scalar_id:
                    mapping[b._scalar_id] = a._scalar_id
                    frame.carried_scalars[name] = a._scalar_id
            elif isinstance(b, TracedArray) and isinstance(a, TracedArray) and b._buf_id != a._buf_id:
                if (not a._view and not a._transposed
                        and a._buf_id >= frame.buf_start
                        and self.bufs[a._buf_id].kind == _replay.BUF_SCRATCH
                        and 0 <= b._buf_id < len(self.bufs)
                        and _root_of(self.bufs, b._buf_id) not in body_read_roots):
                    continue
                arr_rot_candidates.append((name, b, a))
        if arr_rot_candidates:
            rot_names = {name for name, _, _ in arr_rot_candidates}
            canon_ids: list[int] = []
            next_ids: list[int] = []
            canon_lens: list[int] = []
            next_lens: list[int] = []
            for _name, b, a in arr_rot_candidates:
                if (b._view or b._transposed or a._view or a._transposed
                        or b._buf_id >= frame.buf_start or a._buf_id < frame.buf_start):
                    raise _LoopCaptureFailed("carried array rebinding unsupported")
                bi = self.bufs[b._buf_id]
                ai = self.bufs[a._buf_id]
                if (bi.kind != _replay.BUF_SCRATCH or ai.kind != _replay.BUF_SCRATCH
                        or not bi.contiguous or not ai.contiguous
                        or bi.typenum != ai.typenum or bi.shape != ai.shape
                        or bi.strides != ai.strides):
                    raise _LoopCaptureFailed("carried array layout mismatch")
                if bi.len_dyn_idx < 0 or ai.len_dyn_idx < 0:
                    raise _LoopCaptureFailed("peeled carried array must be dynamic-length")
                canon_ids.append(b._buf_id)
                next_ids.append(a._buf_id)
                canon_lens.append(bi.len_dyn_idx)
                next_lens.append(ai.len_dyn_idx)
            len_pairs: dict[int, int] = {}
            for bl, al in zip(canon_lens, next_lens):
                prev_al = len_pairs.get(bl)
                if prev_al is not None and prev_al != al:
                    raise _LoopCaptureFailed("inconsistent carried dynamic length mapping")
                len_pairs[bl] = al
            if (len(set(canon_ids)) != len(canon_ids) or len(set(next_ids)) != len(next_ids)
                    or set(canon_ids) & set(next_ids)
                    or set(len_pairs.keys()) & set(len_pairs.values())):
                raise _LoopCaptureFailed("aliasing carried dynamic arrays unsupported")
            canon_root_set = set(canon_ids)
            for other_name, other_val in local_before.items():
                if other_name in rot_names or other_name.startswith("."):
                    continue
                if isinstance(other_val, TracedArray) and 0 <= other_val._buf_id < len(self.bufs):
                    if _root_of(self.bufs, other_val._buf_id) in canon_root_set:
                        raise _LoopCaptureFailed("aliased local references carried array")
            for bl, al in len_pairs.items():
                frame.carried_dyn_lens[bl] = al
            for (name, b, a), bl, _al in zip(arr_rot_candidates, canon_lens, next_lens):
                frame.rotations[name] = (b._buf_id, a._buf_id)
                if frame.frame_obj is not None:
                    _set_frame_local(
                        frame.frame_obj,
                        name,
                        TracedArray(a._val, self, b._buf_id, len_dyn_idx=bl),
                    )
        _rewrite_scalar_ids(self.ops[frame.prologue_start:], mapping)
        frame.peel_scalar_map = dict(mapping)
        frame.start += 1
        frame.count -= 1
        frame.count_dyn_idx = -1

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
        if frame.rotations and frame.frame_obj is not None:
            from .replay_array import TracedArray

            loc = frame.frame_obj.f_locals
            for name, (_canon_id, next_id) in frame.rotations.items():
                cur = loc.get(name)
                if not isinstance(cur, TracedArray) or cur._buf_id != next_id:
                    raise _LoopCaptureFailed("buffer rotation mismatch in validated iteration")
                if frame.carried_dyn_lens:
                    expected_len = self.bufs[next_id].len_dyn_idx
                    if cur._len_dyn_idx != expected_len:
                        raise _LoopCaptureFailed("dynamic length rotation mismatch in validated iteration")

    def reset_validation_step(self, frame: _LoopFrame) -> None:
        """Reset validation cursors for another iteration of a nested loop.

        Args:
            frame: Loop frame in validate mode.
        """
        if frame.validation is None:
            raise _LoopCaptureFailed("validation state missing")
        if frame.rotations and frame.frame_obj is not None:
            from .replay_array import TracedArray

            loc = frame.frame_obj.f_locals
            for name, (canon_id, next_id) in frame.rotations.items():
                cur = loc.get(name)
                if not isinstance(cur, TracedArray) or cur._buf_id != next_id:
                    raise _LoopCaptureFailed("buffer rotation mismatch in validated iteration")
                clen = self.bufs[canon_id].len_dyn_idx
                _set_frame_local(
                    frame.frame_obj, name,
                    TracedArray(cur._val, self, canon_id, len_dyn_idx=clen),
                )
        frame.validation.reset()

    def begin_nested_validation(self, start: int, count: int, count_dyn_idx: int = -1) -> _LoopFrame:
        """Consume a nested loop marker from the parent template and push a child validation frame.

        Args:
            start: First induction value.
            count: Number of iterations.
            count_dyn_idx: Dynamic input slot for trip count, or -1 for static count.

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
        if marker.get("opcode") == _replay.OP_SET_DYN_CONST and "_peeled_loop_id" in marker:
            if (marker.get("_peeled_start") != start
                    or marker.get("_peeled_count") != count
                    or marker.get("m") != start):
                raise _LoopCaptureFailed("nested peeled loop bounds changed between iterations")
            val.op_cursor += 1
            val.dyn_cursor += 1
            prev_alias = dict(val.scalar_alias)
            peel_map = marker.get("_peeled_scalar_map", {})
            val.scalar_alias = {**prev_alias, **peel_map}
            frame = _LoopFrame(
                dyn_idx=int(marker["dyn_idx"]),
                start=start,
                count=count,
                mode="validate",
                nested=True,
                peeled=True,
                peel_phase=True,
                validation=val,
                loop_id=int(marker["_peeled_loop_id"]),
                carried_scalars=dict(marker.get("_peeled_carried", {})),
                saved_scalar_alias=prev_alias,
            )
            self.loop_frames.append(frame)
            return frame
        if marker.get("_loop_role") != "begin":
            raise _LoopCaptureFailed("nested loop marker missing")
        if marker.get("n") != count or marker.get("m") != start:
            raise _LoopCaptureFailed("nested loop bounds changed between iterations")
        if int(marker.get("count_dyn_idx", -1)) != int(count_dyn_idx):
            raise _LoopCaptureFailed("nested loop dynamic count changed between iterations")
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
            count_dyn_idx=int(marker.get("count_dyn_idx", -1)),
            rotations=dict(marker.get("_rot_map", {})),
        )
        self.loop_frames.append(frame)
        return frame

    def advance_nested_peel_validation(self, frame: _LoopFrame) -> None:
        """Transition a nested peeled loop from prologue validation to steady-state body validation.

        Args:
            frame: Active nested loop frame in `peel_phase`.
        """
        if len(self.loop_frames) < 2 or self.loop_frames[-1] is not frame or not frame.peel_phase:
            raise _LoopCaptureFailed("nested peel validation state mismatch")
        parent = self.loop_frames[-2]
        pval = parent.validation
        template = parent.template
        if pval is None or template is None:
            raise _LoopCaptureFailed("parent validation state missing")
        pval.scalar_alias = dict(frame.saved_scalar_alias)
        idx = pval.op_cursor
        if idx >= len(template.ops):
            raise _LoopCaptureFailed("nested peeled body missing from parent template")
        marker = template.ops[idx]
        if (marker.get("_loop_role") != "begin"
                or int(marker.get("loop_id", -1)) != frame.loop_id
                or int(marker.get("m", -1)) != frame.start + 1
                or int(marker.get("n", -1)) != frame.count - 1):
            raise _LoopCaptureFailed("nested peeled loop header mismatch")
        span = pval.spans.get(idx)
        if span is None:
            raise _LoopCaptureFailed("nested peeled loop span missing")
        after_end, child = span
        pval.op_cursor = after_end
        pval.buf_cursor += len(child.buf_ids)
        pval.scalar_cursor += len(child.scalar_ids)
        pval.dyn_cursor += len(child.dyn_ids)
        frame.peel_phase = False
        frame.start += 1
        frame.count -= 1
        frame.template = child
        frame.validation = _ValidationState(child)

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
            from .replay_array import _TracedScalar
            loc = frame.frame_obj.f_locals
            for name, sid in frame.carried_scalars.items():
                if name in loc:
                    concrete = _unwrap_plain(loc[name])
                    _set_frame_local(frame.frame_obj, name, _TracedScalar(concrete, self, sid))
        if frame.rotations and frame.frame_obj is not None:
            from .replay_array import TracedArray
            loc = frame.frame_obj.f_locals
            for name, (canon_id, _next_id) in frame.rotations.items():
                if name in loc:
                    concrete = _unwrap_plain(loc[name])
                    clen = self.bufs[canon_id].len_dyn_idx
                    _set_frame_local(
                        frame.frame_obj, name,
                        TracedArray(concrete, self, canon_id, len_dyn_idx=clen),
                    )
        if frame.loop_local_rebound and frame.frame_obj is not None:
            from .replay_array import TracedArray
            loc = frame.frame_obj.f_locals
            for name, body_bid in frame.loop_local_rebound.items():
                if name in loc:
                    concrete = _unwrap_plain(loc[name])
                    _set_frame_local(frame.frame_obj, name, TracedArray(concrete, self, body_bid))
                if frame.count_dyn_idx >= 0:
                    self.rebound_after_dyn_loop.append((body_bid, frame.count_dyn_idx))
        frame.frame_obj = None
        if not wrap_loop or frame.template is None:
            return
        if frame.peeled:
            prologue_op = self.ops[frame.prologue_start]
            prologue_op["_peeled_loop_id"] = frame.loop_id
            prologue_op["_peeled_start"] = int(frame.start - 1)
            prologue_op["_peeled_count"] = int(frame.count + 1)
            prologue_op["_peeled_scalar_map"] = dict(frame.peel_scalar_map)
            prologue_op["_peeled_carried"] = dict(frame.carried_scalars)
        if frame.carried_dyn_lens:
            for canon_len, next_len in frame.carried_dyn_lens.items():
                self.ops.append({
                    "opcode": _replay.OP_COPY_DYN,
                    "out": int(canon_len),
                    "dyn_idx": int(next_len),
                })
        if frame.rotations:
            canon_list = [c for c, _n in frame.rotations.values()]
            next_list = [n for _c, n in frame.rotations.values()]
            if set(canon_list) == set(next_list):
                from_ids = tuple(next_list)
                to_ids = tuple(canon_list)
            else:
                # 2-cycle ping-pong swap pairs so OP_ROTATE remains a valid permutation.
                from_ids = tuple(next_list) + tuple(canon_list)
                to_ids = tuple(canon_list) + tuple(next_list)
            self.ops.append({
                "opcode": _replay.OP_ROTATE,
                "from_bufs": from_ids,
                "to_bufs": to_ids,
            })
        begin = {
            "opcode": _replay.OP_LOOP_BEGIN,
            "dyn_idx": int(frame.dyn_idx),
            "n": int(frame.count),
            "m": int(frame.start),
            "k": 0,
            "count_dyn_idx": int(frame.count_dyn_idx),
            "loop_id": frame.loop_id,
            "_loop_role": "begin",
            "_child_template": frame.template,
            "_rot_map": dict(frame.rotations),
        }
        end = {
            "opcode": _replay.OP_LOOP_END,
            "dyn_idx": int(frame.dyn_idx),
            "n": int(frame.count),
            "m": int(frame.start),
            "k": 0,
            "count_dyn_idx": int(frame.count_dyn_idx),
            "loop_id": frame.loop_id,
            "_loop_role": "end",
        }
        self.ops.insert(frame.op_start, begin)
        self.ops.append(end)

    def new_buf(self, kind: int, arr: np.ndarray, origin_obj: Any = None) -> int:
        """Allocate a buffer slot for an array.

        Args:
            kind: Buffer role (`BUF_INPUT` or `BUF_SCRATCH`).
            arr: Real NumPy array giving concrete shape and dtype.
            origin_obj: Optional original Python input object (`ndarray` or `LazyArray`).

        Returns:
            Newly allocated buffer ID.
        """
        if arr.ndim > MAX_DIMS or arr.size > MAX_TAPE_BASE_ELEMS:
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
            origin_obj=(arr if origin_obj is None else origin_obj) if kind == _replay.BUF_INPUT else None,
        ))
        if kind == _replay.BUF_INPUT:
            self.input_buf_ids.add(bid)
        return bid

    def new_dynamic_buf(self, typenum: int, capacity: int, len_dyn_idx: int,
                        kind: int | None = None) -> int:
        """Allocate a 1D C-contiguous buffer slot with a runtime active length `len_dyn_idx`.

        Args:
            typenum: NumPy type number (`_replay.NPY_*`).
            capacity: Static maximum element count.
            len_dyn_idx: Dynamic integer slot holding the active element count.
            kind: Buffer role (defaults to `BUF_SCRATCH`).

        Returns:
            Buffer slot ID in `self.bufs`.
        """
        from .replay_ir import _typenum_to_dtype

        if kind is None:
            kind = _replay.BUF_SCRATCH

        if capacity > MAX_TAPE_BASE_ELEMS:
            raise _TraceAbort(f"dynamic buffer capacity {capacity} out of replay limits")
        itemsize = int(_typenum_to_dtype(typenum).itemsize)
        shape = (int(capacity),)
        strides = (itemsize,)
        val = self._validate_state()
        if val is not None:
            if val.buf_cursor >= len(val.template.buf_ids):
                raise _LoopCaptureFailed("extra dynamic buffer allocation in loop iteration")
            bid = val.template.buf_ids[val.buf_cursor]
            info = self.bufs[bid]
            if (info.kind != kind or info.typenum != typenum or info.shape != shape
                    or info.strides != strides or info.len_dyn_idx != int(len_dyn_idx)):
                raise _LoopCaptureFailed("dynamic buffer spec changed between loop iterations")
            val.buf_cursor += 1
            return bid
        bid = len(self.bufs)
        self.bufs.append(_BufInfo(
            kind=kind,
            typenum=int(typenum),
            shape=shape,
            strides=strides,
            contiguous=True,
            len_dyn_idx=int(len_dyn_idx),
        ))
        return bid

    def new_input(self, arr: np.ndarray, origin_obj: Any = None) -> tuple[int, np.ndarray]:
        """Allocate a BUF_INPUT root and return its private tracing copy.

        Args:
            arr: The caller's or global array to read and potentially mutate.
            origin_obj: Original Python argument (`ndarray` or `LazyArray` leaf).

        Returns:
            `(buf_id, shadow)` where `shadow` has the same shape, strides and
            values as `arr` and is the array tracing writes modify.
        """
        bid = self.new_buf(_replay.BUF_INPUT, arr, origin_obj=origin_obj)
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
        if view.ndim > MAX_DIMS or view.size > MAX_TAPE_BASE_ELEMS:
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
            if val.scalar_alias:
                sid = val.scalar_alias.get(sid, sid)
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
        if root in self.lazy_inputs and root not in self.mutable_lazy_inputs:
            raise _TraceAbort("in-place mutation of lazy input unsupported")
        if root in self.input_buf_ids:
            if not info.contiguous:
                for dim, stride in zip(info.shape, info.strides):
                    if stride == 0 and dim > 1:
                        raise _TraceAbort("in-place mutation of broadcast zero-stride input unsupported")
                if info.shape and info.strides:
                    from .replay_ir import _typenum_to_dtype
                    itemsize = _typenum_to_dtype(info.typenum).itemsize
                    min_off = 0
                    max_off = 0
                    for dim, stride in zip(info.shape, info.strides):
                        if dim <= 1:
                            continue
                        ext = (dim - 1) * stride
                        if ext < 0:
                            min_off += ext
                        else:
                            max_off += ext
                    span = max_off - min_off + itemsize
                    if span > MAX_SHADOW_SPAN_BYTES:
                        raise _TraceAbort("strided input shadow span exceeds limit")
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
        self.mutation_epoch += 1


# Cache of `(code, lasti) -> bool` for verified `if not len(x): break` guards.
_BREAK_IF_ZERO_CACHE: weakref.WeakKeyDictionary[types.CodeType, dict[int, bool]] = weakref.WeakKeyDictionary()


def _is_break_if_zero_site(code: types.CodeType, lasti: int) -> bool:
    """Return True when the caller bytecode at `lasti` is `if not len(x): break` on the enclosing loop.

    Checks that the false branch of the conditional jump immediately following
    the `len(x)` call targets the enclosing `FOR_ITER`'s exit (`END_FOR` or the
    instruction immediately after `END_FOR`, skipping only `POP_TOP` cleanup).

    Args:
        code: Caller Python code object.
        lasti: Byte offset of the `CALL` instruction invoking `len(x)`.

    Returns:
        True when the branch is proven to be an early `break` of the innermost `for` loop.
    """
    per_code = _BREAK_IF_ZERO_CACHE.get(code)
    if per_code is not None and lasti in per_code:
        return per_code[lasti]
    instrs = list(dis.get_instructions(code))
    pos_by_off = {ins.offset: idx for idx, ins in enumerate(instrs)}
    call_idx = pos_by_off.get(lasti)
    ok = False
    if call_idx is not None:
        # Locate the innermost FOR_ITER whose jump target encloses `lasti`.
        enclosing_for: tuple[int, int] | None = None
        for fi in range(call_idx - 1, -1, -1):
            ins = instrs[fi]
            if ins.opname == "FOR_ITER" and isinstance(ins.argval, int) and ins.argval > lasti:
                enclosing_for = (ins.offset, ins.argval)
                break
        if enclosing_for is not None:
            _for_start, for_end_off = enclosing_for
            end_for_idx = pos_by_off.get(for_end_off)
            if end_for_idx is not None:
                # Allowed break landing offsets: END_FOR, after END_FOR, or after END_FOR + POP_TOP/POP_ITER.
                allowed_targets = {for_end_off}
                cur_idx = end_for_idx
                while cur_idx < len(instrs) and instrs[cur_idx].opname in ("END_FOR", "POP_TOP", "POP_ITER"):
                    allowed_targets.add(instrs[cur_idx].offset)
                    cur_idx += 1
                if cur_idx < len(instrs):
                    allowed_targets.add(instrs[cur_idx].offset)
                # Python 3.12 invokes `__bool__` inside POP_JUMP_IF_*, while 3.13/3.14 invoke it inside TO_BOOL.
                if instrs[call_idx].opname in ("POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE", "TO_BOOL", "UNARY_NOT"):
                    j_idx = call_idx
                else:
                    j_idx = call_idx + 1
                while j_idx < len(instrs) and instrs[j_idx].opname in ("TO_BOOL", "UNARY_NOT"):
                    j_idx += 1
                if j_idx < len(instrs):
                    jump = instrs[j_idx]
                    if jump.opname in ("POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE"):
                        def _return_sig(start: int) -> tuple[tuple[str, Any], ...]:
                            """Return a normalized signature if `start` immediately returns a local/const."""
                            sig: list[tuple[str, Any]] = []
                            idx = start
                            while idx < len(instrs) and len(sig) < 8:
                                ins = instrs[idx]
                                if ins.opname in ("END_FOR", "POP_TOP", "POP_ITER", "NOT_TAKEN", "CACHE"):
                                    idx += 1
                                    continue
                                if ins.opname == "RETURN_CONST":
                                    sig.append(("RETURN_CONST", ins.argval))
                                    return tuple(sig)
                                if ins.opname == "RETURN_VALUE":
                                    sig.append(("RETURN_VALUE", None))
                                    return tuple(sig)
                                if ins.opname in (
                                    "LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK",
                                    "LOAD_CONST", "LOAD_DEREF",
                                ):
                                    sig.append(("LOAD", ins.opname, ins.argval))
                                    idx += 1
                                    continue
                                return ()
                            return ()

                        target_off = jump.argval
                        # For `if not len(x): break`, CPython emits POP_JUMP_IF_TRUE (skip break)
                        # followed immediately by the break sequence (optional NOT_TAKEN, POP_TOP,
                        # JUMP_FORWARD -> exit). CPython 3.13+ may thread `break` directly to the
                        # post-loop `return`.
                        if jump.opname == "POP_JUMP_IF_TRUE":
                            b_idx = j_idx + 1
                            while b_idx < len(instrs) and instrs[b_idx].opname in ("NOT_TAKEN", "POP_TOP"):
                                b_idx += 1
                            if b_idx < len(instrs) and instrs[b_idx].opname in ("JUMP_FORWARD", "JUMP_ABSOLUTE"):
                                if instrs[b_idx].argval in allowed_targets:
                                    ok = True
                            elif b_idx < len(instrs):
                                br_sig = _return_sig(b_idx)
                                if br_sig and br_sig == _return_sig(end_for_idx):
                                    ok = True
                        elif jump.opname == "POP_JUMP_IF_FALSE":
                            if target_off in allowed_targets:
                                ok = True
                            elif target_off in pos_by_off:
                                br_sig = _return_sig(pos_by_off[target_off])
                                if br_sig and br_sig == _return_sig(end_for_idx):
                                    ok = True
    if per_code is None:
        per_code = {}
        _BREAK_IF_ZERO_CACHE[code] = per_code
    per_code[lasti] = ok
    return ok


class _TracedLen(int):
    """Concrete Python int holding a dynamic buffer's active length `dyn_idx`."""

    def __new__(cls, val: int, tracer: _Tracer, dyn_idx: int) -> _TracedLen:
        """Create a tagged length value for a dynamic-length `TracedArray`.

        Args:
            val: Concrete active element count.
            tracer: Active trace recorder.
            dyn_idx: Dynamic integer slot storing the active count.

        Returns:
            A `_TracedLen` instance behaving as an `int`.
        """
        obj = super().__new__(cls, int(val))
        obj._tracer = tracer
        obj._dyn_idx = int(dyn_idx)
        return obj

    def __bool__(self) -> bool:
        """Allow `if not len(x): break` inside a captured counted loop."""
        tracer = self._tracer
        if tracer.current_mode() == "plain":
            return bool(int.__int__(self))
        if int.__int__(self) == 0:
            raise _LoopCaptureFailed("dynamic length was zero during tracing")
        if not tracer.loop_frames:
            raise _TraceAbort("branch on dynamic length outside captured loop")
        frame = tracer.loop_frames[-1]
        if frame.mode not in ("record", "validate"):
            raise _LoopCaptureFailed("branch on dynamic length in unsupported loop mode")
        try:
            caller = sys._getframe(1)
        except ValueError as exc:
            raise _LoopCaptureFailed("could not inspect caller frame for break guard") from exc
        if not _is_break_if_zero_site(caller.f_code, caller.f_lasti):
            raise _LoopCaptureFailed("branch on dynamic length is not a simple loop break")
        tracer.emit({
            "opcode": _replay.OP_LOOP_BREAK_IF_ZERO,
            "dyn_idx": int(self._dyn_idx),
            "loop_id": frame.loop_id,
        })
        return True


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
        """Add an integer constant or another traced affine index expression."""
        if isinstance(other, _TracedInt):
            if self._tracer.current_mode() == "plain":
                return self._concrete() + other._concrete()
            if self._tracer is not other._tracer:
                self._capture_fail("mismatched tracers in dynamic index sum")
            res = _TracedInt(
                self._concrete() + other._concrete(),
                self._tracer,
                np_scalar=False,
                const=self._const + other._const,
                terms=self._terms + other._terms,
            )
            if len(res._terms) > MAX_DIM_TERMS:
                self._capture_fail("dynamic index exceeds MAX_DIM_TERMS")
            return res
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
        """Subtract an integer constant or another traced affine index expression."""
        if isinstance(other, _TracedInt):
            if self._tracer.current_mode() == "plain":
                return self._concrete() - other._concrete()
            if self._tracer is not other._tracer:
                self._capture_fail("mismatched tracers in dynamic index difference")
            neg_terms = tuple((slot, -coeff) for slot, coeff in other._terms)
            res = _TracedInt(
                self._concrete() - other._concrete(),
                self._tracer,
                np_scalar=False,
                const=self._const - other._const,
                terms=self._terms + neg_terms,
            )
            if len(res._terms) > MAX_DIM_TERMS:
                self._capture_fail("dynamic index exceeds MAX_DIM_TERMS")
            return res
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
        self._count_arg: _CountInt | None = None
        if any(isinstance(a, _TracedInt) for a in args):
            if tracer.current_mode() == "plain":
                pass
            else:
                raise _LoopCaptureFailed("loop bound depends on a loop index")
        if len(args) == 1 and isinstance(args[0], _CountInt):
            ci = args[0]
            if not ci._used_outside_range:
                self._count_arg = ci
                ci._used_as_range_count = True
        elif len(args) == 2 and type(args[0]) is int and not isinstance(args[0], _CountInt) and args[0] == 0 and isinstance(args[1], _CountInt):
            ci = args[1]
            if not ci._used_outside_range:
                self._count_arg = ci
                ci._used_as_range_count = True
        else:
            for a in args:
                if isinstance(a, _CountInt):
                    a._used_outside_range = True
        plain_args = [
            int.__int__(a) if isinstance(a, _CountInt) else (_unwrap_plain(a) if isinstance(a, _TracedInt) else a)
            for a in args
        ]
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
            if frame.peel_phase:
                if len(self._tracer.loop_frames) >= 2:
                    parent = self._tracer.loop_frames[-2]
                    if parent.validation is not None:
                        parent.validation.scalar_alias = dict(frame.saved_scalar_alias)
                raise _LoopCaptureFailed("nested peeled loop ended during prologue")
            self._tracer.finish_validation_step(frame)
            self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        else:
            self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        self._frame = None

    def _classify_array_changes(
        self,
        frame: _LoopFrame,
        before: dict[str, Any],
        after0: dict[str, Any],
        changed: set[str],
    ) -> tuple[bool, dict[str, tuple[int, int]], dict[str, int]]:
        """Classify changed `TracedArray` locals as loop-local rebinding or cyclic rotation.

        Args:
            frame: Active loop frame after iteration 0.
            before: Locals snapshot before iteration 0.
            after0: Locals snapshot after iteration 0.
            changed: Names reported by `_carried_changes`.

        Returns:
            `(ok, rotations, loop_local_rebound)` where `ok` is False when any
            changed array local is neither loop-local rebound nor a valid rotation.
        """
        from .replay_array import TracedArray

        tracer = self._tracer
        array_changed = [
            name for name in sorted(changed)
            if isinstance(after0.get(name), TracedArray)
        ]
        if not array_changed:
            return True, {}, {}

        body_read_roots: set[int] = set()
        for op in tracer.ops[frame.op_start:]:
            reads, _ = _op_reads_writes(op)
            for bid in reads:
                if 0 <= bid < len(tracer.bufs):
                    body_read_roots.add(_root_of(tracer.bufs, bid))

        rebound: dict[str, int] = {}
        rot_candidates: list[tuple[str, TracedArray, TracedArray]] = []
        for name in array_changed:
            b = before.get(name)
            a = after0[name]
            if (isinstance(a, TracedArray) and not a._view and not a._transposed
                    and a._buf_id >= frame.buf_start
                    and tracer.bufs[a._buf_id].kind == _replay.BUF_SCRATCH):
                b_read = False
                if isinstance(b, TracedArray) and 0 <= b._buf_id < len(tracer.bufs):
                    b_read = _root_of(tracer.bufs, b._buf_id) in body_read_roots
                if not b_read:
                    rebound[name] = a._buf_id
                    continue
            if isinstance(b, TracedArray) and isinstance(a, TracedArray):
                rot_candidates.append((name, b, a))
            else:
                return False, {}, {}

        rotations: dict[str, tuple[int, int]] = {}
        if rot_candidates:
            before_ids: list[int] = []
            after_ids: list[int] = []
            rot_names = {name for name, _, _ in rot_candidates}
            ref_info: _BufInfo | None = None
            for _name, b, a in rot_candidates:
                if (b._view or b._transposed or a._view or a._transposed
                        or b._buf_id >= frame.buf_start or a._buf_id >= frame.buf_start):
                    return False, {}, {}
                bi = tracer.bufs[b._buf_id]
                ai = tracer.bufs[a._buf_id]
                if bi.kind != _replay.BUF_SCRATCH or ai.kind != _replay.BUF_SCRATCH:
                    return False, {}, {}
                if not bi.contiguous or not ai.contiguous:
                    return False, {}, {}
                if ref_info is None:
                    ref_info = bi
                elif (bi.typenum != ref_info.typenum or bi.shape != ref_info.shape
                      or bi.strides != ref_info.strides):
                    return False, {}, {}
                if (ai.typenum != ref_info.typenum or ai.shape != ref_info.shape
                        or ai.strides != ref_info.strides):
                    return False, {}, {}
                before_ids.append(b._buf_id)
                after_ids.append(a._buf_id)
            if len(set(before_ids)) != len(before_ids) or set(before_ids) != set(after_ids):
                return False, {}, {}
            rot_set = set(before_ids)
            for other_name, other_val in before.items():
                if other_name in rot_names or other_name.startswith("."):
                    continue
                if isinstance(other_val, TracedArray) and 0 <= other_val._buf_id < len(tracer.bufs):
                    if _root_of(tracer.bufs, other_val._buf_id) in rot_set:
                        return False, {}, {}
            for name, b, a in rot_candidates:
                rotations[name] = (b._buf_id, a._buf_id)
        return True, rotations, rebound

    def __next__(self) -> int:
        """Return the next induction value, advancing loop capture states."""
        if not self._capture:
            return next(self._plain_iter)
        tracer = self._tracer
        if self._index >= self._count:
            self._finish_loop()
            raise StopIteration
        idx = self._index
        count_dyn_idx = (
            self._count_arg._dyn_idx
            if (self._count_arg is not None and not self._count_arg._used_outside_range)
            else -1
        )
        if idx == 0:
            if tracer.current_mode() == "validate":
                frame = tracer.begin_nested_validation(self._start, self._count, count_dyn_idx)
            elif tracer.current_mode() == "record":
                frame = tracer.begin_record_loop(self._start, self._count, count_dyn_idx)
            else:
                raise _LoopCaptureFailed("loop started in unexpected mode")
            self._frame = frame
            if frame.mode == "record" or frame.carried_scalars or frame.rotations:
                try:
                    frame.frame_obj = sys._getframe(1)
                    if frame.mode == "record":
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
                changed = _carried_changes(frame.locals_before, after0) if frame.locals_before is not None else set()
                if changed:
                    from .replay_array import TracedArray, _TracedScalar

                    scalar_changed = any(
                        isinstance(after0.get(name), _TracedScalar) for name in changed
                    )
                    arr_ok, rotations, rebound = self._classify_array_changes(
                        frame, frame.locals_before or {}, after0, changed,
                    )
                    if not arr_ok or (scalar_changed and (rotations or rebound)):
                        tracer.prepare_peel(frame, after0)
                        self._index = 2
                        return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
                    if scalar_changed:
                        tracer.prepare_peel(frame, after0)
                        self._index = 2
                        return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
                    frame.rotations = rotations
                    frame.loop_local_rebound = rebound
                    if rotations and frame.frame_obj is not None:
                        for name, (canon_id, _next_id) in rotations.items():
                            _set_frame_local(
                                frame.frame_obj,
                                name,
                                TracedArray(after0[name]._val, tracer, canon_id),
                            )
                    if rebound and frame.frame_obj is not None:
                        for name, body_bid in rebound.items():
                            _set_frame_local(
                                frame.frame_obj,
                                name,
                                TracedArray(after0[name]._val, tracer, body_bid),
                            )
                tracer.finish_record_step(frame)
                tracer.start_validation_step(frame)
                self._index = 2
                return _TracedInt(self._start + 1, tracer, frame.dyn_idx)
            if frame.mode == "validate":
                if frame.peel_phase:
                    tracer.advance_nested_peel_validation(frame)
                else:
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

