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

from .replay_admission import VALUE_METHODS, FailClosed, code_facts
from .replay_ir import (
    MAX_DIM_TERMS,
    MAX_DIMS,
    MAX_SHADOW_SPAN_BYTES,
    MAX_TAPE_BASE_ELEMS,
    MAX_TAPE_OPS,
    _BufInfo,
    _LoopCaptureFailed,
    _LoopFrame,
    _LoopTemplate,
    _TraceAbort,
    _ValidationState,
    _dtype_to_typenum,
    _op_reads_writes,
    _op_writes_scalar,
    _replay,
    _rewrite_scalar_ids,
    _root_of,
    _same_op,
    _set_frame_locals,
    _shadow_array,
    _typenum_to_dtype,
)
from .replay_state import LoopState, check_same_state, retire_locals


log = logging.getLogger(__name__)


def _plain_call(name: str, real: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Apply a special method to real values, as Python would.

    Args:
        name: The special method, such as `__radd__`.
        real: The value it is called on.
        args: Its other arguments, already real values.
        kwargs: Its keyword arguments, already real values.

    Returns:
        The result of the operator, with the operands swapped for a reflected method.
    """
    bare = name.strip("_")
    if name in BINARY_OPERATORS:
        return BINARY_OPERATORS[name](real, *args)
    if bare.startswith("r") and f"__{bare[1:]}__" in BINARY_OPERATORS and args:
        return BINARY_OPERATORS[f"__{bare[1:]}__"](args[0], real)
    return getattr(real, name)(*args, **kwargs)


# Python's binary operators and comparisons by special method.
BINARY_OPERATORS: dict[str, Any] = {
    f"__{name}__": getattr(operator, f"__{name}__")
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "lshift", "rshift", "and", "or", "xor",
                 "matmul", "iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow", "ilshift",
                 "irshift", "iand", "ior", "ixor", "imatmul", "lt", "le", "gt", "ge", "eq", "ne")
} | {"__pow__": pow, "__divmod__": divmod}


def _refuse_unless_plain(name: str) -> Any:
    """Make a special method that works on real values only.

    Args:
        name: The special method it stands for.

    Returns:
        A function that applies the operation while a loop runs its remaining
        iterations on real values, and stops the trace otherwise.
    """
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Apply the operation to real values, or stop the trace."""
        if self._tracer.current_mode() != "plain":
            raise _TraceAbort(f"{name} on {type(self).__name__}")
        return _plain_call(name, self._val, tuple(_unwrap_plain(a) for a in args),
                           {key: _unwrap_plain(value) for key, value in kwargs.items()})

    method.__name__ = name
    return method


class RecordedValue(FailClosed):
    """Base of the recording objects that stand for a number or an array.

    A subclass sets `_val`, the real value in the traced call, and `_tracer`,
    and defines the operations it can record. Every other operation stops the
    trace. A subclass that can stay in a variable from one iteration of a loop
    to the next defines `_state`, which names the slot it stands for.
    """

    def __getattr__(self, name: str) -> Any:
        """Read an attribute of the real value, or stop the trace.

        Args:
            name: An attribute that the class does not record.

        Returns:
            The real value's attribute while a loop runs on real values.
        """
        if not name.startswith("_") and self._tracer.current_mode() == "plain":
            return getattr(self._val, name)
        raise _TraceAbort(f"unsupported attribute {name} of {type(self).__name__}")


for _name in VALUE_METHODS:
    setattr(RecordedValue, _name, _refuse_unless_plain(_name))


def _use_binary_operator(self: Any, other: Any) -> Any:
    """Let Python compute `x op= y` as `x = x op y`, as it does for a number.

    Args:
        self: The recording object of a number.
        other: The right operand.
    """
    return NotImplemented


class RecordedNumber(RecordedValue):
    """Base of the recording objects that stand for a number, which no operation can change."""


for _name in VALUE_METHODS:
    if _name.startswith("__i") and "__" + _name[3:] in VALUE_METHODS:
        setattr(RecordedNumber, _name, _use_binary_operator)


class _TripCount(FailClosed):
    """An `int` argument that is used only as the number of iterations of loops over `range`."""

    def __init__(self, value: int, arg_idx: int, spec_idx: int, dyn_idx: int) -> None:
        """Initialise a trip count.

        Args:
            value: The number in the traced call.
            arg_idx: Position of the argument.
            spec_idx: Index of its guard in `tracer.inputs`.
            dyn_idx: Dynamic integer slot that holds it on replay.
        """
        self.value = value
        self.arg_idx = arg_idx
        self.spec_idx = spec_idx
        self.dyn_idx = dyn_idx
        # Loops on the tape that read their number of iterations from the slot.
        self.loop_ids: set[int] = set()
        # True when some use of the argument put its value on the tape.
        self.fixed = False
        # Smallest value for which the tape is right. With no iteration a name that only the loop binds is
        # unbound, and one that it binds again keeps its old value.
        self.min_val = 1


def _unwrap_plain(value: Any) -> Any:
    """Unwrap tracing wrappers to plain NumPy/Python values for plain loop iterations.

    Args:
        value: A value or container possibly holding tracing wrappers.

    Returns:
        The underlying concrete value(s).
    """
    if isinstance(value, RecordedValue):
        return value._val
    if type(value) is tuple:
        return tuple(_unwrap_plain(v) for v in value)
    if type(value) is list:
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
    from .replay_array import TracedArray, _TracedFloat, _TracedScalar

    scalars = (_TracedScalar, _TracedFloat)
    changed: set[str] = set()
    for name, a in after.items():
        if name.startswith(".") or name not in before:
            continue
        b = before[name]
        if isinstance(b, scalars) and isinstance(a, scalars):
            if type(b) is not type(a) or b._scalar_id != a._scalar_id:
                changed.add(name)
        elif isinstance(b, TracedArray) and isinstance(a, TracedArray):
            if b._buf_id != a._buf_id:
                changed.add(name)
        elif not isinstance(b, (TracedArray, *scalars, _TracedInt)) and isinstance(a, (TracedArray, *scalars)):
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
    # Arguments that are a NaN, by identity, each with the description of its guard.
    nan_inputs: dict[int, tuple[Any, list[dict[str, Any]]]] = field(default_factory=dict)
    # Selections `x[mask]` that no operation of the tape has made.
    masked_slices: list[Any] = field(default_factory=list)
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
    # Integer arguments that are used only as trip counts.
    trip_counts: list[_TripCount] = field(default_factory=list)
    # Number of writes to each root buffer so far, to see whether one changed since it was read.
    root_writes: dict[int, int] = field(default_factory=dict)
    # Root buffers of arrays that got another shape in place. Such an array still owns its data, while the
    # tape has a view of it, so neither can be returned.
    reshaped_roots: set[int] = field(default_factory=set)
    # Value that each loop index had last in the traced call, by its slot.
    index_values: dict[int, int] = field(default_factory=dict)
    # Monotonic counter bumped on every in-place mutation so mask-slice shortcuts stay valid.
    mutation_epoch: int = 0

    def current_mode(self) -> str:
        """Return the execution mode of the innermost active loop, or `record`."""
        return self.loop_frames[-1].mode if self.loop_frames else "record"

    def writes_to(self, buf_id: int) -> int:
        """Count the writes to the memory behind a buffer.

        Args:
            buf_id: A buffer or view slot.

        Returns:
            Number of recorded writes to its root so far.
        """
        return self.root_writes.get(self.root_buf(buf_id), 0)

    def _validate_state(self) -> _ValidationState | None:
        """Return the active validation cursors, if tracing is validating a loop iteration.

        Raises:
            _LoopCaptureFailed: While the loop runs on real values, where nothing may be recorded.
        """
        if self.loop_frames and self.loop_frames[-1].mode == "plain":
            raise _LoopCaptureFailed("a recording object was used in an iteration on real values")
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
            own_bufs=(len(self.bufs), None),
            own_scalars=(self.n_scalars, None),
            own_dyns=(len(self.dyn_bounds), None),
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
        from .replay_array import TracedArray, _TracedFloat, _TracedScalar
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
            if isinstance(b, (_TracedScalar, _TracedFloat)) and type(a) is type(b):
                if b._scalar_id != a._scalar_id:
                    if mapping.setdefault(b._scalar_id, a._scalar_id) != a._scalar_id:
                        raise _LoopCaptureFailed("one running scalar continues as two")
                    frame.carried_scalars[name] = a._scalar_id
            elif isinstance(b, TracedArray) and isinstance(a, TracedArray) and b._buf_id != a._buf_id:
                if (not a._view and not a._transposed
                        and a._buf_id >= frame.buf_start
                        and self.bufs[a._buf_id].kind == _replay.BUF_SCRATCH
                        and 0 <= b._buf_id < len(self.bufs)
                        and _root_of(self.bufs, b._buf_id) not in body_read_roots):
                    continue
                arr_rot_candidates.append((name, b, a))
        self._check_running_scalars(frame, mapping)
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
            updates = {}
            for (name, b, a), bl, _al in zip(arr_rot_candidates, canon_lens, next_lens):
                frame.rotations[name] = (b._buf_id, a._buf_id)
                updates[name] = TracedArray(a._val, self, b._buf_id, len_dyn_idx=bl)
            _set_frame_locals(frame.frame_obj, updates)
        _rewrite_scalar_ids(self.ops[frame.prologue_start:], mapping)
        frame.peel_scalar_map = dict(mapping)
        frame.start += 1
        frame.count -= 1
        frame.count_dyn_idx = -1

    def _check_running_scalars(self, frame: _LoopFrame, mapping: dict[int, int]) -> None:
        """Check that each running scalar can keep one slot for its old and its new value.

        Args:
            frame: The peeled loop, whose template iteration has just been recorded.
            mapping: Slot of the old value to slot of the new value.

        Raises:
            _LoopCaptureFailed: When an old value is still needed after the new one is written.
        """
        if len(set(mapping.values())) != len(mapping):
            raise _LoopCaptureFailed("two running scalars continue as one")
        if any(old >= frame.scalar_start or new < frame.scalar_start for old, new in mapping.items()):
            raise _LoopCaptureFailed("a running scalar takes the value of another")
        if frame.state_after.scalar_ids & mapping.keys():
            raise _LoopCaptureFailed("the old value of a running scalar is kept")
        body = self.ops[frame.op_start:]
        spans: list[tuple[int, int]] = []
        begins: dict[int, int] = {}
        for pos, op in enumerate(body):
            if op.get("_loop_role") == "begin":
                begins[op["loop_id"]] = pos
            elif op.get("_loop_role") == "end":
                spans.append((begins[op["loop_id"]], pos))
        for old, new in mapping.items():
            reads = [pos for pos, op in enumerate(body)
                     if old in (op.get("in_scalar0"), op.get("in_scalar1"), op.get("in_scalar2"))]
            writes = [pos for pos, op in enumerate(body) if _op_writes_scalar(op) and op.get("out") == new]
            if not reads or not writes:
                continue
            if max(reads) > min(writes):
                raise _LoopCaptureFailed("the old value of a running scalar is read after the new one is written")
            # An inner loop repeats its reads after its writes.
            if any(first < read < last and first < write < last
                   for first, last in spans for read in reads for write in writes):
                raise _LoopCaptureFailed("an inner loop reads the old value of a running scalar")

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

            loc = dict(frame.frame_obj.f_locals)
            updates = {}
            for name, (canon_id, next_id) in frame.rotations.items():
                cur = loc.get(name)
                if not isinstance(cur, TracedArray) or cur._buf_id != next_id:
                    raise _LoopCaptureFailed("buffer rotation mismatch in validated iteration")
                clen = self.bufs[canon_id].len_dyn_idx
                updates[name] = TracedArray(cur._val, self, canon_id, len_dyn_idx=clen)
            _set_frame_locals(frame.frame_obj, updates)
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
            own = self._own_slots(val)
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
                own_bufs=own[0],
                own_scalars=own[1],
                own_dyns=own[2],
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
        val.dyn_cursor += 1
        own = self._own_slots(val, child)
        val.buf_cursor += len(child.buf_ids)
        val.scalar_cursor += len(child.scalar_ids)
        val.dyn_cursor += len(child.dyn_ids)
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
            own_bufs=own[0],
            own_scalars=own[1],
            own_dyns=own[2],
        )
        self.loop_frames.append(frame)
        return frame

    @staticmethod
    def _own_slots(val: _ValidationState, child: _LoopTemplate | None = None) -> tuple[Any, Any, Any]:
        """Find the slots that an inner loop allocates, from where the outer validation stands.

        Args:
            val: Cursors of the outer loop, at the start of the inner one.
            child: Template of the inner loop, or None for a peeled one, whose
                end is not known yet.

        Returns:
            Spans of its buffer, scalar and dynamic integer slots.
        """
        spans = []
        for ids, cursor, length in (
            (val.template.buf_ids, val.buf_cursor, child and len(child.buf_ids)),
            (val.template.scalar_ids, val.scalar_cursor, child and len(child.scalar_ids)),
            (val.template.dyn_ids, val.dyn_cursor, child and len(child.dyn_ids)),
        ):
            # With no slot left in the outer body's list, the inner loop makes none.
            first = ids[cursor] if cursor < len(ids) else sys.maxsize
            spans.append((first, None if length is None else first + length))
        return spans[0], spans[1], spans[2]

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
        self._restore_after_loop(frame)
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

    def _restore_after_loop(self, frame: _LoopFrame) -> None:
        """Give the variables of a finished loop their recorded form back.

        Args:
            frame: The finished loop, already off the stack.
        """
        from .replay_array import TracedArray
        from .replay_state import restore_locals

        broke = frame.template is not None and any(
            op.get("opcode") == _replay.OP_LOOP_BREAK_IF_ZERO for op in frame.template.ops
        )
        loc = dict(frame.frame_obj.f_locals)
        updates: dict[str, Any] = {}
        if not broke:
            for name, sid in frame.carried_scalars.items():
                kind = type(frame.state_after.values[name])
                updates[name] = kind(_unwrap_plain(loc[name]), self, sid)
            for name, (canon_id, _next_id) in frame.rotations.items():
                clen = self.bufs[canon_id].len_dyn_idx
                updates[name] = TracedArray(_unwrap_plain(loc[name]), self, canon_id, len_dyn_idx=clen)
        restore_locals(frame, self, set(updates), broke)
        _set_frame_locals(frame.frame_obj, updates)
        if frame.trip is not None:
            if frame.count_dyn_idx < 0:
                frame.trip.fixed = True
            else:
                frame.trip.loop_ids.add(frame.loop_id)

    def keep_nan(self, value: Any) -> None:
        """Make sure that every call of the tape has the same NaN object as the traced call.

        A NaN is equal to nothing, itself included, but a container finds it by its identity.

        Args:
            value: A NaN that the function returns, or may put into a container.

        Raises:
            _TraceAbort: When the function made the NaN itself, so that each call has another one.
        """
        if id(value) in self.nan_inputs:
            for spec in self.nan_inputs[id(value)][1]:
                spec["same_object"] = value
        elif value is not np.nan and not any(value is known for known in self.f_globals.values()):
            raise _TraceAbort("returning a NaN that is neither an argument nor a global")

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
            # The strides of two arrays in C order differ only for axes of length one, where NumPy's stride
            # may have been noted after the slot was made.
            same_layout = info.strides == strides or (info.contiguous and bool(arr.flags.c_contiguous))
            if info.kind != kind or info.typenum != typenum or info.shape != shape or not same_layout:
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
        if self.bufs[parent].len_dyn_idx >= 0:
            raise _TraceAbort("view of an array whose length depends on the data")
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
        self._check_lengths(op)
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

    def _check_lengths(self, op: dict[str, Any]) -> None:
        """Check that an operation can take arrays whose length depends on the data.

        Args:
            op: The instruction about to be recorded.

        Raises:
            _TraceAbort: When the engine would use the length of the traced call,
                or when the operands have lengths that may differ.
        """
        reads, written = _op_reads_writes(op)
        bufs = set(reads) | ({written} if written is not None else set())
        lengths = {self.bufs[b].len_dyn_idx for b in bufs if 0 <= b < len(self.bufs)}
        if lengths <= {-1}:
            return
        oc = op["opcode"]
        if oc in (_replay.OP_UFUNC_UNARY, _replay.OP_UFUNC_BINARY, _replay.OP_CAST):
            if len(lengths) > 1:
                raise _TraceAbort("arrays whose lengths may differ")
        elif oc == _replay.OP_REDUCE:
            if not int(op.get("k", 0)) & _replay.RED_FLAG_SCALAR_OUT:
                raise _TraceAbort("reduction of a selection into an array")
        elif oc not in (_replay.OP_BM_COMPRESS, _replay.OP_BM_MASKFILL, _replay.OP_SCATTER_2D, _replay.OP_BM_NONZERO):
            raise _TraceAbort("operation on an array whose length depends on the data")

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
            if _overlaps_itself(info.shape, info.strides, _typenum_to_dtype(info.typenum).itemsize):
                # NumPy computes all elements before it stores the first. The engine would read what it has written.
                raise _TraceAbort("in-place mutation of an array whose elements share memory")
            if not info.contiguous:
                for dim, stride in zip(info.shape, info.strides):
                    if stride == 0 and dim > 1:
                        raise _TraceAbort("in-place mutation of broadcast zero-stride input unsupported")
                if info.shape and info.strides:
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
        self.root_writes[root] = self.root_writes.get(root, 0) + 1
        self.mutation_epoch += 1


def _overlaps_itself(shape: tuple[int, ...], strides: tuple[int, ...], itemsize: int) -> bool:
    """Say whether two elements of an array may share memory, as those of a sliding window do.

    Args:
        shape: Length of each axis.
        strides: Bytes from one element to the next along each axis.
        itemsize: Bytes of one element.

    Returns:
        False when each axis steps over all that the axes with smaller steps cover. True may be wrong for an
        array with an unusual pattern of gaps.
    """
    extent = itemsize
    for stride, dim in sorted((abs(stride), dim) for stride, dim in zip(strides, shape) if dim > 1):
        if stride < extent:
            return True
        extent += (dim - 1) * stride
    return False


# A loop whose first iteration is kept as a prologue needs a template and one more iteration to compare.
MIN_PEELED_ITERATIONS = 3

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


class _TracedInt(RecordedNumber):
    """An integer that depends on a loop index or on the data, as an affine expression over dynamic slots."""

    def __init__(self, val: int, tracer: _Tracer, dyn_idx: int | None = None,
                 np_scalar: bool = False, const: int = 0,
                 terms: tuple[tuple[int, int], ...] | None = None) -> None:
        """Create a traced integer.

        Args:
            val: The integer in the traced call.
            tracer: Active trace recorder.
            dyn_idx: A single dynamic slot (coefficient 1, constant 0).
            np_scalar: True when the program sees a NumPy `int64` and not an `int`.
            const: Constant part of the expression.
            terms: Affine terms as `(dyn_idx, coefficient)` pairs.
        """
        if terms is None:
            terms = ((dyn_idx, 1),) if dyn_idx is not None else ()
        merged: dict[int, int] = {}
        for slot, coeff in terms:
            merged[slot] = merged.get(slot, 0) + coeff
        self._val = np.int64(val) if np_scalar else int(val)
        self._tracer = tracer
        self._const = int(const)
        self._terms = tuple(sorted((slot, coeff) for slot, coeff in merged.items() if coeff))
        self._np_scalar = np_scalar
        simple = len(self._terms) == 1 and self._terms[0][1] == 1 and const == 0
        self._dyn_idx = self._terms[0][0] if simple else None

    def _state(self) -> tuple:
        """Name the expression, for the comparison of two iterations."""
        return (self._const, self._terms, self._np_scalar)

    def _after_loop(self, dyn_idx: int, last: int, fixed: bool) -> Any:
        """Give the integer its value after a loop.

        Args:
            dyn_idx: Slot of the loop's index.
            last: Last value of the index in the traced call.
            fixed: True when every replay has the same number of iterations.

        Returns:
            The expression without the index, an `int` when nothing else is
            left of it, or a `StaleLocal`.
        """
        from .replay_state import StaleLocal

        coeff = dict(self._terms).get(dyn_idx)
        if coeff is None:
            return self
        if not fixed:
            return StaleLocal()
        const = self._const + coeff * last
        terms = tuple((slot, factor) for slot, factor in self._terms if slot != dyn_idx)
        # The other slots are indices of enclosing loops, whose current values are in `_val`.
        value = int(self._val) + coeff * (last - self._index_value(dyn_idx))
        if not terms:
            return np.int64(const) if self._np_scalar else const
        return _TracedInt(value, self._tracer, np_scalar=self._np_scalar, const=const, terms=terms)

    def _index_value(self, dyn_idx: int) -> int:
        """Work out the value that one slot had when this expression was made.

        Args:
            dyn_idx: A slot of the expression.

        Returns:
            Its value, found from the values of the enclosing loops' indices.
        """
        rest = int(self._val) - self._const
        for slot, coeff in self._terms:
            if slot != dyn_idx:
                rest -= coeff * self._tracer.index_values[slot]
        return rest // dict(self._terms)[dyn_idx]

    def _concrete(self) -> int:
        """Return the integer in the traced call."""
        return int(self._val)

    def _affine(self, other: Any, sign: int, scale: int = 1) -> Any:
        """Record `scale * self + sign * other`, or compute it on real values.

        Args:
            other: An `int` or another traced integer.
            sign: 1 or -1.
            scale: 1 or -1.

        Returns:
            The new expression, or `NotImplemented` for an operand that records the operation itself.
        """
        if self._tracer.current_mode() == "plain":
            return scale * self._val + sign * _unwrap_plain(other)
        if isinstance(other, _TracedInt):
            const, terms, np_scalar = other._const, other._terms, other._np_scalar
        elif type(other) is int:
            const, terms, np_scalar = other, (), False
        elif isinstance(other, RecordedValue):
            return NotImplemented
        else:
            raise _TraceAbort(f"arithmetic between an index and {type(other).__name__}")
        res = _TracedInt(
            scale * self._concrete() + sign * int(_unwrap_plain(other)),
            self._tracer,
            np_scalar=self._np_scalar or np_scalar,
            const=scale * self._const + sign * const,
            terms=tuple((slot, scale * coeff) for slot, coeff in self._terms)
            + tuple((slot, sign * coeff) for slot, coeff in terms),
        )
        if len(res._terms) > MAX_DIM_TERMS:
            raise _TraceAbort("dynamic index exceeds MAX_DIM_TERMS")
        return res

    def __add__(self, other: Any) -> Any:
        """Record `self + other`."""
        return self._affine(other, 1)

    def __radd__(self, other: Any) -> Any:
        """Record `other + self`."""
        return self._affine(other, 1)

    def __sub__(self, other: Any) -> Any:
        """Record `self - other`."""
        return self._affine(other, -1)

    def __rsub__(self, other: Any) -> Any:
        """Record `other - self`."""
        return self._affine(other, 1, scale=-1)

    def __mul__(self, other: Any) -> Any:
        """Record `self * other` for a constant."""
        if self._tracer.current_mode() == "plain":
            return self._val * _unwrap_plain(other)
        if type(other) is int:
            return _TracedInt(self._concrete() * other, self._tracer, np_scalar=self._np_scalar,
                              const=self._const * other,
                              terms=tuple((slot, coeff * other) for slot, coeff in self._terms))
        if isinstance(other, RecordedValue) and not isinstance(other, _TracedInt):
            return NotImplemented
        raise _TraceAbort(f"product of an index and {type(other).__name__}")

    def __rmul__(self, other: Any) -> Any:
        """Record `other * self` for a constant."""
        return self.__mul__(other)

    def __neg__(self) -> Any:
        """Record `-self`."""
        return self * -1

    def __pos__(self) -> Any:
        """Return the integer itself."""
        return self


# Operators on which the other operand may be an array or a scalar that records them.
_REFLECTED_BY_ARRAYS = ("truediv", "floordiv", "mod", "pow", "lshift", "rshift", "and", "or", "xor",
                        "lt", "le", "gt", "ge", "eq", "ne")


def _defer_to_array(name: str) -> Any:
    """Make an operator of `_TracedInt` that only an array or scalar operand can record.

    Args:
        name: The special method it stands for.

    Returns:
        A function that lets the other operand record the operation, or stops the trace.
    """
    refuse = _refuse_unless_plain(name)

    def method(self: _TracedInt, other: Any) -> Any:
        """Leave the operation to an array operand, or stop the trace."""
        if (self._tracer.current_mode() != "plain" and isinstance(other, RecordedValue)
                and not isinstance(other, _TracedInt)):
            return NotImplemented
        return refuse(self, other)

    method.__name__ = name
    return method


for _name in _REFLECTED_BY_ARRAYS:
    setattr(_TracedInt, f"__{_name}__", _defer_to_array(f"__{_name}__"))


class _TracedLen(_TracedInt):
    """The length of an array whose number of elements depends on the data."""

    def __bool__(self) -> bool:
        """Record `if not len(x): break` inside a captured counted loop.

        Returns:
            True, since the traced call goes on with the loop.
        """
        tracer = self._tracer
        if tracer.current_mode() == "plain":
            return bool(self._val)
        if not self._val:
            raise _TraceAbort("dynamic length was zero during tracing")
        if not tracer.loop_frames:
            raise _TraceAbort("branch on dynamic length outside captured loop")
        frame = tracer.loop_frames[-1]
        caller = sys._getframe(1)
        if caller is not frame.frame_obj or not _is_break_if_zero_site(caller.f_code, caller.f_lasti):
            raise _LoopCaptureFailed("branch on dynamic length is not a simple loop break")
        tracer.emit({
            "opcode": _replay.OP_LOOP_BREAK_IF_ZERO,
            "dyn_idx": int(self._dyn_idx),
            "loop_id": frame.loop_id,
        })
        return True


class _TracedRangeIter:
    """Iterator returned by the tracing `range` proxy for counted-loop capture."""

    def __init__(self, tracer: _Tracer, real: range, trip: _TripCount | None) -> None:
        """Create the iterator of a loop that is to be recorded.

        Args:
            tracer: Active trace recorder.
            real: The range, with a step of 1 and at least two values.
            trip: The argument that gives the number of iterations, or None.
        """
        self._tracer = tracer
        self._frame: _LoopFrame | None = None
        self._start = real.start
        self._count = len(real)
        self._index = 0
        self._trip = trip

    def __iter__(self) -> _TracedRangeIter:
        """Return this iterator."""
        return self

    def _finish_loop(self) -> None:
        """Finalize the active loop frame at normal exhaustion."""
        frame = self._frame
        if frame is None or frame.mode == "record" or frame.peel_phase:
            raise _LoopCaptureFailed("the loop ended before two iterations could be compared")
        if frame.mode == "validate":
            self._compare_iterations(frame, LoopState(frame.frame_obj, self._tracer, frame.state_before))
        self._tracer.close_loop_frame(frame, wrap_loop=not frame.nested)
        self._frame = None

    def _compare_iterations(self, frame: _LoopFrame, state: LoopState) -> None:
        """Check that the iteration just validated did and left the same as the one before.

        Args:
            frame: The loop, in validate mode.
            state: State after the iteration.
        """
        self._tracer.finish_validation_step(frame)
        check_same_state(frame.state_after, state)
        frame.state_after = state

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

    def __next__(self) -> Any:
        """Return the next induction value, advancing loop capture states."""
        tracer = self._tracer
        frame = self._frame
        if frame is not None and (not tracer.loop_frames or tracer.loop_frames[-1] is not frame):
            raise _LoopCaptureFailed("an inner loop was left early")
        if self._index >= self._count:
            self._finish_loop()
            raise StopIteration
        idx = self._index
        self._index += 1
        if idx == 0:
            return self._first(sys._getframe(1))
        if frame is None:
            raise _LoopCaptureFailed("loop frame missing")
        if frame.mode == "plain":
            return self._start + idx
        state = LoopState(frame.frame_obj, tracer, frame.state_before)
        if frame.mode == "record" and not frame.peeled:
            self._after_recorded(frame, state)
        elif frame.mode == "record":
            frame.state_after = state
            tracer.finish_peel_record(frame, state.values)
            tracer.start_validation_step(frame)
        elif idx == 1:
            frame.state_after = state
            if frame.peel_phase:
                tracer.advance_nested_peel_validation(frame)
            else:
                tracer.finish_validation_step(frame)
                tracer.reset_validation_step(frame)
        else:
            self._compare_iterations(frame, state)
            frame.mode = "plain"
            frame.validation = None
            return self._start + idx
        return self._index_at(frame, idx)

    def _index_at(self, frame: _LoopFrame, idx: int) -> _TracedInt:
        """Make the recording object of the loop's index.

        Args:
            frame: The active loop.
            idx: Number of the iteration, from 0.

        Returns:
            The index.
        """
        if idx > 0:
            retire_locals(frame, self._tracer)
        self._tracer.index_values[frame.dyn_idx] = self._start + idx
        return _TracedInt(self._start + idx, self._tracer, frame.dyn_idx)

    def _first(self, caller: Any) -> _TracedInt:
        """Start recording or validating the loop.

        Args:
            caller: The running frame that holds the `for` statement.

        Returns:
            The index of the first iteration.
        """
        tracer = self._tracer
        count_dyn_idx = self._trip.dyn_idx if self._trip is not None else -1
        if tracer.current_mode() == "validate":
            frame = tracer.begin_nested_validation(self._start, self._count, count_dyn_idx)
        else:
            frame = tracer.begin_record_loop(self._start, self._count, count_dyn_idx)
        frame.trip = self._trip
        frame.frame_obj = caller
        frame.state_before = LoopState(caller, tracer)
        frame.locals_before = frame.state_before.values
        self._frame = frame
        return self._index_at(frame, 0)

    def _after_recorded(self, frame: _LoopFrame, state: LoopState) -> None:
        """Decide after the first iteration whether it can be the template of the loop.

        A loop that carries a value from one iteration to the next keeps the
        first iteration as a prologue, and the second one becomes the template.

        Args:
            frame: The loop, whose first iteration has been recorded.
            state: State after that iteration.
        """
        from .replay_array import TracedArray, _TracedFloat, _TracedScalar

        tracer = self._tracer
        frame.state_after = state
        after = state.values
        changed = _carried_changes(frame.locals_before, after)
        scalar_changed = any(isinstance(after[name], (_TracedScalar, _TracedFloat)) for name in changed)
        arrays_ok, rotations, _rebound = self._classify_array_changes(frame, frame.locals_before, after, changed)
        if not arrays_ok or scalar_changed:
            if self._count < MIN_PEELED_ITERATIONS:
                raise _LoopCaptureFailed("too few iterations to compare")
            tracer.prepare_peel(frame, after)
            return
        frame.rotations = rotations
        _set_frame_locals(frame.frame_obj, {
            name: TracedArray(after[name]._val, tracer, canon_id) for name, (canon_id, _) in rotations.items()
        })
        tracer.finish_record_step(frame)
        tracer.start_validation_step(frame)


class _TracedRange(FailClosed):
    """Recording form of `range`."""

    def __init__(self, tracer: _Tracer) -> None:
        """Initialise the range proxy.

        Args:
            tracer: Active trace recorder.
        """
        self._tracer = tracer

    def __call__(self, *args: Any) -> Any:
        """Start a loop that is recorded, or give the real range.

        Args:
            *args: range() arguments.

        Returns:
            A `_TracedRangeIter` when a `for` statement iterates over the result
            directly, else a `range`, whose iterations are recorded one by one.
        """
        tracer = self._tracer
        trips = [a for a in args if isinstance(a, _TripCount)]
        if any(isinstance(a, RecordedValue) for a in args) and tracer.current_mode() != "plain":
            raise _TraceAbort("the bound of a range depends on the data or on a loop index")
        real = range(*[a.value if isinstance(a, _TripCount) else _unwrap_plain(a) for a in args])
        caller = sys._getframe(1)
        if (tracer.capture_loops and tracer.current_mode() != "plain" and real.step == 1 and len(real) > 1
                and caller.f_lasti in code_facts(caller.f_code).loop_sites):
            return _TracedRangeIter(tracer, real, trips[0] if trips else None)
        for trip in trips:
            trip.fixed = trip.fixed or tracer.current_mode() != "plain"
        return real


class _TracedArange(RecordedValue):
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

    def _state(self) -> tuple:
        """Name the array, for the comparison of two iterations."""
        return (self._n,)
