"""Proves that the iterations of a loop are alike, by comparing the state of the function.

A counted loop is recorded once and run many times. That is right only if every
later iteration starts from the same state as the recorded one. `LoopState`
takes the local variables of the running function, follows them into their
containers, and turns them into a value that can be compared:

- a recording object by the slot it stands for, not by the number in it;
- a plain value by its type and bits;
- a container by its contents, and by its identity if it existed before the loop.

`restore_locals` then gives the variables their recorded form back when the
loop has ended, since the iterations after the compared ones ran on real arrays.

The rule is in "Loops" in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import struct
import types
from typing import Any

import numpy as np

from .replay_admission import FailClosed
from .replay_ir import _LoopCaptureFailed, _LoopFrame, _replay, _root_of, _set_frame_locals

# Prefix of the hidden locals of a comprehension, such as `.0`.
HIDDEN_PREFIX = "."


class StaleLocal(FailClosed):
    """Replaces a variable that a loop has set and whose last value has no slot.

    Any use of it stops the trace, and the loop is then recorded unrolled.
    """

    def _state(self) -> tuple:
        """Name nothing: one lost value is like another, since neither can be used."""
        return ()


class LoopState:
    """The state of a running function between two iterations of a loop."""

    def __init__(self, frame: Any, tracer: Any, before: LoopState | None = None) -> None:
        """Take the state of a frame.

        Args:
            frame: The running frame that holds the loop.
            tracer: The active trace recorder.
            before: State before the loop, or None to take that state.
        """
        self._tracer = tracer
        # Mutable containers that existed before the loop, by identity.
        self.shared: dict[int, Any] = before.shared if before is not None else {}
        self._collect = before is None
        # Scalar slots that the state refers to.
        self.scalar_ids: set[int] = set()
        self.values: dict[str, Any] = {
            name: value for name, value in dict(frame.f_locals).items() if not name.startswith(HIDDEN_PREFIX)
        }
        self.tokens: dict[str, tuple] = {}
        seen: dict[int, int] = {}
        for name, value in self.values.items():
            self.tokens[name] = self._token(value, seen)
        self.shared_tokens: dict[int, tuple] = (
            {key: self._token(value, {}) for key, value in list(self.shared.items())} if self._collect else {}
        )
        self._collect = False

    def shared_unchanged(self) -> bool:
        """Say whether the containers that existed before the loop are as they were.

        Returns:
            True when none was changed. Call it on the state before the loop.
        """
        return all(self._token(self.shared[key], {}) == token for key, token in self.shared_tokens.items())

    def _identity(self, value: Any) -> int | None:
        """Give the identity of a mutable object that existed before the loop.

        Args:
            value: A container, an array or a function.

        Returns:
            Its `id`, or None when an iteration made it.
        """
        if self._collect:
            self.shared[id(value)] = value
        return id(value) if id(value) in self.shared else None

    def _token(self, value: Any, seen: dict[int, int]) -> tuple:
        """Turn a value into a tuple that is equal for equal states.

        Args:
            value: Any object that a local variable holds.
            seen: Order in which mutable containers were met, by identity.

        Returns:
            A comparable tuple.

        Raises:
            _LoopCaptureFailed: When the object has state that cannot be read.
        """
        kind = type(value)
        if kind is float:
            return ("float", struct.pack("=d", value))
        if kind is complex:
            return ("complex", struct.pack("=dd", value.real, value.imag))
        if value is None or value is Ellipsis or kind in (bool, int, str, bytes):
            return (kind.__name__, value)
        if isinstance(value, np.generic):
            return ("scalar", value.dtype.str, value.tobytes())
        if isinstance(value, FailClosed):
            state = getattr(value, "_state", None) if hasattr(type(value), "_state") else None
            if state is None:
                return ("object", id(value))
            fields = state()
            if "_scalar_id" in vars(value):
                self.scalar_ids.add(value._scalar_id)
            return ("recorded", kind.__name__, fields)
        if isinstance(value, (np.dtype, type, np.ufunc, types.ModuleType)):
            return ("object", id(value))
        if isinstance(value, slice):
            return ("slice", self._token(value.start, seen), self._token(value.stop, seen),
                    self._token(value.step, seen))
        if kind is range:
            return ("range", value.start, value.stop, value.step)
        if isinstance(value, tuple):
            return ("tuple", id(kind), *(self._token(item, seen) for item in value))
        if id(value) in seen:
            return ("again", seen[id(value)])
        seen[id(value)] = len(seen)
        return self._mutable_token(value, seen)

    def _mutable_token(self, value: Any, seen: dict[int, int]) -> tuple:
        """Turn an object that can be changed in place into a comparable tuple.

        Args:
            value: A container, a plain array, or a function with its closure.
            seen: Order in which mutable containers were met, by identity.

        Returns:
            A comparable tuple.
        """
        if isinstance(value, types.MethodType):
            return ("method", id(value.__func__), self._token(value.__self__, seen))
        if isinstance(value, types.BuiltinMethodType):
            return ("method", value.__name__, self._token(value.__self__, seen))
        name = type(value).__name__
        if isinstance(value, list):
            return (name, self._identity(value), *(self._token(item, seen) for item in value))
        if isinstance(value, dict):
            return (name, self._identity(value),
                    *((self._token(k, seen), self._token(v, seen)) for k, v in value.items()))
        if isinstance(value, (set, frozenset)):
            return (name, self._identity(value), frozenset(self._token(item, seen) for item in value))
        if type(value) is np.ndarray:
            return (name, self._identity(value), value.dtype.str, value.shape, value.strides, value.tobytes())
        if isinstance(value, types.FunctionType):
            cells = tuple(self._cell_token(cell, seen) for cell in value.__closure__ or ())
            return (name, self._identity(value), id(value.__code__), self._token(value.__defaults__, seen),
                    self._token(value.__kwdefaults__, seen), cells)
        raise _LoopCaptureFailed(f"a loop beside an object of type {name}, whose state cannot be compared")

    def _cell_token(self, cell: types.CellType, seen: dict[int, int]) -> tuple:
        """Turn a closure cell into a comparable tuple.

        Args:
            cell: The cell.
            seen: Order in which mutable containers were met, by identity.

        Returns:
            The token of its contents.
        """
        try:
            return self._token(cell.cell_contents, seen)
        except ValueError:
            return ("empty cell",)


def _inside(slot: int, span: tuple[int, int | None]) -> bool:
    """Say whether a slot was allocated by the loop's own iterations.

    Args:
        slot: Buffer, scalar or dynamic integer slot.
        span: First slot of the loop and the end, or None for no end.

    Returns:
        True when the loop made the slot.
    """
    return slot >= span[0] and (span[1] is None or slot < span[1])


def _last_value(value: Any, current: Any, frame: _LoopFrame, tracer: Any) -> Any:
    """Give a variable the form it has after the loop.

    Args:
        value: What the variable held after the last compared iteration.
        current: What it holds now, after iterations on real arrays.
        frame: The finished loop.
        tracer: The active trace recorder.

    Returns:
        A recording object for the slot of the last iteration, the value itself
        when the loop did not make it, or a `StaleLocal`.
    """
    from .replay_array import TracedArray, _TracedFloat, _TracedScalar
    from .replay_tracer import _TracedInt, _unwrap_plain

    if isinstance(value, TracedArray):
        info = tracer.bufs[value._buf_id]
        if not _inside(value._buf_id, frame.own_bufs):
            return StaleLocal() if any(slot == frame.dyn_idx for slot, _ in info.dyn_terms) else value
        concrete = _unwrap_plain(current)
        plain_scratch = (
            info.kind == _replay.BUF_SCRATCH and info.len_dyn_idx < 0
            and not value._view and not value._transposed and _root_of(tracer.bufs, value._buf_id) == value._buf_id
        )
        if plain_scratch and isinstance(concrete, np.ndarray) and concrete.shape == info.shape:
            return TracedArray(concrete, tracer, value._buf_id)
        return StaleLocal()
    if isinstance(value, (_TracedScalar, _TracedFloat)):
        return StaleLocal() if _inside(value._scalar_id, frame.own_scalars) else value
    if isinstance(value, _TracedInt):
        if any(_inside(slot, frame.own_dyns) for slot, _ in value._terms):
            return StaleLocal()
        return value._after_loop(frame.dyn_idx, frame.start + frame.count - 1, frame.count_dyn_idx < 0)
    if isinstance(value, FailClosed):
        return StaleLocal() if hasattr(type(value), "_state") else value
    if type(value) is tuple:
        items = current if isinstance(current, tuple) and len(current) == len(value) else value
        parts = [_last_value(old, new, frame, tracer) for old, new in zip(value, items)]
        return StaleLocal() if any(isinstance(part, StaleLocal) for part in parts) else tuple(parts)
    if isinstance(value, (list, dict, set, np.ndarray, types.FunctionType, types.MethodType,
                          types.BuiltinMethodType)):
        known = frame.state_before is not None and id(value) in frame.state_before.shared
        return value if known else StaleLocal()
    return value


def restore_locals(frame: _LoopFrame, tracer: Any, skip: set[str], broke: bool) -> bool:
    """Give the variables of a function their recorded form back after a loop.

    Args:
        frame: The finished loop, with its states.
        tracer: The active trace recorder.
        skip: Names that the caller restores itself.
        broke: True when a replay may leave the loop early, so that the last
            iteration may stop before it sets a variable.

    Returns:
        True when the loop changed a variable that later code may read, so that
        a replay without any iteration would be different.

    Raises:
        _LoopCaptureFailed: When a container that existed before the loop changed.
    """
    before, after = frame.state_before, frame.state_after
    if not before.shared_unchanged():
        raise _LoopCaptureFailed("the loop changed a container")
    current = dict(frame.frame_obj.f_locals)
    updates: dict[str, Any] = {}
    changed = False
    for name, value in after.values.items():
        if name in skip or name not in current:
            continue
        differs = after.tokens[name] != before.tokens.get(name)
        if differs and broke:
            updates[name] = StaleLocal()
            continue
        restored = _last_value(value, current[name], frame, tracer)
        changed = changed or (differs and not isinstance(restored, StaleLocal))
        if restored is not current[name]:
            updates[name] = restored
    _set_frame_locals(frame.frame_obj, updates)
    return changed


def check_same_state(first: LoopState, second: LoopState) -> None:
    """Check that two iterations ended in the same state.

    Args:
        first: State after one iteration.
        second: State after the next.

    Raises:
        _LoopCaptureFailed: When a variable differs.
    """
    if first.tokens == second.tokens:
        return
    names = sorted(name for name in first.tokens.keys() | second.tokens.keys()
                   if first.tokens.get(name) != second.tokens.get(name))
    raise _LoopCaptureFailed(f"{', '.join(names)} differs between two iterations")


