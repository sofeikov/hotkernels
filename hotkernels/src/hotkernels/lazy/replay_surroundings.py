"""Keeps a trace and the program around it apart.

A trace runs in the middle of a call, on the caller's thread and under the
caller's settings. Three things could pass between the two:

- a warning that an operation of the trace gives, which the user must not see:
  the ordinary call gives it. `Surroundings` stops the trace instead;
- a floating-point flag that the caller ignores. `Surroundings` notes it, and
  the tape is not used by a caller who does not ignore it;
- an exception that has nothing to do with the trace, such as the one that a
  signal handler raises to end a call after some time. `foreign_error` finds
  it, so that the driver can pass it on.

The reasons are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import functools
import sys
import types
import warnings
from typing import Any

import numpy as np

from .replay_ir import _TraceAbort, _replay

# Packages whose code runs in a trace, beside the function itself and the standard library.
OWN_PACKAGES = frozenset({"numpy", __name__.partition(".")[0]})
# Module of Python's own exceptions.
BUILTINS = "builtins"
# The attribute in which Python notes the warnings that a module has already shown.
REGISTRY = "__warningregistry__"
# Categories of the warnings that stop a trace. `ResourceWarning` is not among them: a file that the
# garbage collector closes during a trace gives one, and no operation on arrays does.
WARNING_CATEGORIES = (
    BytesWarning, DeprecationWarning, EncodingWarning, FutureWarning, ImportWarning, PendingDeprecationWarning,
    RuntimeWarning, SyntaxWarning, UnicodeWarning, UserWarning,
)
# Bits of the status that NumPy hands to an error callback, and the engine's flag for each.
ENGINE_FLAGS: dict[int, int] = (
    {1: _replay.FP_DIVBYZERO, 2: _replay.FP_OVERFLOW, 4: _replay.FP_UNDERFLOW, 8: _replay.FP_INVALID}
    if _replay is not None else {}
)
# The categories of `np.errstate`.
ERROR_CATEGORIES = ("divide", "over", "under", "invalid")


def _runs_in_trace(frame_globals: dict[str, Any], private: dict[str, Any]) -> bool:
    """Say whether code with these globals can be part of a trace.

    The traced function and its helpers have the private namespace for their
    globals. A signal handler, a destructor or a callback of the user has
    those of its own module.

    Args:
        frame_globals: Globals of a frame.
        private: The private namespace of the traced call.

    Returns:
        False for code that interrupted the trace.
    """
    if frame_globals is private:
        return True
    name = frame_globals.get("__name__")
    return type(name) is str and _is_own_module(name)


def _is_own_module(name: str) -> bool:
    """Say whether a module belongs to this package, to NumPy or to Python.

    Args:
        name: The module's full name.

    Returns:
        True when a trace can run its code.
    """
    top = name.partition(".")[0]
    return top in OWN_PACKAGES or top in sys.stdlib_module_names


def pass_on_foreign(error: BaseException) -> None:
    """Raise an exception again if a signal handler raised it.

    An `except` clause of the recorder that expects an error of its own body calls this first, so that it does not
    take the end of the program's time limit for that error.

    Args:
        error: The exception that the clause caught.

    Raises:
        BaseException: `error`, when code outside this package, NumPy and Python raised it.
    """
    entry = error.__traceback__
    while entry is not None:
        name = entry.tb_frame.f_globals.get("__name__")
        if type(name) is not str or not _is_own_module(name):
            raise error
        entry = entry.tb_next


def _active_filters() -> list[Any]:
    """Give the list of warning filters that Python looks at first in this thread."""
    getter = getattr(warnings, "_get_filters", None)
    return warnings.filters if getter is None else getter()


class Surroundings:
    """Context manager around everything that a trace runs.

    `warnings.catch_warnings` would replace the filters of the whole process
    for as long as the trace takes, and would make Python forget which
    warnings it has shown. This class instead puts one entry into the list of
    filters. The entry matches only a warning given by the trace's own code on
    the tracing thread, so another thread sees no difference in what its
    warnings do.

    Attributes:
        private: The namespace of the traced call. The driver fills it.
        silent_flags: The engine's flags for what was raised while the caller ignored it.
    """

    def __init__(self) -> None:
        """Prepare for one trace."""
        self.private: dict[str, Any] = {}
        self.silent_flags = 0
        # Whether an operation of the trace gave a warning.
        self._warned = False
        self._active = False
        self._entry = ("error", None, WARNING_CATEGORIES, types.SimpleNamespace(
            match=functools.partial(_replay.judge_warning, self._judge)), 0)
        # The list that the entry is in.
        self._filters: list[Any] = []
        # Notes of shown warnings, by the module dictionary they belong to.
        self._registries: list[tuple[dict[str, Any], dict[Any, Any]]] = []
        # The caller's exception, when it calls the function while it handles one.
        self._outer = sys.exc_info()[1]
        self._driver: types.CodeType | None = None
        # The error state that the trace runs under. Ignored categories report to `_note_flags`.
        self._errstate = np.errstate(call=self._note_flags, **{
            name: "call" if mode == "ignore" else "raise"
            for name, mode in np.geterr().items() if name in ERROR_CATEGORIES
        })

    def __enter__(self) -> Surroundings:
        """Take over the warnings and the error state of this thread."""
        self._driver = sys._getframe(1).f_code
        try:
            self._set_registries_aside()
            self._filters = _active_filters()
            self._active = True
            self._filters.insert(0, self._entry)
            self._errstate.__enter__()
        except BaseException:
            # A signal handler can raise here, and then nothing calls `__exit__`.
            self._give_warnings_back()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        """Give everything back as it was.

        Args:
            *exc: The exception that ends the block, if any.
        """
        self._active = False
        try:
            self._errstate.__exit__(*exc)
        finally:
            self._give_warnings_back()

    def _give_warnings_back(self) -> None:
        """Take the entry out of the filters and restore the notes of shown warnings."""
        self._active = False
        _drop_entry(self._filters, self._entry)
        for module, notes in self._registries:
            newer = module.get(REGISTRY, {})
            # What other threads noted meanwhile is kept. Notes of another version are void.
            if newer and newer.get("version") != notes.get("version"):
                notes.clear()
            notes.update(newer)
            module[REGISTRY] = notes
        self._registries.clear()

    def check(self) -> None:
        """Stop the trace if it gave a warning, or if one could have passed unseen.

        Raises:
            _TraceAbort: When the tape may lack a warning.
        """
        if self._warned:
            raise _TraceAbort("an operation gives a warning")
        if not any(item is self._entry for item in _active_filters()):
            raise _TraceAbort("the warning filters changed during the trace")

    def foreign_error(self, error: BaseException) -> BaseException | None:
        """Find an exception that did not come from the trace.

        A signal handler can raise one between any two instructions. Its frame
        shows it. An exception that is put into the thread from outside has no
        frame of its own, and is known by its class: the traced function cannot
        raise a class of its own, since it has only a stand-in for it, and no
        array operation raises an `OSError` such as `TimeoutError`.

        Args:
            error: The exception that ended the trace.

        Returns:
            The exception to pass on to the caller, or None.
        """
        current: BaseException | None = error
        while current is not None and current is not self._outer:
            kind = type(current).__module__
            known = type(kind) is str and (kind == BUILTINS or _is_own_module(kind))
            if not known or issubclass(type(current), OSError):
                return current
            entry = current.__traceback__
            while entry is not None:
                if not _runs_in_trace(entry.tb_frame.f_globals, self.private):
                    return current
                entry = entry.tb_next
            current = current.__cause__ or current.__context__
        return None

    def _judge(self, text: str) -> bool:
        """Decide whether the warning that is being given comes from the trace.

        Args:
            text: The message, or the name of the module. Python asks about one of the two.

        Returns:
            True to turn the warning into an exception.
        """
        if not self._active:
            return False
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not self._driver:
            if not _runs_in_trace(frame.f_globals, self.private):
                return False
            frame = frame.f_back
        self._warned = True
        return True

    def _note_flags(self, kind: str, status: int) -> None:
        """Note a floating-point flag that the caller ignores.

        Args:
            kind: NumPy's name for it.
            status: All flags that the operation raised, in NumPy's bits.
        """
        for bit, flag in ENGINE_FLAGS.items():
            if status & bit:
                self.silent_flags |= flag

    def _set_registries_aside(self) -> None:
        """Make Python forget for now which warnings NumPy's modules and ours have shown.

        A warning that was shown once is dropped before the filters are asked,
        so the trace would not notice it. The traced function itself needs no
        care: its private namespace has no such notes.
        """
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] in OWN_PACKAGES and type(module) is types.ModuleType:
                contents = vars(module)
                notes = contents.get(REGISTRY)
                if type(notes) is dict and notes:
                    self._registries.append((contents, notes))
                    contents[REGISTRY] = {}


def _drop_entry(filters: list[Any], entry: tuple[Any, ...]) -> None:
    """Take an entry out of a list of filters, by identity.

    Args:
        filters: The list, which another thread may have changed.
        entry: The entry. A copy of the list that still has it is harmless, since it matches nothing now.
    """
    for pos, item in enumerate(filters):
        if item is entry:
            del filters[pos]
            return
