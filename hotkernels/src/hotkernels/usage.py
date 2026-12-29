"""`hotkernels.profile()`: which NumPy calls a program makes, and which of them hotkernels serves.

    with hotkernels.profile() as p:
        run_my_code()
    p.save("numpy-usage.json")
    print(p)

Two sources are combined. See docs/profile-design.md for why these two and
what each costs.

- **Python's `sys.monitoring`** (Python 3.12 and later) reports every call made
  from Python code. The profiler keeps the ones of NumPy's functions, ufuncs
  and the methods of its types, and records for each its first argument's
  element type, size and layout, and the time to its return. Every call site
  whose first call was of something else is switched off, so that the rest of
  the program runs at nearly its own speed.
- **The binding** records, while a profile runs, the place in its source of
  every condition a hooked call did not meet, and whether a kernel took the
  call. That covers the hooked calls Python does not see as calls, `x[mask]`
  and `a + b`, and says why a call was left to NumPy.

On Python 3.11 only the second source exists, and the report says so.

What is recorded holds no value of any array, no file name and no name of the
user's own code, so a saved profile can be attached to an issue as it is.
"""
from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import platform
import site
import sys
import sysconfig
import threading
import time
import types
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .environment import BINDING_MODULE

log = logging.getLogger(__name__)

# The version of the saved file's layout. Raised when a field changes meaning
# or goes away; a new field does not raise it.
FORMAT_VERSION = 1

# File inside the installed package that says, for each place in the binding
# where a hook declines a call, the function and the condition there. Written
# at build time by tools/declines.py.
DECLINE_TABLE = "declines.json"
TEMPLATES = Path(__file__).resolve().parent / "templates"
USAGE_TEMPLATE = "usage.txt.j2"
# Rows of the call table that printing a profile shows; the saved file has all.
PRINTED_ROWS = 40

# The name the profiler registers with sys.monitoring.
TOOL_NAME = "hotkernels.profile"
# sys.monitoring's tool identifiers, in the order the profiler tries them:
# the two Python leaves unnamed first, then its own profiler's, which cProfile
# takes, then the others.
TOOL_IDS = (3, 4, 2, 5, 1, 0)

# What the profiler watched, as the report names it.
WATCHED_MONITORING = "sys.monitoring"
WATCHED_BINDING = "binding"

# Kinds of call.
FUNCTION = "function"
METHOD = "method"
UFUNC = "ufunc"

# What became of a call the profiler saw, as far as hotkernels is concerned.
TAKEN = "kernel"
LEFT = "left to NumPy"
# No hook counted the call: none exists for it, the hook does not count the
# calls it leaves (the in-place loops), or hotkernels is not installed.
NO_HOOK = ""

# Who made a call: the program's own code, or the package it is in when that
# is installed in site-packages, or Python's standard library.
YOUR_CODE = "your code"
STANDARD_LIBRARY = "Python"
# File names Python gives code that is not in a file: `python -c`, the
# interactive prompt, exec of a string. That is the user's own code.
NOT_A_FILE = "<"
# File names of the standard library's frozen modules.
FROZEN = "<frozen "

# Memory layouts of an array argument.
C_ORDER = "C"
F_ORDER = "F"
STRIDED = "strided"
ZERO_DIMENSIONAL = "0-d"

# Size buckets: an array of n elements falls in the bucket of the largest
# power of SIZE_BASE not above n. Powers of four put the binding's thresholds,
# which are powers of two, at or near a bucket's edge.
SIZE_BASE = 4
# The last bucket starts here, 4^12: sixteen million elements and more.
SIZE_LAST = SIZE_BASE ** 12

# Directories whose code is NumPy's or hotkernels' own. A call made there is
# not the program's: NumPy calling itself is part of the call that reached it.
NUMPY_DIR = os.path.dirname(np.__file__) + os.sep
OWN_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

# Nanoseconds in a second: the watcher's clock is time.perf_counter_ns.
NANOSECONDS = 1e9

# Types whose calls are NumPy's.
UFUNC_TYPE = np.ufunc
DISPATCHER_TYPE = type(np.cumsum)

# Placeholders used in place of names from the user's own code.
USER_TYPE = "user type"
USER_ARRAY_TYPE = "ndarray subclass"
VECTORIZE_NAME = "np.vectorize"
FROMPYFUNC_NAME = "np.frompyfunc"
# Suffix NumPy appends to the wrapped function's name in np.frompyfunc.
FROMPYFUNC_SUFFIX = " (vectorized)"

# Code flags for generators and coroutines: calling them returns an iterator
# or coroutine object immediately, so PY_RETURN never fires for the call.
_NON_CALL_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR

# Callable types whose attributes are safe to inspect without triggering
# arbitrary user-defined __getattr__ hooks on unrelated callable objects.
_INSPECTABLE_CALLABLE_TYPES = frozenset({
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
})
# Type name Cython gives its function/method descriptors (used in numpy.random).
_CYTHON_FUNCTION_TYPE_NAME = "cython_function_or_method"


@dataclass(frozen=True)
class Site:
    """One place in the binding's source where a hook declined a call."""

    # The binding's source file, without its directory.
    file: str
    # The line of the decline in it.
    line: int
    # The function of the binding the decline is in.
    function: str
    # The condition the call did not meet, as written in the source; empty
    # when the decline stands under no condition of its own (the function's
    # name then says what failed). A condition of several parts joined by
    # `||` says that at least one of them held, not which.
    condition: str


@dataclass(frozen=True)
class Argument:
    """A call's first argument, described without its values."""

    # Its Python type's name for builtins, NumPy and installed packages, or
    # USER_TYPE / USER_ARRAY_TYPE for classes from user code.
    type: str
    # Its element type, for an array or a NumPy number; empty otherwise.
    elements: str = ""
    # The bucket its element count is in: the fewest and the most elements
    # of the bucket, the most None for the last one. None for what is not an
    # array.
    size: tuple[int, int | None] | None = None
    # How its elements lie in memory: "C" (C-contiguous), "F"
    # (Fortran-contiguous only), "strided" (neither) or "0-d". Empty for what
    # is not an array.
    layout: str = ""
    # Its number of dimensions; None for what is not an array.
    ndim: int | None = None


@dataclass(frozen=True)
class CallRecord:
    """Every call of one NumPy callable that looked alike and came to the same."""

    # The call as written: "np.cumsum", "np.add", "ndarray.sum", "Generator.random".
    name: str
    # FUNCTION, METHOD or UFUNC.
    kind: str
    # Who made it: YOUR_CODE, STANDARD_LIBRARY, or the name of the installed
    # package whose code made it ("pandas", "skimage").
    caller: str
    # The first argument; for a method, the object it was called on.
    argument: Argument
    # TAKEN, LEFT or NO_HOOK.
    outcome: str
    # The kernel that took the calls (TAKEN), or the operation whose hook
    # left them to NumPy (LEFT); empty otherwise.
    served_by: str
    # Where the binding declined the calls, in the order it did (LEFT only;
    # can be empty when the hook leaves such calls to NumPy before any test).
    declined_at: tuple[Site, ...]
    # How many calls.
    calls: int
    # Their total time in seconds, from the call to its return, including the
    # profiler's own share of the time between the two.
    seconds: float


@dataclass(frozen=True)
class LeftToNumPy:
    """Hooked calls of one operation that were left to NumPy at the same places, seen or not."""

    # The operation, as the binding counts it: "cumsum", "compress" for
    # `x[mask]`, "ufunc" for a ufunc call or operator.
    operation: str
    # Where the binding declined them, in order.
    declined_at: tuple[Site, ...]
    # How many calls.
    calls: int


@dataclass(frozen=True)
class Usage:
    """What a profile recorded. Holds no array values and no file names, so it can be shared."""

    # The hotkernels release.
    version: str
    # The NumPy release.
    numpy_version: str
    # The Python release.
    python_version: str
    # The operating system and processor: "Darwin arm64", "Linux x86_64".
    platform: str
    # Whether hotkernels.install() was in effect when the profile ended.
    installed: bool
    # Whether the kernels that are not bit-identical to NumPy were installed.
    inexact: bool
    # WATCHED_MONITORING when calls were watched from Python, or
    # WATCHED_BINDING when only the binding recorded (Python 3.11).
    watched: str
    # Seconds the profile ran for.
    seconds: float
    # Every call seen, the most time first. Empty when only the binding recorded.
    calls: tuple[CallRecord, ...]
    # Every hooked call left to NumPy, by operation and place, the most calls first.
    left_to_numpy: tuple[LeftToNumPy, ...]
    # Calls each kernel took during the profile, by kernel name; kernels that
    # took none are left out.
    kernel_calls: dict[str, int]
    # Calls left to NumPy that the binding could not keep, its table being
    # full; normally 0.
    not_kept: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the profile as plain data, in the layout `save` writes.

        Returns:
            A dictionary of JSON types, with a "format" field first.
        """
        return {"format": FORMAT_VERSION, **asdict(self)}

    def save(self, path: str | os.PathLike) -> None:
        """Write the profile to a JSON file, to attach to an issue.

        Args:
            path: Where to write it.
        """
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n")

    def __str__(self) -> str:
        """Render the profile as tables."""
        return render(self)


class Profile:
    """A profile of NumPy calls, recorded while its `with` block runs.

    Use `hotkernels.profile()`. After the block, `usage` holds what was
    recorded, and `save()` and `print()` give it.
    """

    def __init__(self) -> None:
        """Make a profile that has not started."""
        # What was recorded, once the block has ended.
        self.usage: Usage | None = None
        # The binding, or None where it is not built.
        self._binding = None
        # The kernels' call counters when the profile started.
        self._taken_before: dict[str, int] = {}
        # The watcher of Python calls, or None without sys.monitoring.
        self._watcher: _Watcher | None = None
        # time.perf_counter() when the profile started.
        self._started = 0.0

    def __enter__(self) -> Profile:
        """Start recording.

        Returns:
            This profile.

        Raises:
            RuntimeError: Another profile runs, in this process or by another
                tool that holds every sys.monitoring identifier.
        """
        with _lock:
            global _running
            if _running:
                raise RuntimeError("a hotkernels profile is already running")
            self._binding = _load_binding()
            if self._binding is not None:
                self._taken_before = self._binding.counters()[0]
                self._binding.set_profiling(True)
            if can_watch():
                self._watcher = _Watcher(self._binding)
                try:
                    self._watcher.start()
                except Exception:
                    if self._binding is not None:
                        self._binding.set_profiling(False)
                    raise
            _running = True
            self._started = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        """Stop recording and put together what was recorded.

        Args:
            exc_info: The exception that ended the block, if any. It is not
                suppressed.
        """
        global _running
        with _lock:
            seconds = time.perf_counter() - self._started
            records: dict[tuple, list[int]] = {}
            monitored = self._watcher is not None
            if self._watcher is not None:
                self._watcher.stop()
                records = self._watcher.records
                self._watcher = None
            passes, not_kept, taken = [], 0, {}
            if self._binding is not None:
                self._binding.set_profiling(False)
                passes, not_kept = self._binding.profile_passes()
                after = self._binding.counters()[0]
                taken = {name: after[name] - self._taken_before.get(name, 0) for name in after
                         if after[name] > self._taken_before.get(name, 0)}
            _running = False
        self.usage = _build(seconds, monitored, records, passes, not_kept, taken)

    def save(self, path: str | os.PathLike) -> None:
        """Write what was recorded to a JSON file.

        Args:
            path: Where to write it.

        Raises:
            RuntimeError: The profile has not ended.
        """
        self._ended().save(path)

    def __str__(self) -> str:
        """Render what was recorded as tables, or say that the profile has not ended."""
        if self.usage is None:
            return "hotkernels profile: running or not started"
        return str(self.usage)

    def _ended(self) -> Usage:
        """Return what was recorded.

        Returns:
            The usage.

        Raises:
            RuntimeError: The profile has not ended.
        """
        if self.usage is None:
            raise RuntimeError("the profile has not ended: save it after its with block")
        return self.usage


# Whether a profile runs, and the lock that guards starting and ending one.
_running = False
_lock = threading.Lock()


def can_watch() -> bool:
    """Say whether this Python can watch calls: whether it has sys.monitoring, which came in 3.12."""
    return hasattr(sys, "monitoring")


def _load_binding():
    """Return the extension module, or None where it is not built or cannot load."""
    try:
        return importlib.import_module(BINDING_MODULE)
    except ImportError:
        return None


# ------------------------------------------------------------- the watcher

class _Watcher:
    """Watches calls made from Python with sys.monitoring and keeps NumPy's.

    A call is watched from its CALL event to the event of its return:
    C_RETURN or C_RAISE for a callable written in C, which nearly all of
    NumPy's are, and PY_RETURN or PY_UNWIND for one written in Python, whose
    code gets PY_START and PY_RETURN locally while PY_UNWIND is enabled
    globally (CPython rejects PY_UNWIND as a local event). A call site whose
    call is not NumPy's, or that is inside NumPy, is switched off for the rest
    of the profile (`sys.monitoring.DISABLE`), which is what keeps the cost of
    the rest of the program low; a site that calls NumPy only after calling
    something else there is therefore not seen.
    """

    def __init__(self, binding) -> None:
        """Make a watcher that has not started.

        Args:
            binding: The extension module, asked what became of each call,
                or None where it is not built.
        """
        # The extension module, or None.
        self.binding = binding
        # (name, kind, caller, argument's fields, binding's outcome) -> [calls, nanoseconds].
        self.records: dict[tuple, list[int]] = {}
        # The sys.monitoring tool identifier in use, once started.
        self.tool: int | None = None
        # Code objects of NumPy functions written in Python that have their
        # local start and return events switched on.
        self.python_codes: set[types.CodeType] = set()
        # Callable -> (name, kind), for the callables that live as long as NumPy does.
        self.names: dict[Any, tuple[str, str]] = {}
        # Code object -> who its calls are made by, or None for NumPy's and hotkernels' own code.
        self.callers: dict[types.CodeType, str | None] = {}
        # Thread identifier -> the thread's calls under way, the innermost
        # last. A dictionary: reading a threading.local attribute costs several
        # times as much, on every call watched.
        self.stacks: dict[int, list] = {}
        # Thread identifier -> pending Python call between CALL and PY_START.
        # Opening the stack and binding slot only on PY_START prevents calls
        # that fail argument binding (raising TypeError before entering the
        # function body) from leaking an unclosed entry.
        self.pending: dict[int, tuple] = {}
        # Where installed packages are, and the standard library, for `_caller`.
        self.package_dirs = _PACKAGE_DIRS
        self.stdlib_dir = sysconfig.get_paths()["stdlib"] + os.sep

    def start(self) -> None:
        """Claim a sys.monitoring tool identifier and switch the events on.

        Raises:
            RuntimeError: Every identifier is taken by other tools.
        """
        monitoring = sys.monitoring
        events = monitoring.events
        tool = next((tool for tool in TOOL_IDS if monitoring.get_tool(tool) is None), None)
        if tool is None:
            raise RuntimeError("every sys.monitoring tool identifier is in use")
        monitoring.use_tool_id(tool, TOOL_NAME)
        self.tool = tool
        monitoring.register_callback(tool, events.CALL, self._on_call)
        monitoring.register_callback(tool, events.C_RETURN, self._on_return)
        monitoring.register_callback(tool, events.C_RAISE, self._on_return)
        monitoring.register_callback(tool, events.PY_START, self._on_python_start)
        monitoring.register_callback(tool, events.PY_RETURN, self._on_python_return)
        monitoring.register_callback(tool, events.PY_UNWIND, self._on_python_return)
        # Sites switched off by an earlier profile, or by another tool, start
        # out on again; another tool's switch them off again at their next call.
        monitoring.restart_events()
        monitoring.set_events(tool, events.CALL | events.C_RETURN | events.C_RAISE | events.PY_UNWIND)

    def stop(self) -> None:
        """Switch the events off, drop cached references, and give the identifier back."""
        monitoring = sys.monitoring
        events = monitoring.events
        monitoring.set_events(self.tool, events.NO_EVENTS)
        # Calls of this thread still under way, as when the block ends inside
        # a call NumPy made back into Python, are closed in the binding too,
        # so that a later profile on the thread starts with none open.
        if self.binding is not None:
            for _ in self.stacks.get(threading.get_ident(), ()):
                self.binding.profile_outcome()
        for code in self.python_codes:
            monitoring.set_local_events(self.tool, code, events.NO_EVENTS)
        for event in (events.CALL, events.C_RETURN, events.C_RAISE, events.PY_START,
                      events.PY_RETURN, events.PY_UNWIND):
            monitoring.register_callback(self.tool, event, None)
        self.python_codes.clear()
        self.names.clear()
        self.callers.clear()
        self.stacks.clear()
        self.pending.clear()
        monitoring.free_tool_id(self.tool)

    def _stack(self) -> list:
        """Return the calling thread's calls under way, innermost last."""
        thread = threading.get_ident()
        stack = self.stacks.get(thread)
        if stack is None:
            stack = self.stacks[thread] = []
        return stack

    def _on_call(self, code: types.CodeType, offset: int, callable_: Any, arg0: Any):
        """Start watching a call if it is NumPy's, or switch its site off.

        Args:
            code: The code the call is made from.
            offset: The call's position in that code.
            callable_: What is called.
            arg0: The first argument, `self` for a method; sys.monitoring.MISSING
                when there is none.

        Returns:
            sys.monitoring.DISABLE to switch the site off, else None.
        """
        caller = self.callers.get(code, False)
        if caller is False:
            caller = self.callers[code] = _caller(code.co_filename, self.package_dirs, self.stdlib_dir)
        named = self._name(callable_) if caller is not None else None
        if self.pending:
            self.pending.pop(threading.get_ident(), None)
        if named is None:
            return sys.monitoring.DISABLE
        py_code = _python_code(callable_)
        if py_code is not None:
            if py_code.co_flags & _NON_CALL_FLAGS:
                return None
            if py_code not in self.python_codes:
                self.python_codes.add(py_code)
                events = sys.monitoring.events
                sys.monitoring.set_local_events(self.tool, py_code, events.PY_START | events.PY_RETURN)
            argument = _describe(_first_argument(callable_, arg0))
            self.pending[threading.get_ident()] = (py_code, named, caller, argument, time.perf_counter_ns())
            return None
        if type(callable_) is types.MethodType:
            # A bound method wrapping a non-Python function (for example a Cython
            # method like Generator.random called with **) emits neither C_RETURN
            # nor PY_RETURN under CALL_FUNCTION_EX; do not leak an open slot.
            return None
        argument = _describe(_first_argument(callable_, arg0))
        stack = self._stack()
        # The binding keeps a watched call open for every entry of the stack,
        # opened here and closed in _end, so the two stay in step.
        if self.binding is not None:
            self.binding.profile_mark()
        stack.append([callable_, named, caller, argument, time.perf_counter_ns(), 1])
        return None

    def _on_python_start(self, code: types.CodeType, offset: int) -> None:
        """Open the watched call once a Python function or method body begins.

        Args:
            code: The function's code object.
            offset: Where execution starts in `code`.
        """
        pending = self.pending.pop(threading.get_ident(), None)
        stack = self._stack()
        if pending is not None and pending[0] is code:
            _, named, caller, argument, start = pending
            if self.binding is not None:
                self.binding.profile_mark()
            stack.append([code, named, caller, argument, start, 1])
        elif stack and stack[-1][0] is code:
            # A recursive internal call to the same code object: keep the outer
            # entry on the stack until its own return/unwind arrives.
            stack[-1][5] += 1

    def _on_return(self, code: types.CodeType, offset: int, callable_: Any, arg0: Any) -> None:
        """End the innermost call under way if it is this one, a callable written in C.

        Args:
            code: The code the call was made from.
            offset: The call's position in that code.
            callable_: What was called.
            arg0: The first argument.
        """
        self._end(callable_)

    def _on_python_return(self, code: types.CodeType, offset: int, value: Any) -> None:
        """End the innermost call under way if it is of this code, a NumPy function written in Python.

        Args:
            code: The function's code.
            offset: Where it returned or raised.
            value: What it returned, or the exception.
        """
        self._end(code)

    def _end(self, what: Any) -> None:
        """Record the innermost call under way if it is `what`.

        Args:
            what: The callable, or for a function written in Python its code.
        """
        end = time.perf_counter_ns()
        stack = self._stack()
        if not stack or stack[-1][0] is not what:
            return
        if stack[-1][5] > 1:
            stack[-1][5] -= 1
            return
        _, (name, kind), caller, argument, start, _ = stack.pop()
        outcome = self.binding.profile_outcome() if self.binding is not None else None
        record = self.records.get(key := (name, kind, caller, argument, outcome))
        if record is None:
            self.records[key] = [1, end - start]
        else:
            record[0] += 1
            record[1] += end - start

    def _name(self, callable_: Any) -> tuple[str, str] | None:
        """Name a callable as a user writes it, if it is NumPy's.

        Args:
            callable_: What is called.

        Returns:
            (name, kind), or None for what is not NumPy's.
        """
        long_lived = _lives_long(callable_)
        named = self.names.get(callable_) if long_lived else None
        if named is None:
            named = _name(callable_)
            if named is not None and long_lived:
                self.names[callable_] = named
        return named


def _python_code(callable_: Any) -> types.CodeType | None:
    """Return the code object of a plain Python function or bound method.

    Args:
        callable_: What is called.

    Returns:
        The code object when `callable_` executes Python bytecode, else None.
    """
    func = callable_.__func__ if type(callable_) is types.MethodType else callable_
    return func.__code__ if type(func) is types.FunctionType else None


def _first_argument(callable_: Any, arg0: Any) -> Any:
    """Return the receiver for a bound method, or `arg0` otherwise.

    Args:
        callable_: What is called.
        arg0: The first argument passed by `sys.monitoring`.

    Returns:
        The bound instance for instance methods called through a bound method
        object (so `m.max(**kw)` and `x.reshape(*shape)` describe `m` and `x`),
        otherwise `arg0`.
    """
    if type(callable_) in (types.MethodType, types.BuiltinFunctionType):
        owner = callable_.__self__
        if owner is not None and not isinstance(owner, (types.ModuleType, type)):
            return owner
    return arg0


def _collect_numpy_ufuncs() -> frozenset[np.ufunc]:
    """Collect ufunc objects currently defined on loaded `numpy` modules.

    Returns:
        Set of NumPy's own ufuncs, distinguishing them from ufuncs created at
        runtime by `np.frompyfunc` or defined by other packages.
    """
    ufuncs: set[np.ufunc] = set()
    for modname, mod in list(sys.modules.items()):
        if (modname == "numpy" or modname.startswith("numpy.")) and mod is not None:
            for value in vars(mod).values():
                if type(value) is UFUNC_TYPE:
                    ufuncs.add(value)
    return frozenset(ufuncs)


_NUMPY_UFUNCS = _collect_numpy_ufuncs()


def _is_frompyfunc(ufunc: np.ufunc) -> bool:
    """Say whether a ufunc looks like one created by `np.frompyfunc`.

    Args:
        ufunc: A `np.ufunc` instance.

    Returns:
        True when its name carries NumPy's vectorized suffix and its only loop
        signature maps object inputs to object outputs.
    """
    return (
        ufunc.__name__.endswith(FROMPYFUNC_SUFFIX)
        and ufunc.types == ["O" * ufunc.nin + "->" + "O" * ufunc.nout]
    )


def _lives_long(callable_: Any) -> bool:
    """Say whether a callable lives as long as NumPy does, so it can key a cache.

    Bound methods (including `types.BuiltinFunctionType` bound to an array
    instance such as `x.reshape`) and user-created `np.frompyfunc` ufuncs are
    ephemeral and would retain arrays or closures if cached.

    Args:
        callable_: What is called.

    Returns:
        True for NumPy's own ufuncs, dispatchers, method descriptors, plain
        functions, and module-level or unbound builtin functions.
    """
    kind = type(callable_)
    if kind is UFUNC_TYPE:
        return callable_ in _NUMPY_UFUNCS
    if kind is types.BuiltinFunctionType:
        owner = callable_.__self__
        return owner is None or isinstance(owner, types.ModuleType)
    return kind in _LONG_LIVED


# The types of callable `_lives_long` accepts unconditionally.
_LONG_LIVED = frozenset({DISPATCHER_TYPE, types.FunctionType, types.MethodDescriptorType})


def _from_numpy(module: Any) -> bool:
    """Say whether a module name is NumPy's.

    Args:
        module: A `__module__` value, which may be None or not a string.

    Returns:
        True for "numpy" and its submodules.
    """
    return isinstance(module, str) and (module == "numpy" or module.startswith("numpy."))


def _public(module: str) -> str:
    """Give the prefix a user writes for a NumPy module: "np.", "np.linalg.", "np.random.".

    Private modules, whose names start with an underscore, are left out:
    `numpy._core.fromnumeric` is "np.", `numpy.random._generator` "np.random.".

    Args:
        module: A NumPy module's name.

    Returns:
        The prefix, ending in a dot.
    """
    parts = ["np"]
    for part in module.split(".")[1:]:
        if part.startswith("_"):
            break
        parts.append(part)
    return ".".join(parts) + "."


def _name(callable_: Any) -> tuple[str, str] | None:
    """Name a callable as a user writes it, if it is NumPy's.

    Never exposes the name of a user function passed to `np.vectorize` or
    `np.frompyfunc`, and never lets an error from a callable's `__getattr__`
    escape into the caller's program.

    Args:
        callable_: What is called.

    Returns:
        (name, kind), or None for what is not NumPy's, a NumPy type among
        them: `np.float64(1)` makes a number, it is not a call this report is about.
    """
    kind = type(callable_)
    if kind is UFUNC_TYPE:
        if callable_ in _NUMPY_UFUNCS:
            return "np." + callable_.__name__, UFUNC
        if _is_frompyfunc(callable_):
            return FROMPYFUNC_NAME, UFUNC
        if _from_numpy(getattr(callable_, "__module__", None)):
            return "np." + callable_.__name__, UFUNC
        return None
    if kind is DISPATCHER_TYPE:
        return (_public(callable_.__module__) + callable_.__name__, FUNCTION) if _from_numpy(callable_.__module__) else None
    if isinstance(callable_, np.vectorize):
        return VECTORIZE_NAME, FUNCTION
    if isinstance(callable_, type):
        return None
    if (
        kind not in _INSPECTABLE_CALLABLE_TYPES
        and kind.__name__ != _CYTHON_FUNCTION_TYPE_NAME
        and not _from_numpy(kind.__module__)
    ):
        return None
    try:
        name = getattr(callable_, "__name__", None)
        if not isinstance(name, str):
            return None
        owner_class = getattr(callable_, "__objclass__", None)
        if isinstance(owner_class, type):
            return (owner_class.__name__ + "." + name, METHOD) if _from_numpy(owner_class.__module__) else None
        owner = getattr(callable_, "__self__", None)
        if owner is not None and not isinstance(owner, types.ModuleType):
            owner_type = type(owner)
            return (owner_type.__name__ + "." + name, METHOD) if _from_numpy(owner_type.__module__) else None
        module = getattr(callable_, "__module__", None)
        if not _from_numpy(module):
            return None
        qualified = getattr(callable_, "__qualname__", name)
        if isinstance(qualified, str) and "." in qualified and "<" not in qualified:
            return qualified, METHOD
        return _public(module) + name, FUNCTION
    except Exception:  # A broken __getattr__ must never break the user's program.
        log.debug("could not inspect callable %s", kind.__name__, exc_info=True)
        return None


def _package_dirs() -> tuple[str, ...]:
    """Return the directories installed packages are in, each ending in a separator."""
    dirs = set(site.getsitepackages()) | {site.getusersitepackages()}
    dirs |= {sysconfig.get_paths()[key] for key in ("purelib", "platlib")}
    return tuple(sorted((d.rstrip(os.sep) + os.sep for d in dirs if d), key=len, reverse=True))


def _stdlib_dirs() -> tuple[str, ...]:
    """Return the standard library directories, each ending in a separator."""
    paths = sysconfig.get_paths()
    dirs = {paths[key].rstrip(os.sep) + os.sep for key in ("stdlib", "platstdlib") if paths.get(key)}
    return tuple(sorted(dirs, key=len, reverse=True))


_PACKAGE_DIRS = _package_dirs()
_STDLIB_DIRS = _stdlib_dirs()


def _type_name(kind: type, package_dirs: tuple[str, ...] = _PACKAGE_DIRS,
               stdlib_dirs: tuple[str, ...] = _STDLIB_DIRS) -> str:
    """Return a public name for `kind`, hiding names of classes from user code.

    Builtins, NumPy types, standard-library types and types from installed
    packages keep their names. Anything defined in the user's own code becomes
    `USER_ARRAY_TYPE` for an `ndarray` subclass or `USER_TYPE` otherwise.

    Args:
        kind: The Python type object to name.
        package_dirs: Directories holding installed packages, ending in `os.sep`.
        stdlib_dirs: Directories holding the standard library, ending in `os.sep`.

    Returns:
        The type name safe to record in a shared profile.
    """
    try:
        module = type.__getattribute__(kind, "__module__")
        if isinstance(module, str):
            if module == "builtins" or _from_numpy(module):
                return kind.__name__
            mod = sys.modules.get(module)
            filename = getattr(mod, "__file__", None) if mod is not None else None
            if isinstance(filename, str):
                if filename.startswith(package_dirs) or filename.startswith(stdlib_dirs):
                    return kind.__name__
            else:
                top = module.split(".", 1)[0]
                if top in sys.builtin_module_names or top in sys.stdlib_module_names:
                    return kind.__name__
        return USER_ARRAY_TYPE if issubclass(kind, np.ndarray) else USER_TYPE
    except Exception:
        log.debug("could not classify type", exc_info=True)
        return USER_TYPE


def _caller(filename: str, package_dirs: tuple[str, ...], stdlib_dir: str) -> str | None:
    """Say who makes the calls in a file, without naming the file.

    Args:
        filename: The file of the code that makes a call (`co_filename`).
        package_dirs: Where installed packages are (`_package_dirs`).
        stdlib_dir: Where the standard library is, ending in a separator.

    Returns:
        None for NumPy's and hotkernels' own code; the top-level name of an
        installed package; STANDARD_LIBRARY; or YOUR_CODE for anything else,
        a file of the user's own or code that is not in a file.
    """
    if filename.startswith((NUMPY_DIR, OWN_DIR)):
        return None
    if filename.startswith(FROZEN):
        return STANDARD_LIBRARY
    if filename.startswith(NOT_A_FILE):
        return YOUR_CODE
    for directory in package_dirs:
        if filename.startswith(directory):
            top = filename[len(directory):].split(os.sep, 1)[0]
            return top.removesuffix(".py")
    if filename.startswith(stdlib_dir):
        return STANDARD_LIBRARY
    return YOUR_CODE


def size_bucket(n: int) -> tuple[int, int | None]:
    """Return the bucket an element count falls in.

    Args:
        n: The element count, 0 or more.

    Returns:
        (fewest, most) elements of the bucket: (0, 0) for an empty array,
        then powers of SIZE_BASE up to SIZE_LAST, whose bucket has no most (None).
    """
    if n == 0:
        return 0, 0
    if n >= SIZE_LAST:
        return SIZE_LAST, None
    # The largest power of four not above n: 4^k has bit length 2k + 1.
    low = SIZE_BASE ** ((n.bit_length() - 1) // 2)
    return low, low * SIZE_BASE - 1


def _describe(obj: Any) -> tuple:
    """Describe a call's first argument without its values, quickly.

    It runs inside every call the profiler watches, so it keeps what is
    cheapest to read and `_argument` turns it into an Argument once the
    profile has ended: the type and the dtype objects, not their names (a
    dtype's name takes NumPy longer to make than the rest of this together),
    and the bit length of the element count, not its bucket. Never raises: an
    object that cannot be described is described by its type alone.

    Args:
        obj: The argument, or sys.monitoring.MISSING.

    Returns:
        (type, dtype or None, bit length of the element count or None,
        layout, number of dimensions or None).
    """
    kind = type(obj)
    try:
        if isinstance(obj, np.ndarray):
            ndim = obj.ndim
            if ndim == 0:
                layout = ZERO_DIMENSIONAL
            else:
                flags = obj.flags
                layout = C_ORDER if flags.c_contiguous else F_ORDER if flags.f_contiguous else STRIDED
            return kind, obj.dtype, obj.size.bit_length(), layout, ndim
        if isinstance(obj, np.generic):
            return kind, obj.dtype, None, "", None
    except Exception:  # A subclass may break any of these; the type is still known.
        log.debug("could not describe a %s", kind.__name__, exc_info=True)
    return kind, None, None, "", None


def _argument(described: tuple) -> Argument:
    """Turn what `_describe` kept into an Argument.

    Args:
        described: The tuple `_describe` returned.

    Returns:
        The argument's description.
    """
    kind, dtype, bits, layout, ndim = described
    size = None if bits is None else size_bucket((1 << bits) - 1 if bits else 0)
    return Argument(_type_name(kind), "" if dtype is None else dtype.name, size, layout, ndim)


# ------------------------------------------------------------ the result

def _decline_table() -> dict[str, dict[str, dict[str, str]]]:
    """Read the build-time table of the places where hooks decline calls.

    Returns:
        File -> line, as a string -> {"function", "condition"}. Empty where
        the package was built without its extension.
    """
    table = resources.files(__package__).joinpath(DECLINE_TABLE)
    return json.loads(table.read_text()) if table.is_file() else {}


def _sites(trail: tuple[tuple[str, int], ...], table: dict) -> tuple[Site, ...]:
    """Turn the binding's (file, line) pairs into described places.

    Args:
        trail: The pairs, in the order the binding met them.
        table: The table of `_decline_table`.

    Returns:
        One Site per pair. A place the table lacks has an empty function and
        condition.
    """
    sites = []
    for file, line in trail:
        entry = table.get(file, {}).get(str(line), {})
        sites.append(Site(file, line, entry.get("function", ""), entry.get("condition", "")))
    return tuple(sites)


def _build(seconds: float, monitored: bool, records: dict[tuple, list[int]],
           passes: list[tuple[str, tuple, int]], not_kept: int, taken: dict[str, int]) -> Usage:
    """Put together what a profile recorded.

    Args:
        seconds: How long the profile ran.
        monitored: Whether calls were watched from Python.
        records: The watcher's records: (name, kind, caller, the
            argument's fields, outcome) -> [calls, nanoseconds], with the outcome as the binding
            gives it, (taken, kernel or operation, trail), or None.
        passes: The binding's calls left to NumPy: (operation, trail, calls).
        not_kept: Calls left to NumPy that the binding could not keep.
        taken: Calls each kernel took during the profile.

    Returns:
        The usage, calls by time and left calls by count, the most first.
    """
    from . import __version__, _state  # The installation's state: imported here, as the package imports this module.

    table = _decline_table()
    calls = []
    for (name, kind, caller, argument, outcome), (count, nanoseconds) in records.items():
        if outcome is None:
            result, served_by, declined_at = NO_HOOK, "", ()
        else:
            was_taken, served_by, trail = outcome
            result = TAKEN if was_taken else LEFT
            declined_at = () if was_taken else _sites(trail, table)
        calls.append(CallRecord(name, kind, caller, _argument(argument), result, served_by, declined_at, count,
                                nanoseconds / NANOSECONDS))
    calls.sort(key=lambda call: (-call.seconds, call.name))
    left = [LeftToNumPy(operation, _sites(trail, table), count) for operation, trail, count in passes]
    left.sort(key=lambda entry: (-entry.calls, entry.operation))
    return Usage(
        version=__version__,
        numpy_version=np.__version__,
        python_version=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        installed=_state.installed,
        inexact=_state.inexact,
        watched=WATCHED_MONITORING if monitored else WATCHED_BINDING,
        seconds=seconds,
        calls=tuple(calls),
        left_to_numpy=tuple(left),
        kernel_calls=dict(sorted(taken.items(), key=lambda item: (-item[1], item[0]))),
        not_kept=not_kept,
    )


def _count(value: int) -> str:
    """Format a count with thousands separators."""
    return f"{value:,}"


def _duration(seconds: float) -> str:
    """Format a duration in the unit that suits it: "12.3 ms", "4.1 us", "1.20 s".

    Args:
        seconds: The duration.

    Returns:
        The text.
    """
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds * 1e6:.1f} us"


def _size(size: tuple[int, int | None] | None) -> str:
    """Format a size bucket: "1,024-4,095", "16,777,216+", "0".

    Args:
        size: The bucket, as in Argument.size.

    Returns:
        The text; empty for None.
    """
    if size is None:
        return ""
    low, high = size
    if high is None:
        return f"{low:,}+"
    return f"{low:,}" if low == high else f"{low:,}-{high:,}"


def render(usage: Usage) -> str:
    """Render a profile through its template.

    Jinja is imported here, so that a program that never prints a profile
    never loads it.

    Args:
        usage: What a profile recorded.

    Returns:
        The tables as text, without a trailing newline.
    """
    from jinja2 import Environment, FileSystemLoader, StrictUndefined

    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(ljust=str.ljust, rjust=str.rjust, count=_count, duration=_duration, size=_size)
    return env.get_template(USAGE_TEMPLATE).render(
        usage=usage, rows=usage.calls[:PRINTED_ROWS], more=max(0, len(usage.calls) - PRINTED_ROWS),
        your_code=YOUR_CODE, taken=TAKEN, left=LEFT, monitoring=WATCHED_MONITORING,
    ).rstrip("\n")
