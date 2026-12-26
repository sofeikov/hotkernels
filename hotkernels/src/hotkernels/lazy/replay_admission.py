"""Decides which functions replay may trace, and builds the namespace the traced call runs in.

A tape may stand in for a function only when everything the function does is on
the tape or fixed by a guard. Two checks here make sure of it, before a trace
and during one:

- `code_facts` reads the bytecode and refuses what a tape cannot express: an
  assignment to a global, a caught exception, a test of identity between two
  objects.
- `TraceNamespace` resolves every global name the function can load, and gives
  the traced call a dictionary of its own that holds only safe objects. A name
  that refers to anything else gets an `_Unsafe` stand-in, which stops the
  trace before the real object is touched.

The rules and the reasons are in `docs/replay-safety-design.md`.
"""
from __future__ import annotations

import builtins
import dis
import inspect
import sys
import types
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np

from .namespace import LazyNumPy
from .replay_ir import _replay, _TraceAbort

# Bytecode instructions that a traced function may contain. An instruction that
# is not here, such as one added by a later Python, refuses the function.
ALLOWED_OPNAMES = frozenset({
    "BINARY_OP", "BINARY_SLICE", "BINARY_SUBSCR", "BUILD_CONST_KEY_MAP", "BUILD_LIST",
    "BUILD_MAP", "BUILD_SET", "BUILD_SLICE", "BUILD_STRING", "BUILD_TUPLE", "CACHE", "CALL",
    "CALL_FUNCTION_EX", "CALL_INTRINSIC_1", "CALL_KW", "COMPARE_OP", "CONTAINS_OP",
    "CONVERT_VALUE", "COPY", "COPY_FREE_VARS", "DELETE_FAST", "DELETE_SUBSCR", "DICT_MERGE",
    "DICT_UPDATE", "END_FOR", "EXTENDED_ARG", "FORMAT_SIMPLE", "FORMAT_VALUE",
    "FORMAT_WITH_SPEC", "FOR_ITER", "GET_ITER", "IS_OP", "JUMP_BACKWARD",
    "JUMP_BACKWARD_NO_INTERRUPT", "JUMP_FORWARD", "KW_NAMES", "LIST_APPEND", "LIST_EXTEND",
    "LOAD_ASSERTION_ERROR", "LOAD_ATTR", "LOAD_CLOSURE", "LOAD_COMMON_CONSTANT", "LOAD_CONST",
    "LOAD_DEREF", "LOAD_FAST", "LOAD_FAST_AND_CLEAR", "LOAD_FAST_BORROW",
    "LOAD_FAST_BORROW_LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_LOAD_FAST", "LOAD_GLOBAL",
    "LOAD_SMALL_INT", "MAKE_CELL", "MAKE_FUNCTION", "MAP_ADD", "NOP", "NOT_TAKEN", "POP_ITER",
    "POP_JUMP_IF_FALSE", "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE", "POP_JUMP_IF_TRUE",
    "POP_TOP", "PUSH_NULL", "RAISE_VARARGS", "RERAISE", "RESUME", "RETURN_CONST",
    "RETURN_VALUE", "SET_ADD", "SET_FUNCTION_ATTRIBUTE", "SET_UPDATE", "STORE_ATTR",
    "STORE_DEREF", "DELETE_DEREF", "STORE_FAST", "STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST",
    "STORE_SLICE", "STORE_SUBSCR", "SWAP", "TO_BOOL", "UNARY_INVERT", "UNARY_NEGATIVE",
    "UNARY_NOT", "UNPACK_EX", "UNPACK_SEQUENCE",
})
# Further instructions of a generator expression inside a traced function.
GENERATOR_OPNAMES = frozenset({"RETURN_GENERATOR", "YIELD_VALUE"})
# Instructions that name a cell variable. They are safe only on the function's own cells.
CELL_WRITE_OPNAMES = frozenset({"STORE_DEREF", "DELETE_DEREF"})
# Arguments of CALL_INTRINSIC_1 that act on their operand alone: the conversion of a
# StopIteration in a generator, unary plus, and list to tuple.
ALLOWED_INTRINSICS = frozenset({
    "INTRINSIC_STOPITERATION_ERROR", "INTRINSIC_UNARY_POSITIVE", "INTRINSIC_LIST_TO_TUPLE",
})
# The names of CALL_INTRINSIC_1's arguments, which `dis` gives only as numbers.
_INTRINSIC_NAMES: tuple[str, ...] = tuple(getattr(dis, "_intrinsic_1_descs", ()))
# The one attribute a function may set: `arr.shape = ...`, which is recorded as a view.
ALLOWED_STORED_ATTRS = frozenset({"shape"})
# Objects there is one of. `x is None` means the same in the traced call; `a is b` does not.
IDENTITY_CONSTANTS = (None, True, False, Ellipsis)
# Loads of one local variable, as opposed to the instructions that combine two.
SINGLE_LOCAL_LOADS = frozenset({"LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK"})
# Instructions that make a container of the program's values, add to one or search one.
CONTAINER_INSTRUCTIONS = frozenset({
    "BUILD_LIST", "BUILD_MAP", "BUILD_CONST_KEY_MAP", "BUILD_SET", "BUILD_TUPLE", "CALL_FUNCTION_EX", "CONTAINS_OP",
    "DICT_MERGE", "DICT_UPDATE", "LIST_APPEND", "LIST_EXTEND", "MAP_ADD", "SET_ADD", "SET_UPDATE",
})
# Loads of an attribute or a method: the second is an instruction of its own in some versions of Python.
ATTRIBUTE_LOADS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})
# Methods that search a list or a tuple.
SEARCHING_METHODS = frozenset({"count", "index", "remove"})
# Builtins that make a container or search one. Two slices are compared as tuples are.
CONTAINER_BUILTINS = frozenset({"dict", "enumerate", "filter", "frozenset", "list", "map", "reversed", "set",
                                "slice", "sorted", "tuple", "zip"})
# Loads of a constant that may be the start of a `range`.
CONST_LOADS = frozenset({"LOAD_CONST", "LOAD_SMALL_INT"})

# Modules in which NumPy defines the functions that `numpy` exports. A function that was replaced in
# `numpy` before this module was imported is still the original there.
_NUMPY_HOMES = (
    "numpy._core", "numpy.lib._function_base_impl", "numpy.lib._index_tricks_impl", "numpy.lib._twodim_base_impl",
    "numpy.lib._type_check_impl",
)
# Names of `numpy` that a program may replace while others trace: the recorder uses none of them.
_NUMPY_UNUSED = frozenset({
    "fromfile", "fromregex", "genfromtxt", "load", "loadtxt", "save", "savetxt", "savez", "savez_compressed",
    "set_printoptions", "get_printoptions", "printoptions", "show_config", "show_runtime", "test",
})
# Names that old programs assign to, as in `np.bool = bool`. The recorder uses none of them, and a function that
# reads one is checked where it does.
_NUMPY_OLD_ALIASES = frozenset({"bool", "long", "ulong"})


def _genuine_numpy() -> dict[str, Any]:
    """List what `numpy` exports, without what a program has put there.

    Returns:
        Object by name.
    """
    homes = [vars(sys.modules[name]) for name in _NUMPY_HOMES if name in sys.modules]
    return {
        name: value for name, value in dict(vars(np)).items()
        if not name.startswith("__") and type(value) is not types.ModuleType and name not in _NUMPY_UNUSED
        and all(home.get(name, value) is value for home in homes)
    }


# NumPy's own objects by the name `numpy` exports them under. A test such as `value is np.sum` would
# compare with whatever a program has put in the place of `np.sum`.
GENUINE_NUMPY: dict[str, Any] = _genuine_numpy()
# One name for each of NumPy's functions, by the function's identity.
_NUMPY_FUNCTION_NAMES: dict[int, str] = {
    id(value): name for name, value in GENUINE_NUMPY.items()
    if callable(value) and not isinstance(value, (type, np.ufunc))
}
# Identities of the ufuncs that NumPy itself defines. Any other ufunc may run Python code, as those of
# `np.frompyfunc` do.
_NUMPY_UFUNCS = frozenset(
    id(value) for value in vars(sys.modules["numpy._core.umath"]).values() if type(value) is np.ufunc
)

# Builtins used as they are: each depends on its arguments alone and keeps nothing.
PURE_BUILTINS = frozenset({
    "abs", "all", "any", "complex", "dict", "divmod", "enumerate", "filter", "frozenset", "list",
    "map", "max", "min", "pow", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip",
})
# Builtins that have a recording form, which `TraceNamespace` is given by its caller.
RECORDED_BUILTINS = frozenset({"bool", "float", "int", "isinstance", "len", "range"})


@dataclass(frozen=True)
class CodeFacts:
    """What the bytecode of one function says, found once per code object."""

    # Why the code cannot be traced, or None when it can.
    refusal: str | None
    # Every global or builtin name that the code, or code nested in it, can load.
    global_names: frozenset[str]
    # Offsets of the calls of `range` whose result a `for` statement iterates over directly.
    loop_sites: frozenset[int]
    # Whether the code can put a number into a container or look for one in it. Python then compares by identity
    # first, which only a NaN shows.
    uses_containers: bool


# Facts of the code objects seen so far.
_FACTS: weakref.WeakKeyDictionary[types.CodeType, CodeFacts] = weakref.WeakKeyDictionary()


def clear_cache() -> None:
    """Forget the facts of every code object."""
    _FACTS.clear()


def _instructions(code: types.CodeType) -> list[dis.Instruction]:
    """List the instructions of a code object without cache entries and prefixes.

    Args:
        code: The code object to read.

    Returns:
        Its instructions in order.
    """
    return [ins for ins in dis.get_instructions(code) if ins.opname not in ("CACHE", "EXTENDED_ARG")]


def _instruction_refusal(
    ins: dis.Instruction,
    previous: dis.Instruction | None,
    code: types.CodeType,
) -> str | None:
    """Say why one instruction cannot be traced.

    Args:
        ins: The instruction.
        previous: The instruction before it, or None for the first.
        code: The code object both are in.

    Returns:
        The reason, or None when the instruction is safe.
    """
    name = ins.opname
    is_generator = bool(code.co_flags & 0x20)
    if name not in ALLOWED_OPNAMES and not (is_generator and name in GENERATOR_OPNAMES):
        return f"instruction {name}"
    if name in CELL_WRITE_OPNAMES and ins.argval in code.co_freevars:
        return f"assignment to the closure variable {ins.argval}"
    if name == "CALL_INTRINSIC_1":
        known = ins.arg is not None and ins.arg < len(_INTRINSIC_NAMES)
        if not known or _INTRINSIC_NAMES[ins.arg] not in ALLOWED_INTRINSICS:
            return f"intrinsic {ins.arg}"
    if name == "STORE_ATTR" and ins.argval not in ALLOWED_STORED_ATTRS:
        return f"assignment to the attribute {ins.argval}"
    if name == "LOAD_ATTR" and str(ins.argval).startswith("_"):
        return f"use of the attribute {ins.argval}"
    if name == "IS_OP":
        # Another path may jump here with its own object, as in `x is (y if flag else None)`.
        if (previous is None or previous.opname != "LOAD_CONST" or ins.is_jump_target
                or not any(previous.argval is const for const in IDENTITY_CONSTANTS)):
            return "a test of identity between two objects"
    return None


def _stack_depths(instrs: list[dis.Instruction]) -> dict[int, int]:
    """Find how many values are on the interpreter's stack before each instruction.

    Exception handlers are not followed, since a traced function catches nothing.

    Args:
        instrs: The instructions of one code object.

    Returns:
        Depth by instruction offset, for every instruction that can be reached.
    """
    index = {ins.offset: pos for pos, ins in enumerate(instrs)}
    depths: dict[int, int] = {}
    work = [(0, 0)]
    while work:
        pos, depth = work.pop()
        while pos < len(instrs) and instrs[pos].offset not in depths:
            ins = instrs[pos]
            depths[ins.offset] = depth
            arg = ins.arg if ins.opcode >= dis.HAVE_ARGUMENT else None
            if ins.opcode in dis.hasjrel or ins.opcode in dis.hasjabs:
                target = index.get(ins.argval)
                if target is not None:
                    work.append((target, depth + dis.stack_effect(ins.opcode, arg, jump=True)))
                if ins.opname.startswith("JUMP_"):
                    break
            if ins.opname in ("RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE"):
                break
            depth += dis.stack_effect(ins.opcode, arg, jump=False)
            pos += 1
    return depths


def _find_loop_sites(code: types.CodeType, instrs: list[dis.Instruction]) -> frozenset[int]:
    """Find the calls of `range` that a `for` statement iterates over directly.

    Only the local variables are compared between two iterations of a loop, so a
    loop whose state is also on the interpreter's stack does not count: a
    comprehension keeps its list there. Around a `for` statement the stack holds
    one iterator for each enclosing `for` statement and nothing else.

    Args:
        code: The code object.
        instrs: Its instructions.

    Returns:
        Offsets of the CALL instructions.
    """
    if code.co_flags & 0x20:
        return frozenset()
    depths = _stack_depths(instrs)
    spans = [(ins.offset, ins.argval) for ins in instrs if ins.opname == "FOR_ITER"]
    sites: set[int] = set()
    for pos in range(len(instrs) - 2):
        call, get_iter, for_iter = instrs[pos:pos + 3]
        if (call.opname, get_iter.opname, for_iter.opname) != ("CALL", "GET_ITER", "FOR_ITER"):
            continue
        enclosing = sum(1 for start, end in spans if start < call.offset < end)
        # Before FOR_ITER the loop's own iterator is on the stack too.
        if depths.get(for_iter.offset) == enclosing + 1:
            sites.add(call.offset)
    return frozenset(sites)


def code_facts(code: types.CodeType) -> CodeFacts:
    """Read what the admission rules need from a code object, once.

    Args:
        code: The code object of a function.

    Returns:
        Its facts, which cover the code nested in it.
    """
    cached = _FACTS.get(code)
    if cached is not None:
        return cached
    instrs = _instructions(code)
    names: set[str] = set()
    refusal: str | None = None
    uses_containers = code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS) != 0
    previous: dis.Instruction | None = None
    for ins in instrs:
        refusal = refusal or _instruction_refusal(ins, previous, code)
        if ins.opname == "LOAD_GLOBAL":
            names.add(ins.argval)
        uses_containers = (uses_containers or ins.opname in CONTAINER_INSTRUCTIONS
                           or ins.opname in ATTRIBUTE_LOADS and ins.argval in SEARCHING_METHODS)
        previous = ins
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            inner = code_facts(const)
            refusal = refusal or inner.refusal
            names |= inner.global_names
            uses_containers = uses_containers or inner.uses_containers
    sites = _find_loop_sites(code, instrs) if refusal is None else frozenset()
    uses_containers = uses_containers or not names.isdisjoint(CONTAINER_BUILTINS)
    facts = CodeFacts(refusal, frozenset(names), sites, uses_containers)
    _FACTS[code] = facts
    return facts


def _names_local(ins: dis.Instruction, name: str) -> bool:
    """Say whether an instruction reads or writes a local variable.

    Args:
        ins: The instruction.
        name: The variable.

    Returns:
        True when the instruction names it, alone or with another.
    """
    if ins.opcode not in dis.haslocal and ins.opcode not in dis.hasfree and "FAST" not in ins.opname:
        return False
    return name in ins.argval if isinstance(ins.argval, tuple) else ins.argval == name


def is_trip_count(code: types.CodeType, name: str) -> bool:
    """Say whether an argument is used only as the bound of loops over `range`.

    Such an argument may change between calls without a new trace. Every
    instruction that names it must load it as the single bound of `range(n)` or
    `range(0, n)`, and the result must go to a `for` statement.

    Args:
        code: The function's code object.
        name: The argument.

    Returns:
        True when the argument has no other use, and at least one of this kind.
    """
    facts = code_facts(code)
    if name in code.co_cellvars:
        return False
    instrs = _instructions(code)
    used = False
    for pos, ins in enumerate(instrs):
        if not _names_local(ins, name):
            continue
        if ins.opname not in SINGLE_LOCAL_LOADS or pos + 1 >= len(instrs):
            return False
        call = instrs[pos + 1]
        start = pos - 1
        n_args = 1
        if start > 0 and instrs[start].opname in CONST_LOADS:
            if type(instrs[start].argval) is not int or instrs[start].argval != 0:
                return False
            start -= 1
            n_args = 2
        if (start < 0 or instrs[start].opname != "LOAD_GLOBAL" or instrs[start].argval != "range"
                or call.offset not in facts.loop_sites or call.arg != n_args):
            return False
        used = True
    return used


def _refuse(name: str) -> Any:
    """Make a method that stops the trace.

    Args:
        name: The special method it stands for.

    Returns:
        A function that takes any arguments and raises `_TraceAbort`.
    """
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Stop the trace: the operation is not on the tape."""
        raise _TraceAbort(f"{name} on {type(self).__name__}")

    method.__name__ = name
    return method


# Special methods through which Python or NumPy can ask an object for its value.
VALUE_METHODS = (
    "__abs__", "__add__", "__and__", "__array__", "__bool__", "__bytes__", "__call__", "__ceil__",
    "__complex__", "__contains__", "__delitem__", "__divmod__", "__enter__", "__eq__", "__exit__",
    "__float__", "__floor__", "__floordiv__", "__format__", "__ge__", "__getitem__", "__gt__",
    "__hash__", "__iadd__", "__iand__", "__ifloordiv__", "__ilshift__", "__imatmul__", "__imod__",
    "__imul__", "__index__", "__int__", "__invert__", "__ior__", "__ipow__", "__irshift__",
    "__isub__", "__iter__", "__itruediv__", "__ixor__", "__le__", "__len__", "__lshift__",
    "__lt__", "__matmul__", "__mod__", "__mul__", "__ne__", "__neg__", "__next__", "__or__",
    "__pos__", "__pow__", "__radd__", "__rand__", "__rdivmod__", "__reduce_ex__", "__repr__",
    "__reversed__", "__rfloordiv__", "__rlshift__", "__rmatmul__", "__rmod__", "__rmul__",
    "__ror__", "__round__", "__rpow__", "__rrshift__", "__rshift__", "__rsub__", "__rtruediv__",
    "__rxor__", "__setitem__", "__str__", "__sub__", "__truediv__", "__trunc__", "__xor__",
    "__array_ufunc__", "__array_function__",
)


class FailClosed:
    """Base of the recording objects: every operation stops the trace unless a class records it.

    Python and NumPy have a default for many operations that a class leaves out.
    An f-string prints the object's address, `==` compares identity, and a truth
    test answers True. Each of those would put a wrong constant on the tape.
    """

    def __getattr__(self, name: str) -> Any:
        """Stop the trace at an attribute that no recording form exists for.

        Args:
            name: The attribute.
        """
        raise _TraceAbort(f"unsupported attribute {name} of {type(self).__name__}")


for _name in VALUE_METHODS:
    setattr(FailClosed, _name, _refuse(_name))


class RecordedType(FailClosed):
    """Recording form of a builtin type such as `float` or `list`.

    It can be called, given to `isinstance` and given to NumPy as a dtype. Its
    methods stop the trace: `list.append(args, x)` would change an argument
    without asking it.
    """

    def __init__(self, real: type, call: Any) -> None:
        """Wrap a type.

        Args:
            real: The builtin type.
            call: What a call of the type does in the traced call.
        """
        self.real = real
        self._call = call
        if real in (bool, int, float, complex):
            # NumPy reads this attribute where it expects a dtype.
            self.dtype = np.dtype(real)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Convert a value, or make a container.

        Args:
            *args: Positional arguments of the type.
            **kwargs: Keyword arguments of the type.

        Returns:
            What the recording form of the call gives.
        """
        return self._call(*args, **kwargs)


class _Unsafe(FailClosed):
    """Stand-in for an object that a tape can neither record nor guard."""

    def __init__(self, name: str) -> None:
        """Remember which name the stand-in replaces.

        Args:
            name: The global name, for the log.
        """
        object.__setattr__(self, "_name", name)

    def __getattribute__(self, name: str) -> Any:
        """Stop the trace before the real object's attribute is looked up.

        Args:
            name: The attribute.
        """
        if name == "__class__":
            return _Unsafe
        raise _TraceAbort(f"use of {object.__getattribute__(self, '_name')}.{name}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Stop the trace before the real object is changed.

        Args:
            name: The attribute.
            value: The new value.
        """
        raise _TraceAbort(f"assignment to {object.__getattribute__(self, '_name')}.{name}")


def is_immutable_value(value: Any) -> bool:
    """Say whether an object is a value that cannot change, so that a guard can fix it.

    Args:
        value: Any object.

    Returns:
        True for numbers, strings, None, NumPy scalars, dtypes and scalar types,
        and for tuples and frozen sets of those.
    """
    if value is None or value is Ellipsis or value is NotImplemented:
        return True
    if type(value) in (bool, int, float, complex, str, bytes):
        return True
    # The type decides, since `isinstance` asks an object for its `__class__`, which can run Python code.
    kind = type(value)
    if issubclass(kind, np.dtype):
        # The results of a tape have no metadata.
        return value.names is None and value.metadata is None
    if issubclass(kind, np.generic):
        return kind is np.dtype(kind).type and not issubclass(kind, (np.void, np.object_))
    if issubclass(kind, type):
        return issubclass(value, np.generic) and value.__module__ == "numpy"
    if kind in (tuple, frozenset):
        return all(is_immutable_value(item) for item in value)
    return False


def _numpy_function(value: Any) -> str | None:
    """Give the name under which `numpy` exports a function.

    The object is not touched: reading an attribute of it could run Python code.

    Args:
        value: An object found in a module's globals, such as after `from numpy import dot`.

    Returns:
        The public name, or None when the object is not one of NumPy's own functions.
    """
    return _NUMPY_FUNCTION_NAMES.get(id(value))


def is_numpy_ufunc(value: Any) -> bool:
    """Say whether an object is one of the ufuncs that `numpy` exports.

    Args:
        value: Any object.

    Returns:
        False for a ufunc of another library or of the program.
    """
    return id(value) in _NUMPY_UFUNCS


def check_numpy_is_genuine() -> None:
    """Stop the trace when a function of `numpy` has been replaced, for instance by `mock.patch`.

    The recorder calls NumPy itself, and would call the replacement.

    Raises:
        _TraceAbort: When `numpy` does not export its own objects.
    """
    now = vars(np)
    for name, value in GENUINE_NUMPY.items():
        if now.get(name) is not value and name not in _NUMPY_OLD_ALIASES:
            raise _TraceAbort(f"np.{name} has been replaced")


def numpy_module(value: Any) -> bool:
    """Say whether an object is `numpy`, or the lazy layer's stand-in for it.

    Args:
        value: Any object.

    Returns:
        False for a submodule, and for the stand-in of one.
    """
    return value is np or (type(value) is LazyNumPy and value._module is np)


def _has_plain_defaults(func: types.FunctionType) -> bool:
    """Say whether a helper's default values are all immutable.

    Args:
        func: A Python function.

    Returns:
        False when a default is an object that a call could change or a tape could not fix.
    """
    kwdefaults = func.__kwdefaults__ or {}
    return is_immutable_value(func.__defaults__) and all(is_immutable_value(v) for v in kwdefaults.values())


class TraceNamespace:
    """The globals of one traced call.

    Attributes:
        mapping: The dictionary that the traced copy of the function runs in.
        global_guards: `(name, object)` for each global whose value the traced
            call can see; the object is `NotImplemented` for a name that must stay absent.
        helper_guards: `(name, code, defaults, keyword defaults)` for each
            function that the traced call can run a copy of.
        bound_guards: Names of the globals that have a stand-in. The traced call
            can learn only that the name is bound, and not to `None`, `True`,
            `False` or `...`, so the guard needs no reference to the object.
        builtin_guards: `(name, object)` for each builtin the function can load.
        array_names: Names of global arrays, for the caller to wrap.
    """

    def __init__(self, func: types.FunctionType, f_globals: dict[str, Any], f_builtins: dict[str, Any],
                 proxy_np: Any, recorded_builtins: dict[str, Any]) -> None:
        """Resolve every name that the function and its helpers can load.

        Args:
            func: The function to trace.
            f_globals: The real globals of its module. They are read, never written.
            f_builtins: The builtins it sees.
            proxy_np: The recording form of `numpy`.
            recorded_builtins: Recording form of each name in `RECORDED_BUILTINS`.
        """
        # An empty dictionary, so that a name missing below is a NameError and not a real builtin.
        self.mapping: dict[str, Any] = {"__builtins__": {}}
        self.global_guards: list[tuple[str, Any]] = []
        self.helper_guards: list[tuple[str, types.CodeType, Any, Any]] = []
        self.bound_guards: list[str] = []
        self.builtin_guards: list[tuple[str, Any]] = []
        self.array_names: list[str] = []
        self._globals = f_globals
        self._builtins = f_builtins
        self._proxy_np = proxy_np
        self._recorded = recorded_builtins
        self._pending = sorted(code_facts(func.__code__).global_names)
        while self._pending:
            name = self._pending.pop()
            if name not in self.mapping:
                self._resolve(name)

    def _resolve(self, name: str) -> None:
        """Put the safe form of one name into the mapping, with the guards it needs.

        Args:
            name: A name that the traced code can load.
        """
        if name not in self._globals:
            self.global_guards.append((name, NotImplemented))
            if name not in self._builtins:
                return
            real = self._builtins[name]
            self.builtin_guards.append((name, real))
            genuine = getattr(builtins, name, None) is real
            if genuine and name in RECORDED_BUILTINS:
                self.mapping[name] = self._recorded[name]
            elif genuine and name in PURE_BUILTINS:
                self.mapping[name] = RecordedType(real, real) if isinstance(real, type) else real
            else:
                self.mapping[name] = _Unsafe(name)
            return
        value = self._globals[name]
        if type(value) is np.ndarray or _is_lazy_array(value):
            self.array_names.append(name)
            self.mapping[name] = _Unsafe(name)
            return
        safe = self._safe_form(value)
        if safe is not None or value is None:
            self.global_guards.append((name, value))
            self.mapping[name] = safe
        elif not self._resolve_helper(name, value):
            self.bound_guards.append(name)
            self.mapping[name] = _Unsafe(name)

    def _safe_form(self, value: Any) -> Any:
        """Choose what the traced call sees for a global that a guard can fix.

        Args:
            value: The real object, which is only looked at, never asked.

        Returns:
            The object itself, a recording form of it, or None when there is neither.
        """
        if numpy_module(value):
            return self._proxy_np
        # `NotImplemented` marks an absent name in the guards.
        if (is_immutable_value(value) and value is not NotImplemented) or is_numpy_ufunc(value):
            return value
        numpy_name = _numpy_function(value)
        return None if numpy_name is None else self._proxy_np.recording_function(numpy_name)

    def _resolve_helper(self, name: str, value: Any) -> bool:
        """Give the traced call a copy of a function of the same module.

        Args:
            name: The global's name.
            value: The real object.

        Returns:
            False when the object is not a function that can be copied.
        """
        if (type(value) is not types.FunctionType or value.__globals__ is not self._globals
                or value.__builtins__ is not self._builtins
                or value.__closure__ is not None or not _has_plain_defaults(value)):
            return False
        if _replay.code_is_monitored(value.__code__):
            raise _TraceAbort(f"{name} is watched by a tool of sys.monitoring")
        code, defaults = value.__code__, value.__defaults__
        kwdefaults = None if value.__kwdefaults__ is None else dict(value.__kwdefaults__)
        facts = code_facts(code)
        if facts.refusal is not None:
            return False
        self._pending.extend(facts.global_names)
        self.helper_guards.append((name, code, defaults, kwdefaults))
        self.mapping[name] = _Helper(self.rebind(value))
        return True

    def rebind(self, func: types.FunctionType) -> types.FunctionType:
        """Copy a function so that it runs in this namespace.

        Args:
            func: A function without a closure.

        Returns:
            A new function with the same code and defaults.
        """
        copy = types.FunctionType(func.__code__, self.mapping, func.__name__, func.__defaults__)
        copy.__kwdefaults__ = dict(func.__kwdefaults__) if func.__kwdefaults__ else None
        return copy


class _Helper(FailClosed):
    """Stand-in for a function of the same module: it can be called and is true, and nothing else.

    Each global name has a stand-in of its own. The guard compares what the
    function does and not which object it is, so `ACTIVATION == relu`, or a
    look-up of the function in a dictionary, stops the trace.
    """

    def __init__(self, copy: types.FunctionType) -> None:
        """Wrap a copy of the function.

        Args:
            copy: The function as `TraceNamespace.rebind` makes it.
        """
        self._copy = copy

    def __bool__(self) -> bool:
        """Give the truth value of every function, for `act = act or relu`."""
        return True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the copy.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            What the function returns.
        """
        return self._copy(*args, **kwargs)


def _is_lazy_array(value: Any) -> bool:
    """Say whether an object is an array of the lazy layer.

    Args:
        value: Any object.

    Returns:
        True for a `LazyArray`.
    """
    from . import array as lazy_array

    return issubclass(type(value), lazy_array.LazyArray)


class ReadOnlyDict(dict):
    """A dictionary argument in the traced call: it can be read, and a change stops the trace."""

    def __setitem__(self, key: Any, value: Any) -> None:
        """Accept only the write-back of `d[k] += v`, which stores the object already there.

        Args:
            key: The key.
            value: The new value.
        """
        if key in self and dict.__getitem__(self, key) is value:
            return
        raise _TraceAbort("assignment to an item of a dictionary argument")


class ReadOnlyList(list):
    """A list argument in the traced call: it can be read, and a change stops the trace."""


for _name in ("__delitem__", "__ior__", "clear", "pop", "popitem", "setdefault", "update"):
    setattr(ReadOnlyDict, _name, _refuse(_name))
for _name in ("__delitem__", "__setitem__", "__iadd__", "__imul__", "append", "clear", "extend",
              "insert", "pop", "remove", "reverse", "sort"):
    setattr(ReadOnlyList, _name, _refuse(_name))
