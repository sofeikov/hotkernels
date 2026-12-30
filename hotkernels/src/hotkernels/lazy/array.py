"""`LazyArray`: what the user holds. A handle on one node of the graph.

Every NumPy call that meets a lazy array arrives in this file, by one of
three roads: an operator or method of the class, `__array_ufunc__` (NumPy's
ufuncs, and an `ndarray`'s own operators), or `__array_function__` (NumPy's
functions). Each call then takes one of three paths:

- deferred: `rules.plan` accepts it, and a node joins the graph;
- made at once: NumPy makes the call on gathered operands, and the result is
  a lazy array that already has its values;
- a write: a node too, the array's contents after the write, when nothing
  outside the layer can know the array's memory; otherwise everything
  pending is computed first and NumPy writes in the memory.

`gather()` is the way to ask for values. Anything else that needs them
(`float(x)`, `if x > 0:`, `np.asarray(x)`, a library) gets them too: they are
computed on the spot and the log says so, once per line. An array made by a
strict stand-in raises `NotGathered` there instead.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import math
import operator
import sys
import threading
import warnings
import weakref
from dataclasses import dataclass
from types import FrameType, FunctionType
from typing import Any, Callable, Iterator

import numpy as np

from . import compressed, evaluate, explain, graph, record, rules
from .graph import Node, NotGathered, Trigger

try:
    # The quick road for writing a node, in C. The layer is the same without it; see `use_core`.
    import importlib as _importlib
    _core_mod = _importlib.import_module("hotkernels._core")
    _built_core = _core_mod if callable(getattr(_core_mod, "try_defer", None)) else None
except ImportError:
    _built_core = None

# The version of `_core.c` this file was written against. A module built from another is not used.
CORE_VERSION = 55
# Sentinel `Node.name` marking a plain `ndarray` wrapped by `LazyCallable` while `bare_arrays` is on,
# so deferred nodes snapshot it regardless of size.
_BARE_INPUT = "<bare>"
# Shape-only views that preserve C-contiguity, so a subsequent `reshape`/`ravel` on a base `Constant`
# is guaranteed to be a view sharing memory.
_CONTIGUOUS_PRESERVING_VIEWS = frozenset({np.reshape, np.ravel, np.squeeze, np.expand_dims})
# Positional index of `out` for C-implemented functions and `ndarray` methods whose signatures
# `inspect.signature()` cannot read on NumPy 2.3.x.
_FALLBACK_OUT_PLACES: dict[Callable[..., Any], int] = {
    np.ndarray.all: 2,
    np.ndarray.any: 2,
    np.ndarray.argmax: 2,
    np.ndarray.argmin: 2,
    np.ndarray.choose: 2,
    np.ndarray.dot: 2,
    np.ndarray.max: 2,
    np.ndarray.min: 2,
    np.ndarray.round: 2,
    np.ndarray.clip: 3,
    np.ndarray.compress: 3,
    np.ndarray.cumprod: 3,
    np.ndarray.cumsum: 3,
    np.ndarray.mean: 3,
    np.ndarray.prod: 3,
    np.ndarray.std: 3,
    np.ndarray.sum: 3,
    np.ndarray.take: 3,
    np.ndarray.var: 3,
    np.ndarray.trace: 5,
    np.dot: 2,
    np.concatenate: 2,
    np.is_busday: 4,
    np.busday_count: 5,
    np.busday_offset: 6,
}
if hasattr(np, "concat"):
    _FALLBACK_OUT_PLACES[np.concat] = 2

# NumPy functions that answer from the shape alone, and the attribute that answers each.
SHAPE_QUESTIONS = {np.shape: "shape", np.ndim: "ndim", np.size: "size"}
# NumPy functions that make a new array from the shape and element type of
# their first argument and from nothing else of it. They need no value.
SHAPED_LIKE = frozenset({np.zeros_like, np.ones_like, np.empty_like, np.full_like})
# NumPy functions that write into their first argument. With the functions of SENDING_FUNCTIONS they are every
# function NumPy dispatches to `__array_function__` that answers None (docs/lazy-design.md, "Every road out").
WRITING_FUNCTIONS = frozenset({np.copyto, np.putmask, np.place, np.put, np.fill_diagonal, np.put_along_axis})
# Methods of `ndarray` that write into the array they are called on.
# `byteswap` is handled explicitly because `byteswap(inplace=False)` returns a new array.
# `resize` is overridden explicitly on `LazyArray` while staying listed here for `ndarray` method classification.
WRITING_METHODS = frozenset({"sort", "fill", "put", "partition", "resize", "itemset", "setfield"})
# Methods of `ndarray` that give the values as Python data, or send them out of the program, and return nothing
# NumPy could make an array of: a value leaves by each. With `__reduce__`, `__reduce_ex__`, the conversions
# and the methods that write, they are the methods of `ndarray` whose answer is not an array (`methods.c`).
VALUE_METHODS = frozenset({"tolist", "item", "tobytes", "dumps", "tofile", "dump"})
# Methods of `ndarray` that change what NumPy says of the array's memory, not its values. Made on the computed array
# after everything pending, like a write, and the memory is known outside the layer from then on.
MEMORY_METHODS = frozenset({"setflags"})
# NumPy functions that give the values of their array arguments as Python data, or write them to a file. Found by
# calling every function NumPy dispatches to `__array_function__` and keeping those whose answer is a Python value
# or None and that do not write into an argument (docs/lazy-design.md, "Every road out").
SENDING_FUNCTIONS = frozenset({np.save, np.savez, np.savez_compressed, np.savetxt, np.allclose, np.array_equal,
                               np.array_equiv, np.array2string, np.array_repr, np.array_str, np.may_share_memory,
                               np.shares_memory})
# NumPy functions whose answer about an array follows from its shape and element type alone. They are asked of
# arrays of no memory with the same shape and element type (`rules.ghost`), and no value is computed.
TYPE_QUESTIONS = frozenset({np.result_type, np.can_cast, np.common_type, np.iscomplexobj, np.isrealobj,
                            np.einsum_path})
# What pickling a lazy array is called in the log, and what `pickle.loads` makes it from.
PICKLING = "Pickling"
UNPICKLED = "pickle.loads"
# The first protocol of pickle that hands the memory of an `ndarray` to a buffer callback instead of copying it.
OUT_OF_BAND_PROTOCOL = 5
# The protocol `__reduce__` stands for: `__reduce_ex__` of protocol 2, in-band, as `ndarray.__reduce__` is.
REDUCE_PROTOCOL = 2
# What DLPack's export is called in the log.
DLPACK = "DLPack export (np.from_dlpack and the like)"
# What NumPy's `ndarray` says of its device, to DLPack and to the array API: every array is on the CPU.
DLPACK_DEVICE = np.empty(0).__dlpack_device__()
DEVICE = np.empty(0).device
# The one ufunc method that writes into its first argument.
WRITING_UFUNC_METHOD = "at"
# `ndarray.view(dtype, type)`: its two parameters by name, in the order they are given by position.
VIEW_PARAMETERS = ("dtype", "type")
# The call a view made at once is counted and reported as.
VIEW_CALL = "ndarray.view"
# The index that `x.view()` is deferred as: `x[...]`, written as the tuple `_plain_item` reads, so that the view is
# one whose shape the layer knows without asking NumPy and an assignment through it is known to fit the same way.
WHOLE_INDEX = (Ellipsis,)


# In-place ufunc calls, `np.clip` and the roundings take `out=`; these functions are deferred as writes when they do.
OUT_FUNCTIONS = frozenset({np.clip, np.round, np.around})
# The parameter by which a NumPy function or a method of `ndarray` is given the array it writes its result into.
OUT = "out"
# The kinds of parameter that can be given by position. A parameter after `*args` cannot.
POSITIONAL_KINDS = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
# Functions that give one new array or number, which never shares memory with an argument, whatever they are
# given; `np.where` of one argument gives a tuple of such arrays, which the core makes lazy as the stand-in does. With
# small calls made at once (`at_once_below`) the C core calls one of these on small arrays that have their values
# without asking the rules: the result is an array of its own either way. `np.where(c, a, b)` on small arrays went
# to the rules in Python for it, 0.6 µs over NumPy's call where these take about 0.1.
FRESH_FUNCTIONS = frozenset({np.dot, np.matmul, np.sum, np.mean, np.max, np.min, np.prod, np.std, np.var, np.argmax,
                             np.argmin, np.copy, np.cumsum, np.any, np.all, np.outer, np.where})
# Functions the rules have no rule for, so that a call of one is never a node, and which give one new array or
# number that shares no memory with an argument when they are called without `out=`. A call of one is made at
# once on gathered operands (`_at_once`) and counted as outside the deferred set. With small calls made at once
# (`at_once_below`) the C core makes it, on arrays of any size that have their values, where the stand-in is called.
NEVER_DEFERRED = frozenset({np.clip, np.average})
# Element-by-element ufuncs of one output whose loop the C core calls itself for a small call, without NumPy's way to
# it (`call_loops`; docs/lazy-replay-design.md, stage 1). The core takes one only on arrays of one shape, in C order
# or of one dimension, of one of three element types, and only where the ufunc's table has a loop for exactly that
# type; every other call of these is NumPy's as before. A test holds each of them, on each type, to NumPy's call bit for bit.
BY_LOOP = frozenset({
    np.add, np.subtract, np.multiply, np.true_divide, np.floor_divide, np.remainder, np.fmod, np.power,
    np.negative, np.positive, np.absolute, np.fabs, np.square, np.sqrt, np.cbrt, np.reciprocal, np.sign,
    np.conjugate, np.maximum, np.minimum, np.fmax, np.fmin, np.hypot, np.arctan2, np.copysign,
    np.exp, np.exp2, np.expm1, np.log, np.log2, np.log10, np.log1p,
    np.sin, np.cos, np.tan, np.arcsin, np.arccos, np.arctan, np.sinh, np.cosh, np.tanh, np.arcsinh, np.arccosh, np.arctanh,
    np.floor, np.ceil, np.trunc, np.rint,
    np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal,
    np.logical_and, np.logical_or, np.logical_xor, np.logical_not, np.isnan, np.isinf, np.isfinite, np.signbit,
})
# What a recording calls an element read from an array that has its values, where it is an input of a later graph.
ELEMENT_SOURCE = "x[index]"
# The layout a write's copy of an array is given: the array's own, as far as NumPy can keep it. A write that
# NumPy makes in place leaves the array laid out as it was, and a later sum over it adds in that order.
KEPT_ORDER = "K"
# What the node of `x.shape = s` is called, and the length NumPy works out by itself in a shape.
SHAPE_ASSIGNMENT = "x.shape = s"
UNKNOWN_LENGTH = -1
# The types `_lazies_in` looks inside.
COLLECTIONS = (list, tuple, dict)
# NumPy functions `__array_function__` answers by a road of their own, before it tries to defer.
NEVER_DEFERRED_CHECK = None
def _compressed_set_op(func: Any, args: tuple, kwargs: dict) -> Any:
    """Fast-path `np.unique` / `np.isin` directly on settled `Dictionary`/`RLE` arrays."""
    if (func in (np.unique, np.isin) and args and type(args[0]) is LazyArray
            and not args[0]._node.pending
            and args[0]._node.rep in (compressed.RepKind.DICTIONARY, compressed.RepKind.RLE)
            and evaluate.compressed_eval is not None):
        node0 = args[0]._node
        # Pass `test_elements` as a plain array/scalar in kwargs-free args.
        clean_args = (node0,) + tuple(a._node if type(a) is LazyArray else a for a in args[1:])
        out_shape = node0.shape if func is np.isin else (graph.UNKNOWN_FLOOR,)
        out_dtype = np.dtype(np.bool_) if func is np.isin else node0.dtype
        dummy = graph.deferred(func, func.__name__, clean_args, kwargs,
                               out_shape, out_dtype, rules.INDEXING, node0.strict)
        if evaluate.compressed_eval(dummy, None):
            return LazyArray(dummy) if type(dummy.value) is not tuple else tuple(
                LazyArray(graph.leaf(part, f"np.{func.__name__}", strict=dummy.strict)) for part in dummy.value
            )
        graph.settle(dummy)
        # Call NumPy directly on the materialized value (avoids infinite recursion through `_at_once`).
        if func is np.unique:
            raw_vals = compressed.materialize_value(node0.value)
            out_u = np.unique(raw_vals, *args[1:], **kwargs)
            return LazyArray(graph.leaf(out_u, "np.unique", strict=node0.strict)) if type(out_u) is not tuple else tuple(
                LazyArray(graph.leaf(part, "np.unique", strict=node0.strict)) for part in out_u
            )
        return _at_once(func, f"np.{func.__name__}", args, kwargs)
    return None


HANDLED_APART = (frozenset(SHAPE_QUESTIONS) | SHAPED_LIKE | WRITING_FUNCTIONS | SENDING_FUNCTIONS | TYPE_QUESTIONS
                 | {np.nonzero, np.dstack, np.unique, np.isin})
# Element-by-element writes found to fit, remembered at most, before the memory is emptied.
FIT_MEMORY_LIMIT = 4096
# The kind of NumPy's element type for Python objects, whose deep copy copies each element.
OBJECT_KIND = "O"
# What a lazy array that holds its value alone keeps where a view keeps what it has seen: the kind and the
# strictness its node is to have, once something asks for the node. One tuple for each pair, made here once, so
# that such an array is one object and nothing else. In the order the C core reads them: by kind, then strictness.
# Entries `0..3` are unexposed `(kind, strict)` 2-tuples; entries `4..7` add `exposed=True`
# as a 3-tuple so views of exposed arrays preserve `exposed=True` without eagerly allocating a `_Cell`.
VALUED = (
    tuple((kind, strict) for kind in ("", graph.AT_ONCE) for strict in (False, True))
    + tuple((kind, strict, True) for kind in ("", graph.AT_ONCE) for strict in (False, True))
)
# The ufunc behind each in-place function of the `operator` module that `x op= y` on an array is NumPy's ufunc
# for, with `out=x`: what `s += v` is for a number, into which nothing is written, and the loop the C core may make
# the write by. `**=` is not among them: `ndarray.__ipow__` squares for an exponent of 2, as `**` does
# (`_binary`), so it is not made by the loop of `np.power`, which IN_PLACE_OPERATORS gives as its rule alone.
# `@=` is not element by element (`_in_place_at_once`).
IN_PLACE_UFUNCS = {operator.iadd: np.add, operator.isub: np.subtract, operator.imul: np.multiply,
                   operator.itruediv: np.true_divide, operator.ifloordiv: np.floor_divide,
                   operator.imod: np.remainder, operator.iand: np.bitwise_and, operator.ior: np.bitwise_or,
                   operator.ixor: np.bitwise_xor, operator.ilshift: np.left_shift,
                   operator.irshift: np.right_shift}
# Every in-place operator `ndarray` has that is deferred as a write: by its method's name, the function of the
# `operator` module, the operator as the node and the log name it, and the ufunc that gives its rule.
IN_PLACE_OPERATORS = {
    "__iadd__": (operator.iadd, "x += y", np.add), "__isub__": (operator.isub, "x -= y", np.subtract),
    "__imul__": (operator.imul, "x *= y", np.multiply), "__itruediv__": (operator.itruediv, "x /= y", np.true_divide),
    "__ifloordiv__": (operator.ifloordiv, "x //= y", np.floor_divide),
    "__imod__": (operator.imod, "x %= y", np.remainder), "__ipow__": (operator.ipow, "x **= y", np.power),
    "__iand__": (operator.iand, "x &= y", np.bitwise_and), "__ior__": (operator.ior, "x |= y", np.bitwise_or),
    "__ixor__": (operator.ixor, "x ^= y", np.bitwise_xor),
    "__ilshift__": (operator.ilshift, "x <<= y", np.left_shift),
    "__irshift__": (operator.irshift, "x >>= y", np.right_shift)}
# What `divmod(x, y)` is called in the counters and the log.
DIVMOD_CALL = "divmod"
# What `x @= y` is called: the one in-place operator of `ndarray` that is made at once (`_in_place_at_once`).
MATMUL_IN_PLACE = "x @= y"
# The function of the `operator` module for the ufunc of each binary operator: what a node calls when both operands
# are numbers. NumPy makes `x / y` on two scalars by the scalar's own operator, not by the ufunc: its warnings say
# "scalar divide" where the ufunc's say "divide", and a Python complex on the left answers itself, so `1j + x` is
# Python's `complex` for NumPy's float64, which is a `float`. The ufunc still gives the rule (`_binary`).
NUMBER_OPERATORS = {np.add: operator.add, np.subtract: operator.sub, np.multiply: operator.mul,
                    np.true_divide: operator.truediv, np.floor_divide: operator.floordiv, np.remainder: operator.mod,
                    np.power: operator.pow, np.bitwise_and: operator.and_, np.bitwise_or: operator.or_,
                    np.bitwise_xor: operator.xor, np.left_shift: operator.lshift,
                    np.right_shift: operator.rshift, np.less: operator.lt, np.less_equal: operator.le,
                    np.greater: operator.gt, np.greater_equal: operator.ge, np.equal: operator.eq,
                    np.not_equal: operator.ne}
# Those functions, as a node's operation: each gives a number when its operands have no dimensions (`_is_number`).
OPERATOR_FUNCTIONS = frozenset(NUMBER_OPERATORS.values())
# What an operand written in the program is when it is a number: Python's, and NumPy's scalars.
PLAIN_NUMBERS = (int, float, complex, np.generic)
# Built-in Python sequences that repeat when multiplied by a NumPy integer scalar via `sq_repeat`.
_PYTHON_SEQUENCES = (list, tuple, str, bytes, bytearray)
# The element type whose scalar is a Python `float`, which Python's complex combines with itself (`_binary`).
PYTHON_FLOAT = np.dtype(np.float64)

# Where each callable a call is made with takes `out` by position, counted from 0 with the array a method is
# called on as the first: `np.sum` and `ndarray.sum` at 3, `np.dot` at 2; None for one that takes no `out` by
# position. Filled as calls come, by `_out_place`, and for each method `_reduction` builds by the function that
# calls it. The C core reads the same dictionary (`out_places`) and leaves a callable that is not in it yet to
# the Python road, which puts it there.
_out_places: dict[Callable[..., Any], int | None] = {}
# The element-by-element writes that `_fits_elementwise` found to fit, by what
# `_fit_key` writes down of each. Only those: one that does not fit is made at
# once, or raises, and is looked at again every time.
_fitting: set[tuple] = set()
# The keys hold numbers of shapes, which mean nothing once that memory is emptied.
graph.spec_memory_emptied.append(_fitting.clear)
# The assignments through an index of pending arrays that `_assignment_fits` found to fit, by what
# `_assignment_key` writes down of each. Only those, as for `_fitting`, and within the same bound.
_assignable: set[tuple] = set()
graph.spec_memory_emptied.append(_assignable.clear)


@dataclass(eq=False, slots=True, weakref_slot=True)
class _Cell:
    """One array as NumPy knows it: memory that several lazy arrays may be looking at.

    A lazy array and every view made of it share a cell. A deferred write
    gives the cell a new node, and each of them reads the new contents.
    """

    # The node of the cell's contents now.
    node: Node
    # Cells of lazy arrays made by `np.reshape`/`np.ravel` (or doubtful indexing)
    # of this cell's, held weakly so dead reshapes are freed automatically with no leak.
    # None until there is one: most cells never have any.
    doubtful: weakref.WeakSet | None = None
    # True for the cell of such an array.
    doubted: bool = False
    # Weak reference to the source cell from which this cell was doubted,
    # allowing transitive chains to propagate doubts to every ancestor cell.
    doubt_source: weakref.ref | None = None

    def doubt(self, made: "LazyArray") -> None:
        """Note a cell that may share this cell's memory.

        Args:
            made: A lazy array made by `np.reshape` of this cell's, or by an index that may give a view of it.
        """
        target_cell = made._cell
        cell: _Cell | None = self
        seen: set[int] = set()
        while cell is not None and id(cell) not in seen:
            seen.add(id(cell))
            if cell.doubtful is None:
                cell.doubtful = weakref.WeakSet()
            cell.doubtful.add(target_cell)
            source_ref = cell.doubt_source
            cell = source_ref() if source_ref is not None else None
        target_cell.doubt_source = weakref.ref(self)

    def shared_in_doubt(self) -> bool:
        """Say whether a cell that may share this cell's memory is still alive."""
        if not self.doubtful:
            self.doubtful = None
            return False
        return True


@dataclass(eq=False, slots=True)
class _Step:
    """One view operation on the way from a cell's contents to a lazy array that is a view of them.

    It is never changed once made: a view and the views made of it share their steps.
    """

    # The view function, or `operator.getitem`.
    operation: Callable[..., Any]
    # What a node of it is called.
    name: str
    # The arguments after the array: the index, the axes.
    tail: tuple
    # Keyword arguments as written.
    kwargs: dict
    # Shape of the view.
    shape: tuple[int, ...]
    # Element type of the view.
    dtype: np.dtype
    # The line that wrote the view.
    origin: graph.Origin
    # True when the view's shape follows from the shape viewed and from whole
    # numbers written in the program, so `shape` is right for any array of
    # the cell's shape. False for a step whose arguments hold anything that
    # is read again each time the view is taken, and for one made of a shape
    # with a length that was not known.
    plain: bool = False

    def of(self, array: Any) -> Any:
        """Take the view of an array.

        Args:
            array: A computed array.

        Returns:
            NumPy's view of it.
        """
        return self.operation(array, *self.tail, **self.kwargs)


@dataclass(eq=False, slots=True)
class _Write:
    """What the node of a deferred write calls: a copy of what the array held, with the write made into it.

    A class and not a function made inside `_defer_write`, so that the C core can make one too.
    """

    # The view operations from the cell's contents to the array written into.
    steps: tuple
    # Makes the write: called with the part of the copy the target is a view of, then the operands' values.
    perform: Callable[..., Any]

    def __call__(self, old: np.ndarray, *values: Any) -> np.ndarray:
        """Copy what the array held and make the write into the copy.

        Args:
            old: The cell's contents before the write.
            *values: The values of what the write reads.

        Returns:
            The cell's contents after the write.
        """
        new = old.copy(order=KEPT_ORDER)
        view = new
        for step in self.steps:
            view = step.of(view)
        self.perform(view, *values)
        return new

    def in_place(self, old: np.ndarray, *values: Any) -> np.ndarray:
        """Make the write into the memory the array has: what `evaluate` calls when nothing reads the old contents again.

        Args:
            old: The cell's contents before the write, in an array nothing else will read.
            *values: The values of what the write reads.

        Returns:
            The same array, written into.
        """
        view = old
        for step in self.steps:
            view = step.of(view)
        self.perform(view, *values)
        return old


@dataclass(eq=False, slots=True)
class _Assign:
    """Makes `view[index] = assigned` for an index that holds no lazy array: what `_Write` performs for a plain assignment."""

    # The index as written between the brackets.
    index: Any

    def __call__(self, view: np.ndarray, assigned: Any) -> None:
        """Assign into the part of the copy the target is a view of.

        Args:
            view: That part.
            assigned: The value assigned.
        """
        view[self.index] = assigned


@dataclass(eq=False, slots=True)
class _Into:
    """Makes a call with its result written into `out=`: what `_Write` performs for `np.add(a, b, out=x)`."""

    # A ufunc, or one of OUT_FUNCTIONS.
    function: Callable[..., Any]

    def __call__(self, view: np.ndarray, *values: Any) -> None:
        """Make the call with its result written into the part of the copy the target is a view of.

        Args:
            view: That part.
            *values: The call's positional arguments, with values for lazy arrays.
        """
        self.function(*values, out=view)


def _set_shape(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return a view of an array in another shape, or fail as `array.shape = shape` fails.

    Args:
        array: A computed array.
        shape: The new shape, every length known.

    Returns:
        A view of the same memory. Never a copy: where `np.reshape` would
        copy, assigning a shape raises, and so does this.
    """
    view = array.view()
    view.shape = shape
    return view


def _resolved_shape(shape: Any, size: int) -> tuple[int, ...]:
    """Work out the shape an assignment to `.shape` asks for.

    Args:
        shape: What was assigned: a whole number or a sequence of them, at most one of them -1.
        size: How many elements the array has.

    Returns:
        The shape with the -1 replaced by the length that makes the sizes agree.

    Raises:
        ValueError: With NumPy's words, when no such shape holds `size` elements.
    """
    wanted = tuple(operator.index(length) for length in shape) if isinstance(shape, (tuple, list)) \
        else (operator.index(shape),)
    known = 1
    for length in wanted:
        if length != UNKNOWN_LENGTH:
            known *= length
    if wanted.count(UNKNOWN_LENGTH) > 1:
        raise ValueError("can only specify one unknown dimension")
    if UNKNOWN_LENGTH in wanted:
        if known == 0 or size % known:
            raise ValueError(f"cannot reshape array of size {size} into shape {wanted}")
        wanted = tuple(size // known if length == UNKNOWN_LENGTH else length for length in wanted)
    elif known != size:
        raise ValueError(f"cannot reshape array of size {size} into shape {wanted}")
    return wanted


def wrap(value: Any, source: str = "array", strict: bool = False, owned: bool = False) -> "LazyArray":
    """Make a lazy array of something that already has values.

    Args:
        value: A lazy array, which is returned as it is; or an `ndarray` or
            NumPy scalar, which is held by reference; or anything
            `np.asarray` accepts.
        source: What made the array, for a recording: "array", or the name
            of the stand-in's function, such as "np.zeros".
        strict: Whether the new array refuses to give its values without
            `gather()`. A lazy array that is passed in keeps what it has.
        owned: True when nothing outside the layer can know the array's
            memory: the stand-in has just made it. False for an array the
            user handed in, into which a write has to happen at once.

    Returns:
        A lazy array on a computed node.
    """
    if isinstance(value, LazyArray):
        return value
    if not isinstance(value, (np.ndarray, np.generic)):
        value = np.asarray(value)
    if owned and isinstance(value, np.ndarray) and (not value.flags.owndata or value.base is not None):
        owned = False
    return LazyArray(graph.leaf(value, source, strict=strict, exposed=not owned))


def wrap_compressed(value: Any, source: str = "array", strict: bool = False,
                    exposed: bool = False) -> "LazyArray":
    """Make a lazy array backed by an immutable compressed payload.

    Args:
        value: A compressed payload instance (`Bitmask`, `Constant`, `Arange`,
            `Broadcast`, `Repeat`, etc.).
        source: What made the array, for a recording (for example, "np.zeros").
        strict: Whether the array refuses to give its values without `gather()`.
        exposed: Whether the backing buffers may be known outside the layer
            (True for zero-copy external buffers such as Arrow arrays).

    Returns:
        A lazy array on a settled compressed node.
    """
    return LazyArray(graph.leaf(value, source, strict=strict, exposed=exposed, rep=int(value.rep)))


def from_dictionary(codes: np.ndarray, palette: np.ndarray, *,
                    shape: tuple[int, ...] | None = None,
                    palette_exact: bool = False,
                    sorted_palette: bool = False,
                    strict: bool = False,
                    exposed: bool = False) -> "LazyArray":
    """Wrap pre-encoded dictionary buffers (`codes`, `palette`) as a `LazyArray`.

    Args:
        codes: C-contiguous `uint8` or `uint16` code array.
        palette: 1D C-contiguous palette array.
        shape: Optional logical shape (defaults to `codes.shape`).
        palette_exact: True when every palette slot appears at least once in `codes`.
        sorted_palette: True when `palette` is sorted.
        strict: Raise `NotGathered` on escaping reads.
        exposed: Mark external zero-copy buffers read-only/exposed.

    Returns:
        A settled `Dictionary` `LazyArray`.
    """
    payload = compressed.Dictionary(codes, palette, shape=shape,
                                    palette_exact=palette_exact, sorted_palette=sorted_palette)
    return wrap_compressed(payload, "from_dictionary", strict=strict, exposed=exposed)


def from_rle(values: np.ndarray, run_ends: np.ndarray, *,
             shape: tuple[int, ...] | None = None,
             strict: bool = False,
             exposed: bool = False) -> "LazyArray":
    """Wrap Arrow-compatible Run-End Encoded buffers as a `LazyArray`.

    Args:
        values: 1D C-contiguous run values.
        run_ends: 1D strictly increasing cumulative end offsets (`int32`/`int64`).
        shape: Optional logical shape (defaults to `(run_ends[-1],)`).
        strict: Raise `NotGathered` on escaping reads.
        exposed: Mark external zero-copy buffers read-only/exposed.

    Returns:
        A settled `RLE` `LazyArray`.
    """
    payload = compressed.RLE(values, run_ends, shape=shape)
    return wrap_compressed(payload, "from_rle", strict=strict, exposed=exposed)


# Sentinel distinguishing a missing attribute from an attribute explicitly set to None.
_MISSING = object()
# NumPy `ndarray`'s default `__array_priority__`; foreign types with a higher priority take left binary operators.
_ARRAY_PRIORITY = 0.0
# Built-in operand types that never override NumPy binary operators via `__array_ufunc__` or `__array_priority__`.
_PLAIN_OPERAND_TYPES = (np.ndarray, int, float, bool, complex)
# Log and trigger label when iterating a pending 1-D lenient lazy array to yield NumPy scalars.
_ITER_1D = "Iteration over a 1-D array"
# Bits per byte in Arrow boolean bit buffers.
_ARROW_BITS_PER_BYTE = 8
# Maximum dictionary palette sizes for `uint8` and `uint16` compressed dictionary codes.
_ARROW_U8_MAX = 256
_ARROW_U16_MAX = 65_536


def _readonly_view(arr: np.ndarray) -> np.ndarray:
    """Return a zero-copy read-only NumPy view (`WRITEABLE = False`) of `arr`."""
    view = arr.view()
    view.flags.writeable = False
    return view


def _arrow_to_numpy(arrow_array: Any) -> np.ndarray:
    """Convert an Arrow array or duck-typed equivalent to a read-only NumPy `ndarray`.

    Args:
        arrow_array: A `pyarrow.Array`, duck-typed Arrow object with `to_numpy`,
            or array-like fallback.

    Returns:
        A read-only NumPy `ndarray` preserving nulls (e.g. `None` for nullable
        booleans, `NaN` for nullable floats).
    """
    if not hasattr(arrow_array, "to_numpy"):
        return _readonly_view(np.asarray(arrow_array))
    try:
        arr = arrow_array.to_numpy(zero_copy_only=False)
    except TypeError:
        arr = arrow_array.to_numpy()
    return _readonly_view(np.asarray(arr))


def _arrow_bool_to_bitmask(arrow_array: Any) -> compressed.Bitmask | None:
    """Convert a non-null Arrow boolean array (including sliced offsets) to a `Bitmask`.

    Args:
        arrow_array: A `pyarrow.BooleanArray` or duck-typed object exposing
            `buffers()`, `__len__`, and optional `offset` / `null_count`.

    Returns:
        A packed read-only `Bitmask` with trailing bits cleared, or None when
        the array has nulls or lacks a readable value buffer so the caller
        falls back to `_arrow_to_numpy`.
    """
    if int(getattr(arrow_array, "null_count", 0)) > 0:
        return None
    bufs = arrow_array.buffers()
    if len(bufs) < 2 or bufs[1] is None:
        return None
    n = len(arrow_array)
    if n == 0:
        empty = np.empty(0, dtype=np.uint64)
        empty.flags.writeable = False
        return compressed.Bitmask(empty, (0,), 0, clean=True)
    offset = int(getattr(arrow_array, "offset", 0))
    raw = np.frombuffer(bufs[1], dtype=np.uint8)
    nwords = compressed.word_count(n)
    nbytes_needed = (n + _ARROW_BITS_PER_BYTE - 1) // _ARROW_BITS_PER_BYTE
    byte_offset = offset // _ARROW_BITS_PER_BYTE
    bit_shift = offset % _ARROW_BITS_PER_BYTE
    padded = np.zeros(nwords * _ARROW_BITS_PER_BYTE, dtype=np.uint8)
    if bit_shift == 0:
        chunk = raw[byte_offset : byte_offset + nbytes_needed]
        copy_len = min(chunk.size, nbytes_needed)
        padded[:copy_len] = chunk[:copy_len]
    else:
        end_byte = (offset + n + _ARROW_BITS_PER_BYTE - 1) // _ARROW_BITS_PER_BYTE
        src = raw[byte_offset:end_byte]
        lo_len = min(nbytes_needed, src.size)
        lo = src[:lo_len] >> np.uint8(bit_shift)
        if src.size > 1:
            hi_len = min(lo_len, src.size - 1)
            lo[:hi_len] |= src[1 : 1 + hi_len] << np.uint8(_ARROW_BITS_PER_BYTE - bit_shift)
        padded[:lo_len] = lo
    words = padded.view(np.uint64)
    compressed._zero_tail(words, n)
    words.flags.writeable = False
    return compressed.Bitmask(words, (n,), n, clean=True)


def _arrow_rle_slice(values: np.ndarray, run_ends: np.ndarray, offset: int,
                     length: int) -> tuple[np.ndarray, np.ndarray]:
    """Slice Arrow Run-End Encoded `values` and `run_ends` to `[offset : offset + length]`.

    Arrow REE slices keep the un-sliced child `values` and `run_ends` buffers
    and record the logical window in the parent array's `offset` and length.

    Args:
        values: 1-D read-only NumPy view of run values.
        run_ends: 1-D read-only NumPy view of strictly increasing cumulative run ends.
        offset: Non-negative logical start index.
        length: Non-negative logical slice length.

    Returns:
        `(sliced_values, sliced_run_ends)` as read-only C-contiguous arrays
        whose last run end equals `length` (or empty arrays when `length == 0`).
    """
    if run_ends.dtype not in (np.dtype(np.int32), np.dtype(np.int64)) or not run_ends.flags.c_contiguous:
        run_ends = _readonly_view(np.ascontiguousarray(run_ends, dtype=np.int64))
    if not values.flags.c_contiguous:
        values = _readonly_view(np.ascontiguousarray(values))
    if length == 0:
        return _readonly_view(values[:0]), _readonly_view(run_ends[:0])
    if offset == 0 and run_ends.size > 0 and int(run_ends[-1]) == length:
        return values, run_ends
    stop = offset + length
    first = int(np.searchsorted(run_ends, offset, side="right"))
    last = int(np.searchsorted(run_ends, stop - 1, side="right"))
    sliced_values = _readonly_view(np.ascontiguousarray(values[first : last + 1]))
    sliced_ends = np.ascontiguousarray(run_ends[first : last + 1], dtype=np.int64) - np.int64(offset)
    sliced_ends[-1] = length
    sliced_ends.flags.writeable = False
    return sliced_values, sliced_ends


def from_arrow(arrow_array: Any, *, strict: bool = False) -> "LazyArray":
    """Zero-copy ingest an Arrow `DictionaryArray`, `RunEndEncodedArray`, or `BooleanArray`.

    Supports both real `pyarrow` arrays (without importing `pyarrow` eagerly)
    and duck-typed Arrow-compatible objects exposing `indices`/`dictionary`,
    `run_ends`/`values`, or `to_numpy`. External buffers are marked read-only
    and `exposed=True`. Arrays with nulls or unsupported layouts fall back to
    dense conversion via `to_numpy(zero_copy_only=False)`.

    Args:
        arrow_array: Arrow array or duck-typed equivalent to ingest.
        strict: Whether the returned `LazyArray` refuses escaping reads without `gather()`.

    Returns:
        A settled compressed or dense `LazyArray` with read-only exposed buffers.
    """
    if hasattr(arrow_array, "indices") and hasattr(arrow_array, "dictionary"):
        has_nulls = (
            int(getattr(arrow_array, "null_count", 0)) > 0
            or int(getattr(arrow_array.indices, "null_count", 0)) > 0
            or int(getattr(arrow_array.dictionary, "null_count", 0)) > 0
        )
        if not has_nulls:
            try:
                codes = _readonly_view(np.asarray(arrow_array.indices.to_numpy(zero_copy_only=True)))
                palette = _readonly_view(np.asarray(arrow_array.dictionary.to_numpy(zero_copy_only=True)))
            except Exception:
                codes = palette = None
            if (codes is not None and palette is not None
                    and palette.ndim == 1 and palette.size <= _ARROW_U16_MAX
                    and (codes.size == 0 or int(codes.min()) >= 0)):
                if not palette.flags.c_contiguous:
                    palette = _readonly_view(np.ascontiguousarray(palette))
                if codes.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)) or not codes.flags.c_contiguous:
                    code_dtype = np.uint8 if palette.size <= _ARROW_U8_MAX else np.uint16
                    codes = np.ascontiguousarray(codes.astype(code_dtype, copy=True))
                    codes.flags.writeable = False
                return from_dictionary(codes, palette, strict=strict, exposed=True)
        return wrap(_arrow_to_numpy(arrow_array), "from_arrow", strict=strict, owned=False)
    if hasattr(arrow_array, "run_ends") and hasattr(arrow_array, "values"):
        has_nulls = (
            int(getattr(arrow_array, "null_count", 0)) > 0
            or int(getattr(arrow_array.run_ends, "null_count", 0)) > 0
            or int(getattr(arrow_array.values, "null_count", 0)) > 0
        )
        if not has_nulls:
            try:
                run_ends = _readonly_view(np.asarray(arrow_array.run_ends.to_numpy(zero_copy_only=True)))
                values = _readonly_view(np.asarray(arrow_array.values.to_numpy(zero_copy_only=True)))
            except Exception:
                run_ends = values = None
            if run_ends is not None and values is not None and run_ends.ndim == 1 and values.ndim == 1:
                offset = int(getattr(arrow_array, "offset", 0))
                length = (len(arrow_array) if hasattr(arrow_array, "__len__")
                          else (int(run_ends[-1]) if run_ends.size else 0))
                sliced_values, sliced_ends = _arrow_rle_slice(values, run_ends, offset, length)
                return from_rle(sliced_values, sliced_ends, shape=(length,), strict=strict, exposed=True)
        return wrap(_arrow_to_numpy(arrow_array), "from_arrow", strict=strict, owned=False)
    if hasattr(arrow_array, "buffers") and str(getattr(arrow_array, "type", "")) == "bool":
        bitmask = _arrow_bool_to_bitmask(arrow_array)
        if bitmask is not None:
            return wrap_compressed(bitmask, "from_arrow", strict=strict, exposed=True)
    return wrap(_arrow_to_numpy(arrow_array), "from_arrow", strict=strict, owned=False)


# Byte widths of float dtypes that can be viewed as unsigned integer bit patterns.
_FLOAT_BIT_ITEMSIZES = (2, 4, 8)


def encode_dictionary(arr: Any, *, max_cardinality: int = 65_536, max_ratio: float = 0.05,
                      probe_size: int = 4_096, strict: bool = False) -> "LazyArray":
    """Opt-in dictionary encode a dense array after a fast prefix cardinality probe.

    Falls back cleanly to a dense `LazyArray` when cardinality or `|D| / N`
    exceeds the thresholds, avoiding wasted full-array encoding passes.
    """
    dense = np.ascontiguousarray(arr)
    n = dense.size
    if n < 32_768 or dense.dtype.kind not in ("f", "i", "u", "b"):
        return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    is_float = dense.dtype.kind == "f"
    if is_float and dense.dtype.itemsize not in _FLOAT_BIT_ITEMSIZES:
        return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    cap = min(max_cardinality, int(n * max_ratio))
    if cap < 1:
        return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    flat = dense.ravel()
    raw = flat.view(f"u{flat.dtype.itemsize}") if is_float else flat
    pn = min(probe_size, n)
    # Reject immediately if the prefix itself exceeds `max_ratio` (e.g., 4096 distinct in 4096 samples = 1.00 > 0.05).
    # Allow a 4x margin for low-cardinality columns whose prefix sees nearly all categories.
    probe_cap = min(cap, max(256, int(pn * max_ratio * 4)))
    if flat.dtype.itemsize == 8 and compressed._probe_dict_fn is not None:
        probe_card = compressed._probe_dict_fn(flat, pn, probe_cap)
        if probe_card is not None and probe_card > probe_cap:
            return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    else:
        probe_u = np.unique(raw[:pn])
        if probe_u.size > probe_cap:
            return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    pal_raw, inv = np.unique(raw, return_inverse=True)
    if pal_raw.size > cap or pal_raw.size > 65_536:
        return wrap(dense, "encode_dictionary", strict=strict, owned=False)
    code_dtype = np.uint8 if pal_raw.size <= 256 else np.uint16
    codes = np.ascontiguousarray(inv.astype(code_dtype, copy=False))
    palette = pal_raw.view(flat.dtype) if is_float else pal_raw
    pal_c = np.ascontiguousarray(palette)
    # Bit-ordered float palettes are not in numeric value order (negative floats come after positive floats).
    return from_dictionary(codes, pal_c, shape=dense.shape, palette_exact=True,
                           sorted_palette=not is_float, strict=strict, exposed=False)


def encode_rle(arr: Any, *, max_ratio: float = 0.10, probe_size: int = 4_096,
               strict: bool = False) -> "LazyArray":
    """Opt-in Arrow Run-End Encode a dense array after a fast prefix run-count probe.

    Falls back cleanly to a dense `LazyArray` when `R / N > max_ratio`.
    """
    dense = np.ascontiguousarray(arr)
    n = dense.size
    if n < 32_768 or dense.dtype.kind not in ("f", "i", "u", "b"):
        return wrap(dense, "encode_rle", strict=strict, owned=False)
    flat = dense.ravel()
    pn = min(probe_size, n)
    if flat.dtype.itemsize == 8 and compressed._probe_rle_fn is not None:
        probe_runs = compressed._probe_rle_fn(flat, pn)
    else:
        raw_p = flat[:pn].view(f"u{flat.dtype.itemsize}") if flat.dtype.kind == "f" else flat[:pn]
        probe_runs = int(np.count_nonzero(raw_p[1:] != raw_p[:-1])) + 1
    if probe_runs is not None and (probe_runs / pn) > max_ratio:
        return wrap(dense, "encode_rle", strict=strict, owned=False)
    raw = flat.view(f"u{flat.dtype.itemsize}") if flat.dtype.kind == "f" else flat
    change = np.flatnonzero(raw[1:] != raw[:-1]) + 1
    num_runs = change.size + 1
    if num_runs / n > max_ratio:
        return wrap(dense, "encode_rle", strict=strict, owned=False)
    starts = np.empty(num_runs, dtype=np.int64)
    starts[0] = 0
    starts[1:] = change
    run_ends = np.empty(num_runs, dtype=np.int64)
    run_ends[:-1] = change
    run_ends[-1] = n
    values = np.ascontiguousarray(flat[starts])
    return from_rle(values, run_ends, shape=dense.shape, strict=strict, exposed=False)


def encode_bitpacked_int(arr: Any, *, mode: str = "auto", max_bit_width: int | None = None,
                         probe_size: int = 16_384, strict: bool = False) -> "LazyArray":
    """Pack an `int64`, `int32` or `uint32` array in blocks of 1,024 values, each with its own bit width.

    Values that do not fit their block's width, such as a sentinel or an outlier,
    are stored apart and do not widen the block. A sample of blocks spread over
    the array is tried first. The result is a dense `LazyArray` when the dtype is
    another one, the array has no elements or no dimensions, the C encoder is unavailable, or the sample needs more than
    `max_bit_width` bits for each value.

    Args:
        arr: Input array-like integer data.
        mode: ``"for"`` stores each value above its block's minimum, ``"delta"``
            each step above its block's smallest step, and ``"auto"`` chooses
            for every block.
        max_bit_width: Most bits for each value, on average over the sample and with
            the values stored apart included, for which the array is packed. None
            takes `compressed.BP_MAX_BITS` for the element type.
        probe_size: Number of values in the sample.
        strict: Forwarded to the returned `LazyArray`.

    Returns:
        A `LazyArray` backed by `BitpackedInt`, or a dense `LazyArray` on fallback.
    """
    if mode not in ("auto", "for", "delta"):
        raise ValueError(f"mode must be 'auto', 'for', or 'delta', got {mode!r}")
    # A subclass such as a masked array becomes a plain array whether it is packed or not.
    dense = np.require(arr, requirements=("C_CONTIGUOUS", "ALIGNED", "ENSUREARRAY"))
    if (dense.dtype not in compressed.BP_ELEMENT_TYPES or dense.size == 0 or dense.ndim == 0
            or compressed._bp_encode_fn is None or compressed._bp_probe_fn is None):
        return wrap(dense, "encode_bitpacked_int", strict=strict, owned=False)
    flat = dense.ravel()
    forced_mode = {"auto": -1, "for": compressed.BP_MODE_FOR, "delta": compressed.BP_MODE_DELTA}[mode]
    if max_bit_width is None:
        max_bit_width = compressed.BP_MAX_BITS[dense.dtype.itemsize]
    samples = -(-min(int(probe_size), flat.size) // compressed.BP_BLOCK_SIZE)
    if samples > 0 and max_bit_width < 64:
        bits = compressed._bp_probe_fn(flat, forced_mode, samples)
        if bits is not None and bits > max_bit_width:
            return wrap(dense, "encode_bitpacked_int", strict=strict, owned=False)
    buffers, sorted_blocks = compressed._bp_encode_fn(flat, forced_mode)
    bp = compressed.BitpackedInt(*buffers, dense.shape, dense.size, sorted_blocks, dense.dtype)
    return wrap_compressed(bp, "encode_bitpacked_int", strict=strict, exposed=False)


def encode_decimal(arr: Any, *, max_bit_width: float | None = None,
                   probe_size: int = 16_384, strict: bool = False) -> "LazyArray":
    """Pack a decimal `float64` array in blocks of 1,024 values for comparisons without decoding.

    Values are stored as scaled integers and a power of ten, using `_bp256` bit
    packing. Values that do not round-trip bit-for-bit (`-0.0`, NaNs with
    payloads, infinities, subnormals, non-decimals) and outliers are kept apart
    with their exact IEEE-754 bits. A sample of blocks spread over the array is
    tried first. Returns a dense `LazyArray` when the dtype is not native
    `float64`, the array is empty or 0-D, the C encoder is unavailable, or the
    encoded representation is not smaller than dense or exceeds `max_bit_width`.

    Args:
        arr: Input array-like `float64` data.
        max_bit_width: Maximum estimated bits per value (exceptions included)
            for which the array is packed. None uses `compressed.DEC_MAX_BITS`.
        probe_size: Number of values in the sample.
        strict: Forwarded to the returned `LazyArray`.

    Returns:
        A `LazyArray` backed by `DecimalFloat`, or a dense `LazyArray` on fallback.
    """
    dense = np.require(arr, requirements=("C_CONTIGUOUS", "ALIGNED", "ENSUREARRAY"))
    if (dense.dtype != compressed._F64_DTYPE or dense.size == 0 or dense.ndim == 0
            or compressed._dec_encode_fn is None or compressed._dec_probe_fn is None):
        return wrap(dense, "encode_decimal", strict=strict, owned=False)
    flat = dense.ravel()
    limit = compressed.DEC_MAX_BITS if max_bit_width is None else float(max_bit_width)
    samples = -(-min(int(probe_size), flat.size) // compressed.DEC_BLOCK_SIZE)
    if samples > 0 and limit < 64.0:
        bits = compressed._dec_probe_fn(flat, samples)
        if bits is not None and bits > limit:
            return wrap(dense, "encode_decimal", strict=strict, owned=False)
    buffers = compressed._dec_encode_fn(flat, max(samples, 1))
    dec = compressed.DecimalFloat(*buffers, dense.shape, dense.size)
    if dec.physical_nbytes >= dense.nbytes:
        return wrap(dense, "encode_decimal", strict=strict, owned=False)
    return wrap_compressed(dec, "encode_decimal", strict=strict, exposed=False)


def gather(*arrays: Any) -> tuple:
    """Compute several lazy arrays in one walk of the graph.

    Args:
        *arrays: Lazy arrays; anything else is returned as it is. With no
            argument, everything pending is computed.

    Returns:
        The value of each, in order: what NumPy would have returned for it.
    """
    trigger = Trigger(graph.GATHER, "gather")
    if not arrays:
        evaluate.compute_pending(trigger)
    evaluate.compute([array._node for array in arrays if isinstance(array, LazyArray)], trigger)
    for array in arrays:
        if isinstance(array, LazyArray):
            array._expose()
    rebuilt = [node for array in arrays if isinstance(array, LazyArray) and (node := array._node).pending]
    if rebuilt:
        evaluate.compute(rebuilt, trigger)
    return tuple(compressed.materialize_node(array._node, expose=True) if isinstance(array, LazyArray) else array
                 for array in arrays)


def _unwrapped(args: tuple) -> tuple:
    """Replace each lazy array among some arguments by its node.

    Args:
        args: Positional arguments as the user wrote them.

    Returns:
        The same arguments with `Node`s where lazy arrays were. Only the top
        level is looked at: a list holding a lazy array is left alone, and
        `rules.plan` then declines the call.
    """
    return tuple(arg._node if isinstance(arg, LazyArray) else arg for arg in args)


def _read(args: tuple) -> tuple[tuple, bool]:
    """Replace each lazy array among some arguments by its node, and say whether a strict one is involved.

    Args:
        args: Positional arguments as the user wrote them.

    Returns:
        (what `_unwrapped` gives, what `_strict` says of the same
        arguments), from one pass where the arguments hold no collection.
    """
    unwrapped = []
    strict = nested = False
    for arg in args:
        if isinstance(arg, LazyArray):
            arg = arg._node
            strict = strict or arg.strict
        elif isinstance(arg, COLLECTIONS) and not _holds_no_lazy(arg):
            nested = True
        unwrapped.append(arg)
    return tuple(unwrapped), strict or (nested and _strict(args))


def _holds_no_lazy(collection: Any) -> bool:
    """Say, at a glance, that a collection holds no lazy array: the shape of a reshape, a tuple of axes.

    Args:
        collection: A list, a tuple or a dict.

    Returns:
        True for a list or tuple none of whose items is a lazy array or
        another collection, in which `_lazies_in` would find nothing. False
        says nothing: the caller then lets `_lazies_in` look.
    """
    if isinstance(collection, dict):
        return False
    for item in collection:
        if isinstance(item, LazyArray) or isinstance(item, COLLECTIONS):
            return False
    return True


def _lazies_in(obj: Any) -> list["LazyArray"]:
    """Find every lazy array in an argument, looking inside lists, tuples and dicts.

    Args:
        obj: An argument, or a collection of arguments.

    Returns:
        The lazy arrays found, in order.
    """
    if isinstance(obj, LazyArray):
        return [obj]
    if isinstance(obj, dict):
        obj = tuple(obj.values())
    if isinstance(obj, (list, tuple)):
        return [lazy for item in obj for lazy in _lazies_in(item)]
    return []


def _rebuild_sequence(seq: list | tuple, items: Any) -> list | tuple:
    """Rebuild a list, tuple, or namedtuple holding transformed elements.

    Args:
        seq: Original sequence whose container type should be preserved.
        items: Iterable of transformed elements matching `seq` in order.

    Returns:
        A `list` for lists, an exact `tuple` for plain tuples, `type(seq)._make(items)`
        for namedtuples, or a plain `tuple` for other tuple subclasses.
    """
    kind = type(seq)
    if kind is list:
        return list(items)
    if kind is tuple:
        return tuple(items)
    if isinstance(seq, tuple) and hasattr(kind, "_fields") and hasattr(kind, "_make"):
        return kind._make(items)
    if isinstance(seq, list):
        return list(items)
    return tuple(items)


def _valued(obj: Any) -> Any:
    """Replace every lazy array in an argument by its dense value, which must be computed.

    Compressed values are materialized transiently without mutating the node.

    Args:
        obj: An argument, or a list, tuple or dict of arguments.

    Returns:
        The same structure with dense values where lazy arrays were.
    """
    if isinstance(obj, LazyArray):
        return compressed.materialize_value(obj._node.value)
    if isinstance(obj, dict):
        return {key: _valued(item) for key, item in obj.items()}
    if isinstance(obj, (list, tuple)):
        return _rebuild_sequence(obj, (_valued(item) for item in obj))
    return obj


def _strict(*arguments: Any) -> bool:
    """Say whether a call involves a strict lazy array.

    Args:
        *arguments: Arguments of the call, or collections of them.

    Returns:
        True when any lazy array among them is strict. What is computed from
        a strict array is strict.
    """
    return any(lazy._node.strict for lazy in _lazies_in(arguments))


def _hand_out(call: str, strict: bool, everything: bool, nodes: list[Node], refusal: str) -> None:
    """Let values leave without `gather()`: refuse for a strict array, otherwise compute and say so.

    A number, a truth value or a string asked of arrays that all have their
    values is given without a word: nothing is computed for it, and the log
    and the counters are the places where a graph was cut.

    Args:
        call: What needs the values, as the log and a recording name it.
        strict: Whether a strict array is involved.
        everything: True when an array itself is handed out, or an `ndarray`
            is about to be written. Everything pending is then computed
            first: the receiver may write into memory that a pending
            operation still reads, and once nothing is pending the program is
            in the state the eager program would be in. False when only a
            number, a truth value or a string leaves.
        nodes: The nodes whose values are needed.
        refusal: What `NotGathered` says for a strict array.

    Raises:
        NotGathered: For a strict array, whether or not it has its values.
        Exception: What computing raised.
    """
    if strict:
        raise NotGathered(refusal)
    if _at_once_limit and not graph._pending and not any(node.pending or node.failure is not None for node in nodes):
        # With small calls made at once (`at_once_below`) most arrays have their values when they are handed
        # out, and with nothing pending no graph is cut by it: nothing to compute, to count or to log.
        return
    if everything or any(node.pending for node in nodes):
        # A number, a truth value or a string read from arrays that have
        # their values computes nothing and cuts no graph: not counted, not
        # logged. A loop over the elements of such an array reads one per turn.
        graph.fallback(graph.NEEDED, call)
    trigger = Trigger(graph.NEEDED, call)
    if everything:
        evaluate.compute_pending(trigger)
    evaluate.compute(nodes, trigger)


def _try_defer(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict,
               ruled_as: Callable[..., Any] | None = None, frame: FrameType | None = None) -> "LazyArray | None":
    """Add a call to the graph if the rules allow it.

    Args:
        operation: The callable the node will call: a NumPy function or
            ufunc, or a method written on a lazy array.
        name: What to call the node.
        args: Positional arguments as the user wrote them.
        kwargs: Keyword arguments as the user wrote them.
        ruled_as: The NumPy function whose rule gives the shape and element
            type, when `operation` is a method and has no rule of its own:
            `np.sum` for `x.sum(...)`. None when `operation` has one.
        frame: The frame that called into the layer, when the caller has it; see `graph.deferred`.

    Returns:
        A pending lazy array, or None when the call has to be made at once.

    Raises:
        Exception: NumPy's own, when the shapes or types are wrong.
    """
    if graph._flush_armed:
        graph.run_armed_flush()
    if _core is not None:
        # A lazy array; or None, when the core has just asked the rules about this very call and they said it is
        # not deferred; or MISS, when the call is one the core leaves to the lines below.
        made = _core.try_defer(operation, name, args, kwargs, ruled_as, frame)
        if made is not _core.MISS:
            return made
    # One pass over the arguments does the work of `_unwrapped` and, for
    # arguments that are not collections, of `_strict`.
    unwrapped = []
    strict = nested = False
    for arg in args:
        if isinstance(arg, LazyArray):
            # `_node`, without the call for an array that is no view.
            arg = arg._node if arg._steps else arg._cell.node
            strict = strict or arg.strict
        elif isinstance(arg, COLLECTIONS) and not _holds_no_lazy(arg):
            nested = True
        unwrapped.append(arg)
    unwrapped = tuple(unwrapped)
    for value in kwargs.values():
        if isinstance(value, LazyArray) or (isinstance(value, COLLECTIONS) and not _holds_no_lazy(value)):
            nested = True
    signature = rules.plan(ruled_as or operation, unwrapped, kwargs)
    if signature is None:
        return None
    if len(graph.NOT_COMPUTED) >= graph.PENDING_LIMIT:
        evaluate.compute_pending(Trigger(graph.LIMIT, "the limit of pending nodes"))
    if nested and not strict:
        strict = _strict(args, kwargs)  # A lazy array inside a collection or behind a keyword counts too.
    keep_nodes = signature.kind != rules.VIEW
    kept_args = _snapshot_bare(unwrapped, include_nodes=keep_nodes)
    kept_kwargs = _snapshot_bare(kwargs, include_nodes=keep_nodes)
    node = graph.deferred(operation, name, kept_args, kept_kwargs, signature.shape,
                          signature.dtype, signature.kind, strict, None, signature.spec, frame)
    if signature.kind != rules.VIEW:
        made = LazyArray(node)
    else:
        base = args[0] if args and isinstance(args[0], LazyArray) else None
        if base is None or (operation is operator.getitem and signature.shape == ()):
            # A new array. An index that leaves no dimension gives a number, which is a copy, not a view.
            made = LazyArray(node)
        elif operation is operator.getitem or operation in rules.SURE_VIEWS:
            step = _Step(operation, name, kept_args[1:], kept_kwargs, signature.shape, signature.dtype, node.origin,
                         not kept_kwargs and _is_plain_step(kept_args))
            made = LazyArray(node, base._cell, base._steps + (step,))
        else:
            # `np.reshape`: a view or a copy, which is not known yet.
            made = LazyArray(node)
            made._cell.doubted = True
            base._cell.doubt(made)
    wm = graph.MEMORY_WATERMARK
    if wm > 0 and node.operation is not None:
        hard = graph.WATERMARK_HARD_MULTIPLIER * wm
        if (graph._approx_leaf_bytes + graph._approx_boundary_bytes) >= max(hard, graph._audit_cooldown_bytes):
            graph.maybe_flush_watermark(is_write=False, is_boundary=graph.is_boundary_operation(node.operation, node.kind))
    return made


def _is_plain_step(unwrapped: tuple) -> bool:
    """Say whether a view's shape follows from the shape viewed and from whole numbers written in the program.

    Args:
        unwrapped: The view's arguments: the node viewed, then its axes or its index. A view with keywords is not asked about.

    Returns:
        True when the node's shape is known and every other argument is an
        `int`, or a tuple of them. See `_Step.plain`. A slice is not looked
        into: the indices that are plain in every part are made by
        `_plain_item`, which says so itself.
    """
    for item in unwrapped[1:]:
        if type(item) is not int and not (type(item) is tuple and all(type(part) is int for part in item)):
            return False
    return graph.spec(unwrapped[0]) != 0


def _part(operation: Callable[..., Any], place: int) -> Callable[..., Any]:
    """Build a function that makes a call and gives one item of the tuple it returns.

    Args:
        operation: A callable that returns a tuple, such as `np.nonzero`.
        place: Which item of the tuple.

    Returns:
        A function with the arguments of `operation`.
    """
    def call(*args, **kwargs):
        """Make the call and take the item."""
        return operation(*args, **kwargs)[place]
    return call


def _defer_dstack(args: tuple, kwargs: dict) -> "LazyArray | None":
    """Add `np.dstack((a, b, ...))` to the graph if the rules allow it.

    The arrays of the call are in one sequence, and a node reads its
    operands as its arguments, so the node calls `rules.stack_last`, which
    takes an argument for each array and makes NumPy's call.

    Args:
        args: The positional arguments as written: the one sequence of arrays.
        kwargs: The keyword arguments as written.

    Returns:
        A pending lazy array for a tuple or a list of arrays of two
        dimensions and one shape, or None when the call has to be made at once.

    Raises:
        Exception: NumPy's own, when the shapes or types are wrong.
    """
    if len(args) != 1 or kwargs or type(args[0]) not in (tuple, list):
        return None
    return _try_defer(rules.stack_last, np.dstack.__name__, tuple(args[0]), {})


def _defer_nonzero(operation: Callable[..., Any], name: str, args: tuple,
                   ruled_as: Callable[..., Any] | None = None) -> "tuple[LazyArray, ...] | None":
    """Add `np.nonzero(a)` to the graph if the rules allow it: one node for each array of the tuple.

    A node has one value, and `np.nonzero` gives a tuple with an array per
    dimension of its operand. Each of those arrays is a node of its own that
    makes the call and keeps its item, so the first build calls `np.nonzero`
    once per dimension. They carry one mark for their length.

    Args:
        operation: `np.nonzero`, or the method written on a lazy array.
        name: What to call the nodes; each adds its place, as in "nonzero[1]".
        args: The one operand.
        ruled_as: `np.nonzero` when `operation` is the method. None when it is the function.

    Returns:
        A tuple of pending lazy arrays, or None when the call has to be made at once.
    """
    unwrapped = _unwrapped(args)
    signature = rules.plan(ruled_as or operation, unwrapped, {})
    if signature is None:
        return None
    if len(graph.NOT_COMPUTED) >= graph.PENDING_LIMIT:
        evaluate.compute_pending(Trigger(graph.LIMIT, "the limit of pending nodes"))
    return tuple(LazyArray(graph.deferred(_part(operation, place), f"{name}[{place}]", unwrapped, {}, signature.shape,
                                          signature.dtype, signature.kind, _strict(args)))
                 for place in range(len(unwrapped[0].shape)))


def _defer_or_call(operation: Callable[..., Any], name: str, call: str, args: tuple,
                   frame: FrameType | None = None) -> Any:
    """Defer a call if the rules allow it, and make it at once if they do not.

    Args:
        operation: The NumPy callable.
        name: What to call the node if the call is deferred.
        call: The call's name if it is made at once, for the counters and for messages.
        args: Positional arguments as the user wrote them.
        frame: The frame that called into the layer, when the caller has it; see `graph.deferred`.

    Returns:
        A pending lazy array, or the result made at once.
    """
    deferred = _try_defer(operation, name, args, {}, None, frame)
    # Not `deferred or ...`: a truth test of a lazy array would compute it.
    return deferred if deferred is not None else _at_once(operation, call, args, {})


def _is_whole_write_index(index: Any, shape: tuple[int, ...]) -> bool:
    """Return whether `index` unconditionally overwrites every element of `shape`.

    Args:
        index: Subscript object passed to `__setitem__`.
        shape: Concrete shape of the target array.

    Returns:
        True for `...` or a full slice `:` (per dimension when tuple).
    """
    if index is Ellipsis:
        return True
    if type(index) is slice:
        return index.start is None and index.stop is None and index.step is None and len(shape) >= 1
    if type(index) is tuple and len(index) == len(shape):
        return all(type(part) is slice and part.start is None and part.stop is None and part.step is None
                   for part in index)
    return False


def _try_symbolic_view(function: Callable[..., Any], args: tuple, kwargs: dict = {}) -> "LazyArray | None":
    """Preserve a `Constant` symbolic descriptor across shape-only views.

    Args:
        function: `np.reshape`, `np.squeeze`, `np.expand_dims`, `np.transpose`, or `np.ravel`.
        args: Positional arguments starting with the source `LazyArray`.
        kwargs: Optional keyword arguments (supports `axis=` for `squeeze`/`expand_dims`).

    Returns:
        A new `Constant` `LazyArray` when `args[0]` is a settled `Constant`,
        or None to fall through to normal view handling.
    """
    if not args or type(args[0]) is not LazyArray:
        return None
    src = args[0]
    node = src._node
    if node.pending or node.failure is not None or type(node.value) is not compressed.Constant:
        return None
    const = node.value
    if function in (np.reshape, np.ravel) and any(step.operation not in _CONTIGUOUS_PRESERVING_VIEWS for step in src._steps):
        return None
    try:
        if function is np.reshape and len(args) == 2 and not kwargs:
            new_shape = _resolved_shape(args[1], const.size)
            tail: tuple = (new_shape,)
            step_kwargs: dict = {}
        elif function is np.ravel and len(args) == 1 and not kwargs:
            new_shape = (const.size,)
            tail = ()
            step_kwargs = {}
        elif function is np.transpose and not kwargs:
            if len(args) == 1 or (len(args) == 2 and args[1] is None):
                new_shape = const.shape[::-1]
                tail = args[1:]
            elif len(args) == 2:
                axes = args[1]
                if len(axes) != len(const.shape):
                    return None
                new_shape = tuple(const.shape[int(ax)] for ax in axes)
                tail = (axes,)
            else:
                return None
            step_kwargs = {}
        elif function is np.squeeze and set(kwargs).issubset({"axis"}):
            axis = args[1] if len(args) == 2 else kwargs.get("axis", None)
            if axis is None:
                new_shape = tuple(dim for dim in const.shape if dim != 1)
            else:
                axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
                norm = set()
                for ax in axes:
                    ax_i = int(ax)
                    if ax_i < 0:
                        ax_i += len(const.shape)
                    if ax_i < 0 or ax_i >= len(const.shape) or const.shape[ax_i] != 1:
                        return None
                    norm.add(ax_i)
                new_shape = tuple(dim for idx, dim in enumerate(const.shape) if idx not in norm)
            tail = args[1:]
            step_kwargs = dict(kwargs)
        elif function is np.expand_dims and set(kwargs).issubset({"axis"}):
            if len(args) == 2:
                axis = args[1]
            elif len(args) == 1 and "axis" in kwargs:
                axis = kwargs["axis"]
            else:
                return None
            axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            out_ndim = len(const.shape) + len(axes)
            norm_axes = sorted((int(ax) + out_ndim if int(ax) < 0 else int(ax)) for ax in axes)
            if any(ax < 0 or ax >= out_ndim for ax in norm_axes) or len(set(norm_axes)) != len(norm_axes):
                return None
            src_iter = iter(const.shape)
            norm_set = set(norm_axes)
            new_shape = tuple(1 if idx in norm_set else next(src_iter) for idx in range(out_ndim))
            tail = args[1:]
            step_kwargs = dict(kwargs)
        else:
            return None
    except (TypeError, ValueError):
        return None
    kept_tail = _snapshot_bare(tail, include_nodes=False)
    kept_kwargs = _snapshot_bare(step_kwargs, include_nodes=False)
    view_node = graph.leaf(const.with_shape(new_shape), f"np.{function.__name__}", strict=node.strict,
                           exposed=node.exposed, rep=int(compressed.RepKind.SYMBOLIC))
    step = _Step(function, function.__name__, kept_tail, kept_kwargs, new_shape, const.dtype, view_node.origin,
                 not kept_kwargs and _is_plain_step((node,) + kept_tail))
    return LazyArray(view_node, src._cell, src._steps + (step,))


def _view(function: Callable[..., Any], args: tuple, frame: FrameType) -> Any:
    """Make the call of a NumPy function that a method of a lazy array stands for.

    `x.T` is `np.transpose(x)`. NumPy would hand that call to
    `__array_function__`, which would do what this function does: the detour
    through NumPy is all that is left out.

    Args:
        function: A NumPy function that `__array_function__` answers by no road of its own, with no keyword.
        args: The lazy array, then the function's other positional arguments.
        frame: The frame that called the method.

    Returns:
        A pending lazy array, or the result made at once.
    """
    sym = _try_symbolic_view(function, args)
    if sym is not None:
        return sym
    deferred = _try_defer(function, function.__name__, args, {}, None, frame)
    # Not `deferred or ...`: a truth test of a lazy array would compute it.
    return deferred if deferred is not None else _at_once(function, f"np.{function.__name__}", args, {})


def _view_request(args: tuple, kwargs: dict) -> tuple[bool, tuple, dict]:
    """Read the arguments of `x.view(...)` on a lazy array, with the lazy array's own type taken out.

    `np.empty(shape).view(type(x))` is how NumPy code keeps the kind of
    array it was given: a masked array stays masked. The type of a lazy
    array is `LazyArray`, which NumPy does not know: it would take the class
    for an element type and raise. To `view` the class means what it means
    in that line, the kind of array the receiver already is, so it is taken
    out: `x.view(type(x))` is `x.view()`, and `x.view(dtype, type(x))` is
    `x.view(dtype)`.

    NumPy takes a subclass of `ndarray` for the array type wherever it is
    given, as `dtype` too, and raises for a call that gives `type` beside
    it. The same holds here with `LazyArray` as an array type: any other
    call that names the class is handed to NumPy with `ndarray` in its
    place, and NumPy raises what it raises for `ndarray` there.

    Args:
        args: The positional arguments of the call, without the array.
        kwargs: Its keyword arguments.

    Returns:
        (whether the call is `x.view()` or names `ndarray` and nothing
        else, so that it asks for the same elements with no change of
        element type; the positional arguments to give NumPy if the call is
        made at once; the keyword arguments for the same).
    """
    named = args + tuple(kwargs.values())
    # By identity: `==` on an element type or an array would ask them to compare themselves with a class.
    if not any(value is LazyArray for value in named):
        whole = not named or (len(named) == 1 and named[0] is np.ndarray and set(kwargs) <= set(VIEW_PARAMETERS))
        return whole, args, kwargs
    given = dict(zip(VIEW_PARAMETERS, args))
    proper = len(args) <= len(VIEW_PARAMETERS) and not set(given) & set(kwargs) and set(kwargs) <= set(VIEW_PARAMETERS)
    given.update(kwargs)
    dtype_name, type_name = VIEW_PARAMETERS
    if proper and len(given) == 1:
        # `x.view(type(x))`, by position or under either name.
        return True, (), {}
    if proper and given[type_name] is LazyArray and not (isinstance(given[dtype_name], type)
                                                         and issubclass(given[dtype_name], (np.ndarray, LazyArray))):
        # `x.view(dtype, type(x))`: a change of element type, NumPy's.
        return False, (given[dtype_name],), {}
    # A call `view` does not have, or an array type beside `type`: NumPy says which, of `ndarray`.
    return (False, tuple(np.ndarray if arg is LazyArray else arg for arg in args),
            {name: np.ndarray if value is LazyArray else value for name, value in kwargs.items()})


def _is_viewed_by_index(target: "LazyArray") -> bool:
    """Say whether `x[...]` of a lazy array is what NumPy's `x.view()` would give, and is an index the layer defers.

    For an `ndarray` of one dimension or more the two are the same view.
    They differ for a number, whose view is a number where `x[...]` is an
    array without dimensions, and they may differ for a subclass of
    `ndarray`, which has methods of its own for both.

    Args:
        target: The array `view` was called on.

    Returns:
        True for an array of one dimension or more, no dimension of length
        zero and an element type the layer defers, that is pending or has
        an exact `ndarray` for its value. Nothing is computed to answer,
        and an array that holds its value alone is given no node for it.
    """
    held = target._held
    if type(held) is not _Cell:
        # The value alone, as the C core leaves the result of a call it made at once.
        return (type(held) is np.ndarray and held.ndim > 0 and held.dtype.kind in rules.DEFERRED_KINDS
                and 0 not in held.shape)
    node = target._node
    return node.shape != () and rules.is_admissible(node) and (node.pending or type(node.value) is np.ndarray)


def _at_once(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict) -> Any:
    """Make a call now, with NumPy, on gathered operands.

    With small calls made at once (`at_once_below`) the C core makes the
    calls of NEVER_DEFERRED itself where the stand-in is called, on
    arguments that have their values: the same count, the same call and the
    same lazy result as here.

    Args:
        operation: The NumPy callable.
        name: The call's name, for the counters and for messages.
        args: Positional arguments, possibly holding lazy arrays.
        kwargs: Keyword arguments, possibly holding lazy arrays.

    Returns:
        The result with every array in it made lazy, so that what is computed
        from a lazy array is a lazy array. A plain Python value (a bool, a
        list of numbers) is returned as it is.

    Raises:
        NotGathered: When NumPy answers with a plain Python value and a
            strict array is among the arguments.
    """
    if graph._flush_armed:
        graph.run_armed_flush()
    graph.fallback(graph.AT_ONCE, name)
    strict = _strict(args, kwargs)
    lazies = _lazies_in((args, kwargs))
    evaluate.compute([lazy._node for lazy in lazies], Trigger(graph.AT_ONCE, name))
    materialized_cells: dict[int, np.ndarray] = {}
    materialized_views: dict[int, Any] = {}
    for lazy in lazies:
        cell_node = lazy._cell.node
        if cell_node.rep != compressed.RepKind.DENSE and cell_node.operation is None and cell_node.failure is None:
            cell_id = id(lazy._cell)
            cell_dense = materialized_cells.get(cell_id)
            if cell_dense is None:
                cell_dense = compressed.materialize_value(cell_node.value)
                materialized_cells[cell_id] = cell_dense
            view_dense: Any = cell_dense
            for step in lazy._steps:
                view_dense = step.of(view_dense)
            materialized_views[id(lazy)] = view_dense

    def replace_valued(obj: Any) -> Any:
        """Substitute pre-materialized views so NumPy sees arrays derived from a shared base."""
        if isinstance(obj, LazyArray):
            found = materialized_views.get(id(obj))
            return found if found is not None else compressed.materialize_value(obj._node.value)
        if isinstance(obj, dict):
            return {key: replace_valued(item) for key, item in obj.items()}
        if isinstance(obj, (list, tuple)):
            return _rebuild_sequence(obj, (replace_valued(item) for item in obj))
        return obj

    if materialized_views:
        result = operation(*replace_valued(args), **replace_valued(kwargs))
    else:
        result = operation(*_valued(args), **_valued(kwargs))
    return _made_lazy(result, name, strict, _shares_memory(result, lazies, materialized_cells, materialized_views))


def _shares_memory(result: Any, lazies: list["LazyArray"],
                   materialized_cells: dict[int, np.ndarray] | None = None,
                   materialized_views: dict[int, Any] | None = None) -> bool:
    """Say whether what a call made at once returned may share memory with one of its lazy arguments.

    `x.ravel()`, `np.atleast_2d(x)` and `x.astype(t, copy=False)` can return
    a view of `x`, or `x` itself. NumPy then lets a write into either be
    seen through the other, so neither may have a write deferred.

    Args:
        result: What NumPy returned.
        lazies: The lazy arrays among the call's arguments, computed.
        materialized_cells: Optional map from `id(cell)` to transiently materialized base arrays.
        materialized_views: Optional map from `id(lazy)` to transiently materialized view arrays.

    Returns:
        True when an array of the result may overlap one of them. Those
        arguments are marked as exposed on the way, and compressed base cells
        that share memory with a result are materialized in place.
    """
    arrays = [item for item in (result if isinstance(result, (list, tuple)) else [result]) if isinstance(item, np.ndarray)]
    shared = False
    for lazy in lazies:
        value = materialized_views.get(id(lazy), lazy._node.value) if materialized_views else lazy._node.value
        if isinstance(value, np.ndarray) and any(np.may_share_memory(array, value) for array in arrays):
            cell_node = lazy._cell.node
            if materialized_cells and id(lazy._cell) in materialized_cells and cell_node.rep != compressed.RepKind.DENSE:
                lazy._cell.node = graph.leaf(materialized_cells[id(lazy._cell)], cell_node.name, cell_node.kind,
                                             strict=cell_node.strict, exposed=True)
                compressed.MATERIALIZATIONS["count"] += 1
            lazy._expose()
            shared = True
    return shared


def _made_lazy(result: Any, name: str, strict: bool, exposed: bool = False) -> Any:
    """Turn the result of a call made at once into lazy arrays.

    Args:
        result: What NumPy returned.
        name: The call's name, for messages and the log.
        strict: Whether a strict array was among the call's arguments.
        exposed: Whether the result may share memory with an argument.

    Returns:
        A lazy array for an array or a NumPy scalar; the same kind of tuple
        or list for a tuple or list of those; None for None. Anything else
        (a Python bool, float, list of numbers) is values leaving without
        `gather()`: it is returned as it is, and the log says so.

    Raises:
        NotGathered: For such a value when a strict array was involved.
    """
    if isinstance(result, (np.ndarray, np.generic)):
        if not exposed and _hand_bare_array(result, strict):
            return result
        return LazyArray(graph.leaf(result, name, graph.AT_ONCE, strict, exposed))
    if result is None:
        return None
    if isinstance(result, (list, tuple)) and all(isinstance(item, (np.ndarray, np.generic)) for item in result):
        items = [item if (not exposed and _hand_bare_array(item, strict))
                 else LazyArray(graph.leaf(item, name, graph.AT_ONCE, strict, exposed)) for item in result]
        return _rebuild_sequence(result, items)
    if strict:
        raise NotGathered(f"{name} gives a plain Python value ({type(result).__name__}) and its arguments are lazy: "
                          "call .gather() on them first")
    graph.fallback(graph.NEEDED, name)
    return result


def _replace_compressed_cell(cell: _Cell, *, expose: bool = False) -> None:
    """Materialize a compressed cell node and replace it with a fresh dense leaf node.

    Replacing `cell.node` invalidates `_seen` on live views sharing `cell` whose cached
    view node came from a transient materialization, forcing them to rebuild against
    the dense backing array.

    Args:
        cell: The backing cell to materialize in place.
        expose: Whether the materialized dense array may be known outside the layer.
    """
    cell_node = cell.node
    if cell_node.rep != compressed.RepKind.DENSE and cell_node.operation is None and cell_node.failure is None:
        dense = compressed.materialize_node(cell_node, expose=expose)
        cell.node = graph.leaf(dense, cell_node.name, cell_node.kind,
                               strict=cell_node.strict, exposed=cell_node.exposed or expose)


def _materialize_cell_for_write(target: "LazyArray", trigger: Trigger) -> None:
    """Ensure a write target's backing cell is dense and its view node reflects that dense cell.

    Args:
        target: The lazy array being written into (base array or view).
        trigger: Trigger passed to `evaluate.compute` if rebuilding the view creates a pending node.
    """
    _replace_compressed_cell(target._cell, expose=False)
    if target._steps:
        node = target._node
        if node.pending:
            evaluate.compute([node], trigger)
        elif node.rep != compressed.RepKind.DENSE and node.operation is None and node.failure is None:
            compressed.materialize_node(node, expose=False)


def _write(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict, targets: tuple) -> None:
    """Make a call that writes into arrays that exist, after computing everything pending.

    With small calls made at once (`at_once_below`) the C core makes a ufunc
    call with one output itself when nothing is pending and every operand
    has its values, into a lazy array or a plain one (`ufunc_into_now`): the
    same call on the same values, with nothing to compute first and so
    nothing counted. Every other write is made here.

    Args:
        operation: The NumPy callable.
        name: The call's name, for the counters and for messages.
        args: Positional arguments, possibly holding lazy arrays.
        kwargs: Keyword arguments, possibly holding lazy arrays.
        targets: The arrays the call writes into.

    Raises:
        NotGathered: When a target is a plain `ndarray` and a strict array is
            among the arguments: lazy values would leave without `gather()`.
    """
    if all(isinstance(target, LazyArray) for target in targets):
        graph.fallback(graph.WRITE, name)
        trigger = Trigger(graph.WRITE, name)
        # Touch operand view nodes before flushing pending work so views whose base had a deferred
        # write rebuild and are computed during `compute_pending` rather than reaching NumPy as None.
        lazies = _lazies_in((args, kwargs))
        for lazy in lazies:
            _ = lazy._node
        if evaluate.before_write is not None:
            evaluate.before_write()
        evaluate.compute_pending(trigger)
        for target in targets:
            _materialize_cell_for_write(target, trigger)
        rebuilt = [lazy._node for lazy in lazies if lazy._node.pending]
        if rebuilt:
            evaluate.compute(rebuilt, trigger)
    else:
        # Lazy values are written into an `ndarray`. Something pending may
        # read that `ndarray`, so everything pending is computed before it changes.
        _hand_out(name, _strict(args, kwargs), True, [lazy._node for lazy in _lazies_in((args, kwargs))],
                  f"{name} would write the values of a lazy array into an ndarray: call .gather() on the lazy array first")
    operation(*_valued(args), **_valued(kwargs))


def _parameter_place(function: Callable[..., Any]) -> int | None:
    """Say where a NumPy function or a method of `ndarray` takes `out` by position, from its signature.

    Args:
        function: A NumPy function, or a method of `ndarray` as the class has
            it (`np.ndarray.sum`), whose first parameter is the array it is
            called on.

    Returns:
        The place of `out` among the positional parameters, counted from 0.
        None when `out` cannot be given by position (`np.einsum`, where it
        follows `*operands`), when there is no `out`, and when Python cannot
        read the signature and no entry exists in `_FALLBACK_OUT_PLACES`.
    """
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return _FALLBACK_OUT_PLACES.get(function)
    for place, parameter in enumerate(parameters):
        if parameter.kind not in POSITIONAL_KINDS:
            return None
        if parameter.name == OUT:
            return place
    return None


def _out_place(function: Callable[..., Any]) -> int | None:
    """Say where a NumPy function or a method of `ndarray` takes `out` by position, worked out once for each.

    Args:
        function: As for `_parameter_place`.

    Returns:
        What `_parameter_place` says, remembered in `_out_places`.
    """
    try:
        return _out_places[function]
    except KeyError:
        place = _out_places[function] = _parameter_place(function)
        return place


def _named_out(place: int | None, args: tuple, kwargs: dict) -> Any:
    """Find the output a call names, by keyword or by position.

    `np.sum(x, 0, None, y)` and `x.sum(0, None, y)` write into `y` as
    `np.sum(x, 0, out=y)` does.

    Args:
        place: Where the callable takes `out` by position, from `_out_place`.
        args: The call's positional arguments, the array first for a method.
        kwargs: Its keyword arguments.

    Returns:
        What was given as `out`, or None when the call names no output (an
        `out` given as None names none).
    """
    target = kwargs.get(OUT)
    if target is None and place is not None and len(args) > place:
        target = args[place]
    return target


def _out_by_keyword(place: int | None, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Give the output of a call by keyword where it was the last argument given by position.

    `np.round(x, 1, y)` is `np.round(x, 1, out=y)`: the rule for writes
    (`_write_out`) then sees the call as it sees the one written that way,
    and NumPy makes the same call.

    Args:
        place: Where the callable takes `out` by position, from `_out_place`.
        args: The call's positional arguments.
        kwargs: Its keyword arguments.

    Returns:
        (positional arguments, keyword arguments): the output moved to `out=`
        when it was the last positional argument; the call as written when
        it was given by keyword, or was followed by more positional arguments.
    """
    if place is not None and len(args) == place + 1 and OUT not in kwargs:
        return args[:place], {**kwargs, OUT: args[place]}
    return args, kwargs


def _write_named(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict, target: Any) -> Any:
    """Make a call that writes into the output it names, after computing everything pending, and give the output.

    A method called with `out=` writes as the function does: something
    pending may read the output, so it is computed before the output changes.

    Args:
        operation: The NumPy callable.
        name: The call's name, for the counters and for messages.
        args: Positional arguments, possibly holding lazy arrays, the output among them when it was given by position.
        kwargs: Keyword arguments, possibly holding lazy arrays.
        target: What the call names as its output: an array, or a tuple of them.

    Returns:
        The output, as NumPy returns it.

    Raises:
        NotGathered: As for `_write`.
    """
    _write(operation, name, args, kwargs, target if isinstance(target, tuple) else (target,))
    return target


def _method_at_once(method: Callable[..., Any], call: str, place: int | None, operands: tuple, kwargs: dict) -> Any:
    """Make a call of a method of `ndarray` that the layer has no rule for: a write if it names its output, else at once.

    Args:
        method: The function that calls the method on its first argument (`_method`).
        call: The call's name, for the counters and for messages.
        place: Where the method takes `out` by position, the array counted, from `_out_place`.
        operands: The lazy array, then the method's positional arguments.
        kwargs: The method's keyword arguments.

    Returns:
        The output for a write; otherwise the result made at once.
    """
    target = _named_out(place, operands, kwargs)
    if target is not None:
        return _write_named(method, call, operands, kwargs, target)
    return _at_once(method, call, operands, kwargs)


def _compute_for_small(lazy: "LazyArray") -> None:
    """Compute a pending array that a call on small operands reads, so that the call need not wait as a node.

    The C core calls this (`small_reads`) when small calls are made at
    once and an operand of one, itself small, has no value yet: a row of a
    large array that is still pending. The array is computed with what it
    reads, as `float(x)` computes one, and the call is then NumPy's at that
    line.

    Args:
        lazy: A lazy array whose node is pending.

    Raises:
        Exception: What computing the node raised.
    """
    evaluate.compute([lazy._node], Trigger(graph.NEEDED, "a call on small arrays"))


def _method(name: str) -> Callable[..., Any]:
    """Build a function that calls a method by name on its first argument.

    Args:
        name: The method's name.

    Returns:
        A function `f(value, *args, **kwargs)`. The method is looked up on the
        value, not on `ndarray`: the value of a reduction is a NumPy scalar,
        which has the same methods and is not an `ndarray`.
    """
    def call(value, *args, **kwargs):
        """Call the named method on the computed value."""
        return getattr(value, name)(*args, **kwargs)
    return call


def _leaving(what: str, convert: Callable[..., Any], everything: bool = False,
             shaped: str | None = None) -> Callable[..., Any]:
    """Build a method through which values leave without `gather()`.

    Args:
        what: What asks for the values, as messages, the log and a recording name it.
        convert: Turns the computed value, and any further arguments of the
            method, into what was asked for.
        everything: True when the array itself is handed out; see `_hand_out`.
        shaped: NumPy's words when it refuses the conversion for any array
            with a dimension, whatever its values (`operator.index`,
            `round`): such an array then raises that `TypeError` with
            nothing computed, strict or not. None when the values decide.

    Returns:
        A method that computes the array, says so in the log, and returns
        what was asked for; and that raises `NotGathered` for a strict array.
    """
    def leave(self, *args, **kwargs):
        """Give what was asked for, computing first; refuse for a strict array."""
        if shaped is not None and self._node.shape:
            raise TypeError(shaped)
        _hand_out(what, self._node.strict, everything, [self._node],
                  f"{what} needs the values of a lazy array: call .gather() first")
        if everything:
            self._expose()
            node = self._node
            if node.pending:
                evaluate.compute([node], Trigger(graph.NEEDED, what))
        return convert(compressed.materialize_node(self._node, expose=everything), *args, **kwargs)
    # The C core's road converts an array that has its value with `convert` itself, which raises the same
    # `TypeError` for an array with a dimension, so it needs no word of `shaped`.
    leave.road = ("leave", convert, what, everything)
    return leave


def _numpy_refusal(call: Callable[..., Any], *args: Any) -> str:
    """Return the words of the `TypeError` a call raises, so that the layer raises NumPy's own.

    Args:
        call: A conversion NumPy refuses for the arguments.
        *args: The arguments, arrays of no size.

    Returns:
        The exception's message.

    Raises:
        AssertionError: When the call does not raise; the installed NumPy
            then answers it, and the layer would be wrong to refuse.
    """
    try:
        call(*args)
    except (TypeError, ValueError) as error:
        return str(error)
    raise AssertionError(f"{call} no longer refuses {args}")


def _deleted(target: np.ndarray) -> None:
    """Delete an element of an array, as `del a[0]` does: NumPy refuses.

    Args:
        target: An array with at least one element.
    """
    del target[0]


# NumPy's words for an array with a dimension used as an index, rounded and truncated, and for `del a[i]`.
INDEX_REFUSAL = _numpy_refusal(operator.index, np.zeros(0, np.intp))
ROUND_REFUSAL = _numpy_refusal(round, np.zeros(0))
TRUNC_REFUSAL = _numpy_refusal(math.trunc, np.zeros(0))
DELETE_REFUSAL = _numpy_refusal(_deleted, np.zeros(1))


def _rounded(value: Any, *args: Any) -> Any:
    """Answer `round(x)` and `round(x, n)` for a computed value: NumPy's scalar's own `__round__`.

    Args:
        value: The computed value.
        *args: The number of digits, when one is given.

    Returns:
        What `round` gives for the value.
    """
    return round(value, *args)


def _dlpack(value: Any, *args: Any, **kwargs: Any) -> Any:
    """Answer DLPack's `__dlpack__` for a computed value: NumPy's export of its memory.

    Args:
        value: The computed `ndarray`. A NumPy scalar has no export and raises NumPy's `AttributeError`.
        *args: What the consumer passed by position.
        **kwargs: What it passed by keyword (`stream`, `max_version`, `dl_device`, `copy`).

    Returns:
        The capsule NumPy makes, which shares the array's memory.
    """
    return value.__dlpack__(*args, **kwargs)


def _unpickled(value: Any) -> "LazyArray":
    """Make the lazy array that `pickle.loads` gives for a pickled lazy array.

    Args:
        value: The `ndarray` or NumPy scalar the pickle held.

    Returns:
        A lazy array that has that value. Its memory counts as known outside
        the layer when the array does not own it: with protocol 5 its memory
        can be a buffer the program passed to `pickle.loads`.
    """
    exposed = isinstance(value, np.ndarray) and value.base is not None
    return LazyArray(graph.leaf(value, UNPICKLED, exposed=exposed))


def _send(operation: Callable[..., Any], name: str, args: tuple, kwargs: dict) -> Any:
    """Make a call that gives the values as Python data or sends them out of the program.

    `x.tolist()`, `np.allclose(x, y)`, `np.save(f, x)`: nothing that leaves
    can be written through, so the arrays asked are computed and no more.

    Args:
        operation: The callable, made on the computed values.
        name: The call's name, for the log, the counters and messages.
        args: Positional arguments, possibly holding lazy arrays.
        kwargs: Keyword arguments, possibly holding lazy arrays.

    Returns:
        What the call returns, as it is.

    Raises:
        NotGathered: When a strict array is among the arguments; nothing is computed and the call is not made.
    """
    _hand_out(name, _strict(args, kwargs), False, [lazy._node for lazy in _lazies_in((args, kwargs))],
              f"{name} hands out the values of a lazy array: call .gather() on it first")
    return operation(*_valued(args), **_valued(kwargs))


def _ghosted(obj: Any) -> Any:
    """Replace every lazy array in an argument by an array of no memory with its shape and element type.

    Args:
        obj: An argument, or a list, tuple or dict of arguments.

    Returns:
        The same structure with `rules.ghost` arrays where lazy arrays were.
    """
    if isinstance(obj, LazyArray):
        return rules.ghost(obj._node)
    if isinstance(obj, dict):
        return {key: _ghosted(item) for key, item in obj.items()}
    if isinstance(obj, (list, tuple)):
        return _rebuild_sequence(obj, (_ghosted(item) for item in obj))
    return obj


def _as_array(value: Any, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
    """Answer NumPy's `__array__`: an `ndarray` of a computed value.

    Args:
        value: The computed `ndarray` or NumPy scalar.
        dtype: The element type NumPy asks for, or None for the value's own.
        copy: True when NumPy asks for a copy; None or False when it does not.

    Returns:
        The array itself when no copy and no other type is asked for, as
        `gather()` returns it; otherwise what NumPy makes of it.
    """
    return np.array(value, dtype=dtype, copy=True) if copy else np.asarray(value, dtype=dtype)


def _has_foreign_ufunc(obj: Any) -> bool:
    """Say whether `obj` defines a custom `__array_ufunc__` other than `ndarray` or `LazyArray`.

    Args:
        obj: Any operand passed to a binary operator or ufunc.

    Returns:
        True for foreign NEP-13 types such as Astropy `Quantity` or pandas
        `Series` that override `__array_ufunc__` with a callable of their own.
    """
    kind = type(obj)
    if kind is LazyArray or kind in _PLAIN_OPERAND_TYPES or isinstance(obj, np.generic):
        return False
    hook = getattr(kind, "__array_ufunc__", _MISSING)
    return (hook is not _MISSING and hook is not None
            and hook is not np.ndarray.__array_ufunc__
            and hook is not LazyArray.__array_ufunc__)


# Python binary operator for every ufunc bound in `LazyArray`'s binary dunder methods,
# used when handing off a binary operation to a foreign array-like operand (Bug 5).
_BINARY_OPERATORS = {**NUMBER_OPERATORS, np.matmul: operator.matmul}


def _is_foreign_operand(other: Any) -> bool:
    """Say whether `other` is a foreign array-like type that expects NumPy to defer.

    Follows NumPy's NEP-13 (`__array_ufunc__`) and `__array_priority__` rules
    so foreign types (Astropy `Unit`/`Quantity`, SciPy sparse arrays/matrices
    and `LinearOperator`, pandas `Series`/`DataFrame`, masked arrays, `matrix`)
    receive a materialized `ndarray` via their own operator instead of falling
    into an object array or error.

    Args:
        other: The peer operand of a binary operator.

    Returns:
        True when `other` sets `__array_ufunc__` to `None` or a custom callable,
        or defines `__array_priority__ > 0.0`.
    """
    kind = type(other)
    if kind is LazyArray or kind in _PLAIN_OPERAND_TYPES or isinstance(other, np.generic):
        return False
    hook = getattr(kind, "__array_ufunc__", _MISSING)
    if hook is None:
        return True
    if hook is not _MISSING and hook is not np.ndarray.__array_ufunc__ and hook is not LazyArray.__array_ufunc__:
        return True
    priority = getattr(other, "__array_priority__", None)
    if priority is not None:
        try:
            if priority > _ARRAY_PRIORITY:
                return True
        except TypeError:
            pass
    return False


def _foreign_binary(op: Callable[[Any, Any], Any], call: str, lazy: "LazyArray", other: Any,
                    reflected: bool) -> Any:
    """Materialize `lazy` and evaluate a binary operator with a foreign operand as NumPy would.

    Materializing to a plain `ndarray` ensures both protocols work: objects that
    convert via `__array__` (Astropy `Unit`, SciPy `LinearOperator`, `csr_array.__rmul__`)
    and objects that require `isinstance(other, np.ndarray)` (SciPy `csr_array.__add__`,
    comparisons) behave identically to plain NumPy.

    Args:
        op: Python binary operator callable (e.g. `operator.mul`, `operator.matmul`, `divmod`).
        call: Human-readable call name for logging and error messages.
        lazy: The `LazyArray` operand.
        other: The foreign operand.
        reflected: True when `other` is on the left (`other <op> lazy`).

    Returns:
        The foreign library's result directly, without wrapping it in `LazyArray`.

    Raises:
        NotGathered: When `lazy` is strict.
    """
    _hand_out(call, lazy._node.strict, True, [lazy._node],
              f"{call} hands a lazy array to another library's operator: call .gather() on it first")
    lazy._expose()
    node = lazy._node
    if node.pending:
        evaluate.compute([node], Trigger(graph.NEEDED, call))
    val = compressed.materialize_node(node, expose=True)
    return op(other, val) if reflected else op(val, other)


def _foreign_ufunc(ufunc: np.ufunc, method: str, inputs: tuple, out: tuple | None, kwargs: dict) -> Any:
    """Materialize lazy operands and hand a ufunc call to a foreign `__array_ufunc__` operand.

    When a foreign NEP-13 operand such as Astropy `Quantity` meets a `LazyArray`
    in a ufunc, its own `__array_ufunc__` returns `NotImplemented` because
    `ndarray.__array_ufunc__` defers to `LazyArray`. Materializing the lazy
    operands to plain `ndarray`s and re-invoking the ufunc lets the foreign type
    produce its own result (for example, a `Quantity` with its unit intact).

    Args:
        ufunc: The NumPy ufunc.
        method: The ufunc method name (`"__call__"`, `"reduce"`, etc.).
        inputs: Positional inputs to the ufunc, including at least one foreign operand.
        out: Optional `out=` tuple passed to `__array_ufunc__`.
        kwargs: Remaining keyword arguments for the ufunc call.

    Returns:
        The foreign library's result directly (or `out[0]` when a single lazy
        `out` buffer was written in place and returned).

    Raises:
        NotGathered: When any lazy operand is strict.
    """
    call = f"np.{ufunc.__name__}" if method == "__call__" else f"np.{ufunc.__name__}.{method}"
    lazies = _lazies_in((inputs, out, kwargs))
    _hand_out(call, _strict(inputs, out, kwargs), True, [lazy._node for lazy in lazies],
              f"{call} hands a lazy array to another library's ufunc: call .gather() on it first")
    rebuilt = []
    for lazy in lazies:
        lazy._expose()
        node = lazy._node
        if node.pending:
            rebuilt.append(node)
    if rebuilt:
        evaluate.compute(rebuilt, Trigger(graph.NEEDED, call))
    val_inputs = _valued(inputs)
    val_kwargs = _valued(kwargs)
    val_out = None
    if out is not None:
        val_out = _valued(out)
        val_kwargs["out"] = val_out
    result = getattr(ufunc, method)(*val_inputs, **val_kwargs)
    if out is not None and len(out) == 1 and isinstance(out[0], LazyArray) and result is val_out[0]:
        return out[0]
    return result


def _foreign_array_function(func: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """Materialize lazy operands and hand a NumPy function call to a foreign `__array_function__` type.

    Args:
        func: The public NumPy function dispatched via `__array_function__`.
        args: Positional arguments as written.
        kwargs: Keyword arguments as written.

    Returns:
        The foreign library's result directly, without wrapping it in `LazyArray`.

    Raises:
        NotGathered: When any lazy operand is strict.
    """
    call = f"np.{func.__name__}"
    lazies = _lazies_in((args, kwargs))
    _hand_out(call, _strict(args, kwargs), True, [lazy._node for lazy in lazies],
              f"{call} hands a lazy array to another library's function: call .gather() on it first")
    rebuilt = []
    for lazy in lazies:
        lazy._expose()
        node = lazy._node
        if node.pending:
            rebuilt.append(node)
    if rebuilt:
        evaluate.compute(rebuilt, Trigger(graph.NEEDED, call))
    return func(*_valued(args), **_valued(kwargs))


def _is_sequence_repeat(lazy: "LazyArray", other: Any) -> bool:
    """Say whether multiplying `lazy` and `other` should fall back to Python sequence repetition.

    NumPy integer scalars (`int*`, `uint*`, excluding `bool_` and 0-D `ndarray`)
    implement `__index__`, so multiplying them with a built-in Python sequence
    repeats the sequence instead of calling `np.multiply`.

    Args:
        lazy: The `LazyArray` operand.
        other: The peer operand of `*`.

    Returns:
        True when `other` is a built-in Python sequence and `lazy` is a NumPy integer scalar.
    """
    if not isinstance(other, _PYTHON_SEQUENCES):
        return False
    node = lazy._node
    return node.shape == () and _is_number(node) and node.dtype.kind in "iu"


def _is_bool_pow_two(base: Any, exponent: Any) -> bool:
    """Say whether `base ** exponent` is a boolean array squared by Python `int(2)`.

    NumPy's `ndarray.__pow__` routes `bool_array ** 2` through `np.square`, returning
    `int8`, whereas `np.power(bool_array, 2)` returns `int64`. Scalars (`np.bool_`)
    still return `int64`.

    Args:
        base: Left operand of `**`.
        exponent: Right operand of `**`.

    Returns:
        True when `exponent` is exact Python `int` equal to `2` and `base` is a
        non-scalar boolean array (lazy or `ndarray`).
    """
    if type(exponent) is not int or exponent != 2:
        return False
    if isinstance(base, LazyArray):
        node = base._node
        return node.dtype.kind == "b" and not _is_number(node)
    return isinstance(base, np.ndarray) and base.dtype.kind == "b"


def _binary(ufunc: np.ufunc, reflected: bool = False, written: Callable[..., Any] | None = None) -> Callable[..., Any]:
    """Build the method for a binary operator.

    Args:
        ufunc: The ufunc the operator stands for.
        reflected: True for the method Python calls when the lazy array is on the right.
        written: What the node calls, when that is not the ufunc: the function of the `operator` module for
            an operator that NumPy does not compute by its ufunc alone. `x ** 2` is `ndarray.__pow__`, which
            squares, and takes a reciprocal for -1 and a square root for 0.5; `np.power(x, 2)` runs the
            general loop, ten times slower, and for a complex root gives other bits. The node makes the
            call the program wrote. The ufunc still gives the rule: the shape and the element type are its.

    Returns:
        A method that defers the call, or makes it at once when it cannot be deferred. On two numbers
        (`_number_operands`) the node calls the operator of `NUMBER_OPERATORS`, as NumPy's scalars do.
    """
    name = ufunc.__name__
    call = f"np.{name}"
    operation, ruled_as = (ufunc, None) if written is None else (written, ufunc)
    # None where the ufunc stands for no operator of Python's: `@`.
    on_numbers = NUMBER_OPERATORS.get(ufunc)
    foreign_op = _BINARY_OPERATORS.get(ufunc)
    is_mul = ufunc is np.multiply
    is_pow = written is operator.pow
    comparison_op = operator.eq if ufunc is np.equal else operator.ne if ufunc is np.not_equal else None

    def apply(self, other):
        """Defer the operator's call on the two operands, in the order written."""
        if is_mul and _is_sequence_repeat(self, other):
            return NotImplemented
        if foreign_op is not None and _is_foreign_operand(other):
            return _foreign_binary(foreign_op, call, self, other, reflected)
        args = (other, self) if reflected else (self, other)
        if on_numbers is not None and _number_operands(self, other):
            if reflected and type(other) is complex and self.dtype == PYTHON_FLOAT and not _strict(self):
                # `1j + x`: Python's complex answers for NumPy's float64, which is a `float`, before NumPy is
                # asked, and gives Python's complex. That is no array a lazy one could stand for: a node would
                # say complex128, where Python's complex combines with an array as a number of the program's.
                return _at_once(on_numbers, call, args, {})
            return _on_numbers(on_numbers, ufunc, args, sys._getframe(1))
        if is_pow and _is_bool_pow_two(args[0], args[1]):
            return _at_once(operation, call, args, {})
        if comparison_op is not None:
            try:
                deferred = _try_defer(operation, name, args, {}, ruled_as, sys._getframe(1))
            except TypeError:
                deferred = None
            return deferred if deferred is not None else _at_once(comparison_op, call, args, {})
        deferred = _try_defer(operation, name, args, {}, ruled_as, sys._getframe(1))
        # Not `deferred or ...`: a truth test of a lazy array would compute it.
        return deferred if deferred is not None else _at_once(operation, call, args, {})
    apply.road = ("binary", operation, name, ruled_as, reflected, on_numbers)
    return apply


def _on_numbers(operation: Callable[..., Any], ufunc: np.ufunc, args: tuple, frame: FrameType,
                written: Callable[..., Any] | None = None) -> Any:
    """Defer an operator on two numbers as NumPy's scalars make it, or make it at once.

    The node calls the scalar's operator, under the ufunc's rule. Where that
    rule refuses the operands' types, NumPy's scalar raises an error of its
    own, in other words (`np.complex128(1j) // 2.0`): the call is made at
    once, on the values, for that error.

    Args:
        operation: The function of `operator` (`NUMBER_OPERATORS`).
        ufunc: The ufunc the operator stands for, whose rule gives the shape and element type.
        args: The two operands, in the order written.
        frame: The frame that called the operator.
        written: What the call made at once calls, when the program wrote another function than `operation`:
            `operator.ifloordiv` for `s //= v`. A NumPy scalar has no in-place method, so Python makes it by
            the binary operator, with the same value; but its error names the operator written, `//=`.

    Returns:
        A pending lazy array, or the result made at once.
    """
    name = ufunc.__name__
    try:
        deferred = _try_defer(operation, name, args, {}, ufunc, frame)
    except TypeError:
        deferred = None
    # Not `deferred or ...`: a truth test of a lazy array would compute it.
    return deferred if deferred is not None else _at_once(written or operation, f"np.{name}", args, {})


def _number_operands(lazy: "LazyArray", other: Any) -> bool:
    """Say whether an operator's two operands are numbers, for which NumPy uses the scalar's own operator.

    Args:
        lazy: The lazy array whose method the operator called.
        other: The other operand, on whichever side it was written.

    Returns:
        True when the lazy array is a number (`_is_number`) and the other is
        one too: Python's, NumPy's scalar, or a lazy number. False for an
        array, which NumPy's operator hands to the ufunc, without dimensions
        or not.
    """
    node = lazy._node
    if node.shape != () or not _is_number(node):
        return False
    if isinstance(other, LazyArray):
        theirs = other._node
        return theirs.shape == () and _is_number(theirs)
    return isinstance(other, PLAIN_NUMBERS)


def _unary(ufunc: np.ufunc) -> Callable[..., Any]:
    """Build the method for a unary operator.

    Args:
        ufunc: The ufunc the operator stands for.

    Returns:
        A method that defers the ufunc on the array.
    """
    name = ufunc.__name__
    call = f"np.{name}"

    def apply(self):
        """Defer the operator's ufunc on the array."""
        deferred = _try_defer(ufunc, name, (self,), {}, None, sys._getframe(1))
        return deferred if deferred is not None else _at_once(ufunc, call, (self,), {})
    apply.road = ("unary", ufunc, name)
    return apply


@dataclass(frozen=True)
class _Slot:
    """The place, in an index, of a lazy array whose values come when the write is computed."""

    # Which of the write's lazy index arrays goes here.
    place: int


# Pending arrays in one index that the C core writes down itself; an index with more goes the Python way.
SLOTS_MADE = 8


@dataclass(eq=False, slots=True)
class _Select:
    """What the node of `x[index]` calls when the index holds arrays that were pending: the index with their values put in.

    A class and not a function made inside `_select`, so that the C core can make one too.
    """

    # The index's items, with a `_Slot` where a pending array's value goes.
    template: tuple
    # True when the index was written as a tuple, False for one item.
    whole: bool

    def __call__(self, base: Any, *found: Any) -> Any:
        """Index the computed array with the computed index.

        Args:
            base: The array's value.
            *found: The values of the index's pending arrays, in the order of their slots.

        Returns:
            What NumPy gives for the index.
        """
        parts = tuple(compressed.materialize_value(found[part.place]) if isinstance(part, _Slot) else part
                      for part in self.template)
        return compressed.materialize_value(base)[parts if self.whole else parts[0]]


@dataclass(eq=False, slots=True)
class _AssignThrough:
    """Makes `view[index] = assigned` for an index that held pending arrays: what `_Write` performs for such an assignment."""

    # The index's items, with a `_Slot` where a pending array's value goes.
    template: tuple
    # True when the index was written as a tuple, False for one item.
    whole: bool

    def __call__(self, view: np.ndarray, assigned: Any, *found: Any) -> None:
        """Assign into the part of the copy the target is a view of, through the computed index.

        Args:
            view: That part.
            assigned: The value assigned.
            *found: The values of the index's pending arrays, in the order of their slots.
        """
        parts = tuple(compressed.materialize_value(found[part.place]) if isinstance(part, _Slot) else part
                      for part in self.template)
        view[parts if self.whole else parts[0]] = compressed.materialize_value(assigned)


def _is_number(node: Node) -> bool:
    """Say whether NumPy gives a number, not an array, for a node without dimensions.

    Args:
        node: A node of shape ().

    Returns:
        True for the result of a ufunc or an operator, a reduction, a product, an index or
        a search for one value: NumPy returns a scalar for those, and `s += v` on a scalar makes a
        new scalar and changes nothing that exists. False for what may be an
        array without dimensions, such as `np.zeros(())`, which is written in place.
    """
    if not node.pending:
        # Python's own number too: the value of `1j + x`, which NumPy's float64 leaves to Python's complex.
        return isinstance(node.value, PLAIN_NUMBERS)
    return (isinstance(node.operation, np.ufunc) or node.operation in OPERATOR_FUNCTIONS
            or node.kind in (rules.REDUCTION, rules.MATRIX_PRODUCT, rules.INDEXING, rules.SEARCH)
            or (node.kind == rules.VIEW and node.operation is operator.getitem))


def _is_read_only(node: Node) -> bool:
    """Return whether a computed node represents a non-writeable array or view.

    Args:
        node: A `graph.Node`.

    Returns:
        True for a `Broadcast`, a read-only `Constant`, or a read-only `ndarray`.
    """
    if node.operation is not None or node.failure is not None:
        return False
    val = node.value
    kind = type(val)
    if kind is compressed.Broadcast:
        return True
    if kind is compressed.Constant:
        return val.read_only
    return kind is np.ndarray and not val.flags.writeable


def _may_defer_write(target: "LazyArray") -> bool:
    """Say whether a write into a lazy array can be a node of the graph instead of happening now.

    Args:
        target: The array written into.

    Returns:
        True when nothing outside the layer can know the array's memory (so
        nobody can be watching it for the write), no array made by
        `np.reshape` may be sharing it, the array is writeable, and it is an
        array the layer defers operations on at all. Otherwise the write is
        made at once, in the memory, after everything pending.
    """
    cell = target._cell
    node = cell.node
    # `rules.is_admissible`: no length of zero and an element type the layer defers, remembered by the node's number.
    if not (not node.exposed and node.failure is None and not cell.doubted and not cell.shared_in_doubt()
            and not _is_read_only(node) and node.shape != () and rules.is_admissible(node)):
        return False
    if target._steps:
        if any(step.operation is np.broadcast_to for step in target._steps):
            return False
        seen = target._seen
        if type(seen) is tuple and seen[0] is node and _is_read_only(seen[1]):
            return False
    return not (_views_stand_alone and node.operation is None and _seen_by_a_view(node))


class _Held:
    """Stands where a node stands when `_seen_by_a_view` is tried on an array nothing else refers to."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        """Hold a value as a node holds its own."""
        self.value = value


def _references(node: Any) -> int:
    """Count the references to a node's value, this function's own among them.

    Args:
        node: A computed node, or what stands in for one.

    Returns:
        `sys.getrefcount` of the value.
    """
    return sys.getrefcount(node.value)


# What `_references` reports for a value that its node alone refers to. Measured, not assumed, as in `evaluate`.
_VALUE_ALONE = _references(_Held(np.zeros(1)))
# Whether a view taken at once may be alive that the layer keeps no record of. The C core takes such views once
# `at_once_below` has been given a limit, and they outlive the limit, so this is not cleared with it.
_views_stand_alone = False


def _seen_by_a_view(node: Node) -> bool:
    """Say whether a view the layer keeps no record of may be looking at a computed node's memory.

    A view the C core took at once holds NumPy's view and nothing that
    leads back to the array it is a view of. A write that waits could not
    be shown to it: when the write is computed the view's array still
    refers to the memory, so the write goes to a copy, and the view goes on
    showing what the array held. NumPy's view refers to the array it is a
    view of, and CPython counts references exactly. So a write is made at
    once, where every view sees it, when the array's memory is another
    array's (it is such a view itself) or when anything but the node refers
    to the array. A view the layer does keep a record of, and an `ndarray`
    the program holds, count too; the write is then made at once where it
    could have waited, which costs time and changes no value.

    Args:
        node: A computed node.

    Returns:
        True when a write into the node's array may not wait.
    """
    memory = node.value
    if type(memory) is not np.ndarray:
        return False
    if memory.base is not None:
        return True
    del memory
    return _references(node) > _VALUE_ALONE


def _defer_write(target: "LazyArray", name: str, perform: Callable[..., Any], operands: tuple,
                 frame: FrameType | None = None) -> None:
    """Make a write into a lazy array a node: the array's cell gets new contents, and nothing is computed.

    The node's value is a copy of what the cell held with the write made
    into it. Operations written before the write read the node the cell had,
    so they have the old contents whenever they are computed; the array, its
    other names and its views read the new node from here on.

    Args:
        target: The array written into: a cell's own array, or a view of it.
        name: What to call the node.
        perform: Makes the write: called with the part of the copy the
            target is a view of, then the operands' values.
        operands: What the write reads: lazy arrays, `ndarray`s, numbers.
        frame: The frame that called into the layer, when the caller has it; see `graph.deferred`.
    """
    cell = target._cell
    if graph._flush_armed:
        graph.run_armed_flush()
    run = _Write(target._steps, perform)
    # Read before the cell changes: an operand that is a view of this array is a view of what it held.
    read, strict = _read(operands)
    if _core is not None and _core.write_now(target, perform, read):
        return  # Made in the array's own memory, at once: see `at_once_below`.
    strict = cell.node.strict or strict
    if len(graph.NOT_COMPUTED) >= graph.PENDING_LIMIT:
        evaluate.compute_pending(Trigger(graph.LIMIT, "the limit of pending nodes"))
    held = cell.node
    node = graph.deferred(run, name, (held,) + _snapshot_bare(read), {}, held.shape, held.dtype, rules.WRITE,
                          strict, None, held.spec, frame)
    cell.node = node
    # Drop `held` before notifying so `evaluate.reusable()` sees exact refcounts on the old contents.
    held = None
    graph.notify_deferred(node)
    # Drop `node` before the watermark check so only `cell.node` holds it.
    node = None
    wm = graph.MEMORY_WATERMARK
    if wm > 0 and (graph._approx_leaf_bytes + graph._approx_boundary_bytes) >= max(wm, graph._audit_cooldown_bytes):
        graph.maybe_flush_watermark(is_write=True, is_boundary=True)


def _shape_of(operand: Any) -> tuple[int, ...] | None:
    """Return the shape of something a write reads, or None for what the layer does not look into.

    Args:
        operand: A lazy array, an `ndarray`, a NumPy scalar, a Python number, or anything else.

    Returns:
        The shape; () for a number; None for a list or another object.
    """
    if isinstance(operand, LazyArray):
        return operand._node.shape  # Not `.shape`, which computes when a length is not known.
    if isinstance(operand, (np.ndarray, np.generic)):
        return tuple(operand.shape)
    return () if isinstance(operand, rules.PYTHON_NUMBERS) else None


def _probe_of(operand: Any) -> Any:
    """Return a one-element stand-in for something a write reads, to try the write's types on.

    Args:
        operand: A lazy array, an `ndarray`, a NumPy scalar or a Python number.

    Returns:
        Zeros of its element type and number of dimensions; a number as it is.
    """
    return rules.probe(operand._node if isinstance(operand, LazyArray) else operand)


# Inclusive `(min, max)` integer bounds for each standard NumPy integer dtype, used to
# fast-path in-range Python `int` assignments without allocating a NumPy probe array.
_INTEGER_BOUNDS: dict[np.dtype, tuple[int, int]] = {
    np.dtype(kind): (int(np.iinfo(kind).min), int(np.iinfo(kind).max))
    for kind in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
}
# Magnitude below which a Python `int` always converts to IEEE-754 `float64` without raising
# `OverflowError` (`2^1000` is well below `DBL_MAX ~= 1.797e308`).
_SAFE_FLOAT_INT_BOUND = 1 << 1000


class _ThreadIgnoreMatcher:
    """Warning-filter matcher that matches warnings only on the thread that created it."""

    __slots__ = ("_thread_id",)

    def __init__(self, thread_id: int) -> None:
        """Record the thread whose warnings should be silenced.

        Args:
            thread_id: Identifier returned by `threading.get_ident()`.
        """
        self._thread_id = thread_id

    def match(self, _text: str) -> bool:
        """Return whether the current thread is the one being silenced.

        Args:
            _text: Module name passed by Python's warning filter machinery (unused).

        Returns:
            True when called on `_thread_id`, False on every other thread.
        """
        return threading.get_ident() == self._thread_id


@contextlib.contextmanager
def _silent_probe() -> Iterator[None]:
    """Silence warnings and floating-point flags on this thread during a type probe.

    Delegates to `graph.suppress_warnings()` when available, or installs a
    thread-scoped warning filter directly, avoiding `warnings.catch_warnings()`
    so warning deduplication registries are not reset across the process.

    Yields:
        None, while probe warnings and NumPy floating-point flags are ignored
        on the calling thread.
    """
    suppress = getattr(graph, "suppress_warnings", None)
    if suppress is not None:
        with suppress(), np.errstate(all="ignore"):
            yield
        return
    getter = getattr(warnings, "_get_filters", None)
    filters = warnings.filters if getter is None else getter()
    entry = ("ignore", None, Warning, _ThreadIgnoreMatcher(threading.get_ident()), 0)
    filters.insert(0, entry)
    try:
        with np.errstate(all="ignore"):
            yield
    finally:
        try:
            filters.remove(entry)
        except ValueError:
            pass


def _probe_assignment_value(dtype: np.dtype, value: Any) -> None:
    """Validate that `value` can be assigned into an element of `dtype` using NumPy.

    Assigns `value` into a fresh 0-d probe array of `dtype` with probe warnings
    and floating-point flags suppressed on this thread, so NumPy raises its
    exact `OverflowError`, `ValueError`, or `TypeError` when `value` does not
    fit while leaving any real cast warnings to the deferred execution.

    Args:
        dtype: Target array element type.
        value: Scalar value to test against `dtype`.

    Raises:
        Exception: NumPy's exact exception when `value` cannot be assigned into `dtype`.
    """
    with _silent_probe():
        probe = np.empty((), dtype)
        probe[()] = value


def _assignment_value_fits(dtype: np.dtype, value: Any) -> bool:
    """Say whether `value` is valid for a deferred assignment into an array of `dtype`.

    Fast-paths combinations guaranteed not to raise under NumPy's assignment
    rules (`bool` into any numeric/bool dtype, in-range `int`, `float` into
    bool/float/complex, `complex` into bool/complex, numeric/bool arrays),
    and validates any remaining scalar against a 0-d probe array of `dtype` so
    NumPy's exact exception is raised on the assignment line.

    Args:
        dtype: Target array element type.
        value: Value being assigned (scalar, `ndarray`, or `LazyArray`).

    Returns:
        True when the assignment may be deferred; False when `dtype` or an
        array `value` is outside `rules.DEFERRED_KINDS` so NumPy must run the
        assignment eagerly.

    Raises:
        OverflowError: When an integer or float scalar is out of range for `dtype`.
        ValueError: When a NaN float or invalid scalar cannot convert to `dtype`.
        TypeError: When a complex or incompatible scalar cannot convert to `dtype`.
    """
    dst_kind = dtype.kind
    if dst_kind not in rules.DEFERRED_KINDS:
        return False
    val_type = type(value)
    if val_type is bool:
        return True
    if val_type is int:
        if dst_kind == "b":
            return True
        if dst_kind in "iu":
            bounds = _INTEGER_BOUNDS.get(dtype)
            if bounds is not None and bounds[0] <= value <= bounds[1]:
                return True
        elif -_SAFE_FLOAT_INT_BOUND <= value <= _SAFE_FLOAT_INT_BOUND:
            return True
        _probe_assignment_value(dtype, value)
        return True
    if val_type is float:
        if dst_kind in "bfc":
            return True
        _probe_assignment_value(dtype, value)
        return True
    if val_type is complex:
        if dst_kind in "bc":
            return True
        _probe_assignment_value(dtype, value)
        return True
    if val_type is np.ndarray:
        return value.dtype.kind in rules.DEFERRED_KINDS
    if val_type is LazyArray:
        node = value._node
        if node.dtype.kind not in rules.DEFERRED_KINDS:
            return False
        if (node.shape == () and not node.pending and node.failure is None
                and node.rep == compressed.RepKind.DENSE and isinstance(node.value, np.generic)):
            if node.dtype != dtype and dst_kind in "iu":
                _probe_assignment_value(dtype, node.value)
        return True
    if isinstance(value, np.generic):
        if value.dtype == dtype:
            return True
        if value.dtype.kind in rules.DEFERRED_KINDS and dst_kind in "bfc":
            return True
        _probe_assignment_value(dtype, value)
        return True
    if isinstance(value, LazyArray):
        node = value._node
        if node.dtype.kind not in rules.DEFERRED_KINDS:
            return False
        if (node.shape == () and not node.pending and node.failure is None
                and node.rep == compressed.RepKind.DENSE and isinstance(node.value, np.generic)):
            if node.dtype != dtype and dst_kind in "iu":
                _probe_assignment_value(dtype, node.value)
        return True
    if isinstance(value, np.ndarray):
        return value.dtype.kind in rules.DEFERRED_KINDS
    if isinstance(value, rules.PYTHON_NUMBERS):
        _probe_assignment_value(dtype, value)
        return True
    return False


def _types_fit(call: Callable[..., Any], target: "LazyArray", operands: tuple) -> None:
    """Try a write on one-element stand-ins, so that a write of the wrong types raises on its line.

    Args:
        call: The write, taking the target then the operands.
        target: The array written into.
        operands: What the write reads.

    Raises:
        Exception: NumPy's, for a result that cannot be cast into the target.
    """
    with _silent_probe():
        call(rules.probe(target._node), *(_probe_of(operand) for operand in operands))


def _fit_key(written_by: Any, target: "LazyArray", operands: tuple) -> tuple | None:
    """Write down everything that decides whether an element-by-element write fits, or decline.

    Args:
        written_by: What makes the write: the in-place operator, or the function called with `out=`.
        target: The array written into.
        operands: What the write reads.

    Returns:
        A tuple that two writes share only if `_fits_elementwise` answers
        them alike: what makes the write, then each operand and the target
        as `rules.operand_part` writes them down, which is the shape and
        element type of an array and what counts of a number. None when one
        of them cannot be written down so.
    """
    parts = [written_by]
    for operand in (*operands, target):
        # The operands first and the target last, the order `_fits_elementwise` reads them in: reading
        # a view of an array that was written since makes the view's nodes again.
        part = rules.operand_part(operand._node if isinstance(operand, LazyArray) else operand)
        if not part:
            return None
        parts.append(part)
    return tuple(parts)


def _fits_elementwise(call: Callable[..., Any], target: "LazyArray", operands: tuple, written_by: Any = None) -> bool:
    """Say whether an element-by-element write into an array can be deferred, raising if its types are wrong.

    Args:
        call: The write, taking the target then the operands.
        target: The array written into.
        operands: What the write reads.
        written_by: What stands for `call` in the memory of writes that fit,
            when `call` is a function made for this one write: the NumPy
            function it calls. None when `call` stands for itself.

    Returns:
        True when every operand has a shape the layer knows and they
        broadcast to the target's shape exactly. False sends the write the
        other way, where NumPy makes it at once and raises its own message
        if the shapes are wrong.

    Raises:
        Exception: NumPy's, for a result that cannot be cast into the target.
    """
    key = _fit_key(written_by or call, target, operands)
    if key is not None and key in _fitting:
        return True
    shapes = [_shape_of(operand) for operand in operands]
    if any(shape is None for shape in shapes):
        return False
    try:
        if np.broadcast_shapes(target._node.shape, *shapes) != target._node.shape:
            return False
    except ValueError:
        return False
    _types_fit(call, target, operands)
    if key is not None:
        if len(_fitting) >= FIT_MEMORY_LIMIT:
            _fitting.clear()
        _fitting.add(key)
    return True


def _index_parts(index: Any) -> tuple[Callable[[tuple], Any], list["LazyArray"], list] | None:
    """Take an index apart into what is known now and the lazy arrays whose values come later.

    Args:
        index: What was written between the brackets.

    Returns:
        (a function that puts values in and gives the index back, the lazy
        arrays still pending, the index's items with a `_Slot` for each of
        them). A lazy array that has its values is replaced by them. A
        pending one may be a mask or an array of integers; what the integers
        are is checked against the bounds when the graph is computed. Which
        of those an index may hold together is for `rules.is_array_index`
        to say. None when the index holds a pending lazy array of another
        type, or a lazy array inside a list.
    """
    items = index if isinstance(index, tuple) else (index,)
    pending: list[LazyArray] = []
    template: list[Any] = []
    for item in items:
        if not isinstance(item, LazyArray):
            if _lazies_in(item):
                return None
            template.append(item)
        elif not item._node.pending and item._node.rep == compressed.RepKind.DENSE:
            template.append(item._node.value)
        elif item.dtype.kind not in "biu":
            return None
        else:
            template.append(_Slot(len(pending)))
            pending.append(item)

    def fill(found: tuple) -> Any:
        """Put the pending arrays' values, or what stands in for them, in their places."""
        parts = tuple(found[part.place] if isinstance(part, _Slot) else part for part in template)
        return parts if isinstance(index, tuple) else parts[0]
    return fill, pending, template


def _assignment_fits(target: "LazyArray", parts: tuple, value: Any) -> bool:
    """Say whether `x[index] = value` can be deferred, raising NumPy's error if the index or the shapes are wrong.

    The assignment is tried on arrays of an element type of no size, which
    take no memory: NumPy checks the index against the bounds and the value
    against the shape selected, and raises its own message on the line. A
    pending array in the index is stood in for as `rules.index_stand_in`
    says: zeros for integers, which are in bounds, and a mask that selects nothing.

    Args:
        target: The array assigned into.
        parts: What `_index_parts` returned for the index.
        value: What is assigned.

    Returns:
        False for a value the layer does not know the shape of, and for an
        index of pending arrays that `rules.is_array_index` does not accept.
        Through a mask that is still pending, True for a number, and for an
        array made from a selection by the same mask (`x[mask] = f(y[mask])`),
        which has as many elements as the mask selects whatever that number
        is; False for any other array, which fits or not depending on the
        mask's values. Through pending positions whose number is not known,
        such as `np.flatnonzero(m)`, the same.

    Raises:
        Exception: NumPy's, for an index out of bounds or a value that does not fit.
    """
    fill, pending, _ = parts
    shape = _shape_of(value)
    if shape is None or not graph.is_known(target._cell.node.shape):
        return False
    nodes = tuple(lazy._node for lazy in pending)
    if nodes and not rules.is_array_index(fill(nodes)):
        return False
    if not graph.is_known(shape):
        if len(pending) != 1 or rules.index_mark(nodes[0]) not in shape:
            return False
        # The mask is stood in for by one that selects nothing; so is the value's length along it.
        shape = tuple(length if graph.is_known((length,)) else 0 for length in shape)
    elif shape != () and any(rules.index_mark(node) is not None for node in nodes):
        return False
    ghost = np.empty(target._cell.node.shape, rules.NO_SIZE)
    for step in target._steps:
        ghost = step.of(ghost)
    masks = tuple(rules.index_stand_in(lazy._node) for lazy in pending)
    ghost[fill(masks)] = np.broadcast_to(np.zeros((), rules.NO_SIZE), shape)
    return True


def _assignment_key(target: "LazyArray", parts: tuple, value: Any) -> tuple | None:
    """Write down everything that decides whether `x[index] = value` fits, for an index that holds pending arrays, or decline.

    `_assignment_fits` asks NumPy, on stand-ins without memory. Its answer
    depends on the shape assigned into, on the index as `rules._key` writes
    an index down (each pending array by its shape and element type, each
    other item by its value, a length that is not known by a placeholder),
    and on the value's shape, in which a length that is not known gets the
    placeholder of the mask it came from, or one of its own. Not on any
    array's values: every array in such an index is stood in for.

    Args:
        target: The array assigned into.
        parts: What `_index_parts` returned for the index.
        value: What is assigned.

    Returns:
        A tuple that two assignments share only if `_assignment_fits`
        answers them alike. None when the array is a view by a step that is
        not plain, when its shape or the value's is not one the layer knows,
        or when the index holds what `rules._key` does not write down: a
        list or an `ndarray`, whose values NumPy checks against the bounds.
    """
    fill, pending, _ = parts
    whole = target._cell.node
    if not (whole.spec or graph.spec(whole)):
        return None
    held = None
    for step in target._steps:
        if not step.plain:
            return None
        held = step.shape
    shape = _shape_of(value)
    if shape is None:
        return None
    marks: dict[int, int] = {}
    index = rules._key(operator.getitem, (whole, fill(tuple(lazy._node for lazy in pending))), {}, marks)
    if index is None:
        return None
    written = tuple(length if length < graph.UNKNOWN_FLOOR else marks.setdefault(length, -len(marks) - 1) for length in shape)
    return (held, written, index)


def _select(target: "LazyArray", parts: tuple, frame: FrameType | None = None) -> "LazyArray | None":
    """Defer `x[index]` for an index that holds lazy arrays still pending.

    Args:
        target: The array indexed.
        parts: What `_index_parts` returned for the index; at least one lazy array is pending.
        frame: The frame that called into the layer, when the caller has it; see `graph.deferred`.

    Returns:
        A pending lazy array whose node reads the array and the index's
        arrays, or None when the rules decline and the indexing has to be
        made at once. Selected by a pending mask, it has a length that is
        not known.

    Raises:
        IndexError: NumPy's, for a mask of the wrong shape or index arrays that do not broadcast.
    """
    fill, pending, template = parts
    if graph._flush_armed:
        graph.run_armed_flush()
    nodes = tuple(lazy._node for lazy in pending)
    index = fill(nodes)
    signature = _core.plan(operator.getitem, (target._node, index), {}) if _core is not None else None
    if signature is None or signature is _core.MISS:
        signature = rules.plan(operator.getitem, (target._node, index), {})
        if signature is None:
            return None
    else:
        signature = rules.Signature(*signature)

    run = _Select(_snapshot_bare(tuple(template)), isinstance(index, tuple))
    if len(graph.NOT_COMPUTED) >= graph.PENDING_LIMIT:
        evaluate.compute_pending(Trigger(graph.LIMIT, "the limit of pending nodes"))
    # What `_strict(target, pending)` says, without its search: the lazy arrays are these and no others.
    strict = target._node.strict
    for lazy in pending:
        strict = strict or lazy._node.strict
    node = graph.deferred(run, "getitem", (target._node,) + nodes, {}, signature.shape, signature.dtype, signature.kind,
                          strict, None, signature.spec, frame)
    made = LazyArray(node)
    if signature.shape != () and rules.is_doubtful_view(index):
        # `x[np.argmax(w)]`: a view of a row if the index is a number when computed. Not known yet.
        made._cell.doubted = True
        target._cell.doubt(made)
    wm = graph.MEMORY_WATERMARK
    if wm > 0 and node.operation is not None:
        hard = graph.WATERMARK_HARD_MULTIPLIER * wm
        if (graph._approx_leaf_bytes + graph._approx_boundary_bytes) >= max(hard, graph._audit_cooldown_bytes):
            graph.maybe_flush_watermark(is_write=False, is_boundary=True)
    return made


def _element(target: "LazyArray", index: Any) -> "LazyArray | None":
    """Read one element of an array that has its values, without a node.

    `for i in positions:` and `flags[i]` in a Python loop ask for one
    element per turn. Deferred, each would be a node, and a graph of its own
    as soon as the element is used as an index or tested. Nothing is pending
    under an array that has its values, and NumPy's answer for one element is
    a number, which is a copy and not a view, so nothing is lost by reading it.

    Args:
        target: The array indexed.
        index: What was written between the brackets, with every lazy array in it replaced by its values.

    Returns:
        A lazy array that has its values, holding NumPy's scalar: strict if
        the array is. None when the array is pending or failed, when its
        element type is not one the layer defers, or when the index is
        anything but one whole number for each dimension. Those take the
        ordinary road.

    Raises:
        IndexError: NumPy's, for a position out of bounds.
    """
    node = target._node
    if node.pending or node.failure is not None or node.rep != compressed.RepKind.DENSE or node.dtype.kind not in rules.DEFERRED_KINDS:
        return None
    items = index if isinstance(index, tuple) else (index,)
    if len(items) != len(node.shape):
        return None
    if not all(isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) for item in items):
        return None
    return LazyArray(graph.leaf(node.value[index], ELEMENT_SOURCE, strict=node.strict))


def _plain_item(target: "LazyArray", index: Any, frame: FrameType) -> "LazyArray | None":
    """Defer `x[index]` for an index of whole numbers and slices of them, without asking NumPy for the shape.

    A loop reads `x[i]` with another `i` on every turn, so the answer for
    one index is of no use for the next, and NumPy's own answer costs more
    than the node. `rules.basic_shape` works the shape out. What this
    function returns is what `__getitem__` would have made the long way: it
    is that road, for the indices where every step of it is known beforehand.

    Args:
        target: The array indexed.
        index: An `int`, a slice or a tuple, as written between the brackets.
        frame: The frame that wrote the index.

    Returns:
        One element of an array that has its values, as `_element` gives
        it; or a pending lazy array, a view of `target` unless the index
        leaves no dimension. None when this road does not apply and
        `__getitem__` has to take the long one: an index
        `rules.basic_shape` is not sure of, a shape with a length that is
        not known, an array the layer does not defer operations on.

    Raises:
        IndexError: NumPy's, for a position out of bounds in an array that has its values.
    """
    element = _element(target, index)
    if element is not None:
        return element
    if graph._flush_armed:
        graph.run_armed_flush()
    node = target._node
    if not (node.spec or graph.spec(node)) or not rules.is_admissible(node):
        return None
    shape = rules.basic_shape(node.shape, index)
    if shape is None:
        return None
    if len(graph.NOT_COMPUTED) >= graph.PENDING_LIMIT:
        evaluate.compute_pending(Trigger(graph.LIMIT, "the limit of pending nodes"))
    kwargs: dict = {}
    made = graph.deferred(operator.getitem, "getitem", (node, index), kwargs, shape, node.dtype, rules.VIEW, node.strict,
                          None, 0, frame)
    if shape == ():
        return LazyArray(made)  # A number, which is a copy, not a view.
    step = _Step(operator.getitem, "getitem", (index,), kwargs, shape, node.dtype, made.origin, True)
    return LazyArray(made, target._cell, target._steps + (step,))


def _plain_assignment_fits(target: "LazyArray", index: Any, value: Any) -> bool:
    """Say whether `x[index] = value` is known to fit without asking NumPy for shapes.

    Args:
        target: The array assigned into.
        index: What was written between the brackets.
        value: What is assigned.

    Returns:
        True when the index is one `rules.basic_shape` is sure of, every
        view between the cell and `target` is plain, the value's shape
        broadcasts to the shape selected, and the value fits the target's
        element type. False for everything else, which says nothing about
        the assignment: `_assignment_fits` or `_write` then asks NumPy, and
        NumPy raises its own error if there is one.

    Raises:
        Exception: NumPy's, when the index and shape fit but `value` cannot
            be assigned into `target`'s element type.
    """
    kind = type(index)
    if kind is not int and kind is not slice and kind is not tuple:
        return False
    whole = target._cell.node
    if not (whole.spec or graph.spec(whole)):
        return False
    held = whole.shape
    target_dtype = whole.dtype
    for step in target._steps:
        if not step.plain:
            return False
        held = step.shape
        target_dtype = step.dtype
    selected = rules.basic_shape(held, index)
    if selected is None:
        return False
    shape = _shape_of(value)
    if shape is None or not rules.broadcasts_into(shape, selected):
        return False
    return _assignment_value_fits(target_dtype, value)


def _same_index(first: Any, second: Any) -> bool:
    """Say whether two basic indices are the same.

    Args:
        first: One index.
        second: Another.

    Returns:
        True for equal integers, slices and tuples of them. False for
        anything that cannot be compared plainly, such as an index holding an array.
    """
    try:
        return type(first) is type(second) and bool(first == second)
    except (ValueError, TypeError):
        return False


# The innermost dimension below which an in-place operator made at once is made as an expression and an assignment
# (`_is_short_rows`): the one below which NumPy's call for each row costs more than the row's arithmetic.
SHORT_ROW = 16
# A quicker `part[...] = values` for two float64 arrays of one shape whose rows are a few elements, or None for
# NumPy's own: `fuse.enable()` sets it.
assign_rows: Callable[[np.ndarray, np.ndarray], None] | None = None


def _is_short_rows(node: Node, other: Any) -> bool:
    """Say whether an in-place operator about to be made at once is better made as an expression and an assignment.

    `x[:, :2] += made` on 100,000 rows takes NumPy 861 µs: its loop is
    called for each row of two elements. The sum as an expression of its
    own is a loop of the planner's module over the rows, and its rows are
    then assigned, each in about a fifth of that. A warning the sum raises
    is NumPy's for the same operation on the same line; an error leaves the
    array as it was.

    Args:
        node: The node of the array written into.
        other: What the operator's right-hand side is.

    Returns:
        True when a planner and its assignment are set, the array has its
        values, float64, in two dimensions or more with an innermost shorter
        than `SHORT_ROW` and not in one run, and is large enough for a call
        on it to wait; and `other` is a float64 lazy array of the same shape.
    """
    if evaluate.planner is None or assign_rows is None or not _at_once_limit:
        return False
    value = node.value
    if node.operation is not None or type(value) is not np.ndarray or value.dtype != np.float64:
        return False
    if value.ndim < 2 or value.shape[-1] >= SHORT_ROW or value.flags.c_contiguous or value.size < _at_once_limit:
        return False
    if type(other) is not LazyArray:
        return False
    waiting = other._node
    return waiting.shape == value.shape and waiting.dtype == np.float64


def _in_place(apply: Callable[[Any, Any], Any], symbol: str, ufunc: np.ufunc) -> Callable[..., Any]:
    """Build the method for an in-place operator, which is a write.

    Args:
        apply: The function of the `operator` module, such as `operator.iadd`.
        symbol: The operator as written, for the node, the counters and the log.
        ufunc: The ufunc the operator stands for.

    Returns:
        A method that makes the write a node of the graph when
        `_may_defer_write` allows it, and the array is returned unchanged in
        identity, so every name for it reads the new contents. For a number,
        which cannot be written, the method gives a new lazy array, as
        `s += v` gives a new scalar in NumPy. Otherwise everything pending
        is computed and NumPy applies the operator in the memory.
    """
    def perform(view: np.ndarray, other: Any) -> None:
        """Apply the operator in place to the part of the copy the target is a view of."""
        apply(view, other)

    def write(self, other):
        """Apply the in-place operator with NumPy's meaning."""
        node = self._node
        if node.shape == () and _is_number(node):
            # A number gets a new one, made by the scalar's operator when the operand is a number too (`_binary`).
            if _number_operands(self, other):
                return _on_numbers(NUMBER_OPERATORS[ufunc], ufunc, (self, other), sys._getframe(1), apply)
            return _defer_or_call(ufunc, ufunc.__name__, f"np.{ufunc.__name__}", (self, other), sys._getframe(1))
        # Materialize an unexposed symbolic Constant on the first in-place write against a
        # computed dense operand when `at_once_below` is active, so repeated updates (`density += ...`)
        # stay on `_core.c`'s `ufunc_into_now` fast path instead of building a deferred chain.
        if (_at_once_limit > 0 and not graph._pending and graph.observer is None and not self._steps
                and node.operation is None and node.failure is None and not node.strict and not node.exposed
                and not _is_read_only(node) and not self._cell.doubted and not self._cell.shared_in_doubt()
                and node.rep == compressed.RepKind.SYMBOLIC and type(node.value) is compressed.Constant):
            other_node = other._node if isinstance(other, LazyArray) else None
            if other_node is None or (other_node.operation is None and other_node.failure is None
                                      and not other_node.strict and other_node.rep == compressed.RepKind.DENSE):
                dense = node.value.materialize()
                other_val = other_node.value if other_node is not None else other
                result = apply(dense, other_val)
                self._cell.node = graph.leaf(dense, symbol, graph.AT_ONCE, node.strict)
                return self if result is dense else LazyArray(graph.leaf(result, symbol, graph.AT_ONCE, node.strict))
        if _may_defer_write(self) and _fits_elementwise(apply, self, (other,)):
            # Drop our local ref to the old node before `_defer_write` can run a
            # watermark flush, so `_old_contents` sees no spare ref and writes in place.
            node = None
            _defer_write(self, symbol, perform, (other,), sys._getframe(1))
            return self
        graph.fallback(graph.WRITE, symbol)
        trigger = Trigger(graph.WRITE, symbol)
        if _is_short_rows(node, other):
            # NumPy would make the operator a row at a time. The operator's own expression is made instead, which
            # a planner computes by a loop over the rows, and the result's rows are assigned.
            made = _defer_or_call(ufunc, ufunc.__name__, f"np.{ufunc.__name__}", (self, other), sys._getframe(1))
            evaluate.compute_pending(trigger)
            result = _valued(made)
            target_val = self._node.value
            if (type(target_val) is np.ndarray and type(result) is np.ndarray
                    and result.shape == target_val.shape and result.dtype == target_val.dtype):
                assign_rows(target_val, result)
                return self
        return _in_place_now(apply, symbol, self, other, trigger)
    write.road = ("inplace", apply, symbol, perform)
    return write


def _in_place_now(apply: Callable[[Any, Any], Any], symbol: str, target: "LazyArray", other: Any,
                  trigger: Trigger) -> "LazyArray":
    """Make an in-place operator at once: everything pending first, then NumPy's operator on the memory.

    Args:
        apply: The function of the `operator` module, such as `operator.iadd`.
        symbol: The operator as written, for the result's node when it is a new array.
        target: The lazy array the operator is written on.
        other: The operator's right-hand side.
        trigger: What the computing is logged as.

    Returns:
        `target` itself when NumPy wrote into its memory, so every name for
        it reads the new contents; a new lazy array when NumPy gave a new
        value instead, as for a number, whose `s op= v` is `s = s op v`.

    Raises:
        Exception: NumPy's, for operands the operator does not take.
    """
    other_lazies = _lazies_in(other)
    for lazy in other_lazies:
        _ = lazy._node
    _ = target._node
    if evaluate.before_write is not None:
        evaluate.before_write()
    evaluate.compute_pending(trigger)
    _materialize_cell_for_write(target, trigger)
    needed = [target._node] + [lazy._node for lazy in other_lazies]
    evaluate.compute(needed, trigger)
    value = target._node.value
    result = apply(value, _valued(other))
    return target if result is value else LazyArray(graph.leaf(result, symbol, graph.AT_ONCE, target._node.strict))


def _in_place_at_once(apply: Callable[[Any, Any], Any], symbol: str) -> Callable[..., Any]:
    """Build the method for an in-place operator that is never deferred: `@=`.

    `x @= y` is not element by element: each element written reads a row
    of what `x` held, so the write is no update of each element by its own
    old value, which is what a deferred write is (`_fits_elementwise`). It
    is made as a write that cannot wait is: everything pending is computed
    and NumPy's operator writes into the array's memory, with NumPy's error
    for operands of the wrong shape.

    Args:
        apply: The function of the `operator` module, `operator.imatmul`.
        symbol: The operator as written, for the counters and the log.

    Returns:
        The method. It returns the array itself, written into, or what NumPy
        gave for a number, which it does not write into: NumPy's scalars
        have no `@=` and raise its `TypeError`.
    """
    def write(self, other):
        """Apply the in-place operator at once, with NumPy's meaning."""
        graph.fallback(graph.WRITE, symbol)
        return _in_place_now(apply, symbol, self, other, Trigger(graph.WRITE, symbol))
    return write


def _divmod(reflected: bool = False) -> Callable[..., Any]:
    """Build the method for `divmod()`, which is made at once.

    `divmod(x, y)` is `np.divmod`, a ufunc of two outputs, and the deferred
    set holds ufuncs of one (docs/lazy-design.md, "The deferred set"). It is
    not written as `x // y` and `x % y` either: NumPy's warnings for it name
    `divmod`, and on two numbers it is the scalar's own `divmod`. So it is
    made at once, on the values, by Python's `divmod` as the program wrote it.

    Args:
        reflected: True for the method Python calls when the lazy array is on the right.

    Returns:
        A method that gives the quotient and the remainder as a tuple of two
        lazy arrays that have their values.
    """
    def apply(self, other):
        """Make `divmod` on the two operands at once, in the order written."""
        if _is_foreign_operand(other):
            return _foreign_binary(divmod, DIVMOD_CALL, self, other, reflected)
        args = (other, self) if reflected else (self, other)
        return _at_once(divmod, DIVMOD_CALL, args, {})
    return apply


def _write_out(function: Callable[..., Any], call: str, args: tuple, target: Any) -> bool:
    """Defer a call that writes its result into `out=`, when that is safe.

    Args:
        function: A ufunc, or one of OUT_FUNCTIONS.
        call: What to call the node.
        args: The call's positional arguments.
        target: What was given as `out`.

    Returns:
        True when the write was made a node. False when it has to be made at once.

    Raises:
        Exception: NumPy's, for a result that cannot be cast into `out`.
    """
    into = _Into(function)
    if not isinstance(target, LazyArray) or not _may_defer_write(target) or not _fits_elementwise(into, target, args, function):
        return False
    _defer_write(target, call, into, args)
    return True


def _reduction(function: Callable[..., Any], name: str) -> Callable[..., Any]:
    """Build the method form of a reduction.

    Args:
        function: The NumPy function whose rule gives the shape and element type, such as `np.sum`.
        name: The method's name, such as "sum". `dot` and `copy` are built the same way.

    Returns:
        A method that defers the call as it was written: the node calls the
        same method on the computed value, with the arguments that were
        given, given the same way. `x.sum()` is not turned into
        `np.sum(x, axis=None, keepdims=False)`. The values would be the same,
        but code that looks at how a call is spelled would not treat it the
        same: the kernels of `hotkernels.install()` take `x.sum()` and leave a
        sum that names an axis or `keepdims` to NumPy. A call that names an
        output, by keyword or by position (`x.sum(0, None, y)`), is a write
        into it, made after everything pending is computed (`_write_named`).
    """
    method = _method(name)
    # Where the method takes `out` by position; kept by the function that calls it, for the C core's road too.
    place = _out_places[method] = _parameter_place(getattr(np.ndarray, name))

    def reduce(self, *args, **kwargs):
        """Reduce the array, with the arguments `ndarray`'s method of this name takes."""
        operands = (self,) + args
        target = _named_out(place, operands, kwargs)
        if target is not None:
            return _write_named(method, f"ndarray.{name}", operands, kwargs, target)
        deferred = _try_defer(method, name, operands, kwargs, function, sys._getframe(1))
        return deferred if deferred is not None else _at_once(method, f"ndarray.{name}", operands, kwargs)
    reduce.road = ("reduction", method, name, function)
    return reduce


class LazyArray:
    """An array whose values may not have been computed yet.

    Its shape and element type are known from the start, but for one length
    of what a pending mask selects. It is not an `ndarray`: an `ndarray` owns
    memory that anything may read at any time, and a pending array has none.
    """

    __slots__ = ("_held", "_steps", "_seen", "__weakref__")
    # So that type(x) prints the name a user imports, not the file the class is written in.
    __module__ = "hotkernels"
    # Arrays compare element by element, so they cannot be hashed. As for `ndarray`.
    __hash__ = None

    def __init__(self, node: Node, cell: _Cell | None = None, steps: tuple[_Step, ...] = ()) -> None:
        """Make a lazy array.

        Args:
            node: The node of the graph the array stands for now.
            cell: The cell the array is a view into, or None for an array of its own, which gets a new cell.
            steps: For a view, the view operations from the cell's contents to this array.
        """
        if cell is None:
            self._held = _Cell(node)
            self._steps = steps
            self._seen = None
        else:
            self._held = cell
            self._steps = steps
            # For a view: the cell's contents the node was made from, and the node. Nothing reads it for an array of its own.
            self._seen = (cell.node, node)

    @property
    def _cell(self) -> _Cell:
        """The cell the array looks into.

        `_held` is the cell, for every array this file makes. The C core
        makes one more form, for the result of a call it made at once: the
        array holds the value NumPy gave and nothing else, with one of
        `VALUED` in `_seen`. Such an array has no node and no cell, because
        most are read by the next small call and dropped, and the three
        objects cost more than the call. A view taken at once is such an
        array too, holding NumPy's view: see `_may_defer_write` for what
        that asks of a write. The first thing that asks for the
        cell or the node gets them made here, as `graph.leaf` makes a node
        for any array that has its values, and from then on the array is
        like every other.

        Returns:
            The cell, made now for an array that held its value alone.
        """
        held = self._held
        if type(held) is not _Cell:
            seen = self._seen
            kind, strict = seen[0], seen[1]
            exposed = len(seen) == 3 and bool(seen[2])
            held = self._held = _Cell(graph.leaf(held, kind=kind, strict=strict, exposed=exposed))
            self._seen = None
            _track(self)
        return held

    @property
    def _node(self) -> Node:
        """The node the array stands for now.

        Returns:
            The cell's contents for an array of its own. For a view, the
            view of them: made again, as deferred nodes, when a write has
            given the cell new contents since the view was last read.
        """
        if not self._steps:
            return self._cell.node
        contents, node = self._seen
        cell_node = self._cell.node
        if contents is not cell_node or (
            node.rep != 0 and cell_node.rep == 0 and type(node.value) is not compressed.Broadcast
        ):
            node = cell_node
            for step in self._steps:
                node = graph.deferred(step.operation, step.name, (node,) + step.tail, step.kwargs, step.shape, step.dtype,
                                      rules.VIEW, node.strict, step.origin)
            self._seen = (cell_node, node)
        return node

    def _expose(self) -> None:
        """Note that the array's memory is known outside the layer from now on, so a write into it is made at once."""
        cell_node = self._cell.node
        if evaluate.before_expose is not None and cell_node.operation is None and cell_node.failure is None:
            evaluate.before_expose(cell_node.value)
        if (self._steps and cell_node.rep != compressed.RepKind.DENSE
                and cell_node.operation is None and cell_node.failure is None):
            _replace_compressed_cell(self._cell, expose=True)
            return
        compressed.materialize_node(cell_node, expose=True)
        seen = self._seen
        if type(seen) is tuple and seen[1] is not cell_node:
            if (self._steps and seen[1].rep != compressed.RepKind.DENSE
                    and cell_node.rep == compressed.RepKind.DENSE
                    and type(seen[1].value) is not compressed.Broadcast):
                # Do not materialize a stale symbolic view node into a disjoint buffer.
                return
            if evaluate.before_expose is not None and seen[1].operation is None and seen[1].failure is None:
                evaluate.before_expose(seen[1].value)
            compressed.materialize_node(seen[1], expose=True)

    # ---- Known without computing.

    def _settled_shape(self) -> tuple[int, ...]:
        """Return the shape with every length known.

        Returns:
            The node's shape. When one of its lengths is how many elements a
            pending mask selects, the array is computed first, and the log
            says so: the length is a value.

        Raises:
            NotGathered: For such a shape, on a strict array.
        """
        node = self._node
        if not graph.is_known(node.shape):
            what = "The shape of what a mask selects"
            _hand_out(what, node.strict, False, [node], f"{what} needs the mask's values: call .gather() first")
        return node.shape

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape NumPy would give the array."""
        return self._settled_shape()

    @shape.setter
    def shape(self, shape: Any) -> None:
        """Give the array another shape where it is, as `x.shape = s` does to an `ndarray`.

        Nothing is computed and nothing is copied. The array becomes a view
        of its own contents in the new shape: other arrays that look at the
        same memory keep their shapes, and a write through either is seen by
        both, as with NumPy.

        Args:
            shape: The new shape: a whole number or a sequence of them, one of which may be -1.

        Raises:
            ValueError: With NumPy's words, when the shape does not hold the array's elements.
            AttributeError: NumPy's own, when the array is computed, if its
                memory cannot be read in the new shape without a copy.
        """
        size = int(np.prod(self._settled_shape(), dtype=np.int64))
        wanted = _resolved_shape(shape, size)
        node = self._node
        made = graph.deferred(_set_shape, SHAPE_ASSIGNMENT, (node, wanted), {}, wanted, node.dtype, rules.VIEW,
                              node.strict, None, 0, sys._getframe(1))
        step = _Step(_set_shape, SHAPE_ASSIGNMENT, (wanted,), {}, wanted, node.dtype, made.origin)
        self._steps = self._steps + (step,)
        self._seen = (self._cell.node, made)

    @property
    def dtype(self) -> np.dtype:
        """The element type NumPy would give the array: NumPy's own `dtype` object."""
        return self._node.dtype

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return len(self._node.shape)

    @property
    def size(self) -> int:
        """The number of elements."""
        return int(np.prod(self._settled_shape(), dtype=np.intp))

    @property
    def itemsize(self) -> int:
        """The size of one element, in bytes."""
        return self._node.dtype.itemsize

    @property
    def nbytes(self) -> int:
        """The size of the values, in bytes, once computed."""
        return self.size * self.itemsize

    @property
    def T(self) -> "LazyArray":
        """The transpose, deferred."""
        return _view(np.transpose, (self,), sys._getframe(1))

    def _get_value_attribute(self, name: str) -> Any:
        """Read a value-bearing `ndarray` attribute such as `.real`, `.imag`, or `.flat`.

        Args:
            name: The attribute name to read on the materialized value.

        Returns:
            The attribute returned by NumPy on the materialized, exposed value.

        Raises:
            NotGathered: On a strict array, without computing.
        """
        what = f"The attribute .{name}"
        _hand_out(what, self._node.strict, True, [self._node],
                  f"{what} needs the values of a lazy array: call .gather() first")
        self._expose()
        node = self._node
        if node.pending:
            evaluate.compute([node], Trigger(graph.NEEDED, what))
        return getattr(compressed.materialize_node(node, expose=True), name)

    def _set_value_attribute(self, name: str, value: Any) -> None:
        """Write to a writable `ndarray` attribute such as `.real`, `.imag`, or `.flat`.

        Args:
            name: The attribute name to assign on the dense backing array.
            value: The value to assign; any lazy arrays inside it are computed first.
        """
        call = f"x.{name} = v"
        graph.fallback(graph.WRITE, call)
        trigger = Trigger(graph.WRITE, call)
        val_lazies = _lazies_in(value)
        for lazy in val_lazies:
            _ = lazy._node
        if evaluate.before_write is not None:
            evaluate.before_write()
        evaluate.compute_pending(trigger)
        _materialize_cell_for_write(self, trigger)
        evaluate.compute([self._node, *(lazy._node for lazy in val_lazies)], trigger)
        setattr(self._node.value, name, _valued(value))

    @property
    def real(self) -> Any:
        """The real part of the array, materialized and exposed."""
        return self._get_value_attribute("real")

    @real.setter
    def real(self, value: Any) -> None:
        """Assign into the real part of the array in place."""
        self._set_value_attribute("real", value)

    @property
    def imag(self) -> Any:
        """The imaginary part of the array, materialized and exposed."""
        return self._get_value_attribute("imag")

    @imag.setter
    def imag(self, value: Any) -> None:
        """Assign into the imaginary part of the array in place."""
        self._set_value_attribute("imag", value)

    @property
    def flat(self) -> Any:
        """A 1-D iterator over the array, materialized and exposed."""
        return self._get_value_attribute("flat")

    @flat.setter
    def flat(self, value: Any) -> None:
        """Assign through the array's 1-D flat iterator in place."""
        self._set_value_attribute("flat", value)

    def __len__(self) -> int:
        """Return the length of the first dimension, as for an `ndarray`."""
        if not self._node.shape:
            raise TypeError("len() of unsized object")
        return self._settled_shape()[0]

    def __repr__(self) -> str:
        """Describe the array without computing it and without showing values."""
        return f"LazyArray({self.dtype}, shape={graph.shape_text(self._node.shape)}, {self._node.state})"

    def explain(self) -> str:
        """Return the pending graph of this array as text. Computes nothing."""
        return explain.render(self._node)

    def graph(self) -> record.Graph:
        """Return the pending graph of this array as an object. Computes nothing.

        Returns:
            Plain data: no array and no live node. It can be written as JSON
            or opened as a page in the browser.
        """
        return record.graph_of(self._node)

    # ---- The way to ask for values.

    def gather(self) -> Any:
        """Compute the array.

        Returns:
            What NumPy would have returned for it: an `ndarray`, or a NumPy
            scalar where NumPy gives one. It is the array the lazy array
            holds, not a copy, and the lazy array stays usable.

        Raises:
            Exception: What computing it raised, with a note naming the line
                that wrote the operation.
        """
        if self._steps:
            _replace_compressed_cell(self._cell, expose=True)
        evaluate.compute([self._node], Trigger(graph.GATHER, "gather"))
        self._expose()
        return compressed.materialize_node(self._node, expose=True)

    # ---- Everything else that needs values: computed and logged, or refused for a strict array.

    __float__ = _leaving("float()", float)
    __int__ = _leaving("int()", int)
    __complex__ = _leaving("complex()", complex)
    __bool__ = _leaving("A truth test (if, while, and, or, not)", bool)
    __index__ = _leaving("Use as an index or in range()", operator.index, shaped=INDEX_REFUSAL)
    # NumPy's scalars answer `round` and `math.trunc`, its arrays do not; `math.floor` and `math.ceil` go through
    # `__float__` for both, so they need no method here.
    __round__ = _leaving("round()", _rounded, shaped=ROUND_REFUSAL)
    __trunc__ = _leaving("math.trunc()", math.trunc, shaped=TRUNC_REFUSAL)
    __contains__ = _leaving("The in operator", operator.contains)
    # np.asarray(x), ndarray[i] = x, and every library that asks NumPy for an
    # array. The receiver holds the array and may write: everything pending first.
    __array__ = _leaving("Conversion to an ndarray", _as_array, everything=True)
    # np.from_dlpack(x) and other libraries' from_dlpack: the receiver shares the memory, so everything pending first.
    __dlpack__ = _leaving(DLPACK, _dlpack, everything=True)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Say where the array lives, as DLPack asks before it asks for the memory: the CPU, as for every `ndarray`."""
        return DLPACK_DEVICE

    @property
    def device(self) -> str:
        """The device of the array API: "cpu", as for every `ndarray`. Nothing is computed."""
        return DEVICE

    def __delitem__(self, index: Any) -> None:
        """Refuse `del x[i]` with NumPy's `ValueError`: an array's elements cannot be deleted.

        Args:
            index: The index given.

        Raises:
            ValueError: Always.
        """
        raise ValueError(DELETE_REFUSAL)

    # ---- Copying and pickling.

    def __copy__(self) -> "LazyArray":
        """Answer `copy.copy(x)` as `ndarray.__copy__` does: a copy that keeps the layout, deferred.

        Returns:
            A new array of its own, which a write into either never reaches
            the other: `np.copy(x)`, deferred, which keeps the layout as
            `ndarray.__copy__` does; for an array without dimensions
            `x.copy()`, which keeps a NumPy scalar a scalar.
        """
        return np.copy(self) if self._node.shape else self.copy()

    def __deepcopy__(self, memo: dict) -> "LazyArray":
        """Answer `copy.deepcopy(x)` as `ndarray.__deepcopy__` does.

        Args:
            memo: What `copy.deepcopy` has copied so far, by identity.

        Returns:
            For an array of numbers, the same as `copy.copy(x)`. For an array
            of objects, NumPy's deep copy of each element, made at once.
        """
        if self._node.dtype.kind != OBJECT_KIND:
            return self.__copy__()
        return _at_once(lambda value: copy.deepcopy(value, memo), "copy.deepcopy", (self,), {})

    def __reduce_ex__(self, protocol: int) -> tuple:
        """Pickle the values: `pickle.loads` gives a lazy array that has them.

        Args:
            protocol: The pickle protocol. From protocol 5 on, NumPy may hand
                its memory to a buffer callback instead of copying it, so
                everything pending is computed first, as for `np.asarray(x)`;
                before it, the array is copied and only it is computed.

        Returns:
            `(_unpickled, (value,))`, the value an `ndarray` or a NumPy scalar
            pickled by NumPy.

        Raises:
            NotGathered: For a strict array: the values would leave without `gather()`.
        """
        everything = protocol >= OUT_OF_BAND_PROTOCOL
        _hand_out(PICKLING, self._node.strict, everything, [self._node],
                  f"{PICKLING} needs the values of a lazy array: call .gather() first")
        if everything:
            self._expose()
            node = self._node
            if node.pending:
                evaluate.compute([node], Trigger(graph.NEEDED, PICKLING))
        return _unpickled, (compressed.materialize_node(self._node, expose=everything),)

    def __reduce__(self) -> tuple:
        """Pickle the values as `__reduce_ex__` does for protocol 2, as `ndarray.__reduce__` gives them in-band.

        Returns:
            What `__reduce_ex__` returns.
        """
        return self.__reduce_ex__(REDUCE_PROTOCOL)

    def __getstate__(self) -> None:
        """Give no state, as `ndarray` gives none: the layer's own state is a graph, not the array.

        Returns:
            None. Pickling and copying use `__reduce_ex__`, `__copy__` and
            `__deepcopy__`, and none of them asks for this.
        """
        return None

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the first dimension.

        For a 1-D non-strict array, computes the array once if pending and
        yields NumPy scalar elements (matching `ndarray.__iter__`), so
        hash-based consumers such as `set(x)` and pandas `.isin(x)` receive
        hashable scalars instead of unhashable 0-D `LazyArray` handles. For
        multi-dimensional arrays and strict arrays, yields lazy views/elements
        `self[0]`, `self[1]`, ... without computing values.

        Returns:
            An iterator of NumPy scalars for 1-D non-strict arrays, or an
            iterator of `LazyArray` slices/elements otherwise.

        Raises:
            TypeError: For an array without dimensions, as NumPy raises.
        """
        node = self._node
        if not node.shape:
            raise TypeError("iteration over a 0-d array")
        if len(node.shape) == 1 and not node.strict:
            self._settled_shape()
            if node.pending or node.failure is not None:
                _hand_out(_ITER_1D, False, False, [node],
                          f"{_ITER_1D} needs the values of a lazy array: call .gather() first")
            return iter(compressed.materialize_value(node.value))
        return (self[position] for position in range(self._settled_shape()[0]))

    def __format__(self, spec: str) -> str:
        """Format the description, or with a specification the value.

        Args:
            spec: The format specification. Empty for `f"{x}"`.

        Returns:
            The description, as `print(x)` shows it, for an empty
            specification. For one such as `.3f`, the value formatted with it.

        Raises:
            NotGathered: For a specification, on a strict array.
        """
        if not spec:
            return repr(self)
        what = f"Formatting with '{spec}'"
        _hand_out(what, self._node.strict, False, [self._node], f"{what} needs the values of a lazy array: call .gather() first")
        return format(compressed.materialize_value(self._node.value), spec)

    def __getattr__(self, name: str) -> Any:
        """Answer a method this class does not define with `ndarray`'s, made at once.

        Args:
            name: The attribute asked for.

        Returns:
            For a method of `ndarray`, a function that makes the call at once
            on the gathered array; after computing everything pending, if the
            method writes into the array or into an output the call names
            (`x.cumsum(out=y)`, `x.clip(0, 1, y)`). For a method that gives the
            values as Python data or sends them out (`x.tolist()`,
            `x.tofile(f)`), a function that computes the array and no more,
            and refuses for a strict array before computing. For an array
            without dimensions, an attribute NumPy's scalar of its element
            type has and `ndarray` lacks (`x.is_integer()`, `x.numerator`)
            is answered the same way.

        Raises:
            AttributeError: For a name `ndarray` lacks, and for every name
                that starts with an underscore. NumPy looks for
                `__array_interface__` and `__array_struct__` before it calls
                `__array__`; answering those would hand it the memory without
                the layer noticing, and `ndarray._set_shape` would change the
                computed array behind it.
            NotGathered: On a strict array, for an attribute that is not a
                method (`x.flat`, `x.real`, `x.data`): those are the values
                themselves. Otherwise the array is computed, with everything
                else pending, and the attribute of the result is returned.
        """
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        try:
            attribute = getattr(np.ndarray, name)
        except AttributeError:
            return self._scalar_attribute(name)
        if not callable(attribute):
            what = f"The attribute .{name}"
            _hand_out(what, self._node.strict, True, [self._node], f"{what} needs the values of a lazy array: call .gather() first")
            self._expose()
            node = self._node
            if node.pending:
                evaluate.compute([node], Trigger(graph.NEEDED, what))
            return getattr(compressed.materialize_node(node, expose=True), name)
        method, call = _method(name), f"ndarray.{name}"
        if name in WRITING_METHODS:
            return lambda *args, **kwargs: _write(method, call, (self,) + args, kwargs, (self,))
        if name in VALUE_METHODS:
            return lambda *args, **kwargs: _send(method, call, (self,) + args, kwargs)
        if name in MEMORY_METHODS:
            return lambda *args, **kwargs: self._set_memory(method, call, args, kwargs)
        place = _out_place(attribute)
        return lambda *args, **kwargs: _method_at_once(method, call, place, (self,) + args, kwargs)

    def _scalar_attribute(self, name: str) -> Any:
        """Answer an attribute that NumPy's scalars have and `ndarray` lacks, for an array without dimensions.

        Args:
            name: The attribute asked for.

        Returns:
            For a method (`is_integer`, `as_integer_ratio`, `hex`,
            `bit_count`), a function that computes the array, as `_send`
            does, and calls it on the value. For any other attribute
            (`numerator`), the value's attribute, computed the same way.

        Raises:
            AttributeError: For an array with a dimension or of objects, and
                for a name the scalar type lacks too.
            NotGathered: For a strict array, with nothing computed.
        """
        node = self._node
        owner = node.dtype.type
        if node.shape or node.dtype.kind == OBJECT_KIND or not hasattr(owner, name):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        call = f"{owner.__name__}.{name}"
        if callable(getattr(owner, name)):
            method = _method(name)
            return lambda *args, **kwargs: _send(method, call, (self,) + args, kwargs)
        return _send(getattr, call, (self, name), {})

    def _set_memory(self, method: Callable[..., Any], call: str, args: tuple, kwargs: dict) -> None:
        """Make a call that changes what NumPy says of the array's memory: `x.setflags(write=False)`.

        It is made as a write is made at once, after everything pending, and
        the memory is known outside the layer from then on, so a later write
        into the array is made at once too, where NumPy refuses it if the
        array was made read-only.

        Args:
            method: The function that calls the method on the computed array.
            call: The call's name, for the counters and the log.
            args: The method's positional arguments.
            kwargs: Its keyword arguments.
        """
        _write(method, call, (self,) + args, kwargs, (self,))
        self._expose()

    # ---- NumPy's two protocols.

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: Any, out: tuple | None = None, **kwargs: Any) -> Any:
        """Receive every ufunc call that involves a lazy array.

        `np.exp(x)`, `np.add(a, x)`, `np.add.reduce(x)` arrive here, and so do
        `a + x` and `a += x` for an `ndarray` `a`, whose operators call the ufunc.

        Args:
            ufunc: The ufunc.
            method: "__call__" for a plain call, or the ufunc method: "reduce", "accumulate", "outer", "at".
            *inputs: The ufunc's inputs as written.
            out: The output arrays, when the call names any.
            **kwargs: Any other keyword of the call.

        Returns:
            A pending lazy array for a call that is deferred; the output for
            a call that writes; the foreign library's result when another
            operand defines a custom `__array_ufunc__`; otherwise the result
            made at once.
        """
        if any(_has_foreign_ufunc(arg) for arg in inputs) or (
            out is not None and any(_has_foreign_ufunc(arg) for arg in out)
        ):
            return _foreign_ufunc(ufunc, method, inputs, out, kwargs)
        if method == "__call__" and out is None:
            deferred = _try_defer(ufunc, ufunc.__name__, inputs, kwargs, None, sys._getframe(1))
            return deferred if deferred is not None else _at_once(ufunc, f"np.{ufunc.__name__}", inputs, kwargs)
        call = f"np.{ufunc.__name__}" if method == "__call__" else f"np.{ufunc.__name__}.{method}"
        if out is not None:
            if method == "__call__" and len(out) == 1 and not kwargs and _write_out(ufunc, ufunc.__name__, inputs, out[0]):
                return out[0]
            _write(getattr(ufunc, method), call, inputs, {**kwargs, "out": out}, out)
            return out[0] if len(out) == 1 else out
        if method == WRITING_UFUNC_METHOD:
            return _write(getattr(ufunc, method), call, inputs, kwargs, inputs[:1])
        return _at_once(getattr(ufunc, method), call, inputs, kwargs)

    def __array_function__(self, func: Callable[..., Any], types: tuple, args: tuple, kwargs: dict) -> Any:
        """Receive every call of a NumPy function that involves a lazy array.

        `np.sum(x)`, `np.where(c, x, y)`, `np.transpose(x)`, `np.linalg.solve(m, x)`
        and `np.concatenate([a, x])` arrive here, with the function and its
        arguments as written.

        Args:
            func: The public NumPy function.
            types: The array types NumPy found among the arguments. Not used.
            args: The positional arguments as written.
            kwargs: The keyword arguments as written.

        Returns:
            An answer from the shape alone; a pending lazy array; the output
            of a call that writes; the foreign library's result when another
            operand type defines a custom `__array_function__`; or the result
            made at once.
        """
        if any(
            t not in (np.ndarray, LazyArray)
            and getattr(t, "__array_function__", None) not in (None, np.ndarray.__array_function__)
            for t in types
        ):
            return _foreign_array_function(func, args, kwargs)
        # The output the call names, by keyword or by position: `np.sum(x, 0, None, y)` writes into `y`.
        place = _out_place(func)
        target = _named_out(place, args, kwargs)
        if func not in HANDLED_APART and target is None:
            if func in (np.reshape, np.transpose, np.squeeze, np.expand_dims, np.ravel):
                sym = _try_symbolic_view(func, args, kwargs)
                if sym is not None:
                    return sym
            # The common case, which none of the roads below takes.
            deferred = _try_defer(func, func.__name__, args, kwargs, None, sys._getframe(1))
            return deferred if deferred is not None else _at_once(func, f"np.{func.__name__}", args, kwargs)
        call = f"np.{func.__name__}"
        if func in SHAPE_QUESTIONS and len(args) == 1 and not kwargs and isinstance(args[0], LazyArray):
            return getattr(args[0], SHAPE_QUESTIONS[func])
        if func in SENDING_FUNCTIONS:
            return _send(func, call, args, kwargs)
        if func in TYPE_QUESTIONS and all(graph.is_known(lazy._node.shape) for lazy in _lazies_in((args, kwargs))):
            # The answer follows from shapes and element types, which are known: asked of arrays of no memory.
            return func(*_ghosted(args), **_ghosted(kwargs))
        if target is not None:
            args, kwargs = _out_by_keyword(place, args, kwargs)
            if func in OUT_FUNCTIONS and set(kwargs) == {"out"} and _write_out(func, func.__name__, args, target):
                return target
            _write(func, call, args, kwargs, target if isinstance(target, tuple) else (target,))
            return target
        if func in WRITING_FUNCTIONS:
            return _write(func, call, args, kwargs, args[:1])
        if func in SHAPED_LIKE and isinstance(args[0], LazyArray) and graph.is_known(args[0]._node.shape) \
                and not _lazies_in((args[1:], kwargs)):
            # Keep `zeros_like`/`ones_like`/`full_like` symbolic when enabled (even via real `numpy`).
            from . import namespace as _ns
            if _ns._symbolic_enabled and func in (np.zeros_like, np.ones_like, np.full_like):
                sym = _ns._try_make_symbolic_constant(func.__name__, args, kwargs, args[0]._node.strict)
                if sym is not None:
                    return sym
            # Only the shape and element type of the argument are used, and
            # those are known: the new array is made without computing it.
            like = rules.ghost(args[0]._node)
            return LazyArray(graph.leaf(func(like, *args[1:], **kwargs), call, strict=args[0]._node.strict))
        if func in (np.reshape, np.transpose, np.squeeze, np.expand_dims, np.ravel):
            sym = _try_symbolic_view(func, args, kwargs)
            if sym is not None:
                return sym
        if func is np.nonzero and not kwargs:
            parts = _defer_nonzero(func, func.__name__, args)
            return parts if parts is not None else _at_once(func, call, args, kwargs)
        if func is np.dstack:
            stacked = _defer_dstack(args, kwargs)
            return stacked if stacked is not None else _at_once(func, call, args, kwargs)
        if func in (np.unique, np.isin):
            res = _compressed_set_op(func, args, kwargs)
            if res is not None:
                return res
        deferred = _try_defer(func, func.__name__, args, kwargs)
        return deferred if deferred is not None else _at_once(func, call, args, kwargs)

    # ---- Indexing.

    def __getitem__(self, index: Any) -> "LazyArray":
        """Index the array.

        Args:
            index: What was written between the brackets.

        Returns:
            A deferred view for integers, slices, `None` and `...`, and a
            deferred selection for arrays of integers and for masks. A lazy
            array in the index that has its values is replaced by them. One
            still pending becomes an operand of the node: an array of
            integers is checked against the bounds when the graph is
            computed, and a mask gives a result whose length along the
            mask is not known until then. One element of an array that has
            its values is read on the spot, as `_element` says: a lazy array
            that has its values, and no node.
        """
        kind = type(index)
        if kind is int or kind is slice or kind is tuple:
            made = _plain_item(self, index, sys._getframe(1))
            # Not `made or ...`: a truth test of a lazy array would ask for its value.
            if made is not None:
                return made
        parts = _index_parts(index)
        if parts is None:
            return _at_once(operator.getitem, "x[index]", (self, index), {})
        if not parts[1]:
            settled = parts[0](())
            element = _element(self, settled)
            # Not `element or ...`: a truth test of a lazy array would ask for its value.
            return element if element is not None else _defer_or_call(operator.getitem, "getitem", "x[index]", (self, settled))
        selected = _select(self, parts, sys._getframe(1))
        return selected if selected is not None else _at_once(operator.getitem, "x[index]", (self, index), {})

    def __setitem__(self, index: Any, value: Any) -> None:
        """Assign into the array: a write, with NumPy's meaning.

        Args:
            index: What was written between the brackets.
            value: What to assign. A lazy array's values are used.
        """
        if isinstance(value, LazyArray) and value._cell is self._cell and self._is_view_at(value, index):
            # `x[i] += v`: Python takes the view, updates it, and assigns it back to where it already is.
            return
        # Whole-array write onto an unexposed zero-byte symbolic array replaces its node without materializing
        # when writing a scalar, or copies independently when writing a settled array value.
        if (not self._steps and not self._node.exposed and not self._cell.doubted
                and not self._cell.shared_in_doubt() and not _is_read_only(self._node)
                and type(self._node.value) in (compressed.Constant, compressed.Arange)
                and _is_whole_write_index(index, self._node.shape)):
            if (isinstance(value, LazyArray) and value._node.shape == self._node.shape
                    and value._node.dtype == self._node.dtype
                    and not value._node.pending and value._node.failure is None):
                val = value._node.value
                if type(val) is compressed.Constant:
                    copied_const = compressed.Constant(val.fill_value, val.shape, val.dtype, val.size, read_only=False)
                    self._cell.node = graph.leaf(copied_const, "setitem", strict=self._node.strict or value._node.strict,
                                                 exposed=False, rep=int(compressed.RepKind.SYMBOLIC))
                    return
                if type(val) is compressed.Arange:
                    copied_ar = compressed.Arange(val.start, val.stop, val.step, val.shape, val.dtype)
                    self._cell.node = graph.leaf(copied_ar, "setitem", strict=self._node.strict or value._node.strict,
                                                 exposed=False, rep=int(compressed.RepKind.SYMBOLIC))
                    return
                if type(val) is np.ndarray:
                    copied_arr = np.array(val, copy=True, order="C")
                    self._cell.node = graph.leaf(copied_arr, "setitem", strict=self._node.strict or value._node.strict,
                                                 exposed=False)
                    return
            if isinstance(value, (int, float, bool, complex, np.number, np.bool_)):
                target_dtype = self._node.dtype
                # Validate and coerce via a 0-d NumPy probe so out-of-range, NaN/Inf, and
                # incompatible-scalar assignments raise NumPy's exact exception before mutating.
                probe = np.empty((), target_dtype)
                probe[()] = value
                new_const = compressed.Constant(probe[()], self._node.shape, target_dtype)
                self._cell.node = graph.leaf(new_const, "setitem", strict=self._node.strict, exposed=False,
                                             rep=int(compressed.RepKind.SYMBOLIC))
                return
        if _may_defer_write(self):
            if _plain_assignment_fits(self, index, value):
                _defer_write(self, "setitem", _Assign(_snapshot_bare(index)), (value,), sys._getframe(1))
                return
            parts = _index_parts(index)
            key = None if parts is None else _assignment_key(self, parts, value)
            if parts is not None and ((key is not None and key in _assignable) or _assignment_fits(self, parts, value)):
                if key is not None:
                    if len(_assignable) >= FIT_MEMORY_LIMIT:
                        _assignable.clear()
                    _assignable.add(key)
                target_dtype = self._steps[-1].dtype if self._steps else self._cell.node.dtype
                if _assignment_value_fits(target_dtype, value):
                    assign = _AssignThrough(_snapshot_bare(tuple(parts[2])), isinstance(index, tuple))
                    _defer_write(self, "setitem", assign, (value, *parts[1]), sys._getframe(1))
                    return
        _write(operator.setitem, "x[index] = v", (self, index, value), {}, (self,))

    def _is_view_at(self, other: "LazyArray", index: Any) -> bool:
        """Say whether another lazy array is this array's own view at an index.

        Args:
            other: A lazy array of the same cell.
            index: An index into this array.

        Returns:
            True when `other` is `self[index]` as a tracked view.
        """
        if len(other._steps) != len(self._steps) + 1 or any(a is not b for a, b in zip(other._steps, self._steps)):
            return False
        last = other._steps[-1]
        return last.operation is operator.getitem and _same_index(last.tail[0], index)

    # ---- Methods the graph knows. Any other method is `ndarray`'s, through `__getattr__`.

    dot = _reduction(np.dot, "dot")
    copy = _reduction(np.copy, "copy")
    sum = _reduction(np.sum, "sum")
    mean = _reduction(np.mean, "mean")
    max = _reduction(np.max, "max")
    min = _reduction(np.min, "min")
    prod = _reduction(np.prod, "prod")
    var = _reduction(np.var, "var")
    std = _reduction(np.std, "std")
    any = _reduction(np.any, "any")
    all = _reduction(np.all, "all")
    argmax = _reduction(np.argmax, "argmax")
    argmin = _reduction(np.argmin, "argmin")
    cumsum = _reduction(np.cumsum, "cumsum")
    cumprod = _reduction(np.cumprod, "cumprod")
    searchsorted = _reduction(np.searchsorted, "searchsorted")
    round = _reduction(np.round, "round")
    astype = _reduction(np.ndarray.astype, "astype")

    def view(self, *args: Any, **kwargs: Any) -> "LazyArray":
        """Give a new array on the same memory: `ndarray.view`, with a lazy array's own type understood.

        `x.view()`, `x.view(np.ndarray)` and `x.view(type(x))` ask for the
        same elements with no change of element type. On an array of one
        dimension or more that is the view `x[...]`, which NumPy lays out
        the same way, and it is deferred as that index is: the result
        shares the array's cell, so a write into either is seen through the
        other and can wait in the graph. `type(x)` is `LazyArray`; see
        `_view_request` for what it means here.

        Args:
            *args: `dtype` and `type`, when given by position.
            **kwargs: `dtype` and `type`, when given by keyword.

        Returns:
            A lazy array that is a view of this one, for the three calls
            above: pending, or NumPy's view where the index `x[...]` would
            be taken at once. For anything else the call is made at once, by
            NumPy's own method on the computed array: a change of element
            type, another array type (`np.matrix`, a masked array), an
            array without dimensions, whose view is a number when the value
            is one, an array whose value is of a subclass of `ndarray`, and
            an array the layer defers no operation on.

        Raises:
            Exception: NumPy's own, for arguments `ndarray.view` does not take.
        """
        whole, args, kwargs = _view_request(args, kwargs)
        if whole and _is_viewed_by_index(self):
            return self[WHOLE_INDEX]
        return _at_once(_method("view"), VIEW_CALL, (self,) + args, kwargs)

    def nonzero(self) -> "tuple[LazyArray, ...]":
        """Give the positions of the elements that are not zero, deferred.

        Returns:
            One pending lazy array per dimension, each of a length that is
            not known until it is computed. For an array without dimensions
            the call is made at once, and NumPy raises.
        """
        method = _method("nonzero")
        parts = _defer_nonzero(method, "nonzero", (self,), ruled_as=np.nonzero)
        return parts if parts is not None else _at_once(method, "ndarray.nonzero", (self,), {})

    def ravel(self, *args: Any, **kwargs: Any) -> "LazyArray":
        """Give the elements in one dimension, deferred.

        Args:
            *args: `order`, when given by position.
            **kwargs: `order`, when given by keyword.

        Returns:
            A pending lazy array in NumPy's default order. With an `order`,
            the call is made at once.
        """
        return np.ravel(self, *args, **kwargs)

    def reshape(self, *shape: Any, **kwargs: Any) -> "LazyArray":
        """Give the array a new shape, deferred when no keyword arguments are given.

        Args:
            *shape: The new shape, as one tuple or as separate integers.
            **kwargs: Keyword arguments such as `order` or `copy`.

        Returns:
            A lazy array of that shape.
        """
        if not kwargs:
            return _view(np.reshape, (self, shape[0] if len(shape) == 1 else shape), sys._getframe(1))
        if shape:
            shape_arg = shape[0] if len(shape) == 1 else shape
            return np.reshape(self, shape_arg, **kwargs)
        return _method_at_once(_method("reshape"), "ndarray.reshape", None, (self,), kwargs)

    def transpose(self, *axes: Any) -> "LazyArray":
        """Permute the axes, deferred.

        Args:
            *axes: The new order, as one tuple or as separate integers; none to reverse.

        Returns:
            A pending lazy array.
        """
        if not axes:
            return _view(np.transpose, (self,), sys._getframe(1))
        return _view(np.transpose, (self, axes[0] if len(axes) == 1 and not isinstance(axes[0], int) else axes), sys._getframe(1))

    def squeeze(self, axis: Any = None) -> "LazyArray":
        """Remove single-dimensional entries from the shape, preserving `Constant` descriptors.

        Args:
            axis: Optional axis or tuple of axes to squeeze.

        Returns:
            A squeezed lazy array.
        """
        args = (self,) if axis is None else (self, axis)
        return _view(np.squeeze, args, sys._getframe(1))

    def repeat(self, repeats: Any, axis: Any = None) -> "LazyArray":
        """Repeat elements, keeping uniform scalar repeats symbolic when enabled.

        Args:
            repeats: Number of repetitions per element (int or array).
            axis: Optional axis along which to repeat.

        Returns:
            A lazy array representing `self.repeat(repeats, axis=axis)`.
        """
        if axis is None:
            return np.repeat(self, repeats)
        return np.repeat(self, repeats, axis=axis)

    def swapaxes(self, first: int, second: int) -> "LazyArray":
        """Exchange two axes, deferred.

        Args:
            first: One axis.
            second: The other.

        Returns:
            A pending lazy array.
        """
        return _view(np.swapaxes, (self, first, second), sys._getframe(1))

    def byteswap(self, inplace: bool = False) -> "LazyArray":
        """Toggle byte order of the array elements.

        When `inplace` is False, computes the array without mutating it and
        returns a new lazy array with swapped bytes. When `inplace` is True,
        flushes pending work, swaps bytes in place, and returns `self`.

        Args:
            inplace: Whether to swap bytes in place instead of returning a new array.

        Returns:
            A new lazy array when `inplace` is False, or `self` when `inplace` is True.
        """
        if not inplace:
            return _at_once(_method("byteswap"), "ndarray.byteswap", (self, False), {})
        call = "ndarray.byteswap"
        graph.fallback(graph.WRITE, call)
        trigger = Trigger(graph.WRITE, call)
        if evaluate.before_write is not None:
            evaluate.before_write()
        evaluate.compute_pending(trigger)
        _materialize_cell_for_write(self, trigger)
        evaluate.compute([self._node], trigger)
        self._node.value.byteswap(True)
        return self

    def resize(self, *new_shape: Any, **kwargs: Any) -> None:
        """Change the shape and size of the array in place.

        Flushes pending work, materializes the backing array if compressed,
        calls `ndarray.resize`, and replaces the backing cell's node so `shape`,
        `size`, and `spec` reflect the resized array.

        Args:
            *new_shape: New shape dimensions, matching `ndarray.resize`.
            **kwargs: Keyword arguments such as `refcheck`.
        """
        call = "ndarray.resize"
        graph.fallback(graph.WRITE, call)
        trigger = Trigger(graph.WRITE, call)
        if evaluate.before_write is not None:
            evaluate.before_write()
        evaluate.compute_pending(trigger)
        _materialize_cell_for_write(self, trigger)
        evaluate.compute([self._node], trigger)
        node = self._node
        arr = node.value
        old_strict = node.strict
        old_exposed = node.exposed
        arr.resize(*new_shape, **kwargs)
        self._cell.node = graph.leaf(arr, call, graph.WRITE, strict=old_strict, exposed=old_exposed)

    # ---- Operators.

    __add__, __radd__ = _binary(np.add), _binary(np.add, reflected=True)
    __sub__, __rsub__ = _binary(np.subtract), _binary(np.subtract, reflected=True)
    __mul__, __rmul__ = _binary(np.multiply), _binary(np.multiply, reflected=True)
    __truediv__, __rtruediv__ = _binary(np.true_divide), _binary(np.true_divide, reflected=True)
    __floordiv__, __rfloordiv__ = _binary(np.floor_divide), _binary(np.floor_divide, reflected=True)
    __mod__, __rmod__ = _binary(np.remainder), _binary(np.remainder, reflected=True)
    __pow__ = _binary(np.power, written=operator.pow)
    __rpow__ = _binary(np.power, reflected=True, written=operator.pow)
    __matmul__, __rmatmul__ = _binary(np.matmul), _binary(np.matmul, reflected=True)
    __and__, __rand__ = _binary(np.bitwise_and), _binary(np.bitwise_and, reflected=True)
    __or__, __ror__ = _binary(np.bitwise_or), _binary(np.bitwise_or, reflected=True)
    __xor__, __rxor__ = _binary(np.bitwise_xor), _binary(np.bitwise_xor, reflected=True)
    __lt__, __le__ = _binary(np.less), _binary(np.less_equal)
    __gt__, __ge__ = _binary(np.greater), _binary(np.greater_equal)
    __eq__, __ne__ = _binary(np.equal), _binary(np.not_equal)
    __neg__, __pos__ = _unary(np.negative), _unary(np.positive)
    __abs__, __invert__ = _unary(np.absolute), _unary(np.invert)
    __lshift__, __rlshift__ = _binary(np.left_shift), _binary(np.left_shift, reflected=True)
    __rshift__, __rrshift__ = _binary(np.right_shift), _binary(np.right_shift, reflected=True)
    __divmod__, __rdivmod__ = _divmod(), _divmod(reflected=True)
    __iadd__ = _in_place(*IN_PLACE_OPERATORS["__iadd__"])
    __isub__ = _in_place(*IN_PLACE_OPERATORS["__isub__"])
    __imul__ = _in_place(*IN_PLACE_OPERATORS["__imul__"])
    __itruediv__ = _in_place(*IN_PLACE_OPERATORS["__itruediv__"])
    __ifloordiv__ = _in_place(*IN_PLACE_OPERATORS["__ifloordiv__"])
    __imod__ = _in_place(*IN_PLACE_OPERATORS["__imod__"])
    __ipow__ = _in_place(*IN_PLACE_OPERATORS["__ipow__"])
    __iand__ = _in_place(*IN_PLACE_OPERATORS["__iand__"])
    __ior__ = _in_place(*IN_PLACE_OPERATORS["__ior__"])
    __ixor__ = _in_place(*IN_PLACE_OPERATORS["__ixor__"])
    __ilshift__ = _in_place(*IN_PLACE_OPERATORS["__ilshift__"])
    __irshift__ = _in_place(*IN_PLACE_OPERATORS["__irshift__"])
    __imatmul__ = _in_place_at_once(operator.imatmul, MATMUL_IN_PLACE)


# The roads the C core can stand on, beside the operators and reductions that say so where they are made.
LazyArray.__array_ufunc__.road = ("array_ufunc",)
LazyArray.__array_function__.road = ("array_function", HANDLED_APART, None, OUT_FUNCTIONS)
LazyArray.__getitem__.road = ("getitem",)
LazyArray.__setitem__.road = ("setitem",)
LazyArray.reshape.road = ("reshape", np.reshape, "reshape")
LazyArray.transpose.road = ("transpose", np.transpose, "transpose")
LazyArray.swapaxes.road = ("swapaxes", np.swapaxes, "swapaxes")
LazyArray.ravel.road = ("ravel", np.ravel, "ravel")

def _no_tracking(made: LazyArray) -> None:
    """Do nothing: what `_track` is while every lazy array is known to the garbage collector from the start.

    Args:
        made: A lazy array that has just been given its cell.
    """


# Called with a lazy array that held its value alone and has just been given its cell. The C core makes such an
# array unknown to the garbage collector, since it can be part of no cycle; with a cell it can, so the core's
# function makes it known. Python makes no such array, and without a core there is nothing to do.
_track: Callable[[LazyArray], None] = _no_tracking
# `graph.deferred` as Python has it, to put back when the C core is taken away.
_python_deferred = graph.deferred
# The C core in use, or None: every call then goes the Python way.
_core: Any = None
# The limit `at_once_below` was last given, for the roads Python takes; 0 for none.
_at_once_limit = 0
# Whether fresh arrays smaller than `_at_once_limit` are handed to the program as plain `ndarray`s (`bare_arrays`).
_bare_arrays = False
# The Python methods of `LazyArray` that a road of the core stands in for at present, by name.
_stood_in_for: dict[str, Callable[..., Any]] = {}
# The same for the classes of the stand-in for the module: (the class, the name, the method).
_stood_in_for_elsewhere: list[tuple[type, str, Callable[..., Any]]] = []


def _set_up(core: Any) -> None:
    """Tell the C core the layer's classes, memories and constants.

    Args:
        core: The module built from `_core.c`.
    """
    from . import namespace  # Imports this module, so not at the top.
    # The functions the core calls on values have their place of `out` known before it is asked for.
    for function in FRESH_FUNCTIONS | NEVER_DEFERRED:
        _out_place(function)
    core.setup(Node=Node, LazyArray=LazyArray, Cell=_Cell, Step=_Step, ufunc=np.ufunc, ndarray=np.ndarray,
               graph_names=vars(graph), rules_names=vars(rules), numbers=graph._numbers, pending=graph._pending,
               forget=graph._forget, counts=graph.COUNTS, origins=graph._origins, specs=graph._specs, plans=rules._plans,
               admissible=rules._admissible_specs, caller=graph.caller, errstate=graph.errstate, view_kind=rules.VIEW, indexing_kind=rules.INDEXING, search_kind=rules.SEARCH, operator_functions=OPERATOR_FUNCTIONS,
               sure_views=rules.SURE_VIEWS, fractional_scalars=rules._FRACTIONAL_SCALARS, nonzeros=rules.NONZEROS,
               getitem=operator.getitem, count_nonzero=np.count_nonzero, unknown_floor=graph.UNKNOWN_FLOOR, Select=_Select,
               slots=tuple(_Slot(place) for place in range(SLOTS_MADE)), Write=_Write, Assign=_Assign, Into=_Into, AssignThrough=_AssignThrough,
               assignable=_assignable, types=rules._types, keep=rules.keep, spec_of=graph.spec_of, Origin=graph.Origin, dtype=np.dtype, views=rules.VIEWS, reductions=rules.REDUCTIONS, positions=rules.POSITIONS,
               reduction_kind=rules.REDUCTION, ravel=np.ravel, empty=np.empty, no_size=rules.NO_SIZE,
               element_type=rules._element_type, small_whole=rules.SMALL_WHOLE, large_whole=rules.LARGE_WHOLE,
               spec_numbers=graph._spec_numbers, Signature=rules.Signature,
               matmul=np.matmul, matrix_product=rules.MATRIX_PRODUCT,
               internal_files=graph._internal_files, elementwise=rules.ELEMENTWISE, fitting=_fitting,
               write_kind=rules.WRITE, LazyCallable=namespace.LazyCallable, LazyNumPy=namespace.LazyNumPy,
               at_once=graph.AT_ONCE, handled_apart=HANDLED_APART, shaped_like=SHAPED_LIKE,
               fresh_functions=FRESH_FUNCTIONS, never_deferred=NEVER_DEFERRED, at_once_result=_made_lazy, valued=VALUED, generic=np.generic, in_place_ufuncs=IN_PLACE_UFUNCS,
               deferred_kinds="".join(sorted(rules.DEFERRED_KINDS)), out_places=_out_places,
               fusable_ops=set(graph._FUSABLE_OPERATIONS) | {rules.stack_last}, maybe_flush=graph.maybe_flush_watermark,
               run_armed_flush=graph.run_armed_flush, bare_input=_BARE_INPUT, snapshot_node=_snapshot_node,
               is_read_only=_is_read_only, broadcast_to=np.broadcast_to)


def _unspecialise(method: Callable[..., Any]) -> None:
    """Have the interpreter stop calling a Python method that a road of the C core has replaced on its class.

    CPython specialises `x[i]` on a class whose `__getitem__` is a Python
    function: the instruction calls the function directly, from
    a cache on the class that is checked against the function's version. A
    change to the class empties that cache, but only while the class has a
    version tag of its own, and a class is given a limited number of them:
    one that has been changed often enough (a thousand times on 3.13), as
    `LazyArray` is when the core is put in place and taken away again and
    again, keeps the cache through every later change. `x[i]` would then go on calling the Python method
    where the core's road stands, which answers rightly but not as quickly,
    and with a number inside a lazy array where the road hands over NumPy's
    scalar. Setting the function's code gives it a new version, which the
    cache no longer matches, so the instruction asks the class again.

    Args:
        method: The method the road stands in for: a Python function, or
            anything else, which is left as it is.
    """
    if isinstance(method, FunctionType):
        method.__code__ = method.__code__


def use_core(core: Any) -> None:
    """Take the C core for writing nodes, or put it away.

    With a core, each method of `LazyArray` that carries a `road` is
    replaced by a `Road` of the core, which takes the calls whose answers
    are remembered and hands every other to that method; `graph.deferred`
    is the core's; and `_try_defer` asks the core first. The Python
    functions stay the definition of what happens: the core is their quick
    road, and without it nothing but the time is different.

    Args:
        core: The module built from `_core.c`, or None for Python alone.
            A module of another version than this file was written against
            is put away like None.
    """
    global _core, _track
    from . import namespace  # Imports this module, so not at the top.
    for name, method in _stood_in_for.items():
        setattr(LazyArray, name, method)
    _stood_in_for.clear()
    for owner, name, method in _stood_in_for_elsewhere:
        setattr(owner, name, method)
    _stood_in_for_elsewhere.clear()
    graph.deferred = _python_deferred
    evaluate.compute_plain = evaluate.run_nodes = evaluate.needed = None
    evaluate.place_enter = evaluate.place_leave = None
    graph.release = None
    graph.sync_watermark_bytes = None
    graph.add_watermark_bytes = None
    graph.set_flush_armed = None
    graph.reset_core_after_fork = None
    if _core is not None:
        at_once_below(0)
        call_loops(None)
        quick_numbers(False)
        bare_arrays(False)
        _core.enable(False)
    _core = None
    if core is None or getattr(core, "VERSION", None) != CORE_VERSION:
        return
    _set_up(core)
    core.enable(True)
    # Kept when the core is put away again: an array it made may still hold its value alone.
    _track = core.track
    for name, method in list(vars(LazyArray).items()):
        road = getattr(method, "road", None)
        if road is not None:
            _stood_in_for[name] = method
            setattr(LazyArray, name, core.Road(road[0], method, *road[1:]))
            _unspecialise(method)
    for owner in (namespace.LazyCallable, namespace.LazyNumPy):
        for name, method in list(vars(owner).items()):
            road = getattr(method, "road", None)
            if road is not None:
                _stood_in_for_elsewhere.append((owner, name, method))
                setattr(owner, name, core.Road(road[0], method, *road[1:]))
                _unspecialise(method)
    # `x.T` is a property, which carries no attribute of its own: `np.transpose(x)`, deferred.
    _stood_in_for["T"] = transposed = vars(LazyArray)["T"]
    LazyArray.T = core.Road("attribute", transposed.fget, np.transpose, "transpose")
    # Last, since putting a method on a class has the interpreter write the class's slots again: the core's own
    # slots for the operators, which take the calls made at once without the way through the method.
    core.quick_slots()
    graph.deferred = core.deferred
    evaluate.compute_plain, evaluate.run_nodes, evaluate.needed = core.compute_plain, core.run_nodes, core.needed
    evaluate.place_enter, evaluate.place_leave = core.place_enter, core.place_leave
    graph.release = core.release_pending
    graph.sync_watermark_bytes = core.sync_watermark_bytes
    graph.add_watermark_bytes = core.add_watermark_bytes
    graph.set_flush_armed = core.set_flush_armed
    graph.reset_core_after_fork = getattr(core, "reset_after_fork", None)
    core.small_reads(_compute_for_small)
    _core = core


def at_once_below(limit: int, fusible: frozenset | None = None, dtype: np.dtype | frozenset[np.dtype] | None = None,
                  masks: frozenset = frozenset()) -> int:
    """Have small calls made as the program writes them, instead of written as nodes; or stop doing so.

    With a limit, a call that gives fewer elements than it is made at
    once when every array it reads has its values, and so is any view of
    an array that has them. A write is made at once, into the array's own
    memory, when nothing at all is pending. In each case that is what the
    eager program does at that line, and no later operation can tell: the
    result is a lazy array like any other, and a larger operation on it is
    deferred as before.

    The layer starts with no limit, where every operation it can defer is a
    node. A limit is for running a program quickly: NumPy makes a call on a
    small array in less time than the layer needs to write the node, plan
    the computation and come back to it. Only the C core does this; without
    it the limit is not kept.

    With `fusible` given, a call of any size is made at once as well when
    no kernel could make it: its callable is not one of `fusible`, or its
    result is not of `dtype` (one dtype or a frozenset of dtypes). A comparison,
    a selection by a mask, a matrix product, `np.exp`, anything complex. Nothing written on top
    of such a call could be computed together with it, so its node would
    cost its writing, its planning and its turn in the computing loop, and
    buy nothing. A call a kernel can make still waits, whatever its size.
    So does a comparison of `masks` of a `float64` array with a number,
    in that order, whose result is a mask: a kernel selects by it, so the
    `np.where` written on top of it can be computed with it.

    Args:
        limit: A count of elements, or 0 for no call made at once.
        fusible: The callables a fused kernel can make, as a node has them; None for no such rule.
        dtype: The element type, or frozenset of element types, the kernels make them on.
        masks: The comparisons a fused kernel selects by, which wait as the callables of `fusible` do.

    Returns:
        The limit this one replaces; 0 without the C core.
    """
    global _at_once_limit, _views_stand_alone
    if _core is None:
        return 0
    _at_once_limit = limit
    if limit:
        _views_stand_alone = True
    waits = limit and fusible is not None
    _core.fusible(fusible | masks if waits else None, dtype if waits else None, masks if waits else None)
    return _core.at_once_below(limit)


def set_bitmasks(enabled: bool, waits: frozenset | None = None, bool_dtype: np.dtype | None = None,
                 in_dtypes: frozenset | None = None) -> None:
    """Configure deferral of large boolean-returning ops in `_core.c`.

    Args:
        enabled: True to defer eligible comparisons and boolean logic for bitmask planning.
        waits: Frozenset of NumPy ufuncs returning `bool` that may emit a `Bitmask`.
        bool_dtype: NumPy `bool` dtype object.
        in_dtypes: Frozenset of supported input dtype objects.
    """
    if _core is None or not hasattr(_core, "set_bitmasks"):
        return
    if not enabled:
        _core.set_bitmasks(False, None, None, None)
    else:
        _core.set_bitmasks(True, waits, bool_dtype, in_dtypes)


def views_stand_alone(alive: bool) -> None:
    """Say whether a view taken at once, which the layer keeps no record of, may be alive.

    `at_once_below` says yes by itself, and nothing says no: such a view
    outlives the limit it was taken under. This is for a caller that knows
    every lazy array made so far is gone, as a test does between two
    programs, and wants writes to wait again wherever they can.

    Args:
        alive: False to have `_may_defer_write` ask nothing about views.
    """
    global _views_stand_alone
    _views_stand_alone = alive
    if _core is not None:
        _core.views_alone(alive)


def call_loops(ufuncs: frozenset | None) -> None:
    """Have the C core make a small call of these ufuncs by the loop NumPy would run, or stop it doing so.

    A ufunc keeps its loops in a table of its own, and for arrays of one
    built-in type and one shape, each in C order or of one dimension,
    NumPy calls one of them once. The core finds that loop the same way
    and calls it on the arrays' memory, which leaves out the part of
    NumPy's call that is the same on every turn of a program's loop. The
    bits are NumPy's because the loop is, and it is read from the table
    at each call, so a kernel `hotkernels.install()` put there is what is
    called. A call that raises a floating-point flag is made again by
    NumPy, whose warning or error it then is. Only calls made at once are
    made this way (`at_once_below`), and only by the C core.

    Under `hotkernels.install()` the package makes a ufunc's call the same
    way for float64, float32 and whole numbers in C order
    (docs/ufunc-lane-design.md), so there this gains only what the package
    declines: complex128, and columns and other runs with a step.

    Args:
        ufuncs: The ufuncs, `BY_LOOP` for all the layer names; None for none, which is how the layer starts.
    """
    if _core is not None:
        _core.by_loop(ufuncs, np.square if ufuncs is not None else None)


def loop_count() -> int:
    """Return how many calls the C core made by their loop (`call_loops`), since the core was loaded."""
    return _core.loop_count() if _core is not None else 0


def quick_numbers(on: bool, bare: bool = False) -> None:
    """Have the C core read and write single elements, and add and compare numbers, itself; or stop it doing so.

    A loop that goes through an array an element at a time is made of
    `v = a[i, j]`, `v + w` and `a[i, j] = v`. For a float64 or bool array
    and an index of one whole number for each dimension the core works out
    the element's address and reads or writes it; for two numbers that are
    doubles it does the arithmetic and the comparison in C. The values are
    NumPy's scalars as before. Arithmetic NumPy might report on (a result
    that is not finite or is smaller than the smallest normal number) is
    left to NumPy's scalar, and so is everything on other types. Only for
    calls made at once (`at_once_below`), and only by the C core.

    With `bare`, a float64 or a bool that is known, one those roads make
    or one a call made at once gives (`x.sum()`, `x @ y`), is handed to the
    program as NumPy's scalar, which is what the eager program has there,
    and not inside a lazy array: nothing can wait on it, and the next
    operator on it is NumPy's own. A ufunc called on such numbers alone is
    then called as the eager program calls it, and `np.sqrt` of one number
    that is not negative is the processor's square root. A number of a
    strict array stays inside a lazy array, as does every number while a
    recording is being made.

    Args:
        on: Whether the core takes those roads. False is how the layer starts.
        bare: Whether the numbers they make are handed over as NumPy's scalars.
    """
    if _core is not None:
        _core.quick_numbers(on, bare, np.sqrt)


def bare_arrays(on: bool) -> None:
    """Have fresh small arrays handed to the program as plain `ndarray`s, or stop doing so.

    When enabled alongside `at_once_below(limit)`, a fresh `ndarray` with
    fewer than `limit` elements is returned directly to the caller instead of
    being wrapped in a `LazyArray`, so operations on small arrays run natively
    in NumPy (and through `hotkernels.install()`) without wrapper overhead.
    Views of a large `LazyArray` remain lazy so they never expose its memory,
    strict stand-ins and active recordings keep everything lazy, and any small
    plain `ndarray` captured by a pending node is copied so a later write into
    it cannot alter the pending graph.

    Args:
        on: Whether to return small fresh arrays unwrapped. False is how the layer starts.
    """
    global _bare_arrays
    _bare_arrays = bool(on)
    if _core is not None:
        _core.bare_arrays(_bare_arrays)


def _hand_bare_array(value: Any, strict: bool) -> bool:
    """Say whether a fresh array should be handed to the program unwrapped as NumPy's `ndarray`.

    Args:
        value: A value returned by NumPy.
        strict: Whether the stand-in or operand is strict.

    Returns:
        True when `bare_arrays` and `at_once_below` are active, neither strict
        mode nor an observer is in effect, and `value` is an exact `ndarray`
        smaller than `_at_once_limit`.
    """
    return (_bare_arrays and _at_once_limit != 0 and not strict and graph.observer is None
            and type(value) is np.ndarray and value.size < _at_once_limit)


def _snapshot_node(node: Node) -> Node:
    """Copy a mutable bare-input or symbolic `Broadcast` leaf node so pending graphs read its values at call time.

    Args:
        node: A computed leaf node referenced by a deferred operation.

    Returns:
        A fresh isolated leaf node holding a copy of the underlying array, or `node` unchanged.
    """
    if node.operation is None and node.failure is None:
        if node.name is _BARE_INPUT and type(node.value) is np.ndarray:
            return graph.leaf(node.value.copy(order=KEPT_ORDER), "array", strict=node.strict, exposed=False)
        if node.rep == compressed.RepKind.SYMBOLIC and type(node.value) is compressed.Broadcast:
            copied = compressed.Broadcast(node.value.source.copy(order=KEPT_ORDER), node.value.shape)
            return graph.leaf(copied, "np.broadcast_to", strict=node.strict, exposed=False,
                              rep=int(compressed.RepKind.SYMBOLIC))
    return node


def _snapshot_bare(value: Any, *, include_nodes: bool = True) -> Any:
    """Snapshot mutable Python lists, bare `ndarray`s, and `Broadcast` nodes entering a deferred node.

    Args:
        value: An argument, tuple, list, dict, or node about to be stored on a pending node.
        include_nodes: When True, snapshot `_BARE_INPUT` and symbolic `Broadcast` leaf nodes.
            View nodes pass False so view-chain identity stays intact.

    Returns:
        An isolated copy where mutable lists (always), bare `ndarray`s (when `bare_arrays` is on),
        or mutable leaf nodes (when `include_nodes` is True) have been copied; `value` itself
        unchanged when nothing needed copying.
    """
    kind = type(value)
    if kind is list:
        return [_snapshot_bare(item, include_nodes=include_nodes) for item in value]
    if kind is tuple:
        kept = tuple(_snapshot_bare(item, include_nodes=include_nodes) for item in value)
        return kept if any(new is not old for new, old in zip(kept, value)) else value
    if kind is dict and value:
        kept = {k: _snapshot_bare(v, include_nodes=include_nodes) for k, v in value.items()}
        return kept if any(kept[k] is not value[k] for k in value) else value
    if kind is Node:
        if include_nodes and value.operation is None and value.failure is None:
            if ((_bare_arrays and _at_once_limit != 0 and value.name is _BARE_INPUT)
                    or value.rep == compressed.RepKind.SYMBOLIC):
                return _snapshot_node(value)
        return value
    if kind is np.ndarray and _bare_arrays and _at_once_limit != 0:
        return value.copy(order=KEPT_ORDER)
    return value


def quick_counts() -> tuple[int, int, int, int, int, int]:
    """Return what the C core made by its own roads (`quick_numbers`) since it was loaded.

    Returns:
        (elements read, elements written, numbers made, parts of an array
        read as views, parts assigned to themselves and left as they were,
        parts updated in place by a ufunc's loop).
    """
    return _core.quick_counts() if _core is not None else (0, 0, 0, 0, 0, 0)


def at_once_counts() -> tuple[int, int]:
    """Return how many calls and how many writes were made at once under `at_once_below`, since the core was loaded."""
    return _core.at_once_counts() if _core is not None else (0, 0)


def _calibrate_unshared_slot_refcount() -> int:
    """Measure ``sys.getrefcount`` for an object held by one slot and one local variable."""
    owner = [object()]
    local = owner[0]
    return sys.getrefcount(local)


# Expected refcount of an unshared `_Cell` or leaf `Node` when bound to a single local.
_UNSHARED_SLOT_RC = _calibrate_unshared_slot_refcount()


def concrete_leaf(obj: Any) -> np.ndarray | None:
    """Return the concrete ``ndarray`` behind a replay/loop input without forcing pending work.

    Inspects ``_held`` directly rather than ``_node``/``_cell`` so C-core fast-path
    arrays do not allocate a ``Node`` on lookup.

    Args:
        obj: An exact ``ndarray``, or a non-strict, non-view ``LazyArray`` leaf
            whose value is already an ``ndarray``.

    Returns:
        The underlying ``ndarray``, or ``None`` when ``obj`` is pending, strict,
        a view, or not an array leaf.
    """
    if type(obj) is np.ndarray:
        return obj
    if not isinstance(obj, LazyArray):
        return None
    if getattr(obj, "_steps", ()) != ():
        return None
    held = getattr(obj, "_held", None)
    if type(held) is _Cell:
        node = held.node
        if node.operation is None and node.failure is None and not node.strict:
            value = node.value
            if type(value) is np.ndarray:
                return value
        return None
    if type(held) is np.ndarray:
        seen = getattr(obj, "_seen", None)
        if seen is not None and isinstance(seen, tuple) and len(seen) >= 2 and seen[1]:
            return None
        return held
    return None


def mutable_concrete_leaf(obj: Any) -> np.ndarray | None:
    """Return the concrete ``ndarray`` behind ``obj`` only when in-place mutation is safe.

    Enforces the single leaf-ownership contract shared by ``replay.py`` and
    ``_replay_exec.c``: no views, no active
    ``graph.observer``, non-strict, writable buffer, no doubted/live-doubtful
    aliasing, and exclusive ownership of any backing ``_Cell`` and leaf ``Node``.

    Args:
        obj: Candidate input array or ``LazyArray``.

    Returns:
        The writable underlying ``ndarray`` when mutation is safe, else ``None``.
    """
    concrete = concrete_leaf(obj)
    if concrete is None or graph.observer is not None or not concrete.flags.writeable:
        return None
    if type(obj) is np.ndarray:
        return concrete
    held = getattr(obj, "_held", None)
    if type(held) is _Cell:
        if held.doubted or held.shared_in_doubt():
            return None
        node = held.node
        if node.exposed:
            return None
        # Unshared check: `held`, `node`, and `node.value` have no extra references beyond their single owner slot.
        if (sys.getrefcount(held) != _UNSHARED_SLOT_RC
                or sys.getrefcount(node) != _UNSHARED_SLOT_RC
                or sys.getrefcount(concrete) != _UNSHARED_SLOT_RC):
            return None
        return concrete
    if type(held) is np.ndarray:
        return concrete
    return None


def core_in_use() -> bool:
    """Say whether nodes are being written by the C core."""
    return _core is not None
