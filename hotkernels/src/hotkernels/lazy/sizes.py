"""The shape of a deferred call, worked out by the rules of the shaperules package.

`rules.py` decides which calls are deferred and asks NumPy for the element
type of each. The shape of an element-by-element call, a matrix product, a
reduction, a running total, a search, a stack, a partition and a view comes
from here: each length of each operand is written as a size of shaperules,
the rule of shaperules that stands for the call is asked, and its answer is
written back as lengths. Indexing by arrays and the positions of what is not
zero keep rules of their own in `rules.py`, which depend on the index's
values or give a length that is not known.

A length that is not known, how many elements a pending mask selects, is an
integer stand-in in a node's shape (`graph.unknown_length`). Here it is a
name, `k` and the mask's node number, so that the rules carry it:
`x[mask].ravel()` on rows of three has `3*k` elements, and that formula gets
an integer stand-in of its own (`graph.derived_length`). A stand-in whose
formula was forgotten is a name of its own, `f` and its place after the
floor of formulas: a length equal to itself and to no other.

Only a proof is acted on. shaperules answers `Known` with the result's shape
for every value the names can take, `Refused` for a call NumPy raises for
whatever they are, and `Unknown` where the answer depends on them. A
reduction is asked for its shape alone, without whether it needs an element:
`np.max(x[mask])` is deferred, and NumPy's error for an empty selection is
raised when the graph is computed. The design is docs/lazy-shapes-design.md.
"""
from __future__ import annotations

import inspect
import operator
from typing import Any, Callable

import numpy as np
try:
    import shaperules
except ImportError:
    shaperules = None  # Optional: concrete-shape paths work without shaperules.

from . import graph

# What the name of the length a mask selects begins with, before the mask's node number: "k12".
MASK_NAME = "k"
# What the name of a stand-in whose formula was forgotten begins with, before its place after `graph.DERIVED_FLOOR`.
LOST_NAME = "f"
# The kinds of call answered here, as `rules.py` names them. They are written again and not imported: `rules`
# imports this module.
ELEMENTWISE, MATRIX_PRODUCT, ORDERING, REDUCTION, SCAN, SEARCH, STACK, VIEW = (
    "elementwise", "matmul", "ordering", "reduction", "scan", "search", "stack", "view")
KINDS = frozenset({ELEMENTWISE, MATRIX_PRODUCT, ORDERING, REDUCTION, SCAN, SEARCH, STACK, VIEW})
# What `shape_of_call` answers for a call that is NumPy's to answer: shaperules proved that NumPy raises, or no rule
# reads an argument as written. The caller has NumPy raise its own exception, or makes the call at once.
REFUSED = "refused"
# The rule of shaperules for each matrix product, populated lazily when shaperules is installed.
PRODUCT_RULES = {np.matmul: shaperules.matmul, np.dot: shaperules.dot} if shaperules is not None else {}
# The rule of shaperules for each view function and for the partition, called with the operand's shape and the
# function's other arguments, which shaperules names as NumPy does. `np.reshape` and `np.ravel` are read apart:
# their other arguments choose an order or refuse a copy, which does not change the shape.
NAMED_RULES = (
    {np.transpose: shaperules.transpose, np.swapaxes: shaperules.swapaxes,
     np.expand_dims: shaperules.expand_dims, np.squeeze: shaperules.squeeze, np.partition: shaperules.partition}
    if shaperules is not None else {}
)
# The arguments of a function of NAMED_RULES that choose how its result is made and not its shape: a partition's
# `kind=` and `order=`, which `rules.py` defers at NumPy's defaults only.
NOT_SHAPES = frozenset({"kind", "order"})
# The keywords `np.reshape` names its new shape by. `newshape` is the name NumPy 2.0 to 2.3 also take.
RESHAPE_KEYWORDS = ("shape", "newshape")

# The signature of each view function, read once.
_signatures: dict[Callable[..., Any], inspect.Signature] = {}


def size_of(length: int) -> Any:
    """Write one length of a node's shape as a size of shaperules.

    Args:
        length: A length, or a stand-in for one that is not known.

    Returns:
        The integer itself for a length that is known; a name for the
        stand-in of what a mask selects, the same name for the same mask;
        the formula of a stand-in `graph.derived_length` gave; a name of its
        own for one whose formula was forgotten.
    """
    if length < graph.UNKNOWN_FLOOR:
        return length
    if length < graph.DERIVED_FLOOR:
        return shaperules.sym(f"{MASK_NAME}{length - graph.UNKNOWN_FLOOR}")
    formula = graph.formula_of(length)
    return shaperules.sym(f"{LOST_NAME}{length - graph.DERIVED_FLOOR}") if formula is None else formula


def length_of(size: Any) -> int | None:
    """Write a size of shaperules as a length of a node's shape.

    Args:
        size: An integer, a formula, or shaperules' size about which nothing is known.

    Returns:
        The integer for an integer below the stand-ins; the stand-in a name
        of `size_of` was written for; a stand-in of its own for any other
        formula. None for a size that is not known at all, and for an
        integer too large to be a length here.
    """
    if isinstance(size, int):
        return size if size < graph.UNKNOWN_FLOOR else None
    if isinstance(size, shaperules.AnyDim):
        return None
    name = shaperules.forms.as_name(size)
    if name is not None and name[1:].isdigit():
        if name[0] == MASK_NAME:
            return graph.UNKNOWN_FLOOR + int(name[1:])
        if name[0] == LOST_NAME:
            return graph.DERIVED_FLOOR + int(name[1:])
    return graph.derived_length(size)


def resolve_shape(shape: tuple[int, ...], known: dict[int, int], names: dict[str, int]) -> tuple[int, ...] | None:
    """Substitute newly-known stand-in lengths into a pending node's shape.

    Primary mask stand-ins and any derived stand-ins observed directly are
    replaced from `known`; derived stand-ins whose formulas are still
    remembered are evaluated via `shaperules.substitute` over `names`, and a
    concrete integer result is cached in `known` for later nodes with the
    same stand-in.

    Args:
        shape: A node's shape, containing at least one stand-in at or above `graph.UNKNOWN_FLOOR`.
        known: Stand-in integer -> concrete length learned so far during one computation.
            May gain entries for derived stand-ins whose formulas resolve here.
        names: Mask stand-in name (such as `"k12"`) -> concrete length learned so far.

    Returns:
        The updated shape tuple when at least one axis resolved to a concrete integer,
        or None when no axis changed.
    """
    changed = False
    resolved: list[int] = []
    for length in shape:
        if length < graph.UNKNOWN_FLOOR:
            resolved.append(length)
            continue
        direct = known.get(length)
        if direct is not None:
            resolved.append(direct)
            changed = True
            continue
        if length >= graph.DERIVED_FLOOR and names:
            formula = graph.formula_of(length)
            if formula is not None:
                value = shaperules.substitute(formula, names)
                if type(value) is int and 0 <= value < graph.UNKNOWN_FLOOR:
                    known[length] = value
                    resolved.append(value)
                    changed = True
                    continue
        resolved.append(length)
    return tuple(resolved) if changed else None


def _sizes(operand: Any) -> tuple:
    """Write an operand's shape as a shape of shaperules.

    Args:
        operand: A node, an `ndarray`, a NumPy scalar or a Python number.

    Returns:
        One size per length; the empty tuple for a number.
    """
    return tuple(size_of(length) for length in getattr(operand, "shape", ()))


def _named(operation: Callable[..., Any], operand: tuple, args: tuple, kwargs: dict) -> Any:
    """Ask the rule of shaperules for a view or a partition, whose other arguments it reads by name.

    Args:
        operation: The view function, `operator.getitem` for a basic index, or `np.partition`.
        operand: The shape of the array viewed or partitioned.
        args: The call's positional arguments, the array first.
        kwargs: Its keyword arguments.

    Returns:
        shaperules' answer.

    Raises:
        TypeError: For arguments the function does not take.
    """
    if operation is operator.getitem:
        return shaperules.index(operand, args[1])
    if operation is np.ravel:
        return shaperules.reshape(operand, (-1,))
    signature = _signatures.get(operation)
    if signature is None:
        signature = _signatures[operation] = inspect.signature(operation)
    named = dict(list(signature.bind(*args, **kwargs).arguments.items())[1:])
    if operation is np.reshape:
        return shaperules.reshape(operand, next(named[key] for key in RESHAPE_KEYWORDS if named.get(key) is not None))
    return NAMED_RULES[operation](operand, **{key: value for key, value in named.items() if key not in NOT_SHAPES})


def _asked(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict, operands: tuple) -> Any:
    """Ask shaperules the rule that stands for a call.

    Args:
        kind: The call's kind, one of KINDS.
        operation: The NumPy callable.
        args: Its positional arguments, with a node for each lazy operand.
        kwargs: Its keyword arguments, those `rules.py` lets the kind carry.
        operands: The arguments that are arrays or numbers, as `rules._array_operands` gives them.

    Returns:
        shaperules' answer.

    Raises:
        TypeError: For an argument no rule reads.
        ValueError: The same.
    """
    shapes = [_sizes(operand) for operand in operands]
    if kind == ELEMENTWISE:
        return shaperules.broadcast(*shapes)
    if kind == MATRIX_PRODUCT:
        return PRODUCT_RULES[operation](*shapes)
    if kind == STACK:
        return shaperules.dstack(shapes)
    if kind == SEARCH:
        return shaperules.searchsorted(*shapes)
    if kind in (VIEW, ORDERING):
        return _named(operation, shapes[0], args, kwargs)
    axis = args[1] if len(args) > 1 else kwargs.get("axis")
    if kind == SCAN:
        return shaperules.cumulative(shapes[0], axis)
    return shaperules.reduce(shapes[0], axis, bool(kwargs.get("keepdims", False)))


def _concrete_shape_of_call(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict,
                            operands: tuple) -> tuple[int, ...] | str | None:
    """Compute the result shape for concrete-length operands without `shaperules`.

    Args:
        kind: The call's kind, one of KINDS.
        operation: The NumPy callable.
        args: Positional arguments, with a node for each lazy operand.
        kwargs: Keyword arguments.
        operands: Array or scalar operands.

    Returns:
        Result shape tuple for concrete shapes, REFUSED on invalid shapes/axes,
        or None when unknown lengths or unsupported rules are encountered.
    """
    shapes = [tuple(getattr(operand, "shape", ())) for operand in operands]
    if any(not graph.is_known(shape) for shape in shapes):
        return None
    try:
        if kind == ELEMENTWISE:
            return tuple(np.broadcast_shapes(*shapes))
        if kind == REDUCTION:
            shape = shapes[0]
            axis = args[1] if len(args) > 1 else kwargs.get("axis")
            keepdims = bool(kwargs.get("keepdims", False))
            ndim = len(shape)
            if axis is None:
                return (1,) * ndim if keepdims else ()
            raw = (axis,) if isinstance(axis, int) and not isinstance(axis, bool) else (
                axis if isinstance(axis, tuple) else None)
            if raw is None:
                return None
            axes: set[int] = set()
            for item in raw:
                if isinstance(item, bool) or not isinstance(item, int):
                    return None
                norm = item + ndim if item < 0 else item
                if norm < 0 or norm >= ndim or norm in axes:
                    return REFUSED
                axes.add(norm)
            return tuple(1 if i in axes else length for i, length in enumerate(shape)) if keepdims else (
                tuple(length for i, length in enumerate(shape) if i not in axes))
        if kind == SCAN:
            shape = shapes[0]
            axis = args[1] if len(args) > 1 else kwargs.get("axis")
            if axis is None:
                total = 1
                for dim in shape:
                    total *= dim
                return (total,)
            if isinstance(axis, bool) or not isinstance(axis, int):
                return None
            norm = axis + len(shape) if axis < 0 else axis
            return shape if 0 <= norm < len(shape) else REFUSED
        if kind == SEARCH:
            return shapes[1] if len(shapes) >= 2 and len(shapes[0]) == 1 else None
    except ValueError:
        return REFUSED
    return None


def shape_of_call(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict, operands: tuple) -> tuple[int, ...] | str | None:
    """Work out the shape of a call, where it is the same for every length that is not known.

    Args:
        kind: The call's kind, one of KINDS.
        operation: The NumPy callable.
        args: Its positional arguments, with a node for each lazy operand.
        kwargs: Its keyword arguments.
        operands: The arguments that are arrays or numbers, as `rules._array_operands` gives them.

    Returns:
        The shape of the result, with a stand-in for each length that is
        not known. REFUSED when shaperules proves that NumPy raises, and
        for an argument no rule reads, such as an axis that is not a whole
        number. None when the shape depends on a length that is not known:
        the call is then made at once, and NumPy raises its own exception
        where it raises.
    """
    if shaperules is None:
        return _concrete_shape_of_call(kind, operation, args, kwargs, operands)
    try:
        answer = _asked(kind, operation, args, kwargs, operands)
    except (TypeError, ValueError):
        return REFUSED
    if isinstance(answer, shaperules.Refused):
        return REFUSED
    if not isinstance(answer, shaperules.Known):
        return None
    lengths = tuple(length_of(size) for size in answer.value)
    return None if any(length is None for length in lengths) else lengths
