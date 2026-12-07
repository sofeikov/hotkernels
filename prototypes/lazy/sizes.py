"""The shape of a deferred call, worked out by the rules of the shaperules package.

`rules.py` decides which calls are deferred and asks NumPy for the element
type of each. The shape of an element-by-element call, a matrix product, a
reduction, a running total, a search, a stack and a view comes from here:
each length of each operand is written as a size of shaperules, the rule of
shaperules that stands for the call is asked, and its answer is written back
as lengths. Indexing by arrays, a partition and the positions of what is not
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
import shaperules

from . import graph

# What the name of the length a mask selects begins with, before the mask's node number: "k12".
MASK_NAME = "k"
# What the name of a stand-in whose formula was forgotten begins with, before its place after `graph.DERIVED_FLOOR`.
LOST_NAME = "f"
# The kinds of call answered here, as `rules.py` names them. They are written again and not imported: `rules`
# imports this module.
ELEMENTWISE, MATRIX_PRODUCT, REDUCTION, SCAN, SEARCH, STACK, VIEW = (
    "elementwise", "matmul", "reduction", "scan", "search", "stack", "view")
KINDS = frozenset({ELEMENTWISE, MATRIX_PRODUCT, REDUCTION, SCAN, SEARCH, STACK, VIEW})
# What `shape_of_call` answers for a call that is NumPy's to answer: shaperules proved that NumPy raises, or no rule
# reads an argument as written. The caller has NumPy raise its own exception, or makes the call at once.
REFUSED = "refused"
# The rule of shaperules for each view function, called with the view's shape and the function's other arguments
# as the function names them. `np.reshape` and `np.ravel` are read apart: their other arguments choose an order
# or refuse a copy, which does not change the shape.
VIEW_RULES = {np.transpose: shaperules.transpose, np.swapaxes: shaperules.swapaxes,
              np.expand_dims: shaperules.expand_dims, np.squeeze: shaperules.squeeze}
# The keywords `np.reshape` names its new shape by. `newshape` is the name NumPy 2.0 to 2.3 also take.
RESHAPE_KEYWORDS = ("shape", "newshape")
# The arguments that are axes, by the name NumPy gives them, in the view functions of VIEW_RULES.
AXIS_NAMES = frozenset({"axes", "axis", "axis1", "axis2"})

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


def _sizes(operand: Any) -> tuple:
    """Write an operand's shape as a shape of shaperules.

    Args:
        operand: A node, an `ndarray`, a NumPy scalar or a Python number.

    Returns:
        One size per length; the empty tuple for a number.
    """
    return tuple(size_of(length) for length in getattr(operand, "shape", ()))


def _axis(axis: Any) -> Any:
    """Write an axis argument with Python integers, as shaperules reads one.

    shaperules 0.9.0 does not read an axis that is a NumPy integer, which
    NumPy reads with `operator.index` (sofeikov/shaperules#65).

    Args:
        axis: None, an integer of any kind, or a sequence of them.

    Returns:
        The same axes, each a Python `int`; anything else as it is, for the rule to refuse.
    """
    if axis is None or isinstance(axis, (bool, int)):
        return axis
    if hasattr(axis, "__index__"):
        return operator.index(axis)
    if isinstance(axis, (tuple, list)):
        return tuple(_axis(each) for each in axis)
    return axis


def _view(operation: Callable[..., Any], viewed: tuple, args: tuple, kwargs: dict) -> Any:
    """Ask the rule of shaperules for a view.

    Args:
        operation: The view function, or `operator.getitem` for a basic index.
        viewed: The shape of the array viewed.
        args: The view's positional arguments, the array first.
        kwargs: Its keyword arguments.

    Returns:
        shaperules' answer.

    Raises:
        TypeError: For arguments the function does not take.
    """
    if operation is operator.getitem:
        return shaperules.index(viewed, args[1])
    if operation is np.ravel:
        return shaperules.reshape(viewed, (-1,))
    signature = _signatures.get(operation)
    if signature is None:
        signature = _signatures[operation] = inspect.signature(operation)
    named = dict(list(signature.bind(*args, **kwargs).arguments.items())[1:])
    if operation is np.reshape:
        return shaperules.reshape(viewed, next(named[key] for key in RESHAPE_KEYWORDS if named.get(key) is not None))
    return VIEW_RULES[operation](viewed, *(_axis(value) if key in AXIS_NAMES else value for key, value in named.items()))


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
        return (shaperules.matmul if operation is np.matmul else shaperules.dot)(*shapes)
    if kind == STACK:
        return shaperules.dstack(shapes)
    if kind == SEARCH:
        return shaperules.searchsorted(*shapes)
    if kind == VIEW:
        return _view(operation, shapes[0], args, kwargs)
    axis = _axis(args[1] if len(args) > 1 else kwargs.get("axis"))
    if kind == SCAN:
        return shaperules.cumulative(shapes[0], axis)
    return shaperules.reduce(shapes[0], axis, bool(kwargs.get("keepdims", False)))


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
