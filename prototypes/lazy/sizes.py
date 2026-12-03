"""Shapes with a length that is not known, worked out as formulas by the shaperules package.

`rules.py` stands a length that is not known in as an integer, and its rules
and NumPy's arithmetic carry that integer where the result has it unchanged.
They cannot where the result's length is a formula of it: `x[mask].ravel()`
on rows of three has three times what the mask selects. This module answers
those calls. It writes each stand-in as a size of shaperules, a name for what
a mask selects, asks the rule of shaperules that stands for the call, and
writes the answer back as stand-ins, with a new one for each formula
(`graph.derived_length`).

Only a proof is acted on. shaperules answers `Known` when the shape is the
result's for every value the names can take, and anything else is answered
here with None: the call is then made at once, as it was before, and NumPy
raises its own exception where it raises.

shaperules is optional. Without it every answer here is None, and the layer
does what it did without this module. The design is
docs/lazy-shapes-design.md.
"""
from __future__ import annotations

import operator
from typing import Any, Callable

import numpy as np

from . import graph

try:
    import shaperules
except ImportError:  # The package is not installed: nothing is answered here.
    shaperules = None

# What the name of the length a mask selects begins with, before the mask's node number: "k12".
MASK_NAME = "k"
# The kinds of call answered here, as `rules.py` names them. They are written again and not imported: `rules`
# imports this module.
ELEMENTWISE, VIEW, SCAN, STACK = "elementwise", "view", "scan", "stack"
# The axis `np.dstack` puts arrays of two dimensions side by side along.
STACKED_AXIS = 2
# The keywords `np.reshape` names its new shape by. `newshape` is NumPy's older name for `shape`.
RESHAPE_KEYWORDS = ("shape", "newshape")


def available() -> bool:
    """Say whether shaperules is installed, so that this module answers anything."""
    return shaperules is not None


def size_of(length: int) -> Any | None:
    """Write one length of a node's shape as a size of shaperules.

    Args:
        length: A length, or a stand-in for one that is not known.

    Returns:
        The integer itself for a length that is known; a name for the
        stand-in of what a mask selects, the same name for the same mask;
        the formula of a stand-in `graph.derived_length` gave. None for an
        integer that stands for nothing.
    """
    if length < graph.UNKNOWN_FLOOR:
        return length
    if length < graph.DERIVED_FLOOR:
        return shaperules.sym(f"{MASK_NAME}{length - graph.UNKNOWN_FLOOR}")
    return graph.formula_of(length)


def length_of(size: Any) -> int | None:
    """Write a size of shaperules as a length of a node's shape.

    Args:
        size: An integer, a formula, or shaperules' size about which nothing is known.

    Returns:
        The integer for an integer below the stand-ins; the mask's own
        stand-in for a formula that is one mask's name and nothing more; a
        stand-in of its own for any other formula. None for a size that is
        not known at all, and for an integer too large to be a length here.
    """
    if isinstance(size, int):
        return size if size < graph.UNKNOWN_FLOOR else None
    if isinstance(size, shaperules.AnyDim):
        return None
    if isinstance(size, shaperules.LinForm) and size.const == 0 and len(size.coeffs) == 1:
        name, times = size.coeffs[0]
        if times == 1 and name.startswith(MASK_NAME) and name[len(MASK_NAME):].isdigit():
            return graph.UNKNOWN_FLOOR + int(name[len(MASK_NAME):])
    return graph.derived_length(size)


def _sizes(shape: tuple[int, ...]) -> tuple | None:
    """Write a node's shape as a shape of shaperules.

    Args:
        shape: The shape, with stand-ins.

    Returns:
        One size per length, or None when a length stands for nothing.
    """
    sizes = tuple(size_of(length) for length in shape)
    return None if any(size is None for size in sizes) else sizes


def _operand_sizes(operand: Any) -> tuple | None:
    """Write an operand's shape as a shape of shaperules.

    Args:
        operand: A node, an `ndarray`, a NumPy scalar or a Python number.

    Returns:
        The shape; the empty tuple for a number; None when a length stands for nothing.
    """
    shape = getattr(operand, "shape", ())
    return _sizes(shape)


def _new_shape(args: tuple, kwargs: dict) -> Any | None:
    """Read the shape a call of `np.reshape` asks for.

    Args:
        args: The operand, then the new shape if it was given by position.
        kwargs: The call's keywords.

    Returns:
        The new shape as written, or None when the call carries anything
        else: `order=` and `copy=` choose another arrangement or refuse a
        copy, and are NumPy's to handle.
    """
    if len(args) == 2 and not kwargs:
        return args[1]
    if len(args) == 1 and len(kwargs) == 1:
        for keyword in RESHAPE_KEYWORDS:
            if keyword in kwargs:
                return kwargs[keyword]
    return None


def _asked(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict, operands: tuple) -> Any | None:
    """Ask shaperules the rule that stands for a call.

    Args:
        kind: The call's kind, as `rules.py` names it.
        operation: The NumPy callable.
        args: Its positional arguments, with a node for each lazy operand.
        kwargs: Its keyword arguments.
        operands: The arguments that are arrays or numbers, as `rules._array_operands` gives them.

    Returns:
        shaperules' answer, or None for a call no rule here stands for.
    """
    shapes = [_operand_sizes(operand) for operand in operands]
    if any(shape is None for shape in shapes):
        return None
    if kind == ELEMENTWISE:
        return shaperules.broadcast(*shapes)
    if kind == SCAN:
        if len(args) > 2 or set(kwargs) - {"axis"}:
            return None
        return shaperules.cumulative(shapes[0], args[1] if len(args) > 1 else kwargs.get("axis"))
    if kind == STACK:
        # Arrays of two dimensions each, as `rules._kind` has seen: `np.dstack` is then `np.stack` along a new last axis.
        return shaperules.stack(shapes, axis=STACKED_AXIS)
    if kind != VIEW:
        return None
    viewed = shapes[0]
    if operation is np.ravel:
        return shaperules.reshape(viewed, (-1,)) if len(args) == 1 and not kwargs else None
    if operation is np.reshape:
        asked = _new_shape(args, kwargs)
        return None if asked is None else shaperules.reshape(viewed, asked)
    if operation is operator.getitem:
        return shaperules.index(viewed, args[1])
    if kwargs:
        return None  # An axis by keyword: left to the rules of `rules.py`, which defer what does not depend on the length.
    if operation is np.transpose:
        return shaperules.transpose(viewed, *args[1:]) if len(args) <= 2 else None
    if operation is np.swapaxes:
        return shaperules.swapaxes(viewed, *args[1:]) if len(args) == 3 else None
    if operation is np.expand_dims:
        return shaperules.expand_dims(viewed, args[1]) if len(args) == 2 else None
    if operation is np.squeeze:
        return shaperules.squeeze(viewed, *args[1:]) if len(args) <= 2 else None
    return None


def shape_of_call(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict, operands: tuple) -> tuple[int, ...] | None:
    """Work out the shape of a call on an operand with a length that is not known, where it is the same for every such length.

    Args:
        kind: The call's kind, as `rules.py` names it.
        operation: The NumPy callable.
        args: Its positional arguments, with a node for each lazy operand.
        kwargs: Its keyword arguments.
        operands: The arguments that are arrays or numbers, as `rules._array_operands` gives them.

    Returns:
        The shape of the result, with a stand-in for each length that is
        not known. None when shaperules is not installed, when it has no
        rule for the call, and when its answer is not a proof: the call's
        shape then depends on the length, or NumPy raises.
    """
    if shaperules is None:
        return None
    try:
        answer = _asked(kind, operation, args, kwargs, operands)
    except (TypeError, ValueError):
        return None  # An argument no rule reads, such as an index that is not a basic one: NumPy's to handle.
    if not isinstance(answer, shaperules.Known):
        return None
    lengths = tuple(length_of(size) for size in answer.value)
    return None if any(length is None for length in lengths) else lengths
