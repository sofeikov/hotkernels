"""Ask the shaperules package every question the layer answers about a call, and compare.

    uv run --group apps --group workloads --group dev python -m prototypes.lazy.programs.shadow

Each program of `corpus.py` is run with the lazy stand-in while `rules._plan`
is wrapped. Whenever the layer works out the shape and element type of a
call it defers, the rule of shaperules that stands for the call is asked the
same question, and the two answers are compared. The report counts, by kind
of call, where shaperules has a rule and agrees, where its answer differs,
and where it has no rule; it lists the calls the layer does not defer, and
times both ways of answering.

A difference is a defect of one of the two: both claim NumPy's answer. The
tests run this on the programs that need no library and fail on any.

Only the calls `plan` had not seen are counted, since the others are
answered from memory and never reach `_plan`. The programs are run in Python
alone: the C core answers the first call of a ufunc, a reduction or a view
function itself, by a rule it holds beside Python's, and those would not be
seen. The design is docs/lazy-shapes-design.md.
"""
from __future__ import annotations

import logging
import operator
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import shaperules
import typer
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from prototypes.lazy import array, get_lazy, graph, rules, sizes
from prototypes.lazy.array import LazyArray
from prototypes.lazy.programs import corpus
from prototypes.lazy.programs.mine import _values

log = logging.getLogger(__name__)

# Where the report's template is.
TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
REPORT_TEMPLATE = "shadow.txt.j2"
# The verdicts on one answer of shaperules, held against the layer's.
AGREED, DIFFERS, NO_ANSWER, NO_RULE = "agreed", "differs", "not known to it", "no rule"
# The two things asked about a call.
SHAPE, ELEMENT_TYPE = "shape", "element type"
# NumPy's reductions that shaperules knows by another name.
REDUCTION_NAMES = {"amax": "max", "amin": "min"}
# Differences listed in the report at most, and calls the layer does not defer.
DIFFERENCE_ROWS, NOT_DEFERRED_ROWS = 20, 25
# Nanoseconds in a millisecond.
NS_PER_MS = 1e6

app = typer.Typer(add_completion=False)


# The rule of shaperules for each call that gives the positions of what is not zero. `np.nonzero` gives a tuple of
# arrays of one shape; the layer's answer for it, and shaperules', is the shape of each.
NONZERO_RULES = {np.flatnonzero: shaperules.flatnonzero, np.argwhere: shaperules.argwhere, np.nonzero: shaperules.nonzero}


@dataclass
class Shadow:
    """What asking both found, over the programs run."""

    # How many answers got each verdict, by (the call's kind, SHAPE or ELEMENT_TYPE, the verdict).
    counts: dict[tuple[str, str, str], int] = field(default_factory=dict)
    # The answers that differ: (the call's name, what was asked, the layer's answer, shaperules' answer).
    differences: list[tuple[str, str, str, str]] = field(default_factory=list)
    # How often each call the layer does not defer was asked about, by the call's name.
    not_deferred: dict[str, int] = field(default_factory=dict)
    # Calls that reached `_plan`, and those among them that shaperules had a shape rule for.
    questions: int = 0
    ruled: int = 0
    # Nanoseconds the layer took for all the questions, and shaperules for those it had a rule for.
    layer_ns: int = 0
    shaperules_ns: int = 0
    # Deferred calls with an operand whose length is not known.
    unknown_lengths: int = 0
    # The programs run.
    programs: list[str] = field(default_factory=list)

    def count(self, kind: str, what: str, verdict: str) -> None:
        """Count one verdict.

        Args:
            kind: The call's kind, as `rules.py` names it.
            what: SHAPE or ELEMENT_TYPE.
            verdict: AGREED, DIFFERS, NO_ANSWER or NO_RULE.
        """
        key = (kind, what, verdict)
        self.counts[key] = self.counts.get(key, 0) + 1

    def of(self, kind: str, what: str, verdict: str) -> int:
        """Return how many answers got a verdict.

        Args:
            kind: The call's kind.
            what: SHAPE or ELEMENT_TYPE.
            verdict: The verdict.

        Returns:
            The count; 0 when there was none.
        """
        return self.counts.get((kind, what, verdict), 0)

    @property
    def kinds(self) -> list[str]:
        """The kinds of call met, in the order of their names."""
        return sorted({kind for kind, _, _ in self.counts})


def _type_of(operand: Any) -> Any:
    """Write an operand's element type as shaperules reads one.

    Args:
        operand: A node, an `ndarray`, a NumPy scalar or a Python number.

    Returns:
        A Python number itself, which NumPy promotes by its value and by other rules than an array's; otherwise the name of the element type.
    """
    # `np.float64` is a subclass of `float`, and is typed as an array is: by its element type.
    return operand if type(operand) in rules.PYTHON_NUMBERS else operand.dtype.name


def _index_item(item: Any) -> Any:
    """Write one item of an index as shaperules reads one.

    Args:
        item: An integer, a slice, `None`, `...`, or an array, a list or a node of positions or of booleans.

    Returns:
        A `Mask` for booleans, whose length is the count of an array that
        has its values and the mask's own name for a pending one; an
        `IntArray` for positions; anything else as it is.
    """
    if isinstance(item, list):
        item = np.asarray(item)
    if not isinstance(item, (graph.Node, np.ndarray)):
        return item
    shape = sizes._sizes(tuple(item.shape))
    if item.dtype.kind != "b":
        return shaperules.IntArray(shape)
    pending = isinstance(item, graph.Node) and item.pending
    return shaperules.Mask(shape, sizes.size_of(graph.unknown_length(item)) if pending else int(np.count_nonzero(_value(item))))


def _value(item: Any) -> np.ndarray:
    """Return the values of an array or of a node that has them."""
    return item.value if isinstance(item, graph.Node) else item


def _ufunc_name(operation: np.ufunc) -> str:
    """Return the name shaperules knows a ufunc by, registering one that is not NumPy's.

    Args:
        operation: The ufunc.

    Returns:
        Its name in NumPy, or its module and name, such as `scipy.special.erf`, with its table registered.
    """
    name = operation.__name__
    if getattr(np, name, None) is operation:
        return name
    dotted = f"{getattr(operation, '__module__', None) or OUTSIDE}.{name}"
    if dotted not in _registered:
        shaperules.dtypes.register_ufunc(dotted, shaperules.dtypes.ufunc_table(operation), replace=True)
        _registered.add(dotted)
    return dotted


# The module a ufunc outside NumPy is registered under when it names none, and the names registered so far.
OUTSIDE = "outside"
_registered: set[str] = set()


def _shapes(operands: tuple) -> list:
    """Write the shapes of a call's operands as shapes of shaperules.

    Args:
        operands: Nodes, arrays and numbers.

    Returns:
        One shape each, with a name for a length that is not known.
    """
    return [sizes._operand_sizes(operand) for operand in operands]


def ask(kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict) -> tuple[Any, Any]:
    """Ask shaperules for the shape and the element type of a call.

    Args:
        kind: The call's kind, as `rules.py` names it.
        operation: The NumPy callable.
        args: Its positional arguments, with a node for each lazy operand.
        kwargs: Its keyword arguments.

    Returns:
        (the answer for the shape, the answer for the element type). Either
        is None where shaperules has no rule that stands for the call.
    """
    name = getattr(operation, "__name__", "")
    operands = rules._array_operands(kind, operation, args)
    shapes = _shapes(operands)
    if any(shape is None for shape in shapes):
        return None, None
    if kind == rules.ELEMENTWISE:
        shape = shaperules.broadcast(*shapes)
        if isinstance(operation, np.ufunc):
            return shape, shaperules.ufunc_dtype(_ufunc_name(operation), *(_type_of(operand) for operand in operands))
        if operation is np.where:
            return shape, shaperules.result_type(_type_of(args[1]), _type_of(args[2]))
        return shape, None  # A copy, a rounding, a cast: the element type is the operand's or the one asked for.
    if kind == rules.MATRIX_PRODUCT:
        rule = shaperules.matmul if operation is np.matmul else shaperules.dot
        return rule(*shapes), shaperules.product_dtype(name, *(_type_of(operand) for operand in operands))
    if kind == rules.INDEXING:
        index = args[1]
        key = tuple(_index_item(item) for item in index) if isinstance(index, tuple) else _index_item(index)
        return shaperules.index(shapes[0], key), shaperules.Known(args[0].dtype.name)
    if kind == rules.SEARCH:
        return shaperules.searchsorted(*shapes), None
    if kind == rules.NONZERO and operation in NONZERO_RULES:
        counted = shaperules.Mask(shapes[0], sizes.size_of(graph.unknown_length(args[0])))
        return NONZERO_RULES[operation](counted), None
    if kind == rules.REDUCTION:
        name = REDUCTION_NAMES.get(name, name)
        if name not in shaperules.reduce_shape_names():
            return None, None
        axis = args[1] if len(args) > 1 else kwargs.get("axis")
        shape = shaperules.reduce_shape(name, shapes[0], axis, bool(kwargs.get("keepdims", False)))
        known = name in shaperules.dtypes.reduction_names()
        return shape, shaperules.reduce_dtype(name, _type_of(args[0])) if known else None
    if kind in (rules.SCAN, rules.VIEW):
        shape = sizes._asked(kind, operation, args, kwargs, operands)
        return shape, shaperules.Known(args[0].dtype.name) if kind == rules.VIEW and shape is not None else None
    if kind == rules.STACK:
        types = [_type_of(operand) for operand in operands]
        return sizes._asked(kind, operation, args, kwargs, operands), shaperules.result_type(*types)
    return None, None


def verdict(answer: Any, expected: Any) -> str:
    """Hold one answer of shaperules to the layer's.

    Args:
        answer: What shaperules answered, or None where it has no rule.
        expected: The layer's answer, written as shaperules writes one.

    Returns:
        NO_RULE, AGREED, DIFFERS (a proof of another result, or of an
        error, for a call NumPy accepts), or NO_ANSWER.
    """
    if answer is None:
        return NO_RULE
    if isinstance(answer, shaperules.Known):
        return AGREED if answer.value == expected else DIFFERS
    return DIFFERS if isinstance(answer, shaperules.Refused) else NO_ANSWER


def _compare(found: Shadow, kind: str, operation: Callable[..., Any], args: tuple, kwargs: dict, signature: rules.Signature) -> None:
    """Ask shaperules about one deferred call and count how its answers compare.

    Args:
        found: Where the counts are kept.
        kind: The call's kind.
        operation: The NumPy callable.
        args: Its positional arguments.
        kwargs: Its keyword arguments.
        signature: The layer's answer.
    """
    name = getattr(operation, "__name__", repr(operation))
    started = time.perf_counter_ns()
    try:
        shape, element_type = ask(kind, operation, args, kwargs)
    except (TypeError, ValueError):
        shape, element_type = None, None  # An argument no rule reads.
    spent = time.perf_counter_ns() - started
    if shape is not None:
        found.ruled += 1
        found.shaperules_ns += spent
    expected = {SHAPE: sizes._sizes(signature.shape), ELEMENT_TYPE: signature.dtype.name}
    for what, answer in ((SHAPE, shape), (ELEMENT_TYPE, element_type)):
        result = verdict(answer, expected[what])
        found.count(kind, what, result)
        if result == DIFFERS:
            found.differences.append((name, what, str(expected[what]), str(answer)))


@contextmanager
def shadowed(found: Shadow) -> Iterator[None]:
    """Wrap `rules._plan` so that every call it answers is asked of shaperules too.

    Args:
        found: Where the counts are kept.

    Yields:
        Nothing; the layer is shadowed inside the block and as it was after.
    """
    planned = rules._plan

    def both(operation: Callable[..., Any], args: tuple, kwargs: dict) -> rules.Signature | None:
        """Answer as `rules._plan` does, and count what shaperules answers to the same call."""
        started = time.perf_counter_ns()
        try:
            signature = planned(operation, args, kwargs)
        finally:
            found.layer_ns += time.perf_counter_ns() - started
            found.questions += 1
        kind = rules._kind(operation, args, kwargs)
        if kind is None:
            name = getattr(operation, "__name__", repr(operation))
            found.not_deferred[name] = found.not_deferred.get(name, 0) + 1
        elif signature is not None:
            operands = rules._array_operands(kind, operation, args)
            if any(not graph.is_known(getattr(operand, "shape", ())) for operand in operands):
                found.unknown_lengths += 1
            _compare(found, kind, operation, args, kwargs, signature)
        return signature

    rules._plan = both
    try:
        yield
    finally:
        rules._plan = planned


def shadow(programs: list[corpus.Program], size: str) -> Shadow:
    """Run programs with the lazy stand-in and ask shaperules every question the layer answers.

    Args:
        programs: The programs, each with its libraries installed.
        size: `corpus.SMALL` or `corpus.LARGE`.

    Returns:
        What was found.
    """
    found = Shadow()
    rules._forget_plans()  # So that a question an earlier run answered is asked again here.
    core = array._core
    array.use_core(None)  # The C core answers first calls itself; in Python alone every one reaches `_plan`.
    try:
        with shadowed(found), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for program in programs:
                for value in _values(program.run(get_lazy(), program.make(size))):
                    if isinstance(value, LazyArray):
                        value.gather()
                found.programs.append(program.name)
    finally:
        array.use_core(core)
    return found


def render(found: Shadow, size: str) -> str:
    """Write the report as text.

    Args:
        found: What `shadow` found.
        size: The size the programs were run at.

    Returns:
        The tables.
    """
    environment = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, trim_blocks=True,
                              lstrip_blocks=True)
    not_deferred = sorted(found.not_deferred.items(), key=lambda item: item[1], reverse=True)[:NOT_DEFERRED_ROWS]
    return environment.get_template(REPORT_TEMPLATE).render(
        found=found, size=size, whats=(SHAPE, ELEMENT_TYPE), verdicts=(AGREED, DIFFERS, NO_ANSWER, NO_RULE),
        not_deferred=not_deferred, differences=found.differences[:DIFFERENCE_ROWS], ns_per_ms=NS_PER_MS,
        version=shaperules.__version__).strip("\n")


@app.command()
def main(size: str = typer.Option(corpus.SMALL, help="The size the programs are run at: small or large."),
         program: list[str] = typer.Option(None, help="A program to run; may be given several times. Default: all.")) -> None:
    """Run the corpus shadowed by shaperules and print how the answers compare.

    Args:
        size: The size the programs are run at.
        program: The names of the programs to run, or none for all of them.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    graph.eager_log.setLevel(logging.WARNING)  # The calls made at once are counted in the report, not listed as they happen.
    asked = corpus.by_name(list(program) if program else None)
    for each in asked:
        if not each.available:
            log.info("skipped %s: it needs %s (uv run --group apps ...)", each.name, ", ".join(each.requires))
    log.info("%s", render(shadow([each for each in asked if each.available], size), size))


if __name__ == "__main__":
    app()
