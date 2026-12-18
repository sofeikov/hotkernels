"""Loop microbenchmarks with an expected dependence class and loop-aware behavior.

This is the Phase 0 suite of issue #540 (#541). It covers the loop shapes
the loop-aware IR must distinguish before it optimizes anything: independent
loops, reductions, recurrences, affine stencils, double-buffered time steps,
order-sensitive floating-point sums, invariant and data-dependent branches,
indirect indices, overlapping views, mid-loop floating-point flags and
rejected control flow.

Every case records two contract fields:

- `classification` is the expected dependence class from the design in
  `docs/lazy-loop-design.md`: independent, reduction, recurrence, stencil,
  unknown, or control_flow.
- `expected` is what the loop-aware layer should do with the case once the
  matching phase lands: `transform` (dependence-specific optimization),
  `replay` (compiled sequential execution with exact order and transactional
  fallback), or `fallback` (outside the first subset, so Python/NumPy runs).

Functions compute with the module-level `np`, as user code does, so the lazy
stand-in and the replay tracer see the same code. `run_inputs` swaps `np` for
one call and copies array inputs on the way in, so a mutating program never
changes the data another way will see.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable

import numpy
import numpy as np

from prototypes.lazy.programs import corpus
from prototypes.lazy.programs.corpus import LARGE, SMALL, Program

# The name the corpus's `by_name` and the timing tools take for this suite.
SET = "loop_bench"

# The dependence classes of the loop-aware IR.
INDEPENDENT = "independent"
REDUCTION = "reduction"
RECURRENCE = "recurrence"
STENCIL = "stencil"
UNKNOWN = "unknown"
CONTROL_FLOW = "control_flow"
CLASSES = (INDEPENDENT, REDUCTION, RECURRENCE, STENCIL, UNKNOWN, CONTROL_FLOW)

# The three outcomes a case can ask of the loop-aware layer.
TRANSFORM = "transform"
REPLAY = "replay"
FALLBACK = "fallback"
BEHAVIORS = (TRANSFORM, REPLAY, FALLBACK)

# Seed of every input generator, so the baseline is reproducible.
SEED = 0

def _sizes(table: dict[str, Any], text: str) -> dict[str, str]:
    """Write one description per size from a table of numbers or tuples.

    Args:
        table: Size -> a number or tuple of numbers that size has.
        text: A format string taking those numbers.

    Returns:
        Size -> the formatted line.
    """
    return {size: text.format(*(value if isinstance(value, tuple) else (value,)))
            for size, value in table.items()}


# One-dimensional loop lengths.
ELEMENTWISE = {SMALL: 512, LARGE: 4_096}
ROWS = {SMALL: (32, 16), LARGE: (128, 32)}
STENCIL_2D = {SMALL: 16, LARGE: 32}
STENCIL_3D = {SMALL: 6, LARGE: 10}
STEPS = {SMALL: (12, 4), LARGE: (24, 6)}
LIST_ITERATION = {SMALL: (8, 32), LARGE: (32, 128)}
DYNAMIC_BOUND = {SMALL: 256, LARGE: 1_024}
BREAK_LENGTH = {SMALL: 128, LARGE: 512}
WHILE_LENGTH = {SMALL: 256, LARGE: 1_024}


@dataclass(frozen=True)
class LoopCase:
    """One loop microbenchmark and the contract it exercises."""

    # Short name, unique in the suite, that the timing tool prints.
    name: str
    # What the loop is for, in one line.
    title: str
    # Expected dependence class.
    classification: str
    # Expected loop-aware behavior.
    expected: str
    # One line per size saying what the inputs are.
    sizes: dict[str, str]
    # Builds plain NumPy inputs for SMALL or LARGE.
    make: Callable[[str], tuple]
    # The user-level function, computing with the module-level `np`.
    function: Callable[..., Any]


def _random(shape: tuple[int, ...] | int, high: float = 1.0) -> Any:
    """Return deterministic uniform values in [0, high).

    Args:
        shape: Shape of the array, or its length for one dimension.
        high: Exclusive upper bound.

    Returns:
        A float64 array of the requested shape.
    """
    return numpy.random.default_rng(SEED).uniform(0.0, high, shape).astype(numpy.float64)


# ---------------------------------------------------------------------------
# User-level loop functions. These use the module-level `np` on purpose.

def independent_elementwise(a: Any, b: Any) -> Any:
    """Compute `a[i] * 2 + b[i]` for each element, one iteration at a time."""
    out = np.empty_like(a)
    for i in range(a.shape[0]):
        out[i] = a[i] * 2.0 + b[i]
    return out


def independent_row_reduction(a: Any) -> Any:
    """Sum the squares of each row, with rows independent."""
    rows = a.shape[0]
    out = np.empty(rows)
    for i in range(rows):
        row = a[i]
        out[i] = np.sum(row * row)
    return out


def scalar_recurrence(x: Any, decay: float) -> Any:
    """Accumulate a scalar recurrence `s = s * decay + x[i]`."""
    s = 0.0
    for i in range(x.shape[0]):
        s = s * decay + x[i]
    return s


def array_recurrence(x: Any, decay: float) -> Any:
    """Fill an array whose element i depends on element i-1."""
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = out[i - 1] * decay + x[i]
    return out


def stencil_1d(a: Any) -> Any:
    """Apply `(a[i-1] + 2 a[i] + a[i+1]) / 4` to the interior of a 1-D array."""
    n = a.shape[0]
    out = np.zeros_like(a)
    for i in range(1, n - 1):
        out[i] = (a[i - 1] + 2.0 * a[i] + a[i + 1]) * 0.25
    return out


def stencil_2d(a: Any) -> Any:
    """Apply a five-point average stencil to the interior of a 2-D array."""
    n = a.shape[0]
    out = np.zeros_like(a)
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            out[i, j] = (a[i, j] + a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1]) * 0.2
    return out


def stencil_3d(a: Any) -> Any:
    """Apply a seven-point average stencil to the interior of a 3-D array."""
    n = a.shape[0]
    out = np.zeros_like(a)
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            for k in range(1, n - 1):
                out[i, j, k] = (a[i, j, k] + a[i - 1, j, k] + a[i + 1, j, k] + a[i, j - 1, k]
                                + a[i, j + 1, k] + a[i, j, k - 1] + a[i, j, k + 1]) / 7.0
    return out


def double_buffered_step(start: Any, steps: int) -> Any:
    """Advance a five-point diffusion stencil by swapping two buffers each step."""
    cur = start
    nxt = np.zeros_like(cur)
    for _ in range(steps):
        nxt[1:-1, 1:-1] = (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:]) * 0.25
        cur, nxt = nxt, cur
    return cur


def order_sensitive_reduction(x: Any) -> Any:
    """Add every element left to right into one scalar."""
    total = 0.0
    for i in range(x.shape[0]):
        total = total + x[i]
    return total


def invariant_if(x: Any, scale: bool) -> Any:
    """Choose one of two elementwise formulas with a loop-invariant branch."""
    n = x.shape[0]
    out = np.empty_like(x)
    for i in range(n):
        if scale:
            out[i] = x[i] * 2.0
        else:
            out[i] = x[i] + 1.0
    return out


def data_dependent_if(x: Any) -> Any:
    """Choose the formula for each element from the element's own value."""
    n = x.shape[0]
    out = np.empty_like(x)
    for i in range(n):
        if x[i] > 0.0:
            out[i] = x[i] * 2.0
        else:
            out[i] = -x[i]
    return out


def indirect_index(a: Any, idx: Any, w: Any) -> Any:
    """Scatter-add weights into positions named by an index array."""
    n = idx.shape[0]
    out = np.zeros(a.shape[0])
    for i in range(n):
        out[idx[i]] += w[i]
    return out


def overlapping_views(x: Any) -> Any:
    """Run a recurrence through a strided view of the same array."""
    view = x[::2]
    for i in range(1, view.shape[0]):
        view[i] = view[i] + view[i - 1] * 0.5
    return x


def mid_loop_divide(x: Any, y: Any) -> Any:
    """Update an input in place and divide by a possibly zero partner mid-loop."""
    n = x.shape[0]
    for i in range(n):
        x[i] = x[i] + 1.0
        x[i] = x[i] / y[i]
    return x


def rejected_while(x: Any) -> Any:
    """Sum with a `while` loop rather than a counted `for`."""
    i = 0
    total = 0.0
    while i < x.shape[0]:
        total = total + x[i]
        i += 1
    return total


def rejected_break(x: Any) -> Any:
    """Double in place until a threshold breaks the loop."""
    for i in range(x.shape[0]):
        x[i] = x[i] * 2.0
        if x[i] > 1.0:
            break
    return x


def rejected_dynamic_bound(x: Any) -> Any:
    """Take a loop bound from the data rather than a guarded shape/scalar."""
    limit = int(x[0])
    out = np.zeros(limit)
    for i in range(limit):
        out[i] = x[i] + 1.0
    return out


def rejected_list_iteration(items: Any) -> Any:
    """Iterate over a Python list of arrays rather than a counted range."""
    total = 0.0
    for item in items:
        total = total + np.sum(item)
    return total


# ---------------------------------------------------------------------------
# Input builders for the cases.

def _elementwise_make(size: str) -> tuple:
    """Inputs for `independent_elementwise`."""
    return _random(ELEMENTWISE[size]), _random(ELEMENTWISE[size])


def _row_reduction_make(size: str) -> tuple:
    """Inputs for `independent_row_reduction`."""
    return (_random(ROWS[size]),)


def _scalar_recurrence_make(size: str) -> tuple:
    """Inputs for `scalar_recurrence`."""
    return _random(ELEMENTWISE[size]), 0.99


def _array_recurrence_make(size: str) -> tuple:
    """Inputs for `array_recurrence`."""
    return _random(ELEMENTWISE[size]), 0.5


def _stencil_1d_make(size: str) -> tuple:
    """Inputs for `stencil_1d`."""
    return (_random(ELEMENTWISE[size]),)


def _stencil_2d_make(size: str) -> tuple:
    """Inputs for `stencil_2d`."""
    n = STENCIL_2D[size]
    return (_random((n, n)),)


def _stencil_3d_make(size: str) -> tuple:
    """Inputs for `stencil_3d`."""
    n = STENCIL_3D[size]
    return (_random((n, n, n)),)


def _double_buffer_make(size: str) -> tuple:
    """Inputs for `double_buffered_step`."""
    n, steps = STEPS[size]
    return _random((n, n)), steps


def _order_sensitive_make(size: str) -> tuple:
    """Inputs for `order_sensitive_reduction`, alternating large and tiny terms."""
    n = ELEMENTWISE[size]
    pattern = numpy.array([1.0, 1e-16, -1.0, 1e-16], dtype=numpy.float64)
    return (numpy.resize(pattern, n).copy(),)


def _invariant_if_make(size: str) -> tuple:
    """Inputs for `invariant_if`."""
    return _random(ELEMENTWISE[size]), True


def _data_dependent_if_make(size: str) -> tuple:
    """Inputs for `data_dependent_if`, with both signs present."""
    n = ELEMENTWISE[size]
    x = numpy.linspace(-1.0, 1.0, n, dtype=numpy.float64)
    return (x,)


def _indirect_index_make(size: str) -> tuple:
    """Inputs for `indirect_index`."""
    n = ELEMENTWISE[size]
    rng = numpy.random.default_rng(SEED)
    idx = rng.permutation(n).astype(numpy.int64)
    return numpy.zeros(n, dtype=numpy.float64), idx, rng.uniform(0.0, 1.0, n).astype(numpy.float64)


def _overlapping_views_make(size: str) -> tuple:
    """Inputs for `overlapping_views`."""
    n = ELEMENTWISE[size]
    return (_random(n),)


def _mid_loop_divide_make(size: str) -> tuple:
    """Inputs for `mid_loop_divide`, with one zero divisor in the middle."""
    n = ELEMENTWISE[size]
    y = numpy.ones(n, dtype=numpy.float64)
    y[n // 2] = 0.0
    return _random(n), y


def _while_make(size: str) -> tuple:
    """Inputs for `rejected_while`."""
    return (_random(WHILE_LENGTH[size]),)


def _break_make(size: str) -> tuple:
    """Inputs for `rejected_break`, growing until the break threshold."""
    n = BREAK_LENGTH[size]
    return (numpy.linspace(0.1, 0.9, n, dtype=numpy.float64),)


def _dynamic_bound_make(size: str) -> tuple:
    """Inputs for `rejected_dynamic_bound`, with the bound in x[0]."""
    n = DYNAMIC_BOUND[size]
    x = _random(n)
    x[0] = float(n // 2)
    return (x,)


def _list_iteration_make(size: str) -> tuple:
    """Inputs for `rejected_list_iteration`: a list of arrays."""
    count, length = LIST_ITERATION[size]
    rng = numpy.random.default_rng(SEED)
    return ([rng.uniform(0.0, 1.0, length).astype(numpy.float64) for _ in range(count)],)


def cases() -> list[LoopCase]:
    """Return the loop microbenchmark suite in table order."""
    return [
        LoopCase("independent_elementwise", "elementwise loop with independent iterations",
                 INDEPENDENT, TRANSFORM, _sizes(ELEMENTWISE, "{0} elements"),
                 _elementwise_make, independent_elementwise),
        LoopCase("independent_row_reduction", "row loop with an independent per-row reduction",
                 INDEPENDENT, TRANSFORM, _sizes(ROWS, "{0} rows of {1}"),
                 _row_reduction_make, independent_row_reduction),
        LoopCase("scalar_recurrence", "loop-carried scalar recurrence",
                 RECURRENCE, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _scalar_recurrence_make, scalar_recurrence),
        LoopCase("array_recurrence", "loop-carried array recurrence one element behind",
                 RECURRENCE, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _array_recurrence_make, array_recurrence),
        LoopCase("stencil_1d", "1-D three-point affine stencil",
                 STENCIL, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _stencil_1d_make, stencil_1d),
        LoopCase("stencil_2d", "2-D five-point affine stencil",
                 STENCIL, REPLAY, {size: f"{n} × {n}" for size, n in STENCIL_2D.items()},
                 _stencil_2d_make, stencil_2d),
        LoopCase("stencil_3d", "3-D seven-point affine stencil",
                 STENCIL, REPLAY, {size: f"{n} × {n} × {n}" for size, n in STENCIL_3D.items()},
                 _stencil_3d_make, stencil_3d),
        LoopCase("double_buffered_step", "double-buffered time-stepping stencil",
                 STENCIL, REPLAY, _sizes(STEPS, "{0} × {0} grid, {1} steps"),
                 _double_buffer_make, double_buffered_step),
        LoopCase("order_sensitive_reduction", "float reduction whose left-to-right order matters",
                 REDUCTION, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _order_sensitive_make, order_sensitive_reduction),
        LoopCase("invariant_if", "loop-invariant branch inside a counted loop",
                 INDEPENDENT, TRANSFORM, _sizes(ELEMENTWISE, "{0} elements"),
                 _invariant_if_make, invariant_if),
        LoopCase("data_dependent_if", "data-dependent branch inside a counted loop",
                 CONTROL_FLOW, FALLBACK, _sizes(ELEMENTWISE, "{0} elements"),
                 _data_dependent_if_make, data_dependent_if),
        LoopCase("indirect_index", "scatter-add through an indirect index array",
                 UNKNOWN, FALLBACK, _sizes(ELEMENTWISE, "{0} elements"),
                 _indirect_index_make, indirect_index),
        LoopCase("overlapping_views", "recurrence through an overlapping strided view",
                 RECURRENCE, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _overlapping_views_make, overlapping_views),
        LoopCase("mid_loop_divide", "in-place loop with a divide-by-zero floating-point flag mid-way",
                 INDEPENDENT, REPLAY, _sizes(ELEMENTWISE, "{0} elements"),
                 _mid_loop_divide_make, mid_loop_divide),
        LoopCase("rejected_while", "rejected `while` loop",
                 CONTROL_FLOW, FALLBACK, _sizes(WHILE_LENGTH, "{0} elements"),
                 _while_make, rejected_while),
        LoopCase("rejected_break", "rejected `for` loop with an early `break`",
                 CONTROL_FLOW, FALLBACK, _sizes(BREAK_LENGTH, "{0} elements"),
                 _break_make, rejected_break),
        LoopCase("rejected_dynamic_bound", "rejected loop whose bound comes from array data",
                 CONTROL_FLOW, FALLBACK, _sizes(DYNAMIC_BOUND, "{0} elements"),
                 _dynamic_bound_make, rejected_dynamic_bound),
        LoopCase("rejected_list_iteration", "rejected iteration over a Python list of arrays",
                 CONTROL_FLOW, FALLBACK, {size: f"{count} arrays of {length}" for size, (count, length)
                                          in LIST_ITERATION.items()},
                 _list_iteration_make, rejected_list_iteration),
    ]


def _clone_inputs(value: Any, np_module: Any) -> Any:
    """Copy array inputs with the module a way computes with, leaving scalars and containers intact.

    Args:
        value: An input, or a tuple/list of them.
        np_module: `numpy`, the lazy stand-in, or the replay module's `np`.

    Returns:
        A copy with every `ndarray` handed to `np_module.array` and a fresh
        container, so a mutating loop cannot change another way's inputs.
    """
    if isinstance(value, numpy.ndarray):
        return np_module.array(value)
    if isinstance(value, tuple):
        return tuple(_clone_inputs(item, np_module) for item in value)
    if isinstance(value, list):
        return [_clone_inputs(item, np_module) for item in value]
    return value


def clone_inputs(inputs: tuple, np_module: Any) -> tuple:
    """Copy a case's inputs for one way.

    Args:
        inputs: The tuple a case's `make` returned.
        np_module: The NumPy module or stand-in the way computes with.

    Returns:
        A copied tuple of inputs.
    """
    return _clone_inputs(inputs, np_module)


def run_cloned(case: LoopCase, np_module: Any, copied: tuple) -> Any:
    """Run one case on inputs already cloned for the way's module.

    Args:
        case: The case to run.
        np_module: `numpy`, the lazy stand-in, or the replay module's `np`.
        copied: Inputs from `clone_inputs` for this way; the function may mutate them.

    Returns:
        What the case's function returned.
    """
    with corpus.numpy_of(np_module, sys.modules[__name__]):
        return case.function(*copied)


def run_inputs(case: LoopCase, np_module: Any, inputs: tuple) -> tuple[Any, tuple]:
    """Run one case once with the given module's `np`, returning its result and mutated inputs.

    Args:
        case: The case to run.
        np_module: `numpy`, the lazy stand-in, or the replay module's `np`.
        inputs: Plain NumPy inputs from `case.make`; they are copied before the call.

    Returns:
        `(result, copied_inputs)`, with the inputs the function saw after
        the call, so a mutating case's in-place effects can be checked.
    """
    copied = clone_inputs(inputs, np_module)
    result = run_cloned(case, np_module, copied)
    return result, copied


def run_fresh(case: LoopCase, np_module: Any, size: str = SMALL) -> tuple[Any, tuple]:
    """Run a case once on freshly built inputs.

    Args:
        case: The case to run.
        np_module: The module or stand-in the way computes with.
        size: SMALL or LARGE.

    Returns:
        `(result, copied_inputs)`.
    """
    return run_inputs(case, np_module, case.make(size))


def programs() -> list[Program]:
    """Return the suite as corpus programs, one per loop case.

    Returns:
        The cases as `Program`s, in table order, so the timing tools can time
        them beside the corpus and `loops.py`.
    """
    here = "prototypes/lazy/programs/loop_bench.py"
    return [
        Program(case.name, case.title, here, case.make,
                (lambda np_module, inputs, chosen=case: run_inputs(chosen, np_module, inputs)[0]),
                case.sizes)
        for case in cases()
    ]
