"""Tests of fusion in the lazy layer's prototype, prototypes/lazy/fuse.py: every fused result held to NumPy.

The fused kernels themselves are checked by the judge (`uv run judge check
<name>`). These tests are of what stands around them: that a kernel's
pattern is the one its oracle writes, that the module which calls the
kernels walks arrays of every layout, and that a program computed with
fusion gives what the same lines give with the real `numpy` module, in type,
element type, shape, bits, warnings and errors. Run with
`uv run --group dev pytest tests/test_lazy_fusion.py`; the programs that need
SciPy are skipped without `--group apps`.

One thing about how these tests are written. pytest rewrites an `assert` so
that it can show the values in it, and keeps every value of the expression
until the statement is over. A lazy expression written inside an `assert`
therefore has all its intermediates held, and the layer, rightly, does not
compute past a value something still holds. So an expression is written on
a line of its own, or by `gathered`, and only its value goes into the `assert`.
"""
from __future__ import annotations

import gc
import itertools
import math
import platform
import subprocess
import tracemalloc
import warnings
from typing import Any, Iterator

import numpy
import pytest

from prototypes.lazy import LazyArray, array, evaluate, fuse, get_lazy, graph, make_kernel, record_graphs
from judge.spec import In, Scalar, load_spec
from prototypes.lazy.programs import codebases, corpus, limit

# Seed of every random array in these tests.
SEED = 0
# The shapes a kernel's pattern is expected to be, by kernel.
PATTERNS = {
    "fuse_add_product_f64": "add(V0,mul(V1,V2))",
    "fuse_add_scaled_f64": "add(V0,mul(S0,V1))",
    "fuse_flux_limit_f64": "where(gt(mul(V0,sub(V1,V2)),S0),S1,V3)",
    "fuse_flux_update_f64": "sub(V0,mul(V1,sub(add(V2,sub(V3,V4)),V5)))",
    "fuse_laplacian5_f64": "sub(mul(S0,V0),add(V1,add(V2,add(V3,V4))))",
    "fuse_mul_difference_f64": "mul(V0,sub(V1,V2))",
    "fuse_mul_shifted_f64": "mul(V0,add(S0,V1))",
    "fuse_poisson_step_f64": "sub(div(add(mul(S0,add(V0,V1)),mul(S1,add(V2,V3))),S2),mul(S3,V4))",
    "fuse_product3_f64": "mul(V0,mul(V1,V2))",
    "fuse_scaled_sum_f64": "mul(S0,add(V0,V1))",
    "fuse_sub_product_f64": "sub(V0,mul(V1,V2))",
    "fuse_sub_scaled_f64": "sub(V0,mul(S0,V1))",
    "fuse_sum3_f64": "add(V0,add(V1,V2))",
    "fuse_sum_squares_f64": "sum(sq(V0))",
    "fuse_where_le_f64": "where(le(V0,S0),V1,V2)",
}
# Lengths at which a kernel is tried through the layer: either side of its block of eight, and longer.
LENGTHS = (1, 2, 7, 8, 9, 15, 16, 17, 64, 100, 1000)
# Lengths at which the sum of squares is compared with NumPy's: every one up to here, where the pairwise tree
# changes shape with nearly every length, and a few beyond.
SWEEP, LONG = 700, (4_096, 10_001, 65_537, 300_000)
# The values that make floating-point arithmetic do something unusual.
SPECIAL = (0.0, -0.0, numpy.inf, -numpy.inf, numpy.nan, 1e308, -1e308, 5e-324, 1e-310)

lazy = get_lazy()


@pytest.fixture(scope="session")
def built_kernels() -> Any:
    """Build the fused kernels and the module that calls them, once for the whole run.

    Returns:
        None, or the reason they could not be built, as a string.
    """
    from prototypes.lazy import build_fused
    try:
        build_fused.build()
    except build_fused.NoCompiler as error:
        return str(error)
    except subprocess.CalledProcessError as error:
        return f"the fused kernels do not build here: {error.stderr}"
    return None


@pytest.fixture(autouse=True)
def fusing(built_kernels: Any) -> Iterator[None]:
    """Have every computation of a test planned for fusion, and none afterwards.

    Args:
        built_kernels: Why the kernels could not be built, or None.
    """
    if built_kernels is not None:
        pytest.skip(built_kernels)
    assert fuse.enable()
    fuse.STATS.reset()
    fuse._flagged.clear()
    # The tests are of what is fused, on arrays of every length; what is worth fusing is another question. So
    # no floor, and no small call made at once in place of a node: the tests of that turn it on themselves.
    floor, fuse.MIN_ELEMENTS = fuse.MIN_ELEMENTS, 1
    array.at_once_below(0)
    try:
        yield
    finally:
        fuse.MIN_ELEMENTS = floor
        fuse.disable()


def same(expected: Any, got: Any) -> bool:
    """Say whether two results are the same in type, element type, shape and bits.

    Args:
        expected: What eager NumPy returned.
        got: What `gather()` returned.

    Returns:
        True when nothing distinguishes them.
    """
    return (type(expected) is type(got) and expected.dtype == got.dtype and expected.shape == got.shape
            and expected.tobytes() == got.tobytes())


def same_but_for_which_nan(expected: Any, got: Any) -> bool:
    """Say whether two results are the same but for which NaN stands where both have one.

    Which NaN comes of two of different sign is the one thing the design
    leaves open (docs/lazy-fusion-design.md, "Why the bits are NumPy's").
    On x86-64 an invalid operation makes a NaN with its sign bit set and
    `np.nan` has it clear, so arrays that hold `np.nan` beside infinities
    and zeros have both kinds, and NumPy's own loops do not keep to one
    order of operands there.

    Args:
        expected: What eager NumPy returned, as an array.
        got: What `gather()` returned, as an array.

    Returns:
        True when they have one type, element type and shape, a NaN in the
        same places, and the same bits everywhere else.
    """
    if type(expected) is not type(got) or expected.dtype != got.dtype or expected.shape != got.shape:
        return False
    theirs, ours = numpy.isnan(expected), numpy.isnan(got)
    return bool((theirs == ours).all()) and expected[~theirs].tobytes() == got[~ours].tobytes()


def arrays(count: int, shape: tuple[int, ...], special: bool = False) -> list[numpy.ndarray]:
    """Draw float64 arrays of one shape.

    Args:
        count: How many.
        shape: Their shape.
        special: Whether to put a value of SPECIAL into about a tenth of the elements.

    Returns:
        The arrays.
    """
    rng = numpy.random.default_rng(SEED + count + sum(shape))
    drawn = [rng.standard_normal(shape) for _ in range(count)]
    if special:
        for array in drawn:
            places = rng.random(shape) < 0.1
            array[places] = rng.choice(SPECIAL, int(places.sum()))
    return drawn


def gathered(write: Any) -> Any:
    """Write a lazy expression and gather it, holding none of its intermediates.

    Args:
        write: A function of no arguments that writes the expression and returns its lazy array.

    Returns:
        What `gather()` gives.
    """
    return write().gather()


def calls() -> int:
    """Return how many kernel calls fusion has made since the test began."""
    return sum(fuse.STATS.calls.values())


def expressions(np: Any, a: Any, b: Any, c: Any, d: Any, e: Any, f: Any) -> dict[str, Any]:
    """Write one expression per kernel, as a program would, with a module of the caller's choice.

    Args:
        np: The `numpy` module or the lazy stand-in.
        a, b, c, d, e, f: Six arrays of one shape, `ndarray`s or lazy.

    Returns:
        Kernel name -> the expression's result.
    """
    return {
        "fuse_add_product_f64": a + b * c,
        "fuse_add_scaled_f64": a + 0.37 * b,
        "fuse_flux_limit_f64": np.where(a * (b - c) > 0, 0, a),
        "fuse_flux_update_f64": a - b * (c - d + e - f),
        "fuse_laplacian5_f64": 4.0 * a - (b + c + d + e),
        "fuse_mul_difference_f64": a * (b - c),
        "fuse_mul_shifted_f64": a * (1 + b),
        "fuse_poisson_step_f64": ((a + b) * 0.3 + (c + d) * 0.7) / 2.1 - 0.05 * e,
        "fuse_product3_f64": a * (b * c),
        "fuse_scaled_sum_f64": 0.5 * (a + b),
        "fuse_sub_product_f64": a - b * c,
        "fuse_sub_scaled_f64": a - 0.1 * b,
        "fuse_sum3_f64": a + (b + c),
        "fuse_sum_squares_f64": np.sum(a ** 2),
        "fuse_where_le_f64": np.where(a <= 0.25, b, c),
    }


def test_the_library_has_the_shape_each_kernels_oracle_writes():
    """A kernel's pattern is read off its spec's oracle, and is the shape the kernel was written for."""
    by_kernel = {kernel.name: name for name, kernel in fuse.LIBRARY.items() if not kernel.mean}
    # The kernels `make_kernel.py` wrote are named after their shapes; the others are in the table above.
    written = {make_kernel.name_of(shape): shape for shape in make_kernel.SHAPES}
    assert {name: shape for name, shape in by_kernel.items() if name not in written} == PATTERNS
    assert {name: shape for name, shape in by_kernel.items() if name in written} == written
    # A kernel that sums also serves the mean of the same expression.
    assert fuse.LIBRARY["mean(sq(V0))"].name == "fuse_sum_squares_f64" and fuse.LIBRARY["mean(sq(V0))"].mean


def test_an_oracle_that_is_no_expression_has_no_pattern():
    """An oracle that computes its result, or is more than one expression, is refused: it could not be matched."""
    with pytest.raises(fuse.NoPattern):
        fuse.pattern_of(lambda a: numpy.sort(a), 1, 0)
    with pytest.raises(fuse.NoPattern):
        fuse.pattern_of(lambda a, b: numpy.exp(a) + b * 2.0, 2, 0)
    with pytest.raises(fuse.NoPattern):
        fuse.pattern_of(lambda a, b: a * 2.0 + 1.0, 2, 0)  # Does not read `b`.


@pytest.mark.parametrize("length", LENGTHS)
def test_every_kernels_expression_gives_numpys_bits(length: int):
    """One expression per kernel, on ordinary and on special values, is NumPy's bit for bit and is fused."""
    for special in (False, True):
        operands = arrays(6, (length,), special)
        with numpy.errstate(all="ignore"):
            expected = expressions(numpy, *operands)
            got = expressions(lazy, *(lazy.asarray(operand) for operand in operands))
            for name, value in got.items():
                before = fuse.STATS.calls.get(name, 0)
                assert same(expected[name], value.gather()), name
                assert fuse.STATS.calls.get(name, 0) == before + 1, name
    assert fuse.STATS.declined == 0


def test_the_sum_of_squares_adds_in_numpys_order_at_every_length():
    """The fused sum of squares, and the mean, match NumPy at every length: the pairwise tree changes with each."""
    rng = numpy.random.default_rng(SEED)
    for length in [*range(1, SWEEP), *LONG]:
        x = rng.standard_normal(length) * 10.0 ** rng.integers(-3, 4)
        held = lazy.asarray(x)
        total, mean, squared = numpy.sum(held ** 2), (held * held).mean(), numpy.square(held).sum()
        assert same(numpy.sum(x ** 2), total.gather()), length
        assert same((x * x).mean(), mean.gather()), length
        assert same(numpy.square(x).sum(), squared.gather()), length
    assert fuse.STATS.calls["fuse_sum_squares_f64"] == 3 * (SWEEP - 1 + len(LONG))


def test_a_reduction_over_more_than_one_dimension_is_numpys():
    """A C-contiguous array of any shape is summed in the order it lies in memory, by NumPy and by the kernel."""
    for shape in ((7, 9), (40, 33), (3, 5, 17), (129, 2), (2, 200)):
        (x,) = arrays(1, shape)
        total, mean = numpy.sum(lazy.asarray(x) ** 2), (lazy.asarray(x) ** 2).mean()
        assert same(numpy.sum(x ** 2), total.gather()), shape
        assert same((x ** 2).mean(), mean.gather()), shape
    assert calls() == 10 and fuse.STATS.declined == 0


def test_a_reduction_of_an_array_that_is_not_one_run_is_left_to_numpy():
    """Where NumPy's order of addition is not the order in memory, the kernel is not called and the bits are NumPy's."""
    (x,) = arrays(1, (40, 30))
    for view in (x[:, ::2], x[::3], x.T[::2], x.T[1:], x.T[::-1]):
        total = numpy.sum(lazy.asarray(view) ** 2)
        assert same(numpy.sum(view ** 2), total.gather())
    assert "fuse_sum_squares_f64" not in fuse.STATS.calls


@pytest.mark.parametrize("shape", ((40, 30), (129, 2), (2, 200), (5, 6, 7), (2, 90, 70), (3, 4, 5, 6), (300, 257)))
def test_a_reduction_of_an_array_left_out_of_order_adds_in_the_order_of_memory(shape: tuple[int, ...]):
    """NumPy adds the elements of `x.T ** 2` as they lie in memory, whichever dimension is the slowest: so does the
    kernel, for every order of the dimensions."""
    (x,) = arrays(1, shape)
    orders = list(itertools.permutations(range(len(shape))))
    for order in orders:
        view = x.transpose(order)
        total, mean = numpy.sum(lazy.asarray(view) ** 2), (lazy.asarray(view) ** 2).mean()
        assert same(numpy.sum(view ** 2), total.gather()), order
        assert same((view ** 2).mean(), mean.gather()), order
    assert calls() == 2 * len(orders) and fuse.STATS.declined == 0


def test_rows_slices_and_broadcast_operands_are_walked():
    """A kernel is called once per contiguous run: over slices of a grid, a row repeated, and a number per row."""
    a, b, c = arrays(3, (20, 33))
    row, column = a[3], b[:, :1]
    la, lb, lc = (lazy.asarray(operand) for operand in (a, b, c))
    cases = [
        (a[1:-1, 1:-1] + 0.5 * b[2:, 1:-1], la[1:-1, 1:-1] + 0.5 * lb[2:, 1:-1]),
        (a + b * row, la + lb * lazy.asarray(row)),
        (a + column * b, la + lazy.asarray(column) * lb),
        (a[:, 5:20] - b[:, 4:19] * c[:, 6:21], la[:, 5:20] - lb[:, 4:19] * lc[:, 6:21]),
        (a[::2] * (b[1::2] - c[::2]), la[::2] * (lb[1::2] - lc[::2])),
    ]
    for expected, got in cases:
        assert same(expected, got.gather())
    assert calls() == len(cases) and fuse.STATS.declined == 0


def test_a_layout_the_kernels_do_not_read_is_left_to_numpy():
    """A reversed array is not walked, nor a transposed one beside one that is not; the results are NumPy's."""
    a, b = arrays(2, (30, 40))
    (c,) = arrays(1, (40, 30))
    cases = [
        (a[::-1] + 0.5 * b, lazy.asarray(a)[::-1] + 0.5 * lazy.asarray(b)),
        (a.T[::-1] + 0.5 * b.T[::-1], lazy.asarray(a).T[::-1] + 0.5 * lazy.asarray(b).T[::-1]),
        (a[:, ::-1].T + 0.5 * b[:, ::-1].T, lazy.asarray(a)[:, ::-1].T + 0.5 * lazy.asarray(b)[:, ::-1].T),
        (a.T + 0.5 * c, lazy.asarray(a).T + 0.5 * lazy.asarray(c)),
        (c + 0.5 * a.T, lazy.asarray(c) + 0.5 * lazy.asarray(a).T),
    ]
    for expected, got in cases:
        assert laid_the_same(expected, got.gather())
    assert calls() == 0 and fuse.STATS.declined == len(cases)


def test_a_fused_run_lets_go_of_each_value_when_its_last_reader_has_been_computed():
    """Running totals left to NumPy between kernel calls hold one or two arrays at a time, not one per call."""
    (data,) = arrays(1, (100_000,))
    steps = 10

    def program(np: Any, x: Any) -> Any:
        """A running total, then arithmetic a kernel computes, ten times over."""
        x = np.asarray(x)
        for _ in range(steps):
            x = np.cumsum(x) * 1.5 + 0.25
        return x

    result = program(lazy, data)
    gc.collect()
    tracemalloc.start()
    try:
        got = result.gather()
        # NumPy reports the memory of its arrays to `tracemalloc`; the kernels' results are NumPy's arrays.
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert same(program(numpy, data), got) and calls() > 0
    assert peak < 2.5 * data.nbytes, peak / data.nbytes


def laid_the_same(expected: numpy.ndarray, got: Any) -> bool:
    """Say whether a result is NumPy's in its bits and in how it lies in memory.

    Args:
        expected: What eager NumPy returned.
        got: What `gather()` returned.

    Returns:
        True when `same` holds and the strides and every flag are equal: a later sum adds in the order an array
        lies in, so a result laid out otherwise is another result.
    """
    return same(expected, got) and expected.strides == got.strides and str(expected.flags) == str(got.flags)


def interpolant(t: Any) -> Any:
    """perlin-numpy's interpolant, seven operations on one array: the expression issue 316 was found on."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def blend(a: Any, b: Any, c: Any) -> Any:
    """An expression of five operations on three arrays."""
    return a * (b - c) + 0.5 * b * c


# Shapes with no dimension of length one, of two to four dimensions, with rows shorter and longer than a kernel's
# block and than the shortest row a program is run on.
OUT_OF_ORDER = ((5, 7), (40, 33), (2, 300), (300, 2), (6, 5, 4), (9, 2, 40), (20, 30, 2), (3, 4, 5, 6))


@pytest.mark.parametrize("shape", OUT_OF_ORDER)
@pytest.mark.parametrize("special", (False, True))
def test_arrays_left_out_of_order_are_walked_in_the_order_of_memory(shape: tuple[int, ...], special: bool):
    """`np.mgrid[...].transpose(1, 2, 0) % 1` has its last dimension slowest in memory. An expression on arrays that
    all lie in one such order is run by its kernels, in every order of the dimensions, and its result has NumPy's
    bits, strides and flags."""
    a, b, c = arrays(3, shape, special)
    orders = list(itertools.permutations(range(len(shape))))
    for order in orders:
        ta, tb, tc = (operand.transpose(order) for operand in (a, b, c))
        la, lb, lc = (lazy.asarray(operand) for operand in (ta, tb, tc))
        with numpy.errstate(all="ignore"):
            wanted, got = (interpolant(ta), blend(ta, tb, tc)), (interpolant(la), blend(la, lb, lc))
        for expected, pending in zip(wanted, got):
            assert laid_the_same(expected, pending.gather()), order
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes == (6 + 4) * len(orders)


def test_a_sum_of_a_result_out_of_order_adds_as_numpys_does():
    """What a later line reads of a fused result is what it would read of NumPy's: a sum along each axis, a sum of
    everything, a view, a copy in C order."""
    a, b, c = (operand.transpose(1, 2, 0) for operand in arrays(3, (2, 90, 70)))
    expected = blend(a, b, c)
    got = blend(*(lazy.asarray(operand) for operand in (a, b, c)))
    for read in (lambda x: x.sum(), lambda x: x.sum(axis=0), lambda x: x.sum(axis=2), lambda x: x[:, :, 1] * 2.0,
                 lambda x: x.ravel(), lambda x: x.reshape(-1, 2), lambda x: x.copy(), lambda x: x.T + 1.0):
        assert laid_the_same(numpy.asarray(read(expected)), numpy.asarray(read(got)))
    assert calls() > 0 and fuse.STATS.declined == 0


def test_fortran_arrays_and_parts_of_arrays_out_of_order_are_walked():
    """Fortran-ordered arrays, slices of transposed arrays, and transposed arrays that step: all one order."""
    a, b, c = arrays(3, (30, 40))
    cases = [
        [numpy.asfortranarray(operand) for operand in (a, b, c)],
        [numpy.asfortranarray(a), numpy.asfortranarray(b)[:, ::-1][:, ::-1], c.T.copy().T],
        [a.T[1:-1, 2:-2], b.T[1:-1, 2:-2], c.T[2:, 1:-3]],
        [a[::2].T, b[::2].T, c[1::2].T],
        [a[:, ::2].T, b[:, ::2].T, c[:, 1::2].T],
        [a.T, b.T, c.T[:, :]],
    ]
    cases.append([operand[..., 1].transpose(2, 0, 1) for operand in arrays(3, (5, 6, 40, 3))])
    for operands in cases:
        expected = blend(*operands)
        got = blend(*(lazy.asarray(operand) for operand in operands)).gather()
        assert laid_the_same(expected, got)
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes == 4 * len(cases)


def test_arrays_in_two_orders_are_left_to_numpy():
    """Where the operands lie in different orders NumPy decides the result's order operation by operation, and C
    order wins a disagreement. The module walks one order, so these are NumPy's calls and NumPy's layout."""
    a, b, c = arrays(3, (30, 40))
    d, e = arrays(2, (40, 30))
    x, y, z = arrays(3, (5, 6, 7))
    (w,) = arrays(1, (5, 7, 6))
    cases = [
        (a.T, d, e), (a.T, b.T, e), (d, b.T, c.T), (d, e, c.T), (numpy.asfortranarray(a), b, c),
        (x.transpose(1, 2, 0), y.transpose(1, 2, 0), w.transpose(2, 1, 0)),
        (w.transpose(2, 1, 0), y.transpose(1, 2, 0), z.transpose(1, 2, 0)),
    ]
    for operands in cases:
        expected = blend(*operands)
        got = blend(*(lazy.asarray(operand) for operand in operands)).gather()
        assert laid_the_same(expected, got)
    assert calls() == 0 and fuse.STATS.declined == len(cases)


def test_an_operand_the_same_along_a_dimension_ends_a_walk_out_of_order():
    """A row or a column beside arrays out of order would leave the order of a result to the other operand of its
    operation: `row + column` is in C order whatever a third array is. Those are NumPy's; one element and a number
    decide nothing and are taken."""
    a, b, c = arrays(3, (30, 40))
    (d,) = arrays(1, (40, 30))
    row, column, one = c.T[3], c.T[:, :1], c[:1, :1]
    declined = [(a.T, b.T, row), (a.T, b.T, c.T[:1]), (a.T, b.T, column), (a.T, row, column), (row, column, a.T)]
    for operands in declined:
        expected = blend(*operands)
        assert laid_the_same(expected, blend(*(lazy.asarray(operand) for operand in operands)).gather())
    assert calls() == 0
    expected = (d[:1] + d[:, :1]) * a.T - a.T
    got = ((lazy.asarray(d[:1]) + lazy.asarray(d[:, :1])) * lazy.asarray(a.T) - lazy.asarray(a.T)).gather()
    assert laid_the_same(expected, got) and expected.flags.c_contiguous
    taken = [(a.T, b.T, one), (a.T, b.T, numpy.float64(2.5)), (a.T, b.T, numpy.array(-0.0)), (a.T, 3.0, b.T)]
    fuse.STATS.reset()
    for operands in taken:
        expected = blend(*operands)
        got = blend(*(operand if type(operand) is float else lazy.asarray(operand) for operand in operands)).gather()
        assert laid_the_same(expected, got)
    assert calls() > 0 and fuse.STATS.declined == 0


@pytest.mark.parametrize("shape", ((1, 5, 6), (5, 1, 6), (5, 6, 1), (1, 1, 9), (4, 1, 1, 5)))
def test_a_dimension_of_length_one_out_of_order_is_left_to_numpy(shape: tuple[int, ...]):
    """NumPy gives a dimension of length one no stride when it sorts, and where it puts one in a result depends on
    which of its loops the operation took. The result's strides are NumPy's because the calls are."""
    a, b, c = arrays(3, shape)
    for order in itertools.permutations(range(len(shape))):
        operands = [operand.transpose(order) for operand in (a, b, c)]
        expected = blend(*operands)
        declined = fuse.STATS.declined
        got = blend(*(lazy.asarray(operand) for operand in operands)).gather()
        assert laid_the_same(expected, got), order
        lengths = [length for length in expected.shape if length != 1]
        strides = [stride for length, stride in zip(expected.shape, operands[0].strides) if length != 1]
        in_c_order = strides == sorted(strides, reverse=True)
        assert (fuse.STATS.declined == declined) == in_c_order or len(lengths) < 2, order


@pytest.mark.parametrize("shape", ((0, 5), (5, 0), (0, 3, 4), (1, 1), (1, 1, 1), (2, 1), (1, 2)))
def test_empty_and_one_element_arrays_out_of_order_are_numpys(shape: tuple[int, ...]):
    """Nothing to walk, or one element: whatever is done with them, the result is laid out as NumPy's."""
    a, b, c = arrays(3, shape)
    for order in itertools.permutations(range(len(shape))):
        operands = [operand.transpose(order) for operand in (a, b, c)]
        expected = blend(*operands)
        assert laid_the_same(expected, blend(*(lazy.asarray(operand) for operand in operands)).gather()), order


def test_dimensions_of_one_stride_stay_in_the_order_written():
    """Of two dimensions with one stride NumPy takes the order they are written in. Windows of an array have such
    strides: beside an array whose strides say the other order, the result is in C order and the calls are NumPy's."""
    (signal,) = arrays(1, (300,))
    windows = numpy.lib.stride_tricks.sliding_window_view(signal, 40)
    b, c = arrays(2, (40, 261))
    for operands in ((windows, windows, windows), (windows.T, windows.T, windows.T)):
        expected = blend(*operands)
        assert laid_the_same(expected, blend(*(lazy.asarray(operand) for operand in operands)).gather())
    assert calls() > 0 and fuse.STATS.declined == 0
    fuse.STATS.reset()
    for operands in ((windows, b.T, c.T), (b.T, windows, c.T), (b.T, c.T, windows)):
        expected = blend(*operands)
        assert laid_the_same(expected, blend(*(lazy.asarray(operand) for operand in operands)).gather())
        assert expected.flags.c_contiguous
    assert calls() == 0 and fuse.STATS.declined == 3


def test_a_warning_on_arrays_out_of_order_is_numpys():
    """A kernel that raised a reported exception on arrays out of order is dropped like any other."""
    huge = numpy.full((6, 40), 1e308).T
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        wanted = huge + 10.0 * huge
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = (lazy.asarray(huge) + 10.0 * lazy.asarray(huge)).gather()
    assert laid_the_same(wanted, got)
    assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
    assert fuse.STATS.flagged == 1 and calls() == 0
    with numpy.errstate(over="ignore"):
        pending = lazy.asarray(huge) + 10.0 * lazy.asarray(huge)
    assert laid_the_same(wanted, pending.gather()) and calls() == 1


def test_writes_into_an_array_out_of_order_are_made_where_it_lies():
    """`x += e`, `x[1:-1, 2:-2] = e` and `np.add(a, b, out=x)` on an array left out of order, with operands that lie
    as it does: each is a program that writes the array's own memory, and the array keeps its layout."""
    grid, other, third = (operand.T for operand in arrays(3, (30, 40)))
    u, expected = lazy.array(grid) * 1.0, numpy.array(grid) * 1.0
    assert not expected.flags.c_contiguous
    held, more = lazy.asarray(other), lazy.asarray(third)
    u += held * (more - u)
    expected += other * (third - expected)
    u[1:-1, 2:-2] = held[1:-1, 2:-2] * (more[2:, 2:-2] - u[:-2, 2:-2])
    expected[1:-1, 2:-2] = other[1:-1, 2:-2] * (third[2:, 2:-2] - expected[:-2, 2:-2])
    u[:, 3:9] -= held[:, 3:9] * u[:, 10:16]
    expected[:, 3:9] -= other[:, 3:9] * expected[:, 10:16]
    numpy.add(held, more, out=u)
    numpy.multiply(u, 0.5, out=u)
    numpy.add(other, third, out=expected)
    numpy.multiply(expected, 0.5, out=expected)
    u[:, :] = u * (held - u)
    expected[:, :] = expected * (other - expected)
    assert laid_the_same(expected, u.gather())
    assert fuse.STATS.declined == 0 and calls() == 6


def test_a_write_into_an_array_in_another_order_than_its_operands_is_numpys():
    """A C-ordered array written from transposed operands, and a transposed one from C-ordered operands."""
    a, b = arrays(2, (30, 40))
    c, d = arrays(2, (40, 30))
    for target, first, second in ((c, a.T, b.T), (a.T, c, d)):
        u, expected = lazy.array(target) * 1.0, numpy.array(target) * 1.0
        u += lazy.asarray(first) * (lazy.asarray(second) - 1.5)
        expected += first * (second - 1.5)
        u[2:, 1:] = lazy.asarray(first)[2:, 1:] * lazy.asarray(second)[:-2, :-1] + 1.0
        expected[2:, 1:] = first[2:, 1:] * second[:-2, :-1] + 1.0
        assert laid_the_same(expected, u.gather())


def test_the_driver_walks_the_order_of_the_array_it_fills():
    """`_fused.program` and `_fused.elementwise` take the order of `out`, and decline an operand that lies otherwise."""
    module = fuse._fused
    add = fuse.LIBRARY["add(V0,V1)"].index
    steps = ((add, -1, 0, 1),)
    a, b = arrays(2, (20, 30, 2))
    ta, tb = a.transpose(1, 2, 0), b.transpose(1, 2, 0)
    for call in (lambda operands, out: module.program(steps, 2, operands, out, fuse.BLOCK_ELEMENTS),
                 lambda operands, out: module.elementwise(add, operands, out)):
        out = numpy.empty_like(ta)
        assert out.strides == ta.strides and call((ta, tb), out) == 0 and same(ta + tb, out)
        assert call((ta, tb), numpy.empty(ta.shape)) == module.DECLINED
        assert call((ta, numpy.ascontiguousarray(tb)), numpy.empty_like(ta)) == module.DECLINED
        assert call((ta, tb[:, :, ::-1]), numpy.empty_like(ta)) == module.DECLINED
        whole = numpy.array(ta)
        assert call((whole, tb), whole) == 0 and same(ta + tb, whole)


# The shortest row the module gathers: `SHORTEST_RUN` of `_fused.c`.
SHORTEST_GATHERED = 32
# Shapes whose rows are shorter than a kernel is called for, and one whose rows are long, with what is cut off them.
SHORT_ROWS = (((7, 9, 26), 1), ((3, 40, 12), 2), ((50, 5), 1), ((6, 4, 5, 16), 3), ((4, 300), 2))


@pytest.mark.parametrize("shape, cut", SHORT_ROWS)
def test_rows_at_one_pitch_are_walked_straight_through(shape: tuple[int, ...], cut: int):
    """Slices that cut the innermost dimension: every array has the same elements between its rows, and none is copied."""
    a, b, c = arrays(3, shape)
    profile = arrays(1, (shape[-1],))[0]
    inner = (slice(1, -1),) * (len(shape) - 1)

    def program(np: Any) -> Any:
        """Stencil-like expressions on slices of three grids and a profile along the innermost dimension."""
        x, y, z, depth = np.asarray(a), np.asarray(b), np.asarray(c), np.asarray(profile)
        left, right = inner + (slice(None, -cut),), inner + (slice(cut, None),)
        first = (x[left] - y[right]) * z[left] + 0.25 * x[right]
        second = (x[left] + depth[:-cut]) * (y[left] - depth[cut:]) - z[right]
        return first, second

    expected = program(numpy)
    got = program(lazy)
    for theirs, ours in zip(expected, got):
        value = ours.gather()
        assert same(theirs, value) and value.flags.c_contiguous
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes >= 6


@pytest.mark.parametrize("shape, cut", SHORT_ROWS)
def test_arrays_at_more_than_one_pitch_are_gathered(shape: tuple[int, ...], cut: int):
    """A slice of a grid beside an array computed from one, a column that steps, and a result stored into a slice."""
    a, b, c = arrays(3, shape)

    def program(np: Any) -> Any:
        """Expressions whose operands lie at the grid's pitch, at their own, and stepping over elements."""
        x, y, z = np.asarray(a), np.asarray(b), np.asarray(c)
        left, right = (Ellipsis, slice(None, -cut)), (Ellipsis, slice(cut, None))
        made = x[left] * y[right] + 0.5 * z[left]  # An array of its own, one row after the other.
        mixed = (made - x[right]) * (y[left] + made) - 0.125 * z[right]
        stepped = (x[..., ::2] - y[..., ::2]) * z[..., ::2] + x[..., ::2]
        into = np.zeros(shape)
        into[left] = (made + y[left]) * (z[right] - 2.0 * x[left])
        into[right] += made * 0.5 - into[left] * y[right]
        return made, mixed, stepped, into

    expected = program(numpy)
    got = program(lazy)
    for theirs, ours in zip(expected, got):
        assert same(theirs, ours.gather())
    # Rows of a few elements at more than one pitch are left to NumPy; longer ones are gathered.
    assert fuse.STATS.fused_nodes >= (8 if shape[-1] - cut >= SHORTEST_GATHERED else 0)


# The shortest row a program of several steps is run on by itself: `SHORTEST_ROW` of `_fused.c`.
SHORTEST_ROW = 16


@pytest.mark.parametrize("length", (4, 15, 16, 25, 31, 40))
def test_short_rows_at_two_pitches_are_a_program_each_from_sixteen_elements(length: int):
    """Slices of grids beside arrays of their own: no pitch to walk at, and nothing a kernel cannot read in place."""
    grid_a, grid_c = arrays(2, (6, 5, length + 1))
    b, d = arrays(2, (6, 5, length))
    x, z = lazy.asarray(grid_a), lazy.asarray(grid_c)
    got = (x[..., :-1] + lazy.asarray(b)) * z[..., :-1] - lazy.asarray(d)
    assert same((grid_a[..., :-1] + b) * grid_c[..., :-1] - d, got.gather())
    assert fuse.STATS.declined == (0 if length >= SHORTEST_ROW else 1)
    assert sum(fuse.STATS.calls.values()) == (2 if length >= SHORTEST_ROW else 0)


# How many times their length rows of fewer than `SHORTEST_ROW` elements may lie apart and be walked straight
# through: `MOST_SPREAD` of `_fused.c`.
MOST_SPREAD = 8


@pytest.mark.parametrize("width, pitch", ((1, 3), (2, 4), (2, 16), (2, 17), (6, 10), (15, 120), (15, 121), (16, 40), (30, 39)))
def test_short_rows_with_much_between_them_are_walked_or_left_to_numpy(width: int, pitch: int):
    """Columns of two tables: rows of a few elements are walked through up to eight times their length, longer rows
    are a program each, and rows of a few elements farther apart than that are NumPy's."""
    a, b = arrays(2, (70, pitch))
    x, y = lazy.asarray(a), lazy.asarray(b)
    got = (x[:, :width] - y[:, -width:]) * x[:, -width:] + 0.5 * y[:, :width]
    assert same((a[:, :width] - b[:, -width:]) * a[:, -width:] + 0.5 * b[:, :width], got.gather())
    made = width >= SHORTEST_ROW or pitch <= width * MOST_SPREAD
    if width > 1:  # A row of one element is a number to the planner, not an array.
        assert fuse.STATS.declined == (0 if made else 1) and (fuse.STATS.fused_nodes > 0) == made


@pytest.mark.parametrize("width", (2, 4, 8, 15, 16))
def test_one_operation_is_a_kernels_where_numpy_would_make_it_a_short_row_at_a_time(width: int):
    """`table - row`, a value for each row, a slice with elements between its rows and rows at two pitches are worth
    a kernel by themselves; two arrays in one run are not, nor anything but arithmetic on rows longer than eight."""
    table, other = arrays(2, (500, width))
    wide = arrays(1, (500, 2 * width))[0]
    row, column = arrays(1, (width,))[0], arrays(1, (500,))[0]
    t, o, w, r, c = (lazy.asarray(each) for each in (table, other, wide, row, column))
    short, slight = width < fuse.SHORT_ROW, width <= fuse.SLIGHT_ROW
    cases = (
        (lambda: t - r, table - row, short),
        (lambda: r * t, row * table, short),
        (lambda: w[:, width:] * 0.5, wide[:, width:] * 0.5, short),
        (lambda: 0.5 / w[:, width:], 0.5 / wide[:, width:], short),
        (lambda: w[:, :width] - w[:, width:], wide[:, :width] - wide[:, width:], short),
        (lambda: t * c[:, None], table * column[:, None], short),
        (lambda: c[:, None] - t, column[:, None] - table, short),
        (lambda: t / c[:, None], table / column[:, None], short),
        (lambda: w[:, :width] * o, wide[:, :width] * other, short),
        (lambda: o + w[:, width:], other + wide[:, width:], short),
        (lambda: lazy.abs(w[:, width:]), numpy.abs(wide[:, width:]), slight),
        (lambda: lazy.maximum(w[:, :width], w[:, width:]), numpy.maximum(wide[:, :width], wide[:, width:]), slight),
        (lambda: t * o, table * other, False),
    )
    for program, expected, by_kernel in cases:
        before = sum(fuse.STATS.calls.values())
        assert same(expected, program().gather())
        assert sum(fuse.STATS.calls.values()) - before == (1 if by_kernel else 0)


@pytest.mark.parametrize("shape", ((7, 5, 3), (4, 3, 6, 2), (9, 15), (3, 1, 4)))
def test_rows_of_one_operation_are_made_in_any_layout(shape: tuple[int, ...]):
    """The module's loop for one operation on short rows: arrays at any pitch, a value for each row, results in place
    and into parts, in two dimensions and more, with NumPy's bits."""
    width = shape[-1]
    wide_shape = shape[:-1] + (2 * width + 1,)
    a, b = arrays(2, wide_shape)
    values = arrays(1, shape[:-1] + (1,))[0]

    def program(np: Any) -> list:
        """One operation at a time on slices of two grids, into new arrays, in place and into a part of a third."""
        x, y, v = np.asarray(a.copy()), np.asarray(b.copy()), np.asarray(values)
        left, right = x[..., :width], y[..., width + 1:]
        made = [left + right, left - right, left * right, left / right, left * v, v - right, right / v, 2.5 - left, left / 0.5]
        into = np.zeros(wide_shape)
        into[..., 1:width + 1] = left * right
        x[..., :width] += right * 0.5
        y[..., width + 1:] -= v
        return made + [into, x, y]

    with numpy.errstate(all="ignore"):
        expected = program(numpy)
        got = program(lazy)
        for theirs, ours in zip(expected, got):
            assert same(theirs, ours.gather())


def test_enabling_fusion_installs_the_packages_kernels_and_disabling_takes_them_out():
    """`fuse.enable()` has `hotkernels.install()` in effect; an installation the program made itself is left alone."""
    hotkernels = pytest.importorskip("hotkernels")
    fuse.disable()
    hotkernels.uninstall()
    try:
        assert fuse.enable(install=False) and not hotkernels.report().installed
        fuse.disable()
        assert fuse.enable() and hotkernels.report().installed
        fuse.disable()
        assert not hotkernels.report().installed
        hotkernels.install()
        assert fuse.enable()
        fuse.disable()
        assert hotkernels.report().installed
    finally:
        hotkernels.uninstall()
        fuse.enable()


def test_an_operation_written_over_by_the_next_line_is_one_program_with_it():
    """`e = a - b; e /= s`: what the array held is an operation the program makes, so there is no memory of it yet."""
    a, b = arrays(2, (300, 40))
    x, y = lazy.asarray(a), lazy.asarray(b)
    error = (x - y + 3.0) * x - 3.0
    error /= 0.25
    expected = (a - b + 3.0) * a - 3.0
    expected /= 0.25
    assert same(expected, error.gather())
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes >= 4


@pytest.mark.parametrize("pitch", (2, 5, 40))
def test_a_program_of_one_kernel_on_rows_of_one_element_gives_numpys_values(pitch: int):
    """`x[:, :1]` of a table: no call is made for one element at a time."""
    a, b = arrays(2, (3000, pitch))
    x, y = lazy.asarray(a), lazy.asarray(b)
    got = x[:, :1] * y[:, -1:] + y[:, :1]
    assert same(a[:, :1] * b[:, -1:] + b[:, :1], got.gather())
    assert sum(fuse.STATS.calls.values()) <= 1


def test_what_lies_between_rows_is_never_written():
    """The steps walk through the elements between rows; the result's rows are copied, and nothing else is touched."""
    shape = (6, 8, 26)
    a, b = arrays(2, shape)
    canvas = numpy.full(shape, 7.0)

    def program(np: Any, into: Any) -> Any:
        """Store an expression on slices into the same slice of an array that holds something else."""
        x, y = np.asarray(a), np.asarray(b)
        left, right = (slice(1, -1), slice(1, -1), slice(None, -1)), (slice(1, -1), slice(1, -1), slice(1, None))
        into[left] = (x[left] - y[right]) * x[right] + 0.5 * y[left]
        return into

    expected = program(numpy, canvas.copy())
    got = program(lazy, lazy.asarray(canvas.copy()) + 0.0).gather()
    assert same(expected, got) and got[0, 0, 0] == 7.0 and got[1, 1, 25] == 7.0


def test_a_flag_raised_between_rows_drops_the_result_and_numpy_computes_it():
    """A division by an element between rows that is zero: the kernels' result is dropped, and the values are NumPy's."""
    shape = (5, 6, 26)
    a, b = arrays(2, shape)
    b = numpy.abs(b) + 1.0
    b[:, :, 25] = 0.0  # Never a divisor of a row below, and a divisor of what lies between rows.

    def program(np: Any) -> Any:
        """Divide slices that leave the last element of every row out."""
        x, y = np.asarray(a), np.asarray(b)
        left = (slice(None), slice(None), slice(None, -1))
        return (x[left] + 1.0) / y[left] - x[left]

    expected = program(numpy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = program(lazy).gather()
    assert same(expected, got)


def test_other_element_types_are_not_fused():
    """Float64 and float32 fuse independently; integers and mixed float64/float32 stay with NumPy's calls."""
    a, b = arrays(2, (500,))
    single, whole = a.astype(numpy.float32), numpy.arange(500)
    got_f32 = (lazy.asarray(single) + 0.5 * lazy.asarray(single)).gather()
    assert same(single + 0.5 * single, got_f32)
    assert calls() == 1
    cases = [
        (a + 2 * whole, lazy.asarray(a) + 2 * lazy.asarray(whole)),
        (a + numpy.float32(0.5) * b, lazy.asarray(a) + numpy.float32(0.5) * lazy.asarray(b)),
        (whole + 3 * whole, lazy.asarray(whole) + 3 * lazy.asarray(whole)),
    ]
    for expected, got in cases:
        assert same(expected, got.gather())
    assert calls() == 1


# Whole numbers and booleans as NumPy has them, of every integer type: small ones, the ends of each type, and
# values a float64 does not hold exactly, which NumPy's conversion rounds (2**53 + 1 down, 2**64 - 1 up to 2**64).
WHOLE_NUMBERS = (
    numpy.int64(3), numpy.int64(-3), numpy.int64(0), numpy.int64(2 ** 53 + 1), numpy.int64(-(2 ** 53) - 1),
    numpy.int64(2 ** 63 - 1), numpy.int64(-(2 ** 63)), numpy.int64(2 ** 62 + 2 ** 9 + 1),
    numpy.uint64(2 ** 64 - 1), numpy.uint64(2 ** 64 - 1025), numpy.uint64(2 ** 63 + 1025), numpy.uint64(2 ** 53 + 3),
    numpy.int8(-128), numpy.uint8(255), numpy.int16(-7), numpy.uint16(65535), numpy.int32(-(2 ** 31)),
    numpy.uint32(2 ** 32 - 1), numpy.longlong(2 ** 53 + 1), numpy.ulonglong(2 ** 64 - 1), numpy.intp(5),
    numpy.bool_(True), numpy.bool_(False),
)
# How many of the twenty-seven expressions of `with_a_number` have a node computed inside a kernel's program, at
# least, on either architecture. The others are those where the operation that reads the number is NumPy's call
# for a float as well: `np.maximum(a, k)` has the number second, and x86-64 has no kernel of one operation for
# that order; an `np.where` on `<=` is no shape of the library.
MOSTLY_INSIDE = 20
# The length from which that is asked. On a few elements a program of two kernels is given up, for a float as for
# a whole number.
LONG_ENOUGH = 64
# Those of them a float64 does not hold: the conversion gives another number.
INEXACT = tuple(value for value in WHOLE_NUMBERS if int(float(value)) != int(value))


def with_a_number(np: Any, a: Any, b: Any, c: Any, k: Any) -> dict[str, Any]:
    """Write expressions that read one number, in every place an operation of a kernel takes one.

    Args:
        np: The `numpy` module or the lazy stand-in.
        a, b, c: Three float64 arrays of one shape, `ndarray`s or lazy.
        k: The number: a NumPy scalar, an array without dimensions, or a Python number.

    Returns:
        A name -> the expression's result. Each operator the kernels have
        is there with the number on either side, with `np.maximum` and
        `np.minimum`, a comparison against it, and it as either value of
        an `np.where`.
    """
    return {
        "a * k + b": a * k + b,
        "k * a + b": k * a + b,
        "a + k * b": a + k * b,
        "a - k * b": a - k * b,
        "a - b * k": a - b * k,
        "k * (a + b)": k * (a + b),
        "a * (k + b)": a * (k + b),
        "(a + k) * b": (a + k) * b,
        "(a - k) + b": (a - k) + b,
        "(k - a) + b": (k - a) + b,
        "a / k + b": a / k + b,
        "k / a + b": k / a + b,
        "(a * b) / k": (a * b) / k,
        "k / (a * b)": k / (a * b),
        "maximum(k, a) + b": np.maximum(k, a) + b,
        "maximum(a, k) + b": np.maximum(a, k) + b,
        "minimum(k, a) + b": np.minimum(k, a) + b,
        "minimum(a, k) + b": np.minimum(a, k) + b,
        "maximum(k, maximum(a, minimum(k, b)))": np.maximum(k, np.maximum(a, np.minimum(k, b))),
        "where(a * (b - c) > k, k, a)": np.where(a * (b - c) > k, k, a),
        "where(a * (b - c) > 0, a, k)": np.where(a * (b - c) > 0, a, k),
        "where(a * b <= k, c, a)": np.where(a * b <= k, c, a),
        "sqrt(abs(k * a)) - b": np.sqrt(np.abs(k * a)) - b,
        "-(a * k) + b": -(a * k) + b,
        "k * a + k * b + k * c": k * a + k * b + k * c,
        "sum(a * k + b)": np.sum(a * k + b),
        "mean(a - k * b)": np.mean(a - k * b),
    }


def fused_with(a: numpy.ndarray, b: numpy.ndarray, c: numpy.ndarray, k: Any) -> tuple[dict[str, Any], dict[str, tuple]]:
    """Compute the expressions of `with_a_number` lazily, one at a time, and say what fusion did for each.

    Args:
        a, b, c: Three float64 arrays of one shape.
        k: The number.

    Returns:
        (name -> what `gather()` gave; name -> the kernel calls it took, by
        kernel, with how many nodes were computed inside a program and how
        many programs were given up).
    """
    values, did = {}, {}
    for name in with_a_number(numpy, a, b, c, 1.0):
        fuse.STATS.reset()
        values[name] = gathered(lambda: with_a_number(lazy, lazy.asarray(a), lazy.asarray(b), lazy.asarray(c), k)[name])
        did[name] = (dict(fuse.STATS.calls), fuse.STATS.fused_nodes, fuse.STATS.declined)
    return values, did


@pytest.mark.parametrize("length", (0, 1, 7, LONG_ENOUGH, 1000))
@pytest.mark.parametrize("k", WHOLE_NUMBERS, ids=lambda k: f"{type(k).__name__}({k})")
def test_a_whole_number_of_numpys_is_a_number_as_its_float_is(k: Any, length: int):
    """`np.int64(k)` beside float64 arrays gives NumPy's bits, by the kernels `float(k)` is computed by.

    NumPy converts the scalar to float64 once and runs the float64 loop, so
    the expression is the one written with `float(k)`. NumPy itself is held
    to that here, bit for bit; the layer's run with the whole number to its
    run with the float, bit for bit and kernel for kernel; and the layer to
    NumPy, bit for bit on ordinary values. On the special values, which
    hold `np.nan` beside what makes the processor's own NaN, it is held to
    NumPy but for which NaN of two a result is, as a float is.
    """
    for special in (False, True):
        a, b, c = arrays(3, (length,), special)
        with numpy.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The mean of no elements.
            expected = with_a_number(numpy, a, b, c, k)
            as_float = with_a_number(numpy, a, b, c, float(k))
            got, did = fused_with(a, b, c, k)
            got_as_float, did_as_float = fused_with(a, b, c, float(k))
        for name, wanted in expected.items():
            wanted, value = numpy.asarray(wanted), numpy.asarray(got[name])
            assert same(wanted, numpy.asarray(as_float[name])), name
            assert same(numpy.asarray(got_as_float[name]), value), name
            assert same_but_for_which_nan(wanted, value) if special else same(wanted, value), name
            assert did[name] == did_as_float[name], name
        if length:  # An array of no elements is NumPy's, whatever is written on it.
            assert did["a * k + b"] == ({"fuse_add_scaled_f64": 1}, 1, 0)
        if length >= LONG_ENOUGH:
            assert sum(1 for _, inside, _ in did.values() if inside) >= MOSTLY_INSIDE


def test_the_float_of_a_whole_number_is_the_float64_numpy_makes_of_it():
    """`float(k)`, which a kernel is handed, has the bits of NumPy's own conversion, at every power of two and beside it."""
    one = numpy.ones(1)
    whole = [kind(sign * (2 ** power + step))
             for kind, powers, signs in ((numpy.int64, range(63), (1, -1)), (numpy.uint64, range(64), (1,)),
                                         (numpy.int32, range(31), (1, -1)), (numpy.uint16, range(16), (1,)))
             for power in powers for sign in signs for step in (-1, 0, 1)
             if numpy.iinfo(kind).min <= sign * (2 ** power + step) <= numpy.iinfo(kind).max]
    rng = numpy.random.default_rng(SEED)
    whole += list(rng.integers(-(2 ** 63), 2 ** 63 - 1, 500, dtype=numpy.int64))
    whole += list(rng.integers(0, 2 ** 64 - 1, 500, dtype=numpy.uint64, endpoint=True))
    whole += [numpy.bool_(True), numpy.bool_(False), numpy.int64(-(2 ** 63)), numpy.uint64(2 ** 64 - 1)]
    assert len(whole) > 1500
    for k in whole:
        handed = numpy.float64(float(k))
        assert same(one * k, one * handed) and (one * k)[0].tobytes() == handed.tobytes(), k
        assert float(numpy.asarray(k)) == float(k) and same(numpy.asarray(k).astype(numpy.float64), numpy.asarray(handed)), k


@pytest.mark.parametrize("k", INEXACT, ids=lambda k: f"{type(k).__name__}({k})")
def test_a_whole_number_a_float64_does_not_hold_is_rounded_as_numpy_rounds_it(k: Any):
    """`a * np.int64(2**53 + 1) + b` is one kernel call with NumPy's bits: the conversion that rounds is NumPy's own."""
    a, b = arrays(2, (1000,))
    # Values near the number, where another rounding of it would show: a quotient of 1.0 and a difference of 0.0.
    near = float(k)
    around = [near, numpy.nextafter(near, numpy.inf), numpy.nextafter(near, -numpy.inf)]
    a[:6] = [*around, 1.0, -1.0, 0.5]
    # And products at the number and either side of it, for the comparisons against it: `2.0 * (b - a)`, and
    # `b * (b - a)`, which is the shape of a kernel with a mask.
    a[6:9], b[6:9] = 0.0, [value / 2.0 for value in around]
    a[9:12], b[9:12] = [-value for value in around], 1.0
    assert int(near) != int(k)
    held, other = lazy.asarray(a), lazy.asarray(b)
    with numpy.errstate(all="ignore"):
        cases = [
            (a * k + b, lambda: held * k + other, {"fuse_add_scaled_f64": 1}),
            (b - a / k, lambda: other - held / k, {"fuse_div_v_s_f64": 1, "fuse_sub_v_v_f64": 1}),
            (k / a + b, lambda: k / held + other, {"fuse_div_s_v_f64": 1, "fuse_add_v_v_f64": 1}),
            ((a - k) * b, lambda: (held - k) * other, {"fuse_sub_v_s_f64": 1, "fuse_mul_v_v_f64": 1}),
            ((k - a) + b, lambda: (k - held) + other, {"fuse_sub_s_v_f64": 1, "fuse_add_v_v_f64": 1}),
            (numpy.where(2.0 * (b - a) > k, k, a), lambda: lazy.where(2.0 * (other - held) > k, k, held), None),
            (numpy.where(b * (b - a) > k, k, a), lambda: lazy.where(other * (other - held) > k, k, held),
             {"fuse_flux_limit_f64": 1}),
        ]
        # Each comparison is false at the number and true just above it.
        assert len(numpy.unique(2.0 * (b - a)[6:9] > k)) == 2 and len(numpy.unique((b * (b - a))[9:12] > k)) == 2
        for expected, write, kernels in cases:
            fuse.STATS.reset()
            assert same(expected, gathered(write)), kernels
            assert kernels is None or fuse.STATS.calls == kernels
            assert fuse.STATS.fused_nodes >= 1 and fuse.STATS.declined == 0


def test_one_whole_number_in_an_array_without_dimensions_is_a_number():
    """`np.asarray(7)`, an element of a lazy table and a count still pending are numbers; each line is one kernel call."""
    a, b = arrays(2, (1000,), special=True)
    table = numpy.arange(12).reshape(3, 4) - 5
    counts = numpy.arange(1000)
    held, other = lazy.asarray(a), lazy.asarray(b)
    with numpy.errstate(all="ignore"):
        cases = [
            (numpy.asarray(7) * a + b, lambda: numpy.asarray(7) * held + other),
            (a * numpy.asarray(-7, dtype=numpy.int8) + b, lambda: held * numpy.asarray(-7, dtype=numpy.int8) + other),
            (a * numpy.asarray(7, dtype=">i4") + b, lambda: held * numpy.asarray(7, dtype=">i4") + other),
            (a * numpy.asarray(2 ** 64 - 1025, dtype=numpy.uint64) + b,
             lambda: held * numpy.asarray(2 ** 64 - 1025, dtype=numpy.uint64) + other),
            (a * numpy.asarray(True) + b, lambda: held * numpy.asarray(True) + other),
            (table[1, 2] * a + b, lambda: lazy.asarray(table)[1, 2] * held + other),
            (a * table[0, 0] + b, lambda: held * lazy.asarray(table)[0, 0] + other),
            (counts.sum() * a + b, lambda: lazy.asarray(counts).sum() * held + other),
            (a * (counts > 5).any() + b, lambda: held * (lazy.asarray(counts) > 5).any() + other),
            (numpy.multiply(table[2, 3], a) + b, lambda: lazy.multiply(lazy.asarray(table)[2, 3], held) + other),
        ]
        for place, (expected, write) in enumerate(cases):
            fuse.STATS.reset()
            assert same(expected, gathered(write)), place
            assert fuse.STATS.calls == {"fuse_add_scaled_f64": 1} and fuse.STATS.fused_nodes == 1, place


def test_a_square_by_a_whole_number_of_numpys_is_one_multiplication():
    """`x ** np.int64(2)` is `np.power`'s loop handed 2.0, which multiplies: the kernels' square, with `x * x`'s bits."""
    a, b = arrays(2, (1000,), special=True)
    held, other = lazy.asarray(a), lazy.asarray(b)
    with numpy.errstate(all="ignore"):
        for two in (numpy.int64(2), numpy.uint8(2), numpy.int32(2), numpy.longlong(2)):
            fuse.STATS.reset()
            assert same(a * a, a ** two) and same(a * a, numpy.power(a, two))
            assert same(a ** two + b, gathered(lambda: held ** two + other))
            assert same(numpy.power(a, two) - b, gathered(lambda: lazy.power(held, two) - other))
            assert same(numpy.sum(a ** two), gathered(lambda: numpy.sum(held ** two)))
            with_two = dict(fuse.STATS.calls)
            fuse.STATS.reset()
            assert same(a ** 2 + b, gathered(lambda: held ** 2 + other))
            assert same(numpy.power(a, 2) - b, gathered(lambda: lazy.power(held, 2) - other))
            assert same(numpy.sum(a ** 2), gathered(lambda: numpy.sum(held ** 2)))
            assert with_two == fuse.STATS.calls and with_two["fuse_sum_squares_f64"] == 1 and with_two["fuse_sq_v_f64"] == 2
        # Another exponent is the mathematics library's, a boolean is the exponent 1, and a number raised to an
        # array is no square: NumPy's calls, and nothing inside a kernel but the addition's own.
        fuse.STATS.reset()
        for expected, write in [(a ** numpy.int64(3) + b, lambda: held ** numpy.int64(3) + other),
                                (a ** numpy.bool_(True) + b, lambda: held ** numpy.bool_(True) + other),
                                (numpy.int64(2) ** a + b, lambda: numpy.int64(2) ** held + other),
                                (a ** numpy.asarray(2) + b, lambda: held ** numpy.asarray(2) + other)]:
            assert same(expected, gathered(write))
        assert fuse.STATS.fused_nodes == 0 and "fuse_sq_v_f64" not in fuse.STATS.calls


def test_a_whole_number_is_no_number_where_numpys_result_is_not_the_float64_loops():
    """Whole numbers with a dimension, beside other element types, of other kinds and too large a Python integer
    are left to NumPy, with NumPy's types and bits."""
    a, b = arrays(2, (500,))
    single, whole = a.astype(numpy.float32), numpy.arange(500)
    held, other = lazy.asarray(a), lazy.asarray(b)
    cases = [
        # An array of whole numbers with a dimension, of one element or of many: NumPy converts it element by element.
        (a * numpy.asarray([3]) + b, lambda: held * numpy.asarray([3]) + other),
        (a * numpy.asarray([[3]]) + b, lambda: held * lazy.asarray(numpy.asarray([[3]])) + other),
        (a * whole + b, lambda: held * lazy.asarray(whole) + other),
        # float32 with an int64 gives float64, but the array is not a kernel's; integers stay integers.
        (single * numpy.int64(3) + single, lambda: lazy.asarray(single) * numpy.int64(3) + lazy.asarray(single)),
        (whole * numpy.int64(3) + whole, lambda: lazy.asarray(whole) * numpy.int64(3) + lazy.asarray(whole)),
        (whole / numpy.int64(3) + whole, lambda: lazy.asarray(whole) / numpy.int64(3) + lazy.asarray(whole)),
        # Scalars that are no whole number, and arrays without dimensions of their types: a float32, a complex
        # number, a span of time, which is an `np.signedinteger` by its class.
        (a * numpy.float32(0.1) + b, lambda: held * numpy.float32(0.1) + other),
        (a * numpy.asarray(0.1, dtype=numpy.float32) + b, lambda: held * numpy.asarray(0.1, dtype=numpy.float32) + other),
        (a * single[3] + b, lambda: held * lazy.asarray(single)[3] + other),
        (a * numpy.asarray(2j) + b, lambda: held * numpy.asarray(2j) + other),
        (a * numpy.asarray(numpy.timedelta64(3, "s")) * 2.0, lambda: held * numpy.asarray(numpy.timedelta64(3, "s")) * 2.0),
        (a * numpy.complex128(2j) + b, lambda: held * numpy.complex128(2j) + other),
        (a * numpy.timedelta64(3, "s") * 2.0, lambda: held * numpy.timedelta64(3, "s") * 2.0),
        # A Python integer beyond what a float64 holds exactly is not taken, as before.
        (a * (2 ** 53 + 1) + b, lambda: held * (2 ** 53 + 1) + other),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for place, (expected, write) in enumerate(cases):
            assert same(expected, gathered(write)), place
    assert calls() == 0 and fuse.STATS.fused_nodes == 0


def test_a_write_with_a_whole_number_of_numpys_is_fused_as_one_with_a_float():
    """`w *= np.int64(3)`, `u[1:-1] += np.int64(2) * u[:-2]` and `np.multiply(x, np.int64(5), out=x)` are kernels' work."""
    start, gradient = arrays(2, (1000,))
    w, expected = lazy.array(start), start.copy()
    for step in range(3):
        w -= numpy.int64(2 ** 53 + 1) * lazy.asarray(gradient)
        w *= numpy.uint8(3)
        w += numpy.bool_(True)
        w /= numpy.int16(-7)
        expected -= numpy.int64(2 ** 53 + 1) * gradient
        expected *= numpy.uint8(3)
        expected += numpy.bool_(True)
        expected /= numpy.int16(-7)
    assert same(expected, w.gather())
    assert fuse.STATS.whole_writes == 12 and fuse.STATS.fused_nodes == 14
    grid, other = arrays(2, (30, 40))
    u, wanted = lazy.array(grid), grid.copy()
    fuse.STATS.reset()
    u[1:-1] += numpy.int64(2) * u[:-2]
    wanted[1:-1] += numpy.int64(2) * wanted[:-2]
    u[1:-1, 1:-1] = lazy.asarray(other)[1:-1, 1:-1] + numpy.uint64(2 ** 64 - 1) * u[2:, 1:-1]
    wanted[1:-1, 1:-1] = other[1:-1, 1:-1] + numpy.uint64(2 ** 64 - 1) * wanted[2:, 1:-1]
    assert same(wanted, u.gather())
    assert fuse.STATS.calls == {"fuse_add_scaled_f64": 2}
    x = lazy.zeros(200)
    fuse.STATS.reset()
    numpy.add(lazy.asarray(start[:200]), lazy.asarray(gradient[:200]), out=x)
    numpy.multiply(x, numpy.int64(5), out=x)
    assert same((start[:200] + gradient[:200]) * numpy.int64(5), x.gather())
    assert fuse.STATS.calls == {"fuse_scaled_sum_f64": 1}


def test_the_limit_tool_counts_an_operation_on_a_whole_number_of_numpys_as_arithmetic():
    """`limit` puts `a * np.int64(3)` with the operations a kernel makes, and a whole-number array under other types."""
    (data,) = arrays(1, (100,))
    a, whole = lazy.asarray(data), lazy.asarray(numpy.arange(100))
    cases = [
        (a * numpy.int64(3), limit.ARITHMETIC), (numpy.uint8(2) / a, limit.ARITHMETIC),
        (a * numpy.bool_(True), limit.ARITHMETIC), (a - numpy.asarray(7), limit.ARITHMETIC),
        (a + whole.sum(), limit.ARITHMETIC), (a ** numpy.int64(2), limit.ARITHMETIC),
        (a ** numpy.int64(3), limit.LIBRARY), (a > numpy.int64(3), limit.MASKS),
        (a * whole, limit.OTHER_TYPES), (whole * numpy.int64(3), limit.OTHER_TYPES),
        (a * numpy.float32(0.5), limit.OTHER_TYPES), (a * numpy.asarray([3]), limit.OTHER_TYPES),
    ]
    for place, (written, wanted) in enumerate(cases):
        assert limit.classify(written._node) == wanted, place


def test_both_readers_take_a_whole_number_of_numpys_alike(lazy_core: str, monkeypatch: pytest.MonkeyPatch):
    """The core's reader and `_Finder` find the same expressions on every line that reads a whole number."""
    if lazy_core != "c":
        pytest.skip("one reader only without the C core")
    compared = _read_both_ways(monkeypatch)
    a, b, c = arrays(3, (64,), special=True)
    table = numpy.arange(12).reshape(3, 4) - 5
    held, other = lazy.asarray(a), lazy.asarray(b)
    with numpy.errstate(all="ignore"):
        for k in (numpy.int64(2 ** 53 + 1), numpy.uint64(2 ** 64 - 1), numpy.bool_(True), numpy.asarray(7),
                  numpy.float32(0.5), numpy.timedelta64(3, "s"), 2 ** 53 + 1, numpy.asarray([3])):
            for name in with_a_number(numpy, a, b, c, 1.0):
                try:
                    expected = numpy.asarray(with_a_number(numpy, a, b, c, k)[name])
                except TypeError:
                    continue  # A span of time is no operand of most of these, for NumPy and so for the layer.
                got = gathered(lambda: with_a_number(lazy, held, other, lazy.asarray(c), k)[name])
                assert same_but_for_which_nan(expected, numpy.asarray(got)), (k, name)
        for write in (lambda: lazy.asarray(table)[1, 2] * held + other, lambda: held ** numpy.int64(2) + other,
                      lambda: held ** numpy.int64(3) + other, lambda: lazy.asarray(numpy.arange(64)).sum() * held + other):
            gathered(write)
    assert sum(compared) > 100


# The conversions between degrees and radians, by the module of the caller's choice: name -> (function of the
# module, the constant NumPy's loop multiplies by).
CONVERSIONS = ("radians", "deg2rad", "degrees", "rad2deg")


def converted(np: Any, a: Any, b: Any, name: str) -> dict[str, Any]:
    """Write expressions around one conversion between degrees and radians, as pvlib's solar position does.

    Args:
        np: The `numpy` module or the lazy stand-in.
        a, b: Two float64 arrays of one shape.
        name: One of CONVERSIONS.

    Returns:
        Each expression by a name for it.
    """
    convert = getattr(np, name)
    return {
        "convert(a)": convert(a),
        "convert(a) + b": convert(a) + b,
        "b * convert(a)": b * convert(a),
        "3.5 * convert(a - b)": 3.5 * convert(a - b),
        "convert(convert(a))": convert(convert(a)),
        "convert(a) * convert(b) - 1": convert(a) * convert(b) - 1.0,
        "sum(convert(a) + b)": np.sum(convert(a) + b),
    }


def awkward(length: int) -> numpy.ndarray:
    """Draw float64 values of every class: random bit patterns, NaNs with payloads of both signs, the special values.

    Args:
        length: How many.

    Returns:
        The array. Its signalling NaNs make the processor report an invalid operation, as NumPy's loop does.
    """
    rng = numpy.random.default_rng(SEED + length)
    values = rng.integers(0, 2 ** 64, length, dtype=numpy.uint64).view(numpy.float64)
    special = numpy.array([*SPECIAL, 1e-320, -5e-324, 1.7e308, -1e306], dtype=numpy.float64)
    nans = numpy.array([0x7FF8000000000123, 0xFFF8DEAD00000000], dtype=numpy.uint64).view(numpy.float64)
    pool = numpy.concatenate([special, nans])
    places = rng.random(length) < 0.3
    values[places] = rng.choice(pool, int(places.sum()))
    return values


def test_numpys_conversions_between_degrees_and_radians_are_one_multiplication():
    """`np.radians(x)` has the bits of `x * (np.pi / 180)`, and `np.degrees(x)` of `x * (180 / np.pi)`, on every class.

    That is what lets a kernel make them: NumPy's loops multiply by a
    constant the compiler folded in double, and `fuse.SCALED` holds the same
    constant. Held on random bit patterns of every exponent, the special
    values, NaNs with payloads, every power of two and the numbers beside it.
    """
    powers = numpy.ldexp(1.0, numpy.arange(-1074, 1024))
    values = numpy.concatenate([awkward(200_000), powers, -powers, numpy.nextafter(powers, 0), numpy.nextafter(-powers, 0)])
    with numpy.errstate(all="ignore"):
        for name in CONVERSIONS:
            function = getattr(numpy, name)
            factor = fuse.SCALED[function]
            assert function(values).tobytes() == (values * factor).tobytes() == (factor * values).tobytes(), name
    assert fuse.RADIANS == numpy.radians(1.0) and fuse.DEGREES == numpy.degrees(1.0)


@pytest.mark.parametrize("length", (1, 7, LONG_ENOUGH, 1000))
@pytest.mark.parametrize("name", CONVERSIONS)
def test_a_conversion_between_degrees_and_radians_is_a_multiplication_of_an_expression(name: str, length: int):
    """`np.radians(a) + b` is one kernel call with NumPy's bits, and every expression around a conversion is fused."""
    a, b = awkward(length), arrays(1, (length,), special=True)[0]
    with numpy.errstate(all="ignore"):
        expected = converted(numpy, a, b, name)
        got, inside = {}, 0
        for written in expected:
            fuse.STATS.reset()
            got[written] = gathered(lambda: converted(lazy, lazy.asarray(a), lazy.asarray(b), name)[written])
            inside += fuse.STATS.fused_nodes
            if written == "convert(a) + b":
                assert fuse.STATS.calls == {"fuse_add_scaled_f64": 1}, name
    for written, wanted in expected.items():
        wanted, value = numpy.asarray(wanted), numpy.asarray(got[written])
        assert same_but_for_which_nan(wanted, value), written
        if written in ("convert(a)", "convert(convert(a))", "b * convert(a)"):
            assert same(wanted, value), written  # One kind of NaN in, one kind out: the bits, NaN's too.
    if length >= LONG_ENOUGH:
        assert inside >= 6


def test_a_conversion_that_overflows_warns_as_numpys_does():
    """`np.degrees` of a huge value is computed by NumPy's own calls, and its warning names `degrees` and the line."""
    huge = numpy.full(64, 1e307)
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        wanted = numpy.degrees(huge) + huge
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pending = lazy.degrees(lazy.asarray(huge)) + lazy.asarray(huge); line = pending._node.origin.lineno  # noqa: E702
        got = pending.gather()
    assert same(wanted, got)
    assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
    assert "degrees" in str(caught[0].message) and caught[0].lineno == line
    assert fuse.STATS.flagged == 1 and calls() == 0


def test_a_conversion_is_left_to_numpy_where_its_operand_is_no_kernels():
    """`np.radians` of float32 or whole numbers, and with two operands, is NumPy's, with its type and bits."""
    (a,) = arrays(1, (500,))
    single, whole = a.astype(numpy.float32), numpy.arange(500)
    cases = [
        (numpy.radians(single) + single, lambda: lazy.radians(lazy.asarray(single)) + lazy.asarray(single)),
        (numpy.degrees(whole) + a, lambda: lazy.degrees(lazy.asarray(whole)) + lazy.asarray(a)),
        (numpy.radians(whole) * 2.0, lambda: lazy.radians(lazy.asarray(whole)) * 2.0),
    ]
    for place, (expected, write) in enumerate(cases):
        assert same(expected, gathered(write)), place
    assert fuse.STATS.fused_nodes == 0


def test_the_limit_tool_counts_a_conversion_between_degrees_and_radians_as_arithmetic():
    """`limit` puts `np.radians(a)` with the operations a kernel makes, and `np.cos(a)` with the library's."""
    (data,) = arrays(1, (100,))
    a = lazy.asarray(data)
    for written in (lazy.radians(a), lazy.deg2rad(a), lazy.degrees(a), lazy.rad2deg(a)):
        assert limit.classify(written._node) == limit.ARITHMETIC
    assert limit.classify(lazy.cos(a)._node) == limit.LIBRARY


def test_both_readers_take_a_conversion_between_degrees_and_radians_alike(lazy_core: str, monkeypatch: pytest.MonkeyPatch):
    """The core's reader and `_Finder` find the same expressions around `np.radians` and `np.degrees`, nested too."""
    if lazy_core != "c":
        pytest.skip("one reader only without the C core")
    compared = _read_both_ways(monkeypatch)
    a, b = awkward(64), arrays(1, (64,), special=True)[0]
    with numpy.errstate(all="ignore"):
        for name in CONVERSIONS:
            for written in converted(numpy, a, b, name):
                gathered(lambda: converted(lazy, lazy.asarray(a), lazy.asarray(b), name)[written])
        held, other = lazy.asarray(a), lazy.asarray(b)
        gathered(lambda: lazy.radians(lazy.degrees(held) + lazy.radians(other)) * lazy.degrees(other - held))
        gathered(lambda: lazy.radians(lazy.asarray(numpy.arange(64))) + other)
    assert sum(compared) > 20


def test_an_array_read_twice_is_one_kernel_call():
    """`a + s * a` is served by the kernel of `a + s * b`, given the same array twice."""
    a, b = arrays(2, (300,))
    held, other = lazy.asarray(a), lazy.asarray(b)
    assert same(a + 0.25 * a, gathered(lambda: lazy.asarray(a) + 0.25 * lazy.asarray(a)))
    assert same(a - a * b, gathered(lambda: held - held * other))
    assert fuse.STATS.calls == {"fuse_add_scaled_f64": 1, "fuse_sub_product_f64": 1}


def test_operands_in_either_order_are_one_shape():
    """The operands of a sum or a product may be written either way round: it is the same kernel."""
    a, b, c = arrays(3, (300,))
    la, lb, lc = (lazy.asarray(operand) for operand in (a, b, c))
    for expected, got in [(a + b * 0.5, la + lb * 0.5), (0.5 * b + a, 0.5 * lb + la), (b * 0.5 + a, lb * 0.5 + la),
                          ((b - c) * a, (lb - lc) * la), (c * b + a, lc * lb + la)]:
        assert same(expected, got.gather())
    assert fuse.STATS.calls == {"fuse_add_scaled_f64": 3, "fuse_mul_difference_f64": 1, "fuse_add_product_f64": 1}


def test_a_long_expression_is_covered_by_several_kernels():
    """An expression larger than any shape of the library is computed by several kernel calls and NumPy's own."""
    a, b, c, d = arrays(4, (400,))
    la, lb, lc, ld = (lazy.asarray(operand) for operand in (a, b, c, d))
    expected = (a + b * c) * (d - a) + 0.5 * (b + numpy.sqrt(numpy.abs(c)) * d) / (a * a + 1.0)
    got = (la + lb * lc) * (ld - la) + 0.5 * (lb + numpy.sqrt(numpy.abs(lc)) * ld) / (la * la + 1.0)
    assert same(expected, got.gather())
    assert calls() >= 2 and fuse.STATS.fused_nodes >= 2


def test_a_long_expression_is_one_program_with_no_array_between_its_kernels():
    """Every operation of an arithmetic expression is a step of one program: all its nodes but the last are inside."""
    a, b, c, d = arrays(4, (5000,), special=True)
    with numpy.errstate(all="ignore"):
        expected = ((a + b * c) * (d - a) + 0.5 * (b + numpy.sqrt(numpy.abs(c)) * d) / (a * a + 1.0)) - numpy.maximum(a, 0.25) * b
        got = gathered(lambda: ((lazy.asarray(a) + lazy.asarray(b) * lazy.asarray(c)) * (lazy.asarray(d) - lazy.asarray(a))
                                + 0.5 * (lazy.asarray(b) + numpy.sqrt(numpy.abs(lazy.asarray(c))) * lazy.asarray(d))
                                / (lazy.asarray(a) * lazy.asarray(a) + 1.0)) - numpy.maximum(lazy.asarray(a), 0.25) * lazy.asarray(b))
    assert same(expected, got)
    # Sixteen operations, one group: fifteen nodes have no array of their own. On x86-64 `np.maximum(a, 0.25)` is
    # not a kernel's: its operands are taken only in the order written there, and the library has `max(S0,V0)`.
    inside = 15 if "max" in fuse.COMMUTATIVE else 14
    assert fuse.STATS.fused_nodes == inside and fuse.STATS.declined == 0 and calls() < 16


@pytest.mark.parametrize("length", (1, 7, 8, 9, 31, 32, 33, 1023, 1024, 1025, 4095, 4096, 4097, 9000))
def test_a_program_is_numpys_at_every_length_around_its_blocks(length: int):
    """A program's blocks, its last one and the elements left of it give NumPy's bits, also written in place."""
    a, b, c = arrays(3, (length,), special=True)
    with numpy.errstate(all="ignore"):
        expected = (a - 0.5 * b) / (c * c + 2.0) - a * (b + c)
        got = gathered(lambda: (lazy.asarray(a) - 0.5 * lazy.asarray(b)) / (lazy.asarray(c) * lazy.asarray(c) + 2.0)
                       - lazy.asarray(a) * (lazy.asarray(b) + lazy.asarray(c)))
        assert same(expected, got)
        # The same with its result written where the first operand is.
        w, there = lazy.array(a), a.copy()
        w += (lazy.asarray(b) - w) * lazy.asarray(c)
        w *= 0.75
        there += (b - there) * c
        there *= 0.75
        assert same(there, w.gather())
    # Runs of fewer than 32 elements are left to NumPy: a program there is mostly the cost of its calls.
    assert fuse.STATS.flagged == 0 and (length < 32 or fuse.STATS.declined == 0)


def test_an_array_that_repeats_along_outer_dimensions_does_not_end_a_run():
    """`grid * levels[None, None, :]` is walked in long runs, the levels read from a buffer that repeats them."""
    grid, other = arrays(2, (9, 11, 26))
    levels, rows = arrays(1, (26,))[0], arrays(1, (11, 26))[0]
    cases = [
        ((grid + other * levels[None, None, :]) * 0.5 - grid, lambda: (lazy.asarray(grid) + lazy.asarray(other) * lazy.asarray(levels)[None, None, :]) * 0.5 - lazy.asarray(grid)),
        ((grid * levels - rows) / (other * other + 1.0), lambda: (lazy.asarray(grid) * lazy.asarray(levels) - lazy.asarray(rows)) / (lazy.asarray(other) * lazy.asarray(other) + 1.0)),
        (levels * (rows + levels) - grid, lambda: lazy.asarray(levels) * (lazy.asarray(rows) + lazy.asarray(levels)) - lazy.asarray(grid)),
    ]
    for expected, write in cases:
        assert same(expected, gathered(write))
    # The sum of the third, `rows + levels`, has another shape than the result and is NumPy's own call.
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes == 3 + 4 + 1


def test_columns_of_a_grid_are_gathered_into_blocks():
    """An array that steps over elements is copied into a block for the kernels, and the result is NumPy's."""
    table, other = arrays(2, (5000, 4))
    out, expected = lazy.zeros((5000, 3)), numpy.zeros((5000, 3))
    out[:, 1] = (lazy.asarray(table)[:, 0] - 0.5 * lazy.asarray(table)[:, 3]) * lazy.asarray(other)[:, 2] + 1.5
    expected[:, 1] = (table[:, 0] - 0.5 * table[:, 3]) * other[:, 2] + 1.5
    assert same(expected, out.gather())
    column = gathered(lambda: ((lazy.asarray(table)[:, 1] * lazy.asarray(table)[:, 2] - lazy.asarray(other)[:, 0]) / 3.0 + 1.0) * 0.5)
    assert same(((table[:, 1] * table[:, 2] - other[:, 0]) / 3.0 + 1.0) * 0.5, column)
    assert fuse.STATS.declined == 0 and calls() >= 2
    # As many columns to copy as operations: the copies cost what the program saves, and NumPy's calls make it.
    both = gathered(lambda: (lazy.asarray(table)[:, 1] - lazy.asarray(table)[:, 2]) * lazy.asarray(other)[:, 0])
    assert same((table[:, 1] - table[:, 2]) * other[:, 0], both) and fuse.STATS.declined == 1


@pytest.mark.parametrize("shape", ((30, 14, 26, 3), (9, 40, 12, 2), (6, 5, 33, 4)))
def test_arrays_that_step_through_several_dimensions_are_gathered_once(shape: tuple[int, ...]):
    """A grid with a time level as its last axis: every third element, the same way through two or three dimensions,
    read twice by one expression, with a result stored into part of another grid."""
    a, b = arrays(2, shape)
    grid = shape[:-1]
    c, d = arrays(2, grid)

    def program(np: Any) -> Any:
        """A flux of thirteen operations on slices of two such grids, and the same into a part."""
        vel, var = np.asarray(a)[..., 1], np.asarray(b)[..., 0]
        cr, rj = np.asarray(c), np.asarray(d)
        here, there = (slice(1, -2), slice(2, -2)), (slice(2, -1), slice(2, -2))
        flux = 1.5 * vel[here] * (var[there] + var[here]) * 0.5 - np.abs(1.5 * vel[here]) * ((1.0 - cr[here]) + rj[there] * cr[here]) * rj[here] * 0.5
        into = np.zeros(grid)
        into[here] = vel[here] * (var[there] + var[here]) * 0.5 - np.abs(vel[here]) * ((1.0 - cr[here]) + rj[there] * cr[here]) * rj[here]
        return flux, into

    expected = program(numpy)
    got = program(lazy)
    for theirs, ours in zip(expected, got):
        assert same(theirs, ours.gather())
    rows = shape[1] - 4 if shape[2] < 32 else 1
    assert (fuse.STATS.declined == 0) == (rows * shape[2] >= 32)


@pytest.mark.parametrize("width", (2, 7, 16, 25, 31, 32, 40))
@pytest.mark.parametrize("special", (False, True))
def test_a_product_of_three_is_stored_into_short_rows_of_a_result_that_steps(width: int, special: bool):
    """`Ai[..., ip, kr] = taper * sx * mask[...]`: the result is every fourth element of an array with two more axes
    after its grid, in rows that end short of the next. Below 32 elements to a row the module makes the product by a
    loop of its own and stores each row at the result's step; the elements between are left as they were."""
    grid = (12, 9, width + 1)
    mask, deep = arrays(2, grid, special)
    taper, sx = arrays(2, (8, 5, width), special)

    def program(np: Any) -> Any:
        """Two such stores, and one of another expression, which no loop of the module's is written for."""
        Ai, Bi = np.ones(grid + (2, 2)), np.ones(grid + (2, 2))
        Ai[2:-2, 2:-2, :-1, 1, 0] = np.asarray(taper) * np.asarray(sx) * np.asarray(mask)[2:-2, 2:-2, :-1]
        Ai[2:-2, 2:-2, 1:, 0, 1] = np.asarray(deep)[1:-3, 3:-1, 1:] * np.asarray(sx) * np.asarray(mask)[2:-2, 2:-2, 1:]
        Bi[2:-2, 2:-2, :-1, 1, 1] = (np.asarray(taper) - np.asarray(deep)[1:-3, 3:-1, 1:]) / np.asarray(sx)
        return Ai, Bi

    with numpy.errstate(all="ignore"):
        expected = program(numpy)
        got = program(lazy)
        for theirs, ours in zip(expected, got):
            assert same(theirs, ours.gather())
    if not special and width < 32:
        assert fuse.STATS.calls.get("fuse_product3_f64") == 2


def test_a_recurrence_over_rows_is_written_into_the_array_a_row_at_a_time():
    """`y[i, :] = a * out[i, :] + b * y[i - 1, :] + c * y[i - 2, :]`: the program reads rows of the array it writes
    another row of. The rows read share no byte with the row written, so the write is made where the array is; a
    whole array copied for each row took 11.6 s on a filter of 1,500 rows where NumPy takes 37 ms. The two
    statements after the loop read bytes of the part they write, and those are made by way of a copy, as before."""
    image = arrays(1, (40, 64))[0]

    def program(np: Any) -> Any:
        """A large array made first, then each row of another from the two rows before it, and one from itself."""
        y = np.zeros_like(np.asarray(image)) + 1.0
        out = 0.5 * (y + np.asarray(image))
        y[0, :] = 0.25 * out[0, :]
        y[1, :] = 0.25 * out[1, :] + 0.5 * out[0, :] + 0.125 * y[0, :]
        for i in range(2, 40):
            y[i, :] = 0.25 * out[i, :] + 0.5 * out[i - 1, :] + 0.125 * y[i - 1, :] + 0.0625 * y[i - 2, :]
        y[5, :] = 2.0 * y[5, :] + y[4, :]
        y[7, 1:] = y[7, :-1] * 3.0 + out[7, 1:]
        return y

    expected = program(numpy)
    evaluate.WRITES.update(in_place=0, copied=0)
    assert same(expected, program(lazy).gather())
    assert evaluate.WRITES["copied"] == 2 and evaluate.WRITES["in_place"] >= 40


def test_the_driver_refuses_a_program_that_is_not_one():
    """`_fused.program` checks every step against its kernel and the places it names before it computes anything."""
    module = fuse._fused
    add = fuse.LIBRARY["add(V0,V1)"].index
    a, b, out = numpy.ones(64), numpy.ones(64), numpy.empty(64)
    assert module.program(((add, -1, 0, 1),), 2, (a, b), out, fuse.BLOCK_ELEMENTS) == 0 and (out == 2.0).all()
    for steps in (((add, 2, 0, 1),),                      # The last step has to write the result.
                  ((add, -1, 0, 1), (add, -1, 0, 1)),     # Only the last may.
                  ((add, -1, 0, 5),),                     # Reads a buffer nothing wrote.
                  ((add, 2, 0, 2), (add, -1, 0, 2)),      # Reads the buffer it writes.
                  ((add, -1, 0),),                        # Not the kernel's number of operands.
                  ((10 ** 6, -1, 0, 1),)):                # No such kernel.
        with pytest.raises(ValueError):
            module.program(steps, 2, (a, b), out, fuse.BLOCK_ELEMENTS)
    with pytest.raises(ValueError):
        module.program(((add, -1, 0, 1),), 2, (a, b), out, 100)   # A block is a multiple of eight.
    # A result that overlaps an operand, but is not the operand, is declined before anything is written.
    whole = numpy.arange(72.0)
    assert module.program(((add, -1, 0, 1),), 2, (whole[:64], b), whole[8:], fuse.BLOCK_ELEMENTS) == module.DECLINED
    assert (whole == numpy.arange(72.0)).all()
    # The operand itself is not: the result is written where it is.
    assert module.program(((add, -1, 0, 1),), 2, (whole[:67], numpy.ones(67)), whole[:67], fuse.BLOCK_ELEMENTS) == 0
    assert (whole[:67] == numpy.arange(67.0) + 1.0).all() and (whole[67:] == numpy.arange(67.0, 72.0)).all()


def test_an_expression_seen_before_is_planned_from_what_was_remembered(monkeypatch: pytest.MonkeyPatch):
    """The second expression of a shape is not covered with shapes again, and is computed as the first was."""
    a, b, c = arrays(3, (300,))
    fuse._RECIPES.clear()
    covered = []
    monkeypatch.setattr(fuse, "tile", lambda term, library, real=fuse.tile: (covered.append(1), real(term, library))[1])
    for turn in range(3):
        got = gathered(lambda: (lazy.asarray(a) - 0.5 * lazy.asarray(b)) * (lazy.asarray(c) + lazy.asarray(a)) / 3.0)
        assert same((a - 0.5 * b) * (c + a) / 3.0, got)
    assert len(covered) == 1 and len(fuse._RECIPES) == 1 and fuse.STATS.tiled == 3


def test_a_number_written_twice_is_not_remembered_as_one_for_an_expression_with_two():
    """One object at two places of an expression is one number of its program; a later expression may have two there.

    `2 * a + 2 * b` reads the interned `2` once. `3 * a + 2 * b` has the same
    shape, and is planned after it (the newest expression first): computed
    with the first one's program it was `2 * a + 2 * b`. The wave equation's
    first step was, beside a later step, until issue 311.
    """
    a, b = arrays(2, (300,))
    fuse._RECIPES.clear()
    first, second = lazy.asarray(a), lazy.asarray(b)
    three, two = 3 * first + 2 * second, 2 * first + 2 * second
    got = array.gather(three, two)
    assert same(3 * a + 2 * b, got[0]) and same(2 * a + 2 * b, got[1])


@pytest.mark.parametrize("shape", make_kernel.SHAPES)
def test_a_kernel_written_from_its_shape_is_called_for_it_and_gives_numpys_bits(shape: str):
    """The oracle of a written kernel, run on lazy arrays, is computed by that kernel alone; one operation is NumPy's."""
    name = make_kernel.name_of(shape)
    spec = load_spec(make_kernel.KERNELS / name)
    count = sum(1 for arg in spec.args if type(arg) is In)
    numbers = [arg.value for arg in spec.args if type(arg) is Scalar]
    for length in (5, 64, 1001):
        operands = arrays(count, (length,), special=True)
        with numpy.errstate(all="ignore"):
            expected = spec.oracle(*operands, *numbers)
            got = gathered(lambda: spec.oracle(*(lazy.asarray(operand) for operand in operands), *numbers))
        assert same(expected, got), length
    # One operation by itself is no expression except `frac` (`x % 1.0`). Anything larger is this kernel's, once a length.
    assert fuse.STATS.calls == ({name: 3} if shape == "frac(V0)" or shape.count("(") > 1 else {})


def test_the_kernels_in_the_repository_are_what_the_tool_writes(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    """Every written kernel's spec and reference are the tool's, and so is its assembly until its log has a second attempt.

    An x86-64 loop that was timed against the compiled C and not kept has a log and no `kernel.s`.
    """
    kept = make_kernel.KERNELS
    monkeypatch.setattr(make_kernel, "KERNELS", tmp_path)
    for shape in make_kernel.SHAPES:
        written = make_kernel.write(shape)
        theirs = kept / written.name
        for path in sorted(written.rglob("*")):
            if not path.is_file() or path.name == make_kernel.LOG_NAME:
                continue
            ours = kept / path.relative_to(tmp_path)
            if path.name == "kernel.s":
                log = (theirs / path.parent.name / make_kernel.LOG_NAME).read_text()
                if not ours.exists():
                    assert "- **Kept:** no" in log, path.parent.name
                    continue
                if "\n## 2." in log:
                    continue
            assert path.read_text() == ours.read_text(), path.name
    assert make_kernel.name_of("sub(V0,mul(S0,V1))") == "fuse_sub_v_mul_s_v_f64"
    with pytest.raises(make_kernel.CannotWrite):
        make_kernel.write("where(gt(V0,S0),V1,V2)")


def test_every_fused_kernel_with_scalars_draws_them_inside_its_domain():
    """Every fused spec with scalars defines `draw_scalars`, and any drawn NaN matches `DEFAULT_NAN` where `one_nan` applies."""
    with numpy.errstate(invalid="ignore"):
        default_nan_bits = numpy.float64(numpy.float64(numpy.inf) - numpy.float64(numpy.inf)).view(numpy.uint64)
    # Enough draws to hit `any_float`'s NaN special value with overwhelming probability (about 1 in 52 per draw).
    probe_draws = 256
    for path in sorted(make_kernel.KERNELS.glob("*/spec.py")):
        spec = load_spec(path.parent)
        scalars = [arg.name for arg in spec.args if type(arg) is Scalar]
        if not scalars:
            assert spec.draw_scalars is None, spec.name
            continue
        assert spec.draw_scalars is not None, spec.name
        uses_one_nan = any(arg.prepare is not None for arg in spec.ins)
        rng = numpy.random.default_rng(0)
        for _ in range(probe_draws):
            drawn = spec.draw_scalars(rng)
            assert set(drawn) == set(scalars), spec.name
            for value in drawn.values():
                if uses_one_nan and numpy.isnan(value):
                    assert numpy.float64(value).view(numpy.uint64) == default_nan_bits, spec.name


def test_an_intermediate_the_program_holds_is_computed_once():
    """An intermediate with a name of its own is not computed inside a kernel: its value is wanted again."""
    a, b, c = arrays(3, (200,))
    product = lazy.asarray(b) * lazy.asarray(c)
    total = lazy.asarray(a) + product
    assert same(a + b * c, total.gather())
    assert calls() == 0 and not product._node.pending
    assert same(b * c, product.gather())


def test_an_intermediate_read_by_a_later_computation_is_computed_once():
    """An intermediate that a node outside the computation reads is not computed inside a kernel either."""
    a, b, c = arrays(3, (200,))
    la, lb, lc = (lazy.asarray(operand) for operand in (a, b, c))
    product = lb * lc
    first, second = la + product, product - la
    del product
    assert same(a + b * c, first.gather())
    assert calls() == 0
    assert same(b * c - a, second.gather())


def test_a_warning_is_numpys_and_names_the_line_that_wrote_the_operation():
    """A kernel that raises a floating-point exception NumPy reports is dropped, and NumPy's calls report it."""
    huge = numpy.full(64, 1e308)
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        wanted = huge + 10.0 * huge
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pending = lazy.asarray(huge) + 10.0 * lazy.asarray(huge); line = pending._node.origin.lineno  # noqa: E702
        got = pending.gather()
    assert same(wanted, got)
    assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
    assert [warning.lineno for warning in caught] == [line] and caught[0].filename == __file__
    assert fuse.STATS.flagged == 1 and calls() == 0


def test_an_exception_that_is_ignored_does_not_stop_a_kernel():
    """Under `np.errstate(over="ignore")` NumPy reports nothing, so the kernel's result is kept."""
    huge = numpy.full(64, 1e308)
    with numpy.errstate(over="ignore"):
        wanted = huge + 10.0 * huge
        pending = lazy.asarray(huge) + 10.0 * lazy.asarray(huge)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert same(wanted, pending.gather())
    assert fuse.STATS.flagged == 0 and calls() == 1


def test_an_exception_that_is_raised_is_raised_as_numpy_raises_it():
    """Under `np.errstate(over="raise")` the error is NumPy's, with the note naming the line, and stays the node's."""
    huge = lazy.asarray(numpy.full(64, 1e308))
    with numpy.errstate(over="raise"):
        pending = huge + 10.0 * huge
    for _ in range(2):
        with pytest.raises(FloatingPointError, match="overflow encountered in multiply") as caught:
            pending.gather()
        assert "written at" in caught.value.__notes__[0]


def test_a_comparison_of_a_nan_is_left_to_numpy_and_does_not_warn():
    """A fused comparison raises the invalid flag for a NaN, which NumPy's does not report: NumPy's calls answer."""
    a, b, c = arrays(3, (100,))
    a[5] = numpy.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wanted = numpy.where(a * (b - c) > 0, 0, a)
        got = numpy.where(lazy.asarray(a) * (lazy.asarray(b) - lazy.asarray(c)) > 0, 0, lazy.asarray(a)).gather()
    assert same(wanted, got) and fuse.STATS.flagged == 1
    with numpy.errstate(invalid="ignore"):
        pending = numpy.where(lazy.asarray(a) * (lazy.asarray(b) - lazy.asarray(c)) > 0, 0, lazy.asarray(a))
    silenced = pending.gather()
    assert same(wanted, silenced) and fuse.STATS.calls == {"fuse_flux_limit_f64": 1}


def test_an_in_place_operator_on_a_whole_array_is_one_call():
    """`w -= s * g` on an array the layer made is one kernel call, and a loop of them is NumPy's, step for step."""
    start, gradient = arrays(2, (1000,))
    w, expected = lazy.array(start), start.copy()
    alias = w
    for step in range(5):
        w -= 0.1 * lazy.asarray(gradient)
        w += lazy.asarray(gradient) * lazy.asarray(start)
        w *= 1.5
        expected -= 0.1 * gradient
        expected += gradient * start
        expected *= 1.5
    assert alias is w and same(expected, w.gather())
    # The fifteen writes and the ten products they read are one expression: each write is read once, by the next.
    # So all but the last node are computed inside one group, with no array between them.
    assert fuse.STATS.whole_writes == 15 and fuse.STATS.fused_nodes == 24


def test_a_write_into_a_whole_array_keeps_what_was_read_before_it():
    """An operation written before a write reads what the array held then, fused or not."""
    start, step = arrays(2, (300,))
    w = lazy.array(start)
    before = w + 0.5 * w
    w -= 0.1 * lazy.asarray(step)
    after = w * (1 + w)
    assert same((start - 0.1 * step) * (1 + (start - 0.1 * step)), after.gather())
    assert same(start + 0.5 * start, before.gather())


def test_an_expression_assigned_to_part_of_an_array_is_computed_into_it():
    """`u[1:-1, 1:-1] = e` computes `e` straight into the part of the new array: by a kernel, or by NumPy's `out=`."""
    grid, other = arrays(2, (30, 40))
    u, expected = lazy.array(grid), grid.copy()
    held = lazy.asarray(other)
    u[1:-1, 1:-1] = held[1:-1, 1:-1] + 3.0 * u[2:, 1:-1]
    expected[1:-1, 1:-1] = other[1:-1, 1:-1] + 3.0 * expected[2:, 1:-1]
    u[1:-1, 1:-1] = held[1:-1, 1:-1] - u[:-2, 1:-1]
    expected[1:-1, 1:-1] = other[1:-1, 1:-1] - expected[:-2, 1:-1]
    u[:, :] = u * (held - u)
    expected[:, :] = expected * (other - expected)
    assert same(expected, u.gather())
    # The one subtraction of the second line is a program of one step, written into the part like the others.
    assert fuse.STATS.calls == {"fuse_add_scaled_f64": 1, "fuse_sub_v_v_f64": 1, "fuse_mul_difference_f64": 1}


def test_a_loop_of_fused_writes_into_parts_of_an_array_copies_nothing():
    """Each expression is computed straight into its part of the array: no copy of the array, turn after turn."""
    grid, other = arrays(2, (30, 40))
    u, expected = lazy.array(grid), grid.copy()
    evaluate.WRITES.update(in_place=0, copied=0)
    for _ in range(4):
        u[1:-1, 1:-1] = lazy.asarray(other)[1:-1, 1:-1] * 0.5 + lazy.asarray(other)[2:, 1:-1]
        u[0, :] = u[1, :]
        u[2:, 3:] = (lazy.asarray(other)[2:, 3:] - 1.5) * lazy.asarray(other)[:-2, :-3]
        expected[1:-1, 1:-1] = other[1:-1, 1:-1] * 0.5 + other[2:, 1:-1]
        expected[0, :] = expected[1, :]
        expected[2:, 3:] = (other[2:, 3:] - 1.5) * other[:-2, :-3]
    assert same(expected, u.gather())
    assert evaluate.WRITES == {"in_place": 12, "copied": 0} and fuse.STATS.declined == 0


def test_an_in_place_operator_on_part_of_an_array_reads_what_the_part_held():
    """`u[1:-1] += s * v` is one kernel call that reads the part of the old array and writes the part of the new."""
    grid, other = arrays(2, (30, 40))
    u, expected = lazy.array(grid), grid.copy()
    u[1:-1] += 2.0 * u[:-2]
    expected[1:-1] += 2.0 * expected[:-2]
    u[:, 3:9] -= lazy.asarray(other)[:, 3:9] * u[:, 10:16]
    expected[:, 3:9] -= other[:, 3:9] * expected[:, 10:16]
    assert same(expected, u.gather())
    assert fuse.STATS.calls == {"fuse_add_scaled_f64": 1, "fuse_sub_product_f64": 1}


def test_a_ufunc_with_out_is_the_ufuncs_one_call():
    """`np.add(a, b, out=x)` into an array the layer made is NumPy's one call, whatever `x` held."""
    a, b = arrays(2, (200,))
    x = lazy.zeros(200)
    numpy.add(lazy.asarray(a), lazy.asarray(b), out=x)
    numpy.multiply(x, 0.5, out=x)
    assert same((a + b) * 0.5, x.gather())
    assert fuse.STATS.calls == {"fuse_scaled_sum_f64": 1}


def test_a_write_made_at_once_leaves_nothing_pending():
    """A write into memory the program holds computes everything pending first, the nodes inside kernels included."""
    a, b = arrays(2, (100,))
    plain = a.copy()
    held = lazy.asarray(plain)
    scaled = held + 0.5 * lazy.asarray(b)
    product = held * lazy.asarray(b)
    total = product + 0.5 * held
    held[0] = 7.0
    assert graph.pending_count() == 0 and plain[0] == 7.0
    assert same(a + 0.5 * b, scaled.gather()) and same(a * b + 0.5 * a, total.gather()) and same(a * b, product.gather())


def test_a_recording_still_has_every_node():
    """A node computed inside a kernel is in the recorded graph, as computed."""
    a, b = arrays(2, (50,))
    with record_graphs() as recording:
        (lazy.asarray(a) + 0.5 * lazy.asarray(b)).gather()
    (recorded,) = recording.graphs
    assert sorted(node.name for node in recorded.nodes if node.category == "elementwise") == ["add", "multiply"]
    assert all(node.state == "computed" for node in recorded.nodes)
    assert calls() == 1


def test_a_strict_array_is_fused_and_still_refuses():
    """Fusion changes nothing about what a strict array gives without `gather()`."""
    strict = get_lazy(strict=True)
    a, b = arrays(2, (50,))
    pending = strict.asarray(a) + 0.5 * strict.asarray(b)
    with pytest.raises(TypeError):
        float(pending[0])
    assert same(a + 0.5 * b, pending.gather()) and calls() == 1


def test_nothing_planned_outlives_the_computation():
    """The nodes inside a kernel call are freed when it returns, without Python's collector of cycles having to run.

    Were a plan to keep them, the arrays they read would stay in memory
    until the collector's next run, and every result in between would be
    written to fresh memory where NumPy's own calls reuse what was just freed.
    """
    a, b, c = arrays(3, (500,))
    la, lb, lc = (lazy.asarray(operand) for operand in (a, b, c))
    gc.collect()
    gc.disable()
    try:
        value = gathered(lambda: (la + lb * lc) * (lc - la) + 0.5 * (lb + la))
        pending = graph.pending_count()
    finally:
        gc.enable()
    assert same((a + b * c) * (c - a) + 0.5 * (b + a), value) and pending == 0 and calls() >= 2


@pytest.mark.parametrize("shape", ((12, 9, 26, 3), (5, 40, 12, 2), (4, 7, 31, 3)))
def test_a_program_given_up_for_a_value_of_each_row_has_a_second_that_reads_it_as_an_array(shape: tuple[int, ...]):
    """Grids taken at one time level beside one value for each row: as numbers the values cannot be gathered with the
    grids, so the expression's second program runs, with NumPy's bits, and leaves no node behind it."""
    a, b = arrays(2, shape)
    grid = shape[:-1]
    c = arrays(1, grid)[0]
    per_row, per_plane = arrays(1, (grid[1], 1))[0], arrays(1, (grid[0], 1, 1))[0]

    def program(np: Any) -> Any:
        """A flux of many operations on two such grids, scaled by a value for each row and one for each plane."""
        vel, var = np.asarray(a)[..., 1], np.asarray(b)[..., 0]
        cr, dx, dy = np.asarray(c), np.asarray(per_row), np.asarray(per_plane)
        speed = np.abs(dy * vel * 0.5 / dx)
        flux = dy * vel * (var + cr) * 0.5 - np.abs(dy * vel) * ((1.0 - cr) + speed * cr) * (var - cr) * 0.5
        into = np.zeros(grid)
        into[1:-1] = (dy * vel * (var + cr) * 0.5 - np.abs(dy * vel) * ((1.0 - cr) + cr * cr) * (var - cr) / dx)[1:-1]
        return flux, into

    expected = program(numpy)
    gc.collect()
    gc.disable()
    try:
        got = [each.gather() for each in program(lazy)]
        pending = graph.pending_count()
    finally:
        gc.enable()
    for theirs, ours in zip(expected, got):
        assert same(theirs, ours)
    assert pending == 0 and fuse.STATS.fused_nodes >= 12
    # A few operations on as many arrays to copy are not worth the copies, as a second program or as a first.
    declined = fuse.STATS.declined
    few = gathered(lambda: (lazy.asarray(a)[..., 1] - lazy.asarray(b)[..., 0]) / lazy.asarray(per_row))
    assert same((a[..., 1] - b[..., 0]) / per_row, few) and fuse.STATS.declined > declined


def test_a_line_whose_kernel_was_flagged_is_left_to_numpy_afterwards():
    """A loop whose arithmetic overflows computes the expression twice on its first turn and once on every other."""
    huge = lazy.asarray(numpy.full(64, 1e308))
    wanted = numpy.full(64, numpy.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(4):
            pending = huge + 10.0 * huge
            assert same(wanted, pending.gather())
    assert fuse.STATS.flagged == 1 and calls() == 0


def test_few_elements_are_left_to_numpy_when_a_floor_is_set(monkeypatch: pytest.MonkeyPatch):
    """Expressions on arrays below `fuse.MIN_ELEMENTS` are not read at all."""
    monkeypatch.setattr(fuse, "MIN_ELEMENTS", 1000)
    small, large = arrays(1, (999,))[0], arrays(1, (1000,))[0]
    assert same(small + 0.5 * small, gathered(lambda: lazy.asarray(small) + 0.5 * lazy.asarray(small)))
    assert calls() == 0
    assert same(large + 0.5 * large, gathered(lambda: lazy.asarray(large) + 0.5 * lazy.asarray(large)))
    assert calls() == 1


def test_a_node_held_by_the_program_is_seen_by_its_references():
    """The count of references that says a node's value is wanted again is right for the two cases it separates."""
    a, b = arrays(2, (10,))
    kept = lazy.asarray(a) * 2.0
    for held, expected in ((True, 1), (False, 0)):
        root = kept + lazy.asarray(b) if held else (lazy.asarray(a) * 2.0) + lazy.asarray(b)
        todo = evaluate._needed([root._node])
        inner = {node.number for node in todo if node is not root._node}
        assert len(inner & fuse.held_among(todo, fuse.count_uses(todo))) == expected
        del todo


def _written(part: Any, seen: dict[int, int] | None = None) -> tuple:
    """Write a tree or DAG down with the number of the node at each term, and nothing that refers to a node."""
    if type(part) is fuse.Leaf:
        return (part.kind, part.place)
    if seen is None:
        seen = {}
    found = seen.get(id(part))
    if found is not None:
        return (None, found)
    seen[id(part)] = len(seen)
    return (part.op, part.node.number, *[_written(operand, seen) for operand in part.operands])


def _read_operand(operand: Any) -> tuple:
    """Write down one thing an expression reads, without referring to it."""
    if type(operand) is graph.Node:
        return ("node", operand.number)
    if type(operand) is fuse.ViewOf:
        return ("part", operand.old.number, len(operand.steps))
    if type(operand) is numpy.ndarray:
        return ("array", id(operand))
    return (type(operand).__name__, repr(operand))


def _described(expressions: list) -> list:
    """Write down everything `fuse.find` says of each expression, as values that keep no node alive."""
    described = []
    for expression in expressions:
        target = expression.target
        steps = None if target is None else [(step.name, repr(step.tail), step.shape, step.plain) for step in target.steps]
        described.append((expression.root.number, expression.result, expression.shape, _written(expression.term),
                          [_read_operand(operand) for operand in expression.operands],
                          None if target is None else target.old.number, steps, expression.shared))
    return described


# The programs whose computations both readers of expressions are run on: the ones with the most to read, of
# every kind an expression has (an array, a sum, a part written into, a mask).
READ_BOTH_WAYS = ("cavity_flow", "hdiff", "veros_eos", "veros_isoneutral", "veros_tke", "particle_filter", "regression",
                  "black_scholes", "pvlib_solar")


def _read_both_ways(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Have every computation's expressions read by `_Finder` and by the C core, and the two compared.

    Args:
        monkeypatch: The test's, which puts `fuse.find` back afterwards.

    Returns:
        A list that gains, for each computation read from now on, how many expressions both readers found.
    """
    find, reading = fuse.find, fuse._reading_core
    compared: list[int] = []

    def both(todo: list, fewest: int = 1, alone: bool = False, share: bool = False, in_one_run: bool = True,
             most_paths: int | None = None) -> tuple:
        """Read a computation's expressions in Python, then in C, and hand on the second after comparing them.

        What the first reading found is written down and dropped before the second: an expression refers to
        its nodes, and a node something refers to is one the reader does not compute past.
        """
        fuse._reading_core = lambda: None
        try:
            found, inside = find(todo, fewest, alone, share, in_one_run, most_paths)
        finally:
            fuse._reading_core = reading
        theirs = (_described(found), sorted(inside))
        del found, inside
        found, inside = find(todo, fewest, alone, share, in_one_run, most_paths)
        assert (_described(found), sorted(inside)) == theirs
        for expression in found:
            # What the core's reader writes down for planning is what planning works out from the tree.
            terms = list(fuse.terms_of(expression.term))
            assert expression.signature == fuse._signature(expression.term)
            assert [node.number for node in expression.nodes] == sorted(term.node.number for term in terms)
            assert {id(settings) for settings in expression.errstates} == {id(term.node.errstate) for term in terms}
        compared.append(len(found))
        return found, inside

    monkeypatch.setattr(fuse, "find", both)
    return compared


@pytest.mark.parametrize("name", READ_BOTH_WAYS)
def test_the_core_reads_the_expressions_python_reads(name: str, lazy_core: str, monkeypatch: pytest.MonkeyPatch):
    """With the C core `fuse.find` is the core's; on every computation of a program it finds what `_Finder` finds."""
    if lazy_core != "c":
        pytest.skip("one reader only without the C core")
    (program,) = corpus.by_name([name])
    if not program.available:
        pytest.skip(f"needs {', '.join(program.requires)}")
    compared = _read_both_ways(monkeypatch)
    inputs = program.make(corpus.SMALL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        array.gather(*_flat(program.run(lazy, inputs)))
    assert sum(compared) > 0


def _flat(result: Any) -> list:
    """List what a program returned, whatever tuples and lists it is in."""
    if isinstance(result, (tuple, list)):
        return [value for item in result for value in _flat(item)]
    return [result]


@pytest.mark.parametrize("depth", (fuse.MOST_DEPTH - 1, fuse.MOST_DEPTH, fuse.MOST_DEPTH + 1, 5 * fuse.MOST_DEPTH + 3))
def test_an_expression_too_deep_to_read_whole_is_read_in_pieces(depth: int):
    """A loop that adds to one array again and again writes one long chain: every operation is fused all the same."""
    def program(np: Any) -> Any:
        """Add to an array `depth` times, never asking for a value."""
        x = np.asarray(numpy.linspace(0.0, 1.0, 64))
        y = x
        for turn in range(depth):
            y = y + 0.5 if turn % 2 else y * 1.0625
        return y

    expected = program(numpy)
    result = program(lazy)
    got = result.gather()
    assert same(expected, got)
    # A piece is an operation and MOST_DEPTH more under it; a last piece of one operation is NumPy's call.
    pieces, left = divmod(depth, fuse.MOST_DEPTH + 1)
    assert fuse.STATS.expressions == pieces + (left > 1)
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes == depth - fuse.STATS.expressions - (left == 1)


# The machine names of x86-64, where the kernel that selects by a threshold is assembly whose comparison raises no flag.
X86_64_MACHINES = ("x86_64", "AMD64")
# The names `platform.machine()` gives ARM64: macOS says arm64 and Linux aarch64.
ARM64_MACHINES = ("arm64", "aarch64")
# The row lengths a value for each row is tried beside: every one up to a kernel's block of eight, the longest that is
# spread over its row, and the shortest that is a run of its own.
VALUED_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 15, 16)


def overlay(np: Any, colours: Any, intensity: Any) -> Any:
    """Matplotlib's overlay blend, `LightSource.blend_overlay`, as it is written there.

    Args:
        np: The `numpy` module or the lazy stand-in.
        colours: An array whose last axis is the colour channels.
        intensity: One value for each row of it: the same shape but for a last axis of length one.

    Returns:
        The blend.
    """
    low = 2 * intensity * colours
    high = 1 - 2 * (1 - intensity) * (1 - colours)
    return np.where(colours <= 0.5, low, high)


@pytest.mark.parametrize("special", (False, True))
@pytest.mark.parametrize("width", VALUED_WIDTHS)
def test_a_program_of_several_steps_runs_on_short_rows_with_a_value_for_each_row(width: int, special: bool):
    """Rows of a few elements beside one value for each row, the value on either side of every operator: NumPy's bits,
    and a program of kernels with the value spread over its row where the rows are shorter than sixteen."""
    table, other = arrays(2, (23, 19, width), special)
    values = arrays(1, (23, 19, 1), special)[0]
    t, o, v = (lazy.asarray(each) for each in (table, other, values))
    cases = (
        (lambda: 1 - v * (1 - t), lambda: 1 - values * (1 - table)),
        (lambda: (t - v) * o + t, lambda: (table - values) * other + table),
        (lambda: (v - t) * o + t, lambda: (values - table) * other + table),
        (lambda: (t / v - o) * t, lambda: (table / values - other) * table),
        (lambda: (v / t - o) * t, lambda: (values / table - other) * table),
        (lambda: (t + v) / o - v, lambda: (table + values) / other - values),
        (lambda: (v + t) / o - v, lambda: (values + table) / other - values),
        (lambda: lazy.sqrt(lazy.abs(t * v)) - o * v, lambda: numpy.sqrt(numpy.abs(table * values)) - other * values),
        (lambda: lazy.maximum(t * 0.5, v) - lazy.minimum(v, o * 2.0),
         lambda: numpy.maximum(table * 0.5, values) - numpy.minimum(values, other * 2.0)),
    )
    with numpy.errstate(all="ignore"):
        for program, expected in cases:
            assert same(expected(), gathered(program))
        fuse.STATS.reset()
        assert same(1 - values * (1 - table), gathered(cases[0][0]))
    if 1 < width < fuse.SHORT_ROW:
        assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes == 2
        assert fuse.STATS.calls == {"fuse_sub_s_v_f64": 2, "fuse_mul_v_v_f64": 1}


@pytest.mark.parametrize("width", (2, 3, 4, 8))
def test_a_value_for_each_row_is_spread_in_any_number_of_dimensions_and_blocks(width: int):
    """The value is another along one outer axis, along two or along three, and the rows are more than a block
    holds, a whole number of blocks and one row: each is NumPy's bits by a program."""
    block = fuse.BLOCK_ELEMENTS
    for shape, valued in (((3, 5, 7, width), (3, 5, 7, 1)), ((3, 5, 7, width), (1, 5, 7, 1)), ((3, 5, 7, width), (3, 1, 7, 1)),
                          ((2 * block // width + 3, width), (2 * block // width + 3, 1)), ((block // 8, 8 // width or 1, width),) * 2,
                          ((1, 9, width), (1, 9, 1)), ((5, 1, width), (5, 1, 1))):
        valued = valued[:-1] + (1,)
        table, values = arrays(1, shape)[0], arrays(1, valued)[0]
        fuse.STATS.reset()
        got = gathered(lambda: 1 - lazy.asarray(values) * (1 - lazy.asarray(table)))
        assert same(1 - values * (1 - table), got), (shape, valued)
        assert fuse.STATS.declined == 0, (shape, valued)


def test_a_value_for_each_row_that_is_no_float64_ends_the_expression():
    """Whole numbers for each row are no operand of a kernel: NumPy multiplies by them, and the rest is as before."""
    table = arrays(1, (40, 30, 4))[0]
    counts = numpy.random.default_rng(SEED).integers(-3, 4, (40, 30, 1))
    for values in (counts, counts.astype(numpy.int8), counts.astype(numpy.float32), counts > 0):
        got = gathered(lambda: 1 - 2 * (1 - lazy.asarray(values)) * (1 - lazy.asarray(table)))
        assert same(1 - 2 * (1 - values) * (1 - table), got)
        got = gathered(lambda: overlay(lazy, lazy.asarray(table), lazy.asarray(values)))
        assert same(overlay(numpy, table, values), got)


@pytest.mark.parametrize("width", (3, 4))
def test_a_program_on_short_rows_with_a_value_for_each_row_is_written_into_an_array(width: int):
    """Assigned to a whole array, to some of its rows, to itself and to the first channels of a wider one: NumPy's
    bits each time, the last by NumPy's calls, since rows of a few elements copied out cost what the program saves."""
    table = arrays(1, (30, 20, width))[0]
    values = arrays(1, (30, 20, 1))[0]
    wide = arrays(1, (30, 20, width + 1))[0]

    def program(np: Any, errstate: dict) -> list:
        """Write the blend's second half four ways, under an error state of the caller's.

        Args:
            np: The `numpy` module or the lazy stand-in.
            errstate: What `np.errstate` is given: with everything ignored a program writes where the array is.

        Returns:
            The four arrays written into.
        """
        t, v = np.asarray(table), np.asarray(values)
        whole, rows, own, channels = np.zeros(table.shape), np.zeros(table.shape), np.asarray(table.copy()), np.asarray(wide.copy())
        with numpy.errstate(**errstate):
            whole[:] = 1 - v * (1 - t)
            rows[3:-2] = 1 - v[3:-2] * (1 - t[3:-2])
            own[...] = 1 - v * (1 - own)
            channels[..., :width] = 1 - v * (1 - t)
        return [whole, rows, own, channels]

    for errstate in ({}, {"all": "ignore"}):
        expected = program(numpy, errstate)
        fuse.STATS.reset()
        got = [each.gather() for each in program(lazy, errstate)]
        for theirs, ours in zip(expected, got):
            assert same(theirs, ours)
        assert fuse.STATS.fused_nodes >= 6


@pytest.mark.parametrize("width", VALUED_WIDTHS)
def test_a_blend_of_colours_is_one_program_with_numpys_bits(width: int):
    """Matplotlib's overlay blend on rows of colour values with an intensity for each row: the comparison, the two
    sides and the selection are one program, with NumPy's bits for ordinary values and for special ones."""
    for special in (False, True):
        colours = arrays(1, (31, 17, width), special)[0]
        intensity = arrays(1, (31, 17, 1), special)[0]
        with numpy.errstate(all="ignore"):
            expected = overlay(numpy, colours, intensity)
            fuse.STATS.reset()
            got = gathered(lambda: overlay(lazy, lazy.asarray(colours), lazy.asarray(intensity)))
        assert same(expected, got)
        if 1 < width < fuse.SHORT_ROW:
            assert fuse.STATS.declined == 0 and fuse.STATS.calls.get("fuse_where_le_f64") == 1
            assert fuse.STATS.fused_nodes == 6  # Seven operations; the eighth, `2 * (1 - intensity)`, has another shape.


@pytest.mark.parametrize("threshold", (0.0, -0.0, 0.5, numpy.inf, -numpy.inf, numpy.nan))
def test_a_selection_by_a_threshold_takes_nans_and_signed_zeros_as_numpy_does(threshold: float):
    """A NaN is not below anything, a zero of either sign is at most a zero of either sign, and what is selected
    comes through with its bits, the sign of a zero and of a NaN included."""
    tested, low, high = arrays(3, (40, 9, 4), special=True)
    low[::2], high[1::3] = -low[::2], -high[1::3]  # NaNs and zeros of both signs among what is selected.
    with numpy.errstate(all="ignore"):
        expected = numpy.where(tested <= threshold, low * 1.0, high * 1.0)
        got = gathered(lambda: numpy.where(lazy.asarray(tested) <= threshold, lazy.asarray(low) * 1.0, lazy.asarray(high) * 1.0))
    assert same(expected, got) and fuse.STATS.calls.get("fuse_where_le_f64") == 1


def test_a_selection_by_a_threshold_of_data_with_a_nan_does_not_warn():
    """NumPy's comparison reports nothing for a NaN. Neither does the layer: by a kernel whose comparison raises no
    flag, on x86-64 and ARM64, and elsewhere at the least by NumPy's calls for a result that raised one."""
    colours = arrays(1, (50, 40, 4))[0]
    intensity = numpy.abs(arrays(1, (50, 40, 1))[0])
    colours[::7, ::3, 1] = numpy.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = overlay(numpy, colours, intensity)
        got = gathered(lambda: overlay(lazy, lazy.asarray(colours), lazy.asarray(intensity)))
    assert same(expected, got)
    if platform.machine() in X86_64_MACHINES + ARM64_MACHINES:
        assert fuse.STATS.flagged == 0 and fuse.STATS.calls.get("fuse_where_le_f64") == 1


def test_enabling_fusion_again_reads_nothing_off_the_library(monkeypatch: pytest.MonkeyPatch):
    """Which calls wait is worked out when the library is loaded. `enable` is called for every run of a program, and
    reading the comparisons off the library's names each time took 0.26 ms: a fifth of a program of 1.3 ms."""
    def read_again(library: Any) -> frozenset:
        """Stand where `comparisons_selected_by` stood, and fail the test if it is called."""
        raise AssertionError("the library was read again")

    monkeypatch.setattr(fuse, "comparisons_selected_by", read_again)
    fuse.disable()
    assert fuse.enable() and fuse._WAITS[1] == frozenset({numpy.less_equal}) and numpy.add in fuse._WAITS[0]
    array.at_once_below(0)  # As the fixture leaves it for the tests.


def test_a_comparison_a_kernel_selects_by_waits_for_its_selection():
    """With calls made at once, `x <= s` on a large float64 array waits, so that the `np.where` written on top of it
    is computed with it; a comparison no kernel selects by, one of two arrays, one written the other way round and
    one on another element type are made at once."""
    assert fuse.comparisons_selected_by(fuse.LIBRARY) == frozenset({numpy.less_equal})
    assert fuse.comparisons_selected_by(["where(gt(mul(V0,sub(V1,V2)),S0),S1,V3)", "add(V0,V1)"]) == frozenset()
    if not array.core_in_use():
        pytest.skip("calls are made at once by the C core only")
    assert fuse.enable(bitmasks=False)  # With bitmasks off, non-`<=` comparisons are made at once.
    values = arrays(1, (fuse.AT_ONCE_BELOW,))[0]
    whole = numpy.arange(fuse.AT_ONCE_BELOW)
    x, k = lazy.asarray(values), lazy.asarray(whole)
    waiting = graph.pending_count()
    made = [x > 0.5, x[:100] <= 0.5, k <= 5, x == 0.5, 0.5 <= x, x <= x]
    assert graph.pending_count() == waiting
    mask = x <= 0.5
    assert graph.pending_count() == waiting + 1
    # `0.5 >= x` is Python's other spelling of `x <= 0.5`, and the same call.
    also = [x <= numpy.float64(0.5), x <= 1, numpy.less_equal(x, 0.5), 0.5 >= x]
    assert graph.pending_count() == waiting + 5 and all(same(values <= 0.5 * (1 + (each is also[1])), each.gather()) for each in also)
    assert same(values <= 0.5, mask.gather()) and graph.pending_count() == waiting
    for ours, theirs in zip(made, (values > 0.5, values[:100] <= 0.5, whole <= 5, values == 0.5, 0.5 <= values,
                                   values <= values)):
        assert same(theirs, array.gather(ours)[0])
    # What a program does with a mask that waited is NumPy's: a selection of elements, a count, another mask, a write.
    assert same(values[values <= 0.5], x[x <= 0.5].gather())
    assert numpy.sum(x <= 0.5) == numpy.sum(values <= 0.5)
    assert same(~(values <= 0.5) | (values <= -1.0), (~(x <= 0.5) | (x <= -1.0)).gather())
    assert same(values <= values[::-1], (x <= x[::-1]).gather())
    written, theirs = lazy.asarray(values.copy()), values.copy()
    written[written <= 0.0] = 0.0
    theirs[theirs <= 0.0] = 0.0
    assert same(theirs, written.gather())
    fuse.STATS.reset()
    got = numpy.where(x <= 0.5, x * 2.0, x + 1.0).gather()
    assert same(numpy.where(values <= 0.5, values * 2.0, values + 1.0), got)
    assert fuse.STATS.calls == {"fuse_mul_s_v_f64": 1, "fuse_add_s_v_f64": 1, "fuse_where_le_f64": 1}


# The shapes of the rows a sum along the last axis is tried on, by the length of the last axis: from 2 to 7 it is
# `_fused.row_sums`, at 1, 8 and 9 NumPy's.
ROW_SUM_LENGTHS = tuple(range(1, 10))
ROW_SUM_OUTER = ((1,), (5,), (300,), (7, 40), (3, 4, 5))


def row_sums_made() -> int:
    """Return how many sums along short rows `_fused.row_sums` has made since the test began."""
    return fuse.STATS.calls.get(fuse.ROW_SUMS_OF_PRODUCTS, 0) + fuse.STATS.calls.get(fuse.ROW_SUMS, 0)


@pytest.mark.parametrize("width", ROW_SUM_LENGTHS)
@pytest.mark.parametrize("special", (False, True))
def test_a_sum_of_a_product_along_short_rows_is_numpys_at_every_length(width: int, special: bool):
    """`np.sum(a * b, axis=-1)` and the mean, by position, by keyword, as a tuple, with `keepdims`, give NumPy's bits
    and NumPy's layout; from two elements to seven by one pass with no array of products."""
    spellings = (
        lambda np, a, b: np.sum(a * b, -1),
        lambda np, a, b: np.sum(a * b, axis=a.ndim - 1),
        lambda np, a, b: (a * b).sum(axis=(-1,)),
        lambda np, a, b: np.sum(a * b, axis=-1, keepdims=True),
        lambda np, a, b: np.mean(a * b, -1),
        lambda np, a, b: (a * b).mean(axis=-1, keepdims=True),
    )
    for outer in ROW_SUM_OUTER:
        a, b = arrays(2, (*outer, width), special)
        for spelling in spellings:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expected = spelling(numpy, a, b)
                got = spelling(lazy, lazy.asarray(a), lazy.asarray(b)).gather()
            assert laid_the_same(expected, got), (outer, width)
    made = len(ROW_SUM_OUTER) * len(spellings) if fuse.SHORTEST_SUMMED_ROW <= width <= fuse.LONGEST_SUMMED_ROW else 0
    if not special:
        assert fuse.STATS.calls.get(fuse.ROW_SUMS_OF_PRODUCTS, 0) == made


@pytest.mark.parametrize("width", range(2, 8))
def test_a_sum_along_short_rows_of_an_array_adds_from_left_to_right_from_zero(width: int):
    """NumPy adds a short row from 0.0 and from left to right: a row of `-0.0` gives 0.0, `1 + 1e16 - 1e16` gives 0,
    infinities of both signs a NaN, and a NaN stays a NaN. A sum of an array computed before it, and of a square, is
    the same pass."""
    rows = [[-0.0] * width, [1.0, 1e16, -1e16, *[0.0] * (width - 3)][:width], [numpy.inf, -numpy.inf, *[1.0] * width][:width],
            [numpy.nan, *[-0.0] * width][:width], [*[-0.0] * (width - 1), numpy.nan], [5e-324] * width, [1e308] * width]
    x = numpy.array(rows * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for write in (lambda np, v: np.sum(v + 0.0, -1), lambda np, v: np.sum(v * v, -1), lambda np, v: np.sum(np.square(v), -1),
                      lambda np, v: np.mean(v - 1.0, axis=-1), lambda np, v: np.sum(v * 1.0, axis=-1)):
            with numpy.errstate(all="ignore"):
                expected = write(numpy, x)
                got = write(lazy, lazy.asarray(x)).gather()
            assert laid_the_same(expected, got)
    assert row_sums_made() == 5


def test_a_sum_along_short_rows_reads_parts_of_arrays_in_c_order():
    """The operands of the product may be slices that cut the rows apart, or step over rows: the result is NumPy's,
    in C order, by one pass."""
    a, b = arrays(2, (40, 50, 6))
    cases = (
        (lambda np, a, b: np.sum(a[:, :30, :2] * b[:, 10:40, 4:], -1)),
        (lambda np, a, b: np.sum(a[:39:3, :, 1:4] * b[1::3, :, :3], axis=2)),
        (lambda np, a, b: np.mean(a[:, ::2] * b[:, 1::2], axis=-1, keepdims=True)),
    )
    for write in cases:
        assert laid_the_same(write(numpy, a, b), write(lazy, lazy.asarray(a), lazy.asarray(b)).gather())
    assert fuse.STATS.calls.get(fuse.ROW_SUMS_OF_PRODUCTS, 0) == len(cases)


def test_a_sum_along_short_rows_of_arrays_out_of_order_is_left_to_numpy():
    """Where NumPy would lay out the product or the sum in another order than C order, or walks an axis backwards,
    the pass is not made: the results and their layout are NumPy's."""
    a, b = arrays(2, (3, 40, 30))
    cases = (
        lambda np, a, b: np.sum(a.transpose(1, 2, 0) * b.transpose(1, 2, 0), -1),
        lambda np, a, b: np.sum(a.transpose(2, 1, 0) * b.transpose(2, 1, 0), -1),
        lambda np, a, b: np.sum(a[:, ::-1].transpose(1, 2, 0) * b[:, ::-1].transpose(1, 2, 0), axis=-1),
        lambda np, a, b: np.sum(a.transpose(1, 2, 0) + b.transpose(1, 2, 0), axis=-1),
    )
    for write in cases:
        assert laid_the_same(write(numpy, a, b), write(lazy, lazy.asarray(a), lazy.asarray(b)).gather())
    assert row_sums_made() == 0


def test_what_a_sum_along_short_rows_does_not_take_is_numpys():
    """A sum along another axis, of rows of one or eight, of an expression the product is not, and `np.max` and
    `np.min` along rows, are NumPy's calls, with NumPy's bits."""
    a, b = arrays(2, (50, 4))
    (c,) = arrays(1, (50, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = (
            lambda np: np.sum(np.asarray(a) * np.asarray(b), axis=0),
            lambda np: np.sum(np.asarray(c) * np.asarray(c), axis=-1),
            lambda np: np.sum(np.asarray(a)[:, :1] * np.asarray(b)[:, :1], axis=-1),
            lambda np: np.max(np.asarray(a) * np.asarray(b), axis=-1),
            lambda np: np.min(np.asarray(a) + np.asarray(b), axis=-1),
            lambda np: np.sum(np.asarray(a) * np.asarray(b)),
        )
        for write in cases:
            assert laid_the_same(numpy.asarray(write(numpy)), numpy.asarray(write(lazy).gather()))
    assert row_sums_made() == 0


def test_a_product_the_program_holds_is_computed_and_then_summed():
    """A product that the program also holds is computed by its own call, and the sum adds its rows."""
    a, b = arrays(2, (60, 3))
    la, lb = lazy.asarray(a), lazy.asarray(b)
    product = la * lb
    total = numpy.sum(product, -1)
    assert same(numpy.sum(a * b, -1), total.gather()) and same(a * b, product.gather())
    assert fuse.STATS.calls == {fuse.ROW_SUMS: 1}


def test_an_exception_of_a_sum_along_short_rows_is_numpys():
    """An overflow in the products or in the sum drops the pass, and NumPy's calls warn on the line, or raise."""
    huge = numpy.full((70, 2), 1e200)
    near = numpy.full((70, 2), 1e308)
    for x, write in ((huge, lambda np, v: np.sum(v * v, -1)), (near, lambda np, v: np.sum(v * 1.0, -1))):
        fuse._flagged.clear()  # Both are written on one line, which the first would leave to NumPy.
        with warnings.catch_warnings(record=True) as expected:
            warnings.simplefilter("always")
            wanted = write(numpy, x)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = write(lazy, lazy.asarray(x)).gather()
        assert same(wanted, got)
        assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
    assert fuse.STATS.flagged == 2 and row_sums_made() == 0
    fuse._flagged.clear()
    with numpy.errstate(over="raise"):
        pending = numpy.sum(lazy.asarray(huge) * lazy.asarray(huge), -1)
    with pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
        pending.gather()
    with numpy.errstate(over="ignore"):
        wanted = numpy.sum(huge * huge, -1)
        pending = numpy.sum(lazy.asarray(huge) * lazy.asarray(huge), -1)
    assert same(wanted, pending.gather()) and row_sums_made() == 1


def test_the_noise_programs_dot_products_are_one_pass():
    """perlin-numpy's `np.sum(np.dstack((x, y)) * g, 2)`, with `g` a slice of a larger array, by one pass."""
    rng = numpy.random.default_rng(SEED)
    grid, gradients = rng.random((64, 64, 2)), rng.standard_normal((72, 72, 2))
    def ramps(np: Any, grid: Any, gradients: Any) -> Any:
        """Two of the four ramps of one octave."""
        n00 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1])) * gradients[:-8, :-8], 2)
        n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * gradients[8:, :-8], 2)
        return n00 * 0.25 + n10
    assert laid_the_same(ramps(numpy, grid, gradients), ramps(lazy, lazy.asarray(grid), lazy.asarray(gradients)).gather())
    assert fuse.STATS.calls.get(fuse.STACKED_ROW_SUMS, 0) == 2 and row_sums_made() == 0


# How many arrays are put side by side in the tests of a sum of a product with them: from 2 to 7 it is
# `_fused.stacked_row_sums`, at 1, 8 and 9 NumPy's.
STACKED_COUNTS = tuple(range(1, 10))
# The shapes of the arrays put side by side: one element, one row, one column, and more than a block of 4,096.
STACKED_SHAPES = ((1, 1), (1, 7), (5, 1), (30, 40), (70, 90))


def stacked_sums_made() -> int:
    """Return how many sums `_fused.stacked_row_sums` has made since the test began."""
    return fuse.STATS.calls.get(fuse.STACKED_ROW_SUMS, 0)


@pytest.mark.parametrize("count", STACKED_COUNTS)
@pytest.mark.parametrize("special", (False, True))
def test_a_sum_of_a_product_with_arrays_side_by_side_is_numpys_for_every_count(count: int, special: bool):
    """`np.sum(np.dstack((a, b, ...)) * g, 2)` and the mean, the stack on either side of the product, give NumPy's
    bits and NumPy's layout; for two arrays to seven by one pass over the arrays themselves."""
    spellings = (
        lambda np, columns, g: np.sum(np.dstack(columns) * g, 2),
        lambda np, columns, g: np.sum(g * np.dstack(columns), -1),
        lambda np, columns, g: (np.dstack(list(columns)) * g).sum(axis=(2,)),
        lambda np, columns, g: np.sum(np.dstack(columns) * g, axis=-1, keepdims=True),
        lambda np, columns, g: np.mean(g * np.dstack(columns), 2),
        lambda np, columns, g: (np.dstack(columns) * g).mean(axis=-1, keepdims=True),
    )
    for shape in STACKED_SHAPES:
        *columns, g = arrays(count, shape, special) + arrays(1, (*shape, count), special)
        for spelling in spellings:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expected = spelling(numpy, tuple(columns), g)
                got = spelling(lazy, tuple(lazy.asarray(column) for column in columns), lazy.asarray(g)).gather()
            assert laid_the_same(expected, got), (shape, count)
    made = len(STACKED_SHAPES) * len(spellings) if fuse.SHORTEST_SUMMED_ROW <= count <= fuse.LONGEST_SUMMED_ROW else 0
    if not special:
        assert stacked_sums_made() == made


def test_arrays_side_by_side_may_be_parts_of_arrays_results_and_plain_arrays():
    """The arrays put side by side may be columns of a larger array, slices that step, results of the same
    computation, the same array twice and `ndarray`s; the other side of the product a slice. One pass each."""
    a, b = arrays(2, (40, 50, 6))
    c, d = arrays(2, (40, 50))
    cases = (
        lambda np, a, b, c, d: np.sum(np.dstack((a[:, :, 0], a[:, :, 5])) * b[:, :, 2:4], 2),
        lambda np, a, b, c, d: np.sum(np.dstack((a[:, :, 0] - 1, a[:, :, 1], c * d)) * b[:, :, ::2], 2),
        lambda np, a, b, c, d: np.sum(np.dstack((c[::2, 1:49:3], d[1::2, :48:3])) * b[:20, :16, 4:], 2),
        lambda np, a, b, c, d: np.sum(b[:, :, :3] * np.dstack((c, c, numpy.asarray(d))), 2),
        lambda np, a, b, c, d: np.mean(np.dstack((c[:, :1], d[:, 49:])) * b[:, 7:8, 1:3], 2),
        lambda np, a, b, c, d: np.sum(np.dstack((c + d, c - d)) * (b[:, :, :2] + 1.0), 2),
    )
    for write in cases:
        expected = write(numpy, a, b, c, d)
        got = write(lazy, *(lazy.asarray(each) for each in (a, b, c, d))).gather()
        assert laid_the_same(expected, got)
    assert stacked_sums_made() == len(cases) and row_sums_made() == 0


def test_arrays_side_by_side_out_of_order_are_left_to_numpy():
    """Where an array put side by side, or the other side of the product, is not walked in C order, the pass is
    not made: the results and their layout are NumPy's."""
    a, b = arrays(2, (40, 30))
    (g,) = arrays(1, (40, 30, 2))
    (h,) = arrays(1, (30, 40, 2))
    cases = (
        lambda np, a, b, g, h: np.sum(np.dstack((a.T, b.T)) * h, 2),
        lambda np, a, b, g, h: np.sum(np.dstack((a[::-1], b)) * g, 2),
        lambda np, a, b, g, h: np.sum(np.dstack((a, b[:, ::-1])) * g, 2),
        lambda np, a, b, g, h: np.sum(np.dstack((a, b)) * h.transpose(1, 0, 2), 2),
        lambda np, a, b, g, h: np.sum(np.dstack((a, b)) * g[:, :, ::-1], 2),
    )
    for write in cases:
        expected = write(numpy, a, b, g, h)
        got = write(lazy, *(lazy.asarray(each) for each in (a, b, g, h))).gather()
        assert laid_the_same(expected, got)
    assert stacked_sums_made() == 0


def test_what_a_sum_of_arrays_side_by_side_does_not_take_is_numpys():
    """A stack the program holds, one read twice, a sum of the stack with no product, a square of it, a sum along
    another axis, `np.max`, and arrays that are not float64: NumPy's bits, and no pass over the arrays."""
    a, b = arrays(2, (30, 40))
    (g,) = arrays(1, (30, 40, 2))
    la, lb, lg = lazy.asarray(a), lazy.asarray(b), lazy.asarray(g)
    held = lazy.dstack((la, lb))
    total = lazy.sum(held * lg, 2)
    assert laid_the_same(numpy.sum(numpy.dstack((a, b)) * g, 2), total.gather()) and same(numpy.dstack((a, b)), held.gather())
    def twice(np: Any, a: Any, b: Any, g: Any) -> Any:
        """A stack two products read."""
        stack = np.dstack((a, b))
        return np.sum(stack * g, 2) + np.sum(stack * stack, 2)
    cases = (
        twice,
        lambda np, a, b, g: np.sum(np.dstack((a, b)), 2),
        lambda np, a, b, g: np.sum(np.dstack((a, b)) * g, 0),
        lambda np, a, b, g: np.sum(np.dstack((a, b)) * g),
        lambda np, a, b, g: np.max(np.dstack((a, b)) * g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a, b)) + g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a.astype(np.float32), b.astype(np.float32))) * g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a, b)) * 2.0, 2),
    )
    for write in cases:
        assert laid_the_same(numpy.asarray(write(numpy, a, b, g)), numpy.asarray(write(lazy, la, lb, lg).gather()))
    assert stacked_sums_made() == 0


@pytest.mark.skipif(platform.machine() not in ARM64_MACHINES,
                    reason="which of two NaNs a product has is not NumPy's to say on x86-64: prototypes/lazy/kernels/README.md")
def test_a_product_of_two_not_a_numbers_with_arrays_side_by_side_is_numpys():
    """A product of two NaNs has the bits of one of them, by the side it is on: the pass multiplies in the order
    the program wrote, so on ARM64 each result has the bits NumPy's has: with columns read as they are and with
    columns made inside the pass, by the loop for adjacent elements and by the one for any strides."""
    marked = numpy.array([0x7FF8000000000123, 0xFFF8000000000456, 0x7FF0000000000789], numpy.uint64).view(numpy.float64)
    a, b = numpy.tile(marked, (20, 3)), numpy.tile(marked[::-1], (20, 3))
    g = numpy.dstack((numpy.tile(numpy.roll(marked, 1), (20, 3)), numpy.full((20, 9), 0.0)))
    # The same, each column every other element of an array twice as wide, and so not adjacent.
    wide = numpy.repeat(numpy.dstack((a, b)), 2, axis=1)
    writes = (
        lambda np, a, b, g: np.sum(np.dstack((a, b)) * g, 2),
        lambda np, a, b, g: np.sum(g * np.dstack((a, b)), 2),
        lambda np, a, b, g: np.sum(np.dstack((a - 1, b + 2.5)) * g, 2),
        lambda np, a, b, g: np.sum(g * np.dstack((a, 2.5 + b)), 2),
        lambda np, a, b, g: np.sum(g * np.dstack((a - 0.0, b)), 2),
    )
    for write in writes:
        for x, y in ((a, b), (wide[:, ::2, 0], wide[:, ::2, 1])):
            with numpy.errstate(all="ignore"):
                expected = write(numpy, x, y, g)
                got = write(lazy, lazy.asarray(x), lazy.asarray(y), lazy.asarray(g)).gather()
            assert laid_the_same(expected, got)
    assert stacked_sums_made() == 2 * len(writes)


def test_an_exception_of_a_sum_of_arrays_side_by_side_is_numpys():
    """An overflow in the products drops the pass, and NumPy's calls warn on the line, or raise; ignored, the pass
    is made."""
    huge, g = numpy.full((30, 40), 1e200), numpy.full((30, 40, 2), 1e200)
    def write(np: Any, x: Any, g: Any) -> Any:
        """The sum, on one line."""
        return np.sum(np.dstack((x, x)) * g, 2)
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        wanted = write(numpy, huge, g)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = write(lazy, lazy.asarray(huge), lazy.asarray(g)).gather()
    assert same(wanted, got) and expected
    assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
    assert fuse.STATS.flagged == 1 and stacked_sums_made() == 0
    fuse._flagged.clear()
    with numpy.errstate(over="raise"):
        pending = write(lazy, lazy.asarray(huge), lazy.asarray(g))
    with pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
        pending.gather()
    fuse._flagged.clear()  # The three are written on one line, which the one before leaves to NumPy.
    with numpy.errstate(over="ignore"):
        wanted = write(numpy, huge, g)
        pending = write(lazy, lazy.asarray(huge), lazy.asarray(g))
    assert same(wanted, pending.gather()) and stacked_sums_made() == 1


# The numbers a column of the stack is an array plus or minus: whole and fractional, of Python's and of NumPy's
# types, both zeros, an infinity, and a whole number beyond 2**53 that NumPy rounds to a float64.
FOLDED_NUMBERS = (1, 2.5, numpy.float64(-0.75), numpy.int64(3), numpy.int32(-2), 0.0, -0.0, math.inf,
                  numpy.uint64(2 ** 53 + 1))


@pytest.mark.parametrize("number", FOLDED_NUMBERS, ids=repr)
@pytest.mark.parametrize("special", (False, True))
def test_a_column_that_is_an_array_and_a_number_is_made_inside_the_pass(number: Any, special: bool):
    """`np.dstack((x - 1, y))`, `x + s` and `s + x`, in any column, on either side of the product, with NaNs,
    infinities and signed zeros among the elements: NumPy's bits and layout, by one pass that makes no array of
    the column."""
    a, b, c = arrays(3, (40, 50, 3), special)
    (g,) = arrays(1, (40, 50, 3), special)
    cases = (
        (lambda np, a, b, c, g, s: np.sum(np.dstack((a[:, :, 0] - s, a[:, :, 1])) * g[:, :, :2], 2), 1),
        (lambda np, a, b, c, g, s: np.sum(np.dstack((a[:, :, 0], a[:, :, 1] - s)) * g[:, :, :2], 2), 1),
        (lambda np, a, b, c, g, s: np.sum(np.dstack((a[:, :, 0] - s, a[:, :, 1] - s)) * g[:, :, 1:], 2), 2),
        (lambda np, a, b, c, g, s: np.sum(g[:, :, :2] * np.dstack((b[:, :, 2] + s, s + c[:, :, 0])), -1), 2),
        (lambda np, a, b, c, g, s: np.mean(np.dstack((a[:, :, 0] - s, b[:, :, 0], c[:, :, 2] + s)) * g, 2), 2),
        (lambda np, a, b, c, g, s: np.sum(np.dstack((np.ascontiguousarray(a[:, :, 0]) - s,
                                                     np.ascontiguousarray(a[:, :, 1]))) * g[:, :, :2], 2), 1),
    )
    for write, folded in cases:
        fuse.STATS.fused_nodes = 0
        with numpy.errstate(all="ignore"):
            expected = write(numpy, a, b, c, g, number)
            got = write(lazy, *(lazy.asarray(each) for each in (a, b, c, g)), number).gather()
        if special and platform.machine() not in ARM64_MACHINES:
            assert (same_but_for_which_nan(expected, got) and expected.strides == got.strides
                    and str(expected.flags) == str(got.flags))
        else:
            assert laid_the_same(expected, got)
        # The stack, the product and each column made inside.
        assert fuse.STATS.fused_nodes == 2 + folded
    assert stacked_sums_made() == len(cases)


def test_the_noise_programs_ramps_make_no_array_of_a_column():
    """perlin-numpy's four ramps of one octave, `grid[:, :, 0] - 1` among their columns: NumPy's bits, and one
    pass each that computes the differences inside."""
    rng = numpy.random.default_rng(SEED)
    grid, gradients = rng.random((64, 64, 2)), rng.standard_normal((72, 72, 2))
    def ramps(np: Any, grid: Any, gradients: Any) -> Any:
        """The four ramps."""
        n00 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1])) * gradients[:-8, :-8], 2)
        n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * gradients[8:, :-8], 2)
        n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * gradients[:-8, 8:], 2)
        n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * gradients[8:, 8:], 2)
        return (n00 + n10) * 0.5 + n01 * n11
    assert laid_the_same(ramps(numpy, grid, gradients), ramps(lazy, lazy.asarray(grid), lazy.asarray(gradients)).gather())
    assert stacked_sums_made() == 4 and fuse.STATS.fused_nodes >= 4 * 2 + 4


def test_a_column_something_else_reads_is_computed_by_itself():
    """A column the program holds, one another node reads as well, `s - x`, a number that is NaN, another
    operation and a difference of two arrays: the column is NumPy's call, made before the pass, and the results
    NumPy's."""
    a, b = arrays(2, (30, 40))
    (g,) = arrays(1, (30, 40, 2))
    la, lb, lg = lazy.asarray(a), lazy.asarray(b), lazy.asarray(g)
    held = la - 1
    total = lazy.sum(lazy.dstack((held, lb)) * lg, 2)
    assert laid_the_same(numpy.sum(numpy.dstack((a - 1, b)) * g, 2), total.gather())
    assert same(a - 1, held.gather()) and fuse.STATS.fused_nodes == 2
    def twice(np: Any, a: Any, b: Any, g: Any) -> Any:
        """A column the sum reads, and a product reads too."""
        column = a - 1
        return np.sum(np.dstack((column, b)) * g, 2) * column
    cases = (
        twice,
        lambda np, a, b, g: np.sum(np.dstack((1 - a, b)) * g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a, b - np.nan)) * g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a * 2.0, b)) * g, 2),
        lambda np, a, b, g: np.sum(np.dstack((a - b, b)) * g, 2),
    )
    for write in cases:
        fuse.STATS.fused_nodes = 0
        assert laid_the_same(write(numpy, a, b, g), write(lazy, la, lb, lg).gather())
        assert fuse.STATS.fused_nodes == 2
    assert stacked_sums_made() == 1 + len(cases)


@pytest.mark.parametrize("operation", ("subtract", "add"))
def test_an_exception_of_a_column_made_inside_the_pass_is_numpys(operation: str):
    """An overflow or an invalid operation in a column drops the pass, and NumPy's calls warn on the line of the
    column, or raise; ignored where the column was written, while the product is watched, the results are NumPy's
    all the same; ignored everywhere, the pass is made."""
    big, inf = (1e308, math.inf) if operation == "subtract" else (-1e308, -math.inf)
    x, y = numpy.full((30, 40), 1e308), numpy.full((30, 40), 0.5)
    x[0, 0] = math.inf
    g = numpy.full((30, 40, 2), 0.5)
    def write(np: Any, x: Any, y: Any, g: Any, s: float) -> Any:
        """The sum, on one line: a subtraction of the negated number is the addition."""
        return np.sum(np.dstack((x - s if operation == "subtract" else x + s, y)) * g, 2)
    for s in (-big, inf):
        fuse._flagged.clear()
        with warnings.catch_warnings(record=True) as expected:
            warnings.simplefilter("always")
            wanted = write(numpy, x, y, g, s)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = write(lazy, lazy.asarray(x), lazy.asarray(y), lazy.asarray(g), s)
            got = got.gather()
        assert same(wanted, got) and expected
        assert [str(warning.message) for warning in caught] == [str(warning.message) for warning in expected]
        assert operation in str(expected[0].message)
    assert fuse.STATS.flagged == 2 and stacked_sums_made() == 0
    fuse._flagged.clear()
    with numpy.errstate(over="raise"):
        pending = write(lazy, lazy.asarray(x), lazy.asarray(y), lazy.asarray(g), -big)
    with pytest.raises(FloatingPointError, match=f"overflow encountered in {operation}"):
        pending.gather()
    fuse._flagged.clear()
    with numpy.errstate(over="ignore"):
        column = lazy.asarray(x) - (-big) if operation == "subtract" else lazy.asarray(x) + (-big)
        with numpy.errstate(over="ignore"):
            wanted = numpy.sum(numpy.dstack((x - (-big) if operation == "subtract" else x + (-big), y)) * g, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = lazy.sum(lazy.dstack((column, lazy.asarray(y))) * lazy.asarray(g), 2)
        del column
        got = got.gather()
    assert same(wanted, got) and not caught and stacked_sums_made() == 0
    fuse._flagged.clear()
    with numpy.errstate(all="ignore"):
        wanted = write(numpy, x, y, g, -big)
        pending = write(lazy, lazy.asarray(x), lazy.asarray(y), lazy.asarray(g), -big)
    assert same(wanted, pending.gather()) and stacked_sums_made() == 1


def test_a_sum_of_arrays_side_by_side_is_numpys_with_the_law_off(monkeypatch: pytest.MonkeyPatch):
    """With `fuse.STACKED` off the stack is NumPy's call and the sum adds the product's rows, as it did."""
    monkeypatch.setattr(fuse, "STACKED", False)
    a, b = arrays(2, (30, 40))
    (g,) = arrays(1, (30, 40, 2))
    got = lazy.sum(lazy.dstack((lazy.asarray(a), lazy.asarray(b))) * lazy.asarray(g), 2).gather()
    assert laid_the_same(numpy.sum(numpy.dstack((a, b)) * g, 2), got)
    assert stacked_sums_made() == 0 and fuse.STATS.calls.get(fuse.ROW_SUMS_OF_PRODUCTS, 0) == 1


@pytest.mark.parametrize("name", [program.name for program in corpus.programs() + codebases.programs() if program.eager])
def test_a_program_of_the_corpus_gives_numpys_results_with_fusion(name: str):
    """Each program run with the stand-in and fusion matches the program run with NumPy, bit for bit."""
    (program,) = corpus.by_name([name])
    if not program.available:
        pytest.skip(f"needs {', '.join(program.requires)}")
    inputs = program.make(corpus.SMALL)

    def values(result: Any) -> list:
        """Gather a program's results, whatever tuples and lists they are in."""
        if isinstance(result, (tuple, list)):
            return [value for item in result for value in values(item)]
        return [result.gather() if isinstance(result, LazyArray) else result]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = values(program.run(numpy, inputs))
        got = values(program.run(lazy, inputs))
    assert len(expected) == len(got)
    for wanted, value in zip(expected, got):
        assert same(numpy.asarray(wanted), numpy.asarray(value))


@pytest.mark.parametrize("length", (1, 7, 8, 9, 64, 127, 128, 129, 255, 256, 4095, 4096, 4097, 5000))
def test_reduce_program_matches_numpy_bit_for_bit(length: int):
    """Any multi-step expression under `np.sum` or `np.mean` is reduced in one pass with NumPy's exact pairwise bits."""
    a, b, c, d = arrays(4, (length,))
    la, lb, lc, ld = (lazy.asarray(x) for x in (a, b, c, d))
    cases = [
        (numpy.sum(a * b), lazy.sum(la * lb)),
        (numpy.mean(a * b + c * d), lazy.mean(la * lb + lc * ld)),
        (numpy.sum((a + b) * (c - d)), lazy.sum((la + lb) * (lc - ld))),
        (numpy.mean(numpy.where(a <= 0.5, b * c, d + 1.0)), lazy.mean(lazy.where(la <= 0.5, lb * lc, ld + 1.0))),
    ]
    before = fuse.STATS.fused_nodes
    for wanted, pending in cases:
        assert same(numpy.asarray(wanted), numpy.asarray(pending.gather()))
    assert fuse.STATS.declined == 0 and fuse.STATS.fused_nodes > before


def test_reduce_program_falls_back_on_broadcast_and_on_exception():
    """Broadcast operands keep their inner expression fused; an overflow drops the pass and warns through NumPy."""
    grid, row = arrays(1, (20, 30))[0], arrays(1, (30,))[0]
    expected = numpy.sum((grid + row) * (grid - row))
    got = lazy.sum((lazy.asarray(grid) + lazy.asarray(row)) * (lazy.asarray(grid) - lazy.asarray(row))).gather()
    assert same(numpy.asarray(expected), numpy.asarray(got))
    assert fuse.STATS.declined == 0

    huge = numpy.full(200, 1e200)
    with warnings.catch_warnings(record=True) as expected_w:
        warnings.simplefilter("always")
        wanted = numpy.sum(huge * huge + huge)
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        got_huge = lazy.sum(lazy.asarray(huge) * lazy.asarray(huge) + lazy.asarray(huge)).gather()
    assert same(numpy.asarray(wanted), numpy.asarray(got_huge))
    assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w]
    assert fuse.STATS.flagged >= 1


def test_in_place_whole_array_under_default_errstate_reuses_memory_and_replays_on_fault(monkeypatch: pytest.MonkeyPatch):
    """`w += s * y` writes into `w` in place when guarded whole-array writes are enabled, and replays cleanly on fault."""
    monkeypatch.setattr(fuse, "GUARD_WHOLE", True)
    monkeypatch.setattr(fuse, "LIBRARY_NON_TEMPORAL", set())
    fuse._RECIPES.clear()
    n = 10_003  # Spans three 4,096-element L1 blocks with a non-multiple-of-8 tail.
    a, b = arrays(2, (n,))
    w = lazy.array(a)
    buf_ptr = w._node.value.__array_interface__["data"][0]
    evaluate.WRITES.update(in_place=0, copied=0)
    w += 2.5 * lazy.asarray(b)
    got = w.gather()
    expected = a + 2.5 * b
    assert same(expected, got)
    assert got.__array_interface__["data"][0] == buf_ptr
    assert evaluate.WRITES == {"in_place": 1, "copied": 0} and fuse.STATS.declined == 0

    # Fault in block 0 (nothing committed yet) and in block 2 (blocks 0 and 1 already committed into `w`).
    for fault_at in (10, 4096, 8500):
        fuse._flagged.clear()
        fuse.STATS.reset()
        a_bad, b_bad = a.copy(), b.copy()
        b_bad[fault_at] = 1e308
        with warnings.catch_warnings(record=True) as expected_w:
            warnings.simplefilter("always")
            want = a_bad.copy()
            want += 10.0 * b_bad
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            lw = lazy.array(a_bad)
            lw += 10.0 * lazy.asarray(b_bad); line = lw._node.origin.lineno  # noqa: E702
            res = lw.gather()
        assert same(want, res), fault_at
        assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w], fault_at
        assert [w.lineno for w in caught_w] == [line] and caught_w[0].filename == __file__
        assert fuse.STATS.flagged == 1 and calls() == 0

    # Chained in-place whole-array writes with an overflow in block 2.
    fuse._flagged.clear()
    fuse.STATS.reset()
    a_chain, b_chain = a.copy(), b.copy()
    b_chain[5000] = 1e308
    with warnings.catch_warnings(record=True) as expected_w:
        warnings.simplefilter("always")
        want_c = a_chain.copy()
        want_c -= 0.5 * b_chain
        want_c += 10.0 * b_chain
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        lc = lazy.array(a_chain)
        lb = lazy.asarray(b_chain)
        lc -= 0.5 * lb
        lc += 10.0 * lb
        res_c = lc.gather()
    assert same(want_c, res_c)
    assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w]
    assert fuse.STATS.flagged == 1

    # Hard errstate (`over="raise"`) stays on THROUGH so the array is never half-mutated and re-gather re-raises.
    fuse._flagged.clear()
    b_raise = b.copy()
    b_raise[5000] = 1e308
    with numpy.errstate(over="raise"):
        lr = lazy.array(a)
        lr += 10.0 * lazy.asarray(b_raise)
    for _ in range(2):
        with pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
            lr.gather()


def test_in_place_slice_updates_skip_assign_rows_and_replay_on_fault(monkeypatch: pytest.MonkeyPatch):
    """In-place slice writes across all four `_fused.program` walks write in place without `assign_rows` and replay on fault."""
    assigned = []
    real_assign = fuse.assign_rows

    def spy_assign(part: numpy.ndarray, values: numpy.ndarray) -> None:
        """Record any fallback call to `assign_rows`."""
        assigned.append(part.shape)
        real_assign(part, values)

    monkeypatch.setattr(fuse, "assign_rows", spy_assign)

    # 1. Main run walk (2D interior slice).
    u0, v0 = arrays(2, (120, 100))
    lu = lazy.array(u0)
    buf_ptr = lu._node.value.__array_interface__["data"][0]
    lu[1:-1, 1:-1] += 2.0 * lazy.asarray(v0)[1:-1, 1:-1]
    want = u0.copy()
    want[1:-1, 1:-1] += 2.0 * v0[1:-1, 1:-1]
    got = lu.gather()
    assert same(want, got) and got.__array_interface__["data"][0] == buf_ptr and not assigned

    # 2. `program_spanned` walk (`particles[:, :2] += particles[:, 2:] * dt`, short rows at shared pitch).
    p0 = arrays(1, (6000, 4))[0]
    lp = lazy.array(p0)
    p_ptr = lp._node.value.__array_interface__["data"][0]
    lp[:, :2] += lp[:, 2:] * 0.25
    want_p = p0.copy()
    want_p[:, :2] += want_p[:, 2:] * 0.25
    got_p = lp.gather()
    assert same(want_p, got_p) and got_p.__array_interface__["data"][0] == p_ptr and not assigned

    # 3. `program_rows` walk (single-op short rows).
    r0, s0 = arrays(2, (5000, 3))
    lr = lazy.array(r0)
    r_ptr = lr._node.value.__array_interface__["data"][0]
    lr[:, :2] += lazy.asarray(s0)[:, :2]
    want_r = r0.copy()
    want_r[:, :2] += s0[:, :2]
    got_r = lr.gather()
    assert same(want_r, got_r) and got_r.__array_interface__["data"][0] == r_ptr and not assigned

    # 4. `program_flat` walk (stepped column target and operand; 4 ops > 2 stepped arrays so it runs in `program_flat`).
    g0, h0 = arrays(2, (30, 300, 3))
    lg = lazy.array(g0)
    g_ptr = lg._node.value.__array_interface__["data"][0]
    fuse.STATS.reset()
    lh = lazy.asarray(h0)[:, :, 0]
    lg[:, :, 0] += (2.0 * lh + 1.0) * (lh - 0.5) + 0.25
    want_g = g0.copy()
    want_g[:, :, 0] += (2.0 * h0[:, :, 0] + 1.0) * (h0[:, :, 0] - 0.5) + 0.25
    got_g = lg.gather()
    assert same(want_g, got_g) and got_g.__array_interface__["data"][0] == g_ptr and not assigned
    assert fuse.STATS.declined == 0 and calls() >= 1

    # Mid-array faults across all four walks (plus a 3D multi-slab fault deduplicating warnings across slabs).
    fault_cases = []
    # Main walk 3D multi-slab fault (two overflows in distinct slabs: must emit exactly 1 warning, matching NumPy).
    u3, v3 = arrays(2, (12, 22, 32))
    v3[3, 5, 10] = 1e308
    v3[8, 14, 20] = 1e308
    fault_cases.append(("3d_main", u3, v3, lambda x, y: _add_scaled_slice(x, y, (slice(1, -1), slice(1, -1), slice(1, -1)), 10.0)))
    # `program_spanned` mid-array fault at row 4000.
    p_bad = p0.copy()
    p_bad[4000, 2] = 1e308
    fault_cases.append(("spanned", p_bad, None, lambda x, _: _spanned_update(x, 10.0)))
    # `program_rows` mid-array fault at row 3000 (`1e308 + 1e308` overflows).
    r_bad, s_bad = r0.copy(), s0.copy()
    r_bad[3000, 1] = 1e308
    s_bad[3000, 1] = 1e308
    fault_cases.append(("rows", r_bad, s_bad, lambda x, y: _rows_update(x, y)))
    # `program_flat` mid-array fault after block 0.
    h_bad = h0.copy()
    h_bad[20, 100, 0] = 1e308
    fault_cases.append(("flat", g0.copy(), h_bad, lambda x, y: _flat_update(x, y)))

    for label, target_arr, extra, fn in fault_cases:
        fuse._flagged.clear()
        fuse.STATS.reset()
        with warnings.catch_warnings(record=True) as expected_w:
            warnings.simplefilter("always")
            want_f = fn(target_arr.copy(), extra)
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            extra_lazy = (tuple(lazy.asarray(e) for e in extra) if isinstance(extra, tuple)
                          else (lazy.asarray(extra) if extra is not None else None))
            got_f = fn(lazy.array(target_arr), extra_lazy).gather()
        assert same(want_f, got_f), label
        assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w], label
        assert fuse.STATS.flagged == 1, label

    # Gap-element overflow in `program_spanned`: must replay silently with zero warnings, matching NumPy.
    fuse._flagged.clear()
    fuse.STATS.reset()
    p_gap = p0.copy()
    p_gap[3000, 3] = 1e308  # In the gap between rows of `p[:, :2]`.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        want_gap = p_gap.copy()
        want_gap[:, :2] += 10.0 * want_gap[:, :2]
        lp_gap = lazy.array(p_gap)
        lp_gap[:, :2] += 10.0 * lp_gap[:, :2]
        got_gap = lp_gap.gather()
    assert same(want_gap, got_gap) and fuse.STATS.flagged == 1


def _add_scaled_slice(x: Any, y: Any, sl: tuple, scale: float) -> Any:
    """Apply `x[sl] += scale * y[sl]` and return `x`."""
    x[sl] += scale * y[sl]
    return x


def _spanned_update(x: Any, scale: float) -> Any:
    """Apply `x[:, :2] += scale * x[:, 2:]` and return `x`."""
    x[:, :2] += scale * x[:, 2:]
    return x


def _rows_update(x: Any, y: Any) -> Any:
    """Apply `x[:, :2] += y[:, :2]` on short rows and return `x`."""
    x[:, :2] += y[:, :2]
    return x


def _flat_update(x: Any, h: Any) -> Any:
    """Apply a stepped-column in-place update (more ops than stepped arrays) and return `x`."""
    c = h[:, :, 0]
    x[:, :, 0] += (10.0 * c + 1.0) * (c - 0.5) + 0.25
    return x


def test_can_raise_mask_skips_guards_for_non_raising_operations():
    """Operations that cannot raise any watched exception take `Overwrite.INTO_ARRAY` even under hard `errstate`."""
    assert fuse.LIBRARY_RAISES[fuse.LIBRARY["neg(V0)"].index] == 0
    assert fuse.LIBRARY_RAISES[fuse.LIBRARY["abs(V0)"].index] == 0
    assert (fuse.LIBRARY_RAISES[fuse.LIBRARY["add(V0,mul(S0,V1))"].index] & fuse._fused.DIVIDE) == 0
    assert (fuse.LIBRARY_RAISES[fuse.LIBRARY["div(V0,V1)"].index] & fuse._fused.DIVIDE) != 0

    a, b = arrays(2, (5000,))
    # Only `divide="raise"` is active; `add` and `mul` cannot raise `divide`, so `w[1:-1] += 2.0 * b[1:-1]` and
    # non-`ldnp` whole-array `w += b * b + 1.0` still write in place directly with no guard.
    with numpy.errstate(divide="raise", over="ignore", invalid="ignore", under="ignore"):
        lw = lazy.array(a)
        ptr = lw._node.value.__array_interface__["data"][0]
        lw[1:-1] += 2.0 * lazy.asarray(b)[1:-1]
        got = lw.gather()
    want = a.copy()
    want[1:-1] += 2.0 * b[1:-1]
    assert same(want, got) and got.__array_interface__["data"][0] == ptr


def test_dead_operand_lending_in_fused_groups_reuses_buffer_and_replays_on_fault(monkeypatch: pytest.MonkeyPatch):
    """Fused `_into_new` lends dead `>= LEND_BYTES` operands when enabled, respects live refs, and replays faults."""
    monkeypatch.setattr(fuse, "GUARD_WHOLE", True)
    monkeypatch.setattr(fuse, "LIBRARY_NON_TEMPORAL", set())
    fuse._RECIPES.clear()
    n = 40_000  # 320 KiB > LEND_BYTES (256 KiB), spans 10 L1 blocks.
    a, b = arrays(2, (n,))
    la, lb = lazy.asarray(a), lazy.asarray(b)

    # Dead intermediate from `np.exp(a)` (not fused with what follows) is lent to the fused group after it.
    fuse.STATS.reset()
    res = lazy.exp(la) * 3.0 + lb
    got = res.gather()
    assert same(numpy.exp(a) * 3.0 + b, got)
    assert fuse.STATS.lent == 1 and fuse.STATS.declined == 0

    # When the intermediate IS kept alive by another variable, it is NOT lent and keeps its original values.
    fuse.STATS.reset()
    kept_exp = lazy.exp(la)
    res2 = kept_exp * 3.0 + lb
    got2 = res2.gather()
    assert same(numpy.exp(a) * 3.0 + b, got2)
    assert same(numpy.exp(a), kept_exp.gather())
    assert fuse.STATS.lent == 0

    # Dead-operand lending with a mid-array overflow at block 0 and at block 2: exact bits and warnings.
    for fault_at in (5, 9000):
        fuse._flagged.clear()
        fuse.STATS.reset()
        a_bad = a.copy()
        a_bad[fault_at] = 708.0  # exp(708) ~ 3e307: clean in exp(), overflows when * 10.0!
        with warnings.catch_warnings(record=True) as expected_w:
            warnings.simplefilter("always")
            want = numpy.exp(a_bad) * 10.0 + b
        with warnings.catch_warnings(record=True) as caught_w:
            warnings.simplefilter("always")
            pending = lazy.exp(lazy.asarray(a_bad)) * 10.0 + lb
            got_bad = pending.gather()
        assert same(want, got_bad), fault_at
        assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w], fault_at
        assert fuse.STATS.flagged == 1 and calls() == 0

    # Under hard `errstate(over="raise")`, dead operand is NOT lent and FloatingPointError is raised cleanly.
    fuse._flagged.clear()
    fuse.STATS.reset()
    a_raise = a.copy()
    a_raise[9000] = 708.0
    with numpy.errstate(over="raise"):
        pending_r = lazy.exp(lazy.asarray(a_raise)) * 10.0 + lb
    for _ in range(2):
        with pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
            pending_r.gather()
    assert fuse.STATS.lent == 0

    # Transposed (out-of-order) dead operand lending preserves the transposed layout.
    fuse._flagged.clear()
    fuse.STATS.reset()
    m0, m1 = arrays(2, (200, 200))  # 40,000 elements = 320 KiB > LEND_BYTES.
    lt = lazy.exp(lazy.asarray(m0).T) * 2.0 + lazy.asarray(m1).T
    got_t = lt.gather()
    want_t = numpy.exp(m0.T) * 2.0 + m1.T
    assert laid_the_same(want_t, got_t) and fuse.STATS.lent == 1


def test_enable_inexact_forwards_to_package_and_keeps_fused_equal_to_eager():
    """`fuse.enable(inexact=True)` installs the package's inexact math kernels and keeps fused == eager bit for bit."""
    import hotkernels

    fuse.disable()
    hotkernels.uninstall()
    try:
        assert fuse.enable(install=True, inexact=True)
        assert hotkernels.report().installed and hotkernels.report().inexact
        a, b = arrays(2, (8192,))
        a = numpy.clip(a, -10.0, 10.0)
        eager = numpy.cos(a) * 2.0 + numpy.sin(b) + numpy.exp(a * 0.1) + numpy.cbrt(b)
        la, lb = lazy.asarray(a), lazy.asarray(b)
        (fused_val,) = array.gather(lazy.cos(la) * 2.0 + lazy.sin(lb) + lazy.exp(la * 0.1) + lazy.cbrt(lb))
        assert same(eager, fused_val)
    finally:
        fuse.disable()
        hotkernels.uninstall()
        fuse.enable(install=False)


def test_two_readers_can_be_switched_off_and_respects_in_one_run(monkeypatch: pytest.MonkeyPatch):
    """`fuse.SHARE` switches `two-readers` off, and `fuse.SHARE_IN_ONE_RUN` controls whether slices are shared."""
    a, b, c = arrays(3, (5000,))
    la, lb, lc = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c)
    t_np = a * b
    want = (t_np + c) * (t_np - c)

    fuse.STATS.reset()
    t = la * lb
    res = (t + lc) * (t - lc)
    del t
    got = res.gather()
    assert same(want, got) and fuse.STATS.shared == 1

    monkeypatch.setattr(fuse, "SHARE", False)
    fuse.STATS.reset()
    t = la * lb
    res_off = (t + lc) * (t - lc)
    del t
    got_off = res_off.gather()
    assert same(want, got_off) and fuse.STATS.shared == 0

    monkeypatch.setattr(fuse, "SHARE", True)
    ga, gb = arrays(2, (60, 70))
    lga, lgb = lazy.asarray(ga), lazy.asarray(gb)
    part = (slice(1, -1), slice(1, -1))
    s_np = 0.5 * gb[part]
    want_slice = (ga[part] + s_np) * (ga[part] - s_np)

    fuse.STATS.reset()
    s = 0.5 * lgb[part]
    res_s = (lga[part] + s) * (lga[part] - s)
    del s
    assert same(want_slice, res_s.gather()) and fuse.STATS.shared == 0

    monkeypatch.setattr(fuse, "SHARE_IN_ONE_RUN", False)
    fuse.STATS.reset()
    s = 0.5 * lgb[part]
    res_s2 = (lga[part] + s) * (lga[part] - s)
    del s
    assert same(want_slice, res_s2.gather()) and fuse.STATS.shared == 1


def _doubled(np_: Any, x: Any, levels: int) -> Any:
    """Read each level twice by the next: the paths from the top double with every level."""
    t = x * 0.5
    for _ in range(levels):
        t = (t + 0.25) * (t - 0.75)
    return t


def _read_often(np_: Any, x: Any, y: Any, reads: int, others: int) -> Any:
    """Read one intermediate a number of times in an expression of about a given number of other operations."""
    t = x * 0.1
    s = y + 1.0
    for each in range(others // 4):
        s = s + (y + each) * (y - each)
    for each in range(reads):
        s = s + t * (0.1 + each)
    return s


def _all_alive(np_: Any, given: list) -> Any:
    """Read many intermediates twice, all of them waiting between the first reads and the last."""
    parts = [first * second + 0.5 for first, second in zip(given, given[1:])]
    s = parts[0] * 2.0
    for part in parts[1:]:
        s = s + part
    for part in reversed(parts):
        s = s * part
    return s


def test_an_expression_grows_past_the_lower_limit_of_paths():
    """Nine levels have some 2,000 paths and are one program, where a limit of 256 made more than one."""
    (x,) = arrays(1, (5000,))
    fuse._RECIPES.clear()
    fuse.STATS.reset()
    want = _doubled(numpy, x, 9)
    assert same(want, _doubled(lazy, lazy.asarray(x), 9).gather())
    assert fuse.STATS.shared == 9 and len(fuse._RECIPES) == 1 and fuse.STATS.fused_nodes == 27


@pytest.mark.parametrize(("reads", "others", "shared"), [
    (fuse.MOST_SHARED_READS, 300, 1), (fuse.MOST_SHARED_READS + 1, 300, 0), (fuse.MOST_SHARED_READS + 1, 100, 1)])
def test_an_intermediate_read_often_is_put_only_into_a_short_expression(reads: int, others: int, shared: int):
    """Past `FEW_SHARED_PATHS` an intermediate with more readers than `MOST_SHARED_READS` stays an array."""
    x, y = arrays(2, (5000,))
    want = _read_often(numpy, x, y, reads, others)
    pending = _read_often(lazy, lazy.asarray(x), lazy.asarray(y), reads, others)
    fuse.STATS.reset()
    assert same(want, pending.gather())
    assert fuse.STATS.shared == shared


def test_a_program_that_would_be_too_large_is_read_again(monkeypatch: pytest.MonkeyPatch):
    """Seventy intermediates alive at once need more buffers than there are: the graph is planned as with 256 paths."""
    given = [numpy.clip(each, 0.5, 1.1) for each in arrays(71, (5000,))]
    want = _all_alive(numpy, given)
    fuse._TOO_LARGE.clear()
    seen = []
    for most in (fuse.FEW_SHARED_PATHS, fuse.MOST_SHARED_PATHS, fuse.MOST_SHARED_PATHS):
        monkeypatch.setattr(fuse, "MOST_SHARED_PATHS", most)
        fuse.STATS.reset()
        assert same(want, _all_alive(lazy, [lazy.asarray(each) for each in given]).gather())
        seen.append((fuse.STATS.shared, fuse.STATS.fused_nodes, fuse.STATS.calls))
    assert seen[0] == seen[1] == seen[2] and seen[0][0] > 0 and seen[0][1] > 0
    assert list(fuse._TOO_LARGE.values()).count(True) == 1


def test_planning_does_not_walk_every_path(monkeypatch: pytest.MonkeyPatch):
    """Forty levels have a million million paths, and planning them visits each operation a few times."""
    (x,) = arrays(1, (5000,))
    monkeypatch.setattr(fuse, "MOST_SHARED_PATHS", 2 ** 60)
    fuse._RECIPES.clear()
    visits = [0]
    collect = fuse._collect

    def counted(*given: Any) -> None:
        """Count a visit."""
        visits[0] += 1
        assert visits[0] < 10_000
        collect(*given)

    monkeypatch.setattr(fuse, "_collect", counted)
    want = _doubled(numpy, x, 40)
    fuse.STATS.reset()
    assert same(want, _doubled(lazy, lazy.asarray(x), 40).gather())
    assert fuse.STATS.shared == 40 and visits[0] > 0


def test_shared_dag_signature_differs_from_unshared_tree():
    """A shared intermediate's DAG signature does not collide with two identical unshared subtrees in `_RECIPES`."""
    a, b, c, d = arrays(4, (5000,))
    la, lb, lc, ld = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c), lazy.asarray(d)

    t1 = (la * lb + lc) * (la - lb)
    t2 = (la * lb + lc) * (la - lb)
    unshared_expr = (t1 + ld) * (t2 - ld)
    del t1, t2
    todo_u = evaluate._needed([unshared_expr._node])
    exprs_u, _ = fuse.find(todo_u, fewest=1, share=True, in_one_run=True)

    t = (la * lb + lc) * (la - lb)
    shared_expr = (t + ld) * (t - ld)
    del t
    todo_s = evaluate._needed([shared_expr._node])
    exprs_s, _ = fuse.find(todo_s, fewest=1, share=True, in_one_run=True)

    assert len(exprs_u) == 1 and exprs_u[0].shared == 0
    assert len(exprs_s) == 1 and exprs_s[0].shared == 1
    assert fuse._signature(exprs_u[0].term) != fuse._signature(exprs_s[0].term)
    if exprs_s[0].signature is not None:
        assert exprs_s[0].signature == fuse._signature(exprs_s[0].term)
        assert exprs_u[0].signature == fuse._signature(exprs_u[0].term)
    # Run both through fusion in both orders and verify exact bits.
    fuse._RECIPES.clear()
    u_val, s_val = array.gather(unshared_expr, shared_expr)
    t_np = (a * b + c) * (a - b)
    want = (t_np + d) * (t_np - d)
    assert same(want, u_val) and same(want, s_val)


def test_expression_on_pending_mask_selection_fuses_after_selection(monkeypatch: pytest.MonkeyPatch):
    """`a[m] * 0.5 + b[m] * c[m]` with a pending mask fuses identically to a mask computed before (issue 402)."""
    a, b, c = arrays(3, (4_000,))
    la, lb, lc = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c)
    one_threshold = float(numpy.sort(a)[1])
    thresholds = (
        ("none", -99.0),
        ("one", one_threshold),
        ("10pct", float(numpy.quantile(a, 0.1))),
        ("50pct", 0.0),
        ("90pct", float(numpy.quantile(a, 0.9))),
        ("all", 99.0),
    )
    for label, threshold in thresholds:
        eager_m = a < threshold
        want = a[eager_m] * 0.5 + b[eager_m] * c[eager_m]

        # Mask computed before: baseline fusion plan.
        computed_m = (la < threshold).gather()
        fuse.STATS.reset()
        got_before = (la[computed_m] * 0.5 + lb[computed_m] * lc[computed_m]).gather()
        before_stats = (dict(fuse.STATS.calls), fuse.STATS.fused_nodes)

        # Mask pending: selection resolves shape and replans remaining nodes.
        fuse.STATS.reset()
        pending_m = (la + 0.0) < threshold
        assert pending_m._node.pending
        expr = la[pending_m] * 0.5 + lb[pending_m] * lc[pending_m]
        assert expr._node.pending and not graph.is_known(expr._node.shape)
        got_pending = expr.gather()
        pending_stats = (dict(fuse.STATS.calls), fuse.STATS.fused_nodes)

        assert same(want, got_before) and same(want, got_pending), label
        assert pending_stats == before_stats, label
        if eager_m.sum() > 1:
            assert fuse.STATS.fused_nodes == 2 and calls() >= 1, label
        else:
            assert fuse.STATS.fused_nodes == 0 and calls() == 0, label

    # Respects `MIN_ELEMENTS` once the real selected length is known.
    monkeypatch.setattr(fuse, "MIN_ELEMENTS", 1_000)
    fuse.STATS.reset()
    small_m = (la + 0.0) < float(numpy.quantile(a, 0.1))  # ~400 elements < 1,000.
    small_expr = la[small_m] * 0.5 + lb[small_m] * lc[small_m]
    got_small = small_expr.gather()
    want_small = a[a < float(numpy.quantile(a, 0.1))] * 0.5 + b[a < float(numpy.quantile(a, 0.1))] * c[a < float(numpy.quantile(a, 0.1))]
    assert same(want_small, got_small) and fuse.STATS.fused_nodes == 0 and calls() == 0

    fuse.STATS.reset()
    large_m = (la + 0.0) < 0.0  # ~2,000 elements >= 1,000.
    large_expr = la[large_m] * 0.5 + lb[large_m] * lc[large_m]
    got_large = large_expr.gather()
    want_large = a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0]
    assert same(want_large, got_large) and fuse.STATS.fused_nodes == 2 and calls() >= 1


def test_reduction_formula_row_sum_and_flatnonzero_on_pending_mask_fuse():
    """Reductions, derived formula shapes, short-row sums, stacked sums, and `flatnonzero` selections fuse after replanning."""
    a, b, c = arrays(3, (2_000,))
    la, lb, lc = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c)

    # Whole-array reduction over a masked expression.
    fuse.STATS.reset()
    m = (la + 0.0) < 0.0
    total = lazy.sum(la[m] * 0.5 + lb[m] * lc[m])
    assert total._node.pending and graph.is_known(total._node.shape)
    want_total = numpy.sum(a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0])
    assert same(numpy.asarray(want_total), numpy.asarray(total.gather())) and fuse.STATS.fused_nodes >= 2

    # `np.flatnonzero(m)` indexing.
    fuse.STATS.reset()
    m_nz = (la + 0.0) < 0.0
    idx = lazy.flatnonzero(m_nz)
    expr_nz = la[idx] * 0.5 + lb[idx] * lc[idx]
    assert expr_nz._node.pending and not graph.is_known(expr_nz._node.shape)
    want_nz = a[numpy.flatnonzero(a < 0.0)] * 0.5 + b[numpy.flatnonzero(a < 0.0)] * c[numpy.flatnonzero(a < 0.0)]
    assert same(want_nz, expr_nz.gather()) and fuse.STATS.fused_nodes == 2 and calls() >= 1

    # 2D arrays: derived formula `ravel()` (`3*k`), short-row sum, and stacked-row sum.
    x2, y2 = arrays(2, (500, 3))
    lx2, ly2 = lazy.asarray(x2), lazy.asarray(y2)
    m2_np = x2[:, 0] > 0.0

    fuse.STATS.reset()
    m2 = (lx2[:, 0] + 0.0) > 0.0
    expr_ravel = lx2[m2].ravel() * 0.5 + ly2[m2].ravel() * 2.0
    assert expr_ravel._node.pending and not graph.is_known(expr_ravel._node.shape)
    assert same(x2[m2_np].ravel() * 0.5 + y2[m2_np].ravel() * 2.0, expr_ravel.gather())
    assert fuse.STATS.fused_nodes >= 2 and calls() >= 1

    fuse.STATS.reset()
    m2_row = (lx2[:, 0] + 0.0) > 0.0
    row_sum = lazy.sum(lx2[m2_row] * ly2[m2_row], axis=-1)
    assert row_sum._node.pending and not graph.is_known(row_sum._node.shape)
    assert laid_the_same(numpy.sum(x2[m2_np] * y2[m2_np], axis=-1), row_sum.gather())
    assert fuse.STATS.calls.get(fuse.ROW_SUMS_OF_PRODUCTS, 0) == 1

    g3 = arrays(1, (500, 4, 2))[0]
    p3 = arrays(1, (500, 4, 2))[0]
    lg3, lp3 = lazy.asarray(g3), lazy.asarray(p3)
    m3_np = p3[:, 0, 0] > 0.0
    fuse.STATS.reset()
    m3 = (lp3[:, 0, 0] + 0.0) > 0.0
    stacked = lazy.sum(lazy.dstack((lp3[m3, :, 0] - 1.0, lp3[m3, :, 1])) * lg3[m3], 2)
    assert stacked._node.pending and not graph.is_known(stacked._node.shape)
    want_stacked = numpy.sum(numpy.dstack((p3[m3_np, :, 0] - 1.0, p3[m3_np, :, 1])) * g3[m3_np], 2)
    assert laid_the_same(want_stacked, stacked.gather())
    assert fuse.STATS.calls.get(fuse.STACKED_ROW_SUMS, 0) == 1


def test_two_independent_and_nested_pending_masks_fuse():
    """Expressions over two independent masks and nested masks fuse as each mask's length becomes known."""
    x, y, z = arrays(3, (120, 3))
    lx, ly, lz = lazy.asarray(x), lazy.asarray(y), lazy.asarray(z)
    for t1, t2 in ((0.0, 0.0), (99.0, 0.0), (0.0, 99.0)):
        m1_np, m2_np = x[:, 0] > t1, y[:, 1] > t2
        want = x[m1_np, 0][:, None] * y[m2_np, 1] + z[m1_np, 0][:, None] * 0.5
        fuse.STATS.reset()
        m1, m2 = (lx[:, 0] + 0.0) > t1, (ly[:, 1] + 0.0) > t2
        expr = lx[m1, 0][:, None] * ly[m2, 1] + lz[m1, 0][:, None] * 0.5
        assert expr._node.pending and not graph.is_known(expr._node.shape)
        got = expr.gather()
        assert same(want, got), (t1, t2)
        if m1_np.sum() > 0 and m2_np.sum() > 0:
            assert fuse.STATS.fused_nodes >= 1 and calls() >= 1, (t1, t2)
        else:
            assert fuse.STATS.fused_nodes == 0, (t1, t2)

    # Nested masks: `mid[m2]` computes `m1` and `mid` (fusing `mid` after `m1`'s selection), then `nested` fuses too.
    a, b, c, d = arrays(4, (4_000,))
    la, lb, lc, ld = lazy.asarray(a), lazy.asarray(b), lazy.asarray(c), lazy.asarray(d)
    m1_np = a < 0.5
    mid_np = a[m1_np] * 0.5 + b[m1_np] * c[m1_np]
    m2_np = mid_np > 0.0
    want_nested = mid_np[m2_np] * 2.0 + d[m1_np][m2_np] * 3.0

    fuse.STATS.reset()
    m1 = (la + 0.0) < 0.5
    mid = la[m1] * 0.5 + lb[m1] * lc[m1]
    m2 = mid > 0.0
    nested = mid[m2] * 2.0 + ld[m1][m2] * 3.0
    del mid
    assert nested._node.pending
    got_nested = nested.gather()
    assert same(want_nested, got_nested)
    assert fuse.STATS.fused_nodes >= 4 and calls() >= 2

    # Two sequential masks in a single `gather`: second mask is over a known-shape array whose selection follows first.
    fuse.STATS.reset()
    ms1 = (la + 0.0) < 0.0
    first_sel = la[ms1] * 0.5 + lb[ms1] * lc[ms1]
    ms2 = (ld + 0.0) > 0.0
    second_sel = ld[ms2] * 2.0 + lc[ms2] * 3.0
    assert not graph.is_known(first_sel._node.shape) and not graph.is_known(second_sel._node.shape)
    got_first, got_second = array.gather(first_sel, second_sel)
    assert same(a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0], got_first)
    assert same(d[d > 0.0] * 2.0 + c[d > 0.0] * 3.0, got_second)
    assert fuse.STATS.fused_nodes == 4 and calls() >= 2


def test_pending_mask_mixed_with_known_groups_writes_and_compute_pending():
    """Replanning coexists with earlier and later known-shape groups, direct stores, deferred writes, and `compute_pending`."""
    a, b, c, d, e = arrays(5, (2_000,))
    la, lb, lc, ld, le = (lazy.asarray(arr) for arr in (a, b, c, d, e))

    # Known-shape group before, masked group in the middle, known-shape group + direct store after in one gather.
    fuse.STATS.reset()
    before = la * 2.0 + lb * 3.0
    m = (la + 0.0) < 0.0
    masked = la[m] * 0.5 + lb[m] * lc[m]
    after = ld * 4.0 + le * 5.0
    target_np = d.copy()
    target_np[1:-1] = d[1:-1] + e[1:-1]
    target = lazy.array(d)
    target[1:-1] = ld[1:-1] + le[1:-1]

    got_before, got_masked, got_after, got_target = array.gather(before, masked, after, target)
    assert same(a * 2.0 + b * 3.0, got_before)
    assert same(a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0], got_masked)
    assert same(d * 4.0 + e * 5.0, got_after)
    assert same(target_np, got_target)
    assert fuse.STATS.fused_nodes >= 6

    # Deferred whole-array in-place write on a selection fuses once selection shape is known.
    fuse.STATS.reset()
    m_w = (la + 0.0) < 0.0
    y = la[m_w]
    y += lb[m_w] * 0.5 + lc[m_w]
    want_y = a[a < 0.0].copy()
    want_y += b[a < 0.0] * 0.5 + c[a < 0.0]
    assert same(want_y, y.gather()) and fuse.STATS.fused_nodes >= 2

    # Held intermediate inside a masked expression is respected by `held_among`.
    fuse.STATS.reset()
    m_h = (la + 0.0) < 0.0
    kept = la[m_h] * 0.5
    combined = kept + lb[m_h] * lc[m_h]
    got_combined = combined.gather()
    assert same(a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0], got_combined)
    assert same(a[a < 0.0] * 0.5, kept.gather())

    # `compute_pending` (triggered by writing to an exposed array) also replans masked expressions cleanly.
    fuse.STATS.reset()
    exposed = lazy.asarray(d.copy())
    m_p = (la + 0.0) < 0.0
    early = lb * 2.0 + lc
    pending_masked = la[m_p] * 0.5 + lb[m_p] * lc[m_p]
    exposed[0] = 1.0  # Triggers `compute_pending`.
    assert not early._node.pending and not pending_masked._node.pending
    assert same(b * 2.0 + c, early.gather())
    assert same(a[a < 0.0] * 0.5 + b[a < 0.0] * c[a < 0.0], pending_masked.gather())
    assert fuse.STATS.fused_nodes >= 3


def test_pending_mask_expression_exception_and_forgotten_formula():
    """Exceptions in a replanned masked expression report at the user's line; forgotten derived formulas still fuse."""
    a, b, c = arrays(3, (2_000,))
    b_zero = b.copy()
    first_selected = int(numpy.flatnonzero(a < 0.0)[0])
    b_zero[first_selected] = 0.0

    def masked_div(np_mod: Any, x: Any, y: Any, z: Any) -> Any:
        """Divide by a masked selection that contains zero."""
        m = (x + 0.0) < 0.0
        return x[m] / y[m] + z[m]

    with warnings.catch_warnings(record=True) as expected_w:
        warnings.simplefilter("always")
        want = masked_div(numpy, a, b_zero, c)
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        got = masked_div(lazy, lazy.asarray(a), lazy.asarray(b_zero), lazy.asarray(c)).gather()
    assert same(want, got) and expected_w
    assert [str(w.message) for w in caught_w] == [str(w.message) for w in expected_w]
    assert fuse.STATS.flagged == 1

    fuse._flagged.clear()
    with numpy.errstate(divide="raise"):
        pending_err = masked_div(lazy, lazy.asarray(a), lazy.asarray(b_zero), lazy.asarray(c))
    with pytest.raises(FloatingPointError, match="divide by zero"):
        pending_err.gather()

    # Forgotten derived formula (`3*k`): once `flat` computes, its stand-in resolves directly and downstream arithmetic fuses.
    x2 = arrays(1, (500, 3))[0]
    lx2 = lazy.asarray(x2)
    fuse.STATS.reset()
    m2 = (lx2[:, 0] + 0.0) > 0.0
    flat = lx2[m2].ravel()
    graph._formulas.clear()
    graph._derived.clear()
    expr_lost = flat * 2.0 + flat * 3.0
    del flat
    m2_np = x2[:, 0] > 0.0
    want_lost = x2[m2_np].ravel() * 2.0 + x2[m2_np].ravel() * 3.0
    assert same(want_lost, expr_lost.gather()) and fuse.STATS.fused_nodes >= 2 and calls() >= 1


def test_bare_small_array_snapshots_deduplicated_in_fusion() -> None:
    """Bit-identical small bare array snapshots merge before `_copies()`, while distinct bits stay separate."""
    shape = (200, 201, 26)
    small_shape = (1, 201, 1)
    rng = numpy.random.default_rng(SEED)
    a_full = rng.random((200, 201, 78))
    b_full = rng.random((200, 201, 78))
    c_full = rng.random((200, 201, 78))
    s_base = rng.random(small_shape)
    s_same = s_base.copy()
    s_diff = s_base.copy()
    s_diff[0, 0, 0] += 1e-6

    # Stepped arrays along the last axis so `_copies()` counts them as stepped.
    a = a_full[:, :, ::3]
    b = b_full[:, :, ::3]
    c = c_full[:, :, ::3]
    assert a.shape == shape

    # Distinct small arrays with identical shape/strides, including `-0.0` vs `+0.0`, must NOT merge.
    pos_zero = numpy.zeros(small_shape, dtype=numpy.float64)
    neg_zero = numpy.copysign(numpy.zeros(small_shape, dtype=numpy.float64), -1.0)
    node_stub = fuse.Node(0, "add", numpy.add, (), {}, shape, numpy.dtype(numpy.float64))
    term_stub = fuse.Term(fuse.Op.ADD, (), node_stub)
    expr_zero = fuse.Expression(
        node_stub, term_stub, [s_base, s_same, s_diff, pos_zero, neg_zero], fuse.Result.ARRAY, shape
    )
    fuse._dedupe_bare_operands(expr_zero)
    assert expr_zero.operands[1] is expr_zero.operands[0]
    assert expr_zero.operands[2] is not expr_zero.operands[0]
    assert expr_zero.operands[4] is not expr_zero.operands[3]

    # End-to-end check: repeated small bare array reads in a multi-op stepped expression
    # merge inside `fuse._dedupe_bare_operands` and stay bit-identical to NumPy.
    la = lazy.asarray(a)
    lb = lazy.asarray(b)
    lc = lazy.asarray(c)
    ls1 = s_base.copy()
    ls2 = s_base.copy()
    ls3 = s_base.copy()
    ls4 = s_base.copy()
    # Single-use tree of 18 ops: `OPERATIONS_A_COPY * (3 stepped + 1 filled) = 12 <= 18` passes once
    # bit-identical snapshots collapse, whereas 4 distinct filled snapshots give `21 > 18`.
    def expr_fn(x: Any, y: Any, z: Any, w1: Any, w2: Any, w3: Any, w4: Any) -> Any:
        """Compute a single-use 18-op tree over three stepped arrays and repeated small rows."""
        return (
            (((x + y) * 0.5 + z) * w1 + (x - z) * w2)
            + (numpy.abs(y * w3 - z * w4) + (x * w1 + z * w2))
            + (y * w3 - x * w4)
        )

    want = expr_fn(a, b, c, s_base, s_base, s_base, s_base)
    saved_bare = fuse.BARE_ARRAYS
    fuse.BARE_ARRAYS = True
    try:
        array.at_once_below(fuse.AT_ONCE_BELOW)
        fuse.STATS.reset()
        got = expr_fn(la, lb, lc, ls1, ls2, ls3, ls4).gather()
        assert same(want, got)
        assert fuse.STATS.declined == 0
        assert fuse.STATS.fused_nodes >= 10
    finally:
        fuse.BARE_ARRAYS = saved_bare
        array.at_once_below(0)
