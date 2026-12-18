"""Bit-exact tests for dependence-proven independent-loop lowerings (#545)."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prototypes.lazy import loop_transforms, replay
from prototypes.lazy.programs import loop_bench, loops

pytestmark = pytest.mark.skipif(
    not replay.supported(),
    reason="loop lowerings need a CPython 3.12-3.14 GIL replay extension",
)


def _same_bits(actual: Any, expected: Any) -> bool:
    """Compare values, arrays and scalar results bit-for-bit.

    Args:
        actual: Value produced under replay.
        expected: Reference value produced by plain Python/NumPy.

    Returns:
        True when types, shapes, dtypes and bytes match.
    """
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
                and actual.shape == expected.shape and actual.tobytes() == expected.tobytes())
    if isinstance(expected, np.generic):
        return (type(actual) is type(expected)
                and np.asarray(actual).tobytes() == np.asarray(expected).tobytes())
    if isinstance(expected, (tuple, list)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(_same_bits(a, e) for a, e in zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def _trace_and_run(func: Any, *args: Any, calls: int = 3) -> Any:
    """Run a function under replay after warming up its tape.

    Args:
        func: Function to run.
        *args: Positional arguments; reused across calls when arrays are not mutated.
        calls: Number of calls to make, at least 3 for trace+hit.

    Returns:
        The result of the last call.
    """
    result: Any = None
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(calls):
                result = func(*args)
        return result
    finally:
        replay.disable()


def _transforms(func: Any, *args: Any, calls: int = 3) -> list[str]:
    """Return the loop transformations applied for `func.__code__`.

    Args:
        func: Function to warm up.
        *args: Arguments passed to the function.
        calls: Number of warm-up calls.

    Returns:
        Transformation names in application order.
    """
    _trace_and_run(func, *args, calls=calls)
    return replay.loop_transforms(func.__code__)


def _elementwise(x: np.ndarray, y: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Scalar elementwise loop `out[i] = x[i] * 2 + y[i]`."""
    for i in range(x.shape[0]):
        out[i] = x[i] * 2.0 + y[i]
    return out


def _affine_stride(x: np.ndarray, out: np.ndarray, n: int, stride: int) -> np.ndarray:
    """Scalar elementwise loop with an affine strided output index."""
    for i in range(n):
        out[i * stride] = x[i] * 1.5 - 0.25
    return out


def _row_sums(a: np.ndarray) -> np.ndarray:
    """Independent row reduction into a newly allocated output."""
    rows = a.shape[0]
    out = np.empty(rows)
    for i in range(rows):
        row = a[i]
        out[i] = np.sum(row * row)
    return out


def _column_distance(A: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Independent nested column loop like `wdist`."""
    rows, m = A.shape
    _, n = B.shape
    D = np.zeros((m, n))
    for ii in range(m):
        for jj in range(n):
            wdiff = (A[:, ii] - B[:, jj]) / W[:, ii]
            D[ii, jj] = np.sqrt((wdiff ** 2).sum())
    return D


def _dependent_recurrence(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Dependent array recurrence that must not be transformed."""
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = out[i - 1] * 0.5 + x[i]
    return out


def _two_store_independent(x: np.ndarray, out: np.ndarray, aux: np.ndarray) -> tuple[Any, Any]:
    """Independent loop with two stores that does not match a lowering."""
    for i in range(x.shape[0]):
        out[i] = x[i] * 2.0 + 1.0
        aux[i] = x[i] - 1.0
    return out, aux


def test_empty_allocations_make_microbenchmarks_capturable() -> None:
    """`np.empty`/`empty_like` enable loop capture for the independent loop microbenchmarks."""
    cases = {case.name: case for case in loop_bench.cases()}
    for name, expected_class in (
        ("independent_elementwise", "independent"),
        ("independent_row_reduction", "independent"),
        ("array_recurrence", "recurrence"),
    ):
        case = cases[name]
        inputs = case.make("small")
        replay.clear()
        replay.enable()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    args = loop_bench.clone_inputs(inputs, np)
                    case.function(*args)
            assert replay.loop_classes(case.function.__code__) == [expected_class]
        finally:
            replay.disable()


def test_scalar_elementwise_batch_is_bit_exact() -> None:
    """Scalar elementwise loops lower to bulk ufuncs and preserve every bit."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(257)
    y = rng.standard_normal(257)
    x[:3] = [0.0, -0.0, np.nan]
    y[4:7] = [np.inf, -np.inf, 1e-300]
    out = np.zeros_like(x)
    expected = _elementwise(x.copy(), y.copy(), out.copy())
    replay.clear()
    replay.enable()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(3):
                got = _elementwise(x.copy(), y.copy(), out.copy())
        assert replay.loop_transforms(_elementwise.__code__) == [
            loop_transforms.SCALAR_ELEMENTWISE_BATCH
        ]
        assert replay.stats()["tape_ops"] <= 4
    finally:
        replay.disable()
    assert _same_bits(got, expected)

    # Affine strided output and non-zero start through range().
    n = 40
    stride = 3
    xs = rng.standard_normal(n)
    expected_stride = _affine_stride(xs, np.zeros(n * stride), n, stride)
    got_stride = _trace_and_run(_affine_stride, xs, np.zeros(n * stride), n, stride)
    assert replay.loop_transforms(_affine_stride.__code__) == [
        loop_transforms.SCALAR_ELEMENTWISE_BATCH
    ]
    assert _same_bits(got_stride, expected_stride)


@settings(max_examples=15, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=64),
    stride=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**16),
)
def test_scalar_batch_property(n: int, stride: int, seed: int) -> None:
    """Random scalar elementwise loops lower and stay bit-identical."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    out = np.zeros(n * stride)
    expected = _affine_stride(x, np.zeros_like(out), n, stride)
    got = _trace_and_run(_affine_stride, x, np.zeros_like(out), n, stride)
    assert replay.loop_transforms(_affine_stride.__code__) == [
        loop_transforms.SCALAR_ELEMENTWISE_BATCH
    ]
    assert _same_bits(got, expected)


def test_row_reduction_batch_is_bit_exact() -> None:
    """Independent row reductions lower to a bulk elementwise op and axis sum."""
    rng = np.random.default_rng(11)
    for rows, cols in ((4, 6), (37, 17), (128, 32)):
        a = rng.standard_normal((rows, cols))
        a[0, 0] = np.nan
        a[1, 1] = -0.0
        expected = _row_sums(a.copy())
        got = _trace_and_run(_row_sums, a.copy())
        assert replay.loop_transforms(_row_sums.__code__) == [
            loop_transforms.ROW_REDUCTION_BATCH
        ]
        assert _same_bits(got, expected)
        replay.clear()


def test_vector_inner_batch_is_bit_exact() -> None:
    """Independent inner column loops lower to batched typed ufuncs and preserve bits."""
    rng = np.random.default_rng(13)
    for rows, cols in ((10, 8), (33, 12)):
        A = rng.uniform(0.1, 1.0, (rows, cols))
        B = rng.uniform(0.1, 1.0, (rows, cols))
        W = rng.uniform(0.5, 1.5, (rows, cols))
        A[0, 0] = np.nan
        B[1, 1] = -0.0
        expected = _column_distance(A.copy(), B.copy(), W.copy())
        got = _trace_and_run(_column_distance, A.copy(), B.copy(), W.copy())
        assert replay.loop_transforms(_column_distance.__code__) == [
            loop_transforms.VECTOR_INNER_BATCH
        ]
        assert replay.stats()["tape_ops"] <= 10
        assert _same_bits(got, expected)
        replay.clear()


def test_loops_wdist_lowers_and_matches_each_size() -> None:
    """`loops.py` wdist uses the vector inner batch and matches NumPy bits."""
    for size in ("small", "large"):
        A, B, W = loops._wdist_data(size)
        expected = loops.wdist(np, A.copy(), B.copy(), W.copy())
        got = _trace_and_run(loops.wdist, np, A.copy(), B.copy(), W.copy())
        assert replay.loop_transforms(loops.wdist.__code__) == [
            loop_transforms.VECTOR_INNER_BATCH
        ]
        assert _same_bits(got, expected)
        replay.clear()


def test_dependent_and_unmatched_loops_are_not_transformed() -> None:
    """Dependent loops and unmatched independent bodies keep their original tape."""
    x = np.linspace(0.1, 2.0, 64)
    out = np.zeros_like(x)
    assert _transforms(_dependent_recurrence, x, out) == []
    assert _same_bits(_trace_and_run(_dependent_recurrence, x, out.copy()),
                      _dependent_recurrence(x, out.copy()))
    replay.clear()
    aux = np.zeros_like(x)
    got = _trace_and_run(_two_store_independent, x, out.copy(), aux.copy())
    expected = _two_store_independent(x, out.copy(), aux.copy())
    assert replay.loop_transforms(_two_store_independent.__code__) == []
    assert _same_bits(got, expected)
    assert replay.loop_classes(_two_store_independent.__code__) == ["independent"]


def test_mixed_dtype_elementwise_loop_not_corrupted() -> None:
    """Mixed-dtype scalar elementwise loops never bypass casts or corrupt element strides."""
    def f64_to_f32(a: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(a.shape[0]):
            out[i] = a[i] + 1.0
        return out

    def f32_plus_f64(a: np.ndarray, b: np.ndarray, out: np.ndarray) -> np.ndarray:
        for i in range(a.shape[0]):
            out[i] = a[i] + b[i]
        return out

    a64 = np.arange(8, dtype=np.float64)
    a32 = np.arange(8, dtype=np.float32)
    b64 = np.arange(8, dtype=np.float64)

    got1 = _trace_and_run(f64_to_f32, a64, np.empty(8, dtype=np.float32))
    assert _same_bits(got1, f64_to_f32(a64, np.empty(8, dtype=np.float32)))
    assert loop_transforms.SCALAR_ELEMENTWISE_BATCH not in replay.loop_transforms(f64_to_f32.__code__)
    replay.clear()

    got2 = _trace_and_run(f32_plus_f64, a32, b64, np.empty(8, dtype=np.float64))
    assert _same_bits(got2, f32_plus_f64(a32, b64, np.empty(8, dtype=np.float64)))
    assert loop_transforms.SCALAR_ELEMENTWISE_BATCH not in replay.loop_transforms(f32_plus_f64.__code__)
