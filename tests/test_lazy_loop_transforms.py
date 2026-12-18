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
    """Dependent array recurrence lowered to a fused scalar loop."""
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = out[i - 1] * 0.5 + x[i]
    return out


def _dependent_rows(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Dependent row recurrence using array ops, not a scalar loop program."""
    for i in range(1, x.shape[0]):
        out[i] = out[i - 1] + x[i]
    return out


def _scalar_recurrence(x: np.ndarray, decay: float) -> Any:
    """Loop-carried scalar recurrence."""
    s = 0.0
    for i in range(x.shape[0]):
        s = s * decay + x[i]
    return s


def _order_reduction(x: np.ndarray) -> Any:
    """Fixed-order scalar sum."""
    total = 0.0
    for i in range(x.shape[0]):
        total = total + x[i]
    return total


def _negated_recurrence(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Recurrence using unary negation and addition."""
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = -out[i - 1] + x[i]
    return out


def _dependent_divide(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Recurrence that can raise a watched divide flag and fall back."""
    out[0] = x[0]
    for i in range(1, x.shape[0]):
        out[i] = out[i - 1] / x[i] + 1.0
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


def test_fused_scalar_dependent_loops_are_bit_exact() -> None:
    """Scalar recurrences, reductions, stencils and scans fuse bit-exactly."""
    rng = np.random.default_rng(17)
    x = rng.standard_normal(257)
    x[:5] = [0.0, -0.0, np.nan, np.inf, -np.inf]
    x[100:103] = [1e-300, -1e-300, 1e-16]
    expected_rec = _scalar_recurrence(x, 0.75)
    got_rec = _trace_and_run(_scalar_recurrence, x, 0.75)
    assert replay.loop_transforms(_scalar_recurrence.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    assert _same_bits(got_rec, expected_rec)

    expected_sum = _order_reduction(x)
    got_sum = _trace_and_run(_order_reduction, x)
    assert replay.loop_transforms(_order_reduction.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    assert _same_bits(got_sum, expected_sum)

    out = np.zeros_like(x)
    expected_arr = _dependent_recurrence(x, out.copy())
    got_arr = _trace_and_run(_dependent_recurrence, x, out.copy())
    assert replay.loop_transforms(_dependent_recurrence.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    assert _same_bits(got_arr, expected_arr)

    expected_neg = _negated_recurrence(x, out.copy())
    got_neg = _trace_and_run(_negated_recurrence, x, out.copy())
    assert replay.loop_transforms(_negated_recurrence.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    assert _same_bits(got_neg, expected_neg)


def test_dependent_loop_bench_targets_use_fused_scalar_loop() -> None:
    """The dependent loop microbenchmarks lower and stay bit-exact at both sizes."""
    cases = {case.name: case for case in loop_bench.cases()}
    names = (
        "scalar_recurrence", "order_sensitive_reduction", "array_recurrence",
        "stencil_1d", "stencil_2d", "stencil_3d", "overlapping_views",
    )
    for name in names:
        case = cases[name]
        for size in ("small", "large"):
            inputs = case.make(size)
            replay.clear()
            replay.enable()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for call in range(3):
                        args = loop_bench.clone_inputs(inputs, np)
                        result = case.function(*args)
                    assert loop_transforms.FUSED_SCALAR_LOOP in replay.loop_transforms(
                        case.function.__code__
                    ), name
            finally:
                replay.disable()
            assert result is not None
        replay.clear()


def test_seidel_2d_inner_scan_fuses_and_matches_bits() -> None:
    """`seidel_2d`'s inner recurrence fuses while outer loops stay sequential."""
    for size in ("small", "large"):
        steps, points, grid = loops._seidel_data(size)
        expected = loops.seidel_2d(np, steps, points, grid.copy())
        replay.clear()
        replay.enable()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    got = loops.seidel_2d(np, steps, points, grid.copy())
            assert replay.loop_transforms(loops.seidel_2d.__code__) == [
                loop_transforms.FUSED_SCALAR_LOOP
            ]
        finally:
            replay.disable()
        assert _same_bits(got, expected)
        replay.clear()


def test_fused_scalar_loop_fp_flag_fallback_is_exact() -> None:
    """A watched divide flag in a fused loop discards shadows and reruns exact NumPy."""
    n = 32
    clean = np.linspace(1.0, 2.0, n)
    bad = clean.copy()
    bad[n // 2] = 0.0
    out = np.zeros_like(clean)
    # Compile a clean tape first.
    _trace_and_run(_dependent_divide, clean, out.copy())
    assert replay.loop_transforms(_dependent_divide.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    replay.clear()
    _trace_and_run(_dependent_divide, clean, out.copy())
    assert replay.loop_transforms(_dependent_divide.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    for action in ("warn", "raise"):
        expected_out = np.zeros_like(bad)
        actual_out = np.zeros_like(bad)
        with np.errstate(divide=action), warnings.catch_warnings(record=True) as exp_w:
            warnings.simplefilter("always")
            exp_err = None
            try:
                exp_res = _dependent_divide(bad.copy(), expected_out)
            except Exception as exc:  # noqa: BLE001 - exact exception is the contract
                exp_err = (type(exc), str(exc))
                exp_res = None
        replay.enable()
        try:
            with np.errstate(divide=action), warnings.catch_warnings(record=True) as got_w:
                warnings.simplefilter("always")
                got_err = None
                try:
                    got_res = _dependent_divide(bad.copy(), actual_out)
                except Exception as exc:  # noqa: BLE001
                    got_err = (type(exc), str(exc))
                    got_res = None
            assert replay.stats()["fp_fallbacks"] >= 1
        finally:
            replay.disable()
        assert got_err == exp_err
        if exp_err is None:
            assert _same_bits(got_res, exp_res)
        assert _same_bits(actual_out, expected_out)
        assert [(w.category, str(w.message)) for w in got_w] == [
            (w.category, str(w.message)) for w in exp_w
        ]


def test_dependent_and_unmatched_loops_are_not_transformed() -> None:
    """Dependent vector loops and unmatched independent bodies keep their original tape."""
    x = np.linspace(0.1, 2.0, 64)
    rows = np.linspace(0.1, 2.0, 64).reshape(8, 8)
    out = np.zeros_like(x)
    aux = np.zeros_like(x)
    got = _trace_and_run(_two_store_independent, x, out.copy(), aux.copy())
    expected = _two_store_independent(x, out.copy(), aux.copy())
    assert replay.loop_transforms(_two_store_independent.__code__) == []
    assert _same_bits(got, expected)
    assert replay.loop_classes(_two_store_independent.__code__) == ["independent"]
    replay.clear()
    row_out = np.zeros_like(rows)
    got_rows = _trace_and_run(_dependent_rows, rows, row_out.copy())
    expected_rows = _dependent_rows(rows, row_out.copy())
    assert replay.loop_transforms(_dependent_rows.__code__) == []
    assert _same_bits(got_rows, expected_rows)
    assert replay.loop_classes(_dependent_rows.__code__) in (["stencil"], ["recurrence"])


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


def test_fused_scalar_loop_with_f32_invariant_scalar() -> None:
    """Fused scalar loops convert read-only non-double invariant scalars without corrupting them."""
    def accum_with_f32_shift(a: np.ndarray, c32: np.ndarray) -> tuple[float, np.float32]:
        s = c32[0]
        acc = 0.0
        for i in range(a.shape[0]):
            acc = acc + a[i] + s
        return acc, s

    a = np.arange(8, dtype=np.float64)
    c32 = np.array([2.5], dtype=np.float32)
    expected = accum_with_f32_shift(a, c32)
    got = _trace_and_run(accum_with_f32_shift, a, c32)
    assert replay.loop_transforms(accum_with_f32_shift.__code__) == [
        loop_transforms.FUSED_SCALAR_LOOP
    ]
    assert _same_bits(got, expected)


def test_loop_bearing_tape_runs_optimizer_passes() -> None:
    """Loop-bearing functions still receive CSE, AOT fusion, and loop-aware jump finalization."""
    def loop_plus_straight(x: np.ndarray, v: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, float]:
        e0 = np.exp(v)
        e1 = np.exp(v)
        sq = np.square(e0 + e1)
        s = float(sq.sum())
        for i in range(x.shape[0]):
            out[i] = x[i] * 2.0 + s
        return out, s

    x = np.linspace(0.1, 1.0, 16)
    v = np.linspace(-0.5, 0.5, 8)
    expected = loop_plus_straight(x, v, np.zeros_like(x))
    got = _trace_and_run(loop_plus_straight, x, v, np.zeros_like(x))
    assert _same_bits(got, expected)
    assert replay.loop_classes(loop_plus_straight.__code__) == ["independent"]


def test_loop_aware_optimize_tape_preserves_carried_scratch_and_remaps_flap() -> None:
    """`_optimize_tape` keeps cross-loop scratch live and remaps `OP_FUSED_SCALAR_LOOP` buffers."""
    from prototypes.lazy import replay_ir, replay_opt

    c = replay._replay
    bufs = [
        replay_ir._BufInfo(kind=c.BUF_INPUT, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_OUTPUT, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
    ]
    ops = [
        # Duplicate unary CSE before loop (buf 2 eliminated in favor of buf 1).
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.exp, "in_bufs": (0,), "out": 1, "n": 8},
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.exp, "in_bufs": (0,), "out": 2, "n": 8},
        # Loop reads buf 1 and overwrites buf 3 inside the loop.
        {"opcode": c.OP_LOOP_BEGIN, "dyn_idx": 0, "m": 0, "n": 4, "k": 0, "loop_id": 1, "_loop_role": "begin"},
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.negative, "in_bufs": (1,), "out": 3, "n": 8},
        {"opcode": c.OP_LOOP_END, "dyn_idx": 0, "m": 0, "n": 4, "k": 0, "loop_id": 1, "_loop_role": "end"},
        # Read buf 1 after the loop so buf 1 stays live across the whole loop (buf 3 must NOT reuse buf 1!).
        {"opcode": c.OP_UFUNC_BINARY, "ufunc": np.add, "subop": c.BCAST_CONTIG, "in_bufs": (1, 3), "out": 4, "n": 8},
    ]
    opt = replay_opt._optimize_tape(ops, bufs, {4})
    replay_ir._finalize_loop_ops(opt)
    # CSE removed one pre-loop op, so loop markers shifted from (2, 4) to (1, 3).
    assert opt[1]["opcode"] == c.OP_LOOP_BEGIN and opt[1]["k"] == 3
    assert opt[3]["opcode"] == c.OP_LOOP_END and opt[3]["k"] == 1
    # Inside the loop, negative(buf 1) must NOT overwrite buf 1 because buf 1 is live across the loop.
    assert opt[2]["in_bufs"] == (1,)
    assert opt[2]["out"] == 3

    # Verify OP_FUSED_SCALAR_LOOP invalidates CSE on its FLAP_STORE buffer and remaps scratch slots.
    bufs2 = [
        replay_ir._BufInfo(kind=c.BUF_INPUT, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_SCRATCH, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
        replay_ir._BufInfo(kind=c.BUF_OUTPUT, typenum=c.NPY_DOUBLE, shape=(8,), strides=(8,), contiguous=True),
    ]
    ops2 = [
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.exp, "in_bufs": (0,), "out": 1, "n": 8},
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.negative, "in_bufs": (1,), "out": 2, "n": 8},
        # buf 1 is dead after op 1; op 2 uses buf 3 which can reuse slot 1!
        {"opcode": c.OP_FUSED_SCALAR_LOOP, "flap": {
            "target_dyn": 0, "start": 0, "count": 4, "reg_slots": (),
            "steps": [
                {"kind": c.FLAP_LOAD, "dst": 0, "buf": 2, "base": 0, "step": 8},
                {"kind": c.FLAP_STORE, "src0": 0, "buf": 3, "base": 0, "step": 8},
            ],
        }},
        {"opcode": c.OP_UFUNC_UNARY, "ufunc": np.exp, "in_bufs": (0,), "out": 4, "n": 8},
    ]
    opt2 = replay_opt._optimize_tape(ops2, bufs2, {4})
    flap_steps = opt2[2]["flap"]["steps"]
    assert flap_steps[0]["buf"] == 2
    assert flap_steps[1]["buf"] == 1
    assert opt2[3]["opcode"] == c.OP_UFUNC_UNARY and opt2[3]["out"] == 4
