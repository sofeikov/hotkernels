"""Tests for bitmask lowering, compressed buffers, 2D scatter, and early break in PEP 523 replay."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

import hotkernels
from hotkernels import _replay
from hotkernels import replay as hk_replay

pytestmark = pytest.mark.skipif(
    not hk_replay.supported(),
    reason="PEP 523 replay not supported on this Python build",
)

_NPBENCH_DIR = Path(__file__).resolve().parent.parent / "delivery" / "workloads" / "vendor" / "npbench"
if str(_NPBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_NPBENCH_DIR))

_BOUNDARY_SIZES = (0, 1, 63, 64, 65, 128, 129)


def _bits_equal(left: Any, right: Any) -> bool:
    """Compare arrays, tuples, or scalars bit-for-bit including NaN and signed zero."""
    if isinstance(right, tuple):
        return (
            isinstance(left, tuple)
            and len(left) == len(right)
            and all(_bits_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(right, np.ndarray):
        if not isinstance(left, np.ndarray):
            return False
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        if right.size == 0:
            return True
        if np.issubdtype(right.dtype, np.floating) or np.issubdtype(right.dtype, np.complexfloating):
            return bool(np.array_equal(
                np.ascontiguousarray(left).view(np.uint8),
                np.ascontiguousarray(right).view(np.uint8),
            ))
        return bool(np.array_equal(left, right))
    if isinstance(right, (np.floating, float)):
        a = np.asarray(left, dtype=np.float64 if isinstance(right, float) else right.dtype)
        b = np.asarray(right, dtype=a.dtype)
        if np.isnan(b):
            return bool(np.isnan(a))
        return bool(a.view(np.uint64 if a.itemsize == 8 else np.uint32)
                    == b.view(np.uint64 if b.itemsize == 8 else np.uint32))
    return bool(type(left) is type(right) and left == right) if isinstance(right, np.generic) else bool(left == right)


def _run_with_op_spy(
    fn: Callable[..., Any],
    *args: Any,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Run `fn(*args)` through replay warm-up plus a hit, returning result, stats, and compiled ops."""
    captured_ops: list[dict[str, Any]] = []
    orig_opt = hk_replay._optimize_tape

    def _spy(ops: list[dict[str, Any]], bufs: list[Any], *opt_args: Any, **opt_kwargs: Any) -> list[dict[str, Any]]:
        """Record the optimized tape operations while delegating to `_optimize_tape`."""
        out = orig_opt(ops, bufs, *opt_args, **opt_kwargs)
        captured_ops.extend(out)
        return out

    hk_replay.clear()
    hk_replay._optimize_tape = _spy
    try:
        with hotkernels.enabled(replay=True):
            fn(*args)
            fn(*args)
            res = fn(*args)
            stats = hk_replay.stats()
    finally:
        hk_replay._optimize_tape = orig_opt
    return res, stats, captured_ops


def _assert_replay_matches(
    fn: Callable[..., Any],
    *args: Any,
    expected_opcodes: tuple[int, ...] = (),
    forbidden_opcodes: tuple[int, ...] = (),
    allow_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Assert replay matches plain NumPy bit-for-bit and emits the expected opcodes."""
    ref = fn(*args)
    got, stats, ops = _run_with_op_spy(fn, *args)
    assert _bits_equal(got, ref), f"mismatch: got={got!r} ref={ref!r}"
    assert stats["hits"] >= 1, f"expected replay hit, got stats={stats}"
    if not allow_fallback:
        assert stats["fp_fallbacks"] == 0, f"unexpected fp fallback: {stats}"
        assert stats["runtime_fallbacks"] == 0, f"unexpected runtime fallback: {stats}"
    opcodes = {op["opcode"] for op in ops}
    for oc in expected_opcodes:
        assert oc in opcodes, f"expected opcode {oc} in {sorted(opcodes)}"
    for oc in forbidden_opcodes:
        assert oc not in opcodes, f"forbidden opcode {oc} found in {sorted(opcodes)}"
    return ops


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.int32])
def test_bitmask_comparisons_and_logical_ops(dtype: Any) -> None:
    """Bitmask lowering handles scalar LHS/RHS, array-array compares, and bitwise/logical ops."""
    rng = np.random.default_rng(7)
    if np.issubdtype(dtype, np.floating):
        a = rng.standard_normal(137).astype(dtype)
        b = rng.standard_normal(137).astype(dtype)
        lo = dtype(-0.5)
        hi = dtype(0.75)
    else:
        a = rng.integers(-20, 20, size=137, dtype=dtype)
        b = rng.integers(-20, 20, size=137, dtype=dtype)
        lo = dtype(-5)
        hi = dtype(7)

    def _fn(x: np.ndarray, y: np.ndarray, lo_s: Any, hi_s: Any) -> np.ndarray:
        m1 = x >= lo_s
        m2 = x < hi_s
        m3 = x == y
        m4 = x != y
        m5 = m1 & m2
        np.logical_not(m5, m5)
        m6 = m3 | m4
        return np.logical_xor(m5, m6)

    _assert_replay_matches(
        _fn,
        a,
        b,
        lo,
        hi,
        expected_opcodes=(_replay.OP_BM_NOT,),
    )


def test_bitmask_float_predicates() -> None:
    """`np.isfinite`, `np.isnan`, and `np.isinf` lower to bitmask predicates."""
    x = np.array(
        [0.0, -0.0, 1.5, -2.5, np.nan, -np.nan, np.inf, -np.inf] * 17,
        dtype=np.float64,
    )

    def _fn(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.isfinite(arr), np.isnan(arr), np.isinf(arr)

    _assert_replay_matches(_fn, x)


def test_bitmask_range_compare_static_dynamic_nan_and_neg_zero() -> None:
    """`OP_BM_CMP_RANGE` matches NumPy for static/dynamic bounds, negatives, NaN, and `-0.0`."""
    base = np.array(
        [-5.0, -1.0, -0.0, 0.0, 1.0, 5.0, np.nan, -np.nan, np.inf, -np.inf] * 15,
        dtype=np.float64,
    )

    def _static_range(x: np.ndarray) -> np.ndarray:
        m = np.logical_and(-1.0 <= x, x < 1.0)
        return x[m]

    def _dynamic_range(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        m = (lo <= x) & (x < hi)
        return x[m]

    _assert_replay_matches(_static_range, base, expected_opcodes=(_replay.OP_BM_CMP_RANGE,))
    _assert_replay_matches(_dynamic_range, base, -0.0, 1.0, expected_opcodes=(_replay.OP_BM_CMP_RANGE,))
    _assert_replay_matches(_dynamic_range, base, -2.0, -0.0, expected_opcodes=(_replay.OP_BM_CMP_RANGE,))


@pytest.mark.parametrize("n", _BOUNDARY_SIZES)
def test_bitmask_reductions_and_indices_boundaries(n: int) -> None:
    """Bool reductions, `count_nonzero`, `flatnonzero`, and `nonzero` match across word boundaries."""
    rng = np.random.default_rng(100 + n)
    x = rng.standard_normal(n)

    def _fn(arr: np.ndarray) -> tuple[Any, Any, Any, Any, np.ndarray, np.ndarray]:
        m = arr > 0.0
        return (
            np.count_nonzero(m),
            m.sum(),
            m.any(),
            m.all(),
            np.flatnonzero(m),
            np.nonzero(m)[0],
        )

    _assert_replay_matches(_fn, x)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int32, np.float64, np.int64, np.complex128])
def test_compress_dtypes_and_dynamic_return(dtype: Any) -> None:
    """`src[mask]` compresses 1/4/8/16-byte dtypes and returns an exact-sized 1D ndarray."""
    rng = np.random.default_rng(19)
    if np.issubdtype(dtype, np.complexfloating):
        src = (rng.standard_normal(140) + 1j * rng.standard_normal(140)).astype(dtype)
    elif np.issubdtype(dtype, np.floating):
        src = rng.standard_normal(140).astype(dtype)
    else:
        src = rng.integers(0, 100, size=140, dtype=dtype)
    mask = rng.random(140) > 0.45

    def _fn(a: np.ndarray, m: np.ndarray) -> np.ndarray:
        return a[m]

    _assert_replay_matches(_fn, src, mask, expected_opcodes=(_replay.OP_BM_COMPRESS,))


def test_compress_reductions_and_empty_mask_rollback() -> None:
    """Compressed `.mean()/.sum()/.min()/.max()` match bit-exact and roll back on empty mean."""
    rng = np.random.default_rng(23)
    x = rng.standard_normal(256)

    def _stats(arr: np.ndarray, thresh: float) -> tuple[float, float, float, float]:
        v = arr[arr > thresh]
        return float(v.sum()), float(v.mean()), float(v.min()), float(v.max())

    _assert_replay_matches(_stats, x, 0.0, expected_opcodes=(_replay.OP_BM_COMPRESS,))

    def _mean_only(arr: np.ndarray) -> float:
        return float(arr[arr > 0.0].mean())

    x_empty = -np.ones(256, dtype=np.float64)
    hk_replay.clear()
    with hotkernels.enabled(replay=True):
        _mean_only(x)
        _mean_only(x)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = _mean_only(x_empty)
        stats = hk_replay.stats()
    assert np.isnan(got)
    assert stats["runtime_fallbacks"] >= 1
    assert any("Mean of empty slice" in str(w.message) for w in caught)


def test_masked_setitem_variants_and_rollback() -> None:
    """Masked `setitem` supports scalar, `b[m]`, compressed, and `+= s`, rolling back on mismatch."""
    rng = np.random.default_rng(31)
    a = rng.standard_normal(130)
    b = rng.standard_normal(130)

    def _scalar_assign(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        out[out > 0.2] = -1.0
        return out

    def _same_mask_copy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = x.copy()
        m = x > 0.0
        out[m] = y[m]
        return out

    def _compressed_assign(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = x.copy()
        m = x > 0.0
        comp = y[m]
        out[m] = comp
        return out

    def _masked_iadd(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        out[out < 0.0] += 2.5
        return out

    _assert_replay_matches(_scalar_assign, a)
    _assert_replay_matches(_same_mask_copy, a, b)
    _assert_replay_matches(_compressed_assign, a, b)
    _assert_replay_matches(_masked_iadd, a)

    def _bad_len(x: np.ndarray, y: np.ndarray, t1: float, t2: float) -> np.ndarray:
        out = x.copy()
        out[x > t1] = y[x > t2]
        return out

    hk_replay.clear()
    with hotkernels.enabled(replay=True):
        _bad_len(a, b, 0.0, 0.0)
        _bad_len(a, b, 0.0, 0.0)
        with pytest.raises(ValueError):
            _bad_len(a, b, 0.0, 0.5)


def test_scatter_2d_and_masked_scatter_2d() -> None:
    """2D scatter handles negative indices, duplicates, fused masks, and OOB rollback."""
    def _direct(dst: np.ndarray, r: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = dst.copy()
        out[r, c] = v
        return out

    def _masked(dst: np.ndarray, r: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = dst.copy()
        m = v > 0.0
        out[r[m], c[m]] = v[m]
        return out

    dst = np.zeros((5, 6), dtype=np.float64)
    r = np.array([0, -1, 2, 2, 4, 1], dtype=np.int64)
    c = np.array([0, -1, 3, 3, 5, 2], dtype=np.int64)
    v = np.array([1.0, 2.0, 3.0, 4.0, -5.0, 6.0], dtype=np.float64)

    _assert_replay_matches(_direct, dst, r, c, v, expected_opcodes=(_replay.OP_SCATTER_2D,))
    _assert_replay_matches(_masked, dst, r, c, v, expected_opcodes=(_replay.OP_BM_SCATTER_2D,))

    bad_r = r.copy()
    bad_r[2] = 99
    hk_replay.clear()
    with hotkernels.enabled(replay=True):
        _direct(dst, r, c, v)
        _direct(dst, r, c, v)
        with pytest.raises(IndexError):
            _direct(dst, bad_r, c, v)


def test_break_if_zero_and_return_not_miscompiled() -> None:
    """`if not len(z): break` exits early inside C replay, while `return` is not lowered as break."""
    def _loop_break(x: np.ndarray, steps: int, thresh: float) -> np.ndarray:
        z = x.copy()
        out = np.zeros(steps, dtype=np.int64)
        for i in range(steps):
            if not len(z):
                break
            z = z * 0.5
            m = z > thresh
            z = z[m]
            out[i] = len(z)
        return out

    def _loop_return(x: np.ndarray, steps: int, thresh: float) -> int:
        z = x.copy()
        for i in range(steps):
            if not len(z):
                return i
            z = z * 0.5
            z = z[z > thresh]
        return steps

    arr = np.linspace(0.1, 4.0, 128)
    arr_early = np.full(128, 0.004, dtype=np.float64)
    # Warm up on `arr` (stays non-empty all 10 steps so the rolled loop compiles),
    # then run the exact same compiled tape on `arr_early` (hits len(z)==0 mid-loop in C).
    ref_full = _loop_break(arr, 10, 0.001)
    ref_early = _loop_break(arr_early, 10, 0.001)
    captured_ops: list[dict[str, Any]] = []
    orig_opt = hk_replay._optimize_tape

    def _spy(ops: list[dict[str, Any]], bufs: list[Any], *opt_args: Any, **opt_kwargs: Any) -> list[dict[str, Any]]:
        """Capture optimized ops for the rolled break-if-zero loop."""
        out = orig_opt(ops, bufs, *opt_args, **opt_kwargs)
        captured_ops.extend(out)
        return out

    hk_replay.clear()
    hk_replay._optimize_tape = _spy
    try:
        with hotkernels.enabled(replay=True):
            _loop_break(arr, 10, 0.001)
            _loop_break(arr, 10, 0.001)
            got_full = _loop_break(arr, 10, 0.001)
            got_early = _loop_break(arr_early, 10, 0.001)
            stats = hk_replay.stats()
    finally:
        hk_replay._optimize_tape = orig_opt
    assert _bits_equal(got_full, ref_full)
    assert _bits_equal(got_early, ref_early)
    assert stats["hits"] >= 2
    assert stats["runtime_fallbacks"] == 0
    assert _replay.OP_LOOP_BREAK_IF_ZERO in {op["opcode"] for op in captured_ops}

    ref_ret = _loop_return(arr, 10, 1.0)
    hk_replay.clear()
    with hotkernels.enabled(replay=True):
        _loop_return(arr, 10, 1.0)
        _loop_return(arr, 10, 1.0)
        got_ret = _loop_return(arr, 10, 1.0)
    assert got_ret == ref_ret


def test_where_bitmask_lowering_and_exactness() -> None:
    """`np.where(x > c, a, b)` compiles to `OP_BM_CMP_SCALAR` + `OP_BM_WHERE` when not register-fused."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal(512)
    a = rng.standard_normal(512)
    b = rng.standard_normal(512)

    def _fn(xv: np.ndarray, av: np.ndarray, bv: np.ndarray) -> np.ndarray:
        return np.where(xv > 0.25, av, bv)

    _assert_replay_matches(
        _fn,
        x,
        a,
        b,
        expected_opcodes=(_replay.OP_BM_CMP_SCALAR, _replay.OP_BM_WHERE),
    )


def _mandelbrot_with_reshape() -> Callable[..., Any]:
    """Give NPBench's `mandelbrot2` with `reshape` in the place of its assignment to `shape`.

    NumPy 2.5 warns about the assignment on each call, and a call that warns is not replayed.

    Returns:
        The function.
    """
    source = (_NPBENCH_DIR / "mandelbrot2_numpy.py").read_text()
    old = "Xi.shape = Yi.shape = C.shape = xn * yn"
    assert source.count(old) == 1
    scope: dict[str, Any] = {"__name__": "mandelbrot2_reshaped"}
    new = "Xi, Yi, C = Xi.reshape(xn * yn), Yi.reshape(xn * yn), C.reshape(xn * yn)"
    exec(compile(source.replace(old, new), "mandelbrot2_reshaped.py", "exec"), scope)  # noqa: S102
    return scope["mandelbrot"]


def test_azimint_naive_and_mandelbrot2_replay_end_to_end() -> None:
    """Full `azimint_naive` and `mandelbrot2` (including fast-escaping region) replay bit-exact."""
    import azimint_naive_numpy as az

    mandelbrot = _mandelbrot_with_reshape()

    rng = np.random.default_rng(42)
    data = rng.standard_normal(20_000)
    radius = rng.uniform(0.0, 10.0, 20_000)

    _assert_replay_matches(
        az.azimint_naive,
        data,
        radius,
        100,
        expected_opcodes=(_replay.OP_BM_CMP_RANGE, _replay.OP_BM_COMPRESS, _replay.OP_LOOP_BEGIN),
    )

    # Standard 120x120 region compiles as a rolled loop with all bitmask/scatter ops and zero OP_ROTATE.
    _assert_replay_matches(
        mandelbrot,
        -2.0, 0.5, -1.25, 1.25, 120, 120, 40, 2.0,
        expected_opcodes=(
            _replay.OP_MGRID_2D,
            _replay.OP_LOOP_BREAK_IF_ZERO,
            _replay.OP_BM_CMP_SCALAR,
            _replay.OP_BM_SCATTER_2D,
            _replay.OP_BM_NOT,
            _replay.OP_BM_COMPRESS,
        ),
        forbidden_opcodes=(_replay.OP_ROTATE,),
    )

    # Fast-escaping region where `len(Z)` hits 0 early matches NumPy bit-exact.
    ref_fast = mandelbrot(0.4, 1.0, 0.4, 1.0, 64, 64, 40, 2.0)
    with hotkernels.enabled(replay=True):
        got_fast = mandelbrot(0.4, 1.0, 0.4, 1.0, 64, 64, 40, 2.0)
    assert _bits_equal(got_fast, ref_fast)
