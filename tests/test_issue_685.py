"""Regression tests for all 12 bugs in GitHub issue #685.

Covers:
- Bug 1: `async_dispatch=True` with `Constant`, `Broadcast`, and compressed operands.
- Bug 2: In-place operators on large `Constant`, `Arange`, and `Bitmask` arrays
  with live `reshape`/`ravel`/`broadcast_to` views, list RHS, `@=`, and
  `np.asarray` view aliasing.
- Bug 3: Generalized ufuncs (`@`, `vecdot`, `matvec`, `vecmat`) never treated as elementwise.
- Bug 4: `_slice_operand` / `_replay_tail` with `Constant` and compressed operands on FP faults.
- Bug 5: `_BitmaskRangeGroup`, `_BitmaskCmpGroup`, `_BitmaskOpGroup` releasing references after `run()`.
- Bug 6: NEP-50 promotion for `Constant` + Python scalar comparisons and unsigned bitwise/shift ops.
- Bug 7: `np.arange` negative steps on unsigned dtypes, full dtype resolution
  matching NumPy across scalar types, and exact length with mixed float or
  large integer scalar arguments.
- Bug 8: Excluding `np.power` and `np.float_power` from dense + `Constant` scalar substitution.
- Bug 9: `np.full` / `np.full_like` casting, warnings (emitted once at
  creation), exceptions, empty shapes, `-0.0`, and NaN payloads.
- Bug 10: `float16` exact integer saturation limit in `_sym_exact_const_sum`.
- Bug 11: Unguarded reads in `bm_maskfill` and `bm_where` on empty masks / `n == 0`.
- Bug 12: `np.unique` on float `RLE` mixing `-0.0`/`+0.0` or distinct NaN bit patterns.
"""
from __future__ import annotations

import itertools
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

import hotkernels
import hotkernels.lazy as lazy
from hotkernels import environment
from hotkernels.lazy import array, compressed, fuse, namespace
from hotkernels.lazy.compressed import Arange, Broadcast, Constant, RLE, RepKind
from hotkernels.lazy.graph import Node

real_np = np
lazy_array = array

# Array lengths >= `fuse.MIN_ELEMENTS` (32,768) so lazy symbolic/compressed/bitmask paths activate.
LARGE_N = 50_000
# 2D matrix shape matching `LARGE_N` elements.
SHAPE_2D = (100, 500)
# Square matrix side length for `@=` tests (`100 * 100 * 8 = 80,000 >= 32,768`).
MAT_SIDE = 100
# `at_once_below` threshold matching typical default configuration.
AT_ONCE_LIMIT = 64
# Non-canonical quiet NaN payload used to verify bit preservation.
NAN_PAYLOAD_BITS = real_np.uint64(0x7FF8000000001234)
# Sign bit pattern of IEEE-754 float64 `-0.0`.
NEG_ZERO_F64_BITS = 0x8000000000000000
# Matrix dimension whose element count (200 * 200 = 40,000) exceeds `fuse.MIN_ELEMENTS`.
MAT_N = 200
# Per-run repeat count for Bug 12 (3 * 20,000 = 60,000 >= `fuse.MIN_ELEMENTS`).
RLE_REPEAT = 20_000
# Index injected with 0.0 to force division-by-zero tail replay in Bug 4.
FAULT_INDEX = 40_000
# Exact integer precision ceiling for IEEE 754 binary16 (2^11 = 2048).
F16_EXACT_LIMIT = 2048
# Row count exceeding `F16_EXACT_LIMIT` so `float16` sum saturates at 2048.0.
F16_SAT_ROWS = 3000
F16_SAT_COLS = 40
# Loop shape and step count for Bug 5 retention test (each float64 array is 8 MB; 100 steps = 800 MB churn).
LOOP_SHAPE = (1000, 1000)
LOOP_STEPS = 100
# Generous maximum RSS growth (MB) allowed for the 100-step `np.where` loop under bitmasks.
MAX_LOOP_RSS_GROWTH_MB = 300
# Size above `fuse.MIN_ELEMENTS` so lazy bitmask planning is active.
LAZY_SIZE = fuse.MIN_ELEMENTS + 123
# Lengths exercising empty, single-element, partial tail, full word, and multi-word paths.
BITMASK_LENGTHS = (0, 1, 63, 64, 65, 130)
# Dtypes accepted by the Python `bitmask_maskfill` wrapper.
PY_MASKFILL_DTYPES = (np.int32, np.float32, np.int64, np.float64)
# Path to `_bitmask.c` and its header directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
FUSED_C_DIR = REPO_ROOT / "hotkernels" / "src" / "hotkernels" / "_fused"
BITMASK_C = FUSED_C_DIR / "_bitmask.c"

def _as_array(obj):
    """Unwrap a `LazyArray` to its dense `ndarray`, leaving plain NumPy objects untouched.

    Args:
        obj: A `LazyArray`, `np.ndarray`, or NumPy scalar.

    Returns:
        The underlying `np.ndarray` or scalar.
    """
    return obj.gather() if hasattr(obj, "gather") else obj


def _assert_bits_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays match in dtype, shape, values (with NaNs equal), and float sign bits.

    Args:
        actual: Array produced under the lazy layer.
        expected: Reference array produced by plain NumPy.
    """
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    if expected.dtype.kind == "f":
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def _capture_warnings(fn):
    """Run `fn()` and return `(result, list_of_warning_category_and_message)`.

    Args:
        fn: Zero-argument callable to execute.

    Returns:
        Pair `(value, captured)` where `captured` holds `(category_name, str(message))` tuples.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn()
    return value, [(w.category.__name__, str(w.message)) for w in caught]


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    """Reset lazy fusion and package hooks around each test."""
    hotkernels.replay.disable()
    hotkernels.replay.clear()
    fuse.disable()
    hotkernels.uninstall()
    yield
    hotkernels.replay.disable()
    hotkernels.replay.clear()
    fuse.disable()
    hotkernels.uninstall()


@pytest.fixture
def core_mode(request: pytest.FixtureRequest) -> Iterator[str]:
    """Run a lazy test under either the pure-Python node builder or the C core.

    Args:
        request: Pytest fixture request supplying `"python"` or `"c"`.

    Yields:
        The active core mode name.
    """
    mode = request.param
    before = array._core
    if mode == "c":
        if before is None:
            pytest.skip("hotkernels._core is not built")
        array.use_core(before)
    else:
        array.use_core(None)
    try:
        yield mode
    finally:
        array.use_core(before)


# ---------------------------------------------------------------------------
# Bug 1: async_dispatch=True with Constant / Broadcast / compressed operands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug1_async_dispatch_symbolic_operands(core_mode: str) -> None:
    """Async dispatch handles Constant, Broadcast, Arange, and slice stores without TypeError."""
    del core_mode
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(async_dispatch=True, symbolic=True, bitmasks=True, compressed_ops=True)
    lnp = hotkernels.get_lazy()
    rng = np.random.default_rng(1)
    x0 = rng.standard_normal(LARGE_N)

    # loss: np.mean((x - np.zeros(x.shape)) ** 2)
    x = lnp.array(x0)
    loss = lnp.mean((x - lnp.zeros(x.shape)) ** 2)
    assert np.isclose(float(loss), float(np.mean((x0 - np.zeros(x0.shape)) ** 2)), rtol=0.0, atol=1e-12)

    # total: acc = np.zeros(x.shape); for k in range(3): acc += x * float(k); return np.sum(acc)
    x = lnp.array(x0)
    acc = lnp.zeros(x.shape)
    for k in range(3):
        acc += x * float(k)
    total = lnp.sum(acc)
    ref_acc = np.zeros(x0.shape)
    for k in range(3):
        ref_acc += x0 * float(k)
    assert np.isclose(float(total), float(np.sum(ref_acc)), rtol=0.0, atol=1e-12)

    # activation: np.exp(x * 0.5 + np.ones(x.shape))
    x = lnp.array(x0)
    act = lnp.exp(x * 0.5 + lnp.ones(x.shape))
    np.testing.assert_allclose(act.gather(), np.exp(x0 * 0.5 + np.ones(x0.shape)), rtol=1e-14, atol=0.0)

    # broadcast_to, full, ones_like, arange, and slice stores
    b_src = np.linspace(-1.0, 1.0, 500)
    b = lnp.broadcast_to(lnp.array(b_src), (100, 500))
    f = lnp.full((100, 500), 2.5)
    ol = lnp.ones_like(f)
    out = lnp.zeros((100, 500))
    out[:] = b + f - ol
    ref_out = np.broadcast_to(b_src, (100, 500)) + np.full((100, 500), 2.5) - np.ones((100, 500))
    _assert_bits_equal(out.gather(), ref_out)

    r = lnp.arange(LARGE_N, dtype=np.float64)
    y = lnp.array(x0)
    s_out = lnp.zeros(LARGE_N)
    s_out[10:] = y[10:] + r[10:] * 0.01
    ref_s = np.zeros(LARGE_N)
    ref_s[10:] = x0[10:] + np.arange(LARGE_N, dtype=np.float64)[10:] * 0.01
    _assert_bits_equal(s_out.gather(), ref_s)


def test_bug1_async_resolve_and_check_commit_guards() -> None:
    """`_async_resolve_source` and `_async_check_commit` reject non-dense and non-real operands."""
    const = Constant(np.float64(1.0), (LARGE_N,), np.dtype(np.float64), LARGE_N)
    sym_node = Node(1, "ones", None, (), {}, (LARGE_N,), np.dtype(np.float64), value=const, rep=int(RepKind.SYMBOLIC))
    stale_dense_node = Node(2, "ones", None, (), {}, (LARGE_N,), np.dtype(np.float64), value=const, rep=int(RepKind.DENSE))

    with fuse._ASYNC_LOCK:
        assert fuse._async_resolve_source(sym_node, {}) == (None, False, False)
        assert fuse._async_resolve_source(stale_dense_node, {}) == (None, False, False)
        assert fuse._async_resolve_source(const, {}) == (None, False, False)
        assert fuse._async_resolve_source(complex(1.0, 2.0), {}) == (None, False, False)
        assert fuse._async_resolve_source(np.array(1.0 + 2.0j), {}) == (None, False, False)
        assert fuse._async_resolve_source("bad", {}) == (None, False, False)
        assert fuse._async_resolve_source(3, {}) == (3.0, True, False)
        assert fuse._async_resolve_source(True, {}) == (1.0, True, False)
        assert fuse._async_resolve_source(np.array(2.5), {}) == (2.5, True, False)
        assert fuse._async_resolve_source(np.array(np.int32(4)), {}) == (4.0, True, False)

    # ViewOf over a symbolic node must bail BEFORE calling `source.of(old.value)`.
    class _ExplodingViewOf(fuse.ViewOf):
        """ViewOf subclass that fails loudly if `of()` is invoked on a non-dense node."""

        def of(self, array: np.ndarray) -> np.ndarray:
            """Raise unconditionally to verify callers reject non-dense bases first."""
            raise AssertionError("source.of must not be called on a non-dense base")

    view = _ExplodingViewOf(sym_node, ())
    with fuse._ASYNC_LOCK:
        assert fuse._async_resolve_source(view, {}) == (None, False, False)

    # `_async_check_commit` must reject symbolic/compressed bases.
    write_root = Node(3, "x = y", None, (sym_node,), {}, (LARGE_N,), np.dtype(np.float64))
    dummy_group = fuse._Group(None, (), 1, (), [sym_node], [], 0, fuse.Result.STORE, view, (LARGE_N,))
    assert fuse._async_check_commit(write_root, dummy_group) == (None, None)


# ---------------------------------------------------------------------------
# Bug 3: Generalized ufuncs (`np.matmul`, `vecdot`, `matvec`, `vecmat`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug3_gufuncs_not_treated_as_elementwise(core_mode: str) -> None:
    """Generalized ufuncs with Constant/symbolic operands never take elementwise ufunc fast paths."""
    del core_mode
    assert fuse.enable(symbolic=True, bitmasks=True, compressed_ops=True)
    lnp = hotkernels.get_lazy()
    rng = np.random.default_rng(3)
    a0 = rng.standard_normal((MAT_N, MAT_N))
    w0 = rng.standard_normal(MAT_N)
    k0 = rng.standard_normal((MAT_N, MAT_N))

    a = lnp.array(a0)
    w = lnp.array(w0)
    k = lnp.array(k0)
    ones_mat = lnp.ones((MAT_N, MAT_N))
    ones_vec = lnp.ones(MAT_N)

    np.testing.assert_allclose((ones_mat @ a).gather(), np.ones((MAT_N, MAT_N)) @ a0, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose((a @ ones_mat).gather(), a0 @ np.ones((MAT_N, MAT_N)), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose((ones_mat @ ones_mat).gather(), np.ones((MAT_N, MAT_N)) @ np.ones((MAT_N, MAT_N)), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(_as_array(ones_vec @ w), np.ones(MAT_N) @ w0, rtol=1e-13, atol=1e-13)

    one = lnp.ones((MAT_N, MAT_N)) / MAT_N
    centred = k - one @ k - k @ one + one @ k @ one
    ref_one = np.ones((MAT_N, MAT_N)) / MAT_N
    ref_centred = k0 - ref_one @ k0 - k0 @ ref_one + ref_one @ k0 @ ref_one
    np.testing.assert_allclose(_as_array(centred), ref_centred, rtol=1e-12, atol=1e-12)

    if hasattr(np, "vecdot"):
        b0 = rng.standard_normal((MAT_N, MAT_N))
        np.testing.assert_allclose(_as_array(lnp.vecdot(ones_mat, lnp.array(b0))),
                                   np.vecdot(np.ones((MAT_N, MAT_N)), b0), rtol=1e-13, atol=1e-13)
    if hasattr(np, "matvec"):
        np.testing.assert_allclose(_as_array(lnp.matvec(ones_mat, w)),
                                   np.matvec(np.ones((MAT_N, MAT_N)), w0), rtol=1e-13, atol=1e-13)
    if hasattr(np, "vecmat"):
        np.testing.assert_allclose(_as_array(lnp.vecmat(ones_vec, a)),
                                   np.vecmat(np.ones(MAT_N), a0), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Bug 4: `_replay_tail` / `_slice_operand` with Constant and compressed operands
# ---------------------------------------------------------------------------


def test_bug4_slice_operand_compressed_descriptors() -> None:
    """`_slice_operand` handles Constant (including broadcast axes), Broadcast, and Arange."""
    neg_zero = np.float64(-0.0)
    c_neg = Constant(neg_zero, (100, 1), np.dtype(np.float64), 100)
    sliced_c = fuse._slice_operand(c_neg, (slice(10, 25), slice(0, 50)), 2)
    assert type(sliced_c) is np.ndarray
    assert sliced_c.shape == (15, 1)
    assert sliced_c.dtype == np.float64
    assert np.all(np.signbit(sliced_c))

    c_scalar = Constant(np.float32(3.5), (), np.dtype(np.float32), 1)
    sliced_0d = fuse._slice_operand(c_scalar, (slice(0, 10),), 1)
    assert type(sliced_0d) is np.ndarray
    assert sliced_0d.shape == ()
    assert sliced_0d.dtype == np.float32
    assert float(sliced_0d) == 3.5

    nan_bits = np.uint64(0x7FF8_0000_0000_1234).view(np.float64)
    c_nan = Constant(nan_bits, (20,), np.dtype(np.float64), 20)
    sliced_nan = fuse._slice_operand(c_nan, (slice(5, 9),), 1)
    assert sliced_nan.shape == (4,)
    assert np.all(sliced_nan.view(np.uint64) == np.uint64(0x7FF8_0000_0000_1234))

    src = np.arange(50, dtype=np.float64)
    b = Broadcast(src, (20, 50))
    sliced_b = fuse._slice_operand(b, (slice(2, 7), slice(10, 15)), 2)
    _assert_bits_equal(sliced_b, np.broadcast_to(src, (20, 50))[2:7, 10:15])

    ar = Arange(0, 100, 2, (50,), np.dtype(np.int64))
    sliced_ar = fuse._slice_operand(ar, (slice(5, 12),), 1)
    _assert_bits_equal(sliced_ar, np.arange(0, 100, 2, dtype=np.int64)[5:12])


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug4_replay_tail_with_constant_and_broadcast(core_mode: str) -> None:
    """Tail replay on division-by-zero and overflow handles Constant and Broadcast operands exactly."""
    del core_mode
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(symbolic=True, bitmasks=True, compressed_ops=True)
    lnp = hotkernels.get_lazy()
    rng = np.random.default_rng(4)
    p0 = rng.uniform(0.1, 0.9, LARGE_N)
    d0 = rng.uniform(0.5, 2.0, LARGE_N)
    d0[FAULT_INDEX] = 0.0

    def _odds_ref():
        weights = np.ones_like(p0)
        z = np.log(p0)
        return weights * z / d0

    def _odds_lazy():
        p = lnp.array(p0)
        d = lnp.array(d0)
        weights = lnp.ones_like(p)
        z = lnp.log(p)
        return (weights * z / d).gather()

    ref_odds, ref_w = _capture_warnings(_odds_ref)
    got_odds, got_w = _capture_warnings(_odds_lazy)
    _assert_bits_equal(got_odds, ref_odds)
    assert got_w == ref_w

    def _relax_ref():
        x = np.array(p0)
        x[:] = (np.ones(LARGE_N) - x) / d0
        return x

    def _relax_lazy():
        p = lnp.array(p0)
        d = lnp.array(d0)
        x = lnp.array(p)
        x[:] = (lnp.ones(LARGE_N) - x) / d
        return x.gather()

    ref_relax, ref_rw = _capture_warnings(_relax_ref)
    got_relax, got_rw = _capture_warnings(_relax_lazy)
    _assert_bits_equal(got_relax, ref_relax)
    assert got_rw == ref_rw

    # Broadcast operand on div-by-zero tail replay
    p2 = p0.reshape(200, 250)
    d2 = d0.reshape(200, 250)
    row0 = rng.uniform(1.0, 2.0, 250)

    def _bcast_ref():
        return (np.broadcast_to(row0, p2.shape) * p2) / d2

    def _bcast_lazy():
        return ((lnp.broadcast_to(lnp.array(row0), p2.shape) * lnp.array(p2)) / lnp.array(d2)).gather()

    ref_bc, ref_bw = _capture_warnings(_bcast_ref)
    got_bc, got_bw = _capture_warnings(_bcast_lazy)
    _assert_bits_equal(got_bc, ref_bc)
    assert got_bw == ref_bw

    # Overflow tail replay with Constant
    s0 = np.ones(LARGE_N)
    s0[FAULT_INDEX] = 1e10

    def _ovf_ref():
        return np.full(LARGE_N, 1e308) * s0 * 2.0

    def _ovf_lazy():
        return (lnp.full(LARGE_N, 1e308) * lnp.array(s0) * 2.0).gather()

    ref_ovf, ref_ow = _capture_warnings(_ovf_ref)
    got_ovf, got_ow = _capture_warnings(_ovf_lazy)
    _assert_bits_equal(got_ovf, ref_ovf)
    assert got_ow == ref_ow


# ---------------------------------------------------------------------------
# Bug 5: Bitmask groups release references after `run()` succeeds
# ---------------------------------------------------------------------------


def test_bug5_bitmask_groups_clear_refs_on_success_only() -> None:
    """Bitmask groups clear retained references when `run()` returns True, not when it returns False."""
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    assert fuse.enable(bitmasks=True)
    x = np.linspace(-1.0, 1.0, LARGE_N)

    # 1. _BitmaskRangeGroup: success clears sources, members, arr_arg, c1, c2.
    m_node = Node(10, "x > 0", np.greater, (x, 0.0), {}, x.shape, np.dtype(np.bool_))
    rg = fuse._BitmaskRangeGroup(x, 0, 0.0, 2, 0.5, 0, x.shape, [m_node])
    assert rg.run(m_node)
    assert rg.sources == ()
    assert rg.members == ()
    assert rg.arr_arg is None and rg.c1 is None and rg.c2 is None

    # Failure must keep `members` intact so `evaluate._planned` can run declined members.
    bad_arr = np.zeros(4, dtype=np.float64)
    m_fail = Node(11, "bad > 0", np.greater, (bad_arr, 0.0), {}, x.shape, np.dtype(np.bool_))
    rg_fail = fuse._BitmaskRangeGroup(bad_arr, 0, 0.0, 2, 0.5, 0, x.shape, [m_node])
    assert not rg_fail.run(m_fail)
    assert rg_fail.members == (m_node,)

    # 2. _BitmaskCmpGroup: success clears sources, members, a, b.
    c_node = Node(12, "x > 0", np.greater, (x, 0.0), {}, x.shape, np.dtype(np.bool_))
    cg = fuse._BitmaskCmpGroup("scalar", x, 0.0, 0, x.shape)
    assert cg.run(c_node)
    assert cg.sources == ()
    assert cg.members == ()
    assert cg.a is None and cg.b is None

    c_fail = Node(13, "bad > 0", np.greater, (bad_arr, 0.0), {}, x.shape, np.dtype(np.bool_))
    cg_fail = fuse._BitmaskCmpGroup("scalar", bad_arr, 0.0, 0, x.shape)
    assert not cg_fail.run(c_fail)
    assert cg_fail.sources == (bad_arr,)

    # 3. _BitmaskOpGroup: success clears sources and members.
    src_mask = Node(14, "mask", None, (), {}, x.shape, np.dtype(np.bool_), value=c_node.value, rep=int(RepKind.BITMASK))
    op_node = Node(15, "any", np.any, (src_mask,), {}, (), np.dtype(np.bool_))
    og = fuse._BitmaskOpGroup(op_node)
    assert og.run(op_node)
    assert og.sources == ()
    assert og.members == ()

    bad_op = Node(16, "sum", np.sum, (Node(17, "d", None, (), {}, (4,), np.dtype(np.float64), value=bad_arr),), {}, (), np.dtype(np.float64))
    og_fail = fuse._BitmaskOpGroup(bad_op)
    assert not og_fail.run(bad_op)
    assert len(og_fail.sources) == 1


def test_bug5_where_loop_rss_bounded() -> None:
    """100-step `np.where` loop under `bitmasks=True` keeps peak RSS bounded (no multi-GB leak)."""
    if environment.unsupported_reason() is not None:
        pytest.skip("hotkernels unsupported here")
    script = (
        "import resource, numpy as np, hotkernels\n"
        "from hotkernels.lazy import fuse\n"
        "assert fuse.enable(bitmasks=True)\n"
        "lnp = hotkernels.get_lazy()\n"
        f"x = lnp.linspace(-1.0, 1.0, {LOOP_SHAPE[0] * LOOP_SHAPE[1]}).reshape({LOOP_SHAPE!r})\n"
        "for _ in range(2):\n"
        "    x = lnp.where(x > 0, x * 0.9, x + 0.1)\n"
        "baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        f"for _ in range({LOOP_STEPS}):\n"
        "    x = lnp.where(x > 0, x * 0.9, x + 0.1)\n"
        "s = float(lnp.sum(x))\n"
        "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "print(f'{baseline},{peak},{s}')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    base_s, peak_s, _ = proc.stdout.strip().split(",")
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    growth_mb = (int(peak_s) - int(base_s)) / divisor
    assert growth_mb < MAX_LOOP_RSS_GROWTH_MB, f"RSS grew by {growth_mb:.1f} MB during 100-step np.where loop"


# ---------------------------------------------------------------------------
# Bug 6: Constant + scalar NEP-50 promotion & integer bitwise/shift ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug6_constant_scalar_nep50_and_uint64_bitwise(core_mode: str) -> None:
    """Constant + scalar comparisons, bitwise ops, shifts, and overflow match NumPy NEP-50 rules."""
    del core_mode
    assert fuse.enable(symbolic=True, bitmasks=True)
    lnp = hotkernels.get_lazy()

    w = lnp.full(LARGE_N, 0.7, dtype=np.float32)
    ref_w = np.full(LARGE_N, 0.7, dtype=np.float32)
    _assert_bits_equal((w < 0.7).gather(), ref_w < 0.7)
    assert not bool(np.any((w < 0.7).gather()))
    _assert_bits_equal((w < np.float64(0.7)).gather(), ref_w < np.float64(0.7))
    assert bool(np.all((w < np.float64(0.7)).gather()))
    _assert_bits_equal((0.7 > w).gather(), 0.7 > ref_w)
    _assert_bits_equal((np.float64(0.7) > w).gather(), np.float64(0.7) > ref_w)

    u = lnp.full(LARGE_N, 5, dtype=np.uint64)
    ref_u = np.full(LARGE_N, 5, dtype=np.uint64)
    _assert_bits_equal((u & 3).gather(), ref_u & 3)
    _assert_bits_equal((u << 1).gather(), ref_u << 1)
    _assert_bits_equal((3 & u).gather(), 3 & ref_u)

    # Overflowing Python int added to uint8 must raise OverflowError just like NumPy.
    b = lnp.full(LARGE_N, 1, dtype=np.uint8)
    with pytest.raises(OverflowError):
        _ = (b + 300).gather()


# ---------------------------------------------------------------------------
# Bug 8: `np.power` / `np.float_power` excluded from Constant scalar substitution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug8_power_constant_bit_exact(core_mode: str) -> None:
    """`np.power` and `np.float_power` with a `Constant` operand match dense NumPy bit-for-bit."""
    del core_mode
    assert fuse.enable(symbolic=True, bitmasks=True)
    lnp = hotkernels.get_lazy()
    rng = np.random.default_rng(8)
    d0 = rng.uniform(0.1, 10.0, LARGE_N)
    d = lnp.array(d0)

    for fn in (np.power, np.float_power):
        lnp_fn = getattr(lnp, fn.__name__)
        for exp_val in (2.0, 0.5):
            got = lnp_fn(d, lnp.full(LARGE_N, exp_val)).gather()
            ref = fn(d0, np.full(LARGE_N, exp_val))
            _assert_bits_equal(got, ref)
        got_rev = lnp_fn(lnp.full(LARGE_N, 2.0), d).gather()
        ref_rev = fn(np.full(LARGE_N, 2.0), d0)
        _assert_bits_equal(got_rev, ref_rev)


# ---------------------------------------------------------------------------
# Bug 10: `float16` exact integer saturation limit in `_sym_exact_const_sum`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug10_float16_constant_sum_saturation(core_mode: str) -> None:
    """Constant `float16` sums saturate at 2048.0 instead of computing exact unbounded integer products."""
    del core_mode
    assert fuse.enable(symbolic=True)
    lnp = hotkernels.get_lazy()

    ones_2d = lnp.ones((F16_SAT_ROWS, F16_SAT_COLS), dtype=np.float16)
    got_axis = lnp.sum(ones_2d, axis=0).gather()
    ref_axis = np.sum(np.ones((F16_SAT_ROWS, F16_SAT_COLS), dtype=np.float16), axis=0)
    _assert_bits_equal(got_axis, ref_axis)
    assert np.all(got_axis == np.float16(F16_EXACT_LIMIT))

    got_full = lnp.sum(lnp.ones(F16_SAT_ROWS, dtype=np.float16))
    ref_full = np.sum(np.ones(F16_SAT_ROWS, dtype=np.float16))
    assert np.float16(got_full) == ref_full

    got_over_one = lnp.sum(lnp.ones(F16_EXACT_LIMIT + 1, dtype=np.float16))
    assert np.float16(got_over_one) == np.float16(F16_EXACT_LIMIT)

    got_boundary = lnp.sum(lnp.ones(F16_EXACT_LIMIT, dtype=np.float16))
    assert np.float16(got_boundary) == np.float16(F16_EXACT_LIMIT)

    # Direct checks for float16, float32, float64, and unsupported float dtypes.
    ok_16_exact, val_16 = fuse._sym_exact_const_sum(Constant(np.float16(1.0), (F16_EXACT_LIMIT,), np.dtype(np.float16), F16_EXACT_LIMIT), np.dtype(np.float16))
    assert ok_16_exact and val_16 == np.float16(F16_EXACT_LIMIT)
    ok_16_over, val_16_over = fuse._sym_exact_const_sum(Constant(np.float16(1.0), (F16_EXACT_LIMIT + 1,), np.dtype(np.float16), F16_EXACT_LIMIT + 1), np.dtype(np.float16))
    assert not ok_16_over and val_16_over is None

    ok_32_exact, val_32 = fuse._sym_exact_const_sum(Constant(np.float32(1.0), (100_000,), np.dtype(np.float32), 100_000), np.dtype(np.float32))
    assert ok_32_exact and val_32 == np.float32(100_000.0)
    ok_32_over, val_32_over = fuse._sym_exact_const_sum(Constant(np.float32(1.0), ((1 << 24) + 1,), np.dtype(np.float32), (1 << 24) + 1), np.dtype(np.float32))
    assert not ok_32_over and val_32_over is None

    ok_64_exact, val_64 = fuse._sym_exact_const_sum(Constant(np.float64(2.0), (100_000,), np.dtype(np.float64), 100_000), np.dtype(np.float64))
    assert ok_64_exact and val_64 == np.float64(200_000.0)

    if np.dtype(np.longdouble) != np.dtype(np.float64):
        ok_ld, val_ld = fuse._sym_exact_const_sum(
            Constant(np.longdouble(1.0), (10,), np.dtype(np.longdouble), 10),
            np.dtype(np.longdouble),
        )
        assert not ok_ld and val_ld is None

    # A float16 fill that cannot be represented exactly as int <= 2048 returns (False, None).
    ok_16_big_fill, val_16_big_fill = fuse._sym_exact_const_sum(
        Constant(np.float16(4096.0), (2,), np.dtype(np.float16), 2),
        np.dtype(np.float16),
    )
    assert not ok_16_big_fill and val_16_big_fill is None


# ---------------------------------------------------------------------------
# Bug 12: `np.unique` of float `RLE` mixing `-0.0` / `+0.0` or distinct NaNs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug12_rle_unique_signed_zeros_and_nans(dtype: type[np.floating], core_mode: str) -> None:
    """`np.unique` on float `RLE` falls back to dense when `-0.0` and `+0.0` or multiple NaNs appear."""
    del core_mode
    vals = np.array([1.0, -0.0, 0.0], dtype=dtype)
    ref_dense = np.repeat(vals, RLE_REPEAT)
    ref_u = np.unique(ref_dense)
    ref_uc, ref_cnt = np.unique(ref_dense, return_counts=True)

    # `_eval_rle_node` must decline the O(R) shortcut when both `-0.0` and `+0.0` appear.
    run_ends = np.cumsum(np.full(3, RLE_REPEAT, dtype=np.int64), dtype=np.int64)
    r_mixed = RLE(vals, run_ends, (3 * RLE_REPEAT,), 3 * RLE_REPEAT)
    u_mixed = Node(90, "unique", np.unique, (r_mixed,), {}, (2,), np.dtype(dtype))
    assert not fuse._eval_rle_node(u_mixed)
    uc_mixed = Node(91, "unique", np.unique, (r_mixed,), {"return_counts": True}, (2,), np.dtype(dtype))
    assert not fuse._eval_rle_node(uc_mixed)

    # Uniform zero sign still takes the O(R) shortcut and preserves the exact sign bit.
    for z in (-0.0, 0.0):
        same_vals = np.array([1.0, z, z], dtype=dtype)
        r_same = RLE(same_vals, run_ends, (3 * RLE_REPEAT,), 3 * RLE_REPEAT)
        u_same = Node(92, "unique", np.unique, (r_same,), {}, (2,), np.dtype(dtype))
        assert fuse._eval_rle_node(u_same)
        _assert_bits_equal(u_same.value, np.unique(same_vals))

    # End-to-end check with `encode_rle` (exercises `RepKind.RLE` through `_eval_rle_node`).
    assert fuse.enable(compressed_ops=True, symbolic=True, bitmasks=True)
    lnp = hotkernels.get_lazy()
    r = lazy.encode_rle(ref_dense)
    assert r._node.rep == RepKind.RLE
    got_u = _as_array(lnp.unique(r))
    assert got_u.dtype == ref_u.dtype
    np.testing.assert_array_equal(got_u, ref_u)

    got_uc_obj, got_cnt_obj = lnp.unique(r, return_counts=True)
    got_uc = _as_array(got_uc_obj)
    got_cnt = _as_array(got_cnt_obj)
    assert got_uc.dtype == ref_uc.dtype
    np.testing.assert_array_equal(got_uc, ref_uc)
    _assert_bits_equal(got_cnt, ref_cnt)

    # Distinct NaN bit patterns in an RLE node must also decline O(R) shortcut.
    if dtype is np.float64:
        nan_a = np.uint64(0x7FF8_0000_0000_0001).view(np.float64)
        nan_b = np.uint64(0x7FF8_0000_0000_0002).view(np.float64)
        nan_vals = np.array([nan_a, nan_b], dtype=np.float64)
        r_nan = RLE(nan_vals, np.array([RLE_REPEAT, 2 * RLE_REPEAT], dtype=np.int64), (2 * RLE_REPEAT,), 2 * RLE_REPEAT)
        u_node = Node(99, "unique", np.unique, (r_nan,), {}, (2,), np.dtype(np.float64))
        assert not fuse._eval_rle_node(u_node)

def _value(obj: Any) -> Any:
    """Return the scalar or array value from a `LazyArray` or bare NumPy object.

    Args:
        obj: A `LazyArray`, `np.ndarray`, or NumPy scalar.

    Returns:
        The underlying value after calling `.gather()` when present.
    """
    return obj.gather() if hasattr(obj, "gather") else obj


@pytest.fixture()
def lazy_np():
    """Enable symbolic and bitmask lazy execution for one test and restore state.

    Yields:
        The `get_lazy()` stand-in module.
    """
    fuse.enable(symbolic=True, bitmasks=True)
    try:
        yield lazy.get_lazy()
    finally:
        lazy_array.bare_arrays(False)
        lazy_array.at_once_below(0)
        fuse.disable()


# ---------------------------------------------------------------------------
# Bug 2: In-place operators with live views, list RHS, and `@=`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("maker_name,expected_sum", [
    ("zeros", 150_000.0),
    ("ones", 200_000.0),
    ("full", 250_000.0),
])
def test_bug2_constant_reshape_base_and_view_writes(lazy_np, maker_name: str, expected_sum: float) -> None:
    """Verify base and reshape-view in-place writes stay coherent on `Constant` arrays.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        maker_name: Name of the constant constructor (`zeros`, `ones`, or `full`).
        expected_sum: Expected sum after adding `3` to all `LARGE_N` elements.
    """
    def make() -> Any:
        """Construct the test constant array."""
        if maker_name == "full":
            return lazy_np.full(LARGE_N, 2.0)
        return getattr(lazy_np, maker_name)(LARGE_N)

    theta = make()
    assert theta._node.rep == compressed.RepKind.SYMBOLIC
    view = theta.reshape(*SHAPE_2D)
    theta += 3
    assert float(_value(view.sum())) == expected_sum
    assert float(_value(theta.sum())) == expected_sum

    theta2 = make()
    view2 = theta2.reshape(*SHAPE_2D)
    view2 += 3
    assert float(_value(view2.sum())) == expected_sum
    assert float(_value(theta2.sum())) == expected_sum


def test_bug2_constant_ravel_and_broadcast_aliasing(lazy_np) -> None:
    """Verify `ravel()`, `np.asarray(view)`, and `broadcast_to` alias properly across writes.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    theta = lazy_np.zeros(SHAPE_2D)
    flat = theta.ravel()
    theta += 3
    assert float(_value(flat.sum())) == 150_000.0
    assert float(_value(theta.sum())) == 150_000.0

    # `np.asarray(view)` before writing through `theta` must expose the shared buffer.
    theta_res = lazy_np.zeros(LARGE_N)
    view_res = theta_res.reshape(*SHAPE_2D)
    view_np = real_np.asarray(view_res)
    theta_res += 3
    assert float(view_np.sum()) == 150_000.0
    assert float(_value(view_res.sum())) == 150_000.0

    theta_bc = lazy_np.zeros(LARGE_N)
    bc_view = lazy_np.broadcast_to(theta_bc, (2, LARGE_N))
    bc_np = real_np.asarray(bc_view)
    theta_bc += 3
    assert float(bc_np.sum()) == 300_000.0
    assert float(_value(bc_view.sum())) == 300_000.0


@pytest.mark.parametrize("core_mode", ["python", "c"], indirect=True)
def test_bug2_expose_callers_compute_rebuilt_constant_views(core_mode: str) -> None:
    """Verify `gather()`, foreign ufuncs, and foreign array functions never pass `None` after `_expose()`."""
    del core_mode
    assert fuse.enable(symbolic=True, bitmasks=True)
    lnp = hotkernels.get_lazy()

    class _ForeignFuncProbe:
        """Minimal foreign object recording inputs passed to `__array_function__`."""

        def __init__(self) -> None:
            self.seen: list[Any] = []

        def __array_function__(self, func, types, args, kwargs):
            """Capture arguments handed off by the lazy layer."""
            self.seen.append((func, args, kwargs))
            return args[0]

    class _ForeignUfuncSink:
        """Minimal foreign object implementing `__array_ufunc__`."""

        def __init__(self) -> None:
            self.seen: list[Any] = []

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            """Capture ufunc inputs handed off by the lazy layer."""
            self.seen.append((ufunc, method, inputs, kwargs))
            return inputs[0]

    theta = lnp.zeros(LARGE_N)
    reshaped = theta.reshape(*SHAPE_2D)
    (gathered,) = lazy.gather(reshaped)
    assert type(gathered) is np.ndarray
    assert gathered.shape == SHAPE_2D
    assert float(gathered.sum()) == 0.0

    theta_bc = lnp.zeros(LARGE_N)
    bc = lnp.broadcast_to(theta_bc, (2, LARGE_N))
    (gathered_bc,) = lazy.gather(bc)
    assert type(gathered_bc) is np.ndarray
    assert gathered_bc.shape == (2, LARGE_N)

    theta_u = lnp.zeros(LARGE_N)
    reshaped_u = theta_u.reshape(*SHAPE_2D)
    ufunc_sink = _ForeignUfuncSink()
    got_u = np.add(reshaped_u, ufunc_sink)
    assert type(got_u) is np.ndarray
    assert ufunc_sink.seen and type(ufunc_sink.seen[0][2][0]) is np.ndarray

    theta_f = lnp.zeros(LARGE_N)
    reshaped_f = theta_f.reshape(*SHAPE_2D)
    func_sink = _ForeignFuncProbe()
    got_f = np.concatenate([reshaped_f, func_sink])
    assert isinstance(got_f, list)
    assert func_sink.seen and type(func_sink.seen[0][1][0][0]) is np.ndarray


def test_bug2_constant_at_once_below_and_short_rows(lazy_np) -> None:
    """Verify `Constant` writes with `at_once_below` active, including short rows.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    lazy_array.at_once_below(AT_ONCE_LIMIT)
    theta = lazy_np.zeros(LARGE_N)
    view = theta.reshape(*SHAPE_2D)
    pending_reader = view + 1.0
    theta += 3
    assert float(_value(pending_reader.sum())) == float(LARGE_N)
    assert float(_value(view.sum())) == 150_000.0
    view += 2
    assert float(_value(theta.sum())) == 250_000.0

    mat = lazy_np.zeros((10_000, 8))
    cols = mat[:, :2]
    cols += lazy_np.ones((10_000, 2))
    assert float(_value(mat.sum())) == 20_000.0
    assert float(_value(cols.sum())) == 20_000.0


def test_bug2_arange_views_and_list_rhs(lazy_np) -> None:
    """Verify in-place writes on `Arange` with reshape/ravel views and a Python list RHS.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    expected_add3 = int((real_np.arange(LARGE_N) + 3).sum())

    arr = lazy_np.arange(LARGE_N)
    assert arr._node.rep == compressed.RepKind.SYMBOLIC
    view = arr.reshape(*SHAPE_2D)
    view_np = real_np.asarray(view)
    arr += 3
    assert int(_value(view.sum())) == expected_add3
    assert int(_value(arr.sum())) == expected_add3
    assert int(view_np.sum()) == expected_add3

    arr_flat = lazy_np.arange(LARGE_N)
    flat = arr_flat.ravel()
    arr_flat += 3
    assert int(_value(flat.sum())) == expected_add3

    arr_view_write = lazy_np.arange(LARGE_N)
    view_write = arr_view_write.reshape(*SHAPE_2D)
    view_write += 3
    assert int(_value(arr_view_write.sum())) == expected_add3

    arr_list = lazy_np.arange(LARGE_N)
    arr_list += [1] * LARGE_N
    expected_list = real_np.arange(LARGE_N) + 1
    assert real_np.array_equal(arr_list.gather(), expected_list)


def test_bug2_bitmask_reshape_ravel_and_aliasing(lazy_np) -> None:
    """Verify in-place bitwise ops on computed `Bitmask` arrays with live views.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    rng = real_np.random.default_rng(0)
    x_raw = rng.standard_normal(LARGE_N)
    y_raw = rng.standard_normal(LARGE_N)
    x = lazy_np.asarray(x_raw)
    y = lazy_np.asarray(y_raw)

    for op_name, expected_mask in [
        ("ior", (x_raw > 0) | (y_raw > 0)),
        ("iand", (x_raw > 0) & (y_raw > 0)),
        ("ixor", (x_raw > 0) ^ (y_raw > 0)),
    ]:
        mask = x > 0
        other = y > 0
        # Evaluate `(mask & other).sum()` so `mask` settles as `RepKind.BITMASK`.
        _ = (mask & other).sum().gather()
        assert mask._node.rep == compressed.RepKind.BITMASK
        mv = mask.reshape(*SHAPE_2D)
        mv_np = real_np.asarray(mv)
        getattr(mask, f"__{op_name}__")(other)
        expected_sum = int(expected_mask.sum())
        assert int(_value(mask.sum())) == expected_sum
        assert int(_value(mv.sum())) == expected_sum
        assert int(mv_np.sum()) == expected_sum

    # View write and `ravel()` on a `Bitmask`.
    mask_v = x > 0
    other_v = y > 0
    _ = (mask_v & other_v).sum().gather()
    assert mask_v._node.rep == compressed.RepKind.BITMASK
    mv_v = mask_v.reshape(*SHAPE_2D)
    mv_v |= other_v.reshape(*SHAPE_2D)
    expected_or = int(((x_raw > 0) | (y_raw > 0)).sum())
    assert int(_value(mask_v.sum())) == expected_or
    assert int(_value(mv_v.sum())) == expected_or

    x2 = lazy_np.asarray(x_raw.reshape(*SHAPE_2D))
    y2 = lazy_np.asarray(y_raw.reshape(*SHAPE_2D))
    m2 = x2 > 0
    n2 = y2 > 0
    _ = (m2 & n2).sum().gather()
    assert m2._node.rep == compressed.RepKind.BITMASK
    m2_flat = m2.ravel()
    m2 |= n2
    assert int(_value(m2_flat.sum())) == expected_or
    assert int(_value(m2.sum())) == expected_or


def test_bug2_constant_imatmul_dense_and_compressed(lazy_np) -> None:
    """Verify `np.ones((n, n)) @= rhs` works for dense, `Constant`, `Broadcast`, and `Arange` RHS.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    dense = real_np.arange(MAT_SIDE * MAT_SIDE, dtype=real_np.float64).reshape(MAT_SIDE, MAT_SIDE)
    expected_dense = real_np.ones((MAT_SIDE, MAT_SIDE)) @ dense
    expected_ones = real_np.ones((MAT_SIDE, MAT_SIDE)) @ real_np.ones((MAT_SIDE, MAT_SIDE))

    a = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    a_view = a.reshape(MAT_SIDE * MAT_SIDE)
    a @= dense
    assert real_np.array_equal(a.gather(), expected_dense)
    assert float(_value(a_view.sum())) == float(expected_dense.sum())

    b = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    b_view = b.reshape(MAT_SIDE * MAT_SIDE)
    b @= lazy_np.ones((MAT_SIDE, MAT_SIDE))
    assert real_np.array_equal(b.gather(), expected_ones)
    assert float(_value(b_view.sum())) == float(expected_ones.sum())

    c = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    c @= lazy_np.broadcast_to(lazy_np.ones((1, MAT_SIDE)), (MAT_SIDE, MAT_SIDE))
    assert real_np.array_equal(c.gather(), expected_ones)

    d = lazy_np.ones((MAT_SIDE, MAT_SIDE))
    d @= lazy_np.arange(MAT_SIDE * MAT_SIDE, dtype=real_np.float64).reshape(MAT_SIDE, MAT_SIDE)
    assert real_np.array_equal(d.gather(), expected_dense)


def test_bug2_repeat_dict_rle_reshape_inplace(lazy_np) -> None:
    """Verify in-place writes on `Repeat`, `Dictionary`, and `RLE` arrays with reshape views.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    rep_src = real_np.arange(100, dtype=real_np.float64)
    rep = lazy_array.wrap_compressed(compressed.Repeat(rep_src, 500, None, (LARGE_N,)), "repeat")
    rep_view = rep.reshape(*SHAPE_2D)
    rep += 1.0
    exp_rep = float((real_np.repeat(rep_src, 500) + 1.0).sum())
    assert float(_value(rep_view.sum())) == exp_rep
    assert float(_value(rep.sum())) == exp_rep

    dict_raw = real_np.tile(real_np.arange(10, dtype=real_np.int64), 5_000)
    d = lazy.encode_dictionary(dict_raw)
    dv = d.reshape(*SHAPE_2D)
    d += 2
    assert int(_value(dv.sum())) == int((dict_raw + 2).sum())

    rle_raw = real_np.repeat(real_np.arange(10, dtype=real_np.int64), 5_000)
    r = lazy.encode_rle(rle_raw)
    rv = r.reshape(*SHAPE_2D)
    r += 2
    assert int(_value(rv.sum())) == int((rle_raw + 2).sum())


# ---------------------------------------------------------------------------
# Bug 7: `np.arange` negative unsigned step, dtype resolution, mixed floats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [real_np.uint8, real_np.uint16, real_np.uint32, real_np.uint64])
def test_bug7a_arange_unsigned_negative_step(lazy_np, dtype: Any) -> None:
    """Verify `Arange` accepts negative integer steps on all unsigned integer dtypes.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        dtype: Unsigned integer scalar type to test.
    """
    desc = compressed.Arange(200, 0, -1, (200,), real_np.dtype(dtype))
    assert type(desc.step_val) is int
    assert desc.step_val == -1
    assert real_np.array_equal(desc.materialize(), real_np.arange(200, 0, -1, dtype=dtype))

    if dtype in (real_np.uint32, real_np.uint64):
        lazy_arr = lazy_np.arange(LARGE_N, 0, -1, dtype=dtype)
        expected = real_np.arange(LARGE_N, 0, -1, dtype=dtype)
        assert lazy_arr._node.rep == compressed.RepKind.SYMBOLIC
        assert lazy_arr.dtype == expected.dtype
        assert real_np.array_equal(lazy_arr.gather(), expected)


def test_bug7b_arange_dtype_resolution_matrix(lazy_np) -> None:
    """Verify symbolic `np.arange` matches NumPy's dtype across all 1/2/3-arg scalar combinations.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    starts = {
        "int": 0,
        "float": 0.0,
        "i8": real_np.int8(0),
        "i16": real_np.int16(0),
        "i32": real_np.int32(0),
        "i64": real_np.int64(0),
        "u8": real_np.uint8(0),
        "u16": real_np.uint16(0),
        "u32": real_np.uint32(0),
        "u64": real_np.uint64(0),
        "f16": real_np.float16(0.0),
        "f32": real_np.float32(0.0),
        "f64": real_np.float64(0.0),
    }
    stops = {k: type(v)(5) for k, v in starts.items()}
    steps = {k: type(v)(1) for k, v in starts.items()}
    keys = list(starts)

    # Save and temporarily lower `SYMBOLIC_MIN_BYTES` so every combination exercises the symbolic path.
    old_min = namespace._symbolic_min_bytes
    namespace.set_symbolic(True, min_bytes=0)
    try:
        for k1 in keys:
            expected = real_np.arange(stops[k1])
            got = lazy_np.arange(stops[k1])
            assert got.dtype == expected.dtype, f"1-arg ({k1}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape

        for k1, k2 in itertools.product(keys, repeat=2):
            expected = real_np.arange(starts[k1], stops[k2])
            got = lazy_np.arange(starts[k1], stops[k2])
            assert got.dtype == expected.dtype, f"2-arg ({k1}, {k2}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape

        for k1, k2, k3 in itertools.product(keys, repeat=3):
            expected = real_np.arange(starts[k1], stops[k2], steps[k3])
            got = lazy_np.arange(starts[k1], stops[k2], steps[k3])
            assert got.dtype == expected.dtype, f"3-arg ({k1}, {k2}, {k3}): got {got.dtype}, expected {expected.dtype}"
            assert got.shape == expected.shape
    finally:
        namespace.set_symbolic(True, min_bytes=old_min)

    # Explicit checks for the issue #685 examples.
    for args in [
        (real_np.uint64(LARGE_N),),
        (real_np.uint64(0), real_np.uint64(LARGE_N), real_np.uint64(1)),
        (real_np.int8(10),),
        (real_np.uint32(10),),
        (real_np.float32(10),),
    ]:
        expected = real_np.arange(*args)
        got = lazy_np.arange(*args)
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert real_np.array_equal(_value(got), expected)

    # Negative step with uint64 endpoint and no dtype matches NumPy's ValueError.
    with pytest.raises(ValueError, match="Maximum allowed size exceeded"):
        lazy_np.arange(real_np.uint64(10), real_np.uint64(0), -1)


def test_bug7c_arange_mixed_float_and_large_int_lengths(lazy_np) -> None:
    """Verify `np.arange` computes exact lengths with narrower floats and large integers.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    cases = [
        (0, 35_000.0, real_np.float32(0.7), real_np.float64),
        (real_np.float32(0.0), real_np.float32(35_000.0), real_np.float32(0.7), real_np.float64),
        (0, 35_000, real_np.float32(0.7), real_np.float64),
        (0, 35_000.0, real_np.longdouble(0.7), real_np.float64),
        (real_np.uint64(1 << 60), real_np.uint64((1 << 60) + LARGE_N), 1, real_np.float64),
    ]
    for start, stop, step, dtype in cases:
        expected = real_np.arange(start, stop, step, dtype=dtype)
        got = lazy_np.arange(start, stop, step, dtype=dtype)
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        assert real_np.array_equal(got.gather(), expected)

    # Exact float64 arguments still stay symbolic.
    sym = lazy_np.arange(0, 35_000.0, 0.7, dtype=real_np.float64)
    exp = real_np.arange(0, 35_000.0, 0.7, dtype=real_np.float64)
    assert sym._node.rep == compressed.RepKind.SYMBOLIC
    assert sym.shape == exp.shape
    assert real_np.array_equal(sym.gather(), exp)


# ---------------------------------------------------------------------------
# Bug 9: `np.full` / `np.full_like` casting, warnings, and exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fill_value,dtype,expect_warning", [
    (real_np.nan, real_np.int64, True),
    (real_np.inf, real_np.int64, True),
    (-real_np.inf, real_np.int64, True),
    (real_np.nan, real_np.uint8, True),
    (300.7, real_np.uint8, False),
    (1e50, real_np.float32, True),
])
def test_bug9_full_casting_and_single_warning(
    lazy_np, fill_value: Any, dtype: Any, expect_warning: bool,
) -> None:
    """Verify `np.full` matches NumPy values and emits any cast warning once at creation.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
        fill_value: Scalar fill value passed to `np.full`.
        dtype: Target NumPy dtype.
        expect_warning: Whether NumPy emits a `RuntimeWarning` for this cast.
    """
    with warnings.catch_warnings(record=True) as ref_warnings:
        warnings.simplefilter("always")
        expected = real_np.full(LARGE_N, fill_value, dtype=dtype)

    with warnings.catch_warnings(record=True) as create_warnings:
        warnings.simplefilter("always")
        got = lazy_np.full(LARGE_N, fill_value, dtype=dtype)

    assert got._node.rep == compressed.RepKind.SYMBOLIC
    assert len(create_warnings) == len(ref_warnings)
    if expect_warning:
        assert len(create_warnings) == 1
        assert create_warnings[0].category is RuntimeWarning

    # `with_shape` and materialization must not emit duplicate warnings.
    with warnings.catch_warnings(record=True) as mat_warnings:
        warnings.simplefilter("always")
        reshaped = got._node.value.with_shape(SHAPE_2D)
        assert reshaped.dtype == real_np.dtype(dtype)
        materialized = got.gather()

    assert not mat_warnings
    assert materialized.dtype == expected.dtype
    assert real_np.array_equal(materialized, expected)


def test_bug9_full_like_nan_int64_and_overflow_errors(lazy_np) -> None:
    """Verify `np.full_like(int64, nan)` warns once and integer overflows raise `OverflowError`.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    base = lazy_np.zeros(LARGE_N, dtype=real_np.int64)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        got = lazy_np.full_like(base, real_np.nan)
    assert got._node.rep == compressed.RepKind.SYMBOLIC
    assert got.dtype == real_np.dtype(real_np.int64)
    assert len(ws) == 1 and ws[0].category is RuntimeWarning

    with warnings.catch_warnings(record=True) as mat_ws:
        warnings.simplefilter("always")
        materialized = got.gather()
    assert not mat_ws
    ref_base = real_np.zeros(LARGE_N, dtype=real_np.int64)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        expected = real_np.full_like(ref_base, real_np.nan)
    assert real_np.array_equal(materialized, expected)

    for bad_fill in (300, -1):
        with pytest.raises(OverflowError):
            lazy_np.full(LARGE_N, bad_fill, dtype=real_np.uint8)
        with pytest.raises(OverflowError):
            compressed.Constant(bad_fill, (0,), real_np.dtype(real_np.uint8))

    # Empty `Constant` with nan/inf into int64 must not warn (matches NumPy).
    for non_finite in (real_np.nan, real_np.inf):
        with warnings.catch_warnings(record=True) as empty_ws:
            warnings.simplefilter("always")
            empty = compressed.Constant(non_finite, (0,), real_np.dtype(real_np.int64))
        assert not empty_ws
        assert empty.materialize().shape == (0,)


def test_bug9_full_preserves_neg_zero_and_nan_payload(lazy_np) -> None:
    """Verify `Constant` preserves IEEE-754 `-0.0` and quiet NaN payload bits.

    Args:
        lazy_np: Lazy NumPy stand-in fixture.
    """
    neg_zero = lazy_np.full(LARGE_N, -0.0, dtype=real_np.float64)
    assert neg_zero._node.rep == compressed.RepKind.SYMBOLIC
    neg_bits = neg_zero.gather().view(real_np.uint64)
    assert real_np.all(neg_bits == NEG_ZERO_F64_BITS)

    payload_nan = real_np.frombuffer(NAN_PAYLOAD_BITS.tobytes(), dtype=real_np.float64)[0]
    nan_arr = lazy_np.full(LARGE_N, payload_nan, dtype=real_np.float64)
    assert nan_arr._node.rep == compressed.RepKind.SYMBOLIC
    nan_bits = nan_arr.gather().view(real_np.uint64)
    assert real_np.all(nan_bits == NAN_PAYLOAD_BITS)

C_DRIVER_SOURCE = r"""
#include "_bitmask.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_pattern(uint8_t *buf, size_t nbytes, uint8_t seed) {
    for (size_t i = 0; i < nbytes; i++) {
        buf[i] = (uint8_t)(seed + i * 37U);
    }
}

static void check_maskfill_width(size_t itemsize, size_t n, int mask_kind) {
    size_t nwords = bm_word_count(n);
    uint64_t *mask = nwords ? calloc(nwords, sizeof(uint64_t)) : NULL;
    assert(nwords == 0 || mask != NULL);

    if (mask_kind == 1) {
        /* Partial mask: bit 0 and a couple of bits across word boundaries. */
        for (size_t i = 0; i < n; i++) {
            if ((i % 7U) == 0U) {
                mask[i >> 6] |= (1ULL << (i & 63U));
            }
        }
    } else if (mask_kind == 2) {
        /* Full mask with trailing padding bits zeroed. */
        for (size_t i = 0; i < nwords; i++) {
            mask[i] = ~0ULL;
        }
        if (nwords > 0) {
            mask[nwords - 1] &= bm_tail_mask(n);
        }
    }

    size_t nbytes = n * itemsize;
    uint8_t *orig = nbytes ? malloc(nbytes) : NULL;
    uint8_t *dst = nbytes ? malloc(nbytes) : NULL;
    uint8_t *full = nbytes ? malloc(nbytes) : NULL;
    uint8_t *expected = nbytes ? malloc(nbytes) : NULL;
    assert(nbytes == 0 || (orig && dst && full && expected));

    fill_pattern(orig, nbytes, 11U);
    fill_pattern(full, nbytes, 97U);

    uint8_t scalar[16];
    fill_pattern(scalar, sizeof(scalar), 211U);

    /* Scalar mode. */
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(expected + i * itemsize, scalar, itemsize);
        }
    }
    bm_maskfill(dst, mask, scalar, BM_VAL_SCALAR, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Full mode. Pass NULL when mask selects nothing to prove val is never dereferenced. */
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(expected + i * itemsize, full + i * itemsize, itemsize);
        }
    }
    bm_maskfill(dst, mask, mask_kind == 0 ? NULL : full, BM_VAL_FULL, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Compressed mode. Pass NULL when mask selects nothing to catch any unguarded *val read. */
    size_t count = nwords ? bm_count(mask, n) : 0;
    uint8_t *comp = count ? malloc(count * itemsize) : NULL;
    assert(count == 0 || comp != NULL);
    size_t pos = 0;
    if (nbytes) memcpy(dst, orig, nbytes);
    if (nbytes) memcpy(expected, orig, nbytes);
    for (size_t i = 0; i < n; i++) {
        if ((mask[i >> 6] >> (i & 63U)) & 1ULL) {
            memcpy(comp + pos * itemsize, full + i * itemsize, itemsize);
            memcpy(expected + i * itemsize, full + i * itemsize, itemsize);
            pos++;
        }
    }
    assert(pos == count);
    bm_maskfill(dst, mask, count == 0 ? NULL : comp, BM_VAL_COMPRESSED, n, itemsize);
    assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);

    /* Also test zero-sized heap allocation under ASan for compressed empty mask. */
    if (count == 0) {
        void *empty_heap = malloc(0);
        if (nbytes) memcpy(dst, orig, nbytes);
        bm_maskfill(dst, mask, empty_heap, BM_VAL_COMPRESSED, n, itemsize);
        assert(nbytes == 0 || memcmp(dst, orig, nbytes) == 0);
        free(empty_heap);
    }

    free(comp);
    /* Verify bm_where never dereferences non-scalar pointers when n == 0. */
    if (n == 0) {
        bm_where(mask, NULL, 0, NULL, 0, dst, 0, itemsize);
    }

    free(expected);
    free(full);
    free(dst);
    free(orig);
    free(mask);
}

static void check_where_width(size_t itemsize, size_t n, int mask_kind) {
    size_t nwords = bm_word_count(n);
    uint64_t *mask = nwords ? calloc(nwords, sizeof(uint64_t)) : NULL;
    assert(nwords == 0 || mask != NULL);

    if (mask_kind == 1) {
        for (size_t i = 0; i < n; i++) {
            if ((i % 5U) == 0U) {
                mask[i >> 6] |= (1ULL << (i & 63U));
            }
        }
    } else if (mask_kind == 2) {
        for (size_t i = 0; i < nwords; i++) {
            mask[i] = ~0ULL;
        }
        if (nwords > 0) {
            mask[nwords - 1] &= bm_tail_mask(n);
        }
    }

    size_t nbytes = n * itemsize;
    uint8_t *a = nbytes ? malloc(nbytes) : NULL;
    uint8_t *b = nbytes ? malloc(nbytes) : NULL;
    uint8_t *dst = nbytes ? malloc(nbytes) : NULL;
    uint8_t *expected = nbytes ? malloc(nbytes) : NULL;
    assert(nbytes == 0 || (a && b && dst && expected));

    fill_pattern(a, nbytes, 23U);
    fill_pattern(b, nbytes, 149U);

    uint8_t sa[16];
    uint8_t sb[16];
    fill_pattern(sa, sizeof(sa), 5U);
    fill_pattern(sb, sizeof(sb), 199U);

    for (int a_sc = 0; a_sc <= 1; a_sc++) {
        for (int b_sc = 0; b_sc <= 1; b_sc++) {
            const void *ap = a_sc ? (const void *)sa : (const void *)a;
            const void *bp = b_sc ? (const void *)sb : (const void *)b;
            for (size_t i = 0; i < n; i++) {
                int take_a = (int)((mask[i >> 6] >> (i & 63U)) & 1ULL);
                const uint8_t *src = take_a ? (a_sc ? sa : a + i * itemsize)
                                            : (b_sc ? sb : b + i * itemsize);
                memcpy(expected + i * itemsize, src, itemsize);
            }
            bm_where(mask, ap, a_sc, bp, b_sc, dst, n, itemsize);
            assert(nbytes == 0 || memcmp(dst, expected, nbytes) == 0);
        }
    }

    /* Verify bm_where never dereferences non-scalar pointers when n == 0. */
    if (n == 0) {
        bm_where(mask, NULL, 0, NULL, 0, dst, 0, itemsize);
    }

    free(expected);
    free(dst);
    free(b);
    free(a);
    free(mask);
}

int main(void) {
    const size_t sizes[] = {0, 1, 63, 64, 65, 130};
    const size_t widths[] = {1, 4, 8, 16};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            for (int mk = 0; mk < 3; mk++) {
                check_maskfill_width(widths[wi], sizes[si], mk);
                check_where_width(widths[wi], sizes[si], mk);
            }
        }
    }
    return 0;
}
"""


def _make_array(dtype: np.dtype, size: int, seed: int) -> np.ndarray:
    """Create a deterministic test array of the requested dtype and length.

    Args:
        dtype: Element NumPy dtype to produce.
        size: Number of elements in the returned 1-D array.
        seed: Seed for the deterministic random number generator.

    Returns:
        Contiguous 1-D NumPy array with the requested dtype and length.
    """
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.complexfloating):
        return (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return rng.standard_normal(size).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        return rng.integers(0, 100, size=size, dtype=dtype)
    return rng.integers(-100, 100, size=size, dtype=dtype)


def _make_mask(size: int, kind: str, seed: int) -> np.ndarray:
    """Create an empty, partial, or full boolean mask of the requested length.

    Args:
        size: Number of elements in the boolean mask.
        kind: One of ``"empty"``, ``"partial"``, or ``"full"``.
        seed: Seed used when ``kind == "partial"``.

    Returns:
        Contiguous 1-D boolean NumPy array.
    """
    if kind == "empty":
        return np.zeros(size, dtype=bool)
    if kind == "full":
        return np.ones(size, dtype=bool)
    rng = np.random.default_rng(seed)
    return rng.random(size) < 0.37


@pytest.mark.parametrize("dtype", PY_MASKFILL_DTYPES)
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
@pytest.mark.parametrize("n", BITMASK_LENGTHS)
def test_py_bitmask_maskfill_modes(dtype: type, mask_kind: str, n: int) -> None:
    """Verify ``bitmask_maskfill`` matches NumPy in scalar, full, and compressed modes."""
    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        fused = fuse._fused
        assert fused is not None
        np_dtype = np.dtype(dtype)
        base = _make_array(np_dtype, n, seed=68500 + n)
        vals = _make_array(np_dtype, n, seed=68600 + n)
        mask = _make_mask(n, mask_kind, seed=68700 + n)
        words = fused.bitmask_pack(mask)
        scalar = np_dtype.type(7.5 if np.issubdtype(np_dtype, np.floating) else -7)

        target_sc = base.copy()
        exp_sc = base.copy()
        exp_sc[mask] = scalar
        assert fused.bitmask_maskfill(target_sc, words, scalar, n)
        np.testing.assert_array_equal(target_sc, exp_sc)

        target_full = base.copy()
        exp_full = base.copy()
        exp_full[mask] = vals[mask]
        assert fused.bitmask_maskfill(target_full, words, vals, n)
        np.testing.assert_array_equal(target_full, exp_full)

        comp_vals = vals[mask].copy()
        target_comp = base.copy()
        exp_comp = base.copy()
        exp_comp[mask] = comp_vals
        assert fused.bitmask_maskfill(target_comp, words, comp_vals, n)
        np.testing.assert_array_equal(target_comp, exp_comp)
    finally:
        fuse.disable()


@pytest.mark.parametrize("dtype", PY_MASKFILL_DTYPES)
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
def test_lazy_masked_update_matches_numpy(dtype: type, mask_kind: str) -> None:
    """Verify lazy ``x[m] = x[m] * 2`` matches NumPy for empty, partial, and full masks."""
    np_dtype = np.dtype(dtype)
    raw_x = _make_array(np_dtype, LAZY_SIZE, seed=68800)
    factor = np_dtype.type(2)

    if mask_kind == "empty":
        raw_m = raw_x > np_dtype.type(1_000_000)
    elif mask_kind == "full":
        raw_m = raw_x < np_dtype.type(1_000_000)
    else:
        raw_m = raw_x > np_dtype.type(0)

    expected = raw_x.copy()
    expected[raw_m] = expected[raw_m] * factor

    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        lz = hotkernels.get_lazy()
        x = lz.asarray(raw_x.copy())
        if mask_kind == "empty":
            m = x > np_dtype.type(1_000_000)
        elif mask_kind == "full":
            m = x < np_dtype.type(1_000_000)
        else:
            m = x > np_dtype.type(0)
        x[m] = x[m] * factor
        np.testing.assert_array_equal(x.gather(), expected)
    finally:
        fuse.disable()


@pytest.mark.parametrize("dtype", (np.uint8, np.int32, np.float32, np.int64, np.float64, np.complex128))
@pytest.mark.parametrize("mask_kind", ("empty", "partial", "full"))
def test_numpy_masked_update_all_widths_under_lazy(dtype: type, mask_kind: str) -> None:
    """Verify ``x[m] = x[m] * 2`` across 1-, 4-, 8-, and 16-byte dtypes matches NumPy."""
    np_dtype = np.dtype(dtype)
    raw_x = _make_array(np_dtype, LAZY_SIZE, seed=69000)
    raw_m = _make_mask(LAZY_SIZE, mask_kind, seed=69100)
    factor = np_dtype.type(2)

    expected = raw_x.copy()
    expected[raw_m] = expected[raw_m] * factor

    fuse.disable()
    try:
        assert fuse.enable(bitmasks=True)
        lz = hotkernels.get_lazy()
        x = lz.asarray(raw_x.copy())
        m = lz.asarray(raw_m.copy())
        x[m] = x[m] * factor
        np.testing.assert_array_equal(x.gather(), expected)
    finally:
        fuse.disable()


def test_c_bitmask_maskfill_and_where_all_widths_asan(tmp_path: Path) -> None:
    """Compile and run ``_bitmask.c`` directly across 1, 4, 8, and 16-byte widths."""
    compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler available")

    driver = tmp_path / "driver.c"
    binary = tmp_path / "driver"
    driver.write_text(C_DRIVER_SOURCE, encoding="utf-8")

    base_flags = [
        compiler,
        "-std=c11",
        "-O1",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(FUSED_C_DIR),
        str(BITMASK_C),
        str(driver),
        "-o",
        str(binary),
        "-lm",
    ]
    asan_flags = [*base_flags, "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]

    compiled = subprocess.run(asan_flags, capture_output=True, text=True, check=False)
    if compiled.returncode != 0:
        # Fall back to a plain strict build only when ASan/UBSan runtime is unavailable.
        if "sanitize" not in compiled.stderr.lower():
            raise AssertionError(f"C compile failed:\n{compiled.stderr}")
        compiled = subprocess.run(base_flags, capture_output=True, text=True, check=True)

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C driver failed:\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
