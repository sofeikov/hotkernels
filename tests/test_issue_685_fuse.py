"""Regression tests for the 8 `fuse.py` bugs from GitHub issue #685.

Covers:
- Bug 1: `async_dispatch=True` with `Constant`, `Broadcast`, and compressed operands.
- Bug 3: Generalized ufuncs (`@`, `vecdot`, `matvec`, `vecmat`) never treated as elementwise.
- Bug 4: `_slice_operand` / `_replay_tail` with `Constant` and compressed operands on FP faults.
- Bug 5: `_BitmaskRangeGroup`, `_BitmaskCmpGroup`, `_BitmaskOpGroup` releasing references after `run()`.
- Bug 6: NEP-50 promotion for `Constant` + Python scalar comparisons and unsigned bitwise/shift ops.
- Bug 8: Excluding `np.power` and `np.float_power` from dense + `Constant` scalar substitution.
- Bug 10: `float16` exact integer saturation limit in `_sym_exact_const_sum`.
- Bug 12: `np.unique` on float `RLE` mixing `-0.0`/`+0.0` or distinct NaN bit patterns.
"""
from __future__ import annotations

import subprocess
import sys
import warnings
from typing import Iterator

import numpy as np
import pytest

import hotkernels
from hotkernels import environment
from hotkernels.lazy import array, fuse
from hotkernels.lazy.compressed import Arange, Broadcast, Constant, RLE, RepKind
from hotkernels.lazy.graph import Node

# Array lengths >= `fuse.MIN_ELEMENTS` (32,768) so lazy symbolic/compressed/bitmask paths activate.
LARGE_N = 50_000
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

    # End-to-end check with `hotkernels` lazy layer (values, dtype, counts match plain NumPy).
    assert fuse.enable(compressed_ops=True, symbolic=True, bitmasks=True)
    lnp = hotkernels.get_lazy()
    r = lnp.repeat(lnp.array(vals), np.full(3, RLE_REPEAT, dtype=np.int64))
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
