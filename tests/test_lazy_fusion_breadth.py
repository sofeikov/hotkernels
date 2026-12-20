"""Tests for float32 fused kernels, strided/channel layouts, and floor / x % 1.0 lowering."""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pytest

from prototypes.lazy import array, evaluate, fuse, namespace

# Element count strictly above fuse.MIN_ELEMENTS so expressions are always fused.
BIG = 65_536
# 2-D grid side lengths yielding > 32,768 elements.
GRID_H, GRID_W = 256, 256
# Boundary lengths exercising NEON vld2q/vld3q/vld4q tail bounds and L1 tile edges.
BOUNDARY_LENGTHS = (
    *range(1, 66),
    4095,
    4096,
    4097,
    9000,
)
# Exact integer boundary for float32 under NumPy 2 NEP-50 rules.
EXACT_INT_F32 = 1 << 24
# Small epsilon for float32 and float64 LayerNorm / Adam expressions.
EPS_F32 = 1e-5
EPS_F64 = 1e-12


def _assert_same_bits(got: np.ndarray, expected: np.ndarray) -> None:
    """Assert two arrays have identical dtype, shape, and raw element bits.

    Args:
        got: Array returned by the lazy layer.
        expected: Reference array returned by NumPy.
    """
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    view_dtype = np.uint32 if got.dtype == np.float32 else np.uint64
    got_bits = np.ascontiguousarray(got).view(view_dtype)
    exp_bits = np.ascontiguousarray(expected).view(view_dtype)
    assert np.array_equal(got_bits, exp_bits)


def _run_both(fn: Callable, *args: np.ndarray, threads: int = 1) -> tuple[np.ndarray, np.ndarray, fuse.Stats]:
    """Run `fn` eagerly in NumPy and lazily with fusion enabled.

    Args:
        fn: Callable taking `(np_module, *arrays)` and returning an array.
        *args: Input NumPy arrays.
        threads: Worker thread count for fused execution.

    Returns:
        (lazy_result, numpy_result, delta_stats).
    """
    expected = fn(np, *args)
    assert fuse.enable(install=False, threads=threads)
    try:
        fuse._flagged.clear()
        fuse.STATS.reset()
        ns = namespace.get_lazy()
        lazy_args = [array.wrap(a.copy()) for a in args]
        out = fn(ns, *lazy_args)
        got = np.asarray(out)
        stats = fuse.Stats(**{
            field: (getattr(fuse.STATS, field).copy() if isinstance(getattr(fuse.STATS, field), dict)
                    else getattr(fuse.STATS, field))
            for field in fuse.STATS.__dataclass_fields__
        })
    finally:
        fuse.disable()
    return got, expected, stats


@pytest.fixture
def fused_single() -> None:
    """Enable fusion on one thread for the duration of a test."""
    assert fuse.enable(install=False, threads=1)
    fuse.STATS.reset()
    try:
        yield
    finally:
        fuse.disable()


def _make_f32_special(n: int = BIG) -> np.ndarray:
    """Build a float32 array containing special IEEE values mixed with random data.

    Args:
        n: Total number of elements (must be >= 32).

    Returns:
        Float32 array of length `n`.
    """
    rng = np.random.default_rng(123)
    x = rng.standard_normal(n).astype(np.float32) * np.float32(10.0)
    special = np.array([
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5,
        np.inf, -np.inf, np.nan, -np.nan,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        np.finfo(np.float32).max, -np.finfo(np.float32).max,
        np.float32(1e-40), -np.float32(1e-40),
        np.float32(1e-38), -np.float32(1e-38),
        np.float32(2**23), -np.float32(2**23),
        np.float32(2**24), -np.float32(2**24),
        np.float32(2**25), -np.float32(2**25),
        np.float32(np.nextafter(np.float32(0.0), np.float32(1.0))),
        np.float32(np.nextafter(np.float32(0.0), np.float32(-1.0))),
        np.float32(np.nextafter(np.float32(1.0), np.float32(0.0))),
        np.float32(np.nextafter(np.float32(-1.0), np.float32(0.0))),
    ], dtype=np.float32)
    x[:len(special)] = special
    return x


class TestFloat32Fusion:
    """Bit-exact float32 fused execution, NEP-50 rules, and reader parity."""

    def test_f32_library_loaded(self, fused_single: None) -> None:
        """Verify all 42 float32 kernels are loaded into LIBRARY_F32."""
        assert len(fuse.LIBRARY_F32) == 42
        assert "frac(V0)" in fuse.LIBRARY_F32
        assert "floor(V0)" in fuse.LIBRARY_F32

    @pytest.mark.parametrize("expr_fn", [
        lambda m, x, y, z: m.negative(x) + y,
        lambda m, x, y, z: m.abs(x) + y,
        lambda m, x, y, z: m.sqrt(m.abs(x)) + y,
        lambda m, x, y, z: m.square(x) + m.square(y),
        lambda m, x, y, z: m.floor(x) + y,
        lambda m, x, y, z: (x % 1.0) + y,
        lambda m, x, y, z: (x + y) - z,
        lambda m, x, y, z: (x * y) + z,
        lambda m, x, y, z: (x / (m.abs(y) + np.float32(1.0))) + z,
        lambda m, x, y, z: m.maximum(m.minimum(x, np.float32(2.0)), np.float32(-2.0)),
        lambda m, x, y, z: m.maximum(x, y) + m.minimum(y, z),
        lambda m, x, y, z: x * np.float32(2.5) + np.float32(1.25),
        lambda m, x, y, z: (np.float32(3.0) - x) / (y + np.float32(4.0)),
        lambda m, x, y, z: m.sqrt(m.square(x) + m.square(y)),
    ])
    def test_f32_single_and_chained_ops_bit_exact(self, expr_fn: Callable) -> None:
        """Verify bit-exactness across float32 ops including special values."""
        x = _make_f32_special(BIG)
        rng = np.random.default_rng(456)
        y = rng.standard_normal(BIG).astype(np.float32)
        z = rng.standard_normal(BIG).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            got, expected, stats = _run_both(expr_fn, x, y, z)
        _assert_same_bits(got, expected)
        assert stats.calls or stats.flagged, "expected fused float32 kernel call or guarded fallback"
        clean = np.linspace(-2.0, 2.0, BIG, dtype=np.float32)
        clean_y = np.linspace(0.5, 2.5, BIG, dtype=np.float32)
        clean_z = np.linspace(-1.0, 1.0, BIG, dtype=np.float32)
        got_c, exp_c, st_c = _run_both(expr_fn, clean, clean_y, clean_z)
        _assert_same_bits(got_c, exp_c)
        assert any("f32" in k for k in st_c.calls), f"expected fused f32 kernel call, got {st_c.calls}"

    def test_f32_layernorm_and_adam_compound_shapes(self) -> None:
        """Verify compound LayerNorm, Adam, and affine float32 kernels fuse bit-identically."""
        rng = np.random.default_rng(789)
        x = rng.standard_normal(BIG).astype(np.float32)
        g = rng.standard_normal(BIG).astype(np.float32)
        m = rng.standard_normal(BIG).astype(np.float32)
        v = np.abs(rng.standard_normal(BIG).astype(np.float32)) + np.float32(0.01)
        gamma = rng.standard_normal(BIG).astype(np.float32)
        beta = rng.standard_normal(BIG).astype(np.float32)
        mu = np.float32(0.1)
        var = np.float32(1.2)
        b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(EPS_F32)

        def layernorm(mod, a, gm, bt):
            return ((a - mu) / mod.sqrt(var + eps)) * gm + bt

        def adam_m(mod, m0, grad):
            return b1 * m0 + (np.float32(1.0) - b1) * grad

        def adam_v(mod, v0, grad):
            return b2 * v0 + (np.float32(1.0) - b2) * (grad * grad)

        def adam_step(mod, p, m1, v1):
            return p - np.float32(1e-3) * (m1 / (mod.sqrt(v1) + eps))

        got_ln, exp_ln, st_ln = _run_both(layernorm, x, gamma, beta)
        _assert_same_bits(got_ln, exp_ln)
        assert st_ln.calls

        got_m, exp_m, st_m = _run_both(adam_m, m, g)
        _assert_same_bits(got_m, exp_m)
        assert any("f32" in k for k in st_m.calls)

        got_v, exp_v, st_v = _run_both(adam_v, v, g)
        _assert_same_bits(got_v, exp_v)
        assert any("f32" in k for k in st_v.calls)

        got_p, exp_p, st_p = _run_both(adam_step, x, got_m, got_v)
        _assert_same_bits(got_p, exp_p)
        assert st_p.calls

    def test_f32_nep50_scalar_boundaries(self, fused_single: None) -> None:
        """Verify NEP-50 scalar rules match between Python and C readers."""
        x = np.linspace(-2.0, 2.0, BIG, dtype=np.float32)
        lx = array.wrap(x)
        accepted = [
            EXACT_INT_F32,
            -EXACT_INT_F32,
            1.5,
            np.float32(2.5),
            np.int8(3),
            np.uint8(4),
            np.int16(-5),
            np.uint16(6),
            np.bool_(True),
        ]
        for s in accepted:
            assert fuse._is_number(s, fuse.FLOAT32), f"expected {s!r} accepted for f32"
            res = (lx * s) + np.float32(1.0)
            todo = evaluate._needed([res._node])
            py_exprs, py_inside = fuse._find_python(todo, fewest=1)
            assert len(py_exprs) == 1
            py_sig = fuse._signature(py_exprs[0].term)
            del py_exprs, py_inside, todo
            res2 = (lx * s) + np.float32(1.0)
            todo2 = evaluate._needed([res2._node])
            c_exprs, c_inside = fuse.find(todo2, fewest=1)
            assert len(c_exprs) == 1
            c_sig = c_exprs[0].signature if c_exprs[0].signature is not None else fuse._signature(c_exprs[0].term)
            assert py_sig == c_sig
            del c_exprs, c_inside, todo2
            _assert_same_bits(np.asarray(res), (x * s) + np.float32(1.0))

        rejected = [
            EXACT_INT_F32 + 1,
            -(EXACT_INT_F32 + 1),
            1e300,
            -1e300,
            np.float64(2.5),
            np.int32(3),
            np.int64(4),
        ]
        for s in rejected:
            assert not fuse._is_number(s, fuse.FLOAT32), f"expected {s!r} rejected for f32"

    def test_f32_degrees_not_scaled_radians_exact(self) -> None:
        """Verify np.degrees on float32 is never lowered to SCALED, while np.radians stays bit-exact."""
        rng = np.random.default_rng(111)
        x = (rng.standard_normal(BIG).astype(np.float32) * np.float32(100.0))

        def deg_fn(mod, a):
            return mod.degrees(a) + np.float32(1.0)

        def rad_fn(mod, a):
            return mod.radians(a) + np.float32(1.0)

        got_deg, exp_deg, _ = _run_both(deg_fn, x)
        _assert_same_bits(got_deg, exp_deg)
        got_rad, exp_rad, _ = _run_both(rad_fn, x)
        _assert_same_bits(got_rad, exp_rad)

    def test_f32_inplace_overlap_and_multicore(self) -> None:
        """Verify float32 in-place writes, overlap safety, broadcasting, and multi-core parity."""
        rng = np.random.default_rng(222)
        x = rng.standard_normal((GRID_H, GRID_W)).astype(np.float32)
        y = rng.standard_normal((GRID_H, GRID_W)).astype(np.float32)
        row = rng.standard_normal((1, GRID_W)).astype(np.float32)

        def inplace_fn(mod, a, b, r):
            a = a.copy()
            a += b * np.float32(0.5) + r
            return a

        got1, exp, st1 = _run_both(inplace_fn, x, y, row, threads=1)
        got4, _, _ = _run_both(inplace_fn, x, y, row, threads=4)
        _assert_same_bits(got1, exp)
        _assert_same_bits(got4, exp)
        assert st1.calls

    def test_f32_fault_tail_replay(self) -> None:
        """Verify guarded float32 execution replays faulting tails with matching bits and warnings."""
        x = np.ones(BIG, dtype=np.float32)
        y = np.ones(BIG, dtype=np.float32)
        y[BIG // 2] = np.float32(0.0)

        def div_fn(mod, a, b):
            return (a + np.float32(2.0)) / b

        with warnings.catch_warnings(record=True) as w_np:
            warnings.simplefilter("always")
            expected = div_fn(np, x, y)
        assert fuse.enable(install=False, threads=1)
        try:
            with warnings.catch_warnings(record=True) as w_lz:
                warnings.simplefilter("always")
                got = np.asarray(div_fn(namespace.get_lazy(), array.wrap(x.copy()), array.wrap(y.copy())))
        finally:
            fuse.disable()
        _assert_same_bits(got, expected)
        assert len(w_lz) == len(w_np)


class TestStridedChannelLayouts:
    """Strided 2/3/4-channel gather/scatter, size-1 axis squeezing, and disjoint channel aliasing."""

    @pytest.mark.parametrize("channels", [2, 3, 4])
    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_interleaved_channels_rgb_lab_style(self, channels: int, dtype: type) -> None:
        """Verify co-located interleaved channel expressions fuse and match NumPy bits."""
        rng = np.random.default_rng(333 + channels)
        img = rng.standard_normal((GRID_H, GRID_W, channels)).astype(dtype)

        def fn(mod, arr):
            c0, c1 = arr[..., 0], arr[..., 1]
            return mod.multiply(dtype(500.0), c0 - c1)

        got1, exp, st1 = _run_both(fn, img, threads=1)
        got4, _, _ = _run_both(fn, img, threads=4)
        _assert_same_bits(got1, exp)
        _assert_same_bits(got4, exp)
        assert st1.calls, f"expected fusion for {channels}-ch {dtype}"

    @pytest.mark.parametrize("channels", [2, 3, 4])
    @pytest.mark.parametrize("length", BOUNDARY_LENGTHS)
    def test_channel_gather_boundary_lengths_f64_and_f32(self, channels: int, length: int) -> None:
        """Verify NEON vld*q tail bounds across lengths 1..65 and tile boundaries."""
        from prototypes.lazy import _fused
        assert fuse.enable(install=False, threads=1)
        try:
            for dtype, lib in ((np.float64, fuse.LIBRARY), (np.float32, fuse.LIBRARY_F32)):
                rng = np.random.default_rng(1000 + channels * 7 + length)
                src = rng.standard_normal((length, channels)).astype(dtype)
                out = np.empty(length, dtype=dtype)
                k = lib["sub(V0,V1)"]
                steps = ((k.index, -1, 0, 1),)
                raised = _fused.program(steps, 2, (src[:, 0], src[:, 1]), out, fuse.BLOCK_ELEMENTS, 0)
                if 1 < length < 32:
                    assert raised == _fused.DECLINED
                else:
                    assert raised != _fused.DECLINED
                    expected = src[:, 0] - src[:, 1]
                    _assert_same_bits(out, expected)
        finally:
            fuse.disable()

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_trailing_size1_axis_squeezing(self, dtype: type) -> None:
        """Verify trailing size-1 axes (as in mpl_hillshade) fuse cleanly in one pass."""
        rng = np.random.default_rng(444)
        arr = rng.standard_normal((GRID_H, GRID_W, 3)).astype(dtype)

        def fn(mod, a):
            x = a[..., 0, None]
            y = a[..., 1, None]
            z = a[..., 2, None]
            return mod.sqrt(mod.square(x) + mod.square(y) + mod.square(z) + dtype(1.0))

        got, exp, st = _run_both(fn, arr)
        _assert_same_bits(got, exp)
        assert st.calls, f"expected size-1 axis squeeze fusion for {dtype}"

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_disjoint_interleaved_channel_write(self, dtype: type) -> None:
        """Verify writing one interleaved channel from other channels of the same array."""
        rng = np.random.default_rng(555)
        arr = rng.standard_normal((GRID_H, GRID_W, 3)).astype(dtype)

        def fn(mod, a):
            out = a.copy()
            out[..., 0] = dtype(500.0) * (out[..., 1] - out[..., 2])
            return out

        got, exp, _ = _run_both(fn, arr)
        _assert_same_bits(got, exp)
        assert fuse._disjoint_columns(arr[..., 0], arr[..., 1])
        assert not fuse._disjoint_columns(arr[..., 0], arr[..., 0])

    def test_copies_clusters_channel_groups(self) -> None:
        """Verify _copies counts co-located 2/3/4-channel slices as a single stepped stream."""
        arr = np.zeros((128, 128, 3), dtype=np.float64)
        assert fuse._copies((arr[..., 0], arr[..., 1], arr[..., 2]), (128, 128)) == (1, 0)
        assert fuse._copies((arr[..., 0, None], arr[..., 1, None], arr[..., 2, None]), (128, 128, 1)) == (1, 0)
        other = np.zeros((128, 128, 3), dtype=np.float64)
        assert fuse._copies((arr[..., 0], other[..., 0]), (128, 128)) == (2, 0)


class TestFloorAndFrac:
    """Bit-exact floor, x % 1.0, x % 1, and x - np.floor(x) lowering."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_floor_and_mod_one_variants(self, dtype: type) -> None:
        """Verify floor, % 1.0, % 1, % np.int64(1), and x - floor(x) match NumPy bits."""
        if dtype == np.float32:
            x = _make_f32_special(BIG)
        else:
            rng = np.random.default_rng(666)
            x = rng.standard_normal(BIG) * 100.0
            special = np.array([
                0.0, -0.0, 1.0, -1.0, -1e-16, 1e-16,
                np.inf, -np.inf, np.nan, -np.nan,
                2.0**52, -2.0**52, 2.0**53, -2.0**53,
                np.nextafter(1.0, 0.0), np.nextafter(-1.0, 0.0),
            ], dtype=np.float64)
            x[:len(special)] = special

        for fn in (
            lambda m, a: m.floor(a),
            lambda m, a: a % 1.0,
            lambda m, a: a % 1,
            lambda m, a: a % np.int64(1),
            lambda m, a: a - m.floor(a),
            lambda m, a: (a % 1.0) * dtype(2.0) + dtype(0.5),
            lambda m, a: (a - m.floor(a)) * dtype(2.0) + dtype(0.5),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                got, exp, _ = _run_both(fn, x)
            _assert_same_bits(got, exp)

    def test_mod_true_not_lowered_to_frac(self, fused_single: None) -> None:
        """Verify bool divisor True is never treated as MOD_ONE_DIVISORS."""
        x = np.linspace(-3.0, 3.0, BIG, dtype=np.float64)
        lx = array.wrap(x)
        node = (lx % True)._node
        assert fuse.operation_of(node) is None
        node_np = (lx % np.bool_(True))._node
        assert fuse.operation_of(node_np) is None

    def test_standalone_frac_transposed_perlin_layout(self) -> None:
        """Verify standalone x % 1 runs via fuse_frac_v_f64 on transposed (H, W, 2) layout."""
        rng = np.random.default_rng(777)
        base = rng.standard_normal((2, GRID_H, GRID_W))
        grid = np.transpose(base, (1, 2, 0))

        def fn(mod, g):
            return g % 1

        got, exp, stats = _run_both(fn, grid)
        _assert_same_bits(got, exp)
        assert stats.calls.get("fuse_frac_v_f64", 0) == 1

    def test_frac_folded_node_errstate_preserved(self) -> None:
        """Verify x - np.floor(x) preserves errstate(invalid='raise') from the inner floor node."""
        x = np.array([np.inf] * BIG, dtype=np.float64)
        assert fuse.enable(install=False, threads=1)
        try:
            lx = array.wrap(x)
            with np.errstate(invalid="raise"):
                fl = namespace.get_lazy().floor(lx)
                res = lx - fl
                with pytest.raises(FloatingPointError):
                    _ = np.asarray(res)
        finally:
            fuse.disable()

    def test_python_and_c_reader_parity_frac(self, fused_single: None) -> None:
        """Verify Python and C readers agree on Op.FRAC folding and Term.extra."""
        x = np.linspace(-5.0, 5.0, BIG, dtype=np.float64)
        lx = array.wrap(x)
        ns = namespace.get_lazy()
        res = (lx - ns.floor(lx)) * 3.0 + 1.0
        todo = evaluate._needed([res._node])
        py_exprs, py_inside = fuse._find_python(todo, fewest=1)
        assert len(py_exprs) == 1
        py_count = fuse.count_nodes(py_exprs[0].term)
        py_len = len(todo)
        py_canon = fuse.canonical(py_exprs[0])
        py_inside_n = len(py_inside)
        del py_exprs, py_inside, todo
        res2 = (lx - ns.floor(lx)) * 3.0 + 1.0
        todo2 = evaluate._needed([res2._node])
        c_exprs, c_inside = fuse.find(todo2, fewest=1)
        assert len(c_exprs) == 1
        assert len(c_inside) == py_inside_n
        assert py_count == fuse.count_nodes(c_exprs[0].term) == py_len == len(todo2)
        assert py_canon == fuse.canonical(c_exprs[0])
