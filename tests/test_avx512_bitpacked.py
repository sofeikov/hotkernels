"""Parity and fallback tests for AVX-512 bitmask and bitpacked integer paths (issue #637)."""
from __future__ import annotations

import operator
import os
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from prototypes.lazy import compressed, encode_bitpacked_int, fuse, get_lazy

# Edge lengths spanning empty, word boundaries, 256-value groups, 1024-value blocks, and odd tails.
EDGE_LENGTHS = (0, 1, 7, 63, 64, 65, 255, 256, 257, 1024, 4099)
# Comparison dtypes supported by `_bitmask.c`.
CMP_DTYPES = (np.float64, np.float32, np.int64, np.int32)
# Comparison op codes matching `_bitmask.h`: GT, GE, LT, LE, EQ, NE.
CMP_OPS = (
    (0, operator.gt),
    (1, operator.ge),
    (2, operator.lt),
    (3, operator.le),
    (4, operator.eq),
    (5, operator.ne),
)
# Bitwise combine codes matching `_bitmask.h`: AND, OR, XOR.
COMBINE_OPS = (
    (0, operator.and_),
    (1, operator.or_),
    (2, operator.xor),
)
# Widths spanning all four lane types (8, 16, 32, 64), word boundaries, prefix threshold, and full width.
BITPACKED_WIDTHS = (0, 1, 7, 8, 9, 15, 16, 17, 22, 31, 32, 33, 48, 63, 64)


@pytest.fixture(scope="module", autouse=True)
def _enable_fusion():
    """Enable bitmask and compressed fusion for the module and disable on teardown."""
    ok = fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    if not ok or fuse._fused is None:
        pytest.skip("_fused extension is not built")
    yield
    fuse.disable()


def _assert_same_bits(expected: Any, got: Any) -> None:
    """Assert two arrays or scalars agree in shape, dtype, and raw bytes."""
    ea = np.asarray(expected)
    ga = np.asarray(got)
    assert ea.shape == ga.shape
    assert ea.dtype == ga.dtype
    assert ea.tobytes() == ga.tobytes()


def _padding_zero(words: np.ndarray, n: int) -> bool:
    """Return True when all trailing padding bits past `n` in the last word are zero."""
    rem = n & 63
    if not rem or words.size == 0:
        return True
    return (int(words[-1]) & ~((1 << rem) - 1)) == 0


def _make_values(dtype: Any, n: int, seed: int) -> np.ndarray:
    """Generate deterministic test values covering normal and edge values for `dtype`."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt in (np.float64, np.float32):
        return rng.standard_normal(n).astype(dt)
    if dt == np.uint8:
        return rng.integers(0, 256, size=n, dtype=dt)
    if dt == np.bool_:
        return rng.random(n) < 0.4
    info = np.iinfo(dt)
    vals = rng.integers(-1000, 1000, size=n, dtype=dt)
    if n >= 2:
        vals[0] = info.min
        vals[-1] = info.max
    return vals


@pytest.mark.parametrize("n", EDGE_LENGTHS)
def test_bitmask_pack_unpack_count_nonzero_edges(n: int) -> None:
    """Pack, unpack, count, and nonzero match NumPy at all edge lengths including dirty bool bytes."""
    fused = fuse._fused
    rng = np.random.default_rng(63700 + n)
    raw_u8 = rng.integers(0, 4, size=n, dtype=np.uint8)
    raw_u8[raw_u8 == 3] = 255
    dirty = raw_u8.view(np.bool_)
    expected = raw_u8 != 0

    words = fused.bitmask_pack(dirty)
    assert words.size == compressed.word_count(n)
    assert _padding_zero(words, n)
    _assert_same_bits(expected, fused.bitmask_unpack(words, n))
    assert fused.bitmask_count(words, n) == int(np.count_nonzero(expected))
    _assert_same_bits(np.flatnonzero(expected), fused.bitmask_nonzero(words, n))

    # Exercise all three density regimes of `bitmask_nonzero` (very sparse, medium, dense).
    if n >= 64:
        for prob in (0.01, 0.08, 0.5, 1.0):
            mask = rng.random(n) < prob
            mw = fused.bitmask_pack(mask)
            assert _padding_zero(mw, n)
            assert fused.bitmask_count(mw, n) == int(np.count_nonzero(mask))
            _assert_same_bits(np.flatnonzero(mask), fused.bitmask_nonzero(mw, n))


@pytest.mark.parametrize("dtype", CMP_DTYPES)
@pytest.mark.parametrize("n", EDGE_LENGTHS)
def test_bitmask_comparisons_and_range_edges(dtype: Any, n: int) -> None:
    """Scalar, array, and range comparisons match NumPy across all dtypes, ops, and edge lengths."""
    fused = fuse._fused
    a = _make_values(dtype, n, seed=63710 + n)
    b = _make_values(dtype, n, seed=63720 + n)
    lo = dtype(-0.5) if np.issubdtype(dtype, np.floating) else dtype(-50)
    hi = dtype(0.75) if np.issubdtype(dtype, np.floating) else dtype(120)

    for code, op_fn in CMP_OPS:
        ws = fused.bitmask_cmp_scalar(a, code, lo)
        assert _padding_zero(ws, n)
        _assert_same_bits(op_fn(a, lo), fused.bitmask_unpack(ws, n))

        wa = fused.bitmask_cmp_array(a, b, code)
        assert _padding_zero(wa, n)
        _assert_same_bits(op_fn(a, b), fused.bitmask_unpack(wa, n))

    for comb_code, comb_fn in COMBINE_OPS:
        for c1, fn1 in ((1, operator.ge), (0, operator.gt)):
            wr = fused.bitmask_cmp_range(a, c1, lo, 2, hi, comb_code)
            assert _padding_zero(wr, n)
            _assert_same_bits(comb_fn(fn1(a, lo), a < hi), fused.bitmask_unpack(wr, n))


@pytest.mark.parametrize("dtype", (np.float64, np.float32))
@pytest.mark.parametrize("n", (0, 1, 7, 63, 64, 65, 255, 256, 257, 1024, 4099))
def test_bitmask_nan_snan_signed_zero_and_predicates(dtype: Any, n: int) -> None:
    """IEEE-754 specials (qNaN, -NaN, payload NaN, sNaN, -0.0, inf, subnormal) match NumPy without traps."""
    fused = fuse._fused
    dt = np.dtype(dtype)
    if dt == np.float64:
        snan = struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000001))[0]
        pnan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000001234))[0]
        tiny = np.float64(np.finfo(np.float64).smallest_subnormal)
    else:
        snan = struct.unpack("<f", struct.pack("<I", 0x7F800001))[0]
        pnan = struct.unpack("<f", struct.pack("<I", 0x7FC01234))[0]
        tiny = np.float32(np.finfo(np.float32).smallest_subnormal)

    specials = np.array(
        [0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan, pnan, tiny, -tiny, 1.5, -1.5],
        dtype=dt,
    )
    arr = np.resize(specials, n).copy()
    arr_snan = arr.copy()
    if n > 0:
        arr_snan[n // 2] = snan

    with np.errstate(invalid="raise"):
        for code, op_fn in CMP_OPS:
            for sc in (dt.type(0.0), dt.type(-0.0), dt.type(np.nan), dt.type(np.inf)):
                ws = fused.bitmask_cmp_scalar(arr, code, sc)
                assert _padding_zero(ws, n)
                _assert_same_bits(op_fn(arr, sc), fused.bitmask_unpack(ws, n))

            wa = fused.bitmask_cmp_array(arr, arr[::-1].copy(), code)
            assert _padding_zero(wa, n)
            _assert_same_bits(op_fn(arr, arr[::-1]), fused.bitmask_unpack(wa, n))

        for pred_code, pred_fn in ((0, np.isfinite), (1, np.isnan), (2, np.isinf)):
            wp = fused.bitmask_unary_pred(arr_snan, pred_code)
            assert _padding_zero(wp, n)
            _assert_same_bits(pred_fn(arr_snan), fused.bitmask_unpack(wp, n))

        for comb_code, comb_fn in COMBINE_OPS:
            wr = fused.bitmask_cmp_range(arr, 1, dt.type(-0.0), 3, dt.type(0.0), comb_code)
            assert _padding_zero(wr, n)
            _assert_same_bits(
                comb_fn(arr >= dt.type(-0.0), arr <= dt.type(0.0)),
                fused.bitmask_unpack(wr, n),
            )


@pytest.mark.parametrize("n", EDGE_LENGTHS)
def test_bitmask_compress_where_maskfill_edges(n: int) -> None:
    """`compress`, `where`, and `maskfill` match NumPy across dtypes, scalar/full/compressed modes, and edges."""
    fused = fuse._fused
    rng = np.random.default_rng(63730 + n)
    mask = rng.random(n) < 0.43
    words = fused.bitmask_pack(mask)

    for dt in (np.uint8, np.bool_, np.float32, np.int32, np.float64, np.int64, np.complex128):
        if dt == np.complex128:
            data = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
        else:
            data = _make_values(dt, n, seed=63740 + n)
        _assert_same_bits(data[mask], fused.bitmask_compress(data, words, n))

    for dt in CMP_DTYPES:
        a = _make_values(dt, n, seed=63750 + n)
        b = _make_values(dt, n, seed=63760 + n)
        sc_a = dt(3.25) if np.issubdtype(dt, np.floating) else dt(7)
        sc_b = dt(-2.5) if np.issubdtype(dt, np.floating) else dt(-9)

        _assert_same_bits(np.where(mask, a, b), fused.bitmask_where(words, a, b, n, dt))
        _assert_same_bits(np.where(mask, sc_a, b), fused.bitmask_where(words, sc_a, b, n, dt))
        _assert_same_bits(np.where(mask, a, sc_b), fused.bitmask_where(words, a, sc_b, n, dt))
        _assert_same_bits(np.where(mask, sc_a, sc_b), fused.bitmask_where(words, sc_a, sc_b, n, dt))

        # Scalar, full-length, and compressed maskfill modes.
        t_sc = a.copy()
        exp_sc = a.copy()
        exp_sc[mask] = sc_b
        assert fused.bitmask_maskfill(t_sc, words, sc_b, n)
        _assert_same_bits(exp_sc, t_sc)

        t_full = a.copy()
        exp_full = a.copy()
        exp_full[mask] = b[mask]
        assert fused.bitmask_maskfill(t_full, words, b, n)
        _assert_same_bits(exp_full, t_full)

        t_comp = a.copy()
        comp_vals = b[mask].copy()
        exp_comp = a.copy()
        exp_comp[mask] = comp_vals
        assert fused.bitmask_maskfill(t_comp, words, comp_vals, n)
        _assert_same_bits(exp_comp, t_comp)


@pytest.mark.parametrize("width", BITPACKED_WIDTHS)
@pytest.mark.parametrize("mode", ("for", "delta"))
@pytest.mark.parametrize("n", (1, 64, 255, 256, 257, 768, 1024, 1025, 2305))
def test_bitpacked_vector_matches_portable_and_numpy(width: int, mode: str, n: int) -> None:
    """Vector (AVX-512/AVX2/NEON) bitpacked ops match portable C and NumPy bit-identically."""
    rng = np.random.default_rng(63800 + width * 19 + n)
    top = (1 << width) - 1
    if mode == "for":
        if width == 64:
            arr = rng.integers(
                np.iinfo(np.int64).min, np.iinfo(np.int64).max, size=n, dtype=np.int64, endpoint=True
            )
        else:
            residuals = rng.integers(0, top, size=n, dtype=np.uint64, endpoint=True)
            residuals[0] = 0
            residuals[-1] = top if n > 1 else 0
            arr = (residuals + np.uint64(2**64 - 9_000)).view(np.int64)
    else:
        residuals = rng.integers(0, top, size=n, dtype=np.uint64, endpoint=True)
        arr = (np.cumsum(residuals, dtype=np.uint64) + np.uint64(1 << 40)).view(np.int64)

    lz = get_lazy()
    results = {}
    for portable in (False, True):
        old = fuse._fused.bitpacked_force_portable(portable)
        try:
            bp = encode_bitpacked_int(arr, mode=mode, max_bit_width=64)
            raw = bp._node.value
            assert isinstance(raw, compressed.BitpackedInt)
            mid = int(arr[n // 2])
            lo, hi = sorted((int(arr[0]), int(arr[-1])))
            cmps = tuple(
                getattr(lz, name)(bp, mid).gather()
                for name in ("greater", "greater_equal", "less", "less_equal", "equal", "not_equal")
            )
            clipped = lz.clip(bp, lo, hi)
            results[portable] = (
                raw.materialize(),
                int(lz.sum(bp).gather()),
                int(lz.argmin(bp).gather()),
                int(lz.argmax(bp).gather()),
                clipped.gather() if hasattr(clipped, "gather") else clipped,
                cmps,
            )
        finally:
            fuse._fused.bitpacked_force_portable(old)

    vec, port = results[False], results[True]
    _assert_same_bits(arr, vec[0])
    _assert_same_bits(port[0], vec[0])
    assert vec[1] == port[1] == int(np.sum(arr))
    assert vec[2] == port[2] == int(np.argmin(arr))
    assert vec[3] == port[3] == int(np.argmax(arr))
    _assert_same_bits(port[4], vec[4])
    _assert_same_bits(np.clip(arr, *sorted((int(arr[0]), int(arr[-1])))), vec[4])
    for got_v, got_p, (_, op_fn) in zip(vec[5], port[5], CMP_OPS):
        _assert_same_bits(got_p, got_v)
        _assert_same_bits(op_fn(arr, int(arr[n // 2])), got_v)


@pytest.mark.parametrize("isa_override", ("auto", "avx2", "avx512", "invalid_value"))
def test_hotkernels_isa_env_parity(isa_override: str) -> None:
    """`HOTKERNELS_ISA` overrides produce bit-identical bitmask and bitpacked results without crashing."""
    script = """
import json, struct, numpy as np
from prototypes.lazy import encode_bitpacked_int, fuse, get_lazy
assert fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
f = fuse._fused
rng = np.random.default_rng(63799)
n = 4099
x = rng.standard_normal(n)
x[0] = -0.0
x[1] = 0.0
x[2] = np.nan
x[3] = struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000001))[0]
with np.errstate(invalid="raise"):
    wp = f.bitmask_unary_pred(x, 1)
    assert f.bitmask_count(wp, n) == int(np.count_nonzero(np.isnan(x)))
w = f.bitmask_cmp_range(x, 1, -0.5, 2, 0.5, 0)
comp = f.bitmask_compress(x, w, n)
idx = f.bitmask_nonzero(w, n)
assert np.array_equal(comp.view(np.uint64), x[(x >= -0.5) & (x < 0.5)].view(np.uint64))
assert np.array_equal(idx, np.flatnonzero((x >= -0.5) & (x < 0.5)))

arr = rng.integers(1000, 5000, size=n, dtype=np.int64)
arr[100] = np.iinfo(np.int64).max
arr[200] = np.iinfo(np.int64).min
bp = encode_bitpacked_int(arr, mode="for", max_bit_width=64)
lz = get_lazy()
assert np.array_equal(bp.gather(), arr)
assert int(lz.sum(bp).gather()) == int(np.sum(arr))
assert int(lz.argmin(bp).gather()) == int(np.argmin(arr))
assert int(lz.argmax(bp).gather()) == int(np.argmax(arr))
out = {"count": int(f.bitmask_count(w, n)), "sum": int(np.sum(arr))}
print(json.dumps(out))
"""
    env = os.environ.copy()
    env["HOTKERNELS_ISA"] = isa_override
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"count":' in proc.stdout
