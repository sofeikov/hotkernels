"""Tests for 1-bit packed boolean masks in `prototypes/lazy/` (issue 594)."""
from __future__ import annotations

import operator
import struct
from typing import Any, Iterator

import numpy as np
import pytest

from prototypes.lazy import array, compressed, evaluate, fuse, get_lazy, graph, record
from prototypes.lazy.compressed import Bitmask, RepKind
from prototypes.lazy.programs import corpus

# Boundary lengths covering empty, word edges, cache lines, and above `MIN_ELEMENTS`.
BOUNDARY_LENGTHS = (0, 1, 7, 8, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 40_000)
# Size large enough to trigger default bitmask planning under `fuse.MIN_ELEMENTS`.
LARGE_N = 40_000
# Supported comparison dtypes.
CMP_DTYPES = (np.float64, np.float32, np.int64, np.int32)
# Supported compress (`x[mask]`) dtypes.
COMPRESS_DTYPES = (np.float64, np.float32, np.int64, np.int32, np.complex128, np.uint8, np.bool_)
# Comparison operator tuples: (name, binary function).
CMP_OPS = (
    ("gt", operator.gt),
    ("ge", operator.ge),
    ("lt", operator.lt),
    ("le", operator.le),
    ("eq", operator.eq),
    ("ne", operator.ne),
)


@pytest.fixture(autouse=True)
def enable_bitmasks() -> Iterator[None]:
    """Enable fusion with bitpacked masks for each test and disable afterward."""
    assert fuse.enable(bitmasks=True)
    fused = fuse._fused
    assert fused is not None and hasattr(fused, "bitmask_pack")
    compressed.MATERIALIZATIONS["count"] = 0
    try:
        yield
    finally:
        fuse.disable()


def _assert_same_bits(expected: Any, got: Any) -> None:
    """Assert two NumPy arrays or scalars match in shape, dtype, and raw bytes."""
    if isinstance(expected, tuple):
        assert isinstance(got, tuple) and len(expected) == len(got)
        for e, g in zip(expected, got):
            _assert_same_bits(e, g)
        return
    ea = np.asarray(expected)
    ga = np.asarray(got)
    assert ea.shape == ga.shape
    assert ea.dtype == ga.dtype
    assert ea.tobytes() == ga.tobytes()


def _make_array(dtype: np.dtype, n: int, seed: int = 0) -> np.ndarray:
    """Build deterministic test data for a dtype and length."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt in (np.float64, np.float32):
        return rng.standard_normal(n).astype(dt)
    if dt == np.complex128:
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dt)
    if dt == np.uint8:
        return rng.integers(0, 256, size=n, dtype=dt)
    if dt == np.bool_:
        return rng.random(n) < 0.3
    return rng.integers(-100, 100, size=n, dtype=dt)


def _padding_bits_zero(words: np.ndarray, n: int) -> bool:
    """Return True when all padding bits beyond `n` in the final word are zero."""
    rem = n & 63
    if not rem or words.size == 0:
        return True
    mask = (1 << rem) - 1
    return (int(words[-1]) & ~mask) == 0


@pytest.mark.parametrize("n", BOUNDARY_LENGTHS)
def test_pack_unpack_not_padding_invariant(n: int) -> None:
    """Pack, unpack, and bitwise NOT preserve exact bits and zero trailing padding bits."""
    fused = fuse._fused
    rng = np.random.default_rng(100 + n)
    raw = rng.random(n) < 0.45
    words = fused.bitmask_pack(raw)
    assert words.size == compressed.word_count(n)
    assert _padding_bits_zero(words, n)
    unpacked = fused.bitmask_unpack(words, n)
    _assert_same_bits(raw, unpacked)
    assert set(np.unique(unpacked)).issubset({False, True})

    inv_words = fused.bitmask_not(words, n)
    assert _padding_bits_zero(inv_words, n)
    _assert_same_bits(~raw, fused.bitmask_unpack(inv_words, n))
    assert fused.bitmask_any(words, n) == bool(np.any(raw))
    assert fused.bitmask_all(words, n) == bool(np.all(raw))
    assert fused.bitmask_count(words, n) == int(np.count_nonzero(raw))
    _assert_same_bits(np.flatnonzero(raw), fused.bitmask_nonzero(words, n))


def test_pack_dirty_bool_bytes() -> None:
    """Dirty boolean byte values (2..255) are packed as True, matching NumPy."""
    raw_u8 = np.array([0, 1, 2, 127, 255, 0, 3, 42] * 17, dtype=np.uint8)
    dirty = raw_u8.view(np.bool_)
    bm = Bitmask.from_dense(dirty)
    assert _padding_bits_zero(bm.words, dirty.size)
    expected = raw_u8 != 0
    _assert_same_bits(expected, bm.materialize())


@pytest.mark.parametrize("dtype", CMP_DTYPES)
@pytest.mark.parametrize("op_name,op_fn", CMP_OPS)
def test_comparisons_scalar_and_array(dtype: Any, op_name: str, op_fn: Any) -> None:
    """All 6 comparisons match NumPy in `arr op c`, `c op arr`, and `arr op arr` forms."""
    a = _make_array(dtype, LARGE_N, seed=1)
    b = _make_array(dtype, LARGE_N, seed=2)
    scalar = 0.25 if np.issubdtype(dtype, np.floating) else 7
    lnp = get_lazy()
    la, lb = lnp.asarray(a), lnp.asarray(b)

    for expr_fn in (
        lambda x, y: np.count_nonzero(op_fn(x, scalar)),
        lambda x, y: np.count_nonzero(op_fn(scalar, x)),
        lambda x, y: np.count_nonzero(op_fn(x, y)),
    ):
        expected = expr_fn(a, b)
        got = expr_fn(la, lb).gather()
        _assert_same_bits(expected, got)


def test_cross_dtype_scalar_edge_cases() -> None:
    """Cross-dtype comparisons fall back safely and preserve NumPy's exact promotion."""
    i64 = np.arange(-10, LARGE_N - 10, dtype=np.int64)
    f64 = np.array([float(1 << 53), float((1 << 53) + 2)] * (LARGE_N // 2), dtype=np.float64)
    lnp = get_lazy()
    li64, lf64 = lnp.asarray(i64), lnp.asarray(f64)

    for expr in (
        lambda x: np.count_nonzero(x > 0.5),
        lambda x: np.count_nonzero(x > (1 << 63)),
        lambda x: np.count_nonzero(x < -(1 << 63) - 1),
    ):
        _assert_same_bits(expr(i64), expr(li64).gather())

    _assert_same_bits(
        np.count_nonzero(f64 > ((1 << 53) + 1)),
        np.count_nonzero(lf64 > ((1 << 53) + 1)).gather(),
    )


def test_ieee_special_values_and_no_fp_trap_on_qnan() -> None:
    """Comparisons and unary predicates match IEEE-754 on NaN, sNaN, -0.0, inf, subnormals."""
    snan_f64 = struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000001))[0]
    payload_nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000001234))[0]
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan, payload_nan, 5e-324, 1e-310, 1.5, -1.5],
                        dtype=np.float64)
    arr = np.resize(specials, LARGE_N).copy()
    arr_with_snan = arr.copy()
    arr_with_snan[123] = snan_f64

    lnp = get_lazy()
    la = lnp.asarray(arr)
    with np.errstate(invalid="raise"):
        for _, op_fn in CMP_OPS:
            _assert_same_bits(np.count_nonzero(op_fn(arr, 0.0)), np.count_nonzero(op_fn(la, 0.0)).gather())
            _assert_same_bits(np.count_nonzero(op_fn(arr, -0.0)), np.count_nonzero(op_fn(la, -0.0)).gather())
            _assert_same_bits(np.count_nonzero(op_fn(arr, np.nan)), np.count_nonzero(op_fn(la, np.nan)).gather())

    # Unary predicates inspect raw bits and never trap even with signalling NaNs.
    ls = lnp.asarray(arr_with_snan)
    with np.errstate(invalid="raise"):
        for pred in (np.isfinite, np.isnan, np.isinf):
            _assert_same_bits(np.count_nonzero(pred(arr_with_snan)), np.count_nonzero(pred(ls)).gather())


def test_range_predicate_fusion_and_logic() -> None:
    """Range predicates fuse into 1 pass and chain through &, |, ^, ~."""
    x = _make_array(np.float64, LARGE_N, seed=3)
    y = _make_array(np.float64, LARGE_N, seed=4)
    lnp = get_lazy()
    lx, ly = lnp.asarray(x), lnp.asarray(y)

    def pipeline(a: Any, b: Any) -> Any:
        m1 = (a >= -0.5) & (a < 0.5)
        m2 = (b < -1.0) | (b > 1.0)
        return ~(m1 ^ m2)

    expected = pipeline(x, y)
    with record.record_graphs() as rec:
        got = pipeline(lx, ly)
        # Keep mask unmaterialized before querying count_nonzero
        cnt = np.count_nonzero(got).gather()
        dense = got.gather()
    _assert_same_bits(np.count_nonzero(expected), cnt)
    _assert_same_bits(expected, dense)
    assert any(n.rep == "bitmask" for g in rec.graphs for n in g.nodes)


def test_inplace_mask_ops() -> None:
    """In-place &, |, ^, and logical_not(out=) match NumPy on packed masks."""
    x = _make_array(np.float64, LARGE_N, seed=5)
    y = _make_array(np.float64, LARGE_N, seed=6)
    lnp = get_lazy()

    def run(mod: Any, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
        m = (mod.asarray(a) > 0.0) & (mod.asarray(b) < 0.5)
        m2 = mod.asarray(a) < 1.0
        m &= m2
        mod.logical_not(m, out=m)
        m ^= (mod.asarray(b) > -0.2)
        return m, int(mod.count_nonzero(m))

    exp_m, exp_c = run(np, x, y)
    lm = (lnp.asarray(x) > 0.0) & (lnp.asarray(y) < 0.5)
    lm2 = lnp.asarray(x) < 1.0
    lm &= lm2
    lnp.logical_not(lm, out=lm)
    lm ^= (lnp.asarray(y) > -0.2)
    got_c = lnp.count_nonzero(lm).gather()
    got_m = lm.gather()
    assert int(got_c) == exp_c
    _assert_same_bits(exp_m, got_m)


def test_reductions_keepdims_and_single_bit_positions() -> None:
    """any, all, count_nonzero, and sum handle single bits at 0, 63, tail, and keepdims=True."""
    n = LARGE_N + 13
    for pos in (0, 63, 64, n - 1):
        arr = np.zeros(n, dtype=np.float64)
        arr[pos] = 1.0
        lnp = get_lazy()
        la = lnp.asarray(arr)
        m = la > 0.5
        assert bool(np.any(m).gather()) is True
        m2 = la > 0.5
        assert bool(np.all(m2).gather()) is False
        m3 = la > 0.5
        assert int(np.count_nonzero(m3).gather()) == 1
        m4 = la > 0.5
        _assert_same_bits(np.sum(arr > 0.5, keepdims=True), np.sum(m4, keepdims=True).gather())

    all_true = np.ones(n, dtype=np.float64)
    lt = lnp.asarray(all_true)
    assert bool(np.all(lt > 0.0).gather()) is True
    assert bool(np.any(lt < 0.0).gather()) is False


@pytest.mark.parametrize("dtype", COMPRESS_DTYPES)
@pytest.mark.parametrize("threshold", (10.0, 2.575, 1.64485, 0.0, -10.0))
def test_compress_selectivities_and_dtypes(dtype: Any, threshold: float) -> None:
    """x[mask] matches NumPy across 0%, 0.5%, 5%, 50%, and 100% selectivities and dtypes."""
    key = _make_array(np.float64, LARGE_N, seed=7)
    data = _make_array(dtype, LARGE_N, seed=8)
    lnp = get_lazy()
    lkey, ldata = lnp.asarray(key), lnp.asarray(data)
    expected = data[key > threshold]
    got = ldata[lkey > threshold].gather()
    _assert_same_bits(expected, got)


def test_nonzero_1d_and_2d() -> None:
    """flatnonzero and 1D/2D nonzero match NumPy bit-for-bit."""
    x = _make_array(np.float64, LARGE_N, seed=9)
    lnp = get_lazy()
    lx = lnp.asarray(x)
    _assert_same_bits(np.flatnonzero(x > 1.2), np.flatnonzero(lx > 1.2).gather())
    _assert_same_bits(np.nonzero(x > 1.2), tuple(a.gather() for a in np.nonzero(lx > 1.2)))

    x2 = x.reshape(200, 200)
    lx2 = lnp.asarray(x2)
    _assert_same_bits(np.nonzero(x2 > 1.2), tuple(a.gather() for a in np.nonzero(lx2 > 1.2)))


@pytest.mark.parametrize("dtype", CMP_DTYPES)
def test_where_and_masked_assignment(dtype: Any) -> None:
    """where(mask, a, b) and x[mask] = val match NumPy for scalar, full, and compressed values."""
    key = _make_array(np.float64, LARGE_N, seed=10)
    a = _make_array(dtype, LARGE_N, seed=11)
    b = _make_array(dtype, LARGE_N, seed=12)
    sc_a = 3.5 if np.issubdtype(dtype, np.floating) else 11
    sc_b = -2.0 if np.issubdtype(dtype, np.floating) else -7

    lnp = get_lazy()
    lk, la, lb = lnp.asarray(key), lnp.asarray(a), lnp.asarray(b)
    _assert_same_bits(np.where(key > 0.3, a, b), np.where(lk > 0.3, la, lb).gather())
    _assert_same_bits(np.where(key > 0.3, sc_a, b), np.where(lk > 0.3, sc_a, lb).gather())
    _assert_same_bits(np.where(key > 0.3, a, sc_b), np.where(lk > 0.3, la, sc_b).gather())
    _assert_same_bits(np.where(key > 0.3, sc_a, sc_b), np.where(lk > 0.3, sc_a, sc_b).gather())

    # Masked assignment with scalar, full-length array, and compressed values.
    exp_s = a.copy()
    exp_s[key > 0.5] = sc_a
    lt_s = lnp.array(a)
    lt_s[lk > 0.5] = sc_a
    _assert_same_bits(exp_s, lt_s.gather())

    exp_f = a.copy()
    exp_f[key > 0.5] = b[key > 0.5]
    lt_f = lnp.array(a)
    m = lk > 0.5
    lt_f[m] = lb[m]
    _assert_same_bits(exp_f, lt_f.gather())


def test_materialization_boundaries_and_strict_mode() -> None:
    """gather() materializes once with identity, strict raises NotGathered, fallback is transient."""
    x = _make_array(np.float64, LARGE_N, seed=13)
    lnp = get_lazy()
    lx = lnp.asarray(x)
    m = (lx >= -0.5) & (lx < 0.5)
    cnt = np.count_nonzero(m)
    assert int(cnt.gather()) == int(np.count_nonzero((x >= -0.5) & (x < 0.5)))
    assert type(m._node.value) is Bitmask
    assert m._node.rep == RepKind.BITMASK

    # Transient fallback (`astype`) leaves `m` compressed for subsequent readers.
    f = m.astype(np.float64)
    _assert_same_bits(((x >= -0.5) & (x < 0.5)).astype(np.float64), f.gather())
    assert type(m._node.value) is Bitmask

    # gather() materializes in place and preserves identity.
    g1 = m.gather()
    g2 = m.gather()
    assert g1 is g2
    assert type(m._node.value) is np.ndarray
    assert m._node.rep == RepKind.DENSE
    _assert_same_bits((x >= -0.5) & (x < 0.5), g1)

    # strict=True raises NotGathered before materializing.
    slnp = get_lazy(strict=True)
    sm = (slnp.asarray(x) >= -0.5) & (slnp.asarray(x) < 0.5)
    with pytest.raises(graph.NotGathered):
        np.asarray(sm)


def test_register_fusion_priority_over_bitmask() -> None:
    """Single-use `np.where(x <= c, a, b)` on float64 stays register-fused (`fuse_where_le_f64`) instead of emitting a Bitmask."""
    x = _make_array(np.float64, LARGE_N, seed=14)
    a = _make_array(np.float64, LARGE_N, seed=15)
    b = _make_array(np.float64, LARGE_N, seed=16)
    lnp = get_lazy()
    lx, la, lb = lnp.asarray(x), lnp.asarray(a), lnp.asarray(b)
    with record.record_graphs() as rec:
        out = np.where(lx <= 0.0, la, lb).gather()
    _assert_same_bits(np.where(x <= 0.0, a, b), out)
    assert not any(n.rep == "bitmask" for g in rec.graphs for n in g.nodes)


def test_watermark_counts_bitmask_physical_nbytes() -> None:
    """Pending memory audit uses physical_nbytes (1 bit/elem) rather than logical byte size."""
    n = 4 * 1024 * 1024  # 4 MiB dense bool vs 512 KiB bitmask
    x = np.zeros(n, dtype=np.float64)
    lnp = get_lazy()
    lx = lnp.asarray(x)
    m = (lx >= -1.0) & (lx < 1.0)
    cnt = np.count_nonzero(m)
    assert int(cnt.gather()) == n
    assert type(m._node.value) is Bitmask
    assert m._node.value.physical_nbytes == n // 8
    # Build a pending consumer reading the computed Bitmask and audit it.
    consumer = np.count_nonzero(m)
    pinned, _unheld, _boundary = graph.pending_memory_audit()
    assert pinned == n // 8
    assert int(consumer.gather()) == n


@pytest.mark.parametrize("name", ("azimint_naive", "mandelbrot2", "dlfs_convnet", "hdiff", "veros_eos"))
def test_corpus_programs_bit_exact_with_bitmasks(name: str) -> None:
    """Target and guard corpus programs remain bit-exact against eager NumPy."""
    progs = {p.name: p for p in corpus.programs()}
    if name not in progs:
        from prototypes.lazy.programs import codebases
        progs.update({p.name: p for p in codebases.programs()})
    prog = progs[name]
    if not prog.available:
        pytest.skip(f"{name} dependencies unavailable")
    inputs = prog.make(corpus.SMALL)
    expected = prog.run(np, inputs)
    lnp = get_lazy()

    def gather_tree(val: Any) -> Any:
        if isinstance(val, array.LazyArray):
            return val.gather()
        if isinstance(val, tuple):
            return tuple(gather_tree(item) for item in val)
        if isinstance(val, list):
            return [gather_tree(item) for item in val]
        return val

    got = gather_tree(prog.run(lnp, inputs))
    if isinstance(expected, tuple):
        for e, g in zip(expected, got):
            if isinstance(e, list):
                for ei, gi in zip(e, g):
                    _assert_same_bits(ei, gi)
            else:
                _assert_same_bits(e, g)
    else:
        _assert_same_bits(expected, got)


def test_range_predicate_fusion_plans_single_range_group() -> None:
    """Range predicates fuse both comparisons into one `_BitmaskRangeGroup`."""
    rng = np.random.default_rng(594)
    x = rng.standard_normal(LARGE_N)
    data = rng.standard_normal(LARGE_N)
    rad = rng.uniform(0.0, 1.0, LARGE_N)
    lnp = get_lazy()

    lx = lnp.asarray(x)
    out1 = lnp.count_nonzero((lx >= -0.5) & (lx < 0.5))
    todo1 = (evaluate.needed or evaluate._needed)([out1._node])
    plan1 = fuse._plan_nodes(todo1, dry_run=True)
    assert plan1 is not None
    assert sum(isinstance(g, fuse._BitmaskRangeGroup) for g in plan1.groups.values()) == 1
    assert len(plan1.inner) == 2
    assert int(out1.gather()) == int(np.count_nonzero((x >= -0.5) & (x < 0.5)))

    ldata, lrad = lnp.asarray(data), lnp.asarray(rad)
    rmax = lrad.max()
    r1 = rmax * 10 / 100
    r2 = rmax * 11 / 100
    out2 = ldata[lnp.logical_and(r1 <= lrad, lrad < r2)]
    todo2 = (evaluate.needed or evaluate._needed)([out2._node])
    plan2 = fuse._plan_nodes(todo2, dry_run=True)
    assert plan2 is not None
    assert sum(isinstance(g, fuse._BitmaskRangeGroup) for g in plan2.groups.values()) == 1
    assert len(plan2.inner) == 2
    rmax_np = rad.max()
    expected2 = data[np.logical_and(rmax_np * 10 / 100 <= rad, rad < rmax_np * 11 / 100)]
    _assert_same_bits(expected2, out2.gather())


def test_maskfill_reuses_target_in_place() -> None:
    """`x[mask] = scalar` under `_BitmaskOpGroup` reuses an unexposed target buffer in place."""
    rng = np.random.default_rng(617)
    arr = rng.standard_normal(LARGE_N)
    lnp = get_lazy()
    lx = lnp.copy(arr)
    # Force computation of the copy while keeping `lx` unexposed.
    orig_ptr = lx._node.value.__array_interface__["data"][0] if not lx._node.pending else None
    # Match `example`'s pattern: `mask` compares `abs(lx)` so the producer group does not hold `lx`.
    mask = np.abs(lx) > 1.0
    lx[mask] = 0.0
    assert lx._node.pending
    compressed.MATERIALIZATIONS["count"] = 0
    out = lx.gather()
    expected = arr.copy()
    expected[np.abs(expected) > 1.0] = 0.0
    _assert_same_bits(expected, out)
    assert compressed.MATERIALIZATIONS["count"] == 0
    if orig_ptr is not None:
        assert out.__array_interface__["data"][0] == orig_ptr


def test_inplace_logical_not_stays_bitmask() -> None:
    """`np.logical_not(m, m)` and `np.logical_not(m, out=other)` keep `Bitmask` with zero materializations."""
    rng = np.random.default_rng(618)
    a = rng.standard_normal(LARGE_N)
    b = rng.standard_normal(LARGE_N)
    lnp = get_lazy()
    la, lb = lnp.asarray(a), lnp.asarray(b)

    # In-place `np.logical_not(m, m)`.
    m = la > 0.0
    np.logical_not(m, m)
    compressed.MATERIALIZATIONS["count"] = 0
    got_inplace = lb[m].gather()
    assert m._node.rep == RepKind.BITMASK
    assert compressed.MATERIALIZATIONS["count"] == 0
    _assert_same_bits(b[np.logical_not(a > 0.0)], got_inplace)

    # Distinct output `np.logical_not(src, out=dst)`.
    src = la > 0.25
    dst = la < -0.25
    np.logical_not(src, out=dst)
    compressed.MATERIALIZATIONS["count"] = 0
    got_out = lb[dst].gather()
    assert dst._node.rep == RepKind.BITMASK
    assert compressed.MATERIALIZATIONS["count"] == 0
    _assert_same_bits(b[np.logical_not(a > 0.25)], got_out)
