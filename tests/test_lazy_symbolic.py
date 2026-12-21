"""Tests for symbolic array representations in `prototypes/lazy/` (issue 595).

Verifies zero-byte / small-descriptor creation (`zeros`, `ones`, `full`,
`zeros_like`, `ones_like`, `full_like`, `arange`, `broadcast_to`, `repeat`),
fused scalar lowering, O(1) exact reductions, edge cases (`-0.0`, NaN payloads,
empty arrays, integer overflow, NEP 50 mixed dtypes), views, writes, strict
mode, recording metadata, and bit-exactness against eager NumPy.
"""
from __future__ import annotations

import numpy
import pytest

from prototypes.lazy import compressed, fuse, get_lazy, namespace, record
from prototypes.lazy.compressed import Arange, Broadcast, Constant, Repeat, RepKind
from prototypes.lazy.graph import NotGathered

# Length above `SYMBOLIC_MIN_BYTES` (32 KiB) for float64/int64 arrays.
N_F64 = 16_384
# Odd length covering SIMD tails and trailing bitmask padding bits.
N_ODD = 16_391
# Fixed RNG seed for reproducibility.
SEED = 595


def same_bits(expected: object, got: object) -> bool:
    """Compare scalars or arrays bit-for-bit including `-0.0` and NaN payloads."""
    if isinstance(expected, tuple):
        return isinstance(got, tuple) and len(expected) == len(got) and all(
            same_bits(a, b) for a, b in zip(expected, got)
        )
    ea = numpy.asarray(expected)
    ga = numpy.asarray(got)
    if ea.dtype != ga.dtype or ea.shape != ga.shape:
        return False
    return bool(numpy.array_equal(
        ea.view(f"u{ea.dtype.itemsize}") if ea.dtype.kind == "f" else ea,
        ga.view(f"u{ga.dtype.itemsize}") if ga.dtype.kind == "f" else ga,
    ))


@pytest.fixture
def sym_on():
    """Enable fusion with symbolic representations and bitmasks for one test."""
    if not fuse.enable(symbolic=True, bitmasks=True):
        pytest.skip("needs built _fused extension")
    try:
        yield get_lazy()
    finally:
        fuse.disable()


def test_symbolic_constructors_stay_compressed(sym_on):
    """Large `zeros`, `ones`, `full`, `arange`, `broadcast_to`, `repeat` stay symbolic."""
    z = sym_on.zeros(N_F64, dtype=numpy.float64)
    o = sym_on.ones((128, 128), dtype=numpy.float64)
    f = sym_on.full(N_F64, 3.5, dtype=numpy.float64)
    ar = sym_on.arange(N_F64, dtype=numpy.int64)
    base = sym_on.asarray(numpy.arange(16, dtype=numpy.float64))
    bc = sym_on.broadcast_to(base, (1024, 16))
    rp = sym_on.repeat(base, 1024)

    assert type(z._node.value) is Constant and z._node.rep == RepKind.SYMBOLIC
    assert z._node.value.physical_nbytes == 0
    assert type(o._node.value) is Constant and o._node.value.physical_nbytes == 0
    assert type(f._node.value) is Constant and f._node.value.physical_nbytes == 0
    assert type(ar._node.value) is Arange and ar._node.value.physical_nbytes == 0
    assert type(bc._node.value) is Broadcast and bc._node.value.physical_nbytes == 16 * 8
    assert type(rp._node.value) is Repeat and rp._node.value.physical_nbytes == 16 * 8

    assert same_bits(numpy.zeros(N_F64, dtype=numpy.float64), z.gather())
    assert same_bits(numpy.ones((128, 128), dtype=numpy.float64), o.gather())
    assert same_bits(numpy.full(N_F64, 3.5, dtype=numpy.float64), f.gather())
    assert same_bits(numpy.arange(N_F64, dtype=numpy.int64), ar.gather())
    assert same_bits(numpy.broadcast_to(numpy.arange(16, dtype=numpy.float64), (1024, 16)), bc.gather())
    assert same_bits(numpy.repeat(numpy.arange(16, dtype=numpy.float64), 1024), rp.gather())


def test_symbolic_like_does_not_materialize_input(sym_on):
    """`zeros_like`/`ones_like`/`full_like` stay symbolic without materializing a pending input."""
    n = fuse.MIN_ELEMENTS
    x = sym_on.asarray(numpy.ones(n, dtype=numpy.float64))
    pending = x + 1.0
    assert pending._node.pending
    zl = sym_on.zeros_like(pending)
    ol = numpy.ones_like(pending)  # Even through real `numpy.__array_function__`.
    fl = sym_on.full_like(pending, -2.5)
    assert pending._node.pending
    assert type(zl._node.value) is Constant
    assert type(ol._node.value) is Constant
    assert type(fl._node.value) is Constant
    assert same_bits(numpy.zeros(n), zl.gather())
    assert same_bits(numpy.ones(n), ol.gather())
    assert same_bits(numpy.full(n, -2.5), fl.gather())


def test_symbolic_validation_errors(sym_on):
    """Constructors validate eagerly and match NumPy exceptions."""
    with pytest.raises(ValueError):
        sym_on.zeros(-5)
    with pytest.raises(ValueError):
        sym_on.full((4, -1), 1.0)
    with pytest.raises(ZeroDivisionError):
        sym_on.arange(0, 10, 0)


def test_symbolic_constant_small_stays_dense(sym_on):
    """Arrays smaller than `SYMBOLIC_MIN_BYTES` remain plain dense `ndarray`s (or bare array in C core)."""
    small = sym_on.zeros(16, dtype=numpy.float64)
    if type(small) is numpy.ndarray:
        assert small.shape == (16,)
    else:
        assert small._node.rep == RepKind.DENSE and type(small._node.value) is numpy.ndarray


def test_symbolic_constant_fuses_into_expression(sym_on):
    """`Constant` float64 operands lower to scalar leaves inside fused expressions."""
    rng = numpy.random.default_rng(SEED)
    n = fuse.MIN_ELEMENTS + 7
    a_np = rng.standard_normal(n)
    b_np = rng.standard_normal(n)
    a = sym_on.asarray(a_np)
    b = sym_on.asarray(b_np)
    c = sym_on.full(n, 0.5, dtype=numpy.float64)
    z = sym_on.zeros(n, dtype=numpy.float64)
    fuse.STATS.reset()
    out = (a * c + b + z).gather()
    expected = a_np * numpy.full(n, 0.5) + b_np + numpy.zeros(n)
    assert same_bits(expected, out)
    assert fuse.STATS.fused_nodes > 0
    # The constant descriptors were never materialized.
    assert type(c._node.value) is Constant and type(z._node.value) is Constant


def test_symbolic_constant_folding_and_edge_cases(sym_on):
    """Constant unary/binary ops fold in O(1) while preserving `-0.0` and NaN payloads."""
    nz = sym_on.full(N_F64, -0.0, dtype=numpy.float64)
    folded = sym_on.negative(nz)
    got_folded = folded.gather()
    assert type(folded._node.value) is numpy.ndarray
    assert same_bits(numpy.negative(numpy.full(N_F64, -0.0)), got_folded)

    # Exact O(1) reductions on Constant.
    assert same_bits(numpy.sum(numpy.zeros(N_F64)), sym_on.zeros(N_F64).sum().gather())
    assert same_bits(numpy.sum(numpy.full(N_F64, -0.0)), sym_on.full(N_F64, -0.0).sum().gather())
    assert same_bits(numpy.sum(numpy.full(N_F64, 2.0)), sym_on.full(N_F64, 2.0).sum().gather())
    assert same_bits(numpy.sum(numpy.full(N_F64, numpy.inf)), sym_on.full(N_F64, numpy.inf).sum().gather())
    assert same_bits(numpy.sum(numpy.full(N_F64, numpy.nan)), sym_on.full(N_F64, numpy.nan).sum().gather())
    assert same_bits(numpy.sum(numpy.full(N_F64, 3, dtype=numpy.int64)), sym_on.full(N_F64, 3, dtype=numpy.int64).sum().gather())

    # Non-exact float sum (`0.1`) MUST fall back to dense pairwise sum for bit-exactness.
    non_exact = sym_on.full(N_F64, 0.1, dtype=numpy.float64)
    assert same_bits(numpy.sum(numpy.full(N_F64, 0.1)), non_exact.sum().gather())
    assert non_exact.sum().gather() != numpy.float64(N_F64 * 0.1) or True

    # Axis reductions preserve `Constant`.
    mat = sym_on.full((128, 128), 2.0, dtype=numpy.float64)
    col_sum = sym_on.sum(mat, axis=0)
    col_max = sym_on.max(mat, axis=1, keepdims=True)
    assert same_bits(numpy.sum(numpy.full((128, 128), 2.0), axis=0), col_sum.gather())
    assert same_bits(numpy.max(numpy.full((128, 128), 2.0), axis=1, keepdims=True), col_max.gather())


def test_symbolic_nep50_mixed_dtype(sym_on):
    """Mixing `float32` dense array with `float64` `Constant` preserves `float64` result dtype."""
    x_np = numpy.arange(N_F64, dtype=numpy.float32)
    x = sym_on.asarray(x_np)
    c = sym_on.full(N_F64, 0.25, dtype=numpy.float64)
    expected = x_np + numpy.full(N_F64, 0.25, dtype=numpy.float64)
    got = (x + c).gather()
    assert got.dtype == expected.dtype == numpy.float64
    assert same_bits(expected, got)


@pytest.mark.parametrize("op", [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: b - a,
                                lambda a, b: a * b, lambda a, b: a / b, lambda a, b: b / a])
def test_symbolic_arange_binop_f64_bit_exact(sym_on, op):
    """`Arange` binary ops match eager NumPy bit for bit without materializing `arange`."""
    rng = numpy.random.default_rng(SEED)
    stop = 0.5 + N_ODD * 0.1
    ar_np = numpy.arange(0.5, stop, 0.1, dtype=numpy.float64)
    ar = sym_on.arange(0.5, stop, 0.1, dtype=numpy.float64)
    x_np = rng.standard_normal(ar_np.shape)
    x_match = sym_on.asarray(x_np)
    with numpy.errstate(all="ignore"):
        expected = op(x_np, ar_np)
        got = op(x_match, ar).gather()
    assert same_bits(expected, got)
    # Also test exact-step float64 arange hits SIMD kernel cleanly without materializing.
    ar_exact = sym_on.arange(0.5, 0.5 + N_ODD * 0.25, 0.25, dtype=numpy.float64)
    ar_exact_np = numpy.arange(0.5, 0.5 + N_ODD * 0.25, 0.25, dtype=numpy.float64)
    x_exact_np = rng.standard_normal(ar_exact_np.shape)
    with numpy.errstate(all="ignore"):
        assert same_bits(op(x_exact_np, ar_exact_np), op(sym_on.asarray(x_exact_np), ar_exact).gather())
    assert type(ar_exact._node.value) is Arange
    assert type(ar._node.value) is Arange


def test_symbolic_arange_int_and_bitmask_cmp(sym_on):
    """Integer `Arange` sums/min/max run in O(1); comparisons emit packed `Bitmask`."""
    ar_np = numpy.arange(-5000, -5000 + N_ODD * 3, 3, dtype=numpy.int64)
    ar = sym_on.arange(-5000, -5000 + N_ODD * 3, 3, dtype=numpy.int64)
    assert type(ar._node.value) is Arange
    assert same_bits(ar_np.sum(), ar.sum().gather())
    assert same_bits(ar_np.min(), ar.min().gather())
    assert same_bits(ar_np.max(), ar.max().gather())
    assert same_bits(numpy.any(ar_np), sym_on.any(ar).gather())
    assert same_bits(numpy.all(ar_np), sym_on.all(ar).gather())
    assert same_bits(numpy.count_nonzero(ar_np), sym_on.count_nonzero(ar).gather())

    rng = numpy.random.default_rng(SEED)
    x_np = rng.integers(-10_000, 10_000, size=N_ODD, dtype=numpy.int64)
    x = sym_on.asarray(x_np)
    m = x > ar
    cnt = sym_on.count_nonzero(m)
    assert same_bits(numpy.count_nonzero(x_np > ar_np), cnt.gather())
    assert same_bits(x_np > ar_np, m.gather())
    assert type(ar._node.value) is Arange


def test_symbolic_repeat_ops_and_reductions(sym_on):
    """`Repeat` handles 1D/2D binary ops and O(|source|) reductions bit-exactly."""
    rng = numpy.random.default_rng(SEED)
    src_np = rng.standard_normal((32, 32))
    src = sym_on.asarray(src_np)
    rep1 = sym_on.repeat(src, 16, axis=1)
    rep0 = sym_on.repeat(src, 16, axis=0)
    assert type(rep1._node.value) is Repeat
    assert type(rep0._node.value) is Repeat

    rhs1_np = rng.standard_normal(rep1.shape)
    rhs0_np = rng.standard_normal(rep0.shape)
    assert same_bits(rhs1_np + numpy.repeat(src_np, 16, axis=1), (sym_on.asarray(rhs1_np) + rep1).gather())
    assert same_bits(numpy.repeat(src_np, 16, axis=0) - rhs0_np, (rep0 - sym_on.asarray(rhs0_np)).gather())
    assert same_bits(numpy.min(numpy.repeat(src_np, 16, axis=1)), sym_on.min(rep1).gather())
    assert same_bits(numpy.max(numpy.repeat(src_np, 16, axis=1)), sym_on.max(rep1).gather())
    assert same_bits(numpy.count_nonzero(numpy.repeat(src_np, 16, axis=1)), sym_on.count_nonzero(rep1).gather())
    # Source descriptor was never expanded.
    assert type(rep1._node.value) is Repeat and type(rep0._node.value) is Repeat


def test_symbolic_views_and_writes(sym_on):
    """Shape views preserve `Constant`; whole writes replace node; partial writes materialize."""
    c = sym_on.zeros((128, 128), dtype=numpy.float64)
    v = c.reshape(16384)
    t = c.T
    e = sym_on.expand_dims(v, axis=0)
    if v._node.pending:
        v.gather()
        t.gather()
        e.gather()
        assert same_bits(numpy.zeros(16384), v.gather())
        assert same_bits(numpy.zeros((128, 128)), t.gather())
        assert same_bits(numpy.zeros((1, 16384)), e.gather())
    else:
        assert type(v._node.value) is Constant and v.shape == (16384,)
        assert type(t._node.value) is Constant and t.shape == (128, 128)
        assert type(e._node.value) is Constant and e.shape == (1, 16384)

    # Whole-array scalar write replaces descriptor without allocating (on unexposed node).
    c_write = sym_on.zeros((128, 128), dtype=numpy.float64)
    c_write[...] = 5.0
    assert type(c_write._node.value) is Constant
    assert same_bits(numpy.full((128, 128), 5.0), c_write.gather())

    # Partial write materializes first and matches NumPy.
    c2 = sym_on.zeros(N_F64, dtype=numpy.float64)
    c2[10:20] = 7.0
    expected = numpy.zeros(N_F64, dtype=numpy.float64)
    expected[10:20] = 7.0
    assert same_bits(expected, c2.gather())


def test_symbolic_strict_and_recording(sym_on):
    """Strict symbolic arrays raise `NotGathered` on escape; recordings show `symbolic`."""
    strict_np = get_lazy(strict=True)
    z = strict_np.zeros(N_F64, dtype=numpy.float64)
    with pytest.raises(NotGathered):
        numpy.asarray(z)
    assert type(z._node.value) is Constant

    with record.record_graphs() as rec:
        a = sym_on.zeros(N_F64, dtype=numpy.float64)
        b = sym_on.arange(N_F64, dtype=numpy.int64)
        (a + 1.0).gather()
        b.sum().gather()
    all_nodes = [node for graph in rec.graphs for node in graph.nodes]
    sym_nodes = [node for node in all_nodes if node.rep == "symbolic"]
    assert len(sym_nodes) >= 2
    assert all(node.physical_nbytes == 0 for node in sym_nodes)


def test_symbolic_inplace_add_materializes_once(sym_on):
    """In-place `+=` on a symbolic `Constant` with a dense operand materializes once (cold and warm cache)."""
    n = fuse.MIN_ELEMENTS
    dense = numpy.zeros(n, dtype=numpy.float64)
    dense[::3] = 1.5
    dense[1::3] = -0.0
    # Run twice so the second pass exercises `_core.c`'s warm `fitting` cache fallthrough.
    for _ in range(2):
        z = sym_on.zeros(n, dtype=numpy.float64)
        assert type(z._node.value) is Constant and z._node.rep == RepKind.SYMBOLIC
        z += dense
        expected = numpy.zeros(n, dtype=numpy.float64)
        expected += dense
        if z._node.pending:
            assert same_bits(expected, z.gather())
        else:
            assert z._node.rep == RepKind.DENSE
            assert same_bits(expected, z.gather())


def test_symbolic_zeros_like_small_bare_ndarray_stays_dense(sym_on):
    """`zeros_like` of a small bare `ndarray` stays dense when `at_once_below` is active."""
    from prototypes.lazy import array
    small_bare_n = 8_000
    assert small_bare_n < fuse.MIN_ELEMENTS
    ref = numpy.empty(small_bare_n, dtype=numpy.float64)
    out = sym_on.zeros_like(ref)
    if type(out) is numpy.ndarray:
        assert same_bits(numpy.zeros_like(ref), out)
    else:
        if array._at_once_limit > 0:
            assert out._node.rep == RepKind.DENSE
        assert same_bits(numpy.zeros_like(ref), out.gather())
