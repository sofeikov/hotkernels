"""Tests for bit-packed decimal `float64` columns compared without decoding (issue 662)."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from prototypes.lazy import compressed, encode_decimal, fuse, get_lazy, record_graphs


@pytest.fixture(scope="module", autouse=True)
def _enable_fusion():
    """Enable fusion with bitmasks and compressed ops for the module and disable on teardown."""
    ok = fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    if not ok:
        pytest.skip("_fused extension is not built")
    yield
    fuse.disable()


def _g(val):
    """Gather a `LazyArray`, or return an already-computed value."""
    return val.gather() if hasattr(val, "gather") else val


def _assert_bits_equal(got: np.ndarray, expected: np.ndarray) -> None:
    """Assert identical shape, dtype, and exact IEEE-754 bit patterns."""
    assert got.dtype == np.float64
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("n", [0, 1, 7, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 2500, 4097])
@pytest.mark.parametrize("kind", ["div_2", "mul_2", "int_0", "int_3"])
def test_roundtrip_modes_and_lengths(n: int, kind: str) -> None:
    """Exact bit-for-bit round-trip across DIV, MUL, and INT modes and boundary lengths."""
    rng = np.random.default_rng(6620 + n * 7 + len(kind))
    if n == 0:
        arr = np.empty(0, dtype=np.float64)
    elif kind == "div_2":
        arr = np.round(rng.uniform(-500.0, 500.0, size=n), 2)
    elif kind == "mul_2":
        arr = rng.integers(-50_000, 50_000, size=n, dtype=np.int64).astype(np.float64) * 0.01
    elif kind == "int_0":
        arr = rng.integers(-10_000, 10_000, size=n, dtype=np.int64).astype(np.float64)
    else:
        arr = rng.integers(-1000, 1000, size=n, dtype=np.int64).astype(np.float64) * 1000.0
    dec = encode_decimal(arr, max_bit_width=64.0)
    if n >= 256:
        assert dec._node.rep == compressed.RepKind.ALP_FLOAT
        raw = dec._node.value
        assert isinstance(raw, compressed.DecimalFloat)
        _assert_bits_equal(raw._unpack_python(), arr)
    _assert_bits_equal(_g(dec), arr)


def test_roundtrip_many_scales_and_mixed_blocks() -> None:
    """Decimal places 0..10 and mixed-scale blocks round-trip bit-exactly."""
    rng = np.random.default_rng(6621)
    for scale in range(0, 11):
        arr = np.round(rng.uniform(-100.0, 100.0, size=2048), scale)
        dec = encode_decimal(arr, max_bit_width=64.0)
        assert dec._node.rep == compressed.RepKind.ALP_FLOAT
        _assert_bits_equal(dec._node.value._unpack_python(), arr)
        _assert_bits_equal(_g(dec), arr)

    # First half 2 decimals, second half 3 decimals (tests second candidate selection).
    part1 = np.round(rng.uniform(0.0, 500.0, size=2048), 2)
    part2 = np.round(rng.uniform(0.0, 50.0, size=2048), 3)
    mixed = np.concatenate([part1, part2])
    dec_m = encode_decimal(mixed, max_bit_width=64.0)
    assert dec_m._node.rep == compressed.RepKind.ALP_FLOAT
    _assert_bits_equal(_g(dec_m), mixed)


def test_special_ieee754_values_and_thresholds() -> None:
    """Special IEEE-754 values round-trip bit-exactly and match NumPy under all 6 ops."""
    rng = np.random.default_rng(6622)
    n = 4096
    arr = np.round(rng.uniform(-200.0, 200.0, size=n), 2)

    snan_pos = np.uint64(0x7FF0000000000001).view(np.float64)
    snan_neg = np.uint64(0xFFF0000000000001).view(np.float64)
    qnan_payload = np.uint64(0x7FF8000000001234).view(np.float64)
    neg_qnan = np.uint64(0xFFF800000000ABCD).view(np.float64)
    subnormal = np.uint64(1).view(np.float64)
    neg_subnormal = np.uint64(0x8000000000000001).view(np.float64)
    specials = [
        0.0, -0.0, np.inf, -np.inf, np.nan, snan_pos, snan_neg,
        qnan_payload, neg_qnan, subnormal, neg_subnormal,
        np.finfo(np.float64).max, -np.finfo(np.float64).max,
        np.finfo(np.float64).tiny, -np.finfo(np.float64).tiny,
        1e20, -1e20, 0.1234567890123456, -99.9999999,
    ]
    for i, val in enumerate(specials):
        arr[i * 17] = val
    # Make block 2 entirely non-decimal / NaN (forces DEC_MODE_RAW).
    raw_block = np.arange(1024, dtype=np.float64) * np.pi
    raw_block[0] = snan_pos
    raw_block[1] = -0.0
    raw_block[2] = np.inf
    raw_block[3] = qnan_payload
    arr[2048:3072] = raw_block

    dec = encode_decimal(arr, max_bit_width=64.0)
    assert dec._node.rep == compressed.RepKind.ALP_FLOAT
    assert int(dec._node.value.modes[2]) == compressed.DEC_MODE_RAW

    lz = get_lazy()
    thresholds = [
        -np.inf, -1e20, -200.01, -200.0, -0.01, -0.0, 0.0, subnormal,
        np.nextafter(0.0, 1.0), np.nextafter(12.34, -np.inf), 12.34,
        np.nextafter(12.34, np.inf), 12.345, 200.0, 200.01, 1e20,
        np.inf, np.nan,
    ]
    ops = (lz.greater, lz.greater_equal, lz.less, lz.less_equal, lz.equal, lz.not_equal)
    for t in thresholds:
        for op in ops:
            np_op = getattr(np, op.__name__)
            res = op(dec, t)
            assert res._node.rep in (compressed.RepKind.BITMASK, compressed.RepKind.DENSE)
            np.testing.assert_array_equal(_g(res), np_op(arr, t))
            # Reversed operand order.
            rev = op(t, dec)
            np.testing.assert_array_equal(_g(rev), np_op(t, arr))
            # Reduced directly on the packed bitmask.
            assert int(_g(lz.count_nonzero(op(dec, t)))) == int(np.count_nonzero(np_op(arr, t)))

    # 0-d LazyArray threshold.
    t0 = lz.asarray(np.float64(12.34))
    np.testing.assert_array_equal(_g(dec > t0), arr > np.float64(12.34))
    np.testing.assert_array_equal(_g(t0 <= dec), np.float64(12.34) <= arr)

    # Unary FP predicates.
    for pred in (lz.isnan, lz.isinf, lz.isfinite):
        np_pred = getattr(np, pred.__name__)
        res = pred(dec)
        np.testing.assert_array_equal(_g(res), np_pred(arr))
        assert int(_g(lz.count_nonzero(pred(dec)))) == int(np.count_nonzero(np_pred(arr)))

    # Exact bit-for-bit decode (including signalling NaN payloads and -0.0).
    _assert_bits_equal(dec._node.value._unpack_python(), arr)
    _assert_bits_equal(_g(dec), arr)


def test_range_comparisons_all_combinations() -> None:
    """Fused range comparisons match NumPy for all operator pairs, combines, and edge thresholds."""
    rng = np.random.default_rng(6623)
    arr = np.round(rng.uniform(-100.0, 100.0, size=3000), 2)
    arr[5] = np.nan
    arr[17] = np.inf
    arr[31] = -np.inf
    arr[45] = -0.0
    arr[99] = np.pi
    dec = encode_decimal(arr, max_bit_width=64.0)
    assert dec._node.rep == compressed.RepKind.ALP_FLOAT
    lz = get_lazy()

    ops = (
        (lambda x, c: x > c, lambda x, c: x > c),
        (lambda x, c: x >= c, lambda x, c: x >= c),
        (lambda x, c: x < c, lambda x, c: x < c),
        (lambda x, c: x <= c, lambda x, c: x <= c),
        (lambda x, c: x == c, lambda x, c: x == c),
        (lambda x, c: x != c, lambda x, c: x != c),
    )
    pairs = [
        (-50.0, 50.0),
        (50.0, -50.0),
        (12.34, 12.34),
        (12.34, np.nextafter(12.34, np.inf)),
        (-0.0, 0.0),
        (-np.inf, 10.0),
        (10.0, np.inf),
        (np.nan, 10.0),
        (10.0, np.nan),
        (np.nan, np.nan),
        (-500.0, 500.0),
    ]
    for c1, c2 in pairs:
        for lo_l, lo_n in ops:
            for hi_l, hi_n in ops:
                for comb_l, comb_n in (
                    (lambda a, b: a & b, lambda a, b: a & b),
                    (lambda a, b: a | b, lambda a, b: a | b),
                    (lambda a, b: a ^ b, lambda a, b: a ^ b),
                ):
                    got = int(_g(lz.count_nonzero(comb_l(lo_l(dec, c1), hi_l(dec, c2)))))
                    exp = int(np.count_nonzero(comb_n(lo_n(arr, c1), hi_n(arr, c2))))
                    assert got == exp, f"mismatch for c1={c1} c2={c2}"


def test_pfor_outlier_promotion_and_shapes() -> None:
    """Lognormal prices trigger PFOR outlier promotion and preserve 2D/3D shapes and parity."""
    rng = np.random.default_rng(6624)
    arr = np.round(rng.lognormal(2.5, 1.0, size=8192), 2).reshape(64, 128)
    arr[0, 0] = 5000.0
    arr[10, 5] = -9999.99
    dec = encode_decimal(arr, max_bit_width=64.0)
    assert dec._node.rep == compressed.RepKind.ALP_FLOAT
    assert dec._node.value.exc_pos.size > 0
    assert dec._node.value.physical_nbytes < arr.nbytes

    lz = get_lazy()
    np.testing.assert_array_equal(_g(dec >= 20.0), arr >= 20.0)
    assert int(_g(lz.count_nonzero((dec >= 5.0) & (dec < 50.0)))) == int(
        np.count_nonzero((arr >= 5.0) & (arr < 50.0))
    )
    _assert_bits_equal(dec._node.value._unpack_python().reshape(arr.shape), arr)
    _assert_bits_equal(_g(dec), arr)


def test_probe_rejection_fallbacks_and_strict() -> None:
    """Non-decimal floats, wrong dtypes, empty, and 0-D inputs fall back cleanly to dense."""
    rng = np.random.default_rng(6625)
    noisy = rng.random(65_536)
    dec_noisy = encode_decimal(noisy)
    assert dec_noisy._node.rep == compressed.RepKind.DENSE
    _assert_bits_equal(_g(dec_noisy), noisy)

    # Non-float64, empty, 0-d fall back.
    for other in (
        np.arange(2048, dtype=np.float32),
        np.arange(2048, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array(1.25, dtype=np.float64),
    ):
        res = encode_decimal(other)
        assert res._node.rep == compressed.RepKind.DENSE
        np.testing.assert_array_equal(_g(res), other)

    # Non-contiguous view input.
    base = np.round(rng.uniform(0.0, 100.0, size=4096), 2)[::2]
    assert not base.flags.c_contiguous
    dec_nc = encode_decimal(base, max_bit_width=64.0)
    assert dec_nc._node.rep == compressed.RepKind.ALP_FLOAT
    _assert_bits_equal(_g(dec_nc), base)

    # Strict mode preserved.
    strict_dec = encode_decimal(np.round(rng.uniform(0.0, 100.0, size=2048), 2), strict=True)
    assert strict_dec._node.strict is True

    # Portable path parity.
    prev = fuse._fused.bitpacked_force_portable(True)
    try:
        arr = np.round(rng.uniform(-100.0, 100.0, size=2500), 2)
        arr[10] = np.nan
        arr[20] = -0.0
        dec_p = encode_decimal(arr, max_bit_width=64.0)
        lz = get_lazy()
        np.testing.assert_array_equal(_g(dec_p > 12.34), arr > 12.34)
        np.testing.assert_array_equal(_g((dec_p >= -10.0) & (dec_p < 25.0)), (arr >= -10.0) & (arr < 25.0))
        _assert_bits_equal(_g(dec_p), arr)
    finally:
        fuse._fused.bitpacked_force_portable(prev)

    # record_graphs sees alp_float without crashing.
    arr = np.round(rng.uniform(0.0, 50.0, size=2048), 2)
    with record_graphs() as rec:
        dec_r = encode_decimal(arr)
        _ = _g(get_lazy().count_nonzero(dec_r > 25.0))
    assert rec is not None


def test_concurrent_mutation_during_encode() -> None:
    """Concurrent writes during encode_decimal never crash or violate bitmask bounds."""
    rng = np.random.default_rng(6626)
    arr = np.round(rng.uniform(0.0, 100.0, size=16_384), 2)
    stop = threading.Event()

    def mutate() -> None:
        toggle = False
        while not stop.is_set():
            arr[::64] = np.nan if toggle else 12345.67
            toggle = not toggle

    t = threading.Thread(target=mutate)
    t.start()
    try:
        for _ in range(10):
            dec = encode_decimal(arr, max_bit_width=64.0)
            out = _g(dec > 50.0)
            assert out.shape == arr.shape and out.dtype == np.bool_
            decoded = _g(dec)
            assert decoded.shape == arr.shape and decoded.dtype == np.float64
    finally:
        stop.set()
        t.join()
