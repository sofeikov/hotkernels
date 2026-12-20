"""Tests for SIMD bitpacked int64 (FOR/DELTA) and the ALP float64 spike (issue 597)."""
from __future__ import annotations

import numpy as np
import pytest

from prototypes.lazy import compressed, encode_bitpacked_int, fuse, get_lazy


@pytest.fixture(scope="module", autouse=True)
def _enable_fusion():
    """Enable fusion with compressed ops for the module and disable on teardown."""
    ok = fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True)
    if not ok:
        pytest.skip("_fused extension is not built")
    yield
    fuse.disable()


def _g(val):
    """Gather a `LazyArray`, or return an already-computed value."""
    return val.gather() if hasattr(val, "gather") else val


@pytest.mark.parametrize("width", [0, 1, 4, 7, 8, 12, 16, 20, 24, 32, 48, 63, 64])
@pytest.mark.parametrize("n", [0, 1, 7, 8, 63, 64, 65, 1023, 1024, 1025, 4096, 4097])
def test_for_roundtrip_widths_and_lengths(width: int, n: int) -> None:
    """FOR encoding round-trips bit-exactly across widths and boundary lengths."""
    rng = np.random.default_rng(1000 + width * 31 + n)
    if n == 0:
        arr = np.empty(0, dtype=np.int64)
    elif width == 0:
        arr = np.full(n, -42, dtype=np.int64)
    elif width == 64:
        arr = rng.integers(np.iinfo(np.int64).min, np.iinfo(np.int64).max, size=n, dtype=np.int64, endpoint=True)
    else:
        hi = (1 << width) - 1
        arr = rng.integers(0, hi, size=n, dtype=np.int64, endpoint=True) + np.int64(-5000)
        if n > 0:
            arr[0] = np.int64(-5000)
            arr[-1] = np.int64(-5000 + hi)
    bp = encode_bitpacked_int(arr, mode="for", max_bit_width=64)
    if n > 0:
        assert bp._node.rep == compressed.RepKind.BITPACKED_INT
    np.testing.assert_array_equal(_g(bp), arr)
    if n > 0:
        raw = bp._node.value
        if isinstance(raw, compressed.BitpackedInt):
            np.testing.assert_array_equal(raw._unpack_python(), arr)


@pytest.mark.parametrize("width", [0, 1, 4, 7, 8, 12, 16, 20, 24, 32])
@pytest.mark.parametrize("n", [1, 2, 64, 1023, 1024, 1025, 2500])
def test_delta_roundtrip_and_ops(width: int, n: int) -> None:
    """DELTA encoding round-trips bit-exactly and executes fused reductions/searchsorted."""
    rng = np.random.default_rng(2000 + width * 17 + n)
    if n == 1 or width == 0:
        arr = np.full(n, 1_000_000, dtype=np.int64)
    else:
        max_d = (1 << width) - 1
        deltas = rng.integers(0, max_d, size=n - 1, dtype=np.int64, endpoint=True)
        arr = np.empty(n, dtype=np.int64)
        arr[0] = 1_000_000
        arr[1:] = arr[0] + np.cumsum(deltas, dtype=np.int64)
    lz = get_lazy()
    bp = encode_bitpacked_int(arr, mode="delta", max_bit_width=64)
    assert bp._node.rep == compressed.RepKind.BITPACKED_INT
    assert bp._node.value.sorted_blocks is True

    assert int(_g(lz.sum(bp))) == int(np.sum(arr))
    assert int(_g(lz.argmin(bp))) == int(np.argmin(arr))
    assert int(_g(lz.argmax(bp))) == int(np.argmax(arr))

    # Scalar comparisons emit packed Bitmask.
    mid = int(arr[n // 2])
    for op in (lz.greater, lz.greater_equal, lz.less, lz.less_equal, lz.equal, lz.not_equal):
        np_op = getattr(np, op.__name__)
        res = op(bp, mid)
        np.testing.assert_array_equal(_g(res), np_op(arr, mid))

    # Searchsorted (scalar and array, left and right).
    needles = np.array([int(arr[0]) - 1, int(arr[0]), mid, int(arr[-1]), int(arr[-1]) + 1], dtype=np.int64)
    for side in ("left", "right"):
        np.testing.assert_array_equal(_g(lz.searchsorted(bp, needles, side=side)),
                                      np.searchsorted(arr, needles, side=side))
        assert int(_g(lz.searchsorted(bp, mid, side=side))) == int(np.searchsorted(arr, mid, side=side))

    # Materialize last.
    np.testing.assert_array_equal(_g(bp), arr)


def test_outlier_block_isolation_and_ties() -> None:
    """One outlier block widens only that block, and argmin/argmax preserve earliest tie index."""
    rng = np.random.default_rng(597)
    n = 4096
    arr = rng.integers(100, 200, size=n, dtype=np.int64)
    # Force an outlier in block 2 only.
    arr[2048] = np.iinfo(np.int64).max
    arr[2049] = np.iinfo(np.int64).min
    # Ties in blocks 0 and 1.
    arr[5] = 100
    arr[1500] = 100

    bp = encode_bitpacked_int(arr, mode="for", max_bit_width=64)
    payload = bp._node.value
    assert isinstance(payload, compressed.BitpackedInt)
    assert payload.bit_widths[0] <= 8
    assert payload.bit_widths[1] <= 8
    assert payload.bit_widths[2] == 64
    assert payload.bit_widths[3] <= 8

    lz = get_lazy()
    assert int(_g(lz.argmin(bp))) == int(np.argmin(arr))
    assert int(_g(lz.argmax(bp))) == int(np.argmax(arr))
    # Wrapping int64 sum matches NumPy exactly even with extreme values.
    assert int(_g(lz.sum(bp))) == int(np.sum(arr))
    np.testing.assert_array_equal(_g(bp), arr)


def test_clip_and_zone_map_boundaries() -> None:
    """`np.clip` and scalar comparisons handle whole-block constant/prune paths accurately."""
    rng = np.random.default_rng(598)
    arr = np.empty(3072, dtype=np.int64)
    arr[:1024] = rng.integers(0, 50, size=1024, dtype=np.int64)
    arr[1024:2048] = rng.integers(100, 150, size=1024, dtype=np.int64)
    arr[2048:] = rng.integers(200, 250, size=1024, dtype=np.int64)

    bp = encode_bitpacked_int(arr, mode="for", max_bit_width=64)
    lz = get_lazy()
    np.testing.assert_array_equal(_g(lz.clip(bp, 60, 190)), np.clip(arr, 60, 190))
    np.testing.assert_array_equal(_g(lz.clip(bp, 120, 210)), np.clip(arr, 120, 210))
    np.testing.assert_array_equal(_g(lz.clip(bp, 120, None)), np.clip(arr, 120, None))
    np.testing.assert_array_equal(_g(lz.clip(bp, None, 120)), np.clip(arr, None, 120))
    # Inverted bounds fall back to dense NumPy.
    np.testing.assert_array_equal(_g(lz.clip(bp, 200, 100)), np.clip(arr, 200, 100))

    # Comparisons across block boundaries (all_zero, mixed, all_one).
    for sc in (-1, 0, 50, 75, 125, 200, 250, 1000):
        np.testing.assert_array_equal(_g(bp > sc), arr > sc)
        np.testing.assert_array_equal(_g(bp >= sc), arr >= sc)
        np.testing.assert_array_equal(_g(bp < sc), arr < sc)
        np.testing.assert_array_equal(_g(bp <= sc), arr <= sc)
        np.testing.assert_array_equal(_g(bp == sc), arr == sc)
        np.testing.assert_array_equal(_g(bp != sc), arr != sc)
        np.testing.assert_array_equal(_g(sc < bp), sc < arr)
        np.testing.assert_array_equal(_g(sc >= bp), sc >= arr)

    # Check bitmask padding bits stay strictly zero on non-multiple-of-64 length.
    arr_odd = rng.integers(10, 40, size=1093, dtype=np.int64)
    bp_odd = encode_bitpacked_int(arr_odd, mode="for", max_bit_width=64)
    mask_node = bp_odd >= 0
    assert _g(lz.count_nonzero(mask_node)) == 1093
    np.testing.assert_array_equal(_g(mask_node), arr_odd >= 0)


def test_searchsorted_duplicates_and_boundaries() -> None:
    """Sorted `searchsorted` matches NumPy across block boundaries and duplicate runs."""
    arr = np.repeat(np.arange(0, 50, dtype=np.int64) * 10, 100)
    bp = encode_bitpacked_int(arr, mode="auto", max_bit_width=64)
    assert bp._node.value.sorted_blocks is True
    lz = get_lazy()
    needles = np.array([-100, -1, 0, 1, 100, 105, 490, 491, 999], dtype=np.int64)
    for side in ("left", "right"):
        np.testing.assert_array_equal(_g(lz.searchsorted(bp, needles, side=side)),
                                      np.searchsorted(arr, needles, side=side))


def test_high_bit_width_fallback() -> None:
    """Arrays whose prefix exceeds `max_bit_width` fall back cleanly to dense."""
    rng = np.random.default_rng(599)
    arr = rng.integers(0, 1 << 40, size=8192, dtype=np.int64)
    res = encode_bitpacked_int(arr, max_bit_width=24)
    assert res._node.rep == compressed.RepKind.DENSE
    np.testing.assert_array_equal(_g(res), arr)


def test_non_int64_fallback() -> None:
    """Non-int64 arrays fall back cleanly to dense."""
    arr = np.arange(2048, dtype=np.int32)
    res = encode_bitpacked_int(arr)
    assert res._node.rep == compressed.RepKind.DENSE
    np.testing.assert_array_equal(_g(res), arr)


def test_alp_spike_bit_exact_roundtrip_and_ops() -> None:
    """ALP spike preserves exact IEEE-754 bits including -0.0, subnormals, inf, NaN payloads."""
    from prototypes.lazy import _fused

    rng = np.random.default_rng(5970)
    n = 16_385
    # 2-decimal prices.
    prices = np.round(rng.uniform(1.0, 500.0, size=n), 2)
    # Inject ~2% special values and bit-level edge cases.
    prices[0] = -0.0
    prices[1] = 0.0
    prices[2] = np.float64(np.finfo(np.float64).smallest_subnormal)
    prices[3] = np.inf
    prices[4] = -np.inf
    # NaN with custom payload.
    nan_u64 = np.array([0x7FF8000000001234], dtype=np.uint64)
    prices[5] = nan_u64.view(np.float64)[0]
    exc_idx = rng.choice(np.arange(16, n), size=n // 50, replace=False)
    prices[exc_idx] = rng.standard_normal(exc_idx.size) * 1e9

    cap = _fused.alp_encode_f64(prices)
    assert cap is not None
    decoded = _fused.alp_decode_f64(cap)
    # Bit-exact IEEE-754 comparison.
    np.testing.assert_array_equal(decoded.view(np.uint64), prices.view(np.uint64))
    assert _fused.alp_physical_bytes(cap) > 0

    # Test clean decimal array (no NaN/inf) for sum, argmax, cmp_bitmask across threads.
    clean = np.round(rng.uniform(1.0, 500.0, size=n), 2)
    exc2 = rng.choice(n, size=n // 50, replace=False)
    clean[exc2] += 1.234567890123e-5
    cap_clean = _fused.alp_encode_f64(clean)
    ref_sum = float(np.sum(clean))
    ref_argmax = int(np.argmax(clean))
    for threads in (1, 4):
        got_sum = _fused.alp_sum_f64(cap_clean, threads)
        # ALP spike sum is pairwise-accurate; check exact match at 1 thread and tight match at 4 threads.
        if threads == 1:
            assert got_sum == ref_sum or np.isclose(got_sum, ref_sum, rtol=1e-14, atol=0.0)
        else:
            assert np.isclose(got_sum, ref_sum, rtol=1e-13, atol=0.0)
        assert _fused.alp_argmax_f64(cap_clean, threads) == ref_argmax
        for code, op in enumerate((np.greater, np.greater_equal, np.less, np.less_equal, np.equal, np.not_equal)):
            words = _fused.alp_cmp_bitmask_f64(cap_clean, code, 250.0, threads)
            got_mask = np.unpackbits(words.view(np.uint8), bitorder="little")[:n].astype(np.bool_)
            np.testing.assert_array_equal(got_mask, op(clean, 250.0))
