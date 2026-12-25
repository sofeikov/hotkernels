"""Tests for bit-packed integer columns (FOR and DELTA blocks) and the ALP float64 spike."""
from __future__ import annotations

import threading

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
    """Outliers widen no block, and argmin/argmax preserve the earliest index of a tie."""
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
    assert payload.bit_widths[2] <= 8
    assert payload.patch_ends.tolist() == [0, 0, 0, 2, 2]
    assert payload.patch_at.tolist() == [0, 1]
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


# Lengths that end on, just before and just after a group of 256 and a block of 1,024.
GROUP_EDGE_LENGTHS = (1, 255, 256, 257, 1023, 1024, 1025, 1024 + 512, 2048 + 700)


@pytest.fixture(params=[False, True], ids=["vector", "portable"])
def portable(request):
    """Run the test on the vector code and again on the portable code."""
    old = fuse._fused.bitpacked_force_portable(request.param)
    yield request.param
    fuse._fused.bitpacked_force_portable(old)


def _check_all_operations(arr: np.ndarray, mode: str) -> compressed.BitpackedInt:
    """Compare every packed operation on `arr` with NumPy, and the C decoder with the reference.

    Args:
        arr: 1D `int64` array, not empty.
        mode: Form to encode with, as in `encode_bitpacked_int`.

    Returns:
        The encoded payload, for tests that look at the chosen forms.
    """
    lz = get_lazy()
    bp = encode_bitpacked_int(arr, mode=mode, max_bit_width=64)
    raw = bp._node.value
    assert isinstance(raw, compressed.BitpackedInt)
    np.testing.assert_array_equal(raw._unpack_python(), arr)
    np.testing.assert_array_equal(raw.materialize(), arr)
    assert int(_g(lz.sum(bp))) == int(np.sum(arr))
    assert int(_g(lz.argmin(bp))) == int(np.argmin(arr))
    assert int(_g(lz.argmax(bp))) == int(np.argmax(arr))
    lo, mid = (int(v) for v in np.sort(arr)[[arr.size // 4, arr.size // 2]])
    for scalar in (mid, int(arr.min()), int(arr.max())):
        for op in (np.greater, np.greater_equal, np.less, np.less_equal, np.equal, np.not_equal):
            np.testing.assert_array_equal(_g(getattr(lz, op.__name__)(bp, scalar)), op(arr, scalar))
    np.testing.assert_array_equal(_g(lz.clip(bp, lo, mid)), np.clip(arr, lo, mid))
    if raw.sorted_blocks:
        needles = np.concatenate([arr[:: max(1, arr.size // 40)], [lo, mid, *np.iinfo(np.int64).min + np.arange(1)]])
        for side in ("left", "right"):
            np.testing.assert_array_equal(_g(lz.searchsorted(bp, needles, side=side)),
                                          np.searchsorted(arr, needles, side=side))
    return raw


@pytest.mark.parametrize("width", range(65))
def test_every_width_in_both_forms(width: int, portable: bool) -> None:
    """Each residual width takes its own code: all operations match NumPy at every one."""
    rng = np.random.default_rng(6540 + width)
    top = (1 << width) - 1
    for n in GROUP_EDGE_LENGTHS:
        residuals = rng.integers(0, top, size=n, dtype=np.uint64, endpoint=True)
        residuals[0] = 0
        residuals[-1] = top if n > 1 else 0
        above = (residuals + np.uint64(2**64 - 7_000)).view(np.int64)
        steps = (np.cumsum(residuals, dtype=np.uint64) + np.uint64(1 << 40)).view(np.int64)
        for_form = _check_all_operations(above, "for")
        _check_all_operations(steps, "delta")
        if n <= 1024 and n > 1 and 0 < width < 64:
            assert int(for_form.bit_widths[0]) == width


def test_differences_of_any_sign(portable: bool) -> None:
    """A block of differences keeps the smallest one apart, so falling and wrapping data are exact."""
    rng = np.random.default_rng(6541)
    k = np.arange(3000, dtype=np.int64)
    falling = _check_all_operations(9_000_000 - 1000 * k + rng.integers(0, 3, size=k.size), "delta")
    assert falling.sorted_blocks is False
    assert set(falling.modes.tolist()) == {compressed.BP_MODE_DELTA}
    assert falling.bit_widths.max() <= 3
    limits = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max, -1, 0], dtype=np.int64)
    _check_all_operations(np.resize(limits, 1500), "delta")
    _check_all_operations(np.resize(limits, 1500), "auto")


def test_automatic_choice_of_form() -> None:
    """Regular timestamps are stored as differences and noise is not, block by block."""
    rng = np.random.default_rng(6542)
    stamps = 1_750_000_000_000 + 1000 * np.arange(1024) + rng.integers(0, 16, size=1024)
    noise = rng.integers(0, 1000, size=1024)
    raw = _check_all_operations(np.concatenate([stamps, noise]), "auto")
    assert raw.modes.tolist() == [compressed.BP_MODE_DELTA, compressed.BP_MODE_FOR]
    assert raw.bit_widths.tolist() == [5, 10]
    assert raw.mins.tolist() == [int(stamps.min()), int(noise.min())]
    assert raw.maxs.tolist() == [int(stamps.max()), int(noise.max())]


OUTLIERS = {
    "sentinel_below": lambda rng, k: np.full(k, -1),
    "sentinel_above": lambda rng, k: np.full(k, 99_999_999),
    "int64_min": lambda rng, k: np.full(k, np.iinfo(np.int64).min),
    "both_sides": lambda rng, k: rng.choice([np.iinfo(np.int64).min, -1, 5_000, np.iinfo(np.int64).max], size=k),
    "anything": lambda rng, k: rng.integers(np.iinfo(np.int64).min, np.iinfo(np.int64).max, size=k),
}


@pytest.mark.parametrize("kind", OUTLIERS)
@pytest.mark.parametrize("share", [0.001, 0.01, 0.08])
@pytest.mark.parametrize("width", [1, 7, 12, 20])
def test_outliers_are_patched(kind: str, share: float, width: int, portable: bool) -> None:
    """A few outliers are stored apart in either form, and every operation still matches NumPy."""
    rng = np.random.default_rng(6550 + width)
    n = 4 * 1024 + 300
    outliers = rng.choice(n, size=max(1, int(n * share)), replace=False)
    values = 1000 + rng.integers(0, 1 << width, size=n)
    values[outliers] = OUTLIERS[kind](rng, outliers.size)
    raw = _check_all_operations(values, "for")
    if kind == "anything" and width > 1:
        assert raw.patch_at.size > 0
        assert raw.bit_widths.max() <= width + 1
    differences = 500 + rng.integers(0, 1 << width, size=n)
    differences[outliers] = OUTLIERS[kind](rng, outliers.size)
    with np.errstate(over="ignore"):
        _check_all_operations(np.cumsum(differences), "delta")


@pytest.mark.parametrize("mode", ["for", "delta", "auto"])
@pytest.mark.parametrize("ordered", [False, True])
def test_outliers_across_the_whole_range(mode: str, ordered: bool, portable: bool) -> None:
    """The distance from the base to an outlier below it wraps to a small number, and is still an outlier."""
    rng = np.random.default_rng(6554)
    limits = np.iinfo(np.int64)
    n = 2 * 1024 + 300
    for width in (1, 2, 7, 20):
        near = rng.integers(0, 1 << width, size=n)
        for values, far in ((limits.max - near, limits.min), (limits.min + near, limits.max)):
            for distance in (0, 1, 5):
                arr = values.copy()
                arr[rng.choice(n, size=9, replace=False)] = far + distance if far < 0 else far - distance
                _check_all_operations(np.sort(arr) if ordered else arr, mode)


@pytest.mark.parametrize("share", [0.0, 0.01])
def test_input_written_while_it_is_packed(share: float) -> None:
    """Another thread may write to the array: values can be torn, but no index leaves the array."""
    rng = np.random.default_rng(6555)
    lz = get_lazy()
    one = rng.integers(1, 100, size=65_536)
    other = np.where(rng.random(one.size) < share, np.iinfo(np.int64).min, one - 1)
    shared = one.copy()
    done = threading.Event()

    def write() -> None:
        """Replace the values again and again until the main thread is done."""
        while not done.is_set():
            shared[:] = other
            shared[:] = one

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(200):
            bp = encode_bitpacked_int(shared, max_bit_width=64)
            for find in (lz.argmin, lz.argmax):
                assert 0 <= _g(find(bp)) < shared.size
            assert bp._node.value.materialize().size == shared.size
    finally:
        done.set()
        writer.join()


def test_extreme_that_was_lost_while_packing() -> None:
    """An index stays inside the array when the header's minimum is no longer among the packed values."""
    for n in (63, 65, 1030, 4 * 1024 + 300):
        columns = []
        for lowest in (-1, n // 1024 * 1024):
            values = np.full(n, 6)
            values[lowest] = 5
            columns.append(encode_bitpacked_int(values, mode="for", max_bit_width=64)._node.value)
        header, other = columns
        # Together every residual of the last block is 1, a value of 6, and only its padding is 0.
        torn = [header.payload | other.payload, *header.buffers[1:], n]
        assert 0 <= fuse._fused.bitpacked_argmin_i64(*torn) < n


def test_late_ticks_are_patches() -> None:
    """A clock that drops some ticks keeps the width of its jitter, and stays searchable."""
    rng = np.random.default_rng(6551)
    ticks = 1000 + rng.integers(0, 4, size=8 * 1024)
    ticks[rng.choice(ticks.size, size=20, replace=False)] = 5_000_000
    raw = _check_all_operations(1_750_000_000_000 + np.cumsum(ticks), "auto")
    assert raw.sorted_blocks
    assert set(raw.modes.tolist()) == {compressed.BP_MODE_DELTA}
    assert raw.bit_widths.max() == 2
    assert 18 <= raw.patch_at.size <= 20


def test_clean_blocks_have_no_patches() -> None:
    """Data without outliers is stored without patches, whatever its width."""
    rng = np.random.default_rng(6552)
    for width in range(1, 64):
        raw = encode_bitpacked_int(rng.integers(0, 1 << width, size=4096), max_bit_width=64)._node.value
        assert raw.patch_at.size == 0
        assert raw.modes.tolist() == [compressed.BP_MODE_FOR] * 4


def test_probe_samples_the_whole_array() -> None:
    """An odd beginning decides neither for nor against packing the rest."""
    rng = np.random.default_rng(6553)
    small = rng.integers(0, 100, size=64 * 1024)
    wide = rng.integers(0, 1 << 60, size=small.size)
    odd_start = small.copy()
    odd_start[:2048] = wide[:2048]
    assert encode_bitpacked_int(odd_start)._node.rep == compressed.RepKind.BITPACKED_INT
    misleading_start = wide.copy()
    misleading_start[:4096] = small[:4096]
    assert encode_bitpacked_int(misleading_start)._node.rep == compressed.RepKind.DENSE
    for size in (-1, 0, 1, 1 << 80):
        assert encode_bitpacked_int(small, probe_size=size)._node.rep == compressed.RepKind.BITPACKED_INT
    # A partial tail block padded to 256 slots must not push a clean 24-bit array over the limit.
    at_limit = rng.integers(0, 1 << 24, size=100_000, dtype=np.int64)
    assert encode_bitpacked_int(at_limit)._node.rep == compressed.RepKind.BITPACKED_INT


def test_buffers_are_checked() -> None:
    """The kernels refuse a column whose buffers have the wrong type or are too short."""
    arr = np.random.default_rng(6543).integers(0, 1000, size=5000)
    arr[::700] = -1 << 40
    raw = encode_bitpacked_int(arr, max_bit_width=64)._node.value
    good = [*raw.buffers, raw.size]
    assert fuse._fused.bitpacked_sum_i64(*good) == int(arr.sum())
    for position in range(len(raw.buffers)):
        for bad in (None, good[position][:-1], good[position].astype(np.float32)):
            with pytest.raises(ValueError, match="bit-packed column"):
                fuse._fused.bitpacked_sum_i64(*good[:position], bad, *good[position + 1:])
    with pytest.raises(TypeError):
        fuse._fused.bitpacked_sum_i64(*good[:-1])
    with pytest.raises(ValueError, match="bit-packed column"):
        fuse._fused.bitpacked_sum_i64(*good[:1], good[1].astype(">i8"), *good[2:])
    bad_offsets = good[7].copy()
    bad_offsets[-1] = np.uint64(1 << 63)
    with pytest.raises(ValueError, match="bit-packed column"):
        fuse._fused.bitpacked_sum_i64(*good[:7], bad_offsets, *good[8:])
    bad_patch_ends = good[8].copy()
    bad_patch_ends[-1] = np.uint64(1 << 63)
    with pytest.raises(ValueError, match="bit-packed column"):
        fuse._fused.bitpacked_sum_i64(*good[:8], bad_patch_ends, *good[9:])
    for bad_op in (-1, 6):
        with pytest.raises(ValueError, match="bit-packed column"):
            fuse._fused.bitpacked_cmp_bitmask_i64(*good, bad_op, 0)
    with pytest.raises(ValueError, match="bit-packed column"):
        fuse._fused.bitpacked_clip(*good, 10, 5, 0)


def test_searchsorted_uint64_scalar_matches_numpy() -> None:
    """`searchsorted` with a `uint64` scalar needle falls back to NumPy's float64 promotion."""
    arr = np.array([2**53, 2**53 + 1], dtype=np.int64)
    bp = encode_bitpacked_int(arr, mode="for", max_bit_width=64)
    needle = np.uint64(2**53)
    for side in ("left", "right"):
        assert int(_g(get_lazy().searchsorted(bp, needle, side=side))) == int(np.searchsorted(arr, needle, side=side))


def test_high_bit_width_fallback() -> None:
    """Arrays whose sampled blocks need more than `max_bit_width` bits stay dense."""
    rng = np.random.default_rng(599)
    arr = rng.integers(0, 1 << 40, size=8192, dtype=np.int64)
    res = encode_bitpacked_int(arr, max_bit_width=24)
    assert res._node.rep == compressed.RepKind.DENSE
    np.testing.assert_array_equal(_g(res), arr)


@pytest.mark.parametrize("dtype", [np.int16, np.uint8, np.uint64, np.float64, ">i4", ">i8"])
def test_other_types_stay_dense(dtype) -> None:
    """Arrays of a type that is not packed fall back cleanly to dense."""
    arr = np.arange(2048).astype(dtype)
    res = encode_bitpacked_int(arr)
    assert res._node.rep == compressed.RepKind.DENSE
    np.testing.assert_array_equal(_g(res), arr)


def _same(got, want) -> None:
    """Check that two results have equal values and the same dtype."""
    np.testing.assert_array_equal(got, want)
    assert np.asarray(got).dtype == np.asarray(want).dtype


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
@pytest.mark.parametrize("mode", ["for", "delta"])
@pytest.mark.parametrize("width", [0, 1, 7, 8, 13, 16, 21, 31, 32])
def test_32_bit_types(dtype, mode: str, width: int, portable: bool) -> None:
    """`int32` and `uint32` give NumPy's values and dtypes, over their whole range."""
    lz = get_lazy()
    rng = np.random.default_rng(6580 + width)
    limits = np.iinfo(dtype)
    for n in (1, 256, 1000, 1024, 3 * 1024 + 77):
        wide = rng.integers(0, 1 << width, size=n) + (int(limits.min) if width == 32 else int(limits.max) >> 1)
        arr = np.clip(wide, limits.min, limits.max).astype(dtype)
        arr[::501] = limits.max
        arr[1::502] = limits.min
        for values in (arr, np.sort(arr)):
            bp = encode_bitpacked_int(values, mode=mode, max_bit_width=64)
            raw = bp._node.value
            assert isinstance(raw, compressed.BitpackedInt)
            _same(raw._unpack_python(), values)
            _same(raw.materialize(), values)
            _same(_g(lz.sum(bp)), np.sum(values))
            _same(_g(lz.argmin(bp)), np.argmin(values))
            _same(_g(lz.argmax(bp)), np.argmax(values))
            low, middle = np.sort(values)[[n // 4, n // 2]]
            for scalar in (middle, int(middle), int(limits.min), int(limits.max), -1, 1 << 40, -(1 << 40)):
                _same(_g(bp > scalar), values > scalar)
                _same(_g(bp == scalar), values == scalar)
                _same(_g(scalar >= bp), scalar >= values)
            _same(_g(lz.clip(bp, low, middle)), np.clip(values, low, middle))
            _same(_g(lz.clip(bp, None, int(low))), np.clip(values, None, int(low)))
            _same(_g(lz.clip(bp, np.int64(low), np.int64(middle))), np.clip(values, np.int64(low), np.int64(middle)))
            if raw.sorted_blocks:
                for needles in (values[::7], values[::7].astype(np.int64), np.array([-(1 << 40), 1 << 40])):
                    for side in ("left", "right"):
                        _same(_g(lz.searchsorted(bp, needles, side=side)), np.searchsorted(values, needles, side=side))


@pytest.mark.parametrize("bounds", [(0, 1 << 40), (-(1 << 40), 7), (np.int64(3), np.int64(1 << 40))])
def test_32_bit_clip_out_of_range(bounds) -> None:
    """A bound the element type cannot hold does what it does to the dense array, error or not."""
    arr = np.arange(5000, dtype=np.int32)
    bp = encode_bitpacked_int(arr, max_bit_width=64)
    try:
        want = np.clip(arr, *bounds)
    except OverflowError:
        with pytest.raises(OverflowError):
            _g(get_lazy().clip(bp, *bounds))
    else:
        _same(_g(get_lazy().clip(bp, *bounds)), want)


def test_default_width_limit_depends_on_the_type() -> None:
    """Packing 20-bit values pays for `int64` and is not tried by default for `int32`."""
    arr = np.random.default_rng(6581).integers(0, 1 << 20, size=20_000)
    assert encode_bitpacked_int(arr)._node.rep == compressed.RepKind.BITPACKED_INT
    assert encode_bitpacked_int(arr.astype(np.int32))._node.rep == compressed.RepKind.DENSE
    assert encode_bitpacked_int((arr >> 8).astype(np.int32))._node.rep == compressed.RepKind.BITPACKED_INT
    # A partial tail block padded to 256 slots must not push a clean 16-bit int32 array over the limit.
    at_limit = np.random.default_rng(6585).integers(0, 1 << 16, size=100_000, dtype=np.int32)
    assert encode_bitpacked_int(at_limit)._node.rep == compressed.RepKind.BITPACKED_INT


def test_array_without_dimensions_stays_dense() -> None:
    """One value is not packed, so operators in place and the type of a comparison are NumPy's."""
    for dtype in (np.int32, np.int64):
        x = encode_bitpacked_int(np.array(7, dtype))
        assert x._node.rep == compressed.RepKind.DENSE
        assert type(_g(x > 3)) is np.bool_
        x += 1
        _same(_g(x), np.array(8, dtype))


@pytest.mark.parametrize("scale", [1, 1 << 40])
def test_subclasses_become_plain_arrays(scale: int) -> None:
    """A masked array or a matrix loses its class, whether its values are narrow enough or not."""
    values = np.random.default_rng(6584).permutation(4096) * scale
    masked = np.ma.masked_array(values, np.arange(4096) % 2 == 0)
    got = _g(encode_bitpacked_int(masked))
    assert type(got) is np.ndarray
    np.testing.assert_array_equal(got, values)
    with pytest.warns(PendingDeprecationWarning):
        matrix = np.matrix(values.reshape(64, 64))
    assert type(_g(encode_bitpacked_int(matrix))) is np.ndarray


def test_differences_of_33_bits_stay_dense() -> None:
    """Differences of `int32` values can need more bits than the values, and the limit still holds."""
    limits = np.iinfo(np.int32)
    arr = np.tile(np.array([limits.min, limits.max], dtype=np.int32), 2048)
    assert encode_bitpacked_int(arr, mode="delta", max_bit_width=32)._node.rep == compressed.RepKind.DENSE
    assert encode_bitpacked_int(arr, mode="delta", max_bit_width=33)._node.rep == compressed.RepKind.BITPACKED_INT


def test_needle_without_dimensions() -> None:
    """`searchsorted` of a 0-d array gives a NumPy scalar, as it does for the dense array."""
    arr = np.sort(np.random.default_rng(6583).integers(0, 1000, size=5000))
    got = _g(get_lazy().searchsorted(encode_bitpacked_int(arr), np.array(50)))
    assert type(got) is np.int64
    assert got == np.searchsorted(arr, np.array(50))


def test_c_long_long_is_int64() -> None:
    """The other C type of 64 bits is packed too, or stays dense, and keeps its values."""
    arr = (np.arange(5000) % 100).astype(np.longlong)
    np.testing.assert_array_equal(_g(encode_bitpacked_int(arr)), arr)


def test_unaligned_input() -> None:
    """An array at an odd address is packed like any other."""
    arr = np.random.default_rng(6582).integers(0, 1000, size=5000)
    odd = np.frombuffer(b"\0" + arr.tobytes(), dtype=np.uint8)[1:].view(np.int64)
    assert not odd.flags.aligned
    np.testing.assert_array_equal(encode_bitpacked_int(odd)._node.value.materialize(), arr)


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
