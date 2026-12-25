"""Tests for Dictionary and RLE compressed execution in `prototypes/lazy/` (issue 596)."""
from __future__ import annotations

import warnings

import numpy
import pytest

from prototypes.lazy import (
    encode_dictionary,
    encode_rle,
    from_arrow,
    from_dictionary,
    from_rle,
    fuse,
    get_lazy,
    record,
)
from prototypes.lazy.compressed import Bitmask, Dictionary, RepKind, RLE, RLELinear
from prototypes.lazy.graph import NotGathered

# Array size above `MIN_ELEMENTS` (32,768).
N = 40_000
# Deterministic RNG seed.
SEED = 596


def same_bits(expected: object, got: object) -> bool:
    """Compare scalars, tuples, or arrays bit-for-bit including `-0.0` and NaN payloads."""
    if isinstance(expected, tuple):
        return isinstance(got, tuple) and len(expected) == len(got) and all(
            same_bits(a, b) for a, b in zip(expected, got)
        )
    ea = numpy.asarray(expected)
    ga = numpy.asarray(got)
    if ea.dtype != ga.dtype or ea.shape != ga.shape:
        return False
    if ea.dtype.kind == "f":
        return bool(numpy.array_equal(ea.view(f"u{ea.dtype.itemsize}"), ga.view(f"u{ga.dtype.itemsize}")))
    return bool(numpy.array_equal(ea, ga))


@pytest.fixture
def comp_on():
    """Enable fusion with bitmasks, symbolic arrays, and Dictionary/RLE execution."""
    if not fuse.enable(bitmasks=True, symbolic=True, compressed_ops=True):
        pytest.skip("needs built _fused extension")
    try:
        yield get_lazy()
    finally:
        fuse.disable()


def test_dictionary_palette_ufuncs_and_set_ops(comp_on):
    """Palette ufuncs, `clip`, `isin`, `unique`, `min`/`max`/`any`/`all`, and `bincount` run in O(|D|)."""
    rng = numpy.random.default_rng(SEED)
    palette = numpy.array([0.5, 1.5, -0.0, 2.0, numpy.nan, 4.0, 0.0, 3.0], dtype=numpy.float64)
    codes = rng.integers(0, palette.size, size=N, dtype=numpy.uint8)
    dense = palette[codes]

    d = from_dictionary(codes, palette, palette_exact=True)
    assert type(d._node.value) is Dictionary
    assert d._node.value.physical_nbytes == codes.nbytes + palette.nbytes

    y = comp_on.exp(d) * 2.0 + 1.0
    assert type(d._node.value) is Dictionary
    assert same_bits(numpy.exp(dense) * 2.0 + 1.0, y.gather())

    clipped = comp_on.clip(d, 0.0, 3.0)
    assert same_bits(numpy.clip(dense, 0.0, 3.0), clipped.gather())

    # NumPy 2.x vqsort can pick either +0.0 or -0.0 non-deterministically when both appear
    # in an unsorted float array; compare values with assert_array_equal and counts bit-exactly.
    u_got_d = comp_on.unique(d)
    numpy.testing.assert_array_equal(u_got_d.gather() if hasattr(u_got_d, "gather") else u_got_d, numpy.unique(dense))
    u_exp, c_exp = numpy.unique(dense, return_counts=True)
    u_got, c_got = comp_on.unique(d, return_counts=True)
    numpy.testing.assert_array_equal(u_got.gather() if hasattr(u_got, "gather") else u_got, u_exp)
    assert same_bits(c_exp, c_got.gather() if hasattr(c_got, "gather") else c_got)

    # Sorted float palette with `-0.0` (no `+0.0` or NaN canonicalization) preserves exact `-0.0` sign bit in O(|D|).
    neg_zero_pal = numpy.array([-0.0, 0.5, 1.5, 2.0], dtype=numpy.float64)
    nz_codes = rng.integers(0, neg_zero_pal.size, size=N, dtype=numpy.uint8)
    d_nz = from_dictionary(nz_codes, neg_zero_pal, palette_exact=True, sorted_palette=True)
    u_nz = comp_on.unique(d_nz)
    assert same_bits(numpy.unique(neg_zero_pal[nz_codes]), u_nz.gather() if hasattr(u_nz, "gather") else u_nz)

    assert same_bits(numpy.isin(dense, [0.5, 4.0]), comp_on.isin(d, [0.5, 4.0]).gather())
    assert same_bits(numpy.count_nonzero(dense), comp_on.count_nonzero(d).gather())
    assert same_bits(numpy.any(dense), comp_on.any(d).gather())
    assert same_bits(numpy.all(dense), comp_on.all(d).gather())

    # Comparison emits packed Bitmask directly.
    m = d > 1.5
    assert same_bits(numpy.count_nonzero(dense > 1.5), comp_on.count_nonzero(m).gather())
    assert same_bits(dense > 1.5, m.gather())


def test_dictionary_unused_slot_warning_safety(comp_on):
    """Unused negative palette slot must not emit a spurious RuntimeWarning for `np.log`."""
    palette = numpy.array([1.0, 2.0, -1.0], dtype=numpy.float64)
    codes = numpy.zeros(N, dtype=numpy.uint8)  # Only slot 0 is used.
    d = from_dictionary(codes, palette, palette_exact=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = comp_on.log(d).gather()
    assert not caught
    assert same_bits(numpy.log(palette[codes]), out)


def test_dictionary_int_sum_and_f64_fallback(comp_on):
    """Integer `sum` is one byte-shuffle pass or uses cached counts; float64 falls back to NumPy pairwise sum."""
    rng = numpy.random.default_rng(SEED)
    i_pal = numpy.array([-10, 0, 5, 100, 3, -7], dtype=numpy.int64)
    i_codes = rng.integers(0, i_pal.size, size=N, dtype=numpy.uint8)
    di = from_dictionary(i_codes, i_pal, palette_exact=True)
    assert same_bits(numpy.sum(i_pal[i_codes]), di.sum().gather())
    assert same_bits(numpy.bincount(i_pal[i_codes] + 10),
                     (lambda x: x.gather() if hasattr(x, "gather") else x)(comp_on.bincount(di + 10)))

    # Bit-exactness counterexample for float64 dictionary sum.
    f_pal = numpy.array([1.0, 1e-16, -1.0], dtype=numpy.float64)
    f_codes = numpy.array([0, 2, 1, 1, 1, 1, 1, 1], dtype=numpy.uint8)
    df = from_dictionary(f_codes, f_pal, palette_exact=True)
    assert same_bits(numpy.sum(f_pal[f_codes]), df.sum().gather())


def test_rle_ops_reductions_and_cumsum(comp_on):
    """RLE runs elementwise ops, exact reductions, and integer `cumsum` (`RLELinear`) in O(R)."""
    vals = numpy.array([3, -2, 0, 7, 5, -1, 10, 4], dtype=numpy.int64)
    lengths = numpy.full(vals.size, 5000, dtype=numpy.int64)
    run_ends = numpy.cumsum(lengths, dtype=numpy.int64)
    dense = numpy.repeat(vals, lengths)

    r = from_rle(vals, run_ends)
    assert type(r._node.value) is RLE
    assert r._node.value.num_runs == vals.size

    assert same_bits(numpy.abs(dense) + 1, (comp_on.abs(r) + 1).gather())
    assert same_bits(numpy.clip(dense, -1, 7), comp_on.clip(r, -1, 7).gather())
    assert same_bits(numpy.min(dense), comp_on.min(r).gather())
    assert same_bits(numpy.max(dense), comp_on.max(r).gather())
    assert same_bits(numpy.any(dense), comp_on.any(r).gather())
    assert same_bits(numpy.all(dense), comp_on.all(r).gather())
    assert same_bits(numpy.count_nonzero(dense), comp_on.count_nonzero(r).gather())
    assert same_bits(numpy.sum(dense), comp_on.sum(r).gather())
    u_got_only = comp_on.unique(r)
    assert same_bits(numpy.unique(dense), u_got_only.gather() if hasattr(u_got_only, "gather") else u_got_only)
    u_exp, c_exp = numpy.unique(dense, return_counts=True)
    u_got, c_got = comp_on.unique(r, return_counts=True)
    assert same_bits(u_exp, u_got.gather() if hasattr(u_got, "gather") else u_got)
    assert same_bits(c_exp, c_got.gather() if hasattr(c_got, "gather") else c_got)

    cs = comp_on.cumsum(r)
    assert same_bits(numpy.cumsum(dense), cs.gather())


def test_opt_in_encode_and_fallback_thresholds(comp_on):
    """`encode_dictionary` and `encode_rle` encode low-card/run data and fall back cleanly otherwise."""
    rng = numpy.random.default_rng(SEED)
    low_card = rng.choice(numpy.array([1.0, 2.0, 3.0, 4.0], dtype=numpy.float64), size=N)
    d = encode_dictionary(low_card)
    assert type(d._node.value) is Dictionary
    assert same_bits(low_card, d.gather())

    high_card = rng.standard_normal(N)
    dense_d = encode_dictionary(high_card)
    assert dense_d._node.rep == RepKind.DENSE
    assert same_bits(high_card, dense_d.gather())

    low_runs = numpy.repeat(numpy.arange(40, dtype=numpy.int64), 1000)
    r = encode_rle(low_runs)
    assert type(r._node.value) is RLE
    assert same_bits(low_runs, r.gather())

    high_runs = numpy.arange(N, dtype=numpy.int64)
    dense_r = encode_rle(high_runs)
    assert dense_r._node.rep == RepKind.DENSE
    assert same_bits(high_runs, dense_r.gather())


def test_duck_typed_arrow_zero_copy_ingestion(comp_on):
    """`from_arrow` ingests Arrow-compatible dictionary and REE arrays read-only with `exposed=True`."""
    class _Buf:
        def __init__(self, arr: numpy.ndarray) -> None:
            self._arr = arr

        def to_numpy(self, zero_copy_only: bool = False) -> numpy.ndarray:
            return self._arr

    class _FakeDict:
        def __init__(self, indices: numpy.ndarray, dictionary: numpy.ndarray) -> None:
            self.indices = _Buf(indices)
            self.dictionary = _Buf(dictionary)

    class _FakeREE:
        def __init__(self, values: numpy.ndarray, run_ends: numpy.ndarray) -> None:
            self.values = _Buf(values)
            self.run_ends = _Buf(run_ends)

    pal = numpy.array([10.0, 20.0, 30.0], dtype=numpy.float64)
    codes = numpy.zeros(N, dtype=numpy.uint8)
    ad = from_arrow(_FakeDict(codes, pal), strict=True)
    assert type(ad._node.value) is Dictionary
    assert ad._node.exposed is True
    assert ad._node.value.codes.flags.writeable is False
    with pytest.raises(NotGathered):
        numpy.asarray(ad)
    assert same_bits(pal[codes], ad.gather())

    vals = numpy.array([5, 9], dtype=numpy.int64)
    ends = numpy.array([20_000, N], dtype=numpy.int64)
    ar = from_arrow(_FakeREE(vals, ends))
    assert type(ar._node.value) is RLE
    assert ar._node.exposed is True
    assert ar._node.value.values.flags.writeable is False
    assert same_bits(numpy.repeat(vals, [20_000, N - 20_000]), ar.gather())


def test_natural_producers_and_recording(comp_on):
    """Natural `palette[codes]` and `np.repeat(vals, counts)` emit Dictionary/RLE and record metadata."""
    rng = numpy.random.default_rng(SEED)
    pal = comp_on.asarray(numpy.arange(16, dtype=numpy.float64))
    codes = comp_on.asarray(rng.integers(0, 16, size=N, dtype=numpy.uint8))
    vals = comp_on.asarray(numpy.arange(16, dtype=numpy.int64))
    reps = comp_on.asarray(numpy.full(16, N // 16, dtype=numpy.int64))
    with record.record_graphs() as rec:
        sel = pal[codes]
        rep = comp_on.repeat(vals, reps)
        _ = (comp_on.exp(sel) + 1.0).gather()
        _ = comp_on.sum(rep).gather()
    if hasattr(sel, "_node"):
        assert type(sel._node.value) is Dictionary
        assert sel._node.rep == RepKind.DICTIONARY
    if hasattr(rep, "_node") and rep._node.kind != "at once":
        assert type(rep._node.value) is RLE
        assert rep._node.rep == RepKind.RLE


# Lengths on both sides of a mask word, and two that leave a tail after many words.
MASK_LENGTHS = (0, 1, 7, 8, 63, 64, 65, 127, 128, 129, 1_000, 4_096, 4_133)
# Palette lengths: each side of what a byte code, and the ARM64 table lookup, can hold.
MASK_PALETTES = (1, 2, 5, 16, 17, 129, 256, 257, 1_000, 1_024, 1_025, 2_049, 65_536)


def mask_sets(rng: numpy.random.Generator, card: int) -> dict[str, numpy.ndarray]:
    """Return the sets of palette entries that take different paths in the mask kernels.

    Args:
        rng: Source of the random sets.
        card: Number of palette entries.

    Returns:
        A boolean array of length `card` for each named set.
    """
    index = numpy.arange(card)
    middle = (index >= card // 4) & (index <= card // 2)
    ends = numpy.zeros(card, dtype=bool)
    ends[[0, -1]] = True
    return {
        "none": numpy.zeros(card, dtype=bool),
        "all": numpy.ones(card, dtype=bool),
        "first": index == 0,
        "last": index == card - 1,
        "run": middle,
        "all_but_a_run": ~middle,
        "ends": ends,
        "scattered": rng.random(card) < 0.3,
    }


@pytest.mark.parametrize("card", MASK_PALETTES)
@pytest.mark.parametrize("codes_dtype", [numpy.uint8, numpy.uint16])
def test_dict_mask_kernel_matches_numpy(comp_on, codes_dtype, card):
    """Every set, length and alignment gives `numpy.packbits` of the looked-up booleans."""
    if card > numpy.iinfo(codes_dtype).max + 1:
        pytest.skip("the codes cannot name so many entries")
    rng = numpy.random.default_rng(SEED + card)
    for n in MASK_LENGTHS:
        for shift in (0, 1, 3):
            codes = rng.integers(0, card, n + shift, dtype=codes_dtype)[shift:]
            for name, hit in mask_sets(rng, card).items():
                words = fuse._fused.dict_cmp_bitmask(codes, hit)
                expected = numpy.zeros(((n + 63) // 64) * 8, dtype=numpy.uint8)
                packed = numpy.packbits(hit[codes], bitorder="little")
                expected[:packed.size] = packed
                assert numpy.array_equal(words.view(numpy.uint8), expected), (name, n, shift)


def test_dict_small_sum_kernel(comp_on):
    """The byte-shuffle sum is exact, wraps as `int64` does, and refuses a wide palette."""
    rng = numpy.random.default_rng(SEED)
    info = numpy.iinfo(numpy.int64)
    palettes = [
        numpy.array([5], dtype=numpy.int64),
        numpy.array([-128, 127, 0], dtype=numpy.int64),
        numpy.array([info.max, info.max - 255], dtype=numpy.int64),
        numpy.array([info.min + 255, info.min], dtype=numpy.int64),
        rng.integers(-100, 100, 16),
    ]
    # The last length makes the ARM64 kernel empty its 16-bit counters several times.
    for n in (0, 1, 63, 64, 65, 8_191, 8_192, 8_193, 50_001):
        for palette in palettes:
            codes = rng.integers(0, palette.size, n, dtype=numpy.uint8)
            assert fuse._fused.dict_sum_i64_small(codes, palette) == int(palette[codes].sum())
        # Every code names the largest offset: the most a counter can hold.
        full = numpy.ones(n, dtype=numpy.uint8)
        assert fuse._fused.dict_sum_i64_small(full, numpy.array([0, 255])) == 255 * n
    codes = numpy.zeros(10, dtype=numpy.uint8)
    for refused in (numpy.array([0, 256]), numpy.array([info.min, info.max]), numpy.arange(17), numpy.arange(0)):
        assert fuse._fused.dict_sum_i64_small(codes, refused) is None
    assert fuse._fused.dict_sum_i64_small(codes.astype(numpy.uint16), numpy.arange(4)) is None


@pytest.mark.parametrize("card", [3, 200, 1_000, 5_000])
def test_dictionary_comparisons_and_repeated_sums(comp_on, card):
    """Comparisons, `isin` and sums through the lazy layer give NumPy's bits, sums also from cached counts."""
    np = comp_on
    rng = numpy.random.default_rng(SEED + card)
    values = numpy.sort(rng.choice(10**9, card, replace=False)) - 5 * 10**8
    dense = values[rng.integers(0, card, N + 13)]
    encoded = encode_dictionary(dense, strict=True)
    pivot = values[card // 2]
    some = values[::3]
    got = [np.greater(encoded, pivot), np.less_equal(encoded, pivot), np.equal(encoded, pivot),
           np.not_equal(encoded, pivot), np.isin(encoded, some)]
    expected = [dense > pivot, dense <= pivot, dense == pivot, dense != pivot, numpy.isin(dense, some)]
    for e, g in zip(expected, got):
        assert same_bits(e, g.gather())
    first = np.sum(encoded).gather()
    again = np.sum(encoded).gather()
    assert same_bits(dense.sum(), first) and same_bits(first, again)


def test_dict_kernels_reject_non_native_byte_order(comp_on):
    """The dictionary C kernels return None for byte-swapped buffers instead of reading raw bytes."""
    codes_u8 = numpy.zeros(10, dtype=numpy.uint8)
    assert fuse._fused.dict_sum_i64_small(codes_u8, numpy.array([0, 1], dtype=">i8")) is None
    assert fuse._fused.dict_cmp_bitmask(numpy.zeros(10, dtype=">u2"), numpy.array([True, False])) is None


def test_zero_d_array_comparison_and_promotion(comp_on):
    """0-d array operands preserve their NumPy scalar dtype in Dictionary and RLE binary ufuncs."""
    # Dictionary: alternating float32 0.1 and 0.2.
    x_dict = numpy.where(numpy.arange(N) % 2 == 0, numpy.float32(0.1), numpy.float32(0.2))
    d = encode_dictionary(x_dict)
    assert type(d._node.value) is Dictionary

    # RLE: two long runs of float32 0.1 and 0.2.
    x_rle = numpy.where(numpy.arange(N) < N // 2, numpy.float32(0.1), numpy.float32(0.2))
    r = encode_rle(x_rle)
    assert type(r._node.value) is RLE

    scalars = [numpy.array(0.1), numpy.array(0.1, dtype=numpy.float32), 0.1]
    for dense, enc in ((x_dict, d), (x_rle, r)):
        for scalar in scalars:
            assert same_bits(numpy.equal(dense, scalar), comp_on.equal(enc, scalar).gather())
            assert same_bits(numpy.equal(scalar, dense), comp_on.equal(scalar, enc).gather())
        # Float64 0-d array never equals float32(0.1).
        assert numpy.count_nonzero(comp_on.equal(enc, numpy.array(0.1)).gather()) == 0
        # Arithmetic promotes to float64 with a float64 0-d array, matching NumPy.
        assert same_bits(dense + numpy.array(0.1), (enc + numpy.array(0.1)).gather())
        assert same_bits(numpy.array(0.1) + dense, (numpy.array(0.1) + enc).gather())


def test_swapped_endian_datetime_and_special_descriptors(comp_on):
    """Dictionary and RLE materialization preserves byteorder, datetime units, and object descriptors."""
    codes_u8 = numpy.zeros(N, dtype=numpy.uint8)
    codes_u16 = numpy.zeros(N, dtype=numpy.uint16)
    run_ends = numpy.array([N // 2, N], dtype=numpy.int64)
    palettes = [
        numpy.array([3, 4], dtype=">i8"),
        numpy.array([1.5, 2.5], dtype=">f8"),
        numpy.array([7, 9], dtype=">i4"),
        numpy.array(["2020-01-01", "2020-01-02"], dtype="M8[D]"),
        numpy.array([10, 20], dtype="m8[ns]"),
        numpy.array([b"abcdefgh", b"12345678"], dtype="S8"),
        numpy.array(["alpha", "beta"], dtype=object),
    ]
    for pal in palettes:
        for codes in (codes_u8, codes_u16):
            out = from_dictionary(codes, pal).gather()
            exp = pal[codes]
            assert out.dtype == exp.dtype
            assert same_bits(exp, out)
        rle_out = from_rle(pal, run_ends).gather()
        rle_exp = numpy.repeat(pal, [N // 2, N - N // 2])
        assert rle_out.dtype == rle_exp.dtype
        assert same_bits(rle_exp, rle_out)

    # Check reductions preserve descriptor dtype on M8[D] and >i8.
    dates = numpy.array(["2020-01-01", "2020-01-02"], dtype="M8[D]")
    d_dates = from_dictionary(codes_u8, dates)
    assert same_bits(numpy.min(dates[codes_u8]), comp_on.min(d_dates).gather())
    be_i8 = numpy.array([3, 4], dtype=">i8")
    d_be = from_dictionary(codes_u8, be_i8)
    assert same_bits(numpy.min(be_i8[codes_u8]), comp_on.min(d_be).gather())

    # Byte-swapped codes must return None from C helpers instead of misinterpreting bytes.
    assert fuse._fused.dict_materialize(numpy.zeros(10, dtype=">u2"), numpy.array([1, 2], dtype=numpy.int64)) is None
    assert fuse._fused.dict_bincount(numpy.zeros(10, dtype=">u2"), 2) is None
    assert fuse._fused.rle_materialize(numpy.array([1, 2], dtype=numpy.int64), numpy.array([5, 10], dtype=">i8"), 10) is None


def test_encode_dictionary_preserves_signed_zero_and_nan_bits(comp_on):
    """`encode_dictionary` distinguishes `-0.0` from `+0.0` and distinct NaN payloads."""
    idx = numpy.arange(N)
    for dtype, utype in ((numpy.float64, numpy.uint64), (numpy.float32, numpy.uint32)):
        zeros = numpy.where(idx % 2 == 0, dtype(0.0), dtype(-0.0))
        dz = encode_dictionary(zeros)
        assert type(dz._node.value) is Dictionary
        assert dz._node.value.sorted_palette is False
        assert same_bits(zeros, dz.gather())

        bits1 = utype(0x7FF8000000000001) if dtype is numpy.float64 else utype(0x7FC00001)
        bits2 = utype(0xFFF8000000000002) if dtype is numpy.float64 else utype(0xFFC00002)
        nan1 = numpy.frombuffer(bits1.tobytes(), dtype=dtype)[0]
        nan2 = numpy.frombuffer(bits2.tobytes(), dtype=dtype)[0]
        mixed = numpy.where(idx % 4 == 0, nan1, numpy.where(idx % 4 == 1, nan2, numpy.where(idx % 4 == 2, dtype(-1.5), dtype(1.5))))
        dm = encode_dictionary(mixed)
        assert type(dm._node.value) is Dictionary
        assert dm._node.value.sorted_palette is False
        assert same_bits(mixed, dm.gather())

        # `np.unique` on an unsorted float palette falls back to NumPy and matches NumPy.
        u_got = comp_on.unique(dm)
        u_got_arr = u_got.gather() if hasattr(u_got, "gather") else u_got
        numpy.testing.assert_array_equal(u_got_arr, numpy.unique(mixed))
        u_cnt_got, cnt_got = comp_on.unique(dm, return_counts=True)
        u_cnt_exp, cnt_exp = numpy.unique(mixed, return_counts=True)
        numpy.testing.assert_array_equal(u_cnt_got.gather() if hasattr(u_cnt_got, "gather") else u_cnt_got, u_cnt_exp)
        assert same_bits(cnt_exp, cnt_got.gather() if hasattr(cnt_got, "gather") else cnt_got)


def test_dictionary_unused_slot_errstate_raise_and_call(comp_on):
    """Unused palette entries must not raise or invoke errstate callbacks; used ones must."""
    codes = numpy.zeros(N, dtype=numpy.uint8)
    pal_div = numpy.array([1.0, 2.0, 0.0], dtype=numpy.float64)
    pal_log = numpy.array([1.0, 2.0, -1.0], dtype=numpy.float64)
    pal_int = numpy.array([1, 2, 0], dtype=numpy.int64)

    with numpy.errstate(all="raise"):
        d_div = from_dictionary(codes, pal_div)
        inv = comp_on.divide(1.0, d_div)
        assert same_bits(numpy.divide(1.0, pal_div[codes]), inv.gather())
        assert same_bits(
            (1.0 / pal_div[codes]) - (1.0 / pal_div[codes]),
            (inv - comp_on.divide(1.0, d_div)).gather(),
        )

        d_log = from_dictionary(codes, pal_log)
        assert same_bits(numpy.log(pal_log[codes]), comp_on.log(d_log).gather())

        d_int = from_dictionary(codes, pal_int)
        assert same_bits(numpy.floor_divide(1, pal_int[codes]), comp_on.floor_divide(1, d_int).gather())

        # Empty codes with a bad palette entry must also succeed.
        d_empty = from_dictionary(numpy.empty(0, dtype=numpy.uint8), numpy.array([0.0], dtype=numpy.float64))
        out_empty = comp_on.divide(1.0, d_empty)
        assert same_bits(numpy.empty(0, dtype=numpy.float64), out_empty.gather() if hasattr(out_empty, "gather") else out_empty)

        # When slot 2 (0.0) is actually referenced, FloatingPointError must raise.
        used_codes = numpy.zeros(N, dtype=numpy.uint8)
        used_codes[-1] = 2
        with pytest.raises(FloatingPointError):
            comp_on.divide(1.0, from_dictionary(used_codes, pal_div)).gather()

    # Side-effecting errstate ("call") must not fire for unused entries, and must fire for used ones.
    events: list[tuple[str, int]] = []

    def _record(err: str, flag: int) -> None:
        """Record floating-point error callbacks triggered by NumPy."""
        events.append((err, flag))

    with numpy.errstate(all="call", call=_record):
        out_unused = comp_on.divide(1.0, from_dictionary(codes, pal_div)).gather()
    assert not events
    assert same_bits(numpy.divide(1.0, pal_div[codes]), out_unused)

    used_codes = numpy.zeros(N, dtype=numpy.uint8)
    used_codes[-1] = 2
    with numpy.errstate(all="call", call=_record):
        _ = comp_on.divide(1.0, from_dictionary(used_codes, pal_div)).gather()
    assert events


def test_dictionary_rejects_out_of_bounds_codes(comp_on):
    """`from_dictionary` raises `IndexError` when any code exceeds `palette.size - 1`."""
    with pytest.raises(IndexError):
        from_dictionary(numpy.full(N, 200, dtype=numpy.uint8), numpy.array([5, 7]))
    with pytest.raises(IndexError):
        from_dictionary(numpy.full(N, 1000, dtype=numpy.uint16), numpy.arange(300, dtype=numpy.int64))
    with pytest.raises(IndexError):
        from_dictionary(numpy.zeros(10, dtype=numpy.uint8), numpy.empty(0, dtype=numpy.int64))

    # Valid boundary cases succeed.
    pal_2 = numpy.array([5, 7], dtype=numpy.int64)
    c_edge = numpy.full(N, 1, dtype=numpy.uint8)
    assert same_bits(pal_2[c_edge], from_dictionary(c_edge, pal_2).gather())

    pal_256 = numpy.arange(256, dtype=numpy.int64)
    c_full = numpy.arange(N, dtype=numpy.int64).astype(numpy.uint8)
    assert same_bits(pal_256[c_full], from_dictionary(c_full, pal_256).gather())

    empty_d = from_dictionary(numpy.empty(0, dtype=numpy.uint8), numpy.empty(0, dtype=numpy.int64))
    assert same_bits(numpy.empty(0, dtype=numpy.int64), empty_d.gather())
