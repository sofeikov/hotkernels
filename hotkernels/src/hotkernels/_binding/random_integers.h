// The draws of `Generator.integers` with scalar bounds, on PCG64: the same
// values and the same state afterwards as NumPy's
// `random_bounded_{uint64,uint32,uint16,uint8,bool}_fill`
// (numpy/random/src/distributions/distributions.c, the same from NumPy 2.3 to
// 2.5), which never use masked rejection when `integers` calls them.
//
// NumPy draws `off + floor(u * R / 2^b)` from a unit `u` of `b` bits, for the
// `R = rng + 1` values from `off` to `off + rng`. It rejects `u` when
// `u * R mod 2^b` is below `T = 2^b mod R`, and then tries the next unit of the
// same stream. So the output is the accepted units in order, and the loop never
// has to move its lanes after a rejection: it multiplies a whole step of units,
// moves the accepted ones to the front, stores the vector, and moves the output
// on by their number.
//
// The units are 64-bit words, or pieces of the `next_uint32` stream: 32, 16, 8
// or 1 bits, lowest first. See docs/random-design.md.
//
// This file has no Python in it, so that the loops can be compiled and tested
// on their own. Call hk_prepare_integers() once before anything else.
#ifndef HOTKERNELS_RANDOM_INTEGERS_H
#define HOTKERNELS_RANDOM_INTEGERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pcg64.h"

#define HK_INT_INLINE static inline __attribute__((always_inline)) HK_RANDOM_TARGET

// How a draw turns units into elements. The number is the unit's bits, and the
// second number the element's where the two differ.
typedef enum {
    HK_INT_LEMIRE_32_TO_64, // the int64 default with a range below 2^32
    HK_INT_LEMIRE_32,
    HK_INT_LEMIRE_16,
    HK_INT_LEMIRE_8,
    HK_INT_LEMIRE_64,
    // Every value of the unit is in the range: no multiplication, no rejection.
    HK_INT_WHOLE_32_TO_64,
    HK_INT_WHOLE_64,
    HK_INT_WHOLE_32,
    HK_INT_WHOLE_16,
    HK_INT_WHOLE_8,
    HK_INT_BOOL,
} hk_int_kind;

// Everything a draw needs that does not change from element to element.
typedef struct {
    hk_int_kind kind;
    uint64_t off;       // the lowest value, as the unsigned type
    uint64_t values;    // R; 0 when the unit is used whole
    uint64_t threshold; // T
    // Rejections are common enough for the test "is there none in this step" to
    // be guessed wrong often, so the loop goes without it.
    bool always_pack;
} hk_int_plan;

// Bits of the stream one step of the four lanes yields.
#define HK_INT_STEP_BITS 256
// `always_pack` is set when more than one step in this many has a rejection.
#define HK_INT_PACK_ONE_IN 32

// The positions of the set bits of an eight-bit mask, lowest first, then zeros:
// the shuffle that moves the kept ones of eight elements to the front.
static uint8_t hk_int_pack8[256][8];
// The same for four elements of four bytes each, as a byte shuffle.
static uint8_t hk_int_pack4[16][16];

// Fill the two tables.
static void hk_prepare_integers(void) {
    for (int mask = 0; mask < 256; mask++) {
        int kept = 0;
        for (int bit = 0; bit < 8; bit++) {
            if (mask >> bit & 1) hk_int_pack8[mask][kept++] = (uint8_t)bit;
        }
    }
    for (int mask = 0; mask < 16; mask++) {
        for (int byte = 0; byte < 16; byte++) {
            hk_int_pack4[mask][byte] = (uint8_t)(4 * hk_int_pack8[mask][byte / 4] + byte % 4);
        }
    }
}

// Plan a draw of elements of `width` bytes from the closed range
// [off, off + rng], both modulo the width. `rng` is at least 1: NumPy draws
// nothing for a range of one value, and these loops would.
static hk_int_plan hk_plan_integers(int width, uint64_t off, uint64_t rng) {
    hk_int_plan plan = {HK_INT_LEMIRE_64, off, rng + 1, 0, false};
    int bits = 32;
    uint64_t whole = UINT32_MAX;
    switch (width) {
    case 1: plan.kind = HK_INT_LEMIRE_8; bits = 8; whole = UINT8_MAX; break;
    case 2: plan.kind = HK_INT_LEMIRE_16; bits = 16; whole = UINT16_MAX; break;
    case 4: plan.kind = HK_INT_LEMIRE_32; break;
    default:
        if (rng <= UINT32_MAX) {
            plan.kind = HK_INT_LEMIRE_32_TO_64;
        } else {
            bits = 64;
            whole = UINT64_MAX;
        }
    }
    if (rng == whole) {
        plan.values = 0;
        plan.kind = bits == 8 ? HK_INT_WHOLE_8
            : bits == 16 ? HK_INT_WHOLE_16
            : bits == 64 ? HK_INT_WHOLE_64
            : width == 4 ? HK_INT_WHOLE_32 : HK_INT_WHOLE_32_TO_64;
    } else if (bits == 64) {
        plan.threshold = (0 - plan.values) % plan.values;
    } else {
        const uint64_t units = 1ULL << bits;
        plan.threshold = units % plan.values;
        plan.always_pack = plan.threshold * (HK_INT_STEP_BITS / (unsigned)bits) * HK_INT_PACK_ONE_IN > units;
    }
    return plan;
}

// The plan of `integers(0, 2, dtype=bool)`.
static hk_int_plan hk_plan_bools(void) {
    return (hk_int_plan){HK_INT_BOOL, 0, 0, 0, false};
}

// Elements one step makes, when it rejects none.
HK_INT_INLINE size_t hk_int_lanes(hk_int_kind kind) {
    switch (kind) {
    case HK_INT_LEMIRE_64: case HK_INT_WHOLE_64: return 4;
    case HK_INT_LEMIRE_16: case HK_INT_WHOLE_16: return 16;
    case HK_INT_LEMIRE_8: case HK_INT_WHOLE_8: return 32;
    case HK_INT_BOOL: return HK_INT_STEP_BITS;
    default: return 8;
    }
}

// Bytes of an element.
HK_INT_INLINE size_t hk_int_width(hk_int_kind kind) {
    switch (kind) {
    case HK_INT_LEMIRE_16: case HK_INT_WHOLE_16: return 2;
    case HK_INT_LEMIRE_8: case HK_INT_WHOLE_8: case HK_INT_BOOL: return 1;
    case HK_INT_LEMIRE_32: case HK_INT_WHOLE_32: return 4;
    default: return 8;
    }
}

// Whether the units are 64-bit words. `next_uint64` neither uses nor changes the
// cached half word.
HK_INT_INLINE bool hk_int_draws_words(hk_int_kind kind) {
    return kind == HK_INT_LEMIRE_64 || kind == HK_INT_WHOLE_64;
}

// ------------------------------------------------------------ one unit

// The stream as one call sees it: PCG64's fields, and NumPy's buffer of 16-, 8-
// and 1-bit pieces. That buffer is local to a call: what is left in it at the
// end is dropped, though the 32 bits it came from are used up.
typedef struct {
    hk_u128 state;
    hk_u128 inc;
    int has_uint32;
    uint32_t uinteger;
    uint32_t pieces;
    unsigned pieces_left;
} hk_int_stream;

// The next `bits` bits of the `next_uint32` stream.
HK_INT_INLINE uint32_t hk_int_piece(hk_int_stream *in, unsigned bits) {
    if (in->pieces_left == 0) {
        in->pieces = hk_pcg_next_u32(&in->state, in->inc, &in->has_uint32, &in->uinteger);
        in->pieces_left = 32 / bits;
    } else {
        in->pieces >>= bits;
    }
    in->pieces_left--;
    return in->pieces & ((1U << bits) - 1);
}

// Write the element of the next unit at `out[i]`, and return 1 if the unit was
// accepted and 0 if not. The next element overwrites a rejected one.
HK_INT_INLINE size_t hk_int_one(hk_int_stream *in, const hk_int_plan *plan, hk_int_kind kind, void *out, size_t i) {
    switch (kind) {
    case HK_INT_LEMIRE_64: {
        const hk_u128 m = (hk_u128)hk_pcg_next_u64(&in->state, in->inc) * plan->values;
        ((uint64_t *)out)[i] = plan->off + (uint64_t)(m >> 64);
        return (uint64_t)m >= plan->threshold;
    }
    case HK_INT_WHOLE_64:
        ((uint64_t *)out)[i] = plan->off + hk_pcg_next_u64(&in->state, in->inc);
        return 1;
    case HK_INT_LEMIRE_32_TO_64: case HK_INT_LEMIRE_32: {
        const uint64_t m = plan->values * hk_pcg_next_u32(&in->state, in->inc, &in->has_uint32, &in->uinteger);
        const uint64_t value = plan->off + (m >> 32);
        if (kind == HK_INT_LEMIRE_32) ((uint32_t *)out)[i] = (uint32_t)value;
        else ((uint64_t *)out)[i] = value;
        return (uint32_t)m >= plan->threshold;
    }
    case HK_INT_WHOLE_32_TO_64: case HK_INT_WHOLE_32: {
        const uint64_t value = plan->off + hk_pcg_next_u32(&in->state, in->inc, &in->has_uint32, &in->uinteger);
        if (kind == HK_INT_WHOLE_32) ((uint32_t *)out)[i] = (uint32_t)value;
        else ((uint64_t *)out)[i] = value;
        return 1;
    }
    case HK_INT_LEMIRE_16: {
        const uint32_t m = hk_int_piece(in, 16) * (uint32_t)plan->values;
        ((uint16_t *)out)[i] = (uint16_t)(plan->off + (m >> 16));
        return (uint16_t)m >= plan->threshold;
    }
    case HK_INT_WHOLE_16:
        ((uint16_t *)out)[i] = (uint16_t)(plan->off + hk_int_piece(in, 16));
        return 1;
    case HK_INT_LEMIRE_8: {
        const uint32_t m = hk_int_piece(in, 8) * (uint32_t)plan->values;
        ((uint8_t *)out)[i] = (uint8_t)(plan->off + (m >> 8));
        return (uint8_t)m >= plan->threshold;
    }
    case HK_INT_WHOLE_8:
        ((uint8_t *)out)[i] = (uint8_t)(plan->off + hk_int_piece(in, 8));
        return 1;
    default:
        ((uint8_t *)out)[i] = (uint8_t)hk_int_piece(in, 1);
        return 1;
    }
}

// ------------------------------------------------------------ one step
//
// Each hk_int_step_* function turns the four words of a step into elements at
// `out`, the accepted ones first, and returns how many those are. It writes the
// room of a step without rejections whatever it returns.

// 64-bit units. Neither NEON nor AVX2 has the high half of a 64-bit product, so
// each lane is multiplied on its own, and no rejection costs a branch.
HK_INT_INLINE size_t hk_int_step_lemire64(const uint64_t words[4], const hk_int_plan *plan, uint64_t *out) {
    size_t kept = 0;
    for (int k = 0; k < 4; k++) {
        const hk_u128 m = (hk_u128)words[k] * plan->values;
        out[kept] = plan->off + (uint64_t)(m >> 64);
        kept += (uint64_t)m >= plan->threshold;
    }
    return kept;
}

#if defined(__aarch64__)

typedef struct {
    uint64x2_t a, b;
} hk_int_words;

HK_INT_INLINE hk_int_words hk_int_load(const uint64_t words[4]) {
    const hk_int_words w = {{words[0], words[1]}, {words[2], words[3]}};
    return w;
}

// Units used whole: `off + u`, wrapping.
HK_INT_INLINE size_t hk_int_step_whole(hk_int_words w, const hk_int_plan *plan, hk_int_kind kind, void *out) {
    if (kind == HK_INT_WHOLE_32_TO_64) {
        const uint64x2_t off = vdupq_n_u64(plan->off);
        const uint32x4_t a = vreinterpretq_u32_u64(w.a), b = vreinterpretq_u32_u64(w.b);
        uint64_t *const to = out;
        vst1q_u64(to, vaddw_u32(off, vget_low_u32(a)));
        vst1q_u64(to + 2, vaddw_high_u32(off, a));
        vst1q_u64(to + 4, vaddw_u32(off, vget_low_u32(b)));
        vst1q_u64(to + 6, vaddw_high_u32(off, b));
    } else if (kind == HK_INT_WHOLE_64) {
        const uint64x2_t off = vdupq_n_u64(plan->off);
        vst1q_u64((uint64_t *)out, vaddq_u64(w.a, off));
        vst1q_u64((uint64_t *)out + 2, vaddq_u64(w.b, off));
    } else if (kind == HK_INT_WHOLE_32) {
        const uint32x4_t off = vdupq_n_u32((uint32_t)plan->off);
        vst1q_u32((uint32_t *)out, vaddq_u32(vreinterpretq_u32_u64(w.a), off));
        vst1q_u32((uint32_t *)out + 4, vaddq_u32(vreinterpretq_u32_u64(w.b), off));
    } else if (kind == HK_INT_WHOLE_16) {
        const uint16x8_t off = vdupq_n_u16((uint16_t)plan->off);
        vst1q_u16((uint16_t *)out, vaddq_u16(vreinterpretq_u16_u64(w.a), off));
        vst1q_u16((uint16_t *)out + 8, vaddq_u16(vreinterpretq_u16_u64(w.b), off));
    } else {
        const uint8x16_t off = vdupq_n_u8((uint8_t)plan->off);
        vst1q_u8((uint8_t *)out, vaddq_u8(vreinterpretq_u8_u64(w.a), off));
        vst1q_u8((uint8_t *)out + 16, vaddq_u8(vreinterpretq_u8_u64(w.b), off));
    }
    return hk_int_lanes(kind);
}

// Store `off + high` for four 32-bit values, as elements of the kind.
HK_INT_INLINE void hk_int_store4(uint32x4_t high, uint64_t off, hk_int_kind kind, void *out, size_t i) {
    if (kind == HK_INT_LEMIRE_32_TO_64) {
        const uint64x2_t base = vdupq_n_u64(off);
        vst1q_u64((uint64_t *)out + i, vaddw_u32(base, vget_low_u32(high)));
        vst1q_u64((uint64_t *)out + i + 2, vaddw_high_u32(base, high));
    } else {
        vst1q_u32((uint32_t *)out + i, vaddq_u32(high, vdupq_n_u32((uint32_t)off)));
    }
}

HK_INT_INLINE size_t hk_int_step_lemire32(hk_int_words w, const hk_int_plan *plan, hk_int_kind kind, void *out) {
    const uint32x4_t values = vdupq_n_u32((uint32_t)plan->values);
    const uint32x4_t threshold = vdupq_n_u32((uint32_t)plan->threshold);
    const uint32x4_t a = vreinterpretq_u32_u64(w.a), b = vreinterpretq_u32_u64(w.b);
    const uint64x2_t m0 = vmull_u32(vget_low_u32(a), vget_low_u32(values)), m1 = vmull_high_u32(a, values);
    const uint64x2_t m2 = vmull_u32(vget_low_u32(b), vget_low_u32(values)), m3 = vmull_high_u32(b, values);
    const uint32x4_t low0 = vuzp1q_u32(vreinterpretq_u32_u64(m0), vreinterpretq_u32_u64(m1));
    const uint32x4_t low1 = vuzp1q_u32(vreinterpretq_u32_u64(m2), vreinterpretq_u32_u64(m3));
    if (!plan->always_pack && vminvq_u32(vminq_u32(low0, low1)) >= (uint32_t)plan->threshold) {
        if (kind == HK_INT_LEMIRE_32_TO_64) {
            // Shifts and adds in one instruction what the general store does in two.
            const uint64x2_t off = vdupq_n_u64(plan->off);
            uint64_t *const to = out;
            vst1q_u64(to, vsraq_n_u64(off, m0, 32));
            vst1q_u64(to + 2, vsraq_n_u64(off, m1, 32));
            vst1q_u64(to + 4, vsraq_n_u64(off, m2, 32));
            vst1q_u64(to + 6, vsraq_n_u64(off, m3, 32));
        } else {
            hk_int_store4(vuzp2q_u32(vreinterpretq_u32_u64(m0), vreinterpretq_u32_u64(m1)), plan->off, kind, out, 0);
            hk_int_store4(vuzp2q_u32(vreinterpretq_u32_u64(m2), vreinterpretq_u32_u64(m3)), plan->off, kind, out, 4);
        }
        return 8;
    }
    const uint32x4_t bits = {1, 2, 4, 8};
    const unsigned keep0 = vaddvq_u32(vandq_u32(vcgeq_u32(low0, threshold), bits));
    const unsigned keep1 = vaddvq_u32(vandq_u32(vcgeq_u32(low1, threshold), bits));
    const uint32x4_t high0 = vuzp2q_u32(vreinterpretq_u32_u64(m0), vreinterpretq_u32_u64(m1));
    const uint32x4_t high1 = vuzp2q_u32(vreinterpretq_u32_u64(m2), vreinterpretq_u32_u64(m3));
    const uint8x16_t packed0 = vqtbl1q_u8(vreinterpretq_u8_u32(high0), vld1q_u8(hk_int_pack4[keep0]));
    const uint8x16_t packed1 = vqtbl1q_u8(vreinterpretq_u8_u32(high1), vld1q_u8(hk_int_pack4[keep1]));
    const size_t kept = (size_t)__builtin_popcount(keep0);
    hk_int_store4(vreinterpretq_u32_u8(packed0), plan->off, kind, out, 0);
    hk_int_store4(vreinterpretq_u32_u8(packed1), plan->off, kind, out, kept);
    return kept + (size_t)__builtin_popcount(keep1);
}

// One bit for each byte of `a` and `b`, which are 0 or 255.
HK_INT_INLINE uint32_t hk_int_mask32(uint8x16_t a, uint8x16_t b) {
    const uint8x16_t bits = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t sums = vpaddq_u8(vandq_u8(a, bits), vandq_u8(b, bits));
    sums = vpaddq_u8(sums, sums);
    sums = vpaddq_u8(sums, sums);
    return vgetq_lane_u32(vreinterpretq_u32_u8(sums), 0);
}

// Store the elements of `values` whose bit in `keep` is set, and return how many.
HK_INT_INLINE size_t hk_int_pack_u16(uint16x8_t values, unsigned keep, uint16_t *out) {
    // The position p of an element is the byte pair (2p, 2p + 1).
    const uint16x8_t positions = vmovl_u8(vld1_u8(hk_int_pack8[keep]));
    const uint16x8_t pairs = vmlaq_n_u16(vdupq_n_u16(0x0100), positions, 0x0202);
    const uint8x16_t packed = vqtbl1q_u8(vreinterpretq_u8_u16(values), vreinterpretq_u8_u16(pairs));
    vst1q_u16(out, vreinterpretq_u16_u8(packed));
    return (size_t)__builtin_popcount(keep);
}

HK_INT_INLINE size_t hk_int_pack_u8(uint8x8_t values, unsigned keep, uint8_t *out) {
    vst1_u8(out, vtbl1_u8(values, vld1_u8(hk_int_pack8[keep])));
    return (size_t)__builtin_popcount(keep);
}

HK_INT_INLINE size_t hk_int_step_lemire16(hk_int_words w, const hk_int_plan *plan, uint16_t *out) {
    const uint16x8_t values = vdupq_n_u16((uint16_t)plan->values);
    const uint16x8_t threshold = vdupq_n_u16((uint16_t)plan->threshold);
    const uint16x8_t off = vdupq_n_u16((uint16_t)plan->off);
    const uint16x8_t a = vreinterpretq_u16_u64(w.a), b = vreinterpretq_u16_u64(w.b);
    const uint16x8_t m0 = vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(values)));
    const uint16x8_t m1 = vreinterpretq_u16_u32(vmull_high_u16(a, values));
    const uint16x8_t m2 = vreinterpretq_u16_u32(vmull_u16(vget_low_u16(b), vget_low_u16(values)));
    const uint16x8_t m3 = vreinterpretq_u16_u32(vmull_high_u16(b, values));
    const uint16x8_t low0 = vuzp1q_u16(m0, m1), low1 = vuzp1q_u16(m2, m3);
    const uint16x8_t drawn0 = vaddq_u16(vuzp2q_u16(m0, m1), off), drawn1 = vaddq_u16(vuzp2q_u16(m2, m3), off);
    if (!plan->always_pack && vminvq_u16(vminq_u16(low0, low1)) >= (uint16_t)plan->threshold) {
        vst1q_u16(out, drawn0);
        vst1q_u16(out + 8, drawn1);
        return 16;
    }
    const uint8x16_t good = vuzp1q_u8(vreinterpretq_u8_u16(vcgeq_u16(low0, threshold)),
                                      vreinterpretq_u8_u16(vcgeq_u16(low1, threshold)));
    const uint32_t keep = hk_int_mask32(good, good);
    const size_t kept = hk_int_pack_u16(drawn0, keep & 0xff, out);
    return kept + hk_int_pack_u16(drawn1, (keep >> 8) & 0xff, out + kept);
}

HK_INT_INLINE size_t hk_int_step_lemire8(hk_int_words w, const hk_int_plan *plan, uint8_t *out) {
    const uint8x16_t values = vdupq_n_u8((uint8_t)plan->values);
    const uint8x16_t threshold = vdupq_n_u8((uint8_t)plan->threshold);
    const uint8x16_t off = vdupq_n_u8((uint8_t)plan->off);
    const uint8x16_t a = vreinterpretq_u8_u64(w.a), b = vreinterpretq_u8_u64(w.b);
    const uint8x16_t m0 = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(a), vget_low_u8(values)));
    const uint8x16_t m1 = vreinterpretq_u8_u16(vmull_high_u8(a, values));
    const uint8x16_t m2 = vreinterpretq_u8_u16(vmull_u8(vget_low_u8(b), vget_low_u8(values)));
    const uint8x16_t m3 = vreinterpretq_u8_u16(vmull_high_u8(b, values));
    const uint8x16_t drawn0 = vaddq_u8(vuzp2q_u8(m0, m1), off), drawn1 = vaddq_u8(vuzp2q_u8(m2, m3), off);
    const uint32_t keep = hk_int_mask32(vcgeq_u8(vuzp1q_u8(m0, m1), threshold), vcgeq_u8(vuzp1q_u8(m2, m3), threshold));
    if (!plan->always_pack && keep == UINT32_MAX) {
        vst1q_u8(out, drawn0);
        vst1q_u8(out + 16, drawn1);
        return 32;
    }
    size_t kept = hk_int_pack_u8(vget_low_u8(drawn0), keep & 0xff, out);
    kept += hk_int_pack_u8(vget_high_u8(drawn0), (keep >> 8) & 0xff, out + kept);
    kept += hk_int_pack_u8(vget_low_u8(drawn1), (keep >> 16) & 0xff, out + kept);
    return kept + hk_int_pack_u8(vget_high_u8(drawn1), keep >> 24, out + kept);
}

// The 32 bits of `bits`, lowest first, as bytes of 0 and 1.
HK_INT_INLINE void hk_int_spread_bits(uint32_t bits, uint8_t *out) {
    static const uint8_t BYTE_OF[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    const uint8x16_t bit = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(bits)), one = vdupq_n_u8(1);
    vst1q_u8(out, vandq_u8(vtstq_u8(vqtbl1q_u8(v, vld1q_u8(BYTE_OF)), bit), one));
    vst1q_u8(out + 16, vandq_u8(vtstq_u8(vqtbl1q_u8(v, vld1q_u8(BYTE_OF + 16)), bit), one));
}

#elif defined(__x86_64__)

typedef __m256i hk_int_words;

HK_INT_INLINE hk_int_words hk_int_load(const uint64_t words[4]) {
    return _mm256_set_epi64x((long long)words[3], (long long)words[2], (long long)words[1], (long long)words[0]);
}

// Store `off + high` for eight 32-bit values, as 64-bit elements.
HK_INT_INLINE void hk_int_store8_wide(__m256i high, uint64_t off, void *out) {
    const __m256i base = _mm256_set1_epi64x((long long)off);
    const __m256i first = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(high));
    const __m256i last = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(high, 1));
    _mm256_storeu_si256((__m256i *)out, _mm256_add_epi64(first, base));
    _mm256_storeu_si256((__m256i *)out + 1, _mm256_add_epi64(last, base));
}

// Units used whole: `off + u`, wrapping.
HK_INT_INLINE size_t hk_int_step_whole(hk_int_words w, const hk_int_plan *plan, hk_int_kind kind, void *out) {
    if (kind == HK_INT_WHOLE_32_TO_64) {
        hk_int_store8_wide(w, plan->off, out);
        return hk_int_lanes(kind);
    }
    __m256i drawn;
    if (kind == HK_INT_WHOLE_64) {
        drawn = _mm256_add_epi64(w, _mm256_set1_epi64x((long long)plan->off));
    } else if (kind == HK_INT_WHOLE_32) {
        drawn = _mm256_add_epi32(w, _mm256_set1_epi32((int)(uint32_t)plan->off));
    } else if (kind == HK_INT_WHOLE_16) {
        drawn = _mm256_add_epi16(w, _mm256_set1_epi16((short)(uint16_t)plan->off));
    } else {
        drawn = _mm256_add_epi8(w, _mm256_set1_epi8((char)(uint8_t)plan->off));
    }
    _mm256_storeu_si256((__m256i *)out, drawn);
    return hk_int_lanes(kind);
}

HK_INT_INLINE size_t hk_int_step_lemire32(hk_int_words w, const hk_int_plan *plan, hk_int_kind kind, void *out) {
    const __m256i values = _mm256_set1_epi64x((long long)plan->values);
    const __m256i threshold = _mm256_set1_epi32((int)(uint32_t)plan->threshold);
    const __m256i even = _mm256_mul_epu32(w, values);                       // units 0, 2, 4, 6
    const __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(w, 32), values); // units 1, 3, 5, 7
    const __m256i low = _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA);
    const __m256i high = _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
    // `low >= threshold`, unsigned.
    const __m256i good = _mm256_cmpeq_epi32(_mm256_max_epu32(low, threshold), low);
    const unsigned keep = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(good));
    __m256i packed = high;
    if (plan->always_pack || keep != 0xffU) {
        const __m256i positions = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)hk_int_pack8[keep]));
        packed = _mm256_permutevar8x32_epi32(high, positions);
    }
    if (kind == HK_INT_LEMIRE_32_TO_64) {
        hk_int_store8_wide(packed, plan->off, out);
    } else {
        _mm256_storeu_si256((__m256i *)out, _mm256_add_epi32(packed, _mm256_set1_epi32((int)(uint32_t)plan->off)));
    }
    return (size_t)__builtin_popcount(keep);
}

// Store the elements of `values` whose bit in `keep` is set, and return how many.
HK_INT_INLINE size_t hk_int_pack_u16(__m128i values, unsigned keep, uint16_t *out) {
    // The position p of an element is the byte pair (2p, 2p + 1).
    const __m128i positions = _mm_loadl_epi64((const __m128i *)hk_int_pack8[keep]);
    const __m128i twice = _mm_unpacklo_epi8(positions, positions);
    const __m128i pairs = _mm_add_epi8(_mm_add_epi8(twice, twice), _mm_set1_epi16(0x0100));
    _mm_storeu_si128((__m128i *)out, _mm_shuffle_epi8(values, pairs));
    return (size_t)__builtin_popcount(keep);
}

HK_INT_INLINE size_t hk_int_pack_u8(__m128i values, unsigned keep, uint8_t *out) {
    const __m128i positions = _mm_loadl_epi64((const __m128i *)hk_int_pack8[keep]);
    _mm_storel_epi64((__m128i *)out, _mm_shuffle_epi8(values, positions));
    return (size_t)__builtin_popcount(keep);
}

HK_INT_INLINE size_t hk_int_step_lemire16(hk_int_words w, const hk_int_plan *plan, uint16_t *out) {
    const __m256i values = _mm256_set1_epi16((short)(uint16_t)plan->values);
    const __m256i threshold = _mm256_set1_epi16((short)(uint16_t)plan->threshold);
    const __m256i off = _mm256_set1_epi16((short)(uint16_t)plan->off);
    const __m256i low = _mm256_mullo_epi16(w, values);
    const __m256i drawn = _mm256_add_epi16(_mm256_mulhi_epu16(w, values), off);
    const __m256i good = _mm256_cmpeq_epi16(_mm256_max_epu16(low, threshold), low);
    if (!plan->always_pack && _mm256_movemask_epi8(good) == -1) {
        _mm256_storeu_si256((__m256i *)out, drawn);
        return 16;
    }
    const __m128i halves = _mm_packs_epi16(_mm256_castsi256_si128(good), _mm256_extracti128_si256(good, 1));
    const unsigned keep = (unsigned)_mm_movemask_epi8(halves);
    const size_t kept = hk_int_pack_u16(_mm256_castsi256_si128(drawn), keep & 0xff, out);
    return kept + hk_int_pack_u16(_mm256_extracti128_si256(drawn, 1), keep >> 8, out + kept);
}

HK_INT_INLINE size_t hk_int_step_lemire8(hk_int_words w, const hk_int_plan *plan, uint8_t *out) {
    const __m256i zero = _mm256_setzero_si256(), low_byte = _mm256_set1_epi16(0xff);
    const __m256i values = _mm256_set1_epi16((short)plan->values);
    const __m256i threshold = _mm256_set1_epi8((char)(uint8_t)plan->threshold);
    const __m256i off = _mm256_set1_epi8((char)(uint8_t)plan->off);
    // Unpacking and packing both stay inside a 128-bit half, so the units keep
    // their order.
    const __m256i m0 = _mm256_mullo_epi16(_mm256_unpacklo_epi8(w, zero), values);
    const __m256i m1 = _mm256_mullo_epi16(_mm256_unpackhi_epi8(w, zero), values);
    const __m256i low = _mm256_packus_epi16(_mm256_and_si256(m0, low_byte), _mm256_and_si256(m1, low_byte));
    const __m256i high = _mm256_packus_epi16(_mm256_srli_epi16(m0, 8), _mm256_srli_epi16(m1, 8));
    const __m256i drawn = _mm256_add_epi8(high, off);
    const uint32_t keep = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(low, threshold), low));
    if (!plan->always_pack && keep == UINT32_MAX) {
        _mm256_storeu_si256((__m256i *)out, drawn);
        return 32;
    }
    const __m128i drawn0 = _mm256_castsi256_si128(drawn), drawn1 = _mm256_extracti128_si256(drawn, 1);
    size_t kept = hk_int_pack_u8(drawn0, keep & 0xff, out);
    kept += hk_int_pack_u8(_mm_srli_si128(drawn0, 8), (keep >> 8) & 0xff, out + kept);
    kept += hk_int_pack_u8(drawn1, (keep >> 16) & 0xff, out + kept);
    return kept + hk_int_pack_u8(_mm_srli_si128(drawn1, 8), keep >> 24, out + kept);
}

// The 32 bits of `bits`, lowest first, as bytes of 0 and 1.
HK_INT_INLINE void hk_int_spread_bits(uint32_t bits, uint8_t *out) {
    const __m256i byte_of = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                             2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int)bits), byte_of);
    const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
    _mm256_storeu_si256((__m256i *)out, _mm256_and_si256(set, _mm256_set1_epi8(1)));
}

#endif

#if defined(__aarch64__) || defined(__x86_64__)
#define HK_INT_VECTOR 1

// One step of a constant `kind`.
HK_INT_INLINE size_t hk_int_step(const uint64_t words[4], const hk_int_plan *plan, hk_int_kind kind, void *out) {
    switch (kind) {
    case HK_INT_LEMIRE_64:
        return hk_int_step_lemire64(words, plan, (uint64_t *)out);
    case HK_INT_LEMIRE_32_TO_64: case HK_INT_LEMIRE_32:
        return hk_int_step_lemire32(hk_int_load(words), plan, kind, out);
    case HK_INT_LEMIRE_16:
        return hk_int_step_lemire16(hk_int_load(words), plan, (uint16_t *)out);
    case HK_INT_LEMIRE_8:
        return hk_int_step_lemire8(hk_int_load(words), plan, (uint8_t *)out);
    case HK_INT_BOOL:
        for (int k = 0; k < 4; k++) {
            hk_int_spread_bits((uint32_t)words[k], (uint8_t *)out + 64 * k);
            hk_int_spread_bits((uint32_t)(words[k] >> 32), (uint8_t *)out + 64 * k + 32);
        }
        return HK_INT_STEP_BITS;
    default:
        return hk_int_step_whole(hk_int_load(words), plan, kind, out);
    }
}

// Thirty-two booleans from one `next_uint32`; returns 32.
HK_INT_INLINE size_t hk_int_bools32(hk_int_stream *in, void *out, size_t i) {
    hk_int_spread_bits(hk_pcg_next_u32(&in->state, in->inc, &in->has_uint32, &in->uinteger), (uint8_t *)out + i);
    return 32;
}
#endif

// ------------------------------------------------------------ the loop

// Draw `n` elements of a constant `kind` into `out`.
HK_INT_INLINE void hk_int_fill_kind(hk_pcg64_state *st, const hk_int_plan *plan, hk_int_kind kind,
                                    void *out, size_t n) {
    hk_int_stream in = {st->pcg_state->state, st->pcg_state->inc, st->has_uint32, st->uinteger, 0, 0};
    size_t i = 0;
#if defined(HK_INT_VECTOR)
    const size_t lanes = hk_int_lanes(kind);
    if (n >= lanes) {
        const bool draws_words = hk_int_draws_words(kind);
        // The half word an earlier call left comes first, piece by piece.
        if (kind == HK_INT_BOOL) {
            if (in.has_uint32) i += hk_int_bools32(&in, out, i);
        } else if (!draws_words) {
            while (in.has_uint32 || in.pieces_left > 0) i += hk_int_one(&in, plan, kind, out, i);
        }
        // The pieces above may have used the room of the only step.
        if (i + lanes <= n) {
            const hk_u128 c4 = hk_mul128(in.inc, HK_PCG_MINC4);
            hk_pcg_lanes l = hk_lanes_after(in.state, in.inc);
            for (;;) {
                const uint64_t words[4] = {hk_pcg_output(l.s0), hk_pcg_output(l.s1),
                                           hk_pcg_output(l.s2), hk_pcg_output(l.s3)};
                i += hk_int_step(words, plan, kind, (char *)out + i * hk_int_width(kind));
                if (i + lanes > n) {
                    in.state = l.s3;
                    // Used, but `bit_generator.state` still shows it.
                    if (!draws_words) in.uinteger = (uint32_t)(words[3] >> 32);
                    break;
                }
                hk_lanes_step(&l, c4);
            }
        }
    }
    if (kind == HK_INT_BOOL) {
        while (i + 32 <= n) i += hk_int_bools32(&in, out, i);
    }
#endif
    while (i < n) i += hk_int_one(&in, plan, kind, out, i);
    st->pcg_state->state = in.state;
    st->has_uint32 = in.has_uint32;
    st->uinteger = in.uinteger;
}

// Draw `n` elements as `plan` says into `out`, which is aligned to them.
static HK_RANDOM_TARGET void hk_fill_integers(hk_pcg64_state *st, const hk_int_plan *plan, void *out, size_t n) {
#define HK_INT_CASE(kind) case kind: hk_int_fill_kind(st, plan, kind, out, n); break
    switch (plan->kind) {
        HK_INT_CASE(HK_INT_LEMIRE_32_TO_64);
        HK_INT_CASE(HK_INT_LEMIRE_32);
        HK_INT_CASE(HK_INT_LEMIRE_16);
        HK_INT_CASE(HK_INT_LEMIRE_8);
        HK_INT_CASE(HK_INT_LEMIRE_64);
        HK_INT_CASE(HK_INT_WHOLE_32_TO_64);
        HK_INT_CASE(HK_INT_WHOLE_64);
        HK_INT_CASE(HK_INT_WHOLE_32);
        HK_INT_CASE(HK_INT_WHOLE_16);
        HK_INT_CASE(HK_INT_WHOLE_8);
        HK_INT_CASE(HK_INT_BOOL);
    }
#undef HK_INT_CASE
}

#endif // HOTKERNELS_RANDOM_INTEGERS_H
