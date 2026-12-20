/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) FastLanes-style bitpacked int64 kernels. */
#define _POSIX_C_SOURCE 200809L
#include "_bitpacked.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>

static inline int
bp_has_avx2(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
}
#endif

static inline uint32_t
bp_load_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t
bp_load_u64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline uint8_t
bp_bits_needed(uint64_t max_val)
{
    if (max_val == 0) {
        return 0;
    }
    return (uint8_t)(64 - __builtin_clzll(max_val));
}

static inline size_t
bp_block_bytes(size_t count, uint8_t w)
{
    if (w == 0 || count == 0) {
        return 0;
    }
    if (w == 8) {
        return count;
    }
    if (w == 16) {
        return count * 2;
    }
    if (w == 32) {
        return count * 4;
    }
    if (w == 64) {
        return count * 8;
    }
    size_t bits = count * (size_t)w;
    size_t bytes = (bits + 7) / 8;
    /* Align each block payload to 8 bytes for clean uint64 reads/writes. */
    return (bytes + 7) & ~(size_t)7;
}

static inline uint64_t
bp_mask_for_width(uint8_t w)
{
    return (w == 64) ? ~UINT64_C(0) : ((UINT64_C(1) << w) - 1);
}

/* Branchless 8-element unpack helpers for w=12 (12 bytes) and w=20 (20 bytes). */
static inline void
bp_unpack8_w12(const uint8_t *p, uint64_t out[8])
{
    uint64_t lo = bp_load_u64(p);
    uint32_t hi = bp_load_u32(p + 8);
    out[0] = lo & 0xFFFU;
    out[1] = (lo >> 12) & 0xFFFU;
    out[2] = (lo >> 24) & 0xFFFU;
    out[3] = (lo >> 36) & 0xFFFU;
    out[4] = (lo >> 48) & 0xFFFU;
    out[5] = ((lo >> 60) | ((uint64_t)hi << 4)) & 0xFFFU;
    out[6] = (hi >> 8) & 0xFFFU;
    out[7] = (hi >> 20) & 0xFFFU;
}

static inline void
bp_unpack8_w20(const uint8_t *p, uint64_t out[8])
{
    uint64_t q0 = bp_load_u64(p);
    uint64_t q1 = bp_load_u64(p + 8);
    uint32_t q2 = bp_load_u32(p + 16);
    out[0] = q0 & 0xFFFFFU;
    out[1] = (q0 >> 20) & 0xFFFFFU;
    out[2] = (q0 >> 40) & 0xFFFFFU;
    out[3] = ((q0 >> 60) | (q1 << 4)) & 0xFFFFFU;
    out[4] = (q1 >> 16) & 0xFFFFFU;
    out[5] = (q1 >> 36) & 0xFFFFFU;
    out[6] = ((q1 >> 56) | ((uint64_t)q2 << 8)) & 0xFFFFFU;
    out[7] = (q2 >> 12) & 0xFFFFFU;
}

static void
bp_pack_block(const uint64_t *vals, size_t count, uint8_t w, uint8_t *dst)
{
    if (w == 0 || count == 0) {
        return;
    }
    if (w == 8) {
        for (size_t i = 0; i < count; i++) dst[i] = (uint8_t)vals[i];
        return;
    }
    if (w == 16) {
        uint16_t *d = (uint16_t *)dst;
        for (size_t i = 0; i < count; i++) d[i] = (uint16_t)vals[i];
        return;
    }
    if (w == 32) {
        uint32_t *d = (uint32_t *)dst;
        for (size_t i = 0; i < count; i++) d[i] = (uint32_t)vals[i];
        return;
    }
    if (w == 64) {
        memcpy(dst, vals, count * 8);
        return;
    }
    size_t nbytes = bp_block_bytes(count, w);
    memset(dst, 0, nbytes);
    uint64_t *words = (uint64_t *)dst;
    uint64_t mask = bp_mask_for_width(w);
    size_t bit_pos = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t v = vals[i] & mask;
        size_t widx = bit_pos >> 6;
        size_t boff = bit_pos & 63;
        words[widx] |= (v << boff);
        if (boff + w > 64) {
            words[widx + 1] |= (v >> (64 - boff));
        }
        bit_pos += w;
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void
bp_unpack_for_u8_avx2(const uint8_t *src, size_t count, int64_t base, int64_t *out)
{
    __m256i vb = _mm256_set1_epi64x(base);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m128i raw = _mm_loadl_epi64((const __m128i *)(src + i));
        __m256i lo = _mm256_cvtepu8_epi64(raw);
        __m256i hi = _mm256_cvtepu8_epi64(_mm_srli_si128(raw, 4));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_add_epi64(vb, lo));
        _mm256_storeu_si256((__m256i *)(out + i + 4), _mm256_add_epi64(vb, hi));
    }
    uint64_t ubase = (uint64_t)base;
    for (; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)src[i]);
}

__attribute__((target("avx2")))
static void
bp_unpack_for_u16_avx2(const uint16_t *src, size_t count, int64_t base, int64_t *out)
{
    __m256i vb = _mm256_set1_epi64x(base);
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m128i raw = _mm_loadu_si128((const __m128i *)(src + i));
        __m256i lo = _mm256_cvtepu16_epi64(raw);
        __m256i hi = _mm256_cvtepu16_epi64(_mm_srli_si128(raw, 8));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_add_epi64(vb, lo));
        _mm256_storeu_si256((__m256i *)(out + i + 4), _mm256_add_epi64(vb, hi));
    }
    uint64_t ubase = (uint64_t)base;
    for (; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)src[i]);
}
#endif

static inline void
bp_unpack_for_block(const uint8_t *src, size_t count, int64_t base, uint8_t w, int64_t *out)
{
    uint64_t ubase = (uint64_t)base;
    if (w == 0) {
#if defined(__aarch64__)
        int64x2_t vb = vdupq_n_s64(base);
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            vst1q_s64(out + i, vb);
            vst1q_s64(out + i + 2, vb);
        }
        for (; i < count; i++) out[i] = base;
#else
        for (size_t i = 0; i < count; i++) out[i] = base;
#endif
        return;
    }
    if (w == 8) {
#if defined(__aarch64__)
        int64x2_t vb = vdupq_n_s64(base);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            uint8x8_t b8 = vld1_u8(src + i);
            uint16x8_t b16 = vmovl_u8(b8);
            uint32x4_t lo32 = vmovl_u16(vget_low_u16(b16));
            uint32x4_t hi32 = vmovl_u16(vget_high_u16(b16));
            vst1q_s64(out + i, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(lo32)))));
            vst1q_s64(out + i + 2, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(lo32)))));
            vst1q_s64(out + i + 4, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(hi32)))));
            vst1q_s64(out + i + 6, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(hi32)))));
        }
        for (; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)src[i]);
#elif defined(__x86_64__)
        if (bp_has_avx2()) { bp_unpack_for_u8_avx2(src, count, base, out); return; }
        for (size_t i = 0; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)src[i]);
#else
        for (size_t i = 0; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)src[i]);
#endif
        return;
    }
    if (w == 12) {
        size_t i = 0;
        const uint8_t *p = src;
        uint64_t tmp[8];
        for (; i + 8 <= count; i += 8, p += 12) {
            bp_unpack8_w12(p, tmp);
            for (int k = 0; k < 8; k++) out[i + k] = (int64_t)(ubase + tmp[k]);
        }
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 12;
            for (; i < count; i++, bit_pos += 12) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 12 > 64) v |= words[widx + 1] << (64 - boff);
                out[i] = (int64_t)(ubase + (v & 0xFFFU));
            }
        }
        return;
    }
    if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        int64x2_t vb = vdupq_n_s64(base);
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            uint16x4_t v16 = vld1_u16(s + i);
            uint32x4_t v32 = vmovl_u16(v16);
            vst1q_s64(out + i, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(v32)))));
            vst1q_s64(out + i + 2, vaddq_s64(vb, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(v32)))));
        }
        for (; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)s[i]);
#elif defined(__x86_64__)
        if (bp_has_avx2()) { bp_unpack_for_u16_avx2(s, count, base, out); return; }
        for (size_t i = 0; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)s[i]);
#else
        for (size_t i = 0; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)s[i]);
#endif
        return;
    }
    if (w == 20) {
        size_t i = 0;
        const uint8_t *p = src;
        uint64_t tmp[8];
        for (; i + 8 <= count; i += 8, p += 20) {
            bp_unpack8_w20(p, tmp);
            for (int k = 0; k < 8; k++) out[i + k] = (int64_t)(ubase + tmp[k]);
        }
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 20;
            for (; i < count; i++, bit_pos += 20) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 20 > 64) v |= words[widx + 1] << (64 - boff);
                out[i] = (int64_t)(ubase + (v & 0xFFFFFU));
            }
        }
        return;
    }
    if (w == 32) {
        const uint32_t *s = (const uint32_t *)src;
        for (size_t i = 0; i < count; i++) out[i] = (int64_t)(ubase + (uint64_t)s[i]);
        return;
    }
    if (w == 64) {
        memcpy(out, src, count * 8);
        return;
    }
    const uint64_t *words = (const uint64_t *)src;
    uint64_t mask = bp_mask_for_width(w);
    size_t bit_pos = 0;
    for (size_t i = 0; i < count; i++) {
        size_t widx = bit_pos >> 6;
        size_t boff = bit_pos & 63;
        uint64_t v = (words[widx] >> boff);
        if (boff + w > 64) v |= (words[widx + 1] << (64 - boff));
        out[i] = (int64_t)(ubase + (v & mask));
        bit_pos += w;
    }
}

static inline void
bp_unpack_block_values(const uint8_t *src, size_t count, int64_t base, uint8_t w, uint8_t mode, int64_t *out)
{
    if (mode == BP_MODE_FOR) {
        bp_unpack_for_block(src, count, base, w, out);
        return;
    }
    out[0] = base;
    if (count <= 1) {
        return;
    }
    int64_t deltas[BP_BLOCK_SIZE];
    bp_unpack_for_block(src, count - 1, 0, w, deltas);
    uint64_t cur = (uint64_t)base;
    for (size_t i = 1; i < count; i++) {
        cur += (uint64_t)deltas[i - 1];
        out[i] = (int64_t)cur;
    }
}

uint8_t
bp_prefix_probe_width_i64(const int64_t *src, size_t n, int *out_mode)
{
    if (n == 0) {
        if (out_mode) *out_mode = BP_MODE_FOR;
        return 0;
    }
    size_t pn = n < BP_BLOCK_SIZE ? n : BP_BLOCK_SIZE;
    int64_t mn = src[0], mx = src[0];
    int non_dec = 1;
    uint64_t max_delta = 0;
    for (size_t i = 1; i < pn; i++) {
        if (src[i] < mn) mn = src[i];
        if (src[i] > mx) mx = src[i];
        if (src[i] < src[i - 1]) {
            non_dec = 0;
        } else {
            uint64_t d = (uint64_t)src[i] - (uint64_t)src[i - 1];
            if (d > max_delta) max_delta = d;
        }
    }
    uint64_t span = (uint64_t)mx - (uint64_t)mn;
    uint8_t for_w = bp_bits_needed(span);
    uint8_t delta_w = non_dec ? bp_bits_needed(max_delta) : 64;
    if (non_dec && delta_w < for_w) {
        if (out_mode) *out_mode = BP_MODE_DELTA;
        return delta_w;
    }
    if (out_mode) *out_mode = BP_MODE_FOR;
    return for_w;
}

int
bp_encode_i64(const int64_t *src, size_t n, int forced_mode,
              int64_t *bases, uint8_t *bit_widths, uint8_t *modes,
              uint64_t *offsets, uint8_t **out_payload, int *out_sorted)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    offsets[0] = 0;
    int sorted = 1;
    for (size_t i = 1; i < n; i++) {
        if (src[i] < src[i - 1]) {
            sorted = 0;
            break;
        }
    }
    *out_sorted = sorted;
    if (nblocks == 0) {
        *out_payload = NULL;
        return 0;
    }
    uint64_t tmp_vals[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        const int64_t *blk = src + start;
        int64_t mn = blk[0], mx = blk[0];
        int blk_non_dec = 1;
        uint64_t max_delta = 0;
        for (size_t i = 1; i < count; i++) {
            if (blk[i] < mn) mn = blk[i];
            if (blk[i] > mx) mx = blk[i];
            if (blk[i] < blk[i - 1]) {
                blk_non_dec = 0;
            } else {
                uint64_t d = (uint64_t)blk[i] - (uint64_t)blk[i - 1];
                if (d > max_delta) max_delta = d;
            }
        }
        uint64_t span = (uint64_t)mx - (uint64_t)mn;
        uint8_t for_w = bp_bits_needed(span);
        uint8_t delta_w = (blk_non_dec && count > 1) ? bp_bits_needed(max_delta) : (count == 1 ? 0 : 64);
        int use_delta = 0;
        if (forced_mode == BP_MODE_DELTA && blk_non_dec) {
            use_delta = 1;
        } else if (forced_mode < 0 && blk_non_dec && delta_w < for_w) {
            use_delta = 1;
        }
        if (use_delta) {
            modes[b] = BP_MODE_DELTA;
            bases[b] = blk[0];
            bit_widths[b] = delta_w;
            offsets[b + 1] = offsets[b] + bp_block_bytes(count > 0 ? count - 1 : 0, delta_w);
        } else {
            modes[b] = BP_MODE_FOR;
            bases[b] = mn;
            bit_widths[b] = for_w;
            offsets[b + 1] = offsets[b] + bp_block_bytes(count, for_w);
        }
    }
    uint64_t total_bytes = offsets[nblocks];
    uint8_t *payload = NULL;
    if (total_bytes > 0) {
        size_t alloc_bytes = (size_t)((total_bytes + 63) & ~(uint64_t)63);
        if (posix_memalign((void **)&payload, 64, alloc_bytes) != 0) {
            return -1;
        }
        memset(payload, 0, alloc_bytes);
    }
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        const int64_t *blk = src + start;
        uint8_t w = bit_widths[b];
        if (w == 0) {
            continue;
        }
        uint8_t *dst = payload + offsets[b];
        if (modes[b] == BP_MODE_DELTA) {
            for (size_t i = 1; i < count; i++) {
                tmp_vals[i - 1] = (uint64_t)blk[i] - (uint64_t)blk[i - 1];
            }
            bp_pack_block(tmp_vals, count > 0 ? count - 1 : 0, w, dst);
        } else if (w == 64) {
            memcpy(dst, blk, count * 8);
        } else {
            uint64_t ubase = (uint64_t)bases[b];
            for (size_t i = 0; i < count; i++) {
                tmp_vals[i] = (uint64_t)blk[i] - ubase;
            }
            bp_pack_block(tmp_vals, count, w, dst);
        }
    }
    *out_payload = payload;
    return 0;
}

void
bp_decode_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
              const uint8_t *modes, const uint64_t *offsets, size_t n, int64_t *out)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b],
                               bit_widths[b], modes[b], out + start);
    }
}

/* Fused FOR sum for a block: `count * base + sum(offsets)` in 64-bit accumulators. */
#if defined(__aarch64__)
/* Decode 32 packed 12-bit values (48 bytes) via NEON vld3q_u8 into four uint16x8_t vectors
 * in natural order (e0..e7, e8..e15, e16..e23, e24..e31). */
static inline void
bp_neon_load32_w12(const uint8_t *p, uint16x8_t *e0, uint16x8_t *e1, uint16x8_t *e2, uint16x8_t *e3)
{
    uint8x16x3_t t = vld3q_u8(p);
    uint8x16_t b0 = t.val[0];
    uint8x16_t b1 = t.val[1];
    uint8x16_t b2 = t.val[2];
    uint8x16_t m0f = vdupq_n_u8(0x0F);

    /* Low 8 pairs (indices 0..15). */
    uint16x8_t ev_lo = vorrq_u16(vmovl_u8(vget_low_u8(b0)),
                                 vshlq_n_u16(vmovl_u8(vand_u8(vget_low_u8(b1), vget_low_u8(m0f))), 8));
    uint16x8_t od_lo = vorrq_u16(vmovl_u8(vshr_n_u8(vget_low_u8(b1), 4)),
                                 vshlq_n_u16(vmovl_u8(vget_low_u8(b2)), 4));
    /* High 8 pairs (indices 16..31). */
    uint16x8_t ev_hi = vorrq_u16(vmovl_u8(vget_high_u8(b0)),
                                 vshlq_n_u16(vmovl_u8(vand_u8(vget_high_u8(b1), vget_low_u8(m0f))), 8));
    uint16x8_t od_hi = vorrq_u16(vmovl_u8(vshr_n_u8(vget_high_u8(b1), 4)),
                                 vshlq_n_u16(vmovl_u8(vget_high_u8(b2)), 4));

    uint16x8x2_t z_lo = vzipq_u16(ev_lo, od_lo);
    uint16x8x2_t z_hi = vzipq_u16(ev_hi, od_hi);
    *e0 = z_lo.val[0];
    *e1 = z_lo.val[1];
    *e2 = z_hi.val[0];
    *e3 = z_hi.val[1];
}

/* Decode 32 packed 12-bit values (48 bytes) into unordered ev/od vectors for order-independent reductions. */
static inline void
bp_neon_load32_w12_raw(const uint8_t *p, uint16x8_t *ev0, uint16x8_t *od0, uint16x8_t *ev1, uint16x8_t *od1)
{
    uint8x16x3_t t = vld3q_u8(p);
    uint8x8_t m0f = vdup_n_u8(0x0F);
    *ev0 = vorrq_u16(vmovl_u8(vget_low_u8(t.val[0])),
                     vshlq_n_u16(vmovl_u8(vand_u8(vget_low_u8(t.val[1]), m0f)), 8));
    *od0 = vorrq_u16(vmovl_u8(vshr_n_u8(vget_low_u8(t.val[1]), 4)),
                     vshlq_n_u16(vmovl_u8(vget_low_u8(t.val[2])), 4));
    *ev1 = vorrq_u16(vmovl_u8(vget_high_u8(t.val[0])),
                     vshlq_n_u16(vmovl_u8(vand_u8(vget_high_u8(t.val[1]), m0f)), 8));
    *od1 = vorrq_u16(vmovl_u8(vshr_n_u8(vget_high_u8(t.val[1]), 4)),
                     vshlq_n_u16(vmovl_u8(vget_high_u8(t.val[2])), 4));
}

/* Decode 4 packed 20-bit values (10 bytes used; caller ensures >= 16 readable bytes at `p`). */
static inline uint32x4_t
bp_neon_load4_w20(const uint8_t *p)
{
    static const uint8_t tbl_idx[16] = { 0,1,2,255, 2,3,4,255, 5,6,7,255, 7,8,9,255 };
    static const int32_t shifts[4]   = { 0, -4, 0, -4 };
    uint8x16_t raw = vqtbl1q_u8(vld1q_u8(p), vld1q_u8(tbl_idx));
    uint32x4_t sh = vshlq_u32(vreinterpretq_u32_u8(raw), vld1q_s32(shifts));
    return vandq_u32(sh, vdupq_n_u32(0xFFFFFU));
}
#endif

#if defined(__x86_64__)
__attribute__((target("avx2")))
static uint64_t
bp_sum_for_w12_avx2(const uint8_t *src, size_t count, int64_t base)
{
    const __m128i idx = _mm_setr_epi8(
        0,1, 1,2, 3,4, 4,5, 6,7, 7,8, 9,10, 10,11);
    const __m128i mask = _mm_set1_epi16(0x0FFF);
    const __m128i m_even = _mm_set1_epi32(0x0000FFFF);
    __m128i acc = _mm_setzero_si128();
    size_t i = 0;
    const uint8_t *p = src;
    /* 12 bytes per 8 elems; read 16 bytes so guard with `i + 12 <= count` (18 bytes). */
    for (; i + 12 <= count; i += 8, p += 12) {
        __m128i sh = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), idx);
        __m128i ev = _mm_and_si128(sh, mask);
        __m128i od = _mm_srli_epi16(sh, 4);
        __m128i ev_only = _mm_and_si128(ev, m_even);
        __m128i od_only = _mm_srli_epi32(od, 16);
        acc = _mm_add_epi32(acc, _mm_add_epi32(ev_only, od_only));
    }
    uint32_t tmp[4];
    _mm_storeu_si128((__m128i *)tmp, acc);
    uint64_t off_sum = (uint64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3];
    if (i < count) {
        const uint64_t *words = (const uint64_t *)src;
        size_t bit_pos = i * 12;
        for (; i < count; i++, bit_pos += 12) {
            size_t widx = bit_pos >> 6, boff = bit_pos & 63;
            uint64_t v = words[widx] >> boff;
            if (boff + 12 > 64) v |= words[widx + 1] << (64 - boff);
            off_sum += (v & 0xFFFU);
        }
    }
    return (uint64_t)count * (uint64_t)base + off_sum;
}

__attribute__((target("avx2")))
static uint64_t
bp_sum_for_w20_avx2(const uint8_t *src, size_t count, int64_t base)
{
    const __m128i idx = _mm_setr_epi8(
        0,1,2,-1, 2,3,4,-1, 5,6,7,-1, 7,8,9,-1);
    const __m128i mask = _mm_set1_epi32(0xFFFFF);
    __m128i acc0 = _mm_setzero_si128(), acc1 = _mm_setzero_si128();
    size_t i = 0;
    const uint8_t *p = src;
    /* 10 bytes per 4 elems; read 16 bytes so guard with `i + 8 <= count` (20 bytes). */
    for (; i + 8 <= count; i += 4, p += 10) {
        __m128i raw = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), idx);
        __m128i s0 = _mm_and_si128(raw, mask);
        __m128i s4 = _mm_and_si128(_mm_srli_epi32(raw, 4), mask);
        __m128i v = _mm_blend_epi32(s0, s4, 0x0A);
        acc0 = _mm_add_epi32(acc0, v);
    }
    __m128i sum = _mm_add_epi32(acc0, acc1);
    uint32_t tmp[4];
    _mm_storeu_si128((__m128i *)tmp, sum);
    uint64_t off_sum = (uint64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3];
    if (i < count) {
        const uint64_t *words = (const uint64_t *)src;
        size_t bit_pos = i * 20;
        for (; i < count; i++, bit_pos += 20) {
            size_t widx = bit_pos >> 6, boff = bit_pos & 63;
            uint64_t v = words[widx] >> boff;
            if (boff + 20 > 64) v |= words[widx + 1] << (64 - boff);
            off_sum += (v & 0xFFFFFU);
        }
    }
    return (uint64_t)count * (uint64_t)base + off_sum;
}
#endif

static inline uint64_t
bp_sum_for_block(const uint8_t *src, size_t count, int64_t base, uint8_t w)
{
    if (w == 0) {
        return (uint64_t)count * (uint64_t)base;
    }
    if (w == 64) {
        const uint64_t *s = (const uint64_t *)src;
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            a0 += s[i]; a1 += s[i + 1]; a2 += s[i + 2]; a3 += s[i + 3];
        }
        uint64_t tot = a0 + a1 + a2 + a3;
        for (; i < count; i++) tot += s[i];
        return tot;
    }
    uint64_t off_sum = 0;
    if (w == 8) {
#if defined(__aarch64__)
        uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
        size_t i = 0;
        /* Max 1024 * 255 = 261,120 << UINT32_MAX: accumulate in u32 without overflow. */
        for (; i + 32 <= count; i += 32) {
            acc0 = vpadalq_u16(acc0, vpaddlq_u8(vld1q_u8(src + i)));
            acc1 = vpadalq_u16(acc1, vpaddlq_u8(vld1q_u8(src + i + 16)));
        }
        uint32x4_t acc = vaddq_u32(acc0, acc1);
        for (; i + 16 <= count; i += 16) {
            acc = vpadalq_u16(acc, vpaddlq_u8(vld1q_u8(src + i)));
        }
        off_sum = (uint64_t)vaddvq_u32(acc);
        for (; i < count; i++) off_sum += src[i];
#else
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            a0 += src[i]; a1 += src[i + 1]; a2 += src[i + 2]; a3 += src[i + 3];
        }
        off_sum = a0 + a1 + a2 + a3;
        for (; i < count; i++) off_sum += src[i];
#endif
    } else if (w == 12) {
        size_t i = 0;
        const uint8_t *p = src;
#if defined(__aarch64__)
        uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
        for (; i + 32 <= count; i += 32, p += 48) {
            uint16x8_t ev0, od0, ev1, od1;
            bp_neon_load32_w12_raw(p, &ev0, &od0, &ev1, &od1);
            acc0 = vpadalq_u16(acc0, ev0);
            acc1 = vpadalq_u16(acc1, od0);
            acc0 = vpadalq_u16(acc0, ev1);
            acc1 = vpadalq_u16(acc1, od1);
        }
        off_sum = (uint64_t)vaddvq_u32(vaddq_u32(acc0, acc1));
#endif
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (; i + 8 <= count; i += 8, p += 12) {
            uint64_t lo = bp_load_u64(p);
            uint32_t hi = bp_load_u32(p + 8);
            a0 += (lo & 0xFFFU) + ((lo >> 12) & 0xFFFU);
            a1 += ((lo >> 24) & 0xFFFU) + ((lo >> 36) & 0xFFFU);
            a2 += ((lo >> 48) & 0xFFFU) + (((lo >> 60) | ((uint64_t)hi << 4)) & 0xFFFU);
            a3 += ((hi >> 8) & 0xFFFU) + ((hi >> 20) & 0xFFFU);
        }
        off_sum += (a0 + a1) + (a2 + a3);
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 12;
            for (; i < count; i++, bit_pos += 12) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 12 > 64) v |= words[widx + 1] << (64 - boff);
                off_sum += (v & 0xFFFU);
            }
        }
    } else if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
        uint32x4_t acc2 = vdupq_n_u32(0), acc3 = vdupq_n_u32(0);
        size_t i = 0;
        /* Max 1024 * 65535 = 67M << UINT32_MAX: accumulate directly in u32. */
        for (; i + 32 <= count; i += 32) {
            acc0 = vpadalq_u16(acc0, vld1q_u16(s + i));
            acc1 = vpadalq_u16(acc1, vld1q_u16(s + i + 8));
            acc2 = vpadalq_u16(acc2, vld1q_u16(s + i + 16));
            acc3 = vpadalq_u16(acc3, vld1q_u16(s + i + 24));
        }
        uint32x4_t acc = vaddq_u32(vaddq_u32(acc0, acc1), vaddq_u32(acc2, acc3));
        for (; i + 8 <= count; i += 8) {
            acc = vpadalq_u16(acc, vld1q_u16(s + i));
        }
        off_sum = (uint64_t)vaddvq_u32(acc);
        for (; i < count; i++) off_sum += s[i];
#else
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            a0 += s[i]; a1 += s[i + 1]; a2 += s[i + 2]; a3 += s[i + 3];
        }
        off_sum = a0 + a1 + a2 + a3;
        for (; i < count; i++) off_sum += s[i];
#endif
    } else if (w == 20) {
        size_t i = 0;
        const uint8_t *p = src;
#if defined(__aarch64__)
        uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
        /* 4 elems = 10 bytes; load4 reads 16 bytes -> guard `i + 8 <= count` (20 bytes). */
        for (; i + 12 <= count; i += 8, p += 20) {
            acc0 = vaddq_u32(acc0, bp_neon_load4_w20(p));
            acc1 = vaddq_u32(acc1, bp_neon_load4_w20(p + 10));
        }
        off_sum = (uint64_t)vaddvq_u32(vaddq_u32(acc0, acc1));
#endif
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (; i + 8 <= count; i += 8, p += 20) {
            uint64_t q0 = bp_load_u64(p);
            uint64_t q1 = bp_load_u64(p + 8);
            uint32_t q2 = bp_load_u32(p + 16);
            a0 += (q0 & 0xFFFFFU) + ((q0 >> 20) & 0xFFFFFU);
            a1 += ((q0 >> 40) & 0xFFFFFU) + (((q0 >> 60) | (q1 << 4)) & 0xFFFFFU);
            a2 += ((q1 >> 16) & 0xFFFFFU) + ((q1 >> 36) & 0xFFFFFU);
            a3 += (((q1 >> 56) | ((uint64_t)q2 << 8)) & 0xFFFFFU) + ((q2 >> 12) & 0xFFFFFU);
        }
        off_sum += (a0 + a1) + (a2 + a3);
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 20;
            for (; i < count; i++, bit_pos += 20) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 20 > 64) v |= words[widx + 1] << (64 - boff);
                off_sum += (v & 0xFFFFFU);
            }
        }
    } else if (w == 32) {
        const uint32_t *s = (const uint32_t *)src;
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            a0 += s[i]; a1 += s[i + 1]; a2 += s[i + 2]; a3 += s[i + 3];
        }
        off_sum = a0 + a1 + a2 + a3;
        for (; i < count; i++) off_sum += s[i];
    } else {
        const uint64_t *words = (const uint64_t *)src;
        uint64_t mask = bp_mask_for_width(w);
        size_t bit_pos = 0;
        for (size_t i = 0; i < count; i++) {
            size_t widx = bit_pos >> 6;
            size_t boff = bit_pos & 63;
            uint64_t v = words[widx] >> boff;
            if (boff + w > 64) v |= words[widx + 1] << (64 - boff);
            off_sum += (v & mask);
            bit_pos += w;
        }
    }
    return (uint64_t)count * (uint64_t)base + off_sum;
}

/* Fused exact wrapping DELTA sum: count * base + sum_{j=0}^{m-1} (m - j) * delta[j] (m = count - 1). */
static inline uint64_t
bp_sum_delta_block(const uint8_t *src, size_t count, int64_t base, uint8_t w)
{
    uint64_t total = (uint64_t)count * (uint64_t)base;
    if (count <= 1 || w == 0) {
        return total;
    }
    size_t m = count - 1;
    uint64_t wsum = 0;
    if (w == 8) {
#if defined(__aarch64__)
        uint64x2_t acc = vdupq_n_u64(0);
        size_t j = 0;
        for (; j + 8 <= m; j += 8) {
            uint64_t w0 = (uint64_t)(m - j);
            uint8x8_t d8 = vld1_u8(src + j);
            uint16x8_t d16 = vmovl_u8(d8);
            uint32x4_t lo = vmovl_u16(vget_low_u16(d16));
            uint32x4_t hi = vmovl_u16(vget_high_u16(d16));
            uint32x4_t k0 = { (uint32_t)w0, (uint32_t)(w0 - 1), (uint32_t)(w0 - 2), (uint32_t)(w0 - 3) };
            uint32x4_t k1 = { (uint32_t)(w0 - 4), (uint32_t)(w0 - 5), (uint32_t)(w0 - 6), (uint32_t)(w0 - 7) };
            uint32x4_t p0 = vmulq_u32(lo, k0);
            uint32x4_t p1 = vmulq_u32(hi, k1);
            acc = vpadalq_u32(acc, vaddq_u32(p0, p1));
        }
        wsum = vaddvq_u64(acc);
        for (; j < m; j++) wsum += (uint64_t)(m - j) * (uint64_t)src[j];
#else
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t j = 0;
        for (; j + 4 <= m; j += 4) {
            uint64_t k = (uint64_t)(m - j);
            a0 += k * (uint64_t)src[j];
            a1 += (k - 1) * (uint64_t)src[j + 1];
            a2 += (k - 2) * (uint64_t)src[j + 2];
            a3 += (k - 3) * (uint64_t)src[j + 3];
        }
        wsum = (a0 + a1) + (a2 + a3);
        for (; j < m; j++) wsum += (uint64_t)(m - j) * (uint64_t)src[j];
#endif
    } else if (w == 12) {
        size_t j = 0;
        const uint8_t *p = src;
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (; j + 8 <= m; j += 8, p += 12) {
            uint64_t k = (uint64_t)(m - j);
            uint64_t tmp[8];
            bp_unpack8_w12(p, tmp);
            a0 += k * tmp[0] + (k - 1) * tmp[1];
            a1 += (k - 2) * tmp[2] + (k - 3) * tmp[3];
            a2 += (k - 4) * tmp[4] + (k - 5) * tmp[5];
            a3 += (k - 6) * tmp[6] + (k - 7) * tmp[7];
        }
        wsum = (a0 + a1) + (a2 + a3);
        if (j < m) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = j * 12;
            for (; j < m; j++, bit_pos += 12) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 12 > 64) v |= words[widx + 1] << (64 - boff);
                wsum += (uint64_t)(m - j) * (v & 0xFFFU);
            }
        }
    } else if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        uint64x2_t acc = vdupq_n_u64(0);
        size_t j = 0;
        for (; j + 8 <= m; j += 8) {
            uint64_t w0 = (uint64_t)(m - j);
            uint16x8_t d16 = vld1q_u16(s + j);
            uint32x4_t lo = vmovl_u16(vget_low_u16(d16));
            uint32x4_t hi = vmovl_u16(vget_high_u16(d16));
            uint32x4_t k0 = { (uint32_t)w0, (uint32_t)(w0 - 1), (uint32_t)(w0 - 2), (uint32_t)(w0 - 3) };
            uint32x4_t k1 = { (uint32_t)(w0 - 4), (uint32_t)(w0 - 5), (uint32_t)(w0 - 6), (uint32_t)(w0 - 7) };
            acc = vpadalq_u32(acc, vaddq_u32(vmulq_u32(lo, k0), vmulq_u32(hi, k1)));
        }
        wsum = vaddvq_u64(acc);
        for (; j < m; j++) wsum += (uint64_t)(m - j) * (uint64_t)s[j];
#else
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t j = 0;
        for (; j + 4 <= m; j += 4) {
            uint64_t k = (uint64_t)(m - j);
            a0 += k * (uint64_t)s[j];
            a1 += (k - 1) * (uint64_t)s[j + 1];
            a2 += (k - 2) * (uint64_t)s[j + 2];
            a3 += (k - 3) * (uint64_t)s[j + 3];
        }
        wsum = (a0 + a1) + (a2 + a3);
        for (; j < m; j++) wsum += (uint64_t)(m - j) * (uint64_t)s[j];
#endif
    } else if (w == 20) {
        size_t j = 0;
        const uint8_t *p = src;
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (; j + 8 <= m; j += 8, p += 20) {
            uint64_t k = (uint64_t)(m - j);
            uint64_t tmp[8];
            bp_unpack8_w20(p, tmp);
            a0 += k * tmp[0] + (k - 1) * tmp[1];
            a1 += (k - 2) * tmp[2] + (k - 3) * tmp[3];
            a2 += (k - 4) * tmp[4] + (k - 5) * tmp[5];
            a3 += (k - 6) * tmp[6] + (k - 7) * tmp[7];
        }
        wsum = (a0 + a1) + (a2 + a3);
        if (j < m) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = j * 20;
            for (; j < m; j++, bit_pos += 20) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 20 > 64) v |= words[widx + 1] << (64 - boff);
                wsum += (uint64_t)(m - j) * (v & 0xFFFFFU);
            }
        }
    } else {
        int64_t buf[BP_BLOCK_SIZE];
        bp_unpack_block_values(src, count, base, w, BP_MODE_DELTA, buf);
        uint64_t bsum = 0;
        for (size_t i = 0; i < count; i++) bsum += (uint64_t)buf[i];
        return bsum;
    }
    return total + wsum;
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static uint64_t
bp_sum_for_u8_avx2(const uint8_t *src, size_t count, int64_t base)
{
    __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    size_t i = 0;
    for (; i + 32 <= count; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, acc);
    uint64_t off_sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < count; i++) off_sum += src[i];
    return (uint64_t)count * (uint64_t)base + off_sum;
}

__attribute__((target("avx2")))
static uint64_t
bp_sum_for_u16_avx2(const uint16_t *src, size_t count, int64_t base)
{
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));
        __m256i hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1));
        acc0 = _mm256_add_epi32(acc0, lo);
        acc1 = _mm256_add_epi32(acc1, hi);
    }
    __m256i s = _mm256_add_epi32(acc0, acc1);
    uint32_t tmp[8];
    _mm256_storeu_si256((__m256i *)tmp, s);
    uint64_t off_sum = (uint64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < count; i++) off_sum += src[i];
    return (uint64_t)count * (uint64_t)base + off_sum;
}
#endif

int64_t
bp_sum_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
           const uint8_t *modes, const uint64_t *offsets, size_t n)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    uint64_t total = 0;
#if defined(__x86_64__)
    int use_avx2 = bp_has_avx2();
#endif
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        const uint8_t *src = payload ? payload + offsets[b] : NULL;
        uint8_t w = bit_widths[b];
        if (modes[b] == BP_MODE_FOR) {
#if defined(__x86_64__)
            if (use_avx2 && w == 8) { total += bp_sum_for_u8_avx2(src, count, bases[b]); continue; }
            if (use_avx2 && w == 12) { total += bp_sum_for_w12_avx2(src, count, bases[b]); continue; }
            if (use_avx2 && w == 16) { total += bp_sum_for_u16_avx2((const uint16_t *)src, count, bases[b]); continue; }
            if (use_avx2 && w == 20) { total += bp_sum_for_w20_avx2(src, count, bases[b]); continue; }
#endif
            total += bp_sum_for_block(src, count, bases[b], w);
        } else {
            total += bp_sum_delta_block(src, count, bases[b], w);
        }
    }
    return (int64_t)total;
}

/* Direct FOR block max offset without unpacking to int64[1024]. */
static inline uint64_t
bp_max_for_offset(const uint8_t *src, size_t count, uint8_t w)
{
    if (w == 0) return 0;
    if (w == 8) {
#if defined(__aarch64__)
        uint8x16_t mx = vdupq_n_u8(0);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) mx = vmaxq_u8(mx, vld1q_u8(src + i));
        uint64_t best = vmaxvq_u8(mx);
        for (; i < count; i++) if (src[i] > best) best = src[i];
        return best;
#else
        uint8_t best = 0;
        for (size_t i = 0; i < count; i++) if (src[i] > best) best = src[i];
        return best;
#endif
    }
    if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        uint16x8_t mx = vdupq_n_u16(0);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) mx = vmaxq_u16(mx, vld1q_u16(s + i));
        uint64_t best = vmaxvq_u16(mx);
        for (; i < count; i++) if (s[i] > best) best = s[i];
        return best;
#else
        uint16_t best = 0;
        for (size_t i = 0; i < count; i++) if (s[i] > best) best = s[i];
        return best;
#endif
    }
    if (w == 12) {
        uint64_t best = 0;
        size_t i = 0;
        const uint8_t *p = src;
#if defined(__aarch64__)
        uint16x8_t mx = vdupq_n_u16(0);
        for (; i + 32 <= count; i += 32, p += 48) {
            uint16x8_t ev0, od0, ev1, od1;
            bp_neon_load32_w12_raw(p, &ev0, &od0, &ev1, &od1);
            mx = vmaxq_u16(mx, vmaxq_u16(vmaxq_u16(ev0, od0), vmaxq_u16(ev1, od1)));
        }
        best = vmaxvq_u16(mx);
#endif
        uint64_t tmp[8];
        for (; i + 8 <= count; i += 8, p += 12) {
            bp_unpack8_w12(p, tmp);
            for (int k = 0; k < 8; k++) if (tmp[k] > best) best = tmp[k];
        }
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 12;
            for (; i < count; i++, bit_pos += 12) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 12 > 64) v |= words[widx + 1] << (64 - boff);
                v &= 0xFFFU;
                if (v > best) best = v;
            }
        }
        return best;
    }
    if (w == 20) {
        uint64_t best = 0;
        size_t i = 0;
        const uint8_t *p = src;
#if defined(__aarch64__)
        uint32x4_t mx = vdupq_n_u32(0);
        for (; i + 12 <= count; i += 8, p += 20) {
            mx = vmaxq_u32(mx, vmaxq_u32(bp_neon_load4_w20(p), bp_neon_load4_w20(p + 10)));
        }
        best = vmaxvq_u32(mx);
#endif
        uint64_t tmp[8];
        for (; i + 8 <= count; i += 8, p += 20) {
            bp_unpack8_w20(p, tmp);
            for (int k = 0; k < 8; k++) if (tmp[k] > best) best = tmp[k];
        }
        if (i < count) {
            const uint64_t *words = (const uint64_t *)src;
            size_t bit_pos = i * 20;
            for (; i < count; i++, bit_pos += 20) {
                size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                uint64_t v = words[widx] >> boff;
                if (boff + 20 > 64) v |= words[widx + 1] << (64 - boff);
                v &= 0xFFFFFU;
                if (v > best) best = v;
            }
        }
        return best;
    }
    return bp_mask_for_width(w);
}

int64_t
bp_argmin_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
              const uint8_t *modes, const uint64_t *offsets, size_t n)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t best_val = INT64_MAX;
    int64_t best_idx = 0;
    int have = 0;
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        if (modes[b] == BP_MODE_FOR) {
            if (have && bases[b] >= best_val) continue;
            if (bit_widths[b] == 0) {
                if (!have || bases[b] < best_val) { best_val = bases[b]; best_idx = (int64_t)start; have = 1; }
                continue;
            }
        }
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b],
                               bit_widths[b], modes[b], buf);
        for (size_t i = 0; i < count; i++) {
            if (!have || buf[i] < best_val) { best_val = buf[i]; best_idx = (int64_t)(start + i); have = 1; }
        }
    }
    return best_idx;
}

int64_t
bp_argmax_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
              const uint8_t *modes, const uint64_t *offsets, size_t n)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t best_val = INT64_MIN;
    int64_t best_idx = 0;
    int have = 0;
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        uint8_t w = bit_widths[b];
        const uint8_t *src = payload ? payload + offsets[b] : NULL;
        if (modes[b] == BP_MODE_FOR) {
            if (w == 0) {
                if (!have || bases[b] > best_val) { best_val = bases[b]; best_idx = (int64_t)start; have = 1; }
                continue;
            }
            if (have && w < 63) {
                uint64_t max_off = (UINT64_C(1) << w) - 1;
                __int128 hi = (__int128)bases[b] + (__int128)max_off;
                if (hi <= (__int128)best_val) continue;
                if (w == 8 || w == 12 || w == 16 || w == 20) {
                    uint64_t blk_max = bp_max_for_offset(src, count, w);
                    if ((__int128)bases[b] + (__int128)blk_max <= (__int128)best_val) continue;
                }
            }
        }
        bp_unpack_block_values(src, count, bases[b], w, modes[b], buf);
        for (size_t i = 0; i < count; i++) {
            if (!have || buf[i] > best_val) { best_val = buf[i]; best_idx = (int64_t)(start + i); have = 1; }
        }
    }
    return best_idx;
}

static inline int
bp_cmp_u64(uint64_t a, uint64_t b, int cmp_op)
{
    switch (cmp_op) {
    case 0: return a > b;
    case 1: return a >= b;
    case 2: return a < b;
    case 3: return a <= b;
    case 4: return a == b;
    case 5: return a != b;
    default: return 0;
    }
}

static inline int
bp_cmp_val(int64_t a, int64_t b, int cmp_op)
{
    switch (cmp_op) {
    case 0: return a > b;
    case 1: return a >= b;
    case 2: return a < b;
    case 3: return a <= b;
    case 4: return a == b;
    case 5: return a != b;
    default: return 0;
    }
}

#if defined(__aarch64__)
static inline uint64_t
bp_neon_mask16_u8(uint8x16_t pred)
{
    static const uint8_t weights[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    uint8x16_t m = vandq_u8(pred, vld1q_u8(weights));
    uint64_t lo = vaddv_u8(vget_low_u8(m));
    uint64_t hi = vaddv_u8(vget_high_u8(m));
    return lo | (hi << 8);
}

static inline uint64_t
bp_neon_mask8_u16(uint16x8_t pred)
{
    static const uint16_t weights[8] = { 1,2,4,8,16,32,64,128 };
    uint16x8_t m = vandq_u16(pred, vld1q_u16(weights));
    return (uint64_t)vaddvq_u16(m);
}
#endif

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void
bp_cmp_for_u8_avx2(const uint8_t *src, size_t count, int cmp_op, uint8_t thr, uint64_t *words)
{
    __m256i bias = _mm256_set1_epi8((char)0x80);
    __m256i vt = _mm256_xor_si256(_mm256_set1_epi8((char)thr), bias);
    size_t i = 0;
    size_t wi = 0;
    for (; i + 64 <= count; i += 64, wi++) {
        __m256i v0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(src + i)), bias);
        __m256i v1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(src + i + 32)), bias);
        __m256i c0, c1;
        switch (cmp_op) {
        case 0: c0 = _mm256_cmpgt_epi8(v0, vt); c1 = _mm256_cmpgt_epi8(v1, vt); break;
        case 1: c0 = _mm256_xor_si256(_mm256_cmpgt_epi8(vt, v0), _mm256_set1_epi8(-1));
                c1 = _mm256_xor_si256(_mm256_cmpgt_epi8(vt, v1), _mm256_set1_epi8(-1)); break;
        case 2: c0 = _mm256_cmpgt_epi8(vt, v0); c1 = _mm256_cmpgt_epi8(vt, v1); break;
        case 3: c0 = _mm256_xor_si256(_mm256_cmpgt_epi8(v0, vt), _mm256_set1_epi8(-1));
                c1 = _mm256_xor_si256(_mm256_cmpgt_epi8(v1, vt), _mm256_set1_epi8(-1)); break;
        case 4: c0 = _mm256_cmpeq_epi8(v0, vt); c1 = _mm256_cmpeq_epi8(v1, vt); break;
        default: c0 = _mm256_xor_si256(_mm256_cmpeq_epi8(v0, vt), _mm256_set1_epi8(-1));
                 c1 = _mm256_xor_si256(_mm256_cmpeq_epi8(v1, vt), _mm256_set1_epi8(-1)); break;
        }
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(c0);
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(c1);
        words[wi] = (uint64_t)m0 | ((uint64_t)m1 << 32);
    }
    if (i < count) {
        uint64_t bits = 0;
        for (size_t k = i; k < count; k++) {
            if (bp_cmp_u64(src[k], thr, cmp_op)) bits |= (UINT64_C(1) << (k - i));
        }
        words[wi] = bits;
    }
}
__attribute__((target("avx2")))
static void
bp_cmp_for_u16_avx2(const uint16_t *src, size_t count, int cmp_op, uint16_t thr, uint64_t *words)
{
    __m256i bias = _mm256_set1_epi16((short)0x8000);
    __m256i all1 = _mm256_set1_epi16(-1);
    __m256i vt = _mm256_xor_si256(_mm256_set1_epi16((short)thr), bias);
    size_t i = 0;
    size_t wi = 0;
    for (; i + 64 <= count; i += 64, wi++) {
        __m256i p[4];
        for (int q = 0; q < 4; q++) {
            __m256i v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(src + i + q * 16)), bias);
            switch (cmp_op) {
            case 0: p[q] = _mm256_cmpgt_epi16(v, vt); break;
            case 1: p[q] = _mm256_xor_si256(_mm256_cmpgt_epi16(vt, v), all1); break;
            case 2: p[q] = _mm256_cmpgt_epi16(vt, v); break;
            case 3: p[q] = _mm256_xor_si256(_mm256_cmpgt_epi16(v, vt), all1); break;
            case 4: p[q] = _mm256_cmpeq_epi16(v, vt); break;
            default: p[q] = _mm256_xor_si256(_mm256_cmpeq_epi16(v, vt), all1); break;
            }
        }
        /* Pack 4x16 epi16 masks (0xFFFF/0x0000) into 2x32 epi8 masks in element order. */
        __m256i b0 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p[0], p[1]), 0xD8);
        __m256i b1 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p[2], p[3]), 0xD8);
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(b0);
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(b1);
        words[wi] = (uint64_t)m0 | ((uint64_t)m1 << 32);
    }
    if (i < count) {
        uint64_t bits = 0;
        for (size_t k = i; k < count; k++) {
            if (bp_cmp_u64(src[k], thr, cmp_op)) bits |= (UINT64_C(1) << (k - i));
        }
        words[wi] = bits;
    }
}
#endif

static inline void
bp_cmp_for_block_fused(const uint8_t *src, size_t count, uint8_t w, int cmp_op, uint64_t thr, uint64_t *words)
{
    size_t bw_count = (count + 63) >> 6;
    if (w == 8) {
#if defined(__aarch64__)
        uint8x16_t vt = vdupq_n_u8((uint8_t)thr);
        size_t i = 0;
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            if (base_i + 64 <= count) {
                uint64_t out_w = 0;
                for (int q = 0; q < 4; q++) {
                    uint8x16_t v = vld1q_u8(src + base_i + (size_t)q * 16);
                    uint8x16_t p;
                    switch (cmp_op) {
                    case 0: p = vcgtq_u8(v, vt); break;
                    case 1: p = vcgeq_u8(v, vt); break;
                    case 2: p = vcltq_u8(v, vt); break;
                    case 3: p = vcleq_u8(v, vt); break;
                    case 4: p = vceqq_u8(v, vt); break;
                    default: p = vmvnq_u8(vceqq_u8(v, vt)); break;
                    }
                    out_w |= bp_neon_mask16_u8(p) << (q * 16);
                }
                words[wi] = out_w;
            } else {
                uint64_t bits = 0;
                for (i = base_i; i < count; i++) {
                    if (bp_cmp_u64(src[i], thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
                }
                words[wi] = bits;
            }
        }
        return;
#elif defined(__x86_64__)
        if (bp_has_avx2()) { bp_cmp_for_u8_avx2(src, count, cmp_op, (uint8_t)thr, words); return; }
#endif
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64, end_i = (base_i + 64 < count) ? (base_i + 64) : count;
            uint64_t bits = 0;
            for (size_t i = base_i; i < end_i; i++) {
                if (bp_cmp_u64(src[i], thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
            }
            words[wi] = bits;
        }
        return;
    }
    if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        uint16x8_t vt = vdupq_n_u16((uint16_t)thr);
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            if (base_i + 64 <= count) {
                uint64_t out_w = 0;
                for (int q = 0; q < 8; q++) {
                    uint16x8_t v = vld1q_u16(s + base_i + (size_t)q * 8);
                    uint16x8_t p;
                    switch (cmp_op) {
                    case 0: p = vcgtq_u16(v, vt); break;
                    case 1: p = vcgeq_u16(v, vt); break;
                    case 2: p = vcltq_u16(v, vt); break;
                    case 3: p = vcleq_u16(v, vt); break;
                    case 4: p = vceqq_u16(v, vt); break;
                    default: p = vreinterpretq_u16_u8(vmvnq_u8(vreinterpretq_u8_u16(vceqq_u16(v, vt)))); break;
                    }
                    out_w |= bp_neon_mask8_u16(p) << (q * 8);
                }
                words[wi] = out_w;
            } else {
                uint64_t bits = 0;
                for (size_t i = base_i; i < count; i++) {
                    if (bp_cmp_u64(s[i], thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
                }
                words[wi] = bits;
            }
        }
        return;
#else
#if defined(__x86_64__)
        if (bp_has_avx2()) { bp_cmp_for_u16_avx2(s, count, cmp_op, (uint16_t)thr, words); return; }
#endif
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64, end_i = (base_i + 64 < count) ? (base_i + 64) : count;
            uint64_t bits = 0;
            for (size_t i = base_i; i < end_i; i++) {
                if (bp_cmp_u64(s[i], thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
            }
            words[wi] = bits;
        }
        return;
#endif
    }
    if (w == 12) {
#if defined(__aarch64__)
        uint16x8_t vt = vdupq_n_u16((uint16_t)thr);
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            if (base_i + 64 <= count) {
                uint64_t out_w = 0;
                const uint8_t *p = src + (base_i / 2) * 3;
                for (int half = 0; half < 2; half++, p += 48) {
                    uint16x8_t e[4];
                    bp_neon_load32_w12(p, &e[0], &e[1], &e[2], &e[3]);
                    for (int q = 0; q < 4; q++) {
                        uint16x8_t pr;
                        switch (cmp_op) {
                        case 0: pr = vcgtq_u16(e[q], vt); break;
                        case 1: pr = vcgeq_u16(e[q], vt); break;
                        case 2: pr = vcltq_u16(e[q], vt); break;
                        case 3: pr = vcleq_u16(e[q], vt); break;
                        case 4: pr = vceqq_u16(e[q], vt); break;
                        default: pr = vreinterpretq_u16_u8(vmvnq_u8(vreinterpretq_u8_u16(vceqq_u16(e[q], vt)))); break;
                        }
                        out_w |= bp_neon_mask8_u16(pr) << ((half * 4 + q) * 8);
                    }
                }
                words[wi] = out_w;
            } else {
                uint64_t bits = 0;
                const uint64_t *raw_w = (const uint64_t *)src;
                size_t bit_pos = base_i * 12;
                for (size_t i = base_i; i < count; i++, bit_pos += 12) {
                    size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                    uint64_t v = raw_w[widx] >> boff;
                    if (boff + 12 > 64) v |= raw_w[widx + 1] << (64 - boff);
                    if (bp_cmp_u64(v & 0xFFFU, thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
                }
                words[wi] = bits;
            }
        }
        return;
#endif
    }
    if (w == 12 || w == 20) {
        size_t stride_bytes = (w == 12) ? 12 : 20;
        uint64_t mask = (w == 12) ? 0xFFFU : 0xFFFFFU;
        uint64_t tmp[8];
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            uint64_t bits = 0;
            if (base_i + 64 <= count) {
                const uint8_t *p = src + (base_i / 8) * stride_bytes;
                for (int q = 0; q < 8; q++, p += stride_bytes) {
                    if (w == 12) bp_unpack8_w12(p, tmp);
                    else bp_unpack8_w20(p, tmp);
                    uint64_t byte = 0;
                    for (int k = 0; k < 8; k++) {
                        byte |= (uint64_t)(bp_cmp_u64(tmp[k], thr, cmp_op) ? 1 : 0) << k;
                    }
                    bits |= (byte << (q * 8));
                }
            } else {
                const uint64_t *raw_w = (const uint64_t *)src;
                size_t bit_pos = base_i * w;
                for (size_t i = base_i; i < count; i++, bit_pos += w) {
                    size_t widx = bit_pos >> 6, boff = bit_pos & 63;
                    uint64_t v = raw_w[widx] >> boff;
                    if (boff + w > 64) v |= raw_w[widx + 1] << (64 - boff);
                    if (bp_cmp_u64(v & mask, thr, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
                }
            }
            words[wi] = bits;
        }
        return;
    }
}

void
bp_cmp_bitmask_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                   const uint8_t *modes, const uint64_t *offsets, size_t n,
                   int cmp_op, int64_t scalar, uint64_t *words)
{
    size_t nwords = (n + 63) / 64;
    if (nwords > 0) memset(words, 0, nwords * sizeof(uint64_t));
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        uint8_t w = bit_widths[b];
        size_t wstart = start >> 6;
        size_t bw_count = (count + 63) >> 6;
        const uint8_t *src = payload ? payload + offsets[b] : NULL;

        if (modes[b] == BP_MODE_FOR && w < 63) {
            __int128 lo = (__int128)bases[b];
            __int128 hi = lo + (__int128)((UINT64_C(1) << w) - 1);
            __int128 sc = (__int128)scalar;
            int all_zero = 0, all_one = 0;
            switch (cmp_op) {
            case 0: all_zero = (hi <= sc); all_one = (lo > sc); break;
            case 1: all_zero = (hi < sc);  all_one = (lo >= sc); break;
            case 2: all_zero = (lo >= sc); all_one = (hi < sc); break;
            case 3: all_zero = (lo > sc);  all_one = (hi <= sc); break;
            case 4: all_zero = (sc < lo || sc > hi); all_one = (lo == hi && lo == sc); break;
            case 5: all_zero = (lo == hi && lo == sc); all_one = (sc < lo || sc > hi); break;
            }
            if (all_zero) continue;
            if (all_one) {
                for (size_t wi = 0; wi < bw_count; wi++) {
                    size_t rem = count - wi * 64;
                    words[wstart + wi] = (rem >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << rem) - 1);
                }
                continue;
            }
            if (w == 8 || w == 12 || w == 16 || w == 20) {
                uint64_t thr = (uint64_t)(sc - lo);
                bp_cmp_for_block_fused(src, count, w, cmp_op, thr, words + wstart);
                continue;
            }
        }
        bp_unpack_block_values(src, count, bases[b], w, modes[b], buf);
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            size_t end_i = (base_i + 64 < count) ? (base_i + 64) : count;
            uint64_t bits = 0;
            for (size_t i = base_i; i < end_i; i++) {
                if (bp_cmp_val(buf[i], scalar, cmp_op)) bits |= (UINT64_C(1) << (i - base_i));
            }
            words[wstart + wi] = bits;
        }
    }
}

void
bp_clip_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
            const uint8_t *modes, const uint64_t *offsets, size_t n,
            int64_t lo, int64_t hi, int64_t *out)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        uint8_t w = bit_widths[b];
        const uint8_t *src = payload ? payload + offsets[b] : NULL;
        if (modes[b] == BP_MODE_FOR && w < 63) {
            __int128 b_lo = (__int128)bases[b];
            __int128 b_hi = b_lo + (__int128)((UINT64_C(1) << w) - 1);
            if (b_hi <= (__int128)lo) {
                for (size_t i = 0; i < count; i++) out[start + i] = lo;
                continue;
            }
            if (b_lo >= (__int128)hi) {
                for (size_t i = 0; i < count; i++) out[start + i] = hi;
                continue;
            }
            if (b_lo >= (__int128)lo && b_hi <= (__int128)hi) {
                bp_unpack_for_block(src, count, bases[b], w, out + start);
                continue;
            }
            /* Direct in-register offset clamp directly to `out` (no `buf[1024]`). */
            int64_t u_lo = (lo > bases[b]) ? (int64_t)((__int128)lo - b_lo) : 0;
            int64_t u_hi = (b_hi > (__int128)hi) ? (int64_t)((__int128)hi - b_lo) : (int64_t)((UINT64_C(1) << w) - 1);
            int64_t base = bases[b];
            int64_t *dst = out + start;
            if (w == 8) {
                uint8_t clo = (uint8_t)u_lo, chi = (uint8_t)u_hi;
                for (size_t i = 0; i < count; i++) {
                    uint8_t v = src[i];
                    if (v < clo) v = clo; else if (v > chi) v = chi;
                    dst[i] = base + (int64_t)v;
                }
                continue;
            }
            if (w == 16) {
                const uint16_t *s = (const uint16_t *)src;
                uint16_t clo = (uint16_t)u_lo, chi = (uint16_t)u_hi;
                for (size_t i = 0; i < count; i++) {
                    uint16_t v = s[i];
                    if (v < clo) v = clo; else if (v > chi) v = chi;
                    dst[i] = base + (int64_t)v;
                }
                continue;
            }
            if (w == 12 || w == 20) {
                bp_unpack_for_block(src, count, base, w, dst);
                for (size_t i = 0; i < count; i++) {
                    int64_t v = dst[i];
                    if (v < lo) dst[i] = lo; else if (v > hi) dst[i] = hi;
                }
                continue;
            }
        }
        bp_unpack_block_values(src, count, bases[b], w, modes[b], buf);
        for (size_t i = 0; i < count; i++) {
            int64_t v = buf[i];
            if (v < lo) v = lo;
            else if (v > hi) v = hi;
            out[start + i] = v;
        }
    }
}

static inline size_t
bp_search_one(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
              const uint8_t *modes, const uint64_t *offsets, size_t n, size_t nblocks,
              int64_t needle, int side_right, int64_t *buf, size_t *cached_block)
{
    if (n == 0) return 0;
    size_t lo = 0, hi = nblocks;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (side_right ? (bases[mid] <= needle) : (bases[mid] < needle)) lo = mid + 1;
        else hi = mid;
    }
    size_t b = (lo == 0) ? 0 : (lo - 1);
    size_t start = b * BP_BLOCK_SIZE;
    size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
    if (*cached_block != b) {
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b],
                               bit_widths[b], modes[b], buf);
        *cached_block = b;
    }
    size_t blo = 0, bhi = count;
    while (blo < bhi) {
        size_t mid = blo + (bhi - blo) / 2;
        if (side_right ? (buf[mid] <= needle) : (buf[mid] < needle)) blo = mid + 1;
        else bhi = mid;
    }
    return start + blo;
}

void
bp_searchsorted_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                    const uint8_t *modes, const uint64_t *offsets, size_t n,
                    const int64_t *needles, size_t n_needles, int side_right, int64_t *out)
{
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t buf[BP_BLOCK_SIZE];
    size_t cached_block = ~(size_t)0;
    for (size_t i = 0; i < n_needles; i++) {
        out[i] = (int64_t)bp_search_one(payload, bases, bit_widths, modes, offsets, n, nblocks,
                                        needles[i], side_right, buf, &cached_block);
    }
}
