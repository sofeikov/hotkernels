/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) FastLanes-style bitpacked int64 kernels. */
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

static void
bp_pack_block(const uint64_t *vals, size_t count, uint8_t w, uint8_t *dst)
{
    if (w == 0 || count == 0) {
        return;
    }
    if (w == 8) {
        for (size_t i = 0; i < count; i++) {
            dst[i] = (uint8_t)vals[i];
        }
        return;
    }
    if (w == 16) {
        uint16_t *d = (uint16_t *)dst;
        for (size_t i = 0; i < count; i++) {
            d[i] = (uint16_t)vals[i];
        }
        return;
    }
    if (w == 32) {
        uint32_t *d = (uint32_t *)dst;
        for (size_t i = 0; i < count; i++) {
            d[i] = (uint32_t)vals[i];
        }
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
        for (; i < count; i++) {
            out[i] = base;
        }
#else
        for (size_t i = 0; i < count; i++) {
            out[i] = base;
        }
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
        for (; i < count; i++) {
            out[i] = (int64_t)(ubase + (uint64_t)src[i]);
        }
#else
        for (size_t i = 0; i < count; i++) {
            out[i] = (int64_t)(ubase + (uint64_t)src[i]);
        }
#endif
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
        for (; i < count; i++) {
            out[i] = (int64_t)(ubase + (uint64_t)s[i]);
        }
#else
        for (size_t i = 0; i < count; i++) {
            out[i] = (int64_t)(ubase + (uint64_t)s[i]);
        }
#endif
        return;
    }
    if (w == 32) {
        const uint32_t *s = (const uint32_t *)src;
        for (size_t i = 0; i < count; i++) {
            out[i] = (int64_t)(ubase + (uint64_t)s[i]);
        }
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
        if (boff + w > 64) {
            v |= (words[widx + 1] << (64 - boff));
        }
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
    /* DELTA mode: `out[0] = base`, `out[i] = out[i - 1] + delta[i - 1]` (count >= 1). */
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
    /* Pass 1: compute per-block base, mode, bit_width, and byte offsets. */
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
    /* Pass 2: pack each block. */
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
        uint64x2_t acc = vdupq_n_u64(0);
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            uint8x16_t v = vld1q_u8(src + i);
            acc = vpadalq_u32(acc, vpaddlq_u16(vpaddlq_u8(v)));
        }
        off_sum = vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1);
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
    } else if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
#if defined(__aarch64__)
        uint64x2_t acc = vdupq_n_u64(0);
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            uint16x8_t v = vld1q_u16(s + i);
            acc = vpadalq_u32(acc, vpaddlq_u16(v));
        }
        off_sum = vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1);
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
            if (boff + w > 64) {
                v |= words[widx + 1] << (64 - boff);
            }
            off_sum += (v & mask);
            bit_pos += w;
        }
    }
    return (uint64_t)count * (uint64_t)base + off_sum;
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
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));
        __m256i hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1));
        __m256i s = _mm256_add_epi32(lo, hi);
        acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)));
        acc = _mm256_add_epi64(acc, _mm256_cvtepu32_epi64(_mm256_extracti128_si256(s, 1)));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, acc);
    uint64_t off_sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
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
    int64_t buf[BP_BLOCK_SIZE];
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
            if (use_avx2 && w == 8) {
                total += bp_sum_for_u8_avx2(src, count, bases[b]);
                continue;
            }
            if (use_avx2 && w == 16) {
                total += bp_sum_for_u16_avx2((const uint16_t *)src, count, bases[b]);
                continue;
            }
#endif
            total += bp_sum_for_block(src, count, bases[b], w);
        } else {
            /* DELTA mode: exact weighted sum = count * base + sum((count - 1 - i) * delta[i]). */
            bp_unpack_block_values(src, count, bases[b], w, BP_MODE_DELTA, buf);
            uint64_t bsum = 0;
            for (size_t i = 0; i < count; i++) {
                bsum += (uint64_t)buf[i];
            }
            total += bsum;
        }
    }
    return (int64_t)total;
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
            /* FOR guarantees `bases[b]` is the block minimum! */
            if (have && bases[b] >= best_val) {
                continue;
            }
            if (bit_widths[b] == 0) {
                if (!have || bases[b] < best_val) {
                    best_val = bases[b];
                    best_idx = (int64_t)start;
                    have = 1;
                }
                continue;
            }
        }
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b],
                               bit_widths[b], modes[b], buf);
        for (size_t i = 0; i < count; i++) {
            if (!have || buf[i] < best_val) {
                best_val = buf[i];
                best_idx = (int64_t)(start + i);
                have = 1;
            }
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
        if (modes[b] == BP_MODE_FOR) {
            if (w == 0) {
                if (!have || bases[b] > best_val) {
                    best_val = bases[b];
                    best_idx = (int64_t)start;
                    have = 1;
                }
                continue;
            }
            /* Zone-map prune when `bases[b] + ((1 << w) - 1)` cannot overflow and <= best_val. */
            if (have && w < 63) {
                uint64_t max_off = (UINT64_C(1) << w) - 1;
                __int128 hi = (__int128)bases[b] + (__int128)max_off;
                if (hi <= (__int128)best_val) {
                    continue;
                }
            }
        }
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b], w, modes[b], buf);
        for (size_t i = 0; i < count; i++) {
            if (!have || buf[i] > best_val) {
                best_val = buf[i];
                best_idx = (int64_t)(start + i);
                have = 1;
            }
        }
    }
    return best_idx;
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

void
bp_cmp_bitmask_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                   const uint8_t *modes, const uint64_t *offsets, size_t n,
                   int cmp_op, int64_t scalar, uint64_t *words)
{
    size_t nwords = (n + 63) / 64;
    if (nwords > 0) {
        memset(words, 0, nwords * sizeof(uint64_t));
    }
    size_t nblocks = (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < nblocks; b++) {
        size_t start = b * BP_BLOCK_SIZE;
        size_t count = (start + BP_BLOCK_SIZE <= n) ? BP_BLOCK_SIZE : (n - start);
        uint8_t w = bit_widths[b];
        size_t wstart = start >> 6;
        size_t bw_count = (count + 63) >> 6;

        /* O(1) FOR zone-map pruning: check whole-block [lo, hi] against scalar. */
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
            if (all_zero) {
                continue;
            }
            if (all_one) {
                for (size_t wi = 0; wi < bw_count; wi++) {
                    size_t rem = count - wi * 64;
                    uint64_t mask = (rem >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << rem) - 1);
                    words[wstart + wi] = mask;
                }
                continue;
            }
        }
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b], w, modes[b], buf);
        for (size_t wi = 0; wi < bw_count; wi++) {
            size_t base_i = wi * 64;
            size_t end_i = (base_i + 64 < count) ? (base_i + 64) : count;
            uint64_t bits = 0;
            for (size_t i = base_i; i < end_i; i++) {
                if (bp_cmp_val(buf[i], scalar, cmp_op)) {
                    bits |= (UINT64_C(1) << (i - base_i));
                }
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
                bp_unpack_for_block(payload ? payload + offsets[b] : NULL, count, bases[b], w, out + start);
                continue;
            }
        }
        bp_unpack_block_values(payload ? payload + offsets[b] : NULL, count, bases[b], w, modes[b], buf);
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
    if (n == 0) {
        return 0;
    }
    /* Binary search block bases (`bases[b]` is the first/min element of sorted block `b`). */
    size_t lo = 0, hi = nblocks;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (side_right ? (bases[mid] <= needle) : (bases[mid] < needle)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    /* Candidate block is `lo - 1` (if `lo > 0`), or `0` when needle < bases[0]. */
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
        if (side_right ? (buf[mid] <= needle) : (buf[mid] < needle)) {
            blo = mid + 1;
        } else {
            bhi = mid;
        }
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
