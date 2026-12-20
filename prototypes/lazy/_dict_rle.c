/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) Dictionary and RLE kernels. */
#include "_dict_rle.h"

#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__)
#include <immintrin.h>

static inline int
dr_has_avx2(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
}
#endif

void
dict_mat_u8_8B(const uint8_t *codes, const uint64_t *palette, uint64_t *out, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t v0 = palette[codes[i]];
        uint64_t v1 = palette[codes[i + 1]];
        uint64_t v2 = palette[codes[i + 2]];
        uint64_t v3 = palette[codes[i + 3]];
        out[i] = v0;
        out[i + 1] = v1;
        out[i + 2] = v2;
        out[i + 3] = v3;
    }
    for (; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_mat_u8_4B(const uint8_t *codes, const uint32_t *palette, uint32_t *out, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t v0 = palette[codes[i]];
        uint32_t v1 = palette[codes[i + 1]];
        uint32_t v2 = palette[codes[i + 2]];
        uint32_t v3 = palette[codes[i + 3]];
        out[i] = v0;
        out[i + 1] = v1;
        out[i + 2] = v2;
        out[i + 3] = v3;
    }
    for (; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_mat_u8_1B(const uint8_t *codes, const uint8_t *palette, uint8_t *out, size_t n)
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        out[i] = palette[codes[i]];
        out[i + 1] = palette[codes[i + 1]];
        out[i + 2] = palette[codes[i + 2]];
        out[i + 3] = palette[codes[i + 3]];
        out[i + 4] = palette[codes[i + 4]];
        out[i + 5] = palette[codes[i + 5]];
        out[i + 6] = palette[codes[i + 6]];
        out[i + 7] = palette[codes[i + 7]];
    }
    for (; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_mat_u16_8B(const uint16_t *codes, const uint64_t *palette, uint64_t *out, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint64_t v0 = palette[codes[i]];
        uint64_t v1 = palette[codes[i + 1]];
        uint64_t v2 = palette[codes[i + 2]];
        uint64_t v3 = palette[codes[i + 3]];
        out[i] = v0;
        out[i + 1] = v1;
        out[i + 2] = v2;
        out[i + 3] = v3;
    }
    for (; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_mat_u16_4B(const uint16_t *codes, const uint32_t *palette, uint32_t *out, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i] = palette[codes[i]];
        out[i + 1] = palette[codes[i + 1]];
        out[i + 2] = palette[codes[i + 2]];
        out[i + 3] = palette[codes[i + 3]];
    }
    for (; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_mat_u16_1B(const uint16_t *codes, const uint8_t *palette, uint8_t *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        out[i] = palette[codes[i]];
    }
}

void
dict_bincount_u8(const uint8_t *codes, size_t n, int64_t *counts, size_t n_palette)
{
    int64_t b0[256] = {0};
    int64_t b1[256] = {0};
    int64_t b2[256] = {0};
    int64_t b3[256] = {0};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        b0[codes[i]]++;
        b1[codes[i + 1]]++;
        b2[codes[i + 2]]++;
        b3[codes[i + 3]]++;
    }
    for (; i < n; i++) {
        b0[codes[i]]++;
    }
    size_t limit = n_palette < 256 ? n_palette : 256;
    for (size_t k = 0; k < limit; k++) {
        counts[k] += b0[k] + b1[k] + b2[k] + b3[k];
    }
}

void
dict_bincount_u16(const uint16_t *codes, size_t n, int64_t *counts, size_t n_palette)
{
    for (size_t i = 0; i < n; i++) {
        uint16_t c = codes[i];
        if (c < n_palette) {
            counts[c]++;
        }
    }
}

int64_t
dict_sum_i64_small_u8(const uint8_t *codes, const int64_t *palette, size_t n, size_t n_palette)
{
    int64_t c0[16] = {0};
    int64_t c1[16] = {0};
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        c0[codes[i] & 15]++;
        c1[codes[i + 1] & 15]++;
    }
    for (; i < n; i++) {
        c0[codes[i] & 15]++;
    }
    uint64_t total = 0;
    size_t limit = n_palette < 16 ? n_palette : 16;
    for (size_t k = 0; k < limit; k++) {
        uint64_t cnt = (uint64_t)(c0[k] + c1[k]);
        total += cnt * (uint64_t)palette[k];
    }
    return (int64_t)total;
}

int64_t
dict_sum_i64_small_u16(const uint16_t *codes, const int64_t *palette, size_t n, size_t n_palette)
{
    int64_t c0[16] = {0};
    size_t limit = n_palette < 16 ? n_palette : 16;
    for (size_t i = 0; i < n; i++) {
        c0[codes[i] & 15]++;
    }
    uint64_t total = 0;
    for (size_t k = 0; k < limit; k++) {
        total += (uint64_t)c0[k] * (uint64_t)palette[k];
    }
    return (int64_t)total;
}

void
dict_cmp_bitmask_u8(const uint8_t *codes, const uint8_t *bool_palette, uint64_t *words, size_t n)
{
    uint8_t lut[256];
    for (int k = 0; k < 256; k++) {
        lut[k] = bool_palette[k] ? 1 : 0;
    }
    size_t nwords = (n + 63) / 64;
    for (size_t w = 0; w < nwords; w++) {
        size_t base = w * 64;
        size_t end = (base + 64 < n) ? base + 64 : n;
        uint64_t bits = 0;
        for (size_t i = base; i < end; i++) {
            bits |= ((uint64_t)lut[codes[i]]) << (i - base);
        }
        words[w] = bits;
    }
}

void
dict_cmp_bitmask_u16(const uint16_t *codes, const uint8_t *bool_palette, uint64_t *words, size_t n)
{
    size_t nwords = (n + 63) / 64;
    for (size_t w = 0; w < nwords; w++) {
        size_t base = w * 64;
        size_t end = (base + 64 < n) ? base + 64 : n;
        uint64_t bits = 0;
        for (size_t i = base; i < end; i++) {
            if (bool_palette[codes[i]]) {
                bits |= (UINT64_C(1) << (i - base));
            }
        }
        words[w] = bits;
    }
}

void
rle_mat_8B(const uint64_t *values, const int64_t *run_ends, size_t num_runs, uint64_t *out, size_t n)
{
    size_t start = 0;
    for (size_t r = 0; r < num_runs; r++) {
        size_t end = (size_t)run_ends[r];
        if (end > n) {
            end = n;
        }
        uint64_t v = values[r];
        size_t j = start;
#if defined(__aarch64__)
        uint64x2_t vv = vdupq_n_u64(v);
        for (; j + 4 <= end; j += 4) {
            vst1q_u64(out + j, vv);
            vst1q_u64(out + j + 2, vv);
        }
#endif
        for (; j < end; j++) {
            out[j] = v;
        }
        start = end;
    }
}

void
rle_mat_4B(const uint32_t *values, const int64_t *run_ends, size_t num_runs, uint32_t *out, size_t n)
{
    size_t start = 0;
    for (size_t r = 0; r < num_runs; r++) {
        size_t end = (size_t)run_ends[r];
        if (end > n) {
            end = n;
        }
        uint32_t v = values[r];
        for (size_t j = start; j < end; j++) {
            out[j] = v;
        }
        start = end;
    }
}

void
rle_mat_1B(const uint8_t *values, const int64_t *run_ends, size_t num_runs, uint8_t *out, size_t n)
{
    size_t start = 0;
    for (size_t r = 0; r < num_runs; r++) {
        size_t end = (size_t)run_ends[r];
        if (end > n) {
            end = n;
        }
        if (end > start) {
            memset(out + start, values[r], end - start);
        }
        start = end;
    }
}

void
rle_cumsum_mat_i64(const int64_t *bases, const int64_t *steps, const int64_t *run_ends,
                   size_t num_runs, int64_t *out, size_t n)
{
    size_t start = 0;
    for (size_t r = 0; r < num_runs; r++) {
        size_t end = (size_t)run_ends[r];
        if (end > n) {
            end = n;
        }
        uint64_t cur = (uint64_t)bases[r];
        uint64_t step = (uint64_t)steps[r];
        for (size_t j = start; j < end; j++) {
            out[j] = (int64_t)cur;
            cur += step;
        }
        start = end;
    }
}

/* Open-addressed hash set probe for BtrBlocks-style `<5 us` cardinality check. */
size_t
prefix_probe_distinct_8B(const uint64_t *data, size_t n, size_t max_card)
{
    if (n == 0) {
        return 0;
    }
    size_t cap = 16;
    while (cap < (max_card + 1) * 2 && cap < 16384) {
        cap <<= 1;
    }
    uint64_t *keys = (uint64_t *)malloc(cap * sizeof(uint64_t));
    uint8_t *used = (uint8_t *)calloc(cap, sizeof(uint8_t));
    if (keys == NULL || used == NULL) {
        free(keys);
        free(used);
        return max_card + 1;
    }
    size_t mask = cap - 1;
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t k = data[i];
        uint64_t h = k * UINT64_C(11400714819323198485);
        size_t slot = (size_t)(h >> 48) & mask;
        while (used[slot]) {
            if (keys[slot] == k) {
                goto next_item;
            }
            slot = (slot + 1) & mask;
        }
        used[slot] = 1;
        keys[slot] = k;
        count++;
        if (count > max_card) {
            break;
        }
    next_item:
        ;
    }
    free(keys);
    free(used);
    return count;
}

size_t
prefix_probe_runs_8B(const uint64_t *data, size_t n)
{
    if (n == 0) {
        return 0;
    }
    size_t runs = 1;
    uint64_t prev = data[0];
    for (size_t i = 1; i < n; i++) {
        uint64_t cur = data[i];
        if (cur != prev) {
            runs++;
            prev = cur;
        }
    }
    return runs;
}
