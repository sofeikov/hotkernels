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

/* Largest `max - min` of a palette whose offsets from the minimum fit one byte each. */
#define DICT_SUM_MAX_SPAN 255
/* Entries of the byte shuffle that holds those offsets. */
#define DICT_SUM_MAX_PALETTE 16

static uint64_t
dict_offsets_sum_scalar(const uint8_t *codes, const uint8_t *offsets, size_t n)
{
    uint64_t total = 0;
    for (size_t i = 0; i < n; i++) {
        total += offsets[codes[i] & (DICT_SUM_MAX_PALETTE - 1)];
    }
    return total;
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static uint64_t
dict_offsets_sum_avx2(const uint8_t *codes, const uint8_t *offsets, size_t n)
{
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)offsets));
    const __m256i low = _mm256_set1_epi8(DICT_SUM_MAX_PALETTE - 1);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc0 = zero, acc1 = zero;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m256i c0 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(codes + i)), low);
        __m256i c1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(codes + i + 32)), low);
        acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(_mm256_shuffle_epi8(table, c0), zero));
        acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(_mm256_shuffle_epi8(table, c1), zero));
    }
    uint64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, _mm256_add_epi64(acc0, acc1));
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + dict_offsets_sum_scalar(codes + i, offsets, n - i);
}
#endif

#if defined(__aarch64__)
static uint64_t
dict_offsets_sum_neon(const uint8_t *codes, const uint8_t *offsets, size_t n)
{
    const uint8x16_t table = vld1q_u8(offsets);
    const uint8x16_t low = vdupq_n_u8(DICT_SUM_MAX_PALETTE - 1);
    uint64_t total = 0;
    size_t i = 0;
    while (i + 64 <= n) {
        /* A 16-bit lane takes two bytes a step, so 128 steps of at most 510 stay below 65,536. */
        size_t steps = (n - i) / 64;
        if (steps > 128) {
            steps = 128;
        }
        uint16x8_t a0 = vdupq_n_u16(0), a1 = a0, a2 = a0, a3 = a0;
        for (size_t s = 0; s < steps; s++, i += 64) {
            a0 = vpadalq_u8(a0, vqtbl1q_u8(table, vandq_u8(vld1q_u8(codes + i), low)));
            a1 = vpadalq_u8(a1, vqtbl1q_u8(table, vandq_u8(vld1q_u8(codes + i + 16), low)));
            a2 = vpadalq_u8(a2, vqtbl1q_u8(table, vandq_u8(vld1q_u8(codes + i + 32), low)));
            a3 = vpadalq_u8(a3, vqtbl1q_u8(table, vandq_u8(vld1q_u8(codes + i + 48), low)));
        }
        total += (uint64_t)vaddlvq_u16(a0) + vaddlvq_u16(a1) + vaddlvq_u16(a2) + vaddlvq_u16(a3);
    }
    return total + dict_offsets_sum_scalar(codes + i, offsets, n - i);
}
#endif

int
dict_sum_i64_small_u8(const uint8_t *codes, const int64_t *palette, size_t n, size_t n_palette, int64_t *sum)
{
    if (n_palette == 0 || n_palette > DICT_SUM_MAX_PALETTE) {
        return 0;
    }
    int64_t lo = palette[0], hi = palette[0];
    for (size_t k = 1; k < n_palette; k++) {
        lo = palette[k] < lo ? palette[k] : lo;
        hi = palette[k] > hi ? palette[k] : hi;
    }
    if ((uint64_t)hi - (uint64_t)lo > DICT_SUM_MAX_SPAN) {
        return 0;
    }
    uint8_t offsets[DICT_SUM_MAX_PALETTE] = {0};
    for (size_t k = 0; k < n_palette; k++) {
        offsets[k] = (uint8_t)((uint64_t)palette[k] - (uint64_t)lo);
    }
    uint64_t total;
#if defined(__aarch64__)
    total = dict_offsets_sum_neon(codes, offsets, n);
#elif defined(__x86_64__)
    total = dr_has_avx2() ? dict_offsets_sum_avx2(codes, offsets, n) : dict_offsets_sum_scalar(codes, offsets, n);
#else
    total = dict_offsets_sum_scalar(codes, offsets, n);
#endif
    *sum = (int64_t)(total + (uint64_t)n * (uint64_t)lo);
    return 1;
}

/* What a mask kernel looks for among the codes. `bits` holds one bit for every value a code can
 * have, so no code reads past it, whatever the length of the palette. */
typedef struct {
    /* First code of the run, when the set or its complement is one run of codes. */
    unsigned lo;
    /* Last code of the run minus `lo`. */
    unsigned span;
    /* True when the run is of the codes that do not match. */
    int invert;
} code_run;

/* Codes that fit the two table lookups of the ARM64 `uint16` kernel (128 bytes of bits). */
#define DICT_TABLE_CODES 1024
/* 64-bit words in a set with one bit for each `uint8` and each `uint16` code. */
#define DICT_U8_SET_WORDS 4
#define DICT_U16_SET_WORDS 1024

/* Find whether the entries of `hit` equal to `wanted` are one run, and where. */
static int
find_run(const uint8_t *hit, size_t n_palette, int wanted, code_run *run)
{
    size_t first = 0;
    while (first < n_palette && (hit[first] != 0) != wanted) {
        first++;
    }
    size_t last = n_palette;
    while (last > first && (hit[last - 1] != 0) != wanted) {
        last--;
    }
    if (first == last) {
        return 0;
    }
    for (size_t k = first; k < last; k++) {
        if ((hit[k] != 0) != wanted) {
            return 0;
        }
    }
    run->lo = (unsigned)first;
    run->span = (unsigned)(last - 1 - first);
    run->invert = !wanted;
    return 1;
}

static void
fill_set(const uint8_t *hit, size_t n_palette, uint64_t *bits, size_t set_words)
{
    memset(bits, 0, set_words * sizeof(uint64_t));
    for (size_t k = 0; k < n_palette; k++) {
        bits[k >> 6] |= (uint64_t)(hit[k] != 0) << (k & 63);
    }
}

/* The scalar kernels write every word, the last one with zeros above `n`. They are the whole
 * kernel where there is no SIMD path, and the tail of fewer than 64 codes where there is. */
#define DEF_SCALAR_MASKS(T)                                                                        \
    static void set_mask_scalar_##T(const T##_t *codes, const uint64_t *bits, uint64_t *words, size_t n) \
    {                                                                                              \
        for (size_t base = 0; base < n; base += 64) {                                              \
            size_t m = n - base < 64 ? n - base : 64;                                              \
            uint64_t w = 0;                                                                        \
            for (size_t i = 0; i < m; i++) {                                                       \
                unsigned c = codes[base + i];                                                      \
                w |= ((bits[c >> 6] >> (c & 63)) & 1) << i;                                        \
            }                                                                                      \
            words[base / 64] = w;                                                                  \
        }                                                                                          \
    }                                                                                              \
    static void run_mask_scalar_##T(const T##_t *codes, code_run run, uint64_t *words, size_t n)   \
    {                                                                                              \
        for (size_t base = 0; base < n; base += 64) {                                              \
            size_t m = n - base < 64 ? n - base : 64;                                              \
            uint64_t w = 0;                                                                        \
            for (size_t i = 0; i < m; i++) {                                                       \
                w |= (uint64_t)(((unsigned)codes[base + i] - run.lo <= run.span) != run.invert) << i; \
            }                                                                                      \
            words[base / 64] = w;                                                                  \
        }                                                                                          \
    }
DEF_SCALAR_MASKS(uint8)
DEF_SCALAR_MASKS(uint16)

/* Each SIMD kernel below writes `nwords` whole words from `64 * nwords` codes. */

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void
set_mask_avx2_uint8(const uint8_t *codes, const uint64_t *bits, uint64_t *words, size_t nwords)
{
    /* The byte `code >> 3` of the set: bit 7 of the code picks the half, bits 3 to 6 the byte. */
    const __m256i set0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)bits));
    const __m256i set1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(bits + 2)));
    const __m256i bit = _mm256_set1_epi64x((long long)UINT64_C(0x8040201008040201));
    const __m256i m7 = _mm256_set1_epi8(7), m15 = _mm256_set1_epi8(15);
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint32_t half[2];
        for (int k = 0; k < 2; k++) {
            __m256i c = _mm256_loadu_si256((const __m256i *)(codes + 32 * k));
            __m256i byte = _mm256_and_si256(_mm256_srli_epi16(c, 3), m15);
            __m256i t = _mm256_blendv_epi8(_mm256_shuffle_epi8(set0, byte), _mm256_shuffle_epi8(set1, byte), c);
            __m256i b = _mm256_shuffle_epi8(bit, _mm256_and_si256(c, m7));
            half[k] = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(t, b), b));
        }
        words[w] = half[0] | (uint64_t)half[1] << 32;
    }
}

__attribute__((target("avx2")))
static void
set_mask_avx2_uint16(const uint16_t *codes, const uint64_t *bits, uint64_t *words, size_t nwords)
{
    /* A gather of the 32-bit word `code >> 5`, then the wanted bit moved to the sign. */
    const __m256i m31 = _mm256_set1_epi32(31);
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint64_t out = 0;
        for (int k = 0; k < 8; k++) {
            __m256i c = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(codes + 8 * k)));
            __m256i t = _mm256_i32gather_epi32((const int *)bits, _mm256_srli_epi32(c, 5), 4);
            t = _mm256_sllv_epi32(t, _mm256_andnot_si256(c, m31));
            out |= (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(t)) << (8 * k);
        }
        words[w] = out;
    }
}

__attribute__((target("avx2")))
static void
run_mask_avx2_uint8(const uint8_t *codes, code_run run, uint64_t *words, size_t nwords)
{
    const __m256i lo = _mm256_set1_epi8((char)run.lo), span = _mm256_set1_epi8((char)run.span);
    const uint64_t flip = run.invert ? ~UINT64_C(0) : 0;
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        __m256i a = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)codes), lo);
        __m256i b = _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(codes + 32)), lo);
        uint32_t ma = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(a, span), a));
        uint32_t mb = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(b, span), b));
        words[w] = (ma | (uint64_t)mb << 32) ^ flip;
    }
}

__attribute__((target("avx2")))
static void
run_mask_avx2_uint16(const uint16_t *codes, code_run run, uint64_t *words, size_t nwords)
{
    const __m256i lo = _mm256_set1_epi16((short)run.lo), span = _mm256_set1_epi16((short)run.span);
    const uint64_t flip = run.invert ? ~UINT64_C(0) : 0;
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint32_t half[2];
        for (int k = 0; k < 2; k++) {
            __m256i a = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(codes + 32 * k)), lo);
            __m256i b = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(codes + 32 * k + 16)), lo);
            a = _mm256_cmpeq_epi16(_mm256_min_epu16(a, span), a);
            b = _mm256_cmpeq_epi16(_mm256_min_epu16(b, span), b);
            /* The pack works within 128-bit halves; the permute puts its quarters in order. */
            __m256i m = _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8);
            half[k] = (uint32_t)_mm256_movemask_epi8(m);
        }
        words[w] = (half[0] | (uint64_t)half[1] << 32) ^ flip;
    }
}
#endif

#if defined(__aarch64__)
/* Bit `i % 8` for byte `i`, the weights that turn a byte mask into bits. */
static const uint8_t BIT_OF_BYTE[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

/* Pack four byte masks (0 or 255) into one word, the first byte in the lowest bit. */
static inline uint64_t
pack_masks(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d, uint8x16_t bit)
{
    uint8x16_t ab = vpaddq_u8(vandq_u8(a, bit), vandq_u8(b, bit));
    uint8x16_t cd = vpaddq_u8(vandq_u8(c, bit), vandq_u8(d, bit));
    uint8x16_t all = vpaddq_u8(ab, cd);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(all, all)), 0);
}

static void
set_mask_neon_uint8(const uint8_t *codes, const uint64_t *bits, uint64_t *words, size_t nwords)
{
    const uint8x16x2_t set = vld1q_u8_x2((const uint8_t *)bits);
    const uint8x16_t bit = vld1q_u8(BIT_OF_BYTE), m7 = vdupq_n_u8(7);
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint8x16_t r[4];
        for (int k = 0; k < 4; k++) {
            uint8x16_t c = vld1q_u8(codes + 16 * k);
            r[k] = vtstq_u8(vqtbl2q_u8(set, vshrq_n_u8(c, 3)), vqtbl1q_u8(bit, vandq_u8(c, m7)));
        }
        words[w] = pack_masks(r[0], r[1], r[2], r[3], bit);
    }
}

/* For palettes of at most `DICT_TABLE_CODES`: the set is two tables of 64 bytes. */
static void
set_mask_neon_uint16(const uint16_t *codes, const uint64_t *bits, uint64_t *words, size_t nwords)
{
    const uint8x16x4_t set0 = vld1q_u8_x4((const uint8_t *)bits);
    const uint8x16x4_t set1 = vld1q_u8_x4((const uint8_t *)bits + 64);
    const uint8x16_t bit = vld1q_u8(BIT_OF_BYTE), m7 = vdupq_n_u8(7), k64 = vdupq_n_u8(64);
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint8x16_t r[4];
        for (int k = 0; k < 4; k++) {
            uint16x8_t x = vld1q_u16(codes + 16 * k), y = vld1q_u16(codes + 16 * k + 8);
            /* Saturating, so that a code past the tables stays past them and matches nothing. */
            uint8x16_t byte = vqshrn_high_n_u16(vqshrn_n_u16(x, 3), y, 3);
            uint8x16_t low = vuzp1q_u8(vreinterpretq_u8_u16(x), vreinterpretq_u8_u16(y));
            uint8x16_t t = vqtbx4q_u8(vqtbl4q_u8(set0, byte), set1, vsubq_u8(byte, k64));
            r[k] = vtstq_u8(t, vqtbl1q_u8(bit, vandq_u8(low, m7)));
        }
        words[w] = pack_masks(r[0], r[1], r[2], r[3], bit);
    }
}

static void
run_mask_neon_uint8(const uint8_t *codes, code_run run, uint64_t *words, size_t nwords)
{
    const uint8x16_t lo = vdupq_n_u8((uint8_t)run.lo), span = vdupq_n_u8((uint8_t)run.span);
    const uint8x16_t bit = vld1q_u8(BIT_OF_BYTE);
    const uint64_t flip = run.invert ? ~UINT64_C(0) : 0;
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint8x16_t r[4];
        for (int k = 0; k < 4; k++) {
            r[k] = vcleq_u8(vsubq_u8(vld1q_u8(codes + 16 * k), lo), span);
        }
        words[w] = pack_masks(r[0], r[1], r[2], r[3], bit) ^ flip;
    }
}

static void
run_mask_neon_uint16(const uint16_t *codes, code_run run, uint64_t *words, size_t nwords)
{
    const uint16x8_t lo = vdupq_n_u16((uint16_t)run.lo), span = vdupq_n_u16((uint16_t)run.span);
    const uint8x16_t bit = vld1q_u8(BIT_OF_BYTE);
    const uint64_t flip = run.invert ? ~UINT64_C(0) : 0;
    for (size_t w = 0; w < nwords; w++, codes += 64) {
        uint8x16_t r[4];
        for (int k = 0; k < 4; k++) {
            uint16x8_t x = vcleq_u16(vsubq_u16(vld1q_u16(codes + 16 * k), lo), span);
            uint16x8_t y = vcleq_u16(vsubq_u16(vld1q_u16(codes + 16 * k + 8), lo), span);
            r[k] = vuzp1q_u8(vreinterpretq_u8_u16(x), vreinterpretq_u8_u16(y));
        }
        words[w] = pack_masks(r[0], r[1], r[2], r[3], bit) ^ flip;
    }
}
#endif

void
dict_cmp_bitmask_u8(const uint8_t *codes, const uint8_t *bool_palette, size_t n_palette, uint64_t *words, size_t n)
{
    size_t limit = n_palette < 256 ? n_palette : 256;
    size_t nwords = 0; /* words the SIMD path wrote */
    code_run run;
    if (find_run(bool_palette, limit, 1, &run) || find_run(bool_palette, limit, 0, &run)) {
#if defined(__aarch64__)
        nwords = n / 64;
        run_mask_neon_uint8(codes, run, words, nwords);
#elif defined(__x86_64__)
        if (dr_has_avx2()) {
            nwords = n / 64;
            run_mask_avx2_uint8(codes, run, words, nwords);
        }
#endif
        run_mask_scalar_uint8(codes + 64 * nwords, run, words + nwords, n - 64 * nwords);
        return;
    }
    uint64_t bits[DICT_U8_SET_WORDS];
    fill_set(bool_palette, limit, bits, DICT_U8_SET_WORDS);
#if defined(__aarch64__)
    nwords = n / 64;
    set_mask_neon_uint8(codes, bits, words, nwords);
#elif defined(__x86_64__)
    if (dr_has_avx2()) {
        nwords = n / 64;
        set_mask_avx2_uint8(codes, bits, words, nwords);
    }
#endif
    set_mask_scalar_uint8(codes + 64 * nwords, bits, words + nwords, n - 64 * nwords);
}

void
dict_cmp_bitmask_u16(const uint16_t *codes, const uint8_t *bool_palette, size_t n_palette, uint64_t *words, size_t n)
{
    size_t limit = n_palette < 65536 ? n_palette : 65536;
    size_t nwords = 0; /* words the SIMD path wrote */
    code_run run;
    if (find_run(bool_palette, limit, 1, &run) || find_run(bool_palette, limit, 0, &run)) {
#if defined(__aarch64__)
        nwords = n / 64;
        run_mask_neon_uint16(codes, run, words, nwords);
#elif defined(__x86_64__)
        if (dr_has_avx2()) {
            nwords = n / 64;
            run_mask_avx2_uint16(codes, run, words, nwords);
        }
#endif
        run_mask_scalar_uint16(codes + 64 * nwords, run, words + nwords, n - 64 * nwords);
        return;
    }
    uint64_t bits[DICT_U16_SET_WORDS];
    fill_set(bool_palette, limit, bits, DICT_U16_SET_WORDS);
#if defined(__aarch64__)
    if (limit <= DICT_TABLE_CODES) {
        nwords = n / 64;
        set_mask_neon_uint16(codes, bits, words, nwords);
    }
#elif defined(__x86_64__)
    if (dr_has_avx2()) {
        nwords = n / 64;
        set_mask_avx2_uint16(codes, bits, words, nwords);
    }
#endif
    set_mask_scalar_uint16(codes + 64 * nwords, bits, words + nwords, n - 64 * nwords);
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
