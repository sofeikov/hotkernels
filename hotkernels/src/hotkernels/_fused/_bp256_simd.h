/* Block layout, vector templates: a 256-bit "row" type for NEON (two q registers) and AVX2 (one ymm),
 * the field extractor, and the per-row operations ("sinks").
 *
 * Everything here is always-inline and takes the lane type T (8, 16, 32, 64), the width w and
 * the operation as ordinary arguments. A kernel is made by calling the templates with constants:
 * the compiler unrolls the rows, folds every shift count and mask, and drops the dead branches.
 *
 * x86-64: the file is compiled without -mavx2, so every function here carries BP_TGT. An
 * always_inline function may only be inlined into a caller whose target includes its own, so
 * the kernels built from these templates must carry BP_TGT as well.
 */
#ifndef HOTKERNELS_LAZY_BP256_SIMD_H
#define HOTKERNELS_LAZY_BP256_SIMD_H
#include "_bp256.h"

#include <string.h>

#if defined(__clang__)
#define BP_UNROLL _Pragma("clang loop unroll(full)")
#else
#define BP_UNROLL _Pragma("GCC unroll 64")
#endif

/* ------------------------------------------------------------------ AVX2 */
#if defined(__x86_64__)
#include <immintrin.h>

#if __has_include("../_x86_caps.h")
#include "../_x86_caps.h"
#elif !defined(HK_X86_CAPS_FALLBACK_STUB)
#define HK_X86_CAPS_FALLBACK_STUB
#include <stdbool.h>
typedef enum {
    HK_ISA_SCALAR = 0,
    HK_ISA_AVX2 = 1,
    HK_ISA_AVX512 = 2,
    HK_ISA_AVX512_VBMI2 = 3
} hk_isa_level;
typedef struct {
    hk_isa_level level;
    hk_isa_level hw_level;
    bool throttled_intel;
    bool forced_override;
    const char *label;
    const char *note;
} hk_x86_caps_info;
static inline const hk_x86_caps_info *
hk_x86_caps(void)
{
    static hk_x86_caps_info info;
    static int inited = 0;
    if (!inited) {
        int avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2")
                   && __builtin_cpu_supports("popcnt");
        info.hw_level = avx2 ? HK_ISA_AVX2 : HK_ISA_SCALAR;
        info.level = info.hw_level;
        info.throttled_intel = false;
        info.forced_override = false;
        info.label = info.level == HK_ISA_AVX2 ? "x86-64-v3 (AVX2)" : "scalar";
        info.note = "";
        inited = 1;
    }
    return &info;
}
static inline __attribute__((unused)) hk_isa_level hk_x86_isa_level(void) { return hk_x86_caps()->level; }
static inline __attribute__((unused)) bool hk_has_avx2(void) { return hk_x86_isa_level() >= HK_ISA_AVX2; }
static inline __attribute__((unused)) bool hk_has_avx512(void) { return hk_x86_isa_level() >= HK_ISA_AVX512; }
static inline __attribute__((unused)) bool hk_has_avx512_vbmi2(void) { return hk_x86_isa_level() >= HK_ISA_AVX512_VBMI2; }
#endif

#define BP_HAVE_SIMD 1
#define BP_TGT __attribute__((target("avx2,bmi2,popcnt")))
#define BP_INL static inline __attribute__((always_inline, target("avx2,bmi2,popcnt")))
#define BP512_TGT __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))
#define BP512_INL static inline __attribute__((always_inline, target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))
typedef __m256i bv;
typedef __m512i bv512;

BP_INL bv bv_load(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }
BP_INL void bv_store(void *p, bv v) { _mm256_storeu_si256((__m256i *)p, v); }
BP_INL bv bv_and(bv a, bv b) { return _mm256_and_si256(a, b); }
BP_INL bv bv_or(bv a, bv b) { return _mm256_or_si256(a, b); }
BP_INL bv bv_xor(bv a, bv b) { return _mm256_xor_si256(a, b); }
BP_INL bv bv_zero(void) { return _mm256_setzero_si256(); }
BP_INL bv bv_set1(unsigned T, uint64_t x)
{
    return T == 8 ? _mm256_set1_epi8((char)x) : T == 16 ? _mm256_set1_epi16((short)x)
         : T == 32 ? _mm256_set1_epi32((int)x) : _mm256_set1_epi64x((long long)x);
}
/* Shifts by any count. At T = 8 the shift is a 16-bit one, so bits of the neighbouring byte
 * come in; the caller masks them. */
BP_INL bv bv_shr_dirty(unsigned T, bv v, unsigned s)
{
    __m128i c = _mm_cvtsi32_si128((int)s);
    return T <= 16 ? _mm256_srl_epi16(v, c) : T == 32 ? _mm256_srl_epi32(v, c) : _mm256_srl_epi64(v, c);
}
BP_INL bv bv_shl_dirty(unsigned T, bv v, unsigned s)
{
    __m128i c = _mm_cvtsi32_si128((int)s);
    return T <= 16 ? _mm256_sll_epi16(v, c) : T == 32 ? _mm256_sll_epi32(v, c) : _mm256_sll_epi64(v, c);
}
#define BP_DIRTY8 1
BP_INL bv bv_add(unsigned T, bv a, bv b)
{
    return T == 8 ? _mm256_add_epi8(a, b) : T == 16 ? _mm256_add_epi16(a, b)
         : T == 32 ? _mm256_add_epi32(a, b) : _mm256_add_epi64(a, b);
}
BP_INL bv bv_sub(unsigned T, bv a, bv b)
{
    return T == 8 ? _mm256_sub_epi8(a, b) : T == 16 ? _mm256_sub_epi16(a, b)
         : T == 32 ? _mm256_sub_epi32(a, b) : _mm256_sub_epi64(a, b);
}
/* Sum of lanes into wider accumulators: 8 -> 64, 16 -> 32, 32 -> 64. */
BP_INL bv bv_addw(unsigned T, bv acc, bv v)
{
    if (T == 8) return _mm256_add_epi64(acc, _mm256_sad_epu8(v, _mm256_setzero_si256()));
    if (T == 16) return _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0xFFFF)),
                                                               _mm256_srli_epi32(v, 16)));
    if (T == 32) return _mm256_add_epi64(acc, _mm256_add_epi64(_mm256_and_si256(v, _mm256_set1_epi64x(0xFFFFFFFF)),
                                                               _mm256_srli_epi64(v, 32)));
    return _mm256_add_epi64(acc, v);
}
BP_INL uint64_t bv_acc_total(unsigned T, bv acc)
{
    if (T == 16)
        acc = _mm256_add_epi64(_mm256_and_si256(acc, _mm256_set1_epi64x(0xFFFFFFFF)), _mm256_srli_epi64(acc, 32));
    __m128i x = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    return (uint64_t)_mm_cvtsi128_si64(x) + (uint64_t)_mm_extract_epi64(x, 1);
}
/* Unsigned a > b. A residual narrower than its lane is non-negative as a signed number, so the
 * bias is only needed at w == T. */
BP_INL bv bv_gt(unsigned T, unsigned w, bv a, bv b)
{
    if (w == T) {
        bv s = bv_set1(T, UINT64_C(1) << (T - 1));
        a = _mm256_xor_si256(a, s);
        b = _mm256_xor_si256(b, s);
    }
    return T == 8 ? _mm256_cmpgt_epi8(a, b) : T == 16 ? _mm256_cmpgt_epi16(a, b)
         : T == 32 ? _mm256_cmpgt_epi32(a, b) : _mm256_cmpgt_epi64(a, b);
}
BP_INL bv bv_eq(unsigned T, bv a, bv b)
{
    return T == 8 ? _mm256_cmpeq_epi8(a, b) : T == 16 ? _mm256_cmpeq_epi16(a, b)
         : T == 32 ? _mm256_cmpeq_epi32(a, b) : _mm256_cmpeq_epi64(a, b);
}
/* Adds neighbouring lanes and accumulates them in lanes of twice the width. */
BP_INL bv bv_addp(unsigned T, bv acc, bv v)
{
    if (T == 8) return _mm256_add_epi16(acc, _mm256_maddubs_epi16(v, _mm256_set1_epi8(1)));
    return bv_addw(T, acc, v);
}
/* 64 lane predicates (T / 4 rows) into one mask word, element 0 in bit 0. */
BP_INL uint64_t bv_mask64(unsigned T, const bv *p)
{
    if (T == 8)
        return (uint32_t)_mm256_movemask_epi8(p[0]) | (uint64_t)(uint32_t)_mm256_movemask_epi8(p[1]) << 32;
    uint64_t m = 0;
    if (T == 16) {
        BP_UNROLL
        for (int h = 0; h < 2; h++) {
            bv x = _mm256_permute4x64_epi64(_mm256_packs_epi16(p[2 * h], p[2 * h + 1]), 0xD8);
            m |= (uint64_t)(uint32_t)_mm256_movemask_epi8(x) << (32 * h);
        }
        return m;
    }
    if (T == 32) {
        const __m256i ord = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        BP_UNROLL
        for (int h = 0; h < 2; h++) {
            bv x = _mm256_packs_epi16(_mm256_packs_epi32(p[4 * h], p[4 * h + 1]),
                                      _mm256_packs_epi32(p[4 * h + 2], p[4 * h + 3]));
            m |= (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_permutevar8x32_epi32(x, ord)) << (32 * h);
        }
        return m;
    }
    BP_UNROLL
    for (int j = 0; j < 16; j++)
        m |= (uint64_t)(unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(p[j])) << (4 * j);
    return m;
}
/* One row, widened to int64 with the base added: 256 / T values at out. */
BP_INL void bv_dec64(unsigned T, bv v, __m256i base, int64_t *out)
{
    __m128i h[2] = { _mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1) };
    if (T == 64) { bv_store(out, _mm256_add_epi64(base, v)); return; }
    BP_UNROLL
    for (int q = 0; q < 2; q++) {
        if (T == 8) {
            bv_store(out + 16 * q,      _mm256_add_epi64(base, _mm256_cvtepu8_epi64(h[q])));
            bv_store(out + 16 * q + 4,  _mm256_add_epi64(base, _mm256_cvtepu8_epi64(_mm_srli_si128(h[q], 4))));
            bv_store(out + 16 * q + 8,  _mm256_add_epi64(base, _mm256_cvtepu8_epi64(_mm_srli_si128(h[q], 8))));
            bv_store(out + 16 * q + 12, _mm256_add_epi64(base, _mm256_cvtepu8_epi64(_mm_srli_si128(h[q], 12))));
        } else if (T == 16) {
            bv_store(out + 8 * q,     _mm256_add_epi64(base, _mm256_cvtepu16_epi64(h[q])));
            bv_store(out + 8 * q + 4, _mm256_add_epi64(base, _mm256_cvtepu16_epi64(_mm_srli_si128(h[q], 8))));
        } else {
            bv_store(out + 4 * q, _mm256_add_epi64(base, _mm256_cvtepu32_epi64(h[q])));
        }
    }
}

/* ------------------------------------------------------------------ AVX-512 (x86-64-v4) */
/* Pairs two 256-bit groups (512 values) into one zmm register for field extraction, shifts,
 * sums, and direct k-register unsigned compares with zero movemask/pack shuffles. Single-group
 * tails also use EVEX 256-bit k-register compares and 512-bit widened stores. */
BP512_INL bv512 bv512_load(const void *p) { return _mm512_loadu_si512(p); }
BP512_INL void bv512_store(void *p, bv512 v) { _mm512_storeu_si512(p, v); }
BP512_INL bv512 bv512_and(bv512 a, bv512 b) { return _mm512_and_si512(a, b); }
BP512_INL bv512 bv512_or(bv512 a, bv512 b) { return _mm512_or_si512(a, b); }
BP512_INL bv512 bv512_xor(bv512 a, bv512 b) { return _mm512_xor_si512(a, b); }
BP512_INL bv512 bv512_zero(void) { return _mm512_setzero_si512(); }
BP512_INL bv512 bv512_join(bv lo, bv hi)
{
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
BP512_INL bv512 bv512_load_pair(const void *lo, const void *hi)
{
    return bv512_join(_mm256_loadu_si256((const __m256i *)lo),
                      _mm256_loadu_si256((const __m256i *)hi));
}
BP512_INL void bv512_store_pair(void *lo, void *hi, bv512 v)
{
    _mm256_storeu_si256((__m256i *)lo, _mm512_castsi512_si256(v));
    _mm256_storeu_si256((__m256i *)hi, _mm512_extracti64x4_epi64(v, 1));
}
BP512_INL bv512 bv512_set1(unsigned T, uint64_t x)
{
    return T == 8 ? _mm512_set1_epi8((char)x) : T == 16 ? _mm512_set1_epi16((short)x)
         : T == 32 ? _mm512_set1_epi32((int)x) : _mm512_set1_epi64((long long)x);
}
BP512_INL bv512 bv512_shr_dirty(unsigned T, bv512 v, unsigned s)
{
    __m128i c = _mm_cvtsi32_si128((int)s);
    return T <= 16 ? _mm512_srl_epi16(v, c) : T == 32 ? _mm512_srl_epi32(v, c) : _mm512_srl_epi64(v, c);
}
BP512_INL bv512 bv512_shl_dirty(unsigned T, bv512 v, unsigned s)
{
    __m128i c = _mm_cvtsi32_si128((int)s);
    return T <= 16 ? _mm512_sll_epi16(v, c) : T == 32 ? _mm512_sll_epi32(v, c) : _mm512_sll_epi64(v, c);
}
BP512_INL bv512 bv512_add(unsigned T, bv512 a, bv512 b)
{
    return T == 8 ? _mm512_add_epi8(a, b) : T == 16 ? _mm512_add_epi16(a, b)
         : T == 32 ? _mm512_add_epi32(a, b) : _mm512_add_epi64(a, b);
}
BP512_INL bv512 bv512_sub(unsigned T, bv512 a, bv512 b)
{
    return T == 8 ? _mm512_sub_epi8(a, b) : T == 16 ? _mm512_sub_epi16(a, b)
         : T == 32 ? _mm512_sub_epi32(a, b) : _mm512_sub_epi64(a, b);
}
BP512_INL bv512 bv512_addw(unsigned T, bv512 acc, bv512 v)
{
    if (T == 8) return _mm512_add_epi64(acc, _mm512_sad_epu8(v, _mm512_setzero_si512()));
    if (T == 16) return _mm512_add_epi32(acc, _mm512_add_epi32(_mm512_and_si512(v, _mm512_set1_epi32(0xFFFF)),
                                                               _mm512_srli_epi32(v, 16)));
    if (T == 32) return _mm512_add_epi64(acc, _mm512_add_epi64(_mm512_and_si512(v, _mm512_set1_epi64(0xFFFFFFFF)),
                                                               _mm512_srli_epi64(v, 32)));
    return _mm512_add_epi64(acc, v);
}
BP512_INL uint64_t bv512_acc_total(unsigned T, bv512 acc)
{
    if (T == 16)
        acc = _mm512_add_epi64(_mm512_and_si512(acc, _mm512_set1_epi64(0xFFFFFFFF)), _mm512_srli_epi64(acc, 32));
    return (uint64_t)_mm512_reduce_add_epi64(acc);
}
/* Direct unsigned compare masks across 512 bits (no sign-bit XOR bias needed even at w == T). */
BP512_INL uint64_t bv512_gt_mask(unsigned T, bv512 a, bv512 b)
{
    return T == 8  ? (uint64_t)_mm512_cmp_epu8_mask(a, b, _MM_CMPINT_NLE)
         : T == 16 ? (uint64_t)_mm512_cmp_epu16_mask(a, b, _MM_CMPINT_NLE)
         : T == 32 ? (uint64_t)_mm512_cmp_epu32_mask(a, b, _MM_CMPINT_NLE)
                   : (uint64_t)_mm512_cmp_epu64_mask(a, b, _MM_CMPINT_NLE);
}
BP512_INL uint64_t bv512_eq_mask(unsigned T, bv512 a, bv512 b)
{
    return T == 8  ? (uint64_t)_mm512_cmp_epu8_mask(a, b, _MM_CMPINT_EQ)
         : T == 16 ? (uint64_t)_mm512_cmp_epu16_mask(a, b, _MM_CMPINT_EQ)
         : T == 32 ? (uint64_t)_mm512_cmp_epu32_mask(a, b, _MM_CMPINT_EQ)
                   : (uint64_t)_mm512_cmp_epu64_mask(a, b, _MM_CMPINT_EQ);
}
/* Direct unsigned compare masks for a single 256-bit row using EVEX VL/BW/DQ. */
BP512_INL uint64_t bv256_gt_mask_evex(unsigned T, bv a, bv b)
{
    return T == 8  ? (uint64_t)_mm256_cmp_epu8_mask(a, b, _MM_CMPINT_NLE)
         : T == 16 ? (uint64_t)_mm256_cmp_epu16_mask(a, b, _MM_CMPINT_NLE)
         : T == 32 ? (uint64_t)_mm256_cmp_epu32_mask(a, b, _MM_CMPINT_NLE)
                   : (uint64_t)(_mm256_cmp_epu64_mask(a, b, _MM_CMPINT_NLE) & 0xFu);
}
BP512_INL uint64_t bv256_eq_mask_evex(unsigned T, bv a, bv b)
{
    return T == 8  ? (uint64_t)_mm256_cmp_epu8_mask(a, b, _MM_CMPINT_EQ)
         : T == 16 ? (uint64_t)_mm256_cmp_epu16_mask(a, b, _MM_CMPINT_EQ)
         : T == 32 ? (uint64_t)_mm256_cmp_epu32_mask(a, b, _MM_CMPINT_EQ)
                   : (uint64_t)(_mm256_cmp_epu64_mask(a, b, _MM_CMPINT_EQ) & 0xFu);
}
BP512_INL bv512 bv512_addp(unsigned T, bv512 acc, bv512 v)
{
    if (T == 8) return _mm512_add_epi16(acc, _mm512_maddubs_epi16(v, _mm512_set1_epi8(1)));
    return bv512_addw(T, acc, v);
}
/* One 256-bit row widened to int64 with base added using 512-bit stores. */
BP512_INL void bv512_dec64_row(unsigned T, bv v, bv512 base, int64_t *out)
{
    if (T == 64) {
        _mm256_storeu_si256((__m256i *)out, _mm256_add_epi64(_mm512_castsi512_si256(base), v));
        return;
    }
    if (T == 32) {
        bv512_store(out, _mm512_add_epi64(base, _mm512_cvtepu32_epi64(v)));
        return;
    }
    __m128i h[2] = { _mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1) };
    BP_UNROLL
    for (int q = 0; q < 2; q++) {
        if (T == 16) {
            bv512_store(out + 8 * q, _mm512_add_epi64(base, _mm512_cvtepu16_epi64(h[q])));
        } else {
            bv512_store(out + 16 * q,     _mm512_add_epi64(base, _mm512_cvtepu8_epi64(h[q])));
            bv512_store(out + 16 * q + 8, _mm512_add_epi64(base, _mm512_cvtepu8_epi64(_mm_srli_si128(h[q], 8))));
        }
    }
}
/* Row r of a pair of groups starting at src0 and src1 (separated by 32 * w bytes). */
BP512_INL bv512 bp512_field_pair(const uint8_t *restrict src0, const uint8_t *restrict src1,
                                 unsigned T, unsigned w, unsigned r)
{
    unsigned bit = r * w, k = bit / T, s = bit % T;
    uint64_t ones = T == 64 ? ~UINT64_C(0) : (UINT64_C(1) << T) - 1;
    uint64_t wmask = w == 64 ? ~UINT64_C(0) : (UINT64_C(1) << w) - 1;
    bv512 cur = bv512_load_pair(src0 + 32 * (size_t)k, src1 + 32 * (size_t)k);
    if (w == T) return cur;
    if (s == 0) return bv512_and(cur, bv512_set1(T, wmask));
    if (s + w <= T) {
        bv512 v = bv512_shr_dirty(T, cur, s);
        return (s + w < T || T == 8) ? bv512_and(v, bv512_set1(T, wmask)) : v;
    }
    bv512 next = bv512_load_pair(src0 + 32 * (size_t)(k + 1), src1 + 32 * (size_t)(k + 1));
    bv512 lo = bv512_shr_dirty(T, cur, s), hi = bv512_shl_dirty(T, next, T - s);
    if (T == 8) {
        uint64_t m = ones >> s;
        return bv512_or(bv512_and(lo, bv512_set1(T, m)), bv512_and(hi, bv512_set1(T, wmask & ~m)));
    }
    return bv512_and(bv512_or(lo, hi), bv512_set1(T, wmask));
}
BP512_INL bv512 bp512_field_pair_var(const uint8_t *restrict src0, const uint8_t *restrict src1,
                                     unsigned T, unsigned w, unsigned r, bv512 wmask)
{
    unsigned bit = r * w, s = bit % T;
    size_t k0 = (size_t)(bit / T), k1 = (size_t)((bit + w - 1) / T);
    bv512 lo = bv512_shr_dirty(T, bv512_load_pair(src0 + 32 * k0, src1 + 32 * k0), s);
    bv512 hi = bv512_shl_dirty(T, bv512_load_pair(src0 + 32 * k1, src1 + 32 * k1), T - s);
    if (T == 8) {
        bv512 m = bv512_set1(8, 0xFFu >> s);
        lo = bv512_and(lo, m);
        hi = bv512_xor(hi, bv512_and(hi, m));
    }
    return bv512_and(bv512_or(lo, hi), wmask);
}

/* ------------------------------------------------------------------ NEON */
#elif defined(__aarch64__)
#include <arm_neon.h>
#define BP_HAVE_SIMD 1
#define BP_TGT
#define BP_INL static inline __attribute__((always_inline))
typedef struct { uint8x16_t a, b; } bv;

#define U16(x) vreinterpretq_u16_u8(x)
#define U32(x) vreinterpretq_u32_u8(x)
#define U64(x) vreinterpretq_u64_u8(x)
#define F16(x) vreinterpretq_u8_u16(x)
#define F32(x) vreinterpretq_u8_u32(x)
#define F64(x) vreinterpretq_u8_u64(x)
/* Applies one lane-typed q expression to both halves of a row. */
#define BP_Q2(T, f8, f16, f32, f64) \
    ((T) == 8 ? (bv){ f8(a), f8(b) } : (T) == 16 ? (bv){ f16(a), f16(b) } \
     : (T) == 32 ? (bv){ f32(a), f32(b) } : (bv){ f64(a), f64(b) })

BP_INL bv bv_load(const void *p) { return (bv){ vld1q_u8((const uint8_t *)p), vld1q_u8((const uint8_t *)p + 16) }; }
BP_INL void bv_store(void *p, bv v) { vst1q_u8((uint8_t *)p, v.a); vst1q_u8((uint8_t *)p + 16, v.b); }
BP_INL bv bv_and(bv x, bv y) { return (bv){ vandq_u8(x.a, y.a), vandq_u8(x.b, y.b) }; }
BP_INL bv bv_or(bv x, bv y) { return (bv){ vorrq_u8(x.a, y.a), vorrq_u8(x.b, y.b) }; }
BP_INL bv bv_xor(bv x, bv y) { return (bv){ veorq_u8(x.a, y.a), veorq_u8(x.b, y.b) }; }
BP_INL bv bv_zero(void) { return (bv){ vdupq_n_u8(0), vdupq_n_u8(0) }; }
BP_INL bv bv_set1(unsigned T, uint64_t x)
{
    uint8x16_t q = T == 8 ? vdupq_n_u8((uint8_t)x) : T == 16 ? F16(vdupq_n_u16((uint16_t)x))
                 : T == 32 ? F32(vdupq_n_u32((uint32_t)x)) : F64(vdupq_n_u64(x));
    return (bv){ q, q };
}
/* USHL shifts left by a positive count and right by a negative one; a count of T or more gives
 * zero. A constant count folds to USHR or SHL. */
BP_INL uint8x16_t bq_ushl(unsigned T, uint8x16_t v, int s)
{
    return T == 8 ? vshlq_u8(v, vdupq_n_s8((int8_t)s)) : T == 16 ? F16(vshlq_u16(U16(v), vdupq_n_s16((int16_t)s)))
         : T == 32 ? F32(vshlq_u32(U32(v), vdupq_n_s32(s))) : F64(vshlq_u64(U64(v), vdupq_n_s64(s)));
}
BP_INL uint8x16_t bq_shr(unsigned T, uint8x16_t v, unsigned s)
{
    if (!__builtin_constant_p(s) || s >= T) return bq_ushl(T, v, -(int)s);
    return T == 8 ? v >> vdupq_n_u8((uint8_t)s) : T == 16 ? F16(U16(v) >> vdupq_n_u16((uint16_t)s))
         : T == 32 ? F32(U32(v) >> vdupq_n_u32(s)) : F64(U64(v) >> vdupq_n_u64(s));
}
BP_INL bv bv_shr_dirty(unsigned T, bv v, unsigned s) { return (bv){ bq_shr(T, v.a, s), bq_shr(T, v.b, s) }; }
BP_INL bv bv_shl_dirty(unsigned T, bv v, unsigned s) { return (bv){ bq_ushl(T, v.a, (int)s), bq_ushl(T, v.b, (int)s) }; }
#define BP_DIRTY8 0
BP_INL bv bv_add(unsigned T, bv x, bv y)
{
#define A8(h) vaddq_u8(x.h, y.h)
#define A16(h) F16(vaddq_u16(U16(x.h), U16(y.h)))
#define A32(h) F32(vaddq_u32(U32(x.h), U32(y.h)))
#define A64(h) F64(vaddq_u64(U64(x.h), U64(y.h)))
    return BP_Q2(T, A8, A16, A32, A64);
}
BP_INL bv bv_sub(unsigned T, bv x, bv y)
{
#define S8(h) vsubq_u8(x.h, y.h)
#define S16(h) F16(vsubq_u16(U16(x.h), U16(y.h)))
#define S32(h) F32(vsubq_u32(U32(x.h), U32(y.h)))
#define S64(h) F64(vsubq_u64(U64(x.h), U64(y.h)))
    return BP_Q2(T, S8, S16, S32, S64);
}
BP_INL bv bv_addw(unsigned T, bv acc, bv v)
{
#define W8(h) F32(vpadalq_u16(U32(acc.h), vpaddlq_u8(v.h)))
#define W16(h) F32(vpadalq_u16(U32(acc.h), U16(v.h)))
#define W32(h) F64(vpadalq_u32(U64(acc.h), U32(v.h)))
#define W64(h) F64(vaddq_u64(U64(acc.h), U64(v.h)))
    return BP_Q2(T, W8, W16, W32, W64);
}
BP_INL uint64_t bv_acc_total(unsigned T, bv acc)
{
    if (T <= 16) return vaddlvq_u32(U32(acc.a)) + vaddlvq_u32(U32(acc.b));
    return vaddvq_u64(vaddq_u64(U64(acc.a), U64(acc.b)));
}
BP_INL bv bv_gt(unsigned T, unsigned w, bv x, bv y)
{
    (void)w;
#define G8(h) vcgtq_u8(x.h, y.h)
#define G16(h) F16(vcgtq_u16(U16(x.h), U16(y.h)))
#define G32(h) F32(vcgtq_u32(U32(x.h), U32(y.h)))
#define G64(h) F64(vcgtq_u64(U64(x.h), U64(y.h)))
    return BP_Q2(T, G8, G16, G32, G64);
}
BP_INL bv bv_eq(unsigned T, bv x, bv y)
{
#define E8(h) vceqq_u8(x.h, y.h)
#define E16(h) F16(vceqq_u16(U16(x.h), U16(y.h)))
#define E32(h) F32(vceqq_u32(U32(x.h), U32(y.h)))
#define E64(h) F64(vceqq_u64(U64(x.h), U64(y.h)))
    return BP_Q2(T, E8, E16, E32, E64);
}
/* Adds neighbouring lanes and accumulates them in lanes of twice the width. */
BP_INL bv bv_addp(unsigned T, bv acc, bv v)
{
    if (T == 8) return (bv){ F16(vpadalq_u8(U16(acc.a), v.a)), F16(vpadalq_u8(U16(acc.b), v.b)) };
    return bv_addw(T, acc, v);
}
BP_INL uint64_t bv_mask64(unsigned T, const bv *p)
{
    uint8x16_t q[4];   /* 64 predicate bytes */
    BP_UNROLL
    for (int j = 0; j < 4; j++) {
        if (T == 8) { q[j] = (j & 1) ? p[j / 2].b : p[j / 2].a; continue; }
        if (T == 16) { q[j] = vuzp1q_u8(p[j].a, p[j].b); continue; }
        if (T == 32) {
            q[j] = vuzp1q_u8(F16(vuzp1q_u16(U16(p[2 * j].a), U16(p[2 * j].b))),
                             F16(vuzp1q_u16(U16(p[2 * j + 1].a), U16(p[2 * j + 1].b))));
            continue;
        }
        uint32x4_t d[4];
        BP_UNROLL
        for (int k = 0; k < 4; k++) d[k] = vuzp1q_u32(U32(p[4 * j + k].a), U32(p[4 * j + k].b));
        q[j] = vuzp1q_u8(F16(vuzp1q_u16(vreinterpretq_u16_u32(d[0]), vreinterpretq_u16_u32(d[1]))),
                         F16(vuzp1q_u16(vreinterpretq_u16_u32(d[2]), vreinterpretq_u16_u32(d[3]))));
    }
    const uint8x16_t bits = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    uint8x16_t x = vpaddq_u8(vandq_u8(q[0], bits), vandq_u8(q[1], bits));
    uint8x16_t y = vpaddq_u8(vandq_u8(q[2], bits), vandq_u8(q[3], bits));
    x = vpaddq_u8(x, y);
    return vgetq_lane_u64(U64(vpaddq_u8(x, x)), 0);
}
BP_INL void bv_dec64(unsigned T, bv v, bv base, int64_t *out)
{
    uint64x2_t vb = U64(base.a);
    uint64_t *o = (uint64_t *)out;
    BP_UNROLL
    for (int q = 0; q < 2; q++) {
        uint8x16_t x = q ? v.b : v.a;
        if (T == 64) { vst1q_u64(o + 2 * q, vaddq_u64(vb, U64(x))); continue; }
        uint32x4_t s[4];
        int ns = 1;
        s[0] = U32(x);
        if (T == 8) {
            uint16x8_t l = vmovl_u8(vget_low_u8(x)), h = vmovl_high_u8(x);
            s[0] = vmovl_u16(vget_low_u16(l)); s[1] = vmovl_high_u16(l);
            s[2] = vmovl_u16(vget_low_u16(h)); s[3] = vmovl_high_u16(h);
            ns = 4;
        } else if (T == 16) {
            s[0] = vmovl_u16(vget_low_u16(U16(x))); s[1] = vmovl_high_u16(U16(x));
            ns = 2;
        }
        BP_UNROLL
        for (int j = 0; j < ns; j++) {
            vst1q_u64(o + 4 * (ns * q + j), vaddw_u32(vb, vget_low_u32(s[j])));
            vst1q_u64(o + 4 * (ns * q + j) + 2, vaddw_high_u32(vb, s[j]));
        }
    }
}
#endif

#if BP_HAVE_SIMD
/* Row r of a group whose w words start at src: the w-bit field at bit r * w of every lane.
 * With constant arguments this is one load at most (words are shared between rows and kept in
 * registers), one shift and one AND, or two shifts, an OR and an AND where the field crosses
 * into the next word. */
BP_INL bv bp_field(const uint8_t *restrict src, unsigned T, unsigned w, unsigned r)
{
    unsigned bit = r * w, k = bit / T, s = bit % T;
    uint64_t ones = T == 64 ? ~UINT64_C(0) : (UINT64_C(1) << T) - 1;
    uint64_t wmask = w == 64 ? ~UINT64_C(0) : (UINT64_C(1) << w) - 1;
    bv cur = bv_load(src + 32 * (size_t)k);
    if (w == T) return cur;
    if (s == 0) return bv_and(cur, bv_set1(T, wmask));
    if (s + w <= T) {
        bv v = bv_shr_dirty(T, cur, s);
        return (s + w < T || (BP_DIRTY8 && T == 8)) ? bv_and(v, bv_set1(T, wmask)) : v;
    }
    bv next = bv_load(src + 32 * (size_t)(k + 1));
    bv lo = bv_shr_dirty(T, cur, s), hi = bv_shl_dirty(T, next, T - s);
    if (BP_DIRTY8 && T == 8) {
        uint64_t m = ones >> s;
        return bv_or(bv_and(lo, bv_set1(T, m)), bv_and(hi, bv_set1(T, wmask & ~m)));
    }
    return bv_and(bv_or(lo, hi), bv_set1(T, wmask));
}

/* The same field with w, and so every shift, known only at run time. The word of the field's
 * last bit is read whether or not it differs from the first; where it does not, or where s is
 * 0, what it contributes lies at bit w or above and the mask removes it. Never reads past the
 * group. */
BP_INL bv bp_field_var(const uint8_t *restrict src, unsigned T, unsigned w, unsigned r, bv wmask)
{
    unsigned bit = r * w, s = bit % T;
    bv lo = bv_shr_dirty(T, bv_load(src + 32 * (size_t)(bit / T)), s);
    bv hi = bv_shl_dirty(T, bv_load(src + 32 * (size_t)((bit + w - 1) / T)), T - s);
    if (BP_DIRTY8 && T == 8) {
        bv m = bv_set1(8, 0xFFu >> s);
        lo = bv_and(lo, m);
        hi = bv_xor(hi, bv_and(hi, m));
    }
    return bv_and(bv_or(lo, hi), wmask);
}

/* Two accumulators, taken in turn: one would make every widening add wait for the last (three cycles for UADALP on the M1 Pro). */
typedef struct { bv part, acc[2], pend[16]; } bp_state;

/* Feeds row r of a group, holding residuals of at most w bits, to the operation. */
BP_INL void bp_sink(bp_state *st, const bp_ctx *c, bv v, unsigned T, unsigned w, int op,
                    bv k, uint64_t *restrict words, int64_t *restrict out, uint8_t *restrict raw,
                    unsigned r)
{
    unsigned L = 256 / T, R = T / 4;
    if (op == BP_SUM) {
        /* 2^(T - w) residuals add up without leaving their lanes, so the widening is paid once
         * per that many rows, and once per group for most widths. */
        unsigned run = T - w >= 6 ? 64 : 1u << (T - w);
        bv *acc = &st->acc[(r / run) & 1];
        if (T == 64) { *acc = bv_add(64, *acc, v); return; }
        if (run == 1) { *acc = bv_addw(T, *acc, v); return; }
        st->part = r % run == 0 ? v : bv_add(T, st->part, v);
        if (r % run == run - 1 || r == T - 1) *acc = bv_addw(T, *acc, st->part);
    } else if (op == BP_GT || op == BP_EQ) {
        st->pend[r % R] = op == BP_GT ? bv_gt(T, w, v, k) : bv_eq(T, v, k);
        if (r % R == R - 1) words[r / R] = bv_mask64(T, st->pend) ^ c->inv;
    } else if (op == BP_RANGE) {
        /* Unsigned (v - lo) > (hi - lo - 1) is TRUE outside [lo, hi); XOR with ~inv flips it to
         * inside when inv == 0 and leaves outside when inv == ~0ULL. Pass T so wrapping uses the
         * unsigned bias on AVX2. */
        bv diff = bv_sub(T, v, bv_set1(T, c->base));
        st->pend[r % R] = bv_gt(T, T, diff, k);
        if (r % R == R - 1) words[r / R] = bv_mask64(T, st->pend) ^ ~c->inv;
    } else if (op == BP_DEC64) {
        bv_dec64(T, v, k, out + (size_t)r * L);
    } else {
        bv_store(raw + 32 * (size_t)r, v);
    }
}

BP_INL uint64_t bp_finish(const bp_state *st, unsigned T, int op)
{
    return op == BP_SUM ? bv_acc_total(T, st->acc[0]) + bv_acc_total(T, st->acc[1]) : 0;
}

BP_INL bv bp_operand(const bp_ctx *c, unsigned T, int op)
{
    return op == BP_DEC64 ? bv_set1(64, (uint64_t)c->base) : bv_set1(T, c->thr);
}

/* One kernel: `groups` groups of 256 values, w a constant. */
BP_INL void bp_kernel(const uint8_t *restrict src, size_t groups, bp_ctx *c, unsigned T, unsigned w, int op)
{
    bp_state st;
    st.acc[0] = st.acc[1] = st.part = bv_zero();
    bv k = bp_operand(c, T, op);
    uint64_t *words = c->words; int64_t *out = c->out; uint8_t *raw = c->raw;
    for (size_t g = 0; g < groups; g++) {
        BP_UNROLL
        for (unsigned r = 0; r < T; r++)
            bp_sink(&st, c, bp_field(src, T, w, r), T, w, op, k, words, out, raw, r);
        src += 32 * (size_t)w;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) words += 4;
        if (op == BP_DEC64) out += 256;
        if (op == BP_UNPACK) raw += 32 * (size_t)T;
    }
    c->result = bp_finish(&st, T, op);
}

/* The same with w known only at run time. The rows of one mask word are unrolled, nothing else. */
BP_INL void bp_kernel_var(const uint8_t *restrict src, size_t groups, bp_ctx *c, unsigned T, unsigned w, int op)
{
    bp_state st;
    st.acc[0] = st.acc[1] = st.part = bv_zero();
    unsigned R = T / 4;
    bv k = bp_operand(c, T, op), wmask = bv_set1(T, w == 64 ? ~UINT64_C(0) : (UINT64_C(1) << w) - 1);
    bv vlo = bv_set1(T, c->base);
    uint64_t *words = c->words; int64_t *out = c->out; uint8_t *raw = c->raw;
    for (size_t g = 0; g < groups; g++) {
        for (unsigned r0 = 0; r0 < T; r0 += R)
            BP_UNROLL
            for (unsigned j = 0; j < R; j++) {
                bv v = bp_field_var(src, T, w, r0 + j, wmask);
                /* T stands in for w: no claim is made about spare bits. */
                if (op == BP_GT || op == BP_EQ) {
                    st.pend[j] = op == BP_GT ? bv_gt(T, T, v, k) : bv_eq(T, v, k);
                    if (j == R - 1) words[r0 / R] = bv_mask64(T, st.pend) ^ c->inv;
                } else if (op == BP_RANGE) {
                    st.pend[j] = bv_gt(T, T, bv_sub(T, v, vlo), k);
                    if (j == R - 1) words[r0 / R] = bv_mask64(T, st.pend) ^ ~c->inv;
                } else {
                    bp_sink(&st, c, v, T, T, op, k, words, out, raw, r0 + j);
                }
            }
        src += 32 * (size_t)w;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) words += 4;
        if (op == BP_DEC64) out += 256;
        if (op == BP_UNPACK) raw += 32 * (size_t)T;
    }
    c->result = bp_finish(&st, T, op);
}

/* An operation over already unpacked T-bit rows. `w` bounds the residuals and is a constant. */
BP_INL void bp_kernel_rows(const uint8_t *restrict rows, size_t groups, bp_ctx *c, unsigned T, unsigned w, int op)
{
    bp_state st;
    st.acc[0] = st.acc[1] = st.part = bv_zero();
    bv k = bp_operand(c, T, op);
    uint64_t *words = c->words; int64_t *out = c->out;
    for (size_t g = 0; g < groups; g++) {
        BP_UNROLL
        for (unsigned r = 0; r < T; r++)
            bp_sink(&st, c, bv_load(rows + 32 * (size_t)r), T, w, op, k, words, out, NULL, r);
        rows += 32 * (size_t)T;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) words += 4;
        if (op == BP_DEC64) out += 256;
    }
    c->result = bp_finish(&st, T, op);
}

/* Over unpacked T-bit rows r_0 .. r_(N-1), N = 256 * groups: returns sum of (N - k) * r_k and
 * sets *plain to sum of r_k.
 *
 * Lane l of row q holds k = L * q + l, and N - k = L * (rows - q) - l. Adding a running column
 * total once per row counts every value (rows - q) times. The l * r_k that is then too much
 * needs the column totals alone. Neighbouring lanes are added to widen them, so the totals are
 * of pairs, and `odd` holds the second lane of each. At four groups or fewer the widest total,
 * for T = 16, is 2080 * 2 * 65535, inside 32 bits. */
BP_INL uint64_t bp_weighted_rows(const uint8_t *restrict rows, size_t groups, unsigned T, uint64_t *plain)
{
    bv col = bv_zero(), odd = bv_zero(), tot = bv_zero();
    unsigned L = 256 / T;
    for (size_t g = 0; g < groups; g++) {
        BP_UNROLL
        for (unsigned r = 0; r < T; r++) {
            bv v = bv_load(rows + 32 * (size_t)r);
            if (T == 64) { col = bv_add(64, col, v); tot = bv_add(64, tot, col); continue; }
            col = bv_addp(T, col, v);
            odd = bv_add(2 * T, odd, bv_shr_dirty(2 * T, v, T));
            tot = T == 8 ? bv_addp(16, tot, col) : bv_add(2 * T, tot, col);
        }
        rows += 32 * (size_t)T;
    }
    uint64_t whole = 0, over = 0, total = 0;
    if (T == 8) {
        uint16_t c[16], o[16]; uint32_t t[8];
        bv_store(c, col); bv_store(o, odd); bv_store(t, tot);
        for (unsigned j = 0; j < 16; j++) { total += c[j]; over += 2 * j * (uint64_t)c[j] + o[j]; }
        for (unsigned j = 0; j < 8; j++) whole += t[j];
    } else if (T == 16) {
        uint32_t c[8], o[8], t[8];
        bv_store(c, col); bv_store(o, odd); bv_store(t, tot);
        for (unsigned j = 0; j < 8; j++) { total += c[j]; whole += t[j]; over += 2 * j * (uint64_t)c[j] + o[j]; }
    } else {
        uint64_t c[4], o[4], t[4];
        bv_store(c, col); bv_store(o, odd); bv_store(t, tot);
        for (unsigned j = 0; j < 4; j++) {
            total += c[j]; whole += t[j];
            over += T == 64 ? j * c[j] : 2 * j * c[j] + o[j];
        }
    }
    *plain = total;
    return L * whole - over;
}

/* out[k] = base + step * k + (r_0 + ... + r_k), modulo 2^64, from unpacked T-bit rows whose
 * total stays below 2^32. The running total is kept in 32-bit lanes. */
BP_INL void bp_prefix_rows(const uint8_t *restrict rows, size_t n, unsigned T, uint64_t base, uint64_t step,
                           int64_t *restrict out)
{
#if defined(__x86_64__)
    const __m256i last = _mm256_set1_epi32(7), inc = _mm256_set1_epi64x((long long)(8 * step));
    __m256i carry = _mm256_setzero_si256();
    __m256i lo = _mm256_setr_epi64x((long long)base, (long long)(base + step), (long long)(base + 2 * step),
                                    (long long)(base + 3 * step));
    __m256i hi = _mm256_add_epi64(lo, _mm256_set1_epi64x((long long)(4 * step)));
    for (size_t i = 0; i < n; i += 8) {
        const uint8_t *p = rows + i * (T / 8);
        __m256i x = T == 8 ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p))
                  : T == 16 ? _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)) : bv_load(p);
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4));
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
        /* The low half's total is added to the whole high half. */
        x = _mm256_add_epi32(x, _mm256_shuffle_epi32(_mm256_permute2x128_si256(x, x, 0x08), 0xFF));
        __m256i y = _mm256_add_epi32(x, carry);
        carry = _mm256_add_epi32(carry, _mm256_permutevar8x32_epi32(x, last));
        bv_store(out + i, _mm256_add_epi64(lo, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(y))));
        bv_store(out + i + 4, _mm256_add_epi64(hi, _mm256_cvtepu32_epi64(_mm256_extracti128_si256(y, 1))));
        lo = _mm256_add_epi64(lo, inc);
        hi = _mm256_add_epi64(hi, inc);
    }
#else
    const uint32x4_t zero = vdupq_n_u32(0);
    const uint64x2_t two = vdupq_n_u64(2 * step), inc = vdupq_n_u64(8 * step);
    uint32x4_t carry = zero;
    uint64x2_t at[4];
    at[0] = vcombine_u64(vcreate_u64(base), vcreate_u64(base + step));
    for (int j = 1; j < 4; j++) at[j] = vaddq_u64(at[j - 1], two);
    for (size_t i = 0; i < n; i += 8) {
        const uint8_t *p = rows + i * (T / 8);
        uint32x4_t a, b;
        if (T == 32) {
            a = U32(vld1q_u8(p));
            b = U32(vld1q_u8(p + 16));
        } else {
            uint16x8_t h = T == 8 ? vmovl_u8(vld1_u8(p)) : U16(vld1q_u8(p));
            a = vmovl_u16(vget_low_u16(h));
            b = vmovl_high_u16(h);
        }
        a = vaddq_u32(a, vextq_u32(zero, a, 3));
        b = vaddq_u32(b, vextq_u32(zero, b, 3));
        a = vaddq_u32(a, vextq_u32(zero, a, 2));
        b = vaddq_u32(b, vextq_u32(zero, b, 2));
        b = vaddq_u32(b, vdupq_laneq_u32(a, 3));
        a = vaddq_u32(a, carry);
        uint32x4_t next = vaddq_u32(carry, vdupq_laneq_u32(b, 3));
        b = vaddq_u32(b, carry);
        carry = next;
        uint64_t *o = (uint64_t *)out + i;
        vst1q_u64(o, vaddw_u32(at[0], vget_low_u32(a)));
        vst1q_u64(o + 2, vaddw_high_u32(at[1], a));
        vst1q_u64(o + 4, vaddw_u32(at[2], vget_low_u32(b)));
        vst1q_u64(o + 6, vaddw_high_u32(at[3], b));
        for (int j = 0; j < 4; j++) at[j] = vaddq_u64(at[j], inc);
    }
#endif
}
#if defined(__x86_64__)
typedef struct { bv512 part, acc[2]; uint64_t wlo, whi; } bp512_state;

BP512_INL void bp512_sink_pair(bp512_state *st, const bp_ctx *c, bv512 v, unsigned T, unsigned w,
                               int op, bv512 k, bv512 vlo, uint64_t *restrict words,
                               int64_t *restrict out, uint8_t *restrict raw, unsigned r)
{
    unsigned L = 256 / T, R = T / 4;
    if (op == BP_SUM) {
        unsigned run = T - w >= 6 ? 64 : 1u << (T - w);
        bv512 *acc = &st->acc[(r / run) & 1];
        if (T == 64) { *acc = bv512_add(64, *acc, v); return; }
        if (run == 1) { *acc = bv512_addw(T, *acc, v); return; }
        st->part = r % run == 0 ? v : bv512_add(T, st->part, v);
        if (r % run == run - 1 || r == T - 1) *acc = bv512_addw(T, *acc, st->part);
    } else if (op == BP_GT || op == BP_EQ || op == BP_RANGE) {
        uint64_t mk = op == BP_GT ? bv512_gt_mask(T, v, k)
                    : op == BP_EQ ? bv512_eq_mask(T, v, k)
                                  : bv512_gt_mask(T, bv512_sub(T, v, vlo), k);
        uint64_t half_bits = L;
        uint64_t half_mask = half_bits == 64 ? ~UINT64_C(0) : (UINT64_C(1) << half_bits) - 1;
        unsigned slot = r % R;
        if (slot == 0) {
            st->wlo = mk & half_mask;
            st->whi = (mk >> half_bits) & half_mask;
        } else {
            st->wlo |= (mk & half_mask) << (slot * half_bits);
            st->whi |= ((mk >> half_bits) & half_mask) << (slot * half_bits);
        }
        if (slot == R - 1) {
            uint64_t flip = op == BP_RANGE ? ~c->inv : c->inv;
            words[r / R] = st->wlo ^ flip;
            words[4 + r / R] = st->whi ^ flip;
        }
    } else if (op == BP_DEC64) {
        bv512_dec64_row(T, _mm512_castsi512_si256(v), k, out + (size_t)r * L);
        bv512_dec64_row(T, _mm512_extracti64x4_epi64(v, 1), k, out + 256 + (size_t)r * L);
    } else {
        bv512_store_pair(raw + 32 * (size_t)r, raw + 32 * (size_t)(T + r), v);
    }
}

BP512_INL uint64_t bp512_finish(const bp512_state *st, unsigned T, int op)
{
    return op == BP_SUM ? bv512_acc_total(T, st->acc[0]) + bv512_acc_total(T, st->acc[1]) : 0;
}

BP512_INL bv512 bp512_operand(const bp_ctx *c, unsigned T, int op)
{
    return op == BP_DEC64 ? bv512_set1(64, (uint64_t)c->base) : bv512_set1(T, c->thr);
}

/* Single-group EVEX fallback for an odd group count: still uses direct k-register compares and
 * 512-bit widened stores. */
BP512_INL void bp512_kernel_one(const uint8_t *restrict src, bp_ctx *c, unsigned T, unsigned w, int op,
                                bv512 k512, bv k, bv vlo, uint64_t *words, int64_t *out, uint8_t *raw,
                                uint64_t *acc_out)
{
    unsigned L = 256 / T, R = T / 4;
    bv acc0 = bv_zero(), acc1 = bv_zero(), part = bv_zero();
    uint64_t word = 0;
    BP_UNROLL
    for (unsigned r = 0; r < T; r++) {
        bv v = bp_field(src, T, w, r);
        if (op == BP_SUM) {
            unsigned run = T - w >= 6 ? 64 : 1u << (T - w);
            bv *acc = ((r / run) & 1) ? &acc1 : &acc0;
            if (T == 64) { *acc = bv_add(64, *acc, v); }
            else if (run == 1) { *acc = bv_addw(T, *acc, v); }
            else {
                part = r % run == 0 ? v : bv_add(T, part, v);
                if (r % run == run - 1 || r == T - 1) *acc = bv_addw(T, *acc, part);
            }
        } else if (op == BP_GT || op == BP_EQ || op == BP_RANGE) {
            uint64_t mk = op == BP_GT ? bv256_gt_mask_evex(T, v, k)
                        : op == BP_EQ ? bv256_eq_mask_evex(T, v, k)
                                      : bv256_gt_mask_evex(T, bv_sub(T, v, vlo), k);
            unsigned slot = r % R;
            word = slot == 0 ? mk : (word | (mk << (slot * L)));
            if (slot == R - 1) words[r / R] = word ^ (op == BP_RANGE ? ~c->inv : c->inv);
        } else if (op == BP_DEC64) {
            bv512_dec64_row(T, v, k512, out + (size_t)r * L);
        } else {
            bv_store(raw + 32 * (size_t)r, v);
        }
    }
    if (op == BP_SUM) *acc_out += bv_acc_total(T, acc0) + bv_acc_total(T, acc1);
}

BP512_INL void bp512_kernel_one_var(const uint8_t *restrict src, bp_ctx *c, unsigned T, unsigned w, int op,
                                    bv512 k512, bv k, bv vlo, bv wmask, uint64_t *words, int64_t *out,
                                    uint8_t *raw, uint64_t *acc_out)
{
    unsigned L = 256 / T, R = T / 4;
    bv acc0 = bv_zero(), acc1 = bv_zero();
    for (unsigned r0 = 0; r0 < T; r0 += R) {
        uint64_t word = 0;
        BP_UNROLL
        for (unsigned j = 0; j < R; j++) {
            unsigned r = r0 + j;
            bv v = bp_field_var(src, T, w, r, wmask);
            if (op == BP_SUM) {
                bv *acc = (r & 1) ? &acc1 : &acc0;
                *acc = T == 64 ? bv_add(64, *acc, v) : bv_addw(T, *acc, v);
            } else if (op == BP_GT || op == BP_EQ || op == BP_RANGE) {
                uint64_t mk = op == BP_GT ? bv256_gt_mask_evex(T, v, k)
                            : op == BP_EQ ? bv256_eq_mask_evex(T, v, k)
                                          : bv256_gt_mask_evex(T, bv_sub(T, v, vlo), k);
                word = j == 0 ? mk : (word | (mk << (j * L)));
                if (j == R - 1) words[r0 / R] = word ^ (op == BP_RANGE ? ~c->inv : c->inv);
            } else if (op == BP_DEC64) {
                bv512_dec64_row(T, v, k512, out + (size_t)r * L);
            } else {
                bv_store(raw + 32 * (size_t)r, v);
            }
        }
    }
    if (op == BP_SUM) *acc_out += bv_acc_total(T, acc0) + bv_acc_total(T, acc1);
}

/* AVX-512 kernel for `groups` groups of 256 values, `w` a compile-time constant. */
BP512_INL void bp512_kernel(const uint8_t *restrict src, size_t groups, bp_ctx *c, unsigned T, unsigned w, int op)
{
    bp512_state st;
    st.acc[0] = st.acc[1] = st.part = bv512_zero();
    st.wlo = st.whi = 0;
    bv512 k = bp512_operand(c, T, op), vlo = bv512_set1(T, c->base);
    uint64_t *words = c->words; int64_t *out = c->out; uint8_t *raw = c->raw;
    size_t g = 0;
    for (; g + 1 < groups; g += 2) {
        const uint8_t *s0 = src, *s1 = src + 32 * (size_t)w;
        BP_UNROLL
        for (unsigned r = 0; r < T; r++)
            bp512_sink_pair(&st, c, bp512_field_pair(s0, s1, T, w, r), T, w, op, k, vlo, words, out, raw, r);
        src += 64 * (size_t)w;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) words += 8;
        if (op == BP_DEC64) out += 512;
        if (op == BP_UNPACK) raw += 64 * (size_t)T;
    }
    uint64_t total = bp512_finish(&st, T, op);
    if (g < groups) {
        bp512_kernel_one(src, c, T, w, op, k, _mm512_castsi512_si256(k), _mm512_castsi512_si256(vlo),
                         words, out, raw, &total);
    }
    c->result = total;
}

/* AVX-512 kernel for run-time width `w` (used for 33..64 bit columns). */
BP512_INL void bp512_kernel_var(const uint8_t *restrict src, size_t groups, bp_ctx *c, unsigned T, unsigned w, int op)
{
    bp512_state st;
    st.acc[0] = st.acc[1] = st.part = bv512_zero();
    st.wlo = st.whi = 0;
    unsigned R = T / 4;
    bv512 k = bp512_operand(c, T, op);
    bv512 wmask = bv512_set1(T, w == 64 ? ~UINT64_C(0) : (UINT64_C(1) << w) - 1);
    bv512 vlo = bv512_set1(T, c->base);
    uint64_t *words = c->words; int64_t *out = c->out; uint8_t *raw = c->raw;
    size_t g = 0;
    for (; g + 1 < groups; g += 2) {
        const uint8_t *s0 = src, *s1 = src + 32 * (size_t)w;
        for (unsigned r0 = 0; r0 < T; r0 += R) {
            BP_UNROLL
            for (unsigned j = 0; j < R; j++) {
                bv512 v = bp512_field_pair_var(s0, s1, T, w, r0 + j, wmask);
                bp512_sink_pair(&st, c, v, T, T, op, k, vlo, words, out, raw, r0 + j);
            }
        }
        src += 64 * (size_t)w;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) words += 8;
        if (op == BP_DEC64) out += 512;
        if (op == BP_UNPACK) raw += 64 * (size_t)T;
    }
    uint64_t total = bp512_finish(&st, T, op);
    if (g < groups) {
        bp512_kernel_one_var(src, c, T, w, op, k, _mm512_castsi512_si256(k),
                             _mm512_castsi512_si256(vlo), _mm512_castsi512_si256(wmask),
                             words, out, raw, &total);
    }
    c->result = total;
}

/* AVX-512 operation over contiguous unpacked T-bit rows (two consecutive rows per zmm load). */
BP512_INL void bp512_kernel_rows(const uint8_t *restrict rows, size_t groups, bp_ctx *c, unsigned T, int op)
{
    unsigned L = 256 / T, R = T / 4;
    bv512 k = bp512_operand(c, T, op), vlo = bv512_set1(T, c->base);
    uint64_t *words = c->words; int64_t *out = c->out;
    uint64_t flip = op == BP_RANGE ? ~c->inv : c->inv;
    for (size_t g = 0; g < groups; g++) {
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) {
            BP_UNROLL
            for (unsigned r = 0; r < T; r += R) {
                uint64_t word = 0;
                BP_UNROLL
                for (unsigned j = 0; j < R; j += 2) {
                    bv512 v = bv512_load(rows + 32 * (size_t)(r + j));
                    uint64_t mk = op == BP_GT ? bv512_gt_mask(T, v, k)
                                : op == BP_EQ ? bv512_eq_mask(T, v, k)
                                              : bv512_gt_mask(T, bv512_sub(T, v, vlo), k);
                    word |= mk << (j * L);
                }
                words[r / R] = word ^ flip;
            }
            words += 4;
        } else if (op == BP_DEC64) {
            BP_UNROLL
            for (unsigned r = 0; r < T; r += 2) {
                bv512 v = bv512_load(rows + 32 * (size_t)r);
                bv512_dec64_row(T, _mm512_castsi512_si256(v), k, out + (size_t)r * L);
                bv512_dec64_row(T, _mm512_extracti64x4_epi64(v, 1), k, out + (size_t)(r + 1) * L);
            }
            out += 256;
        }
        rows += 32 * (size_t)T;
    }
    c->result = 0;
}

/* AVX-512 prefix sum over unpacked T-bit rows with 512-bit 8-lane int64 stores. */
BP512_INL void bp512_prefix_rows(const uint8_t *restrict rows, size_t n, unsigned T, uint64_t base, uint64_t step,
                                 int64_t *restrict out)
{
    const __m256i last = _mm256_set1_epi32(7);
    const __m512i inc = _mm512_set1_epi64((long long)(8 * step));
    __m256i carry = _mm256_setzero_si256();
    __m512i at = _mm512_setr_epi64(
        (long long)base, (long long)(base + step), (long long)(base + 2 * step), (long long)(base + 3 * step),
        (long long)(base + 4 * step), (long long)(base + 5 * step), (long long)(base + 6 * step), (long long)(base + 7 * step));
    for (size_t i = 0; i < n; i += 8) {
        const uint8_t *p = rows + i * (T / 8);
        __m256i x = T == 8 ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p))
                  : T == 16 ? _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p))
                  : _mm256_loadu_si256((const __m256i *)p);
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4));
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
        x = _mm256_add_epi32(x, _mm256_shuffle_epi32(_mm256_permute2x128_si256(x, x, 0x08), 0xFF));
        __m256i y = _mm256_add_epi32(x, carry);
        carry = _mm256_add_epi32(carry, _mm256_permutevar8x32_epi32(x, last));
        _mm512_storeu_si512(out + i, _mm512_add_epi64(at, _mm512_cvtepu32_epi64(y)));
        at = _mm512_add_epi64(at, inc);
    }
}
#endif
#endif /* BP_HAVE_SIMD */

typedef void (*bp_fn)(const uint8_t *src, size_t groups, bp_ctx *c);
#define BP_EACH_W32(X) X(8,1) X(8,2) X(8,3) X(8,4) X(8,5) X(8,6) X(8,7) X(8,8) \
    X(16,9) X(16,10) X(16,11) X(16,12) X(16,13) X(16,14) X(16,15) X(16,16) \
    X(32,17) X(32,18) X(32,19) X(32,20) X(32,21) X(32,22) X(32,23) X(32,24) \
    X(32,25) X(32,26) X(32,27) X(32,28) X(32,29) X(32,30) X(32,31) X(32,32)
#endif
