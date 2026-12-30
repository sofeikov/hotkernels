/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) bitpacked boolean mask kernels.
 *
 * Design rules:
 * - LSB-first bit order inside 64-bit words: element `64 * i + k` is `(words[i] >> k) & 1`.
 * - Every producer zeroes trailing padding bits past `n` in `words[nwords - 1]`.
 * - Floating-point comparisons never raise FE_INVALID on quiet NaNs (AVX2 uses *_OQ / _CMP_NEQ_UQ).
 * - Unary FP predicates inspect IEEE-754 bits directly so even signalling NaNs never trap.
 */
#include "_bitmask.h"

#include <fenv.h>
#include <math.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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

#define BM_AVX512_TGT __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))
#endif

/* Bit-weight vector {1, 2, 4, 8, 16, 32, 64, 128} repeated twice for NEON pack/unpack. */
#if defined(__aarch64__)
static inline uint64_t
neon_pack_64_u8_masks(uint8x16_t c0, uint8x16_t c1, uint8x16_t c2, uint8x16_t c3)
{
    static const uint8_t weights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    uint8x16_t w = vld1q_u8(weights);
    uint8x16_t m0 = vandq_u8(c0, w);
    uint8x16_t m1 = vandq_u8(c1, w);
    uint8x16_t m2 = vandq_u8(c2, w);
    uint8x16_t m3 = vandq_u8(c3, w);
    uint8x16_t p0 = vpaddq_u8(m0, m1);
    uint8x16_t p1 = vpaddq_u8(m2, m3);
    uint8x16_t q0 = vpaddq_u8(p0, p1);
    uint8x16_t r = vpaddq_u8(q0, q0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(r), 0);
}

static inline uint8x16_t
neon_narrow_16x64(
    uint64x2_t r0, uint64x2_t r1, uint64x2_t r2, uint64x2_t r3,
    uint64x2_t r4, uint64x2_t r5, uint64x2_t r6, uint64x2_t r7)
{
    uint32x4_t u0 = vuzp1q_u32(vreinterpretq_u32_u64(r0), vreinterpretq_u32_u64(r1));
    uint32x4_t u1 = vuzp1q_u32(vreinterpretq_u32_u64(r2), vreinterpretq_u32_u64(r3));
    uint32x4_t u2 = vuzp1q_u32(vreinterpretq_u32_u64(r4), vreinterpretq_u32_u64(r5));
    uint32x4_t u3 = vuzp1q_u32(vreinterpretq_u32_u64(r6), vreinterpretq_u32_u64(r7));
    uint16x8_t v0 = vuzp1q_u16(vreinterpretq_u16_u32(u0), vreinterpretq_u16_u32(u1));
    uint16x8_t v1 = vuzp1q_u16(vreinterpretq_u16_u32(u2), vreinterpretq_u16_u32(u3));
    return vuzp1q_u8(vreinterpretq_u8_u16(v0), vreinterpretq_u8_u16(v1));
}

static inline uint8x16_t
neon_narrow_16x32(uint32x4_t a0, uint32x4_t a1, uint32x4_t a2, uint32x4_t a3)
{
    uint16x8_t v0 = vuzp1q_u16(vreinterpretq_u16_u32(a0), vreinterpretq_u16_u32(a1));
    uint16x8_t v1 = vuzp1q_u16(vreinterpretq_u16_u32(a2), vreinterpretq_u16_u32(a3));
    return vuzp1q_u8(vreinterpretq_u8_u16(v0), vreinterpretq_u8_u16(v1));
}

static inline uint64_t
neon_pack_64bytes(const uint8_t *src)
{
    uint8x16_t ff = vdupq_n_u8(0xff);
    return neon_pack_64_u8_masks(
        vtstq_u8(vld1q_u8(src), ff),
        vtstq_u8(vld1q_u8(src + 16), ff),
        vtstq_u8(vld1q_u8(src + 32), ff),
        vtstq_u8(vld1q_u8(src + 48), ff)
    );
}

static inline void
neon_unpack_64bits(uint64_t word, uint8_t *dst)
{
    static const uint8_t masks[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t m = vld1q_u8(masks);
    uint8x16_t one = vdupq_n_u8(1);
    uint8_t b[8];
    memcpy(b, &word, 8);
    uint8x16_t v01 = vcombine_u8(vdup_n_u8(b[0]), vdup_n_u8(b[1]));
    uint8x16_t v23 = vcombine_u8(vdup_n_u8(b[2]), vdup_n_u8(b[3]));
    uint8x16_t v45 = vcombine_u8(vdup_n_u8(b[4]), vdup_n_u8(b[5]));
    uint8x16_t v67 = vcombine_u8(vdup_n_u8(b[6]), vdup_n_u8(b[7]));
    vst1q_u8(dst, vandq_u8(vtstq_u8(v01, m), one));
    vst1q_u8(dst + 16, vandq_u8(vtstq_u8(v23, m), one));
    vst1q_u8(dst + 32, vandq_u8(vtstq_u8(v45, m), one));
    vst1q_u8(dst + 48, vandq_u8(vtstq_u8(v67, m), one));
}
#endif

#if defined(__x86_64__)
__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline uint64_t
avx2_pack_64bytes(const uint8_t *src)
{
    __m256i zero = _mm256_setzero_si256();
    __m256i lo = _mm256_loadu_si256((const __m256i *)src);
    __m256i hi = _mm256_loadu_si256((const __m256i *)(src + 32));
    uint32_t m_lo = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(lo, zero));
    uint32_t m_hi = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hi, zero));
    return (uint64_t)m_lo | ((uint64_t)m_hi << 32);
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline void
avx2_unpack_64bits(uint64_t word, uint8_t *dst)
{
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
    );
    const __m256i bitmask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128,
        1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128
    );
    const __m256i one = _mm256_set1_epi8(1);
    __m256i wlo = _mm256_shuffle_epi8(_mm256_set1_epi32((int)(uint32_t)word), shuf);
    __m256i whi = _mm256_shuffle_epi8(_mm256_set1_epi32((int)(uint32_t)(word >> 32)), shuf);
    __m256i rlo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(wlo, bitmask), bitmask), one);
    __m256i rhi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(whi, bitmask), bitmask), one);
    _mm256_storeu_si256((__m256i *)dst, rlo);
    _mm256_storeu_si256((__m256i *)(dst + 32), rhi);
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_pack_avx2(const uint8_t *src, uint64_t *dst, size_t n)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        dst[i] = avx2_pack_64bytes(src + (i << 6));
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint8_t *tail = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)(tail[k] != 0)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_unpack_avx2(const uint64_t *src, uint8_t *dst, size_t n)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        avx2_unpack_64bits(src[i], dst + (i << 6));
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = src[full];
        uint8_t *tail = dst + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            tail[k] = (uint8_t)((w >> k) & 1ULL);
        }
    }
}

BM_AVX512_TGT
static void
bm_pack_avx512(const uint8_t *src, uint64_t *dst, size_t n)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        __m512i v = _mm512_loadu_si512((const void *)(src + (i << 6)));
        dst[i] = (uint64_t)_mm512_test_epi8_mask(v, v);
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint8_t *tail = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)(tail[k] != 0)) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_unpack_avx512(const uint64_t *src, uint8_t *dst, size_t n)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        __m512i v = _mm512_maskz_set1_epi8((__mmask64)src[i], 1);
        _mm512_storeu_si512((void *)(dst + (i << 6)), v);
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = src[full];
        uint8_t *tail = dst + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            tail[k] = (uint8_t)((w >> k) & 1ULL);
        }
    }
}
#endif

void
bm_pack(const uint8_t *src, uint64_t *dst, size_t n)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_pack_avx512(src, dst, n);
        return;
    }
    if (hk_has_avx2()) {
        bm_pack_avx2(src, dst, n);
        return;
    }
#endif
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
#if defined(__aarch64__)
        dst[i] = neon_pack_64bytes(src + (i << 6));
#else
        uint64_t w = 0;
        const uint8_t *p = src + (i << 6);
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)(p[k] != 0)) << k;
        }
        dst[i] = w;
#endif
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint8_t *tail = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)(tail[k] != 0)) << k;
        }
        dst[full] = w;
    }
}

void
bm_unpack(const uint64_t *src, uint8_t *dst, size_t n)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_unpack_avx512(src, dst, n);
        return;
    }
    if (hk_has_avx2()) {
        bm_unpack_avx2(src, dst, n);
        return;
    }
#endif
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
#if defined(__aarch64__)
        neon_unpack_64bits(src[i], dst + (i << 6));
#else
        uint64_t w = src[i];
        uint8_t *p = dst + (i << 6);
        for (size_t k = 0; k < 64; k++) {
            p[k] = (uint8_t)((w >> k) & 1ULL);
        }
#endif
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = src[full];
        uint8_t *tail = dst + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            tail[k] = (uint8_t)((w >> k) & 1ULL);
        }
    }
}

/* ---- Scalar comparison helpers ---- */

#define DEFINE_SCALAR_CMP_INT(NAME, T)                                 \
    static inline int                                                  \
    cmp_##NAME(T a, T b, int op)                                       \
    {                                                                  \
        switch (op) {                                                  \
        case BM_CMP_GT: return a > b;                                  \
        case BM_CMP_GE: return a >= b;                                 \
        case BM_CMP_LT: return a < b;                                  \
        case BM_CMP_LE: return a <= b;                                 \
        case BM_CMP_EQ: return a == b;                                 \
        default:        return a != b;                                 \
        }                                                              \
    }

#define DEFINE_SCALAR_CMP_FP(NAME, T)                                  \
    static inline int                                                  \
    cmp_##NAME(T a, T b, int op)                                       \
    {                                                                  \
        switch (op) {                                                  \
        case BM_CMP_GT: return isgreater(a, b);                        \
        case BM_CMP_GE: return isgreaterequal(a, b);                   \
        case BM_CMP_LT: return isless(a, b);                           \
        case BM_CMP_LE: return islessequal(a, b);                      \
        case BM_CMP_EQ: return a == b;                                 \
        default:        return a != b;                                 \
        }                                                              \
    }

DEFINE_SCALAR_CMP_FP(f64, double)
DEFINE_SCALAR_CMP_FP(f32, float)
DEFINE_SCALAR_CMP_INT(i64, int64_t)
DEFINE_SCALAR_CMP_INT(i32, int32_t)

static inline uint64_t
combine_word(uint64_t a, uint64_t b, int combine)
{
    switch (combine) {
    case BM_OP_AND: return a & b;
    case BM_OP_OR:  return a | b;
    default:        return a ^ b;
    }
}

/* ---- AVX2 comparison helpers (strictly quiet ordered / unordered) ---- */
#if defined(__x86_64__)
__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline __m256i
avx2_cmp_i64(__m256i a, __m256i b, int op)
{
    __m256i eq, gt;
    switch (op) {
    case BM_CMP_GT: return _mm256_cmpgt_epi64(a, b);
    case BM_CMP_GE:
        gt = _mm256_cmpgt_epi64(a, b);
        eq = _mm256_cmpeq_epi64(a, b);
        return _mm256_or_si256(gt, eq);
    case BM_CMP_LT: return _mm256_cmpgt_epi64(b, a);
    case BM_CMP_LE:
        gt = _mm256_cmpgt_epi64(b, a);
        eq = _mm256_cmpeq_epi64(a, b);
        return _mm256_or_si256(gt, eq);
    case BM_CMP_EQ: return _mm256_cmpeq_epi64(a, b);
    default:
        eq = _mm256_cmpeq_epi64(a, b);
        return _mm256_xor_si256(eq, _mm256_set1_epi64x(-1));
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline __m256i
avx2_cmp_i32(__m256i a, __m256i b, int op)
{
    __m256i eq, gt;
    switch (op) {
    case BM_CMP_GT: return _mm256_cmpgt_epi32(a, b);
    case BM_CMP_GE:
        gt = _mm256_cmpgt_epi32(a, b);
        eq = _mm256_cmpeq_epi32(a, b);
        return _mm256_or_si256(gt, eq);
    case BM_CMP_LT: return _mm256_cmpgt_epi32(b, a);
    case BM_CMP_LE:
        gt = _mm256_cmpgt_epi32(b, a);
        eq = _mm256_cmpeq_epi32(a, b);
        return _mm256_or_si256(gt, eq);
    case BM_CMP_EQ: return _mm256_cmpeq_epi32(a, b);
    default:
        eq = _mm256_cmpeq_epi32(a, b);
        return _mm256_xor_si256(eq, _mm256_set1_epi32(-1));
    }
}

#define DEFINE_AVX2_CMP_SCALAR_F64(OP_NAME, PRED)                                                     \
    __attribute__((target("avx2,bmi,bmi2,popcnt")))                                                   \
    static uint64_t                                                                                   \
    avx2_word_scalar_f64_##OP_NAME(const double *p, __m256d vc)                                       \
    {                                                                                                 \
        uint64_t w = 0;                                                                               \
        for (int j = 0; j < 16; j++) {                                                                \
            __m256d v = _mm256_loadu_pd(p + j * 4);                                                   \
            uint64_t m = (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(v, vc, PRED));          \
            w |= m << (j * 4);                                                                        \
        }                                                                                             \
        return w;                                                                                     \
    }

DEFINE_AVX2_CMP_SCALAR_F64(gt, _CMP_GT_OQ)
DEFINE_AVX2_CMP_SCALAR_F64(ge, _CMP_GE_OQ)
DEFINE_AVX2_CMP_SCALAR_F64(lt, _CMP_LT_OQ)
DEFINE_AVX2_CMP_SCALAR_F64(le, _CMP_LE_OQ)
DEFINE_AVX2_CMP_SCALAR_F64(eq, _CMP_EQ_OQ)
DEFINE_AVX2_CMP_SCALAR_F64(ne, _CMP_NEQ_UQ)

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_scalar_f64_avx2(const double *src, uint64_t *dst, size_t n, int op, double scalar)
{
    __m256d vc = _mm256_set1_pd(scalar);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const double *p = src + (i << 6);
        uint64_t w;
        switch (op) {
        case BM_CMP_GT: w = avx2_word_scalar_f64_gt(p, vc); break;
        case BM_CMP_GE: w = avx2_word_scalar_f64_ge(p, vc); break;
        case BM_CMP_LT: w = avx2_word_scalar_f64_lt(p, vc); break;
        case BM_CMP_LE: w = avx2_word_scalar_f64_le(p, vc); break;
        case BM_CMP_EQ: w = avx2_word_scalar_f64_eq(p, vc); break;
        default:        w = avx2_word_scalar_f64_ne(p, vc); break;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX2_CMP_SCALAR_F32(OP_NAME, PRED)                                                     \
    __attribute__((target("avx2,bmi,bmi2,popcnt")))                                                   \
    static uint64_t                                                                                   \
    avx2_word_scalar_f32_##OP_NAME(const float *p, __m256 vc)                                         \
    {                                                                                                 \
        uint64_t w = 0;                                                                               \
        for (int j = 0; j < 8; j++) {                                                                 \
            __m256 v = _mm256_loadu_ps(p + j * 8);                                                    \
            uint64_t m = (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(v, vc, PRED));          \
            w |= m << (j * 8);                                                                        \
        }                                                                                             \
        return w;                                                                                     \
    }

DEFINE_AVX2_CMP_SCALAR_F32(gt, _CMP_GT_OQ)
DEFINE_AVX2_CMP_SCALAR_F32(ge, _CMP_GE_OQ)
DEFINE_AVX2_CMP_SCALAR_F32(lt, _CMP_LT_OQ)
DEFINE_AVX2_CMP_SCALAR_F32(le, _CMP_LE_OQ)
DEFINE_AVX2_CMP_SCALAR_F32(eq, _CMP_EQ_OQ)
DEFINE_AVX2_CMP_SCALAR_F32(ne, _CMP_NEQ_UQ)

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_scalar_f32_avx2(const float *src, uint64_t *dst, size_t n, int op, float scalar)
{
    __m256 vc = _mm256_set1_ps(scalar);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const float *p = src + (i << 6);
        uint64_t w;
        switch (op) {
        case BM_CMP_GT: w = avx2_word_scalar_f32_gt(p, vc); break;
        case BM_CMP_GE: w = avx2_word_scalar_f32_ge(p, vc); break;
        case BM_CMP_LT: w = avx2_word_scalar_f32_lt(p, vc); break;
        case BM_CMP_LE: w = avx2_word_scalar_f32_le(p, vc); break;
        case BM_CMP_EQ: w = avx2_word_scalar_f32_eq(p, vc); break;
        default:        w = avx2_word_scalar_f32_ne(p, vc); break;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_scalar_i64_avx2(const int64_t *src, uint64_t *dst, size_t n, int op, int64_t scalar)
{
    __m256i vc = _mm256_set1_epi64x(scalar);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int64_t *p = src + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 16; j++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + j * 4));
            __m256i r = avx2_cmp_i64(v, vc, op);
            w |= (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(r)) << (j * 4);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_scalar_i32_avx2(const int32_t *src, uint64_t *dst, size_t n, int op, int32_t scalar)
{
    __m256i vc = _mm256_set1_epi32(scalar);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int32_t *p = src + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 8; j++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(p + j * 8));
            __m256i r = avx2_cmp_i32(v, vc, op);
            w |= (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(r)) << (j * 8);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline __m256d
avx2_cmp_pd_dyn(__m256d a, __m256d b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm256_cmp_pd(a, b, _CMP_GT_OQ);
    case BM_CMP_GE: return _mm256_cmp_pd(a, b, _CMP_GE_OQ);
    case BM_CMP_LT: return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
    case BM_CMP_LE: return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
    case BM_CMP_EQ: return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
    default:        return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ);
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_range_f64_avx2(const double *src, uint64_t *dst, size_t n, int op1, double c1, int op2, double c2, int combine)
{
    __m256d vc1 = _mm256_set1_pd(c1);
    __m256d vc2 = _mm256_set1_pd(c2);
    size_t full = n >> 6;
    if (op1 == BM_CMP_GE && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        /* Hot path for half-open bin range checks `(c1 <= x) & (x < c2)` (e.g. `azimint_naive`). */
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 16; j++) {
                __m256d v = _mm256_loadu_pd(p + j * 4);
                __m256d r = _mm256_and_pd(_mm256_cmp_pd(v, vc1, _CMP_GE_OQ), _mm256_cmp_pd(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)(uint32_t)_mm256_movemask_pd(r) << (j * 4);
            }
            dst[i] = w;
        }
    } else if (op1 == BM_CMP_GT && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 16; j++) {
                __m256d v = _mm256_loadu_pd(p + j * 4);
                __m256d r = _mm256_and_pd(_mm256_cmp_pd(v, vc1, _CMP_GT_OQ), _mm256_cmp_pd(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)(uint32_t)_mm256_movemask_pd(r) << (j * 4);
            }
            dst[i] = w;
        }
    } else {
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 16; j++) {
                __m256d v = _mm256_loadu_pd(p + j * 4);
                __m256d r1 = avx2_cmp_pd_dyn(v, vc1, op1);
                __m256d r2 = avx2_cmp_pd_dyn(v, vc2, op2);
                __m256d rc = combine == BM_OP_AND ? _mm256_and_pd(r1, r2)
                           : combine == BM_OP_OR  ? _mm256_or_pd(r1, r2)
                           :                        _mm256_xor_pd(r1, r2);
                w |= (uint64_t)(uint32_t)_mm256_movemask_pd(rc) << (j * 4);
            }
            dst[i] = w;
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static inline __m256
avx2_cmp_ps_dyn(__m256 a, __m256 b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm256_cmp_ps(a, b, _CMP_GT_OQ);
    case BM_CMP_GE: return _mm256_cmp_ps(a, b, _CMP_GE_OQ);
    case BM_CMP_LT: return _mm256_cmp_ps(a, b, _CMP_LT_OQ);
    case BM_CMP_LE: return _mm256_cmp_ps(a, b, _CMP_LE_OQ);
    case BM_CMP_EQ: return _mm256_cmp_ps(a, b, _CMP_EQ_OQ);
    default:        return _mm256_cmp_ps(a, b, _CMP_NEQ_UQ);
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_range_f32_avx2(const float *src, uint64_t *dst, size_t n, int op1, float c1, int op2, float c2, int combine)
{
    __m256 vc1 = _mm256_set1_ps(c1);
    __m256 vc2 = _mm256_set1_ps(c2);
    size_t full = n >> 6;
    if (op1 == BM_CMP_GE && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m256 v = _mm256_loadu_ps(p + j * 8);
                __m256 rc = _mm256_and_ps(_mm256_cmp_ps(v, vc1, _CMP_GE_OQ), _mm256_cmp_ps(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)(uint32_t)_mm256_movemask_ps(rc) << (j * 8);
            }
            dst[i] = w;
        }
    } else if (op1 == BM_CMP_GT && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m256 v = _mm256_loadu_ps(p + j * 8);
                __m256 rc = _mm256_and_ps(_mm256_cmp_ps(v, vc1, _CMP_GT_OQ), _mm256_cmp_ps(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)(uint32_t)_mm256_movemask_ps(rc) << (j * 8);
            }
            dst[i] = w;
        }
    } else {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m256 v = _mm256_loadu_ps(p + j * 8);
                __m256 r1 = avx2_cmp_ps_dyn(v, vc1, op1);
                __m256 r2 = avx2_cmp_ps_dyn(v, vc2, op2);
                __m256 rc = combine == BM_OP_AND ? _mm256_and_ps(r1, r2)
                          : combine == BM_OP_OR  ? _mm256_or_ps(r1, r2)
                          :                        _mm256_xor_ps(r1, r2);
                w |= (uint64_t)(uint32_t)_mm256_movemask_ps(rc) << (j * 8);
            }
            dst[i] = w;
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX2_CMP_ARRAY_F64(OP_NAME, PRED)                                                      \
    __attribute__((target("avx2,bmi,bmi2,popcnt")))                                                   \
    static void                                                                                       \
    avx2_cmp_array_f64_##OP_NAME(const double *a, const double *b, uint64_t *dst, size_t full)        \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const double *pa = a + (i << 6);                                                          \
            const double *pb = b + (i << 6);                                                          \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 16; j++) {                                                            \
                __m256d r = _mm256_cmp_pd(_mm256_loadu_pd(pa + j * 4),                                \
                                          _mm256_loadu_pd(pb + j * 4), PRED);                         \
                w |= (uint64_t)(uint32_t)_mm256_movemask_pd(r) << (j * 4);                            \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX2_CMP_ARRAY_F64(gt, _CMP_GT_OQ)
DEFINE_AVX2_CMP_ARRAY_F64(ge, _CMP_GE_OQ)
DEFINE_AVX2_CMP_ARRAY_F64(lt, _CMP_LT_OQ)
DEFINE_AVX2_CMP_ARRAY_F64(le, _CMP_LE_OQ)
DEFINE_AVX2_CMP_ARRAY_F64(eq, _CMP_EQ_OQ)
DEFINE_AVX2_CMP_ARRAY_F64(ne, _CMP_NEQ_UQ)

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_array_f64_avx2(const double *a, const double *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx2_cmp_array_f64_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx2_cmp_array_f64_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx2_cmp_array_f64_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx2_cmp_array_f64_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx2_cmp_array_f64_eq(a, b, dst, full); break;
    default:        avx2_cmp_array_f64_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *pa = a + (full << 6);
        const double *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX2_CMP_ARRAY_F32(OP_NAME, PRED)                                                      \
    __attribute__((target("avx2,bmi,bmi2,popcnt")))                                                   \
    static void                                                                                       \
    avx2_cmp_array_f32_##OP_NAME(const float *a, const float *b, uint64_t *dst, size_t full)          \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const float *pa = a + (i << 6);                                                           \
            const float *pb = b + (i << 6);                                                           \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 8; j++) {                                                             \
                __m256 r = _mm256_cmp_ps(_mm256_loadu_ps(pa + j * 8),                                 \
                                         _mm256_loadu_ps(pb + j * 8), PRED);                          \
                w |= (uint64_t)(uint32_t)_mm256_movemask_ps(r) << (j * 8);                            \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX2_CMP_ARRAY_F32(gt, _CMP_GT_OQ)
DEFINE_AVX2_CMP_ARRAY_F32(ge, _CMP_GE_OQ)
DEFINE_AVX2_CMP_ARRAY_F32(lt, _CMP_LT_OQ)
DEFINE_AVX2_CMP_ARRAY_F32(le, _CMP_LE_OQ)
DEFINE_AVX2_CMP_ARRAY_F32(eq, _CMP_EQ_OQ)
DEFINE_AVX2_CMP_ARRAY_F32(ne, _CMP_NEQ_UQ)

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_array_f32_avx2(const float *a, const float *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx2_cmp_array_f32_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx2_cmp_array_f32_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx2_cmp_array_f32_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx2_cmp_array_f32_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx2_cmp_array_f32_eq(a, b, dst, full); break;
    default:        avx2_cmp_array_f32_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *pa = a + (full << 6);
        const float *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_array_i64_avx2(const int64_t *a, const int64_t *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int64_t *pa = a + (i << 6);
        const int64_t *pb = b + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 16; j++) {
            __m256i r = avx2_cmp_i64(_mm256_loadu_si256((const __m256i *)(pa + j * 4)),
                                     _mm256_loadu_si256((const __m256i *)(pb + j * 4)), op);
            w |= (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(r)) << (j * 4);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *pa = a + (full << 6);
        const int64_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static void
bm_cmp_array_i32_avx2(const int32_t *a, const int32_t *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int32_t *pa = a + (i << 6);
        const int32_t *pb = b + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 8; j++) {
            __m256i r = avx2_cmp_i32(_mm256_loadu_si256((const __m256i *)(pa + j * 8)),
                                     _mm256_loadu_si256((const __m256i *)(pb + j * 8)), op);
            w |= (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(r)) << (j * 8);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *pa = a + (full << 6);
        const int32_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

__attribute__((target("avx2,bmi,bmi2,popcnt")))
static size_t
bm_count_avx2(const uint64_t *src, size_t n)
{
    size_t nwords = bm_word_count(n);
    size_t total = 0;
    size_t i = 0;
    for (; i + 4 <= nwords; i += 4) {
        total += (size_t)__builtin_popcountll(src[i])
                 + (size_t)__builtin_popcountll(src[i + 1])
                 + (size_t)__builtin_popcountll(src[i + 2])
                 + (size_t)__builtin_popcountll(src[i + 3]);
    }
    for (; i < nwords; i++) {
        total += (size_t)__builtin_popcountll(src[i]);
    }
    return total;
}

/* ---- AVX-512 (x86-64-v4) direct k-register comparisons ---- */

BM_AVX512_TGT
static inline __mmask8
avx512_cmp_i64(__m512i a, __m512i b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_NLE);
    case BM_CMP_GE: return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_NLT);
    case BM_CMP_LT: return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_LT);
    case BM_CMP_LE: return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_LE);
    case BM_CMP_EQ: return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_EQ);
    default:        return _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_NE);
    }
}

BM_AVX512_TGT
static inline __mmask16
avx512_cmp_i32(__m512i a, __m512i b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_NLE);
    case BM_CMP_GE: return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_NLT);
    case BM_CMP_LT: return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_LT);
    case BM_CMP_LE: return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_LE);
    case BM_CMP_EQ: return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_EQ);
    default:        return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_NE);
    }
}

BM_AVX512_TGT
static inline __mmask8
avx512_cmp_pd_dyn(__m512d a, __m512d b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ);
    case BM_CMP_GE: return _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ);
    case BM_CMP_LT: return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ);
    case BM_CMP_LE: return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ);
    case BM_CMP_EQ: return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ);
    default:        return _mm512_cmp_pd_mask(a, b, _CMP_NEQ_UQ);
    }
}

BM_AVX512_TGT
static inline __mmask16
avx512_cmp_ps_dyn(__m512 a, __m512 b, int op)
{
    switch (op) {
    case BM_CMP_GT: return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ);
    case BM_CMP_GE: return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ);
    case BM_CMP_LT: return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ);
    case BM_CMP_LE: return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ);
    case BM_CMP_EQ: return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ);
    default:        return _mm512_cmp_ps_mask(a, b, _CMP_NEQ_UQ);
    }
}

#define DEFINE_AVX512_CMP_SCALAR_F64(OP_NAME, PRED)                                                   \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_scalar_f64_##OP_NAME(const double *src, uint64_t *dst, size_t full, __m512d vc)        \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const double *p = src + (i << 6);                                                         \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 8; j++) {                                                             \
                w |= (uint64_t)_mm512_cmp_pd_mask(_mm512_loadu_pd(p + j * 8), vc, PRED) << (j * 8);   \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_SCALAR_F64(gt, _CMP_GT_OQ)
DEFINE_AVX512_CMP_SCALAR_F64(ge, _CMP_GE_OQ)
DEFINE_AVX512_CMP_SCALAR_F64(lt, _CMP_LT_OQ)
DEFINE_AVX512_CMP_SCALAR_F64(le, _CMP_LE_OQ)
DEFINE_AVX512_CMP_SCALAR_F64(eq, _CMP_EQ_OQ)
DEFINE_AVX512_CMP_SCALAR_F64(ne, _CMP_NEQ_UQ)

BM_AVX512_TGT
static void
bm_cmp_scalar_f64_avx512(const double *src, uint64_t *dst, size_t n, int op, double scalar)
{
    __m512d vc = _mm512_set1_pd(scalar);
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_scalar_f64_gt(src, dst, full, vc); break;
    case BM_CMP_GE: avx512_cmp_scalar_f64_ge(src, dst, full, vc); break;
    case BM_CMP_LT: avx512_cmp_scalar_f64_lt(src, dst, full, vc); break;
    case BM_CMP_LE: avx512_cmp_scalar_f64_le(src, dst, full, vc); break;
    case BM_CMP_EQ: avx512_cmp_scalar_f64_eq(src, dst, full, vc); break;
    default:        avx512_cmp_scalar_f64_ne(src, dst, full, vc); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_SCALAR_F32(OP_NAME, PRED)                                                   \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_scalar_f32_##OP_NAME(const float *src, uint64_t *dst, size_t full, __m512 vc)          \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const float *p = src + (i << 6);                                                          \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 4; j++) {                                                             \
                w |= (uint64_t)_mm512_cmp_ps_mask(_mm512_loadu_ps(p + j * 16), vc, PRED) << (j * 16); \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_SCALAR_F32(gt, _CMP_GT_OQ)
DEFINE_AVX512_CMP_SCALAR_F32(ge, _CMP_GE_OQ)
DEFINE_AVX512_CMP_SCALAR_F32(lt, _CMP_LT_OQ)
DEFINE_AVX512_CMP_SCALAR_F32(le, _CMP_LE_OQ)
DEFINE_AVX512_CMP_SCALAR_F32(eq, _CMP_EQ_OQ)
DEFINE_AVX512_CMP_SCALAR_F32(ne, _CMP_NEQ_UQ)

BM_AVX512_TGT
static void
bm_cmp_scalar_f32_avx512(const float *src, uint64_t *dst, size_t n, int op, float scalar)
{
    __m512 vc = _mm512_set1_ps(scalar);
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_scalar_f32_gt(src, dst, full, vc); break;
    case BM_CMP_GE: avx512_cmp_scalar_f32_ge(src, dst, full, vc); break;
    case BM_CMP_LT: avx512_cmp_scalar_f32_lt(src, dst, full, vc); break;
    case BM_CMP_LE: avx512_cmp_scalar_f32_le(src, dst, full, vc); break;
    case BM_CMP_EQ: avx512_cmp_scalar_f32_eq(src, dst, full, vc); break;
    default:        avx512_cmp_scalar_f32_ne(src, dst, full, vc); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_SCALAR_I64(OP_NAME, PRED)                                                   \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_scalar_i64_##OP_NAME(const int64_t *src, uint64_t *dst, size_t full, __m512i vc)       \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const int64_t *p = src + (i << 6);                                                        \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 8; j++) {                                                             \
                __m512i v = _mm512_loadu_si512((const void *)(p + j * 8));                            \
                w |= (uint64_t)_mm512_cmp_epi64_mask(v, vc, PRED) << (j * 8);                         \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_SCALAR_I64(gt, _MM_CMPINT_NLE)
DEFINE_AVX512_CMP_SCALAR_I64(ge, _MM_CMPINT_NLT)
DEFINE_AVX512_CMP_SCALAR_I64(lt, _MM_CMPINT_LT)
DEFINE_AVX512_CMP_SCALAR_I64(le, _MM_CMPINT_LE)
DEFINE_AVX512_CMP_SCALAR_I64(eq, _MM_CMPINT_EQ)
DEFINE_AVX512_CMP_SCALAR_I64(ne, _MM_CMPINT_NE)

BM_AVX512_TGT
static void
bm_cmp_scalar_i64_avx512(const int64_t *src, uint64_t *dst, size_t n, int op, int64_t scalar)
{
    __m512i vc = _mm512_set1_epi64(scalar);
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_scalar_i64_gt(src, dst, full, vc); break;
    case BM_CMP_GE: avx512_cmp_scalar_i64_ge(src, dst, full, vc); break;
    case BM_CMP_LT: avx512_cmp_scalar_i64_lt(src, dst, full, vc); break;
    case BM_CMP_LE: avx512_cmp_scalar_i64_le(src, dst, full, vc); break;
    case BM_CMP_EQ: avx512_cmp_scalar_i64_eq(src, dst, full, vc); break;
    default:        avx512_cmp_scalar_i64_ne(src, dst, full, vc); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_SCALAR_I32(OP_NAME, PRED)                                                   \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_scalar_i32_##OP_NAME(const int32_t *src, uint64_t *dst, size_t full, __m512i vc)       \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const int32_t *p = src + (i << 6);                                                        \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 4; j++) {                                                             \
                __m512i v = _mm512_loadu_si512((const void *)(p + j * 16));                           \
                w |= (uint64_t)_mm512_cmp_epi32_mask(v, vc, PRED) << (j * 16);                        \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_SCALAR_I32(gt, _MM_CMPINT_NLE)
DEFINE_AVX512_CMP_SCALAR_I32(ge, _MM_CMPINT_NLT)
DEFINE_AVX512_CMP_SCALAR_I32(lt, _MM_CMPINT_LT)
DEFINE_AVX512_CMP_SCALAR_I32(le, _MM_CMPINT_LE)
DEFINE_AVX512_CMP_SCALAR_I32(eq, _MM_CMPINT_EQ)
DEFINE_AVX512_CMP_SCALAR_I32(ne, _MM_CMPINT_NE)

BM_AVX512_TGT
static void
bm_cmp_scalar_i32_avx512(const int32_t *src, uint64_t *dst, size_t n, int op, int32_t scalar)
{
    __m512i vc = _mm512_set1_epi32(scalar);
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_scalar_i32_gt(src, dst, full, vc); break;
    case BM_CMP_GE: avx512_cmp_scalar_i32_ge(src, dst, full, vc); break;
    case BM_CMP_LT: avx512_cmp_scalar_i32_lt(src, dst, full, vc); break;
    case BM_CMP_LE: avx512_cmp_scalar_i32_le(src, dst, full, vc); break;
    case BM_CMP_EQ: avx512_cmp_scalar_i32_eq(src, dst, full, vc); break;
    default:        avx512_cmp_scalar_i32_ne(src, dst, full, vc); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_ARRAY_F64(OP_NAME, PRED)                                                    \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_array_f64_##OP_NAME(const double *a, const double *b, uint64_t *dst, size_t full)      \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const double *pa = a + (i << 6);                                                          \
            const double *pb = b + (i << 6);                                                          \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 8; j++) {                                                             \
                w |= (uint64_t)_mm512_cmp_pd_mask(_mm512_loadu_pd(pa + j * 8),                        \
                                                  _mm512_loadu_pd(pb + j * 8), PRED) << (j * 8);      \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_ARRAY_F64(gt, _CMP_GT_OQ)
DEFINE_AVX512_CMP_ARRAY_F64(ge, _CMP_GE_OQ)
DEFINE_AVX512_CMP_ARRAY_F64(lt, _CMP_LT_OQ)
DEFINE_AVX512_CMP_ARRAY_F64(le, _CMP_LE_OQ)
DEFINE_AVX512_CMP_ARRAY_F64(eq, _CMP_EQ_OQ)
DEFINE_AVX512_CMP_ARRAY_F64(ne, _CMP_NEQ_UQ)

BM_AVX512_TGT
static void
bm_cmp_array_f64_avx512(const double *a, const double *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_array_f64_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx512_cmp_array_f64_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx512_cmp_array_f64_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx512_cmp_array_f64_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx512_cmp_array_f64_eq(a, b, dst, full); break;
    default:        avx512_cmp_array_f64_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *pa = a + (full << 6);
        const double *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_ARRAY_F32(OP_NAME, PRED)                                                    \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_array_f32_##OP_NAME(const float *a, const float *b, uint64_t *dst, size_t full)        \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const float *pa = a + (i << 6);                                                           \
            const float *pb = b + (i << 6);                                                           \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 4; j++) {                                                             \
                w |= (uint64_t)_mm512_cmp_ps_mask(_mm512_loadu_ps(pa + j * 16),                       \
                                                  _mm512_loadu_ps(pb + j * 16), PRED) << (j * 16);    \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_ARRAY_F32(gt, _CMP_GT_OQ)
DEFINE_AVX512_CMP_ARRAY_F32(ge, _CMP_GE_OQ)
DEFINE_AVX512_CMP_ARRAY_F32(lt, _CMP_LT_OQ)
DEFINE_AVX512_CMP_ARRAY_F32(le, _CMP_LE_OQ)
DEFINE_AVX512_CMP_ARRAY_F32(eq, _CMP_EQ_OQ)
DEFINE_AVX512_CMP_ARRAY_F32(ne, _CMP_NEQ_UQ)

BM_AVX512_TGT
static void
bm_cmp_array_f32_avx512(const float *a, const float *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_array_f32_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx512_cmp_array_f32_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx512_cmp_array_f32_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx512_cmp_array_f32_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx512_cmp_array_f32_eq(a, b, dst, full); break;
    default:        avx512_cmp_array_f32_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *pa = a + (full << 6);
        const float *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_ARRAY_I64(OP_NAME, PRED)                                                    \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_array_i64_##OP_NAME(const int64_t *a, const int64_t *b, uint64_t *dst, size_t full)    \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const int64_t *pa = a + (i << 6);                                                         \
            const int64_t *pb = b + (i << 6);                                                         \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 8; j++) {                                                             \
                __m512i va = _mm512_loadu_si512((const void *)(pa + j * 8));                          \
                __m512i vb = _mm512_loadu_si512((const void *)(pb + j * 8));                          \
                w |= (uint64_t)_mm512_cmp_epi64_mask(va, vb, PRED) << (j * 8);                        \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_ARRAY_I64(gt, _MM_CMPINT_NLE)
DEFINE_AVX512_CMP_ARRAY_I64(ge, _MM_CMPINT_NLT)
DEFINE_AVX512_CMP_ARRAY_I64(lt, _MM_CMPINT_LT)
DEFINE_AVX512_CMP_ARRAY_I64(le, _MM_CMPINT_LE)
DEFINE_AVX512_CMP_ARRAY_I64(eq, _MM_CMPINT_EQ)
DEFINE_AVX512_CMP_ARRAY_I64(ne, _MM_CMPINT_NE)

BM_AVX512_TGT
static void
bm_cmp_array_i64_avx512(const int64_t *a, const int64_t *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_array_i64_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx512_cmp_array_i64_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx512_cmp_array_i64_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx512_cmp_array_i64_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx512_cmp_array_i64_eq(a, b, dst, full); break;
    default:        avx512_cmp_array_i64_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *pa = a + (full << 6);
        const int64_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

#define DEFINE_AVX512_CMP_ARRAY_I32(OP_NAME, PRED)                                                    \
    BM_AVX512_TGT                                                                                     \
    static void                                                                                       \
    avx512_cmp_array_i32_##OP_NAME(const int32_t *a, const int32_t *b, uint64_t *dst, size_t full)    \
    {                                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                           \
            const int32_t *pa = a + (i << 6);                                                         \
            const int32_t *pb = b + (i << 6);                                                         \
            uint64_t w = 0;                                                                           \
            for (int j = 0; j < 4; j++) {                                                             \
                __m512i va = _mm512_loadu_si512((const void *)(pa + j * 16));                         \
                __m512i vb = _mm512_loadu_si512((const void *)(pb + j * 16));                         \
                w |= (uint64_t)_mm512_cmp_epi32_mask(va, vb, PRED) << (j * 16);                       \
            }                                                                                         \
            dst[i] = w;                                                                               \
        }                                                                                             \
    }

DEFINE_AVX512_CMP_ARRAY_I32(gt, _MM_CMPINT_NLE)
DEFINE_AVX512_CMP_ARRAY_I32(ge, _MM_CMPINT_NLT)
DEFINE_AVX512_CMP_ARRAY_I32(lt, _MM_CMPINT_LT)
DEFINE_AVX512_CMP_ARRAY_I32(le, _MM_CMPINT_LE)
DEFINE_AVX512_CMP_ARRAY_I32(eq, _MM_CMPINT_EQ)
DEFINE_AVX512_CMP_ARRAY_I32(ne, _MM_CMPINT_NE)

BM_AVX512_TGT
static void
bm_cmp_array_i32_avx512(const int32_t *a, const int32_t *b, uint64_t *dst, size_t n, int op)
{
    size_t full = n >> 6;
    switch (op) {
    case BM_CMP_GT: avx512_cmp_array_i32_gt(a, b, dst, full); break;
    case BM_CMP_GE: avx512_cmp_array_i32_ge(a, b, dst, full); break;
    case BM_CMP_LT: avx512_cmp_array_i32_lt(a, b, dst, full); break;
    case BM_CMP_LE: avx512_cmp_array_i32_le(a, b, dst, full); break;
    case BM_CMP_EQ: avx512_cmp_array_i32_eq(a, b, dst, full); break;
    default:        avx512_cmp_array_i32_ne(a, b, dst, full); break;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *pa = a + (full << 6);
        const int32_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_cmp_range_f64_avx512(const double *src, uint64_t *dst, size_t n, int op1, double c1, int op2, double c2, int combine)
{
    __m512d vc1 = _mm512_set1_pd(c1);
    __m512d vc2 = _mm512_set1_pd(c2);
    size_t full = n >> 6;
    if (op1 == BM_CMP_GE && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m512d v = _mm512_loadu_pd(p + j * 8);
                __mmask8 m = (__mmask8)(_mm512_cmp_pd_mask(v, vc1, _CMP_GE_OQ)
                                        & _mm512_cmp_pd_mask(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)m << (j * 8);
            }
            dst[i] = w;
        }
    } else if (op1 == BM_CMP_GT && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m512d v = _mm512_loadu_pd(p + j * 8);
                __mmask8 m = (__mmask8)(_mm512_cmp_pd_mask(v, vc1, _CMP_GT_OQ)
                                        & _mm512_cmp_pd_mask(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)m << (j * 8);
            }
            dst[i] = w;
        }
    } else {
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 8; j++) {
                __m512d v = _mm512_loadu_pd(p + j * 8);
                __mmask8 m1 = avx512_cmp_pd_dyn(v, vc1, op1);
                __mmask8 m2 = avx512_cmp_pd_dyn(v, vc2, op2);
                __mmask8 mc = combine == BM_OP_AND ? (__mmask8)(m1 & m2)
                            : combine == BM_OP_OR  ? (__mmask8)(m1 | m2)
                            :                        (__mmask8)(m1 ^ m2);
                w |= (uint64_t)mc << (j * 8);
            }
            dst[i] = w;
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_cmp_range_f32_avx512(const float *src, uint64_t *dst, size_t n, int op1, float c1, int op2, float c2, int combine)
{
    __m512 vc1 = _mm512_set1_ps(c1);
    __m512 vc2 = _mm512_set1_ps(c2);
    size_t full = n >> 6;
    if (op1 == BM_CMP_GE && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 4; j++) {
                __m512 v = _mm512_loadu_ps(p + j * 16);
                __mmask16 m = (__mmask16)(_mm512_cmp_ps_mask(v, vc1, _CMP_GE_OQ)
                                          & _mm512_cmp_ps_mask(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)m << (j * 16);
            }
            dst[i] = w;
        }
    } else if (op1 == BM_CMP_GT && op2 == BM_CMP_LT && combine == BM_OP_AND) {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 4; j++) {
                __m512 v = _mm512_loadu_ps(p + j * 16);
                __mmask16 m = (__mmask16)(_mm512_cmp_ps_mask(v, vc1, _CMP_GT_OQ)
                                          & _mm512_cmp_ps_mask(v, vc2, _CMP_LT_OQ));
                w |= (uint64_t)m << (j * 16);
            }
            dst[i] = w;
        }
    } else {
        for (size_t i = 0; i < full; i++) {
            const float *p = src + (i << 6);
            uint64_t w = 0;
            for (int j = 0; j < 4; j++) {
                __m512 v = _mm512_loadu_ps(p + j * 16);
                __mmask16 m1 = avx512_cmp_ps_dyn(v, vc1, op1);
                __mmask16 m2 = avx512_cmp_ps_dyn(v, vc2, op2);
                __mmask16 mc = combine == BM_OP_AND ? (__mmask16)(m1 & m2)
                             : combine == BM_OP_OR  ? (__mmask16)(m1 | m2)
                             :                        (__mmask16)(m1 ^ m2);
                w |= (uint64_t)mc << (j * 16);
            }
            dst[i] = w;
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_cmp_range_i64_avx512(const int64_t *src, uint64_t *dst, size_t n, int op1, int64_t c1, int op2, int64_t c2, int combine)
{
    __m512i vc1 = _mm512_set1_epi64(c1);
    __m512i vc2 = _mm512_set1_epi64(c2);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int64_t *p = src + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 8; j++) {
            __m512i v = _mm512_loadu_si512((const void *)(p + j * 8));
            __mmask8 m1 = avx512_cmp_i64(v, vc1, op1);
            __mmask8 m2 = avx512_cmp_i64(v, vc2, op2);
            __mmask8 mc = combine == BM_OP_AND ? (__mmask8)(m1 & m2)
                        : combine == BM_OP_OR  ? (__mmask8)(m1 | m2)
                        :                        (__mmask8)(m1 ^ m2);
            w |= (uint64_t)mc << (j * 8);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_i64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_cmp_range_i32_avx512(const int32_t *src, uint64_t *dst, size_t n, int op1, int32_t c1, int op2, int32_t c2, int combine)
{
    __m512i vc1 = _mm512_set1_epi32(c1);
    __m512i vc2 = _mm512_set1_epi32(c2);
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int32_t *p = src + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 4; j++) {
            __m512i v = _mm512_loadu_si512((const void *)(p + j * 16));
            __mmask16 m1 = avx512_cmp_i32(v, vc1, op1);
            __mmask16 m2 = avx512_cmp_i32(v, vc2, op2);
            __mmask16 mc = combine == BM_OP_AND ? (__mmask16)(m1 & m2)
                         : combine == BM_OP_OR  ? (__mmask16)(m1 | m2)
                         :                        (__mmask16)(m1 ^ m2);
            w |= (uint64_t)mc << (j * 16);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_i32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_unary_pred_f64_avx512(const double *src, uint64_t *dst, size_t n, int pred)
{
    const __m512i abs_mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
    const __m512i exp_mask = _mm512_set1_epi64(0x7ff0000000000000LL);
    const uint64_t *bits = (const uint64_t *)src;
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const uint64_t *p = bits + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 8; j++) {
            __m512i a = _mm512_and_si512(_mm512_loadu_si512((const void *)(p + j * 8)), abs_mask);
            __mmask8 m = pred == BM_PRED_ISFINITE ? _mm512_cmp_epu64_mask(a, exp_mask, _MM_CMPINT_LT)
                       : pred == BM_PRED_ISNAN    ? _mm512_cmp_epu64_mask(a, exp_mask, _MM_CMPINT_NLE)
                                                  : _mm512_cmp_epu64_mask(a, exp_mask, _MM_CMPINT_EQ);
            w |= (uint64_t)m << (j * 8);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint64_t *p = bits + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t a = p[k] & 0x7fffffffffffffffULL;
            int b = pred == BM_PRED_ISFINITE ? (a < 0x7ff0000000000000ULL)
                  : pred == BM_PRED_ISNAN    ? (a > 0x7ff0000000000000ULL)
                                             : (a == 0x7ff0000000000000ULL);
            w |= ((uint64_t)b) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static void
bm_unary_pred_f32_avx512(const float *src, uint64_t *dst, size_t n, int pred)
{
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
    const uint32_t *bits = (const uint32_t *)src;
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const uint32_t *p = bits + (i << 6);
        uint64_t w = 0;
        for (int j = 0; j < 4; j++) {
            __m512i a = _mm512_and_si512(_mm512_loadu_si512((const void *)(p + j * 16)), abs_mask);
            __mmask16 m = pred == BM_PRED_ISFINITE ? _mm512_cmp_epu32_mask(a, exp_mask, _MM_CMPINT_LT)
                        : pred == BM_PRED_ISNAN    ? _mm512_cmp_epu32_mask(a, exp_mask, _MM_CMPINT_NLE)
                                                   : _mm512_cmp_epu32_mask(a, exp_mask, _MM_CMPINT_EQ);
            w |= (uint64_t)m << (j * 16);
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint32_t *p = bits + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint32_t a = p[k] & 0x7fffffffU;
            int b = pred == BM_PRED_ISFINITE ? (a < 0x7f800000U)
                  : pred == BM_PRED_ISNAN    ? (a > 0x7f800000U)
                                             : (a == 0x7f800000U);
            w |= ((uint64_t)b) << k;
        }
        dst[full] = w;
    }
}

BM_AVX512_TGT
static size_t
bm_count_avx512(const uint64_t *src, size_t n)
{
    size_t nwords = bm_word_count(n);
    size_t total = 0;
    size_t i = 0;
    for (; i + 4 <= nwords; i += 4) {
        total += (size_t)__builtin_popcountll(src[i])
                 + (size_t)__builtin_popcountll(src[i + 1])
                 + (size_t)__builtin_popcountll(src[i + 2])
                 + (size_t)__builtin_popcountll(src[i + 3]);
    }
    for (; i < nwords; i++) {
        total += (size_t)__builtin_popcountll(src[i]);
    }
    return total;
}
#endif

/* ---- ARM64 NEON comparison helpers ---- */
#if defined(__aarch64__)
static inline uint64x2_t
neon_cmp_f64(float64x2_t a, float64x2_t b, int op)
{
    switch (op) {
    case BM_CMP_GT: return vcgtq_f64(a, b);
    case BM_CMP_GE: return vcgeq_f64(a, b);
    case BM_CMP_LT: return vcltq_f64(a, b);
    case BM_CMP_LE: return vcleq_f64(a, b);
    case BM_CMP_EQ: return vceqq_f64(a, b);
    default:        return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, b))));
    }
}

static inline uint32x4_t
neon_cmp_f32(float32x4_t a, float32x4_t b, int op)
{
    switch (op) {
    case BM_CMP_GT: return vcgtq_f32(a, b);
    case BM_CMP_GE: return vcgeq_f32(a, b);
    case BM_CMP_LT: return vcltq_f32(a, b);
    case BM_CMP_LE: return vcleq_f32(a, b);
    case BM_CMP_EQ: return vceqq_f32(a, b);
    default:        return vmvnq_u32(vceqq_f32(a, b));
    }
}
#endif

/* ---- Public comparison entry points ---- */

#if defined(__aarch64__)
#define NEON_CMP_SCALAR_F64_LOOP(OP_NAME, CMP_INTR)                                           \
    static void                                                                               \
    neon_cmp_scalar_f64_##OP_NAME(const double *src, uint64_t *dst, size_t full,              \
                                  float64x2_t vc)                                             \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const double *p = src + (i << 6);                                                 \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const double *q = p + g * 16;                                                 \
                c[g] = neon_narrow_16x64(                                                     \
                    CMP_INTR(vld1q_f64(q), vc), CMP_INTR(vld1q_f64(q + 2), vc),               \
                    CMP_INTR(vld1q_f64(q + 4), vc), CMP_INTR(vld1q_f64(q + 6), vc),           \
                    CMP_INTR(vld1q_f64(q + 8), vc), CMP_INTR(vld1q_f64(q + 10), vc),          \
                    CMP_INTR(vld1q_f64(q + 12), vc), CMP_INTR(vld1q_f64(q + 14), vc)          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

static inline uint64x2_t
neon_f64_ne(float64x2_t a, float64x2_t b)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(a, b))));
}

static inline uint64x2_t
neon_i64_ne(int64x2_t a, int64x2_t b)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_s64(a, b))));
}

static inline uint32x4_t
neon_f32_ne(float32x4_t a, float32x4_t b)
{
    return vmvnq_u32(vceqq_f32(a, b));
}

static inline uint32x4_t
neon_i32_ne(int32x4_t a, int32x4_t b)
{
    return vmvnq_u32(vceqq_s32(a, b));
}

NEON_CMP_SCALAR_F64_LOOP(gt, vcgtq_f64)
NEON_CMP_SCALAR_F64_LOOP(ge, vcgeq_f64)
NEON_CMP_SCALAR_F64_LOOP(lt, vcltq_f64)
NEON_CMP_SCALAR_F64_LOOP(le, vcleq_f64)
NEON_CMP_SCALAR_F64_LOOP(eq, vceqq_f64)
NEON_CMP_SCALAR_F64_LOOP(ne, neon_f64_ne)

#define NEON_CMP_SCALAR_F32_LOOP(OP_NAME, CMP_INTR)                                           \
    static void                                                                               \
    neon_cmp_scalar_f32_##OP_NAME(const float *src, uint64_t *dst, size_t full,               \
                                  float32x4_t vc)                                             \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const float *p = src + (i << 6);                                                  \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const float *q = p + g * 16;                                                  \
                c[g] = neon_narrow_16x32(                                                     \
                    CMP_INTR(vld1q_f32(q), vc), CMP_INTR(vld1q_f32(q + 4), vc),               \
                    CMP_INTR(vld1q_f32(q + 8), vc), CMP_INTR(vld1q_f32(q + 12), vc)           \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_SCALAR_F32_LOOP(gt, vcgtq_f32)
NEON_CMP_SCALAR_F32_LOOP(ge, vcgeq_f32)
NEON_CMP_SCALAR_F32_LOOP(lt, vcltq_f32)
NEON_CMP_SCALAR_F32_LOOP(le, vcleq_f32)
NEON_CMP_SCALAR_F32_LOOP(eq, vceqq_f32)
NEON_CMP_SCALAR_F32_LOOP(ne, neon_f32_ne)

#define NEON_CMP_SCALAR_I64_LOOP(OP_NAME, CMP_INTR)                                           \
    static void                                                                               \
    neon_cmp_scalar_i64_##OP_NAME(const int64_t *src, uint64_t *dst, size_t full,             \
                                  int64x2_t vc)                                               \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const int64_t *p = src + (i << 6);                                                \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const int64_t *q = p + g * 16;                                                \
                c[g] = neon_narrow_16x64(                                                     \
                    CMP_INTR(vld1q_s64(q), vc), CMP_INTR(vld1q_s64(q + 2), vc),               \
                    CMP_INTR(vld1q_s64(q + 4), vc), CMP_INTR(vld1q_s64(q + 6), vc),           \
                    CMP_INTR(vld1q_s64(q + 8), vc), CMP_INTR(vld1q_s64(q + 10), vc),          \
                    CMP_INTR(vld1q_s64(q + 12), vc), CMP_INTR(vld1q_s64(q + 14), vc)          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_SCALAR_I64_LOOP(gt, vcgtq_s64)
NEON_CMP_SCALAR_I64_LOOP(ge, vcgeq_s64)
NEON_CMP_SCALAR_I64_LOOP(lt, vcltq_s64)
NEON_CMP_SCALAR_I64_LOOP(le, vcleq_s64)
NEON_CMP_SCALAR_I64_LOOP(eq, vceqq_s64)
NEON_CMP_SCALAR_I64_LOOP(ne, neon_i64_ne)

#define NEON_CMP_SCALAR_I32_LOOP(OP_NAME, CMP_INTR)                                           \
    static void                                                                               \
    neon_cmp_scalar_i32_##OP_NAME(const int32_t *src, uint64_t *dst, size_t full,             \
                                  int32x4_t vc)                                               \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const int32_t *p = src + (i << 6);                                                \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const int32_t *q = p + g * 16;                                                \
                c[g] = neon_narrow_16x32(                                                     \
                    CMP_INTR(vld1q_s32(q), vc), CMP_INTR(vld1q_s32(q + 4), vc),               \
                    CMP_INTR(vld1q_s32(q + 8), vc), CMP_INTR(vld1q_s32(q + 12), vc)           \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_SCALAR_I32_LOOP(gt, vcgtq_s32)
NEON_CMP_SCALAR_I32_LOOP(ge, vcgeq_s32)
NEON_CMP_SCALAR_I32_LOOP(lt, vcltq_s32)
NEON_CMP_SCALAR_I32_LOOP(le, vcleq_s32)
NEON_CMP_SCALAR_I32_LOOP(eq, vceqq_s32)
NEON_CMP_SCALAR_I32_LOOP(ne, neon_i32_ne)

#define NEON_CMP_ARRAY_F64_LOOP(OP_NAME, CMP_INTR)                                            \
    static void                                                                               \
    neon_cmp_array_f64_##OP_NAME(const double *a, const double *b, uint64_t *dst, size_t full)\
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const double *pa = a + (i << 6);                                                  \
            const double *pb = b + (i << 6);                                                  \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const double *qa = pa + g * 16;                                               \
                const double *qb = pb + g * 16;                                               \
                c[g] = neon_narrow_16x64(                                                     \
                    CMP_INTR(vld1q_f64(qa), vld1q_f64(qb)),                                   \
                    CMP_INTR(vld1q_f64(qa + 2), vld1q_f64(qb + 2)),                           \
                    CMP_INTR(vld1q_f64(qa + 4), vld1q_f64(qb + 4)),                           \
                    CMP_INTR(vld1q_f64(qa + 6), vld1q_f64(qb + 6)),                           \
                    CMP_INTR(vld1q_f64(qa + 8), vld1q_f64(qb + 8)),                           \
                    CMP_INTR(vld1q_f64(qa + 10), vld1q_f64(qb + 10)),                         \
                    CMP_INTR(vld1q_f64(qa + 12), vld1q_f64(qb + 12)),                         \
                    CMP_INTR(vld1q_f64(qa + 14), vld1q_f64(qb + 14))                          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_ARRAY_F64_LOOP(gt, vcgtq_f64)
NEON_CMP_ARRAY_F64_LOOP(ge, vcgeq_f64)
NEON_CMP_ARRAY_F64_LOOP(lt, vcltq_f64)
NEON_CMP_ARRAY_F64_LOOP(le, vcleq_f64)
NEON_CMP_ARRAY_F64_LOOP(eq, vceqq_f64)
NEON_CMP_ARRAY_F64_LOOP(ne, neon_f64_ne)

#define NEON_CMP_ARRAY_F32_LOOP(OP_NAME, CMP_INTR)                                            \
    static void                                                                               \
    neon_cmp_array_f32_##OP_NAME(const float *a, const float *b, uint64_t *dst, size_t full)  \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const float *pa = a + (i << 6);                                                   \
            const float *pb = b + (i << 6);                                                   \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const float *qa = pa + g * 16;                                                \
                const float *qb = pb + g * 16;                                                \
                c[g] = neon_narrow_16x32(                                                     \
                    CMP_INTR(vld1q_f32(qa), vld1q_f32(qb)),                                   \
                    CMP_INTR(vld1q_f32(qa + 4), vld1q_f32(qb + 4)),                           \
                    CMP_INTR(vld1q_f32(qa + 8), vld1q_f32(qb + 8)),                           \
                    CMP_INTR(vld1q_f32(qa + 12), vld1q_f32(qb + 12))                          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_ARRAY_F32_LOOP(gt, vcgtq_f32)
NEON_CMP_ARRAY_F32_LOOP(ge, vcgeq_f32)
NEON_CMP_ARRAY_F32_LOOP(lt, vcltq_f32)
NEON_CMP_ARRAY_F32_LOOP(le, vcleq_f32)
NEON_CMP_ARRAY_F32_LOOP(eq, vceqq_f32)
NEON_CMP_ARRAY_F32_LOOP(ne, neon_f32_ne)

#define NEON_CMP_ARRAY_I64_LOOP(OP_NAME, CMP_INTR)                                            \
    static void                                                                               \
    neon_cmp_array_i64_##OP_NAME(const int64_t *a, const int64_t *b, uint64_t *dst,           \
                                 size_t full)                                                 \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const int64_t *pa = a + (i << 6);                                                 \
            const int64_t *pb = b + (i << 6);                                                 \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const int64_t *qa = pa + g * 16;                                              \
                const int64_t *qb = pb + g * 16;                                              \
                c[g] = neon_narrow_16x64(                                                     \
                    CMP_INTR(vld1q_s64(qa), vld1q_s64(qb)),                                   \
                    CMP_INTR(vld1q_s64(qa + 2), vld1q_s64(qb + 2)),                           \
                    CMP_INTR(vld1q_s64(qa + 4), vld1q_s64(qb + 4)),                           \
                    CMP_INTR(vld1q_s64(qa + 6), vld1q_s64(qb + 6)),                           \
                    CMP_INTR(vld1q_s64(qa + 8), vld1q_s64(qb + 8)),                           \
                    CMP_INTR(vld1q_s64(qa + 10), vld1q_s64(qb + 10)),                         \
                    CMP_INTR(vld1q_s64(qa + 12), vld1q_s64(qb + 12)),                         \
                    CMP_INTR(vld1q_s64(qa + 14), vld1q_s64(qb + 14))                          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_ARRAY_I64_LOOP(gt, vcgtq_s64)
NEON_CMP_ARRAY_I64_LOOP(ge, vcgeq_s64)
NEON_CMP_ARRAY_I64_LOOP(lt, vcltq_s64)
NEON_CMP_ARRAY_I64_LOOP(le, vcleq_s64)
NEON_CMP_ARRAY_I64_LOOP(eq, vceqq_s64)
NEON_CMP_ARRAY_I64_LOOP(ne, neon_i64_ne)

#define NEON_CMP_ARRAY_I32_LOOP(OP_NAME, CMP_INTR)                                            \
    static void                                                                               \
    neon_cmp_array_i32_##OP_NAME(const int32_t *a, const int32_t *b, uint64_t *dst,           \
                                 size_t full)                                                 \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const int32_t *pa = a + (i << 6);                                                 \
            const int32_t *pb = b + (i << 6);                                                 \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const int32_t *qa = pa + g * 16;                                              \
                const int32_t *qb = pb + g * 16;                                              \
                c[g] = neon_narrow_16x32(                                                     \
                    CMP_INTR(vld1q_s32(qa), vld1q_s32(qb)),                                   \
                    CMP_INTR(vld1q_s32(qa + 4), vld1q_s32(qb + 4)),                           \
                    CMP_INTR(vld1q_s32(qa + 8), vld1q_s32(qb + 8)),                           \
                    CMP_INTR(vld1q_s32(qa + 12), vld1q_s32(qb + 12))                          \
                );                                                                            \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_ARRAY_I32_LOOP(gt, vcgtq_s32)
NEON_CMP_ARRAY_I32_LOOP(ge, vcgeq_s32)
NEON_CMP_ARRAY_I32_LOOP(lt, vcltq_s32)
NEON_CMP_ARRAY_I32_LOOP(le, vcleq_s32)
NEON_CMP_ARRAY_I32_LOOP(eq, vceqq_s32)
NEON_CMP_ARRAY_I32_LOOP(ne, neon_i32_ne)

#define NEON_CMP_RANGE_F64_AND_LOOP(NAME, CMP1, CMP2)                                         \
    static void                                                                               \
    neon_cmp_range_f64_##NAME(const double *src, uint64_t *dst, size_t full,                  \
                              float64x2_t vc1, float64x2_t vc2)                               \
    {                                                                                         \
        for (size_t i = 0; i < full; i++) {                                                   \
            const double *p = src + (i << 6);                                                 \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const double *q = p + g * 16;                                                 \
                uint64x2_t r[8];                                                              \
                for (int j = 0; j < 8; j++) {                                                 \
                    float64x2_t v = vld1q_f64(q + j * 2);                                     \
                    r[j] = vandq_u64(CMP1(v, vc1), CMP2(v, vc2));                             \
                }                                                                             \
                c[g] = neon_narrow_16x64(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);     \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

#define NEON_CMP_RANGE_F64_U64_LOOP(NAME, CMP_U64)                                            \
    static void                                                                               \
    neon_cmp_range_f64_u64_##NAME(const double *src, uint64_t *dst, size_t full,              \
                                  uint64_t lo, uint64_t span)                                 \
    {                                                                                         \
        uint64x2_t vlo = vdupq_n_u64(lo);                                                     \
        uint64x2_t vspan = vdupq_n_u64(span);                                                 \
        for (size_t i = 0; i < full; i++) {                                                   \
            const double *p = src + (i << 6);                                                 \
            uint8x16_t c[4];                                                                  \
            for (int g = 0; g < 4; g++) {                                                     \
                const double *q = p + g * 16;                                                 \
                uint64x2_t r[8];                                                              \
                for (int j = 0; j < 8; j++) {                                                 \
                    uint64x2_t u = vreinterpretq_u64_f64(vld1q_f64(q + j * 2));               \
                    r[j] = CMP_U64(vsubq_u64(u, vlo), vspan);                                 \
                }                                                                             \
                c[g] = neon_narrow_16x64(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);     \
            }                                                                                 \
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);                           \
        }                                                                                     \
    }

NEON_CMP_RANGE_F64_U64_LOOP(lt, vcltq_u64)
NEON_CMP_RANGE_F64_U64_LOOP(le, vcleq_u64)

NEON_CMP_RANGE_F64_AND_LOOP(ge_lt, vcgeq_f64, vcltq_f64)
NEON_CMP_RANGE_F64_AND_LOOP(gt_lt, vcgtq_f64, vcltq_f64)
NEON_CMP_RANGE_F64_AND_LOOP(ge_le, vcgeq_f64, vcleq_f64)
NEON_CMP_RANGE_F64_AND_LOOP(gt_le, vcgtq_f64, vcleq_f64)
#endif

void
bm_cmp_scalar_f64(const double *src, uint64_t *dst, size_t n, int op, double scalar)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_scalar_f64_avx512(src, dst, n, op, scalar);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_scalar_f64_avx2(src, dst, n, op, scalar);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    float64x2_t vc = vdupq_n_f64(scalar);
    switch (op) {
    case BM_CMP_GT: neon_cmp_scalar_f64_gt(src, dst, full, vc); break;
    case BM_CMP_GE: neon_cmp_scalar_f64_ge(src, dst, full, vc); break;
    case BM_CMP_LT: neon_cmp_scalar_f64_lt(src, dst, full, vc); break;
    case BM_CMP_LE: neon_cmp_scalar_f64_le(src, dst, full, vc); break;
    case BM_CMP_EQ: neon_cmp_scalar_f64_eq(src, dst, full, vc); break;
    default:        neon_cmp_scalar_f64_ne(src, dst, full, vc); break;
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const double *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_f64(p[k], scalar, op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_scalar_f32(const float *src, uint64_t *dst, size_t n, int op, float scalar)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_scalar_f32_avx512(src, dst, n, op, scalar);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_scalar_f32_avx2(src, dst, n, op, scalar);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    float32x4_t vc = vdupq_n_f32(scalar);
    switch (op) {
    case BM_CMP_GT: neon_cmp_scalar_f32_gt(src, dst, full, vc); break;
    case BM_CMP_GE: neon_cmp_scalar_f32_ge(src, dst, full, vc); break;
    case BM_CMP_LT: neon_cmp_scalar_f32_lt(src, dst, full, vc); break;
    case BM_CMP_LE: neon_cmp_scalar_f32_le(src, dst, full, vc); break;
    case BM_CMP_EQ: neon_cmp_scalar_f32_eq(src, dst, full, vc); break;
    default:        neon_cmp_scalar_f32_ne(src, dst, full, vc); break;
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const float *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_f32(p[k], scalar, op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_scalar_i64(const int64_t *src, uint64_t *dst, size_t n, int op, int64_t scalar)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_scalar_i64_avx512(src, dst, n, op, scalar);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_scalar_i64_avx2(src, dst, n, op, scalar);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int64x2_t vc = vdupq_n_s64(scalar);
    switch (op) {
    case BM_CMP_GT: neon_cmp_scalar_i64_gt(src, dst, full, vc); break;
    case BM_CMP_GE: neon_cmp_scalar_i64_ge(src, dst, full, vc); break;
    case BM_CMP_LT: neon_cmp_scalar_i64_lt(src, dst, full, vc); break;
    case BM_CMP_LE: neon_cmp_scalar_i64_le(src, dst, full, vc); break;
    case BM_CMP_EQ: neon_cmp_scalar_i64_eq(src, dst, full, vc); break;
    default:        neon_cmp_scalar_i64_ne(src, dst, full, vc); break;
    }
#else
    for (size_t i = 0; i < full; i++) {
        const int64_t *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_i64(p[k], scalar, op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_scalar_i32(const int32_t *src, uint64_t *dst, size_t n, int op, int32_t scalar)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_scalar_i32_avx512(src, dst, n, op, scalar);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_scalar_i32_avx2(src, dst, n, op, scalar);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int32x4_t vc = vdupq_n_s32(scalar);
    switch (op) {
    case BM_CMP_GT: neon_cmp_scalar_i32_gt(src, dst, full, vc); break;
    case BM_CMP_GE: neon_cmp_scalar_i32_ge(src, dst, full, vc); break;
    case BM_CMP_LT: neon_cmp_scalar_i32_lt(src, dst, full, vc); break;
    case BM_CMP_LE: neon_cmp_scalar_i32_le(src, dst, full, vc); break;
    case BM_CMP_EQ: neon_cmp_scalar_i32_eq(src, dst, full, vc); break;
    default:        neon_cmp_scalar_i32_ne(src, dst, full, vc); break;
    }
#else
    for (size_t i = 0; i < full; i++) {
        const int32_t *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_i32(p[k], scalar, op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(p[k], scalar, op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_array_f64(const double *a, const double *b, uint64_t *dst, size_t n, int op)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_array_f64_avx512(a, b, dst, n, op);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_array_f64_avx2(a, b, dst, n, op);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    switch (op) {
    case BM_CMP_GT: neon_cmp_array_f64_gt(a, b, dst, full); break;
    case BM_CMP_GE: neon_cmp_array_f64_ge(a, b, dst, full); break;
    case BM_CMP_LT: neon_cmp_array_f64_lt(a, b, dst, full); break;
    case BM_CMP_LE: neon_cmp_array_f64_le(a, b, dst, full); break;
    case BM_CMP_EQ: neon_cmp_array_f64_eq(a, b, dst, full); break;
    default:        neon_cmp_array_f64_ne(a, b, dst, full); break;
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const double *pa = a + (i << 6);
        const double *pb = b + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_f64(pa[k], pb[k], op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *pa = a + (full << 6);
        const double *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_array_f32(const float *a, const float *b, uint64_t *dst, size_t n, int op)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_array_f32_avx512(a, b, dst, n, op);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_array_f32_avx2(a, b, dst, n, op);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    switch (op) {
    case BM_CMP_GT: neon_cmp_array_f32_gt(a, b, dst, full); break;
    case BM_CMP_GE: neon_cmp_array_f32_ge(a, b, dst, full); break;
    case BM_CMP_LT: neon_cmp_array_f32_lt(a, b, dst, full); break;
    case BM_CMP_LE: neon_cmp_array_f32_le(a, b, dst, full); break;
    case BM_CMP_EQ: neon_cmp_array_f32_eq(a, b, dst, full); break;
    default:        neon_cmp_array_f32_ne(a, b, dst, full); break;
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const float *pa = a + (i << 6);
        const float *pb = b + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_f32(pa[k], pb[k], op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *pa = a + (full << 6);
        const float *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_f32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_array_i64(const int64_t *a, const int64_t *b, uint64_t *dst, size_t n, int op)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_array_i64_avx512(a, b, dst, n, op);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_array_i64_avx2(a, b, dst, n, op);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    switch (op) {
    case BM_CMP_GT: neon_cmp_array_i64_gt(a, b, dst, full); break;
    case BM_CMP_GE: neon_cmp_array_i64_ge(a, b, dst, full); break;
    case BM_CMP_LT: neon_cmp_array_i64_lt(a, b, dst, full); break;
    case BM_CMP_LE: neon_cmp_array_i64_le(a, b, dst, full); break;
    case BM_CMP_EQ: neon_cmp_array_i64_eq(a, b, dst, full); break;
    default:        neon_cmp_array_i64_ne(a, b, dst, full); break;
    }
#else
    for (size_t i = 0; i < full; i++) {
        const int64_t *pa = a + (i << 6);
        const int64_t *pb = b + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_i64(pa[k], pb[k], op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *pa = a + (full << 6);
        const int64_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i64(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_array_i32(const int32_t *a, const int32_t *b, uint64_t *dst, size_t n, int op)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_array_i32_avx512(a, b, dst, n, op);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_array_i32_avx2(a, b, dst, n, op);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    switch (op) {
    case BM_CMP_GT: neon_cmp_array_i32_gt(a, b, dst, full); break;
    case BM_CMP_GE: neon_cmp_array_i32_ge(a, b, dst, full); break;
    case BM_CMP_LT: neon_cmp_array_i32_lt(a, b, dst, full); break;
    case BM_CMP_LE: neon_cmp_array_i32_le(a, b, dst, full); break;
    case BM_CMP_EQ: neon_cmp_array_i32_eq(a, b, dst, full); break;
    default:        neon_cmp_array_i32_ne(a, b, dst, full); break;
    }
#else
    for (size_t i = 0; i < full; i++) {
        const int32_t *pa = a + (i << 6);
        const int32_t *pb = b + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)cmp_i32(pa[k], pb[k], op)) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *pa = a + (full << 6);
        const int32_t *pb = b + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)cmp_i32(pa[k], pb[k], op)) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_range_f64(const double *src, uint64_t *dst, size_t n, int op1, double c1, int op2, double c2, int combine)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_range_f64_avx512(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_range_f64_avx2(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    uint64_t u1 = 0, u2 = 0;
    memcpy(&u1, &c1, sizeof(u1));
    memcpy(&u2, &c2, sizeof(u2));
    int pos_finite = (combine == BM_OP_AND && u1 > 0ULL && u1 < 0x7ff0000000000000ULL
                      && u2 > u1 && u2 < 0x7ff0000000000000ULL);
    if (pos_finite && op1 == BM_CMP_GE && op2 == BM_CMP_LT) {
        neon_cmp_range_f64_u64_lt(src, dst, full, u1, u2 - u1);
    } else if (pos_finite && op1 == BM_CMP_GE && op2 == BM_CMP_LE) {
        neon_cmp_range_f64_u64_le(src, dst, full, u1, u2 - u1);
    } else if (pos_finite && op1 == BM_CMP_GT && op2 == BM_CMP_LT && u1 + 1ULL < u2) {
        neon_cmp_range_f64_u64_lt(src, dst, full, u1 + 1ULL, u2 - (u1 + 1ULL));
    } else if (pos_finite && op1 == BM_CMP_GT && op2 == BM_CMP_LE) {
        neon_cmp_range_f64_u64_le(src, dst, full, u1 + 1ULL, u2 - (u1 + 1ULL));
    } else if (combine == BM_OP_AND && op1 == BM_CMP_GE && op2 == BM_CMP_LT) {
        float64x2_t vc1 = vdupq_n_f64(c1);
        float64x2_t vc2 = vdupq_n_f64(c2);
        neon_cmp_range_f64_ge_lt(src, dst, full, vc1, vc2);
    } else if (combine == BM_OP_AND && op1 == BM_CMP_GT && op2 == BM_CMP_LT) {
        float64x2_t vc1 = vdupq_n_f64(c1);
        float64x2_t vc2 = vdupq_n_f64(c2);
        neon_cmp_range_f64_gt_lt(src, dst, full, vc1, vc2);
    } else if (combine == BM_OP_AND && op1 == BM_CMP_GE && op2 == BM_CMP_LE) {
        float64x2_t vc1 = vdupq_n_f64(c1);
        float64x2_t vc2 = vdupq_n_f64(c2);
        neon_cmp_range_f64_ge_le(src, dst, full, vc1, vc2);
    } else if (combine == BM_OP_AND && op1 == BM_CMP_GT && op2 == BM_CMP_LE) {
        float64x2_t vc1 = vdupq_n_f64(c1);
        float64x2_t vc2 = vdupq_n_f64(c2);
        neon_cmp_range_f64_gt_le(src, dst, full, vc1, vc2);
    } else {
        float64x2_t vc1 = vdupq_n_f64(c1);
        float64x2_t vc2 = vdupq_n_f64(c2);
        for (size_t i = 0; i < full; i++) {
            const double *p = src + (i << 6);
            uint8x16_t c[4];
            for (int g = 0; g < 4; g++) {
                const double *q = p + g * 16;
                uint64x2_t r[8];
                for (int j = 0; j < 8; j++) {
                    float64x2_t v = vld1q_f64(q + j * 2);
                    uint64x2_t m1 = neon_cmp_f64(v, vc1, op1);
                    uint64x2_t m2 = neon_cmp_f64(v, vc2, op2);
                    r[j] = combine == BM_OP_AND ? vandq_u64(m1, m2)
                         : combine == BM_OP_OR  ? vorrq_u64(m1, m2)
                         :                        veorq_u64(m1, m2);
                }
                c[g] = neon_narrow_16x64(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
            }
            dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);
        }
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const double *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            uint64_t b1 = (uint64_t)cmp_f64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const double *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_range_f32(const float *src, uint64_t *dst, size_t n, int op1, float c1, int op2, float c2, int combine)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_range_f32_avx512(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
    if (hk_has_avx2()) {
        bm_cmp_range_f32_avx2(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
#endif
    size_t full = n >> 6;
#if defined(__aarch64__)
    int had_invalid = fetestexcept(FE_INVALID);
    float32x4_t vc1 = vdupq_n_f32(c1);
    float32x4_t vc2 = vdupq_n_f32(c2);
    for (size_t i = 0; i < full; i++) {
        const float *p = src + (i << 6);
        uint8x16_t c[4];
        for (int g = 0; g < 4; g++) {
            const float *q = p + g * 16;
            uint32x4_t r[4];
            for (int j = 0; j < 4; j++) {
                float32x4_t v = vld1q_f32(q + j * 4);
                uint32x4_t m1 = neon_cmp_f32(v, vc1, op1);
                uint32x4_t m2 = neon_cmp_f32(v, vc2, op2);
                r[j] = combine == BM_OP_AND ? vandq_u32(m1, m2)
                     : combine == BM_OP_OR  ? vorrq_u32(m1, m2)
                     :                        veorq_u32(m1, m2);
            }
            c[g] = neon_narrow_16x32(r[0], r[1], r[2], r[3]);
        }
        dst[i] = neon_pack_64_u8_masks(c[0], c[1], c[2], c[3]);
    }
    if (!had_invalid) {
        feclearexcept(FE_INVALID);
    }
#else
    for (size_t i = 0; i < full; i++) {
        const float *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            uint64_t b1 = (uint64_t)cmp_f32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[i] = w;
    }
#endif
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const float *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_f32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_f32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_range_i64(const int64_t *src, uint64_t *dst, size_t n, int op1, int64_t c1, int op2, int64_t c2, int combine)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_range_i64_avx512(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
#endif
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int64_t *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            uint64_t b1 = (uint64_t)cmp_i64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int64_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_i64(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i64(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

void
bm_cmp_range_i32(const int32_t *src, uint64_t *dst, size_t n, int op1, int32_t c1, int op2, int32_t c2, int combine)
{
    if (n == 0) {
        return;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        bm_cmp_range_i32_avx512(src, dst, n, op1, c1, op2, c2, combine);
        return;
    }
#endif
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const int32_t *p = src + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            uint64_t b1 = (uint64_t)cmp_i32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const int32_t *p = src + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            uint64_t b1 = (uint64_t)cmp_i32(p[k], c1, op1);
            uint64_t b2 = (uint64_t)cmp_i32(p[k], c2, op2);
            w |= combine_word(b1, b2, combine) << k;
        }
        dst[full] = w;
    }
}

/* ---- Unary IEEE-754 predicates (pure bit tests: never trap even on sNaN) ---- */

static inline int
pred_f64_bits(uint64_t u, int pred)
{
    const uint64_t exp_mask = 0x7ff0000000000000ULL;
    const uint64_t abs_mask = 0x7fffffffffffffffULL;
    uint64_t a = u & abs_mask;
    switch (pred) {
    case BM_PRED_ISFINITE: return a < exp_mask;
    case BM_PRED_ISNAN:    return a > exp_mask;
    default:               return a == exp_mask;
    }
}

static inline int
pred_f32_bits(uint32_t u, int pred)
{
    const uint32_t exp_mask = 0x7f800000U;
    const uint32_t abs_mask = 0x7fffffffU;
    uint32_t a = u & abs_mask;
    switch (pred) {
    case BM_PRED_ISFINITE: return a < exp_mask;
    case BM_PRED_ISNAN:    return a > exp_mask;
    default:               return a == exp_mask;
    }
}

void
bm_unary_pred_f64(const double *src, uint64_t *dst, size_t n, int pred)
{
#if defined(__x86_64__)
    if (n > 0 && hk_has_avx512()) {
        bm_unary_pred_f64_avx512(src, dst, n, pred);
        return;
    }
#endif
    const uint64_t *bits = (const uint64_t *)src;
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const uint64_t *p = bits + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)pred_f64_bits(p[k], pred)) << k;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint64_t *p = bits + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)pred_f64_bits(p[k], pred)) << k;
        }
        dst[full] = w;
    }
}

void
bm_unary_pred_f32(const float *src, uint64_t *dst, size_t n, int pred)
{
#if defined(__x86_64__)
    if (n > 0 && hk_has_avx512()) {
        bm_unary_pred_f32_avx512(src, dst, n, pred);
        return;
    }
#endif
    const uint32_t *bits = (const uint32_t *)src;
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        const uint32_t *p = bits + (i << 6);
        uint64_t w = 0;
        for (size_t k = 0; k < 64; k++) {
            w |= ((uint64_t)pred_f32_bits(p[k], pred)) << k;
        }
        dst[i] = w;
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t w = 0;
        const uint32_t *p = bits + (full << 6);
        for (size_t k = 0; k < rem; k++) {
            w |= ((uint64_t)pred_f32_bits(p[k], pred)) << k;
        }
        dst[full] = w;
    }
}

/* ---- Word-level bitwise ops and reductions ---- */

void
bm_binop(const uint64_t *a, const uint64_t *b, uint64_t *dst, size_t n, int op)
{
    size_t nwords = bm_word_count(n);
    if (nwords == 0) {
        return;
    }
    switch (op) {
    case BM_OP_AND:
        for (size_t i = 0; i < nwords; i++) {
            dst[i] = a[i] & b[i];
        }
        break;
    case BM_OP_OR:
        for (size_t i = 0; i < nwords; i++) {
            dst[i] = a[i] | b[i];
        }
        break;
    default:
        for (size_t i = 0; i < nwords; i++) {
            dst[i] = a[i] ^ b[i];
        }
        break;
    }
    dst[nwords - 1] &= bm_tail_mask(n);
}

void
bm_not(const uint64_t *src, uint64_t *dst, size_t n)
{
    size_t nwords = bm_word_count(n);
    if (nwords == 0) {
        return;
    }
    for (size_t i = 0; i < nwords; i++) {
        dst[i] = ~src[i];
    }
    dst[nwords - 1] &= bm_tail_mask(n);
}

int
bm_any(const uint64_t *src, size_t n)
{
    size_t nwords = bm_word_count(n);
    for (size_t i = 0; i < nwords; i++) {
        if (src[i] != 0) {
            return 1;
        }
    }
    return 0;
}

int
bm_all(const uint64_t *src, size_t n)
{
    if (n == 0) {
        return 1;
    }
    size_t nwords = bm_word_count(n);
    for (size_t i = 0; i + 1 < nwords; i++) {
        if (src[i] != ~0ULL) {
            return 0;
        }
    }
    return src[nwords - 1] == bm_tail_mask(n);
}

size_t
bm_count(const uint64_t *src, size_t n)
{
    size_t nwords = bm_word_count(n);
    if (nwords == 0) {
        return 0;
    }
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        return bm_count_avx512(src, n);
    }
    if (hk_has_avx2()) {
        return bm_count_avx2(src, n);
    }
#endif
#if defined(__aarch64__)
    size_t total = 0;
    const uint8_t *bytes = (const uint8_t *)src;
    size_t nbytes = nwords * 8;
    size_t i = 0;
    /* Process in chunks of 32 bytes (2x uint8x16_t) and widen before overflow. */
    while (i + 128 <= nbytes) {
        uint8x16_t acc = vcntq_u8(vld1q_u8(bytes + i));
        for (size_t j = 16; j < 128; j += 16) {
            acc = vaddq_u8(acc, vcntq_u8(vld1q_u8(bytes + i + j)));
        }
        total += (size_t)vaddlvq_u8(acc);
        i += 128;
    }
    while (i < nbytes) {
        uint64_t w;
        memcpy(&w, bytes + i, 8);
        total += (size_t)__builtin_popcountll(w);
        i += 8;
    }
    return total;
#else
    size_t total = 0;
    for (size_t i = 0; i < nwords; i++) {
        total += (size_t)__builtin_popcountll(src[i]);
    }
    return total;
#endif
}

/* Compile-time lookup tables for branchless dense `bm_nonzero` (8 bits per step). */
static const uint8_t BM_BYTE_POS[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0}, {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0}, {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0}, {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0}, {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0}, {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0}, {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0}, {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0}, {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0}, {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0}, {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0}, {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0}, {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0}, {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0}, {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0}, {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0}, {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0}, {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0}, {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0}, {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0}, {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0}, {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0}, {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0}, {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0}, {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0}, {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0}, {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0}, {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0}, {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0}, {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0}, {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0}, {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0}, {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7}
};

static const uint8_t BM_BYTE_CNT[256] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    4, 5, 5, 6, 5, 6, 6, 7, 5, 6, 6, 7, 6, 7, 7, 8
};

#if defined(__x86_64__)
__attribute__((target("avx2,bmi,bmi2,popcnt")))
static size_t
bm_nonzero_avx2(const uint64_t *src, int64_t *dst, size_t n, size_t capacity)
{
    size_t nwords = bm_word_count(n);
    size_t out = 0;
    size_t i = 0;
    if (capacity * 32ULL <= n) {
        /* Regime 1: very sparse (<= 3.1%) — branchless 2-bit extraction per 64-bit word. */
        while (i < nwords && out + 64 <= capacity) {
            uint64_t b0 = src[i];
            uint64_t b1 = b0 & (b0 - 1ULL);
            int64_t base = (int64_t)(i << 6);
            dst[out + 0] = base + __builtin_ctzll(b0 | (1ULL << 63));
            dst[out + 1] = base + __builtin_ctzll(b1 | (1ULL << 63));
            out += (size_t)(b0 != 0) + (size_t)(b1 != 0);
            uint64_t b2 = b1 & (b1 - 1ULL);
            if (__builtin_expect(b2 != 0, 0)) {
                while (b2 != 0) {
                    dst[out++] = base + __builtin_ctzll(b2);
                    b2 &= b2 - 1ULL;
                }
            }
            i++;
        }
    } else if (capacity * 8ULL <= n) {
        /* Regime 2: medium sparse (3.1%–12.5%) — split into two 32-bit halves, 4 bits each. */
        while (i < nwords && out + 64 <= capacity) {
            uint64_t w = src[i];
            int64_t base = (int64_t)(i << 6);
            uint32_t l0 = (uint32_t)w;
            uint32_t l1 = l0 & (l0 - 1U);
            uint32_t l2 = l1 & (l1 - 1U);
            uint32_t l3 = l2 & (l2 - 1U);
            dst[out + 0] = base + __builtin_ctz(l0 | (1U << 31));
            dst[out + 1] = base + __builtin_ctz(l1 | (1U << 31));
            dst[out + 2] = base + __builtin_ctz(l2 | (1U << 31));
            dst[out + 3] = base + __builtin_ctz(l3 | (1U << 31));
            out += (size_t)(l0 != 0) + (size_t)(l1 != 0) + (size_t)(l2 != 0) + (size_t)(l3 != 0);
            uint32_t l4 = l3 & (l3 - 1U);
            if (__builtin_expect(l4 != 0, 0)) {
                while (l4 != 0) {
                    dst[out++] = base + __builtin_ctz(l4);
                    l4 &= l4 - 1U;
                }
            }
            int64_t hbase = base + 32;
            uint32_t h0 = (uint32_t)(w >> 32);
            uint32_t h1 = h0 & (h0 - 1U);
            uint32_t h2 = h1 & (h1 - 1U);
            uint32_t h3 = h2 & (h2 - 1U);
            dst[out + 0] = hbase + __builtin_ctz(h0 | (1U << 31));
            dst[out + 1] = hbase + __builtin_ctz(h1 | (1U << 31));
            dst[out + 2] = hbase + __builtin_ctz(h2 | (1U << 31));
            dst[out + 3] = hbase + __builtin_ctz(h3 | (1U << 31));
            out += (size_t)(h0 != 0) + (size_t)(h1 != 0) + (size_t)(h2 != 0) + (size_t)(h3 != 0);
            uint32_t h4 = h3 & (h3 - 1U);
            if (__builtin_expect(h4 != 0, 0)) {
                while (h4 != 0) {
                    dst[out++] = hbase + __builtin_ctz(h4);
                    h4 &= h4 - 1U;
                }
            }
            i++;
        }
    } else {
        /* Regime 3: dense (> 12.5%) — branchless AVX2 8-byte LUT. */
        const __m256i veight = _mm256_set1_epi64x(8);
        while (i < nwords && out + 64 <= capacity) {
            uint64_t bits = src[i];
            __m256i vbase = _mm256_set1_epi64x((int64_t)(i << 6));
            for (int byte_idx = 0; byte_idx < 8; byte_idx++) {
                uint8_t byte = (uint8_t)(bits >> (byte_idx * 8));
                int32_t pos_lo, pos_hi;
                memcpy(&pos_lo, BM_BYTE_POS[byte], 4);
                memcpy(&pos_hi, BM_BYTE_POS[byte] + 4, 4);
                __m256i lo = _mm256_add_epi64(vbase, _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(pos_lo)));
                __m256i hi = _mm256_add_epi64(vbase, _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(pos_hi)));
                _mm256_storeu_si256((__m256i *)(dst + out), lo);
                _mm256_storeu_si256((__m256i *)(dst + out + 4), hi);
                out += BM_BYTE_CNT[byte];
                vbase = _mm256_add_epi64(vbase, veight);
            }
            i++;
        }
    }
    /* Exact scalar tail so no write can exceed `capacity`. */
    for (; i < nwords; i++) {
        uint64_t bits = src[i];
        int64_t base = (int64_t)(i << 6);
        while (bits != 0) {
            dst[out++] = base + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
        }
    }
    return out;
}

BM_AVX512_TGT
static size_t
bm_nonzero_avx512(const uint64_t *src, int64_t *dst, size_t n, size_t capacity)
{
    size_t nwords = bm_word_count(n);
    size_t out = 0;
    size_t i = 0;
    if (capacity * 32ULL <= n) {
        while (i < nwords && out + 64 <= capacity) {
            uint64_t b0 = src[i];
            uint64_t b1 = b0 & (b0 - 1ULL);
            int64_t base = (int64_t)(i << 6);
            dst[out + 0] = base + __builtin_ctzll(b0 | (1ULL << 63));
            dst[out + 1] = base + __builtin_ctzll(b1 | (1ULL << 63));
            out += (size_t)(b0 != 0) + (size_t)(b1 != 0);
            uint64_t b2 = b1 & (b1 - 1ULL);
            if (__builtin_expect(b2 != 0, 0)) {
                while (b2 != 0) {
                    dst[out++] = base + __builtin_ctzll(b2);
                    b2 &= b2 - 1ULL;
                }
            }
            i++;
        }
    } else if (capacity * 8ULL <= n) {
        while (i < nwords && out + 64 <= capacity) {
            uint64_t w = src[i];
            int64_t base = (int64_t)(i << 6);
            uint32_t l0 = (uint32_t)w;
            uint32_t l1 = l0 & (l0 - 1U);
            uint32_t l2 = l1 & (l1 - 1U);
            uint32_t l3 = l2 & (l2 - 1U);
            dst[out + 0] = base + __builtin_ctz(l0 | (1U << 31));
            dst[out + 1] = base + __builtin_ctz(l1 | (1U << 31));
            dst[out + 2] = base + __builtin_ctz(l2 | (1U << 31));
            dst[out + 3] = base + __builtin_ctz(l3 | (1U << 31));
            out += (size_t)(l0 != 0) + (size_t)(l1 != 0) + (size_t)(l2 != 0) + (size_t)(l3 != 0);
            uint32_t l4 = l3 & (l3 - 1U);
            if (__builtin_expect(l4 != 0, 0)) {
                while (l4 != 0) {
                    dst[out++] = base + __builtin_ctz(l4);
                    l4 &= l4 - 1U;
                }
            }
            int64_t hbase = base + 32;
            uint32_t h0 = (uint32_t)(w >> 32);
            uint32_t h1 = h0 & (h0 - 1U);
            uint32_t h2 = h1 & (h1 - 1U);
            uint32_t h3 = h2 & (h2 - 1U);
            dst[out + 0] = hbase + __builtin_ctz(h0 | (1U << 31));
            dst[out + 1] = hbase + __builtin_ctz(h1 | (1U << 31));
            dst[out + 2] = hbase + __builtin_ctz(h2 | (1U << 31));
            dst[out + 3] = hbase + __builtin_ctz(h3 | (1U << 31));
            out += (size_t)(h0 != 0) + (size_t)(h1 != 0) + (size_t)(h2 != 0) + (size_t)(h3 != 0);
            uint32_t h4 = h3 & (h3 - 1U);
            if (__builtin_expect(h4 != 0, 0)) {
                while (h4 != 0) {
                    dst[out++] = hbase + __builtin_ctz(h4);
                    h4 &= h4 - 1U;
                }
            }
            i++;
        }
    } else {
        /* Regime 3: dense (> 12.5%) — 8 indices per byte in a single zmm store. */
        const __m512i veight = _mm512_set1_epi64(8);
        while (i < nwords && out + 64 <= capacity) {
            uint64_t bits = src[i];
            __m512i vbase = _mm512_set1_epi64((long long)(i << 6));
            for (int byte_idx = 0; byte_idx < 8; byte_idx++) {
                uint8_t byte = (uint8_t)(bits >> (byte_idx * 8));
                __m128i pos = _mm_loadl_epi64((const __m128i *)BM_BYTE_POS[byte]);
                __m512i idx = _mm512_add_epi64(vbase, _mm512_cvtepu8_epi64(pos));
                _mm512_storeu_si512((void *)(dst + out), idx);
                out += BM_BYTE_CNT[byte];
                vbase = _mm512_add_epi64(vbase, veight);
            }
            i++;
        }
    }
    for (; i < nwords; i++) {
        uint64_t bits = src[i];
        int64_t base = (int64_t)(i << 6);
        while (bits != 0) {
            dst[out++] = base + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
        }
    }
    return out;
}
#endif

size_t
bm_nonzero(const uint64_t *src, int64_t *dst, size_t n, size_t capacity)
{
#if defined(__x86_64__)
    if (hk_has_avx512()) {
        return bm_nonzero_avx512(src, dst, n, capacity);
    }
    if (hk_has_avx2()) {
        return bm_nonzero_avx2(src, dst, n, capacity);
    }
#endif
    size_t nwords = bm_word_count(n);
    size_t out = 0;
    size_t i = 0;
    if (capacity * 32ULL <= n) {
        /* Regime 1: very sparse (<= 3.1%) — branchless 2-bit extraction per 64-bit word. */
        while (i < nwords && out + 64 <= capacity) {
            uint64_t b0 = src[i];
            uint64_t b1 = b0 & (b0 - 1ULL);
            int64_t base = (int64_t)(i << 6);
            dst[out + 0] = base + __builtin_ctzll(b0 | (1ULL << 63));
            dst[out + 1] = base + __builtin_ctzll(b1 | (1ULL << 63));
            out += (size_t)(b0 != 0) + (size_t)(b1 != 0);
            uint64_t b2 = b1 & (b1 - 1ULL);
            if (__builtin_expect(b2 != 0, 0)) {
                while (b2 != 0) {
                    dst[out++] = base + __builtin_ctzll(b2);
                    b2 &= b2 - 1ULL;
                }
            }
            i++;
        }
    } else if (capacity * 8ULL <= n) {
        /* Regime 2: medium sparse (3.1%–12.5%) — split into two 32-bit halves, 4 bits each. */
        while (i < nwords && out + 64 <= capacity) {
            uint64_t w = src[i];
            int64_t base = (int64_t)(i << 6);
            uint32_t l0 = (uint32_t)w;
            uint32_t l1 = l0 & (l0 - 1U);
            uint32_t l2 = l1 & (l1 - 1U);
            uint32_t l3 = l2 & (l2 - 1U);
            dst[out + 0] = base + __builtin_ctz(l0 | (1U << 31));
            dst[out + 1] = base + __builtin_ctz(l1 | (1U << 31));
            dst[out + 2] = base + __builtin_ctz(l2 | (1U << 31));
            dst[out + 3] = base + __builtin_ctz(l3 | (1U << 31));
            out += (size_t)(l0 != 0) + (size_t)(l1 != 0) + (size_t)(l2 != 0) + (size_t)(l3 != 0);
            uint32_t l4 = l3 & (l3 - 1U);
            if (__builtin_expect(l4 != 0, 0)) {
                while (l4 != 0) {
                    dst[out++] = base + __builtin_ctz(l4);
                    l4 &= l4 - 1U;
                }
            }
            int64_t hbase = base + 32;
            uint32_t h0 = (uint32_t)(w >> 32);
            uint32_t h1 = h0 & (h0 - 1U);
            uint32_t h2 = h1 & (h1 - 1U);
            uint32_t h3 = h2 & (h2 - 1U);
            dst[out + 0] = hbase + __builtin_ctz(h0 | (1U << 31));
            dst[out + 1] = hbase + __builtin_ctz(h1 | (1U << 31));
            dst[out + 2] = hbase + __builtin_ctz(h2 | (1U << 31));
            dst[out + 3] = hbase + __builtin_ctz(h3 | (1U << 31));
            out += (size_t)(h0 != 0) + (size_t)(h1 != 0) + (size_t)(h2 != 0) + (size_t)(h3 != 0);
            uint32_t h4 = h3 & (h3 - 1U);
            if (__builtin_expect(h4 != 0, 0)) {
                while (h4 != 0) {
                    dst[out++] = hbase + __builtin_ctz(h4);
                    h4 &= h4 - 1U;
                }
            }
            i++;
        }
    }
#if defined(__aarch64__)
    else {
        /* Regime 3: dense (> 12.5%) — branchless NEON 8-byte LUT. */
        int64x2_t veight = vdupq_n_s64(8);
        while (i < nwords && out + 64 <= capacity) {
            uint64_t bits = src[i];
            int64x2_t vbase = vdupq_n_s64((int64_t)(i << 6));
            for (int byte_idx = 0; byte_idx < 8; byte_idx++) {
                uint8_t byte = (uint8_t)(bits >> (byte_idx * 8));
                uint16x8_t u16 = vmovl_u8(vld1_u8(BM_BYTE_POS[byte]));
                uint32x4_t u32_lo = vmovl_u16(vget_low_u16(u16));
                uint32x4_t u32_hi = vmovl_u16(vget_high_u16(u16));
                vst1q_s64(dst + out + 0, vaddq_s64(vbase, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(u32_lo)))));
                vst1q_s64(dst + out + 2, vaddq_s64(vbase, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(u32_lo)))));
                vst1q_s64(dst + out + 4, vaddq_s64(vbase, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(u32_hi)))));
                vst1q_s64(dst + out + 6, vaddq_s64(vbase, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(u32_hi)))));
                out += BM_BYTE_CNT[byte];
                vbase = vaddq_s64(vbase, veight);
            }
            i++;
        }
    }
#endif
    /* Exact scalar tail so no write can exceed `capacity`. */
    for (; i < nwords; i++) {
        uint64_t bits = src[i];
        int64_t base = (int64_t)(i << 6);
        while (bits != 0) {
            dst[out++] = base + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
        }
    }
    return out;
}

/* ---- Selection: compress, where, maskfill ---- */

#define DEFINE_COMPRESS(SZ, T)                                                              \
    static size_t                                                                           \
    bm_compress_##SZ(const void *data, const uint64_t *mask, void *dst, size_t n)           \
    {                                                                                       \
        const T *src = (const T *)data;                                                     \
        T *out = (T *)dst;                                                                  \
        size_t nwords = bm_word_count(n);                                                   \
        size_t pos = 0;                                                                     \
        for (size_t i = 0; i < nwords; i++) {                                               \
            while (i + 4 <= nwords && (mask[i] | mask[i + 1] | mask[i + 2] | mask[i + 3]) == 0) { \
                i += 4;                                                                     \
            }                                                                               \
            if (i >= nwords) {                                                              \
                break;                                                                      \
            }                                                                               \
            uint64_t bits = mask[i];                                                        \
            if (bits == 0) {                                                                \
                continue;                                                                   \
            }                                                                               \
            size_t base = i << 6;                                                           \
            if ((bits & (bits - 1ULL)) == 0) {                                              \
                out[pos++] = src[base + (size_t)__builtin_ctzll(bits)];                     \
                continue;                                                                   \
            }                                                                               \
            if (bits == ~0ULL) {                                                            \
                if (out != src) {                                                           \
                    memcpy(out + pos, src + base, 64 * sizeof(T));                          \
                } else if (pos != base) {                                                   \
                    memmove(out + pos, src + base, 64 * sizeof(T));                         \
                }                                                                           \
                pos += 64;                                                                  \
                continue;                                                                   \
            }                                                                               \
            int cnt = __builtin_popcountll(bits);                                           \
            if (cnt <= 16) {                                                                \
                while (bits != 0) {                                                         \
                    int tz = __builtin_ctzll(bits);                                         \
                    out[pos++] = src[base + (size_t)tz];                                    \
                    bits &= bits - 1ULL;                                                    \
                }                                                                           \
            } else {                                                                        \
                /* Stop at the highest set bit so we never store past `out[total_cnt - 1]`. */ \
                size_t limit = (size_t)(64 - __builtin_clzll(bits));                        \
                if (limit > (n - base)) {                                                   \
                    limit = n - base;                                                       \
                }                                                                           \
                for (size_t k = 0; k < limit; k++) {                                        \
                    out[pos] = src[base + k];                                               \
                    pos += (size_t)((bits >> k) & 1ULL);                                    \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
        return pos;                                                                         \
    }

typedef struct {
    uint64_t lo;
    uint64_t hi;
} bm_u128;

DEFINE_COMPRESS(1, uint8_t)
DEFINE_COMPRESS(4, uint32_t)
DEFINE_COMPRESS(8, uint64_t)
DEFINE_COMPRESS(16, bm_u128)

#if defined(__x86_64__)
BM_AVX512_TGT
static size_t
bm_compress_4_avx512(const void *data, const uint64_t *mask, void *dst, size_t n)
{
    const uint32_t *src = (const uint32_t *)data;
    uint32_t *out = (uint32_t *)dst;
    size_t full = n >> 6;
    size_t pos = 0;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        if (bits == 0) {
            continue;
        }
        size_t base = i << 6;
        if (bits == ~0ULL) {
            if (out != src) {
                memcpy(out + pos, src + base, 64 * sizeof(uint32_t));
            } else if (pos != base) {
                memmove(out + pos, src + base, 64 * sizeof(uint32_t));
            }
            pos += 64;
            continue;
        }
        for (int j = 0; j < 4; j++) {
            __mmask16 m = (__mmask16)(bits >> (j * 16));
            if (m != 0) {
                /* Load before store so in-place (out == src) stays safe: pos <= base + j * 16. */
                __m512i v = _mm512_loadu_si512((const void *)(src + base + j * 16));
                _mm512_mask_compressstoreu_epi32((void *)(out + pos), m, v);
                pos += (size_t)__builtin_popcount((unsigned)m);
            }
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t bits = mask[full];
        if (bits != 0) {
            size_t base = full << 6;
            size_t limit = (size_t)(64 - __builtin_clzll(bits));
            if (limit > rem) {
                limit = rem;
            }
            for (size_t k = 0; k < limit; k++) {
                out[pos] = src[base + k];
                pos += (size_t)((bits >> k) & 1ULL);
            }
        }
    }
    return pos;
}

BM_AVX512_TGT
static size_t
bm_compress_8_avx512(const void *data, const uint64_t *mask, void *dst, size_t n)
{
    const uint64_t *src = (const uint64_t *)data;
    uint64_t *out = (uint64_t *)dst;
    size_t full = n >> 6;
    size_t pos = 0;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        if (bits == 0) {
            continue;
        }
        size_t base = i << 6;
        if (bits == ~0ULL) {
            if (out != src) {
                memcpy(out + pos, src + base, 64 * sizeof(uint64_t));
            } else if (pos != base) {
                memmove(out + pos, src + base, 64 * sizeof(uint64_t));
            }
            pos += 64;
            continue;
        }
        for (int j = 0; j < 8; j++) {
            __mmask8 m = (__mmask8)(bits >> (j * 8));
            if (m != 0) {
                __m512i v = _mm512_loadu_si512((const void *)(src + base + j * 8));
                _mm512_mask_compressstoreu_epi64((void *)(out + pos), m, v);
                pos += (size_t)__builtin_popcount((unsigned)m);
            }
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t bits = mask[full];
        if (bits != 0) {
            size_t base = full << 6;
            size_t limit = (size_t)(64 - __builtin_clzll(bits));
            if (limit > rem) {
                limit = rem;
            }
            for (size_t k = 0; k < limit; k++) {
                out[pos] = src[base + k];
                pos += (size_t)((bits >> k) & 1ULL);
            }
        }
    }
    return pos;
}
#endif

size_t
bm_compress(const void *data, const uint64_t *mask, void *dst, size_t n, size_t itemsize)
{
    if (n == 0) {
        return 0;
    }
    switch (itemsize) {
    case 1:  return bm_compress_1(data, mask, dst, n);
    case 4:
#if defined(__x86_64__)
        if (hk_has_avx512()) return bm_compress_4_avx512(data, mask, dst, n);
#endif
        return bm_compress_4(data, mask, dst, n);
    case 8:
#if defined(__x86_64__)
        if (hk_has_avx512()) return bm_compress_8_avx512(data, mask, dst, n);
#endif
        return bm_compress_8(data, mask, dst, n);
    case 16: return bm_compress_16(data, mask, dst, n);
    default: {
        const uint8_t *src = (const uint8_t *)data;
        uint8_t *out = (uint8_t *)dst;
        size_t nwords = bm_word_count(n);
        size_t pos = 0;
        for (size_t i = 0; i < nwords; i++) {
            uint64_t bits = mask[i];
            if (bits == 0) {
                continue;
            }
            size_t base = i << 6;
            while (bits != 0) {
                int tz = __builtin_ctzll(bits);
                memmove(out + pos * itemsize, src + (base + (size_t)tz) * itemsize, itemsize);
                pos++;
                bits &= bits - 1ULL;
            }
        }
        return pos;
    }
    }
}

#define DEFINE_WHERE(SZ, T)                                                                                   \
    static void                                                                                               \
    bm_where_##SZ(const uint64_t *mask, const void *ap, int a_sc, const void *bp, int b_sc, void *dp, size_t n) \
    {                                                                                                         \
        const T *a = (const T *)ap;                                                                           \
        const T *b = (const T *)bp;                                                                           \
        T *dst = (T *)dp;                                                                                     \
        T a0;                                                                                                 \
        T b0;                                                                                                 \
        memset(&a0, 0, sizeof(a0));                                                                           \
        memset(&b0, 0, sizeof(b0));                                                                           \
        if (a_sc) {                                                                                           \
            a0 = *a;                                                                                          \
        }                                                                                                     \
        if (b_sc) {                                                                                           \
            b0 = *b;                                                                                          \
        }                                                                                                     \
        size_t full = n >> 6;                                                                                 \
        for (size_t i = 0; i < full; i++) {                                                                   \
            uint64_t bits = mask[i];                                                                          \
            size_t base = i << 6;                                                                             \
            if (bits == 0) {                                                                                  \
                if (b_sc) {                                                                                   \
                    for (size_t k = 0; k < 64; k++) dst[base + k] = b0;                                       \
                } else {                                                                                      \
                    memcpy(dst + base, b + base, 64 * sizeof(T));                                             \
                }                                                                                             \
                continue;                                                                                     \
            }                                                                                                 \
            if (bits == ~0ULL) {                                                                              \
                if (a_sc) {                                                                                   \
                    for (size_t k = 0; k < 64; k++) dst[base + k] = a0;                                       \
                } else {                                                                                      \
                    memcpy(dst + base, a + base, 64 * sizeof(T));                                             \
                }                                                                                             \
                continue;                                                                                     \
            }                                                                                                 \
            for (size_t k = 0; k < 64; k++) {                                                                 \
                T va = a_sc ? a0 : a[base + k];                                                               \
                T vb = b_sc ? b0 : b[base + k];                                                               \
                dst[base + k] = ((bits >> k) & 1ULL) ? va : vb;                                               \
            }                                                                                                 \
        }                                                                                                     \
        size_t rem = n & 63U;                                                                                 \
        if (rem) {                                                                                            \
            uint64_t bits = mask[full];                                                                       \
            size_t base = full << 6;                                                                          \
            for (size_t k = 0; k < rem; k++) {                                                                \
                T va = a_sc ? a0 : a[base + k];                                                               \
                T vb = b_sc ? b0 : b[base + k];                                                               \
                dst[base + k] = ((bits >> k) & 1ULL) ? va : vb;                                               \
            }                                                                                                 \
        }                                                                                                     \
    }

DEFINE_WHERE(1, uint8_t)
DEFINE_WHERE(4, uint32_t)
DEFINE_WHERE(8, uint64_t)
DEFINE_WHERE(16, bm_u128)

#if defined(__x86_64__)
BM_AVX512_TGT
static void
bm_where_1_avx512(const uint64_t *mask, const void *ap, int a_sc, const void *bp, int b_sc, void *dp, size_t n)
{
    const uint8_t *a = (const uint8_t *)ap;
    const uint8_t *b = (const uint8_t *)bp;
    uint8_t *dst = (uint8_t *)dp;
    uint8_t a0 = 0;
    uint8_t b0 = 0;
    __m512i va0 = _mm512_setzero_si512();
    __m512i vb0 = _mm512_setzero_si512();
    if (a_sc) {
        a0 = *a;
        va0 = _mm512_set1_epi8((char)a0);
    }
    if (b_sc) {
        b0 = *b;
        vb0 = _mm512_set1_epi8((char)b0);
    }
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        size_t base = i << 6;
        __m512i va = a_sc ? va0 : _mm512_loadu_si512((const void *)(a + base));
        __m512i vb = b_sc ? vb0 : _mm512_loadu_si512((const void *)(b + base));
        _mm512_storeu_si512((void *)(dst + base), _mm512_mask_blend_epi8((__mmask64)bits, vb, va));
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        for (size_t k = 0; k < rem; k++) {
            uint8_t va = a_sc ? a0 : a[base + k];
            uint8_t vb = b_sc ? b0 : b[base + k];
            dst[base + k] = ((bits >> k) & 1ULL) ? va : vb;
        }
    }
}

BM_AVX512_TGT
static void
bm_where_4_avx512(const uint64_t *mask, const void *ap, int a_sc, const void *bp, int b_sc, void *dp, size_t n)
{
    const uint32_t *a = (const uint32_t *)ap;
    const uint32_t *b = (const uint32_t *)bp;
    uint32_t *dst = (uint32_t *)dp;
    uint32_t a0 = 0;
    uint32_t b0 = 0;
    __m512i va0 = _mm512_setzero_si512();
    __m512i vb0 = _mm512_setzero_si512();
    if (a_sc) {
        a0 = *a;
        va0 = _mm512_set1_epi32((int)a0);
    }
    if (b_sc) {
        b0 = *b;
        vb0 = _mm512_set1_epi32((int)b0);
    }
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        size_t base = i << 6;
        for (int j = 0; j < 4; j++) {
            __mmask16 m = (__mmask16)(bits >> (j * 16));
            __m512i va = a_sc ? va0 : _mm512_loadu_si512((const void *)(a + base + j * 16));
            __m512i vb = b_sc ? vb0 : _mm512_loadu_si512((const void *)(b + base + j * 16));
            _mm512_storeu_si512((void *)(dst + base + j * 16), _mm512_mask_blend_epi32(m, vb, va));
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        for (size_t k = 0; k < rem; k++) {
            uint32_t va = a_sc ? a0 : a[base + k];
            uint32_t vb = b_sc ? b0 : b[base + k];
            dst[base + k] = ((bits >> k) & 1ULL) ? va : vb;
        }
    }
}

BM_AVX512_TGT
static void
bm_where_8_avx512(const uint64_t *mask, const void *ap, int a_sc, const void *bp, int b_sc, void *dp, size_t n)
{
    const uint64_t *a = (const uint64_t *)ap;
    const uint64_t *b = (const uint64_t *)bp;
    uint64_t *dst = (uint64_t *)dp;
    uint64_t a0 = 0;
    uint64_t b0 = 0;
    __m512i va0 = _mm512_setzero_si512();
    __m512i vb0 = _mm512_setzero_si512();
    if (a_sc) {
        a0 = *a;
        va0 = _mm512_set1_epi64((long long)a0);
    }
    if (b_sc) {
        b0 = *b;
        vb0 = _mm512_set1_epi64((long long)b0);
    }
    size_t full = n >> 6;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        size_t base = i << 6;
        for (int j = 0; j < 8; j++) {
            __mmask8 m = (__mmask8)(bits >> (j * 8));
            __m512i va = a_sc ? va0 : _mm512_loadu_si512((const void *)(a + base + j * 8));
            __m512i vb = b_sc ? vb0 : _mm512_loadu_si512((const void *)(b + base + j * 8));
            _mm512_storeu_si512((void *)(dst + base + j * 8), _mm512_mask_blend_epi64(m, vb, va));
        }
    }
    size_t rem = n & 63U;
    if (rem) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        for (size_t k = 0; k < rem; k++) {
            uint64_t va = a_sc ? a0 : a[base + k];
            uint64_t vb = b_sc ? b0 : b[base + k];
            dst[base + k] = ((bits >> k) & 1ULL) ? va : vb;
        }
    }
}
#endif

void
bm_where(const uint64_t *mask, const void *a, int a_is_scalar, const void *b, int b_is_scalar,
         void *dst, size_t n, size_t itemsize)
{
    if (n == 0) {
        return;
    }
    switch (itemsize) {
    case 1:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_where_1_avx512(mask, a, a_is_scalar, b, b_is_scalar, dst, n); break; }
#endif
        bm_where_1(mask, a, a_is_scalar, b, b_is_scalar, dst, n);
        break;
    case 4:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_where_4_avx512(mask, a, a_is_scalar, b, b_is_scalar, dst, n); break; }
#endif
        bm_where_4(mask, a, a_is_scalar, b, b_is_scalar, dst, n);
        break;
    case 8:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_where_8_avx512(mask, a, a_is_scalar, b, b_is_scalar, dst, n); break; }
#endif
        bm_where_8(mask, a, a_is_scalar, b, b_is_scalar, dst, n);
        break;
    case 16: bm_where_16(mask, a, a_is_scalar, b, b_is_scalar, dst, n); break;
    default: break;
    }
}

#define DEFINE_MASKFILL(SZ, T)                                                                                \
    static void                                                                                               \
    bm_maskfill_##SZ(void *tp, const uint64_t *mask, const void *vp, int mode, size_t n)                      \
    {                                                                                                         \
        T *dst = (T *)tp;                                                                                     \
        const T *val = (const T *)vp;                                                                         \
        T v0;                                                                                                 \
        memset(&v0, 0, sizeof(v0));                                                                           \
        if (mode == BM_VAL_SCALAR) {                                                                          \
            v0 = *val;                                                                                        \
        }                                                                                                     \
        size_t nwords = bm_word_count(n);                                                                     \
        size_t cpos = 0;                                                                                      \
        for (size_t i = 0; i < nwords; i++) {                                                                 \
            uint64_t bits = mask[i];                                                                          \
            if (bits == 0) {                                                                                  \
                continue;                                                                                     \
            }                                                                                                 \
            size_t base = i << 6;                                                                             \
            if (bits == ~0ULL) {                                                                              \
                if (mode == BM_VAL_SCALAR) {                                                                  \
                    for (size_t k = 0; k < 64; k++) dst[base + k] = v0;                                       \
                } else if (mode == BM_VAL_FULL) {                                                             \
                    memcpy(dst + base, val + base, 64 * sizeof(T));                                           \
                } else {                                                                                      \
                    memcpy(dst + base, val + cpos, 64 * sizeof(T));                                           \
                    cpos += 64;                                                                               \
                }                                                                                             \
                continue;                                                                                     \
            }                                                                                                 \
            if (mode == BM_VAL_SCALAR) {                                                                      \
                while (bits != 0) {                                                                           \
                    int tz = __builtin_ctzll(bits);                                                           \
                    dst[base + (size_t)tz] = v0;                                                              \
                    bits &= bits - 1ULL;                                                                      \
                }                                                                                             \
            } else if (mode == BM_VAL_FULL) {                                                                 \
                while (bits != 0) {                                                                           \
                    int tz = __builtin_ctzll(bits);                                                           \
                    dst[base + (size_t)tz] = val[base + (size_t)tz];                                          \
                    bits &= bits - 1ULL;                                                                      \
                }                                                                                             \
            } else {                                                                                          \
                while (bits != 0) {                                                                           \
                    int tz = __builtin_ctzll(bits);                                                           \
                    dst[base + (size_t)tz] = val[cpos++];                                                     \
                    bits &= bits - 1ULL;                                                                      \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }

DEFINE_MASKFILL(1, uint8_t)
DEFINE_MASKFILL(4, uint32_t)
DEFINE_MASKFILL(8, uint64_t)
DEFINE_MASKFILL(16, bm_u128)

#if defined(__x86_64__)
BM_AVX512_TGT
static void
bm_maskfill_1_avx512(void *tp, const uint64_t *mask, const void *vp, int mode, size_t n)
{
    uint8_t *dst = (uint8_t *)tp;
    const uint8_t *val = (const uint8_t *)vp;
    uint8_t v0 = 0;
    __m512i vv0 = _mm512_setzero_si512();
    if (mode == BM_VAL_SCALAR) {
        v0 = *val;
        vv0 = _mm512_set1_epi8((char)v0);
    }
    size_t full = n >> 6;
    size_t cpos = 0;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        if (bits == 0) continue;
        size_t base = i << 6;
        if (mode == BM_VAL_SCALAR) {
            _mm512_mask_storeu_epi8((void *)(dst + base), (__mmask64)bits, vv0);
        } else if (mode == BM_VAL_FULL) {
            __mmask64 m = (__mmask64)bits;
            __m512i v = _mm512_maskz_loadu_epi8(m, (const void *)(val + base));
            _mm512_mask_storeu_epi8((void *)(dst + base), m, v);
        } else if (bits == ~0ULL) {
            memcpy(dst + base, val + cpos, 64);
            cpos += 64;
        } else {
            while (bits != 0) {
                int tz = __builtin_ctzll(bits);
                dst[base + (size_t)tz] = val[cpos++];
                bits &= bits - 1ULL;
            }
        }
    }
    if (n & 63U) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        while (bits != 0) {
            int tz = __builtin_ctzll(bits);
            dst[base + (size_t)tz] = mode == BM_VAL_SCALAR ? v0
                                   : mode == BM_VAL_FULL   ? val[base + (size_t)tz]
                                                           : val[cpos++];
            bits &= bits - 1ULL;
        }
    }
}

BM_AVX512_TGT
static void
bm_maskfill_4_avx512(void *tp, const uint64_t *mask, const void *vp, int mode, size_t n)
{
    uint32_t *dst = (uint32_t *)tp;
    const uint32_t *val = (const uint32_t *)vp;
    uint32_t v0 = 0;
    __m512i vv0 = _mm512_setzero_si512();
    if (mode == BM_VAL_SCALAR) {
        v0 = *val;
        vv0 = _mm512_set1_epi32((int)v0);
    }
    size_t full = n >> 6;
    size_t cpos = 0;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        if (bits == 0) continue;
        size_t base = i << 6;
        if (mode == BM_VAL_SCALAR) {
            for (int j = 0; j < 4; j++) {
                __mmask16 m = (__mmask16)(bits >> (j * 16));
                if (m != 0) _mm512_mask_storeu_epi32((void *)(dst + base + j * 16), m, vv0);
            }
        } else if (mode == BM_VAL_FULL) {
            for (int j = 0; j < 4; j++) {
                __mmask16 m = (__mmask16)(bits >> (j * 16));
                if (m != 0) {
                    __m512i v = _mm512_maskz_loadu_epi32(m, (const void *)(val + base + j * 16));
                    _mm512_mask_storeu_epi32((void *)(dst + base + j * 16), m, v);
                }
            }
        } else if (bits == ~0ULL) {
            memcpy(dst + base, val + cpos, 64 * sizeof(uint32_t));
            cpos += 64;
        } else {
            while (bits != 0) {
                int tz = __builtin_ctzll(bits);
                dst[base + (size_t)tz] = val[cpos++];
                bits &= bits - 1ULL;
            }
        }
    }
    if (n & 63U) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        while (bits != 0) {
            int tz = __builtin_ctzll(bits);
            dst[base + (size_t)tz] = mode == BM_VAL_SCALAR ? v0
                                   : mode == BM_VAL_FULL   ? val[base + (size_t)tz]
                                                           : val[cpos++];
            bits &= bits - 1ULL;
        }
    }
}

BM_AVX512_TGT
static void
bm_maskfill_8_avx512(void *tp, const uint64_t *mask, const void *vp, int mode, size_t n)
{
    uint64_t *dst = (uint64_t *)tp;
    const uint64_t *val = (const uint64_t *)vp;
    uint64_t v0 = 0;
    __m512i vv0 = _mm512_setzero_si512();
    if (mode == BM_VAL_SCALAR) {
        v0 = *val;
        vv0 = _mm512_set1_epi64((long long)v0);
    }
    size_t full = n >> 6;
    size_t cpos = 0;
    for (size_t i = 0; i < full; i++) {
        uint64_t bits = mask[i];
        if (bits == 0) continue;
        size_t base = i << 6;
        if (mode == BM_VAL_SCALAR) {
            for (int j = 0; j < 8; j++) {
                __mmask8 m = (__mmask8)(bits >> (j * 8));
                if (m != 0) _mm512_mask_storeu_epi64((void *)(dst + base + j * 8), m, vv0);
            }
        } else if (mode == BM_VAL_FULL) {
            for (int j = 0; j < 8; j++) {
                __mmask8 m = (__mmask8)(bits >> (j * 8));
                if (m != 0) {
                    __m512i v = _mm512_maskz_loadu_epi64(m, (const void *)(val + base + j * 8));
                    _mm512_mask_storeu_epi64((void *)(dst + base + j * 8), m, v);
                }
            }
        } else if (bits == ~0ULL) {
            memcpy(dst + base, val + cpos, 64 * sizeof(uint64_t));
            cpos += 64;
        } else {
            while (bits != 0) {
                int tz = __builtin_ctzll(bits);
                dst[base + (size_t)tz] = val[cpos++];
                bits &= bits - 1ULL;
            }
        }
    }
    if (n & 63U) {
        uint64_t bits = mask[full];
        size_t base = full << 6;
        while (bits != 0) {
            int tz = __builtin_ctzll(bits);
            dst[base + (size_t)tz] = mode == BM_VAL_SCALAR ? v0
                                   : mode == BM_VAL_FULL   ? val[base + (size_t)tz]
                                                           : val[cpos++];
            bits &= bits - 1ULL;
        }
    }
}
#endif

void
bm_maskfill(void *target, const uint64_t *mask, const void *val, int val_mode, size_t n, size_t itemsize)
{
    if (n == 0) {
        return;
    }
    switch (itemsize) {
    case 1:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_maskfill_1_avx512(target, mask, val, val_mode, n); break; }
#endif
        bm_maskfill_1(target, mask, val, val_mode, n);
        break;
    case 4:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_maskfill_4_avx512(target, mask, val, val_mode, n); break; }
#endif
        bm_maskfill_4(target, mask, val, val_mode, n);
        break;
    case 8:
#if defined(__x86_64__)
        if (hk_has_avx512()) { bm_maskfill_8_avx512(target, mask, val, val_mode, n); break; }
#endif
        bm_maskfill_8(target, mask, val, val_mode, n);
        break;
    case 16: bm_maskfill_16(target, mask, val, val_mode, n); break;
    default: break;
    }
}
