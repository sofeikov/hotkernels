/* Decimal float64 columns compared directly on bit-packed integers without decoding (issue 662).
 *
 * Compiled with -ffp-contract=off (and #pragma STDC FP_CONTRACT OFF below) so encoding checks and
 * binary-search threshold conversion match `dec_decode_one` bit-for-bit on ARM64 and x86-64.
 */
#include "_decimal.h"
#include "_bitmask.h"
#include "_bp256.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* SWEET = 3 * 2^51 = 2^52 + 2^51. Adding SWEET to any real v in [-2^51, 2^51 - 1] shifts it into
 * [2^52, 2^53 - 1], rounding to the nearest integer with biased exponent 0x433 and mantissa offset
 * DEC_SWEET_BITS. */
#define DEC_SWEET      6755399441055744.0
#define DEC_SWEET_BITS UINT64_C(0x4338000000000000)
#define DEC_SWEET_EXP  UINT64_C(0x433)

/* Number of distinct (mode, scale) combinations: DIV 1..18, MUL 1..18, INT 0..18. */
#define DEC_NUM_CANDS  55
/* Bytes per exception entry: uint16_t position + uint64_t raw IEEE-754 bits. */
#define DEC_EXC_BYTES  10
/* Maximum fraction of a block allowed as exceptions (1 / DEC_MAX_EXC_DIV). */
#define DEC_MAX_EXC_DIV 4
/* PFOR outlier limit (1 / DEC_PFOR_EXC_DIV), matching `_bitpacked.c`. */
#define DEC_PFOR_EXC_DIV 8
/* PFOR minimum block length and minimum full width to attempt narrowing. */
#define DEC_PFOR_MIN_COUNT 64
#define DEC_PFOR_MIN_WIDTH 6
/* PFOR must save at least 1 / DEC_PFOR_SAVES_DIV (5%) of block bytes. */
#define DEC_PFOR_SAVES_DIV 20
/* Histogram sample size for PFOR window search. */
#define DEC_PFOR_SAMPLE 128
/* Number of top candidates kept after the fast 64-element filter. */
#define DEC_TOP_CANDS 4
/* Try cand[1] when cand[0] has more than count / DEC_ALT_TRY_DIV exceptions. */
#define DEC_ALT_TRY_DIV 16
/* Minimum hit fraction in fast filter to keep searching candidates (1 / 4). */
#define DEC_FILTER_MIN_HIT_DIV 4

static const double DEC_F10[DEC_MAX_SCALE + 1] = {
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
};

static const double DEC_IF10[DEC_MAX_SCALE + 1] = {
    1.0, 0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9,
    1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18
};

typedef struct {
    uint8_t mode;
    uint8_t scale;
} dec_cand;

/* Ordered so ties prefer INT < DIV < MUL and smaller scale first. */
static int
dec_list_cands(dec_cand out[DEC_NUM_CANDS])
{
    int k = 0;
    for (uint8_t s = 0; s <= DEC_MAX_SCALE; s++) out[k++] = (dec_cand){ DEC_MODE_INT, s };
    for (uint8_t s = 1; s <= DEC_MAX_SCALE; s++) out[k++] = (dec_cand){ DEC_MODE_DIV, s };
    for (uint8_t s = 1; s <= DEC_MAX_SCALE; s++) out[k++] = (dec_cand){ DEC_MODE_MUL, s };
    return k;
}

static inline int
dec_cand_index(uint8_t mode, uint8_t scale)
{
    if (mode == DEC_MODE_INT && scale <= DEC_MAX_SCALE) return (int)scale;
    if (mode == DEC_MODE_DIV && scale >= 1 && scale <= DEC_MAX_SCALE) return 19 + (int)(scale - 1);
    if (mode == DEC_MODE_MUL && scale >= 1 && scale <= DEC_MAX_SCALE) return 37 + (int)(scale - 1);
    return -1;
}

static inline uint64_t
f64_to_bits(double v)
{
    uint64_t b;
    memcpy(&b, &v, 8);
    return b;
}

static inline double
bits_to_f64(uint64_t b)
{
    double v;
    memcpy(&v, &b, 8);
    return v;
}

static inline size_t
dec_blocks_of(size_t n)
{
    return (n + DEC_BLOCK_SIZE - 1) / DEC_BLOCK_SIZE;
}

static inline size_t
dec_block_len(size_t n, size_t b)
{
    size_t left = n - b * DEC_BLOCK_SIZE;
    return left < DEC_BLOCK_SIZE ? left : DEC_BLOCK_SIZE;
}

static inline unsigned
dec_bit_length(uint64_t v)
{
    return v ? 64u - (unsigned)__builtin_clzll(v) : 0u;
}

static inline double
dec_decode_qd(double qd, uint8_t mode, uint8_t scale)
{
    if (mode == DEC_MODE_DIV) return qd / DEC_F10[scale];
    if (mode == DEC_MODE_MUL) return qd * DEC_IF10[scale];
    return scale == 0 ? qd : qd * DEC_F10[scale];
}

static inline double
dec_decode_one(int64_t q, uint8_t mode, uint8_t scale)
{
    return dec_decode_qd((double)q, mode, scale);
}

static inline int
dec_encode_one(double x, uint8_t mode, uint8_t scale, int64_t *q_out)
{
    double f = DEC_F10[scale];
    double v = mode == DEC_MODE_INT ? (scale == 0 ? x : x / f) : x * f;
    double s = v + DEC_SWEET;
    uint64_t sb = f64_to_bits(s);
    if ((sb >> 52) != DEC_SWEET_EXP) return 0;
    double qd = s - DEC_SWEET;
    double d = dec_decode_qd(qd, mode, scale);
    if (f64_to_bits(d) != f64_to_bits(x)) return 0;
    *q_out = (int64_t)(sb - DEC_SWEET_BITS);
    return 1;
}

/* ---- block encode-and-verify (scalar, NEON, runtime-guarded AVX2) ---- */

typedef struct {
    int64_t q_min;
    int64_t q_max;
    uint32_t exc_count;
} dec_enc_stats;

static dec_enc_stats
enc_block_plain(const double *blk, size_t count, uint8_t mode, uint8_t scale,
                int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    int64_t mn = DEC_Q_MAX, mx = DEC_Q_MIN;
    uint32_t exc = 0;
    int have = 0;
    double f = DEC_F10[scale];
    double inv_f = DEC_IF10[scale];
    for (size_t i = 0; i < count; i++) {
        double x = blk[i];
        double v = mode == DEC_MODE_INT ? (scale == 0 ? x : x / f) : x * f;
        double s = v + DEC_SWEET;
        uint64_t sb = f64_to_bits(s);
        double qd = s - DEC_SWEET;
        double d = mode == DEC_MODE_DIV ? qd / f : (mode == DEC_MODE_MUL ? qd * inv_f : (scale == 0 ? qd : qd * f));
        if ((sb >> 52) == DEC_SWEET_EXP && f64_to_bits(d) == f64_to_bits(x)) {
            int64_t q = (int64_t)(sb - DEC_SWEET_BITS);
            qs[i] = q;
            if (!have) { mn = mx = q; have = 1; }
            else { if (q < mn) mn = q; if (q > mx) mx = q; }
        } else {
            if (exc < exc_cap) {
                exc_pos[exc] = (uint16_t)i;
                exc_bits[exc] = f64_to_bits(x);
            }
            exc++;
        }
    }
    if (!have) { mn = 0; mx = 0; }
    return (dec_enc_stats){ mn, mx, exc };
}

#if defined(__aarch64__)
#include <arm_neon.h>

static inline void
neon_record_pair(const double *blk, size_t i, int64x2_t q, uint64x2_t ok,
                 int64x2_t *vmn, int64x2_t *vmx, int64_t *qs,
                 uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap, uint32_t *exc)
{
    uint64_t ok0 = vgetq_lane_u64(ok, 0);
    uint64_t ok1 = vgetq_lane_u64(ok, 1);
    if (ok0) {
        int64_t q0 = vgetq_lane_s64(q, 0);
        qs[i] = q0;
        int64x2_t qv = vdupq_n_s64(q0);
        *vmn = vbslq_s64(vcgtq_s64(*vmn, qv), qv, *vmn);
        *vmx = vbslq_s64(vcgtq_s64(qv, *vmx), qv, *vmx);
    } else {
        if (*exc < exc_cap) {
            exc_pos[*exc] = (uint16_t)i;
            exc_bits[*exc] = f64_to_bits(blk[i]);
        }
        (*exc)++;
    }
    if (ok1) {
        int64_t q1 = vgetq_lane_s64(q, 1);
        qs[i + 1] = q1;
        int64x2_t qv = vdupq_n_s64(q1);
        *vmn = vbslq_s64(vcgtq_s64(*vmn, qv), qv, *vmn);
        *vmx = vbslq_s64(vcgtq_s64(qv, *vmx), qv, *vmx);
    } else {
        if (*exc < exc_cap) {
            exc_pos[*exc] = (uint16_t)(i + 1);
            exc_bits[*exc] = f64_to_bits(blk[i + 1]);
        }
        (*exc)++;
    }
}

static dec_enc_stats
enc_block_simd(const double *blk, size_t count, uint8_t mode, uint8_t scale,
               int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    const float64x2_t vf = vdupq_n_f64(DEC_F10[scale]);
    const float64x2_t vinv = vdupq_n_f64(DEC_IF10[scale]);
    const float64x2_t vsweet = vdupq_n_f64(DEC_SWEET);
    const uint64x2_t vsweet_bits = vdupq_n_u64(DEC_SWEET_BITS);
    const uint64x2_t vexp = vdupq_n_u64(DEC_SWEET_EXP);
    int64x2_t vmn0 = vdupq_n_s64(DEC_Q_MAX);
    int64x2_t vmx0 = vdupq_n_s64(DEC_Q_MIN);
    int64x2_t vmn1 = vdupq_n_s64(DEC_Q_MAX);
    int64x2_t vmx1 = vdupq_n_s64(DEC_Q_MIN);
    uint32_t exc = 0;
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        float64x2_t x0 = vld1q_f64(blk + i);
        float64x2_t x1 = vld1q_f64(blk + i + 2);
        float64x2_t v0, v1;
        if (mode == DEC_MODE_INT) {
            v0 = scale == 0 ? x0 : vdivq_f64(x0, vf);
            v1 = scale == 0 ? x1 : vdivq_f64(x1, vf);
        } else {
            v0 = vmulq_f64(x0, vf);
            v1 = vmulq_f64(x1, vf);
        }
        float64x2_t s0 = vaddq_f64(v0, vsweet);
        float64x2_t s1 = vaddq_f64(v1, vsweet);
        uint64x2_t sb0 = vreinterpretq_u64_f64(s0);
        uint64x2_t sb1 = vreinterpretq_u64_f64(s1);
        float64x2_t qd0 = vsubq_f64(s0, vsweet);
        float64x2_t qd1 = vsubq_f64(s1, vsweet);
        float64x2_t d0, d1;
        if (mode == DEC_MODE_DIV) {
            d0 = vdivq_f64(qd0, vf);
            d1 = vdivq_f64(qd1, vf);
        } else if (mode == DEC_MODE_MUL) {
            d0 = vmulq_f64(qd0, vinv);
            d1 = vmulq_f64(qd1, vinv);
        } else {
            d0 = scale == 0 ? qd0 : vmulq_f64(qd0, vf);
            d1 = scale == 0 ? qd1 : vmulq_f64(qd1, vf);
        }
        uint64x2_t ok0 = vandq_u64(vceqq_u64(vshrq_n_u64(sb0, 52), vexp),
                                   vceqq_u64(vreinterpretq_u64_f64(d0), vreinterpretq_u64_f64(x0)));
        uint64x2_t ok1 = vandq_u64(vceqq_u64(vshrq_n_u64(sb1, 52), vexp),
                                   vceqq_u64(vreinterpretq_u64_f64(d1), vreinterpretq_u64_f64(x1)));
        int64x2_t q0 = vreinterpretq_s64_u64(vsubq_u64(sb0, vsweet_bits));
        int64x2_t q1 = vreinterpretq_s64_u64(vsubq_u64(sb1, vsweet_bits));
        uint64x2_t all_v = vandq_u64(ok0, ok1);
        if ((vgetq_lane_u64(all_v, 0) & vgetq_lane_u64(all_v, 1)) != 0) {
            vst1q_s64(qs + i, q0);
            vst1q_s64(qs + i + 2, q1);
            vmn0 = vbslq_s64(vcgtq_s64(vmn0, q0), q0, vmn0);
            vmx0 = vbslq_s64(vcgtq_s64(q0, vmx0), q0, vmx0);
            vmn1 = vbslq_s64(vcgtq_s64(vmn1, q1), q1, vmn1);
            vmx1 = vbslq_s64(vcgtq_s64(q1, vmx1), q1, vmx1);
        } else {
            neon_record_pair(blk, i, q0, ok0, &vmn0, &vmx0, qs, exc_pos, exc_bits, exc_cap, &exc);
            neon_record_pair(blk, i + 2, q1, ok1, &vmn1, &vmx1, qs, exc_pos, exc_bits, exc_cap, &exc);
        }
    }
    int64x2_t vmn = vbslq_s64(vcgtq_s64(vmn0, vmn1), vmn1, vmn0);
    int64x2_t vmx = vbslq_s64(vcgtq_s64(vmx1, vmx0), vmx1, vmx0);
    int64_t mn = vgetq_lane_s64(vmn, 0);
    int64_t mn1 = vgetq_lane_s64(vmn, 1);
    int64_t mx = vgetq_lane_s64(vmx, 0);
    int64_t mx1 = vgetq_lane_s64(vmx, 1);
    if (mn1 < mn) mn = mn1;
    if (mx1 > mx) mx = mx1;
    for (; i < count; i++) {
        int64_t q;
        if (dec_encode_one(blk[i], mode, scale, &q)) {
            qs[i] = q;
            if (q < mn) mn = q;
            if (q > mx) mx = q;
        } else {
            if (exc < exc_cap) {
                exc_pos[exc] = (uint16_t)i;
                exc_bits[exc] = f64_to_bits(blk[i]);
            }
            exc++;
        }
    }
    if (exc == count) { mn = 0; mx = 0; }
    return (dec_enc_stats){ mn, mx, exc };
}

static inline dec_enc_stats
enc_block(const double *blk, size_t count, uint8_t mode, uint8_t scale,
          int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    if (bp256_have_simd()) return enc_block_simd(blk, count, mode, scale, qs, exc_pos, exc_bits, exc_cap);
    return enc_block_plain(blk, count, mode, scale, qs, exc_pos, exc_bits, exc_cap);
}

#elif defined(__x86_64__)
#include <immintrin.h>

static inline __attribute__((always_inline, target("avx2,bmi2,popcnt"))) __m256i
avx2_min_i64(__m256i a, __m256i b)
{
    __m256i lt = _mm256_cmpgt_epi64(a, b);
    return _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _mm256_castsi256_pd(lt)));
}

static inline __attribute__((always_inline, target("avx2,bmi2,popcnt"))) __m256i
avx2_max_i64(__m256i a, __m256i b)
{
    __m256i gt = _mm256_cmpgt_epi64(b, a);
    return _mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), _mm256_castsi256_pd(gt)));
}

static inline __attribute__((always_inline, target("avx2,bmi2,popcnt"))) void
avx2_record_quad(const double *blk, size_t i, __m256i q, int mask,
                 __m256i *vmn, __m256i *vmx, int64_t *qs,
                 uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap, uint32_t *exc)
{
    int64_t qarr[4];
    _mm256_storeu_si256((__m256i *)qarr, q);
    for (int lane = 0; lane < 4; lane++) {
        if ((mask >> lane) & 1) {
            int64_t ql = qarr[lane];
            qs[i + (size_t)lane] = ql;
            __m256i qv = _mm256_set1_epi64x(ql);
            *vmn = avx2_min_i64(*vmn, qv);
            *vmx = avx2_max_i64(*vmx, qv);
        } else {
            if (*exc < exc_cap) {
                exc_pos[*exc] = (uint16_t)(i + (size_t)lane);
                exc_bits[*exc] = f64_to_bits(blk[i + (size_t)lane]);
            }
            (*exc)++;
        }
    }
}

static __attribute__((target("avx2,bmi2,popcnt"))) dec_enc_stats
enc_block_avx2(const double *blk, size_t count, uint8_t mode, uint8_t scale,
               int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    const __m256d vf = _mm256_set1_pd(DEC_F10[scale]);
    const __m256d vinv = _mm256_set1_pd(DEC_IF10[scale]);
    const __m256d vsweet = _mm256_set1_pd(DEC_SWEET);
    const __m256i vsweet_bits = _mm256_set1_epi64x((long long)DEC_SWEET_BITS);
    const __m256i vexp = _mm256_set1_epi64x((long long)DEC_SWEET_EXP);
    __m256i vmn0 = _mm256_set1_epi64x(DEC_Q_MAX);
    __m256i vmx0 = _mm256_set1_epi64x(DEC_Q_MIN);
    __m256i vmn1 = _mm256_set1_epi64x(DEC_Q_MAX);
    __m256i vmx1 = _mm256_set1_epi64x(DEC_Q_MIN);
    uint32_t exc = 0;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256d x0 = _mm256_loadu_pd(blk + i);
        __m256d x1 = _mm256_loadu_pd(blk + i + 4);
        __m256d v0, v1;
        if (mode == DEC_MODE_INT) {
            v0 = scale == 0 ? x0 : _mm256_div_pd(x0, vf);
            v1 = scale == 0 ? x1 : _mm256_div_pd(x1, vf);
        } else {
            v0 = _mm256_mul_pd(x0, vf);
            v1 = _mm256_mul_pd(x1, vf);
        }
        __m256d s0 = _mm256_add_pd(v0, vsweet);
        __m256d s1 = _mm256_add_pd(v1, vsweet);
        __m256i sb0 = _mm256_castpd_si256(s0);
        __m256i sb1 = _mm256_castpd_si256(s1);
        __m256d qd0 = _mm256_sub_pd(s0, vsweet);
        __m256d qd1 = _mm256_sub_pd(s1, vsweet);
        __m256d d0, d1;
        if (mode == DEC_MODE_DIV) {
            d0 = _mm256_div_pd(qd0, vf);
            d1 = _mm256_div_pd(qd1, vf);
        } else if (mode == DEC_MODE_MUL) {
            d0 = _mm256_mul_pd(qd0, vinv);
            d1 = _mm256_mul_pd(qd1, vinv);
        } else {
            d0 = scale == 0 ? qd0 : _mm256_mul_pd(qd0, vf);
            d1 = scale == 0 ? qd1 : _mm256_mul_pd(qd1, vf);
        }
        __m256i ok0 = _mm256_and_si256(
            _mm256_cmpeq_epi64(_mm256_srli_epi64(sb0, 52), vexp),
            _mm256_cmpeq_epi64(_mm256_castpd_si256(d0), _mm256_castpd_si256(x0)));
        __m256i ok1 = _mm256_and_si256(
            _mm256_cmpeq_epi64(_mm256_srli_epi64(sb1, 52), vexp),
            _mm256_cmpeq_epi64(_mm256_castpd_si256(d1), _mm256_castpd_si256(x1)));
        int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(ok0));
        int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(ok1));
        __m256i q0 = _mm256_sub_epi64(sb0, vsweet_bits);
        __m256i q1 = _mm256_sub_epi64(sb1, vsweet_bits);
        if ((m0 & m1) == 0xF) {
            _mm256_storeu_si256((__m256i *)(qs + i), q0);
            _mm256_storeu_si256((__m256i *)(qs + i + 4), q1);
            vmn0 = avx2_min_i64(vmn0, q0);
            vmx0 = avx2_max_i64(vmx0, q0);
            vmn1 = avx2_min_i64(vmn1, q1);
            vmx1 = avx2_max_i64(vmx1, q1);
        } else {
            avx2_record_quad(blk, i, q0, m0, &vmn0, &vmx0, qs, exc_pos, exc_bits, exc_cap, &exc);
            avx2_record_quad(blk, i + 4, q1, m1, &vmn1, &vmx1, qs, exc_pos, exc_bits, exc_cap, &exc);
        }
    }
    __m256i vmn = avx2_min_i64(vmn0, vmn1);
    __m256i vmx = avx2_max_i64(vmx0, vmx1);
    int64_t mns[4], mxs[4];
    _mm256_storeu_si256((__m256i *)mns, vmn);
    _mm256_storeu_si256((__m256i *)mxs, vmx);
    int64_t mn = mns[0], mx = mxs[0];
    for (int lane = 1; lane < 4; lane++) {
        if (mns[lane] < mn) mn = mns[lane];
        if (mxs[lane] > mx) mx = mxs[lane];
    }
    for (; i < count; i++) {
        int64_t q;
        if (dec_encode_one(blk[i], mode, scale, &q)) {
            qs[i] = q;
            if (q < mn) mn = q;
            if (q > mx) mx = q;
        } else {
            if (exc < exc_cap) {
                exc_pos[exc] = (uint16_t)i;
                exc_bits[exc] = f64_to_bits(blk[i]);
            }
            exc++;
        }
    }
    if (exc == count) { mn = 0; mx = 0; }
    return (dec_enc_stats){ mn, mx, exc };
}

static inline dec_enc_stats
enc_block(const double *blk, size_t count, uint8_t mode, uint8_t scale,
          int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    if (bp256_have_simd()) return enc_block_avx2(blk, count, mode, scale, qs, exc_pos, exc_bits, exc_cap);
    return enc_block_plain(blk, count, mode, scale, qs, exc_pos, exc_bits, exc_cap);
}

#else
static inline dec_enc_stats
enc_block(const double *blk, size_t count, uint8_t mode, uint8_t scale,
          int64_t *qs, uint16_t *exc_pos, uint64_t *exc_bits, size_t exc_cap)
{
    return enc_block_plain(blk, count, mode, scale, qs, exc_pos, exc_bits, exc_cap);
}
#endif

/* ---- candidate selection ---- */

static size_t
sample_block_indices(size_t nblocks, size_t samples, size_t out_idx[], size_t max_out)
{
    size_t want = samples < nblocks ? samples : nblocks;
    if (want > max_out) want = max_out;
    if (want == 0) return 0;
    if (want == 1) { out_idx[0] = 0; return 1; }
    for (size_t s = 0; s < want; s++) {
        out_idx[s] = (s * (nblocks - 1)) / (want - 1);
    }
    return want;
}

static size_t
dec_select_cands(const double *x, size_t n, size_t samples, dec_cand out[2], double *est_bits_out)
{
    size_t nblocks = dec_blocks_of(n);
    if (nblocks == 0) { *est_bits_out = 64.0; return 0; }
    size_t bidx[64];
    size_t nb = sample_block_indices(nblocks, samples, bidx, 64);

    /* Phase 1: fast 64-element filter across all 55 candidates. */
    double fsample[64];
    size_t nf = 0, nfinite = 0;
    size_t per_block = nb >= 16 ? 4 : (64 / nb);
    if (per_block == 0) per_block = 1;
    for (size_t s = 0; s < nb && nf < 64; s++) {
        size_t b = bidx[s];
        size_t start = b * DEC_BLOCK_SIZE;
        size_t count = dec_block_len(n, b);
        size_t take = per_block < count ? per_block : count;
        for (size_t j = 0; j < take && nf < 64; j++) {
            size_t pos = take == 1 ? 0 : (j * (count - 1)) / (take - 1);
            double v = x[start + pos];
            fsample[nf++] = v;
            if (isfinite(v)) nfinite++;
        }
    }
    if (nfinite == 0) { *est_bits_out = 64.0; return 0; }

    dec_cand all[DEC_NUM_CANDS];
    int ncands = dec_list_cands(all);
    int hits[DEC_NUM_CANDS];
    int64_t qtmp;
    int top_idx[DEC_TOP_CANDS];
    int top_hits[DEC_TOP_CANDS];
    for (int t = 0; t < DEC_TOP_CANDS; t++) { top_idx[t] = -1; top_hits[t] = -1; }

    for (int c = 0; c < ncands; c++) {
        int h = 0;
        for (size_t i = 0; i < nf; i++) h += dec_encode_one(fsample[i], all[c].mode, all[c].scale, &qtmp);
        hits[c] = h;
        for (int t = 0; t < DEC_TOP_CANDS; t++) {
            if (h > top_hits[t]) {
                for (int u = DEC_TOP_CANDS - 1; u > t; u--) {
                    top_hits[u] = top_hits[u - 1];
                    top_idx[u] = top_idx[u - 1];
                }
                top_hits[t] = h;
                top_idx[t] = c;
                break;
            }
        }
    }
    if (top_idx[0] < 0 || (size_t)top_hits[0] * DEC_FILTER_MIN_HIT_DIV < nfinite) {
        *est_bits_out = 64.0;
        return 0;
    }

    /* Phase 2: score top candidates on the full sampled blocks (byte-accurate). */
    double blk[DEC_BLOCK_SIZE];
    int64_t qs[DEC_BLOCK_SIZE];
    uint16_t epos[DEC_BLOCK_SIZE];
    uint64_t ebits[DEC_BLOCK_SIZE];
    size_t cand_bytes[DEC_TOP_CANDS];
    size_t total_vals = 0;
    for (int t = 0; t < DEC_TOP_CANDS; t++) cand_bytes[t] = 0;
    for (size_t s = 0; s < nb; s++) {
        size_t b = bidx[s];
        size_t count = dec_block_len(n, b);
        total_vals += count;
        memcpy(blk, x + b * DEC_BLOCK_SIZE, count * sizeof(double));
        size_t raw_bytes = count * sizeof(double);
        for (int t = 0; t < DEC_TOP_CANDS; t++) {
            if (top_idx[t] < 0 || top_hits[t] == 0) { cand_bytes[t] += raw_bytes; continue; }
            dec_cand cd = all[top_idx[t]];
            dec_enc_stats st = enc_block(blk, count, cd.mode, cd.scale, qs, epos, ebits, 0);
            unsigned w = st.exc_count == count ? 0 : dec_bit_length((uint64_t)(st.q_max - st.q_min));
            size_t bbytes = raw_bytes;
            if (st.exc_count < count && st.exc_count <= count / DEC_MAX_EXC_DIV) {
                size_t packed = bp256_block_bytes(count, w) + (size_t)st.exc_count * DEC_EXC_BYTES;
                if (packed < bbytes) bbytes = packed;
            }
            cand_bytes[t] += bbytes;
        }
    }

    int best = 0, second = -1;
    for (int t = 1; t < DEC_TOP_CANDS; t++) {
        if (top_idx[t] < 0 || top_hits[t] == 0) continue;
        if (cand_bytes[t] < cand_bytes[best]) { second = best; best = t; }
        else if (second < 0 || cand_bytes[t] < cand_bytes[second]) { second = t; }
    }
    double best_bits = total_vals ? (8.0 * (double)cand_bytes[best]) / (double)total_vals : 64.0;
    *est_bits_out = best_bits;
    if (cand_bytes[best] >= total_vals * sizeof(double)) return 0;

    out[0] = all[top_idx[best]];
    if (second >= 0 && cand_bytes[second] < total_vals * sizeof(double)) {
        out[1] = all[top_idx[second]];
        return 2;
    }
    return 1;
}

double
dec_probe_bits(const double *x, size_t n, size_t samples)
{
    if (!x || n == 0 || samples == 0) return 64.0;
    dec_cand cands[2];
    double bits = 64.0;
    (void)dec_select_cands(x, n, samples, cands, &bits);
    return bits;
}

/* ---- PFOR outlier promotion ---- */

static int64_t
median_of_9(const int64_t *v, size_t m)
{
    int64_t a[9];
    for (int k = 0; k < 9; k++) a[k] = v[(size_t)k * (m - 1) / 8];
    for (int i = 1; i < 9; i++) {
        int64_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
    return a[4];
}

typedef struct {
    int64_t win_min;
    int64_t win_max;
    unsigned width;
    size_t promoted;
    size_t bytes;
} pfor_win;

/* Try to narrow `[q_min, q_max]` by promoting at most `max_total_exc - exc_count` outliers from
 * valid positions into the exception list. Returns 1 when a window saves >= 5% of block bytes. */
static int
find_pfor_window(size_t count, const uint8_t *is_exc, const int64_t *qs,
                 int64_t q_min, int64_t q_max, uint32_t exc_count, pfor_win *out)
{
    if (count < DEC_PFOR_MIN_COUNT) return 0;
    size_t max_exc = count / DEC_PFOR_EXC_DIV;
    if (exc_count >= max_exc) return 0;
    unsigned w_full = dec_bit_length((uint64_t)(q_max - q_min));
    if (w_full < DEC_PFOR_MIN_WIDTH) return 0;

    size_t full_bytes = bp256_block_bytes(count, w_full) + (size_t)exc_count * DEC_EXC_BYTES;
    /* Fast 16-sample check: uniform blocks populate both outer quarters and cannot be narrowed. */
    {
        uint64_t span = (uint64_t)(q_max - q_min);
        int64_t lo_q = q_min + (int64_t)(span >> 2);
        int64_t hi_q = q_max - (int64_t)(span >> 2);
        size_t qstep = count / 16;
        if (qstep == 0) qstep = 1;
        unsigned low_hits = 0, high_hits = 0;
        for (size_t i = 0; i < count; i += qstep) {
            if (is_exc[i]) continue;
            if (qs[i] <= lo_q) low_hits++;
            else if (qs[i] >= hi_q) high_hits++;
        }
        if (low_hits >= 2 && high_hits >= 2) return 0;
    }
    int64_t samp[DEC_PFOR_SAMPLE];
    size_t ns = 0;
    size_t step = count / DEC_PFOR_SAMPLE;
    if (step == 0) step = 1;
    for (size_t i = 0; i < count && ns < DEC_PFOR_SAMPLE; i += step) {
        if (!is_exc[i]) samp[ns++] = qs[i];
    }
    if (ns < 16) return 0;

    int64_t pivot = median_of_9(samp, ns);
    size_t below[53] = { 0 }, above[53] = { 0 };
    size_t eq_pivot = 0;
    for (size_t i = 0; i < ns; i++) {
        int64_t q = samp[i];
        if (q == pivot) eq_pivot++;
        else if (q < pivot) {
            unsigned bl = dec_bit_length((uint64_t)(pivot - q));
            if (bl <= 52) below[bl]++;
        } else {
            unsigned bl = dec_bit_length((uint64_t)(q - pivot));
            if (bl <= 52) above[bl]++;
        }
    }
    size_t pbelow[53], pabove[53];
    pbelow[0] = 0;
    pabove[0] = 0;
    for (unsigned k = 1; k <= 52; k++) {
        pbelow[k] = pbelow[k - 1] + below[k];
        pabove[k] = pabove[k - 1] + above[k];
    }

    size_t best_est = full_bytes;
    int64_t best_lo = q_min, best_hi = q_max;
    int found = 0;
    size_t valid_total = count - exc_count;
    for (unsigned bl = 0; bl <= 52; bl++) {
        if (bl > 0 && below[bl] == 0) continue;
        uint64_t dlo = bl == 0 ? 0 : (UINT64_C(1) << bl) - 1;
        for (unsigned bh = 0; bh <= 52; bh++) {
            if (bh > 0 && above[bh] == 0) continue;
            uint64_t dhi = bh == 0 ? 0 : (UINT64_C(1) << bh) - 1;
            uint64_t span = dlo + dhi;
            unsigned wc = dec_bit_length(span);
            if (wc >= w_full) continue;
            size_t in_s = eq_pivot + pbelow[bl] + pabove[bh];
            size_t out_s = ns - in_s;
            size_t est_prom = (out_s * valid_total + ns / 2) / ns;
            if ((size_t)exc_count + est_prom > max_exc) continue;
            size_t est_bytes = bp256_block_bytes(count, wc) + ((size_t)exc_count + est_prom) * DEC_EXC_BYTES;
            if (est_bytes < best_est && est_bytes * DEC_PFOR_SAVES_DIV <= full_bytes * (DEC_PFOR_SAVES_DIV - 1)) {
                best_est = est_bytes;
                best_lo = (int64_t)dlo > pivot - DEC_Q_MIN ? DEC_Q_MIN : pivot - (int64_t)dlo;
                best_hi = (int64_t)dhi > DEC_Q_MAX - pivot ? DEC_Q_MAX : pivot + (int64_t)dhi;
                found = 1;
            }
        }
    }
    if (!found) return 0;

    /* Exact pass over all valid positions in the block. */
    int64_t mn = DEC_Q_MAX, mx = DEC_Q_MIN;
    size_t prom = 0;
    int have = 0;
    for (size_t i = 0; i < count; i++) {
        if (is_exc[i]) continue;
        int64_t q = qs[i];
        if (q < best_lo || q > best_hi) {
            prom++;
            if ((size_t)exc_count + prom > max_exc) return 0;
        } else {
            if (!have) { mn = mx = q; have = 1; }
            else { if (q < mn) mn = q; if (q > mx) mx = q; }
        }
    }
    if (!have) return 0;
    unsigned w_exact = dec_bit_length((uint64_t)(mx - mn));
    size_t exact_bytes = bp256_block_bytes(count, w_exact) + ((size_t)exc_count + prom) * DEC_EXC_BYTES;
    if (exact_bytes * DEC_PFOR_SAVES_DIV > full_bytes * (DEC_PFOR_SAVES_DIV - 1)) return 0;
    *out = (pfor_win){ mn, mx, w_exact, prom, exact_bytes };
    return 1;
}

/* ---- growable buffers ---- */

static int
grow_u8(uint8_t **ptr, size_t *cap, size_t need)
{
    if (need <= *cap) return 1;
    size_t ncap = *cap ? *cap : 4096;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) { ncap = need; break; }
        ncap *= 2;
    }
    uint8_t *p = realloc(*ptr, ncap);
    if (!p) return 0;
    *ptr = p;
    *cap = ncap;
    return 1;
}

static int
grow_exc(uint16_t **pos, uint64_t **bits, size_t *cap, size_t need)
{
    if (need <= *cap) return 1;
    size_t ncap = *cap ? *cap : 1024;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) { ncap = need; break; }
        ncap *= 2;
    }
    uint16_t *np = realloc(*pos, ncap * sizeof(uint16_t));
    if (!np) return 0;
    *pos = np;
    uint64_t *nb = realloc(*bits, ncap * sizeof(uint64_t));
    if (!nb) return 0;
    *bits = nb;
    *cap = ncap;
    return 1;
}

void
dec_owned_free(dec_owned *out)
{
    if (!out) return;
    free(out->payload);
    free(out->bases);
    free(out->q_maxs);
    free(out->widths);
    free(out->modes);
    free(out->scales);
    free(out->offsets);
    free(out->exc_ends);
    free(out->exc_pos);
    free(out->exc_bits);
    memset(out, 0, sizeof(*out));
}

int
dec_encode(const double *x, size_t n, size_t samples, dec_owned *out)
{
    memset(out, 0, sizeof(*out));
    out->n = n;
    size_t nblocks = dec_blocks_of(n);
    out->nblocks = nblocks;

    out->offsets = malloc((nblocks + 1) * sizeof(uint64_t));
    out->exc_ends = malloc((nblocks + 1) * sizeof(uint64_t));
    if (!out->offsets || !out->exc_ends) { dec_owned_free(out); return 0; }
    out->offsets[0] = 0;
    out->exc_ends[0] = 0;
    if (nblocks == 0) return 1;

    out->bases = malloc(nblocks * sizeof(int64_t));
    out->q_maxs = malloc(nblocks * sizeof(int64_t));
    out->widths = malloc(nblocks * sizeof(uint8_t));
    out->modes = malloc(nblocks * sizeof(uint8_t));
    out->scales = malloc(nblocks * sizeof(uint8_t));
    if (!out->bases || !out->q_maxs || !out->widths || !out->modes || !out->scales) {
        dec_owned_free(out);
        return 0;
    }

    dec_cand cands[2];
    double est_bits = 64.0;
    size_t ncands = dec_select_cands(x, n, samples, cands, &est_bits);

    size_t pay_cap = nblocks * 1024;
    if (ncands > 0 && est_bits < 64.0) {
        pay_cap = (size_t)((double)n * (est_bits / 8.0) * 1.15) + 4096;
    } else {
        pay_cap = n * sizeof(double);
    }
    if (pay_cap > 0) {
        out->payload = malloc(pay_cap);
        if (!out->payload) { dec_owned_free(out); return 0; }
    }
    size_t exc_cap = 0;
    size_t pay_used = 0, exc_used = 0;

    double blk[DEC_BLOCK_SIZE];
    int64_t qs[DEC_BLOCK_SIZE], alt_qs[DEC_BLOCK_SIZE];
    uint16_t epos[DEC_BLOCK_SIZE], alt_epos[DEC_BLOCK_SIZE];
    uint64_t ebits[DEC_BLOCK_SIZE], alt_ebits[DEC_BLOCK_SIZE];
    uint8_t is_exc[DEC_BLOCK_SIZE];
    uint64_t residuals[DEC_BLOCK_SIZE];

    for (size_t b = 0; b < nblocks; b++) {
        size_t count = dec_block_len(n, b);
        size_t raw_bytes = count * sizeof(double);
        /* Copy into a local stack buffer so concurrent writers cannot break round-trip or bounds. */
        memcpy(blk, x + b * DEC_BLOCK_SIZE, raw_bytes);

        int use_raw = (ncands == 0);
        dec_cand chosen = { DEC_MODE_RAW, 0 };
        dec_enc_stats st = { 0, 0, (uint32_t)count };
        const int64_t *bqs = qs;
        const uint16_t *bepos = epos;
        const uint64_t *bebits = ebits;
        size_t best_bytes = raw_bytes;

        if (!use_raw) {
            chosen = cands[0];
            st = enc_block(blk, count, chosen.mode, chosen.scale, qs, epos, ebits, DEC_BLOCK_SIZE);
            unsigned w0 = st.exc_count == count ? 0 : dec_bit_length((uint64_t)(st.q_max - st.q_min));
            if (st.exc_count < count && st.exc_count <= count / DEC_MAX_EXC_DIV) {
                best_bytes = bp256_block_bytes(count, w0) + (size_t)st.exc_count * DEC_EXC_BYTES;
            }
            if (ncands > 1 && st.exc_count > count / DEC_ALT_TRY_DIV) {
                dec_enc_stats st2 = enc_block(blk, count, cands[1].mode, cands[1].scale,
                                              alt_qs, alt_epos, alt_ebits, DEC_BLOCK_SIZE);
                unsigned w2 = st2.exc_count == count ? 0 : dec_bit_length((uint64_t)(st2.q_max - st2.q_min));
                size_t bytes2 = raw_bytes;
                if (st2.exc_count < count && st2.exc_count <= count / DEC_MAX_EXC_DIV) {
                    bytes2 = bp256_block_bytes(count, w2) + (size_t)st2.exc_count * DEC_EXC_BYTES;
                }
                if (bytes2 < best_bytes || (bytes2 == best_bytes && st2.exc_count < st.exc_count)) {
                    chosen = cands[1];
                    st = st2;
                    bqs = alt_qs;
                    bepos = alt_epos;
                    bebits = alt_ebits;
                    best_bytes = bytes2;
                }
            }
            if (st.exc_count == count || st.exc_count > count / DEC_MAX_EXC_DIV || best_bytes >= raw_bytes) {
                use_raw = 1;
            }
        }

        if (use_raw) {
            if (!grow_u8(&out->payload, &pay_cap, pay_used + raw_bytes)) { dec_owned_free(out); return 0; }
            memcpy(out->payload + pay_used, blk, raw_bytes);
            pay_used += raw_bytes;
            out->bases[b] = 0;
            out->q_maxs[b] = 0;
            out->widths[b] = 0;
            out->modes[b] = DEC_MODE_RAW;
            out->scales[b] = 0;
            out->offsets[b + 1] = pay_used;
            out->exc_ends[b + 1] = exc_used;
            continue;
        }

        int64_t base = st.q_min, q_max = st.q_max;
        unsigned width = dec_bit_length((uint64_t)(q_max - base));
        pfor_win pw;
        int promoted = 0;
        if (st.exc_count > 0 || (count >= DEC_PFOR_MIN_COUNT && width >= DEC_PFOR_MIN_WIDTH)) {
            if (st.exc_count > 0) {
                memset(is_exc, 0, count);
                for (uint32_t e = 0; e < st.exc_count; e++) is_exc[bepos[e]] = 1;
            } else {
                memset(is_exc, 0, count);
            }
            if (find_pfor_window(count, is_exc, bqs, base, q_max, st.exc_count, &pw)) {
                base = pw.win_min;
                q_max = pw.win_max;
                width = pw.width;
                promoted = 1;
                for (size_t i = 0; i < count; i++) {
                    if (!is_exc[i] && (bqs[i] < base || bqs[i] > q_max)) is_exc[i] = 1;
                }
            }
        }

        size_t total_block_exc = promoted ? (size_t)st.exc_count + pw.promoted : (size_t)st.exc_count;
        size_t pbytes = bp256_block_bytes(count, width);
        if (!grow_u8(&out->payload, &pay_cap, pay_used + pbytes)) { dec_owned_free(out); return 0; }
        if (total_block_exc > 0 && !grow_exc(&out->exc_pos, &out->exc_bits, &exc_cap, exc_used + total_block_exc)) {
            dec_owned_free(out);
            return 0;
        }

        if (st.exc_count == 0 && !promoted) {
            if (width == 8 && count == DEC_BLOCK_SIZE) {
                uint8_t *dst = out->payload + pay_used;
                for (size_t i = 0; i < count; i++) dst[i] = (uint8_t)(bqs[i] - base);
            } else if (width == 16 && count == DEC_BLOCK_SIZE) {
                uint16_t *dst = (uint16_t *)(void *)(out->payload + pay_used);
                for (size_t i = 0; i < count; i++) dst[i] = (uint16_t)(bqs[i] - base);
            } else if (width == 32 && count == DEC_BLOCK_SIZE) {
                uint32_t *dst = (uint32_t *)(void *)(out->payload + pay_used);
                for (size_t i = 0; i < count; i++) dst[i] = (uint32_t)(bqs[i] - base);
            } else if (width > 0) {
                for (size_t i = 0; i < count; i++) residuals[i] = (uint64_t)(bqs[i] - base);
                bp256_pack(residuals, count, width, out->payload + pay_used);
            }
        } else {
            if (promoted) {
                size_t ewrite = 0;
                for (size_t i = 0; i < count; i++) {
                    if (is_exc[i]) {
                        residuals[i] = 0;
                        out->exc_pos[exc_used + ewrite] = (uint16_t)i;
                        out->exc_bits[exc_used + ewrite] = f64_to_bits(blk[i]);
                        ewrite++;
                    } else {
                        residuals[i] = (uint64_t)(bqs[i] - base);
                    }
                }
                exc_used += ewrite;
            } else {
                for (size_t i = 0; i < count; i++) {
                    residuals[i] = is_exc[i] ? 0 : (uint64_t)(bqs[i] - base);
                }
                if (st.exc_count > 0) {
                    memcpy(out->exc_pos + exc_used, bepos, st.exc_count * sizeof(uint16_t));
                    memcpy(out->exc_bits + exc_used, bebits, st.exc_count * sizeof(uint64_t));
                    exc_used += st.exc_count;
                }
            }
            if (width > 0) bp256_pack(residuals, count, width, out->payload + pay_used);
        }
        pay_used += pbytes;
        out->bases[b] = base;
        out->q_maxs[b] = q_max;
        out->widths[b] = (uint8_t)width;
        out->modes[b] = chosen.mode;
        out->scales[b] = chosen.scale;
        out->offsets[b + 1] = pay_used;
        out->exc_ends[b + 1] = exc_used;
    }

    out->payload_bytes = pay_used;
    out->total_exc = exc_used;
    if (pay_used > 0 && pay_used < pay_cap) {
        uint8_t *shrunk = realloc(out->payload, pay_used);
        if (shrunk) out->payload = shrunk;
    } else if (pay_used == 0) {
        free(out->payload);
        out->payload = NULL;
    }
    if (exc_used > 0 && exc_used < exc_cap) {
        uint16_t *sp = realloc(out->exc_pos, exc_used * sizeof(uint16_t));
        if (sp) out->exc_pos = sp;
        uint64_t *sb = realloc(out->exc_bits, exc_used * sizeof(uint64_t));
        if (sb) out->exc_bits = sb;
    } else if (exc_used == 0) {
        free(out->exc_pos);
        free(out->exc_bits);
        out->exc_pos = NULL;
        out->exc_bits = NULL;
    }
    return 1;
}

/* ---- bit-exact decode ---- */

void
dec_decode(const dec_col *c, double *out)
{
    int64_t qbuf[DEC_BLOCK_SIZE];
    for (size_t b = 0; b < dec_blocks_of(c->n); b++) {
        size_t count = dec_block_len(c->n, b);
        double *dst = out + b * DEC_BLOCK_SIZE;
        uint8_t mode = c->modes[b];
        if (mode == DEC_MODE_RAW) {
            memcpy(dst, c->payload + c->offsets[b], count * sizeof(double));
            continue;
        }
        uint8_t scale = c->scales[b];
        unsigned w = c->widths[b];
        int64_t base = c->bases[b];
        size_t groups = bp256_groups(count);
        if (w == 0) {
            double v = dec_decode_one(base, mode, scale);
            for (size_t i = 0; i < count; i++) dst[i] = v;
        } else {
            bp_ctx ctx = { .base = (uint64_t)base, .out = qbuf };
            bp256_run(c->payload + c->offsets[b], w, groups, &ctx, BP_DEC64);
            double f = DEC_F10[scale];
            double inv_f = DEC_IF10[scale];
            if (mode == DEC_MODE_DIV) {
                for (size_t i = 0; i < count; i++) dst[i] = (double)qbuf[i] / f;
            } else if (mode == DEC_MODE_MUL) {
                for (size_t i = 0; i < count; i++) dst[i] = (double)qbuf[i] * inv_f;
            } else if (scale == 0) {
                for (size_t i = 0; i < count; i++) dst[i] = (double)qbuf[i];
            } else {
                for (size_t i = 0; i < count; i++) dst[i] = (double)qbuf[i] * f;
            }
        }
        /* Copy raw exception bits via uint64_t/memcpy so signalling NaNs never quiet. */
        uint64_t *dst_bits = (uint64_t *)(void *)dst;
        for (size_t p = c->exc_ends[b]; p < c->exc_ends[b + 1]; p++) {
            uint16_t at = c->exc_pos[p];
            if (at < count) memcpy(dst_bits + at, &c->exc_bits[p], 8);
        }
    }
}

/* ---- comparison without decoding ---- */

static inline int
dec_cmp_f64(double a, double b, int op)
{
    switch (op) {
    case BM_CMP_GT: return a > b;
    case BM_CMP_GE: return a >= b;
    case BM_CMP_LT: return a < b;
    case BM_CMP_LE: return a <= b;
    case BM_CMP_EQ: return a == b;
    default:        return a != b;
    }
}

/* Cached integer bounds for a non-NaN threshold `scalar` under `(mode, scale)`:
 *   L = first q in [DEC_Q_MIN, DEC_Q_MAX + 1] with decode(q) >= scalar
 *   U = first q in [DEC_Q_MIN, DEC_Q_MAX + 1] with decode(q) >  scalar
 */
typedef struct {
    int64_t lo;
    int64_t hi;
    uint8_t ready;
} dec_bound;

static inline dec_bound
get_bounds(dec_bound cache[DEC_NUM_CANDS], uint8_t mode, uint8_t scale, double scalar)
{
    int idx = dec_cand_index(mode, scale);
    if (cache[idx].ready) return cache[idx];
    int64_t l = DEC_Q_MIN, r = DEC_Q_MAX + 1;
    while (l < r) {
        int64_t m = l + (r - l) / 2;
        if (dec_decode_one(m, mode, scale) < scalar) l = m + 1;
        else r = m;
    }
    int64_t lower = l;
    r = DEC_Q_MAX + 1;
    while (l < r) {
        int64_t m = l + (r - l) / 2;
        if (dec_decode_one(m, mode, scale) <= scalar) l = m + 1;
        else r = m;
    }
    dec_bound b = { lower, l, 1 };
    cache[idx] = b;
    return b;
}

/* Emit bit = 1 iff ((a <= q < b) ^ (inv != 0)) for every packed q in [lo, hi].
 * `groups` is bp256_groups(count); caller masks trailing bits past `count % 64`. */
static void
emit_interval(const uint8_t *src, unsigned w, size_t groups,
              int64_t lo, int64_t hi, int64_t a, int64_t b, uint64_t inv, uint64_t *words)
{
    int64_t end = hi + 1;
    if (a < lo) a = lo;
    if (b > end) b = end;
    size_t nwords = groups * 4;
    if (a >= b) {
        memset(words, inv ? 0xFF : 0x00, nwords * sizeof(uint64_t));
        return;
    }
    if (a == lo && b == end) {
        memset(words, inv ? 0x00 : 0xFF, nwords * sizeof(uint64_t));
        return;
    }
    /* Non-empty and not full implies lo < hi, so w > 0. */
    bp_ctx ctx = { .words = words, .inv = inv };
    if (b == end) {
        ctx.thr = (uint64_t)(a - 1 - lo);
        bp256_run(src, w, groups, &ctx, BP_GT);
    } else if (a == lo) {
        ctx.thr = (uint64_t)(b - 1 - lo);
        ctx.inv = ~inv;
        bp256_run(src, w, groups, &ctx, BP_GT);
    } else if (b == a + 1) {
        ctx.thr = (uint64_t)(a - lo);
        bp256_run(src, w, groups, &ctx, BP_EQ);
    } else {
        ctx.base = (uint64_t)(a - lo);
        ctx.thr = (uint64_t)(b - a - 1);
        bp256_run(src, w, groups, &ctx, BP_RANGE);
    }
}

static inline void
patch_exc_cmp(const dec_col *c, size_t b, size_t count, int op, double scalar, uint64_t *words)
{
    uint8_t *bytes = (uint8_t *)words;
    for (size_t p = c->exc_ends[b]; p < c->exc_ends[b + 1]; p++) {
        uint16_t at = c->exc_pos[p];
        if (at >= count) continue;
        unsigned bit = (unsigned)dec_cmp_f64(bits_to_f64(c->exc_bits[p]), scalar, op);
        bytes[at >> 3] = (uint8_t)((bytes[at >> 3] & ~(1u << (at & 7))) | (bit << (at & 7)));
    }
}

static inline void
mask_tail(uint64_t *out, size_t count)
{
    if (count & 63u) {
        size_t nwords = (count + 63u) >> 6;
        out[nwords - 1] &= ~UINT64_C(0) >> (64u - (count & 63u));
    }
}

void
dec_cmp_bitmask_f64(const dec_col *c, int op, double scalar, uint64_t *words)
{
    if (!c || c->n == 0) return;
    if (isnan(scalar)) {
        size_t nwords = bm_word_count(c->n);
        memset(words, op == BM_CMP_NE ? 0xFF : 0x00, nwords * sizeof(uint64_t));
        mask_tail(words, c->n);
        return;
    }

    dec_bound cache[DEC_NUM_CANDS] = { { 0, 0, 0 } };
    for (size_t b = 0; b < dec_blocks_of(c->n); b++) {
        size_t count = dec_block_len(c->n, b);
        size_t nwords = (count + 63u) >> 6;
        uint64_t *out = words + b * (DEC_BLOCK_SIZE / 64);
        uint8_t mode = c->modes[b];
        if (mode == DEC_MODE_RAW) {
            bm_cmp_scalar_f64((const double *)(const void *)(c->payload + c->offsets[b]), out, count, op, scalar);
            mask_tail(out, count);
            continue;
        }
        dec_bound bd = get_bounds(cache, mode, c->scales[b], scalar);
        int64_t a, hi_b;
        uint64_t inv = 0;
        switch (op) {
        case BM_CMP_GT: a = bd.hi; hi_b = DEC_Q_MAX + 1; break;
        case BM_CMP_GE: a = bd.lo; hi_b = DEC_Q_MAX + 1; break;
        case BM_CMP_LT: a = DEC_Q_MIN; hi_b = bd.lo; break;
        case BM_CMP_LE: a = DEC_Q_MIN; hi_b = bd.hi; break;
        case BM_CMP_EQ: a = bd.lo; hi_b = bd.hi; break;
        default:        a = bd.lo; hi_b = bd.hi; inv = ~UINT64_C(0); break;
        }
        uint64_t tail[DEC_BLOCK_SIZE / 64];
        uint64_t *dst = count == DEC_BLOCK_SIZE ? out : tail;
        size_t groups = bp256_groups(count);
        emit_interval(c->payload + c->offsets[b], c->widths[b], groups,
                      c->bases[b], c->q_maxs[b], a, hi_b, inv, dst);
        patch_exc_cmp(c, b, count, op, scalar, dst);
        if (dst == tail) memcpy(out, tail, nwords * sizeof(uint64_t));
        mask_tail(out, count);
    }
}

/* ---- fused single-pass range comparison ---- */

typedef struct {
    int64_t a;
    int64_t b;
    uint64_t inv;
} q_pred;

static inline q_pred
pred_for_op(dec_bound bd, int op)
{
    switch (op) {
    case BM_CMP_GT: return (q_pred){ bd.hi, DEC_Q_MAX + 1, 0 };
    case BM_CMP_GE: return (q_pred){ bd.lo, DEC_Q_MAX + 1, 0 };
    case BM_CMP_LT: return (q_pred){ DEC_Q_MIN, bd.lo, 0 };
    case BM_CMP_LE: return (q_pred){ DEC_Q_MIN, bd.hi, 0 };
    case BM_CMP_EQ: return (q_pred){ bd.lo, bd.hi, 0 };
    default:        return (q_pred){ bd.lo, bd.hi, ~UINT64_C(0) };
    }
}

static inline int
combine_bit(int a, int b, int combine)
{
    if (combine == BM_OP_AND) return a & b;
    if (combine == BM_OP_OR) return a | b;
    return a ^ b;
}

static void
emit_combined(const uint8_t *src, unsigned w, size_t groups,
              int64_t lo, int64_t hi, q_pred p1, q_pred p2, int combine, uint64_t *words)
{
    int64_t end = hi + 1;
    int64_t a1 = p1.a < lo ? lo : p1.a, b1 = p1.b > end ? end : p1.b;
    int64_t a2 = p2.a < lo ? lo : p2.a, b2 = p2.b > end ? end : p2.b;
    if (a1 >= b1) { a1 = b1 = lo; }
    if (a2 >= b2) { a2 = b2 = lo; }

    /* Normalize empty / full operands into `p.inv` so most branches collapse to one emit_interval. */
    int e1 = (a1 == b1), f1 = (a1 == lo && b1 == end);
    int e2 = (a2 == b2), f2 = (a2 == lo && b2 == end);
    int c1_const = (e1 || f1) ? ((f1 ? 1 : 0) ^ (p1.inv != 0)) : -1;
    int c2_const = (e2 || f2) ? ((f2 ? 1 : 0) ^ (p2.inv != 0)) : -1;
    size_t nwords = groups * 4;

    if (c1_const >= 0 && c2_const >= 0) {
        memset(words, combine_bit(c1_const, c2_const, combine) ? 0xFF : 0x00, nwords * sizeof(uint64_t));
        return;
    }
    if (c1_const >= 0) {
        if (combine == BM_OP_AND) {
            if (!c1_const) memset(words, 0x00, nwords * sizeof(uint64_t));
            else emit_interval(src, w, groups, lo, hi, a2, b2, p2.inv, words);
        } else if (combine == BM_OP_OR) {
            if (c1_const) memset(words, 0xFF, nwords * sizeof(uint64_t));
            else emit_interval(src, w, groups, lo, hi, a2, b2, p2.inv, words);
        } else {
            emit_interval(src, w, groups, lo, hi, a2, b2, c1_const ? ~p2.inv : p2.inv, words);
        }
        return;
    }
    if (c2_const >= 0) {
        if (combine == BM_OP_AND) {
            if (!c2_const) memset(words, 0x00, nwords * sizeof(uint64_t));
            else emit_interval(src, w, groups, lo, hi, a1, b1, p1.inv, words);
        } else if (combine == BM_OP_OR) {
            if (c2_const) memset(words, 0xFF, nwords * sizeof(uint64_t));
            else emit_interval(src, w, groups, lo, hi, a1, b1, p1.inv, words);
        } else {
            emit_interval(src, w, groups, lo, hi, a1, b1, c2_const ? ~p1.inv : p1.inv, words);
        }
        return;
    }

    if (p1.inv == 0 && p2.inv == 0) {
        if (combine == BM_OP_AND) {
            int64_t a = a1 > a2 ? a1 : a2;
            int64_t b = b1 < b2 ? b1 : b2;
            emit_interval(src, w, groups, lo, hi, a, b, 0, words);
            return;
        }
        if (combine == BM_OP_OR) {
            int64_t max_a = a1 > a2 ? a1 : a2;
            int64_t min_b = b1 < b2 ? b1 : b2;
            if (max_a <= min_b) {
                int64_t a = a1 < a2 ? a1 : a2;
                int64_t b = b1 > b2 ? b1 : b2;
                emit_interval(src, w, groups, lo, hi, a, b, 0, words);
                return;
            }
            /* Disjoint prefix + suffix: complement of the gap. */
            if (a1 == lo && b2 == end) {
                emit_interval(src, w, groups, lo, hi, b1, a2, ~UINT64_C(0), words);
                return;
            }
            if (a2 == lo && b1 == end) {
                emit_interval(src, w, groups, lo, hi, b2, a1, ~UINT64_C(0), words);
                return;
            }
        }
    } else if (p1.inv != 0 && p2.inv != 0 && combine == BM_OP_OR) {
        /* (~I1) | (~I2) == ~(I1 & I2). */
        int64_t a = a1 > a2 ? a1 : a2;
        int64_t b = b1 < b2 ? b1 : b2;
        emit_interval(src, w, groups, lo, hi, a, b, ~UINT64_C(0), words);
        return;
    } else if (p1.inv != 0 && p2.inv != 0 && combine == BM_OP_AND) {
        /* (~I1) & (~I2) == ~(I1 | I2). */
        int64_t max_a = a1 > a2 ? a1 : a2;
        int64_t min_b = b1 < b2 ? b1 : b2;
        if (max_a <= min_b) {
            int64_t a = a1 < a2 ? a1 : a2;
            int64_t b = b1 > b2 ? b1 : b2;
            emit_interval(src, w, groups, lo, hi, a, b, ~UINT64_C(0), words);
            return;
        }
    }

    /* Rare fallback (XOR or disjoint interior intervals): combine two stack-local 128-byte masks. */
    uint64_t t1[DEC_BLOCK_SIZE / 64], t2[DEC_BLOCK_SIZE / 64];
    emit_interval(src, w, groups, lo, hi, a1, b1, p1.inv, t1);
    emit_interval(src, w, groups, lo, hi, a2, b2, p2.inv, t2);
    if (combine == BM_OP_AND) {
        for (size_t i = 0; i < nwords; i++) words[i] = t1[i] & t2[i];
    } else if (combine == BM_OP_OR) {
        for (size_t i = 0; i < nwords; i++) words[i] = t1[i] | t2[i];
    } else {
        for (size_t i = 0; i < nwords; i++) words[i] = t1[i] ^ t2[i];
    }
}

void
dec_cmp_range_f64(const dec_col *c, int op1, double c1, int op2, double c2,
                  int combine, uint64_t *words)
{
    if (!c || c->n == 0) return;
    int nan1 = isnan(c1), nan2 = isnan(c2);
    if (nan1 || nan2) {
        size_t nwords = bm_word_count(c->n);
        int k1 = op1 == BM_CMP_NE ? 1 : 0;
        int k2 = op2 == BM_CMP_NE ? 1 : 0;
        if (nan1 && nan2) {
            memset(words, combine_bit(k1, k2, combine) ? 0xFF : 0x00, nwords * sizeof(uint64_t));
            mask_tail(words, c->n);
            return;
        }
        int k = nan1 ? k1 : k2;
        int op = nan1 ? op2 : op1;
        double s = nan1 ? c2 : c1;
        if (combine == BM_OP_AND) {
            if (!k) { memset(words, 0x00, nwords * sizeof(uint64_t)); mask_tail(words, c->n); return; }
            dec_cmp_bitmask_f64(c, op, s, words);
            return;
        }
        if (combine == BM_OP_OR) {
            if (k) { memset(words, 0xFF, nwords * sizeof(uint64_t)); mask_tail(words, c->n); return; }
            dec_cmp_bitmask_f64(c, op, s, words);
            return;
        }
        dec_cmp_bitmask_f64(c, op, s, words);
        if (k) {
            for (size_t i = 0; i < nwords; i++) words[i] = ~words[i];
            mask_tail(words, c->n);
        }
        return;
    }

    dec_bound cache1[DEC_NUM_CANDS] = { { 0, 0, 0 } };
    dec_bound cache2[DEC_NUM_CANDS] = { { 0, 0, 0 } };
    for (size_t b = 0; b < dec_blocks_of(c->n); b++) {
        size_t count = dec_block_len(c->n, b);
        size_t nwords = (count + 63u) >> 6;
        uint64_t *out = words + b * (DEC_BLOCK_SIZE / 64);
        uint8_t mode = c->modes[b];
        if (mode == DEC_MODE_RAW) {
            bm_cmp_range_f64((const double *)(const void *)(c->payload + c->offsets[b]),
                             out, count, op1, c1, op2, c2, combine);
            mask_tail(out, count);
            continue;
        }
        uint8_t scale = c->scales[b];
        q_pred p1 = pred_for_op(get_bounds(cache1, mode, scale, c1), op1);
        q_pred p2 = pred_for_op(get_bounds(cache2, mode, scale, c2), op2);
        uint64_t tail[DEC_BLOCK_SIZE / 64];
        uint64_t *dst = count == DEC_BLOCK_SIZE ? out : tail;
        size_t groups = bp256_groups(count);
        emit_combined(c->payload + c->offsets[b], c->widths[b], groups,
                      c->bases[b], c->q_maxs[b], p1, p2, combine, dst);
        uint8_t *bytes = (uint8_t *)dst;
        for (size_t p = c->exc_ends[b]; p < c->exc_ends[b + 1]; p++) {
            uint16_t at = c->exc_pos[p];
            if (at >= count) continue;
            double v = bits_to_f64(c->exc_bits[p]);
            unsigned bit = (unsigned)combine_bit(dec_cmp_f64(v, c1, op1), dec_cmp_f64(v, c2, op2), combine);
            bytes[at >> 3] = (uint8_t)((bytes[at >> 3] & ~(1u << (at & 7))) | (bit << (at & 7)));
        }
        if (dst == tail) memcpy(out, tail, nwords * sizeof(uint64_t));
        mask_tail(out, count);
    }
}

/* ---- unary floating-point predicates ---- */

void
dec_unary_pred_f64(const dec_col *c, int pred, uint64_t *words)
{
    if (!c || c->n == 0) return;
    int bg = (pred == BM_PRED_ISFINITE) ? 0xFF : 0x00;
    for (size_t b = 0; b < dec_blocks_of(c->n); b++) {
        size_t count = dec_block_len(c->n, b);
        size_t nwords = (count + 63u) >> 6;
        uint64_t *out = words + b * (DEC_BLOCK_SIZE / 64);
        if (c->modes[b] == DEC_MODE_RAW) {
            bm_unary_pred_f64((const double *)(const void *)(c->payload + c->offsets[b]), out, count, pred);
            mask_tail(out, count);
            continue;
        }
        memset(out, bg, nwords * sizeof(uint64_t));
        uint8_t *bytes = (uint8_t *)out;
        for (size_t p = c->exc_ends[b]; p < c->exc_ends[b + 1]; p++) {
            uint16_t at = c->exc_pos[p];
            if (at >= count) continue;
            double v = bits_to_f64(c->exc_bits[p]);
            unsigned bit = pred == BM_PRED_ISFINITE ? (unsigned)isfinite(v)
                         : pred == BM_PRED_ISNAN ? (unsigned)isnan(v) : (unsigned)isinf(v);
            bytes[at >> 3] = (uint8_t)((bytes[at >> 3] & ~(1u << (at & 7))) | (bit << (at & 7)));
        }
        mask_tail(out, count);
    }
}
