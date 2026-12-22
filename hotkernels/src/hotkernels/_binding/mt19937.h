// MT19937 as NumPy's legacy `RandomState` uses it: the state struct, the twist,
// the conversion to doubles, and the loops of `random_sample` and
// `standard_normal`. See "The legacy functions" in docs/random-design.md.
//
// Every loop leaves the state exactly as NumPy's would. A block is twisted only
// when a word of it is needed, so `pos` may stay at HK_MT_WORDS, and it may be
// odd, in which case one double in each block straddles a twist.
//
// This file has no Python in it, so that the loops can be compiled and tested on
// their own.
#ifndef HOTKERNELS_MT19937_H
#define HOTKERNELS_MT19937_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pcg64.h" // HK_RANDOM_TARGET and the intrinsics

// Words of state, and how far ahead the twist reads.
#define HK_MT_WORDS 624
#define HK_MT_AHEAD 397
#define HK_MT_MATRIX 0x9908b0dfU
#define HK_MT_TOP_BIT 0x80000000U
// The masks of the tempering.
#define HK_MT_TEMPER_B 0x9d2c5680U
#define HK_MT_TEMPER_C 0xefc60000U

// NumPy's `mt19937_state` (checked by prepare_legacy() in hook_random.c).
typedef struct {
    uint32_t key[HK_MT_WORDS];
    int pos; // the next word to use, HK_MT_WORDS when all are used
} hk_mt19937_state;

// The second value of a normal pair, which `RandomState` keeps for its next draw.
typedef struct {
    int has_gauss; // any nonzero number means yes
    double gauss;
} hk_gauss;

// ------------------------------------------------------------ the generator

static inline uint32_t hk_mt_twist_word(uint32_t word, uint32_t next, uint32_t ahead) {
    const uint32_t y = (word & HK_MT_TOP_BIT) | (next & ~HK_MT_TOP_BIT);
    return ahead ^ (y >> 1) ^ (-(y & 1U) & HK_MT_MATRIX);
}

#if defined(__aarch64__)
#define HK_MT_LANES 4

// Twist HK_MT_LANES words at `key`, given the words that lie `offset` further.
static inline void hk_mt_twist_step(uint32_t *key, ptrdiff_t offset) {
    const uint32x4_t next = vld1q_u32(key + 1);
    const uint32x4_t y = vbslq_u32(vdupq_n_u32(HK_MT_TOP_BIT), vld1q_u32(key), next);
    const uint32x4_t odd = vtstq_u32(next, vdupq_n_u32(1));
    const uint32x4_t shifted = veorq_u32(vld1q_u32(key + offset), vshrq_n_u32(y, 1));
    vst1q_u32(key, veorq_u32(shifted, vandq_u32(odd, vdupq_n_u32(HK_MT_MATRIX))));
}
#elif defined(__x86_64__)
#define HK_MT_LANES 8

static inline HK_RANDOM_TARGET void hk_mt_twist_step(uint32_t *key, ptrdiff_t offset) {
    const __m256i top = _mm256_set1_epi32((int)HK_MT_TOP_BIT);
    const __m256i next = _mm256_loadu_si256((const __m256i *)(key + 1));
    const __m256i y = _mm256_or_si256(_mm256_and_si256(top, _mm256_loadu_si256((const __m256i *)key)),
                                      _mm256_andnot_si256(top, next));
    // Bit 0 of each word, spread over all of it.
    const __m256i odd = _mm256_srai_epi32(_mm256_slli_epi32(next, 31), 31);
    const __m256i shifted = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(key + offset)),
                                             _mm256_srli_epi32(y, 1));
    _mm256_storeu_si256((__m256i *)key,
                        _mm256_xor_si256(shifted, _mm256_and_si256(odd, _mm256_set1_epi32((int)HK_MT_MATRIX))));
}
#else
#define HK_MT_LANES 1

static inline void hk_mt_twist_step(uint32_t *key, ptrdiff_t offset) {
    *key = hk_mt_twist_word(key[0], key[1], key[offset]);
}
#endif

// Replace all words of the state, in place, NumPy's `mt19937_gen`. A step reads
// words 397 ahead, not yet replaced, or 227 behind, replaced long ago. Both are
// further away than a vector is long.
static HK_RANDOM_TARGET void hk_mt_twist(uint32_t *key) {
    const int behind = HK_MT_AHEAD - HK_MT_WORDS;
    int i = 0;
    for (; i + HK_MT_LANES <= -behind; i += HK_MT_LANES) hk_mt_twist_step(key + i, HK_MT_AHEAD);
    for (; i < -behind; i++) key[i] = hk_mt_twist_word(key[i], key[i + 1], key[i + HK_MT_AHEAD]);
    for (; i + HK_MT_LANES < HK_MT_WORDS; i += HK_MT_LANES) hk_mt_twist_step(key + i, behind);
    for (; i < HK_MT_WORDS - 1; i++) key[i] = hk_mt_twist_word(key[i], key[i + 1], key[i + behind]);
    key[i] = hk_mt_twist_word(key[i], key[0], key[HK_MT_AHEAD - 1]);
}

static inline uint32_t hk_mt_temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & HK_MT_TEMPER_B;
    y ^= (y << 15) & HK_MT_TEMPER_C;
    return y ^ (y >> 18);
}

// Two words as a uniform double in [0, 1), NumPy's `mt19937_next_double`. Every
// step is exact.
static inline double hk_mt_words_to_double(uint32_t first, uint32_t second) {
    const uint64_t bits = ((uint64_t)(first >> 5) << 26) | (second >> 6);
    return (double)bits * (1.0 / 9007199254740992.0);
}

// Make sure that at least one word is left.
static inline void hk_mt_refill(hk_mt19937_state *st) {
    if (st->pos == HK_MT_WORDS) {
        hk_mt_twist(st->key);
        st->pos = 0;
    }
}

static inline uint32_t hk_mt_next(hk_mt19937_state *st) {
    hk_mt_refill(st);
    return hk_mt_temper(st->key[st->pos++]);
}

static inline double hk_mt_next_double(hk_mt19937_state *st) {
    const uint32_t first = hk_mt_next(st);
    return hk_mt_words_to_double(first, hk_mt_next(st));
}

// ------------------------------------------------------------ random_sample

#if defined(__aarch64__)
// The two doubles of four state words.
static inline float64x2_t hk_mt_convert_step(const uint32_t *key) {
    uint32x4_t y = vld1q_u32(key);
    y = veorq_u32(y, vshrq_n_u32(y, 11));
    y = veorq_u32(y, vandq_u32(vshlq_n_u32(y, 7), vdupq_n_u32(HK_MT_TEMPER_B)));
    y = veorq_u32(y, vandq_u32(vshlq_n_u32(y, 15), vdupq_n_u32(HK_MT_TEMPER_C)));
    y = veorq_u32(y, vshrq_n_u32(y, 18));
    // Each lane has the first word in its low half. That word's upper 27 bits go
    // to bits 26 to 52, and the second word's upper 26 bits below them.
    const uint64x2_t pair = vreinterpretq_u64_u32(y);
    const uint64x2_t high = vandq_u64(vshlq_n_u64(pair, 21), vdupq_n_u64(0x001ffffffc000000ULL));
    return vcvtq_n_f64_u64(vsriq_n_u64(high, pair, 38), 53);
}
#endif

// Convert `2 * count` state words at `key` to doubles. No twist falls inside.
static HK_RANDOM_TARGET void hk_mt_convert(const uint32_t *key, double *out, size_t count) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= count; i += 8) {
        const float64x2_t d0 = hk_mt_convert_step(key + 2 * i);
        const float64x2_t d1 = hk_mt_convert_step(key + 2 * i + 4);
        const float64x2_t d2 = hk_mt_convert_step(key + 2 * i + 8);
        const float64x2_t d3 = hk_mt_convert_step(key + 2 * i + 12);
        vst1q_f64(out + i, d0);
        vst1q_f64(out + i + 2, d1);
        vst1q_f64(out + i + 4, d2);
        vst1q_f64(out + i + 6, d3);
    }
#elif defined(__x86_64__)
    for (; i + 4 <= count; i += 4) {
        __m256i y = _mm256_loadu_si256((const __m256i *)(key + 2 * i));
        y = _mm256_xor_si256(y, _mm256_srli_epi32(y, 11));
        y = _mm256_xor_si256(y, _mm256_and_si256(_mm256_slli_epi32(y, 7), _mm256_set1_epi32((int)HK_MT_TEMPER_B)));
        y = _mm256_xor_si256(y, _mm256_and_si256(_mm256_slli_epi32(y, 15), _mm256_set1_epi32((int)HK_MT_TEMPER_C)));
        y = _mm256_xor_si256(y, _mm256_srli_epi32(y, 18));
        // The 53-bit integer, but for its bit 52, which is bit 31 of the first
        // word. The low 52 bits become a double in [0.5, 1), and 0.5 is taken
        // away when bit 52 is clear. Both steps are exact.
        const __m256i high = _mm256_and_si256(_mm256_slli_epi64(y, 21), _mm256_set1_epi64x(0x000ffffffc000000LL));
        const __m256i low52 = _mm256_or_si256(high, _mm256_srli_epi64(y, 38));
        const __m256d val = _mm256_castsi256_pd(_mm256_or_si256(low52, _mm256_set1_epi64x(0x3fe0000000000000LL)));
        const __m256d half = _mm256_blendv_pd(_mm256_set1_pd(0.5), _mm256_setzero_pd(),
                                              _mm256_castsi256_pd(_mm256_slli_epi64(y, 32)));
        _mm256_storeu_pd(out + i, _mm256_sub_pd(val, half));
    }
#endif
    for (; i < count; i++) {
        out[i] = hk_mt_words_to_double(hk_mt_temper(key[2 * i]), hk_mt_temper(key[2 * i + 1]));
    }
}

// The loop of `RandomState.random_sample`.
static HK_RANDOM_TARGET void hk_mt_fill_doubles(hk_mt19937_state *st, double *out, size_t n) {
    size_t i = 0;
    while (i < n) {
        hk_mt_refill(st);
        size_t count = (size_t)(HK_MT_WORDS - st->pos) / 2;
        if (count == 0) { // one word before a twist and one after it
            out[i++] = hk_mt_next_double(st);
            continue;
        }
        if (count > n - i) count = n - i;
        hk_mt_convert(st->key + st->pos, out + i, count);
        st->pos += (int)(2 * count);
        i += count;
    }
}

// ------------------------------------------------------------ standard_normal

// Words that one attempt at a pair of normal values uses, and the most attempts
// in one block of state.
#define HK_MT_ATTEMPT_WORDS 4
#define HK_MT_ATTEMPTS (HK_MT_WORDS / HK_MT_ATTEMPT_WORDS)

// `x1 * x1 + x2 * x2` as NumPy's wheels compute it: the ARM64 ones round the
// second product and fuse the first, the x86-64 ones round both.
static inline double hk_mt_radius(double x1, double x2) {
#if defined(__aarch64__)
    return fma(x1, x1, x2 * x2);
#else
    return x1 * x1 + x2 * x2;
#endif
}

// Whether the polar method keeps a point with this squared radius.
static inline bool hk_mt_keeps(double r2) {
    return (r2 < 1.0) & (r2 != 0.0);
}

// Write the pairs `f * x2`, `f * x1` with `f = sqrt(-2 log(r2) / r2)`, in the
// order in which NumPy returns them.
static inline void hk_mt_write_pair(double x1, double x2, double r2, double log_r2, double *out) {
    const double f = sqrt(-2.0 * log_r2 / r2);
    out[0] = f * x2;
    out[1] = f * x1;
}

// One element, NumPy's `legacy_gauss`.
static inline double hk_mt_gauss(hk_mt19937_state *st, hk_gauss *kept) {
    if (kept->has_gauss) {
        const double value = kept->gauss;
        kept->has_gauss = 0;
        kept->gauss = 0.0;
        return value;
    }
    double x1, x2, r2;
    do {
        x1 = 2.0 * hk_mt_next_double(st) - 1.0;
        x2 = 2.0 * hk_mt_next_double(st) - 1.0;
        r2 = hk_mt_radius(x1, x2);
    } while (!hk_mt_keeps(r2));
    double pair[2];
    hk_mt_write_pair(x1, x2, r2, log(r2), pair);
    kept->gauss = pair[1];
    kept->has_gauss = 1;
    return pair[0];
}

// Accepted attempts of one block, and `log(r2)` of each.
typedef struct {
    double x1[HK_MT_ATTEMPTS];
    double x2[HK_MT_ATTEMPTS];
    double r2[HK_MT_ATTEMPTS];
    double log_r2[HK_MT_ATTEMPTS];
} hk_mt_pairs;

// Make up to `most` pairs from `attempts` attempts of four words each at `key`,
// and put them at `out`. Returns the number of attempts used, and the number of
// pairs in `made`. It stops right after the attempt that gives the last pair.
static HK_RANDOM_TARGET size_t hk_mt_block_pairs(const uint32_t *key, size_t attempts, size_t most,
                                                 double *out, size_t *made) {
    double uniform[2 * HK_MT_ATTEMPTS];
    hk_mt_pairs p;
    hk_mt_convert(key, uniform, 2 * attempts);
    // Every attempt is stored, and the next one overwrites it if it was rejected.
    // So there is no branch on the numbers, which would be guessed wrong often.
    size_t count = 0;
    size_t used = 0;
    for (; used < attempts && count < most; used++) {
        const double x1 = 2.0 * uniform[2 * used] - 1.0;
        const double x2 = 2.0 * uniform[2 * used + 1] - 1.0;
        const double r2 = hk_mt_radius(x1, x2);
        p.x1[count] = x1;
        p.x2[count] = x2;
        p.r2[count] = r2;
        count += hk_mt_keeps(r2);
    }
    // The C library's own `log`, as NumPy: no other has its last bit everywhere.
    for (size_t k = 0; k < count; k++) p.log_r2[k] = log(p.r2[k]);
    size_t k = 0;
#if defined(__aarch64__)
    for (; k + 2 <= count; k += 2) {
        const float64x2_t twice = vmulq_n_f64(vld1q_f64(p.log_r2 + k), -2.0);
        const float64x2_t f = vsqrtq_f64(vdivq_f64(twice, vld1q_f64(p.r2 + k)));
        const float64x2x2_t pair = {{vmulq_f64(f, vld1q_f64(p.x2 + k)), vmulq_f64(f, vld1q_f64(p.x1 + k))}};
        vst2q_f64(out + 2 * k, pair);
    }
#elif defined(__x86_64__)
    for (; k + 4 <= count; k += 4) {
        const __m256d twice = _mm256_mul_pd(_mm256_loadu_pd(p.log_r2 + k), _mm256_set1_pd(-2.0));
        const __m256d f = _mm256_sqrt_pd(_mm256_div_pd(twice, _mm256_loadu_pd(p.r2 + k)));
        const __m256d first = _mm256_mul_pd(f, _mm256_loadu_pd(p.x2 + k));
        const __m256d second = _mm256_mul_pd(f, _mm256_loadu_pd(p.x1 + k));
        const __m256d low = _mm256_unpacklo_pd(first, second);  // pairs 0 and 2
        const __m256d high = _mm256_unpackhi_pd(first, second); // pairs 1 and 3
        _mm256_storeu_pd(out + 2 * k, _mm256_permute2f128_pd(low, high, 0x20));
        _mm256_storeu_pd(out + 2 * k + 4, _mm256_permute2f128_pd(low, high, 0x31));
    }
#endif
    for (; k < count; k++) hk_mt_write_pair(p.x1[k], p.x2[k], p.r2[k], p.log_r2[k], out + 2 * k);
    *made = count;
    return used;
}

// The loop of `RandomState.standard_normal`.
static HK_RANDOM_TARGET void hk_mt_fill_normals(hk_mt19937_state *st, hk_gauss *kept, double *out, size_t n) {
    size_t i = 0;
    if (i < n && kept->has_gauss) out[i++] = hk_mt_gauss(st, kept);
    while (n - i >= 2) {
        hk_mt_refill(st);
        size_t attempts = (size_t)(HK_MT_WORDS - st->pos) / HK_MT_ATTEMPT_WORDS;
        if (attempts == 0) { // the attempt straddles a twist
            out[i++] = hk_mt_gauss(st, kept);
            out[i++] = hk_mt_gauss(st, kept);
            continue;
        }
        // 0.79 of the attempts succeed. Near the end, convert only what is
        // likely to be used. If it is too little, the loop comes round again.
        const size_t most = (n - i) / 2;
        const size_t likely = most + most / 2 + 4;
        if (attempts > likely) attempts = likely;
        size_t made;
        st->pos += (int)(HK_MT_ATTEMPT_WORDS * hk_mt_block_pairs(st->key + st->pos, attempts, most, out + i, &made));
        i += 2 * made;
        // NumPy stores the second value of each pair and clears it again, which
        // also clears what `set_state` may have left there.
        if (made > 0) kept->gauss = 0.0;
    }
    if (i < n) out[i] = hk_mt_gauss(st, kept);
}

#endif // HOTKERNELS_MT19937_H
