// Python's modulo of float64 elements by one float64 number, bit for bit
// and flag for flag what NumPy's `remainder` loop gives: `x % c`,
// `np.remainder(x, c)`, `np.mod(x, c)`. See docs/remainder-design.md for the
// proof that the fast path is exact.
//
// NumPy's loop (DOUBLE_remainder in numpy/_core/src/umath/loops.c.src) calls
// npy_remainder for each element (numpy/_core/src/npymath/
// npy_math_internal.h.src, the same from NumPy 2.3 to 2.5): the C library's
// fmod, a division whose quotient it throws away, and a sign fix. About 3.7
// ns per element on the Apple M1 Pro and 11 ns on the Intel Core i5-14600KF.
// The loop here finds fmod with one division, one rounding to an integer and
// one fused multiply-add, two elements per instruction on ARM64 (NEON) and
// four on x86-64 (AVX2 and FMA), and makes NumPy's sign fix with the same
// add. Every element the proof does not cover goes through
// hk_remainder_numpy, a copy of NumPy's code for the platform, which calls
// the same fmod.
//
// This file has no Python in it, so that the loop can be compiled and tested
// on its own. It is included by hook_loop.c on ARM64 and x86-64.
#ifndef HOTKERNELS_REMAINDER_F64_H
#define HOTKERNELS_REMAINDER_F64_H

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Elements of one block of the loop: four NEON registers of two on ARM64,
// four AVX registers of four on x86-64. A block with one element the fast
// path does not cover goes through NumPy's code whole.
#if defined(__x86_64__)
#define HK_REMAINDER_BLOCK 16
#else
#define HK_REMAINDER_BLOCK 8
#endif
// The bits of a double other than its sign.
#define HK_REMAINDER_MAGNITUDE 0x7fffffffffffffffULL
// The fraction bits of a double.
#define HK_REMAINDER_FRACTION 0x000fffffffffffffULL
// Quotients below 2^52 in magnitude take the fast path: below it every
// integer up to the quotient and one past it is a double, and the rounded
// quotient is less than one away from the true one.
#define HK_REMAINDER_QUOTIENT_LIMIT 0x1p52
// The smallest normal double, 2^-1022. A quotient below it in magnitude may
// underflow, and NumPy's code computes it for some elements.
#define HK_REMAINDER_SMALLEST_NORMAL 0x1p-1022
// Divisor magnitudes below 2^972 have a finite product with 2^52, at most
// the largest double, which is the limit on |x|. From 2^972 up every finite
// x has a quotient below 2^1024 / 2^972 = 2^52, and the limit is infinity.
#define HK_REMAINDER_LARGEST_SCALED 0x1p972
// Powers of two below this have a reciprocal that is a normal double.
#define HK_REMAINDER_LARGEST_RECIPROCAL 0x1p1023

// `#pragma STDC FENV_ACCESS ON` for the function it opens. GCC, which builds
// the binding on Linux unless CC names clang, does not implement the pragma
// and warns of it; under its default -ftrapping-math it already neither
// computes a floating-point operation before the test that guards it nor, on
// x86-64, has a discarded quotient to keep (hk_remainder_numpy below).
#if defined(__clang__)
#define HK_REMAINDER_FENV_ACCESS _Pragma("STDC FENV_ACCESS ON")
#else
#define HK_REMAINDER_FENV_ACCESS
#endif

// Keeps the value of a double alive, so that the compiler makes the
// operations that compute it, with the floating-point flags they raise, even
// though nothing reads it.
#if defined(__aarch64__)
#define HK_KEEP_DOUBLE(value) __asm__ volatile("" : : "w"(value))

// NumPy's npy_remainder(a, b) for float64 on ARM64 with clang, which is how
// NumPy's macOS wheels are built: the same operations in the same order, so
// the same result and the same floating-point flags. On that platform a long
// double is a double, so NumPy's test for its float128 work-around
// (IS_ARM64_CLANG && sizeof(double) == sizeof(long double)) holds and a NaN
// operand returns fmod at once. Otherwise npy_divmod runs, whose quotient
// NumPy computes and discards: it raises the overflow and invalid flags for
// 1e300 % 1e-300, and underflow for 1e-310 % 1e10, so it is computed here
// too. `isless` and `isgreater` compare without raising the invalid flag for
// a quiet NaN, as NumPy's do.
//
// FENV_ACCESS keeps the compiler from computing an operation before the test
// that decides whether it is needed, which would raise a flag NumPy's code
// does not, and from dropping the quotient nothing reads. Noinline: the
// pragma's strict semantics would otherwise reach the loop that calls it.
__attribute__((noinline)) static double hk_remainder_numpy(double a, double b) {
    HK_REMAINDER_FENV_ACCESS
    if (b == 0.0 || isnan(a) || isnan(b)) return fmod(a, b);
    double mod = fmod(a, b);
    // a - mod should be very nearly an integer multiple of b.
    double div = (a - mod) / b;
    if (mod != 0.0) {
        if (isless(b, 0.0) != isless(mod, 0.0)) {
            mod += b;
            div -= 1.0;
        }
    } else {
        mod = copysign(0.0, b);
    }
    double floordiv;
    if (div != 0.0) {
        floordiv = floor(div);
        if (isgreater(div - floordiv, 0.5)) floordiv += 1.0;
    } else {
        const double quotient = a / b;
        HK_KEEP_DOUBLE(quotient);
        floordiv = copysign(0.0, quotient);
    }
    HK_KEEP_DOUBLE(floordiv);
    return mod;
}
#else
// NumPy's npy_remainder(a, b) for float64 on x86-64 Linux, as NumPy's wheels
// for it are built, with GCC: the same operations, so the same result and
// the same floating-point flags. There IS_ARM64_CLANG is 0, so only a zero b
// returns fmod at once and a NaN goes through npy_divmod, and the build
// drops the quotient npy_remainder throws away: NumPy 2.5.5 raises no flag
// for 1e300 % 1e-300, whose quotient overflows, nor for 1e-310 % 1e10 under
// np.errstate(under="warn"), whose quotient underflows (Intel Core
// i5-14600KF). What is left is fmod and the sign fix. `isless` compares
// without raising the invalid flag for a quiet NaN, as NumPy's does.
//
// FENV_ACCESS and noinline as on ARM64: the sign fix is made only when the
// test asks for it, since `mod + b` may overflow or be inexact.
__attribute__((noinline)) static double hk_remainder_numpy(double a, double b) {
    HK_REMAINDER_FENV_ACCESS
    if (b == 0.0) return fmod(a, b);
    double mod = fmod(a, b);
    if (mod != 0.0) {
        if (isless(b, 0.0) != isless(mod, 0.0)) mod += b;
    } else {
        mod = copysign(0.0, b);
    }
    return mod;
}
#endif

// What the fast path needs to know about the divisor, worked out once per
// call.
typedef struct {
    // The divisor's magnitude, |c|.
    double divisor;
    // 1 / |c| when |c| is a power of two whose reciprocal is a normal
    // double, so that x * (1 / |c|) is x / |c| exactly; zero otherwise.
    double reciprocal;
    // Bits of the smallest nonzero |x| the fast path takes.
    uint64_t low;
    // Number of magnitudes from `low` up the fast path takes, as bits: |x|
    // is taken when its bits minus `low` are below this, unsigned, or when
    // it is zero.
    uint64_t span;
    // True when c is negative: the elements and the results are negated,
    // and the work is done with |c|.
    bool negative;
    // True when `reciprocal` is used in place of a division.
    bool by_reciprocal;
} hk_remainder_divisor;

// Return the bits of a double.
static inline uint64_t hk_remainder_bits(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof bits);
    return bits;
}

// Work out the fast path's constants for the divisor c, which is finite and
// not zero. Every operation here is exact and raises no flag: |c| * 2^52 is
// at most the largest double, max(|c|, 1) * 2^-1022 is at least the smallest
// normal one, and 1 / |c| is taken only when it is a normal power of two.
// FENV_ACCESS keeps the compiler from computing those before the tests that
// guard them, as it otherwise does: 1 / |c| overflows for a subnormal c.
//
// The fast path takes |x| = 0 and |c| * 2^-1022 <= |x| < |c| * 2^52 (the
// lower bound is raised to 2^-1022 for |c| < 1, which only sends more
// elements to NumPy's code). Between the bounds the quotient |x / c| is at
// least 2^-1022, so it does not underflow, and below 2^52.
__attribute__((noinline)) static hk_remainder_divisor hk_remainder_prepare(double c) {
    HK_REMAINDER_FENV_ACCESS
    hk_remainder_divisor d;
    const double magnitude = fabs(c);
    const double limit = magnitude < HK_REMAINDER_LARGEST_SCALED ? magnitude * HK_REMAINDER_QUOTIENT_LIMIT : INFINITY;
    const double low = (magnitude < 1.0 ? 1.0 : magnitude) * HK_REMAINDER_SMALLEST_NORMAL;
    const uint64_t low_bits = hk_remainder_bits(low), limit_bits = hk_remainder_bits(limit);
    d.divisor = magnitude;
    d.low = low_bits;
    d.span = limit_bits > low_bits ? limit_bits - low_bits : 0;
    d.negative = c < 0.0;
    // A power of two has no fraction bits. Its reciprocal is a normal double
    // for exponents from -1022 to 1022.
    d.by_reciprocal = (hk_remainder_bits(magnitude) & HK_REMAINDER_FRACTION) == 0 &&
                      magnitude >= HK_REMAINDER_SMALLEST_NORMAL && magnitude < HK_REMAINDER_LARGEST_RECIPROCAL;
    d.reciprocal = d.by_reciprocal ? 1.0 / magnitude : 0.0;
    return d;
}

#if defined(__aarch64__)
// ARM64 has one level of the instruction set and needs no attribute.
#define HK_REMAINDER_TARGET

// All ones in each lane whose element the fast path takes: a magnitude of
// zero, or one from `low` up to the limit. Integer instructions only, so a
// NaN raises no flag here; a NaN's or an infinity's bits are above the
// limit's.
static inline uint64x2_t hk_remainder_takes(float64x2_t x, uint64x2_t low, uint64x2_t span) {
    const uint64x2_t magnitude = vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(HK_REMAINDER_MAGNITUDE));
    return vorrq_u64(vcltq_u64(vsubq_u64(magnitude, low), span), vceqzq_u64(magnitude));
}

// Python's x % c for two elements the fast path takes, with |c| in
// `divisor`, for either sign of c. Lanes the fast path does not take are
// replaced by zero first, so that whatever the compiler computes early, no
// flag is raised for an element NumPy's code will handle. For a negative c,
// x % c is -((-x) % |c|), since fmod(-x, |c|) = -fmod(x, c), NumPy's sign fix
// makes the same test, and rounding to nearest is symmetric.
//
// With q the quotient rounded once (by a division, or by a multiplication by
// an exact reciprocal, which gives the same bits), t = trunc(q) is the
// truncated quotient or one more in magnitude, and r = x - t * |c| in one
// fused multiply-add is exact: it is fmod(x, |c|), or fmod(x, |c|) - |c|
// after a quotient one too large. The result is r when r >= 0, and r + |c|
// when r < 0: exact after a quotient one too large, and NumPy's own sign
// fix, rounded once, when fmod was negative. A zero r is +0, never -0, which
// is NumPy's copysign(0, |c|), so the sign bit alone says whether r < 0.
static inline __attribute__((always_inline)) float64x2_t hk_remainder_lanes(
    float64x2_t x, uint64x2_t takes, float64x2_t divisor, float64x2_t reciprocal, bool negative, bool by_reciprocal) {
    float64x2_t safe = vbslq_f64(takes, x, vdupq_n_f64(0.0));
    if (negative) safe = vnegq_f64(safe);
    const float64x2_t q = by_reciprocal ? vmulq_f64(safe, reciprocal) : vdivq_f64(safe, divisor);
    const float64x2_t t = vrndq_f64(q);
    const float64x2_t r = vfmsq_f64(safe, t, divisor);
    const uint64x2_t below = vcltzq_s64(vreinterpretq_s64_f64(r));
    // |c| is added only where r < 0, and zero elsewhere: r + |c| for r >= 0
    // overflows when |c| is near the largest double, a flag NumPy's code
    // does not raise. r + 0 is r, and +0 + 0 is +0.
    const float64x2_t result = vaddq_f64(r, vreinterpretq_f64_u64(vandq_u64(below, vreinterpretq_u64_f64(divisor))));
    return negative ? vnegq_f64(result) : result;
}

// out[i] = x[i] % c for i < n, by blocks of HK_REMAINDER_BLOCK. `negative`
// and `by_reciprocal` are d's, constants at each call so that the compiler
// makes a loop for each. `out` is `x` or shares no byte with it: each block
// is read whole before it is written.
static inline __attribute__((always_inline)) void hk_remainder_run(const double *x, double *out, size_t n, double c,
                                                                   const hk_remainder_divisor *d, bool negative,
                                                                   bool by_reciprocal) {
    const float64x2_t divisor = vdupq_n_f64(d->divisor), reciprocal = vdupq_n_f64(d->reciprocal);
    const uint64x2_t low = vdupq_n_u64(d->low), span = vdupq_n_u64(d->span);
    size_t i = 0;
    for (; i + HK_REMAINDER_BLOCK <= n; i += HK_REMAINDER_BLOCK) {
        const float64x2_t x0 = vld1q_f64(x + i), x1 = vld1q_f64(x + i + 2);
        const float64x2_t x2 = vld1q_f64(x + i + 4), x3 = vld1q_f64(x + i + 6);
        const uint64x2_t t0 = hk_remainder_takes(x0, low, span), t1 = hk_remainder_takes(x1, low, span);
        const uint64x2_t t2 = hk_remainder_takes(x2, low, span), t3 = hk_remainder_takes(x3, low, span);
        // Each lane is all ones or zero; the smallest 32-bit word is zero
        // when any lane is.
        if (vminvq_u32(vreinterpretq_u32_u64(vandq_u64(vandq_u64(t0, t1), vandq_u64(t2, t3)))) == 0) {
            for (size_t j = i; j < i + HK_REMAINDER_BLOCK; j++) out[j] = hk_remainder_numpy(x[j], c);
            continue;
        }
        vst1q_f64(out + i, hk_remainder_lanes(x0, t0, divisor, reciprocal, negative, by_reciprocal));
        vst1q_f64(out + i + 2, hk_remainder_lanes(x1, t1, divisor, reciprocal, negative, by_reciprocal));
        vst1q_f64(out + i + 4, hk_remainder_lanes(x2, t2, divisor, reciprocal, negative, by_reciprocal));
        vst1q_f64(out + i + 6, hk_remainder_lanes(x3, t3, divisor, reciprocal, negative, by_reciprocal));
    }
    for (; i < n; i++) {
        const float64x2_t v = vdupq_n_f64(x[i]);
        const uint64x2_t takes = hk_remainder_takes(v, low, span);
        out[i] = vgetq_lane_u64(takes, 0) == 0
                     ? hk_remainder_numpy(x[i], c)
                     : vgetq_lane_f64(hk_remainder_lanes(v, takes, divisor, reciprocal, negative, by_reciprocal), 0);
    }
}

#elif defined(__x86_64__)
// The loop on x86-64 uses AVX2 and FMA, both of the x86-64-v3 level that
// install() requires (binding.h, HK_TARGET_KERNEL_LEVEL), while the rest of
// the binding is compiled for any x86-64. Every function below carries the
// attribute, and hk_remainder_f64 is not inlined into its caller.
#define HK_REMAINDER_TARGET __attribute__((target("avx2,fma")))
// The sign bit of a 64-bit lane: x ^ HK_REMAINDER_SIGN compared as signed is
// x compared as unsigned, which AVX2 has no instruction for.
#define HK_REMAINDER_SIGN 0x8000000000000000ULL

// All ones in each lane whose element the fast path takes: a magnitude of
// zero, or one from `low` up to the limit. `span_signed` is the span with its
// sign bit flipped, so that the signed compare is the unsigned test of the
// ARM64 loop: bits minus `low` below `span`. Integer instructions only, so a
// NaN raises no flag here; a NaN's or an infinity's bits are above the
// limit's.
static inline HK_REMAINDER_TARGET __m256i hk_remainder_takes(__m256d x, __m256i low, __m256i span_signed) {
    const __m256i magnitude =
        _mm256_and_si256(_mm256_castpd_si256(x), _mm256_set1_epi64x((long long)HK_REMAINDER_MAGNITUDE));
    const __m256i offset =
        _mm256_xor_si256(_mm256_sub_epi64(magnitude, low), _mm256_set1_epi64x((long long)HK_REMAINDER_SIGN));
    return _mm256_or_si256(_mm256_cmpgt_epi64(span_signed, offset),
                           _mm256_cmpeq_epi64(magnitude, _mm256_setzero_si256()));
}

// Python's x % c for four elements the fast path takes, with |c| in
// `divisor`, for either sign of c: the ARM64 loop's steps, with the same
// proof (the ARM64 hk_remainder_lanes, docs/remainder-design.md). Lanes
// the fast path does not take are replaced by zero first. A negation is a
// flip of the sign bit, as ARM64's fneg. The rounding to an integer is
// toward zero with the precision exception suppressed, as ARM64's frintz;
// _mm256_fnmadd_pd is x - t * |c| rounded once. The sign bit of r chooses
// between |c| and +0 to add (vblendvpd reads only the sign bit), so r >= 0
// gets +0, which leaves it as it is and cannot overflow.
static inline __attribute__((always_inline)) HK_REMAINDER_TARGET __m256d hk_remainder_lanes(
    __m256d x, __m256i takes, __m256d divisor, __m256d reciprocal, bool negative, bool by_reciprocal) {
    const __m256d sign = _mm256_set1_pd(-0.0);
    __m256d safe = _mm256_and_pd(x, _mm256_castsi256_pd(takes));
    if (negative) safe = _mm256_xor_pd(safe, sign);
    const __m256d q = by_reciprocal ? _mm256_mul_pd(safe, reciprocal) : _mm256_div_pd(safe, divisor);
    const __m256d t = _mm256_round_pd(q, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_fnmadd_pd(t, divisor, safe);
    const __m256d result = _mm256_add_pd(r, _mm256_blendv_pd(_mm256_setzero_pd(), divisor, r));
    return negative ? _mm256_xor_pd(result, sign) : result;
}

// out[i] = x[i] % c for i < n, by blocks of HK_REMAINDER_BLOCK, as the ARM64
// loop above. `negative` and `by_reciprocal` are d's, constants at each call
// so that the compiler makes a loop for each. `out` is `x` or shares no byte
// with it: each block is read whole before it is written.
static inline __attribute__((always_inline)) HK_REMAINDER_TARGET void hk_remainder_run(
    const double *x, double *out, size_t n, double c, const hk_remainder_divisor *d, bool negative,
    bool by_reciprocal) {
    const __m256d divisor = _mm256_set1_pd(d->divisor), reciprocal = _mm256_set1_pd(d->reciprocal);
    const __m256i low = _mm256_set1_epi64x((long long)d->low);
    const __m256i span_signed = _mm256_set1_epi64x((long long)(d->span ^ HK_REMAINDER_SIGN));
    size_t i = 0;
    for (; i + HK_REMAINDER_BLOCK <= n; i += HK_REMAINDER_BLOCK) {
        const __m256d x0 = _mm256_loadu_pd(x + i), x1 = _mm256_loadu_pd(x + i + 4);
        const __m256d x2 = _mm256_loadu_pd(x + i + 8), x3 = _mm256_loadu_pd(x + i + 12);
        const __m256i t0 = hk_remainder_takes(x0, low, span_signed), t1 = hk_remainder_takes(x1, low, span_signed);
        const __m256i t2 = hk_remainder_takes(x2, low, span_signed), t3 = hk_remainder_takes(x3, low, span_signed);
        // Each lane is all ones or zero; the four sign bits are all set only
        // when every lane of every register is taken.
        const __m256i all = _mm256_and_si256(_mm256_and_si256(t0, t1), _mm256_and_si256(t2, t3));
        if (_mm256_movemask_pd(_mm256_castsi256_pd(all)) != 0xf) {
            for (size_t j = i; j < i + HK_REMAINDER_BLOCK; j++) out[j] = hk_remainder_numpy(x[j], c);
            continue;
        }
        _mm256_storeu_pd(out + i, hk_remainder_lanes(x0, t0, divisor, reciprocal, negative, by_reciprocal));
        _mm256_storeu_pd(out + i + 4, hk_remainder_lanes(x1, t1, divisor, reciprocal, negative, by_reciprocal));
        _mm256_storeu_pd(out + i + 8, hk_remainder_lanes(x2, t2, divisor, reciprocal, negative, by_reciprocal));
        _mm256_storeu_pd(out + i + 12, hk_remainder_lanes(x3, t3, divisor, reciprocal, negative, by_reciprocal));
    }
    for (; i < n; i++) {
        const __m256d v = _mm256_set1_pd(x[i]);
        const __m256i takes = hk_remainder_takes(v, low, span_signed);
        out[i] = _mm256_movemask_pd(_mm256_castsi256_pd(takes)) == 0
                     ? hk_remainder_numpy(x[i], c)
                     : _mm256_cvtsd_f64(hk_remainder_lanes(v, takes, divisor, reciprocal, negative, by_reciprocal));
    }
}
#endif

#ifndef HK_FTZ_ENABLED_DEFINED
#define HK_FTZ_ENABLED_DEFINED
// Standalone definition matching binding.h when remainder_f64.h is compiled
// without binding.h.
static inline bool hk_ftz_enabled(void) {
#if defined(__x86_64__)
    return __builtin_expect((_mm_getcsr() & 0x8040u) != 0, 0);
#elif defined(__aarch64__)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return __builtin_expect((fpcr & (1ULL << 24)) != 0, 0);
#else
    return false;
#endif
}
#endif

// out[i] = x[i] % c for i < n, as NumPy's float64 remainder loop computes it,
// with the same floating-point flags. c is finite and not zero; `out` is `x`
// or shares no byte with it. Under FTZ/DAZ the fast path's bit-level range
// tests and FMA arithmetic diverge from NumPy on subnormal inputs, divisors
// and remainders, so every element goes through hk_remainder_numpy.
static HK_REMAINDER_TARGET void hk_remainder_f64(const double *x, double *out, size_t n, double c) {
    if (hk_ftz_enabled()) {
        for (size_t i = 0; i < n; i++) out[i] = hk_remainder_numpy(x[i], c);
        return;
    }
    const hk_remainder_divisor d = hk_remainder_prepare(c);
    if (d.negative) {
        if (d.by_reciprocal) hk_remainder_run(x, out, n, c, &d, true, true);
        else hk_remainder_run(x, out, n, c, &d, true, false);
    } else {
        if (d.by_reciprocal) hk_remainder_run(x, out, n, c, &d, false, true);
        else hk_remainder_run(x, out, n, c, &d, false, false);
    }
}

#endif
