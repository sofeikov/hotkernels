// Random hooks: the vectorcall pointers inside Generator.standard_normal,
// Generator.normal, and Generator.random.
//
// `numpy.random.Generator` is a Cython extension type whose methods are
// `cython_function_or_method` objects. Like NumPy's built-in functions,
// CPython calls such an object through a vectorcall pointer stored at
// `Py_TYPE(obj)->tp_vectorcall_offset`. Replacing that pointer intercepts every
// call spelling, including bound methods captured before `install()` and
// unbound `Generator.<method>(rng, ...)`, while leaving the object unchanged.
//
// When called on an exact `Generator` backed by an exact `PCG64` BitGenerator
// for at least `STANDARD_NORMAL_MIN_N` / `NORMAL_MIN_N` / `RANDOM_MIN_N`
// elements, each wrapper acquires `bit_generator.lock`, releases the GIL, and
// runs a fused 4-way jump-ahead PCG64 loop that matches NumPy's exact bit
// stream and post-call PCG64 state (including `-0.0`, `has_uint32`/`uinteger`
// cache state, FMA/SSE2 rounding parity, and NumPy's frozen bit-17 tail sign
// contract). Every other call passes through to the original pointer.
//
// See docs/random-design.md.
#include "binding.h"
#include "ziggurat_tables.h"

#include <numpy/random/bitgen.h>

#if defined(__x86_64__)
#include <immintrin.h>
#define HK_RANDOM_TARGET __attribute__((target("avx2,bmi2")))
#else
#define HK_RANDOM_TARGET
#endif

// Fewest output elements for which each `Generator` method takes its fused
// 4-way PCG64 path (docs/random-design.md).
#define STANDARD_NORMAL_MIN_N 256
#define NORMAL_MIN_N 256
#define RANDOM_MIN_N 256

// Parameter indices for Generator.standard_normal and Generator.random:
// (size=None, dtype=float64, out=None).
enum { SN_SIZE, SN_DTYPE, SN_OUT, SN_PARAM_COUNT };
static const char *const SN_PARAMS[SN_PARAM_COUNT] = {"size", "dtype", "out"};

// Parameter indices for Generator.normal(loc=0.0, scale=1.0, size=None).
enum { NORM_LOC, NORM_SCALE, NORM_SIZE, NORM_PARAM_COUNT };
static const char *const NORM_PARAMS[NORM_PARAM_COUNT] = {"loc", "scale", "size"};

// Hook table indices for the three Generator methods.
enum {
    HK_RAND_SLOT_STANDARD_NORMAL = 0,
    HK_RAND_SLOT_NORMAL = 1,
    HK_RAND_SLOT_RANDOM = 2,
    HK_RAND_SLOT_COUNT = 3,
};

// The 128-bit integer type used by PCG64 on 64-bit ARM64 and x86-64.
__extension__ typedef unsigned __int128 hk_u128;

// NumPy's PCG64 internal state structs (verified at prepare() time against a
// live PCG64 instance's Python `.state` dict and output functions).
typedef struct {
    hk_u128 state;
    hk_u128 inc;
} hk_pcg128_state;

typedef struct {
    hk_pcg128_state *pcg_state;
    int has_uint32;
    uint32_t uinteger;
} hk_pcg64_state;

// One patched Generator method vectorcall slot.
typedef struct {
    const char *method_name;
    vectorcallfunc wrapper;
    PyObject *target_fn;
    Py_ssize_t vcall_offset;
    vectorcallfunc orig_vcall;
} hk_random_slot;

// Retained references to a verified PCG64 BitGenerator and its lock.
typedef struct {
    PyObject *bg;
    PyObject *cap;
    PyObject *lock;
    hk_pcg64_state *state;
} hk_pcg64_ctx;

// PCG64 LCG multiplier (Melissa O'Neill, 2014).
static const hk_u128 HK_PCG_MULT = (((hk_u128)0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
// 4-step jump-ahead multiplier A_4 = M^4 mod 2^128.
static const hk_u128 HK_PCG_A4 = (((hk_u128)0xf4dd417327db7a9bULL) << 64) | 0xd194dfbe42d45771ULL;
// 4-step jump-ahead increment factor sum_{j=0}^{3} M^j mod 2^128.
static const hk_u128 HK_PCG_MINC4 = (((hk_u128)0x610e11a14b07e063ULL) << 64) | 0x817fa187adefba1cULL;

// Cached Python objects and expected BitGenerator function pointers, populated
// once in prepare_random().
static bool random_prepared;
static PyTypeObject *generator_type;
static PyTypeObject *pcg64_type;
static PyObject *float64_type;
static PyObject *float64_descr;
static PyObject *float32_type;
static PyObject *float32_descr;
static PyObject *str_bit_generator;
static PyObject *str_capsule;
static PyObject *str_lock;
static PyObject *str_acquire;
static PyObject *str_release;
static uint64_t (*expected_next64)(void *);
static uint32_t (*expected_next32)(void *);
static double (*expected_next_double)(void *);

static PyObject *call_standard_normal(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);
static PyObject *call_normal(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);
static PyObject *call_random(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);

static hk_random_slot random_slots[HK_RAND_SLOT_COUNT] = {
    {"standard_normal", call_standard_normal, NULL, 0, NULL},
    {"normal", call_normal, NULL, 0, NULL},
    {"random", call_random, NULL, 0, NULL},
};

// ------------------------------------------------------------ PCG64 helpers

// Pack high and low 64-bit limbs into a 128-bit unsigned integer.
static inline hk_u128 hk_make_u128(uint64_t hi, uint64_t lo) {
    return (((hk_u128)hi) << 64) | (hk_u128)lo;
}

// Multiply two 128-bit integers mod 2^128 using 64x64->128 primitives so the
// compiler never emits a `__multi3` library call.
static inline hk_u128 hk_mul128(hk_u128 a, hk_u128 b) {
    const uint64_t a_lo = (uint64_t)a;
    const uint64_t a_hi = (uint64_t)(a >> 64);
    const uint64_t b_lo = (uint64_t)b;
    const uint64_t b_hi = (uint64_t)(b >> 64);
    const hk_u128 p0 = (hk_u128)a_lo * (hk_u128)b_lo;
    const uint64_t hi = (uint64_t)(p0 >> 64) + a_lo * b_hi + a_hi * b_lo;
    return hk_make_u128(hi, (uint64_t)p0);
}

// PCG64 XSL-RR-128-64 output permutation.
static inline uint64_t hk_pcg_output(hk_u128 s) {
    const uint64_t x = (uint64_t)(s >> 64) ^ (uint64_t)s;
    const unsigned int rot = (unsigned int)(s >> 122);
    return (x >> rot) | (x << ((-rot) & 63U));
}

// Advance one PCG64 step and return the output word.
static inline uint64_t hk_pcg_next_u64(hk_u128 *s, hk_u128 inc) {
    const hk_u128 ns = hk_mul128(*s, HK_PCG_MULT) + inc;
    *s = ns;
    return hk_pcg_output(ns);
}

// Draw one uint32 from PCG64, matching NumPy's `next_uint32` cache protocol.
// When returning the cached high half, `u32_cache` is intentionally left
// unchanged because NumPy exposes it in `.state` even when `has_uint32 == 0`.
static inline uint32_t hk_pcg_next_u32(hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache) {
    if (*has_u32) {
        *has_u32 = 0;
        return *u32_cache;
    }
    const uint64_t w = hk_pcg_next_u64(s, inc);
    *has_u32 = 1;
    *u32_cache = (uint32_t)(w >> 32);
    return (uint32_t)(w & 0xffffffffULL);
}

// Convert a PCG64 uint64 to a uniform double in [0, 1), matching NumPy.
static inline double hk_u64_to_double(uint64_t u) {
    return (double)(u >> 11) * (1.0 / 9007199254740992.0);
}

// Convert a PCG64 uint32 to a uniform float in [0, 1), matching NumPy.
static inline float hk_u32_to_float(uint32_t u) {
    return (float)(u >> 8) * (1.0f / 16777216.0f);
}

// Reinterpret raw IEEE-754 bits as a double.
static inline double hk_bits_to_double(uint64_t b) {
    double d;
    memcpy(&d, &b, sizeof(d));
    return d;
}

// Reinterpret a double as raw IEEE-754 bits.
static inline uint64_t hk_double_to_bits(double d) {
    uint64_t b;
    memcpy(&b, &d, sizeof(b));
    return b;
}

// Reinterpret raw IEEE-754 bits as a float.
static inline float hk_bits_to_float(uint32_t b) {
    float f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

// Reinterpret a float as raw IEEE-754 bits.
static inline uint32_t hk_float_to_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, sizeof(b));
    return b;
}

// Wedge acceptance y-coordinate, matching NumPy's FMA contraction per arch:
// ARM64 wheels emit `fmadd`/`fmadd s`, x86-64 SSE2 wheels emit unfused mul+add.
static inline double hk_wedge_y(double df, double u, double f0) {
#if defined(__aarch64__)
    return fma(df, u, f0);
#else
    return df * u + f0;
#endif
}

static inline float hk_wedge_y_f(float df, float u, float f0) {
#if defined(__aarch64__)
    return fmaf(df, u, f0);
#else
    return df * u + f0;
#endif
}

// Affine transform for Generator.normal(loc, scale), matching NumPy's
// `_random_normal` FMA contraction per arch. Always evaluated (even when
// loc == 0.0 && scale == 1.0) because `0.0 + 1.0 * (-0.0)` produces `+0.0`.
static inline double hk_normal_affine(double scale, double z, double loc) {
#if defined(__aarch64__)
    return fma(scale, z, loc);
#else
    return loc + scale * z;
#endif
}

// ------------------------------------------------------------ random (f64)

// 4-way in-register jump-ahead PCG64 uniform [0, 1) float64 fill.
static HK_RANDOM_TARGET void random_pcg64_f64(hk_pcg128_state *pcg, double *out, size_t n) {
    hk_u128 s = pcg->state;
    const hk_u128 inc = pcg->inc;
    const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
    size_t out_i = 0;

    if (out_i + 4 <= n) {
        hk_u128 s0 = hk_mul128(s, HK_PCG_MULT) + inc;
        hk_u128 s1 = hk_mul128(s0, HK_PCG_MULT) + inc;
        hk_u128 s2 = hk_mul128(s1, HK_PCG_MULT) + inc;
        hk_u128 s3 = hk_mul128(s2, HK_PCG_MULT) + inc;

        for (;;) {
            const uint64_t u0 = hk_pcg_output(s0);
            const uint64_t u1 = hk_pcg_output(s1);
            const uint64_t u2 = hk_pcg_output(s2);
            const uint64_t u3 = hk_pcg_output(s3);

#if defined(__aarch64__)
            const float64x2_t inv53 = vdupq_n_f64(1.0 / 9007199254740992.0);
            const uint64x2_t u01 = {u0, u1};
            const uint64x2_t u23 = {u2, u3};
            const float64x2_t r01 = vmulq_f64(vcvtq_f64_u64(vshrq_n_u64(u01, 11)), inv53);
            const float64x2_t r23 = vmulq_f64(vcvtq_f64_u64(vshrq_n_u64(u23, 11)), inv53);
            vst1q_f64(&out[out_i], r01);
            vst1q_f64(&out[out_i + 2], r23);
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)u3, (long long)u2, (long long)u1, (long long)u0);
            // Bit 52 of (u >> 11) is bit 63 of u. Map the low 52 bits into
            // [0.5, 1.0) and subtract 0.5 when bit 63 is clear (exact by
            // Sterbenz's lemma for all 2^53 inputs).
            const __m256i q_lo = _mm256_and_si256(_mm256_srli_epi64(u, 11), _mm256_set1_epi64x(0x000fffffffffffffLL));
            const __m256d val = _mm256_castsi256_pd(_mm256_or_si256(q_lo, _mm256_set1_epi64x(0x3fe0000000000000LL)));
            const __m256d sub = _mm256_blendv_pd(_mm256_set1_pd(0.5), _mm256_setzero_pd(), _mm256_castsi256_pd(u));
            _mm256_storeu_pd(&out[out_i], _mm256_sub_pd(val, sub));
#else
            out[out_i] = hk_u64_to_double(u0);
            out[out_i + 1] = hk_u64_to_double(u1);
            out[out_i + 2] = hk_u64_to_double(u2);
            out[out_i + 3] = hk_u64_to_double(u3);
#endif
            out_i += 4;
            s = s3;
            if (out_i + 4 > n) break;
            s0 = hk_mul128(s0, HK_PCG_A4) + c4;
            s1 = hk_mul128(s1, HK_PCG_A4) + c4;
            s2 = hk_mul128(s2, HK_PCG_A4) + c4;
            s3 = hk_mul128(s3, HK_PCG_A4) + c4;
        }
    }

    while (out_i < n) {
        out[out_i++] = hk_u64_to_double(hk_pcg_next_u64(&s, inc));
    }
    pcg->state = s;
}

// ------------------------------------------------ standard_normal / normal (f64)

// Exact scalar Ziggurat slow path (wedge and tail rejections, ~1.1% of draws).
static double hk_ziggurat_slow(uint64_t u, double x, hk_u128 *s, hk_u128 inc) {
    for (;;) {
        const uint64_t idx = u & 0xffULL;
        const uint64_t sign_bit = (u & 0x100ULL) << 55;
        if (idx == 0) {
            // NumPy's frozen NEP 19 tail path tests bit 17 (0x20000), not bit 8.
            const uint64_t tail_sign = (u & 0x20000ULL) << 46;
            for (;;) {
                const double u1 = hk_u64_to_double(hk_pcg_next_u64(s, inc));
                const double xx = HK_ZIG_INV_R * log1p(-u1);
                const double u2 = hk_u64_to_double(hk_pcg_next_u64(s, inc));
                const double yy = -log1p(-u2);
                if (yy + yy > xx * xx) {
                    const double r = HK_ZIG_R + xx;
                    return hk_bits_to_double(hk_double_to_bits(r) | tail_sign);
                }
            }
        }
        const double f0 = hk_zig_fi[idx];
        const double df = hk_zig_fi[idx - 1] - f0;
        const double uu = hk_u64_to_double(hk_pcg_next_u64(s, inc));
        if (hk_wedge_y(df, uu, f0) < exp(-0.5 * x * x)) {
            return hk_bits_to_double(hk_double_to_bits(x) | sign_bit);
        }
        u = hk_pcg_next_u64(s, inc);
        const uint64_t rabs = (u >> 9) & 0x000fffffffffffffULL;
        x = (double)rabs * hk_zig_wi[u & 0xffULL];
        if (rabs < hk_zig_ki[u & 0xffULL]) {
            const uint64_t sb = (u & 0x100ULL) << 55;
            return hk_bits_to_double(hk_double_to_bits(x) | sb);
        }
    }
}

// Scalar loop for tail elements (at most 3 after a vector loop or rejection).
static void hk_ziggurat_scalar_tail(hk_u128 *s, hk_u128 inc, double *out, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const uint64_t u = hk_pcg_next_u64(s, inc);
        const uint64_t idx = u & 0xffULL;
        const uint64_t rabs = (u >> 9) & 0x000fffffffffffffULL;
        const double x = (double)rabs * hk_zig_wi[idx];
        if (rabs < hk_zig_ki[idx]) {
            const uint64_t sb = (u & 0x100ULL) << 55;
            out[i] = hk_bits_to_double(hk_double_to_bits(x) | sb);
        } else {
            out[i] = hk_ziggurat_slow(u, x, s, inc);
        }
    }
}

// Scalar tail loop for Generator.normal(loc, scale).
static void hk_ziggurat_scalar_tail_affine(hk_u128 *s, hk_u128 inc, double *out, size_t count,
                                           double loc, double scale) {
    for (size_t i = 0; i < count; i++) {
        const uint64_t u = hk_pcg_next_u64(s, inc);
        const uint64_t idx = u & 0xffULL;
        const uint64_t rabs = (u >> 9) & 0x000fffffffffffffULL;
        const double x = (double)rabs * hk_zig_wi[idx];
        double z;
        if (rabs < hk_zig_ki[idx]) {
            const uint64_t sb = (u & 0x100ULL) << 55;
            z = hk_bits_to_double(hk_double_to_bits(x) | sb);
        } else {
            z = hk_ziggurat_slow(u, x, s, inc);
        }
        out[i] = hk_normal_affine(scale, z, loc);
    }
}

// Fused 4-way in-register jump-ahead PCG64 + SIMD Ziggurat fill.
// Produces the exact same float64 bit pattern (including `-0.0`) and exact
// post-call PCG64 state as NumPy's `random_standard_normal_fill`.
static HK_RANDOM_TARGET void standard_normal_pcg64_f64(hk_pcg128_state *pcg, double *out, size_t n) {
    hk_u128 s = pcg->state;
    const hk_u128 inc = pcg->inc;
    const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
    size_t out_i = 0;

    while (out_i + 4 <= n) {
        hk_u128 s0 = hk_mul128(s, HK_PCG_MULT) + inc;
        hk_u128 s1 = hk_mul128(s0, HK_PCG_MULT) + inc;
        hk_u128 s2 = hk_mul128(s1, HK_PCG_MULT) + inc;
        hk_u128 s3 = hk_mul128(s2, HK_PCG_MULT) + inc;

        for (;;) {
            const uint64_t u0 = hk_pcg_output(s0);
            const uint64_t u1 = hk_pcg_output(s1);
            const uint64_t u2 = hk_pcg_output(s2);
            const uint64_t u3 = hk_pcg_output(s3);

#if defined(__aarch64__)
            const uint64_t i0 = u0 & 0xffULL;
            const uint64_t i1 = u1 & 0xffULL;
            const uint64_t i2 = u2 & 0xffULL;
            const uint64_t i3 = u3 & 0xffULL;
            const uint64x2_t u01 = {u0, u1};
            const uint64x2_t u23 = {u2, u3};
            const uint64x2_t mask_rabs = vdupq_n_u64(0x000fffffffffffffULL);
            const uint64x2_t r01 = vandq_u64(vshrq_n_u64(u01, 9), mask_rabs);
            const uint64x2_t r23 = vandq_u64(vshrq_n_u64(u23, 9), mask_rabs);
            const uint64x2_t k01 = vcombine_u64(vld1_u64(&hk_zig_ki[i0]), vld1_u64(&hk_zig_ki[i1]));
            const uint64x2_t k23 = vcombine_u64(vld1_u64(&hk_zig_ki[i2]), vld1_u64(&hk_zig_ki[i3]));
            const uint64x2_t pall = vandq_u64(vcltq_u64(r01, k01), vcltq_u64(r23, k23));
            if (__builtin_expect((vgetq_lane_u64(pall, 0) & vgetq_lane_u64(pall, 1)) != 0, 1)) {
                const float64x2_t w01 = vcombine_f64(vld1_f64(&hk_zig_wi[i0]), vld1_f64(&hk_zig_wi[i1]));
                const float64x2_t w23 = vcombine_f64(vld1_f64(&hk_zig_wi[i2]), vld1_f64(&hk_zig_wi[i3]));
                const uint64x2_t mask_sign = vdupq_n_u64(0x100ULL);
                const uint64x2_t sb01 = vshlq_n_u64(vandq_u64(u01, mask_sign), 55);
                const uint64x2_t sb23 = vshlq_n_u64(vandq_u64(u23, mask_sign), 55);
                const float64x2_t x01 = vmulq_f64(vcvtq_f64_u64(r01), w01);
                const float64x2_t x23 = vmulq_f64(vcvtq_f64_u64(r23), w23);
                vst1q_u64((uint64_t *)&out[out_i], veorq_u64(vreinterpretq_u64_f64(x01), sb01));
                vst1q_u64((uint64_t *)&out[out_i + 2], veorq_u64(vreinterpretq_u64_f64(x23), sb23));
                out_i += 4;
                s = s3;
                if (out_i + 4 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)u3, (long long)u2, (long long)u1, (long long)u0);
            const __m256i mask_rabs = _mm256_set1_epi64x(0x000fffffffffffffLL);
            const __m256i rabs = _mm256_and_si256(_mm256_srli_epi64(u, 9), mask_rabs);
            const __m256i ki = _mm256_set_epi64x(
                (long long)hk_zig_ki[u3 & 0xffULL], (long long)hk_zig_ki[u2 & 0xffULL],
                (long long)hk_zig_ki[u1 & 0xffULL], (long long)hk_zig_ki[u0 & 0xffULL]
            );
            // Both ki and rabs are strictly below 2^52, so signed 64-bit compare is exact.
            const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(ki, rabs)));
            if (__builtin_expect(mask == 0xF, 1)) {
                const __m256d wi = _mm256_set_pd(
                    hk_zig_wi[u3 & 0xffULL], hk_zig_wi[u2 & 0xffULL],
                    hk_zig_wi[u1 & 0xffULL], hk_zig_wi[u0 & 0xffULL]
                );
                // Exact uint64 -> double conversion for 52-bit non-negative integers.
                const __m256i two52_i = _mm256_set1_epi64x(0x4330000000000000LL);
                const __m256d two52_d = _mm256_set1_pd(4503599627370496.0);
                const __m256i sb = _mm256_slli_epi64(_mm256_and_si256(u, _mm256_set1_epi64x(0x100LL)), 55);
                const __m256d rf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(rabs, two52_i)), two52_d);
                const __m256d x = _mm256_xor_pd(_mm256_mul_pd(rf, wi), _mm256_castsi256_pd(sb));
                _mm256_storeu_pd(&out[out_i], x);
                out_i += 4;
                s = s3;
                if (out_i + 4 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#endif

            const uint64_t us[4] = {u0, u1, u2, u3};
            const hk_u128 ss[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 4; k++) {
                const uint64_t uk = us[k];
                const uint64_t ik = uk & 0xffULL;
                const uint64_t rk = (uk >> 9) & 0x000fffffffffffffULL;
                const double xk = (double)rk * hk_zig_wi[ik];
                if (rk < hk_zig_ki[ik]) {
                    const uint64_t sbit = (uk & 0x100ULL) << 55;
                    out[out_i++] = hk_bits_to_double(hk_double_to_bits(xk) | sbit);
                } else {
                    s = ss[k];
                    out[out_i++] = hk_ziggurat_slow(uk, xk, &s, inc);
                    break;
                }
            }
            break;
        }
    }

    if (out_i < n) {
        hk_ziggurat_scalar_tail(&s, inc, out + out_i, n - out_i);
    }
    pcg->state = s;
}

// Fused 4-way jump-ahead PCG64 + SIMD Ziggurat + affine `loc + scale * z` fill.
// Matches NumPy's `Generator.normal` (finite `loc`, finite non-negative `scale`
// with `+0.0` sign bit) bit for bit on both ARM64 (`fma`) and x86-64 (SSE2).
static HK_RANDOM_TARGET void normal_pcg64_f64(hk_pcg128_state *pcg, double *out, size_t n,
                                              double loc, double scale) {
    hk_u128 s = pcg->state;
    const hk_u128 inc = pcg->inc;
    const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
    size_t out_i = 0;

#if defined(__aarch64__)
    const float64x2_t vloc = vdupq_n_f64(loc);
    const float64x2_t vscale = vdupq_n_f64(scale);
#elif defined(__x86_64__)
    const __m256d vloc = _mm256_set1_pd(loc);
    const __m256d vscale = _mm256_set1_pd(scale);
#endif

    while (out_i + 4 <= n) {
        hk_u128 s0 = hk_mul128(s, HK_PCG_MULT) + inc;
        hk_u128 s1 = hk_mul128(s0, HK_PCG_MULT) + inc;
        hk_u128 s2 = hk_mul128(s1, HK_PCG_MULT) + inc;
        hk_u128 s3 = hk_mul128(s2, HK_PCG_MULT) + inc;

        for (;;) {
            const uint64_t u0 = hk_pcg_output(s0);
            const uint64_t u1 = hk_pcg_output(s1);
            const uint64_t u2 = hk_pcg_output(s2);
            const uint64_t u3 = hk_pcg_output(s3);

#if defined(__aarch64__)
            const uint64_t i0 = u0 & 0xffULL;
            const uint64_t i1 = u1 & 0xffULL;
            const uint64_t i2 = u2 & 0xffULL;
            const uint64_t i3 = u3 & 0xffULL;
            const uint64x2_t u01 = {u0, u1};
            const uint64x2_t u23 = {u2, u3};
            const uint64x2_t mask_rabs = vdupq_n_u64(0x000fffffffffffffULL);
            const uint64x2_t r01 = vandq_u64(vshrq_n_u64(u01, 9), mask_rabs);
            const uint64x2_t r23 = vandq_u64(vshrq_n_u64(u23, 9), mask_rabs);
            const uint64x2_t k01 = vcombine_u64(vld1_u64(&hk_zig_ki[i0]), vld1_u64(&hk_zig_ki[i1]));
            const uint64x2_t k23 = vcombine_u64(vld1_u64(&hk_zig_ki[i2]), vld1_u64(&hk_zig_ki[i3]));
            const uint64x2_t pall = vandq_u64(vcltq_u64(r01, k01), vcltq_u64(r23, k23));
            if (__builtin_expect((vgetq_lane_u64(pall, 0) & vgetq_lane_u64(pall, 1)) != 0, 1)) {
                const float64x2_t w01 = vcombine_f64(vld1_f64(&hk_zig_wi[i0]), vld1_f64(&hk_zig_wi[i1]));
                const float64x2_t w23 = vcombine_f64(vld1_f64(&hk_zig_wi[i2]), vld1_f64(&hk_zig_wi[i3]));
                const uint64x2_t mask_sign = vdupq_n_u64(0x100ULL);
                const uint64x2_t sb01 = vshlq_n_u64(vandq_u64(u01, mask_sign), 55);
                const uint64x2_t sb23 = vshlq_n_u64(vandq_u64(u23, mask_sign), 55);
                const float64x2_t x01 = vmulq_f64(vcvtq_f64_u64(r01), w01);
                const float64x2_t x23 = vmulq_f64(vcvtq_f64_u64(r23), w23);
                const float64x2_t z01 = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x01), sb01));
                const float64x2_t z23 = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x23), sb23));
                vst1q_f64(&out[out_i], vfmaq_f64(vloc, z01, vscale));
                vst1q_f64(&out[out_i + 2], vfmaq_f64(vloc, z23, vscale));
                out_i += 4;
                s = s3;
                if (out_i + 4 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)u3, (long long)u2, (long long)u1, (long long)u0);
            const __m256i mask_rabs = _mm256_set1_epi64x(0x000fffffffffffffLL);
            const __m256i rabs = _mm256_and_si256(_mm256_srli_epi64(u, 9), mask_rabs);
            const __m256i ki = _mm256_set_epi64x(
                (long long)hk_zig_ki[u3 & 0xffULL], (long long)hk_zig_ki[u2 & 0xffULL],
                (long long)hk_zig_ki[u1 & 0xffULL], (long long)hk_zig_ki[u0 & 0xffULL]
            );
            const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(ki, rabs)));
            if (__builtin_expect(mask == 0xF, 1)) {
                const __m256d wi = _mm256_set_pd(
                    hk_zig_wi[u3 & 0xffULL], hk_zig_wi[u2 & 0xffULL],
                    hk_zig_wi[u1 & 0xffULL], hk_zig_wi[u0 & 0xffULL]
                );
                const __m256i two52_i = _mm256_set1_epi64x(0x4330000000000000LL);
                const __m256d two52_d = _mm256_set1_pd(4503599627370496.0);
                const __m256i sb = _mm256_slli_epi64(_mm256_and_si256(u, _mm256_set1_epi64x(0x100LL)), 55);
                const __m256d rf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(rabs, two52_i)), two52_d);
                const __m256d z = _mm256_xor_pd(_mm256_mul_pd(rf, wi), _mm256_castsi256_pd(sb));
                // Unfused mul+add matches NumPy's x86-64 SSE2 `_random_normal`.
                _mm256_storeu_pd(&out[out_i], _mm256_add_pd(_mm256_mul_pd(z, vscale), vloc));
                out_i += 4;
                s = s3;
                if (out_i + 4 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#endif

            const uint64_t us[4] = {u0, u1, u2, u3};
            const hk_u128 ss[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 4; k++) {
                const uint64_t uk = us[k];
                const uint64_t ik = uk & 0xffULL;
                const uint64_t rk = (uk >> 9) & 0x000fffffffffffffULL;
                const double xk = (double)rk * hk_zig_wi[ik];
                double zk;
                if (rk < hk_zig_ki[ik]) {
                    const uint64_t sbit = (uk & 0x100ULL) << 55;
                    zk = hk_bits_to_double(hk_double_to_bits(xk) | sbit);
                    out[out_i++] = hk_normal_affine(scale, zk, loc);
                } else {
                    s = ss[k];
                    zk = hk_ziggurat_slow(uk, xk, &s, inc);
                    out[out_i++] = hk_normal_affine(scale, zk, loc);
                    break;
                }
            }
            break;
        }
    }

    if (out_i < n) {
        hk_ziggurat_scalar_tail_affine(&s, inc, out + out_i, n - out_i, loc, scale);
    }
    pcg->state = s;
}

// ------------------------------------------------------- standard_normal (f32)

// Exact scalar float32 Ziggurat slow path, matching NumPy's
// `random_standard_normal_f` instruction for instruction (including bit-17 tail
// sign and double-precision `exp` wedge comparison).
static float hk_ziggurat_slow_f(uint32_t u, float x, hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache) {
    for (;;) {
        const uint32_t idx = u & 0xffU;
        const uint32_t sign_bit = (u & 0x100U) << 23;
        if (idx == 0) {
            // NumPy's frozen NEP 19 float32 tail path tests bit 17 (0x20000).
            const uint32_t tail_sign = (u & 0x20000U) << 14;
            for (;;) {
                const float u1 = hk_u32_to_float(hk_pcg_next_u32(s, inc, has_u32, u32_cache));
                const float xx = HK_ZIG_INV_R_F * log1pf(-u1);
                const float u2 = hk_u32_to_float(hk_pcg_next_u32(s, inc, has_u32, u32_cache));
                const float yy = -log1pf(-u2);
                if (yy + yy > xx * xx) {
                    const float r = HK_ZIG_R_F + xx;
                    return hk_bits_to_float(hk_float_to_bits(r) | tail_sign);
                }
            }
        }
        const float f0 = hk_zig_fi_f[idx];
        const float df = hk_zig_fi_f[idx - 1] - f0;
        const float uu = hk_u32_to_float(hk_pcg_next_u32(s, inc, has_u32, u32_cache));
        const float y = hk_wedge_y_f(df, uu, f0);
        const double xd = (double)x;
        if ((double)y < exp(-0.5 * xd * xd)) {
            return hk_bits_to_float(hk_float_to_bits(x) | sign_bit);
        }
        u = hk_pcg_next_u32(s, inc, has_u32, u32_cache);
        const uint32_t rabs = u >> 9;
        x = (float)rabs * hk_zig_wi_f[u & 0xffU];
        if (rabs < hk_zig_ki_f[u & 0xffU]) {
            const uint32_t sb = (u & 0x100U) << 23;
            return hk_bits_to_float(hk_float_to_bits(x) | sb);
        }
    }
}

// Scalar float32 Ziggurat draw for cache-alignment drain and trailing < 8 items.
static void hk_ziggurat_scalar_tail_f(hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache,
                                      float *out, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const uint32_t u = hk_pcg_next_u32(s, inc, has_u32, u32_cache);
        const uint32_t idx = u & 0xffU;
        const uint32_t rabs = u >> 9;
        const float x = (float)rabs * hk_zig_wi_f[idx];
        if (rabs < hk_zig_ki_f[idx]) {
            const uint32_t sb = (u & 0x100U) << 23;
            out[i] = hk_bits_to_float(hk_float_to_bits(x) | sb);
        } else {
            out[i] = hk_ziggurat_slow_f(u, x, s, inc, has_u32, u32_cache);
        }
    }
}

// Fused 4-way jump-ahead PCG64 (8 uint32 words/iter) + SIMD float32 Ziggurat.
// Preserves exact bit stream (including `-0.0f`) and exact `state`,
// `has_uint32`, and `uinteger` cache fields.
static HK_RANDOM_TARGET void standard_normal_pcg64_f32(hk_pcg64_state *st, float *out, size_t n) {
    hk_u128 s = st->pcg_state->state;
    const hk_u128 inc = st->pcg_state->inc;
    int has_u32 = st->has_uint32;
    uint32_t u32_cache = st->uinteger;
    const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
    size_t out_i = 0;

    while (out_i < n) {
        while (has_u32 && out_i < n) {
            hk_ziggurat_scalar_tail_f(&s, inc, &has_u32, &u32_cache, out + out_i, 1);
            out_i++;
        }
        if (out_i + 8 > n) break;

        hk_u128 s0 = hk_mul128(s, HK_PCG_MULT) + inc;
        hk_u128 s1 = hk_mul128(s0, HK_PCG_MULT) + inc;
        hk_u128 s2 = hk_mul128(s1, HK_PCG_MULT) + inc;
        hk_u128 s3 = hk_mul128(s2, HK_PCG_MULT) + inc;

        for (;;) {
            const uint64_t w0 = hk_pcg_output(s0);
            const uint64_t w1 = hk_pcg_output(s1);
            const uint64_t w2 = hk_pcg_output(s2);
            const uint64_t w3 = hk_pcg_output(s3);

            const uint32_t u0 = (uint32_t)(w0 & 0xffffffffULL);
            const uint32_t u1 = (uint32_t)(w0 >> 32);
            const uint32_t u2 = (uint32_t)(w1 & 0xffffffffULL);
            const uint32_t u3 = (uint32_t)(w1 >> 32);
            const uint32_t u4 = (uint32_t)(w2 & 0xffffffffULL);
            const uint32_t u5 = (uint32_t)(w2 >> 32);
            const uint32_t u6 = (uint32_t)(w3 & 0xffffffffULL);
            const uint32_t u7 = (uint32_t)(w3 >> 32);

#if defined(__aarch64__)
            const uint32x4_t u03 = vreinterpretq_u32_u64((uint64x2_t){w0, w1});
            const uint32x4_t u47 = vreinterpretq_u32_u64((uint64x2_t){w2, w3});
            const uint32x4_t r03 = vshrq_n_u32(u03, 9);
            const uint32x4_t r47 = vshrq_n_u32(u47, 9);
            const uint32x4_t k03 = {
                hk_zig_ki_f[u0 & 0xffU], hk_zig_ki_f[u1 & 0xffU],
                hk_zig_ki_f[u2 & 0xffU], hk_zig_ki_f[u3 & 0xffU],
            };
            const uint32x4_t k47 = {
                hk_zig_ki_f[u4 & 0xffU], hk_zig_ki_f[u5 & 0xffU],
                hk_zig_ki_f[u6 & 0xffU], hk_zig_ki_f[u7 & 0xffU],
            };
            const uint32x4_t pall = vandq_u32(vcltq_u32(r03, k03), vcltq_u32(r47, k47));
            if (__builtin_expect(vminvq_u32(pall) != 0, 1)) {
                const float32x4_t w03 = {
                    hk_zig_wi_f[u0 & 0xffU], hk_zig_wi_f[u1 & 0xffU],
                    hk_zig_wi_f[u2 & 0xffU], hk_zig_wi_f[u3 & 0xffU],
                };
                const float32x4_t w47 = {
                    hk_zig_wi_f[u4 & 0xffU], hk_zig_wi_f[u5 & 0xffU],
                    hk_zig_wi_f[u6 & 0xffU], hk_zig_wi_f[u7 & 0xffU],
                };
                const uint32x4_t mask_sign = vdupq_n_u32(0x100U);
                const uint32x4_t sb03 = vshlq_n_u32(vandq_u32(u03, mask_sign), 23);
                const uint32x4_t sb47 = vshlq_n_u32(vandq_u32(u47, mask_sign), 23);
                const float32x4_t x03 = vmulq_f32(vcvtq_f32_u32(r03), w03);
                const float32x4_t x47 = vmulq_f32(vcvtq_f32_u32(r47), w47);
                vst1q_u32((uint32_t *)&out[out_i], veorq_u32(vreinterpretq_u32_f32(x03), sb03));
                vst1q_u32((uint32_t *)&out[out_i + 4], veorq_u32(vreinterpretq_u32_f32(x47), sb47));
                out_i += 8;
                s = s3;
                u32_cache = u7;
                if (out_i + 8 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
            const __m256i rabs = _mm256_srli_epi32(u, 9);
            const __m256i ki = _mm256_set_epi32(
                (int)hk_zig_ki_f[u7 & 0xffU], (int)hk_zig_ki_f[u6 & 0xffU],
                (int)hk_zig_ki_f[u5 & 0xffU], (int)hk_zig_ki_f[u4 & 0xffU],
                (int)hk_zig_ki_f[u3 & 0xffU], (int)hk_zig_ki_f[u2 & 0xffU],
                (int)hk_zig_ki_f[u1 & 0xffU], (int)hk_zig_ki_f[u0 & 0xffU]
            );
            // Both ki and rabs are strictly below 2^23, so signed 32-bit compare is exact.
            const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(ki, rabs)));
            if (__builtin_expect(mask == 0xFF, 1)) {
                const __m256 wi = _mm256_set_ps(
                    hk_zig_wi_f[u7 & 0xffU], hk_zig_wi_f[u6 & 0xffU],
                    hk_zig_wi_f[u5 & 0xffU], hk_zig_wi_f[u4 & 0xffU],
                    hk_zig_wi_f[u3 & 0xffU], hk_zig_wi_f[u2 & 0xffU],
                    hk_zig_wi_f[u1 & 0xffU], hk_zig_wi_f[u0 & 0xffU]
                );
                const __m256i sb = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x100)), 23);
                const __m256 rf = _mm256_cvtepi32_ps(rabs);
                const __m256 x = _mm256_xor_ps(_mm256_mul_ps(rf, wi), _mm256_castsi256_ps(sb));
                _mm256_storeu_ps(&out[out_i], x);
                out_i += 8;
                s = s3;
                u32_cache = u7;
                if (out_i + 8 > n) break;
                s0 = hk_mul128(s0, HK_PCG_A4) + c4;
                s1 = hk_mul128(s1, HK_PCG_A4) + c4;
                s2 = hk_mul128(s2, HK_PCG_A4) + c4;
                s3 = hk_mul128(s3, HK_PCG_A4) + c4;
                continue;
            }
#endif

            const uint32_t us[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
            const uint64_t ws[4] = {w0, w1, w2, w3};
            const hk_u128 ss[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 8; k++) {
                const uint32_t uk = us[k];
                const uint32_t ik = uk & 0xffU;
                const uint32_t rk = uk >> 9;
                const float xk = (float)rk * hk_zig_wi_f[ik];
                if (rk < hk_zig_ki_f[ik]) {
                    const uint32_t sbit = (uk & 0x100U) << 23;
                    out[out_i++] = hk_bits_to_float(hk_float_to_bits(xk) | sbit);
                } else {
                    s = ss[k >> 1];
                    u32_cache = (uint32_t)(ws[k >> 1] >> 32);
                    has_u32 = ((k & 1) == 0) ? 1 : 0;
                    out[out_i++] = hk_ziggurat_slow_f(uk, xk, &s, inc, &has_u32, &u32_cache);
                    break;
                }
            }
            break;
        }
    }

    if (out_i < n) {
        hk_ziggurat_scalar_tail_f(&s, inc, &has_u32, &u32_cache, out + out_i, n - out_i);
    }
    st->pcg_state->state = s;
    st->has_uint32 = has_u32;
    st->uinteger = u32_cache;
}

// ------------------------------------------------------------ argument parsing

// True when `dtype` names native float64 (or was omitted).
static bool is_native_float64(PyObject *dtype) {
    if (dtype == NULL || dtype == float64_type || dtype == float64_descr || dtype == (PyObject *)&PyFloat_Type) {
        return true;
    }
    if (PyUnicode_CheckExact(dtype)) {
        return PyUnicode_CompareWithASCIIString(dtype, "float64") == 0
            || PyUnicode_CompareWithASCIIString(dtype, "f8") == 0
            || PyUnicode_CompareWithASCIIString(dtype, "d") == 0;
    }
    if (PyArray_DescrCheck(dtype)) {
        PyArray_Descr *descr = (PyArray_Descr *)dtype;
        return descr->type_num == NPY_DOUBLE && PyDataType_ISNOTSWAPPED(descr);
    }
    HK_DECLINE(false);
}

// True when `dtype` names native float32.
static bool is_native_float32(PyObject *dtype) {
    if (dtype == NULL) return false;
    if (dtype == float32_type || dtype == float32_descr) {
        return true;
    }
    if (PyUnicode_CheckExact(dtype)) {
        return PyUnicode_CompareWithASCIIString(dtype, "float32") == 0
            || PyUnicode_CompareWithASCIIString(dtype, "f4") == 0
            || PyUnicode_CompareWithASCIIString(dtype, "f") == 0;
    }
    if (PyArray_DescrCheck(dtype)) {
        PyArray_Descr *descr = (PyArray_Descr *)dtype;
        return descr->type_num == NPY_FLOAT && PyDataType_ISNOTSWAPPED(descr);
    }
    HK_DECLINE(false);
}

// Parse a scalar `loc` or `scale` argument for `Generator.normal`.
static bool parse_normal_scalar(PyObject *obj, double *out) {
    if (PyFloat_CheckExact(obj)) {
        *out = PyFloat_AS_DOUBLE(obj);
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        const double v = PyLong_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            HK_DECLINE(false);
        }
        *out = v;
        return true;
    }
    if (Py_IS_TYPE(obj, &PyDoubleArrType_Type)) {
        *out = PyArrayScalar_VAL(obj, Double);
        return true;
    }
    if (Py_IS_TYPE(obj, &PyFloat32ArrType_Type)) {
        *out = (double)PyArrayScalar_VAL(obj, Float32);
        return true;
    }
    if (Py_IS_TYPE(obj, &PyInt64ArrType_Type)) {
        *out = (double)PyArrayScalar_VAL(obj, Int64);
        return true;
    }
    if (Py_IS_TYPE(obj, &PyInt32ArrType_Type)) {
        *out = (double)PyArrayScalar_VAL(obj, Int32);
        return true;
    }
    HK_DECLINE(false);
}

// Parse `size` as a non-negative Python int or a non-empty tuple of them.
static bool parse_shape(PyObject *size_obj, npy_intp *dims, int *ndim, npy_intp *total) {
    if (PyLong_CheckExact(size_obj)) {
        const Py_ssize_t d = PyLong_AsSsize_t(size_obj);
        if (d < 0 || PyErr_Occurred()) {
            PyErr_Clear();
            HK_DECLINE(false);
        }
        dims[0] = (npy_intp)d;
        *ndim = 1;
        *total = (npy_intp)d;
        return true;
    }
    if (PyTuple_CheckExact(size_obj)) {
        const Py_ssize_t k = PyTuple_GET_SIZE(size_obj);
        if (k <= 0 || k > NPY_MAXDIMS) HK_DECLINE(false);
        npy_intp prod = 1;
        for (Py_ssize_t i = 0; i < k; i++) {
            PyObject *item = PyTuple_GET_ITEM(size_obj, i);
            if (!PyLong_CheckExact(item)) HK_DECLINE(false);
            const Py_ssize_t d = PyLong_AsSsize_t(item);
            if (d < 0 || PyErr_Occurred()) {
                PyErr_Clear();
                HK_DECLINE(false);
            }
            if (d > 0 && prod > NPY_MAX_INTP / d) HK_DECLINE(false);
            dims[i] = (npy_intp)d;
            prod *= (npy_intp)d;
        }
        *ndim = (int)k;
        *total = prod;
        return true;
    }
    HK_DECLINE(false);
}

// Validate `size` and optional `out=` for `standard_normal` and `random`.
static bool parse_output_target(PyObject *size_obj, PyObject *out_obj, int target_type, npy_intp min_n,
                                npy_intp *dims, int *ndim, npy_intp *total, PyArrayObject **out_arr_ptr) {
    PyArrayObject *out_arr = NULL;
    if (out_obj != NULL) {
        if (!PyArray_CheckExact(out_obj)) HK_DECLINE(false);
        out_arr = (PyArrayObject *)out_obj;
        if (PyArray_TYPE(out_arr) != target_type) HK_DECLINE(false);
        if (!PyArray_ISWRITEABLE(out_arr) || !PyArray_ISALIGNED(out_arr) || !PyArray_ISNOTSWAPPED(out_arr)) {
            HK_DECLINE(false);
        }
        // NumPy fills both C- and F-contiguous outputs sequentially in flat memory order.
        if (!PyArray_IS_C_CONTIGUOUS(out_arr) && !PyArray_IS_F_CONTIGUOUS(out_arr)) HK_DECLINE(false);
        if (PyArray_NDIM(out_arr) <= 0) HK_DECLINE(false);
        *total = PyArray_SIZE(out_arr);
        if (size_obj != NULL) {
            if (!parse_shape(size_obj, dims, ndim, total)) HK_DECLINE(false);
            if (*ndim != PyArray_NDIM(out_arr)) HK_DECLINE(false);
            const npy_intp *od = PyArray_DIMS(out_arr);
            for (int i = 0; i < *ndim; i++) {
                if (dims[i] != od[i]) HK_DECLINE(false);
            }
        }
    } else {
        if (size_obj == NULL) HK_DECLINE(false);
        if (!parse_shape(size_obj, dims, ndim, total)) HK_DECLINE(false);
    }
    if (*total < min_n) HK_DECLINE(false);
    *out_arr_ptr = out_arr;
    return true;
}

// Verify exact PCG64 BitGenerator, capsule function pointers, and fetch lock.
static bool extract_pcg64_ctx(PyObject *self, hk_pcg64_ctx *ctx) {
    PyObject *bg = PyObject_GetAttr(self, str_bit_generator);
    if (bg == NULL) {
        PyErr_Clear();
        HK_DECLINE(false);
    }
    if (Py_TYPE(bg) != pcg64_type) {
        Py_DECREF(bg);
        HK_DECLINE(false);
    }
    PyObject *cap = PyObject_GetAttr(bg, str_capsule);
    if (cap == NULL || !PyCapsule_IsValid(cap, "BitGenerator")) {
        PyErr_Clear();
        Py_XDECREF(cap);
        Py_DECREF(bg);
        HK_DECLINE(false);
    }
    bitgen_t *bt = (bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator");
    if (bt == NULL
        || bt->next_uint64 != expected_next64
        || bt->next_uint32 != expected_next32
        || bt->next_double != expected_next_double
        || bt->state == NULL) {
        Py_DECREF(cap);
        Py_DECREF(bg);
        HK_DECLINE(false);
    }
    hk_pcg64_state *st = (hk_pcg64_state *)bt->state;
    if (st->pcg_state == NULL) {
        Py_DECREF(cap);
        Py_DECREF(bg);
        HK_DECLINE(false);
    }
    PyObject *lock = PyObject_GetAttr(bg, str_lock);
    if (lock == NULL) {
        PyErr_Clear();
        Py_DECREF(cap);
        Py_DECREF(bg);
        HK_DECLINE(false);
    }
    ctx->bg = bg;
    ctx->cap = cap;
    ctx->lock = lock;
    ctx->state = st;
    return true;
}

static void release_pcg64_ctx(hk_pcg64_ctx *ctx) {
    Py_DECREF(ctx->lock);
    Py_DECREF(ctx->cap);
    Py_DECREF(ctx->bg);
}

// Acquire `bit_generator.lock`. Returns false (with error cleared) to decline.
static bool acquire_pcg64_lock(const hk_pcg64_ctx *ctx) {
    PyObject *acq = PyObject_CallMethodNoArgs(ctx->lock, str_acquire);
    if (acq == NULL) {
        PyErr_Clear();
        return false;
    }
    Py_DECREF(acq);
    return true;
}

// Release `bit_generator.lock`. Returns false with exception set on failure.
static bool release_pcg64_lock(const hk_pcg64_ctx *ctx) {
    PyObject *rel = PyObject_CallMethodNoArgs(ctx->lock, str_release);
    if (rel == NULL) return false;
    Py_DECREF(rel);
    return true;
}

// Try to serve a `Generator.standard_normal` call. Returns NULL to decline.
static PyObject *try_standard_normal(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs < 1) HK_DECLINE(NULL);
    PyObject *self = args[0];
    if (Py_TYPE(self) != generator_type) HK_DECLINE(NULL);

    PyObject *bound[SN_PARAM_COUNT];
    if (!hk_bind_arguments(args + 1, nargs - 1, kwnames, SN_PARAMS, SN_PARAM_COUNT, SN_PARAM_COUNT, bound)) {
        HK_DECLINE(NULL);
    }
    int target_type;
    if (is_native_float64(bound[SN_DTYPE])) {
        target_type = NPY_DOUBLE;
    } else if (is_native_float32(bound[SN_DTYPE])) {
        target_type = NPY_FLOAT;
    } else {
        HK_DECLINE(NULL);
    }

    PyObject *size_obj = bound[SN_SIZE] == Py_None ? NULL : bound[SN_SIZE];
    PyObject *out_obj = bound[SN_OUT] == Py_None ? NULL : bound[SN_OUT];

    npy_intp dims[NPY_MAXDIMS];
    int ndim = 0;
    npy_intp total = 0;
    PyArrayObject *out_arr = NULL;
    if (!parse_output_target(size_obj, out_obj, target_type, STANDARD_NORMAL_MIN_N,
                             dims, &ndim, &total, &out_arr)) {
        HK_DECLINE(NULL);
    }

    hk_pcg64_ctx ctx;
    if (!extract_pcg64_ctx(self, &ctx)) HK_DECLINE(NULL);

    PyObject *result = NULL;
    if (out_arr != NULL) {
        Py_INCREF(out_arr);
        result = (PyObject *)out_arr;
    } else {
        result = PyArray_SimpleNew(ndim, dims, target_type);
        if (result == NULL) {
            release_pcg64_ctx(&ctx);
            HK_DECLINE(NULL);
        }
    }

    if (!acquire_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        HK_DECLINE(NULL);
    }

    void *data = PyArray_DATA((PyArrayObject *)result);
    if (target_type == NPY_DOUBLE) {
        Py_BEGIN_ALLOW_THREADS
        standard_normal_pcg64_f64(ctx.state->pcg_state, (double *)data, (size_t)total);
        Py_END_ALLOW_THREADS
    } else {
        Py_BEGIN_ALLOW_THREADS
        standard_normal_pcg64_f32(ctx.state, (float *)data, (size_t)total);
        Py_END_ALLOW_THREADS
    }

    if (!release_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        return NULL;
    }
    release_pcg64_ctx(&ctx);
    hk_take(target_type == NPY_DOUBLE ? HK_STANDARD_NORMAL_F64 : HK_STANDARD_NORMAL_F32);
    return result;
}

// Try to serve a `Generator.normal` call. Returns NULL to decline.
static PyObject *try_normal(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs < 1) HK_DECLINE(NULL);
    PyObject *self = args[0];
    if (Py_TYPE(self) != generator_type) HK_DECLINE(NULL);

    PyObject *bound[NORM_PARAM_COUNT];
    if (!hk_bind_arguments(args + 1, nargs - 1, kwnames, NORM_PARAMS, NORM_PARAM_COUNT, NORM_PARAM_COUNT, bound)) {
        HK_DECLINE(NULL);
    }
    double loc = 0.0;
    double scale = 1.0;
    if (bound[NORM_LOC] != NULL && !parse_normal_scalar(bound[NORM_LOC], &loc)) HK_DECLINE(NULL);
    if (bound[NORM_SCALE] != NULL && !parse_normal_scalar(bound[NORM_SCALE], &scale)) HK_DECLINE(NULL);
    // NumPy raises ValueError for scale < 0 AND scale == -0.0; decline both
    // and any non-finite loc/scale so NumPy handles errors and inf/NaN results.
    if (!isfinite(loc) || !isfinite(scale) || signbit(scale)) HK_DECLINE(NULL);

    PyObject *size_obj = bound[NORM_SIZE] == Py_None ? NULL : bound[NORM_SIZE];
    if (size_obj == NULL) HK_DECLINE(NULL);

    npy_intp dims[NPY_MAXDIMS];
    int ndim = 0;
    npy_intp total = 0;
    if (!parse_shape(size_obj, dims, &ndim, &total)) HK_DECLINE(NULL);
    if (total < NORMAL_MIN_N) HK_DECLINE(NULL);

    hk_pcg64_ctx ctx;
    if (!extract_pcg64_ctx(self, &ctx)) HK_DECLINE(NULL);

    PyObject *result = PyArray_SimpleNew(ndim, dims, NPY_DOUBLE);
    if (result == NULL) {
        release_pcg64_ctx(&ctx);
        HK_DECLINE(NULL);
    }

    if (!acquire_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        HK_DECLINE(NULL);
    }

    double *data = (double *)PyArray_DATA((PyArrayObject *)result);
    Py_BEGIN_ALLOW_THREADS
    normal_pcg64_f64(ctx.state->pcg_state, data, (size_t)total, loc, scale);
    Py_END_ALLOW_THREADS

    if (!release_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        return NULL;
    }
    release_pcg64_ctx(&ctx);
    hk_take(HK_NORMAL_F64);
    return result;
}

// Try to serve a `Generator.random` call. Returns NULL to decline.
static PyObject *try_random(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs < 1) HK_DECLINE(NULL);
    PyObject *self = args[0];
    if (Py_TYPE(self) != generator_type) HK_DECLINE(NULL);

    PyObject *bound[SN_PARAM_COUNT];
    if (!hk_bind_arguments(args + 1, nargs - 1, kwnames, SN_PARAMS, SN_PARAM_COUNT, SN_PARAM_COUNT, bound)) {
        HK_DECLINE(NULL);
    }
    if (!is_native_float64(bound[SN_DTYPE])) HK_DECLINE(NULL);

    PyObject *size_obj = bound[SN_SIZE] == Py_None ? NULL : bound[SN_SIZE];
    PyObject *out_obj = bound[SN_OUT] == Py_None ? NULL : bound[SN_OUT];

    npy_intp dims[NPY_MAXDIMS];
    int ndim = 0;
    npy_intp total = 0;
    PyArrayObject *out_arr = NULL;
    if (!parse_output_target(size_obj, out_obj, NPY_DOUBLE, RANDOM_MIN_N,
                             dims, &ndim, &total, &out_arr)) {
        HK_DECLINE(NULL);
    }

    hk_pcg64_ctx ctx;
    if (!extract_pcg64_ctx(self, &ctx)) HK_DECLINE(NULL);

    PyObject *result = NULL;
    if (out_arr != NULL) {
        Py_INCREF(out_arr);
        result = (PyObject *)out_arr;
    } else {
        result = PyArray_SimpleNew(ndim, dims, NPY_DOUBLE);
        if (result == NULL) {
            release_pcg64_ctx(&ctx);
            HK_DECLINE(NULL);
        }
    }

    if (!acquire_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        HK_DECLINE(NULL);
    }

    double *data = (double *)PyArray_DATA((PyArrayObject *)result);
    Py_BEGIN_ALLOW_THREADS
    random_pcg64_f64(ctx.state->pcg_state, data, (size_t)total);
    Py_END_ALLOW_THREADS

    if (!release_pcg64_lock(&ctx)) {
        Py_DECREF(result);
        release_pcg64_ctx(&ctx);
        return NULL;
    }
    release_pcg64_ctx(&ctx);
    hk_take(HK_RANDOM_F64);
    return result;
}

// Vectorcall wrapper installed on Generator.standard_normal.
static PyObject *call_standard_normal(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_standard_normal(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_STANDARD_NORMAL);
    return random_slots[HK_RAND_SLOT_STANDARD_NORMAL].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.normal.
static PyObject *call_normal(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_normal(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_NORMAL);
    return random_slots[HK_RAND_SLOT_NORMAL].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.random.
static PyObject *call_random(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_random(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_RANDOM);
    return random_slots[HK_RAND_SLOT_RANDOM].orig_vcall(callable, args, nargsf, kwnames);
}

// ------------------------------------------------------------ apply and remove

// Address of the vectorcall pointer inside a cyfunction object.
static vectorcallfunc *call_pointer(const hk_random_slot *slot, PyObject *object) {
    return (vectorcallfunc *)((char *)object + slot->vcall_offset);
}

// Read a non-negative Python int from `dict[key]` into a 128-bit unsigned integer.
static bool read_u128_item(PyObject *dict, const char *key, hk_u128 *out) {
    PyObject *obj = PyDict_GetItemString(dict, key);
    if (obj == NULL || !PyLong_Check(obj)) return false;
    unsigned char buf[16];
    memset(buf, 0, sizeof(buf));
#if PY_VERSION_HEX >= 0x030D0000
    if (PyLong_AsNativeBytes(obj, buf, sizeof(buf), Py_ASNATIVEBYTES_LITTLE_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER) < 0) {
        return false;
    }
#else
    if (_PyLong_AsByteArray((PyLongObject *)obj, buf, sizeof(buf), 1, 0) != 0) return false;
#endif
    uint64_t lo = 0, hi = 0;
    memcpy(&lo, buf, 8);
    memcpy(&hi, buf + 8, 8);
    *out = hk_make_u128(hi, lo);
    return true;
}

// Verify that this NumPy's PCG64 C layout and output functions match what the
// random hooks assume, and cache `expected_next64`, `expected_next32`, and
// `expected_next_double`.
static int verify_pcg64_layout(PyObject *pcg_cls) {
    PyObject *zero = PyLong_FromLong(0);
    if (zero == NULL) return -1;
    PyObject *probe_bg = PyObject_CallOneArg(pcg_cls, zero);
    Py_DECREF(zero);
    if (probe_bg == NULL) return -1;

    PyObject *state_dict = PyObject_GetAttrString(probe_bg, "state");
    PyObject *cap = PyObject_GetAttr(probe_bg, str_capsule);
    if (state_dict == NULL || !PyDict_Check(state_dict) || cap == NULL || !PyCapsule_IsValid(cap, "BitGenerator")) {
        Py_XDECREF(state_dict);
        Py_XDECREF(cap);
        Py_DECREF(probe_bg);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "PCG64 state or capsule unavailable");
        return -1;
    }

    PyObject *inner = PyDict_GetItemString(state_dict, "state");
    PyObject *has_u32 = PyDict_GetItemString(state_dict, "has_uint32");
    PyObject *uinteger = PyDict_GetItemString(state_dict, "uinteger");
    hk_u128 py_state = 0, py_inc = 0;
    bitgen_t *bt = (bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator");
    hk_pcg64_state *st = (bt != NULL) ? (hk_pcg64_state *)bt->state : NULL;

    bool ok = inner != NULL && PyDict_Check(inner)
        && has_u32 != NULL && PyLong_Check(has_u32)
        && uinteger != NULL && PyLong_Check(uinteger)
        && read_u128_item(inner, "state", &py_state)
        && read_u128_item(inner, "inc", &py_inc)
        && bt != NULL
        && bt->next_uint64 != NULL
        && bt->next_uint32 != NULL
        && bt->next_double != NULL
        && st != NULL && st->pcg_state != NULL
        && st->pcg_state->state == py_state
        && st->pcg_state->inc == py_inc
        && (int64_t)st->has_uint32 == (int64_t)PyLong_AsLongLong(has_u32)
        && (uint64_t)st->uinteger == (uint64_t)PyLong_AsUnsignedLongLong(uinteger);

    if (ok) {
        hk_u128 sim = py_state;
        // 1. Verify next_uint64.
        const uint64_t exp_word = hk_pcg_next_u64(&sim, py_inc);
        const uint64_t got_word = bt->next_uint64(bt->state);
        ok = (exp_word == got_word) && (st->pcg_state->state == sim);

        // 2. Verify next_double bit for bit.
        if (ok) {
            const double exp_d = hk_u64_to_double(hk_pcg_next_u64(&sim, py_inc));
            const double got_d = bt->next_double(bt->state);
            ok = (hk_double_to_bits(exp_d) == hk_double_to_bits(got_d)) && (st->pcg_state->state == sim);
        }

        // 3. Verify two consecutive next_uint32 calls and cache state protocol.
        if (ok) {
            int sim_has = st->has_uint32;
            uint32_t sim_cache = st->uinteger;
            const uint32_t exp_u0 = hk_pcg_next_u32(&sim, py_inc, &sim_has, &sim_cache);
            const uint32_t got_u0 = bt->next_uint32(bt->state);
            ok = (exp_u0 == got_u0)
                && (st->pcg_state->state == sim)
                && (st->has_uint32 == sim_has)
                && (st->uinteger == sim_cache);
            if (ok) {
                const hk_u128 state_before = sim;
                const uint32_t cache_before = sim_cache;
                const uint32_t exp_u1 = hk_pcg_next_u32(&sim, py_inc, &sim_has, &sim_cache);
                const uint32_t got_u1 = bt->next_uint32(bt->state);
                ok = (exp_u1 == got_u1)
                    && (st->pcg_state->state == state_before)
                    && (st->has_uint32 == 0)
                    && (st->uinteger == cache_before);
            }
        }
    }

    if (ok) {
        expected_next64 = bt->next_uint64;
        expected_next32 = bt->next_uint32;
        expected_next_double = bt->next_double;
    } else if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError, "PCG64 C layout does not match hook expectations");
    }

    Py_DECREF(state_dict);
    Py_DECREF(cap);
    Py_DECREF(probe_bg);
    return ok ? 0 : -1;
}

// Intern attribute names, cache NumPy types, and verify PCG64 layout once.
static int prepare_random(void) {
    if (random_prepared) return 0;
    if (str_bit_generator == NULL) str_bit_generator = PyUnicode_InternFromString("bit_generator");
    if (str_capsule == NULL) str_capsule = PyUnicode_InternFromString("capsule");
    if (str_lock == NULL) str_lock = PyUnicode_InternFromString("lock");
    if (str_acquire == NULL) str_acquire = PyUnicode_InternFromString("acquire");
    if (str_release == NULL) str_release = PyUnicode_InternFromString("release");
    if (float64_type == NULL) float64_type = (PyObject *)&PyDoubleArrType_Type;
    if (float64_descr == NULL) float64_descr = (PyObject *)PyArray_DescrFromType(NPY_DOUBLE);
    if (float32_type == NULL) float32_type = (PyObject *)&PyFloat32ArrType_Type;
    if (float32_descr == NULL) float32_descr = (PyObject *)PyArray_DescrFromType(NPY_FLOAT);
    if (str_bit_generator == NULL || str_capsule == NULL || str_lock == NULL
        || str_acquire == NULL || str_release == NULL
        || float64_descr == NULL || float32_descr == NULL) {
        return -1;
    }

    PyObject *mod = PyImport_ImportModule("numpy.random");
    if (mod == NULL) return -1;
    PyObject *gen_cls = PyObject_GetAttrString(mod, "Generator");
    PyObject *pcg_cls = PyObject_GetAttrString(mod, "PCG64");
    Py_DECREF(mod);
    if (gen_cls == NULL || pcg_cls == NULL || !PyType_Check(gen_cls) || !PyType_Check(pcg_cls)) {
        Py_XDECREF(gen_cls);
        Py_XDECREF(pcg_cls);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "numpy.random Generator or PCG64 is not a type");
        return -1;
    }

    if (verify_pcg64_layout(pcg_cls) != 0) {
        Py_DECREF(gen_cls);
        Py_DECREF(pcg_cls);
        return -1;
    }

    Py_XSETREF(generator_type, (PyTypeObject *)gen_cls);
    Py_XSETREF(pcg64_type, (PyTypeObject *)pcg_cls);
    random_prepared = true;
    return 0;
}

// Install a vectorcall hook on `Generator.<method_name>`. See hk_hook.apply.
static int random_apply(int index) {
    if (index < 0 || index >= HK_RAND_SLOT_COUNT) return -1;
    if (prepare_random() != 0) return -1;
    hk_random_slot *slot = &random_slots[index];
    PyObject *dict = generator_type->tp_dict;
    PyObject *fn = dict != NULL ? PyDict_GetItemString(dict, slot->method_name) : NULL;
    if (fn == NULL) {
        PyErr_Format(PyExc_RuntimeError, "Generator.%s not found", slot->method_name);
        return -1;
    }
    PyTypeObject *fnt = Py_TYPE(fn);
    if (!PyType_HasFeature(fnt, Py_TPFLAGS_HAVE_VECTORCALL) || fnt->tp_vectorcall_offset <= 0) {
        PyErr_Format(PyExc_RuntimeError, "Generator.%s lacks vectorcall slot", slot->method_name);
        return -1;
    }
    slot->vcall_offset = fnt->tp_vectorcall_offset;
    vectorcallfunc current = *call_pointer(slot, fn);
    if (current == NULL) {
        PyErr_Format(PyExc_RuntimeError, "Generator.%s vectorcall slot is NULL", slot->method_name);
        return -1;
    }
    slot->orig_vcall = current;
    Py_INCREF(fn);
    slot->target_fn = fn;
    *call_pointer(slot, fn) = slot->wrapper;
    return 0;
}

// Restore the original vectorcall pointer. See hk_hook.remove.
static int random_remove(int index) {
    if (index < 0 || index >= HK_RAND_SLOT_COUNT) return 0;
    hk_random_slot *slot = &random_slots[index];
    if (slot->target_fn == NULL) return 0;
    if (*call_pointer(slot, slot->target_fn) != slot->wrapper) return 0;
    *call_pointer(slot, slot->target_fn) = slot->orig_vcall;
    Py_CLEAR(slot->target_fn);
    slot->orig_vcall = NULL;
    return 1;
}

hk_hook hk_random_hooks[] = {
    {"random.standard_normal", random_apply, random_remove, HK_RAND_SLOT_STANDARD_NORMAL, false},
    {"random.normal", random_apply, random_remove, HK_RAND_SLOT_NORMAL, false},
    {"random.random", random_apply, random_remove, HK_RAND_SLOT_RANDOM, false},
    {NULL, NULL, NULL, 0, false},
};
