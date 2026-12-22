// Random hooks: the vectorcall pointers inside Generator.standard_normal,
// Generator.normal, Generator.uniform, Generator.random,
// Generator.standard_exponential, Generator.exponential, and
// Generator.integers, and inside the legacy RandomState.random_sample and
// RandomState.standard_normal.
//
// `numpy.random.Generator` is a Cython extension type whose methods are
// `cython_function_or_method` objects. Like NumPy's built-in functions,
// CPython calls such an object through a vectorcall pointer stored at
// `Py_TYPE(obj)->tp_vectorcall_offset`. Replacing that pointer intercepts every
// call spelling, including bound methods captured before `install()` and
// unbound `Generator.<method>(rng, ...)`, while leaving the object unchanged.
//
// When called on an exact `Generator` backed by an exact `PCG64` BitGenerator
// for at least `STANDARD_NORMAL_MIN_N` / `NORMAL_MIN_N` / `UNIFORM_MIN_N` /
// `RANDOM_MIN_N` / `STANDARD_EXPONENTIAL_MIN_N` / `EXPONENTIAL_MIN_N` /
// `INTEGERS_MIN_N` elements, each wrapper acquires `bit_generator.lock`, releases
// the GIL, and runs a fused 4-way jump-ahead PCG64 loop that matches NumPy's
// exact bit stream and post-call PCG64 state (including `-0.0`,
// `has_uint32`/`uinteger` cache state, FMA/SSE2 rounding parity, and NumPy's
// frozen bit-17 tail sign contract). Every other call passes through to the
// original pointer.
//
// Each `try_*` function parses one method's arguments and hands a fill to
// `serve_draw`, which owns everything the methods share: the output array, the
// PCG64 checks, the lock, the GIL and the count. The PCG64 core is in pcg64.h,
// and the loops of `integers` are in random_integers.h.
//
// `random` and `uniform` use a fixed number of words per element, so under
// `install(threads=N)` a draw of `HK_PAR_MIN_RANDOM` words or more is cut into
// blocks that the threads of the shared pool fill, with the same bits and the
// same final state for every `N`. See `draw_words`.
//
// `Generator.choice` has no hook: with replacement it calls `self.integers` or
// `self.random`, through the pointers replaced here.
//
// The legacy functions, `np.random.rand`, `np.random.randn` and their siblings,
// are methods of a `RandomState` on MT19937. `rand` and `random` call
// `random_sample`, and `randn` calls `standard_normal`, through the pointers
// replaced here too. The loops are in mt19937.h. Part of a `RandomState` can only
// be read from the object itself, so prepare_legacy() checks where it is.
//
// See docs/random-design.md.
#include "binding.h"
#include "mt19937.h"
#include "pcg64.h"
#include "random_integers.h"
#include "ziggurat_tables.h"

#include <numpy/random/bitgen.h>

// Fewest output elements for which each `Generator` method takes its fused
// 4-way PCG64 path (docs/random-design.md).
#define STANDARD_NORMAL_MIN_N 256
#define NORMAL_MIN_N 256
#define UNIFORM_MIN_N 256
#define STANDARD_EXPONENTIAL_MIN_N 256
#define EXPONENTIAL_MIN_N 256
#define RANDOM_MIN_N 256
// `integers` calls np.prod(size), in Python, before it draws: over 2 us a call,
// which the hook saves at any size. An empty draw is left to NumPy.
#define INTEGERS_MIN_N 1
// The same for the methods of the legacy `RandomState`, on MT19937.
#define LEGACY_RANDOM_SAMPLE_MIN_N 256
#define LEGACY_STANDARD_NORMAL_MIN_N 256

// Parameter indices for Generator.standard_normal and Generator.random:
// (size=None, dtype=float64, out=None).
enum { SN_SIZE, SN_DTYPE, SN_OUT, SN_PARAM_COUNT };
static const char *const SN_PARAMS[SN_PARAM_COUNT] = {"size", "dtype", "out"};

// Parameter indices for Generator.normal(loc=0.0, scale=1.0, size=None).
enum { NORM_LOC, NORM_SCALE, NORM_SIZE, NORM_PARAM_COUNT };
static const char *const NORM_PARAMS[NORM_PARAM_COUNT] = {"loc", "scale", "size"};

// Parameter indices for Generator.uniform(low=0.0, high=1.0, size=None).
enum { UNI_LOW, UNI_HIGH, UNI_SIZE, UNI_PARAM_COUNT };
static const char *const UNI_PARAMS[UNI_PARAM_COUNT] = {"low", "high", "size"};

// Parameter indices for Generator.standard_exponential(size=None, dtype=float64,
// method='zig', out=None).
enum { SE_SIZE, SE_DTYPE, SE_METHOD, SE_OUT, SE_PARAM_COUNT };
static const char *const SE_PARAMS[SE_PARAM_COUNT] = {"size", "dtype", "method", "out"};

// Parameter indices for Generator.exponential(scale=1.0, size=None).
enum { EXPO_SCALE, EXPO_SIZE, EXPO_PARAM_COUNT };
static const char *const EXPO_PARAMS[EXPO_PARAM_COUNT] = {"scale", "size"};

// Parameter indices for Generator.integers(low, high=None, size=None,
// dtype=int64, endpoint=False).
enum { INT_LOW, INT_HIGH, INT_SIZE, INT_DTYPE, INT_ENDPOINT, INT_PARAM_COUNT };
static const char *const INT_PARAMS[INT_PARAM_COUNT] = {"low", "high", "size", "dtype", "endpoint"};

// The one parameter of RandomState.random_sample(size=None) and
// RandomState.standard_normal(size=None).
static const char *const LEGACY_PARAMS[1] = {"size"};

// Hook table indices for the Generator and RandomState methods.
enum {
    HK_RAND_SLOT_STANDARD_NORMAL = 0,
    HK_RAND_SLOT_NORMAL = 1,
    HK_RAND_SLOT_RANDOM = 2,
    HK_RAND_SLOT_UNIFORM = 3,
    HK_RAND_SLOT_STANDARD_EXPONENTIAL = 4,
    HK_RAND_SLOT_EXPONENTIAL = 5,
    HK_RAND_SLOT_INTEGERS = 6,
    HK_RAND_SLOT_LEGACY_RANDOM_SAMPLE = 7,
    HK_RAND_SLOT_LEGACY_STANDARD_NORMAL = 8,
    HK_RAND_SLOT_COUNT = 9,
};

// The class of a patched method: the name of it, where the type is cached, and
// the function that fills that and checks the class. The function runs before
// each hook is applied and does its work once.
typedef struct {
    const char *name;
    PyTypeObject **type;
    int (*prepare)(void);
} hk_random_owner;

// One patched method vectorcall slot.
typedef struct {
    const hk_random_owner *owner;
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

// Cached Python objects and expected BitGenerator function pointers, populated
// once in prepare_random().
static bool random_prepared;
static PyTypeObject *generator_type;
static Py_ssize_t generator_bitgen_offset; // of the private `_bitgen` in a Generator
static PyTypeObject *pcg64_type;
static PyObject *float64_type;
static PyObject *float64_descr;
static PyObject *float32_type;
static PyObject *float32_descr;
static bool legacy_prepared;
static PyTypeObject *random_state_type;
static PyTypeObject *mt19937_type;
static double (*expected_mt_next_double)(void *);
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
static PyObject *call_uniform(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);
static PyObject *call_standard_exponential(PyObject *callable, PyObject *const *args, size_t nargsf,
                                           PyObject *kwnames);
static PyObject *call_exponential(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);
static PyObject *call_integers(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames);
static PyObject *call_legacy_random_sample(PyObject *callable, PyObject *const *args, size_t nargsf,
                                           PyObject *kwnames);
static PyObject *call_legacy_standard_normal(PyObject *callable, PyObject *const *args, size_t nargsf,
                                             PyObject *kwnames);
static int prepare_random(void);
static int prepare_legacy(void);

static const hk_random_owner generator_owner = {"Generator", &generator_type, prepare_random};
static const hk_random_owner legacy_owner = {"RandomState", &random_state_type, prepare_legacy};

static hk_random_slot random_slots[HK_RAND_SLOT_COUNT] = {
    {&generator_owner, "standard_normal", call_standard_normal, NULL, 0, NULL},
    {&generator_owner, "normal", call_normal, NULL, 0, NULL},
    {&generator_owner, "random", call_random, NULL, 0, NULL},
    {&generator_owner, "uniform", call_uniform, NULL, 0, NULL},
    {&generator_owner, "standard_exponential", call_standard_exponential, NULL, 0, NULL},
    {&generator_owner, "exponential", call_exponential, NULL, 0, NULL},
    {&generator_owner, "integers", call_integers, NULL, 0, NULL},
    {&legacy_owner, "random_sample", call_legacy_random_sample, NULL, 0, NULL},
    {&legacy_owner, "standard_normal", call_legacy_standard_normal, NULL, 0, NULL},
};

// ------------------------------------------------------------ conversions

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

// `offset + factor * v` as NumPy's `random_normal` (loc, scale) and
// `random_uniform` (low, high - low) compute it, matching the wheels' FMA
// contraction per arch. `normal` always evaluates it (even when loc == 0.0 &&
// scale == 1.0) because `0.0 + 1.0 * (-0.0)` produces `+0.0`.
static inline double hk_affine(double factor, double v, double offset) {
#if defined(__aarch64__)
    return fma(factor, v, offset);
#else
    return offset + factor * v;
#endif
}

// ------------------------------------------------ random (f64, f32) / uniform (f64)
//
// These draws consume a fixed number of words per element: one uint64 for each
// double, one for each pair of floats. The three `*_words_*` functions below
// are therefore plain functions of a starting state: they fill from the word
// after `s` and return the state of the last word they used, touching neither
// the generator nor its uint32 cache. Element `i` of a draw is word `i` (or
// `i / 2`) of the stream whatever came before it, so any piece of a draw can be
// filled on its own from the state jumped ahead to its first word, which is how
// `draw_words` runs one draw on several threads.

// `offset + factor * v`, the parameters of the affine fills.
typedef struct {
    double offset;
    double factor;
} hk_affine_params;

// Fills the output of `words` words from the words after `s` and returns the
// last state. Every fill writes HK_WORD_BYTES per word. `params` is the fill's.
typedef hk_u128 (*hk_word_fill)(hk_u128 s, hk_u128 inc, void *out, size_t words, const void *params);

// Bytes of output one word gives: a double, or two floats.
#define HK_WORD_BYTES 8u

// The double that one word gives: `u` in [0, 1), or `low + range * u`.
static inline double hk_word_to_uniform(uint64_t word, bool affine, double low, double range) {
    const double u = hk_u64_to_double(word);
    return affine ? hk_affine(range, u, low) : u;
}

// The loop of `random` and `uniform` on float64, one word per element. `affine`
// is a constant at both calls, so each gets a loop without the test.
static inline __attribute__((always_inline)) HK_RANDOM_TARGET hk_u128 hk_fill_doubles(
    hk_u128 s, hk_u128 inc, double *out, size_t n, bool affine, double low, double range
) {
    size_t i = 0;
    if (n >= 4) {
        const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
        hk_pcg_lanes l = hk_lanes_after(s, inc);
        for (;;) {
            const uint64_t u0 = hk_pcg_output(l.s0);
            const uint64_t u1 = hk_pcg_output(l.s1);
            const uint64_t u2 = hk_pcg_output(l.s2);
            const uint64_t u3 = hk_pcg_output(l.s3);
#if defined(__aarch64__)
            const float64x2_t inv53 = vdupq_n_f64(1.0 / 9007199254740992.0);
            const uint64x2_t u01 = {u0, u1};
            const uint64x2_t u23 = {u2, u3};
            float64x2_t r01 = vmulq_f64(vcvtq_f64_u64(vshrq_n_u64(u01, 11)), inv53);
            float64x2_t r23 = vmulq_f64(vcvtq_f64_u64(vshrq_n_u64(u23, 11)), inv53);
            if (affine) {
                r01 = vfmaq_f64(vdupq_n_f64(low), r01, vdupq_n_f64(range));
                r23 = vfmaq_f64(vdupq_n_f64(low), r23, vdupq_n_f64(range));
            }
            vst1q_f64(&out[i], r01);
            vst1q_f64(&out[i + 2], r23);
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)u3, (long long)u2, (long long)u1, (long long)u0);
            // Bit 52 of (u >> 11) is bit 63 of u. Map the low 52 bits into
            // [0.5, 1.0) and subtract 0.5 when bit 63 is clear (exact by
            // Sterbenz's lemma for all 2^53 inputs).
            const __m256i q_lo = _mm256_and_si256(_mm256_srli_epi64(u, 11), _mm256_set1_epi64x(0x000fffffffffffffLL));
            const __m256d val = _mm256_castsi256_pd(_mm256_or_si256(q_lo, _mm256_set1_epi64x(0x3fe0000000000000LL)));
            const __m256d half = _mm256_blendv_pd(_mm256_set1_pd(0.5), _mm256_setzero_pd(), _mm256_castsi256_pd(u));
            __m256d r = _mm256_sub_pd(val, half);
            // Unfused mul+add matches NumPy's x86-64 SSE2 `random_uniform`.
            if (affine) r = _mm256_add_pd(_mm256_mul_pd(r, _mm256_set1_pd(range)), _mm256_set1_pd(low));
            _mm256_storeu_pd(&out[i], r);
#else
            out[i] = hk_word_to_uniform(u0, affine, low, range);
            out[i + 1] = hk_word_to_uniform(u1, affine, low, range);
            out[i + 2] = hk_word_to_uniform(u2, affine, low, range);
            out[i + 3] = hk_word_to_uniform(u3, affine, low, range);
#endif
            i += 4;
            if (i + 4 > n) break;
            hk_lanes_step(&l, c4);
        }
        s = l.s3;
    }
    for (; i < n; i++) out[i] = hk_word_to_uniform(hk_pcg_next_u64(&s, inc), affine, low, range);
    return s;
}

// One double in [0, 1) per word. An hk_word_fill without parameters.
static HK_RANDOM_TARGET hk_u128 random_words_f64(hk_u128 s, hk_u128 inc, void *data, size_t words,
                                                 const void *params) {
    (void)params;
    return hk_fill_doubles(s, inc, (double *)data, words, false, 0.0, 1.0);
}

// One double `low + range * u` per word. An hk_word_fill whose `params` is an
// hk_affine_params.
static HK_RANDOM_TARGET hk_u128 uniform_words_f64(hk_u128 s, hk_u128 inc, void *data, size_t words,
                                                  const void *params) {
    const hk_affine_params *p = (const hk_affine_params *)params;
    return hk_fill_doubles(s, inc, (double *)data, words, true, p->offset, p->factor);
}

// Two floats in [0, 1) per word, its low half first. An hk_word_fill without
// parameters.
static HK_RANDOM_TARGET hk_u128 random_words_f32(hk_u128 s, hk_u128 inc, void *data, size_t words,
                                                 const void *params) {
    (void)params;
    float *out = (float *)data;
    size_t i = 0;
    if (words >= 4) {
        const hk_u128 c4 = hk_mul128(inc, HK_PCG_MINC4);
        hk_pcg_lanes l = hk_lanes_after(s, inc);
        for (;;) {
            const uint64_t w0 = hk_pcg_output(l.s0);
            const uint64_t w1 = hk_pcg_output(l.s1);
            const uint64_t w2 = hk_pcg_output(l.s2);
            const uint64_t w3 = hk_pcg_output(l.s3);
            float *const to = out + 2 * i;
            // A 24-bit integer and its product with 2^-24 are both exact, so
            // how the conversion is made cannot change a bit. A word's low half
            // is the first of its two lanes on these little-endian machines.
#if defined(__aarch64__)
            const uint32x4_t u03 = vreinterpretq_u32_u64((uint64x2_t){w0, w1});
            const uint32x4_t u47 = vreinterpretq_u32_u64((uint64x2_t){w2, w3});
            vst1q_f32(to, vcvtq_n_f32_u32(vshrq_n_u32(u03, 8), 24));
            vst1q_f32(to + 4, vcvtq_n_f32_u32(vshrq_n_u32(u47, 8), 24));
#elif defined(__x86_64__)
            const __m256i u = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_srli_epi32(u, 8));
            _mm256_storeu_ps(to, _mm256_mul_ps(f, _mm256_set1_ps(1.0f / 16777216.0f)));
#else
            const uint64_t ws[4] = {w0, w1, w2, w3};
            for (int k = 0; k < 4; k++) {
                to[2 * k] = hk_u32_to_float((uint32_t)ws[k]);
                to[2 * k + 1] = hk_u32_to_float((uint32_t)(ws[k] >> 32));
            }
#endif
            i += 4;
            if (i + 4 > words) break;
            hk_lanes_step(&l, c4);
        }
        s = l.s3;
    }
    for (; i < words; i++) {
        const uint64_t w = hk_pcg_next_u64(&s, inc);
        out[2 * i] = hk_u32_to_float((uint32_t)w);
        out[2 * i + 1] = hk_u32_to_float((uint32_t)(w >> 32));
    }
    return s;
}

// Words in the blocks that threads claim: 64 KB of output, about 6 us of work,
// against at most 0.1 us for the jump to where a block starts.
#define HK_RANDOM_BLOCK_WORDS 8192u
// A draw has at least this many blocks for each thread. Only draws below the
// usual threshold, which tests make, get smaller blocks for it.
#define HK_RANDOM_BLOCKS_PER_THREAD 4u

// One draw that several threads fill. All of it but `next` is read only while
// they run.
typedef struct {
    // The state before the draw, and the stream's increment.
    hk_u128 state;
    hk_u128 inc;
    // The loop, and what it takes.
    hk_word_fill fill;
    const void *params;
    // The output, and its length in words.
    char *out;
    size_t words;
    // Words in a block, the last one excepted.
    size_t block;
    // The first word that no thread has claimed.
    _Atomic size_t next;
} hk_split_draw;

// Claim and fill blocks until none is left. A thread that is held up claims
// fewer, so the draw does not wait for a fixed share of it. An hk_pool_job_fn:
// it runs without the GIL and must not use Python or the generator.
static void split_draw_job(int tid, int n_threads, void *ctx) {
    (void)tid;
    (void)n_threads;
    hk_split_draw *draw = (hk_split_draw *)ctx;
    for (;;) {
        const size_t start = atomic_fetch_add_explicit(&draw->next, draw->block, memory_order_relaxed);
        if (start >= draw->words) return;
        const size_t left = draw->words - start;
        draw->fill(hk_pcg_jump(draw->state, draw->inc, start), draw->inc, draw->out + start * HK_WORD_BYTES,
                   left < draw->block ? left : draw->block, draw->params);
    }
}

// Run `fill` over the `words` words after `s`, on the pool's threads when there
// are enough words, and return the last state. The caller holds the generator's
// lock and not the GIL.
//
// When another caller has the pool, this thread fills the draw alone. Programs
// give each of their Python threads a Generator of its own to draw in parallel,
// and waiting for the pool would make those threads take turns.
static hk_u128 draw_words(hk_u128 s, hk_u128 inc, hk_word_fill fill, void *out, size_t words, const void *params) {
    const int threads = hk_choose_threads(words, words, HK_PAR_MIN_RANDOM, HK_PAR_CHUNK_RANDOM);
    if (threads <= 1) return fill(s, inc, out, words, params);

    const size_t most = words / ((size_t)threads * HK_RANDOM_BLOCKS_PER_THREAD);
    hk_split_draw draw = {
        .state = s, .inc = inc, .fill = fill, .params = params, .out = (char *)out, .words = words,
        .block = most >= HK_RANDOM_BLOCK_WORDS ? HK_RANDOM_BLOCK_WORDS : most > 0 ? most : 1,
    };
    atomic_init(&draw.next, 0);
    // The pool clears this thread's floating-point status. Put it back, with what
    // the threads raised, which is what the loop leaves behind on one thread.
    const unsigned int flags_before = hk_hw_flags_read();
    unsigned int flags_raised = 0;
    if (hk_pool->try_dispatch_nogil(threads, split_draw_job, &draw, &flags_raised) == HK_POOL_BUSY) {
        return fill(s, inc, out, words, params);
    }
    hk_hw_flags_raise(flags_before | flags_raised);
    return hk_pcg_jump(s, inc, words);
}

// A draw of one double per word: `Generator.random` on float64, and
// `Generator.uniform`.
static void draw_doubles(hk_pcg64_state *st, hk_word_fill fill, double *out, size_t n, const void *params) {
    st->pcg_state->state = draw_words(st->pcg_state->state, st->pcg_state->inc, fill, out, n, params);
}

// `Generator.random` on float32: the cached half of an earlier word first, then
// whole words, then the low half of one more when an element is left over.
// `uinteger` ends as the high half of the last word drawn whether or not it has
// been used, which is what NumPy leaves there; a draw that needs no new word
// leaves it alone.
static void random_pcg64_f32(hk_pcg64_state *st, float *out, size_t n) {
    hk_u128 s = st->pcg_state->state;
    const hk_u128 inc = st->pcg_state->inc;
    if (n > 0 && st->has_uint32) {
        *out++ = hk_u32_to_float(hk_pcg_next_u32(&s, inc, &st->has_uint32, &st->uinteger));
        n--;
    }
    const size_t words = n / 2;
    if (words > 0) {
        s = draw_words(s, inc, random_words_f32, out, words, NULL);
        st->uinteger = (uint32_t)(hk_pcg_output(s) >> 32);
    }
    if (n % 2 != 0) {
        out[n - 1] = hk_u32_to_float(hk_pcg_next_u32(&s, inc, &st->has_uint32, &st->uinteger));
    }
    st->pcg_state->state = s;
}

// ------------------------------------------------ standard_normal / normal (f64)

// Exact scalar Ziggurat slow path (wedge and tail rejections, 1.5% of draws).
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
        out[i] = hk_affine(scale, z, loc);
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
                    out[out_i++] = hk_affine(scale, zk, loc);
                } else {
                    s = ss[k];
                    zk = hk_ziggurat_slow(uk, xk, &s, inc);
                    out[out_i++] = hk_affine(scale, zk, loc);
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

// Scalar float32 Ziggurat draws, for a rejected cached half and the last few items.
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

// ------------------------------------------------ Ziggurat draws with cheap rejections
//
// The loops of standard_exponential (f64, f32), exponential (f64) and
// standard_normal (f32). A batch is one step of the four PCG64 lanes. Every lane
// of it is stored, and the output then moves on by the accepted lanes in front
// of the first rejection.
//
// A wedge uses exactly one more word, whether it keeps the value or not, and the
// exponential tail does too. So the state after a rejection is known before the
// wedge is decided, and the decision only says whether the output moves on by
// one. Neither the next batch nor the branch predictor waits for `exp`. Only the
// normal tail, which can use any number of words, runs NumPy's loop.
// docs/random-design.md has the timings.

// One layer of a Ziggurat table: the acceptance threshold and the step width,
// side by side so that one load fetches both.
typedef struct {
    uint64_t k;
    double w;
} hk_zig_pair;

typedef struct {
    uint32_t k;
    float w;
} hk_zig_pair_f;

// Copies of the frozen tables in pairs, written once by prepare_zig_pairs().
static hk_zig_pair exponential_pairs[256];
static hk_zig_pair_f exponential_pairs_f[256];
static hk_zig_pair_f normal_pairs_f[256];

// Fill the pair tables from ziggurat_tables.h.
static void prepare_zig_pairs(void) {
    for (int i = 0; i < 256; i++) {
        exponential_pairs[i] = (hk_zig_pair){hk_zig_ke[i], hk_zig_we[i]};
        exponential_pairs_f[i] = (hk_zig_pair_f){hk_zig_ke_f[i], hk_zig_we_f[i]};
        normal_pairs_f[i] = (hk_zig_pair_f){hk_zig_ki_f[i], hk_zig_wi_f[i]};
    }
}

// Whether the wedge of layer `idx` > 0 keeps `x`, given the uniform `v`.
static inline bool hk_exponential_wedge(uint64_t idx, double x, double v) {
    const double f0 = hk_zig_fe[idx];
    return hk_wedge_y(hk_zig_fe[idx - 1] - f0, v, f0) < exp(-x);
}

static inline bool hk_exponential_wedge_f(uint32_t idx, float x, float v) {
    const float f0 = hk_zig_fe_f[idx];
    return hk_wedge_y_f(hk_zig_fe_f[idx - 1] - f0, v, f0) < expf(-x);
}

static inline bool hk_normal_wedge_f(uint32_t idx, float x, float v) {
    const float f0 = hk_zig_fi_f[idx];
    const double xd = (double)x;
    return (double)hk_wedge_y_f(hk_zig_fi_f[idx - 1] - f0, v, f0) < exp(-0.5 * xd * xd);
}

// One exponential draw, NumPy's `random_standard_exponential`.
static double hk_exponential_draw(hk_u128 *s, hk_u128 inc) {
    for (;;) {
        const uint64_t u = hk_pcg_next_u64(s, inc);
        const uint64_t idx = (u >> 3) & 0xffULL;
        const uint64_t r = u >> 11;
        const double x = (double)r * hk_zig_we[idx];
        if (r < hk_zig_ke[idx]) return x;
        const double v = hk_u64_to_double(hk_pcg_next_u64(s, inc));
        if (idx == 0) return HK_ZIG_EXP_R - log1p(-v);
        if (hk_exponential_wedge(idx, x, v)) return x;
    }
}

// One float32 exponential draw, NumPy's `random_standard_exponential_f`.
static float hk_exponential_draw_f(hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache) {
    for (;;) {
        const uint32_t u = hk_pcg_next_u32(s, inc, has_u32, u32_cache);
        const uint32_t idx = (u >> 1) & 0xffU;
        const uint32_t r = u >> 9;
        const float x = (float)r * hk_zig_we_f[idx];
        if (r < hk_zig_ke_f[idx]) return x;
        const float v = hk_u32_to_float(hk_pcg_next_u32(s, inc, has_u32, u32_cache));
        if (idx == 0) return HK_ZIG_EXP_R_F - log1pf(-v);
        if (hk_exponential_wedge_f(idx, x, v)) return x;
    }
}

// Convert the words `u0` to `u3` to exponential values, times `scale` when
// `scaled`, and store all four at `out`. Returns how many come before the first
// rejection, 4 when there is none.
static inline __attribute__((always_inline)) HK_RANDOM_TARGET unsigned hk_exponential_batch(
    uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3, double *out, bool scaled, double scale
) {
    const hk_zig_pair *const p0 = &exponential_pairs[(u0 >> 3) & 0xffULL];
    const hk_zig_pair *const p1 = &exponential_pairs[(u1 >> 3) & 0xffULL];
    const hk_zig_pair *const p2 = &exponential_pairs[(u2 >> 3) & 0xffULL];
    const hk_zig_pair *const p3 = &exponential_pairs[(u3 >> 3) & 0xffULL];
#if defined(__aarch64__)
    const uint64x2_t t0 = vld1q_u64((const uint64_t *)p0);
    const uint64x2_t t1 = vld1q_u64((const uint64_t *)p1);
    const uint64x2_t t2 = vld1q_u64((const uint64_t *)p2);
    const uint64x2_t t3 = vld1q_u64((const uint64_t *)p3);
    const float64x2_t w01 = vreinterpretq_f64_u64(vzip2q_u64(t0, t1));
    const float64x2_t w23 = vreinterpretq_f64_u64(vzip2q_u64(t2, t3));
    const uint64x2_t u01 = {u0, u1};
    const uint64x2_t u23 = {u2, u3};
    const uint64x2_t r01 = vshrq_n_u64(u01, 11);
    const uint64x2_t r23 = vshrq_n_u64(u23, 11);
    float64x2_t x01 = vmulq_f64(vcvtq_f64_u64(r01), w01);
    float64x2_t x23 = vmulq_f64(vcvtq_f64_u64(r23), w23);
    if (scaled) {
        x01 = vmulq_f64(x01, vdupq_n_f64(scale));
        x23 = vmulq_f64(x23, vdupq_n_f64(scale));
    }
    vst1q_f64(out, x01);
    vst1q_f64(out + 2, x23);
    const uint64x2_t bad01 = vcgeq_u64(r01, vzip1q_u64(t0, t1));
    const uint64x2_t bad23 = vcgeq_u64(r23, vzip1q_u64(t2, t3));
    const uint32x4_t bad = vuzp1q_u32(vreinterpretq_u32_u64(bad01), vreinterpretq_u32_u64(bad23));
    // Sixteen bits for each lane, the first lane lowest.
    const uint64_t bits = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(bad)), 0);
    return bits == 0 ? 4U : (unsigned)__builtin_ctzll(bits) >> 4;
#elif defined(__x86_64__)
    const __m256i u = _mm256_set_epi64x((long long)u3, (long long)u2, (long long)u1, (long long)u0);
    const __m256i t02 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p0)), _mm_loadu_si128((const __m128i *)p2), 1);
    const __m256i t13 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p1)), _mm_loadu_si128((const __m128i *)p3), 1);
    const __m256i k = _mm256_unpacklo_epi64(t02, t13);
    const __m256d w = _mm256_castsi256_pd(_mm256_unpackhi_epi64(t02, t13));
    const __m256i r = _mm256_srli_epi64(u, 11);
    // Exact conversion of the 53-bit r: its low 52 bits placed in [2^52, 2^53),
    // less 2^52 when bit 52 of r, which is bit 63 of u, is clear.
    const __m256i low = _mm256_and_si256(r, _mm256_set1_epi64x(0x000fffffffffffffLL));
    const __m256d up = _mm256_castsi256_pd(_mm256_or_si256(low, _mm256_set1_epi64x(0x4330000000000000LL)));
    const __m256d less = _mm256_blendv_pd(_mm256_set1_pd(4503599627370496.0), _mm256_setzero_pd(),
                                          _mm256_castsi256_pd(u));
    __m256d x = _mm256_mul_pd(_mm256_sub_pd(up, less), w);
    if (scaled) x = _mm256_mul_pd(x, _mm256_set1_pd(scale));
    _mm256_storeu_pd(out, x);
    // Both sides are below 2^53, so the signed compare is exact.
    const unsigned good = (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(k, r)));
    return good == 0xFU ? 4U : (unsigned)__builtin_ctz(~good);
#else
    const uint64_t us[4] = {u0, u1, u2, u3};
    const hk_zig_pair *const ps[4] = {p0, p1, p2, p3};
    unsigned good = 4;
    for (unsigned k = 4; k-- > 0;) {
        const double x = (double)(us[k] >> 11) * ps[k]->w;
        out[k] = scaled ? scale * x : x;
        if ((us[k] >> 11) >= ps[k]->k) good = k;
    }
    return good;
#endif
}

// Convert the eight uint32 values of the words `w0` to `w3`, low halves first, to
// float32 exponential or normal values and store all eight at `out`. Returns how
// many come before the first rejection, 8 when there is none.
static inline __attribute__((always_inline)) HK_RANDOM_TARGET unsigned hk_zig_batch_f(
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, float *out, bool exponential
) {
    const hk_zig_pair_f *const pairs = exponential ? exponential_pairs_f : normal_pairs_f;
    const unsigned shift = exponential ? 1 : 0;
    const hk_zig_pair_f *const p0 = &pairs[(w0 >> shift) & 0xffULL];
    const hk_zig_pair_f *const p1 = &pairs[(w0 >> (32 + shift)) & 0xffULL];
    const hk_zig_pair_f *const p2 = &pairs[(w1 >> shift) & 0xffULL];
    const hk_zig_pair_f *const p3 = &pairs[(w1 >> (32 + shift)) & 0xffULL];
    const hk_zig_pair_f *const p4 = &pairs[(w2 >> shift) & 0xffULL];
    const hk_zig_pair_f *const p5 = &pairs[(w2 >> (32 + shift)) & 0xffULL];
    const hk_zig_pair_f *const p6 = &pairs[(w3 >> shift) & 0xffULL];
    const hk_zig_pair_f *const p7 = &pairs[(w3 >> (32 + shift)) & 0xffULL];
#if defined(__aarch64__)
    const uint32x4_t t01 = vcombine_u32(vld1_u32((const uint32_t *)p0), vld1_u32((const uint32_t *)p1));
    const uint32x4_t t23 = vcombine_u32(vld1_u32((const uint32_t *)p2), vld1_u32((const uint32_t *)p3));
    const uint32x4_t t45 = vcombine_u32(vld1_u32((const uint32_t *)p4), vld1_u32((const uint32_t *)p5));
    const uint32x4_t t67 = vcombine_u32(vld1_u32((const uint32_t *)p6), vld1_u32((const uint32_t *)p7));
    const float32x4_t wlo = vreinterpretq_f32_u32(vuzp2q_u32(t01, t23));
    const float32x4_t whi = vreinterpretq_f32_u32(vuzp2q_u32(t45, t67));
    const uint32x4_t ulo = vreinterpretq_u32_u64((uint64x2_t){w0, w1});
    const uint32x4_t uhi = vreinterpretq_u32_u64((uint64x2_t){w2, w3});
    const uint32x4_t rlo = vshrq_n_u32(ulo, 9);
    const uint32x4_t rhi = vshrq_n_u32(uhi, 9);
    uint32x4_t xlo = vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_u32(rlo), wlo));
    uint32x4_t xhi = vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_u32(rhi), whi));
    if (!exponential) {
        const uint32x4_t mask_sign = vdupq_n_u32(0x100U);
        xlo = veorq_u32(xlo, vshlq_n_u32(vandq_u32(ulo, mask_sign), 23));
        xhi = veorq_u32(xhi, vshlq_n_u32(vandq_u32(uhi, mask_sign), 23));
    }
    vst1q_u32((uint32_t *)out, xlo);
    vst1q_u32((uint32_t *)out + 4, xhi);
    const uint16x4_t badlo = vmovn_u32(vcgeq_u32(rlo, vuzp1q_u32(t01, t23)));
    const uint16x4_t badhi = vmovn_u32(vcgeq_u32(rhi, vuzp1q_u32(t45, t67)));
    // Eight bits for each lane, the first lane lowest.
    const uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(badlo, badhi))), 0);
    return bits == 0 ? 8U : (unsigned)__builtin_ctzll(bits) >> 3;
#elif defined(__x86_64__)
    const __m128i t01 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p0), _mm_loadl_epi64((const __m128i *)p1));
    const __m128i t23 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p2), _mm_loadl_epi64((const __m128i *)p3));
    const __m128i t45 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p4), _mm_loadl_epi64((const __m128i *)p5));
    const __m128i t67 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)p6), _mm_loadl_epi64((const __m128i *)p7));
    const __m256 t0145 = _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(t01), t45, 1));
    const __m256 t2367 = _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(t23), t67, 1));
    const __m256i k = _mm256_castps_si256(_mm256_shuffle_ps(t0145, t2367, _MM_SHUFFLE(2, 0, 2, 0)));
    const __m256 w = _mm256_shuffle_ps(t0145, t2367, _MM_SHUFFLE(3, 1, 3, 1));
    const __m256i u = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
    const __m256i r = _mm256_srli_epi32(u, 9);
    __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(r), w);
    if (!exponential) {
        const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x100)), 23);
        x = _mm256_xor_ps(x, _mm256_castsi256_ps(sign));
    }
    _mm256_storeu_ps(out, x);
    // Both sides are below 2^23, so the signed compare is exact.
    const unsigned good = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(k, r)));
    return good == 0xFFU ? 8U : (unsigned)__builtin_ctz(~good);
#else
    const uint64_t ws[4] = {w0, w1, w2, w3};
    const hk_zig_pair_f *const ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    unsigned good = 8;
    for (unsigned k = 8; k-- > 0;) {
        const uint32_t u = (uint32_t)(ws[k >> 1] >> (32 * (k & 1)));
        const float x = (float)(u >> 9) * ps[k]->w;
        out[k] = exponential ? x : hk_bits_to_float(hk_float_to_bits(x) | ((u & 0x100U) << 23));
        if ((u >> 9) >= ps[k]->k) good = k;
    }
    return good;
#endif
}

// The loop of `standard_exponential` and `exponential` on float64. `scaled` is a
// constant at both calls, so each gets a loop without the test.
static inline __attribute__((always_inline)) HK_RANDOM_TARGET void hk_fill_exponential(
    hk_pcg128_state *pcg, double *out, size_t n, bool scaled, double scale
) {
    hk_u128 s = pcg->state;
    const hk_u128 inc = pcg->inc;
    const hk_pcg_jumps jumps = hk_jumps_of(inc);
    size_t i = 0;
    while (i + 4 <= n) {
        hk_pcg_lanes l = hk_lanes_jump(s, &jumps);
        for (;;) {
            const uint64_t u0 = hk_pcg_output(l.s0);
            const uint64_t u1 = hk_pcg_output(l.s1);
            const uint64_t u2 = hk_pcg_output(l.s2);
            const uint64_t u3 = hk_pcg_output(l.s3);
            const unsigned good = hk_exponential_batch(u0, u1, u2, u3, out + i, scaled, scale);
            if (__builtin_expect(good == 4, 1)) {
                i += 4;
                if (i + 4 > n) {
                    s = l.s3;
                    break;
                }
                hk_lanes_step(&l, jumps.c4);
                continue;
            }
            // Lane `good` is rejected and takes the word after its own, which
            // for the last lane is the first of the next batch.
            const hk_u128 s4 = hk_mul128(l.s0, HK_PCG_A4) + jumps.c4;
            const hk_u128 states[5] = {l.s0, l.s1, l.s2, l.s3, s4};
            const uint64_t words[5] = {u0, u1, u2, u3, hk_pcg_output(s4)};
            const uint64_t u = words[good];
            const uint64_t idx = (u >> 3) & 0xffULL;
            const double v = hk_u64_to_double(words[good + 1]);
            s = states[good + 1];
            i += good;
            if (__builtin_expect(idx == 0, 0)) {
                const double x = HK_ZIG_EXP_R - log1p(-v);
                out[i++] = scaled ? scale * x : x;
            } else {
                // out[i] holds the value already, scaled. The wedge needs it unscaled.
                i += hk_exponential_wedge(idx, (double)(u >> 11) * hk_zig_we[idx], v);
            }
            break;
        }
    }
    for (; i < n; i++) {
        const double x = hk_exponential_draw(&s, inc);
        out[i] = scaled ? scale * x : x;
    }
    pcg->state = s;
}

// `Generator.standard_exponential` on float64. Uses whole words only, so the
// cached half word of the generator stays as it is.
static HK_RANDOM_TARGET void standard_exponential_pcg64_f64(hk_pcg128_state *pcg, double *out, size_t n) {
    hk_fill_exponential(pcg, out, n, false, 1.0);
}

// `Generator.exponential`: `scale * x`, as NumPy's `random_exponential`.
static HK_RANDOM_TARGET void exponential_pcg64_f64(hk_pcg128_state *pcg, double *out, size_t n, double scale) {
    hk_fill_exponential(pcg, out, n, true, scale);
}

// One float32 draw of either kind, from the cached half word when there is one.
static inline float hk_zig_draw_f(hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache, bool exponential) {
    if (exponential) return hk_exponential_draw_f(s, inc, has_u32, u32_cache);
    float x;
    hk_ziggurat_scalar_tail_f(s, inc, has_u32, u32_cache, &x, 1);
    return x;
}

// The loop of `standard_normal` and `standard_exponential` on float32. Leaves
// `state`, `has_uint32` and `uinteger` as NumPy does. `exponential` is a constant
// at both calls, so each gets a loop without the test.
static inline __attribute__((always_inline)) HK_RANDOM_TARGET void hk_fill_zig_f(
    hk_pcg64_state *st, float *out, size_t n, bool exponential
) {
    hk_u128 s = st->pcg_state->state;
    const hk_u128 inc = st->pcg_state->inc;
    int has_u32 = st->has_uint32;
    uint32_t u32_cache = st->uinteger;
    const hk_pcg_jumps jumps = hk_jumps_of(inc);
    const hk_zig_pair_f *const pairs = exponential ? exponential_pairs_f : normal_pairs_f;
    const unsigned shift = exponential ? 1 : 0;
    size_t i = 0;
    // One element for a cached half and eight for the batch.
    while (i + 9 <= n) {
        // A rejection leaves a cached half as often as not. Its value is made in
        // any case and only kept, by moving the output on, if there is a half.
        const hk_zig_pair_f cached = pairs[(u32_cache >> shift) & 0xffU];
        if (__builtin_expect((has_u32 != 0) & ((u32_cache >> 9) >= cached.k), 0)) {
            out[i++] = hk_zig_draw_f(&s, inc, &has_u32, &u32_cache, exponential);
            continue;
        }
        const float half = (float)(u32_cache >> 9) * cached.w;
        out[i] = exponential ? half : hk_bits_to_float(hk_float_to_bits(half) | ((u32_cache & 0x100U) << 23));
        i += has_u32 != 0;
        has_u32 = 0;

        hk_pcg_lanes l = hk_lanes_jump(s, &jumps);
        for (;;) {
            const uint64_t w0 = hk_pcg_output(l.s0);
            const uint64_t w1 = hk_pcg_output(l.s1);
            const uint64_t w2 = hk_pcg_output(l.s2);
            const uint64_t w3 = hk_pcg_output(l.s3);
            const unsigned good = hk_zig_batch_f(w0, w1, w2, w3, out + i, exponential);
            if (__builtin_expect(good == 8, 1)) {
                i += 8;
                if (i + 8 > n) {
                    s = l.s3;
                    u32_cache = (uint32_t)(w3 >> 32);
                    break;
                }
                hk_lanes_step(&l, jumps.c4);
                continue;
            }
            // Value `good` is rejected and takes the one after its own, which for
            // the last is the first of the next batch.
            const hk_u128 s4 = hk_mul128(l.s0, HK_PCG_A4) + jumps.c4;
            const hk_u128 states[5] = {l.s0, l.s1, l.s2, l.s3, s4};
            const uint64_t words[5] = {w0, w1, w2, w3, hk_pcg_output(s4)};
            const uint32_t u = (uint32_t)(words[good >> 1] >> (32 * (good & 1)));
            const uint32_t idx = (u >> shift) & 0xffU;
            i += good;
            const bool normal_tail = !exponential && idx == 0;
            // The last value used: the rejected one itself before a normal tail,
            // which goes on drawing from there, and the next one otherwise.
            const unsigned last = normal_tail ? good : good + 1;
            s = states[last >> 1];
            u32_cache = (uint32_t)(words[last >> 1] >> 32);
            has_u32 = (last & 1) == 0;
            if (__builtin_expect(normal_tail, 0)) {
                out[i] = hk_ziggurat_slow_f(u, fabsf(out[i]), &s, inc, &has_u32, &u32_cache);
                i++;
                break;
            }
            const float v = hk_u32_to_float((uint32_t)(words[last >> 1] >> (32 * (last & 1))));
            if (exponential && __builtin_expect(idx == 0, 0)) {
                out[i++] = HK_ZIG_EXP_R_F - log1pf(-v);
            } else {
                i += exponential ? hk_exponential_wedge_f(idx, out[i], v) : hk_normal_wedge_f(idx, out[i], v);
            }
            break;
        }
    }
    for (; i < n; i++) out[i] = hk_zig_draw_f(&s, inc, &has_u32, &u32_cache, exponential);
    st->pcg_state->state = s;
    st->has_uint32 = has_u32;
    st->uinteger = u32_cache;
}

// `Generator.standard_normal` on float32, signed zeros included.
static HK_RANDOM_TARGET void standard_normal_pcg64_f32(hk_pcg64_state *st, float *out, size_t n) {
    hk_fill_zig_f(st, out, n, false);
}

// `Generator.standard_exponential` on float32.
static HK_RANDOM_TARGET void standard_exponential_pcg64_f32(hk_pcg64_state *st, float *out, size_t n) {
    hk_fill_zig_f(st, out, n, true);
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

// Parse a scalar parameter: `loc` and `scale` of `Generator.normal`, `low` and
// `high` of `Generator.uniform`, `scale` of `Generator.exponential`.
static bool parse_float_scalar(PyObject *obj, double *out) {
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

// Where a draw goes: a new array of `ndim` and `dims`, or the caller's `out`.
typedef struct {
    int ndim;
    npy_intp dims[NPY_MAXDIMS];
    npy_intp total;
    PyArrayObject *out;
} hk_draw_target;

// Read `size` into `target`, for a method without `out=`. `size` is the bound
// argument, NULL when absent.
static bool parse_new_target(PyObject *size, npy_intp min_n, hk_draw_target *target) {
    target->out = NULL;
    if (size == NULL || size == Py_None) HK_DECLINE(false);
    if (!parse_shape(size, target->dims, &target->ndim, &target->total)) HK_DECLINE(false);
    if (target->total < min_n) HK_DECLINE(false);
    return true;
}

// Read `size` and `out` into `target`, for a method that has both.
static bool parse_output_target(PyObject *size, PyObject *out, int target_type, npy_intp min_n,
                                hk_draw_target *target) {
    if (out == NULL || out == Py_None) return parse_new_target(size, min_n, target);
    if (!PyArray_CheckExact(out)) HK_DECLINE(false);
    PyArrayObject *out_arr = (PyArrayObject *)out;
    if (PyArray_TYPE(out_arr) != target_type) HK_DECLINE(false);
    if (!PyArray_ISWRITEABLE(out_arr) || !PyArray_ISALIGNED(out_arr) || !PyArray_ISNOTSWAPPED(out_arr)) {
        HK_DECLINE(false);
    }
    // NumPy fills both C- and F-contiguous outputs sequentially in flat memory order.
    if (!PyArray_IS_C_CONTIGUOUS(out_arr) && !PyArray_IS_F_CONTIGUOUS(out_arr)) HK_DECLINE(false);
    if (PyArray_NDIM(out_arr) <= 0) HK_DECLINE(false);
    target->total = PyArray_SIZE(out_arr);
    if (size != NULL && size != Py_None) {
        if (!parse_shape(size, target->dims, &target->ndim, &target->total)) HK_DECLINE(false);
        if (target->ndim != PyArray_NDIM(out_arr)) HK_DECLINE(false);
        const npy_intp *od = PyArray_DIMS(out_arr);
        for (int i = 0; i < target->ndim; i++) {
            if (target->dims[i] != od[i]) HK_DECLINE(false);
        }
    }
    if (target->total < min_n) HK_DECLINE(false);
    target->out = out_arr;
    return true;
}

// The state that `self`, an exact Generator, draws from. NumPy copies the
// `bitgen_t` of the bit generator into the Generator when it is made, and draws
// from that copy. `_bit_generator` is a public attribute, so a program can
// replace it, and NumPy then goes on drawing from the first one.
static const void *generator_draws_from(PyObject *self) {
    return ((const bitgen_t *)((const char *)self + generator_bitgen_offset))->state;
}

// Verify exact PCG64 BitGenerator, capsule function pointers, that `self` draws
// from it, and fetch lock.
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
    if (st->pcg_state == NULL || generator_draws_from(self) != st) {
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

// Acquire `lock`, a bit generator's. Returns false with an exception set on
// failure: a signal handler can raise while this thread waits, KeyboardInterrupt
// for one, and NumPy lets that reach the caller.
static bool acquire_generator_lock(PyObject *lock) {
    PyObject *acq = PyObject_CallMethodNoArgs(lock, str_acquire);
    if (acq == NULL) return false;
    Py_DECREF(acq);
    return true;
}

// Release `lock`. Returns false with exception set on failure.
static bool release_generator_lock(PyObject *lock) {
    PyObject *rel = PyObject_CallMethodNoArgs(lock, str_release);
    if (rel == NULL) return false;
    Py_DECREF(rel);
    return true;
}

// Make the output of a draw, a new array or the caller's, and acquire `lock`.
// Returns NULL without the lock, to decline or with an exception set.
static PyObject *begin_draw(const hk_draw_target *target, int type_num, PyObject *lock) {
    PyObject *result = target->out != NULL
        ? Py_NewRef((PyObject *)target->out)
        : PyArray_SimpleNew(target->ndim, target->dims, type_num);
    if (result == NULL) HK_DECLINE(NULL);
    if (!acquire_generator_lock(lock)) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}

// Release `lock`, count the draw as `kernel` and return `result`, or NULL with
// the exception that releasing the lock raised.
static PyObject *end_draw(PyObject *result, PyObject *lock, hk_kernel kernel) {
    if (!release_generator_lock(lock)) {
        Py_DECREF(result);
        return NULL;
    }
    hk_take(kernel);
    return result;
}

// Check again, with the lock held, what `self` draws from, since another thread
// may have given it another generator during the wait. Returns false without the
// lock, to decline or with an exception set.
static bool check_after_wait(PyObject *self, const hk_pcg64_ctx *ctx) {
    if (generator_draws_from(self) == ctx->state) return true;
    release_generator_lock(ctx->lock); // an exception is the caller's to see
    HK_DECLINE(false);
}

// Fills `n` elements at `data` from the stream of `st` and leaves `st` as NumPy
// would. Runs with the generator's lock held and without the GIL. `params` is
// what the method's `try_*` function passed to `serve_draw`.
typedef void (*hk_draw_fill)(hk_pcg64_state *st, void *data, size_t n, const void *params);

// Serve a parsed draw of element type `type_num`: check that `self` draws from
// PCG64, make the output, run `fill` under the lock and count it as `kernel`.
// Returns NULL to decline, or with an exception set when acquiring or releasing
// the lock raised one.
static PyObject *serve_draw(PyObject *self, const hk_draw_target *target, int type_num,
                            hk_draw_fill fill, const void *params, hk_kernel kernel) {
    hk_pcg64_ctx ctx;
    if (!extract_pcg64_ctx(self, &ctx)) HK_DECLINE(NULL);

    PyObject *result = begin_draw(target, type_num, ctx.lock);
    if (result != NULL && !check_after_wait(self, &ctx)) Py_CLEAR(result);
    if (result != NULL) {
        void *data = PyArray_DATA((PyArrayObject *)result);
        Py_BEGIN_ALLOW_THREADS
        fill(ctx.state, data, (size_t)target->total, params);
        Py_END_ALLOW_THREADS
        result = end_draw(result, ctx.lock, kernel);
    }
    release_pcg64_ctx(&ctx);
    return result;
}

// Check that the first positional argument is an exact Generator and bind the
// rest to `names`; an absent argument is NULL in `bound`.
static bool bind_method(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                        const char *const *names, int count, PyObject **bound) {
    if (nargs < 1) HK_DECLINE(false);
    if (Py_TYPE(args[0]) != generator_type) HK_DECLINE(false);
    if (!hk_bind_arguments(args + 1, nargs - 1, kwnames, names, count, count, bound)) HK_DECLINE(false);
    return true;
}

static void fill_standard_normal_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    (void)params;
    standard_normal_pcg64_f64(st->pcg_state, (double *)data, n);
}

static void fill_standard_normal_f32(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    (void)params;
    standard_normal_pcg64_f32(st, (float *)data, n);
}

static void fill_normal_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    const hk_affine_params *p = (const hk_affine_params *)params;
    normal_pcg64_f64(st->pcg_state, (double *)data, n, p->offset, p->factor);
}

static void fill_random_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    draw_doubles(st, random_words_f64, (double *)data, n, params);
}

static void fill_random_f32(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    (void)params;
    random_pcg64_f32(st, (float *)data, n);
}

static void fill_uniform_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    draw_doubles(st, uniform_words_f64, (double *)data, n, params);
}

static void fill_standard_exponential_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    (void)params;
    standard_exponential_pcg64_f64(st->pcg_state, (double *)data, n);
}

static void fill_standard_exponential_f32(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    (void)params;
    standard_exponential_pcg64_f32(st, (float *)data, n);
}

// `params` is the scale, a double.
static void fill_exponential_f64(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    exponential_pcg64_f64(st->pcg_state, (double *)data, n, *(const double *)params);
}

// Serve a method that has `size`, `dtype` and `out`: the fill of float64 or of
// float32 is run by the element type. The three objects are bound arguments,
// NULL when absent. Returns NULL to decline.
static PyObject *serve_typed_draw(PyObject *self, PyObject *size, PyObject *dtype, PyObject *out, npy_intp min_n,
                                  hk_draw_fill fill_f64, hk_kernel kernel_f64,
                                  hk_draw_fill fill_f32, hk_kernel kernel_f32) {
    bool is_f64;
    if (is_native_float64(dtype)) {
        is_f64 = true;
    } else if (is_native_float32(dtype)) {
        is_f64 = false;
    } else {
        HK_DECLINE(NULL);
    }
    const int type_num = is_f64 ? NPY_DOUBLE : NPY_FLOAT;
    hk_draw_target target;
    if (!parse_output_target(size, out, type_num, min_n, &target)) HK_DECLINE(NULL);
    return serve_draw(self, &target, type_num, is_f64 ? fill_f64 : fill_f32, NULL,
                      is_f64 ? kernel_f64 : kernel_f32);
}

// Try to serve `method(size, dtype, out)`, the signature `standard_normal` and
// `random` share. Returns NULL to decline.
static PyObject *try_typed_draw(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, npy_intp min_n,
                                hk_draw_fill fill_f64, hk_kernel kernel_f64,
                                hk_draw_fill fill_f32, hk_kernel kernel_f32) {
    PyObject *bound[SN_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, SN_PARAMS, SN_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    return serve_typed_draw(args[0], bound[SN_SIZE], bound[SN_DTYPE], bound[SN_OUT], min_n,
                            fill_f64, kernel_f64, fill_f32, kernel_f32);
}

// Try to serve a `Generator.standard_exponential` call. Returns NULL to decline.
static PyObject *try_standard_exponential(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[SE_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, SE_PARAMS, SE_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    // NumPy draws with the Ziggurat only when `method == 'zig'`, and by inverting
    // the distribution function for anything else.
    PyObject *method = bound[SE_METHOD];
    if (method != NULL
        && (!PyUnicode_CheckExact(method) || PyUnicode_CompareWithASCIIString(method, "zig") != 0)) {
        HK_DECLINE(NULL);
    }
    return serve_typed_draw(args[0], bound[SE_SIZE], bound[SE_DTYPE], bound[SE_OUT], STANDARD_EXPONENTIAL_MIN_N,
                            fill_standard_exponential_f64, HK_STANDARD_EXPONENTIAL_F64,
                            fill_standard_exponential_f32, HK_STANDARD_EXPONENTIAL_F32);
}

// Try to serve a `Generator.exponential` call. Returns NULL to decline.
static PyObject *try_exponential(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[EXPO_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, EXPO_PARAMS, EXPO_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    double scale = 1.0;
    if (bound[EXPO_SCALE] != NULL && !parse_float_scalar(bound[EXPO_SCALE], &scale)) HK_DECLINE(NULL);
    // As for `normal`, NumPy raises ValueError when the sign bit of scale is set,
    // -0.0 included, and an infinite or NaN scale is left to it.
    if (!isfinite(scale) || signbit(scale)) HK_DECLINE(NULL);
    hk_draw_target target;
    if (!parse_new_target(bound[EXPO_SIZE], EXPONENTIAL_MIN_N, &target)) HK_DECLINE(NULL);
    return serve_draw(args[0], &target, NPY_DOUBLE, fill_exponential_f64, &scale, HK_EXPONENTIAL_F64);
}

// Try to serve a `Generator.normal` call. Returns NULL to decline.
static PyObject *try_normal(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[NORM_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, NORM_PARAMS, NORM_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    double loc = 0.0;
    double scale = 1.0;
    if (bound[NORM_LOC] != NULL && !parse_float_scalar(bound[NORM_LOC], &loc)) HK_DECLINE(NULL);
    if (bound[NORM_SCALE] != NULL && !parse_float_scalar(bound[NORM_SCALE], &scale)) HK_DECLINE(NULL);
    // NumPy raises ValueError for scale < 0 AND scale == -0.0; decline both
    // and any non-finite loc/scale so NumPy handles errors and inf/NaN results.
    if (!isfinite(loc) || !isfinite(scale) || signbit(scale)) HK_DECLINE(NULL);
    hk_draw_target target;
    if (!parse_new_target(bound[NORM_SIZE], NORMAL_MIN_N, &target)) HK_DECLINE(NULL);
    const hk_affine_params params = {loc, scale};
    return serve_draw(args[0], &target, NPY_DOUBLE, fill_normal_f64, &params, HK_NORMAL_F64);
}

// Try to serve a `Generator.uniform` call. Returns NULL to decline.
static PyObject *try_uniform(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[UNI_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, UNI_PARAMS, UNI_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    double low = 0.0;
    double high = 1.0;
    if (bound[UNI_LOW] != NULL && !parse_float_scalar(bound[UNI_LOW], &low)) HK_DECLINE(NULL);
    if (bound[UNI_HIGH] != NULL && !parse_float_scalar(bound[UNI_HIGH], &high)) HK_DECLINE(NULL);
    // NumPy draws from the rounded difference. It raises OverflowError when
    // that is not finite, which covers a bound that is not, and ValueError when
    // its sign bit is set, which `uniform(0.0, -0.0)` has: both are NumPy's.
    const double range = high - low;
    if (!isfinite(range) || signbit(range)) HK_DECLINE(NULL);
    hk_draw_target target;
    if (!parse_new_target(bound[UNI_SIZE], UNIFORM_MIN_N, &target)) HK_DECLINE(NULL);
    const hk_affine_params params = {low, range};
    return serve_draw(args[0], &target, NPY_DOUBLE, fill_uniform_f64, &params, HK_UNIFORM_F64);
}

// ------------------------------------------------------------ integers

// One of the nine element types of `integers`.
typedef struct {
    int type_num;
    int width; // bytes
    bool is_signed;
    hk_kernel kernel;
} hk_int_type;

// The element type of a native descriptor's type number. NumPy compares
// dtypes, so `longlong` is int64 to it, and the result is int64 as well.
static bool integer_type(int type_num, hk_int_type *type) {
    switch (type_num) {
    case NPY_LONG: case NPY_LONGLONG: *type = (hk_int_type){NPY_INT64, 8, true, HK_INTEGERS_I64}; return true;
    case NPY_ULONG: case NPY_ULONGLONG: *type = (hk_int_type){NPY_UINT64, 8, false, HK_INTEGERS_U64}; return true;
    case NPY_INT: *type = (hk_int_type){NPY_INT32, 4, true, HK_INTEGERS_I32}; return true;
    case NPY_UINT: *type = (hk_int_type){NPY_UINT32, 4, false, HK_INTEGERS_U32}; return true;
    case NPY_SHORT: *type = (hk_int_type){NPY_INT16, 2, true, HK_INTEGERS_I16}; return true;
    case NPY_USHORT: *type = (hk_int_type){NPY_UINT16, 2, false, HK_INTEGERS_U16}; return true;
    case NPY_BYTE: *type = (hk_int_type){NPY_INT8, 1, true, HK_INTEGERS_I8}; return true;
    case NPY_UBYTE: *type = (hk_int_type){NPY_UINT8, 1, false, HK_INTEGERS_U8}; return true;
    case NPY_BOOL: *type = (hk_int_type){NPY_BOOL, 1, false, HK_INTEGERS_BOOL}; return true;
    default: HK_DECLINE(false);
    }
}

// The type number of a NumPy integer scalar type, or NPY_NOTYPE for any other
// object. The table is not static: the addresses come from NumPy at run time.
static int integer_scalar_type_num(const void *type) {
    const struct {
        const void *type;
        int type_num;
    } scalars[] = {
        {&PyLongArrType_Type, NPY_LONG}, {&PyIntArrType_Type, NPY_INT}, {&PyUByteArrType_Type, NPY_UBYTE},
        {&PyULongArrType_Type, NPY_ULONG}, {&PyUIntArrType_Type, NPY_UINT}, {&PyByteArrType_Type, NPY_BYTE},
        {&PyShortArrType_Type, NPY_SHORT}, {&PyUShortArrType_Type, NPY_USHORT},
        {&PyLongLongArrType_Type, NPY_LONGLONG}, {&PyULongLongArrType_Type, NPY_ULONGLONG},
    };
    for (size_t i = 0; i < sizeof(scalars) / sizeof(scalars[0]); i++) {
        if (type == scalars[i].type) return scalars[i].type_num;
    }
    return NPY_NOTYPE;
}

// Read `dtype`, NULL when absent. None is not absent: np.dtype(None) is float64,
// which NumPy raises on.
static bool parse_integer_dtype(PyObject *dtype, hk_int_type *type) {
    static const struct {
        const char *name;
        int type_num;
    } names[] = {
        {"int64", NPY_INT64}, {"i8", NPY_INT64}, {"int", NPY_INT64}, {"int32", NPY_INT32}, {"i4", NPY_INT32},
        {"int16", NPY_INT16}, {"i2", NPY_INT16}, {"int8", NPY_INT8}, {"i1", NPY_INT8},
        {"uint64", NPY_UINT64}, {"u8", NPY_UINT64}, {"uint32", NPY_UINT32}, {"u4", NPY_UINT32},
        {"uint16", NPY_UINT16}, {"u2", NPY_UINT16}, {"uint8", NPY_UINT8}, {"u1", NPY_UINT8},
        {"bool", NPY_BOOL},
    };
    if (dtype == NULL || dtype == (PyObject *)&PyLong_Type) return integer_type(NPY_INT64, type);
    if (dtype == (PyObject *)&PyBool_Type || dtype == (PyObject *)&PyBoolArrType_Type) {
        return integer_type(NPY_BOOL, type);
    }
    if (PyArray_DescrCheck(dtype)) {
        PyArray_Descr *descr = (PyArray_Descr *)dtype;
        if (!PyDataType_ISNOTSWAPPED(descr)) HK_DECLINE(false);
        return integer_type(descr->type_num, type);
    }
    if (PyUnicode_CheckExact(dtype)) {
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
            if (PyUnicode_CompareWithASCIIString(dtype, names[i].name) == 0) {
                return integer_type(names[i].type_num, type);
            }
        }
        HK_DECLINE(false);
    }
    return integer_type(integer_scalar_type_num(dtype), type);
}

// Wide enough for every bound: from -2^63 to 2^64, the open end of uint64.
__extension__ typedef __int128 hk_i128;

// Read a bound: a Python int or a NumPy integer scalar in [-2^63, 2^64].
static bool parse_integer_bound(PyObject *obj, hk_i128 *out) {
    PyObject *value;
    if (PyLong_CheckExact(obj)) {
        value = Py_NewRef(obj);
    } else if (integer_scalar_type_num(Py_TYPE(obj)) != NPY_NOTYPE) {
        value = PyNumber_Index(obj);
    } else {
        HK_DECLINE(false);
    }
    if (value == NULL) {
        PyErr_Clear();
        HK_DECLINE(false);
    }
    int overflow = 0;
    const long long small = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow <= 0) {
        Py_DECREF(value);
        // Below -2^63 every element type is out of bounds.
        if (overflow < 0) HK_DECLINE(false);
        *out = small;
        return true;
    }
    // 2^64 itself does not fit an unsigned long long, so read the value less one.
    PyObject *one = PyLong_FromLong(1);
    PyObject *less = one != NULL ? PyNumber_Subtract(value, one) : NULL;
    const unsigned long long large = less != NULL ? PyLong_AsUnsignedLongLong(less) : 0;
    Py_XDECREF(less);
    Py_XDECREF(one);
    Py_DECREF(value);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        HK_DECLINE(false);
    }
    *out = (hk_i128)large + 1;
    return true;
}

// `params` is the hk_int_plan.
static void fill_integers(hk_pcg64_state *st, void *data, size_t n, const void *params) {
    hk_fill_integers(st, (const hk_int_plan *)params, data, n);
}

// Serve `integers` without a size. The interpreter lock is kept, since releasing
// it takes longer than one draw. `dtype` is the bound argument: NumPy returns a
// Python number for the type `int` or `bool` itself, and its own scalar for
// everything else.
static PyObject *serve_one_integer(PyObject *self, const hk_int_plan *plan, const hk_int_type *type,
                                   const PyObject *dtype) {
    hk_pcg64_ctx ctx;
    if (!extract_pcg64_ctx(self, &ctx)) HK_DECLINE(NULL);
    if (!acquire_generator_lock(ctx.lock) || !check_after_wait(self, &ctx)) {
        release_pcg64_ctx(&ctx);
        return NULL;
    }
    uint64_t element = 0; // in its first `width` bytes; both machines are little-endian
    hk_fill_integers(ctx.state, plan, &element, 1);
    const bool released = release_generator_lock(ctx.lock);
    release_pcg64_ctx(&ctx);
    if (!released) return NULL;
    hk_take(type->kernel);
    if (dtype == (const PyObject *)&PyLong_Type) return PyLong_FromLongLong((long long)element);
    if (dtype == (const PyObject *)&PyBool_Type) return PyBool_FromLong((long)element);
    PyObject *result = hk_scalar(type->type_num, &element);
    // The stream has moved on, so NumPy cannot be asked instead.
    if (result == NULL && !PyErr_Occurred()) PyErr_NoMemory();
    return result;
}

// Try to serve a `Generator.integers` call. Returns NULL to decline.
static PyObject *try_integers(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    PyObject *bound[INT_PARAM_COUNT];
    if (!bind_method(args, nargs, kwnames, INT_PARAMS, INT_PARAM_COUNT, bound)) HK_DECLINE(NULL);
    if (bound[INT_LOW] == NULL) HK_DECLINE(NULL);
    // `integers(high)` draws from [0, high).
    hk_i128 low = 0;
    hk_i128 high = 0;
    if (bound[INT_HIGH] == NULL || bound[INT_HIGH] == Py_None) {
        if (!parse_integer_bound(bound[INT_LOW], &high)) HK_DECLINE(NULL);
    } else {
        if (!parse_integer_bound(bound[INT_LOW], &low)) HK_DECLINE(NULL);
        if (!parse_integer_bound(bound[INT_HIGH], &high)) HK_DECLINE(NULL);
    }
    hk_int_type type;
    if (!parse_integer_dtype(bound[INT_DTYPE], &type)) HK_DECLINE(NULL);
    PyObject *endpoint = bound[INT_ENDPOINT];
    if (endpoint != NULL && endpoint != Py_True && endpoint != Py_False) HK_DECLINE(NULL);
    if (endpoint != Py_True) high -= 1;

    const int bits = type.type_num == NPY_BOOL ? 1 : 8 * type.width;
    const hk_i128 lowest = type.is_signed ? -((hk_i128)1 << (bits - 1)) : 0;
    const hk_i128 highest = ((hk_i128)1 << (type.is_signed ? bits - 1 : bits)) - 1;
    if (low < lowest || high > highest) HK_DECLINE(NULL); // NumPy raises
    // No value at all, which NumPy raises on, or one, which it fills in without
    // drawing.
    if (low >= high) HK_DECLINE(NULL);
    const hk_int_plan plan = type.type_num == NPY_BOOL
        ? hk_plan_bools()
        : hk_plan_integers(type.width, (uint64_t)low, (uint64_t)(high - low));

    PyObject *size = bound[INT_SIZE];
    if (size == NULL || size == Py_None) return serve_one_integer(args[0], &plan, &type, bound[INT_DTYPE]);
    hk_draw_target target;
    if (PyTuple_CheckExact(size) && PyTuple_GET_SIZE(size) == 0) {
        // `choice(a)` draws its one index with this size: a zero-dimensional array.
        target.ndim = 0;
        target.total = 1;
        target.out = NULL;
    } else if (!parse_new_target(size, INTEGERS_MIN_N, &target)) {
        HK_DECLINE(NULL);
    }
    return serve_draw(args[0], &target, type.type_num, fill_integers, &plan, type.kernel);
}

// ------------------------------------------------------------ RandomState

// The first fields of a `RandomState`, in the order in which mtrand.pyx declares
// them (checked by prepare_legacy()). Draws use `bitgen`, a copy of what the
// bit generator's capsule holds. `kept` is NumPy's `aug_bitgen_t` without its
// pointer.
typedef struct {
    PyObject_HEAD
    void *vtable;
    PyObject *bit_generator;
    bitgen_t bitgen;
    bitgen_t *aug_bitgen; // points to `bitgen`
    hk_gauss kept;
} hk_random_state;

// The state that `self`, whose bit generator is an exact MT19937, draws from, or
// NULL to decline. Called with the generator's lock held. `_bit_generator` is a public
// attribute, and NumPy goes on drawing from `bitgen` when a program replaces it,
// so both must have the same state.
static hk_mt19937_state *legacy_state(const hk_random_state *self) {
    if (self->bitgen.next_double != expected_mt_next_double || self->aug_bitgen != &self->bitgen) HK_DECLINE(NULL);
    PyObject *cap = PyObject_GetAttr(self->bit_generator, str_capsule);
    const bitgen_t *own = cap != NULL ? (const bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator") : NULL;
    Py_XDECREF(cap);
    if (own == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_mt19937_state *st = (hk_mt19937_state *)self->bitgen.state;
    // NumPy 2.4 lets `set_state` store any position.
    if (own->state != st || st == NULL || st->pos < 0 || st->pos > HK_MT_WORDS) HK_DECLINE(NULL);
    return st;
}

// Try to serve `RandomState.random_sample(size)` or, with `normal`,
// `RandomState.standard_normal(size)`. Returns NULL to decline.
static PyObject *try_legacy_draw(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, npy_intp min_n,
                                 bool normal, hk_kernel kernel) {
    if (nargs < 1 || Py_TYPE(args[0]) != random_state_type) HK_DECLINE(NULL);
    PyObject *size;
    if (!hk_bind_arguments(args + 1, nargs - 1, kwnames, LEGACY_PARAMS, 1, 1, &size)) HK_DECLINE(NULL);
    hk_draw_target target;
    if (!parse_new_target(size, min_n, &target)) HK_DECLINE(NULL);
    hk_random_state *self = (hk_random_state *)args[0];
    if (self->bit_generator == NULL || Py_TYPE(self->bit_generator) != mt19937_type) HK_DECLINE(NULL);

    // Held, because the program can give `self` another generator meanwhile.
    PyObject *bg = Py_NewRef(self->bit_generator);
    PyObject *lock = PyObject_GetAttr(bg, str_lock);
    if (lock == NULL) {
        PyErr_Clear();
        Py_DECREF(bg);
        HK_DECLINE(NULL);
    }
    PyObject *result = begin_draw(&target, NPY_DOUBLE, lock);
    if (result != NULL) {
        // Another thread may have replaced the generator before this one got the
        // lock.
        hk_mt19937_state *st = self->bit_generator == bg ? legacy_state(self) : NULL;
        if (st != NULL) {
            double *data = (double *)PyArray_DATA((PyArrayObject *)result);
            hk_gauss kept = self->kept;
            Py_BEGIN_ALLOW_THREADS
            if (normal) {
                hk_mt_fill_normals(st, &kept, data, (size_t)target.total);
            } else {
                hk_mt_fill_doubles(st, data, (size_t)target.total);
            }
            Py_END_ALLOW_THREADS
            if (normal) self->kept = kept;
            result = end_draw(result, lock, kernel);
        } else {
            Py_CLEAR(result);
            release_generator_lock(lock); // an exception is the caller's to see
        }
    }
    Py_DECREF(lock);
    Py_DECREF(bg);
    return result;
}

// ------------------------------------------------------------ the wrappers

// Vectorcall wrapper installed on Generator.standard_normal.
static PyObject *call_standard_normal(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_typed_draw(args, PyVectorcall_NARGS(nargsf), kwnames, STANDARD_NORMAL_MIN_N,
                                      fill_standard_normal_f64, HK_STANDARD_NORMAL_F64,
                                      fill_standard_normal_f32, HK_STANDARD_NORMAL_F32);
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
    PyObject *result = try_typed_draw(args, PyVectorcall_NARGS(nargsf), kwnames, RANDOM_MIN_N,
                                      fill_random_f64, HK_RANDOM_F64,
                                      fill_random_f32, HK_RANDOM_F32);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_RANDOM);
    return random_slots[HK_RAND_SLOT_RANDOM].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.uniform.
static PyObject *call_uniform(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_uniform(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_UNIFORM);
    return random_slots[HK_RAND_SLOT_UNIFORM].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.standard_exponential.
static PyObject *call_standard_exponential(PyObject *callable, PyObject *const *args, size_t nargsf,
                                           PyObject *kwnames) {
    PyObject *result = try_standard_exponential(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_STANDARD_EXPONENTIAL);
    return random_slots[HK_RAND_SLOT_STANDARD_EXPONENTIAL].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.exponential.
static PyObject *call_exponential(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_exponential(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_EXPONENTIAL);
    return random_slots[HK_RAND_SLOT_EXPONENTIAL].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on Generator.integers.
static PyObject *call_integers(PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames) {
    PyObject *result = try_integers(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_INTEGERS);
    return random_slots[HK_RAND_SLOT_INTEGERS].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on RandomState.random_sample.
static PyObject *call_legacy_random_sample(PyObject *callable, PyObject *const *args, size_t nargsf,
                                           PyObject *kwnames) {
    PyObject *result = try_legacy_draw(args, PyVectorcall_NARGS(nargsf), kwnames, LEGACY_RANDOM_SAMPLE_MIN_N, false,
                                       HK_LEGACY_RANDOM_SAMPLE_F64);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_LEGACY_RANDOM_SAMPLE);
    return random_slots[HK_RAND_SLOT_LEGACY_RANDOM_SAMPLE].orig_vcall(callable, args, nargsf, kwnames);
}

// Vectorcall wrapper installed on RandomState.standard_normal.
static PyObject *call_legacy_standard_normal(PyObject *callable, PyObject *const *args, size_t nargsf,
                                             PyObject *kwnames) {
    PyObject *result = try_legacy_draw(args, PyVectorcall_NARGS(nargsf), kwnames, LEGACY_STANDARD_NORMAL_MIN_N, true,
                                       HK_LEGACY_STANDARD_NORMAL_F64);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_LEGACY_STANDARD_NORMAL);
    return random_slots[HK_RAND_SLOT_LEGACY_STANDARD_NORMAL].orig_vcall(callable, args, nargsf, kwnames);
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

// Find where a Generator keeps its copy of the `bitgen_t`, on one made for it,
// and cache the offset. NumPy does not publish the place.
static int find_generator_bitgen(PyObject *gen_cls, PyObject *pcg_cls) {
    PyObject *bg = PyObject_CallFunction(pcg_cls, "i", 0);
    PyObject *probe = bg != NULL ? PyObject_CallOneArg(gen_cls, bg) : NULL;
    PyObject *cap = probe != NULL ? PyObject_GetAttr(bg, str_capsule) : NULL;
    const bitgen_t *own = cap != NULL ? (const bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator") : NULL;
    Py_ssize_t found = 0;
    if (own != NULL) {
        const Py_ssize_t last = Py_TYPE(probe)->tp_basicsize - (Py_ssize_t)sizeof(bitgen_t);
        for (Py_ssize_t at = sizeof(PyObject); at <= last && found == 0; at += sizeof(void *)) {
            if (memcmp((const char *)probe + at, own, sizeof(*own)) == 0) found = at;
        }
    }
    Py_XDECREF(cap);
    Py_XDECREF(probe);
    Py_XDECREF(bg);
    if (found == 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "Generator C layout does not match hook expectations");
        return -1;
    }
    generator_bitgen_offset = found;
    return 0;
}

// Intern the attribute names that the hooks of both classes read.
static int prepare_names(void) {
    if (str_bit_generator == NULL) str_bit_generator = PyUnicode_InternFromString("bit_generator");
    if (str_capsule == NULL) str_capsule = PyUnicode_InternFromString("capsule");
    if (str_lock == NULL) str_lock = PyUnicode_InternFromString("lock");
    if (str_acquire == NULL) str_acquire = PyUnicode_InternFromString("acquire");
    if (str_release == NULL) str_release = PyUnicode_InternFromString("release");
    return str_bit_generator != NULL && str_capsule != NULL && str_lock != NULL
        && str_acquire != NULL && str_release != NULL ? 0 : -1;
}

// Fetch the types `first` and `second` from numpy.random, as new references.
static int import_random_types(const char *first, PyObject **first_type, const char *second, PyObject **second_type) {
    PyObject *mod = PyImport_ImportModule("numpy.random");
    if (mod == NULL) return -1;
    *first_type = PyObject_GetAttrString(mod, first);
    *second_type = *first_type != NULL ? PyObject_GetAttrString(mod, second) : NULL;
    Py_DECREF(mod);
    if (*first_type != NULL && *second_type != NULL && PyType_Check(*first_type) && PyType_Check(*second_type)) return 0;
    Py_CLEAR(*first_type);
    Py_CLEAR(*second_type);
    if (!PyErr_Occurred()) PyErr_Format(PyExc_RuntimeError, "numpy.random %s or %s is not a type", first, second);
    return -1;
}

// Cache NumPy types, build the loops' tables, and verify the C layouts once.
static int prepare_random(void) {
    if (random_prepared) return 0;
    if (prepare_names() != 0) return -1;
    if (float64_type == NULL) float64_type = (PyObject *)&PyDoubleArrType_Type;
    if (float64_descr == NULL) float64_descr = (PyObject *)PyArray_DescrFromType(NPY_DOUBLE);
    if (float32_type == NULL) float32_type = (PyObject *)&PyFloat32ArrType_Type;
    if (float32_descr == NULL) float32_descr = (PyObject *)PyArray_DescrFromType(NPY_FLOAT);
    if (float64_descr == NULL || float32_descr == NULL) return -1;

    PyObject *gen_cls;
    PyObject *pcg_cls;
    if (import_random_types("Generator", &gen_cls, "PCG64", &pcg_cls) != 0) return -1;

    if (verify_pcg64_layout(pcg_cls) != 0 || find_generator_bitgen(gen_cls, pcg_cls) != 0) {
        Py_DECREF(gen_cls);
        Py_DECREF(pcg_cls);
        return -1;
    }

    prepare_zig_pairs();
    hk_prepare_integers();
    Py_XSETREF(generator_type, (PyTypeObject *)gen_cls);
    Py_XSETREF(pcg64_type, (PyTypeObject *)pcg_cls);
    random_prepared = true;
    return 0;
}

// Doubles drawn both ways when a `RandomState` is checked: more than one block
// of state, so that a twist is among them, and half of another.
#define HK_MT_PROBE_DOUBLES 500
// The kept normal values that the check writes, each one way.
#define HK_MT_PROBE_SET 0.123456789
#define HK_MT_PROBE_READ -2.5

// Whether `state`, the dict of `RandomState.get_state(legacy=False)`, holds the
// fields of `self` and the words of `st`.
static bool legacy_state_agrees(PyObject *state, const hk_random_state *self, const hk_mt19937_state *st) {
    PyObject *inner = PyDict_Check(state) ? PyDict_GetItemString(state, "state") : NULL;
    if (inner == NULL || !PyDict_Check(inner)) return false;
    PyObject *key = PyDict_GetItemString(inner, "key");
    PyObject *pos = PyDict_GetItemString(inner, "pos");
    PyObject *has_gauss = PyDict_GetItemString(state, "has_gauss");
    PyObject *gauss = PyDict_GetItemString(state, "gauss");
    return key != NULL && PyArray_Check(key) && PyArray_TYPE((PyArrayObject *)key) == NPY_UINT32
        && PyArray_SIZE((PyArrayObject *)key) == HK_MT_WORDS && PyArray_IS_C_CONTIGUOUS((PyArrayObject *)key)
        && memcmp(PyArray_DATA((PyArrayObject *)key), st->key, sizeof(st->key)) == 0
        && pos != NULL && PyLong_Check(pos) && PyLong_AsLong(pos) == st->pos
        && has_gauss != NULL && PyLong_Check(has_gauss) && PyLong_AsLong(has_gauss) == self->kept.has_gauss
        && gauss != NULL && PyFloat_Check(gauss) && PyFloat_AS_DOUBLE(gauss) == self->kept.gauss;
}

// Check `probe`, a new `RandomState` on a new MT19937, against hk_random_state
// and hk_mt19937_state: what NumPy writes must be found in the fields, and what
// is written to the fields must be found by NumPy. Then draw from both. Returns
// false on a mismatch, with or without an exception set.
static bool legacy_layout_holds(PyObject *probe) {
    if (Py_TYPE(probe)->tp_basicsize < (Py_ssize_t)sizeof(hk_random_state)) return false;
    hk_random_state *self = (hk_random_state *)probe;
    PyObject *bg = PyObject_GetAttrString(probe, "_bit_generator");
    if (bg == NULL) return false;
    Py_DECREF(bg); // `probe` keeps it
    if (self->bit_generator != bg || self->aug_bitgen != &self->bitgen) return false;
    PyObject *cap = PyObject_GetAttr(bg, str_capsule);
    if (cap == NULL) return false;
    const bitgen_t *own = (const bitgen_t *)PyCapsule_GetPointer(cap, "BitGenerator");
    const bool copied = own != NULL && memcmp(own, &self->bitgen, sizeof(*own)) == 0;
    Py_DECREF(cap);
    if (!copied || self->bitgen.state == NULL || self->bitgen.next_double == NULL) return false;
    hk_mt19937_state *st = (hk_mt19937_state *)self->bitgen.state;

    // From NumPy to the fields.
    PyObject *get_state = PyObject_GetAttrString(probe, "get_state");
    PyObject *state = get_state != NULL ? PyObject_CallFunctionObjArgs(get_state, Py_False, NULL) : NULL;
    PyObject *set = NULL;
    bool ok = state != NULL && legacy_state_agrees(state, self, st);
    if (ok) {
        PyObject *one = PyLong_FromLong(1);
        PyObject *value = PyFloat_FromDouble(HK_MT_PROBE_SET);
        ok = one != NULL && value != NULL && PyDict_SetItemString(state, "has_gauss", one) == 0
            && PyDict_SetItemString(state, "gauss", value) == 0;
        Py_XDECREF(one);
        Py_XDECREF(value);
    }
    if (ok) {
        set = PyObject_CallMethod(probe, "set_state", "O", state);
        ok = set != NULL && self->kept.has_gauss == 1 && self->kept.gauss == HK_MT_PROBE_SET;
    }
    Py_XDECREF(set);
    Py_XDECREF(state);

    // From the fields to NumPy.
    if (ok) {
        self->kept.has_gauss = 0;
        self->kept.gauss = HK_MT_PROBE_READ;
        state = PyObject_CallFunctionObjArgs(get_state, Py_False, NULL);
        ok = state != NULL && legacy_state_agrees(state, self, st);
        Py_XDECREF(state);
    }
    Py_XDECREF(get_state);
    if (!ok) return false;

    // The generator itself, across a twist.
    hk_mt19937_state ours = *st;
    double drawn[HK_MT_PROBE_DOUBLES];
    hk_mt_fill_doubles(&ours, drawn, HK_MT_PROBE_DOUBLES);
    for (int i = 0; i < HK_MT_PROBE_DOUBLES; i++) {
        if (self->bitgen.next_double(st) != drawn[i]) return false;
    }
    return memcmp(&ours, st, sizeof(ours)) == 0;
}

// Cache `RandomState` and `MT19937` and check their layout once, on objects made
// for it. The global `RandomState` of np.random is not touched.
static int prepare_legacy(void) {
    if (legacy_prepared) return 0;
    if (prepare_names() != 0) return -1;
    PyObject *rs_cls;
    PyObject *mt_cls;
    if (import_random_types("RandomState", &rs_cls, "MT19937", &mt_cls) != 0) return -1;
    PyObject *bg = PyObject_CallFunction(mt_cls, "i", 0);
    PyObject *probe = bg != NULL ? PyObject_CallOneArg(rs_cls, bg) : NULL;
    const bool ok = probe != NULL && legacy_layout_holds(probe);
    if (ok) {
        expected_mt_next_double = ((hk_random_state *)probe)->bitgen.next_double;
        Py_XSETREF(random_state_type, (PyTypeObject *)Py_NewRef(rs_cls));
        Py_XSETREF(mt19937_type, (PyTypeObject *)Py_NewRef(mt_cls));
        legacy_prepared = true;
    } else if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError, "RandomState C layout does not match hook expectations");
    }
    Py_XDECREF(probe);
    Py_XDECREF(bg);
    Py_DECREF(mt_cls);
    Py_DECREF(rs_cls);
    return ok ? 0 : -1;
}

// Install a vectorcall hook on a method of `Generator` or `RandomState`. See
// hk_hook.apply.
static int random_apply(int index) {
    if (index < 0 || index >= HK_RAND_SLOT_COUNT) return -1;
    hk_random_slot *slot = &random_slots[index];
    const hk_random_owner *owner = slot->owner;
    if (owner->prepare() != 0) return -1;
    PyObject *dict = (*owner->type)->tp_dict;
    PyObject *fn = dict != NULL ? PyDict_GetItemString(dict, slot->method_name) : NULL;
    if (fn == NULL) {
        PyErr_Format(PyExc_RuntimeError, "%s.%s not found", owner->name, slot->method_name);
        return -1;
    }
    PyTypeObject *fnt = Py_TYPE(fn);
    if (!PyType_HasFeature(fnt, Py_TPFLAGS_HAVE_VECTORCALL) || fnt->tp_vectorcall_offset <= 0) {
        PyErr_Format(PyExc_RuntimeError, "%s.%s lacks vectorcall slot", owner->name, slot->method_name);
        return -1;
    }
    slot->vcall_offset = fnt->tp_vectorcall_offset;
    vectorcallfunc current = *call_pointer(slot, fn);
    if (current == NULL) {
        PyErr_Format(PyExc_RuntimeError, "%s.%s vectorcall slot is NULL", owner->name, slot->method_name);
        return -1;
    }
    slot->orig_vcall = current;
    Py_INCREF(fn);
    slot->target_fn = fn;
    *call_pointer(slot, fn) = slot->wrapper;
    return 0;
}

// Restore the original vectorcall pointer. `orig_vcall` stays set: a thread that
// waits for a generator's lock inside a wrapper may still decline to it. See
// hk_hook.remove.
static int random_remove(int index) {
    if (index < 0 || index >= HK_RAND_SLOT_COUNT) return 0;
    hk_random_slot *slot = &random_slots[index];
    if (slot->target_fn == NULL) return 0;
    if (*call_pointer(slot, slot->target_fn) != slot->wrapper) return 0;
    *call_pointer(slot, slot->target_fn) = slot->orig_vcall;
    Py_CLEAR(slot->target_fn);
    return 1;
}

hk_hook hk_random_hooks[] = {
    {"random.standard_normal", random_apply, random_remove, HK_RAND_SLOT_STANDARD_NORMAL, false},
    {"random.normal", random_apply, random_remove, HK_RAND_SLOT_NORMAL, false},
    {"random.random", random_apply, random_remove, HK_RAND_SLOT_RANDOM, false},
    {"random.uniform", random_apply, random_remove, HK_RAND_SLOT_UNIFORM, false},
    {"random.standard_exponential", random_apply, random_remove, HK_RAND_SLOT_STANDARD_EXPONENTIAL, false},
    {"random.exponential", random_apply, random_remove, HK_RAND_SLOT_EXPONENTIAL, false},
    {"random.integers", random_apply, random_remove, HK_RAND_SLOT_INTEGERS, false},
    {"random_state.random_sample", random_apply, random_remove, HK_RAND_SLOT_LEGACY_RANDOM_SAMPLE, false},
    {"random_state.standard_normal", random_apply, random_remove, HK_RAND_SLOT_LEGACY_STANDARD_NORMAL, false},
    {NULL, NULL, NULL, 0, false},
};
