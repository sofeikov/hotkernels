// FFT hooks for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft`,
// active only under `hotkernels.install(inexact=True)`. See docs/fft-design.md.
//
// Dispatch summary:
// - `fft_inexact_c128`: C-contiguous power-of-two `complex128` and `float64`
//   `fft` / `ifft` (`1 <= n <= HK_FFT_MAX_N`), plus even power-of-two `float64`
//   `rfft` and `complex128` `irfft` (`HK_FFT_RFFT_MIN_N <= n <= HK_FFT_MAX_N`).
// - `fft_cols_inexact_c128`: zero-transpose cross-column batch `fft` / `ifft`
//   along non-last axes (`outer, rows, inner` with `inner >= 2`, power-of-two
//   `1 <= rows <= HK_FFT_COLS_MAX_ROWS`), and even power-of-two `axis=0` `rfft` /
//   `irfft`.
// - `fft_smooth_inexact_c128`: 2-3-5 smooth composite `complex128` and `float64`
//   `fft` / `ifft` (`1 <= n <= HK_FFT_MAX_N`) and even smooth `rfft` / `irfft`
//   (`HK_FFT_RFFT_MIN_N <= n <= HK_FFT_MAX_N`).
// - `fft_inexact_c64`: single-precision power-of-two `complex64` and `float32`
//   `fft` / `ifft` / `rfft` / `irfft` (`<= HK_FFT_MAX_N`).
// - Supports `n=` truncation and zero-padding for positive `n`.
//
// Twiddle tables are computed once lazily and published lock-free. Large scratch
// buffers live in a thread-local buffer offset away from 4K page boundaries to
// prevent L1D cache-set aliasing against NumPy's mmap-aligned output arrays on
// x86-64.
#include "binding.h"

#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Maximum transform length served by `fft_inexact_c128`, `fft_smooth_inexact_c128`,
// and `fft_inexact_c64` (2^20 = 1,048,576).
#define HK_FFT_MAX_LOG2 20
#define HK_FFT_MAX_N 1048576
_Static_assert(HK_FFT_MAX_N == ((size_t)1 << HK_FFT_MAX_LOG2),
               "HK_FFT_MAX_N must equal 2^HK_FFT_MAX_LOG2");
// Maximum column length served by `fft_cols_inexact_c128` (2^18 = 262,144).
#define HK_FFT_COLS_MAX_ROWS 262144
// Column width cap in `fft_cols_inexact_c128`: when cols > 16, it tiles in 8-col
// strips and requires `rows * 16` scratch complex128 elements.
#define HK_FFT_COLS_SCRATCH_CAP 16
// Minimum transform length for `rfft` and `irfft` (half-length >= 2).
#define HK_FFT_RFFT_MIN_N 4
// Stack scratch capacity (in 16-byte complex128 slots): 256 * 16 = 4 KB.
#define HK_FFT_STACK_SCRATCH_N 256
// Minimum complex elements for releasing the Python GIL.
#define HK_FFT_GIL_MIN_ELEMENTS 256
// Open-addressed hash cache slots for smooth 2-3-5 twiddle tables.
#define HK_FFT_SMOOTH_CACHE_SLOTS 512
#define HK_FFT_SMOOTH_PROBE_STEPS 16

typedef struct {
    _Atomic size_t n;
    _Atomic(double _Complex *) c2c;
    _Atomic(double *) rfft;
} hk_smooth_slot;

// Power-of-two caches indexed by log2(n) (c128 and c64).
static _Atomic(double _Complex *) c128_c2c_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(double *) c128_rfft_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(float _Complex *) c64_c2c_twiddles[HK_FFT_MAX_LOG2 + 1];
static _Atomic(float *) c64_rfft_twiddles[HK_FFT_MAX_LOG2 + 1];

// Smooth 2-3-5 twiddle cache.
static hk_smooth_slot smooth_cache[HK_FFT_SMOOTH_CACHE_SLOTS];

// Thread-local reusable byte scratch (with 64B alignment + 4K offset skew).
static _Thread_local void *tls_scratch_raw = NULL;
static _Thread_local void *tls_scratch_ptr = NULL;
static _Thread_local size_t tls_scratch_bytes = 0;

static inline unsigned hk_log2_pow2(size_t n) {
    unsigned p = 0;
    while (n > 1) {
        n >>= 1;
        p++;
    }
    return p;
}

static inline bool hk_is_pow2_in_range(size_t n, size_t min_n, size_t max_n) {
    return n >= min_n && n <= max_n && (n & (n - 1)) == 0;
}

static bool hk_is_smooth_235(size_t n, size_t max_n) {
    if (n < 1 || n > max_n) return false;
    size_t rem = n;
    while ((rem & 1u) == 0) rem >>= 1;
    while (rem % 3 == 0) rem /= 3;
    while (rem % 5 == 0) rem /= 5;
    return rem == 1;
}

static inline bool hk_fft_exp_too_large_f64(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) >= 0x700ULL;
}

static inline bool hk_fft_exp_too_large_f32(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7FFFFFFFu) >= 0x70000000u;
}

// Return a 64-byte-aligned reusable scratch buffer of at least `min_bytes` bytes,
// skewed away from 4K page boundaries [0..511] / [3584..4095] to avoid L1D cache
// set aliasing with page-aligned mmap outputs on x86-64.
static void *get_tls_scratch_bytes(size_t min_bytes) {
    if (min_bytes <= tls_scratch_bytes && tls_scratch_ptr != NULL) return tls_scratch_ptr;
    const size_t alloc_bytes = min_bytes + 1088u;
    void *raw = malloc(alloc_bytes);
    if (raw == NULL) return NULL;
    free(tls_scratch_raw);
    tls_scratch_raw = raw;
    uintptr_t p = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    const uintptr_t page_off = p & 4095u;
    if (page_off < 512u || page_off > 3584u) {
        p += 512u;
    }
    tls_scratch_ptr = (void *)p;
    tls_scratch_bytes = min_bytes;
    return tls_scratch_ptr;
}

static inline double _Complex *alloc_work_c128(size_t n_c128, double _Complex *stack_buf) {
    if (n_c128 <= HK_FFT_STACK_SCRATCH_N) return stack_buf;
    return (double _Complex *)get_tls_scratch_bytes(n_c128 * sizeof(double _Complex));
}

static inline float _Complex *alloc_work_c64(size_t n_c64, double _Complex *stack_buf) {
    if (n_c64 <= 2u * HK_FFT_STACK_SCRATCH_N) return (float _Complex *)stack_buf;
    return (float _Complex *)get_tls_scratch_bytes(n_c64 * sizeof(float _Complex));
}

// ---- Twiddle builders and caches ------------------------------------------

static void fill_pow2_c128_twiddles(double *raw, size_t n) {
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0;
        raw[2 * i + 1] = 0.0;
    }
    if (n >= 8) {
        size_t offset = 0;
        size_t m = 4;
        while (4 * m <= n) {
            const double base = -2.0 * M_PI / (double)(4 * m);
            for (int factor = 1; factor <= 3; factor++) {
                const double step = (double)factor * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = cos(angle);
                    raw[2 * (offset + j) + 1] = sin(angle);
                }
                offset += m;
            }
            m *= 4;
        }
        if (m == n / 2) {
            const double step = -2.0 * M_PI / (double)n;
            for (size_t j = 0; j < m; j++) {
                const double angle = step * (double)j;
                raw[2 * (offset + j)] = cos(angle);
                raw[2 * (offset + j) + 1] = sin(angle);
            }
        }
    }
}

static const double _Complex *get_c128_pow2_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double _Complex *cached = atomic_load_explicit(&c128_c2c_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    double *raw = (double *)malloc(2 * n * sizeof(double));
    if (raw == NULL) return NULL;
    fill_pow2_c128_twiddles(raw, n);

    double _Complex *built = (double _Complex *)raw;
    double _Complex *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c128_c2c_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(raw);
        return expected;
    }
    return built;
}

static const float _Complex *get_c64_pow2_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    float _Complex *cached = atomic_load_explicit(&c64_c2c_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    float *raw = (float *)malloc(2 * n * sizeof(float));
    if (raw == NULL) return NULL;
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0f;
        raw[2 * i + 1] = 0.0f;
    }
    if (n >= 8) {
        size_t offset = 0;
        size_t m = 4;
        while (4 * m <= n) {
            const double base = -2.0 * M_PI / (double)(4 * m);
            for (int factor = 1; factor <= 3; factor++) {
                const double step = (double)factor * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = (float)cos(angle);
                    raw[2 * (offset + j) + 1] = (float)sin(angle);
                }
                offset += m;
            }
            m *= 4;
        }
        if (m == n / 2) {
            const double step = -2.0 * M_PI / (double)n;
            for (size_t j = 0; j < m; j++) {
                const double angle = step * (double)j;
                raw[2 * (offset + j)] = (float)cos(angle);
                raw[2 * (offset + j) + 1] = (float)sin(angle);
            }
        }
    }

    float _Complex *built = (float _Complex *)raw;
    float _Complex *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c64_c2c_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(raw);
        return expected;
    }
    return built;
}

static const double *get_c128_pow2_rfft_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double *cached = atomic_load_explicit(&c128_rfft_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    const size_t q = n >> 2;
    double *built = (double *)malloc(2 * q * sizeof(double));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < q; k++) {
        const double angle = step * (double)k;
        built[2 * k] = cos(angle);
        built[2 * k + 1] = sin(angle);
    }

    double *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c128_rfft_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(built);
        return expected;
    }
    return built;
}

static const float *get_c64_pow2_rfft_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    float *cached = atomic_load_explicit(&c64_rfft_twiddles[p], memory_order_acquire);
    if (cached != NULL) return cached;

    const size_t q = n >> 2;
    float *built = (float *)malloc(2 * q * sizeof(float));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < q; k++) {
        const double angle = step * (double)k;
        built[2 * k] = (float)cos(angle);
        built[2 * k + 1] = (float)sin(angle);
    }

    float *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c64_rfft_twiddles[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(built);
        return expected;
    }
    return built;
}

// Find or claim a slot in `smooth_cache` for positive `n`. Returns NULL if all
// probe slots are occupied by other lengths (callers fall back to transient malloc).
static hk_smooth_slot *find_or_claim_smooth_slot(size_t n) {
    const size_t h = (n * 2654435761u) & (HK_FFT_SMOOTH_CACHE_SLOTS - 1);
    for (size_t step = 0; step < HK_FFT_SMOOTH_PROBE_STEPS; step++) {
        hk_smooth_slot *slot = &smooth_cache[(h + step) & (HK_FFT_SMOOTH_CACHE_SLOTS - 1)];
        size_t cur = atomic_load_explicit(&slot->n, memory_order_acquire);
        if (cur == n) return slot;
        if (cur == 0) {
            size_t expected = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &slot->n, &expected, n, memory_order_acq_rel, memory_order_acquire) ||
                expected == n) {
                return slot;
            }
        }
    }
    return NULL;
}

// Factorize 2-3-5 smooth `n` in exact `fft_smooth_inexact_c128` order:
// all 4s, optional 2, all 3s, all 5s. Returns number of stages.
static size_t factor_smooth_235(size_t n, int *radices_out) {
    size_t count = 0;
    size_t rem = n;
    while (rem % 4 == 0) {
        radices_out[count++] = 4;
        rem /= 4;
    }
    if (rem % 2 == 0) {
        radices_out[count++] = 2;
        rem /= 2;
    }
    while (rem % 3 == 0) {
        radices_out[count++] = 3;
        rem /= 3;
    }
    while (rem % 5 == 0) {
        radices_out[count++] = 5;
        rem /= 5;
    }
    return count;
}

static double _Complex *build_smooth_c2c_twiddles(size_t n) {
    double *raw = (double *)malloc(2 * n * sizeof(double));
    if (raw == NULL) return NULL;
    for (size_t i = 0; i < n; i++) {
        raw[2 * i] = 1.0;
        raw[2 * i + 1] = 0.0;
    }
    int radices[64];
    const size_t nstages = factor_smooth_235(n, radices);
    if (nstages > 1) {
        size_t offset = 0;
        size_t m = (size_t)radices[0];
        for (size_t s = 1; s < nstages; s++) {
            const size_t r = (size_t)radices[s];
            const double base = -2.0 * M_PI / (double)(r * m);
            for (size_t p = 1; p < r; p++) {
                const double step = (double)p * base;
                for (size_t j = 0; j < m; j++) {
                    const double angle = step * (double)j;
                    raw[2 * (offset + j)] = cos(angle);
                    raw[2 * (offset + j) + 1] = sin(angle);
                }
                offset += m;
            }
            m *= r;
        }
    }
    return (double _Complex *)raw;
}

static const double _Complex *get_smooth_c2c_twiddles(size_t n, bool *owned) {
    hk_smooth_slot *slot = find_or_claim_smooth_slot(n);
    if (slot != NULL) {
        double _Complex *cached = atomic_load_explicit(&slot->c2c, memory_order_acquire);
        if (cached != NULL) {
            *owned = false;
            return cached;
        }
        double _Complex *built = build_smooth_c2c_twiddles(n);
        if (built == NULL) return NULL;
        double _Complex *expected = NULL;
        if (!atomic_compare_exchange_strong_explicit(
                &slot->c2c, &expected, built, memory_order_release, memory_order_acquire)) {
            free(built);
            *owned = false;
            return expected;
        }
        *owned = false;
        return built;
    }
    double _Complex *built = build_smooth_c2c_twiddles(n);
    *owned = (built != NULL);
    return built;
}

// Return W_N^k = (cos(2*pi*k/N), -sin(2*pi*k/N)) for k = 0 .. ((N/2 + 1) >> 1) - 1.
static const double *get_smooth_rfft_twiddles(size_t n, bool *owned) {
    const size_t pair_end = ((n >> 1) + 1u) >> 1;
    hk_smooth_slot *slot = find_or_claim_smooth_slot(n);
    if (slot != NULL) {
        double *cached = atomic_load_explicit(&slot->rfft, memory_order_acquire);
        if (cached != NULL) {
            *owned = false;
            return cached;
        }
        double *built = (double *)malloc(2 * pair_end * sizeof(double));
        if (built == NULL) return NULL;
        const double step = -2.0 * M_PI / (double)n;
        for (size_t k = 0; k < pair_end; k++) {
            const double angle = step * (double)k;
            built[2 * k] = cos(angle);
            built[2 * k + 1] = sin(angle);
        }
        double *expected = NULL;
        if (!atomic_compare_exchange_strong_explicit(
                &slot->rfft, &expected, built, memory_order_release, memory_order_acquire)) {
            free(built);
            *owned = false;
            return expected;
        }
        *owned = false;
        return built;
    }
    double *built = (double *)malloc(2 * pair_end * sizeof(double));
    if (built == NULL) return NULL;
    const double step = -2.0 * M_PI / (double)n;
    for (size_t k = 0; k < pair_end; k++) {
        const double angle = step * (double)k;
        built[2 * k] = cos(angle);
        built[2 * k + 1] = sin(angle);
    }
    *owned = true;
    return built;
}

// ---- Argument and buffer helpers ------------------------------------------

static bool parse_norm_scale(PyObject *norm_obj, bool is_inverse, size_t n, double *scale_out) {
    if (norm_obj == NULL || norm_obj == Py_None) {
        *scale_out = is_inverse ? (1.0 / (double)n) : 1.0;
        return true;
    }
    if (!PyUnicode_CheckExact(norm_obj)) HK_DECLINE(false);
    if (hk_text_is(norm_obj, "backward")) {
        *scale_out = is_inverse ? (1.0 / (double)n) : 1.0;
        return true;
    }
    if (hk_text_is(norm_obj, "ortho")) {
        *scale_out = 1.0 / sqrt((double)n);
        return true;
    }
    if (hk_text_is(norm_obj, "forward")) {
        *scale_out = is_inverse ? 1.0 : (1.0 / (double)n);
        return true;
    }
    HK_DECLINE(false);
}

static bool parse_axis(PyObject *axis_obj, int ndim, int *axis_out) {
    if (axis_obj == NULL) {
        *axis_out = ndim - 1;
        return true;
    }
    if (!PyLong_CheckExact(axis_obj)) HK_DECLINE(false);
    int overflow = 0;
    const long ax = PyLong_AsLongAndOverflow(axis_obj, &overflow);
    if (overflow != 0 || ax < -ndim || ax >= ndim) HK_DECLINE(false);
    *axis_out = (int)(ax < 0 ? ax + ndim : ax);
    return true;
}

static bool parse_n_target(PyObject *n_obj, npy_intp default_n, size_t *n_out) {
    if (n_obj == NULL || n_obj == Py_None) {
        if (default_n <= 0) HK_DECLINE(false);
        *n_out = (size_t)default_n;
        return true;
    }
    if (!PyLong_CheckExact(n_obj)) HK_DECLINE(false);
    int overflow = 0;
    const long long val = PyLong_AsLongLongAndOverflow(n_obj, &overflow);
    if (overflow != 0 || val <= 0) HK_DECLINE(false);
    *n_out = (size_t)val;
    return true;
}

static PyArrayObject *prepare_output(PyObject *out_obj, PyArrayObject *in_arr,
                                     int ndim, const npy_intp *shape, int out_type,
                                     bool *allocated) {
    if (out_obj == NULL || out_obj == Py_None) {
        PyObject *created = PyArray_EMPTY(ndim, shape, out_type, 0);
        if (created == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        *allocated = true;
        return (PyArrayObject *)created;
    }
    if (!PyArray_CheckExact(out_obj)) HK_DECLINE(NULL);
    PyArrayObject *out = (PyArrayObject *)out_obj;
    if (!PyArray_ISCARRAY(out) || PyArray_TYPE(out) != out_type) HK_DECLINE(NULL);
    if (PyArray_NDIM(out) != ndim) HK_DECLINE(NULL);
    for (int d = 0; d < ndim; d++) {
        if (PyArray_DIM(out, d) != shape[d]) HK_DECLINE(NULL);
    }
    if (!hk_disjoint((const char *)PyArray_DATA(in_arr), (size_t)PyArray_NBYTES(in_arr),
                     (const char *)PyArray_DATA(out), (size_t)PyArray_NBYTES(out))) {
        HK_DECLINE(NULL);
    }
    Py_INCREF(out);
    *allocated = false;
    return out;
}

static void shape_products(const PyArrayObject *a, int axis, size_t *outer_out, size_t *inner_out) {
    const int ndim = PyArray_NDIM(a);
    size_t outer = 1;
    for (int d = 0; d < axis; d++) outer *= (size_t)PyArray_DIM(a, d);
    size_t inner = 1;
    for (int d = axis + 1; d < ndim; d++) inner *= (size_t)PyArray_DIM(a, d);
    *outer_out = outer;
    *inner_out = inner;
}

// Copy `copy_n` complex128 elements (or widen `copy_n` float64 elements) and
// zero-pad up to `target_n` complex128 elements.
static void prepare_c128_input(const void *in_ptr, bool is_real_in,
                               size_t in_rows, size_t cols, size_t target_rows,
                               double _Complex *dst) {
    const size_t copy_rows = in_rows < target_rows ? in_rows : target_rows;
    const size_t copy_elems = copy_rows * cols;
    const size_t total_elems = target_rows * cols;
    if (is_real_in) {
        const double *src = (const double *)in_ptr;
        double *out = (double *)dst;
        for (size_t i = 0; i < copy_elems; i++) {
            out[2 * i] = src[i];
            out[2 * i + 1] = 0.0;
        }
    } else {
        memcpy(dst, in_ptr, copy_elems * sizeof(double _Complex));
    }
    if (total_elems > copy_elems) {
        memset(dst + copy_elems, 0, (total_elems - copy_elems) * sizeof(double _Complex));
    }
}

static void prepare_c64_input(const void *in_ptr, bool is_real_in,
                              size_t in_n, size_t target_n, float _Complex *dst) {
    const size_t copy_n = in_n < target_n ? in_n : target_n;
    if (is_real_in) {
        const float *src = (const float *)in_ptr;
        float *out = (float *)dst;
        for (size_t i = 0; i < copy_n; i++) {
            out[2 * i] = src[i];
            out[2 * i + 1] = 0.0f;
        }
    } else {
        memcpy(dst, in_ptr, copy_n * sizeof(float _Complex));
    }
    if (target_n > copy_n) {
        memset(dst + copy_n, 0, (target_n - copy_n) * sizeof(float _Complex));
    }
}

// ---- Real/complex half-spectrum helpers (supports both even and odd half) ---

static void rfft_unpack_f64(double *outd, const double *rtw, size_t half, double scale) {
    const double z0_r = outd[0];
    const double z0_i = outd[1];
    outd[0] = (z0_r + z0_i) * scale;
    outd[1] = 0.0;
    outd[2 * half] = (z0_r - z0_i) * scale;
    outd[2 * half + 1] = 0.0;

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        outd[2 * q] = outd[2 * q] * scale;
        outd[2 * q + 1] = -outd[2 * q + 1] * scale;
    }

    const size_t pair_end = (half + 1u) >> 1;
    const double hscale = 0.5 * scale;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const double ar = outd[2 * k];
        const double ai = outd[2 * k + 1];
        const double br = outd[2 * mk];
        const double bi = outd[2 * mk + 1];

        const double er = (ar + br) * hscale;
        const double ei = (ai - bi) * hscale;
        const double or_ = (ai + bi) * hscale;
        const double oi = (br - ar) * hscale;

        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        const double tr = or_ * wr - oi * wi;
        const double ti = or_ * wi + oi * wr;

        outd[2 * k] = er + tr;
        outd[2 * k + 1] = ei + ti;
        outd[2 * mk] = er - tr;
        outd[2 * mk + 1] = -(ei - ti);
    }
}

static void rfft_unpack_f32(float *outf, const float *rtw, size_t half, float scale) {
    const float z0_r = outf[0];
    const float z0_i = outf[1];
    outf[0] = (z0_r + z0_i) * scale;
    outf[1] = 0.0f;
    outf[2 * half] = (z0_r - z0_i) * scale;
    outf[2 * half + 1] = 0.0f;

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        outf[2 * q] = outf[2 * q] * scale;
        outf[2 * q + 1] = -outf[2 * q + 1] * scale;
    }

    const size_t pair_end = (half + 1u) >> 1;
    const float hscale = 0.5f * scale;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const float ar = outf[2 * k];
        const float ai = outf[2 * k + 1];
        const float br = outf[2 * mk];
        const float bi = outf[2 * mk + 1];

        const float er = (ar + br) * hscale;
        const float ei = (ai - bi) * hscale;
        const float or_ = (ai + bi) * hscale;
        const float oi = (br - ar) * hscale;

        const float wr = rtw[2 * k];
        const float wi = rtw[2 * k + 1];
        const float tr = or_ * wr - oi * wi;
        const float ti = or_ * wi + oi * wr;

        outf[2 * k] = er + tr;
        outf[2 * k + 1] = ei + ti;
        outf[2 * mk] = er - tr;
        outf[2 * mk + 1] = -(ei - ti);
    }
}

// Populate the upper conjugate half `out[n - k] = conj(out[k])` after an rfft
// unpack, or apply inverse conjugation for `ifft(real)`.
static void mirror_real_c2c_f64(double *outd, size_t n, size_t half, bool is_inverse) {
    if (is_inverse) {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            const double r = outd[2 * k];
            const double i = outd[2 * k + 1];
            outd[2 * k + 1] = -i;
            outd[2 * rk] = r;
            outd[2 * rk + 1] = i;
        }
    } else {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            outd[2 * rk] = outd[2 * k];
            outd[2 * rk + 1] = -outd[2 * k + 1];
        }
    }
}

static void mirror_real_c2c_f32(float *outf, size_t n, size_t half, bool is_inverse) {
    if (is_inverse) {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            const float r = outf[2 * k];
            const float i = outf[2 * k + 1];
            outf[2 * k + 1] = -i;
            outf[2 * rk] = r;
            outf[2 * rk + 1] = i;
        }
    } else {
        for (size_t k = 1; k < half; k++) {
            const size_t rk = n - k;
            outf[2 * rk] = outf[2 * k];
            outf[2 * rk + 1] = -outf[2 * k + 1];
        }
    }
}

static bool irfft_pack_f64(const double *ind, double *packd, const double *rtw, size_t half) {
    const double y0_r = ind[0];
    const double y0_i = ind[1];
    const double ym_r = ind[2 * half];
    const double ym_i = ind[2 * half + 1];
    if (hk_fft_exp_too_large_f64(y0_r) || hk_fft_exp_too_large_f64(y0_i) ||
        hk_fft_exp_too_large_f64(ym_r) || hk_fft_exp_too_large_f64(ym_i)) {
        return false;
    }
    packd[0] = 0.5 * (y0_r + ym_r);
    packd[1] = 0.5 * (y0_r - ym_r);

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        const double yq_r = ind[2 * q];
        const double yq_i = ind[2 * q + 1];
        if (hk_fft_exp_too_large_f64(yq_r) || hk_fft_exp_too_large_f64(yq_i)) return false;
        packd[2 * q] = yq_r;
        packd[2 * q + 1] = -yq_i;
    }

    const size_t pair_end = (half + 1u) >> 1;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const double ar = ind[2 * k];
        const double ai = ind[2 * k + 1];
        const double br = ind[2 * mk];
        const double bi = ind[2 * mk + 1];
        if (hk_fft_exp_too_large_f64(ar) || hk_fft_exp_too_large_f64(ai) ||
            hk_fft_exp_too_large_f64(br) || hk_fft_exp_too_large_f64(bi)) {
            return false;
        }
        const double er = 0.5 * (ar + br);
        const double ei = 0.5 * (ai - bi);
        const double dr = 0.5 * (ar - br);
        const double di = 0.5 * (ai + bi);

        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        const double or_ = dr * wi - di * wr;
        const double oi = dr * wr + di * wi;

        packd[2 * k] = er + or_;
        packd[2 * k + 1] = ei + oi;
        packd[2 * mk] = er - or_;
        packd[2 * mk + 1] = -(ei - oi);
    }
    return true;
}

static bool irfft_pack_f32(const float *inf, float *packf, const float *rtw, size_t half) {
    const float y0_r = inf[0];
    const float y0_i = inf[1];
    const float ym_r = inf[2 * half];
    const float ym_i = inf[2 * half + 1];
    if (hk_fft_exp_too_large_f32(y0_r) || hk_fft_exp_too_large_f32(y0_i) ||
        hk_fft_exp_too_large_f32(ym_r) || hk_fft_exp_too_large_f32(ym_i)) {
        return false;
    }
    packf[0] = 0.5f * (y0_r + ym_r);
    packf[1] = 0.5f * (y0_r - ym_r);

    if ((half & 1u) == 0) {
        const size_t q = half >> 1;
        const float yq_r = inf[2 * q];
        const float yq_i = inf[2 * q + 1];
        if (hk_fft_exp_too_large_f32(yq_r) || hk_fft_exp_too_large_f32(yq_i)) return false;
        packf[2 * q] = yq_r;
        packf[2 * q + 1] = -yq_i;
    }

    const size_t pair_end = (half + 1u) >> 1;
    for (size_t k = 1; k < pair_end; k++) {
        const size_t mk = half - k;
        const float ar = inf[2 * k];
        const float ai = inf[2 * k + 1];
        const float br = inf[2 * mk];
        const float bi = inf[2 * mk + 1];
        if (hk_fft_exp_too_large_f32(ar) || hk_fft_exp_too_large_f32(ai) ||
            hk_fft_exp_too_large_f32(br) || hk_fft_exp_too_large_f32(bi)) {
            return false;
        }
        const float er = 0.5f * (ar + br);
        const float ei = 0.5f * (ai - bi);
        const float dr = 0.5f * (ar - br);
        const float di = 0.5f * (ai + bi);

        const float wr = rtw[2 * k];
        const float wi = rtw[2 * k + 1];
        const float or_ = dr * wi - di * wr;
        const float oi = dr * wr + di * wi;

        packf[2 * k] = er + or_;
        packf[2 * k + 1] = ei + oi;
        packf[2 * mk] = er - or_;
        packf[2 * mk + 1] = -(ei - oi);
    }
    return true;
}

// ---- Cross-column unpack/pack for batched axis=0 rfft/irfft ---------------

// Check raw IEEE-754 float64 exponent bits on `count` contiguous doubles before
// modifying `dst` in `fft`/`rfft` real-pack passes.
static inline bool any_f64_exp_too_large(const double *src, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (hk_fft_exp_too_large_f64(src[i])) return true;
    }
    return false;
}

static bool rfft_cols_pack_f64(const double *src, size_t in_rows, size_t half, size_t cols,
                               double *dst_c128) {
    const size_t n = 2 * half;
    const size_t avail_rows = in_rows < n ? in_rows : n;
    if (any_f64_exp_too_large(src, avail_rows * cols)) return false;
    for (size_t r = 0; r < half; r++) {
        const size_t r0 = 2 * r;
        const size_t r1 = r0 + 1;
        const double *row0 = (r0 < avail_rows) ? (src + r0 * cols) : NULL;
        const double *row1 = (r1 < avail_rows) ? (src + r1 * cols) : NULL;
        double *out_row = dst_c128 + 2 * r * cols;
        for (size_t c = 0; c < cols; c++) {
            out_row[2 * c] = row0 != NULL ? row0[c] : 0.0;
            out_row[2 * c + 1] = row1 != NULL ? row1[c] : 0.0;
        }
    }
    return true;
}

static void rfft_cols_unpack_f64(const double *z_c128, size_t half, size_t cols,
                                 const double *rtw, double *out_c128, double scale) {
    const double *z0 = z_c128;
    double *y0 = out_c128;
    double *yh = out_c128 + 2 * half * cols;
    for (size_t c = 0; c < cols; c++) {
        const double r = z0[2 * c];
        const double i = z0[2 * c + 1];
        y0[2 * c] = (r + i) * scale;
        y0[2 * c + 1] = 0.0;
        yh[2 * c] = (r - i) * scale;
        yh[2 * c + 1] = 0.0;
    }

    const size_t quarter = half >> 1;
    const double *zq = z_c128 + 2 * quarter * cols;
    double *yq = out_c128 + 2 * quarter * cols;
    for (size_t c = 0; c < cols; c++) {
        yq[2 * c] = zq[2 * c] * scale;
        yq[2 * c + 1] = -zq[2 * c + 1] * scale;
    }

    const double hscale = 0.5 * scale;
    for (size_t k = 1; k < quarter; k++) {
        const size_t mk = half - k;
        const double *za = z_c128 + 2 * k * cols;
        const double *zb = z_c128 + 2 * mk * cols;
        double *yk = out_c128 + 2 * k * cols;
        double *ymk = out_c128 + 2 * mk * cols;
        const double wr = rtw[2 * k];
        const double wi = rtw[2 * k + 1];
        for (size_t c = 0; c < cols; c++) {
            const double ar = za[2 * c];
            const double ai = za[2 * c + 1];
            const double br = zb[2 * c];
            const double bi = zb[2 * c + 1];
            const double er = (ar + br) * hscale;
            const double ei = (ai - bi) * hscale;
            const double or_ = (ai + bi) * hscale;
            const double oi = (br - ar) * hscale;
            const double tr = or_ * wr - oi * wi;
            const double ti = or_ * wi + oi * wr;
            yk[2 * c] = er + tr;
            yk[2 * c + 1] = ei + ti;
            ymk[2 * c] = er - tr;
            ymk[2 * c + 1] = -(ei - ti);
        }
    }
}

// ---- Complex-to-complex: np.fft.fft and np.fft.ifft -----------------------

static PyObject *try_c2c(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool is_inverse) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64_family = (in_type == NPY_CDOUBLE || in_type == NPY_DOUBLE);
    const bool is_f32_family = (in_type == NPY_CFLOAT || in_type == NPY_FLOAT);
    if (!is_f64_family && !is_f32_family) HK_DECLINE(NULL);
    const bool is_real_in = (in_type == NPY_DOUBLE || in_type == NPY_FLOAT);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], dim_in, &n)) HK_DECLINE(NULL);
    if (n < 1 || n > HK_FFT_MAX_N) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);

    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(n, HK_FFT_MAX_N);
    const bool use_cols = (inner >= 2);

    // Cross-column kernel handles power-of-two c128/f64 up to HK_FFT_COLS_MAX_ROWS.
    if (use_cols) {
        if (!is_f64_family || !is_pow2 || n > HK_FFT_COLS_MAX_ROWS) HK_DECLINE(NULL);
    } else if (is_f32_family) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (!is_pow2 && !use_smooth) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], is_inverse, n, &scale)) HK_DECLINE(NULL);

    const int out_type = is_f64_family ? NPY_CDOUBLE : NPY_CFLOAT;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)n;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const int64_t direction = is_inverse ? 1 : -1;
    const size_t in_dim = (size_t)dim_in;
    const size_t total_elems = outer * n * inner;
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter = HK_FFT_INEXACT_C128;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (use_cols) {
        counter = is_inverse ? HK_IFFT_COLS_INEXACT_C128 : HK_FFT_COLS_INEXACT_C128;
        const double _Complex *tw = get_c128_pow2_twiddles(n);
        if (tw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const size_t cap_cols = inner < HK_FFT_COLS_SCRATCH_CAP ? inner : HK_FFT_COLS_SCRATCH_CAP;
        const size_t kern_scratch_elems = n * cap_cols;
        const bool need_copy = is_real_in || in_dim < n;
        const size_t copy_elems = need_copy ? (n * inner) : 0;
        double _Complex *work = alloc_work_c128(kern_scratch_elems + copy_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *scratch = work;
        double _Complex *in_buf = need_copy ? (work + kern_scratch_elems) : NULL;

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_elem_bytes = (size_t)PyArray_ITEMSIZE(a);
        const size_t in_slice_bytes = in_dim * inner * in_elem_bytes;
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = n * inner;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const void *slice_raw = in_base + o * in_slice_bytes;
            const double _Complex *slice_in;
            if (need_copy) {
                prepare_c128_input(slice_raw, is_real_in, in_dim, inner, n, in_buf);
                slice_in = in_buf;
            } else {
                slice_in = (const double _Complex *)slice_raw;
            }
            status = fft_cols_inexact_c128(
                slice_in, tw, out_base + o * out_slice_elems, scratch, n, inner, direction, scale);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else if (is_f32_family) {
        counter = is_inverse ? HK_IFFT_INEXACT_C64 : HK_FFT_INEXACT_C64;
        const bool rfft_fast = is_real_in && in_dim >= n && hk_is_pow2_in_range(n, HK_FFT_RFFT_MIN_N, HK_FFT_MAX_N);
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        const float _Complex *tw = get_c64_pow2_twiddles(k_n);
        const float *rtw = rfft_fast ? get_c64_pow2_rfft_twiddles(n) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        float _Complex *work = alloc_work_c64(k_n + copy_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *scratch = work;
        float _Complex *in_buf = need_copy ? (work + k_n) : NULL;

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const void *slice_raw = in_base + o * in_slice_bytes;
            float _Complex *slice_out = out_base + o * n;
            if (rfft_fast) {
                status = fft_inexact_c64((const float _Complex *)slice_raw, tw, slice_out,
                                         scratch, k_n, -1, 1.0f);
                if (status == 0) {
                    rfft_unpack_f32((float *)slice_out, rtw, k_n, (float)scale);
                    mirror_real_c2c_f32((float *)slice_out, n, k_n, is_inverse);
                }
            } else {
                const float _Complex *slice_in;
                if (need_copy) {
                    prepare_c64_input(slice_raw, is_real_in, in_dim, n, in_buf);
                    slice_in = in_buf;
                } else {
                    slice_in = (const float _Complex *)slice_raw;
                }
                status = fft_inexact_c64(slice_in, tw, slice_out, scratch, n, direction, (float)scale);
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else if (use_smooth) {
        counter = is_inverse ? HK_IFFT_SMOOTH_INEXACT_C128 : HK_FFT_SMOOTH_INEXACT_C128;
        const bool rfft_fast = is_real_in && in_dim >= n && n >= HK_FFT_RFFT_MIN_N && (n & 1u) == 0;
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        bool own_tw = false, own_rtw = false;
        const double _Complex *tw = get_smooth_c2c_twiddles(k_n, &own_tw);
        const double *rtw = rfft_fast ? get_smooth_rfft_twiddles(n, &own_rtw) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            if (own_tw) free((void *)tw);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        double _Complex *work = alloc_work_c128(k_n + copy_elems, stack_buf);
        if (work == NULL) {
            if (own_tw) free((void *)tw);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *scratch = work;
        double _Complex *in_buf = need_copy ? (work + k_n) : NULL;

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const void *slice_raw = in_base + o * in_slice_bytes;
            double _Complex *slice_out = out_base + o * n;
            if (rfft_fast) {
                status = fft_smooth_inexact_c128((const double _Complex *)slice_raw, tw, slice_out,
                                                scratch, k_n, -1, 1.0);
                if (status == 0) {
                    rfft_unpack_f64((double *)slice_out, rtw, k_n, scale);
                    mirror_real_c2c_f64((double *)slice_out, n, k_n, is_inverse);
                }
            } else {
                const double _Complex *slice_in;
                if (need_copy) {
                    prepare_c128_input(slice_raw, is_real_in, in_dim, 1, n, in_buf);
                    slice_in = in_buf;
                } else {
                    slice_in = (const double _Complex *)slice_raw;
                }
                status = fft_smooth_inexact_c128(slice_in, tw, slice_out, scratch, n, direction, scale);
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (own_tw) free((void *)tw);
        if (own_rtw) free((void *)rtw);
    } else {
        counter = is_inverse ? HK_IFFT_INEXACT_C128 : HK_FFT_INEXACT_C128;
        const bool rfft_fast = is_real_in && in_dim >= n && n >= HK_FFT_RFFT_MIN_N;
        const size_t k_n = rfft_fast ? (n >> 1) : n;
        const double _Complex *tw = get_c128_pow2_twiddles(k_n);
        const double *rtw = rfft_fast ? get_c128_pow2_rfft_twiddles(n) : NULL;
        if (tw == NULL || (rfft_fast && rtw == NULL)) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_copy = !rfft_fast && (is_real_in || in_dim < n);
        const size_t copy_elems = need_copy ? n : 0;
        double _Complex *work = alloc_work_c128(k_n + copy_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *scratch = work;
        double _Complex *in_buf = need_copy ? (work + k_n) : NULL;

        const char *in_base = (const char *)PyArray_DATA(a);
        const size_t in_slice_bytes = in_dim * (size_t)PyArray_ITEMSIZE(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const void *slice_raw = in_base + o * in_slice_bytes;
            double _Complex *slice_out = out_base + o * n;
            if (rfft_fast) {
                status = fft_inexact_c128((const double _Complex *)slice_raw, tw, slice_out,
                                          scratch, k_n, -1, 1.0);
                if (status == 0) {
                    rfft_unpack_f64((double *)slice_out, rtw, k_n, scale);
                    mirror_real_c2c_f64((double *)slice_out, n, k_n, is_inverse);
                }
            } else {
                const double _Complex *slice_in;
                if (need_copy) {
                    prepare_c128_input(slice_raw, is_real_in, in_dim, 1, n, in_buf);
                    slice_in = in_buf;
                } else {
                    slice_in = (const double _Complex *)slice_raw;
                }
                status = fft_inexact_c128(slice_in, tw, slice_out, scratch, n, direction, scale);
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Real-to-complex: np.fft.rfft -----------------------------------------

static PyObject *try_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_f64 = (in_type == NPY_DOUBLE);
    const bool is_f32 = (in_type == NPY_FLOAT);
    if (!is_f64 && !is_f32) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], dim_in, &n)) HK_DECLINE(NULL);
    if (n < HK_FFT_RFFT_MIN_N || n > HK_FFT_MAX_N || (n & 1u) != 0) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);

    const size_t half = n >> 1;
    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(half, HK_FFT_MAX_N);
    const bool use_cols = (inner >= 2);

    if (use_cols) {
        if (!is_f64 || !is_pow2 || half > HK_FFT_COLS_MAX_ROWS) HK_DECLINE(NULL);
    } else if (is_f32) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (!is_pow2 && !use_smooth) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], false, n, &scale)) HK_DECLINE(NULL);

    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)(half + 1);

    const int out_type = is_f64 ? NPY_CDOUBLE : NPY_CFLOAT;
    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t in_dim = (size_t)dim_in;
    const size_t total_elems = outer * half * inner;
    const bool release_gil = total_elems >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter = HK_RFFT_INEXACT_F64;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (use_cols) {
        counter = HK_RFFT_INEXACT_F64;
        const double _Complex *tw_half = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        // Pack (half, inner) pairs -> fft_cols_inexact_c128 -> unpack into (half+1, inner) out.
        const size_t cap_cols = inner < HK_FFT_COLS_SCRATCH_CAP ? inner : HK_FFT_COLS_SCRATCH_CAP;
        const size_t pack_elems = half * inner;
        const size_t fft_elems = half * inner;
        const size_t kern_elems = half * cap_cols;
        double _Complex *work = alloc_work_c128(pack_elems + fft_elems + kern_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *pack_buf = work;
        double _Complex *z_buf = work + pack_elems;
        double _Complex *scratch = z_buf + fft_elems;

        const double *in_base = (const double *)PyArray_DATA(a);
        const size_t in_slice_elems = in_dim * inner;
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = (half + 1) * inner;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            if (!rfft_cols_pack_f64(in_base + o * in_slice_elems, in_dim, half, inner, (double *)pack_buf)) {
                status = HK_KERNEL_DECLINED;
                break;
            }
            status = fft_cols_inexact_c128(pack_buf, tw_half, z_buf, scratch, half, inner, -1, 1.0);
            if (status == 0) {
                rfft_cols_unpack_f64((const double *)z_buf, half, inner, rtw,
                                     (double *)(out_base + o * out_slice_elems), scale);
            }
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else if (is_f32) {
        counter = HK_RFFT_INEXACT_F32;
        const float _Complex *tw_half = get_c64_pow2_twiddles(half);
        const float *rtw = get_c64_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c64 = need_pad ? half : 0;
        float _Complex *work = alloc_work_c64(half + pad_c64, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *scratch = work;
        float *pad_f32 = need_pad ? (float *)(work + half) : NULL;

        const float *in_base = (const float *)PyArray_DATA(a);
        float _Complex *out_base = (float _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const float *slice_raw = in_base + o * in_dim;
            const float _Complex *z_in;
            if (need_pad) {
                memcpy(pad_f32, slice_raw, in_dim * sizeof(float));
                memset(pad_f32 + in_dim, 0, (n - in_dim) * sizeof(float));
                z_in = (const float _Complex *)pad_f32;
            } else {
                z_in = (const float _Complex *)slice_raw;
            }
            float _Complex *z_out = out_base + o * out_slice_elems;
            status = fft_inexact_c64(z_in, tw_half, z_out, scratch, half, -1, 1.0f);
            if (status == 0) rfft_unpack_f32((float *)z_out, rtw, half, (float)scale);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else if (use_smooth) {
        counter = HK_RFFT_SMOOTH_INEXACT_F64;
        bool own_tw = false, own_rtw = false;
        const double _Complex *tw_half = get_smooth_c2c_twiddles(half, &own_tw);
        const double *rtw = get_smooth_rfft_twiddles(n, &own_rtw);
        if (tw_half == NULL || rtw == NULL) {
            if (own_tw) free((void *)tw_half);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c128 = need_pad ? half : 0;
        double _Complex *work = alloc_work_c128(half + pad_c128, stack_buf);
        if (work == NULL) {
            if (own_tw) free((void *)tw_half);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *scratch = work;
        double *pad_f64 = need_pad ? (double *)(work + half) : NULL;

        const double *in_base = (const double *)PyArray_DATA(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const double *slice_raw = in_base + o * in_dim;
            const double _Complex *z_in;
            if (need_pad) {
                memcpy(pad_f64, slice_raw, in_dim * sizeof(double));
                memset(pad_f64 + in_dim, 0, (n - in_dim) * sizeof(double));
                z_in = (const double _Complex *)pad_f64;
            } else {
                z_in = (const double _Complex *)slice_raw;
            }
            double _Complex *z_out = out_base + o * out_slice_elems;
            status = fft_smooth_inexact_c128(z_in, tw_half, z_out, scratch, half, -1, 1.0);
            if (status == 0) rfft_unpack_f64((double *)z_out, rtw, half, scale);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (own_tw) free((void *)tw_half);
        if (own_rtw) free((void *)rtw);
    } else {
        counter = HK_RFFT_INEXACT_F64;
        const double _Complex *tw_half = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        const bool need_pad = (in_dim < n);
        const size_t pad_c128 = need_pad ? half : 0;
        double _Complex *work = alloc_work_c128(half + pad_c128, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *scratch = work;
        double *pad_f64 = need_pad ? (double *)(work + half) : NULL;

        const double *in_base = (const double *)PyArray_DATA(a);
        double _Complex *out_base = (double _Complex *)PyArray_DATA(out);
        const size_t out_slice_elems = half + 1;

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const double *slice_raw = in_base + o * in_dim;
            const double _Complex *z_in;
            if (need_pad) {
                memcpy(pad_f64, slice_raw, in_dim * sizeof(double));
                memset(pad_f64 + in_dim, 0, (n - in_dim) * sizeof(double));
                z_in = (const double _Complex *)pad_f64;
            } else {
                z_in = (const double _Complex *)slice_raw;
            }
            double _Complex *z_out = out_base + o * out_slice_elems;
            status = fft_inexact_c128(z_in, tw_half, z_out, scratch, half, -1, 1.0);
            if (status == 0) rfft_unpack_f64((double *)z_out, rtw, half, scale);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Complex-to-real: np.fft.irfft ----------------------------------------

static PyObject *try_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a)) HK_DECLINE(NULL);
    const int in_type = PyArray_TYPE(a);
    const bool is_c128 = (in_type == NPY_CDOUBLE);
    const bool is_c64 = (in_type == NPY_CFLOAT);
    if (!is_c128 && !is_c64) HK_DECLINE(NULL);

    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp m_in = PyArray_DIM(a, axis);
    size_t n = 0;
    if (!parse_n_target(bound[1], 2 * (m_in - 1), &n)) HK_DECLINE(NULL);
    if (n < HK_FFT_RFFT_MIN_N || n > HK_FFT_MAX_N || (n & 1u) != 0) HK_DECLINE(NULL);

    size_t outer = 1, inner = 1;
    shape_products(a, axis, &outer, &inner);
    if (inner != 1) HK_DECLINE(NULL);

    const size_t half = n >> 1;
    const bool is_pow2 = (n & (n - 1)) == 0;
    const bool use_smooth = !is_pow2 && hk_is_smooth_235(half, HK_FFT_MAX_N);
    if (is_c64) {
        if (!is_pow2) HK_DECLINE(NULL);
    } else {
        if (!is_pow2 && !use_smooth) HK_DECLINE(NULL);
    }

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], true, n, &scale)) HK_DECLINE(NULL);

    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)n;

    const int out_type = is_c128 ? NPY_DOUBLE : NPY_FLOAT;
    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, out_type, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t in_bins = (size_t)m_in;
    const bool need_pad = (in_bins < half + 1);
    const size_t pad_elems = need_pad ? (half + 1) : 0;
    const bool release_gil = (outer * half) >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;
    hk_kernel counter = HK_IRFFT_INEXACT_C128;

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];

    if (is_c64) {
        counter = HK_IRFFT_INEXACT_C64;
        const float _Complex *tw_half = get_c64_pow2_twiddles(half);
        const float *rtw = get_c64_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *work = alloc_work_c64(n + pad_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        float _Complex *pack_buf = work;
        float _Complex *scratch = work + half;
        float _Complex *pad_buf = need_pad ? (work + n) : NULL;

        const float _Complex *in_base = (const float _Complex *)PyArray_DATA(a);
        float *out_base = (float *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const float _Complex *slice_in = in_base + o * in_bins;
            const float *pack_src;
            if (need_pad) {
                memcpy(pad_buf, slice_in, in_bins * sizeof(float _Complex));
                memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(float _Complex));
                pack_src = (const float *)pad_buf;
            } else {
                pack_src = (const float *)slice_in;
            }
            if (!irfft_pack_f32(pack_src, (float *)pack_buf, rtw, half)) {
                status = HK_KERNEL_DECLINED;
                break;
            }
            status = fft_inexact_c64(pack_buf, tw_half, (float _Complex *)(out_base + o * n),
                                     scratch, half, 1, (float)(scale * 2.0));
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    } else if (use_smooth) {
        counter = HK_IRFFT_SMOOTH_INEXACT_C128;
        bool own_tw = false, own_rtw = false;
        const double _Complex *tw_half = get_smooth_c2c_twiddles(half, &own_tw);
        const double *rtw = get_smooth_rfft_twiddles(n, &own_rtw);
        if (tw_half == NULL || rtw == NULL) {
            if (own_tw) free((void *)tw_half);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *work = alloc_work_c128(n + pad_elems, stack_buf);
        if (work == NULL) {
            if (own_tw) free((void *)tw_half);
            if (own_rtw) free((void *)rtw);
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *pack_buf = work;
        double _Complex *scratch = work + half;
        double _Complex *pad_buf = need_pad ? (work + n) : NULL;

        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        double *out_base = (double *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const double _Complex *slice_in = in_base + o * in_bins;
            const double *pack_src;
            if (need_pad) {
                memcpy(pad_buf, slice_in, in_bins * sizeof(double _Complex));
                memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(double _Complex));
                pack_src = (const double *)pad_buf;
            } else {
                pack_src = (const double *)slice_in;
            }
            if (!irfft_pack_f64(pack_src, (double *)pack_buf, rtw, half)) {
                status = HK_KERNEL_DECLINED;
                break;
            }
            status = fft_smooth_inexact_c128(pack_buf, tw_half,
                                             (double _Complex *)(out_base + o * n),
                                             scratch, half, 1, scale * 2.0);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
        if (own_tw) free((void *)tw_half);
        if (own_rtw) free((void *)rtw);
    } else {
        counter = HK_IRFFT_INEXACT_C128;
        const double _Complex *tw_half = get_c128_pow2_twiddles(half);
        const double *rtw = get_c128_pow2_rfft_twiddles(n);
        if (tw_half == NULL || rtw == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *work = alloc_work_c128(n + pad_elems, stack_buf);
        if (work == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
        double _Complex *pack_buf = work;
        double _Complex *scratch = work + half;
        double _Complex *pad_buf = need_pad ? (work + n) : NULL;

        const double _Complex *in_base = (const double _Complex *)PyArray_DATA(a);
        double *out_base = (double *)PyArray_DATA(out);

        PyThreadState *saved = release_gil ? PyEval_SaveThread() : NULL;
        for (size_t o = 0; o < outer && status == 0; o++) {
            const double _Complex *slice_in = in_base + o * in_bins;
            const double *pack_src;
            if (need_pad) {
                memcpy(pad_buf, slice_in, in_bins * sizeof(double _Complex));
                memset(pad_buf + in_bins, 0, (half + 1 - in_bins) * sizeof(double _Complex));
                pack_src = (const double *)pad_buf;
            } else {
                pack_src = (const double *)slice_in;
            }
            if (!irfft_pack_f64(pack_src, (double *)pack_buf, rtw, half)) {
                status = HK_KERNEL_DECLINED;
                break;
            }
            status = fft_inexact_c128(pack_buf, tw_half,
                                      (double _Complex *)(out_base + o * n),
                                      scratch, half, 1, scale * 2.0);
        }
        if (saved != NULL) PyEval_RestoreThread(saved);
    }

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(counter);
    return (PyObject *)out;
}

// ---- Entry points called by hook_function.c -------------------------------

PyObject *hk_try_fft_fft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_c2c(args, nargs, kwnames, false);
}

PyObject *hk_try_fft_ifft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_c2c(args, nargs, kwnames, true);
}

PyObject *hk_try_fft_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_rfft(args, nargs, kwnames);
}

PyObject *hk_try_fft_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return try_irfft(args, nargs, kwnames);
}
