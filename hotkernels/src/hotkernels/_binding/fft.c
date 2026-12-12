// FFT hooks for `np.fft.fft`, `np.fft.ifft`, `np.fft.rfft`, and `np.fft.irfft`,
// active only under `hotkernels.install(inexact=True)`. See docs/fft-design.md.
//
// All four operations are served by the clean-room leaf assembly kernel
// `fft_inexact_c128` on single contiguous power-of-two transforms up to
// HK_FFT_MAX_N (1D arrays, or ND arrays whose other axes all have length 1):
// - `np.fft.fft` and `np.fft.ifft` call `fft_inexact_c128` directly on
//   C-contiguous complex128 inputs.
// - `np.fft.rfft` views contiguous float64[N] as complex128[N/2], runs
//   `fft_inexact_c128` of length N/2 directly into `out[0..N/2)`, and applies
//   one in-place O(N/2) real-to-complex unpack pass.
// - `np.fft.irfft` applies one O(N/2) Hermitian pack pass into scratch and
//   runs `fft_inexact_c128` of length N/2 directly into `out` viewed as
//   complex128[N/2].
//
// Multi-slice batched calls (batches >= 2) are left to NumPy, where pocketfft's
// cross-batch SIMD vectorization already runs at ~3 ns/pt without transposes.
//
// Twiddle tables are computed once per power-of-two length and cached read-only
// across calls (lock-free atomic load after first publication). Working scratch
// buffers live on the stack up to HK_FFT_STACK_SCRATCH_N elements and in a
// thread-local reusable buffer above.
#include "binding.h"

#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Maximum power-of-two transform length served by `fft_inexact_c128` (2^20).
#define HK_FFT_MAX_LOG2 20
#define HK_FFT_MAX_N 1048576
_Static_assert(HK_FFT_MAX_N == ((size_t)1 << HK_FFT_MAX_LOG2),
               "HK_FFT_MAX_N must equal 2^HK_FFT_MAX_LOG2");
// Minimum power-of-two transform length for `rfft` and `irfft` (N/2 >= 2).
#define HK_FFT_RFFT_MIN_N 4
// Stack scratch capacity (in complex128 elements): 256 * 16 = 4 KB.
#define HK_FFT_STACK_SCRATCH_N 256
// Minimum complex elements for releasing the Python GIL.
#define HK_FFT_GIL_MIN_ELEMENTS 256

// Read-only cached stage-packed forward twiddle tables, indexed by log2(n).
// Slot k holds an array of (1 << k) complex128 entries matching
// `kernels/fft_inexact_c128/spec.py:build_twiddles`.
static _Atomic(double _Complex *) c2c_twiddle_cache[HK_FFT_MAX_LOG2 + 1];

// Read-only cached real-FFT half-length unpack/pack twiddles, indexed by log2(N)
// for N >= 4: slot k holds (N / 4) complex128 entries W_N^j = exp(-2*pi*i * j / N)
// for j = 0 .. N/4 - 1 (as 2 * (N/4) doubles).
static _Atomic(double *) rfft_twiddle_cache[HK_FFT_MAX_LOG2 + 1];

// Thread-local reusable scratch buffer for large transforms and 2D axis=0 tiles.
static _Thread_local double _Complex *tls_scratch = NULL;
static _Thread_local size_t tls_scratch_cap = 0;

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

static inline bool hk_fft_exp_too_large(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) >= 0x700ULL;
}

// Return a reusable scratch buffer of at least `count` complex128 elements,
// or NULL on allocation failure.
static double _Complex *get_tls_scratch(size_t count) {
    if (count <= tls_scratch_cap) return tls_scratch;
    double _Complex *grown = (double _Complex *)realloc(tls_scratch, count * sizeof(double _Complex));
    if (grown == NULL) return NULL;
    tls_scratch = grown;
    tls_scratch_cap = count;
    return tls_scratch;
}

// Return the cached stage-packed forward twiddle table for power-of-two `n`,
// building and publishing it lazily on first use.
static const double _Complex *get_c2c_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double _Complex *cached = atomic_load_explicit(&c2c_twiddle_cache[p], memory_order_acquire);
    if (cached != NULL) return cached;

    double *raw = (double *)malloc(2 * n * sizeof(double));
    if (raw == NULL) return NULL;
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

    double _Complex *built = (double _Complex *)raw;
    double _Complex *expected = NULL;
    if (!atomic_compare_exchange_strong_explicit(
            &c2c_twiddle_cache[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(raw);
        return expected;
    }
    return built;
}

// Return cached W_N^k = (cos(2*pi*k/N), -sin(2*pi*k/N)) for k = 0 .. N/4 - 1.
static const double *get_rfft_twiddles(size_t n) {
    const unsigned p = hk_log2_pow2(n);
    double *cached = atomic_load_explicit(&rfft_twiddle_cache[p], memory_order_acquire);
    if (cached != NULL) return cached;

    const size_t q = n >> 2;  // N / 4 >= 1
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
            &rfft_twiddle_cache[p], &expected, built, memory_order_release, memory_order_acquire)) {
        free(built);
        return expected;
    }
    return built;
}

// Parse `norm` argument ("backward"/None, "ortho", "forward") and compute the
// corresponding output scale factor for a transform of length `n`.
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

// Parse `axis` argument: omitted defaults to `ndim - 1`; explicit None declines.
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

// Parse optional `n` argument and verify it equals `expected_n`.
static bool parse_matching_n(PyObject *n_obj, npy_intp expected_n) {
    if (n_obj == NULL || n_obj == Py_None) return true;
    if (!PyLong_CheckExact(n_obj)) HK_DECLINE(false);
    int overflow = 0;
    const long long val = PyLong_AsLongLongAndOverflow(n_obj, &overflow);
    if (overflow != 0 || val != (long long)expected_n) HK_DECLINE(false);
    return true;
}

// Validate caller-provided `out` or allocate a new C-contiguous output array.
// Returns a new reference on success, or NULL on decline. Sets `*allocated` to
// true when this helper allocated the array (so callers drop it on kernel decline).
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

// ---- Complex-to-complex: np.fft.fft and np.fft.ifft -----------------------

static PyObject *try_c2c(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool is_inverse) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a) || PyArray_TYPE(a) != NPY_CDOUBLE) HK_DECLINE(NULL);
    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim = PyArray_DIM(a, axis);
    // Single-transform fast path only: multi-slice batches go to NumPy, where
    // pocketfft's cross-batch SIMD beats repeated 1D calls (docs/fft-design.md).
    if (PyArray_SIZE(a) != dim) HK_DECLINE(NULL);
    if (!parse_matching_n(bound[1], dim)) HK_DECLINE(NULL);
    const size_t n = (size_t)dim;
    if (!hk_is_pow2_in_range(n, 1, HK_FFT_MAX_N)) HK_DECLINE(NULL);

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], is_inverse, n, &scale)) HK_DECLINE(NULL);

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, PyArray_DIMS(a), NPY_CDOUBLE, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const double _Complex *tw = get_c2c_twiddles(n);
    if (tw == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];
    double _Complex *scratch = (n <= HK_FFT_STACK_SCRATCH_N) ? stack_buf : get_tls_scratch(n);
    if (scratch == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    const double _Complex *in_ptr = (const double _Complex *)PyArray_DATA(a);
    double _Complex *out_ptr = (double _Complex *)PyArray_DATA(out);
    const int64_t direction = is_inverse ? 1 : -1;
    const bool release_gil = n >= HK_FFT_GIL_MIN_ELEMENTS;

    PyThreadState *saved_thread = release_gil ? PyEval_SaveThread() : NULL;
    const size_t status = fft_inexact_c128(in_ptr, tw, out_ptr, scratch, n, direction, scale);
    if (saved_thread != NULL) PyEval_RestoreThread(saved_thread);

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(is_inverse ? HK_IFFT_INEXACT_C128 : HK_FFT_INEXACT_C128);
    return (PyObject *)out;
}

// ---- Real-to-complex: np.fft.rfft -----------------------------------------

// In-place unpack of an (N/2)-point complex DFT Z[0..M-1] stored at `outd[0..2M)`
// into the (M + 1)-point Hermitian spectrum Y[0..M] at `outd[0..2(M+1))`, scaled
// by `scale`. `rtw` holds W_N^k = (cos(2*pi*k/N), -sin(2*pi*k/N)) for k < M/2.
static void rfft_unpack_inplace(double *outd, const double *rtw, size_t half, double scale) {
    const double z0_r = outd[0];
    const double z0_i = outd[1];
    outd[0] = (z0_r + z0_i) * scale;
    outd[1] = 0.0;
    outd[2 * half] = (z0_r - z0_i) * scale;
    outd[2 * half + 1] = 0.0;

    const size_t quarter = half >> 1;
    outd[2 * quarter] = outd[2 * quarter] * scale;
    outd[2 * quarter + 1] = -outd[2 * quarter + 1] * scale;

    const double hscale = 0.5 * scale;
    for (size_t k = 1; k < quarter; k++) {
        const size_t mk = half - k;
        const double ar = outd[2 * k];
        const double ai = outd[2 * k + 1];
        const double br = outd[2 * mk];
        const double bi = outd[2 * mk + 1];

        // E = 0.5 * (A + conj(B)), O = -0.5i * (A - conj(B)), scaled by scale.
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

static PyObject *try_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a) || PyArray_TYPE(a) != NPY_DOUBLE) HK_DECLINE(NULL);
    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp dim = PyArray_DIM(a, axis);
    if (PyArray_SIZE(a) != dim) HK_DECLINE(NULL);
    if (!parse_matching_n(bound[1], dim)) HK_DECLINE(NULL);
    const size_t n = (size_t)dim;
    if (!hk_is_pow2_in_range(n, HK_FFT_RFFT_MIN_N, HK_FFT_MAX_N)) HK_DECLINE(NULL);

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], false, n, &scale)) HK_DECLINE(NULL);

    const size_t half = n >> 1;
    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)(half + 1);

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, NPY_CDOUBLE, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const double _Complex *tw_half = get_c2c_twiddles(half);
    const double *rtw = get_rfft_twiddles(n);
    if (tw_half == NULL || rtw == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];
    double _Complex *scratch = (half <= HK_FFT_STACK_SCRATCH_N) ? stack_buf : get_tls_scratch(half);
    if (scratch == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    const double _Complex *z_in = (const double _Complex *)PyArray_DATA(a);
    double _Complex *z_out = (double _Complex *)PyArray_DATA(out);
    const bool release_gil = half >= HK_FFT_GIL_MIN_ELEMENTS;

    PyThreadState *saved_thread = release_gil ? PyEval_SaveThread() : NULL;
    const size_t status = fft_inexact_c128(z_in, tw_half, z_out, scratch, half, -1, 1.0);
    if (status == 0) rfft_unpack_inplace((double *)z_out, rtw, half, scale);
    if (saved_thread != NULL) PyEval_RestoreThread(saved_thread);

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(HK_RFFT_INEXACT_F64);
    return (PyObject *)out;
}

// ---- Complex-to-real: np.fft.irfft ----------------------------------------

// Pack Hermitian spectrum Y[0..half] into complex128[half] buffer `packd`,
// checking IEEE-754 exponent < 0x700 on EVERY input component (including
// Y[0].imag and Y[half].imag, where NumPy propagates NaN). Returns false to
// decline if any component is non-finite or >= 2^769.
static bool irfft_pack(const double *ind, double *packd, const double *rtw, size_t half) {
    const double y0_r = ind[0];
    const double y0_i = ind[1];
    const double ym_r = ind[2 * half];
    const double ym_i = ind[2 * half + 1];
    if (hk_fft_exp_too_large(y0_r) || hk_fft_exp_too_large(y0_i) ||
        hk_fft_exp_too_large(ym_r) || hk_fft_exp_too_large(ym_i)) {
        return false;
    }
    packd[0] = 0.5 * (y0_r + ym_r);
    packd[1] = 0.5 * (y0_r - ym_r);

    const size_t quarter = half >> 1;
    const double yq_r = ind[2 * quarter];
    const double yq_i = ind[2 * quarter + 1];
    if (hk_fft_exp_too_large(yq_r) || hk_fft_exp_too_large(yq_i)) return false;
    packd[2 * quarter] = yq_r;
    packd[2 * quarter + 1] = -yq_i;

    for (size_t k = 1; k < quarter; k++) {
        const size_t mk = half - k;
        const double ar = ind[2 * k];
        const double ai = ind[2 * k + 1];
        const double br = ind[2 * mk];
        const double bi = ind[2 * mk + 1];
        if (hk_fft_exp_too_large(ar) || hk_fft_exp_too_large(ai) ||
            hk_fft_exp_too_large(br) || hk_fft_exp_too_large(bi)) {
            return false;
        }
        // E = 0.5*(A + conj(B)), D = 0.5*(A - conj(B))
        const double er = 0.5 * (ar + br);
        const double ei = 0.5 * (ai - bi);
        const double dr = 0.5 * (ar - br);
        const double di = 0.5 * (ai + bi);

        // O = i * conj(W_N^k) * D; since W_N^k = (wr, wi), conj(W) = (wr, -wi),
        // i * conj(W) = (wi, wr).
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

static PyObject *try_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (!hk_inexact) HK_DECLINE(NULL);

    static const char *const names[] = {"a", "n", "axis", "norm", "out"};
    PyObject *bound[5];
    if (!hk_bind_arguments(args, nargs, kwnames, names, 5, 5, bound)) HK_DECLINE(NULL);
    if (bound[0] == NULL || !PyArray_CheckExact(bound[0])) HK_DECLINE(NULL);

    PyArrayObject *a = (PyArrayObject *)bound[0];
    if (!PyArray_ISCARRAY_RO(a) || PyArray_TYPE(a) != NPY_CDOUBLE) HK_DECLINE(NULL);
    const int ndim = PyArray_NDIM(a);
    if (ndim < 1 || PyArray_SIZE(a) == 0) HK_DECLINE(NULL);

    int axis = 0;
    if (!parse_axis(bound[2], ndim, &axis)) HK_DECLINE(NULL);

    const npy_intp m_in = PyArray_DIM(a, axis);
    if (PyArray_SIZE(a) != m_in || m_in < 3) HK_DECLINE(NULL);
    const npy_intp n_expected = 2 * (m_in - 1);
    if (!parse_matching_n(bound[1], n_expected)) HK_DECLINE(NULL);
    const size_t n = (size_t)n_expected;
    if (!hk_is_pow2_in_range(n, HK_FFT_RFFT_MIN_N, HK_FFT_MAX_N)) HK_DECLINE(NULL);

    double scale = 1.0;
    if (!parse_norm_scale(bound[3], true, n, &scale)) HK_DECLINE(NULL);

    npy_intp out_shape[NPY_MAXDIMS];
    for (int d = 0; d < ndim; d++) out_shape[d] = PyArray_DIM(a, d);
    out_shape[axis] = (npy_intp)n;

    bool allocated = false;
    PyArrayObject *out = prepare_output(bound[4], a, ndim, out_shape, NPY_DOUBLE, &allocated);
    if (out == NULL) HK_DECLINE(NULL);

    const size_t half = n >> 1;
    const double _Complex *tw_half = get_c2c_twiddles(half);
    const double *rtw = get_rfft_twiddles(n);
    if (tw_half == NULL || rtw == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    // Need `pack_buf` (half) + `scratch` (half) = n complex128 elements.
    double _Complex stack_buf[HK_FFT_STACK_SCRATCH_N];
    double _Complex *work = (n <= HK_FFT_STACK_SCRATCH_N) ? stack_buf : get_tls_scratch(n);
    if (work == NULL) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    double _Complex *pack_buf = work;
    double _Complex *scratch = work + half;

    const double *in_ptr = (const double *)PyArray_DATA(a);
    double _Complex *out_ptr = (double _Complex *)PyArray_DATA(out);
    const bool release_gil = half >= HK_FFT_GIL_MIN_ELEMENTS;
    size_t status = 0;

    PyThreadState *saved_thread = release_gil ? PyEval_SaveThread() : NULL;
    if (!irfft_pack(in_ptr, (double *)pack_buf, rtw, half)) {
        status = HK_KERNEL_DECLINED;
    } else {
        status = fft_inexact_c128(pack_buf, tw_half, out_ptr, scratch, half, 1, scale * 2.0);
    }
    if (saved_thread != NULL) PyEval_RestoreThread(saved_thread);

    if (status != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }

    (void)allocated;
    hk_take(HK_IRFFT_INEXACT_C128);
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
