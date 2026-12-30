// Function hook: the call pointer inside a NumPy function object.
//
// `np.argmax`, `np.histogram` and the rest are objects of one NumPy type.
// CPython calls such an object through a function pointer stored inside it
// (the vectorcall protocol), at an offset the object's type publishes as
// `tp_vectorcall_offset`. Changing that one pointer leaves `np.argmax` the
// same object: names imported before install(), NumPy's own internal callers
// and code that uses the function as a dictionary key all keep working, and
// all reach the hook.
//
// A hooked call arrives with the caller's arguments exactly as written. The
// wrapper takes a kernel only when they already are what the kernel needs.
// Otherwise it calls the original pointer with the same arguments, so NumPy
// does its own conversions and raises its own errors.
#include "binding.h"

#ifndef HK_FTZ_ENABLED_DEFINED
#define HK_FTZ_ENABLED_DEFINED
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

// The arguments of a vectorcall: the callable, the positional arguments
// followed by the keyword values, the positional count with a flag bit, and
// the keyword names.
#define HK_VECTORCALL_PARAMETERS \
    PyObject *callable, PyObject *const *args, size_t nargsf, PyObject *kwnames

// The functions that are hooked, as indices into `functions`.
enum {
    F_ARGMAX, F_ARGMIN, F_COUNT_NONZERO, F_SUM, F_HISTOGRAM, F_BINCOUNT, F_ISIN, F_INTERP,
    F_COMPRESS, F_EXTRACT, F_PUTMASK, F_COPYTO, F_WHERE, F_CLIP, F_ANY, F_ROUND, F_AROUND, F_MEDIAN,
    F_QUANTILE, F_PERCENTILE, F_UNIQUE, F_SORT, F_NANMEAN, F_NANVAR, F_NANSTD,
    F_NANARGMAX, F_MEAN, F_VAR, F_STD, F_FLATNONZERO, F_IX,
    F_TAKE_ALONG_AXIS,
    F_FFT_FFT, F_FFT_IFFT, F_FFT_RFFT, F_FFT_IRFFT,
    F_FFT_FFT2, F_FFT_IFFT2, F_FFT_RFFT2, F_FFT_IRFFT2,
    F_COUNT
};

// One hooked function.
typedef struct {
    // Attribute of `module` (default "numpy") that holds the function object.
    const char *attribute;
    // The binding's call function.
    vectorcallfunc wrapper;
    // Reads what the wrapper needs to know about this NumPy's function when
    // the hook is applied, or NULL. Returns 0 on success, or -1 with an
    // unexpected exception (such as KeyboardInterrupt or a time limit) set.
    int (*prepare)(PyObject *object);
    // The function object, kept alive while the hook is applied.
    PyObject *object;
    // NumPy's own call function, kept while the hook is applied.
    vectorcallfunc original;
    // Module name to import when the function lives outside top-level `numpy`
    // (for example, "numpy.fft"), or NULL for "numpy".
    const char *module;
} hk_function;

static hk_function functions[F_COUNT];

// `np.histogram`'s default number of bins.
#define HISTOGRAM_DEFAULT_BINS 10
// Number of counters `bincount_u8` writes: one per byte value.
#define BYTE_VALUES 256
// Counters `bincount_i16` and `bincount_i64` are always given, whatever the
// element count: 512 KB. At that size a call on 1,000 elements takes about
// as long with the kernel as NumPy's does (6.5 against 6.9 us on the Intel
// Core i5-14600KF), both being mostly the counters. Above it a call is taken
// only while it has no more counters than elements; see bincount_codes.
#define BINCOUNT_FREE_BINS 65536
// Number of test values `isin_i64` and `isin_i32` read. Fewer are padded by
// repeating one.
#define ISIN_TEST_VALUES 8
// Most sample points per query for which `np.interp` takes the kernel. The
// sample points are read once for NaN before the kernel sees them, at about
// 0.13 ns each, and NumPy spends at least 30 ns on a query. At 64 sample
// points per query the pass costs under a third of what NumPy would have
// spent; with fewer queries than that it would be most of the call. Sample
// points and values that are not float64 are converted first, a pass of about
// the same cost, which NumPy makes too.
#define INTERP_MAX_POINTS_PER_QUERY 64
// Bytes of the buffer np.where spreads a scalar over, and so of each call of
// the kernel when one side is a scalar: the largest buffer kept on the stack.
// It holds HK_STACK_SCRATCH_BYTES / 8 elements of 8 bytes or twice as many of
// 4.
#define WHERE_BLOCK_BYTES HK_STACK_SCRATCH_BYTES

// numpy.linspace and the float64 type descriptor, fetched on first use.
static PyObject *numpy_linspace;
static PyObject *linspace_keywords;

// ------------------------------------------------------------ small helpers

PyObject *hk_scalar(int type_num, void *value) {
    PyArray_Descr *descr = PyArray_DescrFromType(type_num);
    PyObject *scalar = PyArray_Scalar(value, descr, NULL);
    Py_DECREF(descr);
    if (scalar == NULL) PyErr_Clear();
    return scalar;
}

// Allocate a C-contiguous array of `ndim` dimensions `dims`, preserving `src`'s
// dtype metadata when it carries any. Plain dtypes (metadata == NULL) take the
// PyArray_SimpleNew fast path.
static inline PyObject *new_array_like_dtype(int ndim, const npy_intp *dims,
                                             PyArrayObject *src, int type_num) {
    PyArray_Descr *descr = PyArray_DESCR(src);
    if (__builtin_expect(PyDataType_METADATA(descr) != NULL, 0)) {
        Py_INCREF(descr);
        return PyArray_NewFromDescr(&PyArray_Type, descr, ndim, (npy_intp *)dims, NULL, NULL, 0, NULL);
    }
    return PyArray_SimpleNew(ndim, dims, type_num);
}

bool hk_bind_arguments(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                       const char *const *names, Py_ssize_t count,
                       Py_ssize_t max_positional, PyObject **bound) {
    if (nargs > max_positional) HK_DECLINE(false);
    for (Py_ssize_t i = 0; i < count; i++) bound[i] = i < nargs ? args[i] : NULL;
    const Py_ssize_t keywords = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t k = 0; k < keywords; k++) {
        PyObject *name = PyTuple_GET_ITEM(kwnames, k);
        Py_ssize_t i = 0;
        while (i < count && !(names[i] && hk_text_is(name, names[i]))) i++;
        if (i == count || bound[i] != NULL) HK_DECLINE(false);
        bound[i] = args[nargs + k];
    }
    return true;
}

// ------------------------------------------------------ argmax and argmin

PyObject *hk_try_argext(PyObject *array, bool want_max) {
    hk_kernel kernel;
    npy_intp index;
    if (hk_is_flat(array, NPY_FLOAT)) kernel = want_max ? HK_ARGMAX_F32 : HK_ARGMIN_F32;
    else if (hk_is_flat(array, NPY_DOUBLE)) kernel = want_max ? HK_ARGMAX_F64 : HK_ARGMIN_F64;
    else HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array;
    const npy_intp n = PyArray_SIZE(a);
    // NumPy raises on an empty array; the kernels are never called with n = 0.
    if (n < 1) HK_DECLINE(NULL);
    // The interpreter lock stays held: the kernels read the array twice and
    // are not safe against a writer (issue 9).
    switch (kernel) {
        case HK_ARGMAX_F32: index = (npy_intp)argmax_f32(PyArray_DATA(a), (size_t)n); break;
        case HK_ARGMIN_F32: index = (npy_intp)argmin_f32(PyArray_DATA(a), (size_t)n); break;
        case HK_ARGMAX_F64: index = (npy_intp)argmax_f64(PyArray_DATA(a), (size_t)n); break;
        default: index = (npy_intp)argmin_f64(PyArray_DATA(a), (size_t)n); break;
    }
    PyObject *result = hk_scalar(NPY_INTP, &index);
    if (result != NULL) hk_take(kernel);
    return result;
}

// ------------------------------------------ argmax and argmin along rows

// Narrowest row, in elements, given to the operation's kernel once per row.
// Narrower rows go to the binding's own loop, one row per vector lane. The
// kernels take about 1.6 ns a row from four float64 or eight float32
// elements, and read fewer than that one at a time, at 5 to 12 ns a row,
// where NumPy takes 7 to 13. The loop takes 0.4 ns a row on rows of two and
// grows by about 0.25 ns (float64) or 0.18 ns (float32) per column: it meets
// the kernel at six float64 and nine float32 columns. Apple M1 Pro, from
// Python, docs/argmax-rows-design.md. The same values are used on x86-64,
// where they have not been timed.
#define ARGEXT_ROWS_KERNEL_COLS_F64 6
#define ARGEXT_ROWS_KERNEL_COLS_F32 9

// Lanes of the binding's loop: 32 bytes of rows, one row per lane.
#define ARGEXT_ROWS_LANES_F64 4
#define ARGEXT_ROWS_LANES_F32 8

// 32-byte vectors of the compiler's own vector types. clang and gcc compile
// them to two NEON registers on ARM64 and to one AVX2 register inside a
// function compiled for the kernels' level on x86-64. A comparison gives a
// vector of signed integers of the element's width, all ones where it holds;
// it is cast to the integer type below because the compilers name that
// type differently (long or long long).
typedef double hk_v4d __attribute__((vector_size(32)));
typedef int64_t hk_v4l __attribute__((vector_size(32)));
typedef float hk_v8f __attribute__((vector_size(32)));
typedef int32_t hk_v8i __attribute__((vector_size(32)));

// Element `j` of each of the rows that start `cols` elements apart at `x`.
#define ARGEXT_ROWS_GATHER4(x, cols, j) {(x)[j], (x)[(cols) + (j)], (x)[2 * (cols) + (j)], (x)[3 * (cols) + (j)]}
#define ARGEXT_ROWS_GATHER8(x, cols, j)                                                            \
    {(x)[j], (x)[(cols) + (j)], (x)[2 * (cols) + (j)], (x)[3 * (cols) + (j)], (x)[4 * (cols) + (j)], \
     (x)[5 * (cols) + (j)], (x)[6 * (cols) + (j)], (x)[7 * (cols) + (j)]}

// One loop of the binding: out[r] = NumPy's argmax (or argmin) of row r of
// the `rows` rows of `cols` elements at `m`, cols >= 1.
//
// Each lane keeps the best element so far and its column, and takes column j
// when the best is a number and `!(x[j] NOT_BETTER best)`: for argmax, with
// NOT_BETTER `<=`, when x[j] is larger or is a NaN. A NaN is then never
// replaced, since every comparison with it is false, so the first NaN wins;
// an equal element never replaces an earlier one, so the first of a tie wins,
// and -0.0 and 0.0 are equal. These are NumPy's rules and naive.c's. Rows
// after the last whole group of lanes take the same rule one at a time.
//
// The loop reads each element once and touches no Python object, so it runs
// with the interpreter lock released for a large matrix.
#define ARGEXT_ROWS_LOOP(name, c_type, v_type, i_type, lane_int, LANES, GATHER, NOT_BETTER)            \
    static HK_TARGET_KERNEL_LEVEL void name(const c_type *m, size_t rows, size_t cols, npy_intp *out) { \
        size_t r = 0;                                                                                 \
        for (; r + LANES <= rows; r += LANES) {                                                       \
            const c_type *x = m + r * cols;                                                           \
            v_type best = GATHER(x, cols, 0);                                                         \
            i_type index = {0};                                                                       \
            for (size_t j = 1; j < cols; j++) {                                                       \
                const v_type v = GATHER(x, cols, j);                                                  \
                const i_type take = (i_type)(best == best) & ~(i_type)(v NOT_BETTER best);            \
                best = (v_type)(((i_type)v & take) | ((i_type)best & ~take));                         \
                index = (index & ~take) | (((i_type){0} + (lane_int)j) & take);                       \
            }                                                                                         \
            for (size_t k = 0; k < LANES; k++) out[r + k] = (npy_intp)index[k];                       \
        }                                                                                             \
        for (; r < rows; r++) {                                                                       \
            const c_type *x = m + r * cols;                                                           \
            c_type best = x[0];                                                                       \
            npy_intp index = 0;                                                                       \
            for (size_t j = 1; j < cols; j++) {                                                       \
                const bool take = best == best && !(x[j] NOT_BETTER best);                            \
                best = take ? x[j] : best;                                                            \
                index = take ? (npy_intp)j : index;                                                   \
            }                                                                                         \
            out[r] = index;                                                                           \
        }                                                                                             \
    }

ARGEXT_ROWS_LOOP(argmax_rows_f64, double, hk_v4d, hk_v4l, int64_t, ARGEXT_ROWS_LANES_F64, ARGEXT_ROWS_GATHER4, <=)
ARGEXT_ROWS_LOOP(argmin_rows_f64, double, hk_v4d, hk_v4l, int64_t, ARGEXT_ROWS_LANES_F64, ARGEXT_ROWS_GATHER4, >=)
ARGEXT_ROWS_LOOP(argmax_rows_f32, float, hk_v8f, hk_v8i, int32_t, ARGEXT_ROWS_LANES_F32, ARGEXT_ROWS_GATHER8, <=)
ARGEXT_ROWS_LOOP(argmin_rows_f32, float, hk_v8f, hk_v8i, int32_t, ARGEXT_ROWS_LANES_F32, ARGEXT_ROWS_GATHER8, >=)

// The kernel once per row: out[r] = kernel(row r). With the interpreter lock
// held, as for the kernels everywhere in the function and method hooks: they
// read a row twice (issue 9).
static HK_NOINLINE void argext_rows_kernel(hk_kernel kernel, const void *m, size_t rows, size_t cols,
                                           npy_intp *out) {
    switch (kernel) {
        case HK_ARGMAX_F32:
            for (size_t r = 0; r < rows; r++) out[r] = (npy_intp)argmax_f32((const float *)m + r * cols, cols);
            break;
        case HK_ARGMIN_F32:
            for (size_t r = 0; r < rows; r++) out[r] = (npy_intp)argmin_f32((const float *)m + r * cols, cols);
            break;
        case HK_ARGMAX_F64:
            for (size_t r = 0; r < rows; r++) out[r] = (npy_intp)argmax_f64((const double *)m + r * cols, cols);
            break;
        default:
            for (size_t r = 0; r < rows; r++) out[r] = (npy_intp)argmin_f64((const double *)m + r * cols, cols);
            break;
    }
}

// The binding's own loop on every row, with the lock released for a large matrix.
static HK_NOINLINE void argext_rows_loop(hk_kernel loop, const void *m, size_t rows, size_t cols, npy_intp *out) {
    HK_BEGIN_NOGIL(rows * cols)
    switch (loop) {
        case HK_ARGMAX_ROWS_F32: argmax_rows_f32(m, rows, cols, out); break;
        case HK_ARGMIN_ROWS_F32: argmin_rows_f32(m, rows, cols, out); break;
        case HK_ARGMAX_ROWS_F64: argmax_rows_f64(m, rows, cols, out); break;
        default: argmin_rows_f64(m, rows, cols, out); break;
    }
    HK_END_NOGIL
}

PyObject *hk_try_argext_rows(PyObject *array, bool want_max) {
    if (!hk_is_plain_array(array)) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array;
    const int type_num = PyArray_TYPE(a);
    if (PyArray_NDIM(a) != 2 || !(type_num == NPY_FLOAT || type_num == NPY_DOUBLE) || !PyArray_ISNOTSWAPPED(a) ||
        !PyArray_IS_C_CONTIGUOUS(a)) {
        HK_DECLINE(NULL);
    }
    npy_intp rows = PyArray_DIM(a, 0);
    const npy_intp cols = PyArray_DIM(a, 1);
    // NumPy raises on rows of no element.
    if (cols < 1) HK_DECLINE(NULL);
    const bool f32 = type_num == NPY_FLOAT;
    hk_kernel kernel = f32 ? (want_max ? HK_ARGMAX_F32 : HK_ARGMIN_F32) : (want_max ? HK_ARGMAX_F64 : HK_ARGMIN_F64);
    const hk_kernel loop = f32 ? (want_max ? HK_ARGMAX_ROWS_F32 : HK_ARGMIN_ROWS_F32)
                               : (want_max ? HK_ARGMAX_ROWS_F64 : HK_ARGMIN_ROWS_F64);
    const npy_intp kernel_cols = f32 ? ARGEXT_ROWS_KERNEL_COLS_F32 : ARGEXT_ROWS_KERNEL_COLS_F64;
    PyObject *result = PyArray_SimpleNew(1, &rows, NPY_INTP);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    npy_intp *out = PyArray_DATA((PyArrayObject *)result);
    // A matrix of no rows is the loop's, which writes nothing: the kernels
    // are never called for nothing.
    if (cols >= kernel_cols && rows > 0) {
        argext_rows_kernel(kernel, PyArray_DATA(a), (size_t)rows, (size_t)cols, out);
    } else {
        argext_rows_loop(loop, PyArray_DATA(a), (size_t)rows, (size_t)cols, out);
        kernel = loop;
    }
    hk_take(kernel);
    return result;
}

// True when `array` is an ndarray, or an instance of a subclass, of float32
// or float64. Every Python-level argmax of such an array that the function
// hook passes on reaches the method hook, which counts it there.
static bool reaches_method_count(PyObject *array) {
    if (!PyArray_Check(array)) HK_DECLINE(false);
    const int type_num = PyArray_TYPE((PyArrayObject *)array);
    return type_num == NPY_FLOAT || type_num == NPY_DOUBLE;
}

// The rows form of np.argmax and np.argmin: the array, the axis as the
// Python int 1 or -1, and `out` absent or None, by position or by keyword.
// The parameters are a, axis, out and, by keyword only, keepdims, which is
// NumPy's.
static HK_NOINLINE PyObject *try_argext_rows(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                             bool want_max) {
    enum { A, AXIS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || bound[AXIS] == NULL || !hk_is_last_axis(bound[AXIS]) || !hk_is_absent(bound[OUT])) {
        HK_DECLINE(NULL);
    }
    return hk_try_argext_rows(bound[A], want_max);
}

// np.argmax(a) and np.argmin(a) with nothing but the array: the kernel is
// called directly, which skips NumPy's Python wrapper. That wrapper is most
// of the cost of a call on a small array. So is np.argmax(m, axis=1) on a
// matrix (hk_try_argext_rows). A call passed on is counted here only when it
// is not of a float32 or float64 array, whose call the method hook counts.
static PyObject *call_argext(HK_VECTORCALL_PARAMETERS, int function, bool want_max, hk_operation operation) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs == 1 && kwnames == NULL) {
        PyObject *result = hk_try_argext(args[0], want_max);
        if (result != NULL) return result;
    } else if (nargs >= 1 && hk_is_plain_array(args[0]) && PyArray_NDIM((PyArrayObject *)args[0]) == 2) {
        PyObject *result = try_argext_rows(args, nargs, kwnames, want_max);
        if (result != NULL) return result;
    }
    if (!(nargs >= 1 && reaches_method_count(args[0]))) hk_pass(operation);
    return functions[function].original(callable, args, nargsf, kwnames);
}

static PyObject *call_argmax(HK_VECTORCALL_PARAMETERS) {
    return call_argext(callable, args, nargsf, kwnames, F_ARGMAX, true, HK_OP_ARGMAX);
}

static PyObject *call_argmin(HK_VECTORCALL_PARAMETERS) {
    return call_argext(callable, args, nargsf, kwnames, F_ARGMIN, false, HK_OP_ARGMIN);
}

// ----------------------------------------------------------- count_nonzero

// np.count_nonzero(a) for a contiguous int64 or float64 array. NumPy returns
// the count as an np.intp scalar when no axis is given.
static HK_NOINLINE PyObject *try_count_nonzero(PyObject *array) {
    hk_kernel kernel;
    if (hk_is_flat(array, NPY_INT64)) kernel = HK_COUNT_NONZERO_I64;
    else if (hk_is_flat(array, NPY_DOUBLE) && !hk_ftz_enabled()) kernel = HK_COUNT_NONZERO_F64;
    else HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array;
    const npy_intp n = PyArray_SIZE(a);
    npy_intp count;
    {
        HK_BEGIN_NOGIL(n)
        count = (npy_intp)(kernel == HK_COUNT_NONZERO_I64 ? count_nonzero_i64(PyArray_DATA(a), (size_t)n)
                                                          : count_nonzero_f64(PyArray_DATA(a), (size_t)n));
        HK_END_NOGIL
    }
    PyObject *result = hk_scalar(NPY_INTP, &count);
    if (result != NULL) hk_take(kernel);
    return result;
}

static PyObject *call_count_nonzero(HK_VECTORCALL_PARAMETERS) {
    if (PyVectorcall_NARGS(nargsf) == 1 && kwnames == NULL) {
        PyObject *result = try_count_nonzero(args[0]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_COUNT_NONZERO);
    return functions[F_COUNT_NONZERO].original(callable, args, nargsf, kwnames);
}

// --------------------------------------------------------------------- sum

// The number of True elements of a contiguous boolean array, as the np.intp
// NumPy's sum returns for one: hk_mask_count_nonzero counts every non-zero
// byte as 1 in a single pass, matching NumPy for any boolean byte value.
static HK_NOINLINE PyObject *try_sum_bool(PyArrayObject *mask) {
    const uint8_t *bytes = PyArray_DATA(mask);
    const npy_intp n = PyArray_SIZE(mask);
    npy_intp total;
    {
        HK_BEGIN_NOGIL(n)
        total = (npy_intp)hk_mask_count_nonzero(bytes, (size_t)n);
        HK_END_NOGIL
    }
    PyObject *result = hk_scalar(NPY_INTP, &total);
    if (result != NULL) hk_take(HK_SUM_U8);
    return result;
}

// The sum of a contiguous, aligned, one-dimensional float32 array, as the
// np.float32 NumPy returns: the sum_f32 kernel, which makes NumPy's additions in
// NumPy's order (its pairwise summation) and so gives its bits. An empty
// array sums to +0.0, as in NumPy. A sum that is not finite is NumPy's to
// give, with its warning and the bits of its NaN, and the call is passed on.
// The flags are left as NumPy leaves them (hk_clear_reported_float_flags).
static HK_NOINLINE PyObject *try_sum_f32(PyArrayObject *a) {
    const npy_intp n = PyArray_SIZE(a);
    float total;
    size_t status;
    {
        HK_BEGIN_NOGIL(n)
        status = sum_f32(PyArray_DATA(a), &total, (size_t)n);
        HK_END_NOGIL
    }
    hk_clear_reported_float_flags();
    if (status == HK_KERNEL_DECLINED) HK_DECLINE(NULL);
    PyObject *result = hk_scalar(NPY_FLOAT, &total);
    if (result != NULL) hk_take(HK_SUM_F32);
    return result;
}

// The same for float64, as the np.float64 NumPy returns: the sum_f64 kernel.
static HK_NOINLINE PyObject *try_sum_f64(PyArrayObject *a) {
    const npy_intp n = PyArray_SIZE(a);
    double total;
    size_t status;
    {
        HK_BEGIN_NOGIL(n)
        status = sum_f64(PyArray_DATA(a), &total, (size_t)n);
        HK_END_NOGIL
    }
    hk_clear_reported_float_flags();
    if (status == HK_KERNEL_DECLINED) HK_DECLINE(NULL);
    PyObject *result = hk_scalar(NPY_DOUBLE, &total);
    if (result != NULL) hk_take(HK_SUM_F64);
    return result;
}

// ---- int64, on short arrays
//
// No kernel serves int64: the compiler already makes the C loop below as
// fast as the processor loads (docs/coverage-gaps-design.md). What a short
// call costs is NumPy's call path, so the function and method hooks run the
// loop themselves, up to SUM_I64_MAX_N elements; above it the call goes on to
// NumPy, uncounted, as every int64 sum was before. The limit differs by
// architecture.
//
// NumPy adds int64 in int64 and wraps on overflow, silently: the sum is the
// sum modulo 2^64 whatever the order of the additions, so the loop's order,
// which the compiler chooses, gives NumPy's result. Every contiguous int64
// array is taken, of any shape, aligned or not, empty included (NumPy's sum
// of none is 0).

// Most elements of an int64 array the binding's loop sums: the largest power
// of two at which `np.sum(x)` and `x.sum()` were both still at least 1.5x
// faster than NumPy from Python (issue 99's rule), measured on each
// architecture (docs/coverage-gaps-design.md, "Short-array loops").
#if defined(__aarch64__)
// Apple M1 Pro: 3.5x and 2.0x at 4,096, and at 8,192 `x.sum()` 1.47x with the
// lock released there. Below HK_NOGIL_MIN_N, so the lock is never released.
#define SUM_I64_MAX_N 4096
#else
// Intel Core i5-14600KF: 1.69x and 1.55x at 65,536, with the lock released
// from HK_NOGIL_MIN_N, and 1.18x and 1.13x at 131,072.
#define SUM_I64_MAX_N 65536
#endif

// The sum of the `n` elements at `x`, modulo 2^64, as NumPy's add reduction
// on int64 gives it. Added as unsigned integers, whose overflow is defined
// in C; the bits are those of the signed sum.
static HK_TARGET_KERNEL_LEVEL int64_t sum_i64_loop(const hk_any_i64 *x, size_t n) {
    uint64_t total = 0;
    for (size_t i = 0; i < n; i++) total += (uint64_t)x[i];
    return (int64_t)total;
}

// np.sum(x) or x.sum() on a contiguous int64 array the caller has tested, as
// the np.int64 NumPy returns. Returns NULL with no exception set for a call
// that is NumPy's.
static HK_NOINLINE PyObject *try_sum_i64(PyArrayObject *a) {
    const npy_intp n = PyArray_SIZE(a);
    if (n > SUM_I64_MAX_N) HK_DECLINE(NULL);
    int64_t total;
    {
        HK_BEGIN_NOGIL(n)
        total = sum_i64_loop(PyArray_DATA(a), (size_t)n);
        HK_END_NOGIL
    }
    PyObject *result = hk_scalar(NPY_INT64, &total);
    if (result != NULL) hk_take(HK_SUM_I64);
    return result;
}

// The sum of a contiguous uint8 array, as the np.uint64 NumPy returns, or of
// a contiguous boolean array, as the np.intp it returns for that, and of a
// contiguous, aligned, one-dimensional float32 or float64 array; and of a
// contiguous int64 array of at most SUM_I64_MAX_N elements.
PyObject *hk_try_sum(PyObject *array) {
    if (hk_is_flat(array, NPY_BOOL)) return try_sum_bool((PyArrayObject *)array);
    if (hk_is_flat(array, NPY_INT64)) return try_sum_i64((PyArrayObject *)array);
    // An array whose elements are not aligned to their size is copied by
    // NumPy in blocks of its buffer size, 8,192 elements, whose sums it adds
    // one after another: another order. It stays with NumPy.
    if (hk_is_flat_1d(array, NPY_DOUBLE) && PyArray_ISALIGNED((PyArrayObject *)array)) {
        return try_sum_f64((PyArrayObject *)array);
    }
    if (hk_is_flat_1d(array, NPY_FLOAT) && PyArray_ISALIGNED((PyArrayObject *)array)) {
        return try_sum_f32((PyArrayObject *)array);
    }
    if (!hk_is_flat(array, NPY_UINT8)) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array;
    const npy_intp n = PyArray_SIZE(a);
    uint64_t total;
    {
        HK_BEGIN_NOGIL(n)
        total = sum_u8(PyArray_DATA(a), (size_t)n);
        HK_END_NOGIL
    }
    PyObject *result = hk_scalar(NPY_UINT64, &total);
    if (result != NULL) hk_take(HK_SUM_U8);
    return result;
}

// ------------------------------------------------------- general axis sums
//
// `np.sum(x, axis=..., keepdims=...)` and `x.sum(...)` on plain, aligned,
// native-endian, C-contiguous float64 and float32 arrays are implemented in
// reduce_axis.c (docs/axis-reductions-design.md). numpy_no_value is defined
// below and filled by prepare_nan_function.
static PyObject *numpy_no_value;

// np.sum(a, axis, dtype, out, keepdims, initial, where): `dtype` and `out`
// absent or None, `initial` and `where` unset. Delegates to hk_try_sum_axis.
static HK_NOINLINE PyObject *try_sum_axis_function(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, AXIS, DTYPE, OUT, KEEPDIMS, INITIAL, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "dtype", "out", "keepdims", "initial", "where"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) ||
        !(bound[INITIAL] == NULL || (numpy_no_value != NULL && bound[INITIAL] == numpy_no_value)) ||
        !(bound[WHERE] == NULL || (numpy_no_value != NULL && bound[WHERE] == numpy_no_value))) {
        HK_DECLINE(NULL);
    }
    return hk_try_sum_axis(bound[A], bound[AXIS], bound[KEEPDIMS], numpy_no_value);
}

// np.sum(x) on a flat array (hk_try_sum), and np.sum(x, axis=..., keepdims=...)
// along any single axis or contiguous tuple of axes (hk_try_sum_axis).
static PyObject *call_sum(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs == 1 && kwnames == NULL) {
        PyObject *result = hk_try_sum(args[0]);
        if (result != NULL) return result;
    } else {
        PyObject *result = try_sum_axis_function(args, nargs, kwnames);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_SUM);
    return functions[F_SUM].original(callable, args, nargsf, kwnames);
}

// --------------------------------------------------------------- histogram

// Fetch numpy.linspace and build the keywords it is called with. Returns
// false with the Python exception still set if any call fails.
static bool prepare_linspace(void) {
    if (numpy_linspace != NULL) return true;
    PyObject *numpy = PyImport_ImportModule("numpy");
    PyObject *linspace = numpy ? PyObject_GetAttrString(numpy, "linspace") : NULL;
    PyObject *keywords = linspace ? PyDict_New() : NULL;
    PyObject *float64 = keywords ? (PyObject *)PyArray_DescrFromType(NPY_DOUBLE) : NULL;
    Py_XDECREF(numpy);
    if (float64 == NULL || PyDict_SetItemString(keywords, "dtype", float64) != 0) {
        Py_XDECREF(linspace);
        Py_XDECREF(keywords);
        Py_XDECREF(float64);
        return false;
    }
    Py_DECREF(float64);
    numpy_linspace = linspace;
    linspace_keywords = keywords;
    return true;
}

// Work out the two outer bin edges of a histogram call, as new references to
// the objects NumPy itself would use: the caller's `range` values, or the
// array's minimum and maximum when no range was given. `lo` and `hi` receive
// them as doubles. Returns false with no exception set when the range is one
// NumPy treats specially (not a tuple of two plain numbers, not finite, empty,
// reversed, or wider than a double can hold). Propagates any Python exception
// raised while finding the minimum or maximum (such as KeyboardInterrupt or a
// signal handler exception).
static bool histogram_range(PyObject *array, PyObject *range, PyObject **first, PyObject **last,
                            double *lo, double *hi) {
    *first = *last = NULL;
    if (hk_is_absent(range)) {
        if (PyArray_SIZE((PyArrayObject *)array) == 0) HK_DECLINE(false);
        *first = PyObject_CallMethod(array, "min", NULL);
        if (*first == NULL) return false;
        *last = PyObject_CallMethod(array, "max", NULL);
        if (*last == NULL) {
            Py_CLEAR(*first);
            return false;
        }
        *lo = PyFloat_AsDouble(*first);
        if (*lo == -1.0 && PyErr_Occurred()) {
            Py_CLEAR(*first);
            Py_CLEAR(*last);
            return false;
        }
        *hi = PyFloat_AsDouble(*last);
        if (*hi == -1.0 && PyErr_Occurred()) {
            Py_CLEAR(*first);
            Py_CLEAR(*last);
            return false;
        }
    } else {
        if (!PyTuple_CheckExact(range) || PyTuple_GET_SIZE(range) != 2) HK_DECLINE(false);
        if (!hk_as_exact_double(PyTuple_GET_ITEM(range, 0), lo) || !hk_as_exact_double(PyTuple_GET_ITEM(range, 1), hi)) HK_DECLINE(false);
        *first = Py_NewRef(PyTuple_GET_ITEM(range, 0));
        *last = Py_NewRef(PyTuple_GET_ITEM(range, 1));
    }
    // A width that overflows makes NumPy's own arithmetic warn. Such a call
    // is left to NumPy before anything here has computed with the range, so
    // that each warning is issued once.
    if (isfinite(*lo) && isfinite(*hi) && *lo < *hi && isfinite(*hi - *lo)) return true;
    Py_CLEAR(*first);
    Py_CLEAR(*last);
    HK_DECLINE(false);
}

// Build the bin edges exactly as np.histogram does, with the same call to
// np.linspace, so they are identical by construction. Propagates any Python
// exception from np.linspace (including signal handler exceptions) and raises
// NumPy's ValueError directly when the edges are not strictly increasing so
// that np.linspace is never called a second time (which would emit any
// floating-point warnings twice).
static PyObject *histogram_edges(PyObject *first, PyObject *last, Py_ssize_t bins) {
    if (!prepare_linspace()) return NULL;
    PyObject *positional = Py_BuildValue("(OOn)", first, last, bins + 1);
    if (positional == NULL) return NULL;
    PyObject *edges = PyObject_Call(numpy_linspace, positional, linspace_keywords);
    Py_DECREF(positional);
    if (edges == NULL) return NULL;
    if (!hk_is_flat_1d(edges, NPY_DOUBLE) || PyArray_SIZE((PyArrayObject *)edges) != bins + 1) {
        Py_DECREF(edges);
        HK_DECLINE(NULL);
    }
    const double *e = PyArray_DATA((PyArrayObject *)edges);
    for (Py_ssize_t i = 0; i < bins; i++) {
        if (!(e[i] < e[i + 1])) {
            Py_DECREF(edges);
            PyErr_Format(PyExc_ValueError,
                         "Too many bins for data range. Cannot create %zd finite-sized bins.",
                         bins);
            return NULL;
        }
    }
    return edges;
}

// np.histogram(a, bins, range) for a contiguous float64 array, an integer
// number of bins, and no density or weights. Returns the pair NumPy returns:
// the counts as int64 and the bin edges as float64.
static HK_NOINLINE PyObject *try_histogram(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, BINS, RANGE, DENSITY, WEIGHTS, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "bins", "range", "density", "weights"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || !hk_is_flat(bound[A], NPY_DOUBLE)) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[DENSITY]) || !hk_is_absent(bound[WEIGHTS])) HK_DECLINE(NULL);

    Py_ssize_t bins = HISTOGRAM_DEFAULT_BINS;
    if (bound[BINS] != NULL) {
        if (!PyLong_CheckExact(bound[BINS])) HK_DECLINE(NULL);
        bins = PyLong_AsSsize_t(bound[BINS]);
        if (bins == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
    }
    if (bins < 1 || bins == PY_SSIZE_T_MAX) HK_DECLINE(NULL);

    // NumPy makes this view before anything else, and takes the minimum, the
    // maximum and the counts from it. So it reads the array as it is now, even
    // when Python code that runs meanwhile gives `a` another type or shape.
    PyArrayObject *a = (PyArrayObject *)bound[A];
    PyArrayObject *view = (PyArrayObject *)PyArray_Ravel(a, NPY_CORDER);
    if (view == NULL) return NULL;
    const npy_intp n = PyArray_SIZE(view);
    const void *const data = PyArray_DATA(view);

    PyObject *first, *last;
    double lo, hi;
    if (!histogram_range((PyObject *)view, bound[RANGE], &first, &last, &lo, &hi)) {
        Py_DECREF(view);
        if (PyErr_Occurred()) return NULL;
        HK_DECLINE(NULL);
    }
    PyObject *edges = histogram_edges(first, last, bins);
    Py_DECREF(view);    // kept until here, as NumPy keeps its own
    Py_DECREF(first);
    Py_DECREF(last);
    if (edges == NULL) {
        if (PyErr_Occurred()) return NULL;
        HK_DECLINE(NULL);
    }

    npy_intp shape = bins;
    PyObject *counts = PyArray_SimpleNew(1, &shape, NPY_INTP);
    PyObject *result = counts ? PyTuple_Pack(2, counts, edges) : NULL;
    Py_DECREF(edges);
    Py_XDECREF(counts);
    if (result == NULL) return NULL;
    // That Python code, a signal handler or the handler of a floating-point
    // error, may also have resized `a`: its memory may have moved or shrunk. The
    // call is then NumPy's. Nothing from here to the kernel runs Python code.
    if (PyArray_DATA(a) != data || PyArray_NBYTES(a) < n * (npy_intp)sizeof(double)) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    {
        HK_BEGIN_NOGIL(n)
        histogram_f64(data, PyArray_DATA((PyArrayObject *)counts), (size_t)n, (size_t)bins, lo, hi);
        HK_END_NOGIL
    }
    hk_take(HK_HISTOGRAM_F64);
    return result;
}

static PyObject *call_histogram(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_histogram(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_HISTOGRAM);
    return functions[F_HISTOGRAM].original(callable, args, nargsf, kwnames);
}

// ---------------------------------------------------------------- bincount

// The range scans of np.bincount keep BINCOUNT_SCAN_VECTORS running maxima
// in 32-byte vectors, of these types. They are written with the compiler's
// vector types because, written as loops over elements, the compiler kept one
// running maximum for int64: a chain of a compare and a blend through every
// four elements, about 0.3 ns per element on the Intel Core i5-14600KF, as
// long as the kernel itself takes. Several independent maxima leave the loop
// bound by its loads.
typedef uint16_t bincount_u16x16 __attribute__((vector_size(32)));
typedef uint32_t bincount_u32x8 __attribute__((vector_size(32)));
typedef uint64_t bincount_u64x4 __attribute__((vector_size(32)));
typedef uint8_t bincount_u8x32 __attribute__((vector_size(32)));
#define BINCOUNT_SCAN_VECTORS 4
// Bytes of one vector, and of the array one step of a scan reads.
#define BINCOUNT_SCAN_VECTOR_BYTES 32
#define BINCOUNT_SCAN_STEP_BYTES (BINCOUNT_SCAN_VECTORS * BINCOUNT_SCAN_VECTOR_BYTES)

#if defined(__aarch64__)

// ARM64 versions of the two scans below, with the same answers. Written for
// the 32-byte vectors of x86-64, the int16 scan took about 0.023 ns per
// element on the Apple M1 Pro and the int64 scan 0.090, both short of the
// three 16-byte loads per cycle the core can make. These keep eight running
// maxima of NEON's 16 bytes. The last step ends at n and overlaps the one
// before it, which a maximum does not mind.

// Running maxima of the ARM64 scans, and the bytes one step reads: 128.
#define BINCOUNT_NEON_VECTORS 8
#define BINCOUNT_NEON_STEP_BYTES (BINCOUNT_NEON_VECTORS * 16)

// As the x86-64 bincount_top_i16 below: the largest of the `n` int16
// elements at `x`, each read as unsigned. A step is 64 elements, an unsigned
// maximum (umax) per eight; fewer than 64 are read one at a time. About
// 0.014 ns per element in the first-level cache, where the x86-64 code took
// 0.023 (Apple M1 Pro).
static uint64_t bincount_top_i16(const hk_any_i16 *x, size_t n) {
    const size_t step = BINCOUNT_NEON_STEP_BYTES / sizeof(int16_t);
    uint16_t largest = 0;
    if (n < step) {
        for (size_t i = 0; i < n; i++) largest = (uint16_t)x[i] > largest ? (uint16_t)x[i] : largest;
        return largest;
    }
    uint16x8_t top[BINCOUNT_NEON_VECTORS];
    for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) top[k] = vdupq_n_u16(0);
    for (size_t i = 0;; i += step) {
        if (i > n - step) i = n - step;
        for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) {
            top[k] = vmaxq_u16(top[k], vreinterpretq_u16_s16(vld1q_s16(x + i + 8 * k)));
        }
        if (i == n - step) break;
    }
    for (size_t k = 1; k < BINCOUNT_NEON_VECTORS; k++) top[0] = vmaxq_u16(top[0], top[k]);
    return vmaxvq_u16(top[0]);
}

// Largest of `n` uint8 elements at `x` using NEON unsigned max.
static uint64_t bincount_top_u8(const uint8_t *x, size_t n) {
    const size_t step = BINCOUNT_NEON_STEP_BYTES;
    uint8_t largest = 0;
    if (n < step) {
        for (size_t i = 0; i < n; i++) largest = x[i] > largest ? x[i] : largest;
        return largest;
    }
    uint8x16_t top[BINCOUNT_NEON_VECTORS];
    for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) top[k] = vdupq_n_u8(0);
    for (size_t i = 0;; i += step) {
        if (i > n - step) i = n - step;
        for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) {
            top[k] = vmaxq_u8(top[k], vld1q_u8(x + i + 16 * k));
        }
        if (i == n - step) break;
    }
    for (size_t k = 1; k < BINCOUNT_NEON_VECTORS; k++) top[0] = vmaxq_u8(top[0], top[k]);
    return vmaxvq_u8(top[0]);
}

// Largest of `n` int32 elements at `x`, each read as unsigned, using NEON vmaxq_u32.
static uint64_t bincount_top_i32(const hk_any_i32 *x, size_t n) {
    const size_t step = BINCOUNT_NEON_STEP_BYTES / sizeof(int32_t);
    uint32_t largest = 0;
    if (n < step) {
        for (size_t i = 0; i < n; i++) largest = (uint32_t)x[i] > largest ? (uint32_t)x[i] : largest;
        return largest;
    }
    uint32x4_t top[BINCOUNT_NEON_VECTORS];
    for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) top[k] = vdupq_n_u32(0);
    for (size_t i = 0;; i += step) {
        if (i > n - step) i = n - step;
        for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) {
            top[k] = vmaxq_u32(top[k], vreinterpretq_u32_s32(vld1q_s32(x + i + 4 * k)));
        }
        if (i == n - step) break;
    }
    for (size_t k = 1; k < BINCOUNT_NEON_VECTORS; k++) top[0] = vmaxq_u32(top[0], top[k]);
    return vmaxvq_u32(top[0]);
}

// As the x86-64 bincount_top_i64 below: the largest of the `n` int64
// elements at `x`, each read as unsigned. NEON has no 64-bit maximum, and a
// compare and a select per two elements left the loop at 0.090 ns per
// element. So the elements are taken as pairs of 32-bit words, an unsigned
// maximum (umax) per four words: when the high words' maximum is 0, every
// element is below 2^32 and the largest is the low words' maximum. Otherwise,
// a negative element or one of 2^32 or more, which np.bincount rejects or
// meets rarely, the elements are read again one at a time. A step is 16
// elements; fewer are read one at a time. About 0.059 ns per element in the
// first-level cache (Apple M1 Pro).
static uint64_t bincount_top_i64(const hk_any_i64 *x, size_t n) {
    const size_t step = BINCOUNT_NEON_STEP_BYTES / sizeof(int64_t);
    if (n >= step) {
        uint32x4_t top[BINCOUNT_NEON_VECTORS];
        for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) top[k] = vdupq_n_u32(0);
        for (size_t i = 0;; i += step) {
            if (i > n - step) i = n - step;
            for (size_t k = 0; k < BINCOUNT_NEON_VECTORS; k++) {
                top[k] = vmaxq_u32(top[k], vreinterpretq_u32_s64(vld1q_s64(x + i + 2 * k)));
            }
            if (i == n - step) break;
        }
        for (size_t k = 1; k < BINCOUNT_NEON_VECTORS; k++) top[0] = vmaxq_u32(top[0], top[k]);
        // Little-endian: lanes 0 and 2 are the low words, 1 and 3 the high.
        if ((vgetq_lane_u32(top[0], 1) | vgetq_lane_u32(top[0], 3)) == 0) {
            const uint32_t even = vgetq_lane_u32(top[0], 0), odd = vgetq_lane_u32(top[0], 2);
            return even > odd ? even : odd;
        }
    }
    uint64_t largest = 0;
    for (size_t i = 0; i < n; i++) largest = (uint64_t)x[i] > largest ? (uint64_t)x[i] : largest;
    return largest;
}

#else
// The largest of the `n` int16 elements at `x`, each read as unsigned. A
// negative element reads as 0x8000 or more, so the one maximum is both the
// largest element, when none is negative, and the test for a negative one.
// No branch on the data. The vectors are loaded with memcpy, which the
// compiler turns into unaligned loads, and the maximum is a compare and a
// select, which it turns into vpmaxuw.
static HK_TARGET_KERNEL_LEVEL uint64_t bincount_top_i16(const hk_any_i16 *x, size_t n) {
    const size_t step = BINCOUNT_SCAN_STEP_BYTES / sizeof(int16_t);
    bincount_u16x16 top[BINCOUNT_SCAN_VECTORS] = {{0}};
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
            bincount_u16x16 v;
            memcpy(&v, (const char *)(x + i) + k * BINCOUNT_SCAN_VECTOR_BYTES, sizeof v);
            const bincount_u16x16 more = (bincount_u16x16)(v > top[k]);
            top[k] = (v & more) | (top[k] & ~more);
        }
    }
    uint16_t largest = 0;
    for (; i < n; i++) largest = (uint16_t)x[i] > largest ? (uint16_t)x[i] : largest;
    for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
        for (size_t j = 0; j < sizeof top[k] / sizeof top[k][0]; j++) {
            largest = top[k][j] > largest ? top[k][j] : largest;
        }
    }
    return largest;
}

// Largest of `n` uint8 elements at `x` using AVX2 vectors.
static HK_TARGET_KERNEL_LEVEL uint64_t bincount_top_u8(const uint8_t *x, size_t n) {
    const size_t step = BINCOUNT_SCAN_STEP_BYTES;
    bincount_u8x32 top[BINCOUNT_SCAN_VECTORS] = {{0}};
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
            bincount_u8x32 v;
            memcpy(&v, (const char *)(x + i) + k * BINCOUNT_SCAN_VECTOR_BYTES, sizeof v);
            const bincount_u8x32 more = (bincount_u8x32)(v > top[k]);
            top[k] = (v & more) | (top[k] & ~more);
        }
    }
    uint8_t largest = 0;
    for (; i < n; i++) largest = x[i] > largest ? x[i] : largest;
    for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
        for (size_t j = 0; j < sizeof top[k] / sizeof top[k][0]; j++) {
            largest = top[k][j] > largest ? top[k][j] : largest;
        }
    }
    return largest;
}

// Largest of `n` int32 elements at `x`, each read as unsigned, using AVX2 vectors.
static HK_TARGET_KERNEL_LEVEL uint64_t bincount_top_i32(const hk_any_i32 *x, size_t n) {
    const size_t step = BINCOUNT_SCAN_STEP_BYTES / sizeof(int32_t);
    bincount_u32x8 top[BINCOUNT_SCAN_VECTORS] = {{0}};
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
            bincount_u32x8 v;
            memcpy(&v, (const char *)(x + i) + k * BINCOUNT_SCAN_VECTOR_BYTES, sizeof v);
            const bincount_u32x8 more = (bincount_u32x8)(v > top[k]);
            top[k] = (v & more) | (top[k] & ~more);
        }
    }
    uint32_t largest = 0;
    for (; i < n; i++) largest = (uint32_t)x[i] > largest ? (uint32_t)x[i] : largest;
    for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
        for (size_t j = 0; j < sizeof top[k] / sizeof top[k][0]; j++) {
            largest = top[k][j] > largest ? top[k][j] : largest;
        }
    }
    return largest;
}

// As bincount_top_i16 for int64 elements: a negative one reads as 2^63 or
// more. AVX2 has no 64-bit maximum: the compiler makes a signed compare of
// the elements with their top bit flipped, and a blend.
static HK_TARGET_KERNEL_LEVEL uint64_t bincount_top_i64(const hk_any_i64 *x, size_t n) {
    const size_t step = BINCOUNT_SCAN_STEP_BYTES / sizeof(int64_t);
    bincount_u64x4 top[BINCOUNT_SCAN_VECTORS] = {{0}};
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
            bincount_u64x4 v;
            memcpy(&v, (const char *)(x + i) + k * BINCOUNT_SCAN_VECTOR_BYTES, sizeof v);
            const bincount_u64x4 more = (bincount_u64x4)(v > top[k]);
            top[k] = (v & more) | (top[k] & ~more);
        }
    }
    uint64_t largest = 0;
    for (; i < n; i++) largest = (uint64_t)x[i] > largest ? (uint64_t)x[i] : largest;
    for (size_t k = 0; k < BINCOUNT_SCAN_VECTORS; k++) {
        for (size_t j = 0; j < sizeof top[k] / sizeof top[k][0]; j++) {
            largest = top[k][j] > largest ? top[k][j] : largest;
        }
    }
    return largest;
}
#endif

// np.bincount(x, minlength=m) for a contiguous one-dimensional int16 or
// int64 array of at least one element: the bincount_i16 and bincount_i64
// kernels. `minimum` is m, at least 0.
//
// NumPy sizes its result by the largest element, plus one, or by m if that is
// more, and raises ValueError for a negative element. So the array is read
// once for its largest element first, as an unsigned number, which a negative
// element makes too large for its type's positive range: that call is
// NumPy's, and it raises. Otherwise every element lies in [0, bins), where
// the kernel's counts and NumPy's agree, and the kernel zeroes the counters
// itself. The read cannot be done a block at a time ahead of the kernel, as
// the guards of np.fmax.reduceat and m.any(axis=1) are: the kernel needs the
// number of counters before it reads its first element.
//
// NumPy takes its result from calloc, whose large blocks are pages the system
// zeroes only when they are first touched; the kernel stores every counter.
// A call with far more counters than elements, such as np.bincount([10**9]),
// costs NumPy almost nothing and would have the kernel write 8 GB, so it is
// left to NumPy. So is a largest element whose length overflows, and a
// result that cannot be allocated: NumPy raises its own error.
//
// The array is read twice, by the scan and by the kernel, and the lock is
// released for both all the same: the kernel ignores elements outside
// [0, bins), so a thread that writes the array between the two reads can at
// worst change the counts, never make the kernel write outside them.
static HK_NOINLINE PyObject *bincount_codes(PyArrayObject *x, npy_intp minimum) {
    const bool narrow = PyArray_TYPE(x) == NPY_INT16;
    const npy_intp n = PyArray_SIZE(x);
    // NumPy's answer for no elements is m zeros; the kernel has no largest
    // element to size them by, and the call is NumPy's.
    if (n == 0) HK_DECLINE(NULL);
    uint64_t top;
    {
        HK_BEGIN_NOGIL(n)
        top = narrow ? bincount_top_i16(PyArray_DATA(x), (size_t)n) : bincount_top_i64(PyArray_DATA(x), (size_t)n);
        HK_END_NOGIL
    }
    // The sign bit of the element type: set in `top` when some element is
    // negative. For int64 it also keeps `top + 1` below 2^63, but the
    // largest int64, whose length NumPy cannot hold, is still excluded.
    const uint64_t sign = narrow ? (uint64_t)1 << 15 : (uint64_t)1 << 63;
    if (top >= sign || top >= (uint64_t)NPY_MAX_INTP) HK_DECLINE(NULL);
    npy_intp bins = (npy_intp)top + 1;
    if (bins < minimum) bins = minimum;
    if (bins > BINCOUNT_FREE_BINS && bins > n) HK_DECLINE(NULL);
    PyObject *result = PyArray_SimpleNew(1, &bins, NPY_INTP);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    int64_t *counts = PyArray_DATA((PyArrayObject *)result);
    {
        HK_BEGIN_NOGIL(n)
        if (narrow) bincount_i16(PyArray_DATA(x), counts, (size_t)n, (size_t)bins);
        else bincount_i64(PyArray_DATA(x), counts, (size_t)n, (size_t)bins);
        HK_END_NOGIL
    }
    hk_take(narrow ? HK_BINCOUNT_I16 : HK_BINCOUNT_I64);
    return result;
}

// Add `a + b` keeping `a` as the first operand of the hardware add instruction
// so that when both operands are NaN, `a`'s NaN (sign and payload) wins,
// matching NumPy's `ans[idx] += w[i]`. Plain C `a += b` allows the compiler to
// commute the operands into `b + a`, which flips the NaN sign bit when a bin
// mixes NaNs of both signs.
static inline double hk_add_f64_ordered(double a, double b) {
#if defined(__aarch64__)
    double r;
    __asm__("fadd %d0, %d1, %d2" : "=w"(r) : "w"(a), "w"(b));
    return r;
#elif defined(__x86_64__)
    __asm__("addsd %1, %0" : "+x"(a) : "xm"(b));
    return a;
#else
    return a != a ? a : a + b;
#endif
}

// Strict left-to-right weighted bincount accumulation for one index type.
// Concurrent writes to `x` by another thread cannot write past `out[bins - 1]`
// because every index is checked against `ubins` as an unsigned integer.
#define BINCOUNT_ACC(fn, any_type, utype)                                               \
    static void fn(const any_type *x, const hk_any_f64 *w, double *restrict out,        \
                   size_t n, size_t bins) {                                             \
        const uint64_t ubins = (uint64_t)bins;                                          \
        if (bins == 1) {                                                                \
            double acc = 0.0;                                                           \
            for (size_t i = 0; i < n; i++) {                                            \
                if ((utype)x[i] == 0) acc = hk_add_f64_ordered(acc, w[i]);              \
            }                                                                           \
            out[0] = acc;                                                               \
            return;                                                                     \
        }                                                                               \
        size_t i = 0;                                                                   \
        for (; i + 4 <= n; i += 4) {                                                    \
            const uint64_t i0 = (uint64_t)(utype)x[i];                                  \
            const uint64_t i1 = (uint64_t)(utype)x[i + 1];                              \
            const uint64_t i2 = (uint64_t)(utype)x[i + 2];                              \
            const uint64_t i3 = (uint64_t)(utype)x[i + 3];                              \
            const double w0 = w[i], w1 = w[i + 1], w2 = w[i + 2], w3 = w[i + 3];        \
            if (i0 < ubins) out[i0] = hk_add_f64_ordered(out[i0], w0);                  \
            if (i1 < ubins) out[i1] = hk_add_f64_ordered(out[i1], w1);                  \
            if (i2 < ubins) out[i2] = hk_add_f64_ordered(out[i2], w2);                  \
            if (i3 < ubins) out[i3] = hk_add_f64_ordered(out[i3], w3);                  \
        }                                                                               \
        for (; i < n; i++) {                                                            \
            const uint64_t idx = (uint64_t)(utype)x[i];                                 \
            if (idx < ubins) out[idx] = hk_add_f64_ordered(out[idx], w[i]);             \
        }                                                                               \
    }

BINCOUNT_ACC(bincount_acc_i64, hk_any_i64, uint64_t)
BINCOUNT_ACC(bincount_acc_i32, hk_any_i32, uint32_t)
BINCOUNT_ACC(bincount_acc_i16, hk_any_i16, uint16_t)
BINCOUNT_ACC(bincount_acc_u8, uint8_t, uint8_t)

// Weighted np.bincount(x, weights=w, minlength=m) for 1D contiguous int64,
// int32, int16, or uint8 indices and matching float64 weights.
static HK_NOINLINE PyObject *bincount_weighted(PyArrayObject *x, PyArrayObject *w, npy_intp minimum) {
    const npy_intp n = PyArray_SIZE(x);
    if (n == 0 || PyArray_SIZE(w) != n) HK_DECLINE(NULL);
    const int type = PyArray_TYPE(x);
    uint64_t top;
    {
        HK_BEGIN_NOGIL(n)
        if (type == NPY_INT64) top = bincount_top_i64(PyArray_DATA(x), (size_t)n);
        else if (type == NPY_INT32) top = bincount_top_i32(PyArray_DATA(x), (size_t)n);
        else if (type == NPY_INT16) top = bincount_top_i16(PyArray_DATA(x), (size_t)n);
        else top = bincount_top_u8(PyArray_DATA(x), (size_t)n);
        HK_END_NOGIL
    }
    if (type == NPY_INT64 && (top >= ((uint64_t)1 << 63) || top >= (uint64_t)NPY_MAX_INTP)) HK_DECLINE(NULL);
    if (type == NPY_INT32 && top >= ((uint64_t)1 << 31)) HK_DECLINE(NULL);
    if (type == NPY_INT16 && top >= ((uint64_t)1 << 15)) HK_DECLINE(NULL);
    npy_intp bins = (npy_intp)top + 1;
    if (bins < minimum) bins = minimum;
    if (bins > BINCOUNT_FREE_BINS && bins > n) HK_DECLINE(NULL);
    PyObject *result = PyArray_ZEROS(1, &bins, NPY_DOUBLE, 0);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    double *out = PyArray_DATA((PyArrayObject *)result);
    const hk_any_f64 *weights = PyArray_DATA(w);
    {
        HK_BEGIN_NOGIL(n)
        if (type == NPY_INT64) bincount_acc_i64(PyArray_DATA(x), weights, out, (size_t)n, (size_t)bins);
        else if (type == NPY_INT32) bincount_acc_i32(PyArray_DATA(x), weights, out, (size_t)n, (size_t)bins);
        else if (type == NPY_INT16) bincount_acc_i16(PyArray_DATA(x), weights, out, (size_t)n, (size_t)bins);
        else bincount_acc_u8(PyArray_DATA(x), weights, out, (size_t)n, (size_t)bins);
        HK_END_NOGIL
    }
    hk_clear_float_flags();
    const hk_kernel k = type == NPY_INT64   ? HK_BINCOUNT_WEIGHTS_I64
                        : type == NPY_INT32 ? HK_BINCOUNT_WEIGHTS_I32
                        : type == NPY_INT16 ? HK_BINCOUNT_WEIGHTS_I16
                                            : HK_BINCOUNT_WEIGHTS_U8;
    hk_take(k);
    return result;
}

// np.bincount(x, weights=w, minlength=m) for a contiguous one-dimensional
// uint8, int16, int32, or int64 array with optional float64 weights.
static HK_NOINLINE PyObject *try_bincount(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { X, WEIGHTS, MINLENGTH, PARAMETERS };
    // `x` can only be given by position.
    static const char *const names[PARAMETERS] = {NULL, "weights", "minlength"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[X] == NULL) HK_DECLINE(NULL);
    const bool weighted = !hk_is_absent(bound[WEIGHTS]);
    const bool bytes = hk_is_flat_1d(bound[X], NPY_UINT8);
    const bool i16 = hk_is_flat_1d(bound[X], NPY_INT16);
    const bool i32 = hk_is_flat_1d(bound[X], NPY_INT32);
    const bool i64 = hk_is_flat_1d(bound[X], NPY_INT64);
    if (weighted) {
        if ((!bytes && !i16 && !i32 && !i64) || !hk_is_flat_1d(bound[WEIGHTS], NPY_DOUBLE)) HK_DECLINE(NULL);
    } else if (!bytes && !i16 && !i64) {
        HK_DECLINE(NULL);
    }

    Py_ssize_t minimum = 0;
    if (bound[MINLENGTH] != NULL) {
        if (!PyLong_CheckExact(bound[MINLENGTH])) HK_DECLINE(NULL);
        minimum = PyLong_AsSsize_t(bound[MINLENGTH]);
        if (minimum == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        if (minimum < 0) HK_DECLINE(NULL);
    }

    PyArrayObject *x = (PyArrayObject *)bound[X];
    if (weighted) return bincount_weighted(x, (PyArrayObject *)bound[WEIGHTS], minimum);
    if (!bytes) return bincount_codes(x, minimum);
    const npy_intp n = PyArray_SIZE(x);
    int64_t counters[BYTE_VALUES];
    {
        HK_BEGIN_NOGIL(n)
        bincount_u8(PyArray_DATA(x), counters, (size_t)n);
        HK_END_NOGIL
    }
    npy_intp used = BYTE_VALUES;
    while (used > 0 && counters[used - 1] == 0) used--;
    npy_intp length = used > minimum ? used : minimum;
    PyObject *result = PyArray_ZEROS(1, &length, NPY_INTP, 0);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    memcpy(PyArray_DATA((PyArrayObject *)result), counters, (size_t)used * sizeof counters[0]);
    hk_take(HK_BINCOUNT_U8);
    return result;
}

static PyObject *call_bincount(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_bincount(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_BINCOUNT);
    return functions[F_BINCOUNT].original(callable, args, nargsf, kwnames);
}

// -------------------------------------------------------------------- isin

// Read up to eight test values for an array of `type`, NPY_INT64 or NPY_INT32:
// from a contiguous one-dimensional array of that type, or from a list or
// tuple of Python ints that each fit it. NumPy converts such a list to int64;
// for an int32 array a value that does not fit int32 could never match, and
// such a list is left to NumPy rather than trimmed. The kernels read exactly
// eight; a shorter set is padded by repeating its first value, which does not
// change membership. Returns false for anything else, test values of another
// type included.
static bool isin_test_values(PyObject *test, int type, int64_t values[ISIN_TEST_VALUES]) {
    Py_ssize_t count;
    if (hk_is_flat_1d(test, type)) {
        count = PyArray_SIZE((PyArrayObject *)test);
        if (count < 1 || count > ISIN_TEST_VALUES) HK_DECLINE(false);
        const void *data = PyArray_DATA((PyArrayObject *)test);
        for (Py_ssize_t i = 0; i < count; i++) {
            values[i] = type == NPY_INT64 ? ((const hk_any_i64 *)data)[i] : ((const hk_any_i32 *)data)[i];
        }
    } else if (PyList_CheckExact(test) || PyTuple_CheckExact(test)) {
        count = PySequence_Fast_GET_SIZE(test);
        if (count < 1 || count > ISIN_TEST_VALUES) HK_DECLINE(false);
        for (Py_ssize_t i = 0; i < count; i++) {
            PyObject *item = PySequence_Fast_GET_ITEM(test, i);
            int overflow = 0;
            if (!PyLong_CheckExact(item)) HK_DECLINE(false);
            values[i] = PyLong_AsLongLongAndOverflow(item, &overflow);
            if (overflow != 0) HK_DECLINE(false);
            if (type == NPY_INT32 && (values[i] < INT32_MIN || values[i] > INT32_MAX)) HK_DECLINE(false);
        }
    } else {
        HK_DECLINE(false);
    }
    for (Py_ssize_t i = count; i < ISIN_TEST_VALUES; i++) values[i] = values[0];
    return true;
}

// np.isin(element, test_elements) for a contiguous int64 or int32 array and
// at most eight test values of the same type, with every other argument left
// at its default.
static HK_NOINLINE PyObject *try_isin(PyObject *element, PyObject *test) {
    int type;
    if (hk_is_flat(element, NPY_INT64)) type = NPY_INT64;
    else if (hk_is_flat(element, NPY_INT32)) type = NPY_INT32;
    else HK_DECLINE(NULL);
    int64_t values[ISIN_TEST_VALUES];
    if (!isin_test_values(test, type, values)) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)element;
    const npy_intp n = PyArray_SIZE(x);
    // NumPy's np.isin calls _isin(...).reshape(element.shape), returning a view
    // over a 1-D bool array of length `n` (owndata == False, base is that 1-D
    // ndarray). Matching that keeps .flags.owndata, .base and .resize() exact.
    PyObject *flat = PyArray_SimpleNew(1, &n, NPY_BOOL);
    if (flat == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    PyArray_Dims dims = {PyArray_DIMS(x), PyArray_NDIM(x)};
    PyObject *result = PyArray_Newshape((PyArrayObject *)flat, &dims, NPY_CORDER);
    Py_DECREF(flat);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    if (type == NPY_INT64) {
        HK_BEGIN_NOGIL(n)
        isin_i64(PyArray_DATA(x), values, PyArray_DATA((PyArrayObject *)result), (size_t)n);
        HK_END_NOGIL
        hk_take(HK_ISIN_I64);
    } else {
        int32_t narrow[ISIN_TEST_VALUES];
        for (int i = 0; i < ISIN_TEST_VALUES; i++) narrow[i] = (int32_t)values[i];
        HK_BEGIN_NOGIL(n)
        isin_i32(PyArray_DATA(x), narrow, PyArray_DATA((PyArrayObject *)result), (size_t)n);
        HK_END_NOGIL
        hk_take(HK_ISIN_I32);
    }
    return result;
}

static PyObject *call_isin(HK_VECTORCALL_PARAMETERS) {
    if (PyVectorcall_NARGS(nargsf) == 2 && kwnames == NULL) {
        PyObject *result = try_isin(args[0], args[1]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_ISIN);
    return functions[F_ISIN].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------------------------ interp

// True when `obj` is an argument np.interp takes the kernel for: exactly an
// ndarray, not a subclass, in native byte order, laid out as one C-contiguous
// run with at least one dimension, of float64 or of a type whose values
// NumPy's own np.interp converts to float64 before it interpolates and the
// binding converts the same way (interp_as_f64): float32, float16, or an
// integer of any width and sign. Booleans, complex values (with which
// np.interp interpolates complex numbers), long doubles and objects are left
// to NumPy. See docs/interp-types-design.md.
static inline bool interp_operand(PyObject *obj) {
    if (!hk_is_plain_array(obj)) HK_DECLINE(false);
    PyArrayObject *a = (PyArrayObject *)obj;
    const int type = PyArray_TYPE(a);
    const bool converted = type == NPY_DOUBLE || type == NPY_FLOAT || type == NPY_HALF || PyTypeNum_ISINTEGER(type);
    return converted && PyArray_ISNOTSWAPPED(a) && PyArray_NDIM(a) >= 1 && PyArray_IS_C_CONTIGUOUS(a);
}

// `array`, an argument interp_operand accepted, as float64, of `depth`
// dimensions or of any number when `depth` is 0. An array that is contiguous
// float64 already is returned itself, with a new reference. Any other is
// converted by the very call np.interp's C code makes on it, arr_interp in
// NumPy's compiled_base.c: PyArray_ContiguousFromAny(array, NPY_DOUBLE, depth,
// depth), which runs NumPy's cast loop for its element type. So the kernel reads
// the same float64 values NumPy's own loop would, an int64 beyond 2^53 rounded as
// NumPy rounds it. That call also copies a float64 array that is read-only or not
// aligned. For xp and fp, of `depth` 1, the copy is made here too: Python code
// that runs while a later argument is converted could change the original. For x,
// of `depth` 0, it is left out: x is the last, and the kernel needs neither.
// Returns a new reference, or NULL with the exception NumPy's call has set: its
// own, or one a floating-point error handler raised.
static PyArrayObject *interp_as_f64(PyObject *array, int depth) {
    if (depth == 0 ? hk_is_flat(array, NPY_DOUBLE)
                   : hk_is_flat_1d(array, NPY_DOUBLE) && PyArray_ISBEHAVED((PyArrayObject *)array)) {
        Py_INCREF(array);
        return (PyArrayObject *)array;
    }
    return (PyArrayObject *)PyArray_ContiguousFromAny(array, NPY_DOUBLE, depth, depth);
}

// Whether the memory of `array` holds as many float64 values as it has
// elements. It does unless Python code gave the array a smaller type.
static inline bool interp_holds_f64(PyArrayObject *array) {
    return PyArray_ITEMSIZE(array) >= (npy_intp)sizeof(double) || PyArray_SIZE(array) == 0;
}

// Replace `*array`, which interp_as_f64 returned, by the array that arr_interp
// sees in it: its memory read as float64, of its number of elements and, when
// `depth` is 0, of its shape. The two differ only if Python code has changed the
// type or the shape since. Returns false with an exception set if there is no
// memory for it.
static bool interp_as_seen(PyArrayObject **array, int depth) {
    PyObject *old = (PyObject *)*array;
    if (depth == 0 ? hk_is_flat(old, NPY_DOUBLE) : hk_is_flat_1d(old, NPY_DOUBLE)) return true;
    npy_intp size = PyArray_SIZE(*array);
    PyArrayObject *seen = (PyArrayObject *)(depth == 0
        ? PyArray_SimpleNewFromData(PyArray_NDIM(*array), PyArray_DIMS(*array), NPY_DOUBLE, PyArray_DATA(*array))
        : PyArray_SimpleNewFromData(1, &size, NPY_DOUBLE, PyArray_DATA(*array)));
    if (seen == NULL) return false;
    PyArray_UpdateFlags(seen, NPY_ARRAY_UPDATE_ALL);
    *array = seen;
    return PyArray_SetBaseObject(seen, old) == 0;    // takes over the reference to `old`
}

// np.interp(x, xp, fp) for a contiguous array of queries and two
// one-dimensional contiguous arrays of sample points, each of float64 or of a
// type interp_operand names, with `left`, `right` and `period` left alone.
// The result is float64 with the shape of `x`. Arguments that are not float64
// are converted first, as NumPy converts them (interp_as_f64): an exception to
// the rule that the binding never converts an argument, which allows it here
// because NumPy makes the same conversion before anything else.
//
// The kernel requires sample points without a NaN. With one at xp[0] it reads
// before the start of xp and fp, and with one anywhere it returns something
// other than NumPy, whose own answer then depends on which elements its
// search happens to probe (issue 9). So float sample points are read once
// first, and a NaN sends the call to NumPy; integers hold no NaN and are not
// read. That pass, and the conversion of sample points that are not float64,
// are only worth making when there are enough queries to pay for them; see
// INTERP_MAX_POINTS_PER_QUERY.
//
// Sample points that are not increasing are not detected. NumPy does not
// detect them either; both give a meaningless result, not the same one, and
// the kernel stays inside its buffers whatever the data.
typedef struct {
    const double *x;
    const double *xp;
    const double *fp;
    double *out;
    size_t points;
    size_t queries;
} interp_par_ctx;

static void interp_par_job(int tid, int n_threads, void *opaque) {
    const interp_par_ctx *c = (const interp_par_ctx *)opaque;
    size_t s, e;
    hk_split_range(c->queries, 16u, tid, n_threads, &s, &e);
    if (s >= e) return;
    interp_f64(c->x + s, c->xp, c->fp, c->out + s, c->points, e - s);
}

// Returns the result, or NULL: with no exception set when the call is NumPy's,
// with one when converting an argument raised it, as it does in NumPy.
static HK_NOINLINE PyObject *try_interp(PyObject *callable, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    // X, XP and FP come first: they also index `arrays` below.
    enum { X, XP, FP, LEFT, RIGHT, PERIOD, PARAMETERS };
    enum { ARRAYS = FP + 1 };
    static const char *const names[PARAMETERS] = {"x", "xp", "fp", "left", "right", "period"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[X] == NULL || bound[XP] == NULL || bound[FP] == NULL) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[LEFT]) || !hk_is_absent(bound[RIGHT]) || !hk_is_absent(bound[PERIOD])) HK_DECLINE(NULL);
    if (!interp_operand(bound[X]) || !interp_operand(bound[XP]) || !interp_operand(bound[FP])) HK_DECLINE(NULL);
    if (PyArray_NDIM((PyArrayObject *)bound[XP]) != 1 || PyArray_NDIM((PyArrayObject *)bound[FP]) != 1) HK_DECLINE(NULL);

    npy_intp queries = PyArray_SIZE((PyArrayObject *)bound[X]);
    npy_intp points = PyArray_SIZE((PyArrayObject *)bound[XP]);
    // NumPy raises on empty sample points and on lengths that differ.
    if (points < 1 || points != PyArray_SIZE((PyArrayObject *)bound[FP])) HK_DECLINE(NULL);
    if (points / INTERP_MAX_POINTS_PER_QUERY > queries) HK_DECLINE(NULL);

    // x, xp and fp as float64, each a new reference. A conversion can run
    // Python code: the handler of a floating-point error, set with
    // np.seterrcall, or of a warning. That code may change any of the three, so
    // from here on everything is done in the order of NumPy's arr_interp: fp is
    // converted first and x last, and of each array only the memory and the
    // number of elements are used, both read after the last conversion. A type
    // or shape given to an array that is converted already makes no difference.
    PyArrayObject *arrays[ARRAYS] = {NULL};
    PyObject *result = NULL;
    // Whether xp can hold a NaN: not when it is converted from an integer type.
    // Read when xp is converted, since fp's conversion may have changed it.
    bool may_hold_nan = true;
    for (int i = ARRAYS - 1; i >= 0; i--) {
        if (i == XP) may_hold_nan = !PyTypeNum_ISINTEGER(PyArray_TYPE((PyArrayObject *)bound[XP]));
        arrays[i] = interp_as_f64(bound[i], i == X ? 0 : 1);
        if (arrays[i] == NULL) goto done;
    }
    queries = PyArray_SIZE(arrays[X]);
    points = PyArray_SIZE(arrays[XP]);
    if (points < 1 || points != PyArray_SIZE(arrays[FP])) {
        // NumPy raises on these lengths before it reads an element, or returns
        // an empty array when all three are 0. It does so here for small arrays
        // that are empty where these are and as long as each other where these
        // are: the ones at hand may have a type that it would convert once more.
        npy_intp sizes[ARRAYS] = {[X] = 1, [XP] = points > 0 ? 1 : 0, [FP] = PyArray_SIZE(arrays[FP]) > 0 ? 2 : 0};
        for (int i = 0; i < ARRAYS; i++) {
            const bool shaped = i == X && queries == 0;
            PyObject *small = PyArray_ZEROS(shaped ? PyArray_NDIM(arrays[X]) : 1,
                                            shaped ? PyArray_DIMS(arrays[X]) : &sizes[i], NPY_DOUBLE, 0);
            if (small == NULL) goto done;
            Py_SETREF(arrays[i], (PyArrayObject *)small);
        }
        goto pass;
    }
    if (!interp_holds_f64(arrays[X]) || !interp_holds_f64(arrays[XP]) || !interp_holds_f64(arrays[FP])) goto pass;
    for (int i = 0; i < ARRAYS; i++) {
        if (!interp_as_seen(&arrays[i], i == X ? 0 : 1)) goto done;
    }
    result = PyArray_SimpleNew(PyArray_NDIM(arrays[X]), PyArray_DIMS(arrays[X]), NPY_DOUBLE);
    if (result == NULL) goto done;
    bool clean;
    {
        HK_BEGIN_NOGIL(queries)
        clean = !may_hold_nan || !hk_has_nan(PyArray_DATA(arrays[XP]), (size_t)points);
        if (clean) {
            const int nt = hk_choose_threads((size_t)queries, ((size_t)queries + 15u) / 16u,
                                             HK_PAR_MIN_INTERP, HK_PAR_CHUNK_INTERP);
            if (nt > 1) {
                interp_par_ctx ctx = {
                    PyArray_DATA(arrays[X]), PyArray_DATA(arrays[XP]), PyArray_DATA(arrays[FP]),
                    PyArray_DATA((PyArrayObject *)result), (size_t)points, (size_t)queries,
                };
                hk_pool_dispatch_auto(nt, interp_par_job, &ctx, NULL);
            } else {
                interp_f64(PyArray_DATA(arrays[X]), PyArray_DATA(arrays[XP]), PyArray_DATA(arrays[FP]),
                           PyArray_DATA((PyArrayObject *)result), (size_t)points, (size_t)queries);
            }
        }
        HK_END_NOGIL
    }
    if (clean) {
        hk_take(HK_INTERP_F64);
        result = PyArray_Return((PyArrayObject *)result);
        goto done;
    }
    Py_CLEAR(result);
pass:
    // NumPy's call after all, on the arrays as converted: converting them
    // again would run a handler a second time.
    if (HK_PROFILING()) hk_note_decline(HK_FILE_NAME, __LINE__);
    hk_pass(HK_OP_INTERP);
    result = functions[F_INTERP].original(callable, (PyObject *const *)arrays, ARRAYS, NULL);
done:
    for (int i = 0; i < ARRAYS; i++) Py_XDECREF(arrays[i]);
    return result;
}

static PyObject *call_interp(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_interp(callable, args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL || PyErr_Occurred()) return result;
    hk_pass(HK_OP_INTERP);
    return functions[F_INTERP].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------------ the mask operations
//
// The function forms of x[mask], x[mask] = v and mask.nonzero(). Each takes
// the kernel under the conditions of the indexing or method hook that serves
// the same kernel, and under whatever more NumPy's own function requires.

// np.compress(condition, a) for a one-dimensional boolean condition and a
// contiguous float32 or float64 array of any shape and the same size, with
// no `axis` and no `out`. Without an axis NumPy flattens `a` in C order, so
// the result is the flat array's selected elements. NumPy raises for a
// condition of more than one dimension, and cuts or rejects one of another
// length; both go to NumPy. With `out=` the result would be written into the
// caller's buffer, and a scratch kernel must only ever see a buffer of the
// binding's own: that call is NumPy's too.
static HK_NOINLINE PyObject *try_compress(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { CONDITION, A, AXIS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"condition", "a", "axis", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[CONDITION] == NULL || bound[A] == NULL) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[AXIS]) || !hk_is_absent(bound[OUT])) HK_DECLINE(NULL);
    if (!hk_is_plain_array(bound[CONDITION]) || PyArray_NDIM((PyArrayObject *)bound[CONDITION]) != 1) HK_DECLINE(NULL);
    return hk_try_compress(bound[A], bound[CONDITION]);
}

static PyObject *call_compress(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_compress(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_COMPRESS);
    return functions[F_COMPRESS].original(callable, args, nargsf, kwnames);
}

// np.extract(condition, arr) for a boolean condition and a contiguous float32
// or float64 array of the same size, each of any shape. NumPy flattens both
// in C order and takes the elements where the flat condition is True.
static HK_NOINLINE PyObject *try_extract(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { CONDITION, ARR, PARAMETERS };
    static const char *const names[PARAMETERS] = {"condition", "arr"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[CONDITION] == NULL || bound[ARR] == NULL) HK_DECLINE(NULL);
    return hk_try_compress(bound[ARR], bound[CONDITION]);
}

// A call left to NumPy runs np.nonzero on the condition, which the method
// hook may serve; that is counted there, under nonzero.
static PyObject *call_extract(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_extract(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_COMPRESS);
    return functions[F_EXTRACT].original(callable, args, nargsf, kwnames);
}

// np.putmask(a, mask, values) for a contiguous writable float64 `a`, a
// contiguous boolean mask of the same size, each of any shape, and a Python
// float or int as the value. NumPy reads both arrays in C order and requires
// only their sizes to match. `a` can only be given by position.
static HK_NOINLINE bool try_putmask(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, MASK, VALUES, PARAMETERS };
    static const char *const names[PARAMETERS] = {NULL, "mask", "values"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(false);
    if (bound[A] == NULL || bound[MASK] == NULL || bound[VALUES] == NULL) HK_DECLINE(false);
    return hk_try_maskfill(bound[A], bound[MASK], bound[VALUES]);
}

// NumPy's putmask returns None.
static PyObject *call_putmask(HK_VECTORCALL_PARAMETERS) {
    if (try_putmask(args, PyVectorcall_NARGS(nargsf), kwnames)) Py_RETURN_NONE;
    hk_pass(HK_OP_MASKFILL);
    return functions[F_PUTMASK].original(callable, args, nargsf, kwnames);
}

// np.copyto(dst, src, where=mask) for a contiguous writable float64 `dst`, a
// Python float or int as `src`, and a contiguous boolean mask of the same
// shape, with no `casting`. NumPy broadcasts the mask against `dst`, so a
// mask of another shape, even of the same size, is NumPy's to broadcast or
// refuse. Sets *masked when the call has a `where` argument at all: only
// then is it a masked assignment, and only then is a call left to NumPy
// counted.
static HK_NOINLINE bool try_copyto(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool *masked) {
    enum { DST, SRC, CASTING, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"dst", "src", "casting", "where"};
    PyObject *bound[PARAMETERS];
    *masked = false;
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(false);
    *masked = bound[WHERE] != NULL;
    if (bound[DST] == NULL || bound[SRC] == NULL || bound[WHERE] == NULL || bound[CASTING] != NULL) HK_DECLINE(false);
    if (!hk_is_plain_array(bound[DST]) || !hk_is_plain_array(bound[WHERE])) HK_DECLINE(false);
    if (!hk_same_shape((PyArrayObject *)bound[DST], (PyArrayObject *)bound[WHERE])) HK_DECLINE(false);
    return hk_try_maskfill(bound[DST], bound[WHERE], bound[SRC]);
}

// NumPy's copyto returns None. A copy without `where` is not a masked
// assignment and is passed on without being counted.
static PyObject *call_copyto(HK_VECTORCALL_PARAMETERS) {
    bool masked;
    if (try_copyto(args, PyVectorcall_NARGS(nargsf), kwnames, &masked)) Py_RETURN_NONE;
    if (masked) hk_pass(HK_OP_MASKFILL);
    return functions[F_COPYTO].original(callable, args, nargsf, kwnames);
}

// -------------------------------------------------------------------- clip
//
// `np.clip(x, lo, hi)` runs a Python wrapper, then `x.clip`, then NumPy's
// `_methods._clip`, then the `clip` ufunc, whose inner loop the loop hook
// serves. On a small array that path is nearly the whole call. The function
// and method hooks call the kernel directly when the call needs nothing the
// ufunc machinery does: no output buffer, no `dtype`, `casting` or `where`,
// and bounds that leave the result in the array's element type.
//
// Which element type NumPy gives the result follows NEP 50. A Python float
// or int is a weak scalar and takes the array's type: a float32 array clipped
// to Python floats stays float32. A NumPy scalar is not: clipped to
// np.float64 bounds, a float32 array gives float64. So a bound is accepted
// when it is a Python float, a Python int, or a NumPy scalar of exactly the
// array's type, and anything else goes to NumPy.

// The smallest normal float32 and the largest finite one, as doubles. NumPy
// converts a Python float bound for a float32 array with a C cast, which
// raises the overflow flag beyond the largest (NumPy warns) and the underflow
// flag below the smallest normal. Such a bound is left to NumPy, and the
// conversion here never raises a flag NumPy reports.
#define CLIP_F32_SMALLEST_NORMAL ((double)FLT_MIN)
#define CLIP_F32_LARGEST ((double)FLT_MAX)

// True when np.clip accepts the keywords `min` and `max`, which NumPy 2.1
// added. In NumPy 2.0 they are passed on to the ufunc, which rejects them.
// Set when the hook is applied.
static bool clip_takes_min_max;

// Convert a bound for a float64 array: a Python float, a Python int a double
// holds exactly, or an np.float64. Returns false for anything else.
static bool clip_bound_f64(PyObject *bound, double *value) {
    if (Py_IS_TYPE(bound, &PyDoubleArrType_Type)) {
        *value = PyArrayScalar_VAL(bound, Double);
        return true;
    }
    return hk_as_exact_double(bound, value);
}

// Convert a bound for a float32 array as NumPy does: an np.float32 as it is,
// a Python float rounded to the nearest float32, a Python int only when a
// float32 holds it exactly. Returns false for anything else, and for a
// Python float that is a NaN (a NaN bound is NumPy's either way) or whose
// conversion would overflow or underflow. The conversion can raise only the
// inexact flag, which NumPy never reports.
static bool clip_bound_f32(PyObject *bound, float *value) {
    if (Py_IS_TYPE(bound, &PyFloatArrType_Type)) {
        *value = PyArrayScalar_VAL(bound, Float);
        return true;
    }
    double d;
    if (PyFloat_CheckExact(bound)) {
        d = PyFloat_AS_DOUBLE(bound);
        // The comparison macros, unlike the operators, raise no flag for a NaN.
        const double magnitude = fabs(d);
        const bool in_range = magnitude == 0.0 || isinf(d) ||
                              (isgreaterequal(magnitude, CLIP_F32_SMALLEST_NORMAL) &&
                               islessequal(magnitude, CLIP_F32_LARGEST));
        if (!in_range) HK_DECLINE(false);
        *value = (float)d;
        return true;
    }
    if (!PyLong_CheckExact(bound) || !hk_as_exact_double(bound, &d)) HK_DECLINE(false);
    *value = (float)d;
    return (double)*value == d;
}

// Bytes of the array an in-place clip copies out and clips back at a time,
// and the size of the stack buffer that holds the copy. Measured on the
// Apple M1 Pro from Python: 2 KB and 4 KB are level, 8 KB is 5% to 10%
// slower, and from 16 KB a million float64 elements take 1.2 ms or more
// against NumPy's 0.66 ms, the C library's copy of that size apparently
// leaving the cache. See docs/clip-in-place-design.md.
#define CLIP_IN_PLACE_RUN_BYTES 4096

void hk_clip_in_place(hk_kernel kernel, void *data, size_t n, double lo, double hi) {
    if (kernel == HK_CLIP_F32 && HK_CLIP_F32_ALIAS) {
        clip_f32((const float *)data, (float *)data, n, (float)lo, (float)hi);
        return;
    }
    if (kernel == HK_CLIP_F64 && HK_CLIP_F64_ALIAS) {
        clip_f64((const double *)data, (double *)data, n, lo, hi);
        return;
    }
    // Doubles, so that the buffer is aligned for either element type.
    double buffer[CLIP_IN_PLACE_RUN_BYTES / sizeof(double)];
    const size_t element = kernel == HK_CLIP_F32 ? sizeof(float) : sizeof(double);
    const size_t run = CLIP_IN_PLACE_RUN_BYTES / element;
    char *at = data;
    for (size_t done = 0; done < n; done += run) {
        const size_t count = n - done < run ? n - done : run;
        // The run is copied out, and the kernel clips the copy back over it:
        // each element is clipped once, from its own value, and the kernel
        // never sees overlapping buffers.
        memcpy(buffer, at, count * element);
        if (kernel == HK_CLIP_F32) clip_f32((const float *)buffer, (float *)at, count, (float)lo, (float)hi);
        else clip_f64(buffer, (double *)at, count, lo, hi);
        at += count * element;
    }
}

// Run a clip kernel on the whole of `x`, into a new array of its shape, or
// into `x` itself when `in_place` is true. The kernels leave the
// invalid-operation flag set on NaN data; NumPy's own loop ends by clearing
// the flags, and so does this, as the loop hook does.
static PyObject *run_clip(PyArrayObject *x, hk_kernel kernel, double lo, double hi, bool in_place) {
    PyObject *result;
    if (in_place) {
        result = Py_NewRef((PyObject *)x);
    } else {
        result = new_array_like_dtype(PyArray_NDIM(x), PyArray_DIMS(x), x, PyArray_TYPE(x));
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
    }
    const npy_intp n = PyArray_SIZE(x);
    void *out = PyArray_DATA((PyArrayObject *)result);
    {
        HK_BEGIN_NOGIL(n)
        if (in_place) hk_clip_in_place(kernel, out, (size_t)n, lo, hi);
        else if (kernel == HK_CLIP_F32) clip_f32(PyArray_DATA(x), out, (size_t)n, (float)lo, (float)hi);
        else clip_f64(PyArray_DATA(x), out, (size_t)n, lo, hi);
        feclearexcept(FE_ALL_EXCEPT);
        HK_END_NOGIL
    }
    hk_take(kernel);
    return result;
}

// ---- int64, on short arrays
//
// No kernel serves int64, and NumPy's clip loop for it is quick: what a
// short call costs is NumPy's call path, about 1.7 us at 32 elements, against
// a few nanoseconds for the loop. So the function and method hooks run a
// plain C loop of their own, up to CLIP_I64_MAX_N elements; above it NumPy's
// own loop, in vector code, is the better one and the call goes on to NumPy.
// Such a call was never counted, as no hook served an int64 clip, and it is
// still not counted.
//
// NumPy keeps the result int64 for a bound that is a Python int, a weak
// scalar under NEP 50, and for an np.int64. A Python int outside the range of
// int64 is NumPy's: it raises for some and accepts others. Any other bound,
// a Python float, a bool or a NumPy scalar of another type, is NumPy's too:
// most change the result's type.

// Most elements of an int64 array the binding's loop clips. Measured from
// Python on the Intel Core i5-14600KF, `np.clip(x, -100, 100)` was 16x
// faster than NumPy at 16 elements, 7.1x at 1,024 and 3.5x at 4,096, the
// largest size this limit was chosen among. The loop stays ahead further
// (2.0x at 16,384, 1.5x at 32,768, level from 262,144), but those sizes are
// not short arrays: they are left to NumPy, and the loop never needs to
// release the interpreter lock, which the binding does from HK_NOGIL_MIN_N.
#define CLIP_I64_MAX_N 4096

// out[i] = min(max(x[i], lo), hi) for the `n` elements at `x`, as NumPy's
// clip loop computes it for integers. Compiled for the kernels' level, where
// the compiler makes it a compare and a blend per four elements; for any
// x86-64 it would leave it a scalar loop, since SSE2 has no 64-bit compare.
static HK_TARGET_KERNEL_LEVEL void clip_i64_loop(const hk_any_i64 *restrict x, int64_t *restrict out, size_t n,
                                                 int64_t lo, int64_t hi) {
    for (size_t i = 0; i < n; i++) {
        const int64_t raised = x[i] < lo ? lo : x[i];
        out[i] = raised > hi ? hi : raised;
    }
}

// np.clip(x, lo, hi) or x.clip(lo, hi) on a contiguous int64 array: the
// caller has tested the array's type. Returns NULL with no exception set for
// a call that is NumPy's. The lock stays held: the array is short.
static HK_NOINLINE PyObject *try_clip_i64(PyArrayObject *x, PyObject *lo, PyObject *hi) {
    const npy_intp n = PyArray_SIZE(x);
    int64_t lo64, hi64;
    if (n > CLIP_I64_MAX_N || !hk_as_int64(lo, &lo64) || !hk_as_int64(hi, &hi64) || lo64 > hi64) HK_DECLINE(NULL);
    PyObject *result = new_array_like_dtype(PyArray_NDIM(x), PyArray_DIMS(x), x, NPY_INT64);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    clip_i64_loop(PyArray_DATA(x), PyArray_DATA((PyArrayObject *)result), (size_t)n, lo64, hi64);
    hk_take(HK_CLIP_I64);
    return result;
}

// Public array flag bits in NumPy's ndarraytypes.h occupy bits 0..14
// (up to NPY_ARRAY_ENSURENOCOPY = 0x4000). Internal flags such as
// NPY_ARRAY_WARN_ON_WRITE (1u << 31, set on np.broadcast_arrays views) start
// at bit 31 and work down. Declining in-place writes when any internal flag is
// set hands the call to NumPy so PyArray_FailUnlessWriteable emits (or raises
// under error filters) its DeprecationWarning and clears the flag.
#define HK_ARRAY_INTERNAL_FLAGS (~0x7FFFu)

// The bounds are compared with islessequal, which raises no flag for a NaN:
// a NaN bound fails the comparison, as does lo > hi, and both are NumPy's.
// The float32 bounds are compared after their conversion, as the loop sees
// them.
//
// An `out` that is the array itself is clipped in place (hk_clip_in_place):
// directly on x86-64 where the kernels are checked in place, and through a
// stack buffer on ARM64 (issue 7). NumPy then returns that same array. A
// read-only array is NumPy's, which raises, and so is an in-place int64 clip.
HK_NOINLINE PyObject *hk_try_clip(PyObject *array, PyObject *lo, PyObject *hi, PyObject *out) {
    if (!hk_is_plain_array(array)) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)array;
    const bool in_place = !hk_is_absent(out);
    if (in_place &&
        (out != array || !PyArray_ISWRITEABLE(x) ||
         ((unsigned int)PyArray_FLAGS(x) & HK_ARRAY_INTERNAL_FLAGS) != 0)) {
        HK_DECLINE(NULL);
    }
    // NumPy returns an empty array without calling the loop; the kernels are
    // never called with n = 0.
    if (PyArray_SIZE(x) < 1) HK_DECLINE(NULL);
    if (hk_is_flat(array, NPY_INT64)) return in_place ? NULL : try_clip_i64(x, lo, hi);
    if (hk_is_flat(array, NPY_FLOAT)) {
        if (hk_ftz_enabled()) HK_DECLINE(NULL);
        float lo32, hi32;
        if (!clip_bound_f32(lo, &lo32) || !clip_bound_f32(hi, &hi32) || !islessequal(lo32, hi32)) HK_DECLINE(NULL);
        return run_clip(x, HK_CLIP_F32, lo32, hi32, in_place);
    }
    if (hk_is_flat(array, NPY_DOUBLE)) {
        if (hk_ftz_enabled()) HK_DECLINE(NULL);
        double lo64, hi64;
        if (!clip_bound_f64(lo, &lo64) || !clip_bound_f64(hi, &hi64) || !islessequal(lo64, hi64)) HK_DECLINE(NULL);
        return run_clip(x, HK_CLIP_F64, lo64, hi64, in_place);
    }
    HK_DECLINE(NULL);
}

// np.clip(a, a_min, a_max) for a contiguous float32 or float64 array, or a
// short int64 one, with
// the bounds given by position, as `a_min=` and `a_max=`, or, where NumPy
// has them, as `min=` and `max=`; `out` absent, None, or for float32 and
// float64 the array itself; nothing else. A bound left out, None, or both
// spellings at once are NumPy's: it raises, or calls np.maximum or
// np.minimum instead.
static HK_NOINLINE PyObject *try_clip(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, A_MIN, A_MAX, OUT, MIN, MAX, PARAMETERS };
    // `min` and `max` can only be given by keyword.
    static const char *const names[PARAMETERS] = {"a", "a_min", "a_max", "out", "min", "max"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, OUT + 1, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL) HK_DECLINE(NULL);
    PyObject *lo = bound[A_MIN], *hi = bound[A_MAX];
    if (bound[MIN] != NULL || bound[MAX] != NULL) {
        if (!clip_takes_min_max || lo != NULL || hi != NULL) HK_DECLINE(NULL);
        lo = bound[MIN];
        hi = bound[MAX];
    }
    // A bound left out or None is the commonest call left to NumPy, and the
    // cheapest to recognise.
    if (hk_is_absent(lo) || hk_is_absent(hi)) HK_DECLINE(NULL);
    return hk_try_clip(bound[A], lo, hi, bound[OUT]);
}

// A call left to NumPy reaches `x.clip` and then the clip loop, whose hooks
// count it, so it is not counted here.
static PyObject *call_clip(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_clip(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    return functions[F_CLIP].original(callable, args, nargsf, kwnames);
}

// Find out whether this NumPy's np.clip takes `min` and `max`: they are
// keyword-only parameters of the Python function behind the function object,
// which NumPy keeps as its `_implementation`. If that cannot be read, the
// keywords are left to NumPy.
static bool clip_prepared = false;

static int prepare_clip(PyObject *object) {
    if (clip_prepared) return 0;
    bool takes = false;
    int status = 0;
    PyObject *implementation = PyObject_GetAttrString(object, "_implementation");
    if (implementation == NULL && PyErr_Occurred() && !hk_is_decline_error()) return -1;
    PyObject *defaults = implementation ? PyObject_GetAttrString(implementation, "__kwdefaults__") : NULL;
    if (defaults == NULL && PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    } else if (defaults != NULL && PyDict_Check(defaults)) {
        takes = PyDict_GetItemString(defaults, "min") != NULL &&
                PyDict_GetItemString(defaults, "max") != NULL;
    }
    Py_XDECREF(defaults);
    Py_XDECREF(implementation);
    if (status == 0) {
        PyErr_Clear();
        clip_takes_min_max = takes;
        clip_prepared = true;
    }
    return status;
}

// ------------------------------------------------------------------- where
//
// np.where has two operations behind one name. With the condition alone it
// gives the positions that are True, as np.nonzero does: the nonzero_from_bool
// kernel, and for a matrix the nonzero_2d_bool kernel, counted under
// nonzero. With `x` and `y` it selects, element by element, from `x` where
// the condition is True and from `y` where it is not: the where_f64 and
// where_f32 kernels, counted under where. NumPy accepts no keywords for either, and a call with
// keywords or another number of arguments is passed on without being
// counted.
//
// The selection is taken only when it needs no broadcasting and no type
// conversion: the condition and the arrays have one shape, and the arrays
// one element type. where_f64 only moves 64-bit elements, so it serves
// float64 and int64 alike, and a NaN keeps its payload; where_f32 serves
// float32. Which type NumPy gives the result follows NEP 50, a Python number
// being weak beside an array:
//
// - Beside a float64 array a Python float, a Python int or an np.float64
//   leaves it float64, so such a scalar is taken on either side, converted
//   as a float64 clip bound is (clip_bound_f64: an int only when a double
//   holds it exactly).
// - Beside an int64 array a Python int that fits int64, or an np.int64,
//   leaves it int64 (hk_as_int64). A Python int outside int64 makes NumPy
//   raise OverflowError; a float, a bool and the other NumPy scalars change
//   the result's type or are converted by NumPy's own rules. All are NumPy's.
// - Beside a float32 array a Python float is cast to float32, a Python int
//   converted to it, and an np.float32 kept (hk_as_float32: a float that
//   would overflow to an infinity, where NumPy warns, or underflow below the
//   smallest normal float32 is NumPy's, and an int only up to 2**24 in
//   magnitude, where every one is a float32 exactly). An np.float64 or any
//   NumPy integer makes the result float64, and a bool or an np.float16 is
//   converted by NumPy's rules; those are NumPy's.

// The scalar np.where spreads over one side, as the bits of one element of
// the result's type. The spreading copies the integer members, so that no
// bit pattern goes through a floating-point register.
typedef union {
    // The value for a float64 result.
    double f64;
    // The value for an int64 result, and the bits of `f64`.
    int64_t i64;
    // The value for a float32 result.
    float f32;
    // The bits of `f32`.
    int32_t i32;
} where_scalar;

// The buffer a scalar is spread over, at either element width.
typedef union {
    // For an 8-byte element: float64 or int64.
    int64_t i64[WHERE_BLOCK_BYTES / sizeof(int64_t)];
    // For a 4-byte element: float32.
    int32_t i32[WHERE_BLOCK_BYTES / sizeof(int32_t)];
} where_spread;

// Run the kernel of NumPy type `type_num` on n elements: where_f32 for
// float32, where_f64 for float64 and int64, which it moves as bit patterns.
// The pointers are the condition, the two sides and the output.
static inline void where_kernel(int type_num, const bool *c, const void *a, const void *b, void *out, size_t n) {
    if (type_num == NPY_FLOAT) hk_fn_where_f32(c, a, b, out, n);
    else hk_fn_where_f64(c, a, b, out, n);
}

// Run where_f64 or where_f32 (where_kernel) into a new array of the
// condition's shape and of NumPy type `type_num`, NPY_DOUBLE, NPY_INT64 or
// NPY_FLOAT. `a` and `b` are the data of the arrays selected from, of the
// condition's size; either may be NULL, and that side is then the scalar
// `*fill` at every position. The result is the binding's own buffer and
// cannot overlap an input, which the kernels require.
//
// The kernels read n elements from each side, so a scalar is spread over a
// buffer on the stack, WHERE_BLOCK_BYTES long, and the kernel runs block by
// block with that buffer as the scalar's side. A buffer of n elements would
// be written in full and read back from wherever it lies; at a million
// elements that made the call no faster than NumPy's. The blocks give up the
// x86-64 where_f64 kernel's stores past the caches, which it starts from
// millions of elements.
//
// The kernels take any non-zero byte of the condition as True, as NumPy does,
// so no pre-check of the mask is needed.
// Returns NULL with no exception set when allocation fails and the call goes
// to NumPy.
static HK_NOINLINE PyObject *run_where(PyArrayObject *condition, const void *a, const void *b,
                                       const where_scalar *fill, int type_num) {
    const npy_intp n = PyArray_SIZE(condition);
    PyObject *result = PyArray_SimpleNew(PyArray_NDIM(condition), PyArray_DIMS(condition), type_num);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    const bool *c = PyArray_DATA(condition);
    char *out = PyArray_DATA((PyArrayObject *)result);
    const npy_intp width = type_num == NPY_FLOAT ? (npy_intp)sizeof(float) : (npy_intp)sizeof(double);
    {
        // The kernel reads each input once and writes only the new array, which
        // no other thread can see yet.
        HK_BEGIN_NOGIL(n)
        if (a != NULL && b != NULL) {
            where_kernel(type_num, c, a, b, out, (size_t)n);
        } else {
            where_spread spread;
            const npy_intp block = WHERE_BLOCK_BYTES / width;
            const npy_intp filled = n < block ? n : block;
            if (width == (npy_intp)sizeof(float)) {
                for (npy_intp i = 0; i < filled; i++) spread.i32[i] = fill->i32;
            } else {
                for (npy_intp i = 0; i < filled; i++) spread.i64[i] = fill->i64;
            }
            const char *array = a != NULL ? a : b;
            for (npy_intp done = 0; done < n; done += block) {
                const size_t count = (size_t)(n - done < block ? n - done : block);
                const char *side = array + done * width;
                if (a != NULL) where_kernel(type_num, c + done, side, &spread, out + done * width, count);
                else where_kernel(type_num, c + done, &spread, side, out + done * width, count);
            }
        }
        HK_END_NOGIL
    }
    hk_take(type_num == NPY_FLOAT ? HK_WHERE_F32 : HK_WHERE_F64);
    return result;
}

// Convert the scalar `value` beside a contiguous array of NumPy type
// `type_num` to the element NumPy's result holds for it, when the result
// keeps the array's type (see above). Returns false, with no exception set,
// for a scalar or an array type that is NumPy's.
static bool where_scalar_for(PyObject *value, int type_num, where_scalar *fill) {
    switch (type_num) {
    case NPY_DOUBLE: return clip_bound_f64(value, &fill->f64);
    case NPY_INT64: return hk_as_int64(value, &fill->i64);
    case NPY_FLOAT: return hk_as_float32(value, &fill->f32);
    default: HK_DECLINE(false);
    }
}

// np.where(condition, x, y) for a contiguous boolean condition with at least
// one dimension and, of exactly its shape, two contiguous arrays of float64,
// int64 or float32, or one such array and a scalar that keeps the result of
// the array's type (see above), on either side. An empty condition is taken:
// the kernel writes nothing and the result is NumPy's empty array of that
// shape.
static HK_NOINLINE PyObject *try_where(PyObject *condition, PyObject *x, PyObject *y) {
    if (!hk_is_flat(condition, NPY_BOOL)) HK_DECLINE(NULL);
    PyArrayObject *c = (PyArrayObject *)condition;
    where_scalar fill = {.i64 = 0};
    if (hk_is_plain_array(x) && hk_is_plain_array(y)) {
        const int type_num = PyArray_TYPE((PyArrayObject *)x);
        if (type_num != NPY_DOUBLE && type_num != NPY_INT64 && type_num != NPY_FLOAT) HK_DECLINE(NULL);
        if (!hk_is_flat(x, type_num) || !hk_is_flat(y, type_num)) HK_DECLINE(NULL);
        if (!hk_same_shape(c, (PyArrayObject *)x) || !hk_same_shape(c, (PyArrayObject *)y)) HK_DECLINE(NULL);
        return run_where(c, PyArray_DATA((PyArrayObject *)x), PyArray_DATA((PyArrayObject *)y), &fill, type_num);
    }
    // One side an array, the other a scalar.
    const bool x_is_array = hk_is_plain_array(x);
    PyObject *array = x_is_array ? x : y;
    PyObject *scalar = x_is_array ? y : x;
    if (!hk_is_plain_array(array)) HK_DECLINE(NULL);
    const int type_num = PyArray_TYPE((PyArrayObject *)array);
    if (!hk_is_flat(array, type_num) || !hk_same_shape(c, (PyArrayObject *)array)) HK_DECLINE(NULL);
    if (!where_scalar_for(scalar, type_num, &fill)) HK_DECLINE(NULL);
    const void *data = PyArray_DATA((PyArrayObject *)array);
    return x_is_array ? run_where(c, data, NULL, &fill, type_num) : run_where(c, NULL, data, &fill, type_num);
}

// np.where(condition, x, y), and np.where(condition) with nothing but a
// contiguous boolean array of one dimension or two: the positions that are
// True, as np.nonzero gives them. np.where calls NumPy's C code for nonzero directly,
// so the method hook does not see that call.
static PyObject *call_where(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (kwnames == NULL && nargs == 3) {
        PyObject *result = try_where(args[0], args[1], args[2]);
        if (result != NULL) return result;
        hk_pass(HK_OP_WHERE);
    } else if (kwnames == NULL && nargs == 1) {
        PyObject *result = hk_try_nonzero(args[0]);
        if (result != NULL) return result;
        hk_pass(HK_OP_NONZERO);
    }
    return functions[F_WHERE].original(callable, args, nargsf, kwnames);
}

// --------------------------------------------------------------------- any

// np.any(m, axis=1) and np.any(m, axis=0) for a two-dimensional boolean
// array: the array and the axis, the Python int 1 or -1 for the rows, 0 or
// -2 for the columns, by position or the axis as `axis=`, and nothing else.
// For a plain ndarray np.any calls np.logical_or.reduce itself and never
// reaches the method, so it needs this hook as well; the work is the method
// hook's (hk_try_any_rows, hk_try_any_cols). The parameters are a, axis,
// out, keepdims and, by keyword only, where.
static HK_NOINLINE PyObject *try_any(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    const Py_ssize_t keywords = kwnames == NULL ? 0 : PyTuple_GET_SIZE(kwnames);
    if (nargs < 1 || nargs + keywords != 2) HK_DECLINE(NULL);
    if (keywords == 1 && !hk_text_is(PyTuple_GET_ITEM(kwnames, 0), "axis")) HK_DECLINE(NULL);
    // A keyword's value follows the positional arguments, so either way the
    // axis is args[1].
    if (hk_is_last_axis(args[1])) return hk_try_any_rows(args[0]);
    if (hk_is_first_axis(args[1])) return hk_try_any_cols(args[0]);
    HK_DECLINE(NULL);
}

// `np.any(m)` with the array alone is one of the commonest NumPy calls and
// has no kernel: it goes on at the first test, uncounted, as does any call
// whose first argument is not a plain boolean array of two dimensions. A call
// on such an array with more arguments that is not taken is counted.
static PyObject *call_any(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if ((nargs > 1 || kwnames != NULL) && nargs >= 1 && hk_is_bool_matrix(args[0])) {
        PyObject *result = try_any(args, nargs, kwnames);
        if (result != NULL) return result;
        hk_pass(HK_OP_ANY);
    }
    return functions[F_ANY].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------------------------- round

// np.round(a, decimals, out) and np.around, which in NumPy 2 is a second
// function object with the same parameters and the same body: a contiguous
// float64 array, zero-dimensional included, or an np.float64 (not a subclass,
// not a Python float), `decimals` absent or a Python int from 0 to 15, `out`
// absent or None, by position or by keyword. The work is the method hook's
// (hk_try_round, hk_try_round_number).
static HK_NOINLINE PyObject *try_round_function(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, DECIMALS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "decimals", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || !hk_is_absent(bound[OUT])) HK_DECLINE(NULL);
    if (Py_IS_TYPE(bound[A], &PyDoubleArrType_Type)) {
        return hk_try_round_number(PyArrayScalar_VAL(bound[A], Double), bound[DECIMALS]);
    }
    if (!hk_is_flat_or_0d(bound[A], NPY_DOUBLE)) HK_DECLINE(NULL);
    return hk_try_round(bound[A], bound[DECIMALS]);
}

// A call left to NumPy calls the array's `round` method, whose hook counts
// it, so it is not counted here.
static PyObject *call_round_with(HK_VECTORCALL_PARAMETERS, int function) {
    PyObject *result = try_round_function(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    return functions[function].original(callable, args, nargsf, kwnames);
}

static PyObject *call_round(HK_VECTORCALL_PARAMETERS) {
    return call_round_with(callable, args, nargsf, kwnames, F_ROUND);
}

static PyObject *call_around(HK_VECTORCALL_PARAMETERS) {
    return call_round_with(callable, args, nargsf, kwnames, F_AROUND);
}

// ------------------------------------------------------------------ median
//
// np.median is a Python function: it partitions a copy of the array around
// its middle with np.partition, and takes np.mean of the middle element, or
// of the two middle elements for an even count. On the short arrays it is
// called on that is nearly all of the call: about 4.8 us at 32 elements, for
// a selection of a few dozen nanoseconds. So the function hook answers
// np.median(x) on a short float64 array with a loop of the binding's own:
// copy, sort, take the middle. No kernel serves it.
//
// NumPy's mean of the middle elements is their sum, from np.add.reduce,
// divided by their count. For one element that is the element; for two it
// is a + b, then / 2. The loop computes the same, so the result is the same
// bits, with three exceptions, each sent to NumPy:
//
// - A NaN anywhere: NumPy's answer and its handling of it are its own.
// - A flag NumPy would report from the sum or the division: a sum that
//   overflows (NumPy warns), infinities of both signs (invalid, NumPy warns),
//   or a division that underflows (NumPy is silent by default, and raises
//   under np.errstate(under='raise')). Each is recognised from the numbers
//   (median_raises) rather than from the status flags: the compiler may move
//   inline arithmetic across a read of MXCSR, where it does not move a call
//   that writes memory, which is how np.round's loop is fenced.
// - A zero median when the array holds a negative zero. Which zeros end up
//   in the middle depends on where NumPy's partition leaves equal elements,
//   and np.add.reduce of a single -0.0 gives +0.0 in NumPy 2.5; neither is
//   worth reproducing.
//
// Infinities of one sign are numbers here: their sum raises no flag.
//
// Up to MEDIAN_F64_SORT_MAX_N elements the middle elements are found by
// sorting a copy on the stack. Above it they are selected, exactly, by their
// bits: see median_select and docs/median-large-design.md.

// Most elements of a float64 array whose median is found by sorting a copy,
// and the length of the buffer on the stack they are copied to: 384 bytes.
// The sort takes time in the square of the count, and branches on every
// comparison; the selection takes about 0.8 us however short the array, for
// its counters. Measured from Python on the Apple M1 Pro on normally
// distributed values, each call on another array, the call took 0.43 us by
// the sort at 32 elements, 0.69 at 48, 0.87 at 56 and 1.02 at 64, and 0.79 by
// the selection at 48 and 0.84 at 64. On one array called over and over the
// branch predictor learns the sort's comparisons, and it had taken 0.46 us at
// 64 (docs/median-large-design.md). (When the sort served up to 128
// elements, on the Intel Core i5-14600KF np.median(x) was 47x faster than
// NumPy at 16 elements and 13x at 64.)
#define MEDIAN_F64_SORT_MAX_N 48

// Most elements of a float64 array whose median the binding takes: the
// selection's counters are 32 bits wide. A larger array is NumPy's.
#define MEDIAN_F64_MAX_N ((npy_intp)UINT32_MAX)

// The selection orders doubles by a key: their bits, with every bit flipped
// for a negative number and only the sign bit set for a positive one. As
// unsigned integers the keys are in the order of the numbers, -inf lowest
// and +inf highest, with -0.0 just below +0.0. A signed compare of 64-bit
// lanes is one instruction on both architectures and an unsigned one is not
// on x86-64, so the range of a buffer of keys is found on the keys with the
// top bit flipped, whose order as signed integers is the same.
#define MEDIAN_KEY_TOP ((uint64_t)1 << 63)

// Width of a digit of the selection, in bits: each pass counts the elements
// by the next MEDIAN_DIGIT_BITS bits of their keys below the bits all of
// them share. Measured on the Apple M1 Pro from 10,000 to 1,048,576
// elements, eleven bits were as fast as twelve or better on most data, and
// sixteen, whose counters leave the first-level cache, slower on most.
#define MEDIAN_DIGIT_BITS 11
#define MEDIAN_DIGITS ((size_t)1 << MEDIAN_DIGIT_BITS)
// Sets of counters a count over many elements uses, element i of a block of
// MEDIAN_BLOCK going to set i. Most of the elements of real data fall in a
// few digits, and of data in order in one digit at a time; with a single
// set each increment would wait for the one before it to the same counter.
// Eight sets of 2,048 counters are 64 KB, half the first-level data cache of
// the M1 Pro's performance cores. They are added together afterwards.
#define MEDIAN_WAYS 8
// Fewest elements counted into MEDIAN_WAYS sets; fewer go into one, where
// clearing 64 KB would cost more than the sets save. At 10,000 elements in
// ascending order eight sets took 7 us where one took 21.
#define MEDIAN_WAYS_MIN_N 4096
// Elements the loops over a set read at a time, as vectors: the keys and
// digits of a block are computed in vectors, and the block is then counted,
// or tested and gathered, one element at a time.
#define MEDIAN_BLOCK 8
// A digit is dense when it holds more than one element in
// 2^MEDIAN_DENSE_SHIFT of the set it is gathered from. A dense digit is
// gathered without a branch on each element, which would be mispredicted
// often; a sparse one by testing each block first and looking at its
// elements only when one of them is in the digit. A sixty-fourth was the
// best of a sixteenth, a thirty-second and a sixty-fourth on an
// astronomical image, whose middle digit holds about 4% of its pixels.
#define MEDIAN_DENSE_SHIFT 6
// Most candidates that are sorted by insertion rather than counted again.
#define MEDIAN_SORT_CANDIDATES 64

// The loops read vectors of the compiler's vector types: 16 bytes on ARM64,
// NEON's width, and 32 on x86-64, AVX2's, where the functions that use them
// are compiled for the kernels' instruction level (HK_TARGET_KERNEL_LEVEL).
#if defined(__aarch64__)
#define MEDIAN_VECTOR_BYTES 16
#else
#define MEDIAN_VECTOR_BYTES 32
#endif
typedef int64_t median_i64xv __attribute__((vector_size(MEDIAN_VECTOR_BYTES)));
typedef uint64_t median_u64xv __attribute__((vector_size(MEDIAN_VECTOR_BYTES)));
// Elements of one vector.
#define MEDIAN_LANES (MEDIAN_VECTOR_BYTES / sizeof(uint64_t))
// Vectors of running minima and maxima the range scans keep, so that the
// scan is bound by its loads rather than by the latency of one chain.
#define MEDIAN_SCAN_VECTORS 4
#define MEDIAN_SCAN_STEP (MEDIAN_SCAN_VECTORS * MEDIAN_LANES)

// The unsigned key of the double whose bits are `bits`.
static inline uint64_t median_key(uint64_t bits) {
    return bits ^ ((uint64_t)((int64_t)bits >> 63) | MEDIAN_KEY_TOP);
}

// The unsigned keys of the doubles whose bits are the lanes of `bits`.
static inline HK_TARGET_KERNEL_LEVEL median_u64xv median_vector_key(median_u64xv bits) {
    return bits ^ ((median_u64xv)((median_i64xv)bits >> 63) | MEDIAN_KEY_TOP);
}

// The double whose unsigned key is `key`.
static inline double median_value(uint64_t key) {
    const uint64_t bits = key & MEDIAN_KEY_TOP ? key ^ MEDIAN_KEY_TOP : ~key;
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

// The smallest and largest key of a set of elements, unsigned.
typedef struct {
    // The smallest key.
    uint64_t low;
    // The largest key.
    uint64_t high;
} median_range;

// The signed keys of the doubles whose bits are the lanes of `bits`: all but
// the sign bit flipped for a negative number. In the order of the numbers as
// signed integers, the NaNs outside the infinities.
static inline HK_TARGET_KERNEL_LEVEL median_i64xv median_signed_keys(median_i64xv bits) {
    return bits ^ ((bits >> 63) & (int64_t)~MEDIAN_KEY_TOP);
}

// The signed keys of +inf and -inf. A signed key above the first or below the
// second is a NaN's.
#define MEDIAN_SIGNED_KEY_PLUS_INF ((int64_t)0x7ff0000000000000)
#define MEDIAN_SIGNED_KEY_MINUS_INF ((int64_t)0x800fffffffffffffULL)

// The smallest and largest key of the `n` doubles, n >= 1, whose bits are at
// `x`, into `range`, and into `in_order` whether they are in order, either
// no element below the one before it or none above it, in the order of the
// keys, and into `ascending` whether no element is below the one before it;
// false, with none set, when one of them is a NaN. Integer operations only,
// so no floating-point flag is raised, by a signalling NaN either.
//
// Each step of MEDIAN_SCAN_STEP elements also compares every element with
// the one before it, until a fall and a rise have both been seen; on data in
// no order that is within the first step, and the rest of the scan is the
// minimum and maximum alone. The last step ends at n and overlaps the one
// before it, which none of this minds.
static HK_TARGET_KERNEL_LEVEL bool median_scan(const hk_any_u64 *x, size_t n, median_range *range, bool *in_order,
                                               bool *ascending) {
    int64_t first;
    memcpy(&first, x, sizeof first);
    first ^= (first >> 63) & (int64_t)~MEDIAN_KEY_TOP;
    int64_t lo = first, hi = first;
    bool falls = false, rises = false;
    if (n > MEDIAN_SCAN_STEP) {
        median_i64xv low[MEDIAN_SCAN_VECTORS], high[MEDIAN_SCAN_VECTORS];
        median_i64xv fell = {0}, rose = {0};
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) low[k] = high[k] = (median_i64xv){0} + first;
        // Steps start at 1, so that every element from the second on is
        // compared with the one before it.
        for (size_t i = 1;; i += MEDIAN_SCAN_STEP) {
            if (i > n - MEDIAN_SCAN_STEP) i = n - MEDIAN_SCAN_STEP;
            const bool ordering = !(falls && rises);
            for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
                median_i64xv v;
                memcpy(&v, x + i + k * MEDIAN_LANES, sizeof v);
                v = median_signed_keys(v);
                if (ordering) {
                    median_i64xv before;
                    memcpy(&before, x + i + k * MEDIAN_LANES - 1, sizeof before);
                    before = median_signed_keys(before);
                    fell |= (median_i64xv)(v < before);
                    rose |= (median_i64xv)(v > before);
                }
                const median_i64xv below = (median_i64xv)(v < low[k]), above = (median_i64xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (ordering) {
                for (size_t j = 0; j < MEDIAN_LANES; j++) {
                    falls |= fell[j] != 0;
                    rises |= rose[j] != 0;
                }
            }
            if (i == n - MEDIAN_SCAN_STEP) break;
        }
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < MEDIAN_LANES; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        int64_t before = first;
        for (size_t i = 1; i < n; i++) {
            int64_t v;
            memcpy(&v, x + i, sizeof v);
            v ^= (v >> 63) & (int64_t)~MEDIAN_KEY_TOP;
            falls |= v < before;
            rises |= v > before;
            before = v;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    if (lo < MEDIAN_SIGNED_KEY_MINUS_INF || hi > MEDIAN_SIGNED_KEY_PLUS_INF) HK_DECLINE(false);
    // The unsigned form: the signed one with its top bit flipped.
    range->low = (uint64_t)lo ^ MEDIAN_KEY_TOP;
    range->high = (uint64_t)hi ^ MEDIAN_KEY_TOP;
    *in_order = !falls || !rises;
    *ascending = !falls;
    return true;
}

// The smallest and largest of the `n` unsigned keys at `x`, n >= 1, into
// `range`, by signed compares of the keys with their top bit flipped. The
// last step ends at n and overlaps the one before it, which a minimum and a
// maximum do not mind.
static HK_TARGET_KERNEL_LEVEL void median_key_range(const uint64_t *x, size_t n, median_range *range) {
    const int64_t flip = (int64_t)MEDIAN_KEY_TOP;
    int64_t lo = (int64_t)x[0] ^ flip, hi = lo;
    if (n >= MEDIAN_SCAN_STEP) {
        median_i64xv low[MEDIAN_SCAN_VECTORS], high[MEDIAN_SCAN_VECTORS];
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) low[k] = high[k] = (median_i64xv){0} + lo;
        for (size_t i = 0;; i += MEDIAN_SCAN_STEP) {
            if (i > n - MEDIAN_SCAN_STEP) i = n - MEDIAN_SCAN_STEP;
            for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
                median_i64xv v;
                memcpy(&v, x + i + k * MEDIAN_LANES, sizeof v);
                v ^= flip;
                const median_i64xv below = (median_i64xv)(v < low[k]), above = (median_i64xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (i == n - MEDIAN_SCAN_STEP) break;
        }
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < MEDIAN_LANES; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        for (size_t i = 1; i < n; i++) {
            const int64_t v = (int64_t)x[i] ^ flip;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    range->low = (uint64_t)(lo ^ flip);
    range->high = (uint64_t)(hi ^ flip);
}

// The elements one pass of the selection reads: the array itself, whose
// elements are bits to be turned into keys, or the binding's buffer of the
// candidates, which holds keys.
typedef struct {
    // The elements. The array's need not be aligned, so they are read with
    // memcpy, which the compiler turns into plain loads.
    const hk_any_u64 *elements;
    // How many.
    size_t count;
    // Whether they are the array's bits rather than keys.
    bool raw;
} median_source;

// Key `i` of `source`.
static inline uint64_t median_source_key(median_source source, size_t i) {
    uint64_t value;
    memcpy(&value, source.elements + i, sizeof value);
    return source.raw ? median_key(value) : value;
}

// The keys of the MEDIAN_LANES elements of `source` from `i`.
static inline HK_TARGET_KERNEL_LEVEL median_u64xv median_source_keys(median_source source, size_t i) {
    median_u64xv value;
    memcpy(&value, source.elements + i, sizeof value);
    return source.raw ? median_vector_key(value) : value;
}

// The digit of `key`: its MEDIAN_DIGIT_BITS bits from bit `shift` up.
static inline size_t median_digit(uint64_t key, unsigned shift) {
    return (size_t)(key >> shift) & (MEDIAN_DIGITS - 1);
}

// Count the elements of `source` by their digit at `shift` into the first
// MEDIAN_DIGITS of `counts`, which holds MEDIAN_WAYS * MEDIAN_DIGITS: in
// MEDIAN_WAYS sets added together afterwards when there are at least
// MEDIAN_WAYS_MIN_N elements, else in one. Every element is counted once,
// whatever its value, so the counts add up to source.count.
static HK_TARGET_KERNEL_LEVEL void median_count(median_source source, unsigned shift, uint32_t *counts) {
    const size_t n = source.count;
    const bool ways = n >= MEDIAN_WAYS_MIN_N;
    memset(counts, 0, (ways ? MEDIAN_WAYS : 1) * MEDIAN_DIGITS * sizeof counts[0]);
    size_t i = 0;
    for (; i + MEDIAN_BLOCK <= n; i += MEDIAN_BLOCK) {
        uint64_t digits[MEDIAN_BLOCK];
        for (size_t k = 0; k < MEDIAN_BLOCK; k += MEDIAN_LANES) {
            const median_u64xv digit = (median_source_keys(source, i + k) >> shift) & (MEDIAN_DIGITS - 1);
            memcpy(digits + k, &digit, sizeof digit);
        }
        if (ways) {
            for (size_t k = 0; k < MEDIAN_BLOCK; k++) counts[k * MEDIAN_DIGITS + digits[k]]++;
        } else {
            for (size_t k = 0; k < MEDIAN_BLOCK; k++) counts[digits[k]]++;
        }
    }
    for (; i < n; i++) counts[median_digit(median_source_key(source, i), shift)]++;
    if (!ways) return;
    for (size_t w = 1; w < MEDIAN_WAYS; w++) {
        for (size_t d = 0; d < MEDIAN_DIGITS; d++) counts[d] += counts[w * MEDIAN_DIGITS + d];
    }
}

// The largest key of `source` whose digit at `shift` is `low_digit` and the
// smallest whose digit is `high_digit`, into keys[0] and keys[1]: the two
// middle elements when they lie in different digits. False when either
// digit holds no element, which happens only when the array changed while it
// was read.
static HK_TARGET_KERNEL_LEVEL bool median_edges(median_source source, unsigned shift, size_t low_digit,
                                                size_t high_digit, uint64_t keys[2]) {
    uint64_t largest = 0, smallest = UINT64_MAX;
    bool low_seen = false, high_seen = false;
    for (size_t i = 0; i < source.count; i++) {
        const uint64_t key = median_source_key(source, i);
        const size_t digit = median_digit(key, shift);
        if (digit == low_digit) {
            low_seen = true;
            largest = key > largest ? key : largest;
        } else if (digit == high_digit) {
            high_seen = true;
            smallest = key < smallest ? key : smallest;
        }
    }
    keys[0] = largest;
    keys[1] = smallest;
    return low_seen && high_seen;
}

// Copy the keys of the elements of `source` whose digit at `shift` is
// `digit`, of which the count said there are `capacity`, to `out`, which
// holds capacity + MEDIAN_BLOCK. `out` may be `source.elements` itself: no
// key is written before the element at its place has been read. Returns how
// many there were, or capacity + 1 when there were more, which happens only
// when the array changed while it was read; nothing is then written past
// out[capacity + MEDIAN_BLOCK - 1].
//
// A dense digit (see MEDIAN_DENSE_SHIFT) is gathered without a branch: each
// key is stored at the next free place, which advances only when it is in
// the digit, and the count is checked once a block, so a block may store up
// to MEDIAN_BLOCK - 1 keys past the capacity before the check. A sparse one
// is gathered by testing a block's digits in vectors first.
static HK_TARGET_KERNEL_LEVEL size_t median_gather(median_source source, unsigned shift, size_t digit, uint64_t *out,
                                                   size_t capacity) {
    const size_t n = source.count;
    const bool dense = capacity > n >> MEDIAN_DENSE_SHIFT;
    size_t kept = 0, i = 0;
    for (; i + MEDIAN_BLOCK <= n; i += MEDIAN_BLOCK) {
        if (dense) {
            for (size_t k = 0; k < MEDIAN_BLOCK; k++) {
                const uint64_t key = median_source_key(source, i + k);
                out[kept] = key;
                kept += median_digit(key, shift) == digit;
            }
            if (kept > capacity) return capacity + 1;
            continue;
        }
        median_u64xv hits = {0};
        for (size_t k = 0; k < MEDIAN_BLOCK; k += MEDIAN_LANES) {
            hits |= (median_u64xv)(((median_source_keys(source, i + k) >> shift) & (MEDIAN_DIGITS - 1)) == digit);
        }
        uint64_t any = 0;
        for (size_t j = 0; j < MEDIAN_LANES; j++) any |= hits[j];
        if (!any) continue;
        for (size_t k = 0; k < MEDIAN_BLOCK; k++) {
            const uint64_t key = median_source_key(source, i + k);
            if (median_digit(key, shift) != digit) continue;
            if (kept == capacity) return capacity + 1;
            out[kept++] = key;
        }
    }
    for (; i < n; i++) {
        const uint64_t key = median_source_key(source, i);
        if (median_digit(key, shift) != digit) continue;
        if (kept == capacity) return capacity + 1;
        out[kept++] = key;
    }
    return kept;
}

// Sort the `n` keys at `v` into ascending order by insertion.
static void median_sort_keys(uint64_t *v, size_t n) {
    for (size_t i = 1; i < n; i++) {
        const uint64_t value = v[i];
        size_t j = i;
        for (; j > 0 && v[j - 1] > value; j--) v[j] = v[j - 1];
        v[j] = value;
    }
}

// What a selection found.
typedef enum {
    // The two middle keys.
    MEDIAN_SELECTED,
    // A NaN: the call is NumPy's.
    MEDIAN_HAS_NAN,
    // No memory for the counters or the candidates: the call is NumPy's.
    MEDIAN_NO_MEMORY,
    // The array changed while it was read: the call is NumPy's.
    MEDIAN_CHANGED,
} median_outcome;

// Find the keys of the elements of rank `ranks[0]` and `ranks[1]`, counted
// from 0 in ascending order, among the elements of `source`, whose keys lie
// in `range`, into `keys`: the radix selection of median_select below, after
// its first read. A source that is not the array is a buffer of keys the
// caller owns, which the selection may reorder and overwrite; the array is
// only read.
static median_outcome median_select_set(median_source source, median_range range, size_t ranks[2],
                                        uint64_t keys[2]) {
    uint32_t *counts = malloc(MEDIAN_WAYS * MEDIAN_DIGITS * sizeof(uint32_t));
    if (counts == NULL) return MEDIAN_NO_MEMORY;
    // The buffer the candidates are gathered to: the caller's own, or one
    // allocated here on the first gather from the array.
    uint64_t *owned = NULL;
    uint64_t *candidates = source.raw ? NULL : (uint64_t *)source.elements;
    median_outcome outcome = MEDIAN_SELECTED;
    for (;;) {
        if (range.low == range.high) {
            keys[0] = keys[1] = range.low;
            break;
        }
        if (!source.raw && source.count <= MEDIAN_SORT_CANDIDATES) {
            median_sort_keys(candidates, source.count);
            keys[0] = candidates[ranks[0]];
            keys[1] = candidates[ranks[1]];
            break;
        }
        // The bits from `varying` up are the same in every key. The digit is
        // the MEDIAN_DIGIT_BITS bits just below them, or the lowest bits.
        const unsigned varying = 64 - (unsigned)__builtin_clzll(range.low ^ range.high);
        const unsigned shift = varying > MEDIAN_DIGIT_BITS ? varying - MEDIAN_DIGIT_BITS : 0;
        median_count(source, shift, counts);
        // The digits that hold the two ranks, and the elements below the first.
        // The counts add up to more than either rank, so the walks end inside
        // the counters.
        size_t low_digit = 0, below = 0;
        while (below + counts[low_digit] <= ranks[0]) below += counts[low_digit++];
        size_t high_digit = low_digit, below_high = below;
        while (below_high + counts[high_digit] <= ranks[1]) below_high += counts[high_digit++];
        if (high_digit != low_digit) {
            if (!median_edges(source, shift, low_digit, high_digit, keys)) outcome = MEDIAN_CHANGED;
            break;
        }
        const size_t kept = counts[low_digit];
        if (source.raw) {
            // Later rounds gather in place, from fewer elements.
            owned = candidates = malloc((kept + MEDIAN_BLOCK) * sizeof candidates[0]);
            if (candidates == NULL) {
                outcome = MEDIAN_NO_MEMORY;
                break;
            }
        }
        if (median_gather(source, shift, low_digit, candidates, kept) != kept) {
            outcome = MEDIAN_CHANGED;
            break;
        }
        source = (median_source){candidates, kept, false};
        median_key_range(candidates, kept, &range);
        ranks[0] -= below;
        ranks[1] -= below;
    }
    free(owned);
    free(counts);
    return outcome;
}

// The keys of +inf and -inf: a key above the first or below the second is a
// NaN's.
#define MEDIAN_KEY_PLUS_INF ((uint64_t)0xfff0000000000000ULL)
#define MEDIAN_KEY_MINUS_INF ((uint64_t)0x000fffffffffffffULL)

// Fewest elements for which median_select first looks whether the array is
// in order at the scale of a sample (median_sample_ordered), and if it is,
// selects from a band of values around the middle (median_select_band). Data
// nearly in order is where NumPy's partition is quick and the radix selection
// is not: on sorted normal values plus normal(0, 0.01) the radix selection was
// 0.75x NumPy at 8,192 elements and 0.74x at 1,048,576. On data exactly in
// order the band was quicker than the scan's test of order from 2,048
// elements (by 6% there) and no quicker at 1,024. See docs/median-large-design.md, "Data nearly in order".
#define MEDIAN_BAND_MIN_N 2048
// Elements of the sample, taken at the middle of each of as many equal steps
// through the array.
#define MEDIAN_SAMPLE 64
// Most steps between consecutive elements of the sample that may go against
// the sample's main direction for the array to count as in order: one in
// eight. Values in no order have about half, as do a random walk and a smooth
// curve that rises and falls.
#define MEDIAN_SAMPLE_DISORDER (MEDIAN_SAMPLE / 8)
// Elements of the sorted sample beyond its two middle ones, on each side,
// whose keys bound the band: with two, the band is about five steps of the
// sample wide, and the middle ranks are two and a half steps inside each
// bound. With one, a sample holding two elements moved far from their place
// missed on some arrays in order but for 1% of their elements swapped.
#define MEDIAN_BAND_MARGIN 2
// The band's buffer holds as many keys as a quarter of the array's elements:
// more than three times the five steps of the sample, 5/64. A band that
// overflows it, as one of many equal values does, sends the call on to the
// radix selection.
#define MEDIAN_BAND_SHARE_SHIFT 2

// Whether the `n` doubles whose bits are at `x`, n >= MEDIAN_BAND_MIN_N, are
// in order at the scale of MEDIAN_SAMPLE elements taken at even steps: at
// most MEDIAN_SAMPLE_DISORDER steps between consecutive ones against the main
// direction, either way. When they are, the sample's keys, sorted ascending,
// are left in `sample`. A NaN in the sample is a key like any other here; the
// band's read finds every NaN.
static bool median_sample_ordered(const hk_any_u64 *x, size_t n, uint64_t sample[MEDIAN_SAMPLE]) {
    size_t falls = 0, rises = 0;
    for (size_t j = 0; j < MEDIAN_SAMPLE; j++) {
        // The middle of step j: n < 2^32, so the product does not overflow.
        uint64_t bits;
        memcpy(&bits, x + (2 * j + 1) * n / (2 * MEDIAN_SAMPLE), sizeof bits);
        sample[j] = median_key(bits);
        if (j > 0) {
            falls += sample[j] < sample[j - 1];
            rises += sample[j] > sample[j - 1];
        }
    }
    if ((falls < rises ? falls : rises) > MEDIAN_SAMPLE_DISORDER) HK_DECLINE(false);
    // Reversed first when it mostly falls, so that the insertion sort meets a
    // sample nearly in order either way.
    if (falls > rises) {
        for (size_t j = 0; j < MEDIAN_SAMPLE / 2; j++) {
            const uint64_t swap = sample[j];
            sample[j] = sample[MEDIAN_SAMPLE - 1 - j];
            sample[MEDIAN_SAMPLE - 1 - j] = swap;
        }
    }
    median_sort_keys(sample, MEDIAN_SAMPLE);
    return true;
}

// One read of the `n` doubles whose bits are at `x`, n >= MEDIAN_BLOCK: count
// the elements whose key is below `low` into `below`, and copy the keys from
// `low` to `high`, inclusive, to `out`, which holds capacity + MEDIAN_BLOCK,
// returning how many there were, or capacity + 1 when there were more. False
// when one of the elements is a NaN. Integer operations only, so no
// floating-point flag is raised, by a signalling NaN either.
//
// Each block's keys are computed and tested in vectors, and a block is looked
// at one element at a time only when one of its keys is in the band, as the
// sparse gather does: on data nearly in order the band's elements are in a
// few runs of blocks. Within such a block each key is stored at the next free
// place, which advances only when it is in the band, and the count is checked
// once a block, so a block may store up to MEDIAN_BLOCK - 1 keys past the
// capacity before the check; the copying stops there. A thread writing the
// array meanwhile can make the counts meaningless, but no write leaves `out`.
static HK_TARGET_KERNEL_LEVEL bool median_band(const hk_any_u64 *x, size_t n, uint64_t low, uint64_t high,
                                               uint64_t *out, size_t capacity, size_t *below, size_t *kept) {
    // A key k is in the band when k - low, unsigned, is at most the width,
    // and a NaN's when k - MEDIAN_KEY_MINUS_INF is above the numbers' width:
    // one subtraction and one compare each.
    const median_u64xv low_v = (median_u64xv){0} + low, width_v = (median_u64xv){0} + (high - low);
    const median_u64xv numbers_v = (median_u64xv){0} + MEDIAN_KEY_MINUS_INF;
    const median_u64xv numbers_width_v = (median_u64xv){0} + (MEDIAN_KEY_PLUS_INF - MEDIAN_KEY_MINUS_INF);
    median_u64xv nan = {0};
    // Each lane counts down by one for each key below `low`: a true compare is
    // all ones.
    median_u64xv under = {0};
    size_t taken = 0;
    bool copying = true;
    size_t i = 0;
    for (; i + MEDIAN_BLOCK <= n; i += MEDIAN_BLOCK) {
        median_u64xv hits = {0};
        for (size_t k = 0; k < MEDIAN_BLOCK; k += MEDIAN_LANES) {
            median_u64xv v;
            memcpy(&v, x + i + k, sizeof v);
            v = median_vector_key(v);
            nan |= (median_u64xv)(v - numbers_v > numbers_width_v);
            under += (median_u64xv)(v < low_v);
            hits |= (median_u64xv)(v - low_v <= width_v);
        }
        uint64_t any = 0;
        for (size_t j = 0; j < MEDIAN_LANES; j++) any |= hits[j];
        if (!any || !copying) continue;
        for (size_t k = 0; k < MEDIAN_BLOCK; k++) {
            uint64_t bits;
            memcpy(&bits, x + i + k, sizeof bits);
            const uint64_t key = median_key(bits);
            out[taken] = key;
            taken += key - low <= high - low;
        }
        if (taken > capacity) copying = false;
    }
    uint64_t nans = 0, count = 0;
    for (size_t j = 0; j < MEDIAN_LANES; j++) {
        nans |= nan[j];
        count -= under[j];
    }
    for (; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, x + i, sizeof bits);
        const uint64_t key = median_key(bits);
        nans |= key - MEDIAN_KEY_MINUS_INF > MEDIAN_KEY_PLUS_INF - MEDIAN_KEY_MINUS_INF;
        count += key < low;
        if (copying && key - low <= high - low) {
            if (taken == capacity) {
                copying = false;
                continue;
            }
            out[taken++] = key;
        }
    }
    if (nans) HK_DECLINE(false);
    *below = (size_t)count;
    *kept = copying ? taken : capacity + 1;
    return true;
}

// What median_select_band did.
typedef enum {
    // It found the keys, or an outcome that ends the call (a NaN, no memory,
    // or an array that changed): median_select returns its outcome.
    MEDIAN_BAND_DONE,
    // The ranks were outside the band, or the band overflowed its buffer:
    // median_select goes on to the radix selection.
    MEDIAN_BAND_MISSED,
} median_band_result;

// Select the two middle ranks of the `n` doubles whose bits are at `x` from a
// band of values, given the sorted keys of an ordered sample: the keys from
// the one MEDIAN_BAND_MARGIN below the sample's lower middle to the one as
// far above its upper middle. One read counts the elements below the band
// and copies the band (median_band); when both ranks fall in it, they are
// selected among its keys by median_select_set, with the elements below
// taken off. Exact whatever the sample: the counts say whether the ranks are
// in the band, and only then is it used. Into `outcome` the selection's
// outcome when it returns MEDIAN_BAND_DONE.
static median_band_result median_select_band(const hk_any_u64 *x, size_t n, const uint64_t sample[MEDIAN_SAMPLE],
                                             size_t ranks[2], uint64_t keys[2], median_outcome *outcome) {
    const uint64_t low = sample[MEDIAN_SAMPLE / 2 - 1 - MEDIAN_BAND_MARGIN];
    const uint64_t high = sample[MEDIAN_SAMPLE / 2 + MEDIAN_BAND_MARGIN];
    const size_t capacity = n >> MEDIAN_BAND_SHARE_SHIFT;
    uint64_t *band = malloc((capacity + MEDIAN_BLOCK) * sizeof band[0]);
    if (band == NULL) {
        *outcome = MEDIAN_NO_MEMORY;
        return MEDIAN_BAND_DONE;
    }
    size_t below, kept;
    median_band_result result = MEDIAN_BAND_DONE;
    if (!median_band(x, n, low, high, band, capacity, &below, &kept)) {
        *outcome = MEDIAN_HAS_NAN;
    } else if (kept > capacity || ranks[0] < below || ranks[1] >= below + kept) {
        result = MEDIAN_BAND_MISSED;
    } else {
        size_t band_ranks[2] = {ranks[0] - below, ranks[1] - below};
        bool falls = false, rises = false;
        for (size_t i = 1; i < kept && !(falls && rises); i++) {
            falls |= band[i] < band[i - 1];
            rises |= band[i] > band[i - 1];
        }
        if (!falls || !rises) {
            // The band, copied in the array's order, is in order, as it is
            // when the array is: each rank is at its place, counted from the
            // end when it descends.
            for (size_t r = 0; r < 2; r++) keys[r] = band[falls ? kept - 1 - band_ranks[r] : band_ranks[r]];
            *outcome = MEDIAN_SELECTED;
        } else {
            median_range range;
            median_key_range(band, kept, &range);
            *outcome = median_select_set((median_source){band, kept, false}, range, band_ranks, keys);
        }
    }
    free(band);
    return result;
}

// Find the keys of the elements of rank `ranks[0]` and `ranks[1]`, counted
// from 0 in ascending order, among the `n` doubles whose bits are at `x`,
// into `keys`: for an even count the two middle elements, for an odd one the
// middle element twice. Exact: it works on the bits alone, with integer
// operations.
//
// From MEDIAN_BAND_MIN_N elements a sample of MEDIAN_SAMPLE elements is read
// first. When it is in order, but for a few steps, the array is taken to be
// in order or nearly so, as data sorted with a little noise added is, where
// NumPy's partition is quick: one read counts the elements below a band of
// values bounded by the sample and copies those in it, and when both middle
// ranks fall in the band they are found among its elements (median_select_band).
// When they do not, or the sample is not in order, the selection below runs.
//
// The first read of the array finds the range of the keys and whether the
// array is already in order; one in order, ascending or descending, has its
// middle elements at known places, where NumPy's partition is also quick.
// Otherwise it is a radix selection that looks only at the bits that vary.
// The range of the keys gives the bits all of them share; the elements are counted by
// the next MEDIAN_DIGIT_BITS bits below those, which says which digit holds
// each rank. If both ranks fall in one digit, the elements with that digit
// are copied to a buffer, and the selection goes on among them, whose keys
// share MEDIAN_DIGIT_BITS more bits; the array itself is read three times
// (range, count, copy). If the ranks fall in two digits, the lower is the
// largest key in its digit and the upper the smallest in its, which one
// more pass finds. A set whose keys are all equal is its own answer, and one
// of at most MEDIAN_SORT_CANDIDATES elements is sorted. Each count leaves
// MEDIAN_DIGIT_BITS fewer bits that vary, so there are at most six.
//
// The array may change while it is read if another thread writes to it,
// with the interpreter lock released or not. Every write is then still
// inside the binding's buffers, and a count that disagrees with what is
// copied gives MEDIAN_CHANGED. Memory: MEDIAN_WAYS * MEDIAN_DIGITS counters,
// 64 KB, and a buffer as long as the digit that holds the middle, at most
// eight bytes an element; for the band, a buffer of two bytes an element.
static median_outcome median_select(const hk_any_u64 *x, size_t n, size_t ranks[2], uint64_t keys[2]) {
    if (n >= MEDIAN_BAND_MIN_N) {
        uint64_t sample[MEDIAN_SAMPLE];
        median_outcome outcome;
        if (median_sample_ordered(x, n, sample) &&
            median_select_band(x, n, sample, ranks, keys, &outcome) == MEDIAN_BAND_DONE) {
            return outcome;
        }
    }
    median_range range;
    bool in_order, ascending;
    if (!median_scan(x, n, &range, &in_order, &ascending)) return MEDIAN_HAS_NAN;
    if (in_order) {
        // The two middle places hold the two middle elements: in ascending
        // order the one of rank (n-1)/2 first, in descending order the one
        // of rank n/2, which is the other for an even count and the same for
        // an odd one.
        uint64_t first, second;
        memcpy(&first, x + ranks[0], sizeof first);
        memcpy(&second, x + ranks[1], sizeof second);
        first = median_key(first);
        second = median_key(second);
        keys[0] = first < second ? first : second;
        keys[1] = first < second ? second : first;
        return MEDIAN_SELECTED;
    }
    return median_select_set((median_source){x, n, true}, range, ranks, keys);
}

// Sort the `n` doubles at `v`, none of them NaN, into ascending order: an
// insertion sort, which on a few dozen elements is quicker than anything
// that needs more bookkeeping. Comparisons of numbers raise no flag NumPy
// reports.
static void median_sort(double *v, size_t n) {
    for (size_t i = 1; i < n; i++) {
        const double value = v[i];
        size_t j = i;
        for (; j > 0 && v[j - 1] > value; j--) v[j] = v[j - 1];
        v[j] = value;
    }
}

// True when NumPy's mean of the middle elements raises a flag it reports.
// `sum` is the sum of the two middle elements and `median` that divided by
// two; for an odd count nothing is computed and nothing can be raised. The
// sum overflows exactly when it is infinite and neither element is, and is
// invalid exactly when it is a NaN, the elements being numbers. The division
// underflows when its result is tiny and not exact; it is exact when twice
// the result, which doubling computes exactly at that size, is the sum. A
// result of exactly the smallest normal number counts as tiny, which takes
// no position on whether the processor detects tininess before rounding or
// after: such a call is NumPy's either way.
static bool median_raises(double low, double high, double sum, double median) {
    if (isnan(sum) || (isinf(sum) && !isinf(low) && !isinf(high))) return true;
    return fabs(median) <= DBL_MIN && median * 2.0 != sum;
}

// True when one of the `n` doubles at `v` is a negative zero.
static bool median_has_negative_zero(const hk_any_f64 *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (v[i] == 0.0 && signbit(v[i])) return true;
    }
    HK_DECLINE(false);
}

// The two middle elements of the `n` doubles at `data`, 1 <= n <=
// MEDIAN_F64_SORT_MAX_N, into `middle`, by sorting a copy on the stack; for
// an odd count the middle element twice. False when one is a NaN. A
// signalling NaN raises the invalid flag in the test; the call is then
// NumPy's, whose ufuncs clear the flags before they compute. The lock stays
// held, as the array is short.
static bool median_middle_by_sort(const hk_any_f64 *data, size_t n, double middle[2]) {
    if (hk_has_nan(data, n)) HK_DECLINE(false);
    double sorted[MEDIAN_F64_SORT_MAX_N];
    memcpy(sorted, data, n * sizeof sorted[0]);
    median_sort(sorted, n);
    middle[0] = sorted[(n - 1) / 2];
    middle[1] = sorted[n / 2];
    return true;
}

// The two middle elements of the `n` doubles at `data`, n >
// MEDIAN_F64_SORT_MAX_N, into `middle`, by median_select; for an odd count
// the middle element twice. False for a call that is NumPy's. The array is
// not copied first, and the interpreter lock is released from
// HK_NOGIL_MIN_N elements: median_select stays inside its own buffers
// whatever another thread writes to the array meanwhile.
static bool median_middle_by_select(const hk_any_f64 *data, size_t n, double middle[2]) {
    size_t ranks[2] = {(n - 1) / 2, n / 2};
    uint64_t keys[2];
    median_outcome outcome;
    HK_BEGIN_NOGIL(n)
    outcome = median_select((const hk_any_u64 *)data, n, ranks, keys);
    HK_END_NOGIL
    if (outcome != MEDIAN_SELECTED) HK_DECLINE(false);
    middle[0] = median_value(keys[0]);
    middle[1] = median_value(keys[1]);
    return true;
}

// np.median(x) for a contiguous float64 array: the caller has tested the
// type. Returns the np.float64 NumPy returns, or NULL with no exception set
// for a call that is NumPy's.
static HK_NOINLINE PyObject *try_median(PyArrayObject *x) {
    if (hk_ftz_enabled()) HK_DECLINE(NULL);
    const npy_intp n = PyArray_SIZE(x);
    // NumPy warns and answers NaN for an empty array.
    if (n < 1 || n > MEDIAN_F64_MAX_N) HK_DECLINE(NULL);
    const hk_any_f64 *data = PyArray_DATA(x);
    double middle[2];
    const bool found = n <= MEDIAN_F64_SORT_MAX_N ? median_middle_by_sort(data, (size_t)n, middle)
                                                  : median_middle_by_select(data, (size_t)n, middle);
    if (!found) HK_DECLINE(NULL);
    double median = middle[0];
    if (n % 2 == 0) {
        // The two operations of NumPy's mean, in its order.
        const double sum = middle[0] + middle[1];
        median = sum / 2.0;
        if (median_raises(middle[0], middle[1], sum, median)) HK_DECLINE(NULL);
        // The sum may have raised the precision flag, which NumPy's own loops
        // leave clear. The test above depends on the arithmetic, so this
        // cannot run before it. A call passed on leaves the flags to NumPy,
        // whose ufuncs clear them before they compute.
        hk_clear_float_flags();
    }
    // The array holds no NaN, so these comparisons raise no flag.
    if (median == 0.0 && median_has_negative_zero(data, (size_t)n)) HK_DECLINE(NULL);
    PyObject *result = hk_scalar(NPY_DOUBLE, (void *)&median);
    if (result != NULL) hk_take(HK_MEDIAN_F64);
    return result;
}

// True when the arguments of np.median after the array ask for the median of
// all its elements and for nothing else: none, or `axis` as None, by
// position or by keyword. NumPy flattens the array either way. Every other
// argument, and `a=` by keyword, is NumPy's even at its default. Astropy's
// biweight statistics and median absolute deviation call
// np.median(data, axis=None).
static inline bool median_arguments_are_plain(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    const Py_ssize_t keywords = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
    if (nargs < 1 || nargs + keywords > 2) HK_DECLINE(false);
    if (nargs + keywords == 1) return true;
    return args[1] == Py_None && (keywords == 0 || hk_text_is(PyTuple_GET_ITEM(kwnames, 0), "axis"));
}

// ------------------------------------------------------- float32 selection

#define MEDIAN_F32_KEY_TOP ((uint32_t)1 << 31)
#define MEDIAN_F32_KEY_PLUS_INF ((uint32_t)0xff800000u)
#define MEDIAN_F32_KEY_MINUS_INF ((uint32_t)0x007fffffu)
#define MEDIAN_F32_SIGNED_KEY_PLUS_INF ((int32_t)0x7f800000u)
#define MEDIAN_F32_SIGNED_KEY_MINUS_INF ((int32_t)0x807fffffu)

typedef int32_t median_i32xv __attribute__((vector_size(MEDIAN_VECTOR_BYTES)));
typedef uint32_t median_u32xv __attribute__((vector_size(MEDIAN_VECTOR_BYTES)));
#define MEDIAN_F32_LANES (MEDIAN_VECTOR_BYTES / sizeof(uint32_t))
#define MEDIAN_F32_SCAN_STEP (MEDIAN_SCAN_VECTORS * MEDIAN_F32_LANES)
// 8 elements per block: divisible by both 4 (ARM64 NEON) and 8 (x86-64 AVX2).
#define MEDIAN_F32_BLOCK 8

static inline uint32_t median_key_f32(uint32_t bits) {
    return bits ^ ((uint32_t)((int32_t)bits >> 31) | MEDIAN_F32_KEY_TOP);
}

static inline HK_TARGET_KERNEL_LEVEL median_u32xv median_vector_key_f32(median_u32xv bits) {
    return bits ^ ((median_u32xv)((median_i32xv)bits >> 31) | MEDIAN_F32_KEY_TOP);
}

static inline float median_value_f32(uint32_t key) {
    const uint32_t bits = key & MEDIAN_F32_KEY_TOP ? key ^ MEDIAN_F32_KEY_TOP : ~key;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

typedef struct {
    // Smallest uint32_t key.
    uint32_t low;
    // Largest uint32_t key.
    uint32_t high;
} median_range_f32;

static inline HK_TARGET_KERNEL_LEVEL median_i32xv median_signed_keys_f32(median_i32xv bits) {
    return bits ^ ((bits >> 31) & (int32_t)~MEDIAN_F32_KEY_TOP);
}

static HK_TARGET_KERNEL_LEVEL bool median_scan_f32(const hk_any_u32 *x, size_t n, median_range_f32 *range,
                                                   bool *in_order, bool *ascending) {
    int32_t first;
    memcpy(&first, x, sizeof first);
    first ^= (first >> 31) & (int32_t)~MEDIAN_F32_KEY_TOP;
    int32_t lo = first, hi = first;
    bool falls = false, rises = false;
    if (n > MEDIAN_F32_SCAN_STEP) {
        median_i32xv low[MEDIAN_SCAN_VECTORS], high[MEDIAN_SCAN_VECTORS];
        median_i32xv fell = {0}, rose = {0};
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) low[k] = high[k] = (median_i32xv){0} + first;
        for (size_t i = 1;; i += MEDIAN_F32_SCAN_STEP) {
            if (i > n - MEDIAN_F32_SCAN_STEP) i = n - MEDIAN_F32_SCAN_STEP;
            const bool ordering = !(falls && rises);
            for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
                median_i32xv v;
                memcpy(&v, x + i + k * MEDIAN_F32_LANES, sizeof v);
                v = median_signed_keys_f32(v);
                if (ordering) {
                    median_i32xv before;
                    memcpy(&before, x + i + k * MEDIAN_F32_LANES - 1, sizeof before);
                    before = median_signed_keys_f32(before);
                    fell |= (median_i32xv)(v < before);
                    rose |= (median_i32xv)(v > before);
                }
                const median_i32xv below = (median_i32xv)(v < low[k]), above = (median_i32xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (ordering) {
                for (size_t j = 0; j < MEDIAN_F32_LANES; j++) {
                    falls |= fell[j] != 0;
                    rises |= rose[j] != 0;
                }
            }
            if (i == n - MEDIAN_F32_SCAN_STEP) break;
        }
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < MEDIAN_F32_LANES; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        int32_t before = first;
        for (size_t i = 1; i < n; i++) {
            int32_t v;
            memcpy(&v, x + i, sizeof v);
            v ^= (v >> 31) & (int32_t)~MEDIAN_F32_KEY_TOP;
            falls |= v < before;
            rises |= v > before;
            before = v;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    if (lo < MEDIAN_F32_SIGNED_KEY_MINUS_INF || hi > MEDIAN_F32_SIGNED_KEY_PLUS_INF) HK_DECLINE(false);
    range->low = (uint32_t)lo ^ MEDIAN_F32_KEY_TOP;
    range->high = (uint32_t)hi ^ MEDIAN_F32_KEY_TOP;
    *in_order = !falls || !rises;
    *ascending = !falls;
    return true;
}

static HK_TARGET_KERNEL_LEVEL void median_key_range_f32(const uint32_t *x, size_t n, median_range_f32 *range) {
    const int32_t flip = (int32_t)MEDIAN_F32_KEY_TOP;
    int32_t lo = (int32_t)x[0] ^ flip, hi = lo;
    if (n >= MEDIAN_F32_SCAN_STEP) {
        median_i32xv low[MEDIAN_SCAN_VECTORS], high[MEDIAN_SCAN_VECTORS];
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) low[k] = high[k] = (median_i32xv){0} + lo;
        for (size_t i = 0;; i += MEDIAN_F32_SCAN_STEP) {
            if (i > n - MEDIAN_F32_SCAN_STEP) i = n - MEDIAN_F32_SCAN_STEP;
            for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
                median_i32xv v;
                memcpy(&v, x + i + k * MEDIAN_F32_LANES, sizeof v);
                v ^= flip;
                const median_i32xv below = (median_i32xv)(v < low[k]), above = (median_i32xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (i == n - MEDIAN_F32_SCAN_STEP) break;
        }
        for (size_t k = 0; k < MEDIAN_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < MEDIAN_F32_LANES; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        for (size_t i = 1; i < n; i++) {
            const int32_t v = (int32_t)x[i] ^ flip;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    range->low = (uint32_t)(lo ^ flip);
    range->high = (uint32_t)(hi ^ flip);
}

typedef struct {
    // Elements (unaligned raw float32 bits or key buffer).
    const hk_any_u32 *elements;
    // Element count.
    size_t count;
    // True when elements are raw float32 bits rather than keys.
    bool raw;
} median_source_f32;

static inline uint32_t median_source_key_f32(median_source_f32 source, size_t i) {
    uint32_t value;
    memcpy(&value, source.elements + i, sizeof value);
    return source.raw ? median_key_f32(value) : value;
}

static inline HK_TARGET_KERNEL_LEVEL median_u32xv median_source_keys_f32(median_source_f32 source, size_t i) {
    median_u32xv value;
    memcpy(&value, source.elements + i, sizeof value);
    return source.raw ? median_vector_key_f32(value) : value;
}

static inline size_t median_digit_f32(uint32_t key, unsigned shift) {
    return (size_t)(key >> shift) & (MEDIAN_DIGITS - 1);
}

static HK_TARGET_KERNEL_LEVEL void median_count_f32(median_source_f32 source, unsigned shift, uint32_t *counts) {
    const size_t n = source.count;
    const bool ways = n >= MEDIAN_WAYS_MIN_N;
    memset(counts, 0, (ways ? MEDIAN_WAYS : 1) * MEDIAN_DIGITS * sizeof counts[0]);
    size_t i = 0;
    for (; i + MEDIAN_F32_BLOCK <= n; i += MEDIAN_F32_BLOCK) {
        uint32_t digits[MEDIAN_F32_BLOCK];
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k += MEDIAN_F32_LANES) {
            const median_u32xv digit = (median_source_keys_f32(source, i + k) >> shift) & (MEDIAN_DIGITS - 1);
            memcpy(digits + k, &digit, sizeof digit);
        }
        if (ways) {
            for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) counts[k * MEDIAN_DIGITS + digits[k]]++;
        } else {
            for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) counts[digits[k]]++;
        }
    }
    for (; i < n; i++) counts[median_digit_f32(median_source_key_f32(source, i), shift)]++;
    if (!ways) return;
    for (size_t w = 1; w < MEDIAN_WAYS; w++) {
        for (size_t d = 0; d < MEDIAN_DIGITS; d++) counts[d] += counts[w * MEDIAN_DIGITS + d];
    }
}

static HK_TARGET_KERNEL_LEVEL bool median_edges_f32(median_source_f32 source, unsigned shift, size_t low_digit,
                                                    size_t high_digit, uint32_t keys[2]) {
    uint32_t largest = 0, smallest = UINT32_MAX;
    bool low_seen = false, high_seen = false;
    for (size_t i = 0; i < source.count; i++) {
        const uint32_t key = median_source_key_f32(source, i);
        const size_t digit = median_digit_f32(key, shift);
        if (digit == low_digit) {
            low_seen = true;
            largest = key > largest ? key : largest;
        } else if (digit == high_digit) {
            high_seen = true;
            smallest = key < smallest ? key : smallest;
        }
    }
    keys[0] = largest;
    keys[1] = smallest;
    return low_seen && high_seen;
}

static HK_TARGET_KERNEL_LEVEL size_t median_gather_f32(median_source_f32 source, unsigned shift, size_t digit,
                                                       uint32_t *out, size_t capacity) {
    const size_t n = source.count;
    const bool dense = capacity > n >> MEDIAN_DENSE_SHIFT;
    size_t kept = 0, i = 0;
    for (; i + MEDIAN_F32_BLOCK <= n; i += MEDIAN_F32_BLOCK) {
        if (dense) {
            for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) {
                const uint32_t key = median_source_key_f32(source, i + k);
                out[kept] = key;
                kept += median_digit_f32(key, shift) == digit;
            }
            if (kept > capacity) return capacity + 1;
            continue;
        }
        median_u32xv hits = {0};
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k += MEDIAN_F32_LANES) {
            hits |= (median_u32xv)(((median_source_keys_f32(source, i + k) >> shift) & (MEDIAN_DIGITS - 1)) ==
                                   (uint32_t)digit);
        }
        uint32_t any = 0;
        for (size_t j = 0; j < MEDIAN_F32_LANES; j++) any |= hits[j];
        if (!any) continue;
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) {
            const uint32_t key = median_source_key_f32(source, i + k);
            if (median_digit_f32(key, shift) != digit) continue;
            if (kept == capacity) return capacity + 1;
            out[kept++] = key;
        }
    }
    for (; i < n; i++) {
        const uint32_t key = median_source_key_f32(source, i);
        if (median_digit_f32(key, shift) != digit) continue;
        if (kept == capacity) return capacity + 1;
        out[kept++] = key;
    }
    return kept;
}

static void median_sort_keys_f32(uint32_t *v, size_t n) {
    for (size_t i = 1; i < n; i++) {
        const uint32_t value = v[i];
        size_t j = i;
        for (; j > 0 && v[j - 1] > value; j--) v[j] = v[j - 1];
        v[j] = value;
    }
}

static median_outcome median_select_set_f32(median_source_f32 source, median_range_f32 range, size_t ranks[2],
                                            uint32_t keys[2]) {
    uint32_t *counts = malloc(MEDIAN_WAYS * MEDIAN_DIGITS * sizeof(uint32_t));
    if (counts == NULL) return MEDIAN_NO_MEMORY;
    uint32_t *owned = NULL;
    uint32_t *candidates = source.raw ? NULL : (uint32_t *)source.elements;
    median_outcome outcome = MEDIAN_SELECTED;
    for (;;) {
        if (range.low == range.high) {
            keys[0] = keys[1] = range.low;
            break;
        }
        if (!source.raw && source.count <= MEDIAN_SORT_CANDIDATES) {
            median_sort_keys_f32(candidates, source.count);
            keys[0] = candidates[ranks[0]];
            keys[1] = candidates[ranks[1]];
            break;
        }
        const unsigned varying = 32 - (unsigned)__builtin_clz(range.low ^ range.high);
        const unsigned shift = varying > MEDIAN_DIGIT_BITS ? varying - MEDIAN_DIGIT_BITS : 0;
        median_count_f32(source, shift, counts);
        size_t low_digit = 0, below = 0;
        while (below + counts[low_digit] <= ranks[0]) below += counts[low_digit++];
        size_t high_digit = low_digit, below_high = below;
        while (below_high + counts[high_digit] <= ranks[1]) below_high += counts[high_digit++];
        if (high_digit != low_digit) {
            if (!median_edges_f32(source, shift, low_digit, high_digit, keys)) outcome = MEDIAN_CHANGED;
            break;
        }
        const size_t kept = counts[low_digit];
        if (source.raw) {
            owned = candidates = malloc((kept + MEDIAN_F32_BLOCK) * sizeof candidates[0]);
            if (candidates == NULL) {
                outcome = MEDIAN_NO_MEMORY;
                break;
            }
        }
        if (median_gather_f32(source, shift, low_digit, candidates, kept) != kept) {
            outcome = MEDIAN_CHANGED;
            break;
        }
        source = (median_source_f32){candidates, kept, false};
        median_key_range_f32(candidates, kept, &range);
        ranks[0] -= below;
        ranks[1] -= below;
    }
    free(owned);
    free(counts);
    return outcome;
}

static bool median_sample_ordered_f32(const hk_any_u32 *x, size_t n, uint32_t sample[MEDIAN_SAMPLE]) {
    size_t falls = 0, rises = 0;
    for (size_t j = 0; j < MEDIAN_SAMPLE; j++) {
        uint32_t bits;
        memcpy(&bits, x + (2 * j + 1) * n / (2 * MEDIAN_SAMPLE), sizeof bits);
        sample[j] = median_key_f32(bits);
        if (j > 0) {
            falls += sample[j] < sample[j - 1];
            rises += sample[j] > sample[j - 1];
        }
    }
    if ((falls < rises ? falls : rises) > MEDIAN_SAMPLE_DISORDER) HK_DECLINE(false);
    if (falls > rises) {
        for (size_t j = 0; j < MEDIAN_SAMPLE / 2; j++) {
            const uint32_t swap = sample[j];
            sample[j] = sample[MEDIAN_SAMPLE - 1 - j];
            sample[MEDIAN_SAMPLE - 1 - j] = swap;
        }
    }
    median_sort_keys_f32(sample, MEDIAN_SAMPLE);
    return true;
}

static HK_TARGET_KERNEL_LEVEL bool median_band_f32(const hk_any_u32 *x, size_t n, uint32_t low, uint32_t high,
                                                   uint32_t *out, size_t capacity, size_t *below, size_t *kept) {
    const median_u32xv low_v = (median_u32xv){0} + low, width_v = (median_u32xv){0} + (high - low);
    const median_u32xv numbers_v = (median_u32xv){0} + MEDIAN_F32_KEY_MINUS_INF;
    const median_u32xv numbers_width_v = (median_u32xv){0} + (MEDIAN_F32_KEY_PLUS_INF - MEDIAN_F32_KEY_MINUS_INF);
    median_u32xv nan = {0};
    median_u32xv under = {0};
    size_t taken = 0;
    bool copying = true;
    size_t i = 0;
    for (; i + MEDIAN_F32_BLOCK <= n; i += MEDIAN_F32_BLOCK) {
        median_u32xv hits = {0};
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k += MEDIAN_F32_LANES) {
            median_u32xv v;
            memcpy(&v, x + i + k, sizeof v);
            v = median_vector_key_f32(v);
            nan |= (median_u32xv)(v - numbers_v > numbers_width_v);
            under += (median_u32xv)(v < low_v);
            hits |= (median_u32xv)(v - low_v <= width_v);
        }
        uint32_t any = 0;
        for (size_t j = 0; j < MEDIAN_F32_LANES; j++) any |= hits[j];
        if (!any || !copying) continue;
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) {
            uint32_t bits;
            memcpy(&bits, x + i + k, sizeof bits);
            const uint32_t key = median_key_f32(bits);
            out[taken] = key;
            taken += key - low <= high - low;
        }
        if (taken > capacity) copying = false;
    }
    uint32_t nans = 0, count = 0;
    for (size_t j = 0; j < MEDIAN_F32_LANES; j++) {
        nans |= nan[j];
        count -= under[j];
    }
    for (; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, x + i, sizeof bits);
        const uint32_t key = median_key_f32(bits);
        nans |= key - MEDIAN_F32_KEY_MINUS_INF > MEDIAN_F32_KEY_PLUS_INF - MEDIAN_F32_KEY_MINUS_INF;
        count += key < low;
        if (copying && key - low <= high - low) {
            if (taken == capacity) {
                copying = false;
                continue;
            }
            out[taken++] = key;
        }
    }
    if (nans) HK_DECLINE(false);
    *below = (size_t)count;
    *kept = copying ? taken : capacity + 1;
    return true;
}

static median_band_result median_select_band_f32(const hk_any_u32 *x, size_t n,
                                                 const uint32_t sample[MEDIAN_SAMPLE], size_t ranks[2],
                                                 uint32_t keys[2], median_outcome *outcome) {
    const uint32_t low = sample[MEDIAN_SAMPLE / 2 - 1 - MEDIAN_BAND_MARGIN];
    const uint32_t high = sample[MEDIAN_SAMPLE / 2 + MEDIAN_BAND_MARGIN];
    const size_t capacity = n >> MEDIAN_BAND_SHARE_SHIFT;
    uint32_t *band = malloc((capacity + MEDIAN_F32_BLOCK) * sizeof band[0]);
    if (band == NULL) {
        *outcome = MEDIAN_NO_MEMORY;
        return MEDIAN_BAND_DONE;
    }
    size_t below, kept;
    median_band_result result = MEDIAN_BAND_DONE;
    if (!median_band_f32(x, n, low, high, band, capacity, &below, &kept)) {
        *outcome = MEDIAN_HAS_NAN;
    } else if (kept > capacity || ranks[0] < below || ranks[1] >= below + kept) {
        result = MEDIAN_BAND_MISSED;
    } else {
        size_t band_ranks[2] = {ranks[0] - below, ranks[1] - below};
        bool falls = false, rises = false;
        for (size_t i = 1; i < kept && !(falls && rises); i++) {
            falls |= band[i] < band[i - 1];
            rises |= band[i] > band[i - 1];
        }
        if (!falls || !rises) {
            for (size_t r = 0; r < 2; r++) keys[r] = band[falls ? kept - 1 - band_ranks[r] : band_ranks[r]];
            *outcome = MEDIAN_SELECTED;
        } else {
            median_range_f32 range;
            median_key_range_f32(band, kept, &range);
            *outcome = median_select_set_f32((median_source_f32){band, kept, false}, range, band_ranks, keys);
        }
    }
    free(band);
    return result;
}

static median_outcome median_select_f32(const hk_any_u32 *x, size_t n, size_t ranks[2], uint32_t keys[2]) {
    if (n >= MEDIAN_BAND_MIN_N) {
        uint32_t sample[MEDIAN_SAMPLE];
        median_outcome outcome;
        if (median_sample_ordered_f32(x, n, sample) &&
            median_select_band_f32(x, n, sample, ranks, keys, &outcome) == MEDIAN_BAND_DONE) {
            return outcome;
        }
    }
    median_range_f32 range;
    bool in_order, ascending;
    if (!median_scan_f32(x, n, &range, &in_order, &ascending)) return MEDIAN_HAS_NAN;
    if (in_order) {
        uint32_t first, second;
        memcpy(&first, x + ranks[0], sizeof first);
        memcpy(&second, x + ranks[1], sizeof second);
        first = median_key_f32(first);
        second = median_key_f32(second);
        keys[0] = first < second ? first : second;
        keys[1] = first < second ? second : first;
        return MEDIAN_SELECTED;
    }
    return median_select_set_f32((median_source_f32){x, n, true}, range, ranks, keys);
}

static bool hk_has_nan_f32(const hk_any_f32 *values, size_t n) {
    bool seen = false;
    for (size_t i = 0; i < n; i++) seen |= values[i] != values[i];
    return seen;
}

static void median_sort_f32(float *v, size_t n) {
    for (size_t i = 1; i < n; i++) {
        const float value = v[i];
        size_t j = i;
        for (; j > 0 && v[j - 1] > value; j--) v[j] = v[j - 1];
        v[j] = value;
    }
}

static bool median_raises_f32(float low, float high, float sum, float median) {
    if (isnan(sum) || (isinf(sum) && !isinf(low) && !isinf(high))) return true;
    return fabsf(median) <= FLT_MIN && median * 2.0f != sum;
}

static bool median_has_negative_zero_f32(const hk_any_f32 *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (v[i] == 0.0f && signbit(v[i])) return true;
    }
    HK_DECLINE(false);
}

static bool median_middle_by_sort_f32(const hk_any_f32 *data, size_t n, float middle[2]) {
    if (hk_has_nan_f32(data, n)) HK_DECLINE(false);
    float sorted[MEDIAN_F64_SORT_MAX_N];
    memcpy(sorted, data, n * sizeof sorted[0]);
    median_sort_f32(sorted, n);
    middle[0] = sorted[(n - 1) / 2];
    middle[1] = sorted[n / 2];
    return true;
}

static bool median_middle_by_select_f32(const hk_any_f32 *data, size_t n, float middle[2]) {
    size_t ranks[2] = {(n - 1) / 2, n / 2};
    uint32_t keys[2];
    median_outcome outcome;
    HK_BEGIN_NOGIL(n)
    outcome = median_select_f32((const hk_any_u32 *)data, n, ranks, keys);
    HK_END_NOGIL
    if (outcome != MEDIAN_SELECTED) HK_DECLINE(false);
    middle[0] = median_value_f32(keys[0]);
    middle[1] = median_value_f32(keys[1]);
    return true;
}

static HK_NOINLINE PyObject *try_median_f32(PyArrayObject *x) {
    if (hk_ftz_enabled()) HK_DECLINE(NULL);
    const npy_intp n = PyArray_SIZE(x);
    if (n < 1 || n > MEDIAN_F64_MAX_N) HK_DECLINE(NULL);
    const hk_any_f32 *data = PyArray_DATA(x);
    float middle[2];
    const bool found = n <= MEDIAN_F64_SORT_MAX_N ? median_middle_by_sort_f32(data, (size_t)n, middle)
                                                  : median_middle_by_select_f32(data, (size_t)n, middle);
    if (!found) HK_DECLINE(NULL);
    float median = middle[0];
    if (n % 2 == 0) {
        const float sum = middle[0] + middle[1];
        median = sum / 2.0f;
        if (median_raises_f32(middle[0], middle[1], sum, median)) HK_DECLINE(NULL);
        hk_clear_float_flags();
    }
    if (median == 0.0f && median_has_negative_zero_f32(data, (size_t)n)) HK_DECLINE(NULL);
    PyObject *result = hk_scalar(NPY_FLOAT, (void *)&median);
    if (result != NULL) hk_take(HK_MEDIAN_F32);
    return result;
}

// np.median(x) and np.median(x, axis=None). The array's type is tested
// first, so that a call left to NumPy costs that test, at most a look at the
// arguments, and a count. Every call not taken is counted.
static PyObject *call_median(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 && median_arguments_are_plain(args, nargs, kwnames)) {
        if (hk_is_flat(args[0], NPY_DOUBLE)) {
            PyObject *result = try_median((PyArrayObject *)args[0]);
            if (result != NULL) return result;
        } else if (hk_is_flat(args[0], NPY_FLOAT)) {
            PyObject *result = try_median_f32((PyArrayObject *)args[0]);
            if (result != NULL) return result;
        }
    }
    hk_pass(HK_OP_MEDIAN);
    return functions[F_MEDIAN].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------- quantile and percentile
//
// np.quantile(x, q) and np.percentile(x, q) by NumPy's default method,
// 'linear', are functions of the sorted values alone. For each quantile
// NumPy's _quantile (numpy/lib/_function_base_impl.py) computes a virtual
// index (n - 1) * q, takes the elements whose ranks are its floor and the
// next (_get_indexes; both the largest element when the index is at the end),
// partitions a copy of the array so that they are in place, and interpolates
// between them with _lerp, weighted by the index less the floor (_get_gamma).
// np.percentile divides q by 100 first. Given whole numbers, np.quantile
// takes the element of rank (n - 1) * q and does no arithmetic.
//
// The binding finds the same elements by the selection by bits of
// np.median, for every quantile at once, and does NumPy's arithmetic on
// them in NumPy's order, so the result is the same bits. Sent to NumPy, as
// for the median: an array holding a NaN; arithmetic that raises a flag
// NumPy reports (an infinity among the neighbours does, as b - a or a
// product with it is invalid or infinite, and NumPy warns); and a zero
// among the neighbours when the array holds zeros of both signs, as which
// of the two NumPy's partition leaves at a rank is its own. See
// docs/quantile-design.md.

// Most quantiles one call of np.quantile or np.percentile may ask for to be
// answered here; more are NumPy's. A bound on the binding's buffers, far
// above the deciles and percentiles programs ask for.
#define QUANTILE_MAX_COUNT 4096

// The parameters of np.quantile and np.percentile the binding reads, in their
// order: `a` and `q` by position only, `axis` by position or keyword, and
// `method` by keyword. Any other argument, even at its default, is NumPy's.
enum { Q_A, Q_Q, Q_AXIS, Q_METHOD, Q_PARAMETERS };
static const char *const QUANTILE_PARAMETER_NAMES[Q_PARAMETERS] = {NULL, NULL, "axis", "method"};
// Arguments np.quantile and np.percentile may be given by position here: the
// array, the quantiles and `axis`. `out`, the fourth, is NumPy's.
#define QUANTILE_MAX_POSITIONAL 3
// The only method the binding answers: NumPy's default.
#define QUANTILE_METHOD "linear"
// np.percentile's quantiles are in hundredths. NumPy divides them by this.
#define PERCENT 100.0
// The largest whole number np.quantile and np.percentile accept as a
// quantile, which NumPy holds as int64.
#define QUANTILE_WHOLE_MAX 1
#define PERCENTILE_WHOLE_MAX 100

// The quantiles of one call, as NumPy holds them once it has checked them.
typedef struct {
    // The quantiles, each in [0, 1]: np.percentile's divided by 100 as NumPy
    // divides them. `count` of them, from malloc.
    double *values;
    // How many.
    size_t count;
    // Dimensions they add to the result: 0 for one quantile given as a
    // number or a zero-dimensional array, 1 for a sequence.
    int dims;
    // True when np.quantile was given whole numbers only, each 0 or 1: NumPy
    // then takes the element of rank (n - 1) * q, without interpolating.
    bool whole;
    // True when q was a Python float or int scalar (NumPy's weak_q=True).
    bool weak_q;
    // True when q was an np.float32 scalar or 0D/1D float32 array.
    bool q_is_f32;
} quantile_q;

// One quantile as NumPy's _get_indexes and _get_gamma give it: the ranks of
// the two elements it lies between, and its weight.
typedef struct {
    // Rank of the element below: the floor of (n - 1) * q, or n - 1 at the end.
    size_t low;
    // Rank of the element above: one more, or n - 1 at the end.
    size_t high;
    // The weight of the element above: (n - 1) * q less the rank below, or
    // plus one at the end, where NumPy's rank below is -1.
    double gamma;
} quantile_point;

// Work space of a selection of many ranks: the counters of median_count, and
// which run of a gather each digit's elements go to.
typedef struct {
    // MEDIAN_WAYS sets of MEDIAN_DIGITS counters, as median_count needs.
    uint32_t counts[MEDIAN_WAYS * MEDIAN_DIGITS];
    // For each digit, the run of quantile_gather its elements go to: 1 + the
    // index of its group, or 0, the run of the elements no rank needs.
    uint32_t run[MEDIAN_DIGITS];
} quantile_work;

// A digit that holds at least one of the ranks being selected.
typedef struct {
    // The digit.
    size_t digit;
    // Elements of the set in lower digits.
    size_t below;
    // Elements of the set in this digit.
    size_t size;
    // Index of its first rank among the ranks being selected.
    size_t first;
    // How many of the ranks it holds.
    size_t ranks;
} quantile_group;

// Copy the keys of the elements of `source` whose digit at `shift` is one of
// the `count` groups' digits to `out`, each group's to a run of its own, in
// the groups' order: `total` keys, their sizes added, into a buffer of total
// + 1. The other elements are written to out[total] and dropped. One read of
// the source, with no branch on the elements. False when a run did not get
// exactly its size, which happens only when the array changed while it was
// read, or when there is no memory for the cursors; nothing is written
// outside the buffer either way.
//
// Each element is written to its run's next place, which then advances, so
// consecutive elements of one digit, as in data nearly in order, would each
// wait for the place the one before it stored. As median_count counts
// element i of a block into set i, each group's run is split into one part
// per set, of the length that set counted, and element i of a block goes to
// part i: eight places advance independently. The counts must be those
// median_count just made of the same source at the same shift.
static HK_TARGET_KERNEL_LEVEL bool quantile_gather(median_source source, unsigned shift, const quantile_group *groups,
                                                   size_t count, uint64_t *out, size_t total, quantile_work *work) {
    const size_t n = source.count;
    // median_count's choice: MEDIAN_WAYS sets, or one.
    const size_t ways = n >= MEDIAN_WAYS_MIN_N ? MEDIAN_WAYS : 1;
    // Runs of one set: run 0, the dropped elements', and one per group.
    const size_t runs = count + 1;
    // For set w and run r, next[w * runs + r] is where its next element goes
    // and end[w * runs + r] one past its last place.
    uint64_t *next = malloc(2 * ways * runs * sizeof *next);
    if (next == NULL) HK_DECLINE(false);
    uint64_t *end = next + ways * runs;
    memset(work->run, 0, sizeof work->run);
    size_t offset = 0;
    for (size_t w = 0; w < ways; w++) next[w * runs] = end[w * runs] = total;
    for (size_t g = 0; g < count; g++) {
        const size_t digit = groups[g].digit;
        work->run[digit] = (uint32_t)(g + 1);
        // After median_count, set 0 holds the totals and sets 1 and up their
        // own counts, so set 0's own count is what the others leave.
        size_t others = 0;
        for (size_t w = 1; w < ways; w++) others += work->counts[w * MEDIAN_DIGITS + digit];
        for (size_t w = 0; w < ways; w++) {
            const size_t length = w == 0 ? groups[g].size - others : work->counts[w * MEDIAN_DIGITS + digit];
            next[w * runs + g + 1] = offset;
            offset += length;
            end[w * runs + g + 1] = offset;
        }
    }
    const uint32_t *run = work->run;
    size_t i = 0;
    for (; i + MEDIAN_BLOCK <= n; i += MEDIAN_BLOCK) {
        uint64_t keys[MEDIAN_BLOCK], digits[MEDIAN_BLOCK];
        for (size_t k = 0; k < MEDIAN_BLOCK; k += MEDIAN_LANES) {
            const median_u64xv key = median_source_keys(source, i + k);
            const median_u64xv digit = (key >> shift) & (MEDIAN_DIGITS - 1);
            memcpy(keys + k, &key, sizeof key);
            memcpy(digits + k, &digit, sizeof digit);
        }
        for (size_t k = 0; k < MEDIAN_BLOCK; k++) {
            const size_t at = (ways == 1 ? 0 : k * runs) + run[digits[k]];
            const uint64_t place = next[at], last = end[at];
            out[place < last ? place : last] = keys[k];
            next[at] = place + 1;
        }
    }
    // median_count counts the elements after the last block into set 0.
    for (; i < n; i++) {
        const uint64_t key = median_source_key(source, i);
        const size_t at = run[median_digit(key, shift)];
        const uint64_t place = next[at], last = end[at];
        out[place < last ? place : last] = key;
        next[at] = place + 1;
    }
    bool exact = true;
    for (size_t w = 0; w < ways; w++) {
        for (size_t r = 1; r < runs; r++) exact &= next[w * runs + r] == end[w * runs + r];
    }
    free(next);
    return exact;
}

// Find the keys of the elements of the `count` ranks at `ranks`, ascending
// and distinct, each less `base` counted from 0 in ascending order among the
// elements of `source`, whose keys lie in `range`, into `keys`. The
// selection of median_select_set for many ranks: count the elements by
// their next digit, find the digits that hold a rank, copy the elements of
// those digits, each digit to a run of its own, and go on in each run for
// its ranks. One digit is copied as median_gather copies it; several in one
// read, by quantile_gather. A source that is not the array is a buffer of
// keys the caller owns, which this may reorder and overwrite. Each level
// leaves MEDIAN_DIGIT_BITS fewer bits that vary, so the recursion is at most
// six deep. The array may change while it is read, as for median_select.
static median_outcome quantile_select_set(median_source source, median_range range, const size_t *ranks,
                                          size_t count, size_t base, uint64_t *keys, quantile_work *work) {
    if (range.low == range.high) {
        for (size_t i = 0; i < count; i++) keys[i] = range.low;
        return MEDIAN_SELECTED;
    }
    if (!source.raw && source.count <= MEDIAN_SORT_CANDIDATES) {
        uint64_t *set = (uint64_t *)source.elements;
        median_sort_keys(set, source.count);
        for (size_t i = 0; i < count; i++) keys[i] = set[ranks[i] - base];
        return MEDIAN_SELECTED;
    }
    const unsigned varying = 64 - (unsigned)__builtin_clzll(range.low ^ range.high);
    const unsigned shift = varying > MEDIAN_DIGIT_BITS ? varying - MEDIAN_DIGIT_BITS : 0;
    median_count(source, shift, work->counts);
    quantile_group *groups = malloc(count * sizeof *groups);
    if (groups == NULL) return MEDIAN_NO_MEMORY;
    // The ranks are ascending, so the walk goes up the digits once. The
    // counts add up to the set's size, which is more than any rank, so it
    // ends inside the counters.
    size_t found = 0, digit = 0, below = 0;
    for (size_t i = 0; i < count; i++) {
        const size_t rank = ranks[i] - base;
        while (below + work->counts[digit] <= rank) below += work->counts[digit++];
        if (found == 0 || groups[found - 1].digit != digit) {
            groups[found++] = (quantile_group){digit, below, work->counts[digit], i, 0};
        }
        groups[found - 1].ranks++;
    }
    median_outcome outcome = MEDIAN_SELECTED;
    uint64_t *buffer;
    // Whether `buffer` was allocated here: a single digit of a buffer is
    // gathered in place.
    bool owned;
    if (found == 1) {
        const size_t size = groups[0].size;
        owned = source.raw;
        buffer = owned ? malloc((size + MEDIAN_BLOCK) * sizeof *buffer) : (uint64_t *)source.elements;
        if (buffer == NULL) outcome = MEDIAN_NO_MEMORY;
        else if (median_gather(source, shift, groups[0].digit, buffer, size) != size) outcome = MEDIAN_CHANGED;
    } else {
        size_t total = 0;
        for (size_t g = 0; g < found; g++) total += groups[g].size;
        owned = true;
        buffer = malloc((total + 1) * sizeof *buffer);
        if (buffer == NULL) outcome = MEDIAN_NO_MEMORY;
        else if (!quantile_gather(source, shift, groups, found, buffer, total, work)) outcome = MEDIAN_CHANGED;
    }
    size_t offset = 0;
    for (size_t g = 0; outcome == MEDIAN_SELECTED && g < found; g++) {
        const quantile_group group = groups[g];
        median_range sub;
        median_key_range(buffer + offset, group.size, &sub);
        outcome = quantile_select_set((median_source){buffer + offset, group.size, false}, sub, ranks + group.first,
                                      group.ranks, base + group.below, keys + group.first, work);
        offset += group.size;
    }
    if (owned) free(buffer);
    free(groups);
    return outcome;
}

// Find the keys of the elements of the `count` ranks at `ranks`, ascending
// and distinct, counted from 0 in ascending order among the `n` doubles
// whose bits are at `x`, into `keys`. The first read is median_select's: the
// range, and whether the array is in order, when each rank is read from its
// place. Then quantile_select_set. Memory: 72 KB of work space, and buffers
// as long as the digits that hold the ranks.
static median_outcome quantile_select(const hk_any_u64 *x, size_t n, const size_t *ranks, size_t count,
                                      uint64_t *keys) {
    median_range range;
    bool in_order, ascending;
    if (!median_scan(x, n, &range, &in_order, &ascending)) return MEDIAN_HAS_NAN;
    if (in_order) {
        for (size_t i = 0; i < count; i++) {
            uint64_t bits;
            memcpy(&bits, x + (ascending ? ranks[i] : n - 1 - ranks[i]), sizeof bits);
            keys[i] = median_key(bits);
        }
        return MEDIAN_SELECTED;
    }
    quantile_work *work = malloc(sizeof *work);
    if (work == NULL) return MEDIAN_NO_MEMORY;
    const median_outcome outcome = quantile_select_set((median_source){x, n, true}, range, ranks, count, 0, keys, work);
    free(work);
    return outcome;
}

// True when the `n` doubles at `x` include a zero of each sign. Integer
// operations only.
static bool quantile_has_both_zeros(const hk_any_u64 *x, size_t n) {
    bool plus = false, minus = false;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, x + i, sizeof bits);
        plus |= bits == 0;
        minus |= bits == MEDIAN_KEY_TOP;
    }
    return plus && minus;
}

// True when `result`, the sum or difference of `a` and `b`, which are numbers
// or infinities, raised a flag NumPy reports: invalid, which gives a NaN, or
// overflow, an infinity from two finite numbers. A sum or difference that is
// tiny is exact, and raises no underflow.
static inline bool quantile_add_raises(double a, double b, double result) {
    return isnan(result) || (isinf(result) && isfinite(a) && isfinite(b));
}

// True when `result`, the product of `a` and `b`, which are numbers or
// infinities, may have raised a flag NumPy reports: invalid, overflow, or
// underflow, which a product that is tiny, or zero, from two non-zero finite
// factors may raise. Such a product counts whether or not it was exact, as
// in median_raises.
static inline bool quantile_multiply_raises(double a, double b, double result) {
    if (isnan(result)) return true;
    if (isinf(result)) return isfinite(a) && isfinite(b);
    return a != 0.0 && b != 0.0 && fabs(result) <= DBL_MIN;
}

// NumPy's _lerp(a, b, t) for one quantile into `result`: a + (b - a) * t,
// replaced by b - (b - a) * (1 - t) where t >= 0.5. NumPy computes the first
// for every quantile and the second product for every quantile too, using it
// only where t >= 0.5, so each of those is computed here, in its own
// statement: none may be fused into a multiply-add, which rounds once where
// NumPy rounds twice. clang fuses only inside one expression unless told
// otherwise, and gcc not at all under -std=c11; the pragma makes it explicit.
// False when one of them raises a flag NumPy reports, which makes the call
// NumPy's.
static bool quantile_lerp(double a, double b, double t, double *result) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const double difference = b - a;
    if (quantile_add_raises(b, a, difference)) HK_DECLINE(false);
    const double low_part = difference * t;
    if (quantile_multiply_raises(difference, t, low_part)) HK_DECLINE(false);
    double value = a + low_part;
    if (quantile_add_raises(a, low_part, value)) HK_DECLINE(false);
    // t lies in [0, n], so this is exact or inexact and raises nothing else.
    const double rest = 1.0 - t;
    const double high_part = difference * rest;
    if (quantile_multiply_raises(difference, rest, high_part)) HK_DECLINE(false);
    if (t >= 0.5) {
        value = b - high_part;
        if (quantile_add_raises(b, high_part, value)) HK_DECLINE(false);
    }
    *result = value;
    return true;
}

// Read one quantile, as np.asanyarray would hold it, into `value` and whether
// it is a whole number into `whole`: a Python float, an np.float64, or a
// Python int (not a bool) from 0 to `whole_max`, which as a quantile NumPy
// holds as int64. False for anything else, which is NumPy's.
static bool quantile_number(PyObject *item, long whole_max, double *value, bool *whole) {
    if (PyFloat_CheckExact(item)) {
        *value = PyFloat_AS_DOUBLE(item);
        *whole = false;
    } else if (Py_IS_TYPE(item, &PyDoubleArrType_Type)) {
        *value = PyArrayScalar_VAL(item, Double);
        *whole = false;
    } else if (PyLong_CheckExact(item)) {
        int overflow = 0;
        const long number = PyLong_AsLongAndOverflow(item, &overflow);
        if (overflow != 0 || number < 0 || number > whole_max) HK_DECLINE(false);
        *value = (double)number;
        *whole = true;
    } else {
        HK_DECLINE(false);
    }
    return true;
}

// Read the quantiles of a call into `q`: one as a number (quantile_number) or
// a zero-dimensional float64 array, or a sequence as a one-dimensional
// C-contiguous float64 array or a list or tuple of numbers, of 1 to
// QUANTILE_MAX_COUNT. For np.percentile (`percent`) each is divided by 100,
// as NumPy divides them. Each must then be from 0 to 1, where NumPy raises
// otherwise, and not subnormal unless it is zero, nor for np.percentile the
// smallest normal number: (n - 1) * q, or the division, could underflow,
// which NumPy reports under np.errstate. False for anything
// else, with nothing allocated.
static HK_TARGET_KERNEL_LEVEL bool quantile_gather_f32(median_source_f32 source, unsigned shift,
                                                       const quantile_group *groups, size_t count, uint32_t *out,
                                                       size_t total, quantile_work *work) {
    const size_t n = source.count;
    const size_t ways = n >= MEDIAN_WAYS_MIN_N ? MEDIAN_WAYS : 1;
    const size_t runs = count + 1;
    uint64_t *next = malloc(2 * ways * runs * sizeof *next);
    if (next == NULL) HK_DECLINE(false);
    uint64_t *end = next + ways * runs;
    memset(work->run, 0, sizeof work->run);
    size_t offset = 0;
    for (size_t w = 0; w < ways; w++) next[w * runs] = end[w * runs] = total;
    for (size_t g = 0; g < count; g++) {
        const size_t digit = groups[g].digit;
        work->run[digit] = (uint32_t)(g + 1);
        size_t others = 0;
        for (size_t w = 1; w < ways; w++) others += work->counts[w * MEDIAN_DIGITS + digit];
        for (size_t w = 0; w < ways; w++) {
            const size_t length = w == 0 ? groups[g].size - others : work->counts[w * MEDIAN_DIGITS + digit];
            next[w * runs + g + 1] = offset;
            offset += length;
            end[w * runs + g + 1] = offset;
        }
    }
    const uint32_t *run = work->run;
    size_t i = 0;
    for (; i + MEDIAN_F32_BLOCK <= n; i += MEDIAN_F32_BLOCK) {
        uint32_t keys[MEDIAN_F32_BLOCK], digits[MEDIAN_F32_BLOCK];
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k += MEDIAN_F32_LANES) {
            const median_u32xv key = median_source_keys_f32(source, i + k);
            const median_u32xv digit = (key >> shift) & (MEDIAN_DIGITS - 1);
            memcpy(keys + k, &key, sizeof key);
            memcpy(digits + k, &digit, sizeof digit);
        }
        for (size_t k = 0; k < MEDIAN_F32_BLOCK; k++) {
            const size_t at = (ways == 1 ? 0 : k * runs) + run[digits[k]];
            const uint64_t place = next[at], last = end[at];
            out[place < last ? place : last] = keys[k];
            next[at] = place + 1;
        }
    }
    for (; i < n; i++) {
        const uint32_t key = median_source_key_f32(source, i);
        const size_t at = run[median_digit_f32(key, shift)];
        const uint64_t place = next[at], last = end[at];
        out[place < last ? place : last] = key;
        next[at] = place + 1;
    }
    bool exact = true;
    for (size_t w = 0; w < ways; w++) {
        for (size_t r = 1; r < runs; r++) exact &= next[w * runs + r] == end[w * runs + r];
    }
    free(next);
    return exact;
}

static median_outcome quantile_select_set_f32(median_source_f32 source, median_range_f32 range, const size_t *ranks,
                                              size_t count, size_t base, uint32_t *keys, quantile_work *work) {
    if (range.low == range.high) {
        for (size_t i = 0; i < count; i++) keys[i] = range.low;
        return MEDIAN_SELECTED;
    }
    if (!source.raw && source.count <= MEDIAN_SORT_CANDIDATES) {
        uint32_t *set = (uint32_t *)source.elements;
        median_sort_keys_f32(set, source.count);
        for (size_t i = 0; i < count; i++) keys[i] = set[ranks[i] - base];
        return MEDIAN_SELECTED;
    }
    const unsigned varying = 32 - (unsigned)__builtin_clz(range.low ^ range.high);
    const unsigned shift = varying > MEDIAN_DIGIT_BITS ? varying - MEDIAN_DIGIT_BITS : 0;
    median_count_f32(source, shift, work->counts);
    quantile_group *groups = malloc(count * sizeof *groups);
    if (groups == NULL) return MEDIAN_NO_MEMORY;
    size_t found = 0, digit = 0, below = 0;
    for (size_t i = 0; i < count; i++) {
        const size_t rank = ranks[i] - base;
        while (below + work->counts[digit] <= rank) below += work->counts[digit++];
        if (found == 0 || groups[found - 1].digit != digit) {
            groups[found++] = (quantile_group){digit, below, work->counts[digit], i, 0};
        }
        groups[found - 1].ranks++;
    }
    median_outcome outcome = MEDIAN_SELECTED;
    uint32_t *buffer;
    bool owned;
    if (found == 1) {
        const size_t size = groups[0].size;
        owned = source.raw;
        buffer = owned ? malloc((size + MEDIAN_F32_BLOCK) * sizeof *buffer) : (uint32_t *)source.elements;
        if (buffer == NULL) outcome = MEDIAN_NO_MEMORY;
        else if (median_gather_f32(source, shift, groups[0].digit, buffer, size) != size) outcome = MEDIAN_CHANGED;
    } else {
        size_t total = 0;
        for (size_t g = 0; g < found; g++) total += groups[g].size;
        owned = true;
        buffer = malloc((total + 1) * sizeof *buffer);
        if (buffer == NULL) outcome = MEDIAN_NO_MEMORY;
        else if (!quantile_gather_f32(source, shift, groups, found, buffer, total, work)) outcome = MEDIAN_CHANGED;
    }
    size_t offset = 0;
    for (size_t g = 0; outcome == MEDIAN_SELECTED && g < found; g++) {
        const quantile_group group = groups[g];
        median_range_f32 sub;
        median_key_range_f32(buffer + offset, group.size, &sub);
        outcome = quantile_select_set_f32((median_source_f32){buffer + offset, group.size, false}, sub,
                                          ranks + group.first, group.ranks, base + group.below, keys + group.first,
                                          work);
        offset += group.size;
    }
    if (owned) free(buffer);
    free(groups);
    return outcome;
}

static median_outcome quantile_select_f32(const hk_any_u32 *x, size_t n, const size_t *ranks, size_t count,
                                          uint32_t *keys) {
    median_range_f32 range;
    bool in_order, ascending;
    if (!median_scan_f32(x, n, &range, &in_order, &ascending)) return MEDIAN_HAS_NAN;
    if (in_order) {
        for (size_t i = 0; i < count; i++) {
            uint32_t bits;
            memcpy(&bits, x + (ascending ? ranks[i] : n - 1 - ranks[i]), sizeof bits);
            keys[i] = median_key_f32(bits);
        }
        return MEDIAN_SELECTED;
    }
    quantile_work *work = malloc(sizeof *work);
    if (work == NULL) return MEDIAN_NO_MEMORY;
    const median_outcome outcome =
        quantile_select_set_f32((median_source_f32){x, n, true}, range, ranks, count, 0, keys, work);
    free(work);
    return outcome;
}

static bool quantile_has_both_zeros_f32(const hk_any_u32 *x, size_t n) {
    bool plus = false, minus = false;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, x + i, sizeof bits);
        plus |= bits == 0;
        minus |= bits == MEDIAN_F32_KEY_TOP;
    }
    return plus && minus;
}

static inline bool quantile_add_raises_f32(float a, float b, float result) {
    return isnan(result) || (isinf(result) && isfinite(a) && isfinite(b));
}

static inline bool quantile_multiply_raises_f32(float a, float b, float result) {
    if (isnan(result)) return true;
    if (isinf(result)) return isfinite(a) && isfinite(b);
    return a != 0.0f && b != 0.0f && fabsf(result) <= FLT_MIN;
}

static bool quantile_lerp_f32(float a, float b, float t, float *result) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float difference = b - a;
    if (quantile_add_raises_f32(b, a, difference)) HK_DECLINE(false);
    const float low_part = difference * t;
    if (quantile_multiply_raises_f32(difference, t, low_part)) HK_DECLINE(false);
    float value = a + low_part;
    if (quantile_add_raises_f32(a, low_part, value)) HK_DECLINE(false);
    const float rest = 1.0f - t;
    const float high_part = difference * rest;
    if (quantile_multiply_raises_f32(difference, rest, high_part)) HK_DECLINE(false);
    if (t >= 0.5f) {
        value = b - high_part;
        if (quantile_add_raises_f32(b, high_part, value)) HK_DECLINE(false);
    }
    *result = value;
    return true;
}

// NumPy's _lerp for float32 input with weak_q (Python float or int scalar):
// diff, t_f, rest_f and interpolation run in float32, while `t >= 0.5` is
// evaluated on the float64 weight `t`.
static bool quantile_lerp_f32_weak(float a, float b, double t, float *result) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float difference = b - a;
    if (quantile_add_raises_f32(b, a, difference)) HK_DECLINE(false);
    const double t_mag = fabs(t);
    if (t != 0.0 && (t_mag < (double)FLT_MIN || t_mag >= HK_FLOAT32_OVERFLOW)) HK_DECLINE(false);
    const float t_f = (float)t;
    const float low_part = difference * t_f;
    if (quantile_multiply_raises_f32(difference, t_f, low_part)) HK_DECLINE(false);
    float value = a + low_part;
    if (quantile_add_raises_f32(a, low_part, value)) HK_DECLINE(false);
    const double rest_d = 1.0 - t;
    const double rest_mag = fabs(rest_d);
    if (rest_d != 0.0 && (rest_mag < (double)FLT_MIN || rest_mag >= HK_FLOAT32_OVERFLOW)) HK_DECLINE(false);
    const float rest_f = (float)rest_d;
    const float high_part = difference * rest_f;
    if (quantile_multiply_raises_f32(difference, rest_f, high_part)) HK_DECLINE(false);
    if (t >= 0.5) {
        value = b - high_part;
        if (quantile_add_raises_f32(b, high_part, value)) HK_DECLINE(false);
    }
    *result = value;
    return true;
}

// NumPy's _lerp for float32 input with non-weak float64 q: diff_b_a is computed
// in float32 first, then promoted with a and b to float64 for interpolation.
static bool quantile_lerp_f32_to_f64(float a, float b, double t, double *result) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float diff_f32 = b - a;
    if (quantile_add_raises_f32(b, a, diff_f32)) HK_DECLINE(false);
    const double difference = (double)diff_f32;
    const double ad = (double)a, bd = (double)b;
    const double low_part = difference * t;
    if (quantile_multiply_raises(difference, t, low_part)) HK_DECLINE(false);
    double value = ad + low_part;
    if (quantile_add_raises(ad, low_part, value)) HK_DECLINE(false);
    const double rest = 1.0 - t;
    const double high_part = difference * rest;
    if (quantile_multiply_raises(difference, rest, high_part)) HK_DECLINE(false);
    if (t >= 0.5) {
        value = bd - high_part;
        if (quantile_add_raises(bd, high_part, value)) HK_DECLINE(false);
    }
    *result = value;
    return true;
}

// Set by prepare_quantile / prepare_percentile to match NumPy 2.3 vs 2.4+ scalar
// q casting for float32 inputs, NumPy 2.3 scalar Python int q interpolation,
// and NumPy <= 2.5 vs 2.6+ `_get_gamma`.
static bool quantile_f32_casts_scalar_q = false;
static bool quantile_int_q_interpolates = false;
static bool percentile_f32_casts_weak_q = false;
static bool quantile_gamma_uses_floor = false;

// NumPy 2.6 changed `_get_gamma` from `virtual_indexes - previous_indexes`
// (where `previous_indexes` is -1 at/past `n - 1` and integer 0 at -0.0) to
// `virtual_indexes - np.floor(virtual_indexes)`. On `np.array([-0.0])` with
// `q=0.0`, that flips the result of both `np.quantile` and `np.percentile`
// from -0.0 (NumPy <= 2.5) to +0.0 (NumPy >= 2.6).
static bool quantile_gamma_prepared = false;
static bool quantile_prepared = false;
static bool percentile_prepared = false;

static int probe_quantile_gamma_uses_floor(PyObject *object) {
    if (quantile_gamma_prepared) return 0;
    bool uses_floor = false;
    int status = 0;
    const npy_intp n = 1;
    PyObject *arr = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    PyObject *q = PyFloat_FromDouble(0.0);
    if (arr != NULL && q != NULL) {
        double *p = PyArray_DATA((PyArrayObject *)arr);
        p[0] = -0.0;
        PyObject *args[2] = {arr, q};
        PyObject *res = PyObject_Vectorcall(object, args, 2, NULL);
        if (res != NULL) {
            if (Py_IS_TYPE(res, &PyDoubleArrType_Type)) {
                uses_floor = !signbit(PyArrayScalar_VAL(res, Double));
            }
            Py_DECREF(res);
        } else if (PyErr_Occurred() && !hk_is_decline_error()) {
            status = -1;
        }
    } else if (PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    }
    Py_XDECREF(q);
    Py_XDECREF(arr);
    if (status == 0) {
        PyErr_Clear();
        quantile_gamma_uses_floor = uses_floor;
        quantile_gamma_prepared = true;
    }
    return status;
}

static int prepare_quantile(PyObject *object) {
    if (quantile_prepared) return 0;
    if (probe_quantile_gamma_uses_floor(object) != 0) return -1;
    bool casts = false;
    int status = 0;
    const npy_intp n = 2;
    PyObject *arr = PyArray_SimpleNew(1, &n, NPY_FLOAT);
    PyObject *q = PyArrayScalar_New(Float64);
    if (arr != NULL && q != NULL) {
        float *p = PyArray_DATA((PyArrayObject *)arr);
        p[0] = 1.0f;
        p[1] = 2.0f;
        PyArrayScalar_ASSIGN(q, Float64, 0.3);
        PyObject *args[2] = {arr, q};
        PyObject *res = PyObject_Vectorcall(object, args, 2, NULL);
        if (res != NULL) {
            casts = Py_IS_TYPE(res, &PyFloat32ArrType_Type);
            Py_DECREF(res);
        } else if (PyErr_Occurred() && !hk_is_decline_error()) {
            status = -1;
        }
    } else if (PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    }
    Py_XDECREF(q);
    Py_XDECREF(arr);
    // NumPy 2.3 converts a scalar Python int q (0 or 1) to float and
    // interpolates rather than taking the endpoint directly as NumPy 2.4+ does.
    // On [-1.0, -0.0] at q=1, interpolating yields +0.0 whereas taking the
    // endpoint yields -0.0 (with no warning emitted).
    bool int_interpolates = false;
    if (status == 0) {
        PyObject *arr2 = PyArray_SimpleNew(1, &n, NPY_DOUBLE);
        PyObject *q_int = PyLong_FromLong(1);
        if (arr2 != NULL && q_int != NULL) {
            double *p2 = PyArray_DATA((PyArrayObject *)arr2);
            p2[0] = -1.0;
            p2[1] = -0.0;
            PyObject *args2[2] = {arr2, q_int};
            PyObject *res2 = PyObject_Vectorcall(object, args2, 2, NULL);
            if (res2 != NULL) {
                if (Py_IS_TYPE(res2, &PyDoubleArrType_Type)) {
                    int_interpolates = !signbit(PyArrayScalar_VAL(res2, Double));
                }
                Py_DECREF(res2);
            } else if (PyErr_Occurred() && !hk_is_decline_error()) {
                status = -1;
            }
        } else if (PyErr_Occurred() && !hk_is_decline_error()) {
            status = -1;
        }
        Py_XDECREF(q_int);
        Py_XDECREF(arr2);
    }
    if (status == 0) {
        PyErr_Clear();
        quantile_f32_casts_scalar_q = casts;
        quantile_int_q_interpolates = int_interpolates;
        quantile_prepared = true;
    }
    return status;
}

static int prepare_percentile(PyObject *object) {
    if (percentile_prepared) return 0;
    if (probe_quantile_gamma_uses_floor(object) != 0) return -1;
    bool casts = false;
    int status = 0;
    const npy_intp n = 49;
    PyObject *arr = PyArray_SimpleNew(1, &n, NPY_FLOAT);
    PyObject *q = PyFloat_FromDouble(30.0);
    if (arr != NULL && q != NULL) {
        float *p = PyArray_DATA((PyArrayObject *)arr);
        for (npy_intp i = 0; i < n; i++) p[i] = (float)i;
        PyObject *args[2] = {arr, q};
        PyObject *res = PyObject_Vectorcall(object, args, 2, NULL);
        if (res != NULL) {
            if (Py_IS_TYPE(res, &PyFloat32ArrType_Type)) {
                const float expected_cast = 48.0f * (30.0f / 100.0f);
                casts = PyArrayScalar_VAL(res, Float32) == expected_cast;
            }
            Py_DECREF(res);
        } else if (PyErr_Occurred() && !hk_is_decline_error()) {
            status = -1;
        }
    } else if (PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    }
    Py_XDECREF(q);
    Py_XDECREF(arr);
    if (status == 0) {
        PyErr_Clear();
        percentile_f32_casts_weak_q = casts;
        percentile_prepared = true;
    }
    return status;
}

static bool quantile_read(PyObject *given, bool percent, bool input_f32, quantile_q *q) {
    const long whole_max = percent ? PERCENTILE_WHOLE_MAX : QUANTILE_WHOLE_MAX;
    PyObject *const *items = NULL;
    const hk_any_f64 *numbers = NULL;
    const hk_any_f32 *f32_numbers = NULL;
    float f32_scalar = 0.0f;
    size_t count;
    q->weak_q = false;
    q->q_is_f32 = false;
    if (PyList_CheckExact(given) || PyTuple_CheckExact(given)) {
        const Py_ssize_t length = PySequence_Fast_GET_SIZE(given);
        if (length < 1 || length > QUANTILE_MAX_COUNT) HK_DECLINE(false);
        items = PySequence_Fast_ITEMS(given);
        count = (size_t)length;
        q->dims = 1;
    } else if (hk_is_plain_array(given)) {
        PyArrayObject *array = (PyArrayObject *)given;
        if (PyArray_NDIM(array) > 1) HK_DECLINE(false);
        if (input_f32 && hk_is_flat_or_0d(given, NPY_FLOAT)) {
            const npy_intp length = PyArray_SIZE(array);
            if (length < 1 || length > QUANTILE_MAX_COUNT) HK_DECLINE(false);
            f32_numbers = PyArray_DATA(array);
            count = (size_t)length;
            q->dims = PyArray_NDIM(array);
            q->q_is_f32 = true;
        } else if (hk_is_flat_or_0d(given, NPY_DOUBLE)) {
            const npy_intp length = PyArray_SIZE(array);
            if (length < 1 || length > QUANTILE_MAX_COUNT) HK_DECLINE(false);
            numbers = PyArray_DATA(array);
            count = (size_t)length;
            q->dims = PyArray_NDIM(array);
        } else {
            HK_DECLINE(false);
        }
    } else if (input_f32 && Py_IS_TYPE(given, &PyFloat32ArrType_Type)) {
        f32_scalar = PyArrayScalar_VAL(given, Float32);
        f32_numbers = &f32_scalar;
        count = 1;
        q->dims = 0;
        q->q_is_f32 = true;
    } else if (input_f32 && !percent && quantile_f32_casts_scalar_q &&
               (PyFloat_CheckExact(given) || Py_IS_TYPE(given, &PyFloat64ArrType_Type))) {
        double given_value;
        bool whole;
        if (!quantile_number(given, whole_max, &given_value, &whole)) HK_DECLINE(false);
        const double mag = fabs(given_value);
        if (given_value != 0.0 && (mag < (double)FLT_MIN || mag >= HK_FLOAT32_OVERFLOW)) HK_DECLINE(false);
        f32_scalar = (float)given_value;
        f32_numbers = &f32_scalar;
        count = 1;
        q->dims = 0;
        q->q_is_f32 = true;
    } else if (input_f32 && percent && percentile_f32_casts_weak_q &&
               (PyFloat_CheckExact(given) || PyLong_CheckExact(given))) {
        double given_value;
        bool whole;
        if (!quantile_number(given, whole_max, &given_value, &whole)) HK_DECLINE(false);
        const double mag = fabs(given_value);
        if (given_value != 0.0 && (mag < (double)FLT_MIN || mag >= HK_FLOAT32_OVERFLOW)) HK_DECLINE(false);
        f32_scalar = (float)given_value;
        f32_numbers = &f32_scalar;
        count = 1;
        q->dims = 0;
        q->q_is_f32 = true;
    } else {
        items = &given;
        count = 1;
        q->dims = 0;
        q->weak_q = PyFloat_CheckExact(given) || PyLong_CheckExact(given);
    }
    q->values = malloc(count * sizeof q->values[0]);
    if (q->values == NULL) HK_DECLINE(false);
    q->count = count;
    bool all_whole = numbers == NULL && f32_numbers == NULL;
    size_t i = 0;
    for (; i < count; i++) {
        if (f32_numbers != NULL) {
            const float given_f32 = f32_numbers[i];
            const float value_f32 = percent ? given_f32 / 100.0f : given_f32;
            if (isnan(value_f32) || value_f32 < 0.0f || value_f32 > 1.0f) break;
            if (given_f32 != 0.0f && (percent ? fabsf(value_f32) <= FLT_MIN : fabsf(value_f32) < FLT_MIN)) break;
            q->values[i] = (double)value_f32;
            continue;
        }
        double given_value;
        bool whole = false;
        if (numbers != NULL) given_value = numbers[i];
        else if (!quantile_number(items[i], whole_max, &given_value, &whole)) break;
        all_whole &= whole;
        const double value = percent ? given_value / PERCENT : given_value;
        if (isnan(value) || value < 0.0 || value > 1.0) break;
        if (given_value != 0.0 && (percent ? fabs(value) <= DBL_MIN : fabs(value) < DBL_MIN)) break;
        q->values[i] = value;
    }
    if (i < count) {
        free(q->values);
        HK_DECLINE(false);
    }
    q->whole = all_whole && !percent && !(quantile_int_q_interpolates && q->dims == 0 && q->weak_q);
    return true;
}

// Whether `axis` asks for the quantiles of every element of `x`: absent or
// None, or a Python int naming an axis of `x` when every other axis has
// length 1, as pandas asks for those of a column: np.quantile(values, q,
// axis=1, method='linear') on values of shape (1, n). Into `ones`, the axes
// of length 1 NumPy keeps in the result: none for None, every axis but the
// one named for an int.
static bool quantile_axis(PyArrayObject *x, PyObject *axis, int *ones) {
    if (axis == NULL || axis == Py_None) {
        *ones = 0;
        return true;
    }
    if (!PyLong_CheckExact(axis)) HK_DECLINE(false);
    int overflow = 0;
    long named = PyLong_AsLongAndOverflow(axis, &overflow);
    const int ndim = PyArray_NDIM(x);
    if (overflow != 0 || named < -ndim || named >= ndim) HK_DECLINE(false);
    if (named < 0) named += ndim;
    for (int d = 0; d < ndim; d++) {
        if (d != named && PyArray_DIM(x, d) != 1) HK_DECLINE(false);
    }
    *ones = ndim - 1;
    return true;
}

// Order two ranks for qsort.
static int quantile_compare_ranks(const void *a, const void *b) {
    const size_t first = *(const size_t *)a, second = *(const size_t *)b;
    return (first > second) - (first < second);
}

// The index of `rank` among the `count` ascending ranks at `ranks`, which
// hold it.
static size_t quantile_find(const size_t *ranks, size_t count, size_t rank) {
    size_t low = 0, high = count - 1;
    while (low < high) {
        const size_t middle = low + (high - low) / 2;
        if (ranks[middle] < rank) low = middle + 1;
        else high = middle;
    }
    return low;
}

// The ranks and weight of each quantile of `q` among `n` elements, into
// `points`, as NumPy's _quantile computes them for the method 'linear'.
static void quantile_points(const quantile_q *q, size_t n, quantile_point *points) {
    // NumPy's (n - 1) * q: a Python int times float64, which NumPy converts
    // to float64 first, exactly for any n below 2^53.
    const double last = (double)(n - 1);
    for (size_t i = 0; i < q->count; i++) {
        if (q->whole) {
            // int64 arithmetic: the rank itself.
            points[i].low = points[i].high = q->values[i] == 0.0 ? 0 : n - 1;
            points[i].gamma = 0.0;
            continue;
        }
        const double virtual_index = last * q->values[i];
        // _get_indexes: at or past the last rank both neighbours are the
        // last element. For _get_gamma, NumPy <= 2.5 subtracts -1 there and
        // intp floor otherwise (so -0.0 - 0 is -0.0); NumPy 2.6+ subtracts
        // np.floor(virtual_index) directly (so both 0.0 - 0.0 and -0.0 - (-0.0)
        // are +0.0).
        double previous;
        if (virtual_index >= last) {
            points[i].low = points[i].high = n - 1;
            previous = -1.0;
        } else {
            points[i].low = (size_t)floor(virtual_index);
            points[i].high = points[i].low + 1;
            previous = (double)points[i].low;
        }
        points[i].gamma = quantile_gamma_uses_floor ? virtual_index - floor(virtual_index)
                                                    : virtual_index - previous;
    }
}

static bool quantile_values_with(const double *data, size_t n, const quantile_q *q, quantile_point *points,
                                 size_t *ranks, uint64_t *keys, double *results);

// The quantiles of `q` among the `n` doubles at `data` into `results`, by
// the selection and NumPy's arithmetic. False for a call that is NumPy's.
// The interpreter lock is released from HK_NOGIL_MIN_N elements for the
// selection, which stays inside its own buffers whatever another thread
// writes to the array meanwhile.
static bool quantile_values(const double *data, size_t n, const quantile_q *q, double *results) {
    const size_t count = q->count;
    quantile_point *points = malloc(count * sizeof *points);
    size_t *ranks = malloc(2 * count * sizeof *ranks);
    uint64_t *keys = malloc(2 * count * sizeof *keys);
    const bool done = points != NULL && ranks != NULL && keys != NULL &&
                      quantile_values_with(data, n, q, points, ranks, keys, results);
    free(points);
    free(ranks);
    free(keys);
    return done;
}

// The quantiles of `q` among the `n` doubles at `data` into `results`, with
// `points` for q->count points, and `ranks` and `keys` for twice as many
// ranks and keys. See quantile_values.
static bool quantile_values_with(const double *data, size_t n, const quantile_q *q, quantile_point *points,
                                 size_t *ranks, uint64_t *keys, double *results) {
    const size_t count = q->count;
    quantile_points(q, n, points);
    for (size_t i = 0; i < count; i++) {
        ranks[2 * i] = points[i].low;
        ranks[2 * i + 1] = points[i].high;
    }
    qsort(ranks, 2 * count, sizeof *ranks, quantile_compare_ranks);
    size_t distinct = 1;
    for (size_t i = 1; i < 2 * count; i++) {
        if (ranks[i] != ranks[distinct - 1]) ranks[distinct++] = ranks[i];
    }
    median_outcome outcome;
    HK_BEGIN_NOGIL(n)
    outcome = quantile_select((const hk_any_u64 *)data, n, ranks, distinct, keys);
    HK_END_NOGIL
    if (outcome != MEDIAN_SELECTED) HK_DECLINE(false);
    bool zero = false, raises = false;
    for (size_t i = 0; i < count && !raises; i++) {
        const double low = median_value(keys[quantile_find(ranks, distinct, points[i].low)]);
        const double high = median_value(keys[quantile_find(ranks, distinct, points[i].high)]);
        zero |= low == 0.0 || high == 0.0;
        if (q->whole) results[i] = low;
        else raises = !quantile_lerp(low, high, points[i].gamma, &results[i]);
    }
    // The arithmetic may have raised the precision flag, which NumPy's own
    // loops leave clear; a call passed on leaves the flags to NumPy, whose
    // ufuncs clear them before they compute.
    hk_clear_float_flags();
    return !raises && !(zero && quantile_has_both_zeros((const hk_any_u64 *)data, n));
}

// np.quantile(x, q) or, for `percent`, np.percentile(x, q), with the
// arguments as written. Returns what NumPy returns: an np.float64 for one
// quantile of the whole array, else a new float64 array of the quantiles'
// shape followed by the axes of length 1 NumPy keeps. NULL with no exception
// set for a call that is NumPy's.
// Compute virtual indexes and weights for float32 q against float32 input.
static void quantile_points_f32(const quantile_q *q, size_t n, quantile_point *points) {
    const float last = (float)(n - 1);
    for (size_t i = 0; i < q->count; i++) {
        const float virtual_index = last * (float)q->values[i];
        double previous;
        if (virtual_index >= last) {
            points[i].low = points[i].high = n - 1;
            previous = -1.0;
        } else {
            points[i].low = (size_t)floorf(virtual_index);
            points[i].high = points[i].low + 1;
            previous = (double)points[i].low;
        }
        // NumPy <= 2.5 subtracts intp (promoting to float64) then casts back
        // to float32; NumPy 2.6+ subtracts floorf(virtual_index) directly.
        points[i].gamma = quantile_gamma_uses_floor ? (double)(virtual_index - floorf(virtual_index))
                                                    : (double)(float)((double)virtual_index - previous);
    }
}

static bool quantile_values_f32_with(const float *data, size_t n, const quantile_q *q, quantile_point *points,
                                     size_t *ranks, uint32_t *keys, void *results, bool out_f32) {
    const size_t count = q->count;
    if (q->q_is_f32) quantile_points_f32(q, n, points);
    else quantile_points(q, n, points);
    for (size_t i = 0; i < count; i++) {
        ranks[2 * i] = points[i].low;
        ranks[2 * i + 1] = points[i].high;
    }
    qsort(ranks, 2 * count, sizeof *ranks, quantile_compare_ranks);
    size_t distinct = 1;
    for (size_t i = 1; i < 2 * count; i++) {
        if (ranks[i] != ranks[distinct - 1]) ranks[distinct++] = ranks[i];
    }
    median_outcome outcome;
    HK_BEGIN_NOGIL(n)
    outcome = quantile_select_f32((const hk_any_u32 *)data, n, ranks, distinct, keys);
    HK_END_NOGIL
    if (outcome != MEDIAN_SELECTED) HK_DECLINE(false);
    bool zero = false, raises = false;
    float *rf = out_f32 ? (float *)results : NULL;
    double *rd = out_f32 ? NULL : (double *)results;
    for (size_t i = 0; i < count && !raises; i++) {
        const float low = median_value_f32(keys[quantile_find(ranks, distinct, points[i].low)]);
        const float high = median_value_f32(keys[quantile_find(ranks, distinct, points[i].high)]);
        zero |= low == 0.0f || high == 0.0f;
        if (q->whole) rf[i] = low;
        else if (q->q_is_f32) raises = !quantile_lerp_f32(low, high, (float)points[i].gamma, &rf[i]);
        else if (q->weak_q) raises = !quantile_lerp_f32_weak(low, high, points[i].gamma, &rf[i]);
        else raises = !quantile_lerp_f32_to_f64(low, high, points[i].gamma, &rd[i]);
    }
    hk_clear_float_flags();
    return !raises && !(zero && quantile_has_both_zeros_f32((const hk_any_u32 *)data, n));
}

static bool quantile_values_f32(const float *data, size_t n, const quantile_q *q, void *results, bool out_f32) {
    const size_t count = q->count;
    quantile_point *points = malloc(count * sizeof *points);
    size_t *ranks = malloc(2 * count * sizeof *ranks);
    uint32_t *keys = malloc(2 * count * sizeof *keys);
    const bool done = points != NULL && ranks != NULL && keys != NULL &&
                      quantile_values_f32_with(data, n, q, points, ranks, keys, results, out_f32);
    free(points);
    free(ranks);
    free(keys);
    return done;
}

static HK_NOINLINE PyObject *try_quantile(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool percent) {
    if (hk_ftz_enabled()) HK_DECLINE(NULL);
    PyObject *bound[Q_PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, QUANTILE_PARAMETER_NAMES, Q_PARAMETERS, QUANTILE_MAX_POSITIONAL,
                           bound)) {
        HK_DECLINE(NULL);
    }
    if (bound[Q_A] == NULL || bound[Q_Q] == NULL) HK_DECLINE(NULL);
    const bool input_f32 = hk_is_flat(bound[Q_A], NPY_FLOAT);
    if (!input_f32 && !hk_is_flat(bound[Q_A], NPY_DOUBLE)) HK_DECLINE(NULL);
    PyObject *method = bound[Q_METHOD];
    if (method != NULL && !(PyUnicode_CheckExact(method) && hk_text_is(method, QUANTILE_METHOD))) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)bound[Q_A];
    const npy_intp n = PyArray_SIZE(x);
    if (n < 1 || n > MEDIAN_F64_MAX_N) HK_DECLINE(NULL);
    int ones;
    if (!quantile_axis(x, bound[Q_AXIS], &ones)) HK_DECLINE(NULL);
    quantile_q q;
    if (!quantile_read(bound[Q_Q], percent, input_f32, &q)) HK_DECLINE(NULL);
    if (input_f32 && q.q_is_f32 && n - 1 > HK_EXACT_FLOAT32_INT_LIMIT) {
        free(q.values);
        HK_DECLINE(NULL);
    }
    const bool out_f32 = input_f32 && (q.whole || q.weak_q || q.q_is_f32);
    const int out_type = out_f32 ? NPY_FLOAT : NPY_DOUBLE;
    const size_t out_elem = out_f32 ? sizeof(float) : sizeof(double);
    PyObject *result = NULL;
    double single_d;
    float single_f;
    void *single_ptr = out_f32 ? (void *)&single_f : (void *)&single_d;
    void *results = q.dims + ones == 0 ? single_ptr : malloc(q.count * out_elem);
    const bool ok = results != NULL &&
                    (input_f32 ? quantile_values_f32(PyArray_DATA(x), (size_t)n, &q, results, out_f32)
                               : quantile_values(PyArray_DATA(x), (size_t)n, &q, (double *)results));
    if (ok) {
        if (q.dims + ones == 0) {
            result = hk_scalar(out_type, single_ptr);
        } else {
            npy_intp shape[NPY_MAXDIMS];
            int dims = 0;
            if (q.dims == 1) shape[dims++] = (npy_intp)q.count;
            for (int d = 0; d < ones; d++) shape[dims++] = 1;
            result = out_type == PyArray_TYPE(x)
                ? new_array_like_dtype(dims, shape, x, out_type)
                : PyArray_SimpleNew(dims, shape, out_type);
            if (result == NULL) PyErr_Clear();
            else memcpy(PyArray_DATA((PyArrayObject *)result), results, q.count * out_elem);
        }
    }
    if (results != single_ptr) free(results);
    free(q.values);
    if (result != NULL) {
        const hk_kernel k = input_f32 ? (percent ? HK_PERCENTILE_F32 : HK_QUANTILE_F32)
                                      : (percent ? HK_PERCENTILE_F64 : HK_QUANTILE_F64);
        hk_take(k);
    }
    return result;
}

// np.quantile(x, q) and np.percentile(x, q): the binding's selection when the
// call is one, NumPy otherwise. Every call not taken is counted.
static PyObject *call_quantile(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_quantile(args, PyVectorcall_NARGS(nargsf), kwnames, false);
    if (result != NULL) return result;
    hk_pass(HK_OP_QUANTILE);
    return functions[F_QUANTILE].original(callable, args, nargsf, kwnames);
}

static PyObject *call_percentile(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_quantile(args, PyVectorcall_NARGS(nargsf), kwnames, true);
    if (result != NULL) return result;
    hk_pass(HK_OP_PERCENTILE);
    return functions[F_PERCENTILE].original(callable, args, nargsf, kwnames);
}

// ----------------------------------------------------- bottleneck's nanmedian
//
// bn.nanmedian(x) is the median of the numbers among the elements, the NaNs
// left out (bottleneck's reduce_template.c, NANMEDIAN and EVEN_ODD): it copies
// them to a buffer, partitions it around the middle, and returns the middle
// element, or 0.5 * (upper + lower) for an even count, as a Python float; NaN
// when there is no number. That is a function of the sorted numbers, so the
// selection gives the same bits, with one exception sent to bottleneck: a
// zero in the middle when the numbers hold zeros of both signs, as which one
// its partition leaves there is its own. bottleneck checks no flag, so
// nothing else is. The hook is in hook_bottleneck.c.

// The bits of the NaN bottleneck returns when every element is a NaN: its
// BN_NAN, a float quiet NaN widened to double.
#define BOTTLENECK_NAN_BITS ((uint64_t)0x7ff8000000000000ULL)

// Copy the keys of the numbers among the `n` doubles whose bits are at `x` to
// `out`, which holds n, leaving out the NaNs, and return how many there are.
// Each key is written to the next free place, which advances only past a
// number: no branch on the elements, and no write past the element read.
static HK_TARGET_KERNEL_LEVEL size_t nanmedian_numbers(const hk_any_u64 *x, size_t n, uint64_t *out) {
    size_t kept = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, x + i, sizeof bits);
        const uint64_t key = median_key(bits);
        out[kept] = key;
        kept += key >= MEDIAN_KEY_MINUS_INF && key <= MEDIAN_KEY_PLUS_INF;
    }
    return kept;
}

// The two middle keys of the numbers among the `n` doubles whose bits are at
// `x`, which hold a NaN, into `keys`, and their count into `count`: a copy of
// the numbers' keys, and median_select_set over it. A count of 0 leaves
// `keys` unset.
static median_outcome nanmedian_select(const hk_any_u64 *x, size_t n, size_t *count, uint64_t keys[2]) {
    uint64_t *numbers = malloc(n * sizeof *numbers);
    if (numbers == NULL) return MEDIAN_NO_MEMORY;
    const size_t m = nanmedian_numbers(x, n, numbers);
    *count = m;
    median_outcome outcome = MEDIAN_SELECTED;
    if (m > 0) {
        size_t ranks[2] = {(m - 1) / 2, m / 2};
        median_range range;
        median_key_range(numbers, m, &range);
        outcome = median_select_set((median_source){numbers, m, false}, range, ranks, keys);
    }
    free(numbers);
    return outcome;
}

bool hk_nanmedian_f64(const double *data, size_t n, double *median) {
    if (hk_ftz_enabled()) HK_DECLINE(false);
    if (n < 1 || n > (size_t)MEDIAN_F64_MAX_N) HK_DECLINE(false);
    size_t ranks[2] = {(n - 1) / 2, n / 2};
    uint64_t keys[2];
    // The numbers among the elements: all of them unless the first selection
    // finds a NaN.
    size_t count = n;
    median_outcome outcome;
    HK_BEGIN_NOGIL(n)
    outcome = median_select((const hk_any_u64 *)data, n, ranks, keys);
    if (outcome == MEDIAN_HAS_NAN) outcome = nanmedian_select((const hk_any_u64 *)data, n, &count, keys);
    HK_END_NOGIL
    if (outcome != MEDIAN_SELECTED) HK_DECLINE(false);
    if (count == 0) {
        const uint64_t bits = BOTTLENECK_NAN_BITS;
        memcpy(median, &bits, sizeof *median);
        return true;
    }
    const double lower = median_value(keys[0]), upper = median_value(keys[1]);
    if ((lower == 0.0 || upper == 0.0) && quantile_has_both_zeros((const hk_any_u64 *)data, n)) HK_DECLINE(false);
    // bottleneck's arithmetic, in its order: the upper middle element plus
    // the largest below it, times 0.5. It raises flags as it pleases and
    // checks none; they are cleared, as the binding leaves them.
    *median = count % 2 ? lower : 0.5 * (upper + lower);
    hk_clear_float_flags();
    return true;
}

// ------------------------------------------------------------------ unique

// The widest range of values np.unique's kernel is always given, whatever the
// element count: 256 values, whose table of int64 is the 2 KB a hook keeps on
// the stack. Above it a range is taken only while it is no wider than the
// array is long, so that the table costs at most about one more pass over as
// many bytes as the array has. See docs/unique-design.md.
#define UNIQUE_FREE_SPAN ((npy_intp)(HK_STACK_SCRATCH_BYTES / sizeof(int64_t)))

// The range scan of np.unique keeps UNIQUE_SCAN_VECTORS running minima and
// as many maxima, in vectors of the compiler's vector types: 16 bytes, NEON's
// width, on ARM64 and 32, AVX2's, on x86-64. Comparing 64-bit lanes and
// selecting is one cmgt and one bsl per two elements on ARM64, and one
// vpcmpgtq and one vpblendvb per four on x86-64. Several independent chains
// leave the loop bound by its loads rather than by the latency of one.
#if defined(__aarch64__)
#define UNIQUE_SCAN_VECTOR_BYTES 16
#else
#define UNIQUE_SCAN_VECTOR_BYTES 32
#endif
#define UNIQUE_SCAN_VECTORS 4
typedef int64_t unique_i64xv __attribute__((vector_size(UNIQUE_SCAN_VECTOR_BYTES)));
// Elements of one vector, and of the array one step of the scan reads.
#define UNIQUE_SCAN_LANES (UNIQUE_SCAN_VECTOR_BYTES / sizeof(int64_t))
#define UNIQUE_SCAN_STEP (UNIQUE_SCAN_VECTORS * UNIQUE_SCAN_LANES)

// The smallest and the largest of the `n` int64 elements at `x`, n >= 1,
// into `smallest` and `largest`. No branch on the data. The last step ends at
// n and overlaps the one before it, which a minimum and a maximum do not
// mind; fewer elements than a step are read one at a time. The vectors are
// loaded with memcpy, which the compiler turns into unaligned loads, and a
// lane is chosen with a mask, which it turns into a select (bsl, vpblendvb).
static HK_TARGET_KERNEL_LEVEL void unique_range(const hk_any_i64 *x, size_t n, int64_t *smallest, int64_t *largest) {
    int64_t lo = x[0], hi = x[0];
    if (n >= UNIQUE_SCAN_STEP) {
        unique_i64xv low[UNIQUE_SCAN_VECTORS], high[UNIQUE_SCAN_VECTORS];
        for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
            memcpy(&low[k], x + k * UNIQUE_SCAN_LANES, sizeof low[k]);
            high[k] = low[k];
        }
        for (size_t i = 0;; i += UNIQUE_SCAN_STEP) {
            if (i > n - UNIQUE_SCAN_STEP) i = n - UNIQUE_SCAN_STEP;
            for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
                unique_i64xv v;
                memcpy(&v, x + i + k * UNIQUE_SCAN_LANES, sizeof v);
                const unique_i64xv below = (unique_i64xv)(v < low[k]), above = (unique_i64xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (i == n - UNIQUE_SCAN_STEP) break;
        }
        for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < UNIQUE_SCAN_LANES; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        for (size_t i = 1; i < n; i++) {
            lo = x[i] < lo ? x[i] : lo;
            hi = x[i] > hi ? x[i] : hi;
        }
    }
    *smallest = lo;
    *largest = hi;
}

// Reads the `n` int64 elements at `x`, n >= 1, for their smallest and
// largest, with the lock released from HK_NOGIL_MIN_N elements. True when the
// range between them is narrow (UNIQUE_FREE_SPAN): then `smallest` is the
// first value of the range and `span` its number of values.
static bool unique_narrow_range(const hk_any_i64 *x, npy_intp n, int64_t *smallest, npy_intp *span) {
    int64_t largest;
    {
        HK_BEGIN_NOGIL(n)
        unique_range(x, (size_t)n, smallest, &largest);
        HK_END_NOGIL
    }
    // The width of the range less one, in unsigned arithmetic, where it
    // cannot overflow: at most 2^64 - 1.
    const uint64_t width = (uint64_t)largest - (uint64_t)*smallest;
    const npy_intp limit = n > UNIQUE_FREE_SPAN ? n : UNIQUE_FREE_SPAN;
    if (width >= (uint64_t)limit) HK_DECLINE(false);
    *span = (npy_intp)width + 1;
    return true;
}

// np.unique(x) for an int64 array `x`, of any shape and at least one element,
// C-contiguous: the unique_i64 kernel. Returns a new reference, or NULL with
// no exception set for a call that is NumPy's.
//
// For an integer array every NumPy release from 2.3 answers this call with a
// new one-dimensional array of the array's element type holding each
// distinct element once, in ascending order: the hash path of _unique1d
// sorts its result, and the sort path finds it in order. The array is read
// once for its smallest and largest element. When the range between them is
// narrow (UNIQUE_FREE_SPAN), the kernel marks the values present in a buffer
// of one int64 per value of the range and writes the distinct values to its
// front; they are copied into the result. A wide range is NumPy's, which then
// costs it one read of the array more.
//
// The lock is released for the scan and the kernel from HK_NOGIL_MIN_N
// elements. The kernel ignores elements outside the range it is given, so a
// thread that writes the array between the two reads can change the values
// found, never make the kernel write outside its buffer.
static HK_NOINLINE PyObject *unique_values(PyArrayObject *x) {
    const npy_intp n = PyArray_SIZE(x);
    const hk_any_i64 *data = PyArray_DATA(x);
    int64_t smallest;
    npy_intp span;
    if (!unique_narrow_range(data, n, &smallest, &span)) HK_DECLINE(NULL);

    int64_t on_stack[UNIQUE_FREE_SPAN];
    int64_t *table = span <= UNIQUE_FREE_SPAN ? on_stack : malloc((size_t)span * sizeof(int64_t));
    if (table == NULL) HK_DECLINE(NULL);
    npy_intp count;
    {
        HK_BEGIN_NOGIL(n)
        // The kernel is assembly and reads any address (see hk_any_i64).
        count = (npy_intp)unique_i64((const int64_t *)data, table, (size_t)n, smallest, (size_t)span);
        HK_END_NOGIL
    }
    PyObject *result = new_array_like_dtype(1, &count, x, PyArray_TYPE(x));
    if (result != NULL) memcpy(PyArray_DATA((PyArrayObject *)result), table, (size_t)count * sizeof(int64_t));
    if (table != on_stack) free(table);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(HK_UNIQUE_I64);
    return result;
}

// Minimum element count for the wide-range radix np.unique path.
#define UNIQUE_RADIX_MIN_N 256
// Evenly-spaced sample size used to gate plain/counts wide-range radix unique.
// Calibrated on Apple Silicon (M1 Pro): NumPy's hash table beats radix sort
// up to ~2000-3000 distinct values on 1M int64/int32 arrays, while radix sort
// wins from ~5000+ distinct values (and up to 55x-63x on full-range random).
// With 256 samples and threshold 248 (at most 8 duplicates), acceptance is
// 0.00 for <= 1000 distinct, 0.01 at 2000, 0.79 at 5000, 0.99 at 10000, and
// 1.00 for >= 50000 (or any array of size 256 with all distinct elements).
#define UNIQUE_RADIX_SAMPLE 256
// Minimum distinct count in the sample before plain/counts takes radix sort.
#define UNIQUE_RADIX_MIN_DISTINCT 248
// Open-addressed hash set capacity for unique_sample_high_* (2x sample size).
#define UNIQUE_RADIX_HASH_SIZE 512

typedef int32_t unique_i32xv __attribute__((vector_size(UNIQUE_SCAN_VECTOR_BYTES)));
#define UNIQUE_SCAN_LANES_I32 (UNIQUE_SCAN_VECTOR_BYTES / sizeof(int32_t))
#define UNIQUE_SCAN_STEP_I32 (UNIQUE_SCAN_VECTORS * UNIQUE_SCAN_LANES_I32)

static HK_TARGET_KERNEL_LEVEL void unique_range_i32(const hk_any_i32 *x, size_t n, int32_t *smallest,
                                                    int32_t *largest) {
    int32_t lo = x[0], hi = x[0];
    if (n >= UNIQUE_SCAN_STEP_I32) {
        unique_i32xv low[UNIQUE_SCAN_VECTORS], high[UNIQUE_SCAN_VECTORS];
        for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
            memcpy(&low[k], x + k * UNIQUE_SCAN_LANES_I32, sizeof low[k]);
            high[k] = low[k];
        }
        for (size_t i = 0;; i += UNIQUE_SCAN_STEP_I32) {
            if (i > n - UNIQUE_SCAN_STEP_I32) i = n - UNIQUE_SCAN_STEP_I32;
            for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
                unique_i32xv v;
                memcpy(&v, x + i + k * UNIQUE_SCAN_LANES_I32, sizeof v);
                const unique_i32xv below = (unique_i32xv)(v < low[k]), above = (unique_i32xv)(v > high[k]);
                low[k] = (v & below) | (low[k] & ~below);
                high[k] = (v & above) | (high[k] & ~above);
            }
            if (i == n - UNIQUE_SCAN_STEP_I32) break;
        }
        for (size_t k = 0; k < UNIQUE_SCAN_VECTORS; k++) {
            for (size_t j = 0; j < UNIQUE_SCAN_LANES_I32; j++) {
                lo = low[k][j] < lo ? low[k][j] : lo;
                hi = high[k][j] > hi ? high[k][j] : hi;
            }
        }
    } else {
        for (size_t i = 1; i < n; i++) {
            lo = x[i] < lo ? x[i] : lo;
            hi = x[i] > hi ? x[i] : hi;
        }
    }
    *smallest = lo;
    *largest = hi;
}

static bool unique_narrow_range_i32(const hk_any_i32 *x, npy_intp n, int64_t *smallest, npy_intp *span) {
    int32_t lo, hi;
    {
        HK_BEGIN_NOGIL(n)
        unique_range_i32(x, (size_t)n, &lo, &hi);
        HK_END_NOGIL
    }
    const uint64_t width = (uint64_t)(int64_t)hi - (uint64_t)(int64_t)lo;
    const npy_intp limit = n > UNIQUE_FREE_SPAN ? n : UNIQUE_FREE_SPAN;
    if (width >= (uint64_t)limit) HK_DECLINE(false);
    *smallest = (int64_t)lo;
    *span = (npy_intp)width + 1;
    return true;
}

static HK_NOINLINE PyObject *unique_values_i32(PyArrayObject *x, int64_t smallest, npy_intp span) {
    const npy_intp n = PyArray_SIZE(x);
    const hk_any_i32 *data = PyArray_DATA(x);
    int32_t on_stack[UNIQUE_FREE_SPAN];
    int32_t *table = span <= UNIQUE_FREE_SPAN ? on_stack : malloc((size_t)span * sizeof(int32_t));
    if (table == NULL) HK_DECLINE(NULL);
    npy_intp count;
    {
        HK_BEGIN_NOGIL(n)
        count = (npy_intp)unique_i32((const int32_t *)data, table, (size_t)n, smallest, (size_t)span);
        HK_END_NOGIL
    }
    PyObject *result = new_array_like_dtype(1, &count, x, NPY_INT32);
    if (result != NULL) memcpy(PyArray_DATA((PyArrayObject *)result), table, (size_t)count * sizeof(int32_t));
    if (table != on_stack) free(table);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(HK_UNIQUE_I32);
    return result;
}

// Value-only LSD radix sort for wide-range unique on uint64_t or uint32_t keys.
// Sorts `buf0[0..n)` in place using `buf1[0..n)` as scratch.
#define UNIQUE_RADIX_SORT_IMPL(fn, utype, bits_total, max_passes, ctz_fn, clz_fn)            \
    static void fn(utype *buf0, utype *buf1, size_t n) {                                     \
        utype any = 0, all = ~(utype)0;                                                      \
        for (size_t i = 0; i < n; i++) {                                                     \
            any |= buf0[i];                                                                  \
            all &= buf0[i];                                                                  \
        }                                                                                    \
        const utype differ = any ^ all;                                                      \
        if (!differ) return;                                                                 \
        const int lo = ctz_fn(differ), w = (bits_total - clz_fn(differ)) - lo;               \
        const int target = n < 2048 ? 8 : 11;                                                \
        int bits[max_passes], off[max_passes], passes = 0;                                   \
        for (int rest = w; rest > 0;) {                                                      \
            const int left = (rest + target - 1) / target, d = (rest + left - 1) / left;     \
            bits[passes++] = d;                                                              \
            rest -= d;                                                                       \
        }                                                                                    \
        off[0] = 0;                                                                          \
        for (int j = 1; j < passes; j++) off[j] = off[j - 1] + bits[j - 1];                  \
        uint32_t h[max_passes][1 << 11];                                                     \
        utype m[max_passes];                                                                 \
        for (int j = 0; j < passes; j++) {                                                   \
            m[j] = ((utype)1 << bits[j]) - 1;                                                \
            memset(h[j], 0, (size_t)(m[j] + 1) * sizeof(uint32_t));                          \
        }                                                                                    \
        for (size_t i = 0; i < n; i++) {                                                     \
            const utype kw = buf0[i] >> lo;                                                  \
            for (int j = 0; j < passes; j++) h[j][(kw >> off[j]) & m[j]]++;                  \
        }                                                                                    \
        const utype first_kw = buf0[0] >> lo;                                                \
        int live[max_passes], nlive = 0;                                                     \
        for (int j = 0; j < passes; j++) {                                                   \
            if (h[j][(first_kw >> off[j]) & m[j]] == n) continue;                            \
            live[nlive++] = j;                                                               \
            uint32_t start = 0;                                                              \
            for (size_t v = 0; v <= (size_t)m[j]; v++) {                                     \
                const uint32_t c = h[j][v];                                                  \
                h[j][v] = start;                                                             \
                start += c;                                                                  \
            }                                                                                \
        }                                                                                    \
        utype *src = buf0, *dst = buf1;                                                      \
        for (int q = 0; q < nlive; q++) {                                                    \
            const int j = live[q];                                                           \
            uint32_t *c = h[j];                                                              \
            const utype mj = m[j];                                                           \
            const int sh = lo + off[j];                                                      \
            for (size_t i = 0; i < n; i++) {                                                 \
                const utype v = src[i];                                                      \
                dst[c[(v >> sh) & mj]++] = v;                                                \
            }                                                                                \
            utype *tmp = src;                                                                \
            src = dst;                                                                       \
            dst = tmp;                                                                       \
        }                                                                                    \
        if (src != buf0) memcpy(buf0, src, n * sizeof(utype));                               \
    }

UNIQUE_RADIX_SORT_IMPL(unique_radix_sort_u64, uint64_t, 64, 8, __builtin_ctzll, __builtin_clzll)
UNIQUE_RADIX_SORT_IMPL(unique_radix_sort_u32, uint32_t, 32, 4, __builtin_ctz, __builtin_clz)

// SplitMix64 finalizer used to scatter sample values across the small
// open-addressed set in unique_sample_high_* without clustering on strides.
static inline uint32_t unique_sample_hash(uint64_t v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return (uint32_t)(v ^ (v >> 31));
}

// Return true when an evenly-spaced sample of UNIQUE_RADIX_SAMPLE elements has
// at least UNIQUE_RADIX_MIN_DISTINCT distinct values. Uses an open-addressed
// set with early exit once duplicates exceed the allowed budget.
#define UNIQUE_RADIX_SAMPLE_HIGH(fn, any_type, c_type)                                       \
    static bool fn(const any_type *x, npy_intp n) {                                          \
        const npy_intp step = n / UNIQUE_RADIX_SAMPLE;                                       \
        const int max_dups = UNIQUE_RADIX_SAMPLE - UNIQUE_RADIX_MIN_DISTINCT;                \
        c_type keys[UNIQUE_RADIX_HASH_SIZE];                                                 \
        uint8_t used[UNIQUE_RADIX_HASH_SIZE] = {0};                                          \
        const uint32_t mask = UNIQUE_RADIX_HASH_SIZE - 1;                                    \
        int dups = 0;                                                                        \
        for (int j = 0; j < UNIQUE_RADIX_SAMPLE; j++) {                                      \
            const c_type v = x[j * step];                                                    \
            uint32_t slot = unique_sample_hash((uint64_t)v) & mask;                          \
            while (used[slot]) {                                                             \
                if (keys[slot] == v) {                                                       \
                    if (++dups > max_dups) return false;                                     \
                    goto next_sample;                                                        \
                }                                                                            \
                slot = (slot + 1) & mask;                                                    \
            }                                                                                \
            used[slot] = 1;                                                                  \
            keys[slot] = v;                                                                  \
        next_sample:                                                                         \
            (void)0;                                                                         \
        }                                                                                    \
        return true;                                                                         \
    }

UNIQUE_RADIX_SAMPLE_HIGH(unique_sample_high_i64, hk_any_i64, int64_t)
UNIQUE_RADIX_SAMPLE_HIGH(unique_sample_high_i32, hk_any_i32, int32_t)

// The parts of np.unique's answer a call asks for beyond the distinct values,
// by its flags return_index, return_inverse and return_counts.
typedef struct {
    // return_index=True: the first index of each distinct value.
    bool index;
    // return_inverse=True: each element's place among the distinct values.
    bool inverse;
    // return_counts=True: how many times each distinct value occurs.
    bool counts;
} unique_parts;

// The index of the first element of each of the `count` distinct values, into
// `first`: each element of the `n` at `x` in turn is given its rank by `rank`
// (entry x - lo; -1 for a value absent), until every rank has been seen. A
// loop of the binding's own rather than a kernel: on labels it stops after a
// few elements, once each class has appeared, and reads the whole array only
// when a value first appears at its end. Each element is tested against the
// range and its rank against -1, so a thread that wrote the array since the
// counts were taken can leave an entry at -1, never make the loop read or
// write outside its buffers.
static void unique_first(const hk_any_i64 *x, npy_intp n, const int64_t *rank, int64_t lo, npy_intp span,
                         npy_intp *first, npy_intp count) {
    for (npy_intp r = 0; r < count; r++) first[r] = -1;
    npy_intp seen = 0;
    for (npy_intp i = 0; i < n && seen < count; i++) {
        const uint64_t offset = (uint64_t)x[i] - (uint64_t)lo;
        if (offset >= (uint64_t)span) continue;
        const int64_t r = rank[offset];
        if (r >= 0 && first[r] < 0) {
            first[r] = i;
            seen++;
        }
    }
}

static void unique_first_i32(const hk_any_i32 *x, npy_intp n, const int64_t *rank, int64_t lo, npy_intp span,
                             npy_intp *first, npy_intp count) {
    for (npy_intp r = 0; r < count; r++) first[r] = -1;
    npy_intp seen = 0;
    for (npy_intp i = 0; i < n && seen < count; i++) {
        const uint64_t offset = (uint64_t)(int64_t)x[i] - (uint64_t)lo;
        if (offset >= (uint64_t)span) continue;
        const int64_t r = rank[offset];
        if (r >= 0 && first[r] < 0) {
            first[r] = i;
            seen++;
        }
    }
}

// Drops the references to the arrays of a tuple np.unique did not get to
// return, any of which may be NULL, and clears the error a failed allocation
// set: the call is then NumPy's.
static void unique_drop(PyObject *values, PyObject *index, PyObject *inverse, PyObject *counts) {
    Py_XDECREF(values);
    Py_XDECREF(index);
    Py_XDECREF(inverse);
    Py_XDECREF(counts);
    PyErr_Clear();
}

// np.unique(x, return_index=..., return_inverse=..., return_counts=...) for an
// int64 array `x`, of any shape and at least one element, C-contiguous, with
// at least one part asked for: the unique_counts_i64 kernel, and
// unique_inverse_i64 for an inverse. Returns a new reference to the tuple
// NumPy returns, or NULL with no exception set for a call that is NumPy's.
//
// For an integer array every NumPy release from 2.3 answers with a tuple: the
// distinct values in ascending order, of the array's element type, then the
// parts asked for, in the order index, inverse, counts. Each part is an
// array of np.intp; the index and the counts have one element per distinct
// value, and the inverse has the array's shape (_unique1d reshapes it to
// `inverse_shape`, the shape of `ar`, when axis is None). The index is the
// first occurrence: NumPy sorts with a stable mergesort when it is asked for.
//
// After the scan, a narrow range is counted by the kernel into a buffer of
// one counter per value of the range, on the stack up to UNIQUE_FREE_SPAN
// values. The counters that are not zero give the distinct values and their
// counts; the buffer is then turned into the table of ranks that the inverse
// kernel and the first-index loop read: each value's place among the
// distinct ones, -1 for a value absent. np.intp is int64 on both platforms
// the kernels are built for, so the kernels write the parts in place.
//
// The lock is released for the scan and the kernels from HK_NOGIL_MIN_N
// elements. The kernels ignore elements outside the range they are given,
// and the inverse kernel writes -1 for them, so a thread that writes the
// array between the reads can change the answer, never make a kernel read or
// write outside its buffers.
static HK_NOINLINE PyObject *unique_with_parts(PyArrayObject *x, unique_parts parts) {
    _Static_assert(sizeof(npy_intp) == sizeof(int64_t), "the kernels write np.intp as int64");
    const npy_intp n = PyArray_SIZE(x);
    const hk_any_i64 *data = PyArray_DATA(x);
    int64_t lo;
    npy_intp span;
    if (!unique_narrow_range(data, n, &lo, &span)) HK_DECLINE(NULL);

    int64_t on_stack[UNIQUE_FREE_SPAN];
    int64_t *table = span <= UNIQUE_FREE_SPAN ? on_stack : malloc((size_t)span * sizeof(int64_t));
    if (table == NULL) HK_DECLINE(NULL);
    {
        HK_BEGIN_NOGIL(n)
        unique_counts_i64((const int64_t *)data, table, (size_t)n, lo, (size_t)span);
        HK_END_NOGIL
    }
    npy_intp count = 0;
    for (npy_intp j = 0; j < span; j++) count += table[j] != 0;

    // The tuple's arrays: the values, then the parts asked for.
    PyObject *values = new_array_like_dtype(1, &count, x, PyArray_TYPE(x));
    PyObject *index = parts.index ? PyArray_SimpleNew(1, &count, NPY_INTP) : NULL;
    PyObject *inverse = parts.inverse ? PyArray_SimpleNew(PyArray_NDIM(x), PyArray_DIMS(x), NPY_INTP) : NULL;
    PyObject *counts = parts.counts ? PyArray_SimpleNew(1, &count, NPY_INTP) : NULL;
    if (values == NULL || (parts.index && index == NULL) || (parts.inverse && inverse == NULL) ||
        (parts.counts && counts == NULL)) {
        if (table != on_stack) free(table);
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }

    // The values present and their counts, in ascending order, and the ranks.
    int64_t *value_out = PyArray_DATA((PyArrayObject *)values);
    npy_intp *count_out = counts != NULL ? PyArray_DATA((PyArrayObject *)counts) : NULL;
    npy_intp rank = 0;
    for (npy_intp j = 0; j < span; j++) {
        if (table[j] == 0) {
            table[j] = -1;
            continue;
        }
        value_out[rank] = (int64_t)((uint64_t)lo + (uint64_t)j);
        if (count_out != NULL) count_out[rank] = (npy_intp)table[j];
        table[j] = rank++;
    }
    if (inverse != NULL || index != NULL) {
        HK_BEGIN_NOGIL(n)
        if (inverse != NULL) {
            unique_inverse_i64((const int64_t *)data, table, PyArray_DATA((PyArrayObject *)inverse), (size_t)n, lo,
                               (size_t)span);
        }
        if (index != NULL) unique_first(data, n, table, lo, span, PyArray_DATA((PyArrayObject *)index), count);
        HK_END_NOGIL
    }
    if (table != on_stack) free(table);

    PyObject *result = PyTuple_New(1 + parts.index + parts.inverse + parts.counts);
    if (result == NULL) {
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }
    // PyTuple_SET_ITEM steals each reference.
    Py_ssize_t slot = 0;
    PyTuple_SET_ITEM(result, slot++, values);
    if (index != NULL) PyTuple_SET_ITEM(result, slot++, index);
    if (inverse != NULL) PyTuple_SET_ITEM(result, slot++, inverse);
    if (counts != NULL) PyTuple_SET_ITEM(result, slot++, counts);
    hk_take(HK_UNIQUE_COUNTS_I64);
    if (inverse != NULL) hk_take(HK_UNIQUE_INVERSE_I64);
    return result;
}

// Reads a flag of np.unique into `on`. True when it was not given or is True
// or False itself; anything else, 0 and None included, is NumPy's to
// interpret.
static inline bool unique_flag(PyObject *flag, bool *on) {
    *on = flag == Py_True;
    return flag == NULL || flag == Py_False || flag == Py_True;
}

// np.unique(ar, ...) for an int64 ndarray `ar` of at least one dimension and
// one element, with return_index, return_inverse and return_counts each
// absent, True or False, axis absent or None, equal_nan absent or a bool (it
// means nothing for integers), and sorted absent or True. The parameters are
// those of NumPy 2.3 to 2.5: five by position, equal_nan and sorted by
// keyword only. sorted=False is NumPy's: for the plain call its order is that
// of NumPy's hash set. np.unique_counts, np.unique_inverse and np.unique_all
// call np.unique by name with flags of True and False, so they arrive here
// too and build their named tuples from what is returned.
//
// An array of any layout is taken: one that is not C-contiguous is copied in
// C order first, as NumPy's own flatten() copies every array.
static HK_NOINLINE PyObject *unique_with_parts_i32(PyArrayObject *x, unique_parts parts, int64_t lo, npy_intp span) {
    _Static_assert(sizeof(npy_intp) == sizeof(int64_t), "the kernels write np.intp as int64");
    const npy_intp n = PyArray_SIZE(x);
    const hk_any_i32 *data = PyArray_DATA(x);
    int64_t on_stack[UNIQUE_FREE_SPAN];
    int64_t *table = span <= UNIQUE_FREE_SPAN ? on_stack : malloc((size_t)span * sizeof(int64_t));
    if (table == NULL) HK_DECLINE(NULL);
    {
        HK_BEGIN_NOGIL(n)
        unique_counts_i32((const int32_t *)data, table, (size_t)n, lo, (size_t)span);
        HK_END_NOGIL
    }
    npy_intp count = 0;
    for (npy_intp j = 0; j < span; j++) count += table[j] != 0;

    PyObject *values = new_array_like_dtype(1, &count, x, NPY_INT32);
    PyObject *index = parts.index ? PyArray_SimpleNew(1, &count, NPY_INTP) : NULL;
    PyObject *inverse = parts.inverse ? PyArray_SimpleNew(PyArray_NDIM(x), PyArray_DIMS(x), NPY_INTP) : NULL;
    PyObject *counts = parts.counts ? PyArray_SimpleNew(1, &count, NPY_INTP) : NULL;
    if (values == NULL || (parts.index && index == NULL) || (parts.inverse && inverse == NULL) ||
        (parts.counts && counts == NULL)) {
        if (table != on_stack) free(table);
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }

    int32_t *value_out = PyArray_DATA((PyArrayObject *)values);
    npy_intp *count_out = counts != NULL ? PyArray_DATA((PyArrayObject *)counts) : NULL;
    npy_intp rank = 0;
    for (npy_intp j = 0; j < span; j++) {
        if (table[j] == 0) {
            table[j] = -1;
            continue;
        }
        value_out[rank] = (int32_t)(lo + (int64_t)j);
        if (count_out != NULL) count_out[rank] = (npy_intp)table[j];
        table[j] = rank++;
    }
    if (inverse != NULL || index != NULL) {
        HK_BEGIN_NOGIL(n)
        if (inverse != NULL) {
            unique_inverse_i32((const int32_t *)data, table, PyArray_DATA((PyArrayObject *)inverse), (size_t)n, lo,
                               (size_t)span);
        }
        if (index != NULL) unique_first_i32(data, n, table, lo, span, PyArray_DATA((PyArrayObject *)index), count);
        HK_END_NOGIL
    }
    if (table != on_stack) free(table);

    PyObject *result = PyTuple_New(1 + parts.index + parts.inverse + parts.counts);
    if (result == NULL) {
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }
    Py_ssize_t slot = 0;
    PyTuple_SET_ITEM(result, slot++, values);
    if (index != NULL) PyTuple_SET_ITEM(result, slot++, index);
    if (inverse != NULL) PyTuple_SET_ITEM(result, slot++, inverse);
    if (counts != NULL) PyTuple_SET_ITEM(result, slot++, counts);
    hk_take(HK_UNIQUE_COUNTS_I32);
    if (inverse != NULL) hk_take(HK_UNIQUE_INVERSE_I32);
    return result;
}

// Wide-range np.unique on int64 or int32 via LSD radix sort (value-only for
// plain/return_counts when the 256-element sample has >= 248 distinct values,
// or argsort_* for return_index/return_inverse). Copies `x` under the GIL first.
static HK_NOINLINE PyObject *unique_radix(PyArrayObject *x, unique_parts parts, bool is_i32) {
    const npy_intp n = PyArray_SIZE(x);
    if (n < UNIQUE_RADIX_MIN_N || !hk_stable_fits(n)) HK_DECLINE(NULL);
    const bool plain = !parts.index && !parts.inverse && !parts.counts;
    const bool need_order = parts.index || parts.inverse;
#if !defined(__aarch64__)
    // On x86-64, NumPy 2.5 serves wide np.unique(x, return_counts=True) alone
    // via x86-simd-sort (~4.8 ms for 1M int32, ~11.4 ms for 1M int64), faster
    // than our radix sort (~7.3 ms / ~16.0 ms). Plain np.unique(x) hits NumPy's
    // hash table (144-167 ms) and return_index/return_inverse hit timsort.
    if (parts.counts && !need_order) HK_DECLINE(NULL);
#endif
    const int elem_type = is_i32 ? NPY_INT32 : NPY_INT64;
    const hk_kernel taken = is_i32 ? HK_UNIQUE_RADIX_I32 : HK_UNIQUE_RADIX_I64;

    if (!need_order) {
        const bool high = is_i32 ? unique_sample_high_i32(PyArray_DATA(x), n)
                                 : unique_sample_high_i64(PyArray_DATA(x), n);
        if (!high) HK_DECLINE(NULL);
        const size_t elem_size = is_i32 ? sizeof(uint32_t) : sizeof(uint64_t);
        void *buf = malloc(2 * (size_t)n * elem_size);
        if (buf == NULL) HK_DECLINE(NULL);
        npy_intp distinct = 1;
        npy_intp *cnt_tmp = NULL;
        if (parts.counts) {
            cnt_tmp = malloc((size_t)n * sizeof(npy_intp));
            if (cnt_tmp == NULL) {
                free(buf);
                HK_DECLINE(NULL);
            }
        }
        if (is_i32) {
            uint32_t *b0 = buf, *b1 = b0 + n;
            const hk_any_i32 *src = PyArray_DATA(x);
            for (npy_intp i = 0; i < n; i++) b0[i] = (uint32_t)src[i] ^ 0x80000000u;
            HK_BEGIN_NOGIL(n)
            unique_radix_sort_u32(b0, b1, (size_t)n);
            npy_intp w = 0, run = 1;
            uint32_t cur = b0[0];
            for (npy_intp i = 1; i < n; i++) {
                if (b0[i] != cur) {
                    b0[w] = cur ^ 0x80000000u;
                    if (cnt_tmp != NULL) cnt_tmp[w] = run;
                    w++;
                    cur = b0[i];
                    run = 1;
                } else {
                    run++;
                }
            }
            b0[w] = cur ^ 0x80000000u;
            if (cnt_tmp != NULL) cnt_tmp[w] = run;
            distinct = w + 1;
            HK_END_NOGIL
        } else {
            uint64_t *b0 = buf, *b1 = b0 + n;
            const hk_any_i64 *src = PyArray_DATA(x);
            for (npy_intp i = 0; i < n; i++) b0[i] = (uint64_t)src[i] ^ ((uint64_t)1 << 63);
            HK_BEGIN_NOGIL(n)
            unique_radix_sort_u64(b0, b1, (size_t)n);
            npy_intp w = 0, run = 1;
            uint64_t cur = b0[0];
            for (npy_intp i = 1; i < n; i++) {
                if (b0[i] != cur) {
                    b0[w] = cur ^ ((uint64_t)1 << 63);
                    if (cnt_tmp != NULL) cnt_tmp[w] = run;
                    w++;
                    cur = b0[i];
                    run = 1;
                } else {
                    run++;
                }
            }
            b0[w] = cur ^ ((uint64_t)1 << 63);
            if (cnt_tmp != NULL) cnt_tmp[w] = run;
            distinct = w + 1;
            HK_END_NOGIL
        }
        PyObject *values = new_array_like_dtype(1, &distinct, x, elem_type);
        if (values == NULL) {
            free(cnt_tmp);
            free(buf);
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        memcpy(PyArray_DATA((PyArrayObject *)values), buf, (size_t)distinct * elem_size);
        free(buf);
        if (plain) {
            free(cnt_tmp);
            hk_take(taken);
            return values;
        }
        PyObject *counts = PyArray_SimpleNew(1, &distinct, NPY_INTP);
        if (counts == NULL) {
            free(cnt_tmp);
            Py_DECREF(values);
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        memcpy(PyArray_DATA((PyArrayObject *)counts), cnt_tmp, (size_t)distinct * sizeof(npy_intp));
        free(cnt_tmp);
        PyObject *result = PyTuple_Pack(2, values, counts);
        Py_DECREF(values);
        Py_DECREF(counts);
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        hk_take(taken);
        return result;
    }

    // return_index=True or return_inverse=True: stable argsort guarantees
    // order[run_start] is the exact first occurrence of each distinct value.
    const hk_sort_keys keys = is_i32 ? HK_KEYS_I32 : HK_KEYS_I64;
    uint64_t *memory = hk_stable_memory(keys, n);
    if (memory == NULL) HK_DECLINE(NULL);
    // `x` is already C-contiguous (flattened copy made by try_unique if needed),
    // so copy all n flat elements directly rather than using PyArray_STRIDES(x)[0].
    memcpy(memory, PyArray_DATA(x), (size_t)n * hk_sort_elem_size(keys));
    const int64_t *order;
    npy_intp distinct = 1;
    {
        HK_BEGIN_NOGIL(n)
        order = hk_stable_argsort(keys, memory, n);
        if (is_i32) {
            const int32_t *copy = (const int32_t *)memory;
            int32_t prev = copy[order[0]];
            for (npy_intp i = 1; i < n; i++) {
                const int32_t v = copy[order[i]];
                if (v != prev) {
                    distinct++;
                    prev = v;
                }
            }
        } else {
            const int64_t *copy = (const int64_t *)memory;
            int64_t prev = copy[order[0]];
            for (npy_intp i = 1; i < n; i++) {
                const int64_t v = copy[order[i]];
                if (v != prev) {
                    distinct++;
                    prev = v;
                }
            }
        }
        HK_END_NOGIL
    }
    PyObject *values = new_array_like_dtype(1, &distinct, x, elem_type);
    PyObject *index = parts.index ? PyArray_SimpleNew(1, &distinct, NPY_INTP) : NULL;
    PyObject *inverse = parts.inverse ? PyArray_SimpleNew(PyArray_NDIM(x), PyArray_DIMS(x), NPY_INTP) : NULL;
    PyObject *counts = parts.counts ? PyArray_SimpleNew(1, &distinct, NPY_INTP) : NULL;
    if (values == NULL || (parts.index && index == NULL) || (parts.inverse && inverse == NULL) ||
        (parts.counts && counts == NULL)) {
        free(memory);
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }
    npy_intp *idx_out = index != NULL ? PyArray_DATA((PyArrayObject *)index) : NULL;
    npy_intp *inv_out = inverse != NULL ? PyArray_DATA((PyArrayObject *)inverse) : NULL;
    npy_intp *cnt_out = counts != NULL ? PyArray_DATA((PyArrayObject *)counts) : NULL;
    {
        HK_BEGIN_NOGIL(n)
        npy_intp r = 0, run = 1;
        if (is_i32) {
            const int32_t *copy = (const int32_t *)memory;
            int32_t *val_out = PyArray_DATA((PyArrayObject *)values);
            int32_t cur = copy[order[0]];
            val_out[0] = cur;
            if (idx_out != NULL) idx_out[0] = (npy_intp)order[0];
            if (inv_out != NULL) inv_out[order[0]] = 0;
            for (npy_intp i = 1; i < n; i++) {
                const int64_t pos = order[i];
                const int32_t v = copy[pos];
                if (v != cur) {
                    if (cnt_out != NULL) cnt_out[r] = run;
                    r++;
                    cur = v;
                    val_out[r] = cur;
                    if (idx_out != NULL) idx_out[r] = (npy_intp)pos;
                    run = 1;
                } else {
                    run++;
                }
                if (inv_out != NULL) inv_out[pos] = r;
            }
            if (cnt_out != NULL) cnt_out[r] = run;
        } else {
            const int64_t *copy = (const int64_t *)memory;
            int64_t *val_out = PyArray_DATA((PyArrayObject *)values);
            int64_t cur = copy[order[0]];
            val_out[0] = cur;
            if (idx_out != NULL) idx_out[0] = (npy_intp)order[0];
            if (inv_out != NULL) inv_out[order[0]] = 0;
            for (npy_intp i = 1; i < n; i++) {
                const int64_t pos = order[i];
                const int64_t v = copy[pos];
                if (v != cur) {
                    if (cnt_out != NULL) cnt_out[r] = run;
                    r++;
                    cur = v;
                    val_out[r] = cur;
                    if (idx_out != NULL) idx_out[r] = (npy_intp)pos;
                    run = 1;
                } else {
                    run++;
                }
                if (inv_out != NULL) inv_out[pos] = r;
            }
            if (cnt_out != NULL) cnt_out[r] = run;
        }
        HK_END_NOGIL
    }
    free(memory);
    PyObject *result = PyTuple_New(1 + parts.index + parts.inverse + parts.counts);
    if (result == NULL) {
        unique_drop(values, index, inverse, counts);
        HK_DECLINE(NULL);
    }
    Py_ssize_t slot = 0;
    PyTuple_SET_ITEM(result, slot++, values);
    if (index != NULL) PyTuple_SET_ITEM(result, slot++, index);
    if (inverse != NULL) PyTuple_SET_ITEM(result, slot++, inverse);
    if (counts != NULL) PyTuple_SET_ITEM(result, slot++, counts);
    hk_take(taken);
    return result;
}

static HK_NOINLINE PyObject *unique_dispatch(PyArrayObject *x, unique_parts parts, bool is_i32) {
    const bool plain = !parts.index && !parts.inverse && !parts.counts;
    if (is_i32) {
        int64_t lo;
        npy_intp span;
        if (unique_narrow_range_i32(PyArray_DATA(x), PyArray_SIZE(x), &lo, &span)) {
            return plain ? unique_values_i32(x, lo, span) : unique_with_parts_i32(x, parts, lo, span);
        }
        return unique_radix(x, parts, true);
    }
    PyObject *narrow = plain ? unique_values(x) : unique_with_parts(x, parts);
    if (narrow != NULL) return narrow;
    return unique_radix(x, parts, false);
}

static HK_NOINLINE PyObject *try_unique(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { AR, RETURN_INDEX, RETURN_INVERSE, RETURN_COUNTS, AXIS, EQUAL_NAN, SORTED, PARAMETERS };
    static const char *const names[PARAMETERS] = {
        "ar", "return_index", "return_inverse", "return_counts", "axis", "equal_nan", "sorted",
    };
    const Py_ssize_t positional = EQUAL_NAN;
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, positional, bound)) HK_DECLINE(NULL);
    PyObject *array = bound[AR];
    if (array == NULL || !hk_is_plain_array(array)) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)array;
    const int type = PyArray_TYPE(x);
    if ((type != NPY_INT64 && type != NPY_INT32) || !PyArray_ISNOTSWAPPED(x) ||
        PyArray_NDIM(x) < 1 || PyArray_SIZE(x) < 1) {
        HK_DECLINE(NULL);
    }
    unique_parts parts;
    if (!unique_flag(bound[RETURN_INDEX], &parts.index) || !unique_flag(bound[RETURN_INVERSE], &parts.inverse) ||
        !unique_flag(bound[RETURN_COUNTS], &parts.counts) || !hk_is_absent(bound[AXIS])) {
        HK_DECLINE(NULL);
    }
    if (bound[EQUAL_NAN] != NULL && !PyBool_Check(bound[EQUAL_NAN])) HK_DECLINE(NULL);
    if (bound[SORTED] != NULL && bound[SORTED] != Py_True) HK_DECLINE(NULL);
    const bool is_i32 = type == NPY_INT32;
    if (PyArray_IS_C_CONTIGUOUS(x)) return unique_dispatch(x, parts, is_i32);
    PyObject *copy = PyArray_NewCopy(x, NPY_CORDER);
    if (copy == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    PyObject *result = unique_dispatch((PyArrayObject *)copy, parts, is_i32);
    Py_DECREF(copy);
    return result;
}

// np.unique: the kernel when the call meets its conditions; otherwise counted
// and passed to NumPy unchanged.
static PyObject *call_unique(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_unique(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_UNIQUE);
    return functions[F_UNIQUE].original(callable, args, nargsf, kwnames);
}

// -------------------------------------------------------------------- sort

// np.sort(m, axis=1) on a matrix of a few columns: the rows sorted into a new
// matrix (hk_try_sort_rows), in one pass from the caller's array; and
// np.sort(x, kind='stable') on a one-dimensional float64, int64 or uint64
// array: the argsort kernels (hk_try_sort_stable), with the elements gathered
// from the binding's copy into the result. NumPy's own np.sort copies the
// array and calls the copy's sort method, which the method hook would also
// take; this saves the copy and the Python wrapper. The parameters are a,
// axis, kind, order and, by keyword only, stable; `axis` absent is NumPy's
// default, -1. Anything else, `descending` among it, goes to NumPy
// uncounted: NumPy's wrapper reaches the method hook, which counts it there
// once.
static HK_NOINLINE PyObject *try_sort(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, AXIS, KIND, ORDER, STABLE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "kind", "order", "stable"};
    // `stable` is keyword-only.
    enum { POSITIONAL = 4 };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, POSITIONAL, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)bound[A];
    if (PyArray_NDIM(a) == 1) {
        const hk_sort_keys keys = hk_sort_keys_of(PyArray_TYPE(a));
        if (keys == HK_KEYS_NONE || !PyArray_ISNOTSWAPPED(a) ||
            !hk_stable_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE])) {
            HK_DECLINE(NULL);
        }
        return hk_try_sort_stable(a, keys);
    }
    NPY_SORTKIND kind;
    if (!hk_sort_rows_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE], &kind)) HK_DECLINE(NULL);
    return hk_try_sort_rows(bound[A], kind);
}

// The array is tested before the arguments are bound: a call on anything but
// a plain two-dimensional array, or a plain one-dimensional one long enough
// for the kernels, goes on at the first tests.
static PyObject *call_sort(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 && hk_is_plain_array(args[0]) &&
        (PyArray_NDIM((PyArrayObject *)args[0]) == 2 ||
         (PyArray_NDIM((PyArrayObject *)args[0]) == 1 &&
          PyArray_SIZE((PyArrayObject *)args[0]) >= HK_SORT_STABLE_MIN_N))) {
        PyObject *result = try_sort(args, nargs, kwnames);
        if (result != NULL) return result;
    }
    return functions[F_SORT].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------ nanmean, nanvar, nanstd
//
// np.nanmean, np.nanvar and np.nanstd are Python code
// (numpy/lib/_nanfunctions_impl.py). For a float64 array they copy it with
// +0.0 over every NaN, count the elements that are not NaN, and sum the copy
// with np.sum, NumPy's pairwise summation over the whole buffer; the mean is
// that sum divided by the count. np.nanvar then subtracts the mean from the
// copy, writes +0.0 over the NaNs' places again, squares in place, sums the
// squares the same way and divides by count - ddof; np.nanstd takes the
// square root of that. The nanmean_f64 and nanvar_f64 kernels make the same
// operations in the same order without the copy (their specs say how), so
// the result is NumPy's bits; the square root here is the C library's, which
// like np.sqrt is correctly rounded.
//
// The copy NumPy sums is a new array: aligned, and laid out as the input is
// when that is C- or F-contiguous, which its sum then walks in the order of
// memory as one run. So an input of either layout and of any number of
// dimensions, aligned or not, is summed in the order of its buffer, which is
// what the kernels read. Shown for one dimension, C- and F-ordered matrices
// and C-ordered arrays of three dimensions in docs/nanmean-design.md.
//
// A call whose arithmetic NumPy would report is NumPy's: a result that is not
// finite (an infinity in the input, an overflow, every element NaN, or no
// more elements than ddof, each with NumPy's warning), and any of the four
// flags NumPy reports raised by the kernel (a mean or a square that
// underflows, which np.errstate(under=...) can make an error; a signalling
// NaN, which the kernel's comparison raises invalid for and NumPy's isnan
// does not, but whose answer NumPy then gives as quickly).

// Largest ddof, in magnitude, the binding takes: count - ddof is then exact
// in int64 and in a double. Larger ones are NumPy's.
#define NAN_DDOF_LIMIT ((long long)1 << 32)

// Read numpy._NoValue for the hooks of np.nanmean, np.nanvar, np.nanstd, np.sum,
// np.mean, np.var, and np.std. Takes the function object, which it does not need.
static int prepare_nan_function(PyObject *object) {
    (void)object;
    if (numpy_no_value != NULL) return 0;
    PyObject *numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) {
        if (PyErr_Occurred() && !hk_is_decline_error()) return -1;
        PyErr_Clear();
        return 0;
    }
    PyObject *no_value = PyObject_GetAttrString(numpy, "_NoValue");
    Py_DECREF(numpy);
    if (no_value == NULL) {
        if (PyErr_Occurred() && !hk_is_decline_error()) return -1;
        PyErr_Clear();
        return 0;
    }
    numpy_no_value = no_value;
    return 0;
}

// True when a keyword was not given or was given as numpy._NoValue.
static inline bool nan_keyword_unset(PyObject *value) {
    return value == NULL || (numpy_no_value != NULL && value == numpy_no_value);
}

// True when `keepdims` leaves the result a scalar: unset or False itself.
static inline bool nan_keepdims_off(PyObject *keepdims) {
    return nan_keyword_unset(keepdims) || keepdims == Py_False;
}

// True when `array` is exactly an ndarray of float64 in native byte order
// with at least one element, C- or F-contiguous (any number of dimensions,
// zero included), and `axis` is absent or None, or for a one-dimensional
// array the Python int 0 or -1, which reduces the same single axis.
static bool nan_array_taken(PyObject *array, PyObject *axis) {
    if (!hk_is_plain_array(array)) HK_DECLINE(false);
    PyArrayObject *a = (PyArrayObject *)array;
    if (PyArray_TYPE(a) != NPY_DOUBLE || !PyArray_ISNOTSWAPPED(a) || PyArray_SIZE(a) < 1) HK_DECLINE(false);
    if (!PyArray_IS_C_CONTIGUOUS(a) && !PyArray_IS_F_CONTIGUOUS(a)) HK_DECLINE(false);
    if (hk_is_absent(axis)) return true;
    if (PyArray_NDIM(a) != 1 || !PyLong_CheckExact(axis)) HK_DECLINE(false);
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 0 || value == -1);
}

// Read `ddof`: absent means NumPy's default, 0; otherwise a Python int (not a
// bool, not a NumPy integer, not a float) of at most NAN_DDOF_LIMIT in
// magnitude. Returns false for anything else, which is NumPy's.
static bool nan_ddof(PyObject *value, int64_t *ddof) {
    if (value == NULL) {
        *ddof = 0;
        return true;
    }
    if (!PyLong_CheckExact(value)) HK_DECLINE(false);
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow != 0 || v < -NAN_DDOF_LIMIT || v > NAN_DDOF_LIMIT) HK_DECLINE(false);
    *ddof = (int64_t)v;
    return true;
}

// What a nan reduction returns.
typedef enum { NAN_MEAN, NAN_VAR, NAN_STD } nan_result;

// The kernel on the buffer of `a`, which nan_array_taken accepted: the mean,
// the variance or its square root, as the np.float64 NumPy returns. NULL with
// no exception set when the call is NumPy's (see above). The kernels read
// each element once (nanmean_f64) or twice (nanvar_f64) and touch no Python
// object, so the lock is released for a large array; a thread that writes the
// array meanwhile can change the answer, as it can NumPy's, which also reads
// it with the lock released.
static HK_NOINLINE PyObject *nan_reduce(PyArrayObject *a, nan_result what, int64_t ddof) {
    const npy_intp n = PyArray_SIZE(a);
    const double *data = PyArray_DATA(a);
    double result;
    hk_clear_reported_float_flags();
    {
        HK_BEGIN_NOGIL(n)
        result = what == NAN_MEAN ? nanmean_f64(data, (size_t)n) : nanvar_f64(data, (size_t)n, ddof);
        HK_END_NOGIL
    }
    const bool reported = hk_float_flags_reported();
    hk_clear_reported_float_flags();
    if (reported || !isfinite(result)) HK_DECLINE(NULL);
    if (what == NAN_STD) result = sqrt(result);
    PyObject *scalar = hk_scalar(NPY_DOUBLE, &result);
    if (scalar != NULL) hk_take(what == NAN_MEAN ? HK_NANMEAN_F64 : HK_NANVAR_F64);
    return scalar;
}

// np.nanmean(a, axis, dtype, out, keepdims, *, where): the array as
// nan_array_taken says, dtype and out absent or None, keepdims unset or
// False, where unset. The parameters are NumPy 2.3 to 2.5's.
static HK_NOINLINE PyObject *try_nanmean(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, AXIS, DTYPE, OUT, KEEPDIMS, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "dtype", "out", "keepdims", "where"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || !nan_array_taken(bound[A], bound[AXIS]) || !hk_is_absent(bound[DTYPE]) ||
        !hk_is_absent(bound[OUT]) || !nan_keepdims_off(bound[KEEPDIMS]) || !nan_keyword_unset(bound[WHERE])) {
        HK_DECLINE(NULL);
    }
    return nan_reduce((PyArrayObject *)bound[A], NAN_MEAN, 0);
}

static PyObject *call_nanmean(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_nanmean(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_NANMEAN);
    return functions[F_NANMEAN].original(callable, args, nargsf, kwnames);
}

// np.nanvar and np.nanstd(a, axis, dtype, out, ddof, keepdims, *, where,
// mean, correction): the array as nan_array_taken says, dtype and out absent
// or None, ddof as nan_ddof says, keepdims unset or False, where, mean and
// correction unset. The parameters are NumPy 2.3 to 2.5's.
static HK_NOINLINE PyObject *try_nanvar(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, nan_result what) {
    enum { A, AXIS, DTYPE, OUT, DDOF, KEEPDIMS, WHERE, MEAN, CORRECTION, PARAMETERS };
    static const char *const names[PARAMETERS] = {
        "a", "axis", "dtype", "out", "ddof", "keepdims", "where", "mean", "correction",
    };
    PyObject *bound[PARAMETERS];
    int64_t ddof;
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    if (bound[A] == NULL || !nan_array_taken(bound[A], bound[AXIS]) || !hk_is_absent(bound[DTYPE]) ||
        !hk_is_absent(bound[OUT]) || !nan_ddof(bound[DDOF], &ddof) || !nan_keepdims_off(bound[KEEPDIMS]) ||
        !nan_keyword_unset(bound[WHERE]) || !nan_keyword_unset(bound[MEAN]) ||
        !nan_keyword_unset(bound[CORRECTION])) {
        HK_DECLINE(NULL);
    }
    return nan_reduce((PyArrayObject *)bound[A], what, ddof);
}

static PyObject *call_nanvar(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_nanvar(args, PyVectorcall_NARGS(nargsf), kwnames, NAN_VAR);
    if (result != NULL) return result;
    hk_pass(HK_OP_NANVAR);
    return functions[F_NANVAR].original(callable, args, nargsf, kwnames);
}

// A call of np.nanstd passed on is not counted here: NumPy's nanstd calls
// np.nanvar with the same arguments, whose hook counts it.
static PyObject *call_nanstd(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_nanvar(args, PyVectorcall_NARGS(nargsf), kwnames, NAN_STD);
    if (result != NULL) return result;
    return functions[F_NANSTD].original(callable, args, nargsf, kwnames);
}

// ------------------------------------------------- calls on short arrays
//
// Four functions whose cost on a short array is NumPy's Python code around a
// call the binding can already answer, or answer without a loop worth a
// kernel (issue 278): np.nanargmax, np.mean, np.flatnonzero and np.ix_. Each
// takes only what it can answer with NumPy's bits and hands every other call
// to NumPy as it came. The fifth function of the issue, np.partition, has no
// hook. See docs/delivery-design.md, "Calling the kernel above NumPy's
// wrapper".

// True when an axis asks for every element of an array of `ndim`
// dimensions: absent or None, or for one dimension the Python int 0 or -1.
static bool axis_is_whole(PyObject *axis, int ndim) {
    if (hk_is_absent(axis)) return true;
    if (ndim != 1 || !PyLong_CheckExact(axis)) HK_DECLINE(false);
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 0 || value == -1);
}

// np.nanargmax(a) is NumPy's Python: _replace_nan copies the array and puts
// -inf where np.isnan finds a NaN, np.all and np.any test for a slice of
// NaN only, and np.argmax runs on the copy. Without a NaN the copy is the
// array, nothing raises, and the answer is np.argmax's on the array itself.
// The argmax kernels give NumPy's argmax, which is the index of the first NaN
// when there is one. So the element at the kernel's answer is a NaN exactly
// when the array holds one, and then the call is NumPy's, which answers it
// or raises "All-NaN slice encountered": no separate pass looks for a NaN.
// The test of that element is a quiet comparison: it raises no flag for a
// quiet NaN, and the flags a signalling one raised in the kernel or here
// are cleared before NumPy runs. The result is the np.intp NumPy returns.
static HK_NOINLINE PyObject *nanargmax_of(PyArrayObject *a) {
    const npy_intp n = PyArray_SIZE(a);
    // NumPy raises for an empty array; the kernels never see n = 0.
    if (n < 1) HK_DECLINE(NULL);
    npy_intp index;
    bool nan;
    hk_kernel row;
    // The interpreter lock stays held, as for np.argmax (hk_try_argext).
    if (PyArray_TYPE(a) == NPY_DOUBLE) {
        const hk_any_f64 *x = PyArray_DATA(a);
        index = (npy_intp)argmax_f64(PyArray_DATA(a), (size_t)n);
        nan = x[index] != x[index];
        row = HK_NANARGMAX_F64;
    } else {
        const hk_any_f32 *x = PyArray_DATA(a);
        index = (npy_intp)argmax_f32(PyArray_DATA(a), (size_t)n);
        nan = x[index] != x[index];
        row = HK_NANARGMAX_F32;
    }
    if (nan) {
        hk_clear_reported_float_flags();
        HK_DECLINE(NULL);
    }
    PyObject *result = hk_scalar(NPY_INTP, &index);
    if (result != NULL) hk_take(row);
    return result;
}

// np.nanargmax(a, axis, out, *, keepdims): a contiguous float32 or float64
// array (hk_is_flat), the axis as axis_is_whole says, out absent or None,
// keepdims unset or False. The parameters are NumPy 2.3 to 2.5's.
static HK_NOINLINE PyObject *try_nanargmax(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, AXIS, OUT, KEEPDIMS, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "out", "keepdims"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, KEEPDIMS, bound)) HK_DECLINE(NULL);
    PyObject *a = bound[A];
    if (a == NULL || !(hk_is_flat(a, NPY_DOUBLE) || hk_is_flat(a, NPY_FLOAT))) HK_DECLINE(NULL);
    if (!axis_is_whole(bound[AXIS], PyArray_NDIM((PyArrayObject *)a)) || !hk_is_absent(bound[OUT]) ||
        !nan_keepdims_off(bound[KEEPDIMS])) {
        HK_DECLINE(NULL);
    }
    return nanargmax_of((PyArrayObject *)a);
}

// Every call not taken is counted here. NumPy's function then calls
// np.argmax, whose hooks count or take that call as their own.
static PyObject *call_nanargmax(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 ? hk_is_plain_array(args[0]) : kwnames != NULL) {
        PyObject *result = try_nanargmax(args, nargs, kwnames);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_NANARGMAX);
    return functions[F_NANARGMAX].original(callable, args, nargsf, kwnames);
}

// np.mean(x) on float64 is NumPy's _methods._mean: the element count as an
// np.intp, np.add.reduce of the array, and the np.float64 sum divided by the
// count, `ret.dtype.type(ret / rcount)`. The division is NumPy's scalar
// arithmetic, which converts the count to a double (exact below 2^53) and
// divides once. The sum_f64 kernel gives np.add.reduce's bits for an
// aligned C-contiguous array (try_sum_f64); a C-contiguous array of more
// dimensions is reduced over its whole buffer as one run, in the same order,
// which the delivery check's matrices and cubes confirm. So the mean is the
// kernel's sum divided by the count in C, the same bits.
//
// NumPy warns or raises by np.errstate for what its arithmetic reports, so
// those calls are NumPy's: an empty array ("Mean of empty slice"), a sum
// that is not finite (a NaN, an infinity, an overflow, each with NumPy's
// warning and its NaN's bits), and a quotient that may underflow, recognised
// from the numbers: a magnitude below the smallest normal double from a sum
// that is not zero. A division of a finite sum by a count of at least one
// cannot overflow, divide by zero or be invalid. A zero sum divides to a
// zero of its sign, as in NumPy.
static HK_NOINLINE PyObject *mean_of(PyArrayObject *a) {
    const npy_intp n = PyArray_SIZE(a);
    if (n < 1) HK_DECLINE(NULL);
    double total;
    size_t status;
    {
        HK_BEGIN_NOGIL(n)
        status = sum_f64(PyArray_DATA(a), &total, (size_t)n);
        HK_END_NOGIL
    }
    hk_clear_reported_float_flags();
    if (status == HK_KERNEL_DECLINED) HK_DECLINE(NULL);
    double mean = total / (double)n;
    if (total != 0.0 && fabs(mean) < DBL_MIN) HK_DECLINE(NULL);
    // The division may have raised the precision flag, which NumPy leaves
    // clear; see try_median.
    hk_clear_float_flags();
    PyObject *result = hk_scalar(NPY_DOUBLE, &mean);
    if (result != NULL) hk_take(HK_MEAN_F64);
    return result;
}

// np.mean(a, axis, dtype, out, keepdims, *, where): an aligned C-contiguous
// float64 or float32 array, single axis or contiguous tuple of axes, dtype and
// out absent or None, keepdims unset or bool, where unset.
static HK_NOINLINE PyObject *try_mean(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { A, AXIS, DTYPE, OUT, KEEPDIMS, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"a", "axis", "dtype", "out", "keepdims", "where"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    PyObject *a = bound[A];
    if (a == NULL || !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) ||
        !nan_keyword_unset(bound[WHERE])) {
        HK_DECLINE(NULL);
    }
    return hk_try_mean_axis(a, bound[AXIS], bound[KEEPDIMS], numpy_no_value);
}

// Every call not taken is counted here. np.mean on any other element type,
// and on arrays it leaves, is NumPy's. The element type of an array given by
// position is tested first.
static PyObject *call_mean(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 ? hk_is_plain_array(args[0]) &&
                         (PyArray_TYPE((PyArrayObject *)args[0]) == NPY_DOUBLE ||
                          PyArray_TYPE((PyArrayObject *)args[0]) == NPY_FLOAT)
                   : kwnames != NULL) {
        if (nargs == 1 && kwnames == NULL && hk_is_flat(args[0], NPY_DOUBLE) &&
            PyArray_ISALIGNED((PyArrayObject *)args[0])) {
            PyObject *result = mean_of((PyArrayObject *)args[0]);
            if (result != NULL) return result;
        } else {
            PyObject *result = try_mean(args, nargs, kwnames);
            if (result != NULL) return result;
        }
    }
    hk_pass(HK_OP_MEAN);
    return functions[F_MEAN].original(callable, args, nargsf, kwnames);
}

// np.var(a, axis, dtype, out, ddof, keepdims, *, where, mean, correction) and
// np.std(...) share the same parameter list.
static HK_NOINLINE PyObject *try_var_std(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames, bool is_std) {
    enum { A, AXIS, DTYPE, OUT, DDOF, KEEPDIMS, WHERE, MEAN, CORRECTION, PARAMETERS };
    static const char *const names[PARAMETERS] = {
        "a", "axis", "dtype", "out", "ddof", "keepdims", "where", "mean", "correction",
    };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    PyObject *a = bound[A];
    if (a == NULL || !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) ||
        !nan_keyword_unset(bound[WHERE]) || !nan_keyword_unset(bound[MEAN]) ||
        !nan_keyword_unset(bound[CORRECTION])) {
        HK_DECLINE(NULL);
    }
    if (is_std) {
        return hk_try_std_axis(a, bound[AXIS], bound[DDOF], bound[KEEPDIMS], numpy_no_value);
    }
    return hk_try_var_axis(a, bound[AXIS], bound[DDOF], bound[KEEPDIMS], numpy_no_value);
}

static PyObject *call_var(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 ? hk_is_plain_array(args[0]) &&
                         (PyArray_TYPE((PyArrayObject *)args[0]) == NPY_DOUBLE ||
                          PyArray_TYPE((PyArrayObject *)args[0]) == NPY_FLOAT)
                   : kwnames != NULL) {
        PyObject *result = try_var_std(args, nargs, kwnames, false);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_VAR);
    return functions[F_VAR].original(callable, args, nargsf, kwnames);
}

static PyObject *call_std(HK_VECTORCALL_PARAMETERS) {
    const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    if (nargs >= 1 ? hk_is_plain_array(args[0]) &&
                         (PyArray_TYPE((PyArrayObject *)args[0]) == NPY_DOUBLE ||
                          PyArray_TYPE((PyArrayObject *)args[0]) == NPY_FLOAT)
                   : kwnames != NULL) {
        PyObject *result = try_var_std(args, nargs, kwnames, true);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_STD);
    return functions[F_STD].original(callable, args, nargsf, kwnames);
}

// np.flatnonzero(mask) on a C-contiguous boolean array of any number of
// dimensions: hk_try_flatnonzero. Every call not taken is counted here;
// NumPy's function then calls mask.nonzero(), whose hook may take it.
static PyObject *call_flatnonzero(HK_VECTORCALL_PARAMETERS) {
    if (PyVectorcall_NARGS(nargsf) == 1 && kwnames == NULL && hk_is_flat(args[0], NPY_BOOL)) {
        PyObject *result = hk_try_flatnonzero(args[0]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_FLATNONZERO);
    return functions[F_FLATNONZERO].original(callable, args, nargsf, kwnames);
}

// One argument of np.ix_ as the one-dimensional array NumPy's ix_ reshapes,
// or NULL with no exception set when the call is NumPy's. NumPy's ix_ turns
// a sequence into an array with np.asarray, which makes a list or tuple of
// Python ints that all fit int64 an np.intp array, C-contiguous and its own;
// an empty one is float64 and ix_ casts it to np.intp. An ndarray is used as
// it is. Taken here: an exact list or tuple whose items are exact Python
// ints (not bools, which make a mask) that fit int64, read into a new
// np.intp array, and an exact ndarray of one dimension of an integer type,
// given back with a new reference. Anything else, a mask among them, is
// NumPy's.
static PyArrayObject *ix_flat(PyObject *item) {
    if (hk_is_plain_array(item)) {
        PyArrayObject *array = (PyArrayObject *)item;
        if (PyArray_NDIM(array) != 1 || !PyTypeNum_ISINTEGER(PyArray_TYPE(array))) HK_DECLINE(NULL);
        Py_INCREF(item);
        return array;
    }
    if (!PyList_CheckExact(item) && !PyTuple_CheckExact(item)) HK_DECLINE(NULL);
    // The items of the list or tuple, as an array of borrowed references.
    PyObject **items = PySequence_Fast_ITEMS(item);
    npy_intp n = PySequence_Fast_GET_SIZE(item);
    PyArrayObject *flat = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_INTP);
    if (flat == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    // A new array, aligned by NumPy's allocator.
    npy_intp *out = PyArray_DATA(flat);
    for (npy_intp i = 0; i < n; i++) {
        int overflow = 0;
        if (!PyLong_CheckExact(items[i])) {
            Py_DECREF(flat);
            HK_DECLINE(NULL);
        }
        const long long value = PyLong_AsLongLongAndOverflow(items[i], &overflow);
        if (overflow != 0) {
            Py_DECREF(flat);
            HK_DECLINE(NULL);
        }
        out[i] = (npy_intp)value;
    }
    return flat;
}

// np.ix_(*sequences): for each argument k of nd, the one-dimensional array
// ix_flat gives, reshaped by NumPy's own reshape (PyArray_Newshape, which
// the method `reshape` calls) to length 1 along every axis but k. The
// results are NumPy's: views of the arrays NumPy's ix_ would have built,
// with the same shapes, strides, flags and bases. Every element is read
// here, so the gain is the Python around it: np.asarray, np.issubdtype and
// the method call, per argument. NULL with no exception set when the call
// is NumPy's: no argument, more than NumPy's dimensions, or an argument
// ix_flat leaves.
static HK_NOINLINE PyObject *try_ix(PyObject *const *args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > NPY_MAXDIMS) HK_DECLINE(NULL);
    npy_intp shape[NPY_MAXDIMS];
    for (Py_ssize_t k = 0; k < nargs; k++) shape[k] = 1;
    PyArray_Dims dims = {shape, (int)nargs};
    PyObject *result = PyTuple_New(nargs);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    for (Py_ssize_t k = 0; k < nargs; k++) {
        PyArrayObject *flat = ix_flat(args[k]);
        if (flat == NULL) {
            Py_DECREF(result);
            HK_DECLINE(NULL);
        }
        shape[k] = PyArray_DIM(flat, 0);
        PyObject *view = PyArray_Newshape(flat, &dims, NPY_CORDER);
        shape[k] = 1;
        Py_DECREF(flat);
        if (view == NULL) {
            PyErr_Clear();
            Py_DECREF(result);
            HK_DECLINE(NULL);
        }
        PyTuple_SET_ITEM(result, k, view);
    }
    hk_take(HK_IX_I64);
    return result;
}

// np.ix_ takes its sequences by position only. Every call not taken is
// counted here.
static PyObject *call_ix(HK_VECTORCALL_PARAMETERS) {
    if (kwnames == NULL) {
        PyObject *result = try_ix(args, PyVectorcall_NARGS(nargsf));
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_IX);
    return functions[F_IX].original(callable, args, nargsf, kwnames);
}

// ---------------------------------------------------------- take_along_axis

// True when this NumPy's np.take_along_axis defines default axis=-1 (NumPy
// 2.3 and later). Checked once at install time by prepare_take_along_axis.
static bool take_along_axis_has_default_axis;

static bool take_along_axis_prepared = false;

static int prepare_take_along_axis(PyObject *object) {
    if (take_along_axis_prepared) return 0;
    bool has_default = false;
    int status = 0;
    PyObject *implementation = PyObject_GetAttrString(object, "_implementation");
    if (implementation == NULL && PyErr_Occurred() && !hk_is_decline_error()) return -1;
    PyObject *defaults = implementation ? PyObject_GetAttrString(implementation, "__defaults__") : NULL;
    if (defaults == NULL && PyErr_Occurred() && !hk_is_decline_error()) {
        status = -1;
    } else if (defaults != NULL && PyTuple_Check(defaults) && PyTuple_GET_SIZE(defaults) == 1) {
        PyObject *def = PyTuple_GET_ITEM(defaults, 0);
        if (PyLong_CheckExact(def)) {
            int overflow = 0;
            const long value = PyLong_AsLongAndOverflow(def, &overflow);
            if (overflow == 0 && value == -1) has_default = true;
        }
    }
    Py_XDECREF(defaults);
    Py_XDECREF(implementation);
    if (status == 0) {
        PyErr_Clear();
        take_along_axis_has_default_axis = has_default;
        take_along_axis_prepared = true;
    }
    return status;
}

// Gather loop for np.take_along_axis, specialized by element width and index
// type. Each index is read once into a local variable before the unsigned
// bounds check so a concurrent writer cannot cause an out-of-bounds read.
#define DEFINE_TAA_LOOP(NAME, ELEM, IDX, SIGNED)                                                       \
    static inline bool NAME(const ELEM *src, const IDX *idx, ELEM *dst, size_t outer, size_t m,        \
                            size_t j, size_t inner) {                                                  \
        if (inner == 1) {                                                                              \
            for (size_t o = 0; o < outer; o++) {                                                       \
                const ELEM *s = src + o * m;                                                           \
                ELEM *d = dst + o * j;                                                                 \
                const IDX *ix = idx + o * j;                                                           \
                for (size_t p = 0; p < j; p++) {                                                       \
                    const uint64_t pos = (SIGNED) ? (uint64_t)(int64_t)ix[p] : (uint64_t)ix[p];        \
                    if (pos >= m) return false;                                                        \
                    d[p] = s[pos];                                                                     \
                }                                                                                      \
            }                                                                                          \
            return true;                                                                               \
        }                                                                                              \
        for (size_t o = 0; o < outer; o++) {                                                           \
            const ELEM *s_base = src + o * m * inner;                                                  \
            ELEM *d_base = dst + o * j * inner;                                                        \
            const IDX *ix_base = idx + o * j * inner;                                                  \
            for (size_t p = 0; p < j; p++) {                                                           \
                ELEM *d_row = d_base + p * inner;                                                      \
                const IDX *ix_row = ix_base + p * inner;                                               \
                for (size_t k = 0; k < inner; k++) {                                                   \
                    const uint64_t pos = (SIGNED) ? (uint64_t)(int64_t)ix_row[k] : (uint64_t)ix_row[k]; \
                    if (pos >= m) return false;                                                        \
                    d_row[k] = s_base[pos * inner + k];                                                \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
        return true;                                                                                   \
    }

DEFINE_TAA_LOOP(taa_64_u8, hk_any_u64, uint8_t, false)
DEFINE_TAA_LOOP(taa_64_i8, hk_any_u64, int8_t, true)
DEFINE_TAA_LOOP(taa_64_u16, hk_any_u64, hk_any_u16, false)
DEFINE_TAA_LOOP(taa_64_i16, hk_any_u64, hk_any_i16, true)
DEFINE_TAA_LOOP(taa_64_u32, hk_any_u64, hk_any_u32, false)
DEFINE_TAA_LOOP(taa_64_i32, hk_any_u64, hk_any_i32, true)
DEFINE_TAA_LOOP(taa_64_u64, hk_any_u64, hk_any_u64, false)
DEFINE_TAA_LOOP(taa_64_i64, hk_any_u64, hk_any_i64, true)

DEFINE_TAA_LOOP(taa_32_u8, hk_any_u32, uint8_t, false)
DEFINE_TAA_LOOP(taa_32_i8, hk_any_u32, int8_t, true)
DEFINE_TAA_LOOP(taa_32_u16, hk_any_u32, hk_any_u16, false)
DEFINE_TAA_LOOP(taa_32_i16, hk_any_u32, hk_any_i16, true)
DEFINE_TAA_LOOP(taa_32_u32, hk_any_u32, hk_any_u32, false)
DEFINE_TAA_LOOP(taa_32_i32, hk_any_u32, hk_any_i32, true)
DEFINE_TAA_LOOP(taa_32_u64, hk_any_u32, hk_any_u64, false)
DEFINE_TAA_LOOP(taa_32_i64, hk_any_u32, hk_any_i64, true)

#undef DEFINE_TAA_LOOP

static HK_NOINLINE bool taa_dispatch(const char *src, const char *idx, char *dst, size_t elem, size_t idx_size,
                                     bool idx_signed, size_t outer, size_t m, size_t j, size_t inner) {
    if (elem == 8) {
        const hk_any_u64 *s = (const hk_any_u64 *)src;
        hk_any_u64 *d = (hk_any_u64 *)dst;
        switch (idx_size) {
        case 1: return idx_signed ? taa_64_i8(s, (const int8_t *)idx, d, outer, m, j, inner)
                                  : taa_64_u8(s, (const uint8_t *)idx, d, outer, m, j, inner);
        case 2: return idx_signed ? taa_64_i16(s, (const hk_any_i16 *)idx, d, outer, m, j, inner)
                                  : taa_64_u16(s, (const hk_any_u16 *)idx, d, outer, m, j, inner);
        case 4: return idx_signed ? taa_64_i32(s, (const hk_any_i32 *)idx, d, outer, m, j, inner)
                                  : taa_64_u32(s, (const hk_any_u32 *)idx, d, outer, m, j, inner);
        default: return idx_signed ? taa_64_i64(s, (const hk_any_i64 *)idx, d, outer, m, j, inner)
                                   : taa_64_u64(s, (const hk_any_u64 *)idx, d, outer, m, j, inner);
        }
    } else {
        const hk_any_u32 *s = (const hk_any_u32 *)src;
        hk_any_u32 *d = (hk_any_u32 *)dst;
        switch (idx_size) {
        case 1: return idx_signed ? taa_32_i8(s, (const int8_t *)idx, d, outer, m, j, inner)
                                  : taa_32_u8(s, (const uint8_t *)idx, d, outer, m, j, inner);
        case 2: return idx_signed ? taa_32_i16(s, (const hk_any_i16 *)idx, d, outer, m, j, inner)
                                  : taa_32_u16(s, (const hk_any_u16 *)idx, d, outer, m, j, inner);
        case 4: return idx_signed ? taa_32_i32(s, (const hk_any_i32 *)idx, d, outer, m, j, inner)
                                  : taa_32_u32(s, (const hk_any_u32 *)idx, d, outer, m, j, inner);
        default: return idx_signed ? taa_32_i64(s, (const hk_any_i64 *)idx, d, outer, m, j, inner)
                                   : taa_32_u64(s, (const hk_any_u64 *)idx, d, outer, m, j, inner);
        }
    }
}

static HK_NOINLINE PyObject *try_take_along_axis(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { ARR, INDICES, AXIS, PARAMETERS };
    static const char *const names[PARAMETERS] = {"arr", "indices", "axis"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    PyObject *arr_obj = bound[ARR], *idx_obj = bound[INDICES], *axis_obj = bound[AXIS];
    if (arr_obj == NULL || idx_obj == NULL) HK_DECLINE(NULL);
    if (axis_obj == NULL && !take_along_axis_has_default_axis) HK_DECLINE(NULL);
    if (!hk_is_plain_array(arr_obj) || !hk_is_plain_array(idx_obj)) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)arr_obj, *idx = (PyArrayObject *)idx_obj;
    const int a_type = PyArray_TYPE(a);
    const size_t elem = (size_t)PyArray_ITEMSIZE(a);
    if (!(PyTypeNum_ISINTEGER(a_type) || PyTypeNum_ISFLOAT(a_type)) || (elem != 4 && elem != 8) ||
        !PyArray_ISNOTSWAPPED(a) || PyArray_NDIM(a) < 1 || !PyArray_IS_C_CONTIGUOUS(a)) {
        HK_DECLINE(NULL);
    }
    const int idx_type = PyArray_TYPE(idx);
    const size_t idx_size = (size_t)PyArray_ITEMSIZE(idx);
    if (!PyTypeNum_ISINTEGER(idx_type) || (idx_size != 1 && idx_size != 2 && idx_size != 4 && idx_size != 8) ||
        !PyArray_ISNOTSWAPPED(idx) || PyArray_NDIM(idx) < 1 || !PyArray_IS_C_CONTIGUOUS(idx)) {
        HK_DECLINE(NULL);
    }
    if (PyArray_SIZE(a) < 1 || PyArray_SIZE(idx) < 1) HK_DECLINE(NULL);

    size_t outer = 1, m = 1, j = 1, inner = 1;
    int out_ndim = 0;
    npy_intp out_shape[NPY_MAXDIMS];
    if (axis_obj == Py_None) {
        if (PyArray_NDIM(idx) != 1) HK_DECLINE(NULL);
        m = (size_t)PyArray_SIZE(a);
        j = (size_t)PyArray_DIM(idx, 0);
        out_ndim = 1;
        out_shape[0] = (npy_intp)j;
    } else {
        long ax;
        if (axis_obj == NULL) {
            ax = -1;
        } else if (PyLong_CheckExact(axis_obj)) {
            int overflow = 0;
            ax = PyLong_AsLongAndOverflow(axis_obj, &overflow);
            if (overflow != 0) HK_DECLINE(NULL);
        } else {
            HK_DECLINE(NULL);
        }
        const int a_dims = PyArray_NDIM(a);
        if (ax < 0) ax += a_dims;
        if (ax < 0 || ax >= a_dims) HK_DECLINE(NULL);
        if (PyArray_NDIM(idx) != a_dims) HK_DECLINE(NULL);
        for (int d = 0; d < a_dims; d++) {
            if (d != ax && PyArray_DIM(idx, d) != PyArray_DIM(a, d)) HK_DECLINE(NULL);
            out_shape[d] = (d == ax) ? PyArray_DIM(idx, d) : PyArray_DIM(a, d);
            if (d < ax) outer *= (size_t)PyArray_DIM(a, d);
            else if (d == ax) {
                m = (size_t)PyArray_DIM(a, d);
                j = (size_t)PyArray_DIM(idx, d);
            } else inner *= (size_t)PyArray_DIM(a, d);
        }
        out_ndim = a_dims;
    }

    PyArray_Descr *descr = PyArray_DESCR(a);
    Py_INCREF(descr);
    PyObject *result = PyArray_NewFromDescr(&PyArray_Type, descr, out_ndim, out_shape, NULL, NULL, 0, NULL);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    const bool idx_signed = PyTypeNum_ISSIGNED(idx_type);
    const npy_intp out_size = PyArray_SIZE((PyArrayObject *)result);
    bool done;
    {
        HK_BEGIN_NOGIL(out_size)
        done = taa_dispatch(PyArray_DATA(a), PyArray_DATA(idx), PyArray_DATA((PyArrayObject *)result), elem, idx_size,
                            idx_signed, outer, m, j, inner);
        HK_END_NOGIL
    }
    if (!done) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(elem == 4 ? HK_TAKE_ALONG_AXIS_32 : HK_TAKE_ALONG_AXIS_64);
    return result;
}

static PyObject *call_take_along_axis(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = try_take_along_axis(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_TAKE_ALONG_AXIS);
    return functions[F_TAKE_ALONG_AXIS].original(callable, args, nargsf, kwnames);
}

// ---------------------------------------------------------------------- fft

static PyObject *call_fft_fft(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_fft(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_FFT);
    return functions[F_FFT_FFT].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_ifft(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_ifft(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_IFFT);
    return functions[F_FFT_IFFT].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_rfft(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_rfft(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_RFFT);
    return functions[F_FFT_RFFT].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_irfft(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_irfft(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_IRFFT);
    return functions[F_FFT_IRFFT].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_fft2(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_fft2(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_FFT2);
    return functions[F_FFT_FFT2].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_ifft2(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_ifft2(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_IFFT2);
    return functions[F_FFT_IFFT2].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_rfft2(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_rfft2(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_RFFT2);
    return functions[F_FFT_RFFT2].original(callable, args, nargsf, kwnames);
}

static PyObject *call_fft_irfft2(HK_VECTORCALL_PARAMETERS) {
    PyObject *result = hk_try_fft_irfft2(args, PyVectorcall_NARGS(nargsf), kwnames);
    if (result != NULL) return result;
    hk_pass(HK_OP_IRFFT2);
    return functions[F_FFT_IRFFT2].original(callable, args, nargsf, kwnames);
}

// ----------------------------------------------------------------- the hook

static hk_function functions[F_COUNT] = {
    [F_ARGMAX] = {"argmax", call_argmax, NULL, NULL, NULL, NULL},
    [F_ARGMIN] = {"argmin", call_argmin, NULL, NULL, NULL, NULL},
    [F_COUNT_NONZERO] = {"count_nonzero", call_count_nonzero, NULL, NULL, NULL, NULL},
    [F_SUM] = {"sum", call_sum, prepare_nan_function, NULL, NULL, NULL},
    [F_HISTOGRAM] = {"histogram", call_histogram, NULL, NULL, NULL, NULL},
    [F_BINCOUNT] = {"bincount", call_bincount, NULL, NULL, NULL, NULL},
    [F_ISIN] = {"isin", call_isin, NULL, NULL, NULL, NULL},
    [F_INTERP] = {"interp", call_interp, NULL, NULL, NULL, NULL},
    [F_COMPRESS] = {"compress", call_compress, NULL, NULL, NULL, NULL},
    [F_EXTRACT] = {"extract", call_extract, NULL, NULL, NULL, NULL},
    [F_PUTMASK] = {"putmask", call_putmask, NULL, NULL, NULL, NULL},
    [F_COPYTO] = {"copyto", call_copyto, NULL, NULL, NULL, NULL},
    [F_WHERE] = {"where", call_where, NULL, NULL, NULL, NULL},
    [F_CLIP] = {"clip", call_clip, prepare_clip, NULL, NULL, NULL},
    [F_ANY] = {"any", call_any, NULL, NULL, NULL, NULL},
    [F_ROUND] = {"round", call_round, NULL, NULL, NULL, NULL},
    [F_AROUND] = {"around", call_around, NULL, NULL, NULL, NULL},
    [F_MEDIAN] = {"median", call_median, NULL, NULL, NULL, NULL},
    [F_QUANTILE] = {"quantile", call_quantile, prepare_quantile, NULL, NULL, NULL},
    [F_PERCENTILE] = {"percentile", call_percentile, prepare_percentile, NULL, NULL, NULL},
    [F_UNIQUE] = {"unique", call_unique, NULL, NULL, NULL, NULL},
    [F_SORT] = {"sort", call_sort, NULL, NULL, NULL, NULL},
    [F_NANMEAN] = {"nanmean", call_nanmean, prepare_nan_function, NULL, NULL, NULL},
    [F_NANVAR] = {"nanvar", call_nanvar, prepare_nan_function, NULL, NULL, NULL},
    [F_NANSTD] = {"nanstd", call_nanstd, prepare_nan_function, NULL, NULL, NULL},
    [F_NANARGMAX] = {"nanargmax", call_nanargmax, prepare_nan_function, NULL, NULL, NULL},
    [F_MEAN] = {"mean", call_mean, prepare_nan_function, NULL, NULL, NULL},
    [F_VAR] = {"var", call_var, prepare_nan_function, NULL, NULL, NULL},
    [F_STD] = {"std", call_std, prepare_nan_function, NULL, NULL, NULL},
    [F_FLATNONZERO] = {"flatnonzero", call_flatnonzero, NULL, NULL, NULL, NULL},
    [F_IX] = {"ix_", call_ix, NULL, NULL, NULL, NULL},
    [F_TAKE_ALONG_AXIS] = {"take_along_axis", call_take_along_axis, prepare_take_along_axis, NULL, NULL, NULL},
    [F_FFT_FFT] = {"fft", call_fft_fft, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_IFFT] = {"ifft", call_fft_ifft, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_RFFT] = {"rfft", call_fft_rfft, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_IRFFT] = {"irfft", call_fft_irfft, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_FFT2] = {"fft2", call_fft_fft2, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_IFFT2] = {"ifft2", call_fft_ifft2, hk_prepare_fft_ifft2, NULL, NULL, "numpy.fft"},
    [F_FFT_RFFT2] = {"rfft2", call_fft_rfft2, NULL, NULL, NULL, "numpy.fft"},
    [F_FFT_IRFFT2] = {"irfft2", call_fft_irfft2, hk_prepare_fft_irfft2, NULL, NULL, "numpy.fft"},
};

// Return the address of the call pointer inside a callable object, or NULL
// with an exception set if its type does not use the vectorcall protocol.
static vectorcallfunc *call_pointer(PyObject *object) {
    PyTypeObject *type = Py_TYPE(object);
    if (!PyType_HasFeature(type, Py_TPFLAGS_HAVE_VECTORCALL) || type->tp_vectorcall_offset <= 0) {
        PyErr_Format(PyExc_TypeError, "%s objects have no call pointer to hook", type->tp_name);
        HK_DECLINE(NULL);
    }
    return (vectorcallfunc *)((char *)object + type->tp_vectorcall_offset);
}

// Point the function at the binding. See hk_hook.apply.
static int function_apply(int index) {
    const char *mod_name = functions[index].module ? functions[index].module : "numpy";
    PyObject *mod = PyImport_ImportModule(mod_name);
    if (mod == NULL) return -1;
    PyObject *object = PyObject_GetAttrString(mod, functions[index].attribute);
    Py_DECREF(mod);
    if (object == NULL) return -1;
    vectorcallfunc *pointer = call_pointer(object);
    if (pointer == NULL || *pointer == NULL) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "the function has no call pointer set");
        Py_DECREF(object);
        return -1;
    }
    if (functions[index].prepare != NULL && functions[index].prepare(object) != 0) {
        Py_DECREF(object);
        return -1;
    }
    functions[index].object = object;
    functions[index].original = *pointer;
    *pointer = functions[index].wrapper;
    return 0;
}

// Put NumPy's call pointer back. See hk_hook.remove.
static int function_remove(int index) {
    PyObject *object = functions[index].object;
    if (object == NULL) return 0;
    vectorcallfunc *pointer = call_pointer(object);
    if (pointer == NULL) {
        PyErr_Clear();
        return 0;
    }
    if (*pointer != functions[index].wrapper) return 0;
    *pointer = functions[index].original;
    functions[index].object = NULL;
    Py_DECREF(object);
    return 1;
}

hk_hook hk_function_hooks[] = {
    {"function.argmax", function_apply, function_remove, F_ARGMAX, false},
    {"function.argmin", function_apply, function_remove, F_ARGMIN, false},
    {"function.count_nonzero", function_apply, function_remove, F_COUNT_NONZERO, false},
    {"function.sum", function_apply, function_remove, F_SUM, false},
    {"function.histogram", function_apply, function_remove, F_HISTOGRAM, false},
    {"function.bincount", function_apply, function_remove, F_BINCOUNT, false},
    {"function.isin", function_apply, function_remove, F_ISIN, false},
    {"function.interp", function_apply, function_remove, F_INTERP, false},
    {"function.compress", function_apply, function_remove, F_COMPRESS, false},
    {"function.extract", function_apply, function_remove, F_EXTRACT, false},
    {"function.putmask", function_apply, function_remove, F_PUTMASK, false},
    {"function.copyto", function_apply, function_remove, F_COPYTO, false},
    {"function.where", function_apply, function_remove, F_WHERE, false},
    {"function.clip", function_apply, function_remove, F_CLIP, false},
    {"function.any", function_apply, function_remove, F_ANY, false},
    {"function.round", function_apply, function_remove, F_ROUND, false},
    {"function.around", function_apply, function_remove, F_AROUND, false},
    {"function.median", function_apply, function_remove, F_MEDIAN, false},
    {"function.quantile", function_apply, function_remove, F_QUANTILE, false},
    {"function.percentile", function_apply, function_remove, F_PERCENTILE, false},
    {"function.unique", function_apply, function_remove, F_UNIQUE, false},
    {"function.sort", function_apply, function_remove, F_SORT, false},
    {"function.nanmean", function_apply, function_remove, F_NANMEAN, false},
    {"function.nanvar", function_apply, function_remove, F_NANVAR, false},
    {"function.nanstd", function_apply, function_remove, F_NANSTD, false},
    {"function.nanargmax", function_apply, function_remove, F_NANARGMAX, false},
    {"function.mean", function_apply, function_remove, F_MEAN, false},
    {"function.var", function_apply, function_remove, F_VAR, false},
    {"function.std", function_apply, function_remove, F_STD, false},
    {"function.flatnonzero", function_apply, function_remove, F_FLATNONZERO, false},
    {"function.ix_", function_apply, function_remove, F_IX, false},
    {"function.take_along_axis", function_apply, function_remove, F_TAKE_ALONG_AXIS, false},
    {"function.fft.fft", function_apply, function_remove, F_FFT_FFT, false},
    {"function.fft.ifft", function_apply, function_remove, F_FFT_IFFT, false},
    {"function.fft.rfft", function_apply, function_remove, F_FFT_RFFT, false},
    {"function.fft.irfft", function_apply, function_remove, F_FFT_IRFFT, false},
    {"function.fft.fft2", function_apply, function_remove, F_FFT_FFT2, false},
    {"function.fft.ifft2", function_apply, function_remove, F_FFT_IFFT2, false},
    {"function.fft.rfft2", function_apply, function_remove, F_FFT_RFFT2, false},
    {"function.fft.irfft2", function_apply, function_remove, F_FFT_IRFFT2, false},
    {NULL, NULL, NULL, 0, false},
};
