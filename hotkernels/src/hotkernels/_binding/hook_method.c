// Method hook: the C function pointer in a type's method table.
//
// Each method of a built-in type is described by a PyMethodDef in a table
// inside NumPy, and every way of calling the method, including a bound method
// saved earlier, reads the function pointer from that entry at the time of the
// call. Changing the pointer hooks the method and leaves `np.ndarray.astype`
// the same object. NumPy's own functions of the same name call the method, so
// `np.nonzero(x)` and `np.cumsum(x)` arrive here too. `np.sum(x)` does not:
// it has its own function hook. `np.argmax(x)` and `np.clip(x, lo, hi)` have
// one as well, and arrive here only when it passed them on.
//
// `np.cumsum(x, out=o)` and `x.cumsum(out=o)` reach the cumsum method with
// `out` and are taken when `o` is a fresh place for the result: one
// contiguous dimension of the result's length and type, sharing no byte with
// `x`, or for int64 `x` itself, which the kernels compute in place. The
// method then returns `o`, as NumPy does. Any other `out` is NumPy's.
//
// `np.any(m, axis=1)` does not arrive here either: for a plain ndarray it calls
// `np.logical_or.reduce` itself, and it has a function hook of its own.
//
// Most of the hooked methods are ndarray's. Two are the ufunc type's:
// `accumulate` and `reduceat`, which every ufunc object shares, so
// `np.maximum.accumulate(x)` and `np.add.accumulate(x)` reach the same entry
// and the wrapper tells them apart by `self`.
//
// A method is called in one of several conventions, recorded in the entry's
// flags. A wrapper must have the shape the flags say, so a hook is applied
// only when the flags are the ones its wrapper was written for.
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

#if defined(__x86_64__)
#include <immintrin.h>
#endif

// The methods that are hooked, as indices into `methods`.
enum { M_ASTYPE, M_SUM, M_MEAN, M_VAR, M_STD, M_NONZERO, M_CUMSUM, M_SEARCHSORTED, M_ARGMAX, M_ARGMIN, M_CLIP, M_ACCUMULATE, M_REDUCEAT,
       M_ANY, M_ROUND, M_ARGSORT, M_SORT, M_TAKE, M_PUT, M_COUNT };

// The type whose method table holds a hooked method. The ufunc type is reached
// through NumPy's table of pointers, which is filled only when the module is
// imported, so a method names its type by this and not by a pointer.
typedef enum { OWNER_NDARRAY, OWNER_UFUNC } hk_owner;

// A method called with an argument array and keyword names
// (METH_FASTCALL | METH_KEYWORDS). CPython names this type differently
// across versions.
typedef PyObject *(*hk_fast_keywords)(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                      PyObject *kwnames);

// One hooked method.
typedef struct {
    // Method name on its type.
    const char *name;
    // The type whose method it is.
    hk_owner owner;
    // Fetches what the wrapper compares its arguments with, before the hook is
    // first applied. Returns 0, or -1 with an exception set. NULL when the
    // wrapper needs nothing.
    int (*prepare)(void);
    // Calling convention the wrapper implements, as PyMethodDef.ml_flags.
    int flags;
    // The binding's function, stored as the generic pointer type.
    PyCFunction wrapper;
    // Optional alternate calling convention (0 / NULL when unused), for
    // methods whose ml_flags changed across NumPy releases (e.g. NumPy 2.6).
    int alt_flags;
    PyCFunction alt_wrapper;
    // NumPy's table entry, set while the hook is applied.
    PyMethodDef *definition;
    // The wrapper actually installed in definition->ml_meth.
    PyCFunction installed;
    // NumPy's own function, kept while the hook is applied.
    PyCFunction original;
} hk_method;

static hk_method methods[M_COUNT];

// cumsum's parameters, as indices into CUMSUM_PARAMETERS and into the array
// cumsum_bind fills.
enum { CUMSUM_AXIS, CUMSUM_DTYPE, CUMSUM_OUT, CUMSUM_PARAMETER_COUNT };

// The names of cumsum's parameters, in order.
static const char *const CUMSUM_PARAMETERS[CUMSUM_PARAMETER_COUNT] = {"axis", "dtype", "out"};

// Floating-point exceptions NumPy can turn into a warning or an error.
#define HK_REPORTED_EXCEPTIONS (FE_INVALID | FE_OVERFLOW | FE_DIVBYZERO | FE_UNDERFLOW)

// NumPy's internal NPY_ARRAY_WARN_ON_WRITE flag (bit 31): set on writeable
// views returned by np.broadcast_arrays so the first write emits a
// DeprecationWarning. Declining such arrays hands the call to NumPy, which
// emits the warning (or raises if warnings are errors) and clears the flag.
#define METHOD_WARN_ON_WRITE 0x80000000U

static inline bool method_writeable_clean(PyArrayObject *a) {
    return ((unsigned int)PyArray_FLAGS(a) & (NPY_ARRAY_WRITEABLE | METHOD_WARN_ON_WRITE)) == NPY_ARRAY_WRITEABLE;
}

// Allocate a new array of `src`'s dtype, preserving dtype metadata when
// present and using PyArray_SimpleNew on the common metadata-free path.
static inline PyObject *method_new_like_dtype(PyArrayObject *src, int ndim, npy_intp *dims, int type_num) {
    PyArray_Descr *descr = PyArray_DESCR(src);
    if (__builtin_expect(PyDataType_METADATA(descr) != NULL, 0)) {
        Py_INCREF(descr);
        return PyArray_NewFromDescr(&PyArray_Type, descr, ndim, dims, NULL, NULL, 0, NULL);
    }
    return PyArray_SimpleNew(ndim, dims, type_num);
}

// ------------------------------------------------------------------ astype

// The types `np.float32` and `np.int64` and their dtype objects, which NumPy
// keeps one of each of. Fetched when the hook is applied.
static PyObject *float32_type;
static PyObject *float32_descr;
static PyObject *int64_type;
static PyObject *int64_descr;

// Fetch the float32 and int64 objects. See hk_method.prepare.
static int astype_prepare(void) {
    if (float32_descr != NULL && int64_descr != NULL) return 0;
    float32_type = (PyObject *)&PyFloatArrType_Type;
    int64_type = (PyObject *)&PyLongArrType_Type;
    if (float32_descr == NULL) float32_descr = (PyObject *)PyArray_DescrFromType(NPY_FLOAT);
    if (int64_descr == NULL) int64_descr = (PyObject *)PyArray_DescrFromType(NPY_INT64);
    return float32_descr == NULL || int64_descr == NULL ? -1 : 0;
}

// True when `dtype`, the argument of astype, is the type object `type`, the
// dtype object `descr`, or one of the strings `name` and `code`. The objects
// are compared by identity, which is the cheapest test and comes first:
// astype is called with a type object far more often than with anything
// else.
static bool names_type(PyObject *dtype, PyObject *type, PyObject *descr, const char *name, const char *code) {
    if (dtype == type || dtype == descr) return true;
    if (PyUnicode_CheckExact(dtype)) {
        return PyUnicode_CompareWithASCIIString(dtype, name) == 0 || PyUnicode_CompareWithASCIIString(dtype, code) == 0;
    }
    HK_DECLINE(false);
}

// True when `dtype` names native float32 in one of the usual spellings: the
// type `np.float32`, its dtype object, or the strings "float32" and "f4".
static bool names_float32(PyObject *dtype) {
    return names_type(dtype, float32_type, float32_descr, "float32", "f4");
}

// True when `dtype` names native int64: the type `np.int64` (which is also
// `np.intp`), its dtype object, or the strings "int64" and "i8". The int64
// type is C's long on the platforms the binding is built for, NPY_INT64 here.
static bool names_int64(PyObject *dtype) {
    return names_type(dtype, int64_type, int64_descr, "int64", "i8");
}

// ---- float64 to float32 and int16 to int64, on short arrays
//
// No kernel serves either cast: each is one conversion instruction per
// vector, and the compiled C below already runs at the processor's limit
// (docs/coverage-gaps-design.md). What a short call costs is NumPy's call
// path, so the method hook runs the loop itself, up to CAST_F64_F32_MAX_N or
// CAST_I16_I64_MAX_N elements; above it the call goes on to NumPy, uncounted,
// as every such cast was before. The float64 limit differs by architecture.
//
// int16 to int64 widens with the sign and is exact. float64 to float32
// rounds to nearest, ties to even, by the same conversion instruction
// NumPy's loop uses, so a NaN keeps the payload bits that fit and an
// infinity stays one. A finite value too large for float32 overflows to an
// infinity, and NumPy warns ("overflow encountered in cast"); one too small
// raises the underflow flag, which np.errstate can make an error; and a
// signalling NaN raises the invalid flag. NumPy clears the four flags it
// reports before the cast and reports any the cast raised, so a call that
// raises one is passed on, for NumPy to cast again and warn.

// Most elements of a float64 array the binding's loop casts to float32, and
// of an int16 array it casts to int64: the largest power of two at which
// `x.astype(...)` was still at least 1.5x faster than NumPy from Python
// (issue 99's rule), measured on each architecture
// (docs/coverage-gaps-design.md, "Short-array loops"). The gain is smaller
// than the sum's, since a cast's result is a new array, which costs the
// binding as much to allocate as it costs NumPy.
#if defined(__aarch64__)
// Apple M1 Pro: 1.6x and 1.5x at 1,024, 1.45x and 1.33x at 2,048. Below
// HK_NOGIL_MIN_N, so the lock is never released.
#define CAST_F64_F32_MAX_N 1024
#define CAST_I16_I64_MAX_N 1024
#else
// Intel Core i5-14600KF: the float64 cast 1.77x to 1.88x at 131,072, with
// the lock released from HK_NOGIL_MIN_N, and 1.03x to 1.08x at 262,144;
// NumPy's own loop for it is slower than the compiled one up to there. The
// int16 cast 1.68x at 1,024 and 1.44x at 2,048, below HK_NOGIL_MIN_N.
#define CAST_F64_F32_MAX_N 131072
#define CAST_I16_I64_MAX_N 1024
#endif

// out[i] = (float)x[i] for the `n` elements at `x`, in the current rounding
// mode. Compiled for the kernels' level, as NumPy's loop is vectorised.
static HK_TARGET_KERNEL_LEVEL void cast_f64_f32_loop(const hk_any_f64 *restrict x, float *restrict out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = (float)x[i];
}

// out[i] = x[i] widened with its sign, for the `n` elements at `x`.
static HK_TARGET_KERNEL_LEVEL void cast_i16_i64_loop(const hk_any_i16 *restrict x, int64_t *restrict out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = x[i];
}

// A new array of `x`'s shape and of type `type_num`, for the result of a
// cast, or NULL with no exception set if there is no memory for it.
static PyObject *new_cast_result(PyArrayObject *x, int type_num) {
    PyObject *result = PyArray_SimpleNew(PyArray_NDIM(x), PyArray_DIMS(x), type_num);
    if (result == NULL) PyErr_Clear();
    return result;
}

// Convert a contiguous uint8 array to float32: the cast_u8_f32 kernel. The
// result has the shape of the input.
static HK_NOINLINE PyObject *try_astype_u8_f32(PyArrayObject *x) {
    PyObject *result = new_cast_result(x, NPY_FLOAT);
    if (result == NULL) HK_DECLINE(NULL);
    const npy_intp n = PyArray_SIZE(x);
    HK_BEGIN_NOGIL(n)
    cast_u8_f32(PyArray_DATA(x), PyArray_DATA((PyArrayObject *)result), (size_t)n);
    HK_END_NOGIL
    hk_take(HK_CAST_U8_F32);
    return result;
}

// Convert a contiguous float64 array of at most CAST_F64_F32_MAX_N elements
// to float32. A cast that raises a flag NumPy reports is NumPy's.
static HK_NOINLINE PyObject *try_astype_f64_f32(PyArrayObject *x) {
    const npy_intp n = PyArray_SIZE(x);
    if (n > CAST_F64_F32_MAX_N) HK_DECLINE(NULL);
    PyObject *result = new_cast_result(x, NPY_FLOAT);
    if (result == NULL) HK_DECLINE(NULL);
    hk_clear_reported_float_flags();
    {
        HK_BEGIN_NOGIL(n)
        cast_f64_f32_loop(PyArray_DATA(x), PyArray_DATA((PyArrayObject *)result), (size_t)n);
        HK_END_NOGIL
    }
    if (hk_float_flags_reported()) {
        hk_clear_reported_float_flags();
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(HK_CAST_F64_F32);
    return result;
}

// Convert a contiguous int16 array of at most CAST_I16_I64_MAX_N elements to
// int64.
static HK_NOINLINE PyObject *try_astype_i16_i64(PyArrayObject *x) {
    const npy_intp n = PyArray_SIZE(x);
    if (n > CAST_I16_I64_MAX_N) HK_DECLINE(NULL);
    PyObject *result = new_cast_result(x, NPY_INT64);
    if (result == NULL) HK_DECLINE(NULL);
    cast_i16_i64_loop(PyArray_DATA(x), PyArray_DATA((PyArrayObject *)result), (size_t)n);
    hk_take(HK_CAST_I16_I64);
    return result;
}

// x.astype(t) for a contiguous array, `dtype` the one argument: uint8 to
// float32 at any size, float64 to float32 and int16 to int64 on short arrays.
// Returns NULL with no exception set for a call that is NumPy's.
static HK_NOINLINE PyObject *try_astype(PyObject *self, PyObject *dtype) {
    if (hk_is_flat(self, NPY_UINT8)) return names_float32(dtype) ? try_astype_u8_f32((PyArrayObject *)self) : NULL;
    if (hk_is_flat(self, NPY_DOUBLE)) return names_float32(dtype) ? try_astype_f64_f32((PyArrayObject *)self) : NULL;
    if (hk_is_flat(self, NPY_INT16)) return names_int64(dtype) ? try_astype_i16_i64((PyArrayObject *)self) : NULL;
    HK_DECLINE(NULL);
}

// x.astype(t) with every argument but the type at its default: see
// try_astype.
static PyObject *method_astype(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs == 1 && kwnames == NULL) {
        PyObject *result = try_astype(self, args[0]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_ASTYPE);
    return ((hk_fast_keywords)(void (*)(void))methods[M_ASTYPE].original)(self, args, nargs, kwnames);
}

// ------------------------------------------------------ sum, mean, var, std

// numpy._NoValue, cached for method.sum / method.mean / method.var / method.std.
static PyObject *method_no_value;

static int prepare_method_no_value(void) {
    if (method_no_value != NULL) return 0;
    PyObject *numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) {
        PyErr_Clear();
        return 0;
    }
    method_no_value = PyObject_GetAttrString(numpy, "_NoValue");
    Py_DECREF(numpy);
    if (method_no_value == NULL) PyErr_Clear();
    return 0;
}

static inline bool method_keyword_unset(PyObject *value) {
    return value == NULL || (method_no_value != NULL && value == method_no_value);
}

// x.sum(axis, dtype, out, keepdims, initial, where) with `dtype` and `out`
// absent or None, `initial` and `where` unset: hk_try_sum_axis.
static HK_NOINLINE PyObject *try_sum_axis_method(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                 PyObject *kwnames) {
    enum { AXIS, DTYPE, OUT, KEEPDIMS, INITIAL, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "dtype", "out", "keepdims", "initial", "where"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) || !method_keyword_unset(bound[INITIAL]) ||
        !method_keyword_unset(bound[WHERE])) {
        HK_DECLINE(NULL);
    }
    return hk_try_sum_axis(self, bound[AXIS], bound[KEEPDIMS], method_no_value);
}

// x.sum() with no arguments, and x.sum(axis=..., keepdims=...) via reduce_axis.c.
static PyObject *method_sum(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (nargs == 0 && kwnames == NULL) {
        PyObject *result = hk_try_sum(self);
        if (result != NULL) return result;
    } else if (hk_is_plain_array(self)) {
        PyObject *result = try_sum_axis_method(self, args, nargs, kwnames);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_SUM);
    return ((hk_fast_keywords)(void (*)(void))methods[M_SUM].original)(self, args, nargs, kwnames);
}

// x.mean(axis, dtype, out, keepdims, *, where): hk_try_mean_axis.
static HK_NOINLINE PyObject *try_mean_method(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                             PyObject *kwnames) {
    enum { AXIS, DTYPE, OUT, KEEPDIMS, WHERE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "dtype", "out", "keepdims", "where"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) || !method_keyword_unset(bound[WHERE])) {
        HK_DECLINE(NULL);
    }
    return hk_try_mean_axis(self, bound[AXIS], bound[KEEPDIMS], method_no_value);
}

static PyObject *method_mean(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        const int type_num = PyArray_TYPE((PyArrayObject *)self);
        if (type_num == NPY_DOUBLE || type_num == NPY_FLOAT) {
            PyObject *result = try_mean_method(self, args, nargs, kwnames);
            if (result != NULL) return result;
        }
    }
    hk_pass(HK_OP_MEAN);
    return ((hk_fast_keywords)(void (*)(void))methods[M_MEAN].original)(self, args, nargs, kwnames);
}

// x.var / x.std(axis, dtype, out, ddof, keepdims, *, where, mean).
static HK_NOINLINE PyObject *try_var_std_method(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                PyObject *kwnames, bool is_std) {
    enum { AXIS, DTYPE, OUT, DDOF, KEEPDIMS, WHERE, MEAN, PARAMETERS };
    static const char *const names[PARAMETERS] = {
        "axis", "dtype", "out", "ddof", "keepdims", "where", "mean",
    };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, WHERE, bound)) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT]) || !method_keyword_unset(bound[WHERE]) ||
        !method_keyword_unset(bound[MEAN])) {
        HK_DECLINE(NULL);
    }
    if (is_std) {
        return hk_try_std_axis(self, bound[AXIS], bound[DDOF], bound[KEEPDIMS], method_no_value);
    }
    return hk_try_var_axis(self, bound[AXIS], bound[DDOF], bound[KEEPDIMS], method_no_value);
}

static PyObject *method_var(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        const int type_num = PyArray_TYPE((PyArrayObject *)self);
        if (type_num == NPY_DOUBLE || type_num == NPY_FLOAT) {
            PyObject *result = try_var_std_method(self, args, nargs, kwnames, false);
            if (result != NULL) return result;
        }
    }
    hk_pass(HK_OP_VAR);
    return ((hk_fast_keywords)(void (*)(void))methods[M_VAR].original)(self, args, nargs, kwnames);
}

static PyObject *method_std(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        const int type_num = PyArray_TYPE((PyArrayObject *)self);
        if (type_num == NPY_DOUBLE || type_num == NPY_FLOAT) {
            PyObject *result = try_var_std_method(self, args, nargs, kwnames, true);
            if (result != NULL) return result;
        }
    }
    hk_pass(HK_OP_STD);
    return ((hk_fast_keywords)(void (*)(void))methods[M_STD].original)(self, args, nargs, kwnames);
}

// ----------------------------------------------------------------- nonzero

// mask.nonzero() for a contiguous one-dimensional boolean array: a tuple
// holding one int64 array of the positions that are True.
//
// The kernel's output is scratch: given n mask bytes it may write anywhere in
// room for n indices, whatever it reports. It used to run on a buffer of n
// indices of the binding's own, and the reported ones were copied into an
// array of exactly that size. At a million elements, half True, that copy is
// as much again as the kernel's own stores: about 85 µs beside its 150 µs
// (Apple M1 Pro).
//
// So the mask is counted first, in the pass that checks its bytes, and the
// result is allocated at its final size, `count` indices. The kernel is then
// given as many mask bytes at a time as the result has room for, straight
// into the result: a piece of b bytes writes inside room for b indices,
// whatever it holds. The first piece is `count` bytes long, and each after it
// as long as the room the pieces before left. Where less room is left than
// NONZERO_BLOCK, pieces of NONZERO_BLOCK go through a buffer on the stack and
// their indices are copied in: fewer in all than a block holds. Running the
// kernel on a buffer of n indices that becomes the result, shrunk with
// realloc, took 0.5 ms, since macOS moves a block that large.
//
// A piece's indices must be the array's, not the piece's. The
// nonzero_from_bool kernel is given the index of the piece's first byte and
// writes them so, with no second pass over the indices
// (docs/nonzero-from-design.md). On both architectures it is an assembly
// kernel; nonzero_bool, which counts from 0, needed that second pass, and took
// 38 µs of the 200 for it at a million elements, half True, on the Apple M1
// Pro.
//
// Another thread may write to the mask while the lock is released. If the
// kernel then reports more or fewer indices than were counted, a piece that
// would pass the end of the result, or a result left short, drops it and
// sends the call to NumPy. A byte above 1 written after the count is the
// hazard it was before (issue 8).

// The indices the buffer on the stack holds, 16 KB, and the mask bytes given
// to the kernel at a time for the density probe and near the end of a result.
#define NONZERO_BLOCK 2048
// Largest True count in the first NONZERO_BLOCK bytes (12.5%) for which
// nonzero_indices runs into the per-thread buffer without counting the rest
// of the mask first (issue 482 / docs/selection-count-design.md).
#define NONZERO_SPARSE_LIMIT (NONZERO_BLOCK / 8)

// The kernel that serves one-dimensional nonzero, as report() counts it.
#define NONZERO_1D_KERNEL HK_NONZERO_FROM_BOOL

// The indices of the True bytes among the `n` at `mask` (offset by `base`)
// into `out`, which holds exactly `count` of them: the number `mask` had when
// it was counted. `on_stack` is a caller-provided buffer of NONZERO_BLOCK
// int64s. False if the mask no longer has `count` or the kernel declines,
// when `out` is not the answer; nothing is written outside `out` all the same.
static HK_NOINLINE bool nonzero_into(const bool *mask, size_t n, int64_t *out, size_t count, size_t base,
                                     int64_t *on_stack) {
    size_t placed = 0;
    for (size_t done = 0; done < n;) {
        const size_t room = count - placed, left = n - done;
        // Straight into the result when its room holds a block or the rest
        // of the mask; through the buffer on the stack otherwise.
        const bool direct = room >= NONZERO_BLOCK || room >= left;
        size_t piece = direct ? room : NONZERO_BLOCK;
        if (piece > left) piece = left;
        int64_t *at = out + placed;
        const size_t found = hk_fn_nonzero_from_bool(mask + done, direct ? at : on_stack, piece, base + done);
        if (found == HK_KERNEL_DECLINED || found > room) HK_DECLINE(false);
        if (!direct) memcpy(at, on_stack, found * sizeof(int64_t));
        placed += found;
        done += piece;
    }
    return placed == count;
}

// Run the prefix of one-dimensional nonzero without counting the mask first,
// mirroring compress_prefix in hook_index.c: piece 0 of up to NONZERO_BLOCK
// bytes runs into `on_stack` to measure density; sparse masks continue into
// this thread's HK_SELECT_BUF_BYTES buffer without calling
// hk_mask_count_nonzero; dense masks (or a buffer that fills mid-way) count
// only the remaining bytes [done, n) into `*out_rest_count`. Returns false if
// the kernel declines (a dirty mask byte on ARM64).
static HK_NOINLINE bool nonzero_prefix(const bool *mask, size_t n, int64_t *on_stack, int64_t **out_src,
                                       size_t *out_placed, size_t *out_done, size_t *out_rest_count) {
    const size_t first_block = n < NONZERO_BLOCK ? n : NONZERO_BLOCK;
    const size_t first = hk_fn_nonzero_from_bool(mask, on_stack, first_block, 0);
    if (first == HK_KERNEL_DECLINED) HK_DECLINE(false);
    if (first_block == n) {
        *out_src = on_stack;
        *out_placed = first;
        *out_done = n;
        *out_rest_count = 0;
        return true;
    }
    if (first <= NONZERO_SPARSE_LIMIT) {
        int64_t *buf = hk_select_buffer();
        if (buf != NULL) {
            const size_t buf_cap = HK_SELECT_BUF_BYTES / sizeof(int64_t);
            memcpy(buf, on_stack, first * sizeof(int64_t));
            size_t placed = first;
            size_t done = first_block;
            while (done < n) {
                const size_t room = buf_cap - placed;
                const size_t left = n - done;
                if (room < left && room < NONZERO_BLOCK) break;
                const size_t piece = left < room ? left : room;
                const size_t found = hk_fn_nonzero_from_bool(mask + done, buf + placed, piece, done);
                if (found == HK_KERNEL_DECLINED) HK_DECLINE(false);
                placed += found;
                done += piece;
            }
            *out_src = buf;
            *out_placed = placed;
            *out_done = done;
            *out_rest_count = done < n ? hk_mask_count_nonzero((const uint8_t *)mask + done, n - done) : 0;
            return true;
        }
    }
    *out_src = on_stack;
    *out_placed = first;
    *out_done = first_block;
    *out_rest_count = hk_mask_count_nonzero((const uint8_t *)mask + first_block, n - first_block);
    return true;
}

// The indices of the True bytes among the `n` at `mask` into `out`, which
// has room for `n`. Returns how many, or HK_KERNEL_DECLINED.
static inline size_t nonzero_whole(const bool *mask, int64_t *out, size_t n) {
    return hk_fn_nonzero_from_bool(mask, out, n, 0);
}

// Return a 1-D view of `base`, a new (count, 1) intp array holding the
// nonzero indices, matching NumPy's PyArray_Nonzero layout (shape (count,),
// stride sizeof(npy_intp), owndata=False, base=base). Steals `base`.
static PyObject *nonzero_1d_view(PyObject *base) {
    PyArrayObject *arr = (PyArrayObject *)base;
    npy_intp count = PyArray_DIM(arr, 0);
    npy_intp stride = (npy_intp)sizeof(npy_intp);
    PyArray_Descr *descr = PyArray_DescrFromType(NPY_INTP);
    if (descr == NULL) {
        Py_DECREF(base);
        return NULL;
    }
    PyObject *view = PyArray_NewFromDescr(&PyArray_Type, descr, 1, &count, &stride, PyArray_BYTES(arr),
                                          PyArray_FLAGS(arr), NULL);
    if (view == NULL) {
        Py_DECREF(base);
        return NULL;
    }
    // PyArray_SetBaseObject steals a reference to `base` even on failure.
    if (PyArray_SetBaseObject((PyArrayObject *)view, base) < 0) {
        Py_DECREF(view);
        return NULL;
    }
    return view;
}

// nonzero of a mask of at most HK_STACK_SCRATCH_BYTES / 8 elements: the
// kernel run on a buffer on the stack, and the indices copied into a new
// (count, 1) base array returned through a 1-D view matching NumPy's
// PyArray_Nonzero. `n` is below HK_NOGIL_MIN_N, so the lock is held.
static PyObject *nonzero_small(PyArrayObject *mask, npy_intp n) {
    int64_t on_stack[HK_STACK_SCRATCH_BYTES / sizeof(int64_t)];
    const size_t found = nonzero_whole(PyArray_DATA(mask), on_stack, (size_t)n);
    if (found == HK_KERNEL_DECLINED) HK_DECLINE(NULL);
    npy_intp shape[2] = {(npy_intp)found, 1};
    PyObject *base = PyArray_SimpleNew(2, shape, NPY_INTP);
    if (base == NULL) HK_DECLINE(NULL);
    if (found > 0) memcpy(PyArray_DATA((PyArrayObject *)base), on_stack, found * sizeof(int64_t));
    return nonzero_1d_view(base);
}

// The int64 1-D view of the positions of the True bytes of `mask`, of `n`
// elements, or NULL (with or without an exception set) when the call is
// NumPy's. See the comment above NONZERO_BLOCK.
static PyObject *nonzero_indices(PyArrayObject *mask, npy_intp n) {
    if ((size_t)n * sizeof(int64_t) <= HK_STACK_SCRATCH_BYTES) return nonzero_small(mask, n);
    int64_t on_stack[NONZERO_BLOCK];
    const bool *mask_data = PyArray_DATA(mask);
    int64_t *src = NULL;
    size_t placed = 0, done = 0, rest_count = 0;
    bool ok;
    {
        HK_BEGIN_NOGIL(n)
        ok = nonzero_prefix(mask_data, (size_t)n, on_stack, &src, &placed, &done, &rest_count);
        HK_END_NOGIL
    }
    if (!ok) HK_DECLINE(NULL);
    npy_intp shape[2] = {(npy_intp)(placed + rest_count), 1};
    PyObject *base = PyArray_SimpleNew(2, shape, NPY_INTP);
    if (base == NULL) HK_DECLINE(NULL);
    int64_t *out = PyArray_DATA((PyArrayObject *)base);
    const npy_intp work = done < (size_t)n ? n - (npy_intp)done : (npy_intp)placed;
    {
        // The result is new: no other thread can see it yet.
        HK_BEGIN_NOGIL(work)
        if (placed > 0) memcpy(out, src, placed * sizeof(int64_t));
        if (done < (size_t)n) {
            ok = nonzero_into(mask_data + done, (size_t)n - done, out + placed, rest_count, done, on_stack);
        }
        HK_END_NOGIL
    }
    if (!ok) {
        Py_DECREF(base);
        HK_DECLINE(NULL);
    }
    return nonzero_1d_view(base);
}

// mask.nonzero() for a contiguous one-dimensional boolean array, or NULL
// when the call is NumPy's. See the comment above NONZERO_BLOCK.
static HK_NOINLINE PyObject *try_nonzero_1d(PyArrayObject *mask) {
    PyObject *indices = nonzero_indices(mask, PyArray_SIZE(mask));
    PyObject *result = NULL;
    if (indices != NULL) {
        result = PyTuple_Pack(1, indices);
        Py_DECREF(indices);
    }
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(NONZERO_1D_KERNEL);
    return result;
}

// The dimensions of a boolean matrix whose nonzero the binding builds: a row
// index and a column index per True element.
#define NONZERO_2D_DIMENSIONS 2

// The tuple NumPy's nonzero returns for `pairs`, a new (count, 2) int64 array
// of (row, column) pairs: two one-dimensional views of it, of its first and
// its second column, with a stride of one pair. This is how NumPy builds it
// (PyArray_Nonzero): the views have `pairs` as their base and its flags, and
// when there are no pairs both start at its first byte. Steals `pairs`.
static PyObject *pair_views(PyObject *pairs) {
    PyArrayObject *base = (PyArrayObject *)pairs;
    npy_intp count = PyArray_DIM(base, 0);
    npy_intp stride = NONZERO_2D_DIMENSIONS * (npy_intp)sizeof(npy_intp);
    PyObject *result = PyTuple_New(NONZERO_2D_DIMENSIONS);
    for (int i = 0; result != NULL && i < NONZERO_2D_DIMENSIONS; i++) {
        const npy_intp offset = count == 0 ? 0 : i * (npy_intp)sizeof(npy_intp);
        PyObject *view = PyArray_NewFromDescr(&PyArray_Type, PyArray_DescrFromType(NPY_INTP), 1, &count, &stride,
                                              PyArray_BYTES(base) + offset, PyArray_FLAGS(base), NULL);
        if (view == NULL) {
            Py_CLEAR(result);
            break;
        }
        Py_INCREF(pairs);
        if (PyArray_SetBaseObject((PyArrayObject *)view, pairs) < 0) {
            Py_DECREF(view);
            Py_CLEAR(result);
            break;
        }
        PyTuple_SET_ITEM(result, i, view);
    }
    Py_DECREF(pairs);
    return result;
}

// Elements processed per band by try_nonzero_2d. Worst-case output is
// 2 * NONZERO_2D_BAND_ELEMS * sizeof(int64_t) = 32 KiB (2048 pairs), fitting
// inside L1d cache on both Apple M1 Pro (128 KiB) and Intel Raptor Lake (48 KiB).
#define NONZERO_2D_BAND_ELEMS 2048

// Copy `found` (row, column) pairs from `src` to `dst`, adding `row_off` to
// each row index and `col_off` to each column index. Uses 128-bit NEON adds on
// ARM64 and 256-bit AVX2 adds on x86-64 so dense bands stay bandwidth-bound.
static HK_TARGET_KERNEL_LEVEL void nonzero_2d_copy_shift(int64_t *dst, const int64_t *src, size_t found,
                                                         int64_t row_off, int64_t col_off) {
    if (row_off == 0 && col_off == 0) {
        memcpy(dst, src, found * NONZERO_2D_DIMENSIONS * sizeof(int64_t));
        return;
    }
#if defined(__aarch64__)
    const int64x2_t off = {row_off, col_off};
    size_t i = 0;
    for (; i + 4 <= found; i += 4) {
        const int64x2_t p0 = vaddq_s64(vld1q_s64(src + i * 2), off);
        const int64x2_t p1 = vaddq_s64(vld1q_s64(src + i * 2 + 2), off);
        const int64x2_t p2 = vaddq_s64(vld1q_s64(src + i * 2 + 4), off);
        const int64x2_t p3 = vaddq_s64(vld1q_s64(src + i * 2 + 6), off);
        vst1q_s64(dst + i * 2, p0);
        vst1q_s64(dst + i * 2 + 2, p1);
        vst1q_s64(dst + i * 2 + 4, p2);
        vst1q_s64(dst + i * 2 + 6, p3);
    }
    for (; i < found; i++) {
        dst[i * 2] = src[i * 2] + row_off;
        dst[i * 2 + 1] = src[i * 2 + 1] + col_off;
    }
#elif defined(__x86_64__)
    const __m256i off = _mm256_set_epi64x(col_off, row_off, col_off, row_off);
    size_t i = 0;
    for (; i + 4 <= found; i += 4) {
        const __m256i p0 = _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(src + i * 2)), off);
        const __m256i p1 = _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)(src + i * 2 + 4)), off);
        _mm256_storeu_si256((__m256i *)(dst + i * 2), p0);
        _mm256_storeu_si256((__m256i *)(dst + i * 2 + 4), p1);
    }
    for (; i < found; i++) {
        dst[i * 2] = src[i * 2] + row_off;
        dst[i * 2 + 1] = src[i * 2 + 1] + col_off;
    }
#else
    for (size_t i = 0; i < found; i++) {
        dst[i * 2] = src[i * 2] + row_off;
        dst[i * 2 + 1] = src[i * 2 + 1] + col_off;
    }
#endif
}

// mask.nonzero() for a C-contiguous two-dimensional boolean array: the
// nonzero_2d_bool kernel writes the (row, column) pair of each True element
// in C order, which is the array NumPy builds and returns two views of.
//
// For tiny matrices (worst-case 2n int64 fitting in HK_STACK_SCRATCH_BYTES),
// the kernel runs in one pass on a stack buffer. For larger matrices, True
// elements are counted first with hk_mask_count_nonzero so the output array
// `pairs` of exact shape (count, 2) is allocated once (matching NumPy's ~1x
// peak RSS instead of allocating a full 2n scratch buffer alongside `pairs`).
// The mask is then processed in row bands (or column chunks when a single row
// exceeds NONZERO_2D_BAND_ELEMS) using a small 32 KiB L1-resident scratch
// buffer, staying strictly inside the kernel's 2 * chunk_elems output
// contract. If another thread mutates `mask` so a band encounters a byte
// above 1 or the total count changes, no byte is written past `pairs` and the
// call is declined to NumPy.
static HK_NOINLINE PyObject *try_nonzero_2d(PyArrayObject *mask) {
    const npy_intp n = PyArray_SIZE(mask);
    if (n == 0) {
        npy_intp shape[NONZERO_2D_DIMENSIONS] = {0, NONZERO_2D_DIMENSIONS};
        PyObject *pairs = PyArray_SimpleNew(NONZERO_2D_DIMENSIONS, shape, NPY_INTP);
        PyObject *result = pairs != NULL ? pair_views(pairs) : NULL;
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        hk_take(HK_NONZERO_2D_BOOL);
        return result;
    }

    const uint8_t *mask_bytes = (const uint8_t *)PyArray_DATA(mask);
    const size_t nrows = (size_t)PyArray_DIM(mask, 0);
    const size_t width = (size_t)PyArray_DIM(mask, 1);

    if ((size_t)n * NONZERO_2D_DIMENSIONS * sizeof(int64_t) <= HK_STACK_SCRATCH_BYTES) {
        int64_t on_stack[HK_STACK_SCRATCH_BYTES / sizeof(int64_t)];
        const size_t wrote = hk_fn_nonzero_2d_bool((const bool *)mask_bytes, on_stack, (size_t)n, width);
        if (wrote == HK_KERNEL_DECLINED) HK_DECLINE(NULL);
        const npy_intp count = (npy_intp)(wrote / NONZERO_2D_DIMENSIONS);
        npy_intp shape[NONZERO_2D_DIMENSIONS] = {count, NONZERO_2D_DIMENSIONS};
        PyObject *pairs = PyArray_SimpleNew(NONZERO_2D_DIMENSIONS, shape, NPY_INTP);
        PyObject *result = NULL;
        if (pairs != NULL) {
            if (count > 0) {
                memcpy(PyArray_DATA((PyArrayObject *)pairs), on_stack,
                       (size_t)count * NONZERO_2D_DIMENSIONS * sizeof(int64_t));
            }
            result = pair_views(pairs);
        }
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        hk_take(HK_NONZERO_2D_BOOL);
        return result;
    }

    size_t count;
    {
        HK_BEGIN_NOGIL(n)
        count = hk_mask_count_nonzero(mask_bytes, (size_t)n);
        HK_END_NOGIL
    }

    npy_intp shape[NONZERO_2D_DIMENSIONS] = {(npy_intp)count, NONZERO_2D_DIMENSIONS};
    PyObject *pairs = PyArray_SimpleNew(NONZERO_2D_DIMENSIONS, shape, NPY_INTP);
    if (pairs == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    if (count == 0) {
        PyObject *result = pair_views(pairs);
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
        hk_take(HK_NONZERO_2D_BOOL);
        return result;
    }

    int64_t *scratch = malloc(NONZERO_2D_BAND_ELEMS * NONZERO_2D_DIMENSIONS * sizeof(int64_t));
    if (scratch == NULL) {
        Py_DECREF(pairs);
        HK_DECLINE(NULL);
    }

    int64_t *dst = (int64_t *)PyArray_DATA((PyArrayObject *)pairs);
    size_t placed = 0;
    bool ok = true;
    {
        HK_BEGIN_NOGIL(n)
        if (width <= NONZERO_2D_BAND_ELEMS) {
            const size_t band_rows = NONZERO_2D_BAND_ELEMS / width;
            for (size_t r = 0; r < nrows; r += band_rows) {
                const size_t this_rows = nrows - r < band_rows ? nrows - r : band_rows;
                const size_t band_elems = this_rows * width;
                const size_t wrote = hk_fn_nonzero_2d_bool((const bool *)(mask_bytes + r * width), scratch,
                                                           band_elems, width);
                if (wrote == HK_KERNEL_DECLINED) {
                    ok = false;
                    break;
                }
                const size_t found = wrote / NONZERO_2D_DIMENSIONS;
                if (found > count - placed) {
                    ok = false;
                    break;
                }
                if (found > 0) {
                    nonzero_2d_copy_shift(dst + placed * NONZERO_2D_DIMENSIONS, scratch, found, (int64_t)r, 0);
                    placed += found;
                }
            }
        } else {
            for (size_t r = 0; r < nrows && ok; r++) {
                const uint8_t *row_ptr = mask_bytes + r * width;
                for (size_t c = 0; c < width; c += NONZERO_2D_BAND_ELEMS) {
                    const size_t chunk_elems = width - c < NONZERO_2D_BAND_ELEMS ? width - c : NONZERO_2D_BAND_ELEMS;
                    const size_t wrote = hk_fn_nonzero_2d_bool((const bool *)(row_ptr + c), scratch, chunk_elems,
                                                               chunk_elems);
                    if (wrote == HK_KERNEL_DECLINED) {
                        ok = false;
                        break;
                    }
                    const size_t found = wrote / NONZERO_2D_DIMENSIONS;
                    if (found > count - placed) {
                        ok = false;
                        break;
                    }
                    if (found > 0) {
                        nonzero_2d_copy_shift(dst + placed * NONZERO_2D_DIMENSIONS, scratch, found, (int64_t)r,
                                              (int64_t)c);
                        placed += found;
                    }
                }
            }
        }
        HK_END_NOGIL
    }
    free(scratch);
    if (!ok || placed != count) {
        Py_DECREF(pairs);
        HK_DECLINE(NULL);
    }
    PyObject *result = pair_views(pairs);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(HK_NONZERO_2D_BOOL);
    return result;
}

// mask.nonzero() for a contiguous boolean array of one dimension or two. Shared with the function hook for np.where(mask). Any other
// array is left to NumPy.
HK_NOINLINE PyObject *hk_try_nonzero(PyObject *self) {
    if (!hk_is_flat(self, NPY_BOOL)) HK_DECLINE(NULL);
    PyArrayObject *mask = (PyArrayObject *)self;
    if (PyArray_NDIM(mask) == 1) return try_nonzero_1d(mask);
    if (PyArray_NDIM(mask) == NONZERO_2D_DIMENSIONS) return try_nonzero_2d(mask);
    HK_DECLINE(NULL);
}

// np.flatnonzero is np.nonzero(np.ravel(mask))[0]. For a C-contiguous mask
// the ravel is a view of the same bytes in the same order, so the answer is
// the one-dimensional nonzero of its buffer: the array try_nonzero_1d puts
// in its tuple, without the tuple.
HK_NOINLINE PyObject *hk_try_flatnonzero(PyObject *mask) {
    PyArrayObject *m = (PyArrayObject *)mask;
    PyObject *indices = nonzero_indices(m, PyArray_SIZE(m));
    if (indices == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    hk_take(HK_FLATNONZERO_BOOL);
    return indices;
}

// Called with a tuple of positional arguments (METH_VARARGS, NumPy <= 2.5).
static PyObject *method_nonzero(PyObject *self, PyObject *args) {
    if (PyTuple_GET_SIZE(args) == 0) {
        PyObject *result = hk_try_nonzero(self);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_NONZERO);
    return methods[M_NONZERO].original(self, args);
}

// Called with no arguments (METH_NOARGS, NumPy 2.6+).
static PyObject *method_nonzero_noargs(PyObject *self, PyObject *ignored) {
    PyObject *result = hk_try_nonzero(self);
    if (result != NULL) return result;
    hk_pass(HK_OP_NONZERO);
    return methods[M_NONZERO].original(self, ignored);
}

// ------------------------------------------------------------------ cumsum

// Bind the arguments of a cumsum call, a tuple and a dictionary, to its three
// parameters: `bound` gets each argument, or NULL for one not given. Returns
// false for a call NumPy must judge: more than three positional arguments, a
// keyword that is not a parameter, or one given twice. np.cumsum(x) passes all
// three by keyword, as `x.cumsum(axis=None, dtype=None, out=None)`.
static HK_NOINLINE bool cumsum_bind(PyObject *args, PyObject *kwargs, PyObject *bound[CUMSUM_PARAMETER_COUNT]) {
    const Py_ssize_t positional = PyTuple_GET_SIZE(args);
    if (positional > CUMSUM_PARAMETER_COUNT) HK_DECLINE(false);
    for (Py_ssize_t i = 0; i < CUMSUM_PARAMETER_COUNT; i++) bound[i] = i < positional ? PyTuple_GET_ITEM(args, i) : NULL;
    if (kwargs == NULL) return true;
    PyObject *key, *value;
    Py_ssize_t position = 0;
    while (PyDict_Next(kwargs, &position, &key, &value)) {
        Py_ssize_t i = 0;
        while (i < CUMSUM_PARAMETER_COUNT && !(PyUnicode_CheckExact(key) && hk_text_is(key, CUMSUM_PARAMETERS[i]))) {
            i++;
        }
        if (i == CUMSUM_PARAMETER_COUNT || bound[i] != NULL) HK_DECLINE(false);
        bound[i] = value;
    }
    return true;
}

// The kernel for `x.cumsum()` on this array: int64 and bool always, float32
// and float64 when install(inexact=True) was given. Returns HK_KERNEL_COUNT when
// there is none. This is tested before the arguments are looked at: most
// calls are for another element type, and rejecting those must cost almost
// nothing.
static hk_kernel cumsum_kernel(PyObject *self) {
    if (hk_is_flat(self, NPY_INT64)) return HK_CUMSUM_I64;
    if (hk_is_flat(self, NPY_BOOL)) return HK_CUMSUM_BOOL;
    if (hk_inexact && hk_is_flat(self, NPY_FLOAT)) return HK_CUMSUM_F32;
    if (hk_inexact && hk_is_flat(self, NPY_DOUBLE)) return HK_CUMSUM_F64;
    return HK_KERNEL_COUNT;
}

// The element type of cumsum's result for an array the kernel `kernel` serves:
// np.intp for a boolean array, NumPy's result type for it, and the array's own
// type otherwise.
static int cumsum_result_type(PyArrayObject *x, hk_kernel kernel) {
    return kernel == HK_CUMSUM_BOOL ? NPY_INTP : PyArray_TYPE(x);
}

// True when `out`, given for the result of `x.cumsum()`, can be written by the
// kernel `kernel` and returned as NumPy returns it: a plain ndarray of the
// result's element type in native byte order, one-dimensional, contiguous,
// writable and of `x`'s element count, as NumPy requires of `out` when no axis
// is given, and either sharing no byte with `x` or, for the int64 kernel only,
// being `x`'s memory exactly.
//
// In place. Both int64 kernels load every element before the store that
// overwrites it and never load an element again once it is stored, so out = x
// gives the result the separate buffers would. ARM64: each block of eight
// elements is loaded in full, its overlapping loads included, before its two
// pairs of stores, and the scalar steps load before they store. x86-64: the
// kernel's own header says its loads run ahead of its stores to keep it right
// when out is x; each store is preceded by the loads of the elements it
// overwrites, and no load after it reaches back. The judge does not test this,
// so delivery check does, at sizes that reach every path of both kernels.
//
// A float kernel in place is NumPy's. When it raises a floating-point
// exception NumPy's sum would not, its output is dropped and NumPy computes the
// result again from the input, which in place the kernel has overwritten. A
// boolean array is one byte an element and its result eight, so the two can
// share memory only in part. A partial overlap of any kind is NumPy's, which
// copies the input first.
static bool cumsum_output_fits(PyArrayObject *x, hk_kernel kernel, PyObject *out) {
    const npy_intp n = PyArray_SIZE(x);
    if (!hk_is_flat_1d(out, cumsum_result_type(x, kernel))) HK_DECLINE(false);
    PyArrayObject *o = (PyArrayObject *)out;
    if (PyArray_DIM(o, 0) != n || !method_writeable_clean(o)) HK_DECLINE(false);
    const size_t x_bytes = (size_t)PyArray_NBYTES(x), out_bytes = (size_t)PyArray_NBYTES(o);
    if (PyArray_DATA(o) == PyArray_DATA(x) && out_bytes == x_bytes) return kernel == HK_CUMSUM_I64;
    return hk_disjoint(PyArray_DATA(o), out_bytes, PyArray_DATA(x), x_bytes);
}

// Run a cumsum kernel, into a new array or into `out_argument` when it is
// given (not NULL or None) and cumsum_output_fits. The result is
// one-dimensional, as NumPy's is when no axis is given. Returns a new
// reference to the result, `out_argument` itself when it was given, or NULL
// with no exception set when the call is NumPy's.
//
// The float kernels regroup the additions and can raise floating-point
// exceptions NumPy's sequential sum does not, or the other way round (issue
// 9). NumPy turns those into warnings. So the flags are cleared before the
// kernel, and if any that NumPy reports is set afterwards the kernel's output
// is dropped and NumPy computes the result and issues its own warnings. An
// `out` it was written to is then written again by NumPy, from the input,
// which it does not overlap.
//
// A boolean array gives a running count of its True elements, as np.intp:
// NumPy's result type for it. The kernel accepts any non-zero byte as 1, as
// NumPy does.
static HK_NOINLINE PyObject *try_cumsum(PyObject *self, hk_kernel kernel, PyObject *out_argument) {
    PyArrayObject *x = (PyArrayObject *)self;
    npy_intp n = PyArray_SIZE(x);
    if (n < 1) HK_DECLINE(NULL);
    PyObject *result;
    if (hk_is_absent(out_argument)) {
        if (kernel == HK_CUMSUM_BOOL) {
            result = PyArray_SimpleNew(1, &n, NPY_INTP);
        } else {
            result = method_new_like_dtype(x, 1, &n, PyArray_TYPE(x));
        }
        if (result == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
    } else {
        if (!cumsum_output_fits(x, kernel, out_argument)) HK_DECLINE(NULL);
        result = Py_NewRef(out_argument);
    }
    void *out = PyArray_DATA((PyArrayObject *)result);
    // True when the kernel's output is not NumPy's and the call is passed on.
    bool raised = false;
    {
        HK_BEGIN_NOGIL(n)
        if (kernel == HK_CUMSUM_I64) {
            cumsum_i64(PyArray_DATA(x), out, (size_t)n);
        } else if (kernel == HK_CUMSUM_BOOL) {
            cumsum_bool(PyArray_DATA(x), out, (size_t)n);
        } else {
            feclearexcept(FE_ALL_EXCEPT);
            if (kernel == HK_CUMSUM_F32) cumsum_f32(PyArray_DATA(x), out, (size_t)n);
            else cumsum_f64(PyArray_DATA(x), out, (size_t)n);
            raised = fetestexcept(HK_REPORTED_EXCEPTIONS) != 0;
            feclearexcept(FE_ALL_EXCEPT);
        }
        HK_END_NOGIL
    }
    if (raised) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(kernel);
    return result;
}

// x.cumsum(axis=0) on a matrix, with np.add's row loop. Below.
static PyObject *try_cumsum_rows(PyObject *self, PyObject *args, PyObject *kwargs, bool *answered);
static PyObject *try_cumsum_rows_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                      bool *answered);

// Called with a tuple and a dictionary (METH_VARARGS | METH_KEYWORDS, NumPy <= 2.5). A
// float64 array of two or more dimensions called with arguments may be a
// cumsum along the first axis, which the row loop takes here rather than at
// ufunc.accumulate, so that the call is not counted as passed on here first.
// Otherwise a kernel takes the call when `axis` and `dtype` are absent or None
// and `out` is absent, None, or an array try_cumsum can write.
static PyObject *method_cumsum(PyObject *self, PyObject *args, PyObject *kwargs) {
    if ((PyTuple_GET_SIZE(args) != 0 || kwargs != NULL) && hk_is_flat(self, NPY_DOUBLE) &&
        PyArray_NDIM((PyArrayObject *)self) >= 2) {
        bool answered;
        PyObject *result = try_cumsum_rows(self, args, kwargs, &answered);
        if (answered) return result;
    }
    const hk_kernel kernel = cumsum_kernel(self);
    PyObject *bound[CUMSUM_PARAMETER_COUNT];
    if (kernel != HK_KERNEL_COUNT && cumsum_bind(args, kwargs, bound) && hk_is_absent(bound[CUMSUM_AXIS]) &&
        hk_is_absent(bound[CUMSUM_DTYPE])) {
        PyObject *result = try_cumsum(self, kernel, bound[CUMSUM_OUT]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_CUMSUM);
    return ((PyCFunctionWithKeywords)(void (*)(void))methods[M_CUMSUM].original)(self, args, kwargs);
}

// Called with an argument array and keyword names (METH_FASTCALL | METH_KEYWORDS, NumPy 2.6+).
static PyObject *method_cumsum_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if ((nargs != 0 || kwnames != NULL) && hk_is_flat(self, NPY_DOUBLE) &&
        PyArray_NDIM((PyArrayObject *)self) >= 2) {
        bool answered;
        PyObject *result = try_cumsum_rows_fast(self, args, nargs, kwnames, &answered);
        if (answered) return result;
    }
    const hk_kernel kernel = cumsum_kernel(self);
    PyObject *bound[CUMSUM_PARAMETER_COUNT];
    if (kernel != HK_KERNEL_COUNT &&
        hk_bind_arguments(args, nargs, kwnames, CUMSUM_PARAMETERS, CUMSUM_PARAMETER_COUNT, CUMSUM_PARAMETER_COUNT,
                          bound) &&
        hk_is_absent(bound[CUMSUM_AXIS]) && hk_is_absent(bound[CUMSUM_DTYPE])) {
        PyObject *result = try_cumsum(self, kernel, bound[CUMSUM_OUT]);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_CUMSUM);
    return ((hk_fast_keywords)(void (*)(void))methods[M_CUMSUM].original)(self, args, nargs, kwnames);
}

// ------------------------------------------------------------ searchsorted

// Choose the kernel for a search of `a`, which is float64, float32 or int64,
// from the `side` argument: absent or 'left' gives the left kernel of that
// element type, 'right' the right one. Returns HK_KERNEL_COUNT for anything
// else, including a subclass of str, which is left for NumPy to judge.
static hk_kernel search_kernel(PyArrayObject *a, PyObject *side) {
    const int type = PyArray_TYPE(a);
    if (side == NULL || (PyUnicode_CheckExact(side) && hk_text_is(side, "left"))) {
        return type == NPY_INT64 ? HK_SEARCHSORTED_I64 : type == NPY_FLOAT ? HK_SEARCHSORTED_F32 : HK_SEARCHSORTED_F64;
    }
    if (PyUnicode_CheckExact(side) && hk_text_is(side, "right")) {
        return type == NPY_INT64   ? HK_SEARCHSORTED_RIGHT_I64
               : type == NPY_FLOAT ? HK_SEARCHSORTED_RIGHT_F32
                                   : HK_SEARCHSORTED_RIGHT_F64;
    }
    return HK_KERNEL_COUNT;
}

#if defined(__aarch64__) || defined(__x86_64__)
// A search of a short sorted array, such as the bin edges np.digitize and
// pd.cut search, is answered by counting, for each needle, the elements
// below it: a compare and an add per element for several needles at once,
// and no branch. The kernels' search over so few elements is, on ARM64, a
// few branches per needle that the processor cannot predict, and on x86-64
// a gather for four needles at each step. See docs/search-edges-design.md.
//
// The longest sorted array the count takes, by element type, measured on
// each architecture: up to these the count is faster than the kernel with a
// million needles, above them slower. float64 also covers float32 needles,
// which are converted to float64 first.
#if defined(__aarch64__)
// Measured on an Apple M1 Pro.
#define SEARCH_EDGES_MAX_F64 15
#define SEARCH_EDGES_MAX_F32 10
#define SEARCH_EDGES_MAX_I64 12
// Needles counted at once: four vectors of two float64 or int64 elements, or
// of four float32 elements.
#define SEARCH_EDGES_STEP_64 8
#define SEARCH_EDGES_STEP_32 16
#else
// Measured on an Intel Core i5-14600KF.
#define SEARCH_EDGES_MAX_F64 20
#define SEARCH_EDGES_MAX_F32 24
#define SEARCH_EDGES_MAX_I64 10
// Needles counted at once: four vectors of four float64 or int64 elements,
// or of eight float32 elements.
#define SEARCH_EDGES_STEP_64 16
#define SEARCH_EDGES_STEP_32 32
#endif
#endif

// The counter of the search that answers a call of `kernel` on a sorted
// array of n elements: the count over a short array (above) when n is short
// enough for the element type, otherwise `kernel` itself.
static hk_kernel search_taker(hk_kernel kernel, size_t n) {
#if defined(__aarch64__) || defined(__x86_64__)
    switch (kernel) {
    case HK_SEARCHSORTED_F64:
    case HK_SEARCHSORTED_RIGHT_F64: return n <= SEARCH_EDGES_MAX_F64 ? HK_SEARCHSORTED_EDGES_F64 : kernel;
    case HK_SEARCHSORTED_F32:
    case HK_SEARCHSORTED_RIGHT_F32: return n <= SEARCH_EDGES_MAX_F32 ? HK_SEARCHSORTED_EDGES_F32 : kernel;
    case HK_SEARCHSORTED_I64:
    case HK_SEARCHSORTED_RIGHT_I64: return n <= SEARCH_EDGES_MAX_I64 ? HK_SEARCHSORTED_EDGES_I64 : kernel;
    default: break;
    }
#endif
    return kernel;
}

#if defined(__aarch64__)
// Why the count is NumPy's answer. NumPy's search orders floats with
// less(x, y) = x < y || (y is NaN && x is not NaN): NaNs last, and -0.0
// equal to +0.0. The left side's answer is the number of elements e with
// less(e, v), the right side's the number with !less(v, e); on a sorted
// array both are counts, whatever the search that finds them. Let m be the
// number of elements before the first NaN, which in a sorted array is the
// number that are not NaN. Then, for a needle v:
//   left:  m - #{e among the first m : e >= v}
//          v a number: the count of e < v. v a NaN: no e >= v, so m.
//   right: m - #{e among the first m : e > v}, plus n - m if v is a NaN
//          v a number: the count of e <= v; a NaN element is never <= v.
//          v a NaN: every element, n.
// So only the first m elements are compared, and the compares are ordinary
// IEEE compares, false for a NaN operand. int64 has no NaN and m = n.
//
// An array that is not sorted gives a meaningless answer, as from NumPy and
// from the kernels, not the same one; the count reads only the array's n
// elements and writes only the needles' outputs whatever the data.
//
// Elements and needles are not required to be aligned: both are read
// through the one-byte-aligned types of binding.h (hk_any_f64 and the rest),
// and NEON's loads take any address on ARM64.

// The count of a float64 search: `a` holds n sorted elements, n at most
// SEARCH_EDGES_MAX_F64, `v` the needles, and `out` gets one position per
// needle. `right` is a constant at each call, so each side compiles to a
// loop of its own.
static inline __attribute__((always_inline)) void search_edges_f64_side(const hk_any_f64 *a, const hk_any_f64 *v,
                                                                        int64_t *out, size_t n, size_t needles,
                                                                        bool right) {
    // The elements before the first NaN, copied into registers' reach.
    double edges[SEARCH_EDGES_MAX_F64];
    size_t m = 0;
    for (; m < n; m++) {
        edges[m] = a[m];
        if (edges[m] != edges[m]) break;
    }
    // What a NaN needle adds on the right side: the NaN elements.
    const int64_t nan_extra = right ? (int64_t)(n - m) : 0;
    const int64x2_t start = vdupq_n_s64((int64_t)m), extra = vdupq_n_s64(nan_extra);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_64 <= needles; j += SEARCH_EDGES_STEP_64) {
        float64x2_t x[4];
        int64x2_t count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = vld1q_f64(v + j + 2 * k);
            count[k] = start;
        }
        for (size_t i = 0; i < m; i++) {
            const float64x2_t e = vdupq_n_f64(edges[i]);
            // A true compare is all ones, -1, so adding it subtracts one.
            for (int k = 0; k < 4; k++) {
                const uint64x2_t above = right ? vcgtq_f64(e, x[k]) : vcgeq_f64(e, x[k]);
                count[k] = vaddq_s64(count[k], vreinterpretq_s64_u64(above));
            }
        }
        if (nan_extra != 0) {
            // A needle equal to itself is not a NaN: those lanes add nothing.
            for (int k = 0; k < 4; k++) {
                count[k] = vaddq_s64(count[k], vbicq_s64(extra, vreinterpretq_s64_u64(vceqq_f64(x[k], x[k]))));
            }
        }
        for (int k = 0; k < 4; k++) vst1q_s64(out + j + 2 * k, count[k]);
    }
    for (; j < needles; j++) {
        const double x = v[j];
        int64_t count = (int64_t)m;
        for (size_t i = 0; i < m; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = x != x ? count + nan_extra : count;
    }
}

// The count of a float32 search, as search_edges_f64_side with float32
// elements and needles and n at most SEARCH_EDGES_MAX_F32. The counts are
// kept in 32-bit lanes, four needles to a vector, and widened as they are
// stored.
static inline __attribute__((always_inline)) void search_edges_f32_side(const hk_any_f32 *a, const hk_any_f32 *v, int64_t *out,
                                                                        size_t n, size_t needles, bool right) {
    float edges[SEARCH_EDGES_MAX_F32];
    size_t m = 0;
    for (; m < n; m++) {
        edges[m] = a[m];
        if (edges[m] != edges[m]) break;
    }
    const int32_t nan_extra = right ? (int32_t)(n - m) : 0;
    const int32x4_t start = vdupq_n_s32((int32_t)m), extra = vdupq_n_s32(nan_extra);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_32 <= needles; j += SEARCH_EDGES_STEP_32) {
        float32x4_t x[4];
        int32x4_t count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = vld1q_f32(v + j + 4 * k);
            count[k] = start;
        }
        for (size_t i = 0; i < m; i++) {
            const float32x4_t e = vdupq_n_f32(edges[i]);
            for (int k = 0; k < 4; k++) {
                const uint32x4_t above = right ? vcgtq_f32(e, x[k]) : vcgeq_f32(e, x[k]);
                count[k] = vaddq_s32(count[k], vreinterpretq_s32_u32(above));
            }
        }
        if (nan_extra != 0) {
            for (int k = 0; k < 4; k++) {
                count[k] = vaddq_s32(count[k], vbicq_s32(extra, vreinterpretq_s32_u32(vceqq_f32(x[k], x[k]))));
            }
        }
        for (int k = 0; k < 4; k++) {
            vst1q_s64(out + j + 4 * k, vmovl_s32(vget_low_s32(count[k])));
            vst1q_s64(out + j + 4 * k + 2, vmovl_high_s32(count[k]));
        }
    }
    for (; j < needles; j++) {
        const float x = v[j];
        int64_t count = (int64_t)m;
        for (size_t i = 0; i < m; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = x != x ? count + nan_extra : count;
    }
}

// The count of an int64 search, as search_edges_f64_side with int64
// elements and needles, n at most SEARCH_EDGES_MAX_I64, and no NaN.
static inline __attribute__((always_inline)) void search_edges_i64_side(const hk_any_i64 *a, const hk_any_i64 *v,
                                                                        int64_t *out, size_t n, size_t needles,
                                                                        bool right) {
    int64_t edges[SEARCH_EDGES_MAX_I64];
    for (size_t i = 0; i < n; i++) edges[i] = a[i];
    const int64x2_t start = vdupq_n_s64((int64_t)n);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_64 <= needles; j += SEARCH_EDGES_STEP_64) {
        int64x2_t x[4], count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = vld1q_s64(v + j + 2 * k);
            count[k] = start;
        }
        for (size_t i = 0; i < n; i++) {
            const int64x2_t e = vdupq_n_s64(edges[i]);
            for (int k = 0; k < 4; k++) {
                const uint64x2_t above = right ? vcgtq_s64(e, x[k]) : vcgeq_s64(e, x[k]);
                count[k] = vaddq_s64(count[k], vreinterpretq_s64_u64(above));
            }
        }
        for (int k = 0; k < 4; k++) vst1q_s64(out + j + 2 * k, count[k]);
    }
    for (; j < needles; j++) {
        const int64_t x = v[j];
        int64_t count = (int64_t)n;
        for (size_t i = 0; i < n; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = count;
    }
}

#elif defined(__x86_64__)
// The same counts in AVX2, for the reason given in the ARM64 block above
// ("Why the count is NumPy's answer"), which holds for both. The compares
// are quiet (_CMP_GE_OQ and the like): false for a NaN operand, -0.0 equal
// to +0.0, and a true one is all ones, -1. Elements and needles are read
// with unaligned loads. These functions are compiled for AVX2, as the
// kernels are, and inlined into run_search_edges, which is compiled for it
// too (HK_TARGET_KERNEL_LEVEL).

// The count of a float64 search: `a` holds n sorted elements, n at most
// SEARCH_EDGES_MAX_F64, `v` the needles, and `out` gets one position per
// needle. Sixteen needles at once, four vectors of four. `right` is a
// constant at each call, so each side compiles to a loop of its own.
static inline __attribute__((always_inline)) HK_TARGET_KERNEL_LEVEL void search_edges_f64_side(
    const hk_any_f64 *a, const hk_any_f64 *v, int64_t *out, size_t n, size_t needles, bool right) {
    // The elements before the first NaN, copied into registers' reach.
    double edges[SEARCH_EDGES_MAX_F64];
    size_t m = 0;
    for (; m < n; m++) {
        edges[m] = a[m];
        if (edges[m] != edges[m]) break;
    }
    // What a NaN needle adds on the right side: the NaN elements.
    const int64_t nan_extra = right ? (int64_t)(n - m) : 0;
    const __m256i start = _mm256_set1_epi64x((int64_t)m), extra = _mm256_set1_epi64x(nan_extra);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_64 <= needles; j += SEARCH_EDGES_STEP_64) {
        __m256d x[4];
        __m256i count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = _mm256_loadu_pd((const double *)(v + j + 4 * k));
            count[k] = start;
        }
        for (size_t i = 0; i < m; i++) {
            const __m256d e = _mm256_set1_pd(edges[i]);
            for (int k = 0; k < 4; k++) {
                const __m256d above = right ? _mm256_cmp_pd(e, x[k], _CMP_GT_OQ) : _mm256_cmp_pd(e, x[k], _CMP_GE_OQ);
                count[k] = _mm256_add_epi64(count[k], _mm256_castpd_si256(above));
            }
        }
        if (nan_extra != 0) {
            // A needle equal to itself is not a NaN: those lanes add nothing.
            for (int k = 0; k < 4; k++) {
                const __m256i number = _mm256_castpd_si256(_mm256_cmp_pd(x[k], x[k], _CMP_EQ_OQ));
                count[k] = _mm256_add_epi64(count[k], _mm256_andnot_si256(number, extra));
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_si256((__m256i *)(out + j + 4 * k), count[k]);
    }
    for (; j < needles; j++) {
        const double x = v[j];
        int64_t count = (int64_t)m;
        for (size_t i = 0; i < m; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = x != x ? count + nan_extra : count;
    }
}

// The count of a float32 search, as search_edges_f64_side with float32
// elements and needles and n at most SEARCH_EDGES_MAX_F32. Thirty-two
// needles at once, four vectors of eight, counted in 32-bit lanes and
// widened as they are stored.
static inline __attribute__((always_inline)) HK_TARGET_KERNEL_LEVEL void search_edges_f32_side(
    const hk_any_f32 *a, const hk_any_f32 *v, int64_t *out, size_t n, size_t needles, bool right) {
    float edges[SEARCH_EDGES_MAX_F32];
    size_t m = 0;
    for (; m < n; m++) {
        edges[m] = a[m];
        if (edges[m] != edges[m]) break;
    }
    const int32_t nan_extra = right ? (int32_t)(n - m) : 0;
    const __m256i start = _mm256_set1_epi32((int32_t)m), extra = _mm256_set1_epi32(nan_extra);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_32 <= needles; j += SEARCH_EDGES_STEP_32) {
        __m256 x[4];
        __m256i count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = _mm256_loadu_ps((const float *)(v + j + 8 * k));
            count[k] = start;
        }
        for (size_t i = 0; i < m; i++) {
            const __m256 e = _mm256_set1_ps(edges[i]);
            for (int k = 0; k < 4; k++) {
                const __m256 above = right ? _mm256_cmp_ps(e, x[k], _CMP_GT_OQ) : _mm256_cmp_ps(e, x[k], _CMP_GE_OQ);
                count[k] = _mm256_add_epi32(count[k], _mm256_castps_si256(above));
            }
        }
        if (nan_extra != 0) {
            for (int k = 0; k < 4; k++) {
                const __m256i number = _mm256_castps_si256(_mm256_cmp_ps(x[k], x[k], _CMP_EQ_OQ));
                count[k] = _mm256_add_epi32(count[k], _mm256_andnot_si256(number, extra));
            }
        }
        for (int k = 0; k < 4; k++) {
            const __m128i low = _mm256_castsi256_si128(count[k]), high = _mm256_extracti128_si256(count[k], 1);
            _mm256_storeu_si256((__m256i *)(out + j + 8 * k), _mm256_cvtepi32_epi64(low));
            _mm256_storeu_si256((__m256i *)(out + j + 8 * k + 4), _mm256_cvtepi32_epi64(high));
        }
    }
    for (; j < needles; j++) {
        const float x = v[j];
        int64_t count = (int64_t)m;
        for (size_t i = 0; i < m; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = x != x ? count + nan_extra : count;
    }
}

// The count of an int64 search, as search_edges_f64_side with int64
// elements and needles, n at most SEARCH_EDGES_MAX_I64, and no NaN. AVX2
// compares int64 only for "greater than": the left side counts the elements
// below the needle up from 0, and the right side the elements above it down
// from n.
static inline __attribute__((always_inline)) HK_TARGET_KERNEL_LEVEL void search_edges_i64_side(
    const hk_any_i64 *a, const hk_any_i64 *v, int64_t *out, size_t n, size_t needles, bool right) {
    int64_t edges[SEARCH_EDGES_MAX_I64];
    for (size_t i = 0; i < n; i++) edges[i] = a[i];
    const __m256i start = _mm256_set1_epi64x(right ? (int64_t)n : 0);
    size_t j = 0;
    for (; j + SEARCH_EDGES_STEP_64 <= needles; j += SEARCH_EDGES_STEP_64) {
        __m256i x[4], count[4];
        for (int k = 0; k < 4; k++) {
            x[k] = _mm256_loadu_si256((const __m256i *)(v + j + 4 * k));
            count[k] = start;
        }
        for (size_t i = 0; i < n; i++) {
            const __m256i e = _mm256_set1_epi64x(edges[i]);
            for (int k = 0; k < 4; k++) {
                // A true compare is -1: the right side adds it for an element
                // above the needle, the left side subtracts it for one below.
                count[k] = right ? _mm256_add_epi64(count[k], _mm256_cmpgt_epi64(e, x[k]))
                                 : _mm256_sub_epi64(count[k], _mm256_cmpgt_epi64(x[k], e));
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_si256((__m256i *)(out + j + 4 * k), count[k]);
    }
    for (; j < needles; j++) {
        const int64_t x = v[j];
        int64_t count = (int64_t)n;
        for (size_t i = 0; i < n; i++) count -= right ? edges[i] > x : edges[i] >= x;
        out[j] = count;
    }
}
#endif

#if defined(__aarch64__) || defined(__x86_64__)
// Run the count for one call of `kernel`, which search_taker gave a count
// for: the element type and the side are the kernel's. On x86-64 compiled
// for AVX2, as the counts it inlines.
static HK_TARGET_KERNEL_LEVEL void run_search_edges(hk_kernel kernel, const void *a, const void *v, int64_t *out,
                                                    size_t n, size_t needles) {
    switch (kernel) {
    case HK_SEARCHSORTED_F64: search_edges_f64_side(a, v, out, n, needles, false); break;
    case HK_SEARCHSORTED_RIGHT_F64: search_edges_f64_side(a, v, out, n, needles, true); break;
    case HK_SEARCHSORTED_F32: search_edges_f32_side(a, v, out, n, needles, false); break;
    case HK_SEARCHSORTED_RIGHT_F32: search_edges_f32_side(a, v, out, n, needles, true); break;
    case HK_SEARCHSORTED_I64: search_edges_i64_side(a, v, out, n, needles, false); break;
    default: search_edges_i64_side(a, v, out, n, needles, true); break;
    }
}
#endif

// Run one of the six search kernels, which have one signature but for the
// element type: `a` holds n sorted elements and `v` the needles, both of the
// kernel's element type (float64, float32 or int64); `out` gets one position
// per needle. A short array is counted instead (search_taker).
static void run_search(hk_kernel kernel, const void *a, const void *v, int64_t *out, size_t n, size_t needles) {
#if defined(__aarch64__) || defined(__x86_64__)
    if (search_taker(kernel, n) != kernel) {
        run_search_edges(kernel, a, v, out, n, needles);
        return;
    }
#endif
    switch (kernel) {
    case HK_SEARCHSORTED_F64: searchsorted_f64(a, v, out, n, needles); break;
    case HK_SEARCHSORTED_RIGHT_F64: searchsorted_right_f64(a, v, out, n, needles); break;
    case HK_SEARCHSORTED_F32: searchsorted_f32(a, v, out, n, needles); break;
    case HK_SEARCHSORTED_RIGHT_F32: searchsorted_right_f32(a, v, out, n, needles); break;
    case HK_SEARCHSORTED_I64: searchsorted_i64(a, v, out, n, needles); break;
    default: searchsorted_right_i64(a, v, out, n, needles); break;
    }
}

// Run the search for one number, as `a.searchsorted(2.5)` or, on an int64
// array, `a.searchsorted(np.int64(7))`: NumPy returns the position as an
// np.intp scalar. Returns NULL with no exception set if `needle` is not a
// number the kernel's element type holds as NumPy would convert it: for
// float64 a Python float, or a Python int a double holds exactly; for int64
// an np.int64, or a Python int that fits int64; for float32 an np.float32
// only. A Python float or int against a float32 array is NumPy's: it finds
// float64 as the common type and converts the whole array to it, so the
// comparison is made in float64, and the conversion of a signalling NaN in
// the array would warn.
static PyObject *searchsorted_scalar(PyArrayObject *a, PyObject *needle, hk_kernel kernel) {
    // The needle's bytes, as the element type of `a`.
    union {
        double f64;
        float f32;
        int64_t i64;
    } value;
    if (PyArray_TYPE(a) == NPY_INT64) {
        if (!hk_as_int64(needle, &value.i64)) HK_DECLINE(NULL);
    } else if (PyArray_TYPE(a) == NPY_FLOAT) {
        if (!Py_IS_TYPE(needle, &PyFloat32ArrType_Type)) HK_DECLINE(NULL);
        value.f32 = PyArrayScalar_VAL(needle, Float32);
    } else if (!hk_as_exact_double(needle, &value.f64)) {
        HK_DECLINE(NULL);
    }
    npy_intp position;
    run_search(kernel, PyArray_DATA(a), &value, (int64_t *)&position, (size_t)PyArray_SIZE(a), 1);
    return hk_scalar(NPY_INTP, &position);
}

// Number of float32 needles searchsorted_f32_needles converts to float64 at a
// time: 4 KB of stack, and a multiple of the 128 needles the float64 kernels
// search in step.
#define SEARCH_F32_CHUNK 512
// The bits of a float32 with the sign cleared, from which the bits of a
// signalling NaN lie in [SIGNALLING_NAN_FIRST, SIGNALLING_NAN_FIRST +
// SIGNALLING_NAN_SPAN): the exponent all ones, the quiet bit (bit 22) clear,
// and some other bit of the fraction set.
#define SIGNALLING_NAN_FIRST 0x7f800001u
#define SIGNALLING_NAN_SPAN 0x003fffffu
// Mask that clears the sign bit of a float32.
#define F32_ABS_BITS 0x7fffffffu

// a.searchsorted(v) for a float64 array `a` and a contiguous float32 array of
// needles `v`, with one of the two float64 kernels, or on ARM64 the float64
// count for a short `a` (run_search). NumPy converts both to
// their common type, float64, and searches that. Every float32 is exactly a
// float64, a quiet NaN included, which sorts last as any float64 NaN does, so
// converting the needles and running the float64 kernel gives NumPy's answer.
// The needles are converted a chunk at a time into a buffer on the stack.
//
// Returns NULL with no exception set if a needle is a signalling NaN: NumPy's
// cast of one warns "invalid value encountered in cast", or raises under
// np.errstate(invalid='raise'), so the call is passed on and NumPy does that.
// A chunk is tested before it is converted, so no floating-point flag is left
// raised. The chunks before it have been searched and are thrown away.
typedef struct {
    hk_kernel kernel;
    const void *a;
    const char *v;
    int64_t *out;
    size_t n;
    size_t count;
    size_t elem_size;
    _Atomic bool signalling;
} search_par_ctx;

static void search_par_job(int tid, int n_threads, void *opaque) {
    const search_par_ctx *c = (const search_par_ctx *)opaque;
    size_t s, e;
    hk_split_range(c->count, 16u, tid, n_threads, &s, &e);
    if (s >= e) return;
    run_search(c->kernel, c->a, c->v + s * c->elem_size, c->out + s, c->n, e - s);
}

static void search_f32_needles_par_job(int tid, int n_threads, void *opaque) {
    search_par_ctx *c = (search_par_ctx *)opaque;
    size_t s, e;
    hk_split_range(c->count, 16u, tid, n_threads, &s, &e);
    double chunk[SEARCH_F32_CHUNK];
    for (size_t start = s; start < e; start += SEARCH_F32_CHUNK) {
        if (atomic_load_explicit(&c->signalling, memory_order_relaxed)) return;
        const size_t m = e - start < SEARCH_F32_CHUNK ? e - start : SEARCH_F32_CHUNK;
        bool sig = false;
        for (size_t i = 0; i < m; i++) {
            uint32_t bits;
            memcpy(&bits, c->v + (start + i) * sizeof(float), sizeof bits);
            sig |= ((bits & F32_ABS_BITS) - SIGNALLING_NAN_FIRST) < SIGNALLING_NAN_SPAN;
        }
        if (sig) {
            atomic_store_explicit(&c->signalling, true, memory_order_relaxed);
            return;
        }
        for (size_t i = 0; i < m; i++) {
            float needle;
            memcpy(&needle, c->v + (start + i) * sizeof(float), sizeof needle);
            chunk[i] = (double)needle;
        }
        run_search(c->kernel, c->a, chunk, c->out + start, c->n, m);
    }
}

static PyObject *searchsorted_f32_needles(PyArrayObject *a, PyArrayObject *v, hk_kernel kernel) {
    PyObject *result = PyArray_SimpleNew(PyArray_NDIM(v), PyArray_DIMS(v), NPY_INTP);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    // Needles are not required to be aligned: each is copied out by memcpy,
    // which the compiler turns into a plain load.
    const char *needles = PyArray_DATA(v);
    int64_t *out = PyArray_DATA((PyArrayObject *)result);
    const size_t count = (size_t)PyArray_SIZE(v), n = (size_t)PyArray_SIZE(a);
    // True when a needle is a signalling NaN and the call is passed on.
    bool signalling = false;
    const int nt = hk_choose_threads(count, (count + 15u) / 16u, HK_PAR_MIN_SEARCH, HK_PAR_CHUNK_SEARCH);
    if (nt > 1) {
        search_par_ctx ctx = {
            .kernel = kernel,
            .a = PyArray_DATA(a),
            .v = needles,
            .out = out,
            .n = n,
            .count = count,
            .elem_size = sizeof(float),
        };
        atomic_init(&ctx.signalling, false);
        hk_pool_dispatch_auto(nt, search_f32_needles_par_job, &ctx, NULL);
        signalling = atomic_load_explicit(&ctx.signalling, memory_order_relaxed);
    } else {
        HK_BEGIN_NOGIL(count)
        double chunk[SEARCH_F32_CHUNK];
        for (size_t start = 0; start < count; start += SEARCH_F32_CHUNK) {
            const size_t m = count - start < SEARCH_F32_CHUNK ? count - start : SEARCH_F32_CHUNK;
            for (size_t i = 0; i < m; i++) {
                uint32_t bits;
                memcpy(&bits, needles + (start + i) * sizeof(float), sizeof bits);
                signalling |= ((bits & F32_ABS_BITS) - SIGNALLING_NAN_FIRST) < SIGNALLING_NAN_SPAN;
            }
            if (signalling) break;
            for (size_t i = 0; i < m; i++) {
                float needle;
                memcpy(&needle, needles + (start + i) * sizeof(float), sizeof needle);
                chunk[i] = (double)needle;
            }
            run_search(kernel, PyArray_DATA(a), chunk, out + start, n, m);
        }
        HK_END_NOGIL
    }
    if (signalling) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    return result;
}

// The one argument the binding converts that is not an ndarray: a pandas
// Index as the needles of a float64 search. pd.cut and pd.qcut call
// `edges.searchsorted(x_idx, side=...)` with x_idx a pandas Index, whose
// `__array__` returns the contiguous float64 ndarray it holds, `_data`,
// itself. The exception and why it is exact are in docs/delivery-design.md
// ("The binding never converts an argument") and
// docs/searchsorted-index-design.md.
//
// The module and the type, looked up in sys.modules on each call that needs
// them: pandas is never imported, and an object can only be a pandas Index
// if pandas has been imported.
#define PANDAS_MODULE "pandas"
#define PANDAS_INDEX "Index"
// The attribute of a pandas Index that holds its values: for one backed by
// NumPy, the ndarray itself.
#define PANDAS_INDEX_DATA "_data"
// NumPy's protocol for an object that gives an array.
#define ARRAY_PROTOCOL "__array__"

// The names above as interned strings, made on first use and kept for the
// life of the process: a lookup by an interned string skips building and
// hashing a new one, which was most of the cost of declining an Index.
static PyObject *pandas_module_name, *pandas_index_name, *pandas_index_data_name, *array_protocol_name;

// Make the interned names. Returns false, with no exception set, if one
// cannot be made; the call is then declined.
static bool index_names_ready(void) {
    if (array_protocol_name != NULL) return true;
    pandas_module_name = PyUnicode_InternFromString(PANDAS_MODULE);
    pandas_index_name = PyUnicode_InternFromString(PANDAS_INDEX);
    pandas_index_data_name = PyUnicode_InternFromString(PANDAS_INDEX_DATA);
    // Made last: index_names_ready tests it, so every name exists once it does.
    if (pandas_module_name != NULL && pandas_index_name != NULL && pandas_index_data_name != NULL) {
        array_protocol_name = PyUnicode_InternFromString(ARRAY_PROTOCOL);
    }
    if (array_protocol_name == NULL) {
        PyErr_Clear();
        return false;
    }
    return true;
}

// True when `obj` is exactly pandas.Index, not a subclass, whose
// `__array__` could be anyone's code. A type defined in Python has its bare
// name as tp_name, so comparing it first keeps every other object off the
// lookup of the module. Any error of the lookup is cleared and answers false.
static bool is_pandas_index(PyObject *obj) {
    if (strcmp(Py_TYPE(obj)->tp_name, PANDAS_INDEX) != 0 || !index_names_ready()) return false;
    // The module in sys.modules, a borrowed reference, or NULL: this never
    // imports one. A plain lookup, not PyImport_GetModule, which also asks the
    // module whether it is still being imported; pandas half imported has no
    // Index yet, and the lookup of the attribute below then fails.
    PyObject *pandas = PyDict_GetItemWithError(PyImport_GetModuleDict(), pandas_module_name);
    if (pandas == NULL) {
        PyErr_Clear();
        return false;
    }
    Py_INCREF(pandas);
    PyObject *index = PyObject_GetAttr(pandas, pandas_index_name);
    Py_DECREF(pandas);
    if (index == NULL) {
        PyErr_Clear();
        return false;
    }
    const bool is = (PyObject *)Py_TYPE(obj) == index;
    Py_DECREF(index);
    return is;
}

// The ndarray a pandas Index of float64 gives as the needles of a search, a
// new reference, or NULL with no exception set when `obj` is anything else.
//
// Taken only when `obj` is exactly pandas.Index, its `_data` is a
// one-dimensional contiguous float64 ndarray, and `obj.__array__()` returns
// an exact contiguous float64 ndarray over the same buffer: the same first
// element and the same length. That is the ndarray NumPy's own conversion of
// the Index finds, with no copy made, so the kernel reads the values NumPy
// would. `_data` is read first, so `__array__` is called only for an Index
// that can pass; it is called with no arguments, as `np.asarray(obj)` does,
// and pandas' own method then returns `_data` itself. Any error it raises is
// cleared and the call declined: NumPy calls it again and raises it.
static PyObject *index_needles(PyObject *obj) {
    if (!is_pandas_index(obj)) return NULL;
    PyObject *data = PyObject_GetAttr(obj, pandas_index_data_name);
    if (data == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    if (!hk_is_flat_1d(data, NPY_DOUBLE)) {
        Py_DECREF(data);
        HK_DECLINE(NULL);
    }
    PyObject *array = PyObject_CallMethodNoArgs(obj, array_protocol_name);
    if (array == NULL) {
        PyErr_Clear();
        Py_DECREF(data);
        HK_DECLINE(NULL);
    }
    const bool same = hk_is_flat_1d(array, NPY_DOUBLE) &&
                      PyArray_DATA((PyArrayObject *)array) == PyArray_DATA((PyArrayObject *)data) &&
                      PyArray_SIZE((PyArrayObject *)array) == PyArray_SIZE((PyArrayObject *)data);
    Py_DECREF(data);
    if (!same) {
        Py_DECREF(array);
        HK_DECLINE(NULL);
    }
    return array;
}

// a.searchsorted(v) for a one-dimensional contiguous float64, float32 or
// int64 array `a` and needles of the same element type: a contiguous array of
// any shape, whose shape the result takes, or one number (see
// searchsorted_scalar). float32 has kernels of its own, which compare in
// float32 as NumPy does for float32 needles: no argument is converted.
// A float64 array also takes a contiguous float32 array of needles of any
// shape (see searchsorted_f32_needles), and a pandas Index of float64, as
// the ndarray it holds (see index_needles).
// `side` must be absent, 'left' or 'right'; each side has its own kernel.
// There must be no `sorter`. Needles of another type are NumPy's: it converts
// them and `a` to a common type by its own rules.
// np.searchsorted(a, v) calls the method as
// `a.searchsorted(v, side='left', sorter=None)`, and np.digitize calls
// np.searchsorted: with side='right' by default, with side='left' for
// right=True, and on a reversed view, which is not contiguous and is passed
// on, when its bins decrease.
//
// A short `a`, up to SEARCH_EDGES_MAX_F64, _F32 or _I64 elements by
// type, is counted rather than searched, and the call is counted under the
// count's counter (search_taker), whatever the needles' form.
//
// An array that is not sorted is not detected. NumPy does not detect it
// either; both give a meaningless result, not the same one, and the kernel
// stays inside its buffers whatever the data.
static HK_NOINLINE PyObject *try_searchsorted(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames) {
    enum { V, SIDE, SORTER, PARAMETERS };
    static const char *const names[PARAMETERS] = {"v", "side", "sorter"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[V] == NULL || !hk_is_absent(bound[SORTER])) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)self;
    const hk_kernel kernel = search_kernel(a, bound[SIDE]);
    if (kernel == HK_KERNEL_COUNT) HK_DECLINE(NULL);

    PyObject *result;
    // The needles as an ndarray: the argument itself, or the ndarray a pandas
    // Index of float64 holds, `index`, a reference held until the search is
    // done, which keeps its buffer alive while the lock is released.
    PyObject *needles = bound[V], *index = NULL;
    if (PyArray_TYPE(a) == NPY_DOUBLE && !PyArray_Check(needles) && (index = index_needles(needles)) != NULL) {
        needles = index;
    }
    if (hk_is_flat(needles, PyArray_TYPE(a))) {
        PyArrayObject *v = (PyArrayObject *)needles;
        result = PyArray_SimpleNew(PyArray_NDIM(v), PyArray_DIMS(v), NPY_INTP);
        if (result == NULL) {
            PyErr_Clear();
            Py_XDECREF(index);
            HK_DECLINE(NULL);
        }
        const npy_intp count = PyArray_SIZE(v);
        const int nt = hk_choose_threads((size_t)count, ((size_t)count + 15u) / 16u,
                                         HK_PAR_MIN_SEARCH, HK_PAR_CHUNK_SEARCH);
        if (nt > 1) {
            search_par_ctx ctx = {
                .kernel = kernel,
                .a = PyArray_DATA(a),
                .v = (const char *)PyArray_DATA(v),
                .out = PyArray_DATA((PyArrayObject *)result),
                .n = (size_t)PyArray_SIZE(a),
                .count = (size_t)count,
                .elem_size = (size_t)PyArray_ITEMSIZE(v),
            };
            atomic_init(&ctx.signalling, false);
            hk_pool_dispatch_auto(nt, search_par_job, &ctx, NULL);
        } else {
            HK_BEGIN_NOGIL(count)
            run_search(kernel, PyArray_DATA(a), PyArray_DATA(v), PyArray_DATA((PyArrayObject *)result),
                       (size_t)PyArray_SIZE(a), (size_t)count);
            HK_END_NOGIL
        }
        Py_XDECREF(index);
    } else if (PyArray_TYPE(a) == NPY_DOUBLE && hk_is_flat(bound[V], NPY_FLOAT)) {
        result = searchsorted_f32_needles(a, (PyArrayObject *)bound[V], kernel);
        if (result == NULL) HK_DECLINE(NULL);
    } else {
        result = searchsorted_scalar(a, bound[V], kernel);
        if (result == NULL) HK_DECLINE(NULL);
    }
    hk_take(search_taker(kernel, (size_t)PyArray_SIZE(a)));
    return result;
}

// The array's type is tested before the arguments are looked at: most calls
// are for another element type, and rejecting those must cost almost nothing.
static PyObject *method_searchsorted(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_flat_1d(self, NPY_DOUBLE) || hk_is_flat_1d(self, NPY_INT64) || hk_is_flat_1d(self, NPY_FLOAT)) {
        PyObject *result = try_searchsorted(self, args, nargs, kwnames);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_SEARCHSORTED);
    return ((hk_fast_keywords)(void (*)(void))methods[M_SEARCHSORTED].original)(self, args, nargs, kwnames);
}

// ------------------------------------------------------ argmax and argmin

// True when every argument of an argmax or argmin call is None: `x.argmax()`,
// `x.argmax(None)`, or, as np.argmax(x, axis=None) calls the method,
// `x.argmax(axis=None, out=None)`. `keepdims` is left to NumPy.
static HK_NOINLINE bool argext_arguments_are_default(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { AXIS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(false);
    return hk_is_absent(bound[AXIS]) && hk_is_absent(bound[OUT]);
}

// True when the arguments of an argmax or argmin call ask for the last axis
// of a matrix: `axis` the Python int 1 or -1, by position or by keyword, and
// `out` absent or None, as np.argmax(m, axis=1) passes it to the method.
static HK_NOINLINE bool argext_arguments_are_rows(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { AXIS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(false);
    return bound[AXIS] != NULL && hk_is_last_axis(bound[AXIS]) && hk_is_absent(bound[OUT]);
}

// Hand an argmax or argmin call of a float32 or float64 array on to NumPy and
// count it once, whatever NumPy does with it. NumPy may call the type slot
// once per row (`axis=`); the slot hook records in hk_argext_mark what it did
// instead of counting each row. The call is then counted under the kernel the
// slot took, or as left to NumPy when it took none, which includes a call
// NumPy raises on. The mark in place before is put back, so that a call made
// while another is waiting, which NumPy does not do, is not lost.
static HK_NOINLINE PyObject *argext_counted(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                            PyObject *kwnames, int method, hk_operation operation) {
    const hk_argext_call outer = hk_argext_mark;
    hk_argext_mark = (hk_argext_call){.active = true, .taken = false};
    PyObject *result = ((hk_fast_keywords)(void (*)(void))methods[method].original)(self, args, nargs, kwnames);
    const hk_argext_call call = hk_argext_mark;
    hk_argext_mark = outer;
    if (call.taken) {
        hk_take(call.slot_kernel);
    } else {
        hk_pass(operation);
    }
    return result;
}

// x.argmax() and x.argmin() on a contiguous float32 or float64 array: the
// kernel on the whole array, as the function hook calls it for np.argmax(x).
// Calling it here skips NumPy's call of the type slot, which would take the
// call as well. m.argmax(axis=1) on a C-ordered
// float32 or float64 matrix is taken too (hk_try_argext_rows). Every other
// call of a float32 or float64 array, of any layout or subclass, is passed on
// and counted once (argext_counted); a call of any other type has no kernel
// behind it and goes on uncounted, as before. The array's type is tested
// before the arguments, as for clip below.
static PyObject *method_argext(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                               int method, bool want_max) {
    const int type_num = PyArray_TYPE((PyArrayObject *)self);
    if (type_num != NPY_FLOAT && type_num != NPY_DOUBLE) {
        return ((hk_fast_keywords)(void (*)(void))methods[method].original)(self, args, nargs, kwnames);
    }
    const bool float_array = hk_is_flat(self, type_num);
    if (float_array && ((nargs == 0 && kwnames == NULL) || argext_arguments_are_default(args, nargs, kwnames))) {
        PyObject *result = hk_try_argext(self, want_max);
        if (result != NULL) return result;
    } else if (float_array && PyArray_NDIM((PyArrayObject *)self) == 2 &&
               argext_arguments_are_rows(args, nargs, kwnames)) {
        PyObject *result = hk_try_argext_rows(self, want_max);
        if (result != NULL) return result;
    }
    return argext_counted(self, args, nargs, kwnames, method, want_max ? HK_OP_ARGMAX : HK_OP_ARGMIN);
}

static PyObject *method_argmax(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return method_argext(self, args, nargs, kwnames, M_ARGMAX, true);
}

static PyObject *method_argmin(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    return method_argext(self, args, nargs, kwnames, M_ARGMIN, false);
}

// -------------------------------------------------------------------- clip

// x.clip(min, max) for a contiguous float32 or float64 array, or a short
// int64 one, the bounds by
// position or as `min=` and `max=`, and `out` absent or None, or for float32
// and float64 the array itself: the same direct call as np.clip's function
// hook makes (see hk_try_clip). The method passes its arguments to NumPy's
// `_methods._clip`, whose parameters these are.
static HK_NOINLINE PyObject *try_clip(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { MIN, MAX, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"min", "max", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    // A bound left out or None is the commonest call left to NumPy, and the
    // cheapest to recognise.
    if (hk_is_absent(bound[MIN]) || hk_is_absent(bound[MAX])) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[OUT]) && hk_is_plain_array(bound[OUT]) &&
        !method_writeable_clean((PyArrayObject *)bound[OUT])) {
        HK_DECLINE(NULL);
    }
    return hk_try_clip(self, bound[MIN], bound[MAX], bound[OUT]);
}

// The array's type is tested first: most calls are for another element type,
// and rejecting those must cost almost nothing. A call passed on reaches the
// clip loop, whose hook counts it, so it is not counted here; nor is an int64
// call passed on, which no hook counted before the binding had a loop for it.
static PyObject *method_clip(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_flat(self, NPY_FLOAT) || hk_is_flat(self, NPY_DOUBLE) || hk_is_flat(self, NPY_INT64)) {
        PyObject *result = try_clip(self, args, nargs, kwnames);
        if (result != NULL) return result;
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_CLIP].original)(self, args, nargs, kwnames);
}

// -------------------------------------------------------------- accumulate

// The ufunc objects `np.maximum` and `np.fmax`, the two whose accumulation of
// one dimension has a kernel, and with `np.minimum` and `np.fmin` the four
// whose reduceat has one. NumPy keeps one of each, so a call is recognised
// by comparing `self` with them. Fetched when the first of the hooks is
// applied, and kept.
static PyObject *maximum_ufunc;
static PyObject *fmax_ufunc;
static PyObject *minimum_ufunc;
static PyObject *fmin_ufunc;

// np.add and np.multiply, which have row loops (below).
static PyObject *add_ufunc;
static PyObject *multiply_ufunc;

// Fetch np.maximum, np.fmax, np.minimum, np.fmin, np.add and np.multiply.
// See hk_method.prepare. Also the preparation of method.cumsum, whose row
// loop is np.add's.
static int accumulate_prepare(void) {
    if (multiply_ufunc != NULL) return 0;
    PyObject *numpy = PyImport_ImportModule("numpy");
    if (numpy == NULL) return -1;
    PyObject *maximum = PyObject_GetAttrString(numpy, "maximum");
    PyObject *fmax = maximum != NULL ? PyObject_GetAttrString(numpy, "fmax") : NULL;
    PyObject *minimum = fmax != NULL ? PyObject_GetAttrString(numpy, "minimum") : NULL;
    PyObject *fmin = minimum != NULL ? PyObject_GetAttrString(numpy, "fmin") : NULL;
    PyObject *add = fmin != NULL ? PyObject_GetAttrString(numpy, "add") : NULL;
    PyObject *multiply = add != NULL ? PyObject_GetAttrString(numpy, "multiply") : NULL;
    Py_DECREF(numpy);
    if (multiply == NULL) {
        Py_XDECREF(maximum);
        Py_XDECREF(fmax);
        Py_XDECREF(minimum);
        Py_XDECREF(fmin);
        Py_XDECREF(add);
        return -1;
    }
    maximum_ufunc = maximum;
    fmax_ufunc = fmax;
    minimum_ufunc = minimum;
    fmin_ufunc = fmin;
    add_ufunc = add;
    multiply_ufunc = multiply;
    return 0;
}

// True when the `axis` argument of an accumulation names the only axis of a
// one-dimensional array as NumPy's default does: absent, or the Python int 0
// or -1, which NumPy turns into 0. None, a tuple and NumPy integers are
// NumPy's to interpret.
static bool accumulate_axis_is_first(PyObject *axis) {
    if (axis == NULL) return true;
    if (!PyLong_CheckExact(axis)) HK_DECLINE(false);
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 0 || value == -1);
}

// `ufunc` is np.maximum or np.fmax: the kernel for its accumulation of
// `array`, or HK_KERNEL_COUNT when there is none. int64 takes cummax_i64
// under either ufunc: for integers the two are one function, and NumPy returns
// int64 for both. float64 takes cumfmax_f64 under np.fmax, which ignores
// NaN, and cummax_f64 under np.maximum, which propagates it.
static hk_kernel accumulate_kernel(PyObject *ufunc, PyObject *array) {
    if (hk_is_flat_1d(array, NPY_INT64)) return HK_CUMMAX_I64;
    if (!hk_is_flat_1d(array, NPY_DOUBLE)) return HK_KERNEL_COUNT;
    return ufunc == fmax_ufunc ? HK_CUMFMAX_F64 : HK_CUMMAX_F64;
}

// True when np.fmax.accumulate or np.maximum.accumulate of the `n` doubles at
// `values` is left to NumPy: the array holds a signalling NaN, a negative
// zero, or NaNs of more than one bit pattern. The guard of cumfmax_f64 and
// cummax_f64, and of the row loops of both ufuncs.
//
// cumfmax_f64 ignores every NaN; NumPy ignores a quiet one and answers a
// signalling one with a quiet NaN, through the C library's fmax. cummax_f64
// propagates a NaN, and NumPy's builds differ on whether a signalling NaN
// comes out quieted. The other two are where NumPy's own answer depends on
// its build: which zero a running maximum of zeros of both signs is, and
// which NaN an output is while every element so far is NaN (fmax) or after a
// second NaN of another pattern (maximum). NumPy's x86-64 and ARM64 builds
// give a different sign for the zero (seen in CI on Apple Silicon), and the
// kernels reproduce neither build there. Both conditions are broader than
// needed, since a negative zero matters only where a zero is the running
// maximum, and are kept simple.
//
// One pass with no branch. A NaN is the one value that differs from itself:
// `nan` is all ones for one. `set` and `clear` gather the bits set and clear
// in some NaN, so the NaNs share one pattern exactly when no bit is in both,
// and one is signalling when the quiet bit is among the clear ones. A
// negative zero is found by comparing the bits with its pattern. The NaN
// compare is the quiet kind: it raises the invalid-operation flag for a
// signalling NaN only, whose call is NumPy's. The bits are copied out with
// memcpy, which the compiler turns into a plain load. Compiled for the
// kernels' level for the 64-bit compare;
// elsewhere the same loop is compiled for what the platform has. With AVX2
// it is two compares and five logical instructions per four elements: from
// Python at 4,096 elements the call takes 1.17 us, where it took 0.94 with
// the read for signalling NaNs alone (Intel Core i5-14600KF). Finding a zero
// with a floating-point compare and testing its sign bit took two
// instructions more per four elements, and the call 1.31 us.
//
// On ARM64 the same loop takes about 0.35 ns per element on the Apple M1 Pro,
// three times the 0.11 to 0.14 of the cumfmax_f64 kernel it guards, and the
// version below reads the array once more cheaply first.
#if defined(__aarch64__)

// ARM64: the same answer, and the same floating-point flags, a block of 32
// elements at a time (HK_GUARD_BLOCK). The block's top halfwords
// (hk_top_halves) say whether it holds a NaN or an infinity, all ones in the
// exponent, and whether it holds a top halfword of 0x8000, which a negative
// zero has (and a negative number too small to matter, which only costs a
// second look). Only then is the block read again for the NaN bit patterns,
// or for negative zeros, into masks across the whole array as on x86-64: the
// NaNs share one pattern when no bit is both set in one and clear in one.
// The NaN compare is the quiet kind and runs on every block with a NaN, so it
// raises the invalid-operation flag exactly when the x86-64 loop would: for a
// signalling NaN. The last block ends at n and overlaps the one before it,
// which reads some elements twice into masks that only gather. Fewer than 32
// elements are read by the loop of the x86-64 version.
//
// About 0.074 ns per element with no NaN, where the loop took 0.350, and
// 0.24 with 5% of the elements NaN (Apple M1 Pro, first-level cache).
static bool fmax_accumulate_left_to_numpy(const hk_any_f64 *values, size_t n) {
    // The quiet bit of a NaN, the top bit of the fraction.
    const uint64_t quiet = 0x0008000000000000ULL;
    // The sign bit alone: the pattern of -0.0.
    const uint64_t sign = 0x8000000000000000ULL;
    if (n < HK_GUARD_BLOCK) {
        uint64_t set = 0, clear = 0, negative_zero = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t bits;
            memcpy(&bits, &values[i], sizeof bits);
            const uint64_t nan = values[i] != values[i] ? ~0ULL : 0;
            set |= bits & nan;
            clear |= ~bits & nan;
            negative_zero |= bits == sign ? ~0ULL : 0;
        }
        return (clear & quiet) != 0 || (set & clear) != 0 || negative_zero != 0;
    }
    // A top halfword shifted left by one, which drops the sign, is at least
    // this exactly for a NaN or an infinity.
    const uint16_t exponent_all_ones = 0xffe0;
    // The top halfword of -0.0.
    const uint16x8_t sign_half = vdupq_n_u16(0x8000);
    const uint64x2_t sign_bits = vdupq_n_u64(sign);
    // The bits set in some NaN; the bits set in every NaN (all ones while
    // there is none); all ones in a lane that has seen -0.0.
    uint64x2_t set = vdupq_n_u64(0), kept = vdupq_n_u64(~0ULL), negative_zero = vdupq_n_u64(0);
    for (size_t i = 0;; i += HK_GUARD_BLOCK) {
        if (i > n - HK_GUARD_BLOCK) i = n - HK_GUARD_BLOCK;
        const double *x = values + i;
        uint16x8_t top[4];
        hk_top_halves(x, top);
        // The largest top halfword without its sign, and the smallest top
        // halfword with its sign flipped, which is 0 for 0x8000.
        const uint16x8_t high = vmaxq_u16(vmaxq_u16(vshlq_n_u16(top[0], 1), vshlq_n_u16(top[1], 1)),
                                          vmaxq_u16(vshlq_n_u16(top[2], 1), vshlq_n_u16(top[3], 1)));
        const uint16x8_t flipped = vminq_u16(vminq_u16(veorq_u16(top[0], sign_half), veorq_u16(top[1], sign_half)),
                                             vminq_u16(veorq_u16(top[2], sign_half), veorq_u16(top[3], sign_half)));
        if (vmaxvq_u16(high) >= exponent_all_ones) {
            for (size_t k = 0; k < HK_GUARD_BLOCK; k += 2) {
                const float64x2_t v = vld1q_f64(x + k);
                const uint64x2_t bits = vreinterpretq_u64_f64(v);
                // All ones for a number, zero for a NaN.
                const uint64x2_t number = vceqq_f64(v, v);
                set = vorrq_u64(set, vbicq_u64(bits, number));
                kept = vandq_u64(kept, vorrq_u64(bits, number));
            }
        }
        if (vminvq_u16(flipped) == 0) {
            for (size_t k = 0; k < HK_GUARD_BLOCK; k += 2) {
                const uint64x2_t bits = vreinterpretq_u64_f64(vld1q_f64(x + k));
                negative_zero = vorrq_u64(negative_zero, vceqq_u64(bits, sign_bits));
            }
        }
        if (i == n - HK_GUARD_BLOCK) break;
    }
    const uint64_t set_bits = vgetq_lane_u64(set, 0) | vgetq_lane_u64(set, 1);
    const uint64_t clear_bits = ~(vgetq_lane_u64(kept, 0) & vgetq_lane_u64(kept, 1));
    const uint64_t zero_seen = vgetq_lane_u64(negative_zero, 0) | vgetq_lane_u64(negative_zero, 1);
    return (clear_bits & quiet) != 0 || (set_bits & clear_bits) != 0 || zero_seen != 0;
}

#else
static HK_TARGET_KERNEL_LEVEL bool fmax_accumulate_left_to_numpy(const hk_any_f64 *values, size_t n) {
    // The quiet bit of a NaN, the top bit of the fraction.
    const uint64_t quiet = 0x0008000000000000ULL;
    // The sign bit alone: the pattern of -0.0.
    const uint64_t sign = 0x8000000000000000ULL;
    // 64-bit masks, as wide as an element: with bools the compiler leaves the
    // loop scalar.
    uint64_t set = 0, clear = 0, negative_zero = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        const uint64_t nan = values[i] != values[i] ? ~0ULL : 0;
        set |= bits & nan;
        clear |= ~bits & nan;
        negative_zero |= bits == sign ? ~0ULL : 0;
    }
    return (clear & quiet) != 0 || (set & clear) != 0 || negative_zero != 0;
}
#endif

// np.maximum.accumulate(x) or np.fmax.accumulate(x) on a one-dimensional
// contiguous array with at least one element, `axis` the first, and `dtype`
// and `out` absent or None. The parameters are NumPy's, which takes all four
// by position or by keyword. The result is a new array of the input's type
// and length, so it cannot overlap the input, which the kernels require.
//
// A float64 array is read first (fmax_accumulate_left_to_numpy), and one
// that holds a signalling NaN, a negative zero, or NaNs of several patterns
// is NumPy's. A float64 kernel's vmaxpd sets the invalid-operation flag for
// every NaN operand, quiet ones included, and NumPy's own loop leaves no flag
// behind, so the flags are cleared after it (hk_clear_float_flags), as after
// the clip kernels.
static HK_NOINLINE PyObject *try_accumulate(PyObject *ufunc, PyObject *const *args, Py_ssize_t nargs,
                                            PyObject *kwnames) {
    enum { ARRAY, AXIS, DTYPE, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"array", "axis", "dtype", "out"};
    // The array is nearly always the first positional argument, and its type
    // decides most calls; it is tested before the arguments are matched.
    if (nargs >= 1 && accumulate_kernel(ufunc, args[0]) == HK_KERNEL_COUNT) HK_DECLINE(NULL);
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[ARRAY] == NULL) HK_DECLINE(NULL);
    const hk_kernel kernel = accumulate_kernel(ufunc, bound[ARRAY]);
    if (kernel == HK_KERNEL_COUNT || (kernel != HK_CUMMAX_I64 && hk_ftz_enabled()) ||
        !accumulate_axis_is_first(bound[AXIS]) || !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT])) {
        HK_DECLINE(NULL);
    }
    PyArrayObject *x = (PyArrayObject *)bound[ARRAY];
    npy_intp n = PyArray_SIZE(x);
    if (n < 1) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(x, 1, &n, PyArray_TYPE(x));
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    void *out = PyArray_DATA((PyArrayObject *)result);
    // True when the float64 input is NumPy's and the call is passed on.
    bool left = false;
    {
        HK_BEGIN_NOGIL(n)
        if (kernel == HK_CUMMAX_I64) {
            cummax_i64(PyArray_DATA(x), out, (size_t)n);
        } else {
            left = fmax_accumulate_left_to_numpy(PyArray_DATA(x), (size_t)n);
            if (!left) {
                const size_t rc = kernel == HK_CUMFMAX_F64 ? cumfmax_f64(PyArray_DATA(x), out, (size_t)n)
                                                           : cummax_f64(PyArray_DATA(x), out, (size_t)n);
                if (rc == HK_KERNEL_DECLINED) left = true;
                hk_clear_float_flags();
            }
        }
        HK_END_NOGIL
    }
    if (left) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(kernel);
    return result;
}

// ------------------------------------- accumulation along the first axis
//
// np.add, np.multiply, np.maximum and np.fmax accumulated along axis 0 of a
// C-ordered float64 array of two or more dimensions, and x.cumsum(axis=0),
// a row at a time. See docs/accumulate-rows-design.md.
//
// NumPy hands its inner loop one column at a time, a row apart between
// elements, and computes out[i] = op(out[i-1], x[i]) down the column. The
// loops below compute the same operation on the same two operands for every
// element, along the rows, which is about six times faster on a matrix of
// thousands of columns. Only where an operation is not a function of its
// operands' values can the result differ:
//
// - add and multiply: which NaN results from two NaNs of different bits, and
//   the floating-point flags NumPy reports. The flags are read after each
//   block of rows, and each row says whether it made a NaN; at the first
//   block that did either the rest of the call is handed to NumPy
//   (rows_numpy_rest).
// - maximum and fmax: the sign of a zero maximum of zeros of both signs, and
//   which NaN wins among NaNs of different bits. The array is read first by
//   fmax_accumulate_left_to_numpy, and one that holds a negative zero, a
//   signalling NaN or NaNs of several patterns is NumPy's.

// The four operations, in the order of ROW_FUNCTIONS and ROW_KERNELS.
typedef enum { ROWS_ADD, ROWS_MULTIPLY, ROWS_MAXIMUM, ROWS_FMAX, ROWS_OPERATION_COUNT } rows_operation;

// Bytes of input taken a block at a time: as many whole rows as fit, and one
// row when a row is longer. In place, a block is computed into a scratch
// buffer, which stays in the first-level cache, and then copied over the
// input; for add and multiply the flags are read once per block.
#define ROWS_BLOCK_BYTES 16384

// One row of an accumulation: out[j] = op(prev[j], x[j]) for the `cols`
// columns, where `prev` is the output's previous row. No two of the pointers
// overlap, which lets the compiler make vector code of each loop. Returns all
// ones when add or multiply made a NaN in the row, and otherwise 0; maximum
// and fmax return 0. Compiled for the kernels' level.
typedef uint64_t (*row_function)(const double *restrict prev, const double *restrict x, double *restrict out,
                                 size_t cols);

// The masks are 64-bit, as wide as an element: with a bool the compiler
// leaves the loop scalar on x86-64 (see fmax_accumulate_left_to_numpy).
static HK_TARGET_KERNEL_LEVEL uint64_t add_row(const double *restrict prev, const double *restrict x,
                                               double *restrict out, size_t cols) {
    uint64_t nan = 0;
    for (size_t j = 0; j < cols; j++) {
        const double sum = prev[j] + x[j];
        out[j] = sum;
        nan |= sum != sum ? ~0ULL : 0;
    }
    return nan;
}

static HK_TARGET_KERNEL_LEVEL uint64_t multiply_row(const double *restrict prev, const double *restrict x,
                                                    double *restrict out, size_t cols) {
    uint64_t nan = 0;
    for (size_t j = 0; j < cols; j++) {
        const double product = prev[j] * x[j];
        out[j] = product;
        nan |= product != product ? ~0ULL : 0;
    }
    return nan;
}

// np.maximum propagates a NaN, and np.fmax skips one: the other operand, or
// the NaN when both are. With the array guarded, every NaN in it has one bit
// pattern and is quiet, and no zero is negative, so any operation that
// propagates (or skips) a NaN and takes the larger number gives NumPy's bits.
// The array is read by the guard before these run, which is about a quarter
// of the call (0.55 ms against 0.42 for the product on a 253 x 4,789 matrix,
// Apple M1 Pro); the loops themselves written with ARM64's fmax and fmaxnm
// instructions took the same time as this plain C.
static HK_TARGET_KERNEL_LEVEL uint64_t maximum_row(const double *restrict prev, const double *restrict x,
                                                   double *restrict out, size_t cols) {
    for (size_t j = 0; j < cols; j++) {
        const double a = prev[j], b = x[j];
        out[j] = a != a ? a : (b != b ? b : (b > a ? b : a));
    }
    return 0;
}

static HK_TARGET_KERNEL_LEVEL uint64_t fmax_row(const double *restrict prev, const double *restrict x,
                                                double *restrict out, size_t cols) {
    for (size_t j = 0; j < cols; j++) {
        const double a = prev[j], b = x[j];
        out[j] = b != b ? a : (a != a ? b : (b > a ? b : a));
    }
    return 0;
}

static const row_function ROW_FUNCTIONS[ROWS_OPERATION_COUNT] = {add_row, multiply_row, maximum_row, fmax_row};

// The counter of each operation's loop.
static const hk_kernel ROW_KERNELS[ROWS_OPERATION_COUNT] = {
    HK_CUMSUM_ROWS_F64, HK_CUMPROD_ROWS_F64, HK_CUMMAX_ROWS_F64, HK_CUMFMAX_ROWS_F64,
};

// Accumulate the `rows` rows of `cols` doubles at `x` into `out`, which is
// either `x` itself or shares no byte with it, `block_rows` rows at a time.
// In place, each block is computed into `scratch`, which holds a block, and
// then copied over the input's rows: computing straight into the rows the
// input was just read from took 2.4 to 9 ms on a 253 x 4,789 product where
// this takes 0.5 to 0.8 (Apple M1 Pro, a loop in C outside the binding), and
// copying the input's block aside first and computing in place was as slow.
// `scratch` is not used otherwise.
//
// Returns `rows` when every row is done. For add and multiply, returns
// instead the first row of the first block that made a NaN or raised a flag
// NumPy reports, with `out` from that row on holding the input's rows as
// they were: rows before it hold the accumulation. The flags are left clear
// either way, as NumPy's loops leave them. Touches no Python object, and runs
// with the interpreter lock released.
static size_t accumulate_rows(rows_operation op, const double *x, double *out, double *scratch, size_t rows,
                              size_t cols, size_t block_rows) {
    const bool in_place = x == out;
    const bool checked = op == ROWS_ADD || op == ROWS_MULTIPLY;
    const row_function row = ROW_FUNCTIONS[op];
    const size_t row_bytes = cols * sizeof(double);
    if (!in_place) memcpy(out, x, row_bytes);
    hk_clear_float_flags();
    for (size_t b = 1; b < rows; b += block_rows) {
        const size_t count = rows - b < block_rows ? rows - b : block_rows;
        // Where the block's rows are computed: the output, or the scratch
        // buffer in place.
        double *target = in_place ? scratch : out + b * cols;
        uint64_t nan = 0;
        for (size_t i = 0; i < count; i++) {
            const double *prev = i == 0 ? out + (b - 1) * cols : target + (i - 1) * cols;
            nan |= row(prev, x + (b + i) * cols, target + i * cols, cols);
        }
        // The rows were computed by calls the compiler cannot see into, so
        // the flags are read after all of their arithmetic.
        if (checked && (nan != 0 || hk_float_flags_reported())) {
            if (!in_place) memcpy(out + b * cols, x + b * cols, (rows - b) * row_bytes);
            hk_clear_float_flags();
            return b;
        }
        if (in_place) memcpy(out + b * cols, scratch, count * row_bytes);
    }
    hk_clear_float_flags();
    return rows;
}

// True when `axis` names the first axis of an array of `dimensions`
// dimensions as a Python int: 0 or -dimensions. Absent, it is the first axis
// when `absent_is_first`, as for accumulate, and not for cumsum, whose default
// flattens. None, a tuple and NumPy integers are NumPy's to interpret.
static bool rows_axis_is_first(PyObject *axis, int dimensions, bool absent_is_first) {
    if (axis == NULL) return absent_is_first;
    if (!PyLong_CheckExact(axis)) HK_DECLINE(false);
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 0 || value == -dimensions);
}

// True when `out`, given for the result of accumulating `x`, can be written
// by the loop: a plain float64 ndarray in native byte order, C-contiguous and
// writable, of `x`'s shape, and either `x`'s memory exactly or sharing no
// byte with it. A partial overlap is NumPy's.
static bool rows_output_fits(PyArrayObject *x, PyObject *out) {
    if (!hk_is_flat(out, NPY_DOUBLE)) HK_DECLINE(false);
    PyArrayObject *o = (PyArrayObject *)out;
    if (!method_writeable_clean(o) || !hk_same_shape(x, o)) HK_DECLINE(false);
    const size_t bytes = (size_t)PyArray_NBYTES(x);
    return PyArray_DATA(o) == PyArray_DATA(x) || hk_disjoint(PyArray_DATA(o), bytes, PyArray_DATA(x), bytes);
}

// NumPy's own `ufunc.accumulate`: the function the hook replaced while it is
// applied, so that the call never comes back to the binding, and the method
// as NumPy has it otherwise (when only method.cumsum is applied). Returns a
// new reference, or NULL with NumPy's exception set.
static PyObject *numpy_accumulate(PyObject *ufunc, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (methods[M_ACCUMULATE].definition != NULL) {
        return ((hk_fast_keywords)(void (*)(void))methods[M_ACCUMULATE].original)(ufunc, args, nargs, kwnames);
    }
    PyObject *method = PyObject_GetAttrString(ufunc, "accumulate");
    if (method == NULL) HK_DECLINE(NULL);
    PyObject *result = PyObject_Vectorcall(method, args, (size_t)nargs, kwnames);
    Py_DECREF(method);
    return result;
}

// Hand the rows of `out` from `stop` on to NumPy, where accumulate_rows
// stopped: `ufunc.accumulate(out[stop-1:], 0, out=out[stop-1:])`. Row
// stop - 1 holds the accumulation up to it and the rows after it the input,
// so NumPy computes what it would have for the whole call, and warns or
// raises as np.errstate says for the operations that raised a flag; none did
// before row `stop`. Returns 0, or -1 with NumPy's exception set.
static HK_NOINLINE int rows_numpy_rest(PyObject *ufunc, PyArrayObject *out, npy_intp stop) {
    PyObject *view = PySequence_GetSlice((PyObject *)out, stop - 1, PyArray_DIM(out, 0));
    PyObject *axis = PyLong_FromLong(0);
    PyObject *kwnames = Py_BuildValue("(s)", "out");
    PyObject *result = NULL;
    if (view != NULL && axis != NULL && kwnames != NULL) {
        PyObject *const args[] = {view, axis, view};
        result = numpy_accumulate(ufunc, args, 2, kwnames);
    }
    Py_XDECREF(view);
    Py_XDECREF(axis);
    Py_XDECREF(kwnames);
    if (result == NULL) return -1;
    Py_DECREF(result);
    return 0;
}

// The accumulation of `array` by `op` along its first axis, given the call's
// `axis`, `dtype` and `out` (NULL when not given), when the call is one the
// loop takes: `array` a plain C-ordered float64 ndarray of two or more
// dimensions with at least one row and one column, `axis` the first,
// `dtype` absent or None, and `out` absent, None, or an array
// rows_output_fits. `ufunc` is the ufunc of `op`, and `operation` the
// counter a call handed to NumPy part way is counted under.
//
// Sets *answered to true when the call was answered here: the return value is
// then the result (a new array, or `out` with a new reference), or NULL with
// NumPy's exception set when NumPy computed part of it and raised. Otherwise
// returns NULL with no exception set and nothing written, and the call is
// NumPy's.
static HK_NOINLINE PyObject *try_rows(rows_operation op, PyObject *array, PyObject *axis, bool absent_is_first,
                                      PyObject *dtype, PyObject *out_argument, PyObject *ufunc,
                                      hk_operation operation, bool *answered) {
    *answered = false;
    if ((op == ROWS_MAXIMUM || op == ROWS_FMAX) && hk_ftz_enabled()) HK_DECLINE(NULL);
    if (!hk_is_flat(array, NPY_DOUBLE)) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)array;
    const int dimensions = PyArray_NDIM(x);
    if (dimensions < 2 || !rows_axis_is_first(axis, dimensions, absent_is_first) || !hk_is_absent(dtype)) {
        HK_DECLINE(NULL);
    }
    const npy_intp rows = PyArray_DIM(x, 0), n = PyArray_SIZE(x);
    if (rows < 1 || n < 1) HK_DECLINE(NULL);
    const size_t cols = (size_t)(n / rows);
    PyArrayObject *out;
    if (hk_is_absent(out_argument)) {
        out = (PyArrayObject *)method_new_like_dtype(x, dimensions, PyArray_DIMS(x), NPY_DOUBLE);
        if (out == NULL) {
            PyErr_Clear();
            HK_DECLINE(NULL);
        }
    } else {
        if (!rows_output_fits(x, out_argument)) HK_DECLINE(NULL);
        out = (PyArrayObject *)out_argument;
        Py_INCREF(out);
    }
    const bool in_place = PyArray_DATA(out) == PyArray_DATA(x);
    const size_t row_bytes = cols * sizeof(double);
    const size_t block_rows = row_bytes >= ROWS_BLOCK_BYTES ? 1 : ROWS_BLOCK_BYTES / row_bytes;
    double on_stack[HK_STACK_SCRATCH_BYTES / sizeof(double)];
    double *scratch = NULL;
    if (in_place) {
        const size_t scratch_bytes = block_rows * row_bytes;
        scratch = scratch_bytes <= sizeof on_stack ? on_stack : malloc(scratch_bytes);
        if (scratch == NULL) {
            Py_DECREF(out);
            HK_DECLINE(NULL);
        }
    }
    // True when the guard of maximum and fmax leaves the array to NumPy.
    bool left = false;
    size_t stop = (size_t)rows;
    {
        HK_BEGIN_NOGIL(n)
        if (op == ROWS_MAXIMUM || op == ROWS_FMAX) left = fmax_accumulate_left_to_numpy(PyArray_DATA(x), (size_t)n);
        if (!left) {
            stop = accumulate_rows(op, PyArray_DATA(x), PyArray_DATA(out), scratch, (size_t)rows, cols, block_rows);
        }
        HK_END_NOGIL
    }
    if (scratch != NULL && scratch != on_stack) free(scratch);
    if (left) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    *answered = true;
    if (stop == (size_t)rows) {
        hk_take(ROW_KERNELS[op]);
        return (PyObject *)out;
    }
    hk_pass(operation);
    if (rows_numpy_rest(ufunc, out, (npy_intp)stop) != 0) {
        Py_DECREF(out);
        HK_DECLINE(NULL);
    }
    return (PyObject *)out;
}

// The operation of a ufunc that has a row loop, or ROWS_OPERATION_COUNT.
static rows_operation rows_operation_of(PyObject *ufunc) {
    if (ufunc == add_ufunc) return ROWS_ADD;
    if (ufunc == multiply_ufunc) return ROWS_MULTIPLY;
    if (ufunc == maximum_ufunc) return ROWS_MAXIMUM;
    if (ufunc == fmax_ufunc) return ROWS_FMAX;
    return ROWS_OPERATION_COUNT;
}

// `ufunc.accumulate(array, axis, dtype, out)` along the first axis, for the
// four ufuncs with a row loop: try_rows on the call's arguments, which NumPy
// takes by position or by keyword. See try_rows for *answered and the result.
static HK_NOINLINE PyObject *try_accumulate_rows(PyObject *ufunc, PyObject *const *args, Py_ssize_t nargs,
                                                 PyObject *kwnames, bool *answered) {
    enum { ARRAY, AXIS, DTYPE, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"array", "axis", "dtype", "out"};
    *answered = false;
    // The array is nearly always the first positional argument, and its type
    // and shape decide most calls; it is tested before the arguments are
    // matched.
    if (nargs >= 1 && !(hk_is_flat(args[0], NPY_DOUBLE) && PyArray_NDIM((PyArrayObject *)args[0]) >= 2)) {
        HK_DECLINE(NULL);
    }
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[ARRAY] == NULL) HK_DECLINE(NULL);
    return try_rows(rows_operation_of(ufunc), bound[ARRAY], bound[AXIS], true, bound[DTYPE], bound[OUT], ufunc,
                    HK_OP_ACCUMULATE, answered);
}

// Every ufunc's accumulate arrives here. np.maximum and np.fmax have kernels
// for one dimension and the row loops for more; a call to either that is
// not taken is counted. np.add and np.multiply have the row loops; a call to
// either that is not taken goes on uncounted, since nearly all of them are
// accumulations of one dimension that nothing serves, and np.cumsum counts
// its own at its method. Any other ufunc goes straight on after four pointer
// comparisons, uncounted.
static PyObject *method_accumulate(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    bool answered;
    if (self == maximum_ufunc || self == fmax_ufunc) {
        PyObject *result = try_accumulate(self, args, nargs, kwnames);
        if (result != NULL) return result;
        result = try_accumulate_rows(self, args, nargs, kwnames, &answered);
        if (answered) return result;
        hk_pass(HK_OP_ACCUMULATE);
    } else if (self == add_ufunc || self == multiply_ufunc) {
        PyObject *result = try_accumulate_rows(self, args, nargs, kwnames, &answered);
        if (answered) return result;
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_ACCUMULATE].original)(self, args, nargs, kwnames);
}

// x.cumsum(axis, dtype, out) along the first axis of a matrix: try_rows for
// np.add, the arguments bound by name from the tuple and dictionary the
// method is called with (cumsum_bind). `axis` must be given: without it
// cumsum flattens. See try_rows for *answered and the result.
static HK_NOINLINE PyObject *try_cumsum_rows(PyObject *self, PyObject *args, PyObject *kwargs, bool *answered) {
    *answered = false;
    PyObject *bound[CUMSUM_PARAMETER_COUNT];
    if (!cumsum_bind(args, kwargs, bound)) HK_DECLINE(NULL);
    return try_rows(ROWS_ADD, self, bound[CUMSUM_AXIS], false, bound[CUMSUM_DTYPE], bound[CUMSUM_OUT], add_ufunc,
                    HK_OP_CUMSUM, answered);
}

static HK_NOINLINE PyObject *try_cumsum_rows_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                                  PyObject *kwnames, bool *answered) {
    *answered = false;
    PyObject *bound[CUMSUM_PARAMETER_COUNT];
    if (!hk_bind_arguments(args, nargs, kwnames, CUMSUM_PARAMETERS, CUMSUM_PARAMETER_COUNT, CUMSUM_PARAMETER_COUNT,
                           bound)) {
        HK_DECLINE(NULL);
    }
    return try_rows(ROWS_ADD, self, bound[CUMSUM_AXIS], false, bound[CUMSUM_DTYPE], bound[CUMSUM_OUT], add_ufunc,
                    HK_OP_CUMSUM, answered);
}

// ---------------------------------------------------------------- reduceat

// Elements of the array read for NaNs at a time ahead of the runs that use
// them (for np.maximum and np.minimum on x86-64, where any NaN is left to
// NumPy): 16,384 bytes, so that the kernel then reads them from the
// first-level cache.
#define REDUCEAT_CHECK_BLOCK 2048

// Elements read at a time by has_nan_early: a multiple of the vector width
// on both architectures, small enough that data with a NaN among its first
// elements is left to NumPy after a few of them are read, and large enough
// that the test after each group costs little beside the group.
#define REDUCEAT_NAN_STEP 64

// True when one of the `n` doubles at `x` is a NaN, n at most
// REDUCEAT_NAN_STEP. The mask of each comparison is as wide as an element and
// OR-ed into one word so that the compiler makes vector code of the loop; a
// bool OR-ed instead was not, and took 0.3 ns per element (Intel Core
// i5-14600KF).
static inline HK_TARGET_KERNEL_LEVEL bool group_has_nan(const hk_any_f64 *x, size_t n) {
    uint64_t nan = 0;
    for (size_t i = 0; i < n; i++) nan |= x[i] != x[i] ? ~0ULL : 0;
    return nan != 0;
}

// True when any of the `n` doubles at `x` is a NaN, read REDUCEAT_NAN_STEP at
// a time and stopping after the first group that holds one. Compiled for the
// kernels' level so that the comparisons are four elements wide on x86-64.
static HK_TARGET_KERNEL_LEVEL bool has_nan_early(const hk_any_f64 *x, size_t n) {
    size_t i = 0;
    for (; i + REDUCEAT_NAN_STEP <= n; i += REDUCEAT_NAN_STEP) {
        if (group_has_nan(x + i, REDUCEAT_NAN_STEP)) return true;
    }
    return group_has_nan(x + i, n - i);
}

// Read `x` for NaNs of any kind from `*checked`, up to which it has been
// read, to at least `upto`, which is above it: a block of
// REDUCEAT_CHECK_BLOCK elements, or more if `upto` is further, and never past
// `n`. Used only when `any_nan` is set (np.maximum and np.minimum on x86-64).
// Returns false when one was found, and advances `*checked` otherwise.
static bool check_ahead_nan(const hk_any_f64 *x, uint64_t n, uint64_t upto, uint64_t *checked) {
    uint64_t to = upto - *checked < REDUCEAT_CHECK_BLOCK ? *checked + REDUCEAT_CHECK_BLOCK : upto;
    if (to > n) to = n;
    if (has_nan_early(x + *checked, (size_t)(to - *checked))) HK_DECLINE(false);
    *checked = to;
    return true;
}

// A reduceat kernel on float64: writes the reduction of the `n` elements at
// `x` (n at least 1) into `*result` and returns 0, or HK_KERNEL_DECLINED when
// `x` holds a signalling NaN. The kernels are assembly and read any address,
// so the runs of an array whose elements are not aligned are passed to them
// as they are, cast to the kernel's type (see hk_any_f64).
typedef size_t (*reduce_f64_kernel)(const double *x, double *result, size_t n);

// Every run of ufunc.reduceat(x, indices), into `out`, one element per
// index, `reduce` the ufunc's kernel. NumPy's rule for run i: it ends at
// indices[i + 1], or at n for the last run; if it starts before it ends, its
// result is the reduction of x[indices[i]:end], and otherwise the single
// element x[indices[i]]. A run of one element is that element too, so the
// kernel, which needs at least one, is called only for runs of two or more,
// and a single element is copied with its bits (including any signalling NaN,
// which NumPy returns unchanged for a one-element run).
//
// Each index is read once, into a register, and tested there against [0, n)
// before it is used: as unsigned numbers, so that a negative index fails the
// same test. Another thread may change the indices while this runs, and a
// second read could give an index that was never tested.
//
// Signalling NaNs are detected inside the kernel itself, which returns
// HK_KERNEL_DECLINED to send the call to NumPy with no pre-pass over `x`.
// With `any_nan` (np.maximum and np.minimum on x86-64), a NaN of any kind
// sends the call to NumPy via check_ahead_nan.
//
// Returns false at the first index outside [0, n), whose call is NumPy's (it
// raises IndexError), when a kernel declines on a signalling NaN, or with
// `any_nan` when any NaN is read.
static bool runs_f64(reduce_f64_kernel reduce, const hk_any_f64 *x, uint64_t n, const hk_any_intp *indices, size_t m,
                     double *out, bool any_nan, uint64_t checked) {
    uint64_t start = (uint64_t)indices[0];
    if (start >= n) HK_DECLINE(false);
    for (size_t i = 0; i + 1 < m; i++) {
        const uint64_t end = (uint64_t)indices[i + 1];
        if (end >= n) HK_DECLINE(false);
        if (any_nan) {
            // One past the last element the run reads.
            const uint64_t last = end > start + 1 ? end : start + 1;
            if (last > checked && !check_ahead_nan(x, n, last, &checked)) HK_DECLINE(false);
        }
        if (end > start + 1) {
            if (reduce((const double *)(x + start), &out[i], (size_t)(end - start)) == HK_KERNEL_DECLINED) {
                HK_DECLINE(false);
            }
        } else {
            out[i] = x[start];
        }
        start = end;
    }
    if (any_nan && n > checked && !check_ahead_nan(x, n, n, &checked)) HK_DECLINE(false);
    if (n > start + 1) {
        if (reduce((const double *)(x + start), &out[m - 1], (size_t)(n - start)) == HK_KERNEL_DECLINED) {
            HK_DECLINE(false);
        }
    } else {
        out[m - 1] = x[start];
    }
    return true;
}

// A reduceat kernel on float32, as reduce_f64_kernel.
typedef size_t (*reduce_f32_kernel)(const float *x, float *result, size_t n);

static bool runs_f32(reduce_f32_kernel reduce, const hk_any_f32 *x, uint64_t n, const hk_any_intp *indices, size_t m,
                     float *out) {
    uint64_t start = (uint64_t)indices[0];
    if (start >= n) HK_DECLINE(false);
    for (size_t i = 0; i + 1 < m; i++) {
        const uint64_t end = (uint64_t)indices[i + 1];
        if (end >= n) HK_DECLINE(false);
        if (end > start + 1) {
            if (reduce((const float *)(x + start), &out[i], (size_t)(end - start)) == HK_KERNEL_DECLINED) {
                HK_DECLINE(false);
            }
        } else {
            out[i] = x[start];
        }
        start = end;
    }
    if (n > start + 1) {
        if (reduce((const float *)(x + start), &out[m - 1], (size_t)(n - start)) == HK_KERNEL_DECLINED) {
            HK_DECLINE(false);
        }
    } else {
        out[m - 1] = x[start];
    }
    return true;
}

// True when any of the `n` doubles at `values` is a negative zero, the one
// pattern that is the sign bit alone. Compiled for the kernels' level for a
// 64-bit compare.
#if defined(__aarch64__)

// Elements per step of the ARM64 version: eight vectors of two.
#define NEGATIVE_ZERO_STEP 16

// ARM64: the same test with eight independent masks, a compare and an OR per
// two elements, where clang's loop narrows each compare first. The last step
// ends at n and overlaps the one before it; fewer than 16 elements are tested
// one at a time. About 0.078 ns per element, where the plain loop took 0.117
// (Apple M1 Pro, first-level cache).
static bool has_negative_zero(const hk_any_f64 *values, size_t n) {
    // The pattern of -0.0.
    const uint64_t negative_zero = 0x8000000000000000ULL;
    if (n < NEGATIVE_ZERO_STEP) {
        uint64_t seen = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t bits;
            memcpy(&bits, &values[i], sizeof bits);
            seen |= bits == negative_zero ? ~0ULL : 0;
        }
        return seen != 0;
    }
    const uint64x2_t pattern = vdupq_n_u64(negative_zero);
    uint64x2_t seen[NEGATIVE_ZERO_STEP / 2];
    for (size_t k = 0; k < NEGATIVE_ZERO_STEP / 2; k++) seen[k] = vdupq_n_u64(0);
    for (size_t i = 0;; i += NEGATIVE_ZERO_STEP) {
        if (i > n - NEGATIVE_ZERO_STEP) i = n - NEGATIVE_ZERO_STEP;
        for (size_t k = 0; k < NEGATIVE_ZERO_STEP / 2; k++) {
            const uint64x2_t bits = vreinterpretq_u64_f64(vld1q_f64(values + i + 2 * k));
            seen[k] = vorrq_u64(seen[k], vceqq_u64(bits, pattern));
        }
        if (i == n - NEGATIVE_ZERO_STEP) break;
    }
    uint64x2_t any = seen[0];
    for (size_t k = 1; k < NEGATIVE_ZERO_STEP / 2; k++) any = vorrq_u64(any, seen[k]);
    return (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0;
}

#else
static HK_TARGET_KERNEL_LEVEL bool has_negative_zero(const hk_any_f64 *values, size_t n) {
    // The pattern of -0.0.
    const uint64_t negative_zero = 0x8000000000000000ULL;
    // A 64-bit mask, as wide as an element: with a bool the compiler leaves
    // the loop scalar.
    uint64_t seen = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        seen |= bits == negative_zero ? ~0ULL : 0;
    }
    return seen != 0;
}
#endif

// True when the NaNs among the `n` doubles at `values` do not all have the
// same bit pattern. `set` gathers the bits set in some NaN and `clear` the
// bits clear in some NaN, and the NaNs all have one pattern exactly when no
// bit is in both.
static HK_TARGET_KERNEL_LEVEL bool nans_are_mixed(const hk_any_f64 *values, size_t n) {
    // Clears the sign bit.
    const uint64_t magnitude = 0x7fffffffffffffffULL;
    // The pattern of infinity, which the magnitude of every NaN is above.
    const int64_t infinity = 0x7ff0000000000000LL;
    uint64_t set = 0, clear = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        const uint64_t nan = (int64_t)(bits & magnitude) > infinity ? ~0ULL : 0;
        set |= bits & nan;
        clear |= ~bits & nan;
    }
    return (set & clear) != 0;
}

// The float32 versions of has_negative_zero and nans_are_mixed, written as
// the x86-64 versions of the float64 ones: one loop with no branch, masks as
// wide as an element. The pattern of -0.0 is the sign bit alone.
static HK_TARGET_KERNEL_LEVEL bool has_negative_zero_f32(const hk_any_f32 *values, size_t n) {
    // The pattern of -0.0.
    const uint32_t negative_zero = 0x80000000U;
    uint32_t seen = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        seen |= bits == negative_zero ? ~0U : 0;
    }
    return seen != 0;
}

static HK_TARGET_KERNEL_LEVEL bool nans_are_mixed_f32(const hk_any_f32 *values, size_t n) {
    // Clears the sign bit.
    const uint32_t magnitude = 0x7fffffffU;
    // The pattern of infinity, which the magnitude of every NaN is above.
    const int32_t infinity = 0x7f800000;
    uint32_t set = 0, clear = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        const uint32_t nan = (int32_t)(bits & magnitude) > infinity ? ~0U : 0;
        set |= bits & nan;
        clear |= ~bits & nan;
    }
    return (set & clear) != 0;
}

// True when the results of the runs of `x`, `out[0..m)`, hold one whose bits
// NumPy does not fix apart from the lane structure of its vector loop: a
// zero, when `x` holds a negative zero, or a NaN, when the NaNs of `x` are
// not all of one pattern. The same holds of all four ufuncs with a reduceat
// kernel: the maximum and the minimum, NaN ignored (fmax, fmin) or
// propagated (maximum, minimum). For a zero maximum with zeros of both signs
// present, or a run that is all NaN with different NaNs, NumPy's answer
// depends on which lane of its loop each element falls in, and NumPy picks
// its AVX2 or its AVX-512 loop when it runs, which have four and eight
// lanes, and its ARM64 loop a chain of fmaxnm. Everywhere else every correct
// maximum is the same number. The x86-64 kernel of np.fmax reproduces the
// AVX2 loop; the binding does not depend on it, and leaves such calls to
// NumPy. Each spec's domain is this condition, one run at a time, so the
// judge checks a kernel only where every loop agrees.
//
// The results are read first, which is short: one per run. `x` is read again
// only when a result is a zero or a NaN. The comparisons raise no flag for a
// quiet NaN, and `out` holds no other kind.
static bool runs_ambiguous_f64(const hk_any_f64 *x, size_t n, const double *out, size_t m) {
    bool zero = false, nan = false;
    for (size_t i = 0; i < m; i++) {
        zero |= out[i] == 0.0;
        nan |= out[i] != out[i];
    }
    return (zero && has_negative_zero(x, n)) || (nan && nans_are_mixed(x, n));
}

static bool runs_ambiguous_f32(const hk_any_f32 *x, size_t n, const float *out, size_t m) {
    bool zero = false, nan = false;
    for (size_t i = 0; i < m; i++) {
        zero |= out[i] == 0.0f;
        nan |= out[i] != out[i];
    }
    return (zero && has_negative_zero_f32(x, n)) || (nan && nans_are_mixed_f32(x, n));
}

// True when np.maximum.reduceat or np.minimum.reduceat, `kernel` being
// their kernel, is NumPy's for any NaN in the array. On x86-64, NumPy's
// np.maximum and np.minimum give a NaN of their own, 0x7ff8000000000000, for
// a run with a NaN among the elements their vector loop reads, and the first
// NaN's bits for one among the leftovers after it: with NumPy 2.5.5's AVX2
// loop, x[0] and the next 4 * ((n - 1) // 4) elements are read by the vector
// loop, and its AVX-512 loop has eight lanes (docs/nan-patterns-design.md,
// "Results on x86-64"). The kernels return the first NaN's bits, as the ARM64
// build of NumPy does, and the specs of the two kernels hold only the default
// NaN on x86-64. A NaN in the array sends the call to NumPy as soon as it is
// read (runs_f64): sending it after the runs, at a NaN result, did the work
// twice, and with 5% NaN made the calls 0.32x to 0.90x of NumPy's speed
// (issue 470, Intel Core i5-14600KF).
static bool reduceat_declines_nan(hk_kernel kernel) {
#if defined(__x86_64__)
    return kernel == HK_MAXIMUM_REDUCE_F64 || kernel == HK_MINIMUM_REDUCE_F64;
#else
    (void)kernel;
    return false;
#endif
}

// `ufunc` is one of np.fmax, np.fmin, np.maximum and np.minimum: the kernel
// for its reduceat of `array`, or HK_KERNEL_COUNT when there is none. float64
// has a kernel for each; float32 for np.fmax and np.fmin.
static hk_kernel reduceat_kernel(PyObject *ufunc, PyObject *array) {
    if (hk_is_flat_1d(array, NPY_DOUBLE)) {
        if (ufunc == fmax_ufunc) return HK_FMAX_REDUCE_F64;
        if (ufunc == fmin_ufunc) return HK_FMIN_REDUCE_F64;
        if (ufunc == maximum_ufunc) return HK_MAXIMUM_REDUCE_F64;
        return HK_MINIMUM_REDUCE_F64;
    }
    if (hk_is_flat_1d(array, NPY_FLOAT)) {
        if (ufunc == fmax_ufunc) return HK_FMAX_REDUCE_F32;
        if (ufunc == fmin_ufunc) return HK_FMIN_REDUCE_F32;
    }
    return HK_KERNEL_COUNT;
}

// Which calls are long-run calls that NumPy answers faster, by architecture
// (issue 176). The binding reads the whole array for signalling NaNs and the
// kernel reads it again, where NumPy's loop reads it once at about the
// kernel's speed: what the binding gains is NumPy's cost per run, so long
// runs of a large array lose.
#if !defined(__aarch64__)
// Measured on an Intel Core i5-14600KF (taskset -c 0, load average ~1.3) after
// hk_has_signalling_nan was removed (issue 273), for all six kernels: np.fmax
// and np.fmin on float64 and float32 (0% and 5% NaN) and np.maximum and
// np.minimum on float64 (0% NaN), runs of 64 to 16,384 in arrays of 4,096 to
// 1,048,576 elements. np.fmax and np.fmin are faster than NumPy at every run
// length up to 16,384 (1.05x to 18.8x). np.maximum and np.minimum, which still
// run check_ahead_nan on x86-64, are 1.18x or more faster at every run length
// up to REDUCEAT_ANY_RUN_MAX_N (16,384) elements, and above it 1.05x to 1.38x
// faster for runs averaging up to REDUCEAT_MAX_MEAN_RUN (512) elements,
// crossing below 1.0x at runs of 640 (0.93x to 0.94x at 1,048,576).
#define REDUCEAT_ANY_RUN_MAX_N 16384
#define REDUCEAT_MAX_MEAN_RUN 512
#endif

// True when ufunc.reduceat on `n` elements and `m` starts, m at least 1, is
// one NumPy answers faster. On ARM64 no call is: since hk_has_signalling_nan
// was removed (issue 273), every run length up to a single 16,777,216-element
// run is faster than or level with NumPy on an Apple M1 Pro (1.07x to 2.63x on
// runs of 64 to 1,024, 1.00x to 1.14x on runs of 4,096 to 16,777,216). On
// x86-64, above REDUCEAT_ANY_RUN_MAX_N elements, runs averaging more than
// REDUCEAT_MAX_MEAN_RUN elements (n // m as integers) stay with NumPy.
static bool reduceat_runs_too_long(npy_intp n, npy_intp m) {
#if defined(__aarch64__)
    (void)n;
    (void)m;
    return false;
#else
    return n > REDUCEAT_ANY_RUN_MAX_N && n / m > REDUCEAT_MAX_MEAN_RUN;
#endif
}

// The function of a float64 reduceat kernel.
static reduce_f64_kernel reduce_f64_of(hk_kernel kernel) {
    switch (kernel) {
    case HK_FMIN_REDUCE_F64: return fmin_reduce_f64;
    case HK_MAXIMUM_REDUCE_F64: return maximum_reduce_f64;
    case HK_MINIMUM_REDUCE_F64: return minimum_reduce_f64;
    default: return fmax_reduce_f64;
    }
}

// ufunc.reduceat(x, indices), `ufunc` one of np.fmax, np.fmin, np.maximum and
// np.minimum, on a one-dimensional contiguous array with at least one
// element that has a kernel (reduceat_kernel: float64 for all four, float32
// for np.fmax and np.fmin), `indices` a one-dimensional contiguous array of
// np.intp (int64) with at least one element, `axis` the first, and `dtype`
// and `out` absent or None. The parameters are NumPy's, which takes all five
// by position or by keyword. Indices of another type, and lists, are NumPy's
// to convert. The result is a new array of the input's type with one element
// per index. A call of long runs on a large array is NumPy's before anything
// is read (reduceat_runs_too_long): NumPy answers it faster.
//
// Three guards, all of which send the whole call to NumPy: a signalling NaN
// in any run of two or more elements, declined by the kernel itself, and on
// x86-64 any NaN for np.maximum and np.minimum (reduceat_declines_nan); and,
// after the runs, a zero result when `x` holds a negative zero, and a NaN
// result when its NaNs are of more than one pattern (runs_ambiguous_f64,
// runs_ambiguous_f32). A kernel's vmaxpd sets the invalid-operation flag for
// every NaN operand, quiet ones included, and NumPy's own loop leaves no flag
// behind, so the flags are cleared after the runs and ambiguity test
// (hk_clear_float_flags), as after the clip kernels.
static HK_NOINLINE PyObject *try_reduceat(PyObject *ufunc, PyObject *const *args, Py_ssize_t nargs,
                                          PyObject *kwnames) {
    enum { ARRAY, INDICES, AXIS, DTYPE, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"array", "indices", "axis", "dtype", "out"};
    // The array is nearly always the first positional argument, and its type
    // decides most calls; it is tested before the arguments are matched.
    if (nargs >= 1 && reduceat_kernel(ufunc, args[0]) == HK_KERNEL_COUNT) HK_DECLINE(NULL);
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[ARRAY] == NULL || bound[INDICES] == NULL) HK_DECLINE(NULL);
    const hk_kernel kernel = reduceat_kernel(ufunc, bound[ARRAY]);
    if (kernel == HK_KERNEL_COUNT || hk_ftz_enabled() || !hk_is_flat_1d(bound[INDICES], NPY_INTP) ||
        !accumulate_axis_is_first(bound[AXIS]) || !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT])) {
        HK_DECLINE(NULL);
    }
    PyArrayObject *x = (PyArrayObject *)bound[ARRAY], *indices = (PyArrayObject *)bound[INDICES];
    const npy_intp n = PyArray_SIZE(x);
    npy_intp m = PyArray_SIZE(indices);
    if (n < 1 || m < 1) HK_DECLINE(NULL);
    if (reduceat_runs_too_long(n, m)) HK_DECLINE(NULL);
    // For np.maximum and np.minimum on x86-64, the first block is read for
    // NaNs before the result is allocated, so that data with a NaN early,
    // the usual kind, goes to NumPy for the cost of reading a few elements.
    const bool any_nan = reduceat_declines_nan(kernel);
    const uint64_t prechecked = any_nan ? (uint64_t)(n < REDUCEAT_CHECK_BLOCK ? n : REDUCEAT_CHECK_BLOCK) : 0;
    if (any_nan && has_nan_early(PyArray_DATA(x), (size_t)prechecked)) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(x, 1, &m, PyArray_TYPE(x));
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    const hk_any_intp *starts = PyArray_DATA(indices);
    void *out = PyArray_DATA((PyArrayObject *)result);
    // True when the kernel's results stand and the call is taken.
    bool taken = false;
    {
        HK_BEGIN_NOGIL(n)
        if (kernel == HK_FMAX_REDUCE_F32 || kernel == HK_FMIN_REDUCE_F32) {
            const hk_any_f32 *data = PyArray_DATA(x);
            const reduce_f32_kernel reduce = kernel == HK_FMAX_REDUCE_F32 ? fmax_reduce_f32 : fmin_reduce_f32;
            taken = runs_f32(reduce, data, (uint64_t)n, starts, (size_t)m, out);
            taken = taken && !runs_ambiguous_f32(data, (size_t)n, out, (size_t)m);
            hk_clear_float_flags();
        } else {
            const hk_any_f64 *data = PyArray_DATA(x);
            taken = runs_f64(reduce_f64_of(kernel), data, (uint64_t)n, starts, (size_t)m, out, any_nan, prechecked);
            taken = taken && !runs_ambiguous_f64(data, (size_t)n, out, (size_t)m);
            hk_clear_float_flags();
        }
        HK_END_NOGIL
    }
    if (!taken) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(kernel);
    return result;
}

// Every run of ufunc.reduceat(x, indices) by NumPy's own loop `loop` of the
// ufunc, `data` its data, into `out`, one element of `size` bytes per index:
// what NumPy's PyUFunc_Reduceat does for a one-dimensional aligned array and
// no `out` (NumPy 2.5.5, numpy/_core/src/umath/ufunc_object.c). For run i,
// ending at indices[i + 1] or at n for the last, the run's first element is
// copied into out[i], and when the run has two or more elements the loop is
// called once on the rest, with out[i] as its first input and its output,
// stepping by zero: the loop's reduction, NumPy's own arithmetic in NumPy's
// order. The indices are read and tested once each, as in runs_f64.
//
// Returns false at the first index outside [0, n), whose call is NumPy's (it
// raises IndexError).
static bool runs_by_loop(PyUFuncGenericFunction loop, void *data, const char *x, uint64_t n, npy_intp size,
                         const hk_any_intp *indices, size_t m, char *out) {
    // The steps of the loop's operands: the accumulator, the elements, the
    // accumulator again.
    npy_intp steps[3] = {0, size, 0};
    uint64_t start = (uint64_t)indices[0];
    if (start >= n) HK_DECLINE(false);
    for (size_t i = 0; i < m; i++) {
        const uint64_t end = i + 1 < m ? (uint64_t)indices[i + 1] : n;
        if (i + 1 < m && end >= n) HK_DECLINE(false);
        char *accumulator = out + (size_t)i * (size_t)size;
        const char *first = x + (size_t)start * (size_t)size;
        memcpy(accumulator, first, (size_t)size);
        if (end > start + 1) {
            char *operands[3] = {accumulator, (char *)(first + size), accumulator};
            npy_intp count = (npy_intp)(end - start - 1);
            loop(operands, &count, steps, data);
        }
        start = end;
    }
    return true;
}

// ufunc.reduceat(x, indices) for a ufunc whose loop for x's element type the
// binding has replaced with an in-place loop of its own (hook_loop.c,
// hk_replaced_loop): np.add.reduceat and the rest on float64. NumPy's
// reduceat calls the loop once per run, and through the binding's loop each
// call cost about 0.6 ns more, which made np.add.reduceat on float64 runs of
// 16 7% to 9% slower than without hotkernels from 4,096 elements (issue 471,
// Intel Core i5-14600KF). Here the runs are passed to NumPy's own loop
// directly (runs_by_loop), which gives NumPy's bits, and the call is not
// counted: no kernel serves it.
//
// The call is the one try_reduceat takes, on a one-dimensional contiguous
// array that is also aligned, as NumPy's own loops expect: `indices` a
// one-dimensional contiguous array of np.intp, `axis` the first, `dtype` and
// `out` absent or None. A call whose loop raised a floating-point exception
// NumPy reports (invalid operation, divide by zero, overflow, underflow) is
// NumPy's to make again, so that it warns or raises as np.errstate says. The
// flags are cleared before the runs, as NumPy clears them, and read with
// fetestexcept, which on x86-64 reads the x87 status too: a loop may call
// the C library, as np.remainder's calls fmod.
static HK_NOINLINE PyObject *try_reduceat_loop(PyObject *ufunc, PyObject *const *args, Py_ssize_t nargs,
                                               PyObject *kwnames) {
    enum { ARRAY, INDICES, AXIS, DTYPE, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"array", "indices", "axis", "dtype", "out"};
    PyUFuncGenericFunction loop = NULL;
    void *data = NULL;
    // The array is nearly always the first positional argument, and most
    // calls are decided by it before the arguments are matched.
    if (nargs >= 1 && (!hk_is_plain_array(args[0]) ||
                       !hk_replaced_loop(ufunc, PyArray_TYPE((PyArrayObject *)args[0]), &loop, &data))) {
        HK_DECLINE(NULL);
    }
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[ARRAY] == NULL || bound[INDICES] == NULL || !hk_is_plain_array(bound[ARRAY])) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)bound[ARRAY];
    const int type_num = PyArray_TYPE(x);
    if (!hk_replaced_loop(ufunc, type_num, &loop, &data)) HK_DECLINE(NULL);
    if (!hk_is_flat_1d(bound[ARRAY], type_num) || !PyArray_ISALIGNED(x) ||
        !hk_is_flat_1d(bound[INDICES], NPY_INTP) || !accumulate_axis_is_first(bound[AXIS]) ||
        !hk_is_absent(bound[DTYPE]) || !hk_is_absent(bound[OUT])) {
        HK_DECLINE(NULL);
    }
    PyArrayObject *indices = (PyArrayObject *)bound[INDICES];
    const npy_intp n = PyArray_SIZE(x);
    npy_intp m = PyArray_SIZE(indices);
    if (n < 1 || m < 1) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(x, 1, &m, type_num);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    bool taken = false;
    {
        HK_BEGIN_NOGIL(n)
        hk_clear_reported_float_flags();
        taken = runs_by_loop(loop, data, PyArray_DATA(x), (uint64_t)n, PyArray_ITEMSIZE(x),
                             PyArray_DATA(indices), (size_t)m, PyArray_DATA((PyArrayObject *)result));
        if (fetestexcept(HK_REPORTED_EXCEPTIONS) != 0) {
            feclearexcept(HK_REPORTED_EXCEPTIONS);
            taken = false;
        }
        HK_END_NOGIL
    }
    if (!taken) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    return result;
}

// Every ufunc's reduceat arrives here. np.fmax, np.fmin, np.maximum and
// np.minimum go to their kernels (try_reduceat), and a call to one of them
// that is not taken is counted. A ufunc whose loop the binding has replaced
// has its runs passed to NumPy's own loop (try_reduceat_loop), uncounted.
// Any other ufunc goes straight on, uncounted: no kernel serves it.
static PyObject *method_reduceat(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (self == fmax_ufunc || self == fmin_ufunc || self == maximum_ufunc || self == minimum_ufunc) {
        PyObject *result = try_reduceat(self, args, nargs, kwnames);
        if (result != NULL) return result;
        hk_pass(HK_OP_REDUCEAT);
    } else {
        PyObject *result = try_reduceat_loop(self, args, nargs, kwnames);
        if (result != NULL) return result;
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_REDUCEAT].original)(self, args, nargs, kwnames);
}

// --------------------------------------------------------------------- any

// m.any(axis=1) for a two-dimensional boolean array, by either spelling: the
// caller has tested that `mask` is a plain ndarray of bool with two
// dimensions (hk_is_bool_matrix) and that `axis` was 1 or -1 with no other
// argument. Shared with the function hook for np.any(m, axis=1).
//
// The result is a new one-dimensional boolean array of one element per row,
// as NumPy's is. The kernel needs C order and at least one column; with zero
// columns NumPy's answer is all False and the call is NumPy's. Zero rows are
// taken: the kernel writes nothing. The new array cannot overlap the mask,
// which the kernel requires. Every width is taken on both architectures: the
// kernel accepts any non-zero byte directly without a pre-check, and stops at
// each row's first True on long rows (on an Apple M1 Pro, widths of 320 to
// 32,768 at 32,768 to 16,777,216 elements are 1.5x to 12x faster than NumPy
// with 3% or 50% True and 1.03x to 3.6x with all False; on an Intel Core
// i5-14600KF rows of 1,000 are about 2x faster).
HK_NOINLINE PyObject *hk_try_any_rows(PyObject *mask) {
    PyArrayObject *m = (PyArrayObject *)mask;
    if (!PyArray_IS_C_CONTIGUOUS(m)) HK_DECLINE(NULL);
    npy_intp rows = PyArray_DIM(m, 0);
    const npy_intp cols = PyArray_DIM(m, 1);
    if (cols < 1) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(m, 1, &rows, NPY_BOOL);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    {
        HK_BEGIN_NOGIL(rows * cols)
        any_rows_bool(PyArray_DATA(m), PyArray_DATA((PyArrayObject *)result), (size_t)(rows * cols), (size_t)cols);
        HK_END_NOGIL
    }
    hk_take(HK_ANY_ROWS_BOOL);
    return result;
}

// m.any(axis=0) for a two-dimensional boolean array, by either spelling: the
// caller has tested that `mask` is a plain ndarray of bool with two
// dimensions (hk_is_bool_matrix) and that `axis` was 0 or -2 with no other
// argument. Shared with the function hook for np.any(m, axis=0).
//
// The result is a new one-dimensional boolean array of one element per
// column, as NumPy's is. The kernel needs C order and at least one column.
// A matrix with no rows is NumPy's as well: its answer is all False, which
// the kernel would give too, and nothing is gained by taking it. The new
// array cannot overlap the mask.
//
// The mask's bytes are not checked to be 0 or 1, unlike for axis=1. A result
// here is whether the column holds a byte that is not zero, on every path of
// the kernel and in its C, and that is what NumPy computes: its loop along
// axis 0 or's each row into the results and takes any non-zero byte as True.
// So the mask is read once.
HK_NOINLINE PyObject *hk_try_any_cols(PyObject *mask) {
    PyArrayObject *m = (PyArrayObject *)mask;
    if (!PyArray_IS_C_CONTIGUOUS(m)) HK_DECLINE(NULL);
    const npy_intp rows = PyArray_DIM(m, 0);
    npy_intp cols = PyArray_DIM(m, 1);
    if (rows < 1 || cols < 1) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(m, 1, &cols, NPY_BOOL);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    {
        HK_BEGIN_NOGIL(rows * cols)
        // n is a whole number of rows, so the kernel has no partial row to
        // skip. It writes exactly `cols` results.
        any_cols_bool(PyArray_DATA(m), PyArray_DATA((PyArrayObject *)result), (size_t)(rows * cols), (size_t)cols);
        HK_END_NOGIL
    }
    hk_take(HK_ANY_COLS_BOOL);
    return result;
}

// The work of method_any once the array is a boolean matrix: the arguments
// must be `axis` alone, by position or by keyword, the Python int 1 or -1
// for the rows, 0 or -2 for the columns. The method passes its arguments to
// NumPy's `_methods._any`, whose parameters are axis, dtype, out, keepdims
// and where; any of the others, even at its default, leaves the call to
// NumPy.
static HK_NOINLINE PyObject *try_any(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    const Py_ssize_t keywords = kwnames == NULL ? 0 : PyTuple_GET_SIZE(kwnames);
    if (nargs + keywords != 1) HK_DECLINE(NULL);
    if (keywords == 1 && !hk_text_is(PyTuple_GET_ITEM(kwnames, 0), "axis")) HK_DECLINE(NULL);
    // A keyword's value follows the positional arguments, so either way the
    // one argument is args[0].
    if (hk_is_last_axis(args[0])) return hk_try_any_rows(self);
    if (hk_is_first_axis(args[0])) return hk_try_any_cols(self);
    HK_DECLINE(NULL);
}

// m.any(axis=1) and m.any(axis=0). `m.any()` with no argument is one of the
// commonest NumPy calls there is and has no kernel: it goes on at the first
// test, uncounted.
// So does any call on an array that is not a plain boolean one of two
// dimensions. A call on such an array with arguments that is not taken is
// counted.
static PyObject *method_any(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if ((nargs != 0 || kwnames != NULL) && hk_is_bool_matrix(self)) {
        PyObject *result = try_any(self, args, nargs, kwnames);
        if (result != NULL) return result;
        hk_pass(HK_OP_ANY);
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_ANY].original)(self, args, nargs, kwnames);
}

// ------------------------------------------------------------------- round
//
// No kernel serves np.round: on the short arrays it is called on, nearly all
// of a call is NumPy's call path (about 1.1 us at 32 elements, for a loop of
// a few nanoseconds), so the method hook, and the function hooks of np.round
// and np.around, run a loop of the binding's own, up to ROUND_F64_MAX_N
// elements. Above it NumPy's three passes in vector code are the better
// choice, and the call goes on to NumPy.
//
// NumPy's PyArray_Round computes, for a float array and decimals d >= 1,
// rint(x * 10^d) / 10^d in three ufunc calls: np.multiply, np.rint and
// np.true_divide, each correctly rounded in the current rounding mode. For
// d = 0 it is np.rint alone. The loop does the same operations in the same
// order on each element, so the result is the same bits, the sign of a zero
// included: -0.004 rounded to two decimals is -0.0 in both. 10^d is a double
// that holds the power exactly for every d taken, as NumPy's is.
//
// NumPy reports the flags those operations raise: overflow in the multiply,
// and invalid for a signalling NaN. (Underflow cannot arise: a subnormal
// number times a power of ten is exact while it stays subnormal, and a whole
// number divided by one is not tiny.) So the flags are cleared before the
// loop and read after it; if one NumPy reports is set, the result is dropped
// and NumPy computes the call and warns or raises as np.errstate says. The
// flags are left clear either way, as NumPy's own loops leave them.

// Most elements of a float64 array the binding's loop rounds: the largest
// power of two up to 4,096 at which the hooked call was at least 1.5x faster
// than NumPy's. Measured from Python on the Intel Core i5-14600KF,
// `np.round(x, 2)` was 7.4x faster at 16 elements and 2.2x at 4,096, and
// `np.round(x)` 3.5x and 1.7x; at 8,192 `np.round(x)` was 1.1x, NumPy's rint
// alone being as fast as the loop there.
#define ROUND_F64_MAX_N 4096

// The powers of ten np.round multiplies by, for 0 to 15 decimals: every one
// is a double that holds it exactly. Negative decimals divide first and are
// NumPy's.
static const double ROUND_POWERS[] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
};
#define ROUND_MAX_DECIMALS ((long)(sizeof ROUND_POWERS / sizeof ROUND_POWERS[0]) - 1)

// Read np.round's `decimals`: absent is 0, and a Python int from 0 to
// ROUND_MAX_DECIMALS is itself. Returns false for anything else: a negative
// or larger int, a bool, a NumPy integer or a float, which NumPy converts,
// rejects or treats by rules of its own.
static bool round_decimals(PyObject *decimals, long *value) {
    if (decimals == NULL) {
        *value = 0;
        return true;
    }
    if (!PyLong_CheckExact(decimals)) HK_DECLINE(false);
    int overflow = 0;
    *value = PyLong_AsLongAndOverflow(decimals, &overflow);
    return overflow == 0 && *value >= 0 && *value <= ROUND_MAX_DECIMALS;
}

// out[i] = rint(x[i] * scale) / scale for the `n` elements at `x`, and
// rint(x[i]) when `scale` is 1, which is what multiplying and dividing by 1
// would give. Compiled for the kernels' level, where rint is one vroundpd
// per four elements; for any x86-64 it is a call into the C library per
// element, since SSE2 has no rounding instruction.
static HK_TARGET_KERNEL_LEVEL void round_loop(const hk_any_f64 *restrict x, double *restrict out, size_t n,
                                              double scale) {
    if (scale == 1.0) {
        for (size_t i = 0; i < n; i++) out[i] = rint(x[i]);
    } else {
        for (size_t i = 0; i < n; i++) out[i] = rint(x[i] * scale) / scale;
    }
}

// Round the `n` elements at `x` into `out` to `places` decimals with
// round_loop, between clearing the floating-point flags and reading them.
// Returns false if a flag NumPy reports was raised: `out` is then not to be
// used. The flags are left clear either way.
static bool round_values(const hk_any_f64 *x, double *out, size_t n, long places) {
    hk_clear_float_flags();
    round_loop(x, out, n, ROUND_POWERS[places]);
    const bool raised = hk_float_flags_reported();
    hk_clear_float_flags();
    return !raised;
}

HK_NOINLINE PyObject *hk_try_round_number(double value, PyObject *decimals) {
    long places;
    if (!round_decimals(decimals, &places)) HK_DECLINE(NULL);
    double rounded;
    if (!round_values(&value, &rounded, 1, places)) HK_DECLINE(NULL);
    PyObject *result = hk_scalar(NPY_DOUBLE, &rounded);
    if (result != NULL) hk_take(HK_ROUND_F64);
    return result;
}

HK_NOINLINE PyObject *hk_try_round(PyObject *array, PyObject *decimals) {
    PyArrayObject *x = (PyArrayObject *)array;
    // NumPy rounds a zero-dimensional array to an np.float64, not to an
    // array. Its data need not be aligned: memcpy, not a load through a
    // double pointer.
    if (PyArray_NDIM(x) == 0) {
        double value;
        memcpy(&value, PyArray_DATA(x), sizeof value);
        return hk_try_round_number(value, decimals);
    }
    const npy_intp n = PyArray_SIZE(x);
    long places;
    // NumPy returns an empty array without computing anything.
    if (n < 1 || n > ROUND_F64_MAX_N || !round_decimals(decimals, &places)) HK_DECLINE(NULL);
    PyObject *result = method_new_like_dtype(x, PyArray_NDIM(x), PyArray_DIMS(x), NPY_DOUBLE);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    if (!round_values(PyArray_DATA(x), PyArray_DATA((PyArrayObject *)result), (size_t)n, places)) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(HK_ROUND_F64);
    return result;
}

// The work of method_round once the array is contiguous float64: the
// arguments are NumPy's, `decimals` and `out`, by position or by keyword, and
// `out` must be absent or None. Returns NULL with no exception set for a call
// that is NumPy's, including one NumPy would reject.
static HK_NOINLINE PyObject *try_round(PyObject *self, PyObject *args, PyObject *kwargs) {
    enum { DECIMALS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"decimals", "out"};
    const Py_ssize_t positional = PyTuple_GET_SIZE(args);
    if (positional > PARAMETERS) HK_DECLINE(NULL);
    PyObject *bound[PARAMETERS] = {NULL, NULL};
    for (Py_ssize_t i = 0; i < positional; i++) bound[i] = PyTuple_GET_ITEM(args, i);
    if (kwargs != NULL) {
        PyObject *key, *value;
        Py_ssize_t position = 0;
        while (PyDict_Next(kwargs, &position, &key, &value)) {
            Py_ssize_t i = 0;
            while (i < PARAMETERS && !(PyUnicode_CheckExact(key) && hk_text_is(key, names[i]))) i++;
            if (i == PARAMETERS || bound[i] != NULL) HK_DECLINE(NULL);
            bound[i] = value;
        }
    }
    if (!hk_is_absent(bound[OUT])) HK_DECLINE(NULL);
    return hk_try_round(self, bound[DECIMALS]);
}

// The work of method_round_fast once the array is contiguous float64.
static HK_NOINLINE PyObject *try_round_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                            PyObject *kwnames) {
    enum { DECIMALS, OUT, PARAMETERS };
    static const char *const names[PARAMETERS] = {"decimals", "out"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (!hk_is_absent(bound[OUT])) HK_DECLINE(NULL);
    return hk_try_round(self, bound[DECIMALS]);
}

// x.round(decimals) on a contiguous float64 array, zero-dimensional included.
// np.round(x, decimals) and np.around call the method as
// x.round(decimals=d, out=o) when their own hooks pass a call on, and NumPy
// converts a list or a scalar to an array and calls its method (an
// np.float64's own round method does, so `s.round(1)` arrives here as a
// zero-dimensional array); all of them that are not taken are counted here,
// once.
// Called with a tuple and a dictionary (METH_VARARGS | METH_KEYWORDS, NumPy <= 2.5).
static PyObject *method_round(PyObject *self, PyObject *args, PyObject *kwargs) {
    if (hk_is_flat_or_0d(self, NPY_DOUBLE)) {
        PyObject *result = try_round(self, args, kwargs);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_ROUND);
    return ((PyCFunctionWithKeywords)(void (*)(void))methods[M_ROUND].original)(self, args, kwargs);
}

// Called with an argument array and keyword names (METH_FASTCALL | METH_KEYWORDS, NumPy 2.6+).
static PyObject *method_round_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_flat_or_0d(self, NPY_DOUBLE)) {
        PyObject *result = try_round_fast(self, args, nargs, kwnames);
        if (result != NULL) return result;
    }
    hk_pass(HK_OP_ROUND);
    return ((hk_fast_keywords)(void (*)(void))methods[M_ROUND].original)(self, args, nargs, kwnames);
}

// ------------------------------------------------------------------ argsort

// Below this many elements a stable argsort is left to NumPy. Its timsort
// sorts short arrays by insertion. From Python on the Apple M1 Pro, each call
// on another array of the same kind, the kernel was level with it at 96
// elements (0.97x to 1.03x by element type), 1.16x to 1.28x faster at 128 and
// 1.9x to 2.0x at 256; at 64 it took up to 1.25 times as long. On one array
// sorted over and over, where the branch predictor learns that array's
// timsort, it had looked level only at 128 to 160, and the limit was 256
// (docs/pool-timing-design.md). x86-64 was not measured and keeps 256.
#if defined(__aarch64__)
#define ARGSORT_MIN_N 128
#else
#define ARGSORT_MIN_N 256
#endif

// Below this many elements an argsort of the default kind is left to NumPy.
// From Python on the Apple M1 Pro, each call on another array of the same
// kind, the kernel with its tests for ties was level with NumPy's quicksort
// at 96 elements (0.96x to 0.98x), 1.16x faster at 128 and 1.7x at 256, and
// took up to 1.2 times as long at 64. On one array sorted over and over NumPy
// looks much faster below a few thousand elements: the branch predictor
// learns that array's quicksort. See docs/argsort-default-design.md. On
// x86-64 the default kind is never taken (argsort_default_taken), and the
// bound there is the 256 it had before.
#if defined(__aarch64__)
#define ARGSORT_DEFAULT_MIN_N 128
#else
#define ARGSORT_DEFAULT_MIN_N 256
#endif

// From this many elements an argsort of the default kind takes an array
// nearly in order whose stray elements belong far from where they are
// (hk_stable_look_spread): NumPy's quicksort is slow there. From Python on the
// Apple M1 Pro, each call on another array of the same kind, the kernel was
// 1.36x to 2.58x faster than NumPy at 4,096 elements and 1.66x to 2.55x at a
// million, by element type and shape, but 0.83x to 0.88x on float64 at
// 1,024. Arrays nearly in order whose stray elements belong near where they
// are, or that have at most a few elements out of place, stay NumPy's at every
// size: its quicksort is quicker on them than the kernel. See
// docs/argsort-default-design.md. Times take it as int64 does, whose kernel
// they share. On x86-64 the default kind is never taken.
#if defined(__aarch64__)
#define ARGSORT_DEFAULT_SPREAD_MIN_N 4096
#else
#define ARGSORT_DEFAULT_SPREAD_MIN_N NPY_MAX_INTP
#endif

// Whether an argsort of the default kind on `n` elements is the kernels' to
// try. On x86-64 none is: NumPy hands it to x86-simd-sort, whose vector
// argsort is faster than the stable kernel on float64 at every size, and an
// array with a tie is sorted twice there, once by the kernel and once by
// NumPy, which nobody can rule out before sorting. From Python on an Intel
// Core i5-14600KF, each call on another array, NumPy against hotkernels:
// float64 0.49x at 256 elements, 0.87x at 4,096 and 0.80x at 1,048,576;
// int64 and uint64 without ties 0.63x at 256 and 1.1x to 4.0x from 1,024,
// but at 1,048,576 one late tie 0.58x and each value held twice 0.61x, and
// ten values, found by the sample, 0.90x at 256. See
// docs/argsort-default-design.md.
static bool argsort_default_taken(npy_intp n) {
#if defined(__aarch64__)
    return n >= ARGSORT_DEFAULT_MIN_N;
#else
    (void)n;
    return false;
#endif
}

// What the arguments of a one-dimensional argsort ask for.
typedef enum {
    // Anything the hook does not take: NumPy's.
    ARGSORT_OTHER,
    // A stable sort (hk_stable_kind).
    ARGSORT_STABLE,
    // The default kind (hk_default_kind).
    ARGSORT_DEFAULT,
} argsort_kind;

// The sort the arguments of an argsort call ask for along the only axis of a
// one-dimensional array, with `descending`, which NumPy 2.4 added, absent.
static HK_NOINLINE argsort_kind argsort_arguments(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { AXIS, KIND, ORDER, STABLE, DESCENDING, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "kind", "order", "stable", "descending"};
    // `stable` and `descending` are keyword-only.
    enum { POSITIONAL = 3 };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, POSITIONAL, bound)) HK_DECLINE(ARGSORT_OTHER);
    if (bound[DESCENDING] != NULL) HK_DECLINE(ARGSORT_OTHER);
    if (hk_stable_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE])) return ARGSORT_STABLE;
    if (hk_default_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE])) return ARGSORT_DEFAULT;
    HK_DECLINE(ARGSORT_OTHER);
}

// x.argsort(kind='stable') for a one-dimensional float64, int64, uint64,
// datetime64 or timedelta64 array: the argsort kernels (sort_stable.c), for
// the times the int64 one on keys that put NaT last (HK_KEYS_TIME).
// np.argsort(x, kind=...) calls the method, as do np.unique(x, return_index=True) and scikit-learn's
// ranking metrics.
//
// x.argsort() of the default kind, and kind='quicksort', which pandas
// passes, too, on ARM64 only (argsort_default_taken), when no two elements
// are equal: there is then one sorted
// order, and the stable sort's is it. Equal elements are found twice
// (hk_stable_sample_ties, hk_stable_sorted_ties): in a sample before the
// sort, which catches data of few values at the cost of a microsecond, and
// in the sorted order after it, where they lie side by side. Either sends
// the call to NumPy, the second after the sort's time is spent. See
// docs/argsort-default-design.md.
//
// The kernel sorts a copy, made here with the interpreter lock held, and
// sorts it with the lock released. The copy costs about a fiftieth of the
// sort. Because of the copy the array need not be contiguous: a view with a
// step, or a reversed one, is copied element by element. NumPy copies such
// an array before it sorts it too. scikit-learn's metrics sort
// `np.flip(scores)`, a reversed view, so this is the call that matters there.
// A contiguous array is looked at for order where it lies, before any memory
// is asked for; any other is copied first and the copy looked at.
//
// The kernel's output is scratch: three words per element, of which the first
// n are the result. It is a buffer of the binding's own, and the result is
// copied out of it.
static HK_NOINLINE PyObject *try_argsort(PyObject *self, hk_sort_keys keys, PyObject *const *args, Py_ssize_t nargs,
                                         PyObject *kwnames) {
    if ((keys == HK_KEYS_F64 || keys == HK_KEYS_F32) && hk_ftz_enabled()) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)self;
    npy_intp n = PyArray_SIZE(x);
    if (n < ARGSORT_MIN_N || !hk_stable_fits(n)) HK_DECLINE(NULL);
    const argsort_kind kind = argsort_arguments(args, nargs, kwnames);
    if (kind == ARGSORT_OTHER) HK_DECLINE(NULL);
    if (kind == ARGSORT_DEFAULT && !argsort_default_taken(n)) HK_DECLINE(NULL);
    const bool watch_ties = kind == ARGSORT_DEFAULT;
    const char *data = PyArray_BYTES(x);
    const npy_intp stride = PyArray_STRIDES(x)[0];
    const bool in_place = stride == (npy_intp)hk_sort_elem_size(keys) && PyArray_ISALIGNED(x);
    // The counter, by kind and keys; times are counted by their type, the
    // last column for timedelta64.
    static const hk_kernel kernels[2][HK_KEYS_TIME + 2] = {
        {HK_ARGSORT_F64, HK_ARGSORT_I64, HK_ARGSORT_U64,
         HK_ARGSORT_F32, HK_ARGSORT_I32, HK_ARGSORT_U32,
         HK_ARGSORT_DATETIME, HK_ARGSORT_TIMEDELTA},
        {HK_ARGSORT_DEFAULT_F64, HK_ARGSORT_DEFAULT_I64, HK_ARGSORT_DEFAULT_U64,
         HK_ARGSORT_DEFAULT_F32, HK_ARGSORT_DEFAULT_I32, HK_ARGSORT_DEFAULT_U32,
         HK_ARGSORT_DEFAULT_DATETIME, HK_ARGSORT_DEFAULT_TIMEDELTA},
    };
    const hk_kernel kernel = kernels[watch_ties][keys + (PyArray_TYPE(x) == NPY_TIMEDELTA)];

    uint64_t *memory = NULL;
    if (!in_place) {
        memory = hk_stable_memory(keys, n);
        if (memory == NULL) HK_DECLINE(NULL);
        hk_stable_copy(keys, memory, data, stride, n);
    }
    const void *keys_at = in_place ? (const void *)data : (const void *)memory;
    // A sample with two equal elements: the call is NumPy's before the sort,
    // and before the look at order, which on data of few values costs more
    // than the sample.
    bool spread = false;
    hk_stable_plan plan = watch_ties && hk_stable_sample_ties(keys, keys_at, n)
                              ? HK_STABLE_LEAVE
                              : hk_stable_look_spread(keys, keys_at, n, &spread);
    // Nearly in order: NumPy's timsort is quick on every such array, its
    // quicksort only on those whose stray elements belong near where they are.
    if (watch_ties && plan == HK_STABLE_LEAVE && spread && n >= ARGSORT_DEFAULT_SPREAD_MIN_N) plan = HK_STABLE_SORT;
    // In ascending order, the equal elements are neighbours where they lie.
    if (watch_ties && plan == HK_STABLE_ASCENDING && hk_stable_sorted_ties(keys, keys_at, NULL, n)) {
        plan = HK_STABLE_LEAVE;
    }
    PyObject *result = plan == HK_STABLE_LEAVE ? NULL : PyArray_SimpleNew(1, &n, NPY_INTP);
    if (result == NULL) {
        // Left to NumPy, or no memory for the result, which is NumPy's to report.
        PyErr_Clear();
        free(memory);
        HK_DECLINE(NULL);
    }
    npy_intp *indices = PyArray_DATA((PyArrayObject *)result);
    if (plan == HK_STABLE_ASCENDING) {
        for (npy_intp i = 0; i < n; i++) indices[i] = i;
    } else if (plan == HK_STABLE_DESCENDING) {
        // No two elements are equal, so the reversed order is the only sorted one.
        for (npy_intp i = 0; i < n; i++) indices[i] = n - 1 - i;
    } else {
        if (memory == NULL) {
            memory = hk_stable_memory(keys, n);
            if (memory == NULL) {
                Py_DECREF(result);
                HK_DECLINE(NULL);
            }
            hk_stable_copy(keys, memory, data, stride, n);
        }
        bool tied = false;
        HK_BEGIN_NOGIL(n)
        const int64_t *out = hk_stable_argsort(keys, memory, n);
        tied = watch_ties && hk_stable_sorted_ties(keys, memory, out, n);
        if (!tied) memcpy(indices, out, (size_t)n * sizeof(int64_t));
        HK_END_NOGIL
        if (tied) {
            // Two equal elements: their order is NumPy's quicksort's.
            free(memory);
            Py_DECREF(result);
            HK_DECLINE(NULL);
        }
    }
    free(memory);
    hk_take(kernel);
    return result;
}

// The sort a call of m.sort or m.argsort asks for along the last axis of a
// matrix, from the method's arguments: axis, kind and order by position or
// keyword, stable by keyword only. False for anything else, `descending`
// among it. See hk_sort_rows_kind.
static HK_NOINLINE bool sort_rows_arguments(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                                            NPY_SORTKIND *kind) {
    enum { AXIS, KIND, ORDER, STABLE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "kind", "order", "stable"};
    enum { POSITIONAL = 3 };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, POSITIONAL, bound)) HK_DECLINE(false);
    return hk_sort_rows_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE], kind);
}

// m.argsort(axis=1) on a matrix of a few columns, any kind but a NumPy
// spelling of it the hook does not know: hk_try_argsort_rows. np.argsort(m,
// axis=1) calls the method.
static HK_NOINLINE PyObject *try_argsort_rows(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                              PyObject *kwnames) {
    NPY_SORTKIND kind;
    if (!sort_rows_arguments(args, nargs, kwnames, &kind)) HK_DECLINE(NULL);
    return hk_try_argsort_rows(self, kind);
}

// The array's type is tested before the arguments are looked at. A call on
// an element type without a kernel goes on uncounted; one on a type that has
// a kernel and is not taken (a one-dimensional array of the default kind with
// two equal elements, a wide matrix, any matrix of times, a short or nearly
// sorted array) is counted. The short-row loops sort no times.
static PyObject *method_argsort(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        PyArrayObject *x = (PyArrayObject *)self;
        const hk_sort_keys keys = hk_argsort_keys_of(PyArray_TYPE(x));
        if (keys != HK_KEYS_NONE) {
            if (PyArray_NDIM(x) == 1 && PyArray_ISNOTSWAPPED(x)) {
                PyObject *result = try_argsort(self, keys, args, nargs, kwnames);
                if (result != NULL) return result;
            } else if (PyArray_NDIM(x) == 2 && (keys == HK_KEYS_F64 || keys == HK_KEYS_I64)) {
                PyObject *result = try_argsort_rows(self, args, nargs, kwnames);
                if (result != NULL) return result;
            }
            hk_pass(HK_OP_ARGSORT);
        }
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_ARGSORT].original)(self, args, nargs, kwnames);
}

// ---------------------------------------------------------------------- sort

// m.sort(axis=1) in place on a matrix of a few columns: hk_try_sort_rows_in_place.
// NumPy's np.sort copies its argument and calls this method on the copy, so
// it reaches here whenever the function hook does not take it.
static HK_NOINLINE PyObject *try_sort_rows(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
                                           PyObject *kwnames) {
    NPY_SORTKIND kind;
    if (!sort_rows_arguments(args, nargs, kwnames, &kind) || !hk_try_sort_rows_in_place(self, kind)) HK_DECLINE(NULL);
    Py_RETURN_NONE;
}

// x.sort(kind='stable') in place on a one-dimensional array: the argsort
// kernels, through hk_try_sort_stable_in_place (sort_stable.c). The
// parameters are axis, kind and order and, by keyword only, stable; anything
// else is NumPy's. np.sort(x, kind='stable') arrives here on NumPy's copy
// when the function hook does not take it, as does np.sort(m, axis=None,
// kind='stable'), which NumPy flattens into a copy first.
static HK_NOINLINE PyObject *try_sort_stable(PyObject *self, hk_sort_keys keys, PyObject *const *args,
                                             Py_ssize_t nargs, PyObject *kwnames) {
    enum { AXIS, KIND, ORDER, STABLE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"axis", "kind", "order", "stable"};
    // `stable` is keyword-only.
    enum { POSITIONAL = 3 };
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, POSITIONAL, bound)) HK_DECLINE(NULL);
    if (!hk_stable_kind(bound[AXIS], bound[KIND], bound[ORDER], bound[STABLE])) HK_DECLINE(NULL);
    if (!hk_try_sort_stable_in_place((PyArrayObject *)self, keys)) HK_DECLINE(NULL);
    Py_RETURN_NONE;
}

// A call on an array of another element type than float64 and the 64-bit
// integers goes on uncounted; one on such an array that is not taken (the
// default kind of a one-dimensional array, more than 16 columns, a layout or
// argument the loops and kernels do not take, an array nearly in order) is
// counted, once, here.
static PyObject *method_sort(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        PyArrayObject *x = (PyArrayObject *)self;
        const hk_sort_keys keys = hk_sort_keys_of(PyArray_TYPE(x));
        if (keys != HK_KEYS_NONE) {
            if (method_writeable_clean(x)) {
                if (PyArray_NDIM(x) == 1) {
                    // A short array, the common call of the default kind, is
                    // passed on before its arguments are read.
                    PyObject *result = PyArray_SIZE(x) >= HK_SORT_STABLE_MIN_N && PyArray_ISNOTSWAPPED(x)
                                           ? try_sort_stable(self, keys, args, nargs, kwnames)
                                           : NULL;
                    if (result != NULL) return result;
                } else if (PyArray_NDIM(x) == 2 && (keys == HK_KEYS_F64 || keys == HK_KEYS_I64)) {
                    PyObject *result = try_sort_rows(self, args, nargs, kwnames);
                    if (result != NULL) return result;
                }
            }
            hk_pass(HK_OP_SORT);
        }
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_SORT].original)(self, args, nargs, kwnames);
}

// -------------------------------------------------------------------- take

// a.take(indices, axis=None, out=None, mode='raise'). np.take(a, indices)
// calls this method with every argument by name, so both arrive here. The
// gather loop takes the call (see hk_try_take) when `axis` is absent or
// None, which reads the array flattened in C order, or names the first axis
// as a Python int (0, or -ndim), which takes whole rows; `out` is absent or
// None; and `mode` is absent or the string 'raise', under which NumPy wraps
// a negative index and raises for one out of range, as with a[idx]. 'wrap'
// and 'clip' are NumPy's, and so is None, which NumPy also reads as 'raise'.
static HK_NOINLINE PyObject *try_take(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { INDICES, AXIS, OUT, MODE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"indices", "axis", "out", "mode"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(NULL);
    if (bound[INDICES] == NULL || !hk_is_absent(bound[OUT])) HK_DECLINE(NULL);
    if (bound[MODE] != NULL && !(PyUnicode_CheckExact(bound[MODE]) && hk_text_is(bound[MODE], "raise"))) HK_DECLINE(NULL);
    PyObject *axis = bound[AXIS];
    if (hk_is_absent(axis)) return hk_try_take(self, bound[INDICES], true);
    if (!PyLong_CheckExact(axis)) HK_DECLINE(NULL);
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    const long dims = PyArray_NDIM((PyArrayObject *)self);
    if (overflow != 0 || (value != 0 && value != -dims)) HK_DECLINE(NULL);
    return hk_try_take(self, bound[INDICES], false);
}

// Every call on a plain array that is not taken is counted as left to NumPy.
static PyObject *method_take(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        PyObject *result = try_take(self, args, nargs, kwnames);
        if (result != NULL) return result;
        hk_pass(HK_OP_TAKE);
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_TAKE].original)(self, args, nargs, kwnames);
}

// --------------------------------------------------------------------- put

// The values np.put's `mode` may have for the loop to take the call: absent,
// or one of NumPy's three names. They differ only for a position out of
// range, and hk_try_scatter leaves any such call to NumPy.
static bool put_mode_is_plain(PyObject *mode) {
    if (mode == NULL) return true;
    if (!PyUnicode_CheckExact(mode)) HK_DECLINE(false);
    return hk_text_is(mode, "raise") || hk_text_is(mode, "wrap") || hk_text_is(mode, "clip");
}

// The work of method_put on a plain array: the arguments are NumPy's,
// `indices`, `values` and `mode`, by position or by keyword. Returns true
// when the scatter loop did the call, and false, with nothing written and no
// exception set, for a call that is NumPy's, including one NumPy would
// reject.
static HK_NOINLINE bool try_put(PyObject *self, PyObject *args, PyObject *kwargs) {
    enum { INDICES, VALUES, MODE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"indices", "values", "mode"};
    const Py_ssize_t positional = PyTuple_GET_SIZE(args);
    if (positional > PARAMETERS) HK_DECLINE(false);
    PyObject *bound[PARAMETERS] = {NULL, NULL, NULL};
    for (Py_ssize_t i = 0; i < positional; i++) bound[i] = PyTuple_GET_ITEM(args, i);
    if (kwargs != NULL) {
        PyObject *key, *value;
        Py_ssize_t position = 0;
        while (PyDict_Next(kwargs, &position, &key, &value)) {
            Py_ssize_t i = 0;
            while (i < PARAMETERS && !(PyUnicode_CheckExact(key) && hk_text_is(key, names[i]))) i++;
            if (i == PARAMETERS || bound[i] != NULL) HK_DECLINE(false);
            bound[i] = value;
        }
    }
    if (bound[INDICES] == NULL || bound[VALUES] == NULL || !put_mode_is_plain(bound[MODE])) HK_DECLINE(false);
    return hk_try_scatter(self, bound[INDICES], bound[VALUES], true);
}

// The work of method_put_fast on a plain array.
static HK_NOINLINE bool try_put_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    enum { INDICES, VALUES, MODE, PARAMETERS };
    static const char *const names[PARAMETERS] = {"indices", "values", "mode"};
    PyObject *bound[PARAMETERS];
    if (!hk_bind_arguments(args, nargs, kwnames, names, PARAMETERS, PARAMETERS, bound)) HK_DECLINE(false);
    if (bound[INDICES] == NULL || bound[VALUES] == NULL || !put_mode_is_plain(bound[MODE])) HK_DECLINE(false);
    return hk_try_scatter(self, bound[INDICES], bound[VALUES], true);
}

// a.put(indices, values, mode) on a plain array. np.put(a, ind, v, mode)
// calls the method, with `mode` as a keyword. NumPy reads the target, the
// positions and the values in C order whatever their shapes, so the loop
// takes C-ordered arrays of any number of dimensions here. A call on a plain
// array that is not taken is counted. NumPy's put returns None.
// Called with a tuple and a dictionary (METH_VARARGS | METH_KEYWORDS, NumPy <= 2.5).
static PyObject *method_put(PyObject *self, PyObject *args, PyObject *kwargs) {
    if (hk_is_plain_array(self)) {
        if (try_put(self, args, kwargs)) Py_RETURN_NONE;
        hk_pass(HK_OP_SCATTER);
    }
    return ((PyCFunctionWithKeywords)(void (*)(void))methods[M_PUT].original)(self, args, kwargs);
}

// Called with an argument array and keyword names (METH_FASTCALL | METH_KEYWORDS, NumPy 2.6+).
static PyObject *method_put_fast(PyObject *self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames) {
    if (hk_is_plain_array(self)) {
        if (try_put_fast(self, args, nargs, kwnames)) Py_RETURN_NONE;
        hk_pass(HK_OP_SCATTER);
    }
    return ((hk_fast_keywords)(void (*)(void))methods[M_PUT].original)(self, args, nargs, kwnames);
}

// ----------------------------------------------------------------- the hook

// Shorthand for one entry of `methods`: the method `name` of type `owner`,
// called in convention `flags`, served by `wrapper` after `prepare`.
#define HK_METHOD(name, owner, prepare, flags, wrapper) \
    {name, owner, prepare, flags, (PyCFunction)(void (*)(void))(wrapper), 0, NULL, NULL, NULL, NULL}

// Shorthand for a method that accepts an alternate calling convention across
// NumPy releases.
#define HK_METHOD_ALT(name, owner, prepare, flags, wrapper, alt_flags, alt_wrapper) \
    {name, owner, prepare, flags, (PyCFunction)(void (*)(void))(wrapper), alt_flags, \
     (PyCFunction)(void (*)(void))(alt_wrapper), NULL, NULL, NULL}

static hk_method methods[M_COUNT] = {
    [M_ASTYPE] = HK_METHOD("astype", OWNER_NDARRAY, astype_prepare, METH_FASTCALL | METH_KEYWORDS, method_astype),
    [M_SUM] = HK_METHOD("sum", OWNER_NDARRAY, prepare_method_no_value, METH_FASTCALL | METH_KEYWORDS, method_sum),
    [M_MEAN] = HK_METHOD("mean", OWNER_NDARRAY, prepare_method_no_value, METH_FASTCALL | METH_KEYWORDS, method_mean),
    [M_VAR] = HK_METHOD("var", OWNER_NDARRAY, prepare_method_no_value, METH_FASTCALL | METH_KEYWORDS, method_var),
    [M_STD] = HK_METHOD("std", OWNER_NDARRAY, prepare_method_no_value, METH_FASTCALL | METH_KEYWORDS, method_std),
    [M_NONZERO] = HK_METHOD_ALT("nonzero", OWNER_NDARRAY, NULL, METH_VARARGS, method_nonzero, METH_NOARGS,
                                method_nonzero_noargs),
    [M_CUMSUM] = HK_METHOD_ALT("cumsum", OWNER_NDARRAY, accumulate_prepare, METH_VARARGS | METH_KEYWORDS, method_cumsum,
                               METH_FASTCALL | METH_KEYWORDS, method_cumsum_fast),
    [M_SEARCHSORTED] = HK_METHOD("searchsorted", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS,
                                 method_searchsorted),
    [M_ARGMAX] = HK_METHOD("argmax", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_argmax),
    [M_ARGMIN] = HK_METHOD("argmin", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_argmin),
    [M_CLIP] = HK_METHOD("clip", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_clip),
    [M_ACCUMULATE] = HK_METHOD("accumulate", OWNER_UFUNC, accumulate_prepare, METH_FASTCALL | METH_KEYWORDS,
                               method_accumulate),
    [M_REDUCEAT] = HK_METHOD("reduceat", OWNER_UFUNC, accumulate_prepare, METH_FASTCALL | METH_KEYWORDS,
                             method_reduceat),
    [M_ANY] = HK_METHOD("any", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_any),
    [M_ROUND] = HK_METHOD_ALT("round", OWNER_NDARRAY, NULL, METH_VARARGS | METH_KEYWORDS, method_round,
                              METH_FASTCALL | METH_KEYWORDS, method_round_fast),
    [M_ARGSORT] = HK_METHOD("argsort", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_argsort),
    [M_SORT] = HK_METHOD("sort", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_sort),
    [M_TAKE] = HK_METHOD("take", OWNER_NDARRAY, NULL, METH_FASTCALL | METH_KEYWORDS, method_take),
    [M_PUT] = HK_METHOD_ALT("put", OWNER_NDARRAY, NULL, METH_VARARGS | METH_KEYWORDS, method_put,
                            METH_FASTCALL | METH_KEYWORDS, method_put_fast),
};

// The type object of `owner`, and its name for messages.
static PyTypeObject *owner_type(hk_owner owner) {
    return owner == OWNER_UFUNC ? &PyUFunc_Type : &PyArray_Type;
}

static const char *owner_name(hk_owner owner) {
    return owner == OWNER_UFUNC ? "ufunc" : "ndarray";
}

// Point the method at the binding. See hk_hook.apply.
static int method_apply(int index) {
    hk_method *method = &methods[index];
    if (method->prepare != NULL && method->prepare() != 0) return -1;
    const char *owner = owner_name(method->owner);
    PyObject *descriptor = PyObject_GetAttrString((PyObject *)owner_type(method->owner), method->name);
    if (descriptor == NULL) return -1;
    if (!Py_IS_TYPE(descriptor, &PyMethodDescr_Type)) {
        PyErr_Format(PyExc_TypeError, "%s.%s is not a built-in method", owner, method->name);
        Py_DECREF(descriptor);
        return -1;
    }
    // The table entry belongs to NumPy and outlives the descriptor object.
    PyMethodDef *definition = ((PyMethodDescrObject *)descriptor)->d_method;
    Py_DECREF(descriptor);
    PyCFunction chosen = NULL;
    if (definition->ml_flags == method->flags) {
        chosen = method->wrapper;
    } else if (method->alt_wrapper != NULL && definition->ml_flags == method->alt_flags) {
        chosen = method->alt_wrapper;
    } else {
        if (method->alt_wrapper != NULL) {
            PyErr_Format(PyExc_TypeError,
                         "%s.%s is called with convention %d, and the hook was written for %d or %d", owner,
                         method->name, definition->ml_flags, method->flags, method->alt_flags);
        } else {
            PyErr_Format(PyExc_TypeError, "%s.%s is called with convention %d, and the hook was written for %d", owner,
                         method->name, definition->ml_flags, method->flags);
        }
        return -1;
    }
    method->definition = definition;
    method->installed = chosen;
    method->original = definition->ml_meth;
    definition->ml_meth = chosen;
    return 0;
}

// Put NumPy's function back. See hk_hook.remove.
static int method_remove(int index) {
    PyMethodDef *definition = methods[index].definition;
    if (definition == NULL || definition->ml_meth != methods[index].installed) return 0;
    definition->ml_meth = methods[index].original;
    methods[index].definition = NULL;
    methods[index].installed = NULL;
    return 1;
}

hk_hook hk_method_hooks[] = {
    {"method.astype", method_apply, method_remove, M_ASTYPE, false},
    {"method.sum", method_apply, method_remove, M_SUM, false},
    {"method.mean", method_apply, method_remove, M_MEAN, false},
    {"method.var", method_apply, method_remove, M_VAR, false},
    {"method.std", method_apply, method_remove, M_STD, false},
    {"method.nonzero", method_apply, method_remove, M_NONZERO, false},
    {"method.cumsum", method_apply, method_remove, M_CUMSUM, false},
    {"method.searchsorted", method_apply, method_remove, M_SEARCHSORTED, false},
    {"method.argmax", method_apply, method_remove, M_ARGMAX, false},
    {"method.argmin", method_apply, method_remove, M_ARGMIN, false},
    {"method.clip", method_apply, method_remove, M_CLIP, false},
    {"ufunc.accumulate", method_apply, method_remove, M_ACCUMULATE, false},
    {"ufunc.reduceat", method_apply, method_remove, M_REDUCEAT, false},
    {"method.any", method_apply, method_remove, M_ANY, false},
    {"method.round", method_apply, method_remove, M_ROUND, false},
    {"method.argsort", method_apply, method_remove, M_ARGSORT, false},
    {"method.sort", method_apply, method_remove, M_SORT, false},
    {"method.take", method_apply, method_remove, M_TAKE, false},
    {"method.put", method_apply, method_remove, M_PUT, false},
    {NULL, NULL, NULL, 0, false},
};
