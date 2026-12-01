// Indexing hook: the two function pointers behind `a[i]` and `a[i] = v`.
//
// CPython runs `a[i]` by calling a pointer in the type of `a`
// (tp_as_mapping->mp_subscript), and `a[i] = v` by calling its neighbour
// (mp_ass_subscript). For ndarray both point into NumPy. They are the only
// way to reach `x[mask]` and `x[mask] = v`, which are neither functions nor
// methods.
//
// This hook sits on every index operation on every plain ndarray in the
// process, so the common case, an index that is not a boolean array, must
// leave after one comparison. Subclasses of ndarray defined in Python do not
// come through here: CPython gives them their own pointers.
#include "binding.h"

// NumPy's own functions, kept while the hooks are applied.
static binaryfunc original_get;
static objobjargproc original_set;

// True when `index` is a plain boolean ndarray. Tested first, on every index
// operation: for an integer or a slice it fails on the first comparison.
static inline bool is_mask(PyObject *index) {
    return hk_is_plain_array(index) && PyArray_TYPE((PyArrayObject *)index) == NPY_BOOL;
}

// The compress kernels on a buffer of the binding's own. See binding.h.
// The kernels move elements by their bits and never compute with one, so
// each serves every element type of its width: int64 elements go to the
// float64 kernel and int32 elements to the float32 one, counted as their
// calls; int8 and bool to compress_u8, uint16 to compress_i16.
// As with nonzero, the kernel's output is scratch, so it runs on a buffer of
// n elements and the selected elements are copied into an array of exactly
// their number. Shared with the function hooks for np.compress and
// np.extract.
HK_NOINLINE PyObject *hk_try_compress(PyObject *array, PyObject *selector) {
    hk_kernel kernel;
    int type_num;
    if (hk_is_flat(array, NPY_DOUBLE)) kernel = HK_COMPRESS_F64, type_num = NPY_DOUBLE;
    else if (hk_is_flat(array, NPY_FLOAT)) kernel = HK_COMPRESS_F32, type_num = NPY_FLOAT;
    else if (hk_is_flat(array, NPY_INT64)) kernel = HK_COMPRESS_F64, type_num = NPY_INT64;
    else if (hk_is_flat(array, NPY_INT32)) kernel = HK_COMPRESS_F32, type_num = NPY_INT32;
    else if (hk_is_flat(array, NPY_UINT8)) kernel = HK_COMPRESS_U8, type_num = NPY_UINT8;
    else if (hk_is_flat(array, NPY_INT8)) kernel = HK_COMPRESS_U8, type_num = NPY_INT8;
    else if (hk_is_flat(array, NPY_BOOL)) kernel = HK_COMPRESS_U8, type_num = NPY_BOOL;
    else if (hk_is_flat(array, NPY_INT16)) kernel = HK_COMPRESS_I16, type_num = NPY_INT16;
    else if (hk_is_flat(array, NPY_UINT16)) kernel = HK_COMPRESS_I16, type_num = NPY_UINT16;
    else return NULL;
    if (!hk_is_flat(selector, NPY_BOOL)) return NULL;
    PyArrayObject *x = (PyArrayObject *)array, *mask = (PyArrayObject *)selector;
    const npy_intp n = PyArray_SIZE(x);
    if (n != PyArray_SIZE(mask)) return NULL;

    const size_t element = (size_t)PyArray_ITEMSIZE(x);
    const size_t bytes = (size_t)n * element;
    double on_stack[HK_STACK_SCRATCH_BYTES / sizeof(double)];
    void *scratch = bytes <= sizeof on_stack ? (void *)on_stack : malloc(bytes);
    if (scratch == NULL) return NULL;

    npy_intp count = -1;
    {
        HK_BEGIN_NOGIL(n)
        if (hk_mask_is_clean(PyArray_DATA(mask), (size_t)n)) {
            const bool *selected = PyArray_DATA(mask);
            switch (kernel) {
            case HK_COMPRESS_F64: count = (npy_intp)compress_f64(PyArray_DATA(x), selected, scratch, (size_t)n); break;
            case HK_COMPRESS_F32: count = (npy_intp)compress_f32(PyArray_DATA(x), selected, scratch, (size_t)n); break;
            case HK_COMPRESS_I16: count = (npy_intp)compress_i16(PyArray_DATA(x), selected, scratch, (size_t)n); break;
            default: count = (npy_intp)compress_u8(PyArray_DATA(x), selected, scratch, (size_t)n); break;
            }
        }
        HK_END_NOGIL
    }
    PyObject *result = count >= 0 ? PyArray_SimpleNew(1, &count, type_num) : NULL;
    if (result != NULL) memcpy(PyArray_DATA((PyArrayObject *)result), scratch, (size_t)count * element);
    if (scratch != (void *)on_stack) free(scratch);
    if (result == NULL) {
        PyErr_Clear();
        return NULL;
    }
    hk_take(kernel);
    return result;
}

// x[mask] for a boolean mask of the shape of `x`, of any number of
// dimensions: NumPy then reads both in C order and returns the selected
// elements as one dimension, which is what the kernel does with two
// contiguous buffers. A mask of fewer dimensions selects rows, and one of
// another shape is an error or a different selection; both are NumPy's.
static inline PyObject *try_compress(PyObject *self, PyObject *index) {
    if (!hk_same_shape((PyArrayObject *)self, (PyArrayObject *)index)) return NULL;
    return hk_try_compress(self, index);
}

// `a[mask]` with a boolean array as the index: take the kernel if the call
// meets its conditions, and count it and pass it on if not.
static HK_NOINLINE PyObject *get_by_mask(PyObject *self, PyObject *index) {
    if (hk_is_plain_array(self)) {
        PyObject *result = try_compress(self, index);
        if (result != NULL) return result;
        hk_pass(HK_OP_COMPRESS);
    }
    return original_get(self, index);
}

// The hooked `a[i]`. Anything but a boolean array index leaves at once.
static PyObject *index_get(PyObject *self, PyObject *index) {
    if (is_mask(index)) return get_by_mask(self, index);
    return original_get(self, index);
}

// The maskfill kernels. See binding.h. Shared with the function hooks for
// np.putmask and np.copyto.
//
// maskfill_f64 rewrites elements the mask does not select with their own
// bits. The interpreter lock stays held throughout, so no other Python thread
// can write one of them in between and have its write undone. maskfill_f32
// does not rewrite them on either architecture; it keeps the lock as well, so
// that the four element types behave alike.
//
// The kernels move bits and never compute with them, so int64 goes to the
// float64 kernel and int32 to the float32 one, each with the value's bits.
HK_NOINLINE bool hk_try_maskfill(PyObject *array, PyObject *selector, PyObject *value) {
    // The value's bits, as the kernel for x's type takes them.
    union {
        double f64;
        int64_t i64;
        float f32;
        int32_t i32;
    } fill;
    hk_kernel kernel;
    size_t element;
    if (hk_is_flat(array, NPY_DOUBLE)) {
        if (!hk_as_double(value, &fill.f64)) return false;
        kernel = HK_MASKFILL_F64, element = sizeof(double);
    } else if (hk_is_flat(array, NPY_FLOAT)) {
        if (!hk_as_float32(value, &fill.f32)) return false;
        kernel = HK_MASKFILL_F32, element = sizeof(float);
    } else if (hk_is_flat(array, NPY_INT64)) {
        if (!hk_as_int64(value, &fill.i64)) return false;
        kernel = HK_MASKFILL_F64, element = sizeof(int64_t);
    } else if (hk_is_flat(array, NPY_INT32)) {
        if (!hk_as_int32(value, &fill.i32)) return false;
        kernel = HK_MASKFILL_F32, element = sizeof(int32_t);
    } else {
        return false;
    }
    if (!hk_is_flat(selector, NPY_BOOL)) return false;
    PyArrayObject *x = (PyArrayObject *)array, *mask = (PyArrayObject *)selector;
    const npy_intp n = PyArray_SIZE(x);
    if (n != PyArray_SIZE(mask) || !PyArray_ISWRITEABLE(x)) return false;
    // A boolean view of x's own memory would be read while it is written.
    if (!hk_disjoint(PyArray_DATA(x), (size_t)n * element, PyArray_DATA(mask), (size_t)n)) return false;
    if (!hk_mask_is_clean(PyArray_DATA(mask), (size_t)n)) return false;
    if (kernel == HK_MASKFILL_F64) maskfill_f64(PyArray_DATA(x), PyArray_DATA(mask), (size_t)n, fill.f64);
    else maskfill_f32(PyArray_DATA(x), PyArray_DATA(mask), (size_t)n, fill.f32);
    hk_take(kernel);
    return true;
}

// x[mask] = v for a boolean mask of the shape of `x`, of any number of
// dimensions. As for x[mask] above, any other mask is NumPy's.
static inline bool try_maskfill(PyObject *self, PyObject *index, PyObject *value) {
    if (!hk_same_shape((PyArrayObject *)self, (PyArrayObject *)index)) return false;
    return hk_try_maskfill(self, index, value);
}

// `a[mask] = v` with a boolean array as the index: take the kernel if the
// call meets its conditions, and count it and pass it on if not.
static HK_NOINLINE int set_by_mask(PyObject *self, PyObject *index, PyObject *value) {
    if (hk_is_plain_array(self)) {
        if (try_maskfill(self, index, value)) return 0;
        hk_pass(HK_OP_MASKFILL);
    }
    return original_set(self, index, value);
}

// ----------------------------------------------------------------- scatter
//
// `out[idx] = v` and np.put go through NumPy's general indexing machinery,
// which costs about three copies of the same bytes for an index in order.
// No kernel from `kernels/` serves them: the loops below are plain C, two
// passes over the index. The first reads every position and finds whether
// all are in range, the second writes. Writing nothing before the whole index
// is known to be good leaves a call with a negative position (which NumPy
// wraps) or one out of range (which NumPy refuses, writing nothing for
// `out[idx] = v`) to NumPy as it came. Measured on the Apple M1 Pro at
// 1,048,576 float64 elements, the first pass costs 0.13 ms, two thirds of a
// copy of the target, which is what writing into a copy and copying it back
// would cost at least. See docs/kernel-findings.md, "Scattering by an
// integer index".

// Positions scatter_in_range tests between two looks at its answer: 2 KB of
// index.
#define SCATTER_CHECK_BLOCK 256

// True when every one of the `m` positions at `index` is from 0 to n - 1.
// A negative position is a huge number as unsigned, so one comparison
// covers both ends. Within a block there is no early exit, so that the OR of
// the comparisons is a loop the compiler turns into vector code; after each
// block it stops at the first that holds a position out of range, so that a
// call left to NumPy for its first positions costs it next to nothing.
static bool scatter_in_range(const npy_intp *index, size_t m, size_t n) {
    for (size_t start = 0; start < m; start += SCATTER_CHECK_BLOCK) {
        const size_t stop = m - start < SCATTER_CHECK_BLOCK ? m : start + SCATTER_CHECK_BLOCK;
        uint64_t outside = 0;
        for (size_t i = start; i < stop; i++) outside |= (uint64_t)index[i] >= (uint64_t)n;
        if (outside != 0) return false;
    }
    return true;
}

// The write passes, in the index's order, so that of repeated positions the
// last write stays. Each returns how many positions it wrote. The test of
// every position against `n` is made again here: the lock is released around
// them, and another Python thread may change the index after
// scatter_in_range read it. The loop then stops at the first position out of
// range, having written the ones before it, and the call goes to NumPy, which
// writes again from the index as it then is. Without such a thread it never
// stops early, and it costs at most a tenth more than a loop without the test
// (Apple M1 Pro).
static size_t scatter_8(uint64_t *restrict out, size_t n, const npy_intp *restrict index,
                        const uint64_t *restrict values, size_t m) {
    size_t i = 0;
    for (; i < m; i++) {
        const uint64_t position = (uint64_t)index[i];
        if (position >= n) break;
        out[position] = values[i];
    }
    return i;
}

static size_t scatter_4(uint32_t *restrict out, size_t n, const npy_intp *restrict index,
                        const uint32_t *restrict values, size_t m) {
    size_t i = 0;
    for (; i < m; i++) {
        const uint64_t position = (uint64_t)index[i];
        if (position >= n) break;
        out[position] = values[i];
    }
    return i;
}

// As scatter_8 and scatter_4, writing one value at every position.
static size_t fill_8(uint64_t *restrict out, size_t n, const npy_intp *restrict index, uint64_t value, size_t m) {
    size_t i = 0;
    for (; i < m; i++) {
        const uint64_t position = (uint64_t)index[i];
        if (position >= n) break;
        out[position] = value;
    }
    return i;
}

static size_t fill_4(uint32_t *restrict out, size_t n, const npy_intp *restrict index, uint32_t value, size_t m) {
    size_t i = 0;
    for (; i < m; i++) {
        const uint64_t position = (uint64_t)index[i];
        if (position >= n) break;
        out[position] = value;
    }
    return i;
}

// The width in bytes of an element of NumPy type `type_num` that the scatter
// loops move, or 0 for a type they do not take. They copy bits, so every
// type of one width goes to the same loop. NPY_INT64 and NPY_UINT64 are the
// types np.int64 and np.uint64 have; np.longlong and np.ulonglong, of the
// same width, have other numbers and are NumPy's.
static size_t scatter_width(int type_num) {
    switch (type_num) {
    case NPY_DOUBLE: case NPY_INT64: case NPY_UINT64: return sizeof(uint64_t);
    case NPY_FLOAT: case NPY_INT32: case NPY_UINT32: return sizeof(uint32_t);
    default: return 0;
    }
}

// True when `obj` is a plain ndarray of type `type_num` the scatter loops can
// read or write as a flat run: native byte order, C-ordered, aligned, and
// one-dimensional unless `flat`. Alignment is required so that the loops can
// be plain C over elements of their own type.
static bool scatter_layout(PyObject *obj, int type_num, bool flat) {
    if (!hk_is_flat(obj, type_num)) return false;
    PyArrayObject *a = (PyArrayObject *)obj;
    return (flat || PyArray_NDIM(a) == 1) && PyArray_ISALIGNED(a);
}

// The bits a scalar `value` is stored as in an array of type `type_num`, for
// the scalars hk_try_maskfill takes and by the same conversions. Returns
// false, with no exception set, for any other: those are NumPy's, as are all
// scalars for the unsigned types.
static bool scatter_scalar(int type_num, PyObject *value, uint64_t *bits8, uint32_t *bits4) {
    switch (type_num) {
    case NPY_DOUBLE: {
        double v;
        if (!hk_as_double(value, &v)) return false;
        memcpy(bits8, &v, sizeof *bits8);
        return true;
    }
    case NPY_INT64: {
        int64_t v;
        if (!hk_as_int64(value, &v)) return false;
        memcpy(bits8, &v, sizeof *bits8);
        return true;
    }
    case NPY_FLOAT: {
        float v;
        if (!hk_as_float32(value, &v)) return false;
        memcpy(bits4, &v, sizeof *bits4);
        return true;
    }
    case NPY_INT32: {
        int32_t v;
        if (!hk_as_int32(value, &v)) return false;
        memcpy(bits4, &v, sizeof *bits4);
        return true;
    }
    default: return false;
    }
}

// See binding.h. The interpreter lock is released for HK_NOGIL_MIN_N
// positions or more, as NumPy releases it around its own loop; see the
// write passes above for what that requires of them.
HK_NOINLINE bool hk_try_scatter(PyObject *target, PyObject *index, PyObject *value, bool flat) {
    if (!hk_is_plain_array(target) || !scatter_layout(index, NPY_INTP, flat)) return false;
    PyArrayObject *out = (PyArrayObject *)target, *positions = (PyArrayObject *)index;
    const int type_num = PyArray_TYPE(out);
    const size_t width = scatter_width(type_num);
    if (width == 0 || !scatter_layout(target, type_num, flat) || !PyArray_ISWRITEABLE(out)) return false;
    const size_t n = (size_t)PyArray_SIZE(out), m = (size_t)PyArray_SIZE(positions);
    char *data = PyArray_DATA(out);
    // NumPy reads an index or a value array that shares memory with the
    // target as it was before the call; the loops would read what they had
    // written.
    if (!hk_disjoint(data, n * width, PyArray_DATA(positions), m * sizeof(npy_intp))) return false;
    const char *source = NULL;
    uint64_t bits8 = 0;
    uint32_t bits4 = 0;
    if (hk_is_plain_array(value)) {
        PyArrayObject *v = (PyArrayObject *)value;
        if (!scatter_layout(value, type_num, flat) || (size_t)PyArray_SIZE(v) != m) return false;
        source = PyArray_DATA(v);
        if (!hk_disjoint(data, n * width, source, m * width)) return false;
    } else if (!scatter_scalar(type_num, value, &bits8, &bits4)) {
        return false;
    }
    const npy_intp *at = PyArray_DATA(positions);
    size_t written = 0;
    {
        HK_BEGIN_NOGIL(m)
        if (scatter_in_range(at, m, n)) {
            if (width == sizeof(uint64_t)) {
                written = source != NULL ? scatter_8((uint64_t *)data, n, at, (const uint64_t *)source, m)
                                         : fill_8((uint64_t *)data, n, at, bits8, m);
            } else {
                written = source != NULL ? scatter_4((uint32_t *)data, n, at, (const uint32_t *)source, m)
                                         : fill_4((uint32_t *)data, n, at, bits4, m);
            }
        }
        HK_END_NOGIL
    }
    // An empty index is in range and writes nothing: the call is done.
    if (written != m) return false;
    hk_take(width == sizeof(uint64_t) ? HK_SCATTER_F64 : HK_SCATTER_F32);
    return true;
}

// `a[idx] = v` with an np.intp array as the index: take the loop if the call
// meets its conditions, and count it and pass it on if not.
static HK_NOINLINE int set_by_position(PyObject *self, PyObject *index, PyObject *value) {
    if (hk_is_plain_array(self)) {
        if (hk_try_scatter(self, index, value, false)) return 0;
        hk_pass(HK_OP_SCATTER);
    }
    return original_set(self, index, value);
}

// The hooked `a[i] = v`. A NULL value is `del a[i]`, which is NumPy's to
// refuse. Anything but a boolean or an np.intp array index leaves after the
// same one comparison as before: an int, a slice and a tuple are not arrays.
static int index_set(PyObject *self, PyObject *index, PyObject *value) {
    if (value != NULL && hk_is_plain_array(index)) {
        const int type_num = PyArray_TYPE((PyArrayObject *)index);
        if (type_num == NPY_BOOL) return set_by_mask(self, index, value);
        if (type_num == NPY_INTP) return set_by_position(self, index, value);
    }
    return original_set(self, index, value);
}

// Point `a[i]` (index 0) or `a[i] = v` (index 1) at the binding. See
// hk_hook.apply.
//
// CPython reads these two pointers from the type on every index operation
// and caches nothing derived from them, so nothing has to be invalidated.
// PyType_Modified is deliberately not called: it would discard the type's
// cached attribute lookups, and CPython stops caching for a type altogether
// once it has been modified a thousand times.
static int index_apply(int index) {
    PyMappingMethods *mapping = PyArray_Type.tp_as_mapping;
    if (mapping == NULL || mapping->mp_subscript == NULL || mapping->mp_ass_subscript == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "ndarray has no indexing functions to hook");
        return -1;
    }
    if (index == 0) {
        original_get = mapping->mp_subscript;
        mapping->mp_subscript = index_get;
    } else {
        original_set = mapping->mp_ass_subscript;
        mapping->mp_ass_subscript = index_set;
    }
    return 0;
}

// Put NumPy's function back. See hk_hook.remove.
static int index_remove(int index) {
    PyMappingMethods *mapping = PyArray_Type.tp_as_mapping;
    if (index == 0) {
        if (mapping->mp_subscript != index_get) return 0;
        mapping->mp_subscript = original_get;
    } else {
        if (mapping->mp_ass_subscript != index_set) return 0;
        mapping->mp_ass_subscript = original_set;
    }
    return 1;
}

hk_hook hk_index_hooks[] = {
    {"index.get", index_apply, index_remove, 0, false},
    {"index.set", index_apply, index_remove, 1, false},
    {NULL, NULL, NULL, 0, false},
};
