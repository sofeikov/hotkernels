// Indexing hook: the two function pointers behind `a[i]` and `a[i] = v`.
//
// CPython runs `a[i]` by calling a pointer in the type of `a`
// (tp_as_mapping->mp_subscript), and `a[i] = v` by calling its neighbour
// (mp_ass_subscript). For ndarray both point into NumPy. They are the only
// way to reach `x[mask]` and `x[mask] = v`, which are neither functions nor
// methods.
//
// `a[idx]` with an integer array as the index comes through the same
// pointer: the gather loop below takes it.
//
// This hook sits on every index operation on every plain ndarray in the
// process, so the common case, an index that is not an array, must leave
// after one comparison. Subclasses of ndarray defined in Python do not come
// through here: CPython gives them their own pointers.
#include "binding.h"

// NumPy's own functions, kept while the hooks are applied.
static binaryfunc original_get;
static objobjargproc original_set;

// True when `index` is a plain boolean ndarray. Tested first, on every index
// assignment: for an integer or a slice it fails on the first comparison.
static inline bool is_mask(PyObject *index) {
    return hk_is_plain_array(index) && PyArray_TYPE((PyArrayObject *)index) == NPY_BOOL;
}

// ------------------------------------------------------------------ gather
//
// a[idx], np.take(a, idx) and a.take(idx) with an integer array as the
// index run NumPy's general indexing machinery: for each index NumPy checks
// the bound and copies one element or one row through a loop that does not
// know the row's size. On the Apple M1 Pro that is 1.6 to 2 times a plain
// loop for a one-dimensional float64 array of a million elements, five to
// seventeen times for rows of 2 to 8 float64 (`m[idx]`), and np.take, which
// copies each element with a call to memmove, four to six times. So the
// binding gathers with a loop of its own, take_rows, specialised for the
// size of a row.
//
// It moves bytes and never computes with them, so the result is NumPy's bit
// for bit, for any element type of 4 or 8 bytes. NumPy wraps a negative
// index once and raises IndexError for one out of range; the loop takes
// neither. It compares each index with the row count as an unsigned number,
// which catches both, and stops at the first: the half-filled result is the
// binding's own and is dropped, and the call goes to NumPy, which wraps or
// raises as it does. Each index is read once, into a register, so another
// thread writing the index array while the lock is released cannot make the
// loop read outside the array.

// Rows of at least this many bytes are fetched ahead: TAKE_AHEAD rows ahead
// of the one copied, every 64-byte line of the row is prefetched for a read.
// Out of order, the processor has the next rows' misses under way only for
// rows of a few lines; prefetching made rows of 96 to 1,024 bytes 1.5 to 2
// times faster with a random index, and rows of 48 and 64 bytes slower with
// a sorted one (Apple M1 Pro, 100,000 rows).
#define TAKE_PREFETCH_ROW 65
// How many rows ahead a row is prefetched.
#define TAKE_AHEAD 8
// Bytes between two prefetches within a row: the cache line of x86-64, and
// half the M1's, so that every line is reached on both.
#define TAKE_LINE 64
// Rows of at least this many bytes, taken in order, are copied with the C
// library's memcpy: with a sorted index of 100,000 rows of 96 to 1,024 bytes
// it is level with the pieces below to 25% faster, and with a random one two
// to four times slower, one call per row costing more than the rows' misses
// (Apple M1 Pro). With the pieces, np.take(m, idx, axis=0) on sorted rows of
// 96 bytes was 0.94 times NumPy's, which copies each row with memmove.
#define TAKE_MEMCPY_ROW 96

// Copy `count` rows of `row` bytes from `source`, which holds `rows` of
// them, to `out`, row j being row indices[j] of `source`. Returns false at
// the first index that is negative or not below `rows`, with the rows before
// it copied. `row` is a multiple of 4 from 4 up. Always inlined, so that each
// call with a constant `row` becomes a loop of its own with the branches on
// `row` folded away. Rows that are not 4, 8, 16 or 32 bytes are copied in
// pieces of 8, 16 or 32 bytes of which the last ends at the row's end and may
// overlap the one before: the output is a fresh array apart from `source`,
// so the overlap rewrites bytes with the same values. memcpy of a constant
// size is a plain load and store; of a variable size it is a call to the C
// library, which on rows of 12 to 64 bytes made the loop no faster than
// np.take's (Apple M1 Pro). With `prefetch`, the row TAKE_AHEAD ahead is
// prefetched, when its index is in range.
static inline __attribute__((always_inline)) bool take_rows(const char *source, uint64_t rows, size_t row,
                                                            const int64_t *indices, size_t count, char *out,
                                                            bool prefetch) {
    // Bytes of the largest piece a row is copied in.
    enum { PIECE = 32 };
    for (size_t j = 0; j < count; j++) {
        const uint64_t i = (uint64_t)indices[j];
        if (i >= rows) return false;
        if (prefetch && j + TAKE_AHEAD < count) {
            const uint64_t ahead = (uint64_t)indices[j + TAKE_AHEAD];
            if (ahead < rows) {
                for (size_t k = 0; k < row; k += TAKE_LINE) __builtin_prefetch(source + ahead * row + k);
            }
        }
        const char *from = source + i * row;
        char *to = out + j * row;
        if (row == 4) {
            memcpy(to, from, 4);
        } else if (row <= 8) {
            memcpy(to, from, 8);
        } else if (row <= 16) {
            memcpy(to, from, 8);
            memcpy(to + row - 8, from + row - 8, 8);
        } else if (row <= PIECE) {
            memcpy(to, from, 16);
            memcpy(to + row - 16, from + row - 16, 16);
        } else {
            for (size_t k = 0; k + PIECE < row; k += PIECE) memcpy(to + k, from + k, PIECE);
            memcpy(to + row - PIECE, from + row - PIECE, PIECE);
        }
    }
    return true;
}

// As take_rows, each row copied by one call of the C library's memcpy.
static bool take_rows_by_memcpy(const char *source, uint64_t rows, size_t row, const int64_t *indices, size_t count,
                                char *out) {
    for (size_t j = 0; j < count; j++) {
        const uint64_t i = (uint64_t)indices[j];
        if (i >= rows) return false;
        memcpy(out + j * row, source + i * row, row);
    }
    return true;
}

// True when the `count` indices never decrease. Read once more before the
// rows are copied, only for rows of TAKE_MEMCPY_ROW bytes or more, where an
// index is at most a twelfth of what is moved. It only chooses the loop:
// the loops test every index again as they copy, since another thread may
// change the index array between the two reads.
static bool indices_ascend(const int64_t *indices, size_t count) {
    bool descends = false;
    for (size_t j = 1; j < count; j++) descends |= indices[j] < indices[j - 1];
    return !descends;
}

// take_rows with the row sizes that occur most as constants: one element of
// 4 or 8 bytes, and rows of 16 and 32 bytes (two or four float64, four or
// eight float32). Wider rows are prefetched, or copied by memcpy when the
// index ascends. Needs no interpreter lock.
static HK_NOINLINE bool take_any_rows(const char *source, uint64_t rows, size_t row, const int64_t *indices,
                                      size_t count, char *out) {
    switch (row) {
    case 4: return take_rows(source, rows, 4, indices, count, out, false);
    case 8: return take_rows(source, rows, 8, indices, count, out, false);
    case 16: return take_rows(source, rows, 16, indices, count, out, false);
    case 32: return take_rows(source, rows, 32, indices, count, out, false);
    default: break;
    }
    if (row < TAKE_PREFETCH_ROW) return take_rows(source, rows, row, indices, count, out, false);
    if (row >= TAKE_MEMCPY_ROW && indices_ascend(indices, count)) {
        return take_rows_by_memcpy(source, rows, row, indices, count, out);
    }
    return take_rows(source, rows, row, indices, count, out, true);
}

// True when `array` is a plain, C-ordered ndarray in native byte order, of
// at least one dimension, whose elements are integers or floating-point
// numbers of 4 or 8 bytes: the arrays the gather loop takes rows of. Bool,
// one- and two-byte types, long double, complex, datetimes, strings,
// structures and objects are NumPy's.
static inline bool is_gather_source(PyObject *array) {
    if (!hk_is_plain_array(array)) return false;
    PyArrayObject *a = (PyArrayObject *)array;
    const int type_num = PyArray_TYPE(a);
    const npy_intp element = PyArray_ITEMSIZE(a);
    return (PyTypeNum_ISINTEGER(type_num) || PyTypeNum_ISFLOAT(type_num)) && (element == 4 || element == 8) &&
           PyArray_ISNOTSWAPPED(a) && PyArray_NDIM(a) >= 1 && PyArray_IS_C_CONTIGUOUS(a);
}

PyObject *hk_try_take(PyObject *array, PyObject *index, bool flat) {
    if (!is_gather_source(array)) return NULL;
    // The index: np.intp in native order, one C-ordered run, at least one
    // dimension and one element. A zero-dimensional index picks one row and
    // gives a view or a scalar, and an empty one an empty result: NumPy's.
    // It must be aligned, as the loop reads it as int64_t, which a compiler
    // may read in vectors that assume it.
    if (!hk_is_flat(index, NPY_INTP) || !PyArray_ISALIGNED((PyArrayObject *)index)) return NULL;
    PyArrayObject *a = (PyArrayObject *)array, *idx = (PyArrayObject *)index;
    const npy_intp count = PyArray_SIZE(idx);
    if (count < 1) return NULL;

    // Rows to choose from and the elements of each: along the first axis, or
    // each element of the flattened array for np.take without an axis.
    const int a_dims = PyArray_NDIM(a), idx_dims = PyArray_NDIM(idx);
    npy_intp rows = flat ? PyArray_SIZE(a) : PyArray_DIM(a, 0);
    npy_intp row_elements = 1;
    if (!flat) {
        for (int d = 1; d < a_dims; d++) row_elements *= PyArray_DIM(a, d);
    }
    if (row_elements < 1) return NULL;
    // The result has the index's shape, followed by the shape of a row.
    const int dims = idx_dims + (flat ? 0 : a_dims - 1);
    if (dims > NPY_MAXDIMS) return NULL;
    npy_intp shape[NPY_MAXDIMS];
    for (int d = 0; d < idx_dims; d++) shape[d] = PyArray_DIM(idx, d);
    for (int d = idx_dims; d < dims; d++) shape[d] = PyArray_DIM(a, d - idx_dims + 1);

    // NumPy gives the result the array's own type descriptor, so its byte
    // order and any metadata are the same. PyArray_NewFromDescr takes the
    // reference.
    PyArray_Descr *descr = PyArray_DESCR(a);
    Py_INCREF(descr);
    PyObject *result = PyArray_NewFromDescr(&PyArray_Type, descr, dims, shape, NULL, NULL, 0, NULL);
    if (result == NULL) {
        PyErr_Clear();
        return NULL;
    }
    const size_t element = (size_t)PyArray_ITEMSIZE(a);
    bool done;
    {
        HK_BEGIN_NOGIL(count * row_elements)
        done = take_any_rows(PyArray_DATA(a), (uint64_t)rows, (size_t)row_elements * element, PyArray_DATA(idx),
                             (size_t)count, PyArray_DATA((PyArrayObject *)result));
        HK_END_NOGIL
    }
    if (!done) {
        Py_DECREF(result);
        return NULL;
    }
    hk_take(element == 4 ? HK_TAKE_32 : HK_TAKE_64);
    return result;
}

// True when `index` is a plain ndarray of integers: an index that gathers,
// and that the gather loop takes or counts as left to NumPy.
static inline bool is_integer_array(PyObject *index) {
    return hk_is_plain_array(index) && PyTypeNum_ISINTEGER(PyArray_TYPE((PyArrayObject *)index));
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

// `a[idx]` with an integer array as the index: the rows of `a` along its
// first axis that the index names, in the index's shape. Taken by the gather
// loop under the conditions of hk_try_take; counted and passed on if not.
// The index is the whole of the subscript here: `a[idx, j]` arrives as a
// tuple and is NumPy's.
static HK_NOINLINE PyObject *get_by_indices(PyObject *self, PyObject *index) {
    if (hk_is_plain_array(self)) {
        PyObject *result = hk_try_take(self, index, false);
        if (result != NULL) return result;
        hk_pass(HK_OP_TAKE);
    }
    return original_get(self, index);
}

// The hooked `a[i]`. Anything but an array index leaves after one
// comparison, and an array of another type than bool or integers after two.
static PyObject *index_get(PyObject *self, PyObject *index) {
    if (hk_is_plain_array(index)) {
        if (PyArray_TYPE((PyArrayObject *)index) == NPY_BOOL) return get_by_mask(self, index);
        if (is_integer_array(index)) return get_by_indices(self, index);
    }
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

// The hooked `a[i] = v`. A NULL value is `del a[i]`, which is NumPy's to
// refuse. Anything but a boolean array index leaves at once.
static int index_set(PyObject *self, PyObject *index, PyObject *value) {
    if (value != NULL && is_mask(index)) return set_by_mask(self, index, value);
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
