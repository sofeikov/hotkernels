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
        if (i >= rows) HK_DECLINE(false);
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
        if (i >= rows) HK_DECLINE(false);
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
    if (!hk_is_plain_array(array)) HK_DECLINE(false);
    PyArrayObject *a = (PyArrayObject *)array;
    const int type_num = PyArray_TYPE(a);
    const npy_intp element = PyArray_ITEMSIZE(a);
    return (PyTypeNum_ISINTEGER(type_num) || PyTypeNum_ISFLOAT(type_num)) && (element == 4 || element == 8) &&
           PyArray_ISNOTSWAPPED(a) && PyArray_NDIM(a) >= 1 && PyArray_IS_C_CONTIGUOUS(a);
}

PyObject *hk_try_take(PyObject *array, PyObject *index, bool flat) {
    if (!is_gather_source(array)) HK_DECLINE(NULL);
    // The index: np.intp in native order, one C-ordered run, at least one
    // dimension and one element. A zero-dimensional index picks one row and
    // gives a view or a scalar, and an empty one an empty result: NumPy's.
    // It must be aligned, as the loop reads it as int64_t, which a compiler
    // may read in vectors that assume it.
    if (!hk_is_flat(index, NPY_INTP) || !PyArray_ISALIGNED((PyArrayObject *)index)) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array, *idx = (PyArrayObject *)index;
    const npy_intp count = PyArray_SIZE(idx);
    if (count < 1) HK_DECLINE(NULL);

    // Rows to choose from and the elements of each: along the first axis, or
    // each element of the flattened array for np.take without an axis.
    const int a_dims = PyArray_NDIM(a), idx_dims = PyArray_NDIM(idx);
    npy_intp rows = flat ? PyArray_SIZE(a) : PyArray_DIM(a, 0);
    npy_intp row_elements = 1;
    if (!flat) {
        for (int d = 1; d < a_dims; d++) row_elements *= PyArray_DIM(a, d);
    }
    if (row_elements < 1) HK_DECLINE(NULL);
    // The result has the index's shape, followed by the shape of a row.
    const int dims = idx_dims + (flat ? 0 : a_dims - 1);
    if (dims > NPY_MAXDIMS) HK_DECLINE(NULL);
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
        HK_DECLINE(NULL);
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
        HK_DECLINE(NULL);
    }
    hk_take(element == 4 ? HK_TAKE_32 : HK_TAKE_64);
    return result;
}

// True when `index` is a plain ndarray of integers: an index that gathers,
// and that the gather loop takes or counts as left to NumPy.
static inline bool is_integer_array(PyObject *index) {
    return hk_is_plain_array(index) && PyTypeNum_ISINTEGER(PyArray_TYPE((PyArrayObject *)index));
}

// ---------------------------------------------------------------- compress
//
// x[mask], np.compress and np.extract return a new array of exactly the
// selected elements. The kernels' output is scratch (their spec.py): given n
// elements, they may write anywhere in an n-element buffer, whatever count
// they return. Running one on a buffer of n elements and copying the
// selected ones out cost a third of the kernel's speed from Python (issue
// 20): at a million float32 elements, half selected, the copy and the
// buffer took about 50 µs beside the kernel's 140 µs (Apple M1 Pro).
//
// So the mask is counted first, in the pass that checks its bytes, and the
// result is allocated at its final size. The kernel then runs block by block
// on COMPRESS_BLOCK elements at a time, straight into the result wherever
// the result has room for a whole block's capacity after the elements
// already placed: what a block writes past its own count lies inside the
// result and is overwritten by the next block. Near the end, where the
// result has less room than a block, the block runs on a buffer on the
// stack and its selected elements are copied in: fewer elements in all than
// a block holds. The count costs no more than the check alone did: 12 µs a
// million bytes on ARM64 in NEON, against 13 µs (issue 20). An array of at most
// HK_STACK_SCRATCH_BYTES is selected as before, on a buffer on the stack.
//
// Another thread may write to the mask while the lock is released. If the
// blocks then select more or fewer elements than were counted, a block that
// would pass the end of the result, or a result left short, drops the whole
// result and sends the call to NumPy. A byte above 1 written after the count
// is the hazard it was before (issue 8): the check and the kernel read the
// mask at different times.

// Elements given to the kernel at a time: the block's capacity, and what the
// buffer on the stack holds. Its float64 elements fill 16 KB. Blocks of 1,024
// to 16,384 elements timed the same (Apple M1 Pro, a million elements).
#define COMPRESS_BLOCK 2048
// The count in each byte lane of a 64-bit word stays below 256 for this many
// words of bytes that are each 0 or 1.
#define MASK_WORDS_PER_LANE_SUM 255
// The low bit of every byte of a 64-bit word: a word of mask bytes that are
// each 0 or 1 has no bit outside it.
#define MASK_LOW_BITS 0x0101010101010101ULL
// Every other byte of a 64-bit word, for adding neighbouring byte lanes.
#define MASK_EVEN_BYTES 0x00FF00FF00FF00FFULL
// Sums the four 16-bit lanes of a word into its top 16 bits.
#define MASK_SUM_LANES_16 0x0001000100010001ULL
// The shift that brings the top 16 bits of a word down.
#define MASK_TOP_16_SHIFT 48

#if defined(__aarch64__)

// Mask bytes the ARM64 pass reads at a time: four 16-byte vectors.
#define MASK_STEP 64
// Steps whose bytes each byte lane of the four sums can take, 0 or 1 per
// step, before it could reach 256 and has to be emptied into the total.
#define MASK_STEPS_PER_LANE_SUM 255

// See binding.h. Each step loads 64 mask bytes as four vectors, adds each
// into its own vector of 16 byte lanes, which count the True bytes of their
// lane, and keeps the largest byte seen in a fifth. The lanes are widened and
// added into the total every MASK_STEPS_PER_LANE_SUM steps, before one can
// reach 256; a dirty mask may wrap them, and is refused all the same. Eight
// vector instructions per 64 bytes: 12 µs for a million bytes on the Apple
// M1 Pro, where the same loop on 64-bit words in C, which the compiler
// turns into vectors of two words, took 16 µs (issue 20).
HK_NOINLINE bool hk_mask_count_clean(const uint8_t *mask, size_t n, size_t *count) {
    uint8x16_t largest = vdupq_n_u8(0);
    uint64_t total = 0;
    size_t i = 0;
    while (n - i >= MASK_STEP) {
        size_t steps = (n - i) / MASK_STEP;
        if (steps > MASK_STEPS_PER_LANE_SUM) steps = MASK_STEPS_PER_LANE_SUM;
        uint8x16_t lanes0 = vdupq_n_u8(0), lanes1 = lanes0, lanes2 = lanes0, lanes3 = lanes0;
        for (size_t step = 0; step < steps; step++, i += MASK_STEP) {
            const uint8x16x4_t bytes = vld1q_u8_x4(mask + i);
            lanes0 = vaddq_u8(lanes0, bytes.val[0]);
            lanes1 = vaddq_u8(lanes1, bytes.val[1]);
            lanes2 = vaddq_u8(lanes2, bytes.val[2]);
            lanes3 = vaddq_u8(lanes3, bytes.val[3]);
            const uint8x16_t any = vorrq_u8(vorrq_u8(bytes.val[0], bytes.val[1]), vorrq_u8(bytes.val[2], bytes.val[3]));
            largest = vmaxq_u8(largest, any);
        }
        // Each byte lane is at most 255; pairs of them in 16-bit lanes, four
        // vectors' worth, at most 2,040 each.
        uint16x8_t wide = vpaddlq_u8(lanes0);
        wide = vpadalq_u8(wide, lanes1);
        wide = vpadalq_u8(wide, lanes2);
        wide = vpadalq_u8(wide, lanes3);
        total += vaddlvq_u16(wide);
    }
    uint8_t seen = vmaxvq_u8(largest);
    for (; i < n; i++) {
        seen |= mask[i];
        total += mask[i];
    }
    *count = (size_t)total;
    return seen <= 1;
}

#else

// See binding.h. The bytes are read as 64-bit words, which the compiler
// vectorises: each word is added into a word whose eight byte lanes count
// the True bytes of their lane, emptied into the total before a lane can
// reach 256. A dirty mask overflows the lanes, and is refused all the same.
HK_NOINLINE HK_TARGET_KERNEL_LEVEL bool hk_mask_count_clean(const uint8_t *mask, size_t n, size_t *count) {
    uint64_t seen = 0;
    size_t total = 0;
    const size_t words = n / sizeof(uint64_t);
    // The mask's bytes eight at a time, from any address (binding.h).
    const hk_any_u64 *eights = (const hk_any_u64 *)mask;
    for (size_t word = 0; word < words;) {
        const size_t round = words - word < MASK_WORDS_PER_LANE_SUM ? words - word : MASK_WORDS_PER_LANE_SUM;
        uint64_t lanes = 0;
        for (size_t k = 0; k < round; k++) {
            const uint64_t bytes = eights[word + k];
            lanes += bytes;
            seen |= bytes;
        }
        // Pairs of byte lanes into 16-bit lanes, of at most 510 each, and
        // the four of those into the top 16 bits, at most 2,040.
        const uint64_t pairs = (lanes & MASK_EVEN_BYTES) + ((lanes >> 8) & MASK_EVEN_BYTES);
        total += (size_t)((pairs * MASK_SUM_LANES_16) >> MASK_TOP_16_SHIFT);
        word += round;
    }
    for (size_t i = words * sizeof(uint64_t); i < n; i++) {
        seen |= mask[i];
        total += mask[i];
    }
    *count = total;
    return (seen & ~MASK_LOW_BITS) == 0;
}

#endif

// The compress kernel `kernel` on `n` elements of `x` under `mask`, into
// `out`, which has room for `n` elements. Returns the count it selected.
static inline size_t compress_block(hk_kernel kernel, const char *x, const bool *mask, char *out, size_t n) {
    const void *from = x;
    void *to = out;
    switch (kernel) {
    case HK_COMPRESS_F64: return compress_f64(from, mask, to, n);
    case HK_COMPRESS_F32: return compress_f32(from, mask, to, n);
    case HK_COMPRESS_I16: return compress_i16(from, mask, to, n);
    default: return compress_u8(from, mask, to, n);
    }
}

// The elements of the `n` at `x`, of `element` bytes each, that `mask`
// selects, into `out`, which holds exactly `count` elements: the number of
// True bytes `mask` had when it was counted. False if the mask no longer
// selects `count` elements, when `out` is not the selection; nothing is
// written outside `out` all the same. See the comment above COMPRESS_BLOCK.
static HK_NOINLINE bool compress_into(hk_kernel kernel, const char *x, const bool *mask, size_t n, size_t element,
                                      char *out, size_t count) {
    // Doubles, so that it is aligned for any element type the kernels take.
    double on_stack[COMPRESS_BLOCK];
    size_t placed = 0;
    for (size_t done = 0; done < n; done += COMPRESS_BLOCK) {
        const size_t block = n - done < COMPRESS_BLOCK ? n - done : COMPRESS_BLOCK;
        char *at = out + placed * element;
        // Straight into the result when its room after the elements placed
        // holds the block's whole capacity.
        const bool direct = count - placed >= block;
        const size_t selected =
            compress_block(kernel, x + done * element, mask + done, direct ? at : (char *)on_stack, block);
        if (selected > count - placed) HK_DECLINE(false);
        if (!direct) memcpy(at, on_stack, selected * element);
        placed += selected;
    }
    return placed == count;
}

// The selection of an array of at most HK_STACK_SCRATCH_BYTES: the mask
// checked, the kernel run on a buffer on the stack, and the selected
// elements copied into a new array. Counting first
// and calling compress_into, whose frame holds a whole block, made `x[mask]`
// on 16 elements about 8 ns slower from Python (Apple M1 Pro). `n` is below
// HK_NOGIL_MIN_N, so the lock is held.
static PyObject *compress_small(hk_kernel kernel, int type_num, PyArrayObject *x, PyArrayObject *mask, npy_intp n) {
    double on_stack[HK_STACK_SCRATCH_BYTES / sizeof(double)];
    if (!hk_mask_is_clean(PyArray_DATA(mask), (size_t)n)) HK_DECLINE(NULL);
    npy_intp count = (npy_intp)compress_block(kernel, PyArray_DATA(x), PyArray_DATA(mask), (char *)on_stack, (size_t)n);
    PyObject *result = PyArray_SimpleNew(1, &count, type_num);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    memcpy(PyArray_DATA((PyArrayObject *)result), on_stack, (size_t)count * (size_t)PyArray_ITEMSIZE(x));
    hk_take(kernel);
    return result;
}

// The compress kernels into an array of their result's size. See the
// comment above COMPRESS_BLOCK and binding.h.
// The kernels move elements by their bits and never compute with one, so
// each serves every element type of its width: int64 elements go to the
// float64 kernel and int32 elements to the float32 one, counted as their
// calls; int8 and bool to compress_u8, uint16 to compress_i16.
// Shared with the function hooks for np.compress and np.extract.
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
    else HK_DECLINE(NULL);
    if (!hk_is_flat(selector, NPY_BOOL)) HK_DECLINE(NULL);
    PyArrayObject *x = (PyArrayObject *)array, *mask = (PyArrayObject *)selector;
    const npy_intp n = PyArray_SIZE(x);
    if (n != PyArray_SIZE(mask)) HK_DECLINE(NULL);
    if ((size_t)n * (size_t)PyArray_ITEMSIZE(x) <= HK_STACK_SCRATCH_BYTES) {
        return compress_small(kernel, type_num, x, mask, n);
    }

    size_t counted;
    bool clean;
    {
        HK_BEGIN_NOGIL(n)
        clean = hk_mask_count_clean(PyArray_DATA(mask), (size_t)n, &counted);
        HK_END_NOGIL
    }
    if (!clean) HK_DECLINE(NULL);
    npy_intp count = (npy_intp)counted;
    PyObject *result = PyArray_SimpleNew(1, &count, type_num);
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    bool done;
    {
        // The result is new: no other thread can see it yet.
        HK_BEGIN_NOGIL(n)
        done = compress_into(kernel, PyArray_DATA(x), PyArray_DATA(mask), (size_t)n, (size_t)PyArray_ITEMSIZE(x),
                             PyArray_DATA((PyArrayObject *)result), counted);
        HK_END_NOGIL
    }
    if (!done) {
        Py_DECREF(result);
        HK_DECLINE(NULL);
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
    if (!hk_same_shape((PyArrayObject *)self, (PyArrayObject *)index)) HK_DECLINE(NULL);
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
// On ARM64 maskfill_f64 rewrites elements the mask does not select with their
// own bits. There the interpreter lock stays held throughout, so no other
// Python thread can write one of them in between and have its write undone;
// maskfill_f32, which does not rewrite them, keeps the lock as well, so that
// the four element types behave alike. On x86-64 neither kernel writes an
// element the mask does not select (both store with masked stores), so the
// lock is released above HK_NOGIL_MIN_N elements, as the other hooks do. The
// mask was found clean with the lock held; a thread that changes it meanwhile
// cannot send the kernels outside x, since on x86-64 they take any byte that
// is not zero as True.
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
        if (!hk_as_double(value, &fill.f64)) HK_DECLINE(false);
        kernel = HK_MASKFILL_F64, element = sizeof(double);
    } else if (hk_is_flat(array, NPY_FLOAT)) {
        if (!hk_as_float32(value, &fill.f32)) HK_DECLINE(false);
        kernel = HK_MASKFILL_F32, element = sizeof(float);
    } else if (hk_is_flat(array, NPY_INT64)) {
        if (!hk_as_int64(value, &fill.i64)) HK_DECLINE(false);
        kernel = HK_MASKFILL_F64, element = sizeof(int64_t);
    } else if (hk_is_flat(array, NPY_INT32)) {
        if (!hk_as_int32(value, &fill.i32)) HK_DECLINE(false);
        kernel = HK_MASKFILL_F32, element = sizeof(int32_t);
    } else {
        HK_DECLINE(false);
    }
    if (!hk_is_flat(selector, NPY_BOOL)) HK_DECLINE(false);
    PyArrayObject *x = (PyArrayObject *)array, *mask = (PyArrayObject *)selector;
    const npy_intp n = PyArray_SIZE(x);
    if (n != PyArray_SIZE(mask) || !PyArray_ISWRITEABLE(x)) HK_DECLINE(false);
    // A boolean view of x's own memory would be read while it is written.
    if (!hk_disjoint(PyArray_DATA(x), (size_t)n * element, PyArray_DATA(mask), (size_t)n)) HK_DECLINE(false);
    if (!hk_mask_is_clean(PyArray_DATA(mask), (size_t)n)) HK_DECLINE(false);
#if defined(__x86_64__)
    HK_BEGIN_NOGIL(n)
#endif
    if (kernel == HK_MASKFILL_F64) maskfill_f64(PyArray_DATA(x), PyArray_DATA(mask), (size_t)n, fill.f64);
    else maskfill_f32(PyArray_DATA(x), PyArray_DATA(mask), (size_t)n, fill.f32);
#if defined(__x86_64__)
    HK_END_NOGIL
#endif
    hk_take(kernel);
    return true;
}

// x[mask] = v for a boolean mask of the shape of `x`, of any number of
// dimensions. As for x[mask] above, any other mask is NumPy's.
static inline bool try_maskfill(PyObject *self, PyObject *index, PyObject *value) {
    if (!hk_same_shape((PyArrayObject *)self, (PyArrayObject *)index)) HK_DECLINE(false);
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
        if (outside != 0) HK_DECLINE(false);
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
    if (!hk_is_flat(obj, type_num)) HK_DECLINE(false);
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
        if (!hk_as_double(value, &v)) HK_DECLINE(false);
        memcpy(bits8, &v, sizeof *bits8);
        return true;
    }
    case NPY_INT64: {
        int64_t v;
        if (!hk_as_int64(value, &v)) HK_DECLINE(false);
        memcpy(bits8, &v, sizeof *bits8);
        return true;
    }
    case NPY_FLOAT: {
        float v;
        if (!hk_as_float32(value, &v)) HK_DECLINE(false);
        memcpy(bits4, &v, sizeof *bits4);
        return true;
    }
    case NPY_INT32: {
        int32_t v;
        if (!hk_as_int32(value, &v)) HK_DECLINE(false);
        memcpy(bits4, &v, sizeof *bits4);
        return true;
    }
    default: HK_DECLINE(false);
    }
}

// See binding.h. The interpreter lock is released for HK_NOGIL_MIN_N
// positions or more, as NumPy releases it around its own loop; see the
// write passes above for what that requires of them.
HK_NOINLINE bool hk_try_scatter(PyObject *target, PyObject *index, PyObject *value, bool flat) {
    if (!hk_is_plain_array(target) || !scatter_layout(index, NPY_INTP, flat)) HK_DECLINE(false);
    PyArrayObject *out = (PyArrayObject *)target, *positions = (PyArrayObject *)index;
    const int type_num = PyArray_TYPE(out);
    const size_t width = scatter_width(type_num);
    if (width == 0 || !scatter_layout(target, type_num, flat) || !PyArray_ISWRITEABLE(out)) HK_DECLINE(false);
    const size_t n = (size_t)PyArray_SIZE(out), m = (size_t)PyArray_SIZE(positions);
    char *data = PyArray_DATA(out);
    // NumPy reads an index or a value array that shares memory with the
    // target as it was before the call; the loops would read what they had
    // written.
    if (!hk_disjoint(data, n * width, PyArray_DATA(positions), m * sizeof(npy_intp))) HK_DECLINE(false);
    const char *source = NULL;
    uint64_t bits8 = 0;
    uint32_t bits4 = 0;
    if (hk_is_plain_array(value)) {
        PyArrayObject *v = (PyArrayObject *)value;
        if (!scatter_layout(value, type_num, flat) || (size_t)PyArray_SIZE(v) != m) HK_DECLINE(false);
        source = PyArray_DATA(v);
        if (!hk_disjoint(data, n * width, source, m * width)) HK_DECLINE(false);
    } else if (!scatter_scalar(type_num, value, &bits8, &bits4)) {
        HK_DECLINE(false);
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
    if (written != m) HK_DECLINE(false);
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
