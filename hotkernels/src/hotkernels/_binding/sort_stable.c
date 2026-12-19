// Stable sorts of one-dimensional arrays of 64-bit keys by the argsort
// kernels: np.argsort(x, kind='stable'), np.sort(x, kind='stable') and its
// in-place form x.sort(kind='stable'), and each key of np.lexsort; and
// np.argsort(x) of the default kind where no two elements are equal, the
// test for which is here too ("ties" below); both argsorts for datetime64
// and timedelta64 as well ("times" below). Not a hook
// of its own: the work that the method hooks of argsort and sort
// (hook_method.c), the function hook of np.sort (hook_function.c) and the
// type-slot hooks of argsort (hook_slot.c) share. See docs/sort-design.md.
//
// Every one of them is the same three steps:
//
// 1. A copy of the keys, made by the binding. The kernel reads its input
//    three times and sizes the places it scatters to from the first reading,
//    so it must not see the keys change in between: another thread writing
//    the caller's array would send it outside its buffers.
// 2. A look at the order of the keys (hk_stable_look). NumPy sorts stably
//    with timsort, which is far quicker than the kernel on input that is
//    nearly in order; such input is NumPy's, and input already in order, or
//    in strictly descending order, has an answer known without a sort.
// 3. The argsort kernel on the copy, and from its indices the answer the
//    caller asked for: the indices themselves, the elements in that order, or
//    the caller's own indices in that order.
//
// Why the answer is NumPy's, bit for bit: a stable sort has exactly one right
// answer, the order in which equal elements keep their order, and the kernel
// returns it (its header comment and docs/sort-design.md give the proof).
// np.sort's answer is the elements in that order, so the elements gathered
// through the kernel's indices from the copy are NumPy's array, the zeros of
// either sign and NaNs of any payload included: each element is moved as its
// own bits, never rebuilt from its key. np.lexsort asks the element type's
// argsort function to sort an array of indices `tosort` by the keys they
// point at, stably; that is the argsort of the keys gathered through
// `tosort`, read back through `tosort`.
#include "binding.h"

#include <stdlib.h>
#include <string.h>

// The argsort kernels are defined below this many elements (their header
// comments say why).
#define STABLE_MAX_N ((npy_intp)1 << 26)

// Words of memory a sort needs per element: a copy of the keys, and the
// kernel's output of three words, of which the first is the result.
#define STABLE_WORDS_PER_ELEMENT 4

// Below this many elements a key of np.lexsort is left to NumPy's timsort.
// From Python on the Apple M1 Pro, each call on another array of the same
// kind, np.lexsort((x,)) of float64 took the kernel 0.95x of NumPy's time at
// 96 elements and was 1.22x faster at 128 and 2.03x at 256; on one array
// sorted over and over, where the branch predictor learns NumPy's timsort,
// it had looked level only at 192 (docs/pool-timing-design.md). x86-64 was
// not measured and keeps 256.
#if defined(__aarch64__)
#define LEXSORT_MIN_N 128
#else
#define LEXSORT_MIN_N 256
#endif

// ------------------------------------------------------- the look at order

// NumPy sorts stably with timsort, which takes time in proportion to the
// disorder of its input and is far quicker than the kernel on input that is
// nearly in order: a million sorted float64 take it 1 ms where the kernel
// takes 7. Merging is what it is slow at: two sorted halves of a million
// already take it as long as the kernel takes on random elements. So the
// call is looked at before the kernel gets it (stable_ascending_*), in terms
// of falls: places where an element is less than the one before it.
//
// - No fall at all: the array is sorted and the answer is known.
// - At most STABLE_FALL_LIMIT falls: sorted but for a few elements. NumPy's.
// - One run, from one fall to the next, that leaves out fewer than one
//   element in STABLE_RUN_REMAINDER: a sorted array with a few new elements
//   appended, for example. NumPy's. Such a run starts in the first
//   n / STABLE_RUN_REMAINDER elements, so only the run that begins at the
//   last fall in that stretch is measured.
//
// The same three, mirrored, for an array in strictly descending order, which
// timsort reverses: no element that is not a fall gives the elements in
// reverse.
//
// On shuffled data the count passes the limit within a few dozen elements
// and the run that is measured ends at once, so the look costs a few hundred
// comparisons. On ordered data it is one pass over the array a block at a
// time, which the compiler turns into vector compares.
//
// The look also gives the long run it found, for the default kind of
// argsort, whose NumPy sort is a quicksort and not a timsort: quick where
// the elements outside the run belong near where they are, and slow where
// they belong far inside it (stable_spread_*).
#define STABLE_FALL_LIMIT 8
#define STABLE_RUN_REMAINDER 32

// Elements compared at a time when looking for the next fall.
#define STABLE_SCAN_BLOCK 64

// What a look at the order of an array found.
typedef enum {
    // Not in any order worth leaving to NumPy: the kernel's.
    STABLE_SHUFFLED,
    // No fall at all: the answer is known.
    STABLE_IN_ORDER,
    // Nearly in order: NumPy's.
    STABLE_NEARLY_IN_ORDER,
} stable_order;

// The long run an array nearly in order was found to be, from `start` up to
// `end`, exclusive. Both are zero when the array was found nearly in order by
// its few falls (at most STABLE_FALL_LIMIT), or not nearly in order at all.
typedef struct {
    npy_intp start;
    npy_intp end;
} stable_run;

// NumPy's order of two elements: true when `a` sorts before `b`. For floats
// a NaN sorts after every number and is not before another NaN.
#define STABLE_LESS_INT(a, b) ((a) < (b))
#define STABLE_LESS_FLOAT(a, b) (((a) < (b)) | (((b) != (b)) & ((a) == (a))))

// Defines `next_function`, the first index from `k` up to `n` whose element
// breaks the run after the one before it (or `n`), and `order_function`, the
// look described above. `BREAKS(a, b)` says whether `b`, coming right after
// `a`, breaks a run: `b` sorts before `a` for ascending runs, and does not
// for strictly descending ones. `KEEPS(a, b)` is one comparison that is true
// only when `b` does not break the run; a block is passed over when it holds
// for every pair in it. For floats it is false whenever a NaN is involved,
// so a block with a NaN gets the exact test: on the Apple M1 Pro a million
// sorted float64 are passed over in 0.16 ms this way and in 0.25 ms by the
// exact test alone.
#define STABLE_ORDER_TEST(next_function, order_function, c_type, BREAKS, KEEPS)                 \
    static npy_intp next_function(const c_type *x, npy_intp k, npy_intp n) {                    \
        while (k + STABLE_SCAN_BLOCK <= n) {                                                    \
            unsigned kept = 1;                                                                  \
            for (int j = 0; j < STABLE_SCAN_BLOCK; j++) kept &= (unsigned)KEEPS(x[k + j - 1], x[k + j]); \
            if (!kept) {                                                                        \
                unsigned any = 0;                                                               \
                for (int j = 0; j < STABLE_SCAN_BLOCK; j++) any |= (unsigned)BREAKS(x[k + j - 1], x[k + j]); \
                if (any) break;                                                                 \
            }                                                                                   \
            k += STABLE_SCAN_BLOCK;                                                             \
        }                                                                                       \
        while (k < n && !BREAKS(x[k - 1], x[k])) k++;                                           \
        return k;                                                                               \
    }                                                                                           \
    static stable_order order_function(const c_type *x, npy_intp n, stable_run *run) {          \
        const npy_intp enough = n - n / STABLE_RUN_REMAINDER, head = n - enough;                \
        npy_intp falls = 0, start = 0, longest = 0, longest_start = 0;                          \
        run->start = run->end = 0;                                                              \
        for (;;) {                                                                              \
            const npy_intp fall = next_function(x, start + 1, n);                               \
            if (fall - start > longest) {                                                       \
                longest = fall - start;                                                         \
                longest_start = start;                                                          \
            }                                                                                   \
            if (fall == n) return falls == 0 ? STABLE_IN_ORDER : STABLE_NEARLY_IN_ORDER;        \
            start = fall;                                                                       \
            if (++falls > STABLE_FALL_LIMIT) break;                                             \
        }                                                                                       \
        if (longest >= enough) {                                                                \
            run->start = longest_start;                                                         \
            run->end = longest_start + longest;                                                 \
            return STABLE_NEARLY_IN_ORDER;                                                      \
        }                                                                                       \
        if (start > head) return STABLE_SHUFFLED;                                               \
        /* The last fall at or before `head`, found from `head` downwards. */                   \
        npy_intp last = head;                                                                   \
        while (last > start && !BREAKS(x[last - 1], x[last])) last--;                           \
        const npy_intp end = next_function(x, head + 1, n);                                     \
        if (end - last < enough) return STABLE_SHUFFLED;                                        \
        run->start = last;                                                                      \
        run->end = end;                                                                         \
        return STABLE_NEARLY_IN_ORDER;                                                          \
    }

#define STABLE_FALLS_INT(a, b) STABLE_LESS_INT(b, a)
#define STABLE_FALLS_FLOAT(a, b) STABLE_LESS_FLOAT(b, a)
#define STABLE_RISES_INT(a, b) (!STABLE_LESS_INT(b, a))
#define STABLE_RISES_FLOAT(a, b) (!STABLE_LESS_FLOAT(b, a))
#define STABLE_NOT_BELOW(a, b) ((b) >= (a))
#define STABLE_BELOW(a, b) ((b) < (a))

STABLE_ORDER_TEST(stable_next_fall_f64, stable_ascending_f64, double, STABLE_FALLS_FLOAT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_f64, stable_descending_f64, double, STABLE_RISES_FLOAT, STABLE_BELOW)
STABLE_ORDER_TEST(stable_next_fall_i64, stable_ascending_i64, int64_t, STABLE_FALLS_INT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_i64, stable_descending_i64, int64_t, STABLE_RISES_INT, STABLE_BELOW)
STABLE_ORDER_TEST(stable_next_fall_u64, stable_ascending_u64, uint64_t, STABLE_FALLS_INT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_u64, stable_descending_u64, uint64_t, STABLE_RISES_INT, STABLE_BELOW)
STABLE_ORDER_TEST(stable_next_fall_f32, stable_ascending_f32, float, STABLE_FALLS_FLOAT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_f32, stable_descending_f32, float, STABLE_RISES_FLOAT, STABLE_BELOW)
STABLE_ORDER_TEST(stable_next_fall_i32, stable_ascending_i32, int32_t, STABLE_FALLS_INT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_i32, stable_descending_i32, int32_t, STABLE_RISES_INT, STABLE_BELOW)
STABLE_ORDER_TEST(stable_next_fall_u32, stable_ascending_u32, uint32_t, STABLE_FALLS_INT, STABLE_NOT_BELOW)
STABLE_ORDER_TEST(stable_next_rise_u32, stable_descending_u32, uint32_t, STABLE_RISES_INT, STABLE_BELOW)

// Defines `spread_function`: whether an element outside the long run `run`
// of an array nearly in order belongs far inside it, past the run's middle
// element: an element before the run that sorts after the middle one, or one
// after the run that sorts before it (the other way round for a descending
// run). NumPy's quicksort is slow on such an array and quick on one whose
// stray elements belong near where they are: sorted float64 whose last
// hundredth is random took it 20 ms at a million elements, the same with the
// last hundredth shuffled among itself 8.9 ms, where the kernel takes 12 ms
// on either (docs/argsort-default-design.md). One pass over the elements
// outside the run, at most n / STABLE_RUN_REMAINDER of them, without a
// branch on their values.
#define STABLE_SPREAD_TEST(spread_function, c_type, LESS)                                       \
    static bool spread_function(const c_type *x, npy_intp n, stable_run run, bool descending) { \
        const c_type middle = x[run.start + (run.end - run.start) / 2];                         \
        unsigned far = 0;                                                                       \
        for (npy_intp i = 0; i < run.start; i++) {                                              \
            far |= (unsigned)(descending ? LESS(x[i], middle) : LESS(middle, x[i]));            \
        }                                                                                       \
        for (npy_intp i = run.end; i < n; i++) {                                                \
            far |= (unsigned)(descending ? LESS(middle, x[i]) : LESS(x[i], middle));            \
        }                                                                                       \
        return far != 0;                                                                        \
    }

STABLE_SPREAD_TEST(stable_spread_f64, double, STABLE_LESS_FLOAT)
STABLE_SPREAD_TEST(stable_spread_i64, int64_t, STABLE_LESS_INT)
STABLE_SPREAD_TEST(stable_spread_u64, uint64_t, STABLE_LESS_INT)
STABLE_SPREAD_TEST(stable_spread_f32, float, STABLE_LESS_FLOAT)
STABLE_SPREAD_TEST(stable_spread_i32, int32_t, STABLE_LESS_INT)
STABLE_SPREAD_TEST(stable_spread_u32, uint32_t, STABLE_LESS_INT)

// ------------------------------------------------------------------ times

// datetime64 and timedelta64 are int64 in their bits, and order like them
// but for NaT, the int64 minimum, which NumPy sorts after every time and
// holds equal to another NaT. One less, wrapping, is a key in which they
// order as NumPy orders them: NaT becomes the int64 maximum, and every other
// value, from the minimum plus one up, keeps its place below it. The map is
// one to one, so keys are equal exactly when the times are, and the tests
// for ties may compare either. See docs/sort-design.md, "Times".
#define TIME_KEY(a) ((int64_t)((uint64_t)(a) - 1u))
#define STABLE_FALLS_TIME(a, b) (TIME_KEY(b) < TIME_KEY(a))
#define STABLE_RISES_TIME(a, b) (TIME_KEY(b) >= TIME_KEY(a))
#define STABLE_NOT_BELOW_TIME(a, b) (TIME_KEY(b) >= TIME_KEY(a))
#define STABLE_BELOW_TIME(a, b) (TIME_KEY(b) < TIME_KEY(a))

// The look at order of times, on the elements as they lie, in the keys' order.
STABLE_ORDER_TEST(stable_next_fall_time, stable_ascending_time, int64_t, STABLE_FALLS_TIME, STABLE_NOT_BELOW_TIME)
STABLE_ORDER_TEST(stable_next_rise_time, stable_descending_time, int64_t, STABLE_RISES_TIME, STABLE_BELOW_TIME)

// Turn the `n` times at `x` into the keys the int64 kernel sorts, in place.
// The kernel sorts only the bits in which the keys differ, and NaT's key,
// the int64 maximum, differs from a column of times in all 64: one NaT among
// a million timedelta64[s] made the sort take three times as long. So a NaT
// is given the key one above the largest time's instead, which is above
// every time's and keeps the window of the times. The keys are still one to
// one with the times of the array, so equal keys are equal times. Two passes
// when there is a NaT, one otherwise; neither has a branch per element.
static void time_keys(uint64_t *x, npy_intp n) {
    int64_t top = INT64_MIN;
    npy_intp nats = 0;
    for (npy_intp i = 0; i < n; i++) {
        const int64_t key = TIME_KEY(x[i]);
        const bool nat = key == INT64_MAX;
        x[i] = (uint64_t)key;
        nats += nat;
        top = !nat && key > top ? key : top;
    }
    if (nats == 0) return;
    // The largest time's key is at most INT64_MAX - 1, so this does not wrap.
    // With every element NaT, `top` is the minimum and the keys all equal.
    const uint64_t nat_key = (uint64_t)top + 1u;
    for (npy_intp i = 0; i < n; i++) x[i] = x[i] == (uint64_t)INT64_MAX ? nat_key : x[i];
}

// NumPy's order of two times: `a` sorts before `b` when its key is lower.
#define STABLE_LESS_TIME(a, b) (TIME_KEY(a) < TIME_KEY(b))

STABLE_SPREAD_TEST(stable_spread_time, int64_t, STABLE_LESS_TIME)

hk_sort_keys hk_sort_keys_of(int type_num) {
    switch (type_num) {
    case NPY_DOUBLE: return HK_KEYS_F64;
    case NPY_FLOAT: return HK_KEYS_F32;
#if NPY_SIZEOF_INT == 4
    case NPY_INT: return HK_KEYS_I32;
    case NPY_UINT: return HK_KEYS_U32;
#endif
#if NPY_SIZEOF_LONG == 8
    case NPY_LONG: return HK_KEYS_I64;
    case NPY_ULONG: return HK_KEYS_U64;
#endif
#if NPY_SIZEOF_LONGLONG == 8
    case NPY_LONGLONG: return HK_KEYS_I64;
    case NPY_ULONGLONG: return HK_KEYS_U64;
#endif
    default: return HK_KEYS_NONE;
    }
}

// Words (uint64_t) holding the copy of `n` keys at the start of hk_stable_memory.
static inline size_t stable_copy_words(hk_sort_keys keys, npy_intp n) {
    return hk_sort_keys_is_32(keys) ? ((size_t)n + 1) / 2 : (size_t)n;
}

// Words (uint64_t) of scratch output the argsort kernel expects for `keys`.
static inline size_t stable_scratch_words(hk_sort_keys keys, npy_intp n) {
    return hk_sort_keys_is_32(keys) ? 2 * (size_t)n : 3 * (size_t)n;
}

hk_sort_keys hk_argsort_keys_of(int type_num) {
    return type_num == NPY_DATETIME || type_num == NPY_TIMEDELTA ? HK_KEYS_TIME : hk_sort_keys_of(type_num);
}

hk_stable_plan hk_stable_look_spread(hk_sort_keys keys, const void *data, npy_intp n, bool *spread) {
    stable_run run;
    *spread = false;
    const stable_order ascending = keys == HK_KEYS_F64    ? stable_ascending_f64(data, n, &run)
                                   : keys == HK_KEYS_I64  ? stable_ascending_i64(data, n, &run)
                                   : keys == HK_KEYS_U64  ? stable_ascending_u64(data, n, &run)
                                   : keys == HK_KEYS_F32  ? stable_ascending_f32(data, n, &run)
                                   : keys == HK_KEYS_I32  ? stable_ascending_i32(data, n, &run)
                                   : keys == HK_KEYS_U32  ? stable_ascending_u32(data, n, &run)
                                                          : stable_ascending_time(data, n, &run);
    bool descending = false;
    stable_order order = ascending;
    if (ascending == STABLE_SHUFFLED) {
        descending = true;
        order = keys == HK_KEYS_F64    ? stable_descending_f64(data, n, &run)
                : keys == HK_KEYS_I64  ? stable_descending_i64(data, n, &run)
                : keys == HK_KEYS_U64  ? stable_descending_u64(data, n, &run)
                : keys == HK_KEYS_F32  ? stable_descending_f32(data, n, &run)
                : keys == HK_KEYS_I32  ? stable_descending_i32(data, n, &run)
                : keys == HK_KEYS_U32  ? stable_descending_u32(data, n, &run)
                                       : stable_descending_time(data, n, &run);
    }
    if (order == STABLE_SHUFFLED) return HK_STABLE_SORT;
    if (order == STABLE_IN_ORDER) return descending ? HK_STABLE_DESCENDING : HK_STABLE_ASCENDING;
    if (run.end > run.start) {
        *spread = keys == HK_KEYS_F64    ? stable_spread_f64(data, n, run, descending)
                  : keys == HK_KEYS_I64  ? stable_spread_i64(data, n, run, descending)
                  : keys == HK_KEYS_U64  ? stable_spread_u64(data, n, run, descending)
                  : keys == HK_KEYS_F32  ? stable_spread_f32(data, n, run, descending)
                  : keys == HK_KEYS_I32  ? stable_spread_i32(data, n, run, descending)
                  : keys == HK_KEYS_U32  ? stable_spread_u32(data, n, run, descending)
                                         : stable_spread_time(data, n, run, descending);
    }
    return HK_STABLE_LEAVE;
}

hk_stable_plan hk_stable_look(hk_sort_keys keys, const void *data, npy_intp n) {
    bool spread;
    return hk_stable_look_spread(keys, data, n, &spread);
}

bool hk_stable_fits(npy_intp n) {
    return n < STABLE_MAX_N;
}

uint64_t *hk_stable_memory(hk_sort_keys keys, npy_intp n) {
    const size_t words = stable_copy_words(keys, n) + stable_scratch_words(keys, n);
    return malloc(words * sizeof(uint64_t));
}

void hk_stable_copy(hk_sort_keys keys, uint64_t *copy, const char *data, npy_intp stride, npy_intp n) {
    const size_t elem = hk_sort_elem_size(keys);
    if (stride == (npy_intp)elem) {
        memcpy(copy, data, (size_t)n * elem);
        return;
    }
    char *dst = (char *)copy;
    for (npy_intp i = 0; i < n; i++) memcpy(dst + (size_t)i * elem, data + i * stride, elem);
}

const int64_t *hk_stable_argsort(hk_sort_keys keys, uint64_t *memory, npy_intp n) {
    int64_t *out = (int64_t *)(memory + stable_copy_words(keys, n));
    if (keys == HK_KEYS_TIME) {
        time_keys(memory, n);
        keys = HK_KEYS_I64;
    }
    if (keys == HK_KEYS_F64) argsort_f64((const double *)memory, out, (size_t)n);
    else if (keys == HK_KEYS_I64) argsort_i64((const int64_t *)memory, out, (size_t)n);
    else if (keys == HK_KEYS_U64) argsort_u64(memory, out, (size_t)n);
    else if (keys == HK_KEYS_F32) argsort_f32((const float *)memory, out, (size_t)n);
    else if (keys == HK_KEYS_I32) argsort_i32((const int32_t *)memory, out, (size_t)n);
    else argsort_u32((const uint32_t *)memory, out, (size_t)n);
    return out;
}

// True when `axis`, as bound, is the only axis of a one-dimensional array:
// absent, or the Python int -1 or 0. None, which flattens, is NumPy's.
static bool stable_only_axis(PyObject *axis) {
    if (axis == NULL) return true;
    if (!PyLong_CheckExact(axis)) return false;
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == -1 || value == 0);
}

bool hk_stable_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable) {
    if (!hk_is_absent(order) || !stable_only_axis(axis)) return false;
    if (hk_is_absent(kind)) return stable == Py_True;
    if (!hk_is_absent(stable) || !PyUnicode_CheckExact(kind)) return false;
    return hk_text_is(kind, "stable") || hk_text_is(kind, "mergesort");
}

bool hk_default_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable) {
    if (!hk_is_absent(order) || !stable_only_axis(axis)) return false;
    if (hk_is_absent(kind)) return hk_is_absent(stable) || stable == Py_False;
    // NumPy raises when both are given.
    if (!hk_is_absent(stable) || !PyUnicode_CheckExact(kind)) return false;
    return hk_text_is(kind, "quicksort");
}

// ------------------------------------------------------------------- ties

// Whether an argsort of the default kind has ties (hk_stable_sample_ties and
// hk_stable_sorted_ties). Two elements are tied when each has the key of the
// other: for the integers and times the key is the element itself (a time's
// sort key is one to one with it, so equal bits are equal times, two NaTs
// among them, whether the bits compared are the time's or the key's), for float64 the
// kernels' key (sort_key in kernels/argsort_f64/naive.c), equal for -0.0 and
// 0.0 and for every NaN, and otherwise as different as the values.

// The bits of a float64: the sign, and the magnitude of the infinities, above
// which every magnitude is a NaN's.
#define TIE_SIGN 0x8000000000000000ull
#define TIE_INF_BITS 0x7ff0000000000000ull

// The key of the float64 whose bits are `bits`, as the kernel sorts it: a
// number's magnitude above or below the middle of the range, by its sign,
// and the largest key for every NaN. Written without a branch: the sign of
// random data is a coin toss, and a branch on it is mispredicted every other
// element. All ones in `negative` for a negative number turns m into -m,
// and 2^63 - m is 2^63 + (-m) modulo 2^64.
static inline uint64_t tie_key_f64(uint64_t bits) {
    const uint64_t magnitude = bits & ~TIE_SIGN;
    const uint64_t negative = (uint64_t)((int64_t)bits >> 63);
    const uint64_t key = TIE_SIGN + ((magnitude ^ negative) - negative);
    return magnitude > TIE_INF_BITS ? ~0ull : key;
}

// The key of an integer is its bits.
static inline uint64_t tie_key_int(uint64_t bits) {
    return bits;
}

// Slots of the table the sample is hashed into: at most 2^TIE_TABLE_BITS,
// and for a sample of fewer than HK_TIE_SAMPLE elements the least power of
// two at least twice the sample, so that a short array clears less of it
// (16 KB took about a microsecond, as long as the rest of the test). A slot
// keeps the last key hashed to it, so two keys that share a slot can hide a
// tie between a third and one of them; the test after the sort still finds
// it.
#define TIE_TABLE_BITS 11
#define TIE_TABLE_SLOTS (1u << TIE_TABLE_BITS)
_Static_assert(TIE_TABLE_SLOTS >= 2 * HK_TIE_SAMPLE, "the tie table must be at least twice the sample");

// Fibonacci hashing's multiplier, 2^64 divided by the golden ratio: the top
// bits of key * TIE_HASH spread keys that differ only in their
// low bits, or only in their high ones, over the table.
#define TIE_HASH 0x9e3779b97f4a7c15ull

// Defines `function`, hk_stable_sample_ties for one kind of key. Each sampled
// key is compared with the one its slot holds and then put there, without a
// branch: a table that probed for a free slot mispredicted on random keys and
// cost several microseconds at 2,048 elements (docs/argsort-default-design.md).
// Every slot starts as all ones, the key of a NaN and the bits of -1, so an
// all-ones key is not compared with the table; it is counted, and two of
// them are a tie.
#define TIE_SAMPLE_TEST(function, KEY)                                                         \
    static bool function(const uint64_t *x, npy_intp n) {                                      \
        uint64_t table[TIE_TABLE_SLOTS];                                                       \
        const npy_intp count = n < HK_TIE_SAMPLE ? n : HK_TIE_SAMPLE;                          \
        /* The table's size in bits: 2^bits >= 2 * count. */                                  \
        const int bits = 65 - __builtin_clzll((unsigned long long)count - 1);                  \
        memset(table, 0xff, sizeof table[0] << bits);                                          \
        /* Places `step` apart from the start; every place when n <= the sample. */            \
        const npy_intp step = n / count;                                                       \
        uint64_t tied = 0, all_ones = 0;                                                       \
        for (npy_intp s = 0; s < count; s++) {                                                 \
            const uint64_t key = KEY(x[s * step]);                                             \
            const uint32_t slot = (uint32_t)((key * TIE_HASH) >> (64 - bits));                 \
            all_ones += key == ~0ull;                                                          \
            tied |= (table[slot] == key) & (key != ~0ull);                                     \
            table[slot] = key;                                                                 \
        }                                                                                      \
        return tied || all_ones > 1;                                                           \
    }
TIE_SAMPLE_TEST(sample_ties_f64, tie_key_f64)
TIE_SAMPLE_TEST(sample_ties_int, tie_key_int)

// The 32-bit float key matching argsort_f32's sort_key.
#define TIE_SIGN_32 0x80000000u
#define TIE_INF_BITS_32 0x7f800000u
static inline uint32_t tie_key_f32(uint32_t bits) {
    const uint32_t magnitude = bits & ~TIE_SIGN_32;
    const uint32_t negative = (uint32_t)((int32_t)bits >> 31);
    const uint32_t key = TIE_SIGN_32 + ((magnitude ^ negative) - negative);
    return magnitude > TIE_INF_BITS_32 ? ~0u : key;
}

static inline uint32_t tie_key_int32(uint32_t bits) {
    return bits;
}

// 32-bit version of TIE_SAMPLE_TEST.
#define TIE_SAMPLE_TEST_32(function, KEY)                                                      \
    static bool function(const uint32_t *x, npy_intp n) {                                      \
        uint32_t table[TIE_TABLE_SLOTS];                                                       \
        const npy_intp count = n < HK_TIE_SAMPLE ? n : HK_TIE_SAMPLE;                          \
        const int bits = 65 - __builtin_clzll((unsigned long long)count - 1);                  \
        memset(table, 0xff, sizeof table[0] << bits);                                          \
        const npy_intp step = n / count;                                                       \
        uint32_t tied = 0, all_ones = 0;                                                       \
        for (npy_intp s = 0; s < count; s++) {                                                 \
            const uint32_t key = KEY(x[s * step]);                                             \
            const uint32_t slot = (uint32_t)(((uint64_t)key * TIE_HASH) >> (64 - bits));       \
            all_ones += key == ~0u;                                                            \
            tied |= (table[slot] == key) & (key != ~0u);                                       \
            table[slot] = key;                                                                 \
        }                                                                                      \
        return tied || all_ones > 1;                                                           \
    }
TIE_SAMPLE_TEST_32(sample_ties_f32, tie_key_f32)
TIE_SAMPLE_TEST_32(sample_ties_i32, tie_key_int32)

bool hk_stable_sample_ties(hk_sort_keys keys, const void *data, npy_intp n) {
    // One element has no tie, and the table's size needs two.
    if (n < 2) return false;
    if (hk_sort_keys_is_32(keys)) return keys == HK_KEYS_F32 ? sample_ties_f32(data, n) : sample_ties_i32(data, n);
    return keys == HK_KEYS_F64 ? sample_ties_f64(data, n) : sample_ties_int(data, n);
}

// Neighbours compared at a time before the search for a tie may stop: the
// compares of a block are one chain of ORs, with no branch in it.
#define TIE_BLOCK 256

// Defines `function`, hk_stable_sorted_ties for one kind of key and one way of
// reading the sorted keys: AT(i) is the bits of the element at sorted place i.
#define TIE_SORTED_TEST(function, KEY, AT)                                                     \
    static bool function(const uint64_t *x, const int64_t *order, npy_intp n) {                \
        (void)order;                                                                           \
        uint64_t previous = KEY(AT(0));                                                        \
        for (npy_intp i = 1; i < n;) {                                                         \
            const npy_intp end = n - i < TIE_BLOCK ? n : i + TIE_BLOCK;                        \
            uint64_t tied = 0;                                                                 \
            for (; i < end; i++) {                                                             \
                const uint64_t key = KEY(AT(i));                                               \
                tied |= key == previous;                                                       \
                previous = key;                                                                \
            }                                                                                  \
            if (tied) return true;                                                             \
        }                                                                                      \
        return false;                                                                          \
    }
#define TIE_SORTED_TEST_32(function, KEY, AT)                                                  \
    static bool function(const uint32_t *x, const int64_t *order, npy_intp n) {                \
        (void)order;                                                                           \
        uint32_t previous = KEY(AT(0));                                                        \
        for (npy_intp i = 1; i < n;) {                                                         \
            const npy_intp end = n - i < TIE_BLOCK ? n : i + TIE_BLOCK;                        \
            uint32_t tied = 0;                                                                 \
            for (; i < end; i++) {                                                             \
                const uint32_t key = KEY(AT(i));                                               \
                tied |= key == previous;                                                       \
                previous = key;                                                                \
            }                                                                                  \
            if (tied) return true;                                                             \
        }                                                                                      \
        return false;                                                                          \
    }
#define TIE_IN_ORDER(i) x[order[i]]
#define TIE_AS_THEY_LIE(i) x[i]
TIE_SORTED_TEST(sorted_ties_f64, tie_key_f64, TIE_IN_ORDER)
TIE_SORTED_TEST(sorted_ties_int, tie_key_int, TIE_IN_ORDER)
TIE_SORTED_TEST(lying_ties_f64, tie_key_f64, TIE_AS_THEY_LIE)
TIE_SORTED_TEST(lying_ties_int, tie_key_int, TIE_AS_THEY_LIE)
TIE_SORTED_TEST_32(sorted_ties_f32, tie_key_f32, TIE_IN_ORDER)
TIE_SORTED_TEST_32(sorted_ties_i32, tie_key_int32, TIE_IN_ORDER)
TIE_SORTED_TEST_32(lying_ties_f32, tie_key_f32, TIE_AS_THEY_LIE)
TIE_SORTED_TEST_32(lying_ties_i32, tie_key_int32, TIE_AS_THEY_LIE)

bool hk_stable_sorted_ties(hk_sort_keys keys, const void *data, const int64_t *order, npy_intp n) {
    if (hk_sort_keys_is_32(keys)) {
        if (order == NULL) return keys == HK_KEYS_F32 ? lying_ties_f32(data, NULL, n) : lying_ties_i32(data, NULL, n);
        return keys == HK_KEYS_F32 ? sorted_ties_f32(data, order, n) : sorted_ties_i32(data, order, n);
    }
    if (order == NULL) return keys == HK_KEYS_F64 ? lying_ties_f64(data, NULL, n) : lying_ties_int(data, NULL, n);
    return keys == HK_KEYS_F64 ? sorted_ties_f64(data, order, n) : sorted_ties_int(data, order, n);
}

// ------------------------------------------------------------------ np.sort

// The counter of the stable sort of values for each element type.
static hk_kernel sort_stable_kernel(hk_sort_keys keys) {
    switch (keys) {
    case HK_KEYS_F64: return HK_SORT_STABLE_F64;
    case HK_KEYS_I64: return HK_SORT_STABLE_I64;
    case HK_KEYS_U64: return HK_SORT_STABLE_U64;
    case HK_KEYS_F32: return HK_SORT_STABLE_F32;
    case HK_KEYS_I32: return HK_SORT_STABLE_I32;
    default: return HK_SORT_STABLE_U32;
    }
}

// True when `x` is one an in-place sort of the kernels may write: writeable,
// and with elements that do not overlap, so that each is written once.
static bool sort_stable_writes(PyArrayObject *x, size_t elem) {
    const npy_intp stride = PyArray_STRIDES(x)[0];
    return PyArray_ISWRITEABLE(x) && (stride >= (npy_intp)elem || stride <= -(npy_intp)elem);
}

PyObject *hk_try_sort_stable(PyArrayObject *x, hk_sort_keys keys) {
    npy_intp n = PyArray_SIZE(x);
    if (n < HK_SORT_STABLE_MIN_N || !hk_stable_fits(n)) return NULL;
    const size_t elem = hk_sort_elem_size(keys);
    const char *data = PyArray_BYTES(x);
    const npy_intp stride = PyArray_STRIDES(x)[0];
    const bool in_place = stride == (npy_intp)elem && PyArray_ISALIGNED(x);

    uint64_t *memory = NULL;
    if (!in_place) {
        memory = hk_stable_memory(keys, n);
        if (memory == NULL) return NULL;
        hk_stable_copy(keys, memory, data, stride, n);
    }
    const void *keys_at = in_place ? (const void *)data : (const void *)memory;
    const hk_stable_plan plan = hk_stable_look(keys, keys_at, n);
    PyArray_Descr *descr = PyArray_DESCR(x);
    Py_INCREF(descr);
    PyObject *result = PyArray_NewFromDescr(&PyArray_Type, descr, 1, &n, NULL, NULL, 0, NULL);
    if (result == NULL) {
        PyErr_Clear();
        free(memory);
        return NULL;
    }
    void *out = PyArray_DATA((PyArrayObject *)result);
    if (plan == HK_STABLE_ASCENDING || plan == HK_STABLE_LEAVE) {
        memcpy(out, keys_at, (size_t)n * elem);
        if (plan == HK_STABLE_LEAVE) {
            free(memory);
            if (PyArray_Sort((PyArrayObject *)result, 0, NPY_STABLESORT) < 0) {
                PyErr_Clear();
                Py_DECREF(result);
                return NULL;
            }
            hk_pass(HK_OP_SORT);
            return result;
        }
    } else if (plan == HK_STABLE_DESCENDING) {
        if (elem == sizeof(uint32_t)) {
            const uint32_t *src = keys_at;
            uint32_t *dst = out;
            for (npy_intp i = 0; i < n; i++) dst[i] = src[n - 1 - i];
        } else {
            const uint64_t *src = keys_at;
            uint64_t *dst = out;
            for (npy_intp i = 0; i < n; i++) dst[i] = src[n - 1 - i];
        }
    } else {
        if (memory == NULL) {
            memory = hk_stable_memory(keys, n);
            if (memory == NULL) {
                Py_DECREF(result);
                return NULL;
            }
            hk_stable_copy(keys, memory, data, stride, n);
        }
        HK_BEGIN_NOGIL(n)
        const int64_t *order = hk_stable_argsort(keys, memory, n);
        if (elem == sizeof(uint32_t)) {
            const uint32_t *src = (const uint32_t *)memory;
            uint32_t *dst = out;
            for (npy_intp i = 0; i < n; i++) dst[i] = src[order[i]];
        } else {
            const uint64_t *src = memory;
            uint64_t *dst = out;
            for (npy_intp i = 0; i < n; i++) dst[i] = src[order[i]];
        }
        HK_END_NOGIL
    }
    free(memory);
    hk_take(sort_stable_kernel(keys));
    return result;
}

int hk_try_sort_stable_in_place(PyArrayObject *x, hk_sort_keys keys) {
    const npy_intp n = PyArray_SIZE(x);
    const size_t elem = hk_sort_elem_size(keys);
    if (n < HK_SORT_STABLE_MIN_N || !hk_stable_fits(n) || !sort_stable_writes(x, elem)) return 0;
    char *data = PyArray_BYTES(x);
    const npy_intp stride = PyArray_STRIDES(x)[0];
    const bool in_place = stride == (npy_intp)elem && PyArray_ISALIGNED(x);

    uint64_t *memory = NULL;
    if (!in_place) {
        memory = hk_stable_memory(keys, n);
        if (memory == NULL) return 0;
        hk_stable_copy(keys, memory, data, stride, n);
    }
    const hk_stable_plan plan = hk_stable_look(keys, in_place ? (const void *)data : (const void *)memory, n);
    if (plan == HK_STABLE_LEAVE) {
        free(memory);
        return 0;
    }
    if (plan == HK_STABLE_DESCENDING) {
        if (in_place) {
            if (elem == sizeof(uint32_t)) {
                uint32_t *x32 = (uint32_t *)data;
                for (npy_intp i = 0, j = n - 1; i < j; i++, j--) {
                    const uint32_t t = x32[i];
                    x32[i] = x32[j];
                    x32[j] = t;
                }
            } else {
                uint64_t *x64 = (uint64_t *)data;
                for (npy_intp i = 0, j = n - 1; i < j; i++, j--) {
                    const uint64_t t = x64[i];
                    x64[i] = x64[j];
                    x64[j] = t;
                }
            }
        } else {
            const char *src = (const char *)memory;
            for (npy_intp i = 0; i < n; i++) memcpy(data + i * stride, src + (size_t)(n - 1 - i) * elem, elem);
        }
    } else if (plan == HK_STABLE_SORT) {
        if (memory == NULL) {
            memory = hk_stable_memory(keys, n);
            if (memory == NULL) return 0;
            hk_stable_copy(keys, memory, data, stride, n);
        }
        HK_BEGIN_NOGIL(n)
        const int64_t *order = hk_stable_argsort(keys, memory, n);
        if (in_place) {
            if (elem == sizeof(uint32_t)) {
                const uint32_t *src = (const uint32_t *)memory;
                uint32_t *x32 = (uint32_t *)data;
                for (npy_intp i = 0; i < n; i++) x32[i] = src[order[i]];
            } else {
                uint64_t *x64 = (uint64_t *)data;
                for (npy_intp i = 0; i < n; i++) x64[i] = memory[order[i]];
            }
        } else {
            const char *src = (const char *)memory;
            for (npy_intp i = 0; i < n; i++) memcpy(data + i * stride, src + (size_t)order[i] * elem, elem);
        }
        HK_END_NOGIL
    }
    free(memory);
    hk_take(sort_stable_kernel(keys));
    return 1;
}

// ---------------------------------------------------------------- lexsort

bool hk_lexsort_key(hk_sort_keys keys, const void *v, npy_intp *tosort, npy_intp n) {
    if (n < LEXSORT_MIN_N || !hk_stable_fits(n)) return false;
    uint64_t *memory = hk_stable_memory(keys, n);
    if (memory == NULL) return false;
    const bool is_32 = hk_sort_keys_is_32(keys);
    bool identity = true;
    if (is_32) {
        const uint32_t *values = v;
        uint32_t *dst = (uint32_t *)memory;
        for (npy_intp k = 0; k < n; k++) {
            const npy_intp i = tosort[k];
            identity &= i == k;
            dst[k] = values[i];
        }
    } else {
        const uint64_t *values = v;
        for (npy_intp k = 0; k < n; k++) {
            const npy_intp i = tosort[k];
            identity &= i == k;
            memory[k] = values[i];
        }
    }
    const hk_stable_plan plan = hk_stable_look(keys, memory, n);
    if (plan == HK_STABLE_LEAVE) {
        free(memory);
        return false;
    }
    if (plan == HK_STABLE_DESCENDING) {
        for (npy_intp i = 0, j = n - 1; i < j; i++, j--) {
            const npy_intp t = tosort[i];
            tosort[i] = tosort[j];
            tosort[j] = t;
        }
    } else if (plan == HK_STABLE_SORT) {
        const int64_t *order = hk_stable_argsort(keys, memory, n);
        if (identity) {
            for (npy_intp k = 0; k < n; k++) tosort[k] = (npy_intp)order[k];
        } else {
            // `order[n..2n)` is unused scratch after hk_stable_argsort returns,
            // holding n npy_intp values for both 32-bit and 64-bit keys.
            npy_intp *before = (npy_intp *)(order + n);
            memcpy(before, tosort, (size_t)n * sizeof(npy_intp));
            for (npy_intp k = 0; k < n; k++) tosort[k] = before[order[k]];
        }
    }
    free(memory);
    return true;
}
