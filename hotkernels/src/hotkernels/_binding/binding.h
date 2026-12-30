// Shared declarations of the hotkernels binding: the code between NumPy and
// the kernels. See docs/delivery-design.md.
//
// The binding is one extension module built from several files. NumPy's C API
// is a table of pointers that each file reaches through a symbol, so every
// file must name the same symbol and only module.c may define and fill it.
#ifndef HOTKERNELS_BINDING_H
#define HOTKERNELS_BINDING_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#define NPY_TARGET_VERSION NPY_2_0_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL hotkernels_ARRAY_API
#define PY_UFUNC_UNIQUE_SYMBOL hotkernels_UFUNC_API
#ifndef HK_DEFINE_NUMPY_API
#define NO_IMPORT_ARRAY
#define NO_IMPORT_UFUNC
#endif
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <numpy/ufuncobject.h>

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../_x86_caps.h"
#include "kernels.h"
#include "hk_pool.h"

// ---------------------------------------------------------------- counters

// One entry per kernel the binding can call. The order is the order of
// hk_kernel_names in module.c.
//
// The entries after the kernels are loops built into the binding: for calls
// on short arrays, where NumPy's own call path is nearly all of a call's
// cost and the loop hardly matters; for accumulations along the first axis
// of a matrix, where the gain is the order in which memory is walked; for
// sums along rows of a few elements, where NumPy calls its loop once a row;
// for gathering by an integer index, where NumPy's loop does not know the
// size of a row; for writes through an integer index, where NumPy's general
// indexing machinery is most of a call's cost; and,
// on ARM64, for searches of a sorted array of a few elements, where the
// kernels' binary search is a few unpredictable branches per needle, for
// float64 adds and subtracts in place, where what decides the
// speed is which core's cache holds the output, for float64 comparisons,
// whose NumPy loop is slower than memory, and for float64 `x % c` with a
// number for c, where NumPy's loop calls the C library's fmod once per
// element (hook_loop.c). They are plain
// C in the hook files, not
// kernels from `kernels/`, and the judge does not see them; `delivery check`
// compares them with NumPy as it does the rest of the binding. They are
// counted like kernels so that report() and the self-test of install() can
// show and prove them.
typedef enum {
    HK_ARGMAX_F32, HK_ARGMAX_F64, HK_ARGMIN_F32, HK_ARGMIN_F64,
    HK_CLIP_F32, HK_CLIP_F64,
    HK_COMPRESS_F32, HK_COMPRESS_F64, HK_MASKFILL_F64, HK_MASKFILL_F32, HK_NONZERO_BOOL,
    HK_CUMSUM_I64, HK_CUMSUM_F32, HK_CUMSUM_F64, HK_CUMSUM_BOOL,
    HK_CAST_U8_F32, HK_SUM_U8, HK_COUNT_NONZERO_I64, HK_COUNT_NONZERO_F64,
    HK_HISTOGRAM_F64, HK_BINCOUNT_U8, HK_ISIN_I64,
    HK_SEARCHSORTED_F64, HK_SEARCHSORTED_RIGHT_F64, HK_INTERP_F64,
    HK_WHERE_F64, HK_CUMMAX_I64, HK_CUMFMAX_F64, HK_FMAX_REDUCE_F64, HK_ANY_ROWS_BOOL,
    HK_BINCOUNT_I16, HK_BINCOUNT_I64,
    HK_BINCOUNT_WEIGHTS_I64, HK_BINCOUNT_WEIGHTS_I32, HK_BINCOUNT_WEIGHTS_I16, HK_BINCOUNT_WEIGHTS_U8,
    HK_UNIQUE_I64, HK_UNIQUE_I32,
    HK_ARGSORT_F64, HK_ARGSORT_I64, HK_ARGSORT_U64,
    HK_ARGSORT_F32, HK_ARGSORT_I32, HK_ARGSORT_U32,
    // The argsort kernels again, counted apart for the other calls they
    // serve: np.sort(x, kind='stable') and each key of np.lexsort (sort_stable.c).
    HK_SORT_STABLE_F64, HK_SORT_STABLE_I64, HK_SORT_STABLE_U64,
    HK_SORT_STABLE_F32, HK_SORT_STABLE_I32, HK_SORT_STABLE_U32,
    HK_LEXSORT_F64, HK_LEXSORT_I64, HK_LEXSORT_U64,
    HK_LEXSORT_F32, HK_LEXSORT_I32, HK_LEXSORT_U32,
    HK_SEARCHSORTED_I64, HK_SEARCHSORTED_RIGHT_I64, HK_ANY_COLS_BOOL, HK_SUM_F32,
    HK_NONZERO_2D_BOOL, HK_SUM_F64, HK_ISIN_I32, HK_COMPRESS_U8, HK_COMPRESS_I16, HK_WHERE_F32,
    HK_SEARCHSORTED_F32, HK_SEARCHSORTED_RIGHT_F32,
    HK_FMIN_REDUCE_F64, HK_MAXIMUM_REDUCE_F64, HK_MINIMUM_REDUCE_F64, HK_FMAX_REDUCE_F32, HK_FMIN_REDUCE_F32,
    HK_CUMMAX_F64,
    HK_NANMEAN_F64, HK_NANVAR_F64,
    HK_UNIQUE_COUNTS_I64, HK_UNIQUE_INVERSE_I64,
    HK_UNIQUE_COUNTS_I32, HK_UNIQUE_INVERSE_I32,
    HK_UNIQUE_RADIX_I64, HK_UNIQUE_RADIX_I32,
    // np.arctan2 on float64: exact on ARM64, clean-room <= 1 ULP on both
    // architectures under install(inexact=True) (hook_loop.c).
    HK_ATAN2_F64, HK_ATAN2_INEXACT_F64,
    // np.cos, np.sin, np.exp, np.cbrt, np.tanh, np.log, np.log1p, np.tan, np.hypot
    // on float64: clean-room <= 1 ULP from exact on both architectures under
    // install(inexact=True) (hook_loop.c).
    HK_COS_INEXACT_F64, HK_SIN_INEXACT_F64, HK_EXP_INEXACT_F64, HK_CBRT_INEXACT_F64,
    HK_TANH_INEXACT_F64, HK_LOG_INEXACT_F64, HK_LOG1P_INEXACT_F64, HK_TAN_INEXACT_F64,
    HK_HYPOT_INEXACT_F64,
    // np.cos, np.sin, np.exp, np.log, np.tanh, np.arctan2 on float32:
    // clean-room <= 1 ULP from exact on both architectures under
    // install(inexact=True) (hook_loop.c, docs/float32-math-design.md).
    HK_COS_INEXACT_F32, HK_SIN_INEXACT_F32, HK_EXP_INEXACT_F32, HK_LOG_INEXACT_F32, HK_TANH_INEXACT_F32,
    HK_ARCTAN2_INEXACT_F32,
    // np.power / ** on float64: clean-room <= 1 ULP on both architectures under
    // install(inexact=True) (hook_loop.c, docs/power-design.md).
    HK_POW_INT_INEXACT_F64, HK_POW_INEXACT_F64,
    // scipy.special.{erf, erfc, expit} on float64 and float32: clean-room leaf
    // kernels on both architectures under install(inexact=True) (hook_loop.c,
    // docs/scipy-special-design.md).
    HK_ERF_INEXACT_F64, HK_ERFC_INEXACT_F64, HK_EXPIT_INEXACT_F64,
    HK_ERF_INEXACT_F32, HK_ERFC_INEXACT_F32, HK_EXPIT_INEXACT_F32,
    // np.fft.fft, ifft, rfft, irfft: clean-room Stockham radix-4/2, cross-column
    // batch, smooth 2-3-5, and single-precision leaf kernels on both
    // architectures under install(inexact=True) (fft.c).
    HK_FFT_INEXACT_C128, HK_IFFT_INEXACT_C128, HK_RFFT_INEXACT_F64, HK_IRFFT_INEXACT_C128,
    HK_FFT_COLS_INEXACT_C128, HK_IFFT_COLS_INEXACT_C128,
    HK_FFT_SMOOTH_INEXACT_C128, HK_IFFT_SMOOTH_INEXACT_C128,
    HK_RFFT_SMOOTH_INEXACT_F64, HK_IRFFT_SMOOTH_INEXACT_C128,
    HK_FFT_INEXACT_C64, HK_IFFT_INEXACT_C64, HK_RFFT_INEXACT_F32, HK_IRFFT_INEXACT_C64,
    HK_RFFT_COLS_INEXACT_F64, HK_IRFFT_COLS_INEXACT_C128,
    HK_FFT2_INEXACT_C128, HK_IFFT2_INEXACT_C128, HK_RFFT2_INEXACT_F64, HK_IRFFT2_INEXACT_C128,
    HK_FFT2_INEXACT_C64, HK_IFFT2_INEXACT_C64, HK_RFFT2_INEXACT_F32, HK_IRFFT2_INEXACT_C64,
    // One-dimensional np.nonzero on ARM64, in place of HK_NONZERO_BOOL, which
    // serves it on x86-64 (hook_method.c).
    HK_NONZERO_FROM_BOOL,
    // Served through bottleneck's functions, not NumPy's (hook_bottleneck.c).
    HK_NANMEAN_COLS_F64, HK_NANSTD_COLS_F64, HK_NANMIN_COLS_F64, HK_NANMAX_COLS_F64,
    HK_NANMEAN_ROWS_F64, HK_NANSTD_ROWS_F64, HK_NANMIN_ROWS_F64, HK_NANMAX_ROWS_F64,
    HK_NANMEAN_ALL_F64, HK_NANSTD_ALL_F64, HK_NANMIN_ALL_F64, HK_NANMAX_ALL_F64,
    // Built into the binding.
    HK_CLIP_I64, HK_ROUND_F64, HK_MEDIAN_F64, HK_MEDIAN_F32, HK_QUANTILE_F64, HK_QUANTILE_F32,
    HK_PERCENTILE_F64, HK_PERCENTILE_F32, HK_NANMEDIAN_F64,
    HK_CUMSUM_ROWS_F64, HK_CUMPROD_ROWS_F64, HK_CUMMAX_ROWS_F64, HK_CUMFMAX_ROWS_F64,
    HK_ARGMAX_ROWS_F32, HK_ARGMAX_ROWS_F64, HK_ARGMIN_ROWS_F32, HK_ARGMIN_ROWS_F64,
    HK_SORT_ROWS_F64, HK_SORT_ROWS_I64, HK_ARGSORT_ROWS_F64, HK_ARGSORT_ROWS_I64,
    HK_ADD_INPLACE_F64, HK_SUBTRACT_INPLACE_F64, HK_ADD_INPLACE_F32, HK_SUBTRACT_INPLACE_F32,
    HK_MULTIPLY_INPLACE_F64, HK_DIVIDE_INPLACE_F64,
    HK_LESS_F64, HK_LESS_EQUAL_F64, HK_GREATER_F64, HK_GREATER_EQUAL_F64, HK_EQUAL_F64, HK_NOT_EQUAL_F64,
    HK_SUM_ROWS_F64, HK_SUM_ROWS_F32,
    // x % c on float64 with a number for c, ARM64 only (hook_loop.c).
    HK_REMAINDER_F64,
    // The gather of a[idx] and np.take, counted by the size of the array's
    // elements: 4 bytes (float32, int32, uint32) or 8 (float64, int64,
    // uint64). In hook_index.c.
    HK_TAKE_32, HK_TAKE_64,
    // np.take_along_axis on contiguous 4- or 8-byte arrays with integer
    // indices, in hook_function.c.
    HK_TAKE_ALONG_AXIS_32, HK_TAKE_ALONG_AXIS_64,
    // x[mask] = array_v for 4- or 8-byte arrays and 1D value arrays, in
    // hook_index.c.
    HK_MASKSCATTER_32, HK_MASKSCATTER_64,
    HK_SCATTER_F64, HK_SCATTER_F32,
    // np.searchsorted on a sorted array of a few elements, such as bin
    // edges, answered by counting on ARM64, both sides (hook_method.c).
    HK_SEARCHSORTED_EDGES_F64, HK_SEARCHSORTED_EDGES_F32, HK_SEARCHSORTED_EDGES_I64,
    // Not a loop of the binding's own: NumPy's inner loops, called directly
    // for elementwise ufunc calls on small arrays (hook_ufunc.c).
    HK_UFUNC_LANE,
    // Calls whose cost is NumPy's Python wrapper, answered without it
    // (hook_function.c): np.nanargmax by the argmax kernels, np.mean by
    // sum_f64 and np.flatnonzero by nonzero_from_bool, each counted apart from
    // the kernel's own calls; and np.ix_ by a loop of the binding's own.
    HK_NANARGMAX_F32, HK_NANARGMAX_F64, HK_MEAN_F64, HK_MEAN_F32, HK_VAR_F64, HK_VAR_F32, HK_STD_F64, HK_STD_F32,
    HK_FLATNONZERO_BOOL, HK_IX_I64,
    // Short-array loops of the binding's own for calls whose compiled C is
    // already at the processor's limit, so that no kernel has anything to
    // add: np.sum on int64 (hook_function.c), and float64 to float32 and
    // int16 to int64 casts by astype (hook_method.c).
    HK_SUM_I64, HK_CAST_F64_F32, HK_CAST_I16_I64,
    // The argsort kernels serving np.argsort of the default kind, counted
    // apart from the stable kinds: an array with no two equal elements has one
    // sorted order, which the stable sort is (sort_stable.c).
    HK_ARGSORT_DEFAULT_F64, HK_ARGSORT_DEFAULT_I64, HK_ARGSORT_DEFAULT_U64,
    HK_ARGSORT_DEFAULT_F32, HK_ARGSORT_DEFAULT_I32, HK_ARGSORT_DEFAULT_U32,
    // The int64 argsort kernel serving np.argsort of datetime64 and
    // timedelta64, of the stable kinds and of the default kind, on keys whose
    // order puts NaT last (HK_KEYS_TIME).
    HK_ARGSORT_DATETIME, HK_ARGSORT_TIMEDELTA, HK_ARGSORT_DEFAULT_DATETIME, HK_ARGSORT_DEFAULT_TIMEDELTA,
    // numpy.random.Generator.standard_normal (float64/float32), normal (float64),
    // random (float64/float32), uniform (float64), standard_exponential
    // (float64/float32), exponential (float64), and integers on PCG64
    // (hook_random.c).
    HK_STANDARD_NORMAL_F64, HK_STANDARD_NORMAL_F32, HK_NORMAL_F64, HK_RANDOM_F64, HK_RANDOM_F32,
    HK_UNIFORM_F64, HK_STANDARD_EXPONENTIAL_F64, HK_STANDARD_EXPONENTIAL_F32, HK_EXPONENTIAL_F64,
    HK_INTEGERS_I64, HK_INTEGERS_I32, HK_INTEGERS_I16, HK_INTEGERS_I8,
    HK_INTEGERS_U64, HK_INTEGERS_U32, HK_INTEGERS_U16, HK_INTEGERS_U8, HK_INTEGERS_BOOL,
    // numpy.random.RandomState.random_sample and standard_normal on MT19937
    // (hook_random.c).
    HK_LEGACY_RANDOM_SAMPLE_F64, HK_LEGACY_STANDARD_NORMAL_F64,
    HK_KERNEL_COUNT
} hk_kernel;

// One entry per NumPy operation that has a hook. A call that reaches a hook
// and does not meet a kernel's conditions is counted here. The order is the
// order of hk_operation_names in module.c.
typedef enum {
    HK_OP_ARGMAX, HK_OP_ARGMIN, HK_OP_CLIP, HK_OP_COMPRESS, HK_OP_MASKFILL,
    HK_OP_NONZERO, HK_OP_CUMSUM, HK_OP_ASTYPE, HK_OP_SUM, HK_OP_COUNT_NONZERO,
    HK_OP_HISTOGRAM, HK_OP_BINCOUNT, HK_OP_ISIN, HK_OP_SEARCHSORTED, HK_OP_INTERP,
    HK_OP_WHERE, HK_OP_ACCUMULATE, HK_OP_REDUCEAT, HK_OP_ANY, HK_OP_ROUND, HK_OP_MEDIAN, HK_OP_QUANTILE, HK_OP_PERCENTILE,
    HK_OP_UNIQUE, HK_OP_ARGSORT, HK_OP_UFUNC, HK_OP_COMPARE, HK_OP_SORT, HK_OP_TAKE, HK_OP_TAKE_ALONG_AXIS, HK_OP_NANMEAN, HK_OP_NANVAR, HK_OP_SCATTER, HK_OP_LEXSORT,
    HK_OP_NANARGMAX, HK_OP_MEAN, HK_OP_VAR, HK_OP_STD, HK_OP_FLATNONZERO, HK_OP_IX,
    HK_OP_FFT, HK_OP_IFFT, HK_OP_RFFT, HK_OP_IRFFT,
    HK_OP_FFT2, HK_OP_IFFT2, HK_OP_RFFT2, HK_OP_IRFFT2,
    // bottleneck's functions: a call counted here was left to bottleneck.
    HK_OP_BN_NANMEAN, HK_OP_BN_NANSTD, HK_OP_BN_NANMIN, HK_OP_BN_NANMAX, HK_OP_BN_NANMEDIAN,
    // numpy.random.Generator.standard_normal, normal, random, uniform,
    // standard_exponential, exponential, and integers (hook_random.c).
    HK_OP_STANDARD_NORMAL, HK_OP_NORMAL, HK_OP_RANDOM, HK_OP_UNIFORM, HK_OP_STANDARD_EXPONENTIAL,
    HK_OP_EXPONENTIAL, HK_OP_INTEGERS,
    // numpy.random.RandomState.random_sample and standard_normal (hook_random.c).
    HK_OP_LEGACY_RANDOM_SAMPLE, HK_OP_LEGACY_STANDARD_NORMAL,
    HK_OPERATION_COUNT
} hk_operation;

// Calls a kernel took, and calls passed on to NumPy.
//
// NumPy runs inner loops with the interpreter lock released, so two threads
// can be inside a hook at once and the counters must be atomic objects. They
// are updated by a separate load and store, not by an atomic add: an atomic
// add costs several nanoseconds on every call that passes through a hook,
// which is more than the rest of a fallback. The price is that two threads
// counting the same thing at the same instant can lose one of the two
// counts. These are statistics for report(), and install()'s self-test,
// which does depend on them, runs on one thread.
extern _Atomic uint64_t hk_taken[HK_KERNEL_COUNT];
extern _Atomic uint64_t hk_passed[HK_OPERATION_COUNT];

// Add one to a counter. See above for why this is not an atomic add.
static inline void hk_count(_Atomic uint64_t *counter) {
    atomic_store_explicit(counter, atomic_load_explicit(counter, memory_order_relaxed) + 1, memory_order_relaxed);
}

// ---------------------------------------------------------------- profiling
//
// While hotkernels.profile() runs, the binding records why it left each call
// to NumPy: the place in its source of each condition the call did not meet
// (profile.c, docs/profile-design.md). Every `return NULL;` and
// `return false;` of the hook files is written HK_DECLINE(NULL) or
// HK_DECLINE(false), which notes its file and line in a short trail of the
// calling thread before it returns. hk_take and hk_pass then hand the trail to
// profile.c and start a new one; hk_pass adds its own place when the trail is
// empty. A hook that hands a call on to NumPy's code, where a ufunc loop's hook
// may still take it, counts it with hk_pass_through instead, and a loop's
// hook that leaves a call without counting it notes the place with HK_LEAVE.
//
// When no profile runs, each of these costs one load of `hk_profiling` and a
// branch that is not taken, on paths that already return or count: under a
// nanosecond, which the design document measures. The work itself is kept out
// of line, in profile.c, so that the hooks' own code is unchanged.

// True while a profile runs. Written by Python with the interpreter lock held;
// read without it, by hooks that run without it, hence atomic. A relaxed
// load is a plain load on ARM64 and x86-64.
extern _Atomic bool hk_profiling;

// Whether a profile runs, with the branch marked as the unlikely one.
#define HK_PROFILING() __builtin_expect(atomic_load_explicit(&hk_profiling, memory_order_relaxed), 0)

// The name of the source file a decline is in, without its directory, so that
// a report holds no path of the machine it was built on. clang and GCC 12 and
// later have __FILE_NAME__; with an older compiler profile.c strips the path.
#ifdef __FILE_NAME__
#define HK_FILE_NAME __FILE_NAME__
#else
#define HK_FILE_NAME __FILE__
#endif

// Out of line, in profile.c.
void hk_note_decline(const char *file, int line);
void hk_note_leave(const char *file, int line);
void hk_profile_take(hk_kernel k);
void hk_profile_pass(hk_operation op, const char *file, int line);
uint64_t hk_profile_hand_over(void);
void hk_profile_handed_back(uint64_t outcomes, hk_operation op, const char *file, int line);

// The module's functions for the profiler, in profile.c; module.c lists them.
PyObject *hk_binding_set_profiling(PyObject *module, PyObject *flag);
PyObject *hk_binding_profile_mark(PyObject *module, PyObject *unused);
PyObject *hk_binding_profile_outcome(PyObject *module, PyObject *unused);
PyObject *hk_binding_profile_passes(PyObject *module, PyObject *unused);

// Kernel and operation names, in the order of hk_kernel and hk_operation.
// Defined in module.c.
extern const char *const hk_kernel_names[HK_KERNEL_COUNT];
extern const char *const hk_operation_names[HK_OPERATION_COUNT];

// Return `value` from a hook's function that declines a call, noting where,
// while a profile runs. A `return` of the same value in every other respect.
#define HK_DECLINE(value)                                                   \
    do {                                                                    \
        if (HK_PROFILING()) hk_note_decline(HK_FILE_NAME, __LINE__);        \
        return value;                                                       \
    } while (0)

// Record that kernel `k` handled a call.
static inline void hk_take(hk_kernel k) {
    hk_count(&hk_taken[k]);
    if (HK_PROFILING()) hk_profile_take(k);
}

// Record that a call to operation `op` reached a hook and went to NumPy, at
// `file` and `line`. Called through hk_pass, below.
static inline void hk_pass_at(hk_operation op, const char *file, int line) {
    hk_count(&hk_passed[op]);
    if (HK_PROFILING()) hk_profile_pass(op, file, line);
}

// Record that a call to operation `op` reached a hook and went to NumPy. A
// macro, so that a profile learns where: a hook whose own test sends a call to
// NumPy before any HK_DECLINE has run is known by the place of its hk_pass.
#define hk_pass(op) hk_pass_at((op), HK_FILE_NAME, __LINE__)

// Count a call to operation `op` as left to NumPy and hand it on, as `call`,
// an expression that makes NumPy's call; the value is `call`'s. NumPy's code
// may reach a hook further in, a ufunc loop's, that takes the call or leaves
// it with a reason of its own. While a profile runs, that hook's outcome is
// the call's, and this hook's trail and place are recorded only when no hook
// further in counted the call. report() counts the pass as hk_pass does. A
// statement expression, which clang and GCC both have.
#define hk_pass_through(op, call)                                                         \
    ({                                                                                    \
        hk_count(&hk_passed[op]);                                                         \
        const bool hk_watching_ = HK_PROFILING();                                         \
        const uint64_t hk_outcomes_ = hk_watching_ ? hk_profile_hand_over() : 0;          \
        __typeof__(call) hk_result_ = (call);                                             \
        if (hk_watching_) hk_profile_handed_back(hk_outcomes_, (op), HK_FILE_NAME, __LINE__); \
        hk_result_;                                                                       \
    })

// Note, while a profile runs, that a ufunc loop's hook leaves a call to NumPy
// here without counting it. The hook that handed the call on to NumPy counts
// it (hk_pass_through), and the place noted here ends that call's trail. A
// call no hook handed on, such as np.arctan2.reduce, is counted by none, and
// its place is not noted, so that it does not join the next call's trail.
#define HK_LEAVE()                                                              \
    do {                                                                        \
        if (HK_PROFILING()) hk_note_leave(HK_FILE_NAME, __LINE__);              \
    } while (0)

// One Python call of argmax or argmin that NumPy may split into many calls of
// the type slot, one per row. The method hook sets `active` before it hands
// a float32 or float64 array on to NumPy; while it is set the slot hook
// records here what it did with each row instead of counting, and the method
// hook counts the whole call once when NumPy returns. One per thread: NumPy
// runs the slot on the calling thread with the interpreter lock released,
// while other threads may be in calls of their own. See
// docs/argmax-rows-design.md.
typedef struct {
    // True while a method hook waits for NumPy to return.
    bool active;
    // True when the slot took a kernel for at least one row.
    bool taken;
    // The kernel the slot took. Every row of one call has the same length,
    // so it is the same kernel for all of them.
    hk_kernel slot_kernel;
} hk_argext_call;

extern _Thread_local hk_argext_call hk_argext_mark;

// True when install(inexact=True) was given: kernels that are not
// bit-identical to NumPy may then take calls.
extern bool hk_inexact;

// -------------------------------------------------------------- the checks

// Keeps a function out of line. A hook's first lines run on every call NumPy
// receives, most of which no kernel takes. If the compiler folds the work of
// taking a kernel into the hook, every call pays for that work's stack frame
// before the first test: saving registers and reserving the scratch buffer
// cost an index operation more than the hook's own test does. The work is
// therefore kept in functions of its own, marked with this.
#define HK_NOINLINE __attribute__((noinline))

// The largest magnitude up to which a double represents every integer, 2^53.
#define HK_EXACT_INT_LIMIT 9007199254740992LL

// The smallest double that a float32 conversion rounds to infinity:
// FLT_MAX plus half its ulp, 2^128 - 2^103. The tie rounds to even, and
// FLT_MAX's significand is odd, so the tie itself overflows.
#define HK_FLOAT32_OVERFLOW 3.4028235677973366e38

// The bit of a double that is set in a quiet NaN and clear in a signalling one.
#define HK_QUIET_NAN_BIT (1ULL << 51)

// Element count from which a hook releases the interpreter lock around a
// kernel. Below it, taking the lock back costs more than other threads gain.
#define HK_NOGIL_MIN_N 8192

// Largest scratch buffer, in bytes, a hook keeps on the stack. Above it the
// buffer comes from malloc.
#define HK_STACK_SCRATCH_BYTES 2048

// Size, in bytes, of the per-thread scratch buffer reused by sparse mask
// selections (x[mask], np.compress, np.extract, np.nonzero, np.where(mask),
// np.flatnonzero) to run the kernel directly without counting the mask first
// (issue 482 / docs/selection-count-design.md).
#define HK_SELECT_BUF_BYTES (1024u * 1024u)

// Return this thread's HK_SELECT_BUF_BYTES scratch buffer, allocating it on
// first use and registering it to be freed when the thread exits. Returns NULL
// if allocation fails, in which case the caller falls back to counting the
// mask first. In hook_index.c.
void *hk_select_buffer(void);

// Elements that may sit at any address. NumPy allows an array whose elements
// are not aligned to their size (a view at an odd byte offset), and most
// hooks take one, as the kernels accept any address. In C a load or store
// through a `double *` that is not aligned to 8 bytes is undefined, and so is
// a memcpy from one: a compiler may assume the alignment, as GCC does when it
// steps a loop to an aligned address before its vector loads, and on x86-64
// such a load faults. A pointer to one of these types tells the compiler the
// alignment is one byte, so a loop over a NumPy array's data reads through
// it. On ARM64 and x86-64 the loads are the same instructions either way.
// UndefinedBehaviorSanitizer found the loops that did not (issue 274).
typedef double hk_any_f64 __attribute__((aligned(1)));
typedef float hk_any_f32 __attribute__((aligned(1)));
typedef int64_t hk_any_i64 __attribute__((aligned(1)));
typedef uint64_t hk_any_u64 __attribute__((aligned(1)));
typedef int32_t hk_any_i32 __attribute__((aligned(1)));
typedef uint32_t hk_any_u32 __attribute__((aligned(1)));
typedef int16_t hk_any_i16 __attribute__((aligned(1)));
typedef uint16_t hk_any_u16 __attribute__((aligned(1)));
typedef npy_intp hk_any_intp __attribute__((aligned(1)));

// The ndarray type. NumPy's headers reach it through a table of pointers; it
// is kept here so that the test made on every hooked call is one comparison.
extern PyTypeObject *hk_ndarray_type;

// True when `obj` is exactly an ndarray, not an instance of a subclass.
static inline bool hk_is_plain_array(PyObject *obj) {
    return Py_TYPE(obj) == hk_ndarray_type;
}

// True when `obj` is exactly an ndarray, not a subclass, holding elements of
// NumPy type `type_num` in native byte order as one C-contiguous run with at
// least one dimension. A kernel can then treat its data as a flat buffer of
// PyArray_SIZE elements. Alignment is not required: the kernels accept
// unaligned buffers.
static inline bool hk_is_flat(PyObject *obj, int type_num) {
    if (!hk_is_plain_array(obj)) return false;
    PyArrayObject *a = (PyArrayObject *)obj;
    return PyArray_TYPE(a) == type_num && PyArray_ISNOTSWAPPED(a) &&
           PyArray_NDIM(a) >= 1 && PyArray_IS_C_CONTIGUOUS(a);
}

// As hk_is_flat, and also a zero-dimensional array, which holds one element
// and is always contiguous.
static inline bool hk_is_flat_or_0d(PyObject *obj, int type_num) {
    if (!hk_is_plain_array(obj)) return false;
    PyArrayObject *a = (PyArrayObject *)obj;
    return PyArray_TYPE(a) == type_num && PyArray_ISNOTSWAPPED(a) && PyArray_IS_C_CONTIGUOUS(a);
}

// As hk_is_flat, and one-dimensional.
static inline bool hk_is_flat_1d(PyObject *obj, int type_num) {
    return hk_is_flat(obj, type_num) && PyArray_NDIM((PyArrayObject *)obj) == 1;
}

// True when `obj` is exactly an ndarray, not a subclass, of booleans with two
// dimensions: the arrays whose any(axis=1) and any(axis=0) have a kernel.
// Byte order and layout are left to the hook to test.
static inline bool hk_is_bool_matrix(PyObject *obj) {
    return hk_is_plain_array(obj) && PyArray_TYPE((PyArrayObject *)obj) == NPY_BOOL &&
           PyArray_NDIM((PyArrayObject *)obj) == 2;
}

// True when `axis` names the last axis of a two-dimensional array as a
// Python int: 1 or -1. None, a tuple, a bool and NumPy integers are NumPy's
// to interpret.
static inline bool hk_is_last_axis(PyObject *axis) {
    if (!PyLong_CheckExact(axis)) return false;
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 1 || value == -1);
}

// True when `axis` names the first axis of a two-dimensional array as a
// Python int: 0 or -2. Anything else, a bool among them, is NumPy's to
// interpret.
static inline bool hk_is_first_axis(PyObject *axis) {
    if (!PyLong_CheckExact(axis)) return false;
    int overflow = 0;
    const long value = PyLong_AsLongAndOverflow(axis, &overflow);
    return overflow == 0 && (value == 0 || value == -2);
}

// True when two arrays have the same number of dimensions and the same
// length along each.
static inline bool hk_same_shape(PyArrayObject *a, PyArrayObject *b) {
    const int dimensions = PyArray_NDIM(a);
    if (dimensions != PyArray_NDIM(b)) return false;
    const npy_intp *a_shape = PyArray_DIMS(a), *b_shape = PyArray_DIMS(b);
    for (int i = 0; i < dimensions; i++) {
        if (a_shape[i] != b_shape[i]) return false;
    }
    return true;
}

// True when the `a_bytes` bytes at `a` and the `b_bytes` bytes at `b` share
// no byte.
static inline bool hk_disjoint(const char *a, size_t a_bytes, const char *b, size_t b_bytes) {
    return a + a_bytes <= b || b + b_bytes <= a;
}

// True when any of the `n` doubles at `values` is a NaN. A NaN is the only
// value that differs from itself, and OR-ing the comparisons leaves a loop the
// compiler turns into vector code: about 0.13 ns per element.
static inline bool hk_has_nan(const hk_any_f64 *values, size_t n) {
    bool seen = false;
    for (size_t i = 0; i < n; i++) seen |= values[i] != values[i];
    return seen;
}

// Code that runs only for a kernel may use the instructions the kernels need.
// The x86-64 kernels are written for the x86-64-v3 level, and install()
// refuses a processor without it, so such a function may be compiled for
// AVX2, which the rest of the binding, compiled for any x86-64, is not. Such
// a function is not inlined into a caller compiled for any x86-64, so it is
// one that loops over an array. ARM64 has one level and needs no attribute.
#if defined(__x86_64__)
#define HK_TARGET_KERNEL_LEVEL __attribute__((target("avx2")))
#else
#define HK_TARGET_KERNEL_LEVEL
#endif

// The number of non-zero bytes among the `n` at `mask`: the size of the
// result of a selection, and the answer of np.sum on a boolean array. Any
// byte from 1 to 255 counts as 1, as NumPy counts True. In hook_index.c.
HK_TARGET_KERNEL_LEVEL size_t hk_mask_count_nonzero(const uint8_t *mask, size_t n);

#if defined(__aarch64__)

// Doubles per block of the ARM64 pre-test in hook_method.c: 256 bytes. A block
// the pre-test cannot clear is read again by the test per element.
#define HK_GUARD_BLOCK 32

// The top 16 bits of each of the 32 doubles at `x` into `top`: the sign, the
// exponent, and the top four bits of the fraction, the quiet bit of a NaN
// among them. Element 8k + j of the block is lane j of top[k]. Two unzips
// gather them: of the high 32-bit words of four elements, then of the high
// halves of those. Three instructions per eight elements, where a test of the
// whole 64 bits takes at least two per two.
static inline void hk_top_halves(const hk_any_f64 *x, uint16x8_t top[4]) {
    for (int k = 0; k < 4; k++) {
        const uint32x4_t a = vreinterpretq_u32_f64(vld1q_f64(x + 8 * k));
        const uint32x4_t b = vreinterpretq_u32_f64(vld1q_f64(x + 8 * k + 2));
        const uint32x4_t c = vreinterpretq_u32_f64(vld1q_f64(x + 8 * k + 4));
        const uint32x4_t d = vreinterpretq_u32_f64(vld1q_f64(x + 8 * k + 6));
        top[k] = vuzp2q_u16(vreinterpretq_u16_u32(vuzp2q_u32(a, b)), vreinterpretq_u16_u32(vuzp2q_u32(c, d)));
    }
}

#endif

// Clear the floating-point status flags a kernel may have set. NumPy's own
// loops leave none behind, and a kernel's vmaxpd sets the invalid-operation
// flag for every NaN operand, quiet ones included. On x86-64 the kernels use
// only SSE and AVX instructions, whose flags are the low six bits of MXCSR,
// and the register is written only when one is set: about 1 ns, where the C
// library's feclearexcept, which also saves and reloads the x87 state, takes
// about 46 ns (Intel Core i5-14600KF), a fifth of a call on 16 elements.
static inline void hk_clear_float_flags(void) {
#if defined(__x86_64__)
    // The six exception flags of MXCSR: invalid, denormal, divide by zero,
    // overflow, underflow and precision.
    const unsigned int flags = 0x3f;
    const unsigned int csr = _mm_getcsr();
    if (csr & flags) _mm_setcsr(csr & ~flags);
#else
    feclearexcept(FE_ALL_EXCEPT);
#endif
}

// Clear the four floating-point status flags NumPy reports (invalid
// operation, divide by zero, overflow, underflow) and leave the others.
// After np.sum, NumPy leaves these four clear and the inexact flag as its
// additions left it, set or not; a kernel that makes the same additions sets
// the same inexact flag. The status register is written only when one of the
// four is set.
static inline void hk_clear_reported_float_flags(void) {
#if defined(__x86_64__)
    // MXCSR's flags for invalid (0x01), divide by zero (0x04), overflow
    // (0x08) and underflow (0x10). The denormal flag (0x02) is left, as
    // NumPy's feclearexcept leaves it: it is not one of fenv.h's flags.
    const unsigned int reported = 0x1d;
    const unsigned int csr = _mm_getcsr();
    if (csr & reported) _mm_setcsr(csr & ~reported);
#elif defined(__aarch64__)
    // IOC, DZC, OFC and UFC: bits 0 to 3 of FPSR.
    const uint64_t reported = 0xf;
    uint64_t fpsr;
    __asm__ volatile("mrs %0, fpsr" : "=r"(fpsr) : : "memory");
    if (fpsr & reported) __asm__ volatile("msr fpsr, %0" : : "r"(fpsr & ~reported) : "memory");
#else
    feclearexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
#endif
}

// True when a floating-point exception that NumPy reports, as a warning or an
// error by np.errstate, has been raised since the flags were last cleared:
// invalid operation, divide by zero, overflow or underflow. NumPy ignores the
// precision flag and, on x86-64, the denormal flag. On x86-64 only MXCSR is
// read, which holds the flags of every SSE and AVX instruction, the only kind
// the binding's own float code uses: one instruction, where the C library's
// fetestexcept also reads the x87 state.
static inline bool hk_float_flags_reported(void) {
#if defined(__x86_64__)
    // MXCSR's flags for invalid (0x01), divide by zero (0x04), overflow
    // (0x08) and underflow (0x10).
    const unsigned int reported = 0x1d;
    return (_mm_getcsr() & reported) != 0;
#else
    return fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW) != 0;
#endif
}

// True when the calling thread has flush-to-zero or denormals-are-zero mode
// enabled: MXCSR.FTZ (bit 15, 0x8000) or MXCSR.DAZ (bit 6, 0x0040) on x86-64,
// or FPCR.FZ (bit 24) on ARM64. Hooks and helpers that inspect float bits with
// integer instructions, rely on exact -0.0 bit checks, or otherwise diverge
// from NumPy on subnormals fall back to NumPy when this returns true. One
// control-register read (~1 cycle) on the normal path.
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

// Convert a Python float or a Python int to a double, as NumPy does when such
// a value is stored into a float64 array: an int is rounded to the nearest
// double. Returns false, with no exception set, for anything else, including
// bool, NumPy scalars, and an int too large for a double.
static inline bool hk_as_double(PyObject *obj, double *out) {
    if (PyFloat_CheckExact(obj)) {
        *out = PyFloat_AS_DOUBLE(obj);
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        const double v = PyLong_AsDouble(obj);
        if (v == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        *out = v;
        return true;
    }
    return false;
}

// As hk_as_double, but an int is accepted only when a double holds it
// exactly, so that arithmetic on the double and on the int cannot differ.
static inline bool hk_as_exact_double(PyObject *obj, double *out) {
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (overflow != 0 || v < -HK_EXACT_INT_LIMIT || v > HK_EXACT_INT_LIMIT) return false;
        *out = (double)v;
        return true;
    }
    return hk_as_double(obj, out);
}

// The largest magnitude of a Python int stored into a float32 array that the
// binding converts itself: every int up to 2**24 is a float32 exactly, so no
// rounding rule is involved.
#define HK_EXACT_FLOAT32_INT_LIMIT (1LL << 24)

// Convert a Python float, a Python int of at most 2**24 in magnitude or an
// np.float32 to the float32 NumPy stores for it in a float32 array. A Python
// float is rounded once, to nearest, as NumPy's cast does, and taken only when
// it is a quiet NaN, an infinity or a zero, or rounds to a normal float32: a finite
// value that overflows makes NumPy warn (or raise, under np.errstate), and one
// that underflows sets a flag the binding would leave behind. Returns false,
// with no exception set, for anything else, including bool, np.float64 and the
// other NumPy scalars: NumPy converts those by its own rules.
static inline bool hk_as_float32(PyObject *obj, float *out) {
    if (Py_IS_TYPE(obj, &PyFloat32ArrType_Type)) {
        *out = PyArrayScalar_VAL(obj, Float32);
        return true;
    }
    if (PyFloat_CheckExact(obj)) {
        const double v = PyFloat_AS_DOUBLE(obj);
        if (isnan(v)) {
            // A signalling NaN raises the invalid flag in the conversion,
            // and is NumPy's; a quiet one keeps its sign and the top of its
            // payload, as in NumPy's cast.
            uint64_t bits;
            memcpy(&bits, &v, sizeof bits);
            if ((bits & HK_QUIET_NAN_BIT) == 0) return false;
            *out = (float)v;
            return true;
        }
        if (v == 0.0 || isinf(v)) {
            *out = (float)v;
            return true;
        }
        // Rounding is decided on the magnitude, so that no overflow or
        // underflow flag is raised by the conversion itself: a value that
        // rounds to FLT_MAX or below is at most FLT_MAX plus half an ulp of it.
        const double magnitude = fabs(v);
        if (magnitude < (double)FLT_MIN || magnitude >= HK_FLOAT32_OVERFLOW) return false;
        *out = (float)v;
        return true;
    }
    if (PyLong_CheckExact(obj)) {
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return false;
        }
        if (v < -HK_EXACT_FLOAT32_INT_LIMIT || v > HK_EXACT_FLOAT32_INT_LIMIT) return false;
        *out = (float)v;
        return true;
    }
    return false;
}

// Convert an np.int32 or a Python int that fits int32 to an int32. Returns
// false, with no exception set, for anything else: a Python int outside int32,
// which NumPy refuses with OverflowError, bool, a float, and the other NumPy
// integers, which NumPy converts by its own rules.
static inline bool hk_as_int32(PyObject *obj, int32_t *out) {
    if (Py_IS_TYPE(obj, &PyInt32ArrType_Type)) {
        *out = PyArrayScalar_VAL(obj, Int32);
        return true;
    }
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    if (v < INT32_MIN || v > INT32_MAX) return false;
    *out = (int32_t)v;
    return true;
}

// Convert an np.int64 or a Python int that fits int64 to an int64. Returns
// false, with no exception set, for anything else, including bool, the other
// NumPy integers and a Python int outside int64: NumPy converts those by its
// own rules.
static inline bool hk_as_int64(PyObject *obj, int64_t *out) {
    if (Py_IS_TYPE(obj, &PyInt64ArrType_Type)) {
        *out = PyArrayScalar_VAL(obj, Int64);
        return true;
    }
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    *out = (int64_t)v;
    return true;
}

// Release the interpreter lock for the block that follows when `n` elements
// are enough to be worth it. HK_END_NOGIL takes it back.
#define HK_BEGIN_NOGIL(n) \
    PyThreadState *hk_saved_thread = (n) >= HK_NOGIL_MIN_N ? PyEval_SaveThread() : NULL;
#define HK_END_NOGIL \
    if (hk_saved_thread) PyEval_RestoreThread(hk_saved_thread);

// -------------------------------------------------- shared worker thread pool

// Exported by `hotkernels._pool._C_API`; NULL if unavailable (falls back to 1 thread).
extern const hk_pool_api *hk_pool;
// Configured worker thread count (1 = single-threaded default).
extern _Atomic int hk_threads;
// Optional test override for per-family parallel minimum element count (0 = family default).
extern _Atomic npy_intp hk_parallel_threshold_override;

// Per-family parallel dispatch thresholds and minimum chunk sizes.
#define HK_PAR_MIN_MATH_F64 16384u
#define HK_PAR_CHUNK_MATH_F64 4096u
#define HK_PAR_MIN_MATH_F32 32768u
#define HK_PAR_CHUNK_MATH_F32 8192u
#define HK_PAR_MIN_REDUCE 65536u
#define HK_PAR_CHUNK_REDUCE 16384u
#define HK_PAR_MIN_REDUCE_1D 262144u
#define HK_PAR_MIN_SORT 262144u
#define HK_PAR_CHUNK_SORT 8192u
#define HK_PAR_SORT_MAX_THREADS 16
#define HK_PAR_MIN_FFT 32768u
#define HK_PAR_CHUNK_FFT 8192u
#define HK_PAR_MIN_SEARCH 32768u
#define HK_PAR_CHUNK_SEARCH 8192u
#define HK_PAR_MIN_INTERP 32768u
#define HK_PAR_CHUNK_INTERP 8192u
// Random draws count PCG64 words: one float64 or two float32 each.
#define HK_PAR_MIN_RANDOM 262144u
#define HK_PAR_CHUNK_RANDOM 65536u

// Return the configured thread count (relaxed load; 1 on default single-threaded runs).
static inline int hk_threads_configured(void) {
    return atomic_load_explicit(&hk_threads, memory_order_relaxed);
}

// Choose how many threads (1..cfg) should run a call of `total` work items split
// across `units` independent chunks, using `default_min` and `min_chunk` unless
// `hk_parallel_threshold_override > 0`.
static inline int hk_choose_threads(size_t total, size_t units, size_t default_min, size_t min_chunk) {
    const int cfg = atomic_load_explicit(&hk_threads, memory_order_relaxed);
    if (__builtin_expect(cfg <= 1, 1)) return 1;
    if (units < 2 || hk_pool == NULL) return 1;
    const npy_intp ov = atomic_load_explicit(&hk_parallel_threshold_override, memory_order_relaxed);
    const size_t min_el = ov > 0 ? (size_t)ov : default_min;
    if (total < min_el) return 1;
    size_t chunk = min_chunk;
    if (ov > 0) {
        const size_t cap = (size_t)ov / 4u;
        const size_t ov_chunk = cap > 0 ? cap : 1u;
        if (ov_chunk < chunk) chunk = ov_chunk;
    }
    if (chunk == 0) chunk = 1u;
    size_t n = (size_t)cfg;
    if (n > units) n = units;
    const size_t by_size = total / chunk;
    if (by_size < n) n = by_size;
    return n < 2u ? 1 : (int)n;
}

// Partition `[0, total)` across `n_threads` workers aligned to `align` elements
// to avoid false sharing across cache lines.
static inline void hk_split_range(size_t total, size_t align, int tid, int n_threads,
                                  size_t *start, size_t *end) {
    if (align <= 1u || total < align * (size_t)n_threads) {
        *start = (total * (size_t)tid) / (size_t)n_threads;
        *end = (total * (size_t)(tid + 1)) / (size_t)n_threads;
        return;
    }
    const size_t blocks = (total + align - 1u) / align;
    const size_t b0 = (blocks * (size_t)tid) / (size_t)n_threads;
    const size_t b1 = (blocks * (size_t)(tid + 1)) / (size_t)n_threads;
    size_t s = b0 * align;
    size_t e = b1 * align;
    if (s > total) s = total;
    if (e > total) e = total;
    *start = s;
    *end = e;
}

// Dispatch across the shared pool when the caller has ALREADY released the GIL.
static inline int hk_pool_dispatch_nogil(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    if (hk_pool == NULL || n_threads <= 1) {
        hk_hw_flags_clear();
        fn(0, 1, ctx);
        const unsigned int hw = hk_hw_flags_read();
        if (hw != 0) hk_hw_flags_clear();
        if (out_hw != NULL) *out_hw = hw;
        return 0;
    }
    return hk_pool->dispatch_nogil(n_threads, fn, ctx, out_hw);
}

// True when the calling thread currently holds an active Python thread state
// (holds the GIL, or is attached on free-threaded builds). Unlike
// `PyGILState_Check()`, this stays accurate after any sub-interpreter has been
// created in the process (CPython disables `PyGILState_Check()` permanently
// once a sub-interpreter exists, making it always return 1).
static inline bool hk_has_thread_state(void) {
#if PY_VERSION_HEX >= 0x030D0000
    return PyThreadState_GetUnchecked() != NULL;
#else
    return _PyThreadState_UncheckedGet() != NULL;
#endif
}

// Dispatch across the shared pool, releasing the GIL only if currently held.
// Safe for both ufunc inner loops (where NumPy usually released the GIL) and
// small-threshold tests (where NumPy may still hold it), including after any
// sub-interpreter has existed in the process.
static inline int hk_pool_dispatch_auto(int n_threads, hk_pool_job_fn fn, void *ctx, unsigned int *out_hw) {
    PyThreadState *saved = hk_has_thread_state() ? PyEval_SaveThread() : NULL;
    const int rc = hk_pool_dispatch_nogil(n_threads, fn, ctx, out_hw);
    if (saved != NULL) PyEval_RestoreThread(saved);
    return rc;
}

// ----------------------------------------------- operations shared by hooks

// Each returns a new reference when a kernel took the call, and NULL with no
// exception set when the call does not meet the kernel's conditions and
// belongs to NumPy. None of them raises.
PyObject *hk_try_sum(PyObject *array);
PyObject *hk_try_argext(PyObject *array, bool want_max);

// General axis reductions (`sum`, `mean`, `var`, `std`) for plain, aligned,
// native-endian, C-contiguous float64 and float32 arrays along any single axis
// or contiguous tuple of axes, with optional keepdims and ddof. In
// reduce_axis.c; see docs/axis-reductions-design.md.
PyObject *hk_try_sum_axis(PyObject *array, PyObject *axis, PyObject *keepdims, PyObject *no_value);
PyObject *hk_try_mean_axis(PyObject *array, PyObject *axis, PyObject *keepdims, PyObject *no_value);
PyObject *hk_try_var_axis(PyObject *array, PyObject *axis, PyObject *ddof, PyObject *keepdims, PyObject *no_value);
PyObject *hk_try_std_axis(PyObject *array, PyObject *axis, PyObject *ddof, PyObject *keepdims, PyObject *no_value);

// argmax or argmin along the last axis of a matrix, as the new
// one-dimensional np.intp array NumPy's `m.argmax(axis=1)` returns: the
// operation's kernel once per row for rows of at least ARGEXT_ROWS_KERNEL_COLS
// elements, and a loop of the binding's own (argmax_rows_f32 and the rest)
// for narrower ones. The caller has tested that the axis is 1 or -1 and that
// there is no other argument but an `out` of None; the array's type, shape and
// layout are tested here. In hook_function.c.
PyObject *hk_try_argext_rows(PyObject *array, bool want_max);

// The sort along the last axis of a matrix that a call of np.sort, m.sort or
// m.argsort asks for, from its arguments as bound (NULL when not given):
// `axis` absent or the Python int 1 or -1; `order` absent or None; `kind` the
// string 'quicksort', 'heapsort', 'stable' or 'mergesort' with `stable` absent
// or None, or `kind` absent or None and `stable` absent, None, True or False.
// Sets `sort_kind` to NumPy's kind and returns true, or returns false for any
// other call, which is NumPy's. In sort_rows.c.
bool hk_sort_rows_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable, NPY_SORTKIND *sort_kind);

// np.sort(m, axis=1), as the new matrix NumPy returns, for a plain C-ordered,
// aligned float64 or int64 matrix of 1 to 16 columns and at least one row:
// the loop sort_rows_f64 or sort_rows_i64, with the rows whose order is
// NumPy's to decide (a NaN, or zeros of both signs) sorted by NumPy. NULL,
// with no exception set, for any other array, and for a matrix with more
// than one such row in eight (and 64 more). In sort_rows.c.
PyObject *hk_try_sort_rows(PyObject *array, NPY_SORTKIND kind);

// m.sort(axis=1) in place, for the matrices of hk_try_sort_rows that are
// writeable. Returns 1 when done and 0 when the call is NumPy's; the matrix
// may then hold some rows already sorted as NumPy sorts them, which NumPy's
// sort leaves as they are. In sort_rows.c.
int hk_try_sort_rows_in_place(PyObject *array, NPY_SORTKIND kind);

// np.argsort(m, axis=1), as the new np.intp matrix NumPy returns, for the
// matrices of hk_try_sort_rows: the loop argsort_rows_f64 or
// argsort_rows_i64, with the rows whose order of equal elements is not known
// to be NumPy's argsorted by NumPy. NULL, with no exception set, for any other
// array, and for a matrix with more than one such row in eight (and 64
// more). In sort_rows.c.
PyObject *hk_try_argsort_rows(PyObject *array, NPY_SORTKIND kind);

// ------------------------------------- stable sorts of 64-bit keys (sort_stable.c)

// The element types the argsort kernels sort: float64, and the 64-bit
// integers. C's `long` and `long long` are two NumPy types each, and both are
// 64 bits on the platforms the kernels are built for. HK_KEYS_TIME is
// datetime64 and timedelta64 of any unit, for np.argsort only: 64-bit
// integers but for NaT, the int64 minimum, which NumPy sorts after every
// time. The int64 kernel sorts them on the key `x - 1`, wrapping, which
// turns NaT into the int64 maximum and keeps the order of every other value;
// the kernel is given NaT one above the largest time's key instead
// (hk_stable_argsort; docs/sort-design.md, "Times").
typedef enum {
    HK_KEYS_F64, HK_KEYS_I64, HK_KEYS_U64,
    HK_KEYS_F32, HK_KEYS_I32, HK_KEYS_U32,
    HK_KEYS_TIME, HK_KEYS_NONE
} hk_sort_keys;

// True when `keys` is one of the 32-bit element types (float32, int32, uint32).
static inline bool hk_sort_keys_is_32(hk_sort_keys keys) {
    return keys == HK_KEYS_F32 || keys == HK_KEYS_I32 || keys == HK_KEYS_U32;
}

// Element size in bytes for `keys`.
static inline size_t hk_sort_elem_size(hk_sort_keys keys) {
    return hk_sort_keys_is_32(keys) ? sizeof(uint32_t) : sizeof(uint64_t);
}

// Which kernel sorts elements of NumPy type `type_num`, or HK_KEYS_NONE.
// Datetimes are HK_KEYS_NONE: only the argsort takes them.
hk_sort_keys hk_sort_keys_of(int type_num);

// hk_sort_keys_of, and HK_KEYS_TIME for datetime64 and timedelta64: the keys
// of np.argsort.
hk_sort_keys hk_argsort_keys_of(int type_num);

// Below this many elements np.sort(x, kind='stable') is left to NumPy, which
// sorts short arrays by insertion. From Python on the Apple M1 Pro, NumPy
// 2.5.5, each call on another array of the same kind, int64 of the whole
// range took the kernel 0.93x of NumPy's time at 96 elements and was 1.12x
// faster at 128 and 1.72x at 256; float64 was faster from 64 elements
// (1.32x). On one array sorted over and over, where the branch predictor
// learns NumPy's timsort, int64 had looked level only at 160
// (docs/pool-timing-design.md). x86-64 was not measured and keeps 256. The
// limit is the argsort's (ARGSORT_MIN_N in hook_method.c). The hooks of
// np.sort and x.sort test it before they read any argument, so that a short
// array of the default kind, the common call, passes them at the cost of a
// few comparisons.
#if defined(__aarch64__)
#define HK_SORT_STABLE_MIN_N 128
#else
#define HK_SORT_STABLE_MIN_N 256
#endif

// What a look at the order of the keys means for a stable sort of them.
typedef enum {
    // The kernel sorts them.
    HK_STABLE_SORT,
    // In ascending order: the answer is the keys as they are.
    HK_STABLE_ASCENDING,
    // In strictly descending order: no two are equal, and the answer is the
    // keys in reverse.
    HK_STABLE_DESCENDING,
    // Nearly in order one way or the other: NumPy's timsort is quicker.
    HK_STABLE_LEAVE,
} hk_stable_plan;

// Look at the order of the `n` contiguous, aligned keys at `data`. An array
// is tested for descending order only when it is not in ascending order, so
// one whose elements are all equal is ascending.
hk_stable_plan hk_stable_look(hk_sort_keys keys, const void *data, npy_intp n);

// hk_stable_look, and for an array nearly in order (HK_STABLE_LEAVE) whether
// it is one long run with an element outside it that belongs far inside it,
// past the run's middle, into `spread`: NumPy's quicksort, the default kind,
// is slow on such an array, where its timsort is quick. False for any other
// plan, and for an array nearly in order by a few falls.
hk_stable_plan hk_stable_look_spread(hk_sort_keys keys, const void *data, npy_intp n, bool *spread);

// True when the kernels are defined for `n` elements (below 2^26).
bool hk_stable_fits(npy_intp n);

// The memory of one stable sort of `n` keys: a copy of the keys followed by
// the kernel's scratch output (3n words for 64-bit, 2n for 32-bit). NULL when
// it cannot be had. Freed with free().
uint64_t *hk_stable_memory(hk_sort_keys keys, npy_intp n);

// Copy the `n` elements of a one-dimensional array of `keys` elements, which
// lie `stride` bytes apart from `data`, to `copy`. An element may sit at an
// unaligned address, so each is moved as bytes.
void hk_stable_copy(hk_sort_keys keys, uint64_t *copy, const char *data, npy_intp stride, npy_intp n);

// Run the argsort kernel on the `n` keys at the start of `memory`, from
// hk_stable_memory. Returns where the indices that sort them stably are, in
// the same memory. Needs no interpreter lock. For HK_KEYS_TIME the keys are
// first turned into the int64 kernel's, in place: the memory then holds
// other bits, equal where the times were.
const int64_t *hk_stable_argsort(hk_sort_keys keys, uint64_t *memory, npy_intp n);

// True when the arguments of a sort or argsort of a one-dimensional array,
// as bound (NULL when not given), ask for a stable sort along its only axis
// and for nothing else: `axis` absent or the Python int -1 or 0; `order`
// absent or None; `kind` the string 'stable' or 'mergesort', NumPy's two
// names for its stable sort, with `stable` absent or None, or `kind` absent
// or None and `stable` True. NumPy reads only the first letter of `kind`, so
// 'Stable' and 'm' are stable sorts too; they are rare spellings and are left
// to it, as is every combination it rejects.
bool hk_stable_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable);

// True when the arguments of an argsort of a one-dimensional array, as bound,
// ask for NumPy's default kind along its only axis and for nothing else:
// `axis` and `order` as for hk_stable_kind; `kind` absent or None with
// `stable` absent, None or False, or `kind` the string 'quicksort', the name
// pandas passes, with `stable` absent or None.
bool hk_default_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable);

// The default kind is not stable, and NumPy's quicksort puts equal elements in
// an order of its own. Where no two elements are equal there is one sorted
// order, and the stable sort's answer is NumPy's; where two are, the call is
// NumPy's. Equal is NumPy's equal: neither sorts before the other, so -0.0
// and 0.0 are equal, and so are any two NaNs, whatever their signs and
// payloads. These two say whether two elements are.

// True when two of the `n` contiguous, aligned keys at `data`, sampled at
// HK_TIE_SAMPLE places an equal step apart from the first, are equal: the call certainly
// has ties, and is NumPy's before any sort. False says nothing for certain:
// the test may miss a tie in the sample, and hk_stable_sorted_ties decides.
bool hk_stable_sample_ties(hk_sort_keys keys, const void *data, npy_intp n);

// Elements hk_stable_sample_ties looks at.
#define HK_TIE_SAMPLE 1024

// True when two neighbours of the sorted order are equal: the keys at `data`
// taken in the order of the `n` indices `order` (sorted keys hold their equal
// elements side by side), or in the order they lie when `order` is NULL.
// Needs no interpreter lock.
bool hk_stable_sorted_ties(hk_sort_keys keys, const void *data, const int64_t *order, npy_intp n);

// np.sort(x, kind='stable') of a plain one-dimensional array `x` in native
// byte order whose elements the kernels sort, of any step: the new array
// NumPy returns, its elements gathered from a copy through the kernel's
// indices. NULL, with no exception set, when the call is NumPy's: fewer than
// HK_SORT_STABLE_MIN_N elements, or no memory. An array nearly in order is
// sorted here by NumPy's own sort, on the copy NumPy's np.sort would make,
// and counted as left to NumPy.
PyObject *hk_try_sort_stable(PyArrayObject *x, hk_sort_keys keys);

// x.sort(kind='stable') in place, for the arrays of hk_try_sort_stable that
// can be written and whose elements do not overlap. Returns 1 when done and
// 0 when the call is NumPy's, with `x` unchanged.
int hk_try_sort_stable_in_place(PyArrayObject *x, hk_sort_keys keys);

// One key of np.lexsort: sort the `n` indices `tosort` stably by the keys
// they point at in the `n` contiguous, aligned, native keys at `v`, as the
// element type's argsort function for the stable kind does. Returns false,
// with `tosort` unchanged, when the call is NumPy's: too few or too many
// elements, no memory, or keys nearly in order. Called with the interpreter
// lock released; touches no Python object.
bool hk_lexsort_key(hk_sort_keys keys, const void *v, npy_intp *tosort, npy_intp n);

// The array NumPy's clip returns for `array` clamped to the bounds `lo` and
// `hi`, as given by the caller: the clip kernels, or for int64 the binding's
// own loop, on a new array. `array` is contiguous float32 or float64 with at
// least one element, or contiguous int64 with 1 to CLIP_I64_MAX_N elements;
// each bound is an object that leaves the result in the array's element type
// and converts to it exactly as NumPy converts it, with lo <= hi after the
// conversion. `out` is the caller's `out` argument, NULL when it was not
// given: absent or None gives a new array, the array itself (float32 and
// float64, writeable) clips it in place and returns it, and anything else is
// NumPy's. A caller whose NumPy operation needs more tests that first. In
// hook_function.c.
PyObject *hk_try_clip(PyObject *array, PyObject *lo, PyObject *hi, PyObject *out);

// Sentinel returned by a declining kernel (all ones in its integer result
// register) to hand a call back to NumPy (docs/decline-design.md).
#ifndef HK_KERNEL_DECLINED
#define HK_KERNEL_DECLINED SIZE_MAX
#endif

// Per-architecture spec capabilities mirrored into the binding, checked
// against kernels/*/spec.py by `uv run delivery copies`.
#if defined(__x86_64__)
#define HK_CLIP_F32_ALIAS 1
#define HK_CLIP_F64_ALIAS 1
#else
#define HK_CLIP_F32_ALIAS 0
#define HK_CLIP_F64_ALIAS 0
#endif
#define HK_COS_INEXACT_F64_ALIAS 1
#define HK_SIN_INEXACT_F64_ALIAS 1
#define HK_EXP_INEXACT_F64_ALIAS 1
#define HK_CBRT_INEXACT_F64_ALIAS 1
#define HK_COS_INEXACT_F32_ALIAS 1
#define HK_SIN_INEXACT_F32_ALIAS 1
#define HK_EXP_INEXACT_F32_ALIAS 1
#define HK_LOG_INEXACT_F32_ALIAS 1
#define HK_TANH_INEXACT_F32_ALIAS 1
#define HK_POW_INT_INEXACT_F64_ALIAS 1
#define HK_POW_INEXACT_F64_ALIAS 1
#define HK_TANH_INEXACT_F64_ALIAS 1
#define HK_LOG_INEXACT_F64_ALIAS 1
#define HK_LOG1P_INEXACT_F64_ALIAS 1
#define HK_TAN_INEXACT_F64_ALIAS 1
#define HK_HYPOT_INEXACT_F64_ALIAS 1
#define HK_ERF_INEXACT_F64_ALIAS 1
#define HK_ERFC_INEXACT_F64_ALIAS 1
#define HK_EXPIT_INEXACT_F64_ALIAS 1
#define HK_ERF_INEXACT_F32_ALIAS 1
#define HK_ERFC_INEXACT_F32_ALIAS 1
#define HK_EXPIT_INEXACT_F32_ALIAS 1

// Clip the `n` elements at `data` to [lo, hi] in place with the clip kernel
// `kernel` (HK_CLIP_F32 or HK_CLIP_F64; for float32 the bounds are float32
// values held as doubles). Where the kernel's spec declares `alias="x"` on
// this architecture (HK_CLIP_F32_ALIAS / HK_CLIP_F64_ALIAS), the kernel runs
// directly in place; otherwise each run of the array is copied to a stack
// buffer and the kernel clips the copy back over the run. Leaves the
// floating-point flags as the kernels leave them. Needs no interpreter lock.
// In hook_function.c.
void hk_clip_in_place(hk_kernel kernel, void *data, size_t n, double lo, double hi);

// The elements of `x` where `mask` is True, as a new one-dimensional array:
// the compress kernels. `x` is contiguous float32, float64, int64 or int32
// (which the float64 and float32 kernels select as bit patterns), uint8, int8
// or bool (compress_u8), or int16 or uint16 (compress_i16), and `mask` a
// contiguous boolean array of the same size, each of any shape; both are
// read in C order. A caller whose NumPy operation needs more, such as both
// being one-dimensional, tests that first. In hook_index.c.
PyObject *hk_try_compress(PyObject *x, PyObject *mask);

// The rows of `array` that `index` names, as the new array NumPy's `a[idx]`
// and `np.take(a, idx, axis=0)` return, or with `flat` the elements of the
// flattened array, as `np.take(a, idx)` returns them: the binding's own
// gather loop. `array` is a plain C-ordered array of at least one dimension
// whose elements are integers or floats of 4 or 8 bytes; `index` a plain
// C-ordered np.intp array of at least one dimension and one element, every
// one of them from 0 to the row count less one. A negative index, which
// NumPy wraps, or one out of range, for which it raises, sends the call to
// NumPy with nothing written to any array the caller holds. In hook_index.c.
PyObject *hk_try_take(PyObject *array, PyObject *index, bool flat);

// The positions where a contiguous boolean array is True, as the tuple
// NumPy's nonzero returns: for one dimension the nonzero_from_bool kernel, and for
// two (C order) the nonzero_2d_bool kernel. In hook_method.c.
PyObject *hk_try_nonzero(PyObject *mask);

// np.flatnonzero(mask) for a C-contiguous boolean array of any number of
// dimensions: the int64 array of the flat positions of its True elements,
// from the nonzero_from_bool kernel, or NULL with no exception set when the call
// is NumPy's (a byte other than 0 or 1). The caller has tested hk_is_flat.
// In hook_method.c.
PyObject *hk_try_flatnonzero(PyObject *mask);

// Whether each row of a boolean matrix holds a True, as the new
// one-dimensional boolean array NumPy's `m.any(axis=1)` returns: the
// any_rows_bool kernel. The caller has tested hk_is_bool_matrix and the
// arguments; the layout and the mask's bytes are tested here. In
// hook_method.c.
PyObject *hk_try_any_rows(PyObject *mask);

// Whether each column of a boolean matrix holds a True, as the new
// one-dimensional boolean array NumPy's `m.any(axis=0)` returns: the
// any_cols_bool kernel. The caller has tested hk_is_bool_matrix and the
// arguments; the layout and the shape are tested here. In hook_method.c.
PyObject *hk_try_any_cols(PyObject *mask);

// np.round(x, decimals) for a contiguous float64 `array` of 1 to
// ROUND_F64_MAX_N elements, as the new array NumPy returns: the binding's own
// loop, round_f64. A zero-dimensional array gives an np.float64, as NumPy's
// does (see hk_try_round_number). `decimals` is the caller's argument, or NULL
// when it was not given; it must be a Python int from 0 to 15. The caller has
// tested the array's type (hk_is_flat_or_0d), and that there is no `out`. In
// hook_method.c.
PyObject *hk_try_round(PyObject *array, PyObject *decimals);

// np.round(x, decimals) for one float64 `value`, from an np.float64 or a
// zero-dimensional float64 array, as the np.float64 NumPy returns for either,
// with the loop and the conditions of hk_try_round. In hook_method.c.
PyObject *hk_try_round_number(double value, PyObject *decimals);

// bottleneck's nanmedian of all `n` doubles at `data`, NaNs left out, into
// `median`: the bits bottleneck returns, by the selection of np.median, with
// the interpreter lock released from HK_NOGIL_MIN_N elements. NaN, as
// bottleneck's, when every element is a NaN. False, with nothing set, for a
// call that is bottleneck's: n of 0 or of 2^32 or more, no memory for the
// selection, or a zero in the middle when the numbers hold zeros of both
// signs. In hook_function.c.
bool hk_nanmedian_f64(const double *data, size_t n, double *median);

// Set the elements of `x` where `mask` is True to `value`, in place: the
// maskfill kernels. `x` is contiguous and writable, and `mask` a contiguous
// boolean array of the same size that does not share memory with it, each of
// any shape. Which values are taken depends on x's type, and each is one
// whose conversion NumPy's result and errors are reproduced for exactly:
//   float64  a Python float, or a Python int, rounded to a double as NumPy
//            rounds it (see hk_as_double); maskfill_f64
//   float32  a Python float that is a quiet NaN, an infinity, a zero, or rounds to
//            a normal float32 (see hk_as_float32); a Python int of at most
//            2**24 in magnitude; an np.float32; maskfill_f32
//   int64    a Python int that fits, or an np.int64 (see hk_as_int64);
//            maskfill_f64, which moves the bits
//   int32    a Python int that fits, or an np.int32; maskfill_f32, which
//            moves the bits
// Returns true when a kernel did it, and false, having changed nothing and
// set no exception, when the call belongs to NumPy. A caller whose NumPy
// operation needs more, such as matching shapes, tests that first. In
// hook_index.c.
bool hk_try_maskfill(PyObject *x, PyObject *mask, PyObject *value);

// Write `value` into `target` at the positions in `index`, in place: the
// binding's own loops, scatter_f64 for elements of 8 bytes and scatter_f32
// for elements of 4. `target` is a plain, aligned, C-ordered, writable array
// of float64, int64, uint64, float32, int32 or uint32; `index` a plain,
// aligned, C-ordered np.intp array, every element of which is from 0 to the
// target's size less one; `value` an array of the target's type, layout and
// the index's size, or a scalar as hk_try_maskfill takes it for the target's
// type (none for the unsigned types). No two of the three share a byte.
// `flat` is true for np.put, which reads all three in C order whatever their
// shape, and false for `target[index] = value`, where all three must be
// one-dimensional. The whole index is read before anything is written, and
// the writes are made in the index's order, so that of repeated positions
// the last write stays, as in NumPy. Returns true when the loop did it, and
// false, having changed nothing and set no exception, when the call belongs
// to NumPy: a negative or out-of-range position among them. In hook_index.c.
bool hk_try_scatter(PyObject *target, PyObject *index, PyObject *value, bool flat);

// Build a NumPy scalar of type `type_num` from the value at `value`. Returns
// NULL with no exception set if it cannot be built.
PyObject *hk_scalar(int type_num, void *value);

// Match the arguments of a call to parameter names.
//
// `names` lists the function's parameters in order; a NULL entry is a
// parameter that can only be given by position. At most `max_positional`
// arguments may be positional. On success `bound[i]` is the argument given
// for parameter i, as a borrowed reference, or NULL when it was not given.
// Returns false for a call NumPy would reject or that names a parameter not
// listed: too many positional arguments, an unknown keyword, or a parameter
// given twice. No exception is set.
bool hk_bind_arguments(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames,
                       const char *const *names, Py_ssize_t count,
                       Py_ssize_t max_positional, PyObject **bound);

// True when the Python string `text` is exactly the ASCII string `ascii`.
// Keyword names and short option strings are compact ASCII objects, whose
// characters can be compared in place: this runs on every call that reaches a
// hook with keywords, where a library call per comparison is most of what a
// call left to NumPy costs. The bytes are compared in a loop of its own for
// the same reason: a strlen and a memcmp per parameter name cost about 20 ns
// on a call with one keyword, measured on `x.clip(lo, None, out=None)`.
static inline bool hk_text_is(PyObject *text, const char *ascii) {
    if (!PyUnicode_IS_COMPACT_ASCII(text)) return false;
    const char *data = (const char *)PyUnicode_DATA(text);
    const Py_ssize_t length = PyUnicode_GET_LENGTH(text);
    for (Py_ssize_t i = 0; i < length; i++) {
        // `ascii` ends at its NUL, which no character of `text` may match.
        if (ascii[i] == '\0' || ascii[i] != data[i]) return false;
    }
    return ascii[length] == '\0';
}

// True when an argument was not given or is None.
static inline bool hk_is_absent(PyObject *value) {
    return value == NULL || value == Py_None;
}

// ------------------------------------------------------------------- hooks

// One hook: one pointer inside NumPy that can be pointed at the binding.
typedef struct {
    // Name used from Python, for example "slot.argmax.f32".
    const char *name;
    // Point NumPy at the binding. Takes `index`. Returns 0, or -1 with an
    // exception set, in which case nothing was changed.
    int (*apply)(int index);
    // Put the original pointer back. Takes `index`. Returns 1 when it did, and
    // 0 when the pointer no longer held the binding's function and was left
    // alone.
    int (*remove)(int index);
    // Which entry of its kind's own table this hook is.
    int index;
    // Whether the hook is in place now.
    bool applied;
} hk_hook;

// NumPy's own loop of the binary ufunc `ufunc` for two operands of NumPy type
// `type_num` and a result of the same type, and the data NumPy passes it,
// when the binding's loop hook has replaced that loop and is still in place:
// np.add and np.subtract on float64 and float32, np.multiply, np.divide and
// np.remainder on float64, and np.arctan2 on float64 on ARM64, where each is
// hooked. Returns false, with nothing set, otherwise. Called with the
// interpreter lock held. In hook_loop.c.
bool hk_replaced_loop(PyObject *ufunc, int type_num, PyUFuncGenericFunction *loop, void **data);

// Entry points for np.fft.fft, ifft, rfft, irfft, implemented in fft.c and
// called by hook_function.c under install(inexact=True).
PyObject *hk_try_fft_fft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_ifft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_rfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_irfft(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_fft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_ifft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_rfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
PyObject *hk_try_fft_irfft2(PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames);
void hk_fft_clear_caches(void);
// True when the active Python exception is a normal hook/probe decline rather
// than a signal or unexpected interrupt (such as KeyboardInterrupt, TimeoutError,
// or a custom time-limit exception).
static inline bool hk_is_decline_error(void) {
    return PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_ValueError) ||
           PyErr_ExceptionMatches(PyExc_RuntimeError) || PyErr_ExceptionMatches(PyExc_AttributeError) ||
           PyErr_ExceptionMatches(PyExc_NotImplementedError);
}

int hk_prepare_fft_ifft2(PyObject *object);
int hk_prepare_fft_irfft2(PyObject *object);

// The hooks of each kind, each array ended by an entry with a NULL name.
extern hk_hook hk_slot_hooks[];
extern hk_hook hk_loop_hooks[];
extern hk_hook hk_function_hooks[];
extern hk_hook hk_method_hooks[];
extern hk_hook hk_index_hooks[];
extern hk_hook hk_bottleneck_hooks[];
extern hk_hook hk_random_hooks[];
extern hk_hook hk_ufunc_hooks[];

#endif
