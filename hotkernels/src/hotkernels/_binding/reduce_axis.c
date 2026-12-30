// General axis reductions (`sum`, `mean`, `var`, `std`) for plain, aligned,
// native-endian, C-contiguous float64 and float32 arrays.
//
// See docs/axis-reductions-design.md.
//
// For any single axis or contiguous tuple of axes, the array shape decomposes
// into (outer, mid, inner):
//   - inner == 1: each slice of length `mid` is reduced as
//     `+0.0 + pairwise(slice, mid)` (left-to-right from -0.0 for mid <= 7, and
//     8-lane pairwise with BLOCK = 128 for mid >= 8, reusing `sum_f64` /
//     `sum_f32` assembly kernels for the sum pass).
//   - inner > 1: NumPy's iterator walks the contiguous inner columns in the
//     inner loop, accumulating sequentially row by row from +0.0.
//
// Floating-point contraction must stay OFF so `acc += d * d` in variance never
// fuses into an FMA instruction, which would differ from NumPy's separate
// `square` and `add` ufuncs.
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include "binding.h"

// Block size and lane count of NumPy's pairwise summation.
#define PAIRWISE_BLOCK 128
#define PAIRWISE_LANES 8
// Maximum last-axis width served by the fixed-width left-to-right loops.
#define SUM_ROWS_MAX_COLS 7
// Column tile widths for inner > 1 reductions: 16 KB (2048 doubles / 4096 floats)
// fits in L1 cache and avoids extra passes over the input for moderate widths.
#define REDUCE_COL_TILE_F64 2048
#define REDUCE_COL_TILE_F32 4096
// Minimum columns per worker when splitting across `inner` (512 bytes per
// thread). Narrower tables stay single-threaded because every worker must walk
// all rows and shares the same cache lines and row-to-row addition latency.
#define REDUCE_MIN_COLS_PER_THREAD_F64 64u
#define REDUCE_MIN_COLS_PER_THREAD_F32 128u

// Which reduction operation is requested.
typedef enum {
    HK_RED_SUM,
    HK_RED_MEAN,
    HK_RED_VAR,
    HK_RED_STD,
} hk_red_kind;

// Parsed shape decomposition of a contiguous-axis reduction.
typedef struct {
    // Product of dimensions before the reduced range.
    npy_intp outer;
    // Product of the reduced dimensions.
    npy_intp mid;
    // Product of dimensions after the reduced range.
    npy_intp inner;
    // Output array rank (0 for scalar reduction with keepdims=False).
    int out_ndim;
    // Output array shape.
    npy_intp out_dims[NPY_MAXDIMS];
} hk_red_plan;

// Parse `keepdims` against NumPy's `_NoValue` sentinel: absent, `_NoValue`,
// or False -> false; True -> true; anything else declines.
static inline bool parse_keepdims(PyObject *obj, PyObject *no_value, bool *keepdims) {
    if (obj == NULL || obj == Py_False || (no_value != NULL && obj == no_value)) {
        *keepdims = false;
        return true;
    }
    if (obj == Py_True) {
        *keepdims = true;
        return true;
    }
    return false;
}

// Parse `ddof` for var/std: absent -> 0; exact Python int (not bool) with
// 0 <= ddof < mid. When mid == 0, every ddof is rejected so NumPy warns.
static inline bool parse_ddof(PyObject *obj, npy_intp mid, npy_intp *ddof) {
    if (mid < 1) return false;
    if (obj == NULL) {
        *ddof = 0;
        return true;
    }
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (value == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    if (value < 0 || value >= (long long)mid) return false;
    *ddof = (npy_intp)value;
    return true;
}

// Normalize a single Python int axis into [0, ndim - 1]. Returns false if not
// an exact Python int or out of bounds.
static inline bool normalize_axis(PyObject *obj, int ndim, int *out) {
    if (!PyLong_CheckExact(obj)) return false;
    int overflow = 0;
    long ax = PyLong_AsLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (ax == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    if (ax < 0) ax += ndim;
    if (ax < 0 || ax >= ndim) return false;
    *out = (int)ax;
    return true;
}

// Parse `axis` and `keepdims` for an array of shape `dims` / rank `ndim`.
// Accepts None (whole array), a single Python int, or a non-empty tuple of
// unique Python ints forming a contiguous range [lo..hi].
static bool parse_reduction_plan(PyArrayObject *a, PyObject *axis, bool keepdims, hk_red_plan *plan) {
    const int ndim = PyArray_NDIM(a);
    const npy_intp *dims = PyArray_DIMS(a);
    int lo = 0;
    int hi = ndim - 1;
    bool whole = false;

    if (hk_is_absent(axis)) {
        whole = true;
    } else if (PyLong_CheckExact(axis)) {
        int ax;
        if (!normalize_axis(axis, ndim, &ax)) return false;
        lo = ax;
        hi = ax;
    } else if (PyTuple_CheckExact(axis)) {
        const Py_ssize_t count = PyTuple_GET_SIZE(axis);
        if (count < 1 || count > ndim) return false;
        uint64_t seen = 0;
        lo = ndim;
        hi = -1;
        // NPY_MAXDIMS is 64 in NumPy 2.x; guard shift range explicitly.
        if (ndim > 64) return false;
        for (Py_ssize_t i = 0; i < count; i++) {
            int ax;
            if (!normalize_axis(PyTuple_GET_ITEM(axis, i), ndim, &ax)) return false;
            const uint64_t bit = (uint64_t)1 << ax;
            if (seen & bit) return false;
            seen |= bit;
            if (ax < lo) lo = ax;
            if (ax > hi) hi = ax;
        }
        if (hi - lo + 1 != (int)count) return false;
    } else {
        return false;
    }

    if (whole) {
        plan->outer = 1;
        plan->mid = PyArray_SIZE(a);
        plan->inner = 1;
        if (keepdims) {
            plan->out_ndim = ndim;
            for (int d = 0; d < ndim; d++) plan->out_dims[d] = 1;
        } else {
            plan->out_ndim = 0;
        }
        return true;
    }

    npy_intp outer = 1;
    npy_intp mid = 1;
    npy_intp inner = 1;
    for (int d = 0; d < lo; d++) outer *= dims[d];
    for (int d = lo; d <= hi; d++) mid *= dims[d];
    for (int d = hi + 1; d < ndim; d++) inner *= dims[d];

    plan->outer = outer;
    plan->mid = mid;
    plan->inner = inner;

    int out_ndim = 0;
    if (keepdims) {
        out_ndim = ndim;
        for (int d = 0; d < ndim; d++) {
            plan->out_dims[d] = (d >= lo && d <= hi) ? 1 : dims[d];
        }
    } else {
        for (int d = 0; d < lo; d++) plan->out_dims[out_ndim++] = dims[d];
        for (int d = hi + 1; d < ndim; d++) plan->out_dims[out_ndim++] = dims[d];
    }
    plan->out_ndim = out_ndim;
    return true;
}

// ------------------------------------------------ pairwise helpers (inner == 1)

#define DEFINE_ROW_FIXED_SUM(NAME, CTYPE)                                                  \
    static inline CTYPE NAME(const CTYPE *x, size_t w) {                                   \
        CTYPE s = (CTYPE)(-0.0);                                                           \
        switch (w) {                                                                       \
            case 1: s += x[0]; break;                                                      \
            case 2: s += x[0]; s += x[1]; break;                                           \
            case 3: s += x[0]; s += x[1]; s += x[2]; break;                                \
            case 4: s += x[0]; s += x[1]; s += x[2]; s += x[3]; break;                     \
            case 5: s += x[0]; s += x[1]; s += x[2]; s += x[3]; s += x[4]; break;          \
            case 6: s += x[0]; s += x[1]; s += x[2]; s += x[3]; s += x[4]; s += x[5]; break; \
            default: s += x[0]; s += x[1]; s += x[2]; s += x[3]; s += x[4]; s += x[5]; s += x[6]; break; \
        }                                                                                  \
        return (CTYPE)0.0 + s;                                                             \
    }

DEFINE_ROW_FIXED_SUM(row_sum_fixed_f64, double)
DEFINE_ROW_FIXED_SUM(row_sum_fixed_f32, float)

#define DEFINE_PAIRWISE_SQ(NAME, CTYPE)                                                    \
    static HK_TARGET_KERNEL_LEVEL CTYPE NAME(const CTYPE *x, size_t n, CTYPE mean) {       \
        if (n < PAIRWISE_LANES) {                                                          \
            CTYPE s = (CTYPE)(-0.0);                                                       \
            for (size_t i = 0; i < n; i++) {                                               \
                CTYPE d = x[i] - mean;                                                     \
                s += d * d;                                                                \
            }                                                                              \
            return s;                                                                      \
        }                                                                                  \
        if (n <= PAIRWISE_BLOCK) {                                                         \
            CTYPE r[PAIRWISE_LANES];                                                       \
            for (size_t k = 0; k < PAIRWISE_LANES; k++) {                                  \
                CTYPE d = x[k] - mean;                                                     \
                r[k] = d * d;                                                              \
            }                                                                              \
            size_t i = PAIRWISE_LANES;                                                     \
            size_t limit = n - (n % PAIRWISE_LANES);                                       \
            for (; i < limit; i += PAIRWISE_LANES) {                                       \
                for (size_t k = 0; k < PAIRWISE_LANES; k++) {                              \
                    CTYPE d = x[i + k] - mean;                                             \
                    r[k] += d * d;                                                         \
                }                                                                          \
            }                                                                              \
            CTYPE s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));   \
            for (; i < n; i++) {                                                           \
                CTYPE d = x[i] - mean;                                                     \
                s += d * d;                                                                \
            }                                                                              \
            return s;                                                                      \
        }                                                                                  \
        size_t half = n / 2;                                                               \
        half -= half % PAIRWISE_LANES;                                                     \
        return NAME(x, half, mean) + NAME(x + half, n - half, mean);                       \
    }

DEFINE_PAIRWISE_SQ(pairwise_sq_f64, double)
DEFINE_PAIRWISE_SQ(pairwise_sq_f32, float)

// Specialized short-row sum loops for inner == 1 and 1 <= mid <= 7, keeping
// the vectorization quality of the original `sum_rows` loops on `perlin_noise`.
#define SHORT_SUM_ROWS_FIXED(CTYPE, W)                                                     \
    for (size_t r = 0; r < rows; r++) {                                                    \
        const CTYPE *row = x + r * (W);                                                    \
        CTYPE s = (CTYPE)(-0.0);                                                           \
        for (size_t c = 0; c < (W); c++) s += row[c];                                      \
        s = (CTYPE)0.0 + s;                                                                \
        out[r] = s;                                                                        \
        bad |= !isfinite(s);                                                               \
    }

#define DEFINE_SHORT_SUM_ROWS(NAME, CTYPE)                                                 \
    static HK_TARGET_KERNEL_LEVEL bool NAME(const CTYPE *x, size_t rows, size_t cols, CTYPE *out) { \
        bool bad = false;                                                                  \
        switch (cols) {                                                                    \
            case 1: SHORT_SUM_ROWS_FIXED(CTYPE, 1) break;                                  \
            case 2: SHORT_SUM_ROWS_FIXED(CTYPE, 2) break;                                  \
            case 3: SHORT_SUM_ROWS_FIXED(CTYPE, 3) break;                                  \
            case 4: SHORT_SUM_ROWS_FIXED(CTYPE, 4) break;                                  \
            case 5: SHORT_SUM_ROWS_FIXED(CTYPE, 5) break;                                  \
            case 6: SHORT_SUM_ROWS_FIXED(CTYPE, 6) break;                                  \
            default: SHORT_SUM_ROWS_FIXED(CTYPE, 7) break;                                 \
        }                                                                                  \
        return bad;                                                                        \
    }

DEFINE_SHORT_SUM_ROWS(short_sum_rows_f64, double)
DEFINE_SHORT_SUM_ROWS(short_sum_rows_f32, float)

// -------------------------------------------- inner == 1 reduction drivers

// Note on float32 division: NumPy's `um.true_divide(ret, np.intp(denom),
// out=ret, casting='unsafe')` promotes (float32, intp) to float64, divides in
// float64, and rounds back to float32. Always dividing in double and casting
// to CTYPE matches NumPy even when denom > 2^24.
// Exact bit-for-bit division by `mid` (or `mid - ddof`):
// For float64, `double(x) / double(d)`.
// For float32 with d <= 2^24 (exact in float32), `float(x) / float(d)` matches
// `float(double(x) / double(d))` bit for bit for all normal quotients (no
// double rounding is possible when the denominator is an exact float32 int).
// For d > 2^24, NumPy promotes (float32, intp) to float64 and divides there.
#define FLOAT_EXACT_INT_LIMIT ((size_t)1 << 24)

// Specialized short-row mean loop for inner == 1 and 1 <= mid <= 7.
// Runs the row sums first (so clang vectorizes them like `short_sum_rows`),
// then divides in a clean branchless loop (vectorized `vdivps`/`vdivpd`).
#define SHORT_MEAN_ROWS_FIXED(CTYPE, W, MIN_NORMAL)                                        \
    do {                                                                                   \
        for (size_t r = 0; r < outer; r++) {                                               \
            const CTYPE *row = x + r * (W);                                                \
            CTYPE s = (CTYPE)(-0.0);                                                       \
            for (size_t j = 0; j < (W); j++) s += row[j];                                  \
            CTYPE total = (CTYPE)0.0 + s;                                                  \
            out[r] = total;                                                                \
            bad |= !isfinite(total);                                                       \
        }                                                                                  \
        if (bad) return true;                                                              \
        const CTYPE div_c = (CTYPE)mid;                                                    \
        for (size_t r = 0; r < outer; r++) {                                               \
            const CTYPE total = out[r];                                                    \
            const CTYPE m = total / div_c;                                                 \
            bad |= (total != (CTYPE)0.0 && (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL)); \
            out[r] = m;                                                                    \
        }                                                                                  \
    } while (0)

#define DEFINE_REDUCE_INNER1(NAME, CTYPE, MIN_NORMAL, SHORT_SUM, FIXED_SUM, SUM_KERNEL, PAIR_SQ, SQRT_FN) \
    static HK_TARGET_KERNEL_LEVEL bool NAME(const CTYPE * __restrict x, size_t outer, size_t mid, \
                                            size_t denom, hk_red_kind kind, CTYPE * __restrict out) { \
        if (kind == HK_RED_SUM) {                                                          \
            if (mid == 0) {                                                                \
                memset(out, 0, outer * sizeof(CTYPE));                                     \
                return false;                                                              \
            }                                                                              \
            if (mid <= SUM_ROWS_MAX_COLS) {                                                \
                return SHORT_SUM(x, outer, mid, out);                                      \
            }                                                                              \
            for (size_t o = 0; o < outer; o++) {                                           \
                CTYPE total;                                                               \
                if (SUM_KERNEL(x + o * mid, &total, mid) == HK_KERNEL_DECLINED) return true; \
                out[o] = total;                                                            \
            }                                                                              \
            hk_clear_reported_float_flags();                                               \
            return false;                                                                  \
        }                                                                                  \
        if (kind == HK_RED_MEAN) {                                                         \
            if (mid <= SUM_ROWS_MAX_COLS) {                                                \
                bool bad = false;                                                          \
                switch (mid) {                                                             \
                    case 1: SHORT_MEAN_ROWS_FIXED(CTYPE, 1, MIN_NORMAL); break;            \
                    case 2: SHORT_MEAN_ROWS_FIXED(CTYPE, 2, MIN_NORMAL); break;            \
                    case 3: SHORT_MEAN_ROWS_FIXED(CTYPE, 3, MIN_NORMAL); break;            \
                    case 4: SHORT_MEAN_ROWS_FIXED(CTYPE, 4, MIN_NORMAL); break;            \
                    case 5: SHORT_MEAN_ROWS_FIXED(CTYPE, 5, MIN_NORMAL); break;            \
                    case 6: SHORT_MEAN_ROWS_FIXED(CTYPE, 6, MIN_NORMAL); break;            \
                    default: SHORT_MEAN_ROWS_FIXED(CTYPE, 7, MIN_NORMAL); break;           \
                }                                                                          \
                return bad;                                                                \
            }                                                                              \
            const bool exact_c = (sizeof(CTYPE) == 8 || mid <= FLOAT_EXACT_INT_LIMIT);     \
            const double inv_n = (double)mid;                                              \
            const CTYPE div_c = (CTYPE)mid;                                                \
            for (size_t o = 0; o < outer; o++) {                                           \
                const CTYPE *row = x + o * mid;                                            \
                CTYPE total;                                                               \
                if (SUM_KERNEL(row, &total, mid) == HK_KERNEL_DECLINED) return true;       \
                out[o] = total;                                                            \
            }                                                                              \
            hk_clear_reported_float_flags();                                               \
            bool bad = false;                                                              \
            if (exact_c) {                                                                 \
                for (size_t o = 0; o < outer; o++) {                                       \
                    const CTYPE total = out[o];                                            \
                    const CTYPE m = total / div_c;                                         \
                    bad |= (total != (CTYPE)0.0 && (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL)); \
                    out[o] = m;                                                            \
                }                                                                          \
            } else {                                                                       \
                for (size_t o = 0; o < outer; o++) {                                       \
                    const CTYPE total = out[o];                                            \
                    const CTYPE m = (CTYPE)((double)total / inv_n);                        \
                    bad |= (total != (CTYPE)0.0 && (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL)); \
                    out[o] = m;                                                            \
                }                                                                          \
            }                                                                              \
            return bad;                                                                    \
        }                                                                                  \
        const double mean_div = (double)mid;                                               \
        const double var_div = (double)denom;                                              \
        const bool do_sqrt = (kind == HK_RED_STD);                                         \
        for (size_t o = 0; o < outer; o++) {                                               \
            const CTYPE *row = x + o * mid;                                                \
            CTYPE total;                                                                   \
            if (mid <= SUM_ROWS_MAX_COLS) {                                                \
                total = FIXED_SUM(row, mid);                                               \
                if (!isfinite(total)) return true;                                         \
            } else {                                                                       \
                if (SUM_KERNEL(row, &total, mid) == HK_KERNEL_DECLINED) return true;       \
                hk_clear_reported_float_flags();                                           \
            }                                                                              \
            CTYPE m = (CTYPE)((double)total / mean_div);                                   \
            if (total != (CTYPE)0.0 && (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL)) {  \
                return true;                                                               \
            }                                                                              \
            CTYPE ss = (CTYPE)0.0 + PAIR_SQ(row, mid, m);                                  \
            if (!isfinite(ss)) return true;                                                \
            CTYPE v = (CTYPE)((double)ss / var_div);                                       \
            if (ss != (CTYPE)0.0 && (v < (CTYPE)0.0 ? -v : v) < (CTYPE)(MIN_NORMAL)) {     \
                return true;                                                               \
            }                                                                              \
            out[o] = do_sqrt ? SQRT_FN(v) : v;                                             \
        }                                                                                  \
        return false;                                                                      \
    }

DEFINE_REDUCE_INNER1(reduce_inner1_f64, double, DBL_MIN, short_sum_rows_f64, row_sum_fixed_f64, sum_f64, pairwise_sq_f64, sqrt)
DEFINE_REDUCE_INNER1(reduce_inner1_f32, float, FLT_MIN, short_sum_rows_f32, row_sum_fixed_f32, sum_f32, pairwise_sq_f32, sqrtf)

// -------------------------------------------- inner > 1 reduction drivers

// Sequential row-by-row column-tiled reduction matching NumPy's NpyIter order.
// Returns true if any non-finite intermediate/output or subnormal division
// occurred, signalling the caller to fall back to NumPy.
#define DEFINE_REDUCE_INNER_N(NAME, CTYPE, TILE, MIN_NORMAL, SQRT_FN)                      \
    static HK_TARGET_KERNEL_LEVEL bool NAME(const CTYPE * __restrict x, size_t outer,      \
                                            size_t mid, size_t inner,                      \
                                            size_t col_start, size_t col_end,              \
                                            size_t denom, hk_red_kind kind,                \
                                            CTYPE * __restrict out) {                      \
        if (mid == 0) {                                                                    \
            for (size_t o = 0; o < outer; o++) {                                           \
                memset(out + o * inner + col_start, 0, (col_end - col_start) * sizeof(CTYPE)); \
            }                                                                              \
            return false;                                                                  \
        }                                                                                  \
        const bool is_sum = (kind == HK_RED_SUM);                                          \
        const bool is_mean = (kind == HK_RED_MEAN);                                        \
        const bool do_sqrt = (kind == HK_RED_STD);                                         \
        const bool exact_mean_c = (sizeof(CTYPE) == 8 || mid <= FLOAT_EXACT_INT_LIMIT);        \
        const bool exact_var_c = (sizeof(CTYPE) == 8 || denom <= FLOAT_EXACT_INT_LIMIT);       \
        const double mean_div = (double)mid;                                                   \
        const double var_div = (double)denom;                                                  \
        const CTYPE mean_div_c = (CTYPE)mid;                                                   \
        const CTYPE var_div_c = (CTYPE)denom;                                                  \
        CTYPE mean_buf[TILE];                                                                  \
        CTYPE acc_buf[TILE];                                                                   \
        bool bad = false;                                                                      \
        for (size_t o = 0; o < outer; o++) {                                                   \
            const CTYPE *slab = x + o * mid * inner;                                           \
            CTYPE *out_slab = out + o * inner;                                                 \
            for (size_t c0 = col_start; c0 < col_end; c0 += (TILE)) {                          \
                const size_t w = (col_end - c0 < (TILE)) ? (col_end - c0) : (TILE);            \
                CTYPE * __restrict o_tile = out_slab + c0;                                     \
                if (is_sum || is_mean) {                                                       \
                    for (size_t k = 0; k < w; k++) mean_buf[k] = (CTYPE)0.0;                   \
                    size_t r = 0;                                                              \
                    for (; r + 4 <= mid; r += 4) {                                             \
                        const CTYPE * __restrict row0 = slab + r * inner + c0;                 \
                        const CTYPE * __restrict row1 = row0 + inner;                          \
                        const CTYPE * __restrict row2 = row1 + inner;                          \
                        const CTYPE * __restrict row3 = row2 + inner;                          \
                        for (size_t k = 0; k < w; k++) {                                       \
                            mean_buf[k] = (((mean_buf[k] + row0[k]) + row1[k]) + row2[k]) + row3[k]; \
                        }                                                                      \
                    }                                                                          \
                    for (; r < mid; r++) {                                                     \
                        const CTYPE * __restrict row = slab + r * inner + c0;                  \
                        for (size_t k = 0; k < w; k++) mean_buf[k] += row[k];                  \
                    }                                                                          \
                    for (size_t k = 0; k < w; k++) bad |= !isfinite(mean_buf[k]);              \
                    if (bad) return true;                                                      \
                    if (is_mean) {                                                             \
                        if (exact_mean_c) {                                                    \
                            for (size_t k = 0; k < w; k++) {                                   \
                                const CTYPE total = mean_buf[k];                               \
                                const CTYPE m = total / mean_div_c;                            \
                                bad |= (total != (CTYPE)0.0 &&                                 \
                                        (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL));      \
                                o_tile[k] = m;                                                 \
                            }                                                                  \
                        } else {                                                               \
                            for (size_t k = 0; k < w; k++) {                                   \
                                const CTYPE total = mean_buf[k];                               \
                                const CTYPE m = (CTYPE)((double)total / mean_div);             \
                                bad |= (total != (CTYPE)0.0 &&                                 \
                                        (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL));      \
                                o_tile[k] = m;                                                 \
                            }                                                                  \
                        }                                                                      \
                    } else {                                                                   \
                        for (size_t k = 0; k < w; k++) o_tile[k] = mean_buf[k];                \
                    }                                                                          \
                } else {                                                                       \
                    for (size_t k = 0; k < w; k++) mean_buf[k] = (CTYPE)0.0;                   \
                    size_t r = 0;                                                              \
                    for (; r + 4 <= mid; r += 4) {                                             \
                        const CTYPE * __restrict row0 = slab + r * inner + c0;                 \
                        const CTYPE * __restrict row1 = row0 + inner;                          \
                        const CTYPE * __restrict row2 = row1 + inner;                          \
                        const CTYPE * __restrict row3 = row2 + inner;                          \
                        for (size_t k = 0; k < w; k++) {                                       \
                            mean_buf[k] = (((mean_buf[k] + row0[k]) + row1[k]) + row2[k]) + row3[k]; \
                        }                                                                      \
                    }                                                                          \
                    for (; r < mid; r++) {                                                     \
                        const CTYPE * __restrict row = slab + r * inner + c0;                  \
                        for (size_t k = 0; k < w; k++) mean_buf[k] += row[k];                  \
                    }                                                                          \
                    for (size_t k = 0; k < w; k++) bad |= !isfinite(mean_buf[k]);              \
                    if (bad) return true;                                                      \
                    if (exact_mean_c) {                                                        \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE total = mean_buf[k];                                   \
                            const CTYPE m = total / mean_div_c;                                \
                            bad |= (total != (CTYPE)0.0 &&                                     \
                                    (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL));          \
                            mean_buf[k] = m;                                                   \
                        }                                                                      \
                    } else {                                                                   \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE total = mean_buf[k];                                   \
                            const CTYPE m = (CTYPE)((double)total / mean_div);                 \
                            bad |= (total != (CTYPE)0.0 &&                                     \
                                    (m < (CTYPE)0.0 ? -m : m) < (CTYPE)(MIN_NORMAL));          \
                            mean_buf[k] = m;                                                   \
                        }                                                                      \
                    }                                                                          \
                    if (bad) return true;                                                      \
                    for (size_t k = 0; k < w; k++) acc_buf[k] = (CTYPE)0.0;                    \
                    r = 0;                                                                     \
                    for (; r + 2 <= mid; r += 2) {                                             \
                        const CTYPE * __restrict row0 = slab + r * inner + c0;                 \
                        const CTYPE * __restrict row1 = row0 + inner;                          \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE m = mean_buf[k];                                       \
                            const CTYPE d0 = row0[k] - m;                                      \
                            const CTYPE d1 = row1[k] - m;                                      \
                            acc_buf[k] = (acc_buf[k] + d0 * d0) + d1 * d1;                     \
                        }                                                                      \
                    }                                                                          \
                    for (; r < mid; r++) {                                                     \
                        const CTYPE * __restrict row = slab + r * inner + c0;                  \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE d = row[k] - mean_buf[k];                              \
                            acc_buf[k] += d * d;                                               \
                        }                                                                      \
                    }                                                                          \
                    for (size_t k = 0; k < w; k++) bad |= !isfinite(acc_buf[k]);               \
                    if (bad) return true;                                                      \
                    if (exact_var_c) {                                                         \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE ss = acc_buf[k];                                       \
                            const CTYPE v = ss / var_div_c;                                    \
                            bad |= (ss != (CTYPE)0.0 &&                                        \
                                    (v < (CTYPE)0.0 ? -v : v) < (CTYPE)(MIN_NORMAL));          \
                            o_tile[k] = do_sqrt ? SQRT_FN(v) : v;                              \
                        }                                                                      \
                    } else {                                                                   \
                        for (size_t k = 0; k < w; k++) {                                       \
                            const CTYPE ss = acc_buf[k];                                       \
                            const CTYPE v = (CTYPE)((double)ss / var_div);                     \
                            bad |= (ss != (CTYPE)0.0 &&                                        \
                                    (v < (CTYPE)0.0 ? -v : v) < (CTYPE)(MIN_NORMAL));          \
                            o_tile[k] = do_sqrt ? SQRT_FN(v) : v;                              \
                        }                                                                      \
                    }                                                                          \
                }                                                                              \
                if (bad) return true;                                                          \
            }                                                                              \
        }                                                                                  \
        return false;                                                                      \
    }

DEFINE_REDUCE_INNER_N(reduce_inner_n_f64, double, REDUCE_COL_TILE_F64, DBL_MIN, sqrt)
DEFINE_REDUCE_INNER_N(reduce_inner_n_f32, float, REDUCE_COL_TILE_F32, FLT_MIN, sqrtf)

// -------------------------------------------------- parallel reduction helpers

// Maximum power-of-two subtrees used for whole-array 1D pairwise reductions.
#define HK_PAIRWISE_MAX_PARTS 8

// Split `[0, n)` at the top levels of NumPy's deterministic pairwise summation
// tree (`half = len/2 - (len/2)%8`) into `parts` contiguous leaf ranges.
static int choose_pairwise_parts(size_t n, int max_threads) {
    int p = 1;
    while (p * 2 <= max_threads && p * 2 <= HK_PAIRWISE_MAX_PARTS) {
        if (n / (size_t)(p * 2) <= PAIRWISE_BLOCK) break;
        p *= 2;
    }
    return p;
}

static void split_pairwise_ranges(size_t n, int parts, size_t starts[], size_t lens[]) {
    starts[0] = 0;
    lens[0] = n;
    for (int step = 1; step < parts; step *= 2) {
        for (int i = step - 1; i >= 0; i--) {
            const size_t s = starts[i];
            const size_t len = lens[i];
            size_t half = len / 2u;
            half -= half % PAIRWISE_LANES;
            starts[2 * i] = s;
            lens[2 * i] = half;
            starts[2 * i + 1] = s + half;
            lens[2 * i + 1] = len - half;
        }
    }
}

typedef struct {
    const void *x;
    size_t starts[HK_PAIRWISE_MAX_PARTS];
    size_t lens[HK_PAIRWISE_MAX_PARTS];
    double sums_f64[HK_PAIRWISE_MAX_PARTS];
    float sums_f32[HK_PAIRWISE_MAX_PARTS];
    double mean_f64;
    float mean_f32;
    bool is_f64;
    bool sq_pass;
    int parts;
    _Atomic bool any_bad;
} red_1d_par_ctx;

static void red_1d_par_job(int tid, int n_threads, void *opaque) {
    red_1d_par_ctx *c = (red_1d_par_ctx *)opaque;
    for (int part = tid; part < c->parts; part += n_threads) {
        if (atomic_load_explicit(&c->any_bad, memory_order_relaxed)) {
            return;
        }
        const size_t s = c->starts[part];
        const size_t len = c->lens[part];
        if (c->is_f64) {
            const double *x = (const double *)c->x + s;
            if (c->sq_pass) {
                c->sums_f64[part] = pairwise_sq_f64(x, len, c->mean_f64);
            } else {
                double total;
                if (sum_f64(x, &total, len) == HK_KERNEL_DECLINED) {
                    atomic_store_explicit(&c->any_bad, true, memory_order_relaxed);
                    return;
                }
                c->sums_f64[part] = total;
            }
        } else {
            const float *x = (const float *)c->x + s;
            if (c->sq_pass) {
                c->sums_f32[part] = pairwise_sq_f32(x, len, c->mean_f32);
            } else {
                float total;
                if (sum_f32(x, &total, len) == HK_KERNEL_DECLINED) {
                    atomic_store_explicit(&c->any_bad, true, memory_order_relaxed);
                    return;
                }
                c->sums_f32[part] = total;
            }
        }
    }
}

static bool reduce_1d_parallel_f64(const double *x, size_t mid, size_t denom, hk_red_kind kind,
                                   int parts, double *out, unsigned int *out_hw) {
    red_1d_par_ctx ctx;
    ctx.x = x;
    ctx.is_f64 = true;
    ctx.sq_pass = false;
    ctx.parts = parts;
    ctx.mean_f64 = 0.0;
    ctx.mean_f32 = 0.0f;
    atomic_init(&ctx.any_bad, false);
    split_pairwise_ranges(mid, parts, ctx.starts, ctx.lens);
    unsigned int hw = 0;
    hk_pool_dispatch_auto(parts, red_1d_par_job, &ctx, &hw);
    if (atomic_load_explicit(&ctx.any_bad, memory_order_relaxed) || hw != 0) {
        *out_hw = hw;
        return true;
    }
    for (int stride = 1; stride < parts; stride *= 2) {
        for (int i = 0; i < parts; i += 2 * stride) {
            ctx.sums_f64[i] += ctx.sums_f64[i + stride];
        }
    }
    const double total = 0.0 + ctx.sums_f64[0];
    if (!isfinite(total)) {
        *out_hw = 0;
        return true;
    }
    if (kind == HK_RED_SUM) {
        *out = total;
        *out_hw = hk_hw_flags_read();
        return *out_hw != 0;
    }
    const double m = total / (double)mid;
    if (total != 0.0 && fabs(m) < DBL_MIN) {
        *out_hw = 0;
        return true;
    }
    if (kind == HK_RED_MEAN) {
        *out = m;
        *out_hw = hk_hw_flags_read();
        return *out_hw != 0;
    }
    ctx.sq_pass = true;
    ctx.mean_f64 = m;
    unsigned int hw2 = 0;
    hk_pool_dispatch_auto(parts, red_1d_par_job, &ctx, &hw2);
    if (hw2 != 0) {
        *out_hw = hw2;
        return true;
    }
    for (int stride = 1; stride < parts; stride *= 2) {
        for (int i = 0; i < parts; i += 2 * stride) {
            ctx.sums_f64[i] += ctx.sums_f64[i + stride];
        }
    }
    const double ss = 0.0 + ctx.sums_f64[0];
    if (!isfinite(ss)) {
        *out_hw = 0;
        return true;
    }
    const double v = ss / (double)denom;
    if (ss != 0.0 && fabs(v) < DBL_MIN) {
        *out_hw = 0;
        return true;
    }
    *out = (kind == HK_RED_STD) ? sqrt(v) : v;
    *out_hw = hk_hw_flags_read();
    return *out_hw != 0;
}

static bool reduce_1d_parallel_f32(const float *x, size_t mid, size_t denom, hk_red_kind kind,
                                   int parts, float *out, unsigned int *out_hw) {
    red_1d_par_ctx ctx;
    ctx.x = x;
    ctx.is_f64 = false;
    ctx.sq_pass = false;
    ctx.parts = parts;
    ctx.mean_f64 = 0.0;
    ctx.mean_f32 = 0.0f;
    atomic_init(&ctx.any_bad, false);
    split_pairwise_ranges(mid, parts, ctx.starts, ctx.lens);
    unsigned int hw = 0;
    hk_pool_dispatch_auto(parts, red_1d_par_job, &ctx, &hw);
    if (atomic_load_explicit(&ctx.any_bad, memory_order_relaxed) || hw != 0) {
        *out_hw = hw;
        return true;
    }
    for (int stride = 1; stride < parts; stride *= 2) {
        for (int i = 0; i < parts; i += 2 * stride) {
            ctx.sums_f32[i] += ctx.sums_f32[i + stride];
        }
    }
    const float total = 0.0f + ctx.sums_f32[0];
    if (!isfinite(total)) {
        *out_hw = 0;
        return true;
    }
    if (kind == HK_RED_SUM) {
        *out = total;
        *out_hw = hk_hw_flags_read();
        return *out_hw != 0;
    }
    const float m = (float)((double)total / (double)mid);
    if (total != 0.0f && fabsf(m) < FLT_MIN) {
        *out_hw = 0;
        return true;
    }
    if (kind == HK_RED_MEAN) {
        *out = m;
        *out_hw = hk_hw_flags_read();
        return *out_hw != 0;
    }
    ctx.sq_pass = true;
    ctx.mean_f32 = m;
    unsigned int hw2 = 0;
    hk_pool_dispatch_auto(parts, red_1d_par_job, &ctx, &hw2);
    if (hw2 != 0) {
        *out_hw = hw2;
        return true;
    }
    for (int stride = 1; stride < parts; stride *= 2) {
        for (int i = 0; i < parts; i += 2 * stride) {
            ctx.sums_f32[i] += ctx.sums_f32[i + stride];
        }
    }
    const float ss = 0.0f + ctx.sums_f32[0];
    if (!isfinite(ss)) {
        *out_hw = 0;
        return true;
    }
    const float v = (float)((double)ss / (double)denom);
    if (ss != 0.0f && fabsf(v) < FLT_MIN) {
        *out_hw = 0;
        return true;
    }
    *out = (kind == HK_RED_STD) ? sqrtf(v) : v;
    *out_hw = hk_hw_flags_read();
    return *out_hw != 0;
}

typedef struct {
    const void *x;
    void *out;
    size_t outer;
    size_t mid;
    size_t inner;
    size_t denom;
    size_t align;
    hk_red_kind kind;
    bool is_f64;
    bool split_outer;
    _Atomic bool any_bad;
} red_axis_par_ctx;

static void red_axis_par_job(int tid, int n_threads, void *opaque) {
    red_axis_par_ctx *c = (red_axis_par_ctx *)opaque;
    bool bad = false;
    if (c->inner == 1u) {
        size_t o0, o1;
        hk_split_range(c->outer, c->align, tid, n_threads, &o0, &o1);
        if (o0 >= o1) return;
        const size_t count = o1 - o0;
        if (c->is_f64) {
            bad = reduce_inner1_f64((const double *)c->x + o0 * c->mid, count, c->mid,
                                    c->denom, c->kind, (double *)c->out + o0);
        } else {
            bad = reduce_inner1_f32((const float *)c->x + o0 * c->mid, count, c->mid,
                                    c->denom, c->kind, (float *)c->out + o0);
        }
    } else if (c->split_outer) {
        size_t o0, o1;
        hk_split_range(c->outer, 1u, tid, n_threads, &o0, &o1);
        if (o0 >= o1) return;
        const size_t count = o1 - o0;
        if (c->is_f64) {
            bad = reduce_inner_n_f64((const double *)c->x + o0 * c->mid * c->inner, count,
                                     c->mid, c->inner, 0, c->inner, c->denom, c->kind,
                                     (double *)c->out + o0 * c->inner);
        } else {
            bad = reduce_inner_n_f32((const float *)c->x + o0 * c->mid * c->inner, count,
                                     c->mid, c->inner, 0, c->inner, c->denom, c->kind,
                                     (float *)c->out + o0 * c->inner);
        }
    } else {
        size_t c0, c1;
        hk_split_range(c->inner, c->align, tid, n_threads, &c0, &c1);
        if (c0 >= c1) return;
        if (c->is_f64) {
            bad = reduce_inner_n_f64((const double *)c->x, c->outer, c->mid, c->inner,
                                     c0, c1, c->denom, c->kind, (double *)c->out);
        } else {
            bad = reduce_inner_n_f32((const float *)c->x, c->outer, c->mid, c->inner,
                                     c0, c1, c->denom, c->kind, (float *)c->out);
        }
    }
    if (bad) {
        atomic_store_explicit(&c->any_bad, true, memory_order_relaxed);
    }
}

// Map (kind, type_num, out_ndim) to the counter incremented when taken.
static hk_kernel reduction_counter(hk_red_kind kind, int type_num, int out_ndim) {
    const bool is_f64 = (type_num == NPY_DOUBLE);
    switch (kind) {
        case HK_RED_SUM:
            if (out_ndim == 0) return is_f64 ? HK_SUM_F64 : HK_SUM_F32;
            return is_f64 ? HK_SUM_ROWS_F64 : HK_SUM_ROWS_F32;
        case HK_RED_MEAN:
            return is_f64 ? HK_MEAN_F64 : HK_MEAN_F32;
        case HK_RED_VAR:
            return is_f64 ? HK_VAR_F64 : HK_VAR_F32;
        default:
            return is_f64 ? HK_STD_F64 : HK_STD_F32;
    }
}

// Shared entry point for sum, mean, var, and std reductions.
static PyObject *try_reduce_axis(PyObject *array, PyObject *axis, PyObject *ddof_obj,
                                 PyObject *keepdims_obj, PyObject *no_value, hk_red_kind kind) {
    if (!hk_is_plain_array(array)) HK_DECLINE(NULL);
    PyArrayObject *a = (PyArrayObject *)array;
    const int type_num = PyArray_TYPE(a);
    if (type_num != NPY_DOUBLE && type_num != NPY_FLOAT) HK_DECLINE(NULL);
    if (!PyArray_ISNOTSWAPPED(a) || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISALIGNED(a)) {
        HK_DECLINE(NULL);
    }
    bool keepdims;
    if (!parse_keepdims(keepdims_obj, no_value, &keepdims)) HK_DECLINE(NULL);
    hk_red_plan plan;
    if (!parse_reduction_plan(a, axis, keepdims, &plan)) HK_DECLINE(NULL);

    npy_intp ddof = 0;
    if (kind == HK_RED_MEAN) {
        if (plan.mid < 1) HK_DECLINE(NULL);
    } else if (kind == HK_RED_VAR || kind == HK_RED_STD) {
        if (!parse_ddof(ddof_obj, plan.mid, &ddof)) HK_DECLINE(NULL);
    }
    const size_t denom = (size_t)(plan.mid - ddof);
    const npy_intp n = PyArray_SIZE(a);

    if (plan.out_ndim == 0) {
        union {
            double f64;
            float f32;
        } scalar;
        hk_clear_reported_float_flags();
        bool bad;
        unsigned int all_hw = 0;
        const int max_t = hk_choose_threads((size_t)n, (size_t)(plan.mid / (PAIRWISE_BLOCK * 2)),
                                            HK_PAR_MIN_REDUCE_1D, HK_PAR_CHUNK_REDUCE);
        const int parts = max_t > 1 ? choose_pairwise_parts((size_t)plan.mid, max_t) : 1;
        if (parts > 1 && plan.mid > 0) {
            if (type_num == NPY_DOUBLE) {
                bad = reduce_1d_parallel_f64(PyArray_DATA(a), (size_t)plan.mid, denom, kind,
                                             parts, &scalar.f64, &all_hw);
            } else {
                bad = reduce_1d_parallel_f32(PyArray_DATA(a), (size_t)plan.mid, denom, kind,
                                             parts, &scalar.f32, &all_hw);
            }
        } else {
            HK_BEGIN_NOGIL(n)
            if (type_num == NPY_DOUBLE) {
                bad = reduce_inner1_f64(PyArray_DATA(a), 1, (size_t)plan.mid, denom, kind, &scalar.f64);
            } else {
                bad = reduce_inner1_f32(PyArray_DATA(a), 1, (size_t)plan.mid, denom, kind, &scalar.f32);
            }
            HK_END_NOGIL
        }
        if (bad || all_hw != 0 || hk_float_flags_reported()) {
            hk_clear_reported_float_flags();
            HK_DECLINE(NULL);
        }
        if (kind == HK_RED_SUM) {
            hk_clear_reported_float_flags();
        } else {
            hk_clear_float_flags();
        }
        PyObject *result = hk_scalar(type_num, &scalar);
        if (result != NULL) hk_take(reduction_counter(kind, type_num, 0));
        return result;
    }

    PyArray_Descr *descr = PyArray_DESCR(a);
    PyObject *result;
    if (__builtin_expect(PyDataType_METADATA(descr) != NULL, 0)) {
        Py_INCREF(descr);
        result = PyArray_NewFromDescr(&PyArray_Type, descr, plan.out_ndim, plan.out_dims, NULL, NULL, 0, NULL);
    } else {
        result = PyArray_SimpleNew(plan.out_ndim, plan.out_dims, type_num);
    }
    if (result == NULL) {
        PyErr_Clear();
        HK_DECLINE(NULL);
    }
    if (plan.outer == 0 || plan.inner == 0) {
        hk_take(reduction_counter(kind, type_num, plan.out_ndim));
        return result;
    }

    hk_clear_reported_float_flags();
    bool bad;
    unsigned int all_hw = 0;
    const bool is_f64 = (type_num == NPY_DOUBLE);
    const int cfg = hk_threads_configured();
    const bool split_outer = (plan.inner == 1) || (plan.outer >= (npy_intp)(cfg > 1 ? cfg : 2));
    const size_t min_cols = is_f64 ? REDUCE_MIN_COLS_PER_THREAD_F64 : REDUCE_MIN_COLS_PER_THREAD_F32;
    const size_t units = split_outer ? (size_t)plan.outer : (size_t)plan.inner / min_cols;
    const int nt = hk_choose_threads((size_t)n, units, HK_PAR_MIN_REDUCE, HK_PAR_CHUNK_REDUCE);
    if (nt <= 1) {
        HK_BEGIN_NOGIL(n)
        if (plan.inner == 1) {
            if (is_f64) {
                bad = reduce_inner1_f64(PyArray_DATA(a), (size_t)plan.outer, (size_t)plan.mid, denom, kind,
                                        PyArray_DATA((PyArrayObject *)result));
            } else {
                bad = reduce_inner1_f32(PyArray_DATA(a), (size_t)plan.outer, (size_t)plan.mid, denom, kind,
                                        PyArray_DATA((PyArrayObject *)result));
            }
        } else {
            if (is_f64) {
                bad = reduce_inner_n_f64(PyArray_DATA(a), (size_t)plan.outer, (size_t)plan.mid,
                                         (size_t)plan.inner, 0, (size_t)plan.inner, denom, kind,
                                         PyArray_DATA((PyArrayObject *)result));
            } else {
                bad = reduce_inner_n_f32(PyArray_DATA(a), (size_t)plan.outer, (size_t)plan.mid,
                                         (size_t)plan.inner, 0, (size_t)plan.inner, denom, kind,
                                         PyArray_DATA((PyArrayObject *)result));
            }
        }
        HK_END_NOGIL
    } else {
        red_axis_par_ctx ctx;
        ctx.x = PyArray_DATA(a);
        ctx.out = PyArray_DATA((PyArrayObject *)result);
        ctx.outer = (size_t)plan.outer;
        ctx.mid = (size_t)plan.mid;
        ctx.inner = (size_t)plan.inner;
        ctx.denom = denom;
        ctx.align = (plan.inner == 1) ? 1u : (is_f64 ? 16u : 32u);
        ctx.kind = kind;
        ctx.is_f64 = is_f64;
        ctx.split_outer = split_outer;
        atomic_init(&ctx.any_bad, false);
        hk_pool_dispatch_auto(nt, red_axis_par_job, &ctx, &all_hw);
        bad = atomic_load_explicit(&ctx.any_bad, memory_order_relaxed);
    }
    if (bad || all_hw != 0 || hk_float_flags_reported()) {
        hk_clear_reported_float_flags();
        Py_DECREF(result);
        HK_DECLINE(NULL);
    }
    hk_take(reduction_counter(kind, type_num, plan.out_ndim));
    return result;
}

PyObject *hk_try_sum_axis(PyObject *array, PyObject *axis, PyObject *keepdims, PyObject *no_value) {
    return try_reduce_axis(array, axis, NULL, keepdims, no_value, HK_RED_SUM);
}

PyObject *hk_try_mean_axis(PyObject *array, PyObject *axis, PyObject *keepdims, PyObject *no_value) {
    return try_reduce_axis(array, axis, NULL, keepdims, no_value, HK_RED_MEAN);
}

PyObject *hk_try_var_axis(PyObject *array, PyObject *axis, PyObject *ddof, PyObject *keepdims, PyObject *no_value) {
    return try_reduce_axis(array, axis, ddof, keepdims, no_value, HK_RED_VAR);
}

PyObject *hk_try_std_axis(PyObject *array, PyObject *axis, PyObject *ddof, PyObject *keepdims, PyObject *no_value) {
    return try_reduce_axis(array, axis, ddof, keepdims, no_value, HK_RED_STD);
}
