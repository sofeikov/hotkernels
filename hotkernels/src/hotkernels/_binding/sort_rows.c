// Sorting along the rows of a matrix of a few columns: np.sort(m, axis=1),
// m.sort(axis=1) and np.argsort(m, axis=1). Not a hook of its own: the loops
// that the function hook of np.sort (hook_function.c) and the method hooks of
// sort and argsort (hook_method.c) share. See docs/short-row-sort-design.md.
//
// NumPy sorts such a matrix with one call of its sort per row, and on a row
// of a few elements that call is most of the time. The loops here sort every
// row in one pass, four rows at a time, one in each lane of a vector:
//
// - np.sort, by a sorting network per width: a fixed list of compare-exchanges
//   (SORT_NETWORK), with no branch to mispredict.
// - np.argsort, by counting: the place of element i is the number of
//   elements that sort before it, those with a smaller key and those with an
//   equal key and a smaller index. That is the stable order, by
//   construction.
//
// Which rows the loops answer, and which they hand to NumPy's own sort
// (sort_rows_by_numpy), is what makes the result NumPy's bit for bit:
//
// - np.sort of a row with no NaN and without zeros of both signs has one
//   right answer: equal elements are then the same bits, so any correct sort
//   gives NumPy's array. A row with a NaN or with both zeros is NumPy's:
//   which of -0.0 and 0.0 comes first, and the order of NaNs, are whatever
//   NumPy's algorithm does (on ARM64 a sorting network of Highway's, on
//   x86-64 one of x86-simd-sort's), and it is not stable.
// - np.argsort of a row with no two equal elements has one right answer too.
//   With equal elements the stable order is NumPy's for the stable kinds on
//   every platform, and for the default kind on ARM64, where NumPy sorts a
//   row of 16 elements or fewer by insertion (SORT_ROWS_DEFAULT_IS_STABLE).
//   Elsewhere, and for kind='heapsort', a row with equal elements is NumPy's.
//
// Rows handed to NumPy are gathered into a matrix of their own, which NumPy
// sorts as it would have sorted them in place: one call of its per-row sort
// on each contiguous row, with the kind the caller asked for. For rows of
// SORT_ROWS_MAX_COLS or fewer that sort's answer depends on the elements
// alone. A call that would hand more than a few rows to NumPy is NumPy's
// whole (SORT_ROWS_LEFT_SHARE).
#include "binding.h"

#include <stdlib.h>
#include <string.h>

// Widest row the loops sort. NumPy's default argsort sorts rows of up to this
// many elements by insertion on ARM64; from 17 it partitions first, and the
// order of equal elements is no longer the stable one (measured on NumPy
// 2.5.5: every matrix of 17 columns with ties differed).
#define SORT_ROWS_MAX_COLS 16

// Most compare-exchanges in a network, the one for 16 elements.
#define SORT_NETWORK_MAX 63

// Rows the argsort loop sorts at a time, one in each lane of a 32-byte vector.
#define SORT_ROWS_LANES 4

// The bits of a float64: the sign, and the magnitude of the infinities, above
// which every magnitude is a NaN's.
#define SORT_ROWS_SIGN 0x8000000000000000ULL
#define SORT_ROWS_INF_BITS 0x7ff0000000000000ULL

// Whether NumPy's default-kind argsort of a row of SORT_ROWS_MAX_COLS
// elements or fewer keeps equal elements in their order. On ARM64 NumPy has
// no vector argsort and its introsort sorts a stretch of 16 elements or fewer
// by insertion, which moves an element only past greater ones: stable. On
// x86-64 NumPy 2 hands 64-bit argsorts to x86-simd-sort (AVX2 and AVX-512),
// whose networks order equal keys in their own way.
#if defined(__aarch64__) || defined(__arm64__)
#define SORT_ROWS_DEFAULT_IS_STABLE true
#else
#define SORT_ROWS_DEFAULT_IS_STABLE false
#endif

// The sorting networks: pairs (a, b), a < b, after which element a is the
// smaller. Each was checked by the 0-1 principle on every input of zeros and
// ones (a network that sorts those sorts every input), and `delivery check`
// sorts every such row of every width again. Those for 2 to 10 elements are
// the shortest known; those for 11 to 16 are Batcher's odd-even merge sort
// for 16 elements with the comparators that reach past the row left out.
static const uint8_t SORT_NETWORK_SIZE[SORT_ROWS_MAX_COLS + 1] = {
    0, 0, 1, 3, 5, 9, 12, 16, 19, 25, 29, 38, 42, 48, 53, 59, 63,
};
static const uint8_t SORT_NETWORK[SORT_ROWS_MAX_COLS + 1][SORT_NETWORK_MAX][2] = {
    [2] = {{0, 1}},
    [3] = {{0, 2}, {0, 1}, {1, 2}},
    [4] = {{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}},
    [5] = {{0, 3}, {1, 4}, {0, 2}, {1, 3}, {0, 1}, {2, 4}, {1, 2}, {3, 4}, {2, 3}},
    [6] = {{0, 5}, {1, 3}, {2, 4}, {1, 2}, {3, 4}, {0, 3}, {2, 5}, {0, 1}, {2, 3}, {4, 5}, {1, 2}, {3, 4}},
    [7] = {{0, 6}, {2, 3}, {4, 5}, {0, 2}, {1, 4}, {3, 6}, {0, 1}, {2, 5},
           {3, 4}, {1, 2}, {4, 6}, {2, 3}, {4, 5}, {1, 2}, {3, 4}, {5, 6}},
    [8] = {{0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {0, 1}, {2, 3},
           {4, 5}, {6, 7}, {2, 4}, {3, 5}, {1, 4}, {3, 6}, {1, 2}, {3, 4}, {5, 6}},
    [9] = {{0, 3}, {1, 7}, {2, 5}, {4, 8}, {0, 7}, {2, 4}, {3, 8}, {5, 6}, {0, 2}, {1, 3}, {4, 5}, {7, 8}, {1, 4},
           {3, 6}, {5, 7}, {0, 1}, {2, 4}, {3, 5}, {6, 8}, {2, 3}, {4, 5}, {6, 7}, {1, 2}, {3, 4}, {5, 6}},
    [10] = {{0, 8}, {1, 9}, {2, 7}, {3, 5}, {4, 6}, {0, 2}, {1, 4}, {5, 8}, {7, 9}, {0, 3},
            {2, 4}, {5, 7}, {6, 9}, {0, 1}, {3, 6}, {8, 9}, {1, 5}, {2, 3}, {4, 8}, {6, 7},
            {1, 2}, {3, 5}, {4, 6}, {7, 8}, {2, 3}, {4, 5}, {6, 7}, {3, 4}, {5, 6}},
    [11] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {8, 10},
            {1, 2}, {5, 6}, {9, 10}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2},
            {3, 4}, {5, 6}, {9, 10}, {0, 8}, {1, 9}, {2, 10}, {4, 8}, {5, 9}, {6, 10}, {2, 4},
            {3, 5}, {6, 8}, {7, 9}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}},
    [12] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {8, 10},
            {9, 11}, {1, 2}, {5, 6}, {9, 10}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2},
            {3, 4}, {5, 6}, {9, 10}, {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 8}, {5, 9}, {6, 10},
            {7, 11}, {2, 4}, {3, 5}, {6, 8}, {7, 9}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}},
    [13] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {0, 2}, {1, 3}, {4, 6}, {5, 7},
            {8, 10}, {9, 11}, {1, 2}, {5, 6}, {9, 10}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {8, 12},
            {2, 4}, {3, 5}, {10, 12}, {1, 2}, {3, 4}, {5, 6}, {9, 10}, {11, 12}, {0, 8}, {1, 9},
            {2, 10}, {3, 11}, {4, 12}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {2, 4}, {3, 5}, {6, 8},
            {7, 9}, {10, 12}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}},
    [14] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {12, 13}, {0, 2}, {1, 3}, {4, 6}, {5, 7},
            {8, 10}, {9, 11}, {1, 2}, {5, 6}, {9, 10}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {8, 12}, {9, 13},
            {2, 4}, {3, 5}, {10, 12}, {11, 13}, {1, 2}, {3, 4}, {5, 6}, {9, 10}, {11, 12}, {0, 8},
            {1, 9}, {2, 10}, {3, 11}, {4, 12}, {5, 13}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {2, 4},
            {3, 5}, {6, 8}, {7, 9}, {10, 12}, {11, 13}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}},
    [15] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {12, 13}, {0, 2}, {1, 3}, {4, 6},
            {5, 7}, {8, 10}, {9, 11}, {12, 14}, {1, 2}, {5, 6}, {9, 10}, {13, 14}, {0, 4}, {1, 5},
            {2, 6}, {3, 7}, {8, 12}, {9, 13}, {10, 14}, {2, 4}, {3, 5}, {10, 12}, {11, 13}, {1, 2},
            {3, 4}, {5, 6}, {9, 10}, {11, 12}, {13, 14}, {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 12},
            {5, 13}, {6, 14}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {2, 4}, {3, 5}, {6, 8}, {7, 9},
            {10, 12}, {11, 13}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}, {13, 14}},
    [16] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}, {10, 11}, {12, 13}, {14, 15}, {0, 2},
            {1, 3}, {4, 6}, {5, 7}, {8, 10}, {9, 11}, {12, 14}, {13, 15}, {1, 2}, {5, 6},
            {9, 10}, {13, 14}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {8, 12}, {9, 13}, {10, 14},
            {11, 15}, {2, 4}, {3, 5}, {10, 12}, {11, 13}, {1, 2}, {3, 4}, {5, 6}, {9, 10},
            {11, 12}, {13, 14}, {0, 8}, {1, 9}, {2, 10}, {3, 11}, {4, 12}, {5, 13}, {6, 14},
            {7, 15}, {4, 8}, {5, 9}, {6, 10}, {7, 11}, {2, 4}, {3, 5}, {6, 8}, {7, 9},
            {10, 12}, {11, 13}, {1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12}, {13, 14}},
};

// Inlined into a caller even where the compiler would not: each function
// below is written once for any width and inlined into one function per
// width, where the width is a constant. The compiler then unrolls every loop
// over the row and keeps the row in registers.
#define SORT_ROWS_INLINE static inline __attribute__((always_inline))

// The element types the loops sort.
typedef enum { SORT_ROWS_F64, SORT_ROWS_I64, SORT_ROWS_NONE } sort_rows_type;

// 32-byte vectors of the compiler's own vector types, as in hook_function.c:
// two NEON registers on ARM64, one AVX2 register inside a function compiled
// for the kernels' level on x86-64.
typedef int64_t sort_rows_v4l __attribute__((vector_size(32)));

// A call leaves at most one row in SORT_ROWS_LEFT_SHARE, and
// SORT_ROWS_LEFT_FLOOR more, to NumPy; with more the whole call is NumPy's.
// A row left to NumPy costs the loop's look at it, two copies and NumPy's
// sort: with every row left, a matrix of 174,762 rows of six float64 took
// 6.9 ms where NumPy alone takes 4.5 (Apple M1 Pro). The loop stops at the
// row past the limit, so such a matrix costs NumPy's time and a pass over
// an eighth of it at most.
#define SORT_ROWS_LEFT_SHARE 8
#define SORT_ROWS_LEFT_FLOOR 64

// Rows a loop leaves to NumPy, by index. Grown as rows are found; touched
// with the interpreter lock released, so its memory comes from malloc.
typedef struct {
    // The row indices, in increasing order.
    npy_intp *rows;
    // How many there are, and room for how many.
    size_t count, capacity;
    // The most rows that may be left (SORT_ROWS_LEFT_SHARE).
    size_t limit;
    // True when there were more than `limit`, or memory for one more could
    // not be had: the call is NumPy's.
    bool failed;
} sort_rows_left;

// No rows left yet, of a matrix of `rows` rows.
static sort_rows_left sort_rows_none_left(size_t rows) {
    return (sort_rows_left){NULL, 0, 0, rows / SORT_ROWS_LEFT_SHARE + SORT_ROWS_LEFT_FLOOR, false};
}

// Add row `r` to the rows left to NumPy.
static void sort_rows_leave(sort_rows_left *left, size_t r) {
    if (left->failed) return;
    if (left->count == left->limit) {
        left->failed = true;
        return;
    }
    if (left->count == left->capacity) {
        const size_t capacity = left->capacity == 0 ? 64 : 2 * left->capacity;
        npy_intp *rows = realloc(left->rows, capacity * sizeof rows[0]);
        if (rows == NULL) {
            left->failed = true;
            return;
        }
        left->rows = rows;
        left->capacity = capacity;
    }
    left->rows[left->count++] = (npy_intp)r;
}

// ------------------------------------------------------------- np.sort

// The values of four rows, one in each lane: float64 and int64.
typedef double sort_rows_v4d __attribute__((vector_size(32)));

// Lane l of `v`, element i of a block's rows, as the element type.
#define SORT_ROWS_GATHER(v_type, x, W, i) {(x)[i], (x)[(W) + (i)], (x)[2 * (W) + (i)], (x)[3 * (W) + (i)]}

// Sort, in each lane, the W values at `v` by the network for W. A pair is
// exchanged when the second is less than the first, so in a lane with no NaN
// every pair ends in order; equal elements are not exchanged, which is no
// guarantee of stability in a network.
#define SORT_ROWS_NETWORK(v_type)                                                                    \
    SORT_ROWS_INLINE void sort_network_##v_type(v_type *v, const int W) {                             \
        _Pragma("GCC unroll 64") for (int k = 0; k < SORT_NETWORK_SIZE[W]; k++) {                    \
            const int a = SORT_NETWORK[W][k][0], b = SORT_NETWORK[W][k][1];                          \
            /* All ones in the lanes where v[b] < v[a]. */                                            \
            const sort_rows_v4l swap = (sort_rows_v4l)(v[b] < v[a]);                                  \
            const sort_rows_v4l low = ((sort_rows_v4l)v[b] & swap) | ((sort_rows_v4l)v[a] & ~swap);   \
            const sort_rows_v4l high = ((sort_rows_v4l)v[a] & swap) | ((sort_rows_v4l)v[b] & ~swap);  \
            v[a] = (v_type)low;                                                                       \
            v[b] = (v_type)high;                                                                      \
        }                                                                                             \
    }
SORT_ROWS_NETWORK(sort_rows_v4d)
SORT_ROWS_NETWORK(sort_rows_v4l)

// Bit l set for each row of a float64 block that holds a NaN or zeros of
// both signs: its order is NumPy's to decide. From the rows' values.
SORT_ROWS_INLINE unsigned sort_rows_undecided_double(const sort_rows_v4d *v, const int W) {
    sort_rows_v4l nan = {0}, negative_zero = {0}, positive_zero = {0};
    _Pragma("GCC unroll 16") for (int i = 0; i < W; i++) {
        const sort_rows_v4l bits = (sort_rows_v4l)v[i];
        nan |= (sort_rows_v4l)(v[i] != v[i]);
        negative_zero |= (sort_rows_v4l)(bits == (int64_t)SORT_ROWS_SIGN);
        positive_zero |= (sort_rows_v4l)(bits == 0);
    }
    const sort_rows_v4l undecided = nan | (negative_zero & positive_zero);
    unsigned lanes = 0;
    for (int l = 0; l < SORT_ROWS_LANES; l++) lanes |= (unsigned)(undecided[l] != 0) << l;
    return lanes;
}

// An int64 row always has one right answer.
SORT_ROWS_INLINE unsigned sort_rows_undecided_int64_t(const sort_rows_v4l *v, const int W) {
    (void)v;
    (void)W;
    return 0;
}

// The SORT_ROWS_LANES rows of W elements at `x`, sorted, to `y`, which may be
// `x`. The rows are read once, before anything is written. Returns bit l set
// for each row whose order is NumPy's to decide; that row is not written.
#define SORT_ROWS_BLOCK(c_type, v_type)                                                               \
    SORT_ROWS_INLINE unsigned sort_block_##c_type(const c_type *x, c_type *y, const int W) {          \
        v_type v[SORT_ROWS_MAX_COLS];                                                                 \
        _Pragma("GCC unroll 16") for (int i = 0; i < W; i++) v[i] = (v_type)SORT_ROWS_GATHER(v_type, x, W, i); \
        const unsigned undecided = sort_rows_undecided_##c_type(v, W);                                \
        sort_network_##v_type(v, W);                                                                  \
        _Pragma("GCC unroll 4") for (int l = 0; l < SORT_ROWS_LANES; l++) {                           \
            if ((undecided >> l) & 1) continue;                                                       \
            _Pragma("GCC unroll 16") for (int i = 0; i < W; i++) y[l * W + i] = v[i][l];              \
        }                                                                                             \
        return undecided;                                                                             \
    }
SORT_ROWS_BLOCK(double, sort_rows_v4d)
SORT_ROWS_BLOCK(int64_t, sort_rows_v4l)

// The loop of one width: every row of `m` sorted into `out`, which may be
// `m`; rows whose order NumPy decides are added to `left` and not written.
// Rows after the last whole group of lanes are copied to a block on the
// stack, padded with copies of the last row, and sorted the same way, so
// every row takes one path. Stops early once the call is NumPy's (`left`
// failed).
#define SORT_ROWS_WIDTH(c_type, W)                                                                    \
    static HK_NOINLINE HK_TARGET_KERNEL_LEVEL void sort_rows_##c_type##_##W(                           \
        const c_type *m, c_type *out, size_t rows, sort_rows_left *left) {                            \
        c_type tail[SORT_ROWS_LANES * W], tail_out[SORT_ROWS_LANES * W];                              \
        for (size_t r = 0; r < rows && !left->failed; r += SORT_ROWS_LANES) {                         \
            const size_t remaining = rows - r < SORT_ROWS_LANES ? rows - r : SORT_ROWS_LANES;          \
            const c_type *x = m + r * W;                                                              \
            c_type *y = out + r * W;                                                                  \
            if (remaining < SORT_ROWS_LANES) {                                                        \
                for (size_t l = 0; l < SORT_ROWS_LANES; l++)                                          \
                    memcpy(tail + l * W, m + (r + (l < remaining ? l : remaining - 1)) * W, W * sizeof tail[0]); \
                x = tail;                                                                             \
                y = tail_out;                                                                         \
            }                                                                                         \
            const unsigned undecided = sort_block_##c_type(x, y, W);                                  \
            if (y != tail_out) {                                                                      \
                for (unsigned l = 0; undecided >> l; l++)                                             \
                    if ((undecided >> l) & 1) sort_rows_leave(left, r + l);                           \
                continue;                                                                             \
            }                                                                                         \
            for (size_t l = 0; l < remaining; l++) {                                                  \
                if ((undecided >> l) & 1) sort_rows_leave(left, r + l);                               \
                else memcpy(out + (r + l) * W, tail_out + l * W, W * sizeof tail_out[0]);             \
            }                                                                                         \
        }                                                                                             \
    }

// Every width from 2 to SORT_ROWS_MAX_COLS, as X(width).
#define SORT_ROWS_EACH_WIDTH(X, c_type)                                                            \
    X(c_type, 2) X(c_type, 3) X(c_type, 4) X(c_type, 5) X(c_type, 6) X(c_type, 7) X(c_type, 8)     \
    X(c_type, 9) X(c_type, 10) X(c_type, 11) X(c_type, 12) X(c_type, 13) X(c_type, 14)             \
    X(c_type, 15) X(c_type, 16)

SORT_ROWS_EACH_WIDTH(SORT_ROWS_WIDTH, double)
SORT_ROWS_EACH_WIDTH(SORT_ROWS_WIDTH, int64_t)

#define SORT_ROWS_CASE(c_type, W) \
    case W: sort_rows_##c_type##_##W(m, out, rows, left); break;

// Sort the `rows` rows of `cols` elements, 1 to SORT_ROWS_MAX_COLS, at `m`
// into `out`, which may be `m`. A row of one element is itself.
#define SORT_ROWS_DISPATCH(c_type)                                                                \
    static void sort_rows_##c_type(const c_type *m, c_type *out, size_t rows, size_t cols,         \
                                   sort_rows_left *left) {                                        \
        switch (cols) {                                                                           \
            SORT_ROWS_EACH_WIDTH(SORT_ROWS_CASE, c_type)                                          \
            default:                                                                              \
                if (out != m) memcpy(out, m, rows * sizeof out[0]);                               \
                break;                                                                            \
        }                                                                                         \
    }
SORT_ROWS_DISPATCH(double)
SORT_ROWS_DISPATCH(int64_t)

// ---------------------------------------------------------- np.argsort

// The sort key of a float64, as a signed integer whose order is NumPy's
// order of the elements: a number's key is its magnitude, negated for a
// negative number, so -0.0 and 0.0 both have key 0 and are equal; every NaN,
// whatever its sign and payload, has the largest key there is, so NaNs are
// equal to each other and sort after everything else. For the four rows of a
// vector, from their bits.
SORT_ROWS_INLINE sort_rows_v4l argsort_key_double(sort_rows_v4l bits) {
    const sort_rows_v4l magnitude = bits & (sort_rows_v4l){0} + INT64_MAX;
    // All ones in the lanes of a negative number, zero elsewhere.
    const sort_rows_v4l negative = bits >> 63;
    const sort_rows_v4l key = (magnitude ^ negative) - negative;
    const sort_rows_v4l nan = (sort_rows_v4l)(magnitude > (int64_t)SORT_ROWS_INF_BITS);
    return (key & ~nan) | (nan & INT64_MAX);
}

// The sort key of an int64 is the element.
SORT_ROWS_INLINE sort_rows_v4l argsort_key_int64_t(sort_rows_v4l bits) {
    return bits;
}

// The stable argsort of the SORT_ROWS_LANES rows of W elements at `x`, each
// to its W indices at `out`. Element i of a row goes to place
//
//     #{j < i : key[j] <= key[i]} + #{j > i : key[j] < key[i]},
//
// the number of elements that sort before it when equal keys keep their
// order. Each pair (j, i), j < i, is compared once: when key[j] <= key[i] it
// counts for i, and otherwise for j. The places of a row are always 0 to
// W - 1, each once, whatever the keys, so the indices land inside the row.
// The row is read once.
//
// With `watch_ties`, returns in bit l whether row l holds two equal keys:
// the sorted keys are laid out by their places and neighbours compared.
#define ARGSORT_ROWS_BLOCK(c_type)                                                                \
    SORT_ROWS_INLINE unsigned argsort_block_##c_type(const c_type *x, npy_intp *out, const int W, \
                                                      const bool watch_ties) {                    \
        sort_rows_v4l key[SORT_ROWS_MAX_COLS], place[SORT_ROWS_MAX_COLS];                         \
        _Pragma("GCC unroll 16") for (int i = 0; i < W; i++) {                                    \
            sort_rows_v4l bits;                                                                   \
            for (int l = 0; l < SORT_ROWS_LANES; l++) memcpy((int64_t *)&bits + l, &x[l * W + i], sizeof(int64_t)); \
            key[i] = argsort_key_##c_type(bits);                                                  \
            place[i] = (sort_rows_v4l){0};                                                        \
        }                                                                                         \
        _Pragma("GCC unroll 16") for (int i = 1; i < W; i++) {                                    \
            _Pragma("GCC unroll 16") for (int j = 0; j < i; j++) {                                \
                /* All ones where key[j] <= key[i]: one for i, else one for j. */                 \
                const sort_rows_v4l before = (sort_rows_v4l)(key[j] <= key[i]);                   \
                place[i] -= before;                                                               \
                place[j] += before + 1;                                                           \
            }                                                                                     \
        }                                                                                         \
        _Pragma("GCC unroll 4") for (int l = 0; l < SORT_ROWS_LANES; l++) {                       \
            _Pragma("GCC unroll 16") for (int i = 0; i < W; i++) out[l * W + place[i][l]] = i;    \
        }                                                                                         \
        unsigned ties = 0;                                                                        \
        if (watch_ties) {                                                                         \
            for (int l = 0; l < SORT_ROWS_LANES; l++) {                                           \
                int64_t sorted[SORT_ROWS_MAX_COLS];                                               \
                for (int i = 0; i < W; i++) sorted[place[i][l]] = key[i][l];                      \
                bool tie = false;                                                                 \
                for (int i = 1; i < W; i++) tie |= sorted[i] == sorted[i - 1];                    \
                ties |= (unsigned)tie << l;                                                       \
            }                                                                                     \
        }                                                                                         \
        return ties;                                                                              \
    }
ARGSORT_ROWS_BLOCK(double)
ARGSORT_ROWS_BLOCK(int64_t)

// The loop of one width: the argsort of every row of `m` into `out`. Rows
// after the last whole group of lanes are copied to a block of the stack,
// padded with copies of the last row, and sorted the same way, so every row
// takes one path. With `watch_ties`, rows with equal keys are added to `left`
// (their indices are written all the same, and replaced by NumPy's). Stops
// early once the call is NumPy's (`left` failed).
#define ARGSORT_ROWS_WIDTH(c_type, W)                                                                \
    static HK_NOINLINE HK_TARGET_KERNEL_LEVEL void argsort_rows_##c_type##_##W(                       \
        const c_type *m, npy_intp *out, size_t rows, bool watch_ties, sort_rows_left *left) {        \
        c_type tail[SORT_ROWS_LANES * W];                                                            \
        npy_intp tail_out[SORT_ROWS_LANES * W];                                                      \
        for (size_t r = 0; r < rows && !left->failed; r += SORT_ROWS_LANES) {                        \
            const size_t remaining = rows - r < SORT_ROWS_LANES ? rows - r : SORT_ROWS_LANES;         \
            const c_type *x = m + r * W;                                                             \
            npy_intp *y = out + r * W;                                                               \
            if (remaining < SORT_ROWS_LANES) {                                                       \
                for (size_t l = 0; l < SORT_ROWS_LANES; l++)                                         \
                    memcpy(tail + l * W, m + (r + (l < remaining ? l : remaining - 1)) * W, W * sizeof tail[0]); \
                x = tail;                                                                            \
                y = tail_out;                                                                        \
            }                                                                                        \
            const unsigned ties = argsort_block_##c_type(x, y, W, watch_ties);                       \
            if (y == tail_out) memcpy(out + r * W, tail_out, remaining * W * sizeof tail_out[0]);    \
            for (unsigned l = 0; l < remaining && ties >> l; l++)                                    \
                if ((ties >> l) & 1) sort_rows_leave(left, r + l);                                   \
        }                                                                                            \
    }

SORT_ROWS_EACH_WIDTH(ARGSORT_ROWS_WIDTH, double)
SORT_ROWS_EACH_WIDTH(ARGSORT_ROWS_WIDTH, int64_t)

#define ARGSORT_ROWS_CASE(c_type, W) \
    case W: argsort_rows_##c_type##_##W(m, out, rows, watch_ties, left); break;

// The argsort of the `rows` rows of `cols` elements, 1 to
// SORT_ROWS_MAX_COLS, at `m` into `out`. A row of one element is index 0.
#define ARGSORT_ROWS_DISPATCH(c_type)                                                               \
    static void argsort_rows_##c_type(const c_type *m, npy_intp *out, size_t rows, size_t cols,      \
                                      bool watch_ties, sort_rows_left *left) {                       \
        switch (cols) {                                                                             \
            SORT_ROWS_EACH_WIDTH(ARGSORT_ROWS_CASE, c_type)                                         \
            default:                                                                                \
                memset(out, 0, rows * sizeof out[0]);                                               \
                break;                                                                              \
        }                                                                                           \
    }
ARGSORT_ROWS_DISPATCH(double)
ARGSORT_ROWS_DISPATCH(int64_t)

// ------------------------------------------------------ the calls

bool hk_sort_rows_kind(PyObject *axis, PyObject *kind, PyObject *order, PyObject *stable, NPY_SORTKIND *sort_kind) {
    if (axis != NULL && !hk_is_last_axis(axis)) return false;
    if (!hk_is_absent(order)) return false;
    if (hk_is_absent(kind)) {
        if (hk_is_absent(stable) || stable == Py_False) *sort_kind = NPY_QUICKSORT;
        else if (stable == Py_True) *sort_kind = NPY_STABLESORT;
        else return false;
        return true;
    }
    // NumPy raises when both are given.
    if (!hk_is_absent(stable) || !PyUnicode_CheckExact(kind)) return false;
    if (hk_text_is(kind, "quicksort")) *sort_kind = NPY_QUICKSORT;
    else if (hk_text_is(kind, "stable") || hk_text_is(kind, "mergesort")) *sort_kind = NPY_STABLESORT;
    else if (hk_text_is(kind, "heapsort")) *sort_kind = NPY_HEAPSORT;
    else return false;
    return true;
}

// The element type of a matrix the loops sort: exactly an ndarray, of two
// dimensions, C-ordered and aligned, in native byte order, with 1 to
// SORT_ROWS_MAX_COLS columns and at least one row, of float64 or of a 64-bit
// integer type (C's long and long long are two NumPy types and both are
// 64 bits on the platforms the binding is built for). SORT_ROWS_NONE for
// anything else, which is NumPy's.
static sort_rows_type sort_rows_type_of(PyObject *array) {
    if (!hk_is_plain_array(array)) return SORT_ROWS_NONE;
    PyArrayObject *a = (PyArrayObject *)array;
    if (PyArray_NDIM(a) != 2 || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a)) {
        return SORT_ROWS_NONE;
    }
    const npy_intp rows = PyArray_DIM(a, 0), cols = PyArray_DIM(a, 1);
    if (rows < 1 || cols < 1 || cols > SORT_ROWS_MAX_COLS) return SORT_ROWS_NONE;
    switch (PyArray_TYPE(a)) {
    case NPY_DOUBLE: return hk_ftz_enabled() ? SORT_ROWS_NONE : SORT_ROWS_F64;
#if NPY_SIZEOF_LONG == 8
    case NPY_LONG: return SORT_ROWS_I64;
#endif
#if NPY_SIZEOF_LONGLONG == 8
    case NPY_LONGLONG: return SORT_ROWS_I64;
#endif
    default: return SORT_ROWS_NONE;
    }
}

// Hand the rows listed in `left` to NumPy: they are copied from `source`, a
// matrix of `cols` columns, into a matrix of their own, which NumPy sorts
// (or argsorts) along its rows with `kind`, and its rows are copied to the
// same rows of `target`, whose rows are `row_bytes` long. Returns 0, or -1
// with an exception set. Needs the interpreter lock.
static int sort_rows_by_numpy(PyArrayObject *source, char *target, npy_intp row_bytes, const sort_rows_left *left,
                              NPY_SORTKIND kind, bool argsort) {
    const npy_intp cols = PyArray_DIM(source, 1);
    npy_intp dims[2] = {(npy_intp)left->count, cols};
    PyArray_Descr *descr = PyArray_DESCR(source);
    Py_INCREF(descr);
    PyObject *rows = PyArray_NewFromDescr(&PyArray_Type, descr, 2, dims, NULL, NULL, 0, NULL);
    if (rows == NULL) return -1;
    const npy_intp source_bytes = cols * PyArray_ITEMSIZE(source);
    const char *from = PyArray_BYTES(source);
    char *gathered = PyArray_BYTES((PyArrayObject *)rows);
    for (size_t k = 0; k < left->count; k++) {
        memcpy(gathered + k * source_bytes, from + left->rows[k] * source_bytes, (size_t)source_bytes);
    }
    PyObject *sorted;
    if (argsort) {
        sorted = PyArray_ArgSort((PyArrayObject *)rows, -1, kind);
        Py_DECREF(rows);
    } else {
        sorted = PyArray_Sort((PyArrayObject *)rows, -1, kind) == 0 ? rows : NULL;
        if (sorted == NULL) Py_DECREF(rows);
    }
    if (sorted == NULL) return -1;
    const char *answers = PyArray_BYTES((PyArrayObject *)sorted);
    for (size_t k = 0; k < left->count; k++) {
        memcpy(target + left->rows[k] * row_bytes, answers + k * row_bytes, (size_t)row_bytes);
    }
    Py_DECREF(sorted);
    return 0;
}

// Sort the rows of `source` into the matrix at `target`, which is `source`'s
// data for a sort in place and a new matrix's otherwise: the loops, then
// NumPy for the rows they leave. Returns true when done. Returns false, with
// no exception set, when memory ran out; `target` then holds rows that are
// either sorted as NumPy sorts them or as they were, so NumPy can sort it
// again with the same result.
static bool sort_rows_into(PyArrayObject *source, sort_rows_type type, char *target, NPY_SORTKIND kind) {
    const size_t rows = (size_t)PyArray_DIM(source, 0), cols = (size_t)PyArray_DIM(source, 1);
    sort_rows_left left = sort_rows_none_left(rows);
    HK_BEGIN_NOGIL(rows * cols)
    if (type == SORT_ROWS_F64) sort_rows_double(PyArray_DATA(source), (double *)target, rows, cols, &left);
    else sort_rows_int64_t(PyArray_DATA(source), (int64_t *)target, rows, cols, &left);
    HK_END_NOGIL
    bool done = !left.failed;
    if (done && left.count > 0) {
        done = sort_rows_by_numpy(source, target, (npy_intp)(cols * sizeof(int64_t)), &left, kind, false) == 0;
        if (!done) PyErr_Clear();
    }
    free(left.rows);
    return done;
}

int hk_try_sort_rows_in_place(PyObject *array, NPY_SORTKIND kind) {
    const sort_rows_type type = sort_rows_type_of(array);
    if (type == SORT_ROWS_NONE || !PyArray_ISWRITEABLE((PyArrayObject *)array)) return 0;
    PyArrayObject *a = (PyArrayObject *)array;
    if (!sort_rows_into(a, type, PyArray_BYTES(a), kind)) return 0;
    hk_take(type == SORT_ROWS_F64 ? HK_SORT_ROWS_F64 : HK_SORT_ROWS_I64);
    return 1;
}

PyObject *hk_try_sort_rows(PyObject *array, NPY_SORTKIND kind) {
    const sort_rows_type type = sort_rows_type_of(array);
    if (type == SORT_ROWS_NONE) return NULL;
    PyArrayObject *a = (PyArrayObject *)array;
    PyObject *result = PyArray_NewLikeArray(a, NPY_CORDER, NULL, 0);
    if (result == NULL) {
        PyErr_Clear();
        return NULL;
    }
    if (!sort_rows_into(a, type, PyArray_BYTES((PyArrayObject *)result), kind)) {
        Py_DECREF(result);
        return NULL;
    }
    hk_take(type == SORT_ROWS_F64 ? HK_SORT_ROWS_F64 : HK_SORT_ROWS_I64);
    return result;
}

PyObject *hk_try_argsort_rows(PyObject *array, NPY_SORTKIND kind) {
    const sort_rows_type type = sort_rows_type_of(array);
    if (type == SORT_ROWS_NONE) return NULL;
    PyArrayObject *a = (PyArrayObject *)array;
    const size_t rows = (size_t)PyArray_DIM(a, 0), cols = (size_t)PyArray_DIM(a, 1);
    PyObject *result = PyArray_SimpleNew(2, PyArray_DIMS(a), NPY_INTP);
    if (result == NULL) {
        PyErr_Clear();
        return NULL;
    }
    npy_intp *out = PyArray_DATA((PyArrayObject *)result);
    // Equal elements keep their order in the loop: NumPy's order for the
    // stable kinds, and for the default kind where SORT_ROWS_DEFAULT_IS_STABLE.
    const bool watch_ties = !(kind == NPY_STABLESORT || (kind == NPY_QUICKSORT && SORT_ROWS_DEFAULT_IS_STABLE));
    sort_rows_left left = sort_rows_none_left(rows);
    HK_BEGIN_NOGIL(rows * cols)
    if (type == SORT_ROWS_F64) argsort_rows_double(PyArray_DATA(a), out, rows, cols, watch_ties, &left);
    else argsort_rows_int64_t(PyArray_DATA(a), out, rows, cols, watch_ties, &left);
    HK_END_NOGIL
    bool done = !left.failed;
    if (done && left.count > 0) {
        done = sort_rows_by_numpy(a, (char *)out, (npy_intp)(cols * sizeof(npy_intp)), &left, kind, true) == 0;
        if (!done) PyErr_Clear();
    }
    free(left.rows);
    if (!done) {
        Py_DECREF(result);
        return NULL;
    }
    hk_take(type == SORT_ROWS_F64 ? HK_ARGSORT_ROWS_F64 : HK_ARGSORT_ROWS_I64);
    return result;
}
