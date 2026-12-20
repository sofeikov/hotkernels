/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) symbolic array kernels.
 *
 * Covers arithmetic progressions (`Arange`) and uniform repeats (`Repeat`)
 * without materializing intermediate buffers. Compiled with `-ffp-contract=off`
 * so floating-point rounding matches NumPy's `arange` and ufunc loops bit for bit.
 */
#ifndef HOTKERNELS_LAZY_SYMBOLIC_H
#define HOTKERNELS_LAZY_SYMBOLIC_H

#include <stddef.h>
#include <stdint.h>

/* Binary arithmetic opcodes matching Python dispatch in `fuse.py`. */
enum {
    SYM_OP_ADD = 0,
    SYM_OP_SUB = 1,
    SYM_OP_MUL = 2,
    SYM_OP_DIV = 3
};

/* Comparison opcodes matching `_bitmask.h`. */
enum {
    SYM_CMP_GT = 0,
    SYM_CMP_GE = 1,
    SYM_CMP_LT = 2,
    SYM_CMP_LE = 3,
    SYM_CMP_EQ = 4,
    SYM_CMP_NE = 5
};

/* Binary op between dense `float64[n]` and symbolic `arange(start, step)`.
 * `reverse == 0`: `arr[i] op (start + i * step)`.
 * `reverse == 1`: `(start + i * step) op arr[i]`.
 * Returns sticky hardware FP exception flags (`FE_*`) raised during the loop.
 */
int sym_arange_binop_f64(const double *arr, double start, double step,
                         int op, int reverse, double *out, size_t n);

/* Binary op between dense `int64[n]` and symbolic `arange(start, step)` (wrapping mod 2^64). */
void sym_arange_binop_i64(const int64_t *arr, int64_t start, int64_t step,
                          int op, int reverse, int64_t *out, size_t n);

/* Binary op between dense `int32[n]` and symbolic `arange(start, step)` (wrapping mod 2^32). */
void sym_arange_binop_i32(const int32_t *arr, int32_t start, int32_t step,
                          int op, int reverse, int32_t *out, size_t n);

/* Fused affine op `arr[i] op (scale * (start + i * step) + offset)` for `float64`. */
int sym_arange_affine_f64(const double *arr, double start, double step,
                          double scale, double offset, int op, double *out, size_t n);

/* Comparison between dense `float64[n]` and symbolic `arange(start, step)`, emitting packed uint64 words. */
void sym_arange_cmp_bitmask_f64(const double *arr, double start, double step,
                                int cmp_op, int reverse, uint64_t *words, size_t n);

/* Comparison between dense `int64[n]` and symbolic `arange(start, step)`, emitting packed uint64 words. */
void sym_arange_cmp_bitmask_i64(const int64_t *arr, int64_t start, int64_t step,
                                int cmp_op, int reverse, uint64_t *words, size_t n);

/* Binary op between dense `float64[total]` and 1D/flattened uniform repeat of `src[src_n]` with `repeats`. */
int sym_repeat_binop_f64(const double *arr, const double *src, size_t src_n,
                         size_t repeats, int op, int reverse, double *out);

/* Binary op between dense `float64[rows * cols * repeats]` and 2D row-wise repeat along axis=1. */
int sym_repeat_axis1_binop_f64(const double *arr, const double *src, size_t rows,
                               size_t cols, size_t repeats, int op, int reverse, double *out);

/* Binary op between dense `float64[rows * repeats * cols]` and 2D col-wise repeat along axis=0. */
int sym_repeat_axis0_binop_f64(const double *arr, const double *src, size_t rows,
                               size_t cols, size_t repeats, int op, int reverse, double *out);

#endif
