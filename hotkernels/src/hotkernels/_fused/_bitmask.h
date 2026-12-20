/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) kernels for 1-bit LSB-first packed boolean masks.
 *
 * Invariant: every word buffer has length `(n + 63) / 64` uint64_t words, bit `k` of `words[i]`
 * corresponds to logical element `64 * i + k`, and any trailing padding bits beyond `n` are 0.
 */
#ifndef HOTKERNELS_LAZY_BITMASK_H
#define HOTKERNELS_LAZY_BITMASK_H

#include <stddef.h>
#include <stdint.h>

/* Comparison operator codes shared with `fuse.py`. */
enum {
    BM_CMP_GT = 0,
    BM_CMP_GE = 1,
    BM_CMP_LT = 2,
    BM_CMP_LE = 3,
    BM_CMP_EQ = 4,
    BM_CMP_NE = 5
};

/* Binary logical/bitwise combine codes. */
enum {
    BM_OP_AND = 0,
    BM_OP_OR = 1,
    BM_OP_XOR = 2
};

/* Unary floating-point predicate codes. */
enum {
    BM_PRED_ISFINITE = 0,
    BM_PRED_ISNAN = 1,
    BM_PRED_ISINF = 2
};

/* Supported element dtype tags for comparison, where, and maskfill kernels. */
enum {
    BM_DT_F64 = 0,
    BM_DT_F32 = 1,
    BM_DT_I64 = 2,
    BM_DT_I32 = 3
};

static inline size_t
bm_word_count(size_t n)
{
    return (n + 63U) >> 6;
}

static inline uint64_t
bm_tail_mask(size_t n)
{
    size_t rem = n & 63U;
    return rem ? ((1ULL << rem) - 1ULL) : ~0ULL;
}

void bm_pack(const uint8_t *src, uint64_t *dst, size_t n);
void bm_unpack(const uint64_t *src, uint8_t *dst, size_t n);

void bm_cmp_scalar_f64(const double *src, uint64_t *dst, size_t n, int op, double scalar);
void bm_cmp_scalar_f32(const float *src, uint64_t *dst, size_t n, int op, float scalar);
void bm_cmp_scalar_i64(const int64_t *src, uint64_t *dst, size_t n, int op, int64_t scalar);
void bm_cmp_scalar_i32(const int32_t *src, uint64_t *dst, size_t n, int op, int32_t scalar);

void bm_cmp_array_f64(const double *a, const double *b, uint64_t *dst, size_t n, int op);
void bm_cmp_array_f32(const float *a, const float *b, uint64_t *dst, size_t n, int op);
void bm_cmp_array_i64(const int64_t *a, const int64_t *b, uint64_t *dst, size_t n, int op);
void bm_cmp_array_i32(const int32_t *a, const int32_t *b, uint64_t *dst, size_t n, int op);

void bm_cmp_range_f64(const double *src, uint64_t *dst, size_t n, int op1, double c1, int op2, double c2, int combine);
void bm_cmp_range_f32(const float *src, uint64_t *dst, size_t n, int op1, float c1, int op2, float c2, int combine);
void bm_cmp_range_i64(const int64_t *src, uint64_t *dst, size_t n, int op1, int64_t c1, int op2, int64_t c2, int combine);
void bm_cmp_range_i32(const int32_t *src, uint64_t *dst, size_t n, int op1, int32_t c1, int op2, int32_t c2, int combine);

void bm_unary_pred_f64(const double *src, uint64_t *dst, size_t n, int pred);
void bm_unary_pred_f32(const float *src, uint64_t *dst, size_t n, int pred);

void bm_binop(const uint64_t *a, const uint64_t *b, uint64_t *dst, size_t n, int op);
void bm_not(const uint64_t *src, uint64_t *dst, size_t n);

int bm_any(const uint64_t *src, size_t n);
int bm_all(const uint64_t *src, size_t n);
size_t bm_count(const uint64_t *src, size_t n);
size_t bm_nonzero(const uint64_t *src, int64_t *dst, size_t n, size_t capacity);

size_t bm_compress(const void *data, const uint64_t *mask, void *dst, size_t n, size_t itemsize);
void bm_where(const uint64_t *mask, const void *a, int a_is_scalar, const void *b, int b_is_scalar,
              void *dst, size_t n, size_t itemsize);
void bm_maskfill(void *target, const uint64_t *mask, const void *val, int val_mode, size_t n, size_t itemsize);

/* `val_mode` for `bm_maskfill`. */
enum {
    BM_VAL_SCALAR = 0,
    BM_VAL_FULL = 1,
    BM_VAL_COMPRESSED = 2
};

#endif /* HOTKERNELS_LAZY_BITMASK_H */
