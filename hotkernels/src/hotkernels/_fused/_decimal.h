/* Decimal float64 columns compared directly on bit-packed integers without decoding (issue 662).
 *
 * Each block of up to 1,024 float64 values stores either raw IEEE-754 doubles (DEC_MODE_RAW) or
 * scaled integers q in [-2^51, 2^51 - 1] packed with `_bp256.h` above `base = q_min`.
 * Three exact decoders cover the common ways decimal floats arise in NumPy:
 *
 *   DEC_MODE_DIV  decode(q) = (double)q / 10^scale     (e.g. np.round(x, 2))
 *   DEC_MODE_MUL  decode(q) = (double)q * 10^-scale    (e.g. ints * 0.01)
 *   DEC_MODE_INT  decode(q) = (double)q * 10^scale     (e.g. exact integers / multiples of 10^s)
 *   DEC_MODE_RAW  payload holds raw little-endian doubles; exc_count is 0
 *
 * Values that do not round-trip bit-for-bit (-0.0, NaNs with payloads, infinities, subnormals,
 * non-decimals, or outliers promoted to narrow the block) are stored in the exception list with
 * their exact 64-bit IEEE-754 bit pattern.
 *
 * Because decode(q) is monotonically non-decreasing in q, any IEEE-754 scalar comparison against a
 * non-NaN threshold reduces to an integer bound found by binary search with the decoder itself,
 * then executes on the packed residuals with zero float decoding. Exceptions are patched byte-by-
 * byte using exact IEEE-754 comparisons.
 */
#ifndef HOTKERNELS_LAZY_DECIMAL_H
#define HOTKERNELS_LAZY_DECIMAL_H

#include <stddef.h>
#include <stdint.h>

#define DEC_BLOCK_SIZE 1024
#define DEC_Q_MIN      (-(INT64_C(1) << 51))
#define DEC_Q_MAX      ((INT64_C(1) << 51) - 1)
#define DEC_MAX_SCALE  18

enum {
    DEC_MODE_DIV = 0,
    DEC_MODE_MUL = 1,
    DEC_MODE_INT = 2,
    DEC_MODE_RAW = 3
};

/* A read-only view of an encoded decimal float64 column of `n` values in ceil(n / 1024) blocks. */
typedef struct {
    size_t n;
    const uint8_t *payload;
    const int64_t *bases;      /* minimum packed q (or 0 for RAW) */
    const int64_t *q_maxs;     /* maximum packed q (or 0 for RAW) */
    const uint8_t *widths;     /* bits per residual, 0..64 (or 0 for RAW) */
    const uint8_t *modes;      /* DEC_MODE_* */
    const uint8_t *scales;     /* 0..18 (0 for RAW) */
    const uint64_t *offsets;   /* byte offset of each block, and total after last */
    const uint64_t *exc_ends;  /* exceptions before each block, and total after last */
    const uint16_t *exc_pos;   /* position inside block, strictly rising within each block */
    const uint64_t *exc_bits;  /* raw IEEE-754 bits of each exception */
} dec_col;

/* Owned heap buffers produced by `dec_encode`. Free each buffer with `free()` (or transfer ownership
 * to NumPy arrays). */
typedef struct {
    size_t n;
    size_t nblocks;
    uint8_t *payload;
    size_t payload_bytes;
    int64_t *bases;
    int64_t *q_maxs;
    uint8_t *widths;
    uint8_t *modes;
    uint8_t *scales;
    uint64_t *offsets;
    uint64_t *exc_ends;
    uint16_t *exc_pos;
    uint64_t *exc_bits;
    size_t total_exc;
} dec_owned;

/* Estimate average bits per value (payload + exceptions, excluding block headers) over `samples`
 * evenly spaced blocks. Returns 64.0 when no decimal model beats raw float64. */
double dec_probe_bits(const double *x, size_t n, size_t samples);

/* Encode `x[n]` into freshly malloc'd buffers in `out`. Returns 1 on success, 0 on allocation failure. */
int dec_encode(const double *x, size_t n, size_t samples, dec_owned *out);

/* Free all buffers held by `out`. Safe on partially initialized structs zeroed before `dec_encode`. */
void dec_owned_free(dec_owned *out);

/* Bit-exact IEEE-754 decode of `c` into `out[c->n]`. Preserves -0.0, infinities, subnormals, and
 * NaN payloads (including signalling NaNs). */
void dec_decode(const dec_col *c, double *out);

/* Compare `c` against `scalar` without decoding packed values.
 * `op`: 0 GT, 1 GE, 2 LT, 3 LE, 4 EQ, 5 NE (as in `_bitmask.h`).
 * Writes `(n + 63) / 64` LSB-first uint64 words with zeroed tail padding bits. */
void dec_cmp_bitmask_f64(const dec_col *c, int op, double scalar, uint64_t *words);

/* Fused single-pass `(c op1 c1) <combine> (c op2 c2)` without decoding packed values.
 * `combine`: BM_OP_AND (0), BM_OP_OR (1), BM_OP_XOR (2). */
void dec_cmp_range_f64(const dec_col *c, int op1, double c1, int op2, double c2,
                       int combine, uint64_t *words);

/* Unary floating-point predicate on `c`: BM_PRED_ISFINITE (0), BM_PRED_ISNAN (1), BM_PRED_ISINF (2). */
void dec_unary_pred_f64(const dec_col *c, int pred, uint64_t *words);

#endif
