/* Bit-packed int64 columns: what the residuals of `_bp256.h` mean, and the operations on them.
 *
 * A column is cut into blocks of 1,024 values. Each block is stored in one of two forms, with all
 * arithmetic modulo 2^64, so that every int64 input decodes exactly:
 *
 *   FOR    x[k] = base + r[k]                              base = the block's minimum
 *   DELTA  x[k] = base + step * k + (r[0] + ... + r[k])    base = x[0], r[0] = 0,
 *                                                          step = the smallest first difference
 *
 * Example: [100, 110, 121, 130] is DELTA with base 100, step 9 and residuals [0, 1, 2, 0].
 *
 * Each block also stores its true minimum and maximum. They answer argmin and argmax up to the
 * position, and decide most blocks of a comparison without reading the payload.
 */
#ifndef HOTKERNELS_LAZY_BITPACKED_H
#define HOTKERNELS_LAZY_BITPACKED_H

#include <stddef.h>
#include <stdint.h>

#define BP_BLOCK_SIZE 1024
#define BP_MODE_AUTO  (-1)
#define BP_MODE_FOR   0
#define BP_MODE_DELTA 1

/* A packed column of `n` values in ceil(n / 1024) blocks. */
typedef struct {
    size_t n;
    const uint8_t *payload;
    const int64_t *bases;
    const int64_t *steps;      /* DELTA only; 0 for a FOR block */
    const int64_t *mins;
    const int64_t *maxs;
    const uint8_t *widths;     /* bits of a residual, 0..64 */
    const uint8_t *modes;
    const uint64_t *offsets;   /* byte offset of each block, and the total after the last */
} bp_col;

/* The same arrays while the encoder fills them. */
typedef struct {
    int64_t *bases, *steps, *mins, *maxs;
    uint8_t *widths, *modes;
    uint64_t *offsets;
} bp_header;

/* Choose the form of every block and fill `h`. The payload then needs h->offsets[nblocks] bytes.
 * `mode` is BP_MODE_AUTO, or the form every block must take. Returns 1 if `x` never falls. */
int bp_plan_i64(const int64_t *x, size_t n, int mode, const bp_header *h);

/* Write the payload `bp_plan_i64` planned. */
void bp_pack_i64(const int64_t *x, const bp_col *c, uint8_t *payload);

/* Width and form of the first block, for deciding whether to encode at all. */
unsigned bp_probe_width_i64(const int64_t *x, size_t n, int *mode);

void bp_decode_i64(const bp_col *c, int64_t *out);
int64_t bp_sum_i64(const bp_col *c);        /* wraps as int64 does */
int64_t bp_argmin_i64(const bp_col *c);     /* first index of the extreme; n > 0 */
int64_t bp_argmax_i64(const bp_col *c);

/* op: 0 GT, 1 GE, 2 LT, 3 LE, 4 EQ, 5 NE, as in `_bitmask.h`. Writes (n + 63) / 64 words, least
 * significant bit first, with zeros above n. */
void bp_cmp_bitmask_i64(const bp_col *c, int op, int64_t scalar, uint64_t *words);

void bp_clip_i64(const bp_col *c, int64_t lo, int64_t hi, int64_t *out);   /* lo <= hi */

/* Insertion points of the needles in a column that never falls, as np.searchsorted. */
void bp_searchsorted_i64(const bp_col *c, const int64_t *needles, size_t m, int side_right, int64_t *out);

#endif
