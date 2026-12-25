/* Bit-packed integer columns: what the residuals of `_bp256.h` mean, and the operations on them.
 *
 * A column holds int64 values. An int32 or uint32 array is widened to int64 a block at a time when
 * it is packed, and narrowed again when it is decoded. Nothing in between knows the difference.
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
 * A block may leave out residuals that do not fit its width. The packed field of such a one is 0,
 * and its position and exact value go to the block's patches, in rising order of position. The
 * base (DELTA: the step) is then the smallest value (difference) that is not patched.
 *
 * Example: [7, 5, -1, 6] can be FOR with base 5, residuals [2, 0, 0, 1] of two bits, and one patch
 * of value -6 at position 2.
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

/* Element types of a dense array that goes in or comes out. */
enum { BP_INT64, BP_INT32, BP_UINT32 };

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
    const uint64_t *patch_ends;    /* patches before each block, and the total after the last */
    const uint16_t *patch_at;      /* position in its block */
    const uint64_t *patch_values;  /* the residual, modulo 2^64 */
} bp_col;

/* The same arrays while the encoder fills them. */
typedef struct {
    int64_t *bases, *steps, *mins, *maxs;
    uint8_t *widths, *modes;
    uint64_t *offsets, *patch_ends;
} bp_header;

/* Choose the form of every block and fill `h`. The payload then needs h->offsets[nblocks] bytes,
 * and the two patch arrays h->patch_ends[nblocks] elements each.
 * `mode` is BP_MODE_AUTO, or the form every block must take. Returns 1 if `x` never falls. */
int bp_plan(const void *x, int type, size_t n, int mode, const bp_header *h);

/* Write the payload and the patches `bp_plan` planned. */
void bp_pack(const void *x, int type, const bp_col *c, uint8_t *payload, uint16_t *patch_at, uint64_t *patch_values);

/* Bits for each value, patches included, over `samples` blocks spread evenly from the first to
 * the last: for deciding whether to encode at all. */
double bp_probe_bits(const void *x, int type, size_t n, int mode, size_t samples);

void bp_decode(const bp_col *c, int type, void *out);   /* `type` can hold every value */
int64_t bp_sum_i64(const bp_col *c);        /* wraps as int64 does */
int64_t bp_argmin_i64(const bp_col *c);     /* first index of the extreme; n > 0 */
int64_t bp_argmax_i64(const bp_col *c);

/* op: 0 GT, 1 GE, 2 LT, 3 LE, 4 EQ, 5 NE, as in `_bitmask.h`. Writes (n + 63) / 64 words, least
 * significant bit first, with zeros above n. */
void bp_cmp_bitmask_i64(const bp_col *c, int op, int64_t scalar, uint64_t *words);

/* lo <= hi, and `type` can hold both. */
void bp_clip(const bp_col *c, int64_t lo, int64_t hi, int type, void *out);

/* Insertion points of the needles in a column that never falls, as np.searchsorted. */
void bp_searchsorted_i64(const bp_col *c, const int64_t *needles, size_t m, int side_right, int64_t *out);

#endif
