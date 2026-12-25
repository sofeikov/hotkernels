/* Bit-packed blocks of unsigned residuals that decode in the order of the array, 256 bits a row.
 *
 * A block holds up to 1,024 residuals of w bits each, w in 0..64:
 *
 *   T = the smallest of 8, 16, 32, 64 with w <= T: the lane type
 *   L = 256 / T: lanes in a row
 *   value i of a group is in row i / L, lane i % L
 *   lane l packs its T rows, w bits each and least significant bit first, into w words of T bits
 *   word k of all lanes is stored together, as 32 consecutive bytes
 *
 * T rows of L lanes are always 256 values, whatever the width: that is a group, it takes exactly
 * 32 * w bytes, and it can be decoded alone. A full block is four groups. A block of fewer values
 * stores ceil(count / 256) groups, padded with zero residuals, so no kernel ever meets a partial
 * row and nothing is read or written outside the payload.
 *
 * Example: w = 12 gives T = 16 and L = 16. Value 300 is in group 1, there in row 2 and lane 12;
 * its field starts at bit 2 * 12 = 24 of that lane, so in word 1 at bit 8, and its top four bits
 * are the low four bits of word 2.
 *
 * At w = 8, 16, 32 and 64 the payload is a plain little-endian array of that type.
 *
 * What the residuals mean is `_bitpacked.h`'s business. docs/compression-models-design.md
 * describes both.
 */
#ifndef HOTKERNELS_LAZY_BP256_H
#define HOTKERNELS_LAZY_BP256_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define BP256_BLOCK 1024
#define BP256_GROUP 256
/* Bytes that hold any block's residuals once unpacked to their lane type. */
#define BP256_ROWS_BYTES (BP256_BLOCK * 8)

/* The operations `bp256_run` can do on a packed block. */
enum { BP_SUM, BP_GT, BP_EQ, BP_DEC64, BP_UNPACK, BP_RANGE };

/* What an operation reads and what it hands back. One type for all of them, so that one table of
 * functions serves them all. */
typedef struct {
    uint64_t base;    /* DEC64: added to every residual, modulo 2^64; RANGE: inclusive lower residual */
    uint64_t thr;     /* GT, EQ: the residual to compare with; RANGE: span - 1 (inclusive diff max) */
    uint64_t inv;     /* GT, EQ, RANGE: 0, or all ones to emit the complement (LE, NE, outside) */
    uint64_t *words;  /* GT, EQ, RANGE: four mask words per group */
    int64_t *out;     /* DEC64: 256 values per group */
    uint8_t *raw;     /* UNPACK: T rows of 32 bytes per group */
    uint64_t result;  /* SUM: sum of the residuals, modulo 2^64 */
} bp_ctx;

static inline unsigned
bp256_lane_bits(unsigned w)
{
    return w <= 8 ? 8 : w <= 16 ? 16 : w <= 32 ? 32 : 64;
}

static inline size_t
bp256_groups(size_t count)
{
    return (count + BP256_GROUP - 1) / BP256_GROUP;
}

static inline size_t
bp256_block_bytes(size_t count, unsigned w)
{
    return bp256_groups(count) * 32 * w;
}

static inline uint64_t
bp256_mask(unsigned w)
{
    return w == 0 ? 0 : ~UINT64_C(0) >> (64 - w);
}

static inline uint64_t
bp256_lane_get(const uint8_t *p, unsigned T)
{
    if (T == 8) return *p;
    if (T == 16) { uint16_t v; memcpy(&v, p, 2); return v; }
    if (T == 32) { uint32_t v; memcpy(&v, p, 4); return v; }
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* Residual i of the group at g, for w > 0: from the word with the field's first bit and the word
 * with its last, which is the same word unless the field crosses into the next. */
static inline uint64_t
bp256_field(const uint8_t *g, unsigned T, unsigned w, unsigned i)
{
    unsigned L = 256 / T, lane = i % L * (T / 8), bit = i / L * w, s = bit % T;
    uint64_t lo = bp256_lane_get(g + 32 * (size_t)(bit / T) + lane, T);
    uint64_t hi = bp256_lane_get(g + 32 * (size_t)((bit + w - 1) / T) + lane, T);
    return (lo >> s | hi << 1 << (T - 1 - s)) & bp256_mask(w);
}

/* Do `op` on `groups` groups of w-bit residuals, 1 <= w <= 64. The SIMD fast path runs on up to
 * one block (4 groups) at a time; larger calls are processed in chunks of 4 groups. */
void bp256_run(const uint8_t *src, unsigned w, size_t groups, bp_ctx *c, int op);

/* GT, EQ or RANGE over 64-bit values that are not packed, 256 for each group. */
void bp256_run_u64(const uint64_t *values, size_t groups, bp_ctx *c, int op);

/* Pack `count` residuals below 2^w into bp256_block_bytes(count, w) bytes. The SIMD fast path
 * runs on up to one block (4 groups) at a time; larger calls are processed in chunks of 4 groups. */
void bp256_pack(const uint64_t *residuals, size_t count, unsigned w, uint8_t *dst);

/* Unpack a block to rows of its lane type, for the two functions below. `rows` has room for
 * BP256_ROWS_BYTES. Accepts w = 0. */
void bp256_unpack(const uint8_t *src, unsigned w, size_t groups, uint8_t *rows);

/* With N = 256 * groups: the sum of (N - k) * r_k, and in *plain the sum of r_k, modulo 2^64.
 * The SIMD fast path handles up to one block (4 groups); larger calls fall back to scalar. */
uint64_t bp256_weighted_sum(const uint8_t *rows, unsigned w, size_t groups, uint64_t *plain);

/* out[k] = base + step * k + (r_0 + ... + r_k), modulo 2^64, for 256 * groups values.
 * The SIMD fast path handles up to one block (4 groups) with w <= 22; larger calls fall back to scalar. */
void bp256_prefix(const uint8_t *rows, unsigned w, size_t groups, uint64_t base, uint64_t step, int64_t *out);

/* Whether the AVX2 or NEON code runs. */
int bp256_have_simd(void);

/* Tests only: nonzero makes the portable code run where the vector code would. */
extern int bp256_force_portable;

#endif
