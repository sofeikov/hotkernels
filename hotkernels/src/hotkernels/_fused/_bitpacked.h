/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) FastLanes-style bitpacked int64 kernels.
 *
 * Block layout (`BP_BLOCK_SIZE = 1024`):
 * - Each block stores `base` (int64), `bit_width` (0..64), `mode` (FOR=0, DELTA=1),
 *   and `ceil(block_len * bit_width / 8)` packed payload bytes (8-byte padded per block).
 * - Full 1024-element blocks use 4-lane interleaved packing so NEON (2x64) and
 *   AVX2 (4x64) unpack branchlessly in registers with zero cross-lane stalls.
 * - Trailing partial blocks (< 1024) use the same 64-bit word-packed lane format
 *   for simplicity and zero out-of-bounds reads.
 */
#ifndef HOTKERNELS_LAZY_BITPACKED_H
#define HOTKERNELS_LAZY_BITPACKED_H

#include <stddef.h>
#include <stdint.h>

#define BP_BLOCK_SIZE 1024
#define BP_MODE_FOR   0
#define BP_MODE_DELTA 1

/* Encode `src[n]` into per-block metadata and packed bytes.
 * `forced_mode`: -1 for auto (FOR vs DELTA), 0 for FOR, 1 for DELTA.
 * Writes `bases[nblocks]`, `bit_widths[nblocks]`, `modes[nblocks]`, `offsets[nblocks + 1]`.
 * Allocates `*out_payload` (caller frees with `free`) of size `offsets[nblocks]`.
 * Sets `*out_sorted` to 1 if `src` is globally non-decreasing, else 0.
 * Returns 0 on success, -1 on allocation failure.
 */
int bp_encode_i64(const int64_t *src, size_t n, int forced_mode,
                  int64_t *bases, uint8_t *bit_widths, uint8_t *modes,
                  uint64_t *offsets, uint8_t **out_payload, int *out_sorted);

/* Decode all blocks into `out[n]`. */
void bp_decode_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                   const uint8_t *modes, const uint64_t *offsets, size_t n, int64_t *out);

/* Fused exact wrapping `int64` sum without materializing an unpacked array. */
int64_t bp_sum_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                   const uint8_t *modes, const uint64_t *offsets, size_t n);

/* Fused earliest-index `argmin` / `argmax` (caller ensures `n > 0`). */
int64_t bp_argmin_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                      const uint8_t *modes, const uint64_t *offsets, size_t n);
int64_t bp_argmax_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                      const uint8_t *modes, const uint64_t *offsets, size_t n);

/* Fused scalar comparison emitting LSB-first packed `uint64` bitmask words.
 * `cmp_op`: 0=GT, 1=GE, 2=LT, 3=LE, 4=EQ, 5=NE (matches `_bitmask.h`).
 * Uses O(1) per-block zone-map pruning for FOR blocks when scalar lies outside `[base, base + max_off]`.
 */
void bp_cmp_bitmask_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                        const uint8_t *modes, const uint64_t *offsets, size_t n,
                        int cmp_op, int64_t scalar, uint64_t *words);

/* Fused unpack + clamp `[lo, hi]` into `out[n]` with O(1) FOR constant-fill fast path. */
void bp_clip_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                 const uint8_t *modes, const uint64_t *offsets, size_t n,
                 int64_t lo, int64_t hi, int64_t *out);

/* Sorted-block searchsorted: binary search `bases[0..nblocks-1]` in L2, then unpack/search
 * only the single matching 1024-element block in L1. Caller guarantees globally non-decreasing data.
 */
void bp_searchsorted_i64(const uint8_t *payload, const int64_t *bases, const uint8_t *bit_widths,
                         const uint8_t *modes, const uint64_t *offsets, size_t n,
                         const int64_t *needles, size_t n_needles, int side_right, int64_t *out);

/* Fast prefix probe returning max(FOR_width, DELTA_width) recommendation and chosen width. */
uint8_t bp_prefix_probe_width_i64(const int64_t *src, size_t n, int *out_mode);

#endif
