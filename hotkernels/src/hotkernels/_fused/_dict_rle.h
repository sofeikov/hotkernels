/* Pure C11 / SIMD (ARM64 NEON, x86-64 AVX2) Dictionary and RLE kernels.
 *
 * Implements:
 * - Fast dictionary materialization (`uint8`/`uint16` codes -> dense output)
 * - 4-way banked bincount for `uint8`/`uint16` codes
 * - Byte-shuffle `int64` dictionary sum for `|D| <= 16` and a palette span of at most 255
 * - Direct `bool` dictionary palette -> packed `uint64` `Bitmask` words
 * - Arrow-compatible Run-End Encoding (RLE) materialization and linear cumsum fill
 * - BtrBlocks-style `<5 us` prefix probes for opt-in dictionary/RLE encoding
 */
#ifndef HOTKERNELS_LAZY_DICT_RLE_H
#define HOTKERNELS_LAZY_DICT_RLE_H

#include <stddef.h>
#include <stdint.h>

/* Dictionary materialization: `out[i] = palette[codes[i]]`. */
void dict_mat_u8_8B(const uint8_t *codes, const uint64_t *palette, uint64_t *out, size_t n);
void dict_mat_u8_4B(const uint8_t *codes, const uint32_t *palette, uint32_t *out, size_t n);
void dict_mat_u8_1B(const uint8_t *codes, const uint8_t *palette, uint8_t *out, size_t n);

void dict_mat_u16_8B(const uint16_t *codes, const uint64_t *palette, uint64_t *out, size_t n);
void dict_mat_u16_4B(const uint16_t *codes, const uint32_t *palette, uint32_t *out, size_t n);
void dict_mat_u16_1B(const uint16_t *codes, const uint8_t *palette, uint8_t *out, size_t n);

/* 4-way banked histogram (`counts` must be zero-initialized, length `n_palette`). */
void dict_bincount_u8(const uint8_t *codes, size_t n, int64_t *counts, size_t n_palette);
void dict_bincount_u16(const uint16_t *codes, size_t n, int64_t *counts, size_t n_palette);

/* Exact wrapping `int64` sum of `palette[codes[i]]` into `*sum`, for a palette of at most 16 entries
 * that spans at most 255. Returns 0, and writes nothing, for any other palette. */
int dict_sum_i64_small_u8(const uint8_t *codes, const int64_t *palette, size_t n, size_t n_palette, int64_t *sum);

/* Pack `bool_palette[codes[i]] != 0` into LSB-first `uint64` bitmask words, with zeros above `n`.
 * Reads `n_palette` entries of `bool_palette` and no more. A code at or above `n_palette` is not
 * valid in a dictionary; its bit is unspecified, and nothing outside the buffers is touched. */
void dict_cmp_bitmask_u8(const uint8_t *codes, const uint8_t *bool_palette, size_t n_palette, uint64_t *words, size_t n);
void dict_cmp_bitmask_u16(const uint16_t *codes, const uint8_t *bool_palette, size_t n_palette, uint64_t *words, size_t n);

/* RLE materialization (Arrow Run-End Encoding layout: strictly increasing `run_ends`). */
void rle_mat_8B(const uint64_t *values, const int64_t *run_ends, size_t num_runs, uint64_t *out, size_t n);
void rle_mat_4B(const uint32_t *values, const int64_t *run_ends, size_t num_runs, uint32_t *out, size_t n);
void rle_mat_1B(const uint8_t *values, const int64_t *run_ends, size_t num_runs, uint8_t *out, size_t n);

/* RLE linear progression materialization for exact integer `cumsum(RLE)`.
 * Element `j` in run `i` (with start `s = i == 0 ? 0 : run_ends[i - 1]`) is `bases[i] + (j - s) * steps[i]`.
 */
void rle_cumsum_mat_i64(const int64_t *bases, const int64_t *steps, const int64_t *run_ends,
                        size_t num_runs, int64_t *out, size_t n);

/* Fast prefix probe counting distinct 8-byte values (returns `> max_card` if exceeded). */
size_t prefix_probe_distinct_8B(const uint64_t *data, size_t n, size_t max_card);

/* Fast prefix probe counting runs in 8-byte values. */
size_t prefix_probe_runs_8B(const uint64_t *data, size_t n);

#endif
