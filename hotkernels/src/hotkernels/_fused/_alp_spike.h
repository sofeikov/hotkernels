/* Time-boxed ALP lossless float64 spike (issue 597b).
 *
 * Encodes 1,024-element float64 blocks using Adaptive Lossless floating-Point
 * decimal scaling `(e, f)` + FOR-bitpacked integer mantissas + sparse raw
 * IEEE-754 exceptions `(uint16_t pos, uint64_t raw_bits)`. Every element is
 * checked for exact 64-bit round-trip equality (`-0.0`, subnormals, inf, NaN payloads).
 *
 * Fused kernels support 1-thread and multi-thread (`pthread`) execution.
 */
#ifndef HOTKERNELS_LAZY_ALP_SPIKE_H
#define HOTKERNELS_LAZY_ALP_SPIKE_H

#include <stddef.h>
#include <stdint.h>

#define ALP_BLOCK_SIZE 1024

typedef struct {
    int64_t base;
    uint8_t exp_e;
    uint8_t fac_f;
    uint8_t bit_width;
    uint8_t pad;
    uint32_t exc_count;
    uint64_t payload_offset;
    uint64_t exc_offset;
} alp_block_meta_t;

typedef struct {
    size_t n;
    size_t nblocks;
    alp_block_meta_t *blocks;
    uint8_t *payload;
    uint64_t payload_bytes;
    uint16_t *exc_pos;
    uint64_t *exc_bits;
    uint64_t total_exc;
} alp_encoded_t;

/* Encode `src[n]` into an exact ALP representation. Caller frees with `alp_free`. */
alp_encoded_t *alp_encode_f64(const double *src, size_t n);

/* Free an `alp_encoded_t` instance. */
void alp_free(alp_encoded_t *enc);

/* Total physical byte footprint (metadata + bitpacked mantissas + exceptions). */
size_t alp_physical_bytes(const alp_encoded_t *enc);

/* Decode all blocks into `out[enc->n]` (bit-exact IEEE-754 round-trip). */
void alp_decode_f64(const alp_encoded_t *enc, double *out);

/* Fused L1 decode + pairwise `float64` sum (supports `threads = 1` or `threads = 4`). */
double alp_sum_f64(const alp_encoded_t *enc, int threads);

/* Fused L1 decode + `argmax` (returns earliest index; supports `threads = 1` or `4`). */
int64_t alp_argmax_f64(const alp_encoded_t *enc, int threads);

/* Fused L1 decode + scalar comparison emitting LSB-first packed `uint64` bitmask words. */
void alp_cmp_bitmask_f64(const alp_encoded_t *enc, int cmp_op, double scalar,
                         uint64_t *words, int threads);

#endif
