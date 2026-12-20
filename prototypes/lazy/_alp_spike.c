/* Time-boxed ALP lossless float64 spike (issue 597b).
 *
 * Compiled with `-ffp-contract=off` so decimal decode matches IEEE-754 bitwise
 * round-trip checks without FMA drift.
 */
#define _POSIX_C_SOURCE 200809L
#include "_alp_spike.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static const double ALP_F10[19] = {
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18
};

static const double ALP_IF10[19] = {
    1.0, 0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9,
    1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18
};

/* Exact decimal powers used for division in ALP decode (matches Afroozeh et al. 2023). */
static inline double
alp_decode_one(int64_t q, uint8_t e, uint8_t f)
{
    double v = (double)q * ALP_F10[f];
    return v * ALP_IF10[e];
}

static inline uint64_t
f64_to_bits(double v)
{
    uint64_t b;
    memcpy(&b, &v, 8);
    return b;
}

static inline double
bits_to_f64(uint64_t b)
{
    double v;
    memcpy(&v, &b, 8);
    return v;
}

static inline uint8_t
alp_bits_needed(uint64_t max_val)
{
    return max_val == 0 ? 0 : (uint8_t)(64 - __builtin_clzll(max_val));
}

static inline size_t
alp_block_bytes(size_t count, uint8_t w)
{
    if (w == 0 || count == 0) return 0;
    if (w == 8) return count;
    if (w == 16) return count * 2;
    if (w == 32) return count * 4;
    if (w == 64) return count * 8;
    size_t bytes = (count * (size_t)w + 7) / 8;
    return (bytes + 7) & ~(size_t)7;
}

static void
alp_pack(const uint64_t *vals, size_t count, uint8_t w, uint8_t *dst)
{
    if (w == 0 || count == 0) return;
    if (w == 8) { for (size_t i = 0; i < count; i++) dst[i] = (uint8_t)vals[i]; return; }
    if (w == 16) { uint16_t *d = (uint16_t *)dst; for (size_t i = 0; i < count; i++) d[i] = (uint16_t)vals[i]; return; }
    if (w == 32) { uint32_t *d = (uint32_t *)dst; for (size_t i = 0; i < count; i++) d[i] = (uint32_t)vals[i]; return; }
    if (w == 64) { memcpy(dst, vals, count * 8); return; }
    size_t nbytes = alp_block_bytes(count, w);
    memset(dst, 0, nbytes);
    uint64_t *words = (uint64_t *)dst;
    uint64_t mask = (UINT64_C(1) << w) - 1;
    size_t bit_pos = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t v = vals[i] & mask;
        size_t widx = bit_pos >> 6;
        size_t boff = bit_pos & 63;
        words[widx] |= (v << boff);
        if (boff + w > 64) words[widx + 1] |= (v >> (64 - boff));
        bit_pos += w;
    }
}

static inline void
alp_unpack_block_f64(const alp_encoded_t *enc, size_t b, double *out, size_t *out_count)
{
    const alp_block_meta_t *m = &enc->blocks[b];
    size_t start = b * ALP_BLOCK_SIZE;
    size_t count = (start + ALP_BLOCK_SIZE <= enc->n) ? ALP_BLOCK_SIZE : (enc->n - start);
    *out_count = count;
    const uint8_t *src = enc->payload ? enc->payload + m->payload_offset : NULL;
    uint8_t w = m->bit_width;
    uint8_t e = m->exp_e;
    uint8_t f = m->fac_f;
    uint64_t ubase = (uint64_t)m->base;
    double scale = ALP_F10[f];
    double inv_e = ALP_IF10[e];

    if (w == 0) {
        double v = ((double)m->base * scale) * inv_e;
        for (size_t i = 0; i < count; i++) out[i] = v;
    } else if (w == 8) {
        for (size_t i = 0; i < count; i++) {
            int64_t q = (int64_t)(ubase + (uint64_t)src[i]);
            out[i] = ((double)q * scale) * inv_e;
        }
    } else if (w == 16) {
        const uint16_t *s = (const uint16_t *)src;
        for (size_t i = 0; i < count; i++) {
            int64_t q = (int64_t)(ubase + (uint64_t)s[i]);
            out[i] = ((double)q * scale) * inv_e;
        }
    } else if (w == 32) {
        const uint32_t *s = (const uint32_t *)src;
        for (size_t i = 0; i < count; i++) {
            int64_t q = (int64_t)(ubase + (uint64_t)s[i]);
            out[i] = ((double)q * scale) * inv_e;
        }
    } else if (w == 64) {
        memcpy(out, src, count * 8);
    } else {
        const uint64_t *words = (const uint64_t *)src;
        uint64_t mask = (UINT64_C(1) << w) - 1;
        size_t bit_pos = 0;
        for (size_t i = 0; i < count; i++) {
            size_t widx = bit_pos >> 6;
            size_t boff = bit_pos & 63;
            uint64_t raw = words[widx] >> boff;
            if (boff + w > 64) raw |= (words[widx + 1] << (64 - boff));
            int64_t q = (int64_t)(ubase + (raw & mask));
            out[i] = ((double)q * scale) * inv_e;
            bit_pos += w;
        }
    }

    /* Patch exact IEEE-754 exceptions. */
    if (m->exc_count > 0) {
        const uint16_t *epos = enc->exc_pos + m->exc_offset;
        const uint64_t *ebits = enc->exc_bits + m->exc_offset;
        for (uint32_t k = 0; k < m->exc_count; k++) {
            out[epos[k]] = bits_to_f64(ebits[k]);
        }
    }
}

static void
alp_pick_ef(const double *blk, size_t count, uint8_t *best_e, uint8_t *best_f)
{
    size_t step = count > 32 ? count / 32 : 1;
    uint8_t be = 0, bf = 0;
    size_t best_bits = (size_t)-1;
    /* Probe common decimal scales (e in 0..6 covers prices/sensors quickly). */
    for (uint8_t e = 0; e <= 6; e++) {
        for (uint8_t f = 0; f <= e; f++) {
            size_t exc = 0;
            int64_t mn = 0, mx = 0;
            int have = 0;
            for (size_t i = 0; i < count; i += step) {
                double x = blk[i];
                if (!isfinite(x)) { exc++; continue; }
                double scaled = (x * ALP_F10[e]) * ALP_IF10[f];
                if (fabs(scaled) > 9e15) { exc++; continue; }
                int64_t q = (int64_t)llrint(scaled);
                double rt = alp_decode_one(q, e, f);
                if (f64_to_bits(rt) != f64_to_bits(x)) { exc++; continue; }
                if (!have) { mn = mx = q; have = 1; }
                else { if (q < mn) mn = q; if (q > mx) mx = q; }
            }
            uint8_t w = have ? alp_bits_needed((uint64_t)mx - (uint64_t)mn) : 0;
            size_t est = (size_t)w * 32 + exc * 80;
            if (est < best_bits) {
                best_bits = est;
                be = e;
                bf = f;
            }
        }
    }
    *best_e = be;
    *best_f = bf;
}

alp_encoded_t *
alp_encode_f64(const double *src, size_t n)
{
    alp_encoded_t *enc = (alp_encoded_t *)calloc(1, sizeof(alp_encoded_t));
    if (!enc) return NULL;
    enc->n = n;
    enc->nblocks = (n + ALP_BLOCK_SIZE - 1) / ALP_BLOCK_SIZE;
    if (enc->nblocks == 0) return enc;

    enc->blocks = (alp_block_meta_t *)calloc(enc->nblocks, sizeof(alp_block_meta_t));
    if (!enc->blocks) { alp_free(enc); return NULL; }

    size_t pay_cap = n * 4 + enc->nblocks * 16 + 64;
    if (posix_memalign((void **)&enc->payload, 64, pay_cap) != 0) {
        alp_free(enc);
        return NULL;
    }
    size_t exc_cap = 1024;
    enc->exc_pos = (uint16_t *)malloc(exc_cap * sizeof(uint16_t));
    enc->exc_bits = (uint64_t *)malloc(exc_cap * sizeof(uint64_t));
    if (!enc->exc_pos || !enc->exc_bits) { alp_free(enc); return NULL; }

    int64_t qvals[ALP_BLOCK_SIZE];
    uint64_t offsets[ALP_BLOCK_SIZE];
    uint8_t is_exc[ALP_BLOCK_SIZE];

    for (size_t b = 0; b < enc->nblocks; b++) {
        size_t start = b * ALP_BLOCK_SIZE;
        size_t count = (start + ALP_BLOCK_SIZE <= n) ? ALP_BLOCK_SIZE : (n - start);
        const double *blk = src + start;
        uint8_t e = 0, f = 0;
        alp_pick_ef(blk, count, &e, &f);

        int64_t mn = 0, mx = 0;
        int have = 0;
        uint32_t exc_count = 0;
        for (size_t i = 0; i < count; i++) {
            double x = blk[i];
            int ok = 0;
            int64_t q = 0;
            if (isfinite(x)) {
                double scaled = (x * ALP_F10[e]) * ALP_IF10[f];
                if (fabs(scaled) <= 9e15) {
                    q = (int64_t)llrint(scaled);
                    if (f64_to_bits(alp_decode_one(q, e, f)) == f64_to_bits(x)) {
                        ok = 1;
                    }
                }
            }
            if (ok) {
                is_exc[i] = 0;
                qvals[i] = q;
                if (!have) { mn = mx = q; have = 1; }
                else { if (q < mn) mn = q; if (q > mx) mx = q; }
            } else {
                is_exc[i] = 1;
                qvals[i] = 0;
                exc_count++;
            }
        }
        uint8_t w = have ? alp_bits_needed((uint64_t)mx - (uint64_t)mn) : 0;
        /* Fallback: if exceptions exceed 25% of block, store raw 64-bit IEEE bits. */
        size_t bbytes = 0;
        if (exc_count * 4 > count) {
            w = 64;
            exc_count = 0;
            mn = 0;
            bbytes = count * 8;
        } else {
            bbytes = alp_block_bytes(count, w);
        }

        if (enc->payload_bytes + bbytes > pay_cap) {
            size_t new_cap = pay_cap * 2 + bbytes + 64;
            new_cap = (new_cap + 63) & ~(size_t)63;
            uint8_t *np = NULL;
            if (posix_memalign((void **)&np, 64, new_cap) != 0) {
                alp_free(enc);
                return NULL;
            }
            memcpy(np, enc->payload, enc->payload_bytes);
            free(enc->payload);
            enc->payload = np;
            pay_cap = new_cap;
        }

        alp_block_meta_t *m = &enc->blocks[b];
        m->base = mn;
        m->exp_e = e;
        m->fac_f = f;
        m->bit_width = w;
        m->exc_count = exc_count;
        m->payload_offset = enc->payload_bytes;
        m->exc_offset = enc->total_exc;

        if (w == 64) {
            memcpy(enc->payload + enc->payload_bytes, blk, count * 8);
        } else {
            uint64_t ubase = (uint64_t)mn;
            if (enc->total_exc + exc_count > exc_cap) {
                size_t new_ecap = exc_cap * 2 + exc_count;
                uint16_t *npos = (uint16_t *)realloc(enc->exc_pos, new_ecap * sizeof(uint16_t));
                uint64_t *nbits = (uint64_t *)realloc(enc->exc_bits, new_ecap * sizeof(uint64_t));
                if (!npos || !nbits) {
                    if (npos) enc->exc_pos = npos;
                    if (nbits) enc->exc_bits = nbits;
                    alp_free(enc);
                    return NULL;
                }
                enc->exc_pos = npos;
                enc->exc_bits = nbits;
                exc_cap = new_ecap;
            }
            size_t ek = 0;
            for (size_t i = 0; i < count; i++) {
                if (is_exc[i]) {
                    offsets[i] = 0;
                    enc->exc_pos[enc->total_exc + ek] = (uint16_t)i;
                    enc->exc_bits[enc->total_exc + ek] = f64_to_bits(blk[i]);
                    ek++;
                } else {
                    offsets[i] = (uint64_t)qvals[i] - ubase;
                }
            }
            alp_pack(offsets, count, w, enc->payload + enc->payload_bytes);
            enc->total_exc += exc_count;
        }
        enc->payload_bytes += bbytes;
    }
    return enc;
}

void
alp_free(alp_encoded_t *enc)
{
    if (!enc) return;
    free(enc->blocks);
    free(enc->payload);
    free(enc->exc_pos);
    free(enc->exc_bits);
    free(enc);
}

size_t
alp_physical_bytes(const alp_encoded_t *enc)
{
    if (!enc) return 0;
    return enc->nblocks * sizeof(alp_block_meta_t) + enc->payload_bytes
         + enc->total_exc * (sizeof(uint16_t) + sizeof(uint64_t));
}

void
alp_decode_f64(const alp_encoded_t *enc, double *out)
{
    for (size_t b = 0; b < enc->nblocks; b++) {
        size_t count = 0;
        alp_unpack_block_f64(enc, b, out + b * ALP_BLOCK_SIZE, &count);
    }
}

/* NumPy-style 8-lane pairwise sum inside a 1024-element decoded block. */
static double
alp_pairwise_sum_block(const double *buf, size_t count)
{
    double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        r0 += buf[i + 0]; r1 += buf[i + 1]; r2 += buf[i + 2]; r3 += buf[i + 3];
        r4 += buf[i + 4]; r5 += buf[i + 5]; r6 += buf[i + 6]; r7 += buf[i + 7];
    }
    double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    for (; i < count; i++) res += buf[i];
    return res;
}

typedef struct {
    const alp_encoded_t *enc;
    size_t b_start;
    size_t b_end;
    double sum_out;
    double best_val;
    int64_t best_idx;
    int have;
    int cmp_op;
    double scalar;
    uint64_t *words;
} alp_task_t;

static void *
alp_sum_worker(void *arg)
{
    alp_task_t *t = (alp_task_t *)arg;
    double buf[ALP_BLOCK_SIZE];
    double acc = 0.0;
    for (size_t b = t->b_start; b < t->b_end; b++) {
        size_t count = 0;
        alp_unpack_block_f64(t->enc, b, buf, &count);
        acc += alp_pairwise_sum_block(buf, count);
    }
    t->sum_out = acc;
    return NULL;
}

double
alp_sum_f64(const alp_encoded_t *enc, int threads)
{
    if (!enc || enc->n == 0) return 0.0;
    int nthreads = threads > 1 ? (threads > 8 ? 8 : threads) : 1;
    if (nthreads == 1 || enc->nblocks < (size_t)nthreads * 4) {
        alp_task_t t = { .enc = enc, .b_start = 0, .b_end = enc->nblocks };
        alp_sum_worker(&t);
        return t.sum_out;
    }
    pthread_t th[8];
    alp_task_t tasks[8];
    size_t per = (enc->nblocks + (size_t)nthreads - 1) / (size_t)nthreads;
    for (int i = 0; i < nthreads; i++) {
        size_t s = (size_t)i * per;
        size_t e = s + per < enc->nblocks ? s + per : enc->nblocks;
        tasks[i] = (alp_task_t){ .enc = enc, .b_start = s, .b_end = e };
        pthread_create(&th[i], NULL, alp_sum_worker, &tasks[i]);
    }
    double total = 0.0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total += tasks[i].sum_out;
    }
    return total;
}

static void *
alp_argmax_worker(void *arg)
{
    alp_task_t *t = (alp_task_t *)arg;
    double buf[ALP_BLOCK_SIZE];
    double best_val = 0.0;
    int64_t best_idx = 0;
    int have = 0;
    for (size_t b = t->b_start; b < t->b_end; b++) {
        size_t count = 0;
        alp_unpack_block_f64(t->enc, b, buf, &count);
        size_t base = b * ALP_BLOCK_SIZE;
        for (size_t i = 0; i < count; i++) {
            double v = buf[i];
            if (!have || isnan(v)) {
                best_val = v;
                best_idx = (int64_t)(base + i);
                have = 1;
                if (isnan(v)) {
                    t->best_val = best_val;
                    t->best_idx = best_idx;
                    t->have = 1;
                    return NULL;
                }
            } else if (v > best_val) {
                best_val = v;
                best_idx = (int64_t)(base + i);
            }
        }
    }
    t->best_val = best_val;
    t->best_idx = best_idx;
    t->have = have;
    return NULL;
}

int64_t
alp_argmax_f64(const alp_encoded_t *enc, int threads)
{
    if (!enc || enc->n == 0) return 0;
    int nthreads = threads > 1 ? (threads > 8 ? 8 : threads) : 1;
    if (nthreads == 1 || enc->nblocks < (size_t)nthreads * 4) {
        alp_task_t t = { .enc = enc, .b_start = 0, .b_end = enc->nblocks };
        alp_argmax_worker(&t);
        return t.best_idx;
    }
    pthread_t th[8];
    alp_task_t tasks[8];
    size_t per = (enc->nblocks + (size_t)nthreads - 1) / (size_t)nthreads;
    for (int i = 0; i < nthreads; i++) {
        size_t s = (size_t)i * per;
        size_t e = s + per < enc->nblocks ? s + per : enc->nblocks;
        tasks[i] = (alp_task_t){ .enc = enc, .b_start = s, .b_end = e };
        pthread_create(&th[i], NULL, alp_argmax_worker, &tasks[i]);
    }
    double best_val = 0.0;
    int64_t best_idx = 0;
    int have = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        if (!tasks[i].have) continue;
        if (!have || (!isnan(best_val) && (isnan(tasks[i].best_val) || tasks[i].best_val > best_val))) {
            best_val = tasks[i].best_val;
            best_idx = tasks[i].best_idx;
            have = 1;
        }
    }
    return best_idx;
}

static inline int
alp_cmp_f64(double a, double b, int op)
{
    switch (op) {
    case 0: return a > b;
    case 1: return a >= b;
    case 2: return a < b;
    case 3: return a <= b;
    case 4: return a == b;
    case 5: return a != b;
    default: return 0;
    }
}

static void *
alp_cmp_worker(void *arg)
{
    alp_task_t *t = (alp_task_t *)arg;
    double buf[ALP_BLOCK_SIZE];
    for (size_t b = t->b_start; b < t->b_end; b++) {
        size_t count = 0;
        alp_unpack_block_f64(t->enc, b, buf, &count);
        size_t wstart = (b * ALP_BLOCK_SIZE) >> 6;
        size_t nw = (count + 63) >> 6;
        for (size_t wi = 0; wi < nw; wi++) {
            size_t bi = wi * 64;
            size_t ei = bi + 64 < count ? bi + 64 : count;
            uint64_t bits = 0;
            for (size_t i = bi; i < ei; i++) {
                if (alp_cmp_f64(buf[i], t->scalar, t->cmp_op)) {
                    bits |= (UINT64_C(1) << (i - bi));
                }
            }
            t->words[wstart + wi] = bits;
        }
    }
    return NULL;
}

void
alp_cmp_bitmask_f64(const alp_encoded_t *enc, int cmp_op, double scalar,
                    uint64_t *words, int threads)
{
    if (!enc || enc->n == 0) return;
    int nthreads = threads > 1 ? (threads > 8 ? 8 : threads) : 1;
    if (nthreads == 1 || enc->nblocks < (size_t)nthreads * 4) {
        alp_task_t t = { .enc = enc, .b_start = 0, .b_end = enc->nblocks,
                         .cmp_op = cmp_op, .scalar = scalar, .words = words };
        alp_cmp_worker(&t);
        return;
    }
    pthread_t th[8];
    alp_task_t tasks[8];
    size_t per = (enc->nblocks + (size_t)nthreads - 1) / (size_t)nthreads;
    for (int i = 0; i < nthreads; i++) {
        size_t s = (size_t)i * per;
        size_t e = s + per < enc->nblocks ? s + per : enc->nblocks;
        tasks[i] = (alp_task_t){ .enc = enc, .b_start = s, .b_end = e,
                                 .cmp_op = cmp_op, .scalar = scalar, .words = words };
        pthread_create(&th[i], NULL, alp_cmp_worker, &tasks[i]);
    }
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
    }
}
