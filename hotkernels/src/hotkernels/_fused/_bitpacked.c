/* Operations on bit-packed int64 columns; the forms are described in `_bitpacked.h`, the layout
 * of a block's residuals in `_bp256.h`.
 *
 * Blocks are decoded, compared and summed by whole groups of 256 values. A last block that ends
 * inside a group goes by way of a buffer, so nothing is written past the caller's arrays. */
#include "_bitpacked.h"
#include "_bp256.h"

/* Bits a DELTA block must save over FOR where the block never falls. Its bounds then decide most
 * comparisons, so the running sum that decoding needs is seldom paid. */
#define DELTA_SAVES_SORTED 2
/* Anywhere else a scan has to decode, which takes several times as long as comparing packed
 * fields. DELTA must make the block this many times smaller. */
#define DELTA_SHRINKS_UNSORTED 2

/* Loops the compiler vectorises: on x86-64 they are compiled twice, for AVX2 and without. */
#if defined(__x86_64__)
#define VEC_TARGET __attribute__((target("avx2,bmi2,popcnt")))
#define PICK(f) (bp256_have_simd() ? f##_avx2 : f##_plain)
#define DEF_VEC(ret, name, params, ...)                                                            \
    static ret name##_plain params __VA_ARGS__                                                     \
    static VEC_TARGET ret name##_avx2 params __VA_ARGS__
#else
#define PICK(f) f##_plain
#define DEF_VEC(ret, name, params, ...) static ret name##_plain params __VA_ARGS__
#endif

static inline size_t
blocks_of(size_t n)
{
    return (n + BP_BLOCK_SIZE - 1) / BP_BLOCK_SIZE;
}

static inline size_t
block_len(size_t n, size_t b)
{
    size_t left = n - b * BP_BLOCK_SIZE;
    return left < BP_BLOCK_SIZE ? left : BP_BLOCK_SIZE;
}

static inline unsigned
bit_length(uint64_t v)
{
    return v ? 64 - (unsigned)__builtin_clzll(v) : 0;
}

/* ---- encoding ---- */

/* What the choice of a form needs to know about a block. */
typedef struct {
    int64_t min, max;
    int64_t dmin, dmax;   /* extremes of the first differences, each modulo 2^64 read as signed */
    int falls;            /* some value is below the one before it */
} block_stats;

DEF_VEC(block_stats, block_scan, (const int64_t *x, size_t n), {
    int64_t mn = x[0], mx = x[0], dmn = INT64_MAX, dmx = INT64_MIN, falls = 0;
    for (size_t i = 1; i < n; i++) {
        int64_t v = x[i], d = (int64_t)((uint64_t)v - (uint64_t)x[i - 1]);
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
        dmn = d < dmn ? d : dmn;
        dmx = d > dmx ? d : dmx;
        falls |= v < x[i - 1];
    }
    if (n < 2) dmn = dmx = 0;
    return (block_stats){ mn, mx, dmn, dmx, falls != 0 };
})

/* The form of one block, and its width. */
static unsigned
choose(const block_stats *s, int mode, int *chosen)
{
    unsigned plain = bit_length((uint64_t)s->max - (uint64_t)s->min);
    unsigned delta = bit_length((uint64_t)s->dmax - (uint64_t)s->dmin);
    int use_delta = mode == BP_MODE_DELTA;
    if (mode == BP_MODE_AUTO) {
        use_delta = s->falls ? delta * DELTA_SHRINKS_UNSORTED <= plain && plain > 0
                             : delta + DELTA_SAVES_SORTED <= plain;
    }
    *chosen = use_delta ? BP_MODE_DELTA : BP_MODE_FOR;
    return use_delta ? delta : plain;
}

unsigned
bp_probe_width_i64(const int64_t *x, size_t n, int *mode)
{
    *mode = BP_MODE_FOR;
    if (n == 0) return 0;
    block_stats s = PICK(block_scan)(x, block_len(n, 0));
    return choose(&s, BP_MODE_AUTO, mode);
}

int
bp_plan_i64(const int64_t *x, size_t n, int mode, const bp_header *h)
{
    int sorted = 1;
    h->offsets[0] = 0;
    for (size_t b = 0; b < blocks_of(n); b++) {
        const int64_t *blk = x + b * BP_BLOCK_SIZE;
        size_t count = block_len(n, b);
        block_stats s = PICK(block_scan)(blk, count);
        int chosen;
        unsigned w = choose(&s, mode, &chosen);
        if (s.falls || (b > 0 && blk[0] < blk[-1])) sorted = 0;
        h->modes[b] = (uint8_t)chosen;
        h->widths[b] = (uint8_t)w;
        h->bases[b] = chosen == BP_MODE_DELTA ? blk[0] : s.min;
        h->steps[b] = chosen == BP_MODE_DELTA ? s.dmin : 0;
        h->mins[b] = s.min;
        h->maxs[b] = s.max;
        h->offsets[b + 1] = h->offsets[b] + bp256_block_bytes(count, w);
    }
    return sorted;
}

DEF_VEC(void, residuals_for, (const int64_t *restrict x, size_t n, uint64_t base, uint64_t *restrict r), {
    for (size_t i = 0; i < n; i++) r[i] = (uint64_t)x[i] - base;
})

DEF_VEC(void, residuals_delta, (const int64_t *restrict x, size_t n, uint64_t step, uint64_t *restrict r), {
    r[0] = 0;
    for (size_t i = 1; i < n; i++) r[i] = (uint64_t)x[i] - (uint64_t)x[i - 1] - step;
})

void
bp_pack_i64(const int64_t *x, const bp_col *c, uint8_t *payload)
{
    uint64_t r[BP_BLOCK_SIZE];
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b);
        const int64_t *blk = x + b * BP_BLOCK_SIZE;
        if (c->widths[b] == 0) continue;
        if (c->modes[b] == BP_MODE_DELTA) PICK(residuals_delta)(blk, count, (uint64_t)c->steps[b], r);
        else PICK(residuals_for)(blk, count, (uint64_t)c->bases[b], r);
        bp256_pack(r, count, c->widths[b], payload + c->offsets[b]);
    }
}

/* ---- reading ---- */

/* Write the values of block b, each minus `shift`, by whole groups: up to 1,024 of them. */
static void
decode_block(const bp_col *c, size_t b, uint64_t shift, int64_t *out)
{
    size_t groups = bp256_groups(block_len(c->n, b));
    unsigned w = c->widths[b];
    uint64_t base = (uint64_t)c->bases[b] - shift;
    const uint8_t *src = c->payload + c->offsets[b];
    if (c->modes[b] == BP_MODE_DELTA) {
        uint8_t rows[BP256_ROWS_BYTES] __attribute__((aligned(64)));
        bp256_unpack(src, w, groups, rows);
        bp256_prefix(rows, w, groups, base, (uint64_t)c->steps[b], out);
    } else if (w == 0) {
        for (size_t i = 0; i < groups * BP256_GROUP; i++) out[i] = (int64_t)base;
    } else {
        bp_ctx x = { .base = base, .out = out };
        bp256_run(src, w, groups, &x, BP_DEC64);
    }
}

void
bp_decode_i64(const bp_col *c, int64_t *out)
{
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b);
        int64_t *dst = out + b * BP_BLOCK_SIZE;
        if (count % BP256_GROUP == 0) { decode_block(c, b, 0, dst); continue; }
        int64_t tail[BP_BLOCK_SIZE];
        decode_block(c, b, 0, tail);
        memcpy(dst, tail, count * sizeof(int64_t));
    }
}

int64_t
bp_sum_i64(const bp_col *c)
{
    uint64_t total = 0;
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b), groups = bp256_groups(count);
        unsigned w = c->widths[b];
        const uint8_t *src = c->payload + c->offsets[b];
        total += (uint64_t)c->bases[b] * count;
        if (c->modes[b] == BP_MODE_DELTA) {
            /* r[k] is part of the count - k values from k on. The kernel weighs it by the number
             * of slots from k on, so the slots past the end are taken off again. */
            total += (uint64_t)c->steps[b] * (count * (count - 1) / 2);
            if (w == 0) continue;
            uint8_t rows[BP256_ROWS_BYTES] __attribute__((aligned(64)));
            uint64_t plain;
            bp256_unpack(src, w, groups, rows);
            total += bp256_weighted_sum(rows, w, groups, &plain);
            total -= plain * (groups * BP256_GROUP - count);
        } else if (w > 0) {
            bp_ctx x = { 0 };
            bp256_run(src, w, groups, &x, BP_SUM);
            total += x.result;
        }
    }
    return (int64_t)total;
}

/* Compare block b with `scalar`, which lies in [mins[b], maxs[b]], for `op` BP_GT or BP_EQ.
 * Writes four words for each group; those past the end of the block are meaningless. */
static void
compare_block(const bp_col *c, size_t b, int op, int64_t scalar, uint64_t inv, uint64_t *words)
{
    size_t groups = bp256_groups(block_len(c->n, b));
    bp_ctx x = { .thr = (uint64_t)scalar - (uint64_t)c->mins[b], .inv = inv, .words = words };
    if (c->modes[b] == BP_MODE_DELTA) {
        /* Values minus the block's minimum are unsigned numbers in the order of the values. */
        int64_t above[BP_BLOCK_SIZE];
        decode_block(c, b, (uint64_t)c->mins[b], above);
        bp256_run_u64((const uint64_t *)above, groups, &x, op);
    } else {
        bp256_run(c->payload + c->offsets[b], c->widths[b], groups, &x, op);
    }
}

/* First index of `value`, which block b holds. Padding lies behind every value of the block, so
 * it is never found first. A column that was packed while another thread wrote to its array may
 * not hold the value, or only in the padding. The answer is then the start of the block: wrong, as
 * the column is, but an index of the array. */
static int64_t
locate(const bp_col *c, size_t b, int64_t value)
{
    uint64_t words[BP_BLOCK_SIZE / 64];
    size_t i = 0;
    if (c->mins[b] != c->maxs[b]) {
        compare_block(c, b, BP_EQ, value, 0, words);
        size_t last = bp256_groups(block_len(c->n, b)) * 4 - 1;
        while (i < last && words[i] == 0) i++;
        i = words[i] ? i * 64 + (size_t)__builtin_ctzll(words[i]) : 0;
        if (i >= block_len(c->n, b)) i = 0;
    }
    return (int64_t)(b * BP_BLOCK_SIZE + i);
}

int64_t
bp_argmin_i64(const bp_col *c)
{
    size_t best = 0;
    for (size_t b = 1; b < blocks_of(c->n); b++) {
        if (c->mins[b] < c->mins[best]) best = b;
    }
    return locate(c, best, c->mins[best]);
}

int64_t
bp_argmax_i64(const bp_col *c)
{
    size_t best = 0;
    for (size_t b = 1; b < blocks_of(c->n); b++) {
        if (c->maxs[b] > c->maxs[best]) best = b;
    }
    return locate(c, best, c->maxs[best]);
}

/* Six comparisons from two kernels: x >= s is not (x < s), and so on. GE and LT become GT and LE
 * against s - 1, which exists because a block with s <= its minimum is decided before. */
void
bp_cmp_bitmask_i64(const bp_col *c, int op, int64_t scalar, uint64_t *words)
{
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b), nwords = (count + 63) / 64;
        int64_t lo = c->mins[b], hi = c->maxs[b];
        uint64_t *out = words + b * (BP_BLOCK_SIZE / 64);
        int none, all;
        switch (op) {
        case 0: none = hi <= scalar; all = lo > scalar; break;
        case 1: none = hi < scalar; all = lo >= scalar; break;
        case 2: none = lo >= scalar; all = hi < scalar; break;
        case 3: none = lo > scalar; all = hi <= scalar; break;
        case 4: none = scalar < lo || scalar > hi; all = lo == scalar && hi == scalar; break;
        default: none = lo == scalar && hi == scalar; all = scalar < lo || scalar > hi; break;
        }
        if (none || all) {
            memset(out, all ? 0xFF : 0, nwords * sizeof(uint64_t));
        } else {
            int64_t against = op == 1 || op == 2 ? scalar - 1 : scalar;
            uint64_t inv = op == 2 || op == 3 || op == 5 ? ~UINT64_C(0) : 0;
            uint64_t tail[BP_BLOCK_SIZE / 64], *dst = count == BP_BLOCK_SIZE ? out : tail;
            compare_block(c, b, op >= 4 ? BP_EQ : BP_GT, against, inv, dst);
            if (dst == tail) memcpy(out, tail, nwords * sizeof(uint64_t));
        }
        if (count % 64) out[nwords - 1] &= ~UINT64_C(0) >> (64 - count % 64);
    }
}

DEF_VEC(void, clamp, (const int64_t *restrict x, size_t n, int64_t lo, int64_t hi, int64_t *restrict out), {
    for (size_t i = 0; i < n; i++) {
        int64_t v = x[i] < lo ? lo : x[i];
        out[i] = v > hi ? hi : v;
    }
})

void
bp_clip_i64(const bp_col *c, int64_t lo, int64_t hi, int64_t *out)
{
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b);
        int64_t *dst = out + b * BP_BLOCK_SIZE;
        if (c->maxs[b] <= lo || c->mins[b] >= hi) {
            int64_t fill = c->maxs[b] <= lo ? lo : hi;
            for (size_t i = 0; i < count; i++) dst[i] = fill;
        } else if (c->mins[b] >= lo && c->maxs[b] <= hi && count % BP256_GROUP == 0) {
            decode_block(c, b, 0, dst);
        } else {
            decode_block(c, b, 0, buf);
            PICK(clamp)(buf, count, lo, hi, dst);
        }
    }
}

/* ---- searching ---- */

/* Needles that step through the column together, so that their cache misses overlap. */
#define SEARCH_TOGETHER 16

/* Residual i of a FOR block with w > 0. */
static inline uint64_t
residual_at(const uint8_t *src, unsigned w, size_t i)
{
    const uint8_t *g = src + i / BP256_GROUP * 32 * w;
    unsigned at = (unsigned)(i % BP256_GROUP);
    if (w <= 8) return bp256_field(g, 8, w, at);
    if (w <= 16) return bp256_field(g, 16, w, at);
    if (w <= 32) return bp256_field(g, 32, w, at);
    return bp256_field(g, 64, w, at);
}

/* Values of x[0 .. n) that go before the needle. */
static size_t
rank_dense(const int64_t *x, size_t n, int64_t needle, int side_right)
{
    size_t lo = 0;
    while (n > 0) {
        size_t half = n / 2;
        int before = side_right ? x[lo + half] <= needle : x[lo + half] < needle;
        lo += before ? half + 1 : 0;
        n = before ? n - half - 1 : half;
    }
    return lo;
}

/* A search inside one FOR block: how many residuals are below `bound`. */
typedef struct {
    const uint8_t *src;
    uint64_t bound;
    size_t lo, n;
    unsigned w;
} probe;

static void
search_together(probe *p, size_t m)
{
    for (int open = 1; open;) {
        open = 0;
        for (size_t j = 0; j < m; j++) {
            if (p[j].n == 0) continue;
            size_t half = p[j].n / 2;
            int before = residual_at(p[j].src, p[j].w, p[j].lo + half) < p[j].bound;
            p[j].lo += before ? half + 1 : 0;
            p[j].n = before ? p[j].n - half - 1 : half;
            open |= p[j].n != 0;
        }
    }
}

void
bp_searchsorted_i64(const bp_col *c, const int64_t *needles, size_t m, int side_right, int64_t *out)
{
    size_t nblocks = blocks_of(c->n), held = nblocks;   /* the block `buf` holds */
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t at = 0; at < m; at += SEARCH_TOGETHER) {
        size_t batch = m - at < SEARCH_TOGETHER ? m - at : SEARCH_TOGETHER, open = 0;
        probe p[SEARCH_TOGETHER];
        size_t whose[SEARCH_TOGETHER];
        for (size_t j = 0; j < batch; j++) {
            int64_t needle = needles[at + j];
            /* The last block whose first value goes before the needle holds the answer, or ends
             * just before it. */
            size_t b = rank_dense(c->mins, nblocks, needle, side_right);
            if (b == 0) { out[at + j] = 0; continue; }
            b--;
            size_t count = block_len(c->n, b), start = b * BP_BLOCK_SIZE;
            if (side_right ? c->maxs[b] <= needle : c->maxs[b] < needle) {
                out[at + j] = (int64_t)(start + count);
            } else if (c->modes[b] == BP_MODE_FOR) {
                /* Not decided by the bounds, so the block has two values and w > 0, and the
                 * bound for side_right does not overflow: the needle is below the maximum. */
                uint64_t bound = (uint64_t)needle - (uint64_t)c->bases[b] + (side_right ? 1 : 0);
                p[open] = (probe){ c->payload + c->offsets[b], bound, 0, count, c->widths[b] };
                out[at + j] = (int64_t)start;
                whose[open++] = at + j;
            } else {
                if (held != b) decode_block(c, held = b, 0, buf);
                out[at + j] = (int64_t)(start + rank_dense(buf, count, needle, side_right));
            }
        }
        search_together(p, open);
        for (size_t j = 0; j < open; j++) out[whose[j]] += (int64_t)p[j].lo;
    }
}
