/* The block layout of `_bp256.h`: packing, unpacking, and the operations done on packed fields.
 *
 * Two shapes of kernel, both generated from one template by constant width:
 * - SUM and GT are fused with the unpacking in registers, one function per width 1..32.
 * - Everything else unpacks a block to an L1 buffer of T-bit lanes and runs one function per
 *   lane type on it. That shape costs one more store and load per row and no code per width.
 * Widths 33..64 use one loop with run-time shifts. Processors without the vector instructions
 * use portable code.
 */
#include "_bp256.h"
#include "_bp256_simd.h"

int bp256_force_portable = 0;

/* Lanes at any address, read and written as their own type. */
typedef uint16_t any16 __attribute__((aligned(1), may_alias));
typedef uint32_t any32 __attribute__((aligned(1), may_alias));

/* ---- portable code, and the definition of the layout ---- */

static inline void lane_put(uint8_t *p, unsigned T, uint64_t x)
{
    if (T == 8) *p = (uint8_t)x;
    else if (T == 16) { uint16_t v = (uint16_t)x; memcpy(p, &v, 2); }
    else if (T == 32) { uint32_t v = (uint32_t)x; memcpy(p, &v, 4); }
    else memcpy(p, &x, 8);
}

static void scalar_run(const uint8_t *src, unsigned w, size_t groups, bp_ctx *c, int op)
{
    unsigned T = bp256_lane_bits(w);
    uint64_t acc = 0, tmask = bp256_mask(T);
    if (op == BP_GT || op == BP_EQ || op == BP_RANGE) memset(c->words, 0, groups * 32);
    for (size_t i = 0; i < groups * 256; i++) {
        uint64_t v = bp256_field(src + i / 256 * 32 * w, T, w, (unsigned)(i % 256));
        switch (op) {
        case BP_SUM: acc += v; break;
        case BP_GT: c->words[i / 64] |= (uint64_t)(v > c->thr) << (i % 64); break;
        case BP_EQ: c->words[i / 64] |= (uint64_t)(v == c->thr) << (i % 64); break;
        case BP_RANGE: c->words[i / 64] |= (uint64_t)(((v - c->base) & tmask) <= c->thr) << (i % 64); break;
        case BP_DEC64: c->out[i] = (int64_t)(c->base + v); break;
        default: lane_put(c->raw + i * (T / 8), T, v); break;
        }
    }
    if (op == BP_GT || op == BP_EQ || op == BP_RANGE) for (size_t i = 0; i < groups * 4; i++) c->words[i] ^= c->inv;
    c->result = acc;
}

static void scalar_pack(const uint64_t *r, size_t groups, unsigned w, uint8_t *dst)
{
    unsigned T = bp256_lane_bits(w), L = 256 / T;
    memset(dst, 0, groups * 32 * w);
    for (size_t i = 0; i < groups * 256; i++) {
        unsigned j = (unsigned)(i % 256), bit = j / L * w, s = bit % T;
        uint8_t *p = dst + i / 256 * 32 * w + j % L * (T / 8);
        uint8_t *p0 = p + 32 * (size_t)(bit / T), *p1 = p + 32 * (size_t)((bit + w - 1) / T);
        lane_put(p0, T, bp256_lane_get(p0, T) | r[i] << s);
        if (p1 != p0) lane_put(p1, T, r[i] >> (T - s));
    }
}

/* ---- vector code ---- */
#if BP_HAVE_SIMD
int bp256_have_simd(void)
{
    if (bp256_force_portable) return 0;
#if defined(__x86_64__)
    return hk_has_avx2() ? 1 : 0;
#else
    return 1;
#endif
}

/* One function per width 1..32 for each fused operation, and the tables that hold them. */
#define FUSED(T, w, op, nm) static BP_TGT void nm##_##w(const uint8_t *s, size_t g, bp_ctx *c) { bp_kernel(s, g, c, T, w, op); }
#define D_SUM(T, w) FUSED(T, w, BP_SUM, sum)
#define D_GT(T, w) FUSED(T, w, BP_GT, gt)
#define D_RANGE(T, w) FUSED(T, w, BP_RANGE, range)
#define D_UNPACK(T, w) FUSED(T, w, BP_UNPACK, unpack)
BP_EACH_W32(D_SUM) BP_EACH_W32(D_GT) BP_EACH_W32(D_RANGE) BP_EACH_W32(D_UNPACK)
#define N_SUM(T, w) sum_##w,
#define N_GT(T, w) gt_##w,
#define N_RANGE(T, w) range_##w,
#define N_UNPACK(T, w) unpack_##w,
static const bp_fn SUM_W[33] = { 0, BP_EACH_W32(N_SUM) };
static const bp_fn GT_W[33] = { 0, BP_EACH_W32(N_GT) };
static const bp_fn RANGE_W[33] = { 0, BP_EACH_W32(N_RANGE) };
static const bp_fn UNPACK_W[33] = { 0, BP_EACH_W32(N_UNPACK) };

/* One function per lane type for the operations that work on an unpacked block. The widening
 * goes by whole groups with every row unrolled. A short loop is up to a third faster on the M1
 * Pro when it streams well, and up to three times slower when it does not (the same instructions
 * did both, for a reason not found), and the unrolled form was never seen to do the latter. */
#define ROWS(T) \
    static BP_TGT void eq_r##T(const uint8_t *s, size_t g, bp_ctx *c) { bp_kernel_rows(s, g, c, T, T, BP_EQ); } \
    static BP_TGT void dec_r##T(const uint8_t *s, size_t g, bp_ctx *c) { bp_kernel_rows(s, g, c, T, T, BP_DEC64); }
ROWS(8) ROWS(16) ROWS(32)

static BP_TGT void wide_run(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    switch (op) {
    case BP_SUM: bp_kernel_var(s, g, c, 64, w, BP_SUM); break;
    case BP_GT: bp_kernel_var(s, g, c, 64, w, BP_GT); break;
    case BP_EQ: bp_kernel_var(s, g, c, 64, w, BP_EQ); break;
    case BP_RANGE: bp_kernel_var(s, g, c, 64, w, BP_RANGE); break;
    case BP_DEC64: bp_kernel_var(s, g, c, 64, w, BP_DEC64); break;
    default: bp_kernel_var(s, g, c, 64, w, BP_UNPACK); break;
    }
}

static void simd_run_block(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    if (w > 32) { wide_run(s, w, g, c, op); return; }
    switch (op) {
    case BP_SUM: SUM_W[w](s, g, c); return;
    case BP_GT: GT_W[w](s, g, c); return;
    case BP_RANGE: RANGE_W[w](s, g, c); return;
    case BP_UNPACK: UNPACK_W[w](s, g, c); return;
    default: break;
    }
    uint8_t rows[4096] __attribute__((aligned(64)));
    if (w != 8 && w != 16 && w != 32) {     /* at those three the payload is the rows */
        c->raw = rows;
        UNPACK_W[w](s, g, c);
        s = rows;
    }
    if (op == BP_EQ) (w <= 8 ? eq_r8 : w <= 16 ? eq_r16 : eq_r32)(s, g, c);
    else (w <= 8 ? dec_r8 : w <= 16 ? dec_r16 : dec_r32)(s, g, c);
}

static void simd_run(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    if (g <= 4) { simd_run_block(s, w, g, c, op); return; }
    unsigned T = bp256_lane_bits(w);
    bp_ctx part = *c;
    uint64_t total = 0;
    for (size_t done = 0; done < g; ) {
        size_t take = g - done < 4 ? g - done : 4;
        simd_run_block(s + done * 32 * (size_t)w, w, take, &part, op);
        total += part.result;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) part.words += take * 4;
        if (op == BP_DEC64) part.out += take * BP256_GROUP;
        if (op == BP_UNPACK) part.raw += take * 32 * (size_t)T;
        done += take;
    }
    c->result = total;
}

/* Packing takes the width at run time: one loop per lane type is fast enough, because encoding
 * also has to scan every block for its minimum and maximum. */
BP_INL void pack_groups(const uint8_t *rows, size_t groups, unsigned T, unsigned w, uint8_t *restrict dst)
{
    for (size_t g = 0; g < groups; g++, rows += 32 * (size_t)T) {
        bv cur = bv_zero();
        for (unsigned r = 0; r < T; r++) {
            unsigned s = r * w % T;
            bv v = bv_load(rows + 32 * (size_t)r), hi = bv_shl_dirty(T, v, s);
            if (BP_DIRTY8 && T == 8) hi = bv_and(hi, bv_set1(8, 0xFFu << s));
            cur = bv_or(cur, hi);
            if (s + w < T) continue;
            bv_store(dst, cur);
            dst += 32;
            cur = bv_zero();
            if (s + w > T) {
                cur = bv_shr_dirty(T, v, T - s);
                if (BP_DIRTY8 && T == 8) cur = bv_and(cur, bv_set1(8, 0xFFu >> (8 - s)));
            }
        }
    }
}

static BP_TGT void simd_pack(const uint64_t *restrict r, size_t groups, unsigned w, uint8_t *restrict dst)
{
    uint8_t tmp[4096] __attribute__((aligned(64)));
    uint8_t *restrict t = w == 8 || w == 16 || w == 32 ? dst : tmp;
    size_t n = groups * 256;
    if (w > 32) { pack_groups((const uint8_t *)r, groups, 64, w, dst); return; }
    if (w <= 8) for (size_t i = 0; i < n; i++) t[i] = (uint8_t)r[i];
    else if (w <= 16) { any16 *restrict p = (any16 *)(void *)t; for (size_t i = 0; i < n; i++) p[i] = (uint16_t)r[i]; }
    else { any32 *restrict p = (any32 *)(void *)t; for (size_t i = 0; i < n; i++) p[i] = (uint32_t)r[i]; }
    if (t == dst) return;
    if (w <= 8) pack_groups(t, groups, 8, w, dst);
    else if (w <= 16) pack_groups(t, groups, 16, w, dst);
    else pack_groups(t, groups, 32, w, dst);
}

static BP_TGT void wide_rows(const uint8_t *v, size_t g, bp_ctx *c, int op)
{
    if (op == BP_GT) bp_kernel_rows(v, g, c, 64, 64, BP_GT);
    else if (op == BP_RANGE) bp_kernel_rows(v, g, c, 64, 64, BP_RANGE);
    else bp_kernel_rows(v, g, c, 64, 64, BP_EQ);
}

static BP_TGT uint64_t simd_weighted(const uint8_t *rows, unsigned w, size_t g, uint64_t *plain)
{
    if (w <= 8) return bp_weighted_rows(rows, g, 8, plain);
    if (w <= 16) return bp_weighted_rows(rows, g, 16, plain);
    if (w <= 32) return bp_weighted_rows(rows, g, 32, plain);
    return bp_weighted_rows(rows, g, 64, plain);
}

static BP_TGT void simd_prefix(const uint8_t *rows, unsigned w, size_t g, uint64_t base, uint64_t step, int64_t *out)
{
    if (w <= 8) bp_prefix_rows(rows, g * 256, 8, base, step, out);
    else if (w <= 16) bp_prefix_rows(rows, g * 256, 16, base, step, out);
    else bp_prefix_rows(rows, g * 256, 32, base, step, out);
}

#if defined(__x86_64__)
/* ---- AVX-512 (x86-64-v4) tier ---- */
#define FUSED512(T, w, op, nm) \
    static BP512_TGT void nm##512_##w(const uint8_t *s, size_t g, bp_ctx *c) { bp512_kernel(s, g, c, T, w, op); }
#define D512_SUM(T, w) FUSED512(T, w, BP_SUM, sum)
#define D512_GT(T, w) FUSED512(T, w, BP_GT, gt)
#define D512_RANGE(T, w) FUSED512(T, w, BP_RANGE, range)
#define D512_UNPACK(T, w) FUSED512(T, w, BP_UNPACK, unpack)
BP_EACH_W32(D512_SUM) BP_EACH_W32(D512_GT) BP_EACH_W32(D512_RANGE) BP_EACH_W32(D512_UNPACK)
#define N512_SUM(T, w) sum512_##w,
#define N512_GT(T, w) gt512_##w,
#define N512_RANGE(T, w) range512_##w,
#define N512_UNPACK(T, w) unpack512_##w,
static const bp_fn SUM512_W[33] = { 0, BP_EACH_W32(N512_SUM) };
static const bp_fn GT512_W[33] = { 0, BP_EACH_W32(N512_GT) };
static const bp_fn RANGE512_W[33] = { 0, BP_EACH_W32(N512_RANGE) };
static const bp_fn UNPACK512_W[33] = { 0, BP_EACH_W32(N512_UNPACK) };

#define ROWS512(T) \
    static BP512_TGT void eq512_r##T(const uint8_t *s, size_t g, bp_ctx *c) { bp512_kernel_rows(s, g, c, T, BP_EQ); } \
    static BP512_TGT void dec512_r##T(const uint8_t *s, size_t g, bp_ctx *c) { bp512_kernel_rows(s, g, c, T, BP_DEC64); }
ROWS512(8) ROWS512(16) ROWS512(32)

static BP512_TGT void wide512_run(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    switch (op) {
    case BP_SUM: bp512_kernel_var(s, g, c, 64, w, BP_SUM); break;
    case BP_GT: bp512_kernel_var(s, g, c, 64, w, BP_GT); break;
    case BP_EQ: bp512_kernel_var(s, g, c, 64, w, BP_EQ); break;
    case BP_RANGE: bp512_kernel_var(s, g, c, 64, w, BP_RANGE); break;
    case BP_DEC64: bp512_kernel_var(s, g, c, 64, w, BP_DEC64); break;
    default: bp512_kernel_var(s, g, c, 64, w, BP_UNPACK); break;
    }
}

static void simd512_run_block(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    if (w > 32) { wide512_run(s, w, g, c, op); return; }
    switch (op) {
    case BP_SUM: SUM512_W[w](s, g, c); return;
    case BP_GT: GT512_W[w](s, g, c); return;
    case BP_RANGE: RANGE512_W[w](s, g, c); return;
    case BP_UNPACK: UNPACK512_W[w](s, g, c); return;
    default: break;
    }
    uint8_t rows[4096] __attribute__((aligned(64)));
    if (w != 8 && w != 16 && w != 32) {
        c->raw = rows;
        UNPACK512_W[w](s, g, c);
        s = rows;
    }
    if (op == BP_EQ) (w <= 8 ? eq512_r8 : w <= 16 ? eq512_r16 : eq512_r32)(s, g, c);
    else (w <= 8 ? dec512_r8 : w <= 16 ? dec512_r16 : dec512_r32)(s, g, c);
}

static void simd512_run(const uint8_t *s, unsigned w, size_t g, bp_ctx *c, int op)
{
    if (g <= 4) { simd512_run_block(s, w, g, c, op); return; }
    unsigned T = bp256_lane_bits(w);
    bp_ctx part = *c;
    uint64_t total = 0;
    for (size_t done = 0; done < g; ) {
        size_t take = g - done < 4 ? g - done : 4;
        simd512_run_block(s + done * 32 * (size_t)w, w, take, &part, op);
        total += part.result;
        if (op == BP_GT || op == BP_EQ || op == BP_RANGE) part.words += take * 4;
        if (op == BP_DEC64) part.out += take * BP256_GROUP;
        if (op == BP_UNPACK) part.raw += take * 32 * (size_t)T;
        done += take;
    }
    c->result = total;
}

BP512_INL void pack512_groups(const uint8_t *rows, size_t groups, unsigned T, unsigned w, uint8_t *restrict dst)
{
    size_t g = 0;
    for (; g + 1 < groups; g += 2, rows += 64 * (size_t)T) {
        bv512 cur = bv512_zero();
        const uint8_t *r0 = rows, *r1 = rows + 32 * (size_t)T;
        uint8_t *d0 = dst, *d1 = dst + 32 * (size_t)w;
        for (unsigned r = 0; r < T; r++) {
            unsigned s = r * w % T;
            bv512 v = bv512_load_pair(r0 + 32 * (size_t)r, r1 + 32 * (size_t)r);
            bv512 hi = bv512_shl_dirty(T, v, s);
            if (T == 8) hi = bv512_and(hi, bv512_set1(8, 0xFFu << s));
            cur = bv512_or(cur, hi);
            if (s + w < T) continue;
            bv512_store_pair(d0, d1, cur);
            d0 += 32;
            d1 += 32;
            cur = bv512_zero();
            if (s + w > T) {
                cur = bv512_shr_dirty(T, v, T - s);
                if (T == 8) cur = bv512_and(cur, bv512_set1(8, 0xFFu >> (8 - s)));
            }
        }
        dst += 64 * (size_t)w;
    }
    if (g < groups) {
        bv cur = bv_zero();
        for (unsigned r = 0; r < T; r++) {
            unsigned s = r * w % T;
            bv v = bv_load(rows + 32 * (size_t)r), hi = bv_shl_dirty(T, v, s);
            if (T == 8) hi = bv_and(hi, bv_set1(8, 0xFFu << s));
            cur = bv_or(cur, hi);
            if (s + w < T) continue;
            bv_store(dst, cur);
            dst += 32;
            cur = bv_zero();
            if (s + w > T) {
                cur = bv_shr_dirty(T, v, T - s);
                if (T == 8) cur = bv_and(cur, bv_set1(8, 0xFFu >> (8 - s)));
            }
        }
    }
}

static BP512_TGT void simd512_pack(const uint64_t *restrict r, size_t groups, unsigned w, uint8_t *restrict dst)
{
    uint8_t tmp[4096] __attribute__((aligned(64)));
    uint8_t *restrict t = w == 8 || w == 16 || w == 32 ? dst : tmp;
    size_t n = groups * 256;
    if (w > 32) { pack512_groups((const uint8_t *)r, groups, 64, w, dst); return; }
    if (w <= 8) for (size_t i = 0; i < n; i++) t[i] = (uint8_t)r[i];
    else if (w <= 16) { any16 *restrict p = (any16 *)(void *)t; for (size_t i = 0; i < n; i++) p[i] = (uint16_t)r[i]; }
    else { any32 *restrict p = (any32 *)(void *)t; for (size_t i = 0; i < n; i++) p[i] = (uint32_t)r[i]; }
    if (t == dst) return;
    if (w <= 8) pack512_groups(t, groups, 8, w, dst);
    else if (w <= 16) pack512_groups(t, groups, 16, w, dst);
    else pack512_groups(t, groups, 32, w, dst);
}

static BP512_TGT void wide512_rows(const uint8_t *v, size_t g, bp_ctx *c, int op)
{
    if (op == BP_GT) bp512_kernel_rows(v, g, c, 64, BP_GT);
    else if (op == BP_RANGE) bp512_kernel_rows(v, g, c, 64, BP_RANGE);
    else bp512_kernel_rows(v, g, c, 64, BP_EQ);
}

static BP512_TGT void simd512_prefix(const uint8_t *rows, unsigned w, size_t g, uint64_t base, uint64_t step, int64_t *out)
{
    if (w <= 8) bp512_prefix_rows(rows, g * 256, 8, base, step, out);
    else if (w <= 16) bp512_prefix_rows(rows, g * 256, 16, base, step, out);
    else bp512_prefix_rows(rows, g * 256, 32, base, step, out);
}
#endif
#else
int bp256_have_simd(void) { return 0; }
#endif

/* ---- the interface ---- */

void bp256_run(const uint8_t *src, unsigned w, size_t groups, bp_ctx *c, int op)
{
#if BP_HAVE_SIMD
    if (bp256_have_simd()) {
#if defined(__x86_64__)
        if (hk_has_avx512()) { simd512_run(src, w, groups, c, op); return; }
#endif
        simd_run(src, w, groups, c, op);
        return;
    }
#endif
    scalar_run(src, w, groups, c, op);
}

void bp256_run_u64(const uint64_t *values, size_t groups, bp_ctx *c, int op)
{
#if BP_HAVE_SIMD
    if (bp256_have_simd()) {
#if defined(__x86_64__)
        if (hk_has_avx512()) { wide512_rows((const uint8_t *)values, groups, c, op); return; }
#endif
        wide_rows((const uint8_t *)values, groups, c, op);
        return;
    }
#endif
    scalar_run((const uint8_t *)values, 64, groups, c, op);
}

static void pack_groups_of(const uint64_t *r, size_t groups, unsigned w, uint8_t *dst)
{
#if BP_HAVE_SIMD
    if (bp256_have_simd()) {
#if defined(__x86_64__)
        if (hk_has_avx512()) { simd512_pack(r, groups, w, dst); return; }
#endif
        simd_pack(r, groups, w, dst);
        return;
    }
#endif
    scalar_pack(r, groups, w, dst);
}

void bp256_pack(const uint64_t *residuals, size_t count, unsigned w, uint8_t *dst)
{
    size_t whole = count / BP256_GROUP;
    if (w == 0) return;
    for (size_t done = 0; done < whole; ) {
        size_t take = whole - done < 4 ? whole - done : 4;
        pack_groups_of(residuals + done * BP256_GROUP, take, w, dst + done * 32 * (size_t)w);
        done += take;
    }
    if (count % BP256_GROUP) {
        uint64_t t[BP256_GROUP] = { 0 };
        memcpy(t, residuals + whole * BP256_GROUP, count % BP256_GROUP * 8);
        pack_groups_of(t, 1, w, dst + whole * 32 * w);
    }
}

void bp256_unpack(const uint8_t *src, unsigned w, size_t groups, uint8_t *rows)
{
    bp_ctx x = { .raw = rows };
    if (w == 0) memset(rows, 0, groups * BP256_GROUP);
    else bp256_run(src, w, groups, &x, BP_UNPACK);
}

uint64_t bp256_weighted_sum(const uint8_t *rows, unsigned w, size_t groups, uint64_t *plain)
{
#if BP_HAVE_SIMD
    if (groups <= 4 && bp256_have_simd()) return simd_weighted(rows, w, groups, plain);
#endif
    unsigned T = bp256_lane_bits(w);
    size_t n = groups * BP256_GROUP;
    uint64_t weighted = 0, total = 0;
    for (size_t k = 0; k < n; k++) {
        uint64_t v = bp256_lane_get(rows + k * (T / 8), T);
        total += v;
        weighted += (n - k) * v;
    }
    *plain = total;
    return weighted;
}

void bp256_prefix(const uint8_t *rows, unsigned w, size_t groups, uint64_t base, uint64_t step, int64_t *out)
{
#if BP_HAVE_SIMD
    /* 1,024 residuals of 22 bits add up to less than 2^32. */
    if (groups <= 4 && w <= 22 && bp256_have_simd()) {
#if defined(__x86_64__)
        if (hk_has_avx512()) { simd512_prefix(rows, w, groups, base, step, out); return; }
#endif
        simd_prefix(rows, w, groups, base, step, out);
        return;
    }
#endif
    unsigned T = bp256_lane_bits(w);
    uint64_t at = base;
    for (size_t k = 0; k < groups * BP256_GROUP; k++) {
        at += bp256_lane_get(rows + k * (T / 8), T);
        out[k] = (int64_t)at;
        at += step;
    }
}

