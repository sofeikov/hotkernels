/* Operations on bit-packed integer columns; the forms are described in `_bitpacked.h`, the layout
 * of a block's residuals in `_bp256.h`.
 *
 * Blocks are decoded, compared and summed by whole groups of 256 values. A last block that ends
 * inside a group goes by way of a buffer, so nothing is written past the caller's arrays. */
#include "_bitpacked.h"
#include "_bp256.h"

/* Bits for each value that DELTA must save over FOR where the block never falls. Its bounds then
 * decide most comparisons, so the running sum that decoding needs is seldom paid. */
#define DELTA_SAVES_SORTED 2
/* Anywhere else a scan has to decode, which takes several times as long as comparing packed
 * fields. DELTA must make the block this many times smaller. */
#define DELTA_SHRINKS_UNSORTED 2
/* Patches must make a block at least 1 / 20 smaller, so that a clean block stays without them. */
#define PATCH_SAVES_PART 20
/* Patches are read one by one, so at most one value in this many may be one. */
#define PATCH_MOST_PART 8
/* Bytes of one patch: its position and its value. */
#define PATCH_BYTES 10
/* Shorter blocks take no patches: a sample of nine values says little about them. */
#define PATCH_MIN_VALUES 64
/* In a full block, one value in this many is read to place the window. */
#define PATCH_SAMPLE_STEP 8

/* Loops the compiler vectorises: on x86-64 they are compiled three times (plain, AVX2, AVX-512). */
#if defined(__x86_64__)
#if __has_include("../_x86_caps.h")
#include "../_x86_caps.h"
#elif !defined(HK_X86_CAPS_FALLBACK_STUB)
#define HK_X86_CAPS_FALLBACK_STUB
#include <stdbool.h>
typedef enum {
    HK_ISA_SCALAR = 0,
    HK_ISA_AVX2 = 1,
    HK_ISA_AVX512 = 2,
    HK_ISA_AVX512_VBMI2 = 3
} hk_isa_level;
typedef struct {
    hk_isa_level level;
    hk_isa_level hw_level;
    bool throttled_intel;
    bool forced_override;
    const char *label;
    const char *note;
} hk_x86_caps_info;
static inline const hk_x86_caps_info *
hk_x86_caps(void)
{
    static hk_x86_caps_info info;
    static int inited = 0;
    if (!inited) {
        int avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2")
                   && __builtin_cpu_supports("popcnt");
        info.hw_level = avx2 ? HK_ISA_AVX2 : HK_ISA_SCALAR;
        info.level = info.hw_level;
        info.throttled_intel = false;
        info.forced_override = false;
        info.label = info.level == HK_ISA_AVX2 ? "x86-64-v3 (AVX2)" : "scalar";
        info.note = "";
        inited = 1;
    }
    return &info;
}
static inline __attribute__((unused)) hk_isa_level hk_x86_isa_level(void) { return hk_x86_caps()->level; }
static inline __attribute__((unused)) bool hk_has_avx2(void) { return hk_x86_isa_level() >= HK_ISA_AVX2; }
static inline __attribute__((unused)) bool hk_has_avx512(void) { return hk_x86_isa_level() >= HK_ISA_AVX512; }
static inline __attribute__((unused)) bool hk_has_avx512_vbmi2(void) { return hk_x86_isa_level() >= HK_ISA_AVX512_VBMI2; }
#endif

#define VEC_TARGET __attribute__((target("avx2,bmi2,popcnt")))
#define AVX512_TARGET __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,bmi2,popcnt")))
#define PICK(f) (bp256_force_portable ? f##_plain : (hk_has_avx512() ? f##_avx512 : (hk_has_avx2() ? f##_avx2 : f##_plain)))
#define DEF_VEC(ret, name, params, ...)                                                            \
    static ret name##_plain params __VA_ARGS__                                                     \
    static VEC_TARGET ret name##_avx2 params __VA_ARGS__                                           \
    static AVX512_TARGET ret name##_avx512 params __VA_ARGS__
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

/* ---- dense arrays of the three element types ---- */

static inline size_t
type_size(int type)
{
    return type == BP_INT64 ? sizeof(int64_t) : sizeof(int32_t);
}

DEF_VEC(void, widen, (const void *restrict x, size_t n, int type, int64_t *restrict out), {
    const int32_t *s = x;
    const uint32_t *u = x;
    if (type == BP_INT32) for (size_t i = 0; i < n; i++) out[i] = s[i];
    else for (size_t i = 0; i < n; i++) out[i] = u[i];
})

DEF_VEC(void, narrow, (const int64_t *restrict x, size_t n, uint32_t *restrict out), {
    for (size_t i = 0; i < n; i++) out[i] = (uint32_t)x[i];
})

/* Copy block b of a dense array as int64. */
static void
load_block(const void *x, int type, size_t b, size_t count, int64_t *out)
{
    const void *at = (const char *)x + b * BP_BLOCK_SIZE * type_size(type);
    if (type == BP_INT64) memcpy(out, at, count * sizeof(int64_t));
    else PICK(widen)(at, count, type, out);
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

/* A form of a block: residuals above `base` of `width` bits, the others as patches. For DELTA the
 * residuals are those of the first differences, and `base` is the step. */
typedef struct {
    int64_t base;
    unsigned width;
    size_t patches, bytes;
} window;

static inline size_t
window_bytes(size_t count, unsigned width, size_t patches)
{
    return bp256_block_bytes(count, width) + patches * PATCH_BYTES;
}

/* Values that a window does not hold: those below `base`, and those more than `most` above it. The
 * first test is needed because the distance from the base to a value far enough below it wraps to
 * a small number. */
DEF_VEC(size_t, count_outside, (const int64_t *v, size_t n, int64_t base, uint64_t most), {
    size_t outside = 0;
    for (size_t i = 0; i < n; i++) outside += ((uint64_t)v[i] - (uint64_t)base > most) | (v[i] < base);
    return outside;
})

/* Smallest and largest of the values in [lo, hi]; at least one is. */
DEF_VEC(void, range_inside, (const int64_t *v, size_t n, int64_t lo, int64_t hi, int64_t *min, int64_t *max), {
    int64_t mn = INT64_MAX, mx = INT64_MIN;
    for (size_t i = 0; i < n; i++) {
        int64_t inside = -(int64_t)((v[i] >= lo) & (v[i] <= hi));
        int64_t low = (v[i] & inside) | (INT64_MAX & ~inside), high = (v[i] & inside) | (INT64_MIN & ~inside);
        mn = low < mn ? low : mn;
        mx = high > mx ? high : mx;
    }
    *min = mn;
    *max = mx;
})

/* The median of nine values spread over v: a value that is hardly ever an outlier. */
static int64_t
median_of_nine(const int64_t *v, size_t n)
{
    int64_t s[9];
    size_t part = n / 9;
    for (size_t k = 0; k < 9; k++) {
        int64_t x = v[k * part + k * 37 % part];   /* not evenly spaced, so a period in v is not met */
        size_t j = k;
        for (; j > 0 && s[j - 1] > x; j--) s[j] = s[j - 1];
        s[j] = x;
    }
    return s[4];
}

/* The bit lengths seen in a sample, the longest first, and 0 at the end. */
static unsigned
lengths_seen(const uint32_t *seen, uint8_t *lengths)
{
    unsigned found = 0;
    for (unsigned length = 64; length > 0; length--) {
        lengths[found] = (uint8_t)length;
        found += seen[length] != 0;
    }
    lengths[found] = 0;
    return found + 1;
}

/* A window for `count` values, of which the n at v decide it (DELTA has one less than the block),
 * with patches outside it. `clean` is the window without patches. It is returned unless the
 * patched one is smaller by the part the format asks for, and takes no more than `most` bytes.
 *
 * The values are sorted by their distance from a pivot, counted by bit length on each side of it.
 * Every pair of a length below and a length above is a window, and its cost is known from the
 * counts. The best pair is then made exact: its base becomes the smallest value inside. */
static window
patched_window(const int64_t *v, size_t n, size_t count, int64_t min, int64_t max, window clean, size_t most)
{
    if (n < PATCH_MIN_VALUES || clean.width < 2) return clean;
    size_t limit = clean.bytes - clean.bytes / PATCH_SAVES_PART, allowed = n / PATCH_MOST_PART;
    if (most < limit) limit = most;
    size_t step = n < BP_BLOCK_SIZE - 1 ? 1 : PATCH_SAMPLE_STEP;
    int64_t pivot = median_of_nine(v, n);
    uint32_t seen[2][65] = { { 0 } };   /* [below the pivot][bit length of the distance] */
    for (size_t i = 0; i < n; i += step) {
        uint64_t below = v[i] < pivot, away = (uint64_t)v[i] - (uint64_t)pivot;
        seen[below][bit_length((away ^ -below) + below)]++;
    }
    /* Only a length that occurs can end the best window, and there are few of those. */
    uint8_t ups[65], downs[65];
    unsigned nups = lengths_seen(seen[0], ups), ndowns = lengths_seen(seen[1], downs), down = 0, up = 0;
    size_t cut_up = 0, best = limit + 1;
    for (unsigned i = 0; i < nups && cut_up <= allowed; cut_up += seen[0][ups[i++]] * step) {
        size_t cut = cut_up;
        for (unsigned j = 0; j < ndowns && cut <= allowed; cut += seen[1][downs[j++]] * step) {
            unsigned u = ups[i], d = downs[j], wide = u > d ? u : d, near = u > d ? u - d : d - u;
            /* Two sides of about the same length together need one bit more than either. */
            unsigned width = wide + (u > 0 && d > 0 && near < 2);
            size_t bytes = window_bytes(count, width < 64 ? width : 64, cut);
            if (bytes < best) { best = bytes; down = d; up = u; }
        }
    }
    if (best > limit) return clean;

    uint64_t low = bp256_mask(down), high = bp256_mask(up);
    uint64_t low_room = (uint64_t)pivot - (uint64_t)min, high_room = (uint64_t)max - (uint64_t)pivot;
    int64_t lo = (int64_t)((uint64_t)pivot - (low < low_room ? low : low_room));
    int64_t hi = (int64_t)((uint64_t)pivot + (high < high_room ? high : high_room));
    int64_t inner_min, inner_max;
    PICK(range_inside)(v, n, lo, hi, &inner_min, &inner_max);
    window w = { inner_min, bit_length((uint64_t)inner_max - (uint64_t)inner_min), 0, 0 };
    w.patches = PICK(count_outside)(v, n, w.base, bp256_mask(w.width));
    w.bytes = window_bytes(count, w.width, w.patches);

    if (lo == min) {
        /* Nothing is left out below, so the base is the minimum, and a width that leaves out more
         * above may be better than any the pivot could show. */
        uint32_t lengths[65] = { 0 };
        for (size_t i = 0; i < n; i += step) lengths[bit_length((uint64_t)v[i] - (uint64_t)min)]++;
        size_t cut = 0, least = w.bytes;
        unsigned pick = clean.width;
        for (unsigned width = clean.width; width > 0; width--) {
            cut += lengths[width] * step;
            if (cut > allowed) break;
            size_t bytes = window_bytes(count, width - 1, cut);
            if (bytes < least) { least = bytes; pick = width - 1; }
        }
        if (pick < clean.width) {
            window one = { min, pick, PICK(count_outside)(v, n, min, bp256_mask(pick)), 0 };
            one.bytes = window_bytes(count, pick, one.patches);
            if (one.bytes < w.bytes && one.patches <= allowed) w = one;
        }
    }
    return w.bytes <= limit && w.patches <= allowed ? w : clean;
}

DEF_VEC(void, differences, (const int64_t *restrict x, size_t n, int64_t *restrict d), {
    for (size_t i = 1; i < n; i++) d[i - 1] = (int64_t)((uint64_t)x[i] - (uint64_t)x[i - 1]);
})

/* The form of one block. */
static window
choose(const int64_t *x, size_t count, const block_stats *s, int mode, int *chosen)
{
    window plain = { s->min, bit_length((uint64_t)s->max - (uint64_t)s->min), 0, 0 };
    window delta = { s->dmin, bit_length((uint64_t)s->dmax - (uint64_t)s->dmin), 0, 0 };
    plain.bytes = window_bytes(count, plain.width, 0);
    delta.bytes = window_bytes(count, delta.width, 0);
    *chosen = BP_MODE_FOR;
    if (mode != BP_MODE_DELTA) plain = patched_window(x, count, count, s->min, s->max, plain, SIZE_MAX);
    if (mode == BP_MODE_FOR || (mode == BP_MODE_AUTO && plain.width == 0)) return plain;
    /* What differences may take at most to be worth their slower scan. */
    size_t most = SIZE_MAX, margin = bp256_block_bytes(count, DELTA_SAVES_SORTED);
    if (mode == BP_MODE_AUTO) {
        most = s->falls ? plain.bytes / DELTA_SHRINKS_UNSORTED : plain.bytes > margin ? plain.bytes - margin : 0;
    }
    int64_t d[BP_BLOCK_SIZE];
    PICK(differences)(x, count, d);
    delta = patched_window(d, count - 1, count, s->dmin, s->dmax, delta, most);
    if (delta.bytes > most) return plain;
    *chosen = BP_MODE_DELTA;
    return delta;
}

double
bp_probe_bits(const void *x, int type, size_t n, int mode, size_t samples)
{
    size_t nblocks = blocks_of(n), bytes = 0, values = 0;
    if (samples > nblocks) samples = nblocks;
    /* Skip a trailing partial block when full blocks can fill the sample, so its 256-slot padding
     * does not skew the estimated bits per value. */
    size_t pool = nblocks > samples && block_len(n, nblocks - 1) < BP_BLOCK_SIZE ? nblocks - 1 : nblocks;
    for (size_t k = 0; k < samples; k++) {
        size_t b = samples > 1 ? k * (pool - 1) / (samples - 1) : 0, count = block_len(n, b);
        int64_t blk[BP_BLOCK_SIZE];
        load_block(x, type, b, count, blk);
        block_stats s = PICK(block_scan)(blk, count);
        int chosen;
        bytes += choose(blk, count, &s, mode, &chosen).bytes;
        values += count;
    }
    return values ? 8.0 * (double)bytes / (double)values : 0.0;
}

int
bp_plan(const void *x, int type, size_t n, int mode, const bp_header *h)
{
    int sorted = 1;
    int64_t blk[BP_BLOCK_SIZE], last = INT64_MIN;
    h->offsets[0] = h->patch_ends[0] = 0;
    for (size_t b = 0; b < blocks_of(n); b++) {
        size_t count = block_len(n, b);
        /* Another thread may write to x. All of a header must describe the same values. */
        load_block(x, type, b, count, blk);
        block_stats s = PICK(block_scan)(blk, count);
        int chosen;
        window w = choose(blk, count, &s, mode, &chosen);
        if (s.falls || blk[0] < last) sorted = 0;
        last = blk[count - 1];
        h->modes[b] = (uint8_t)chosen;
        h->widths[b] = (uint8_t)w.width;
        h->bases[b] = chosen == BP_MODE_DELTA ? blk[0] : w.base;
        h->steps[b] = chosen == BP_MODE_DELTA ? w.base : 0;
        h->mins[b] = s.min;
        h->maxs[b] = s.max;
        h->offsets[b + 1] = h->offsets[b] + bp256_block_bytes(count, w.width);
        h->patch_ends[b + 1] = h->patch_ends[b] + w.patches;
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
bp_pack(const void *x, int type, const bp_col *c, uint8_t *payload, uint16_t *patch_at, uint64_t *patch_values)
{
    uint64_t r[BP_BLOCK_SIZE];
    int64_t blk[BP_BLOCK_SIZE];
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b), p = c->patch_ends[b], end = c->patch_ends[b + 1];
        if (c->widths[b] == 0 && p == end) continue;
        load_block(x, type, b, count, blk);
        if (c->modes[b] == BP_MODE_DELTA) PICK(residuals_delta)(blk, count, (uint64_t)c->steps[b], r);
        else PICK(residuals_for)(blk, count, (uint64_t)c->bases[b], r);
        uint64_t most = bp256_mask(c->widths[b]);
        int64_t base = c->modes[b] == BP_MODE_DELTA ? c->steps[b] : c->bases[b];
        for (size_t i = 0; i < count; i++) {
            /* Held by the window, in the terms of `count_outside`. */
            if (r[i] <= most && (int64_t)(r[i] + (uint64_t)base) >= base) continue;
            if (p < end) {
                patch_at[p] = (uint16_t)i;
                patch_values[p++] = r[i];
                r[i] = 0;
            } else {
                /* More outliers than planned (x was written to): keep residuals within w bits. */
                r[i] &= most;
            }
        }
        /* Fewer than were planned: x was written to since. Positions must stay inside the block. */
        for (; p < end; p++) {
            patch_at[p] = (uint16_t)(count - 1);
            patch_values[p] = 0;
        }
        bp256_pack(r, count, c->widths[b], payload + c->offsets[b]);
    }
}

/* ---- reading ---- */

DEF_VEC(void, add_to_all, (int64_t *x, size_t n, uint64_t amount), {
    for (size_t i = 0; i < n; i++) x[i] = (int64_t)((uint64_t)x[i] + amount);
})

/* Write the values of block b, each minus `shift`, by whole groups: up to 1,024 of them. */
static void
decode_block(const bp_col *c, size_t b, uint64_t shift, int64_t *out)
{
    size_t groups = bp256_groups(block_len(c->n, b));
    unsigned w = c->widths[b];
    uint64_t base = (uint64_t)c->bases[b] - shift;
    const uint8_t *src = c->payload + c->offsets[b];
    size_t p = c->patch_ends[b], end = c->patch_ends[b + 1];
    if (c->modes[b] == BP_MODE_DELTA) {
        uint8_t rows[BP256_ROWS_BYTES] __attribute__((aligned(64)));
        bp256_unpack(src, w, groups, rows);
        bp256_prefix(rows, w, groups, base, (uint64_t)c->steps[b], out);
        /* A patched difference moves every value from its position on. */
        for (uint64_t moved = 0; p < end; p++) {
            size_t at = c->patch_at[p], next = p + 1 < end ? c->patch_at[p + 1] : groups * BP256_GROUP;
            moved += c->patch_values[p];
            PICK(add_to_all)(out + at, next - at, moved);
        }
        return;
    }
    if (w == 0) {
        for (size_t i = 0; i < groups * BP256_GROUP; i++) out[i] = (int64_t)base;
    } else {
        bp_ctx x = { .base = base, .out = out };
        bp256_run(src, w, groups, &x, BP_DEC64);
    }
    for (; p < end; p++) out[c->patch_at[p]] = (int64_t)(base + c->patch_values[p]);
}

/* Where block b of a dense result is decoded to: the result itself, or `buf` where the type is
 * narrower or the block ends inside a group. */
static int64_t *
decode_target(void *out, int type, size_t b, size_t count, int64_t *buf)
{
    return type == BP_INT64 && count % BP256_GROUP == 0 ? (int64_t *)out + b * BP_BLOCK_SIZE : buf;
}

/* Move a block from `from` to its place in the result, unless it is there. */
static void
store_block(void *out, int type, size_t b, size_t count, const int64_t *from)
{
    void *to = (char *)out + b * BP_BLOCK_SIZE * type_size(type);
    if (type != BP_INT64) PICK(narrow)(from, count, to);
    else if (to != from) memcpy(to, from, count * sizeof(int64_t));
}

void
bp_decode(const bp_col *c, int type, void *out)
{
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b);
        int64_t *to = decode_target(out, type, b, count, buf);
        decode_block(c, b, 0, to);
        store_block(out, type, b, count, to);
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
        size_t p = c->patch_ends[b], end = c->patch_ends[b + 1];
        total += (uint64_t)c->bases[b] * count;
        if (c->modes[b] == BP_MODE_DELTA) {
            for (; p < end; p++) total += c->patch_values[p] * (count - c->patch_at[p]);
            /* r[k] is part of the count - k values from k on. The kernel weighs it by the number
             * of slots from k on, so the slots past the end are taken off again. */
            total += (uint64_t)c->steps[b] * (count * (count - 1) / 2);
            if (w == 0) continue;
            uint8_t rows[BP256_ROWS_BYTES] __attribute__((aligned(64)));
            uint64_t plain;
            bp256_unpack(src, w, groups, rows);
            total += bp256_weighted_sum(rows, w, groups, &plain);
            total -= plain * (groups * BP256_GROUP - count);
        } else {
            for (; p < end; p++) total += c->patch_values[p];
            if (w == 0) continue;
            bp_ctx x = { 0 };
            bp256_run(src, w, groups, &x, BP_SUM);
            total += x.result;
        }
    }
    return (int64_t)total;
}

/* Compare block b with `scalar`, which lies in [mins[b], maxs[b]], for `op` BP_GT or BP_EQ, and
 * flip the answers with `inv`, all zeros or all ones. Writes four words for each group; the bits
 * past the end of the block are meaningless. */
static void
compare_block(const bp_col *c, size_t b, int op, int64_t scalar, uint64_t inv, uint64_t *words)
{
    size_t groups = bp256_groups(block_len(c->n, b));
    unsigned w = c->widths[b];
    if (c->modes[b] == BP_MODE_DELTA) {
        /* Values minus the block's minimum are unsigned numbers in the order of the values. */
        int64_t above[BP_BLOCK_SIZE];
        bp_ctx x = { .thr = (uint64_t)scalar - (uint64_t)c->mins[b], .inv = inv, .words = words };
        decode_block(c, b, (uint64_t)c->mins[b], above);
        bp256_run_u64((const uint64_t *)above, groups, &x, op);
        return;
    }
    int64_t base = c->bases[b];
    bp_ctx x = { .thr = (uint64_t)scalar - (uint64_t)base, .inv = inv, .words = words };
    if (scalar >= base && x.thr <= bp256_mask(w) && w > 0) {
        bp256_run(c->payload + c->offsets[b], w, groups, &x, op);
    } else {
        /* Beside the packed values, among the patches: every packed value answers alike. */
        int packed = op == BP_GT ? scalar < base : scalar == base && w == 0;
        memset(words, packed ^ (inv != 0) ? 0xFF : 0, groups * 4 * sizeof(uint64_t));
    }
    /* By bytes: patches that follow each other in one word would wait for each other's store. */
    uint8_t *bytes = (uint8_t *)words;
    for (size_t p = c->patch_ends[b]; p < c->patch_ends[b + 1]; p++) {
        int64_t value = (int64_t)((uint64_t)base + c->patch_values[p]);
        unsigned at = c->patch_at[p], bit = (op == BP_GT ? value > scalar : value == scalar) ^ (inv != 0);
        bytes[at / 8] = (uint8_t)((bytes[at / 8] & ~(1u << at % 8)) | bit << at % 8);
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

DEF_VEC(void, clamp, (int64_t *x, size_t n, int64_t lo, int64_t hi), {
    for (size_t i = 0; i < n; i++) {
        int64_t v = x[i] < lo ? lo : x[i];
        x[i] = v > hi ? hi : v;
    }
})

void
bp_clip(const bp_col *c, int64_t lo, int64_t hi, int type, void *out)
{
    int64_t buf[BP_BLOCK_SIZE];
    for (size_t b = 0; b < blocks_of(c->n); b++) {
        size_t count = block_len(c->n, b);
        int64_t *to = decode_target(out, type, b, count, buf);
        if (c->maxs[b] <= lo || c->mins[b] >= hi) {
            int64_t fill = c->maxs[b] <= lo ? lo : hi;
            for (size_t i = 0; i < count; i++) to[i] = fill;
        } else {
            decode_block(c, b, 0, to);
            if (c->mins[b] < lo || c->maxs[b] > hi) PICK(clamp)(to, count, lo, hi);
        }
        store_block(out, type, b, count, to);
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
            } else if (c->modes[b] == BP_MODE_FOR && c->patch_ends[b] == c->patch_ends[b + 1]) {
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
