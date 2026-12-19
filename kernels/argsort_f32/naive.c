// Stable argsort of float32 keys: the indices that sort x, equal elements in
// their original order, as np.argsort(x, kind="stable") returns them.
//
// out has room for 2n elements. The result is out[0..n); the other n are
// working memory and hold leftovers afterwards. Returns n.
//
// A least-significant-digit radix sort. Each element becomes an unsigned
// 32-bit key whose order is NumPy's order of the elements (sort_key below),
// and the keys are sorted one digit at a time from the lowest digit up.
// Because w <= 32 and for n < 2^26 the index takes b <= 26 bits, w + b <= 58
// <= 64: every element travels as one 64-bit word (remaining key above index)
// on every pass, with no pair pass.
//
// The counts live on the stack: sizeof(radix_counts), 32 KB.
// n must be below 2^26.

// Digit width of a pass over packed words.
#define DIGIT_BITS 11
// Digit width below SMALL_N elements, where clearing 2^11 counts per pass
// would cost more than the passes it saves.
#define SMALL_DIGIT_BITS 8
#define SMALL_N 2048
// Most passes any plan has: four digits of SMALL_DIGIT_BITS cover 32 bits.
#define MAX_PASSES 4
// At or below this many elements the keys are sorted by insertion.
#define INSERTION_N 16

// Bits needed to write v: 0 for 0.
static inline int bit_width(uint64_t v) {
    return v ? 64 - __builtin_clzll(v) : 0;
}

// The unsigned 32-bit key of a float32 element: both zeros share 0x80000000u,
// all NaNs share ~0u and sort last, and negative magnitudes subtract from
// 0x80000000u so whole numbers keep zero low bits.
static inline uint32_t sort_key(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof bits);
    const uint32_t sign = 0x80000000u;
    const uint32_t infinity = 0x7f800000u;
    const uint32_t magnitude = bits & ~sign;
    if (magnitude > infinity) return ~0u;
    return (bits & sign) ? sign - magnitude : sign + magnitude;
}

#define COUNT(j) h[j][(kw >> o[j]) & m[j]]++;
#define COUNT_LOOP(body)                                   \
    for (size_t i = 0; i < n; i++) {                       \
        const uint32_t kw = sort_key(x[i]) >> lo;          \
        body                                               \
    }                                                      \
    break;

size_t argsort_f32(const float *x, int64_t *out, size_t n) {
    uint64_t *r = (uint64_t *)out, *s1 = r + n;

    if (n <= INSERTION_N) {
        uint32_t *keys = (uint32_t *)s1;
        for (size_t i = 0; i < n; i++) {
            const uint32_t k = sort_key(x[i]);
            size_t j = i;
            for (; j > 0 && keys[j - 1] > k; j--) {
                keys[j] = keys[j - 1];
                out[j] = out[j - 1];
            }
            keys[j] = k;
            out[j] = (int64_t)i;
        }
        return n;
    }

    uint32_t any = 0, all = ~0u;
    for (size_t i = 0; i < n; i++) {
        const uint32_t k = sort_key(x[i]);
        any |= k;
        all &= k;
    }
    const uint32_t differ = any ^ all;
    if (!differ) {
        for (size_t i = 0; i < n; i++) out[i] = (int64_t)i;
        return n;
    }
    const int lo = __builtin_ctz(differ), w = (32 - __builtin_clz(differ)) - lo;
    const int b = bit_width(n - 1);

    const int target = n < SMALL_N ? SMALL_DIGIT_BITS : DIGIT_BITS;
    int bits[MAX_PASSES], off[MAX_PASSES], passes = 0;
    for (int rest = w; rest > 0;) {
        const int left = (rest + target - 1) / target, d = (rest + left - 1) / left;
        bits[passes++] = d;
        rest -= d;
    }
    off[0] = 0;
    for (int j = 1; j < passes; j++) off[j] = off[j - 1] + bits[j - 1];

    uint32_t h[MAX_PASSES][1 << DIGIT_BITS];
    uint32_t m[MAX_PASSES];
    int o[MAX_PASSES];
    for (int j = 0; j < passes; j++) {
        m[j] = (1u << bits[j]) - 1u;
        o[j] = off[j];
        for (size_t v = 0; v <= m[j]; v++) h[j][v] = 0;
    }
    switch (passes) {
    case 1: COUNT_LOOP(COUNT(0))
    case 2: COUNT_LOOP(COUNT(0) COUNT(1))
    case 3: COUNT_LOOP(COUNT(0) COUNT(1) COUNT(2))
    default: COUNT_LOOP(COUNT(0) COUNT(1) COUNT(2) COUNT(3))
    }

    const uint32_t first_kw = sort_key(x[0]) >> lo;
    int live[MAX_PASSES], nlive = 0;
    for (int j = 0; j < passes; j++) {
        if (h[j][(first_kw >> o[j]) & m[j]] == n) continue;
        live[nlive++] = j;
        uint32_t start = 0;
        for (size_t v = 0; v <= m[j]; v++) {
            const uint32_t c = h[j][v];
            h[j][v] = start;
            start += c;
        }
    }
    if (nlive == 0) {
        for (size_t i = 0; i < n; i++) out[i] = (int64_t)i;
        return n;
    }

    const uint64_t index_mask = (1ull << b) - 1;
    uint64_t *src, *dst;
    {
        const int j = live[0];
        uint32_t *c = h[j];
        const uint32_t mj = m[j];
        const int sh = o[j];
        if (nlive == 1) {
            for (size_t i = 0; i < n; i++) {
                const uint32_t kw = sort_key(x[i]) >> lo;
                r[c[(kw >> sh) & mj]++] = i;
            }
            return n;
        }
        uint64_t *first = (nlive & 1) ? r : s1;
        for (size_t i = 0; i < n; i++) {
            const uint32_t kw = sort_key(x[i]) >> lo;
            first[c[(kw >> sh) & mj]++] = ((uint64_t)kw << b) | i;
        }
        src = first;
        dst = (nlive & 1) ? s1 : r;
    }

    int q = 1;
    for (; q < nlive - 1; q++) {
        const int j = live[q];
        uint32_t *c = h[j];
        const uint32_t mj = m[j];
        const int sh = b + o[j];
        for (size_t i = 0; i < n; i++) {
            const uint64_t v = src[i];
            dst[c[(v >> sh) & mj]++] = v;
        }
        uint64_t *swap = src;
        src = dst;
        dst = swap;
    }
    {
        const int j = live[q];
        uint32_t *c = h[j];
        const uint32_t mj = m[j];
        const int sh = b + o[j];
        for (size_t i = 0; i < n; i++) {
            const uint64_t v = src[i];
            r[c[(v >> sh) & mj]++] = v & index_mask;
        }
    }
    return n;
}
