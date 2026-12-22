// PCG64 as NumPy's `Generator` uses it: the state structs, one step, the output
// function, the `next_uint32` cache, and four lanes that run the stream in
// parallel by jumping ahead. See docs/random-design.md.
//
// This file has no Python in it, so that the loops built on it can be compiled
// and tested on their own.
#ifndef HOTKERNELS_PCG64_H
#define HOTKERNELS_PCG64_H

#include <stdint.h>

#if defined(__x86_64__)
#include <immintrin.h>
#define HK_RANDOM_TARGET __attribute__((target("avx2,bmi2,popcnt")))
#else
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#define HK_RANDOM_TARGET
#endif

// The 128-bit integer type used by PCG64 on 64-bit ARM64 and x86-64.
__extension__ typedef unsigned __int128 hk_u128;

// NumPy's PCG64 internal state structs (verified at prepare() time against a
// live PCG64 instance's Python `.state` dict and output functions).
typedef struct {
    hk_u128 state;
    hk_u128 inc;
} hk_pcg128_state;

typedef struct {
    hk_pcg128_state *pcg_state;
    int has_uint32;
    uint32_t uinteger;
} hk_pcg64_state;

// PCG64 LCG multiplier (Melissa O'Neill, 2014).
static const hk_u128 HK_PCG_MULT = (((hk_u128)0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
// 2- and 3-step jump-ahead multipliers M^2 and M^3 mod 2^128.
static const hk_u128 HK_PCG_A2 = (((hk_u128)0x17bce35bdf69743cULL) << 64) | 0x529ed9eb20e0ae99ULL;
static const hk_u128 HK_PCG_A3 = (((hk_u128)0x25f041404bd80e82ULL) << 64) | 0xeb5ae837ed42153dULL;
// 2- and 3-step jump-ahead increment factors 1 + M and 1 + M + M^2 mod 2^128.
static const hk_u128 HK_PCG_MINC2 = (((hk_u128)0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf646ULL;
static const hk_u128 HK_PCG_MINC3 = (((hk_u128)0x3b1dd060ff2fd1e0ULL) << 64) | 0x9624b94fc0ada4dfULL;
// 4-step jump-ahead multiplier A_4 = M^4 mod 2^128.
static const hk_u128 HK_PCG_A4 = (((hk_u128)0xf4dd417327db7a9bULL) << 64) | 0xd194dfbe42d45771ULL;
// 4-step jump-ahead increment factor sum_{j=0}^{3} M^j mod 2^128.
static const hk_u128 HK_PCG_MINC4 = (((hk_u128)0x610e11a14b07e063ULL) << 64) | 0x817fa187adefba1cULL;

// Pack high and low 64-bit limbs into a 128-bit unsigned integer.
static inline hk_u128 hk_make_u128(uint64_t hi, uint64_t lo) {
    return (((hk_u128)hi) << 64) | (hk_u128)lo;
}

// Multiply two 128-bit integers mod 2^128 using 64x64->128 primitives so the
// compiler never emits a `__multi3` library call.
static inline hk_u128 hk_mul128(hk_u128 a, hk_u128 b) {
    const uint64_t a_lo = (uint64_t)a;
    const uint64_t a_hi = (uint64_t)(a >> 64);
    const uint64_t b_lo = (uint64_t)b;
    const uint64_t b_hi = (uint64_t)(b >> 64);
    const hk_u128 p0 = (hk_u128)a_lo * (hk_u128)b_lo;
    const uint64_t hi = (uint64_t)(p0 >> 64) + a_lo * b_hi + a_hi * b_lo;
    return hk_make_u128(hi, (uint64_t)p0);
}

// PCG64 XSL-RR-128-64 output permutation.
static inline uint64_t hk_pcg_output(hk_u128 s) {
    const uint64_t x = (uint64_t)(s >> 64) ^ (uint64_t)s;
    const unsigned int rot = (unsigned int)(s >> 122);
    return (x >> rot) | (x << ((-rot) & 63U));
}

// Advance one PCG64 step and return the output word.
static inline uint64_t hk_pcg_next_u64(hk_u128 *s, hk_u128 inc) {
    const hk_u128 ns = hk_mul128(*s, HK_PCG_MULT) + inc;
    *s = ns;
    return hk_pcg_output(ns);
}

// The state `steps` steps after `s`, by repeated squaring: `mult` and `plus` are
// one jump by 2^k steps, `all_mult` and `all_plus` the jump by the binary digits
// of `steps` seen so far. The method of `PCG64.advance`.
static inline hk_u128 hk_pcg_jump(hk_u128 s, hk_u128 inc, uint64_t steps) {
    hk_u128 mult = HK_PCG_MULT, plus = inc;
    hk_u128 all_mult = 1, all_plus = 0;
    for (; steps != 0; steps >>= 1) {
        if (steps & 1) {
            all_mult = hk_mul128(all_mult, mult);
            all_plus = hk_mul128(all_plus, mult) + plus;
        }
        plus = hk_mul128(mult + 1, plus);
        mult = hk_mul128(mult, mult);
    }
    return hk_mul128(all_mult, s) + all_plus;
}

// Draw one uint32 from PCG64, matching NumPy's `next_uint32` cache protocol.
// When returning the cached high half, `u32_cache` is intentionally left
// unchanged because NumPy exposes it in `.state` even when `has_uint32 == 0`.
static inline uint32_t hk_pcg_next_u32(hk_u128 *s, hk_u128 inc, int *has_u32, uint32_t *u32_cache) {
    if (*has_u32) {
        *has_u32 = 0;
        return *u32_cache;
    }
    const uint64_t w = hk_pcg_next_u64(s, inc);
    *has_u32 = 1;
    *u32_cache = (uint32_t)(w >> 32);
    return (uint32_t)(w & 0xffffffffULL);
}

// Four consecutive PCG64 states.
typedef struct {
    hk_u128 s0, s1, s2, s3;
} hk_pcg_lanes;

// The four states that follow `s`.
static inline hk_pcg_lanes hk_lanes_after(hk_u128 s, hk_u128 inc) {
    hk_pcg_lanes l;
    l.s0 = hk_mul128(s, HK_PCG_MULT) + inc;
    l.s1 = hk_mul128(l.s0, HK_PCG_MULT) + inc;
    l.s2 = hk_mul128(l.s1, HK_PCG_MULT) + inc;
    l.s3 = hk_mul128(l.s2, HK_PCG_MULT) + inc;
    return l;
}

// Move every lane four steps on. `c4` is `inc * HK_PCG_MINC4`.
static inline void hk_lanes_step(hk_pcg_lanes *l, hk_u128 c4) {
    l->s0 = hk_mul128(l->s0, HK_PCG_A4) + c4;
    l->s1 = hk_mul128(l->s1, HK_PCG_A4) + c4;
    l->s2 = hk_mul128(l->s2, HK_PCG_A4) + c4;
    l->s3 = hk_mul128(l->s3, HK_PCG_A4) + c4;
}

// The increments of jumps by one to four steps, for one stream.
typedef struct {
    hk_u128 c1, c2, c3, c4;
} hk_pcg_jumps;

static inline hk_pcg_jumps hk_jumps_of(hk_u128 inc) {
    hk_pcg_jumps j;
    j.c1 = inc;
    j.c2 = hk_mul128(inc, HK_PCG_MINC2);
    j.c3 = hk_mul128(inc, HK_PCG_MINC3);
    j.c4 = hk_mul128(inc, HK_PCG_MINC4);
    return j;
}

// The four states that follow `s`, as `hk_lanes_after` gives them, but each made
// from `s` itself, so that none waits for the one before it.
static inline hk_pcg_lanes hk_lanes_jump(hk_u128 s, const hk_pcg_jumps *j) {
    hk_pcg_lanes l;
    l.s0 = hk_mul128(s, HK_PCG_MULT) + j->c1;
    l.s1 = hk_mul128(s, HK_PCG_A2) + j->c2;
    l.s2 = hk_mul128(s, HK_PCG_A3) + j->c3;
    l.s3 = hk_mul128(s, HK_PCG_A4) + j->c4;
    return l;
}

#endif // HOTKERNELS_PCG64_H
