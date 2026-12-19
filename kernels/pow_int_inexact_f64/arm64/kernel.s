// void pow_int_inexact_f64(const double *x, double *out, size_t n, int64_t k);
//
// x0 = x, x1 = out, x2 = n, x3 = k.  out[i] = x[i] ** k within 1 ULP.
//
// Clean-room IEEE-754 float64 small-integer power for k in [-16, -2] U [2, 16].
// No lookup table of math values and no calls to any C library.
//
// Fast paths:
//   - k == 2: pure NEON fmul (4 elements per iteration, exact to 0.5 ULP).
//   - |k| in [2, 16]: double-double FMA binary exponentiation (4 elements per
//     iteration, two independent 2-lane NEON vectors), with a 4-instruction
//     double-double reciprocal when k < 0.
//
// Every lane is checked in integer registers against a per-|k| safe magnitude
// interval [2^(-floor(800/|k|)), 2^(floor(800/|k|))]. Lanes outside that
// interval (0, subnormal, overflow/underflow, inf, NaN) go to Lscalar, which
// normalizes |x| = m * 2^e, runs DD binary exponentiation on m, and scales by
// exact powers of two with split-exponent subnormal handling.
//
// Loads precede stores in every loop iteration so out may alias x safely.

.text
.globl _pow_int_inexact_f64
.p2align 2
_pow_int_inexact_f64:
    // Compute ak = |k| in x4, neg_k flag in x5.
    cmp     x3, #0
    cneg    x4, x3, lt                  // ak = |k|
    cset    x5, lt                      // neg_k = (k < 0)

    // Special blazing-fast path for k == 2 (exact single fmul).
    cmp     x3, #2
    b.eq    Lk2_loop4

    adrp    x9, Lbounds@PAGE
    add     x9, x9, Lbounds@PAGEOFF
    lsl     x10, x4, #4                 // index * 16
    add     x10, x9, x10
    ldr     x6, [x10, #0]               // lo_bits
    ldr     x7, [x10, #8]               // span_bits = hi_bits - lo_bits

    // Save callee-saved NEON d8..d15.
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    movi    v15.2d, #0x0000000000000000 // unused placeholder
    movz    x11, #0x7fff, lsl #48
    movk    x11, #0xffff, lsl #32
    movk    x11, #0xffff, lsl #16
    movk    x11, #0xffff                // 0x7fffffffffffffff
    dup     v13.2d, x11                 // ABS_MASK
    dup     v14.2d, x6                  // LO_BITS
    dup     v15.2d, x7                  // SPAN_BITS
    fmov    v12.2d, #1.0                // ONE

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Unsigned range check: (|x| - lo_bits) > span_bits catches 0, sub, big, inf, NaN.
    and     v2.16b, v0.16b, v13.16b
    and     v3.16b, v1.16b, v13.16b
    sub     v2.2d, v2.2d, v14.2d
    sub     v3.2d, v3.2d, v14.2d
    cmhi    v2.2d, v2.2d, v15.2d
    cmhi    v3.2d, v3.2d, v15.2d
    orr     v2.16b, v2.16b, v3.16b
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbnz    x10, Lquad_slow

    // DD binary exponentiation:
    //   bhA,blA = v0,0   bhB,blB = v1,0
    //   rhA,rlA = 1,0    rhB,rlB = 1,0
    movi    v2.2d, #0                   // blA = 0
    movi    v3.2d, #0                   // blB = 0
    mov     v4.16b, v12.16b             // rhA = 1.0
    mov     v5.16b, v12.16b             // rhB = 1.0
    movi    v6.2d, #0                   // rlA = 0
    movi    v7.2d, #0                   // rlB = 0
    mov     x10, x4                     // rem = |k|

Ldd_bit:
    tbz     x10, #0, Ldd_sq_check

    // rA = rA * bA  (DD mul)
    fmul    v16.2d, v4.2d, v0.2d        // phA = rhA * bhA
    fneg    v18.2d, v16.2d
    fmla    v18.2d, v4.2d, v0.2d        // errA = fma(rhA, bhA, -phA)
    fmla    v18.2d, v4.2d, v2.2d        // + rhA * blA
    fmla    v18.2d, v6.2d, v0.2d        // + rlA * bhA
    fadd    v4.2d, v16.2d, v18.2d       // rhA' = phA + errA
    fsub    v16.2d, v16.2d, v4.2d       // phA - rhA'
    fadd    v6.2d, v16.2d, v18.2d       // rlA' = (phA - rhA') + errA

    // rB = rB * bB  (DD mul)
    fmul    v17.2d, v5.2d, v1.2d        // phB
    fneg    v19.2d, v17.2d
    fmla    v19.2d, v5.2d, v1.2d        // errB
    fmla    v19.2d, v5.2d, v3.2d
    fmla    v19.2d, v7.2d, v1.2d
    fadd    v5.2d, v17.2d, v19.2d       // rhB'
    fsub    v17.2d, v17.2d, v5.2d
    fadd    v7.2d, v17.2d, v19.2d       // rlB'

Ldd_sq_check:
    lsr     x10, x10, #1
    cbz     x10, Ldd_done

    // bA = bA * bA  (DD square)
    fmul    v16.2d, v0.2d, v0.2d        // phA
    fneg    v18.2d, v16.2d
    fmla    v18.2d, v0.2d, v0.2d        // fma(bhA, bhA, -phA)
    fadd    v20.2d, v2.2d, v2.2d        // 2 * blA
    fmla    v18.2d, v0.2d, v20.2d       // + bhA * (2 * blA)
    fadd    v0.2d, v16.2d, v18.2d       // bhA'
    fsub    v16.2d, v16.2d, v0.2d
    fadd    v2.2d, v16.2d, v18.2d       // blA'

    // bB = bB * bB  (DD square)
    fmul    v17.2d, v1.2d, v1.2d        // phB
    fneg    v19.2d, v17.2d
    fmla    v19.2d, v1.2d, v1.2d
    fadd    v21.2d, v3.2d, v3.2d
    fmla    v19.2d, v1.2d, v21.2d
    fadd    v1.2d, v17.2d, v19.2d       // bhB'
    fsub    v17.2d, v17.2d, v1.2d
    fadd    v3.2d, v17.2d, v19.2d       // blB'
    b       Ldd_bit

Ldd_done:
    cbnz    x5, Lquad_recip
    fadd    v0.2d, v4.2d, v6.2d
    fadd    v1.2d, v5.2d, v7.2d
    b       Lquad_store

Lquad_recip:
    // inv_hi = 1.0 / rh; err = fma(-rh, inv_hi, 1.0) - rl * inv_hi; out = fma(inv_hi, err, inv_hi)
    fdiv    v0.2d, v12.2d, v4.2d        // inv_hiA
    fdiv    v1.2d, v12.2d, v5.2d        // inv_hiB
    mov     v2.16b, v12.16b
    mov     v3.16b, v12.16b
    fmls    v2.2d, v4.2d, v0.2d         // 1 - rhA*inv_hiA
    fmls    v3.2d, v5.2d, v1.2d         // 1 - rhB*inv_hiB
    fmls    v2.2d, v6.2d, v0.2d         // - rlA*inv_hiA
    fmls    v3.2d, v7.2d, v1.2d         // - rlB*inv_hiB
    fmla    v0.2d, v0.2d, v2.2d         // inv_hiA + inv_hiA*errA
    fmla    v1.2d, v1.2d, v3.2d         // inv_hiB + inv_hiB*errB

Lquad_store:
    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

Lquad_slow:
    mov     x11, #4
Lquad_slow_loop:
    ldr     d0, [x0], #8
    adr     x16, Lquad_slow_ret
    b       Lscalar
Lquad_slow_ret:
    str     d0, [x1], #8
    subs    x11, x11, #1
    b.ne    Lquad_slow_loop
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Pair tail: 2 elements.
// ---------------------------------------------------------------------------
Lpair:
    cmp     x2, #2
    b.lo    Ltail_setup

    ldr     q0, [x0]
    and     v2.16b, v0.16b, v13.16b
    sub     v2.2d, v2.2d, v14.2d
    cmhi    v2.2d, v2.2d, v15.2d
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbnz    x10, Ltail_setup

    movi    v2.2d, #0
    mov     v4.16b, v12.16b
    movi    v6.2d, #0
    mov     x10, x4

Ldd_pair_bit:
    tbz     x10, #0, Ldd_pair_sq_check
    fmul    v16.2d, v4.2d, v0.2d
    fneg    v18.2d, v16.2d
    fmla    v18.2d, v4.2d, v0.2d
    fmla    v18.2d, v4.2d, v2.2d
    fmla    v18.2d, v6.2d, v0.2d
    fadd    v4.2d, v16.2d, v18.2d
    fsub    v16.2d, v16.2d, v4.2d
    fadd    v6.2d, v16.2d, v18.2d

Ldd_pair_sq_check:
    lsr     x10, x10, #1
    cbz     x10, Ldd_pair_done
    fmul    v16.2d, v0.2d, v0.2d
    fneg    v18.2d, v16.2d
    fmla    v18.2d, v0.2d, v0.2d
    fadd    v20.2d, v2.2d, v2.2d
    fmla    v18.2d, v0.2d, v20.2d
    fadd    v0.2d, v16.2d, v18.2d
    fsub    v16.2d, v16.2d, v0.2d
    fadd    v2.2d, v16.2d, v18.2d
    b       Ldd_pair_bit

Ldd_pair_done:
    cbnz    x5, Lpair_recip
    fadd    v0.2d, v4.2d, v6.2d
    b       Lpair_store

Lpair_recip:
    fdiv    v0.2d, v12.2d, v4.2d
    mov     v2.16b, v12.16b
    fmls    v2.2d, v4.2d, v0.2d
    fmls    v2.2d, v6.2d, v0.2d
    fmla    v0.2d, v0.2d, v2.2d

Lpair_store:
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #2

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
    cbz     x2, Ldone
Ltail_loop:
    ldr     d0, [x0], #8
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     d0, [x1], #8
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Fast path for k == 2: exact single multiply x * x.
// ---------------------------------------------------------------------------
.p2align 4
Lk2_loop4:
    cmp     x2, #4
    b.lo    Lk2_pair
    ldp     q0, q1, [x0], #32
    fmul    v0.2d, v0.2d, v0.2d
    fmul    v1.2d, v1.2d, v1.2d
    stp     q0, q1, [x1], #32
    sub     x2, x2, #4
    b       Lk2_loop4
Lk2_pair:
    cmp     x2, #2
    b.lo    Lk2_tail
    ldr     q0, [x0], #16
    fmul    v0.2d, v0.2d, v0.2d
    str     q0, [x1], #16
    sub     x2, x2, #2
Lk2_tail:
    cbz     x2, Lk2_done
    ldr     d0, [x0]
    fmul    d0, d0, d0
    str     d0, [x1]
Lk2_done:
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: d0 = x -> d0 = x ** k, returns via x16.
// Preserves x0..x7, x9, x11, d8..d15.
// Uses x10, x12..x15, x17, d0..d7.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hi    Lsc_nan
    b.eq    Lsc_inf
    cbz     x13, Lsc_zero

    // Save output sign bit in x17: (signbit(x) && (ak & 1)) ? (1<<63) : 0.
    and     x17, x12, #0x8000000000000000
    tbz     x4, #0, Lsc_pos_sign
    b       Lsc_norm
Lsc_pos_sign:
    mov     x17, #0

Lsc_norm:
    // Normalize |x| = m * 2^e with m in [1, 2).
    fmov    d0, x13                     // ax = |x|
    mov     x15, #0                     // e_adj = 0
    movz    x14, #0x0010, lsl #48       // smallest normal
    cmp     x13, x14
    b.hs    Lsc_normal
    // Subnormal: multiply by 2^54 (0x4350000000000000).
    movz    x14, #0x4350, lsl #48
    fmov    d1, x14
    fmul    d0, d0, d1
    fmov    x13, d0
    mov     x15, #-54

Lsc_normal:
    lsr     x14, x13, #52               // biased exponent
    sub     x14, x14, #1023
    add     x14, x14, x15               // e
    mul     x14, x14, x3                // total_e = k * e (kept in x14)

    // Set m exponent to 1023 (m in [1, 2)).
    and     x13, x13, #0x000fffffffffffff
    orr     x13, x13, #0x3ff0000000000000
    fmov    d0, x13                     // bh = m
    movi    d1, #0                      // bl = 0
    fmov    d2, #1.0                    // rh = 1.0
    movi    d3, #0                      // rl = 0
    mov     x10, x4                     // rem = |k|

Lsc_dd_bit:
    tbz     x10, #0, Lsc_dd_sq_check
    fmul    d4, d2, d0                  // ph = rh * bh
    fneg    d5, d4
    fmadd   d5, d2, d0, d5              // fma(rh, bh, -ph)
    fmadd   d5, d2, d1, d5              // + rh * bl
    fmadd   d5, d3, d0, d5              // + rl * bh
    fadd    d2, d4, d5                  // rh'
    fsub    d4, d4, d2
    fadd    d3, d4, d5                  // rl'

Lsc_dd_sq_check:
    lsr     x10, x10, #1
    cbz     x10, Lsc_dd_done
    fmul    d4, d0, d0
    fneg    d5, d4
    fmadd   d5, d0, d0, d5
    fadd    d6, d1, d1
    fmadd   d5, d0, d6, d5
    fadd    d0, d4, d5
    fsub    d4, d4, d0
    fadd    d1, d4, d5
    b       Lsc_dd_bit

Lsc_dd_done:
    cbz     x5, Lsc_normalize_res
    // Negative k: DD reciprocal (rh, rl) = 1 / (rh, rl).
    fmov    d6, #1.0
    fdiv    d4, d6, d2                  // inv_hi = 1.0 / rh
    fmsub   d5, d2, d4, d6              // 1.0 - rh * inv_hi
    fmsub   d5, d3, d4, d5              // err = (1 - rh*inv_hi) - rl*inv_hi
    fmul    d5, d4, d5                  // inv_hi * err
    fadd    d2, d4, d5                  // rh' = inv_hi + inv_hi * err
    fsub    d4, d4, d2
    fadd    d3, d4, d5                  // rl'

Lsc_normalize_res:
    // Normalize rh into [1, 2) so total_e (x14) is the exact final exponent.
    fmov    x13, d2
    lsr     x15, x13, #52
    and     x15, x15, #0x7ff
    sub     x15, x15, #1023             // rm_exp
    add     x14, x14, x15               // total_e += rm_exp

    and     x13, x13, #0x000fffffffffffff
    orr     x13, x13, #0x3ff0000000000000
    fmov    d2, x13                     // rh in [1, 2)
    mov     x12, #1023
    sub     x12, x12, x15
    lsl     x12, x12, #52
    fmov    d4, x12                     // 2^(-rm_exp)
    fmul    d3, d3, d4                  // rl scaled
    fadd    d0, d2, d3                  // res_m in [1, 2]

    cmp     x14, #1023
    b.gt    Lsc_overflow
    mov     x12, #-1075
    cmp     x14, x12
    b.lt    Lsc_underflow
    mov     x12, #-1022
    cmp     x14, x12
    b.lt    Lsc_subnormal

    // Normal range: exact single multiply by 2^total_e.
    add     x14, x14, #1023
    lsl     x14, x14, #52
    fmov    d1, x14
    fmul    d0, d0, d1
    b       Lsc_apply_sign

Lsc_subnormal:
    // Split exponent scaling: s1 = total_e >> 1, s2 = total_e - s1.
    asr     x12, x14, #1
    sub     x13, x14, x12
    add     x12, x12, #1023
    add     x13, x13, #1023
    lsl     x12, x12, #52
    lsl     x13, x13, #52
    fmov    d1, x12
    fmov    d2, x13
    fmul    d0, d0, d1
    fmul    d0, d0, d2
    b       Lsc_apply_sign

Lsc_overflow:
    // DBL_MAX * DBL_MAX -> +inf with FE_OVERFLOW.
    movz    x12, #0x7fef, lsl #48
    movk    x12, #0xffff, lsl #32
    movk    x12, #0xffff, lsl #16
    movk    x12, #0xffff
    fmov    d0, x12
    fmul    d0, d0, d0
    b       Lsc_apply_sign

Lsc_underflow:
    // DBL_MIN * DBL_MIN -> +0.0 with FE_UNDERFLOW.
    movz    x12, #0x0010, lsl #48
    fmov    d0, x12
    fmul    d0, d0, d0

Lsc_apply_sign:
    cbz     x17, Lsc_ret
    fneg    d0, d0
Lsc_ret:
    br      x16

Lsc_zero:
    and     x17, x12, #0x8000000000000000
    tbz     x4, #0, Lsc_zero_even
    b       Lsc_zero_signed
Lsc_zero_even:
    mov     x17, #0
Lsc_zero_signed:
    cbnz    x5, Lsc_zero_negk
    fmov    d0, x17                     // +/-0.0, no flag
    br      x16
Lsc_zero_negk:
    // (+/-1.0) / 0.0 -> +/-inf with FE_DIVBYZERO.
    movz    x12, #0x3ff0, lsl #48
    orr     x12, x12, x17
    fmov    d0, x12
    movi    d1, #0
    fdiv    d0, d0, d1
    br      x16

Lsc_inf:
    and     x17, x12, #0x8000000000000000
    tbz     x4, #0, Lsc_inf_even
    b       Lsc_inf_signed
Lsc_inf_even:
    mov     x17, #0
Lsc_inf_signed:
    cbz     x5, Lsc_inf_posk
    fmov    d0, x17                     // +/-0.0, no flag
    br      x16
Lsc_inf_posk:
    movz    x12, #0x7ff0, lsl #48
    orr     x12, x12, x17
    fmov    d0, x12                     // +/-inf, no flag
    br      x16

Lsc_nan:
    fadd    d0, d0, d0                  // quiet sNaN + FE_INVALID, preserve qNaN
    br      x16

// ---------------------------------------------------------------------------
// Per-|k| safe magnitude bounds: (lo_bits, span_bits) for hi_exp = floor(800/|k|).
// Entry |k| is at offset |k| * 16.
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lbounds:
    .quad 0x0000000000000000, 0x0000000000000000  // |k|=0 (unused)
    .quad 0x0000000000000000, 0x0000000000000000  // |k|=1 (unused)
    .quad 0x26f0000000000000, 0x3200000000000000  // |k|=2:  hi_exp=400
    .quad 0x2f50000000000000, 0x2140000000000000  // |k|=3:  hi_exp=266
    .quad 0x3370000000000000, 0x1900000000000000  // |k|=4:  hi_exp=200
    .quad 0x35f0000000000000, 0x1400000000000000  // |k|=5:  hi_exp=160
    .quad 0x37a0000000000000, 0x10a0000000000000  // |k|=6:  hi_exp=133
    .quad 0x38d0000000000000, 0x0e40000000000000  // |k|=7:  hi_exp=114
    .quad 0x39b0000000000000, 0x0c80000000000000  // |k|=8:  hi_exp=100
    .quad 0x3a70000000000000, 0x0b00000000000000  // |k|=9:  hi_exp=88
    .quad 0x3af0000000000000, 0x0a00000000000000  // |k|=10: hi_exp=80
    .quad 0x3b70000000000000, 0x0900000000000000  // |k|=11: hi_exp=72
    .quad 0x3bd0000000000000, 0x0840000000000000  // |k|=12: hi_exp=66
    .quad 0x3c20000000000000, 0x07a0000000000000  // |k|=13: hi_exp=61
    .quad 0x3c60000000000000, 0x0720000000000000  // |k|=14: hi_exp=57
    .quad 0x3ca0000000000000, 0x06a0000000000000  // |k|=15: hi_exp=53
    .quad 0x3cd0000000000000, 0x0640000000000000  // |k|=16: hi_exp=50
