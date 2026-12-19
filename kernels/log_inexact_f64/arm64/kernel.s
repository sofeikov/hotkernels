// void log_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = log(x[i]) within 1 ULP.
//
// Clean-room table-free IEEE-754 double-precision natural logarithm:
//   x = 2^k * m,  m in [sqrt(2)/2, sqrt(2)]
//   f = m - 1, s = m + 1, inv_s = 1 / s
//   u = f * inv_s, u_lo = fma(-u, s, f) * inv_s
//   log(m) = 2*u + (2*u_lo + 2*u*u^2 * P(u^2))   (degree-21 odd minimax)
//   log(x) = k*LN2_HI + (k*LN2_LO + log(m)) via FastTwoSum(k*LN2_HI, 2*u).
//
// Fast path checks (bits - DBL_MIN) < (inf - DBL_MIN) in integer registers.
// Out may alias x exactly.

.text
.globl _log_inexact_f64
.p2align 2
_log_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // MIN_NORMAL = 0x0010000000000000
    ldr     q9,  [x9, #16]              // RANGE_SPAN = 0x7fe0000000000000
    ldr     q10, [x9, #32]              // NORM_BIAS  = 0x00095f619980c433
    ldr     q11, [x9, #48]              // MANT_MASK  = 0x000fffffffffffff
    ldr     q12, [x9, #64]              // SQRT2_HALF = 0x3fe6a09e667f3bcd
    ldr     q13, [x9, #80]              // LN2_HI
    ldr     q14, [x9, #96]              // LN2_LO
    fmov    v15.2d, #1.0                // 1.0

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Normal positive check: (x - DBL_MIN) < (INF - DBL_MIN)
    sub     v2.2d, v0.2d, v8.2d
    sub     v3.2d, v1.2d, v8.2d
    cmhs    v4.2d, v2.2d, v9.2d
    cmhs    v5.2d, v3.2d, v9.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    // Normalize x = 2^k * m, m in [sqrt(2)/2, sqrt(2)].
    add     v2.2d, v0.2d, v10.2d        // biasedA
    add     v3.2d, v1.2d, v10.2d        // biasedB
    sshr    v4.2d, v2.2d, #52
    sshr    v5.2d, v3.2d, #52
    ldr     q16, [x9, #112]             // 1023 (int64)
    sub     v4.2d, v4.2d, v16.2d        // kA (int64)
    sub     v5.2d, v5.2d, v16.2d        // kB (int64)
    scvtf   v4.2d, v4.2d                // kA (double)
    scvtf   v5.2d, v5.2d                // kB (double)

    and     v2.16b, v2.16b, v11.16b
    and     v3.16b, v3.16b, v11.16b
    add     v2.2d, v2.2d, v12.2d        // mA
    add     v3.2d, v3.2d, v12.2d        // mB

    // f = m - 1.0 (exact), exact FastTwoSum(2.0, f) -> (s_hi, s_lo), inv_s = 1 / s_hi
    fmov    v26.2d, #2.0
    fsub    v0.2d, v2.2d, v15.2d        // fA
    fsub    v1.2d, v3.2d, v15.2d        // fB
    fadd    v2.2d, v26.2d, v0.2d        // s_hiA
    fadd    v3.2d, v26.2d, v1.2d        // s_hiB
    fsub    v18.2d, v26.2d, v2.2d
    fsub    v19.2d, v26.2d, v3.2d
    fadd    v18.2d, v18.2d, v0.2d       // s_loA
    fadd    v19.2d, v19.2d, v1.2d       // s_loB
    fdiv    v6.2d, v15.2d, v2.2d        // inv_sA
    fdiv    v7.2d, v15.2d, v3.2d        // inv_sB

    fmul    v16.2d, v0.2d, v6.2d        // uA
    fmul    v17.2d, v1.2d, v7.2d        // uB
    fmls    v0.2d, v16.2d, v2.2d        // fA - uA*s_hiA
    fmls    v1.2d, v17.2d, v3.2d        // fB - uB*s_hiB
    fmls    v0.2d, v16.2d, v18.2d       // - uA*s_loA
    fmls    v1.2d, v17.2d, v19.2d       // - uB*s_loB
    fmul    v0.2d, v0.2d, v6.2d         // u_loA
    fmul    v1.2d, v1.2d, v7.2d         // u_loB

    // t = u^2, t2 = t^2
    fmul    v2.2d, v16.2d, v16.2d       // tA
    fmul    v3.2d, v17.2d, v17.2d       // tB
    fmul    v6.2d, v2.2d, v2.2d         // t2A
    fmul    v7.2d, v3.2d, v3.2d         // t2B

    // 2-way Horner for P(t) = c0 + t*(c1 + t*(c2 + ... + t^9*c9))
    ldr     q20, [x9, #256]             // c8
    ldr     q22, [x9, #272]             // c9
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b

    ldr     q18, [x9, #224]             // c6
    ldr     q19, [x9, #240]             // c7
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d

    ldr     q20, [x9, #192]             // c4
    ldr     q22, [x9, #208]             // c5
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d

    ldr     q18, [x9, #160]             // c2
    ldr     q19, [x9, #176]             // c3
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d

    ldr     q20, [x9, #128]             // c0
    ldr     q22, [x9, #144]             // c1
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d

    fmla    v20.2d, v22.2d, v2.2d       // pA = peA + tA*poA
    fmla    v21.2d, v23.2d, v3.2d       // pB

    // w = 2*u, w_lo = 2*u_lo, poly = w*t*p + w_lo
    fadd    v16.2d, v16.2d, v16.2d      // wA = 2*uA
    fadd    v17.2d, v17.2d, v17.2d      // wB = 2*uB
    fadd    v0.2d, v0.2d, v0.2d         // w_loA
    fadd    v1.2d, v1.2d, v1.2d         // w_loB
    fmul    v2.2d, v16.2d, v2.2d        // wA * tA
    fmul    v3.2d, v17.2d, v3.2d        // wB * tB
    fmla    v0.2d, v2.2d, v20.2d        // polyA
    fmla    v1.2d, v3.2d, v21.2d        // polyB

    // Reconstruct: hi = k*LN2_HI, lo_k = k*LN2_LO
    // FastTwoSum(hi, w) -> (sh, sl), result = sh + (sl + (lo_k + poly))
    fmul    v2.2d, v4.2d, v13.2d        // hiA
    fmul    v3.2d, v5.2d, v13.2d        // hiB
    fmul    v4.2d, v4.2d, v14.2d        // lo_kA
    fmul    v5.2d, v5.2d, v14.2d        // lo_kB
    fadd    v6.2d, v2.2d, v16.2d        // shA
    fadd    v7.2d, v3.2d, v17.2d        // shB
    fsub    v2.2d, v2.2d, v6.2d         // hiA - shA
    fsub    v3.2d, v3.2d, v7.2d         // hiB - shB
    fadd    v2.2d, v2.2d, v16.2d        // slA
    fadd    v3.2d, v3.2d, v17.2d        // slB
    fadd    v0.2d, v0.2d, v4.2d         // polyA + lo_kA
    fadd    v1.2d, v1.2d, v5.2d         // polyB + lo_kB
    fadd    v0.2d, v2.2d, v0.2d         // slA + (polyA + lo_kA)
    fadd    v1.2d, v3.2d, v1.2d         // slB + (polyB + lo_kB)
    fadd    v0.2d, v6.2d, v0.2d         // outA
    fadd    v1.2d, v7.2d, v1.2d         // outB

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

Lpair:
    cmp     x2, #2
    b.lo    Ltail

    ldr     q0, [x0]
    sub     v2.2d, v0.2d, v8.2d
    cmhs    v4.2d, v2.2d, v9.2d
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail

    add     v2.2d, v0.2d, v10.2d
    sshr    v4.2d, v2.2d, #52
    ldr     q16, [x9, #112]
    sub     v4.2d, v4.2d, v16.2d
    scvtf   v4.2d, v4.2d
    and     v2.16b, v2.16b, v11.16b
    add     v2.2d, v2.2d, v12.2d

    fmov    v26.2d, #2.0
    fsub    v0.2d, v2.2d, v15.2d
    fadd    v2.2d, v26.2d, v0.2d
    fsub    v18.2d, v26.2d, v2.2d
    fadd    v18.2d, v18.2d, v0.2d
    fdiv    v6.2d, v15.2d, v2.2d
    fmul    v16.2d, v0.2d, v6.2d
    fmls    v0.2d, v16.2d, v2.2d
    fmls    v0.2d, v16.2d, v18.2d
    fmul    v0.2d, v0.2d, v6.2d
    fmul    v2.2d, v16.2d, v16.2d
    fmul    v6.2d, v2.2d, v2.2d

    ldr     q20, [x9, #256]
    ldr     q22, [x9, #272]
    ldr     q18, [x9, #224]
    ldr     q19, [x9, #240]
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v19.2d, v22.2d, v6.2d
    ldr     q20, [x9, #192]
    ldr     q22, [x9, #208]
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v22.2d, v19.2d, v6.2d
    ldr     q18, [x9, #160]
    ldr     q19, [x9, #176]
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v19.2d, v22.2d, v6.2d
    ldr     q20, [x9, #128]
    ldr     q22, [x9, #144]
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v20.2d, v22.2d, v2.2d

    fadd    v16.2d, v16.2d, v16.2d
    fadd    v0.2d, v0.2d, v0.2d
    fmul    v2.2d, v16.2d, v2.2d
    fmla    v0.2d, v2.2d, v20.2d

    fmul    v2.2d, v4.2d, v13.2d
    fmul    v4.2d, v4.2d, v14.2d
    fadd    v6.2d, v2.2d, v16.2d
    fsub    v2.2d, v2.2d, v6.2d
    fadd    v2.2d, v2.2d, v16.2d
    fadd    v0.2d, v0.2d, v4.2d
    fadd    v0.2d, v2.2d, v0.2d
    fadd    v0.2d, v6.2d, v0.2d

    str     q0, [x1], #16
    add     x0, x0, #16
    sub     x2, x2, #2

Ltail:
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

// Scalar fallback: d0 = x, returns in d0, jumps to x16.
Lscalar:
    fmov    x10, d0
    mov     x12, #0
    // NaN
    and     x13, x10, #0x7fffffffffffffff
    mov     x14, #0x7ff0000000000000
    cmp     x13, x14
    b.hi    Ls_nan
    // +-0.0 -> -1.0 / 0.0 (-inf + FE_DIVBYZERO)
    cbz     x13, Ls_zero
    // x < 0 (incl -inf) -> 0.0 / 0.0 (qNaN + FE_INVALID)
    tbnz    x10, #63, Ls_neg
    // +inf -> +inf
    cmp     x10, x14
    b.eq    Ls_ret
    // Subnormal positive: scale by 2^54, k_off = -54
    mov     x14, #0x0010000000000000
    cmp     x10, x14
    b.hs    Ls_norm
    ldr     d1, [x9, #288]              // 2^54
    fmul    d0, d0, d1
    fmov    x10, d0
    mov     x12, #-54

Ls_norm:
    ldr     x14, [x9, #32]              // NORM_BIAS
    add     x10, x10, x14
    asr     x13, x10, #52
    sub     x13, x13, #1023
    add     x13, x13, x12               // k
    scvtf   d4, x13
    ldr     x14, [x9, #48]              // MANT_MASK
    and     x10, x10, x14
    ldr     x14, [x9, #64]              // SQRT2_HALF
    add     x10, x10, x14
    fmov    d2, x10                     // m

    fmov    d7, #1.0
    fmov    d5, #2.0
    fsub    d0, d2, d7                  // f
    fadd    d2, d5, d0                  // s_hi
    fsub    d3, d5, d2
    fadd    d3, d3, d0                  // s_lo
    fdiv    d6, d7, d2                  // inv_s
    fmul    d16, d0, d6                 // u
    fmsub   d0, d16, d2, d0             // f - u*s_hi
    fmsub   d0, d16, d3, d0             // - u*s_lo
    fmul    d0, d0, d6                  // u_lo
    fmul    d2, d16, d16                // t
    fmul    d6, d2, d2                  // t2

    ldr     d20, [x9, #256]
    ldr     d22, [x9, #272]
    ldr     d18, [x9, #224]
    ldr     d19, [x9, #240]
    fmadd   d18, d20, d6, d18
    fmadd   d19, d22, d6, d19
    ldr     d20, [x9, #192]
    ldr     d22, [x9, #208]
    fmadd   d20, d18, d6, d20
    fmadd   d22, d19, d6, d22
    ldr     d18, [x9, #160]
    ldr     d19, [x9, #176]
    fmadd   d18, d20, d6, d18
    fmadd   d19, d22, d6, d19
    ldr     d20, [x9, #128]
    ldr     d22, [x9, #144]
    fmadd   d20, d18, d6, d20
    fmadd   d22, d19, d6, d22
    fmadd   d20, d22, d2, d20

    fadd    d16, d16, d16               // w
    fadd    d0, d0, d0                  // w_lo
    fmul    d2, d16, d2
    fmadd   d0, d2, d20, d0             // poly

    ldr     d1, [x9, #80]               // LN2_HI
    ldr     d3, [x9, #96]               // LN2_LO
    fmul    d2, d4, d1
    fmul    d4, d4, d3
    fadd    d6, d2, d16
    fsub    d2, d2, d6
    fadd    d2, d2, d16
    fadd    d0, d0, d4
    fadd    d0, d2, d0
    fadd    d0, d6, d0
    br      x16

Ls_zero:
    fmov    d0, #-1.0
    fmov    d1, #0.0
    fdiv    d0, d0, d1
    br      x16

Ls_neg:
    fmov    d0, #0.0
    fdiv    d0, d0, d0
    br      x16

Ls_nan:
    fadd    d0, d0, d0
Ls_ret:
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad 0x0010000000000000, 0x0010000000000000  // 0:   MIN_NORMAL
    .quad 0x7fe0000000000000, 0x7fe0000000000000  // 16:  RANGE_SPAN
    .quad 0x00095f619980c433, 0x00095f619980c433  // 32:  NORM_BIAS
    .quad 0x000fffffffffffff, 0x000fffffffffffff  // 48:  MANT_MASK
    .quad 0x3fe6a09e667f3bcd, 0x3fe6a09e667f3bcd  // 64:  SQRT2_HALF
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef  // 80:  LN2_HI
    .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f  // 96:  LN2_LO
    .quad 1023, 1023                              // 112: EXPONENT_BIAS
    .quad 0x3fd5555555555555, 0x3fd5555555555555  // 128: c0
    .quad 0x3fc999999999999a, 0x3fc999999999999a  // 144: c1
    .quad 0x3fc2492492492485, 0x3fc2492492492485  // 160: c2
    .quad 0x3fbc71c71c71f27e, 0x3fbc71c71c71f27e  // 176: c3
    .quad 0x3fb745d17437c77f, 0x3fb745d17437c77f  // 192: c4
    .quad 0x3fb3b13b261b979b, 0x3fb3b13b261b979b  // 208: c5
    .quad 0x3fb1110b8aadee51, 0x3fb1110b8aadee51  // 224: c6
    .quad 0x3fae202a01d15e37, 0x3fae202a01d15e37  // 240: c7
    .quad 0x3faab832a95c2cbb, 0x3faab832a95c2cbb  // 256: c8
    .quad 0x3fabee05de7df1f6, 0x3fabee05de7df1f6  // 272: c9
    .quad 0x4350000000000000                      // 288: 2^54
