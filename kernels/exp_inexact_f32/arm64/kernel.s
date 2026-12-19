// void exp_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = exp(x[i]) within 1 ULP of exact
// (<= 3 ULP vs NumPy on x86-64).
//
// Clean-room IEEE-754 single-precision exp with no lookup table and no
// dependency on any C library.
//   Fast path (|x| <= 87.0f):
//     k_magic = fma(x, INV_LN2, MAGIC_BIAS)   (MAGIC_BIAS = 1.5*2^23 + 127)
//     k = k_magic - MAGIC_BIAS
//     scale = bits(k_magic) << 23             (exact 2^k)
//     r = (x - k*LN2_HI) - k*LN2_LO           (|r| <= ln(2)/2)
//     exp(r) = 1 + r + r^2 * (P_even(r^2) + r * P_odd(r^2))  (degree 6)
//     out = exp(r) * scale
//   Main loop processes 8 elements (two independent 4-lane NEON vectors) per
//   iteration, loading both vectors before storing so out may alias x safely.
//   Slow path handles NaN, ±inf, overflow (x > 0x42b17217), underflow
//   (x < -104.0f), and evaluates transition bands [-104, -87) and (87, 88.7228]
//   in float64 for exact subnormal/overflow rounding and IEEE flags.

.text
.globl _exp_inexact_f32
.p2align 2
_exp_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffff
    ldr     q9,  [x9, #16]              // FAST_MAX   = 87.0f (0x42ae0000)
    ldr     q10, [x9, #32]              // INV_LN2    = 0x3fb8aa3b
    ldr     q11, [x9, #48]              // MAGIC_BIAS = 0x4b40007f
    ldr     q12, [x9, #64]              // LN2_HI     = 0x3f317200
    ldr     q13, [x9, #80]              // LN2_LO     = 0x35bfbe8e
    fmov    v14.4s, #1.0                // 1.0f
    ldr     q15, [x9, #96]              // c2         = 0.5f

    // Load polynomial coefficients once into v24..v27 (only 4 extra regs!).
    ldr     q24, [x9, #112]             // c3
    ldr     q25, [x9, #128]             // c4
    ldr     q26, [x9, #144]             // c5
    ldr     q27, [x9, #160]             // c6

// ---------------------------------------------------------------------------
// Main loop: 8 elements (two 4-lane NEON vectors) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lvec8:
    cmp     x2, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // xA, xB

    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|
    cmhi    v4.4s, v2.4s, v9.4s         // |xA| > 87.0f (catches inf, NaN)
    cmhi    v5.4s, v3.4s, v9.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lvec8_slow

    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s        // k_magicA
    fmla    v3.4s, v1.4s, v10.4s        // k_magicB

    fsub    v4.4s, v2.4s, v11.4s        // kA
    fsub    v5.4s, v3.4s, v11.4s        // kB
    shl     v2.4s, v2.4s, #23           // scaleA = 2^kA
    shl     v3.4s, v3.4s, #23           // scaleB = 2^kB

    fmls    v0.4s, v4.4s, v12.4s        // xA - kA*LN2_HI
    fmls    v1.4s, v5.4s, v12.4s        // xB - kB*LN2_HI
    fmls    v0.4s, v4.4s, v13.4s        // rA
    fmls    v1.4s, v5.4s, v13.4s        // rB

    fmul    v4.4s, v0.4s, v0.4s         // r2A
    fmul    v5.4s, v1.4s, v1.4s         // r2B

    // 2-way Horner degree 6: even = c2 + r2*(c4 + r2*c6), odd = c3 + r2*c5
    mov     v6.16b, v25.16b             // c4
    mov     v7.16b, v25.16b
    mov     v16.16b, v24.16b            // c3
    mov     v17.16b, v24.16b
    fmla    v6.4s, v27.4s, v4.4s        // c4 + c6*r2A
    fmla    v7.4s, v27.4s, v5.4s        // c4 + c6*r2B
    fmla    v16.4s, v26.4s, v4.4s       // oA = c3 + c5*r2A
    fmla    v17.4s, v26.4s, v5.4s       // oB = c3 + c5*r2B

    mov     v18.16b, v15.16b            // c2
    mov     v19.16b, v15.16b
    fmla    v18.4s, v6.4s, v4.4s        // eA = c2 + r2A*(c4 + c6*r2A)
    fmla    v19.4s, v7.4s, v5.4s        // eB

    fmla    v18.4s, v16.4s, v0.4s       // pA = eA + rA*oA
    fmla    v19.4s, v17.4s, v1.4s       // pB = eB + rB*oB

    fmla    v0.4s, v4.4s, v18.4s        // rA + r2A*pA
    fmla    v1.4s, v5.4s, v19.4s        // rB + r2B*pB
    fadd    v0.4s, v0.4s, v14.4s        // 1 + rA + r2A*pA
    fadd    v1.4s, v1.4s, v14.4s        // 1 + rB + r2B*pB
    fmul    v0.4s, v0.4s, v2.4s         // outA
    fmul    v1.4s, v1.4s, v3.4s         // outB

    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

Lvec8_slow:
    mov     x11, #8
Lvec8_sl:
    ldr     s0, [x0], #4
    adr     x16, Lvec8_sr
    b       Lscalar
Lvec8_sr:
    str     s0, [x1], #4
    subs    x11, x11, #1
    b.ne    Lvec8_sl
    sub     x2, x2, #8
    b       Lvec8

// ---------------------------------------------------------------------------
// 4-element step.
// ---------------------------------------------------------------------------
Lvec4:
    cmp     x2, #4
    b.lo    Ltail_setup

    ldr     q0, [x0]
    and     v2.16b, v0.16b, v8.16b
    cmhi    v4.4s, v2.4s, v9.4s
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    mov     v2.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s
    fsub    v4.4s, v2.4s, v11.4s
    shl     v2.4s, v2.4s, #23
    fmls    v0.4s, v4.4s, v12.4s
    fmls    v0.4s, v4.4s, v13.4s
    fmul    v4.4s, v0.4s, v0.4s
    mov     v6.16b, v25.16b
    mov     v16.16b, v24.16b
    fmla    v6.4s, v27.4s, v4.4s
    fmla    v16.4s, v26.4s, v4.4s
    mov     v18.16b, v15.16b
    fmla    v18.4s, v6.4s, v4.4s
    fmla    v18.4s, v16.4s, v0.4s
    fmla    v0.4s, v4.4s, v18.4s
    fadd    v0.4s, v0.4s, v14.4s
    fmul    v0.4s, v0.4s, v2.4s
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #4

// ---------------------------------------------------------------------------
// Scalar tail: 0..7 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
    cbz     x2, Ldone
Ltail_loop:
    ldr     s0, [x0], #4
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: s0 = x -> s0 = exp(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15, v24..v27.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0
    and     w13, w12, #0x7fffffff
    movz    w14, #0x7f80, lsl #16
    cmp     w13, w14
    b.hs    Lsc_inf_nan
    movz    w14, #0x42ae, lsl #16       // 87.0f
    cmp     w13, w14
    b.hi    Lsc_edge

    // Fast scalar path (|x| <= 87.0f).
    fmadd   s1, s0, s10, s11
    fsub    s2, s1, s11
    fmov    w14, s1
    lsl     w14, w14, #23
    fmov    s1, w14                     // scale
    fmsub   s0, s2, s12, s0             // x - k*LN2_HI
    fmsub   s0, s2, s13, s0             // r
    fmul    s2, s0, s0                  // r2
    fmadd   s3, s27, s2, s25            // c4 + c6*r2
    fmadd   s4, s26, s2, s24            // o = c3 + c5*r2
    fmadd   s3, s3, s2, s15             // e = c2 + r2*(c4 + c6*r2)
    fmadd   s3, s4, s0, s3              // p = e + r*o
    fmadd   s0, s2, s3, s0              // r + r2*p
    fadd    s0, s0, s14                 // 1 + r + r2*p
    fmul    s0, s0, s1
    br      x16

Lsc_inf_nan:
    b.ne    Lsc_nan
    tbz     w12, #31, Lsc_ret           // +inf -> +inf
    fmov    s0, wzr                     // -inf -> +0.0f
Lsc_ret:
    br      x16
Lsc_nan:
    fadd    s0, s0, s0                  // quiet sNaN + FE_INVALID
    br      x16

Lsc_edge:
    // Positive x > 0x42b17217 overflows; negative x < -104.0f underflows.
    tbnz    w12, #31, Lsc_neg_edge
    movz    w14, #0x42b1, lsl #16
    movk    w14, #0x7217
    cmp     w13, w14
    b.hi    Lsc_overflow
    b       Lsc_f64_exp

Lsc_neg_edge:
    movz    w14, #0x42d0, lsl #16       // 104.0f
    cmp     w13, w14
    b.hi    Lsc_underflow
    b       Lsc_f64_exp

Lsc_overflow:
    ldr     s0, [x9, #176]              // FLT_MAX
    fmul    s0, s0, s0                  // +inf + FE_OVERFLOW
    br      x16

Lsc_underflow:
    ldr     s0, [x9, #180]              // FLT_MIN
    fmul    s0, s0, s0                  // +0.0f + FE_UNDERFLOW
    br      x16

// Transition bands [-104.0, -87.0) and (87.0, 88.72284]: compute in double
// with normal 2^k scaling and narrow to float32 for exact subnormal/overflow
// rounding and IEEE-754 flags.
Lsc_f64_exp:
    fcvt    d0, s0
    add     x10, x9, #192
    ldp     d1, d2, [x10, #0]           // INV_LN2_D, MAGIC_BIAS_D
    ldp     d3, d4, [x10, #16]          // LN2_HI_D, LN2_LO_D
    fmadd   d5, d0, d1, d2              // k_magic
    fsub    d6, d5, d2                  // k
    fmov    x14, d5
    lsl     x14, x14, #52
    fmov    d5, x14                     // scale = 2^k (always normal in double!)
    fmsub   d0, d6, d3, d0              // x - k*LN2_HI_D
    fmsub   d0, d6, d4, d0              // r
    ldp     d1, d2, [x10, #32]          // d_c8, d_c7
    ldp     d3, d4, [x10, #48]          // d_c6, d_c5
    fmadd   d1, d1, d0, d2
    fmadd   d1, d1, d0, d3
    fmadd   d1, d1, d0, d4
    ldp     d2, d3, [x10, #64]          // d_c4, d_c3
    fmadd   d1, d1, d0, d2
    fmadd   d1, d1, d0, d3
    ldr     d2, [x10, #80]              // d_c2 = 0.5
    fmadd   d1, d1, d0, d2
    fmul    d2, d0, d0
    fmov    d3, #1.0
    fmadd   d0, d1, d2, d0              // r + r^2*p
    fadd    d0, d0, d3                  // exp(r)
    fmul    d0, d0, d5                  // exp(x) in double
    fcvt    s0, d0                      // narrows to float32, exact flags
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff   // #0: ABS_MASK
    .long 0x42ae0000, 0x42ae0000, 0x42ae0000, 0x42ae0000   // #16: FAST_MAX (87.0f)
    .long 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b   // #32: INV_LN2
    .long 0x4b40007f, 0x4b40007f, 0x4b40007f, 0x4b40007f   // #48: MAGIC_BIAS (1.5*2^23+127)
    .long 0x3f317200, 0x3f317200, 0x3f317200, 0x3f317200   // #64: LN2_HI
    .long 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e   // #80: LN2_LO
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // #96: c2 = 0.5
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47   // #112: c3
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f   // #128: c4
    .long 0x3c091da6, 0x3c091da6, 0x3c091da6, 0x3c091da6   // #144: c5
    .long 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2   // #160: c6
    .long 0x7f7fffff                                       // #176: FLT_MAX
    .long 0x00800000                                       // #180: FLT_MIN
    .long 0, 0                                             // pad to #192
    // #192: double constants for transition-band exp
    .quad 0x3ff71547652b82fe                               // INV_LN2_D
    .quad 0x43380000000003ff                               // MAGIC_BIAS_D (1.5*2^52+1023)
    .quad 0x3fe62e42fefa39ef                               // LN2_HI_D
    .quad 0x3c7abc9e3b39803f                               // LN2_LO_D
    .quad 0x3efa01a01a01a01a                               // d_c8 = 1/8!
    .quad 0x3f2a01a01a01a01a                               // d_c7 = 1/7!
    .quad 0x3f56c16c16c16c17                               // d_c6 = 1/6!
    .quad 0x3f81111111111111                               // d_c5 = 1/5!
    .quad 0x3fa5555555555555                               // d_c4 = 1/4!
    .quad 0x3fc5555555555555                               // d_c3 = 1/3!
    .quad 0x3fe0000000000000                               // d_c2 = 1/2!
