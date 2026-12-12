// void sin_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = sin(x[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision sine with no dependency on any C
// library.
//   - Fast path (|x| == 0 or 2^-200 <= |x| < 2^20): 3-FMA Cody-Waite
//     reduction mod pi/2 with 2-FMA residual rl, then branchless unified
//     single degree-7 (in r^2) 2-way Horner polynomial selecting either the
//     cosine (c4..c18) or sine (s3..s17) coefficients per lane by (q & 1),
//     followed by compensated final term and quadrant sign XOR (with -0.0
//     sign preservation folded into the sign mask).
//     Processes 4 elements (two 2-lane NEON vectors) per iteration.
//   - Slow path: exact 192-bit Payne-Hanek range reduction for |x| >= 2^20
//     (up to DBL_MAX), exact x with FE_UNDERFLOW for nonzero subnormals,
//     exact x with no flags for tiny normals and +/-0.0, NaN + FE_INVALID
//     for +/-inf, and quieted NaN for NaN.

.text
.globl _sin_inexact_f64
.p2align 2
_sin_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // SIGN_BIT = 0x8000000000000000
    ldr     q9,  [x9, #16]              // LO_BOUND = 0x3370000000000000 (2^-200)
    ldr     q10, [x9, #32]              // SPAN     = 0x0dc0000000000000 (2^20 - 2^-200)
    ldr     q11, [x9, #48]              // INV_PI2  = 2/pi
    ldr     q12, [x9, #64]              // MAGIC    = 1.5 * 2^52
    ldr     q13, [x9, #80]              // PI2_1
    ldr     q14, [x9, #96]              // PI2_2
    ldr     q15, [x9, #112]             // PI2_3

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    bic     v2.16b, v0.16b, v8.16b      // axA
    bic     v3.16b, v1.16b, v8.16b      // axB
    sub     v4.2d, v2.2d, v9.2d
    sub     v5.2d, v3.2d, v9.2d
    cmhs    v4.2d, v4.2d, v10.2d
    cmhs    v5.2d, v5.2d, v10.2d
    cmgt    v2.2d, v2.2d, #0            // nzA
    cmgt    v3.2d, v3.2d, #0            // nzB
    and     v4.16b, v4.16b, v2.16b
    and     v5.16b, v5.16b, v3.16b
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    // zero_sign = (ax == 0) ? x : 0, preserves sin(-0.0) == -0.0 via neg_mask.
    bic     v16.16b, v0.16b, v2.16b
    bic     v17.16b, v1.16b, v3.16b

    // k_magic = fma(x, 2/pi, MAGIC); k = k_magic - MAGIC; q = k_magic & 3.
    mov     v2.16b, v12.16b
    mov     v3.16b, v12.16b
    fmla    v2.2d, v0.2d, v11.2d
    fmla    v3.2d, v1.2d, v11.2d
    fsub    v4.2d, v2.2d, v12.2d        // kA
    fsub    v5.2d, v3.2d, v12.2d        // kB

    // Quadrant masks for sin:
    //   pick_cos = (q & 1) ? all1 : 0 in v6, v7
    //   neg_mask = ((q & 2) << 62) | zero_sign in v2, v3
    shl     v6.2d, v2.2d, #63
    shl     v7.2d, v3.2d, #63
    sshr    v6.2d, v6.2d, #63           // pick_cosA
    sshr    v7.2d, v7.2d, #63           // pick_cosB
    shl     v2.2d, v2.2d, #62
    shl     v3.2d, v3.2d, #62
    and     v2.16b, v2.16b, v8.16b
    and     v3.16b, v3.16b, v8.16b
    orr     v2.16b, v2.16b, v16.16b     // neg_maskA
    orr     v3.16b, v3.16b, v17.16b     // neg_maskB

    // 3-term Cody-Waite with Knuth TwoSum into (r=v16/v17, rl=v0/v1).
    fmls    v0.2d, v4.2d, v13.2d
    fmls    v1.2d, v5.2d, v13.2d
    fneg    v16.2d, v4.2d
    fneg    v17.2d, v5.2d
    fmul    v18.2d, v16.2d, v14.2d
    fmul    v19.2d, v17.2d, v14.2d
    fadd    v20.2d, v0.2d, v18.2d
    fadd    v21.2d, v1.2d, v19.2d
    fsub    v22.2d, v20.2d, v0.2d
    fsub    v23.2d, v21.2d, v1.2d
    fsub    v24.2d, v20.2d, v22.2d
    fsub    v25.2d, v21.2d, v23.2d
    fsub    v0.2d,  v0.2d,  v24.2d
    fsub    v1.2d,  v1.2d,  v25.2d
    fsub    v18.2d, v18.2d, v22.2d
    fsub    v19.2d, v19.2d, v23.2d
    fadd    v0.2d,  v0.2d,  v18.2d
    fadd    v1.2d,  v1.2d,  v19.2d
    fmls    v0.2d,  v4.2d,  v15.2d
    fmls    v1.2d,  v5.2d,  v15.2d
    fadd    v16.2d, v20.2d, v0.2d
    fadd    v17.2d, v21.2d, v1.2d
    fsub    v20.2d, v20.2d, v16.2d
    fsub    v21.2d, v21.2d, v17.2d
    fadd    v0.2d,  v20.2d, v0.2d
    fadd    v1.2d,  v21.2d, v1.2d

    fmul    v4.2d,  v16.2d, v16.2d      // rrA
    fmul    v5.2d,  v17.2d, v17.2d      // rrB
    fmul    v18.2d, v4.2d,  v4.2d       // r4A
    fmul    v19.2d, v5.2d,  v5.2d       // r4B
    fmul    v20.2d, v16.2d, v4.2d       // r3A
    fmul    v21.2d, v17.2d, v5.2d       // r3B

    // Unified single degree-7 2-way Horner in r4, selecting c_i when pick_cos else s_i.
    ldr     q24, [x9, #240]             // s15
    ldr     q25, [x9, #368]             // c16
    mov     v22.16b, v6.16b
    mov     v23.16b, v7.16b
    bsl     v22.16b, v25.16b, v24.16b   // p6A
    bsl     v23.16b, v25.16b, v24.16b   // p6B
    ldr     q24, [x9, #256]             // s17
    ldr     q25, [x9, #384]             // c18
    mov     v28.16b, v6.16b
    mov     v29.16b, v7.16b
    bsl     v28.16b, v25.16b, v24.16b   // p7A
    bsl     v29.16b, v25.16b, v24.16b   // p7B

    ldr     q24, [x9, #208]             // s11
    ldr     q25, [x9, #336]             // c12
    mov     v26.16b, v6.16b
    mov     v27.16b, v7.16b
    bsl     v26.16b, v25.16b, v24.16b
    bsl     v27.16b, v25.16b, v24.16b
    fmla    v26.2d, v22.2d, v18.2d
    fmla    v27.2d, v23.2d, v19.2d
    ldr     q24, [x9, #224]             // s13
    ldr     q25, [x9, #352]             // c14
    mov     v30.16b, v6.16b
    mov     v31.16b, v7.16b
    bsl     v30.16b, v25.16b, v24.16b
    bsl     v31.16b, v25.16b, v24.16b
    fmla    v30.2d, v28.2d, v18.2d
    fmla    v31.2d, v29.2d, v19.2d

    ldr     q24, [x9, #176]             // s7
    ldr     q25, [x9, #304]             // c8
    mov     v22.16b, v6.16b
    mov     v23.16b, v7.16b
    bsl     v22.16b, v25.16b, v24.16b
    bsl     v23.16b, v25.16b, v24.16b
    fmla    v22.2d, v26.2d, v18.2d
    fmla    v23.2d, v27.2d, v19.2d
    ldr     q24, [x9, #192]             // s9
    ldr     q25, [x9, #320]             // c10
    mov     v28.16b, v6.16b
    mov     v29.16b, v7.16b
    bsl     v28.16b, v25.16b, v24.16b
    bsl     v29.16b, v25.16b, v24.16b
    fmla    v28.2d, v30.2d, v18.2d
    fmla    v29.2d, v31.2d, v19.2d

    ldr     q24, [x9, #144]             // s3
    ldr     q25, [x9, #272]             // c4
    mov     v26.16b, v6.16b
    mov     v27.16b, v7.16b
    bsl     v26.16b, v25.16b, v24.16b
    bsl     v27.16b, v25.16b, v24.16b
    fmla    v26.2d, v22.2d, v18.2d
    fmla    v27.2d, v23.2d, v19.2d
    ldr     q24, [x9, #160]             // s5
    ldr     q25, [x9, #288]             // c6
    mov     v30.16b, v6.16b
    mov     v31.16b, v7.16b
    bsl     v30.16b, v25.16b, v24.16b
    bsl     v31.16b, v25.16b, v24.16b
    fmla    v30.2d, v28.2d, v18.2d
    fmla    v31.2d, v29.2d, v19.2d

    fmla    v26.2d, v30.2d, v4.2d       // pA
    fmla    v27.2d, v31.2d, v5.2d       // pB

    // Cosine base & correction.
    fmov    v24.2d, #-0.5
    fmov    v25.2d, #1.0
    fmul    v4.2d,  v4.2d,  v24.2d      // hA
    fmul    v5.2d,  v5.2d,  v24.2d      // hB
    fadd    v28.2d, v25.2d, v4.2d       // tA
    fadd    v29.2d, v25.2d, v5.2d       // tB
    fsub    v30.2d, v25.2d, v28.2d
    fsub    v31.2d, v25.2d, v29.2d
    fadd    v30.2d, v30.2d, v4.2d
    fadd    v31.2d, v31.2d, v5.2d
    fmls    v30.2d, v16.2d, v0.2d       // c_corrA
    fmls    v31.2d, v17.2d, v1.2d       // c_corrB

    // Blend (base, mult, corr) by pick_cos (v6, v7):
    //   base = pick_cos ? t : r
    //   mult = pick_cos ? r4 : r3
    //   corr = pick_cos ? c_corr : rl
    mov     v22.16b, v6.16b
    mov     v23.16b, v7.16b
    bsl     v22.16b, v28.16b, v16.16b   // baseA
    bsl     v23.16b, v29.16b, v17.16b   // baseB
    mov     v24.16b, v6.16b
    mov     v25.16b, v7.16b
    bsl     v24.16b, v18.16b, v20.16b   // multA
    bsl     v25.16b, v19.16b, v21.16b   // multB
    bsl     v6.16b,  v30.16b, v0.16b    // corrA
    bsl     v7.16b,  v31.16b, v1.16b    // corrB

    fmla    v6.2d,  v24.2d, v26.2d
    fmla    v7.2d,  v25.2d, v27.2d
    fadd    v0.2d,  v22.2d, v6.2d
    fadd    v1.2d,  v23.2d, v7.2d
    eor     v0.16b, v0.16b, v2.16b
    eor     v1.16b, v1.16b, v3.16b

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
    bic     v2.16b, v0.16b, v8.16b
    sub     v4.2d, v2.2d, v9.2d
    cmhs    v4.2d, v4.2d, v10.2d
    cmgt    v2.2d, v2.2d, #0
    and     v4.16b, v4.16b, v2.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    bic     v16.16b, v0.16b, v2.16b     // zero_sign

    mov     v2.16b, v12.16b
    fmla    v2.2d, v0.2d, v11.2d
    fsub    v4.2d, v2.2d, v12.2d

    shl     v6.2d, v2.2d, #63
    sshr    v6.2d, v6.2d, #63
    shl     v2.2d, v2.2d, #62
    and     v2.16b, v2.16b, v8.16b
    orr     v2.16b, v2.16b, v16.16b

    fmls    v0.2d, v4.2d, v13.2d
    fneg    v16.2d, v4.2d
    fmul    v18.2d, v16.2d, v14.2d
    fadd    v20.2d, v0.2d, v18.2d
    fsub    v22.2d, v20.2d, v0.2d
    fsub    v24.2d, v20.2d, v22.2d
    fsub    v0.2d,  v0.2d,  v24.2d
    fsub    v18.2d, v18.2d, v22.2d
    fadd    v0.2d,  v0.2d,  v18.2d
    fmls    v0.2d,  v4.2d,  v15.2d
    fadd    v16.2d, v20.2d, v0.2d
    fsub    v20.2d, v20.2d, v16.2d
    fadd    v0.2d,  v20.2d, v0.2d

    fmul    v4.2d,  v16.2d, v16.2d
    fmul    v18.2d, v4.2d,  v4.2d
    fmul    v20.2d, v16.2d, v4.2d

    ldr     q24, [x9, #240]
    ldr     q25, [x9, #368]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v25.16b, v24.16b
    ldr     q24, [x9, #256]
    ldr     q25, [x9, #384]
    mov     v28.16b, v6.16b
    bsl     v28.16b, v25.16b, v24.16b

    ldr     q24, [x9, #208]
    ldr     q25, [x9, #336]
    mov     v26.16b, v6.16b
    bsl     v26.16b, v25.16b, v24.16b
    fmla    v26.2d, v22.2d, v18.2d
    ldr     q24, [x9, #224]
    ldr     q25, [x9, #352]
    mov     v30.16b, v6.16b
    bsl     v30.16b, v25.16b, v24.16b
    fmla    v30.2d, v28.2d, v18.2d

    ldr     q24, [x9, #176]
    ldr     q25, [x9, #304]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v25.16b, v24.16b
    fmla    v22.2d, v26.2d, v18.2d
    ldr     q24, [x9, #192]
    ldr     q25, [x9, #320]
    mov     v28.16b, v6.16b
    bsl     v28.16b, v25.16b, v24.16b
    fmla    v28.2d, v30.2d, v18.2d

    ldr     q24, [x9, #144]
    ldr     q25, [x9, #272]
    mov     v26.16b, v6.16b
    bsl     v26.16b, v25.16b, v24.16b
    fmla    v26.2d, v22.2d, v18.2d
    ldr     q24, [x9, #160]
    ldr     q25, [x9, #288]
    mov     v30.16b, v6.16b
    bsl     v30.16b, v25.16b, v24.16b
    fmla    v30.2d, v28.2d, v18.2d
    fmla    v26.2d, v30.2d, v4.2d

    fmov    v24.2d, #-0.5
    fmov    v25.2d, #1.0
    fmul    v4.2d,  v4.2d,  v24.2d
    fadd    v28.2d, v25.2d, v4.2d
    fsub    v30.2d, v25.2d, v28.2d
    fadd    v30.2d, v30.2d, v4.2d
    fmls    v30.2d, v16.2d, v0.2d

    mov     v22.16b, v6.16b
    bsl     v22.16b, v28.16b, v16.16b
    mov     v24.16b, v6.16b
    bsl     v24.16b, v18.16b, v20.16b
    bsl     v6.16b,  v30.16b, v0.16b
    fmla    v6.2d,  v24.2d, v26.2d
    fadd    v0.2d,  v22.2d, v6.2d
    eor     v0.16b, v0.16b, v2.16b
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
// Scalar fallback: d0 = x -> d0 = sin(x), returns via x16.
// Preserves x0..x2, x9, x11, d8..d15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    cbz     x13, Lsc_ret
    movz    x14, #0x0010, lsl #48
    cmp     x13, x14
    b.lo    Lsc_subnormal
    movz    x14, #0x3370, lsl #48
    cmp     x13, x14
    b.lo    Lsc_ret
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hs    Lsc_inf_nan
    movz    x14, #0x4130, lsl #48
    cmp     x13, x14
    b.hs    Lsc_ph

    fmadd   d1, d0, d11, d12
    fsub    d2, d1, d12
    fmov    x14, d1
    and     x14, x14, #3
    fmsub   d3, d2, d13, d0
    fneg    d4, d2
    fmul    d4, d4, d14
    fadd    d5, d3, d4
    fsub    d6, d5, d3
    fsub    d7, d5, d6
    fsub    d3, d3, d7
    fsub    d4, d4, d6
    fadd    d3, d3, d4
    fmsub   d3, d2, d15, d3
    fadd    d0, d5, d3
    fsub    d5, d5, d0
    fadd    d1, d5, d3
    b       Lsc_eval

Lsc_subnormal:
    fmul    d1, d0, d0
    br      x16

Lsc_inf_nan:
    b.eq    Lsc_inf
    fadd    d0, d0, d0
    br      x16
Lsc_inf:
    fsub    d0, d0, d0
    br      x16

Lsc_ph:
    lsr     x10, x13, #52
    sub     x10, x10, #1013
    and     x15, x13, #0x000fffffffffffff
    orr     x15, x15, #0x0010000000000000

    lsr     x17, x10, #6
    and     x10, x10, #63
    adrp    x3, Ltwo_over_pi@PAGE
    add     x3, x3, Ltwo_over_pi@PAGEOFF
    add     x3, x3, x17, lsl #3
    ldp     x4, x5, [x3]
    ldp     x6, x7, [x3, #16]
    cbz     x10, Lph_aligned
    mov     x17, #64
    sub     x17, x17, x10
    lsl     x4, x4, x10
    lsr     x3, x5, x17
    orr     x4, x4, x3
    lsl     x5, x5, x10
    lsr     x3, x6, x17
    orr     x5, x5, x3
    lsl     x6, x6, x10
    lsr     x3, x7, x17
    orr     x6, x6, x3
Lph_aligned:
    umulh   x3, x15, x6
    mul     x7, x15, x5
    umulh   x6, x15, x5
    adds    x7, x7, x3
    adc     x6, x6, xzr
    mul     x4, x15, x4
    add     x4, x4, x6

    lsr     x14, x4, #62
    and     x4, x4, #0x3fffffffffffffff
    mov     x5, x7
    mov     x17, #0
    tst     x4, #0x2000000000000000
    b.eq    Lph_norm
    add     x14, x14, #1
    and     x14, x14, #3
    mov     x17, #1
    subs    x5, xzr, x5
    sbc     x4, xzr, x4
    and     x4, x4, #0x3fffffffffffffff

Lph_norm:
    cbz     x4, Lph_f0_zero
    clz     x10, x4
    mov     x3, #64
    sub     x3, x3, x10
    lsl     x6, x4, x10
    lsr     x7, x5, x3
    orr     x6, x6, x7
    lsl     x7, x5, x10
    mov     x3, #1024
    sub     x3, x3, x10
    mov     x15, #918
    sub     x15, x15, x10
    b       Lph_to_fp

Lph_f0_zero:
    cbz     x5, Lph_zero
    clz     x10, x5
    lsl     x6, x5, x10
    mov     x7, #0
    mov     x3, #962
    sub     x3, x3, x10
    mov     x15, #856
    sub     x15, x15, x10

Lph_to_fp:
    lsr     x4, x6, #11
    and     x4, x4, #0x000fffffffffffff
    orr     x4, x4, x3, lsl #52
    lsl     x6, x6, #53
    orr     x6, x6, x7, lsr #11
    lsr     x6, x6, #11
    ucvtf   d1, x6
    lsl     x15, x15, #52
    fmov    d2, x15
    fmul    d1, d1, d2
    fmov    d0, x4
    b       Lph_sign

Lph_zero:
    fmov    d0, xzr
    fmov    d1, xzr

Lph_sign:
    lsr     x3, x12, #63
    eor     x17, x17, x3
    cbz     x17, Lph_no_fneg
    fneg    d0, d0
    fneg    d1, d1
Lph_no_fneg:
    cbz     x3, Lph_mul_pi2
    neg     x14, x14
    and     x14, x14, #3

Lph_mul_pi2:
    ldr     d2, [x9, #400]
    ldr     d3, [x9, #408]
    fmul    d4, d0, d2
    fneg    d5, d4
    fmadd   d5, d0, d2, d5
    fmul    d6, d1, d2
    fmadd   d6, d0, d3, d6
    fadd    d5, d5, d6
    fadd    d0, d4, d5
    fsub    d4, d4, d0
    fadd    d1, d4, d5

Lsc_eval:
    fmul    d2, d0, d0
    fneg    d3, d2
    fmadd   d3, d0, d0, d3
    fadd    d4, d0, d0
    fmadd   d3, d4, d1, d3
    fadd    d4, d2, d3

    tst     x14, #1
    b.ne    Lsc_eval_cos

    ldr     d5, [x9, #256]
    ldr     d6, [x9, #240]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #224]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #208]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #192]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #176]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #160]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #144]
    fmadd   d5, d5, d4, d6

    fmul    d4, d0, d2
    fneg    d7, d4
    fmadd   d7, d0, d2, d7
    fmadd   d7, d0, d3, d7
    fmadd   d7, d1, d2, d7
    fmul    d7, d7, d6
    fmadd   d7, d4, d5, d7
    fadd    d1, d1, d7
    fadd    d0, d0, d1
    b       Lsc_qsign

Lsc_eval_cos:
    ldr     d5, [x9, #384]
    ldr     d6, [x9, #368]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #352]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #336]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #320]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #304]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #288]
    fmadd   d5, d5, d4, d6
    ldr     d6, [x9, #272]
    fmadd   d5, d5, d4, d6

    fmov    d6, #-0.5
    fmov    d7, #1.0
    fmul    d2, d2, d6
    fmul    d3, d3, d6
    fadd    d0, d7, d2
    fsub    d1, d7, d0
    fadd    d1, d1, d2
    fadd    d1, d1, d3
    fmul    d4, d4, d4
    fmadd   d1, d4, d5, d1
    fadd    d0, d0, d1

Lsc_qsign:
    tst     x14, #2
    b.eq    Lsc_ret
    fneg    d0, d0
Lsc_ret:
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants (16-byte aligned pairs) and 2/pi Payne-Hanek table.
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x8000000000000000, 0x8000000000000000  //   0: SIGN_BIT
    .quad   0x3370000000000000, 0x3370000000000000  //  16: LO_BOUND (2^-200)
    .quad   0x0dc0000000000000, 0x0dc0000000000000  //  32: SPAN (2^20 - 2^-200)
    .quad   0x3fe45f306dc9c883, 0x3fe45f306dc9c883  //  48: INV_PI2 (2/pi)
    .quad   0x4338000000000000, 0x4338000000000000  //  64: MAGIC (1.5*2^52)
    .quad   0x3ff921fb54400000, 0x3ff921fb54400000  //  80: PI2_1
    .quad   0x3dd0b4611a600000, 0x3dd0b4611a600000  //  96: PI2_2
    .quad   0x3ba3198a2e037073, 0x3ba3198a2e037073  // 112: PI2_3
    .quad   1, 1                                    // 128: (unused padding)
    .quad   0xbfc5555555555555, 0xbfc5555555555555  // 144: s3
    .quad   0x3f81111111111111, 0x3f81111111111111  // 160: s5
    .quad   0xbf2a01a01a01a01a, 0xbf2a01a01a01a01a  // 176: s7
    .quad   0x3ec71de3a556c734, 0x3ec71de3a556c734  // 192: s9
    .quad   0xbe5ae64567f544e4, 0xbe5ae64567f544e4  // 208: s11
    .quad   0x3de6124613a86d09, 0x3de6124613a86d09  // 224: s13
    .quad   0xbd6ae7f3e733b81f, 0xbd6ae7f3e733b81f  // 240: s15
    .quad   0x3ce952c77030ad4a, 0x3ce952c77030ad4a  // 256: s17
    .quad   0x3fa5555555555555, 0x3fa5555555555555  // 272: c4
    .quad   0xbf56c16c16c16c17, 0xbf56c16c16c16c17  // 288: c6
    .quad   0x3efa01a01a01a01a, 0x3efa01a01a01a01a  // 304: c8
    .quad   0xbe927e4fb7789f5c, 0xbe927e4fb7789f5c  // 320: c10
    .quad   0x3e21eed8eff8d898, 0x3e21eed8eff8d898  // 336: c12
    .quad   0xbda93974a8c07c9d, 0xbda93974a8c07c9d  // 352: c14
    .quad   0x3d2ae7f3e733b81f, 0x3d2ae7f3e733b81f  // 368: c16
    .quad   0xbca6827863b97d97, 0xbca6827863b97d97  // 384: c18
    .quad   0x3ff921fb54442d18                      // 400: PI2_HI
    .quad   0x3c91a62633145c07                      // 408: PI2_LO

.p2align 3
Ltwo_over_pi:
    .quad   0x0000000000000000
    .quad   0xa2f9836e4e441529, 0xfc2757d1f534ddc0, 0xdb6295993c439041
    .quad   0xfe5163abdebbc561, 0xb7246e3a424dd2e0, 0x06492eea09d1921c
    .quad   0xfe1deb1cb129a73e, 0xe88235f52ebb4484, 0xe99c7026b45f7e41
    .quad   0x3991d639835339f4, 0x9c845f8bbdf9283b, 0x1ff897ffde05980f
    .quad   0xef2f118b5a0a6d1f, 0x6d367ecf27cb09b7, 0x4f463f669e5fea2d
    .quad   0x7527bac7ebe5f17b, 0x3d0739f78a5292ea, 0x6bfb5fb11f8d5d08
    .quad   0x56033046fc7b6bab, 0xf0cfbc209af4361d
