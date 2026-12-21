// void expit_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = 1 / (1 + exp(-x[i])) within 3 ULP of scipy.special.expit.
//
// Clean-room IEEE-754 single-precision logistic sigmoid with no lookup table and
// no dependency on any C library or scipy.
//   Fast path (|x| <= 87.0f):
//     z = -x, Cody-Waite + degree-6 minimax exp(z), then 1.0f / (1.0f + e).
//   Slow path (|x| > 87.0f or NaN):
//     NaN: bits | 0x00400000 (integer quiet, zero flags)
//     x > 87.0f (incl +inf): 1.0f
//     x <= -88.7228394f (incl -inf): +0.0f
//     (-88.7228394f, -87.0f): promotes to float64, computes exp(x), narrows to float32.
//
// Main loop processes 8 elements (two 4-lane NEON vectors), loading both before
// storing so out may alias x safely.

.text
.globl _expit_inexact_f32
.p2align 2
_expit_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffff
    ldr     q9,  [x9, #16]              // FAST_MAX   = 87.0f (0x42ae0000)
    ldr     q10, [x9, #32]              // INV_LN2
    ldr     q11, [x9, #48]              // MAGIC_BIAS = 0x4b40007f
    ldr     q12, [x9, #64]              // LN2_HI
    ldr     q13, [x9, #80]              // LN2_LO
    fmov    v14.4s, #1.0                // 1.0f
    ldr     q15, [x9, #96]              // c2 = 0.5f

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

    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    cmhi    v4.4s, v2.4s, v9.4s
    cmhi    v5.4s, v3.4s, v9.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lvec8_slow

    fneg    v0.4s, v0.4s                // zA = -xA
    fneg    v1.4s, v1.4s                // zB = -xB

    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s
    fmla    v3.4s, v1.4s, v10.4s

    fsub    v4.4s, v2.4s, v11.4s        // kA
    fsub    v5.4s, v3.4s, v11.4s        // kB
    shl     v2.4s, v2.4s, #23           // scaleA
    shl     v3.4s, v3.4s, #23           // scaleB

    fmls    v0.4s, v4.4s, v12.4s
    fmls    v1.4s, v5.4s, v12.4s
    fmls    v0.4s, v4.4s, v13.4s        // rA
    fmls    v1.4s, v5.4s, v13.4s        // rB

    fmul    v4.4s, v0.4s, v0.4s         // r2A
    fmul    v5.4s, v1.4s, v1.4s         // r2B

    mov     v6.16b, v25.16b             // c4
    mov     v7.16b, v25.16b
    mov     v16.16b, v24.16b            // c3
    mov     v17.16b, v24.16b
    fmla    v6.4s, v27.4s, v4.4s
    fmla    v7.4s, v27.4s, v5.4s
    fmla    v16.4s, v26.4s, v4.4s
    fmla    v17.4s, v26.4s, v5.4s

    mov     v18.16b, v15.16b            // c2
    mov     v19.16b, v15.16b
    fmla    v18.4s, v6.4s, v4.4s
    fmla    v19.4s, v7.4s, v5.4s

    fmla    v18.4s, v16.4s, v0.4s
    fmla    v19.4s, v17.4s, v1.4s

    fmla    v0.4s, v4.4s, v18.4s
    fmla    v1.4s, v5.4s, v19.4s
    fadd    v0.4s, v0.4s, v14.4s
    fadd    v1.4s, v1.4s, v14.4s
    fmul    v0.4s, v0.4s, v2.4s         // exp(-xA)
    fmul    v1.4s, v1.4s, v3.4s         // exp(-xB)
    fadd    v0.4s, v0.4s, v14.4s
    fadd    v1.4s, v1.4s, v14.4s
    fdiv    v0.4s, v14.4s, v0.4s
    fdiv    v1.4s, v14.4s, v1.4s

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

    fneg    v0.4s, v0.4s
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
    fadd    v0.4s, v0.4s, v14.4s
    fdiv    v0.4s, v14.4s, v0.4s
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
// Scalar fallback: s0 = x -> s0 = expit(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15, v24..v27.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0
    and     w13, w12, #0x7fffffff
    movz    w14, #0x7f80, lsl #16
    cmp     w13, w14
    b.hi    Lsc_nan
    b.eq    Lsc_inf

    movz    w14, #0x42ae, lsl #16       // 87.0f
    cmp     w13, w14
    b.hi    Lsc_edge

    fneg    s0, s0
    fmadd   s1, s0, s10, s11
    fsub    s2, s1, s11
    fmov    w14, s1
    lsl     w14, w14, #23
    fmov    s1, w14
    fmsub   s0, s2, s12, s0
    fmsub   s0, s2, s13, s0
    fmul    s2, s0, s0
    fmadd   s3, s27, s2, s25
    fmadd   s4, s26, s2, s24
    fmadd   s3, s3, s2, s15
    fmadd   s3, s4, s0, s3
    fmadd   s0, s2, s3, s0
    fadd    s0, s0, s14
    fmul    s0, s0, s1
    fadd    s0, s0, s14
    fdiv    s0, s14, s0
    br      x16

Lsc_inf:
    tbnz    w12, #31, Lsc_zero
Lsc_one:
    fmov    s0, #1.0
    br      x16
Lsc_zero:
    fmov    s0, wzr
    br      x16
Lsc_nan:
    orr     w12, w12, #0x00400000
    fmov    s0, w12
    br      x16

Lsc_edge:
    tbz     w12, #31, Lsc_one
    movz    w14, #0x42b1, lsl #16
    movk    w14, #0x7218                // | -88.7228394f |
    cmp     w13, w14
    b.hs    Lsc_zero

    // (-88.7228394f, -87.0f): expit(x) == exp(x) in float64 narrowed to float32.
    fcvt    d0, s0
    add     x10, x9, #176
    ldp     d1, d2, [x10, #0]           // INV_LN2_D, MAGIC_BIAS_D
    ldp     d3, d4, [x10, #16]          // LN2_HI_D, LN2_LO_D
    fmadd   d5, d0, d1, d2
    fsub    d6, d5, d2
    fmov    x14, d5
    lsl     x14, x14, #52
    fmov    d5, x14                     // scale = 2^k (always normal in double)
    fmsub   d0, d6, d3, d0
    fmsub   d0, d6, d4, d0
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
    fmadd   d0, d1, d2, d0
    fadd    d0, d0, d3
    fmul    d0, d0, d5
    fcvt    s0, d0
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff   //   0: ABS_MASK
    .long 0x42ae0000, 0x42ae0000, 0x42ae0000, 0x42ae0000   //  16: FAST_MAX (87.0f)
    .long 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b   //  32: INV_LN2
    .long 0x4b40007f, 0x4b40007f, 0x4b40007f, 0x4b40007f   //  48: MAGIC_BIAS
    .long 0x3f317200, 0x3f317200, 0x3f317200, 0x3f317200   //  64: LN2_HI
    .long 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e   //  80: LN2_LO
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   //  96: c2 = 0.5
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47   // 112: c3
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f   // 128: c4
    .long 0x3c091da6, 0x3c091da6, 0x3c091da6, 0x3c091da6   // 144: c5
    .long 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2   // 160: c6
    // 176: double constants for (-88.7228394f, -87.0f) transition band
    .quad 0x3ff71547652b82fe                               // INV_LN2_D
    .quad 0x43380000000003ff                               // MAGIC_BIAS_D
    .quad 0x3fe62e42fefa39ef                               // LN2_HI_D
    .quad 0x3c7abc9e3b39803f                               // LN2_LO_D
    .quad 0x3efa01a01a01a01a                               // d_c8
    .quad 0x3f2a01a01a01a01a                               // d_c7
    .quad 0x3f56c16c16c16c17                               // d_c6
    .quad 0x3f81111111111111                               // d_c5
    .quad 0x3fa5555555555555                               // d_c4
    .quad 0x3fc5555555555555                               // d_c3
    .quad 0x3fe0000000000000                               // d_c2
