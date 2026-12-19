// void log_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = log(x[i]) within 1 ULP of exact
// (<= 4 ULP vs NumPy on x86-64).
//
// Clean-room IEEE-754 single-precision natural logarithm with no lookup table,
// no division, and no dependency on any C library.
//   Fast path (positive normals 0x00800000 <= bits < 0x7f800000):
//     tmp = bits - OFF           (OFF = 0x3f3504f3, sqrt(2)/2)
//     e = (int32_t)tmp >> 23     (signed unbiased exponent)
//     m = (tmp & 0x007fffff) + OFF   (in [sqrt(2)/2, sqrt(2)))
//     f = m - 1.0f               (exact by Sterbenz lemma)
//     log(1+f) = f + f^2 * (P_even(f^2) + f * P_odd(f^2))  (degree 10)
//     out = fma(e, LN2_HI, fma(e, LN2_LO, log(1+f)))
//   Slow path handles positive subnormals (scale by 2^24, e -= 24, no flags),
//   ±0.0 (-inf + FE_DIVBYZERO), +inf (+inf), x < 0 (qNaN + FE_INVALID), and
//   NaN (quieted + FE_INVALID on sNaN).

.text
.globl _log_inexact_f32
.p2align 2
_log_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // MIN_NORM  = 0x00800000
    ldr     q9,  [x9, #16]              // NORM_SPAN = 0x7f000000 (0x7f800000 - 0x00800000)
    ldr     q10, [x9, #32]              // OFF       = 0x3f3504f3
    ldr     q11, [x9, #48]              // MANT_MASK = 0x007fffff
    fmov    v12.4s, #1.0                // 1.0f
    ldr     q13, [x9, #64]              // LN2_HI    = 0x3f317200
    ldr     q14, [x9, #80]              // LN2_LO    = 0x35bfbe8e
    ldr     q15, [x9, #96]              // c2

    // Keep all remaining polynomial coeffs in v23..v30 (zero loads inside loop!).
    ldr     q23, [x9, #112]             // c3
    ldr     q24, [x9, #128]             // c4
    ldr     q25, [x9, #144]             // c5
    ldr     q26, [x9, #160]             // c6
    ldr     q27, [x9, #176]             // c7
    ldr     q28, [x9, #192]             // c8
    ldr     q29, [x9, #208]             // c9
    ldr     q30, [x9, #224]             // c10

// ---------------------------------------------------------------------------
// Main loop: 8 elements (two 4-lane NEON vectors) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lvec8:
    cmp     x2, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // xA, xB

    // Unsigned range check: (bits - 0x00800000) < 0x7f000000 iff positive normal.
    sub     v2.4s, v0.4s, v8.4s
    sub     v3.4s, v1.4s, v8.4s
    cmhs    v4.4s, v2.4s, v9.4s
    cmhs    v5.4s, v3.4s, v9.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lvec8_slow

    // Center significand around sqrt(2)/2.
    sub     v2.4s, v0.4s, v10.4s        // tmpA
    sub     v3.4s, v1.4s, v10.4s        // tmpB
    sshr    v4.4s, v2.4s, #23           // eiA
    sshr    v5.4s, v3.4s, #23           // eiB
    scvtf   v4.4s, v4.4s                // eA
    scvtf   v5.4s, v5.4s                // eB
    and     v2.16b, v2.16b, v11.16b
    and     v3.16b, v3.16b, v11.16b
    add     v2.4s, v2.4s, v10.4s        // mA
    add     v3.4s, v3.4s, v10.4s        // mB
    fsub    v0.4s, v2.4s, v12.4s        // fA = mA - 1.0f (exact)
    fsub    v1.4s, v3.4s, v12.4s        // fB = mB - 1.0f (exact)

    fmul    v2.4s, v0.4s, v0.4s         // f2A
    fmul    v3.4s, v1.4s, v1.4s         // f2B

    // 2-way Horner in f^2:
    //   even = c2 + f2*(c4 + f2*(c6 + f2*(c8 + f2*c10)))
    //   odd  = c3 + f2*(c5 + f2*(c7 + f2*c9))
    mov     v6.16b, v28.16b             // c8
    mov     v7.16b, v28.16b
    mov     v16.16b, v27.16b            // c7
    mov     v17.16b, v27.16b
    fmla    v6.4s, v30.4s, v2.4s        // c8 + c10*f2A
    fmla    v7.4s, v30.4s, v3.4s        // c8 + c10*f2B
    fmla    v16.4s, v29.4s, v2.4s       // c7 + c9*f2A
    fmla    v17.4s, v29.4s, v3.4s       // c7 + c9*f2B

    mov     v18.16b, v26.16b            // c6
    mov     v19.16b, v26.16b
    mov     v20.16b, v25.16b            // c5
    mov     v21.16b, v25.16b
    fmla    v18.4s, v6.4s, v2.4s        // c6 + ...
    fmla    v19.4s, v7.4s, v3.4s
    fmla    v20.4s, v16.4s, v2.4s       // c5 + ...
    fmla    v21.4s, v17.4s, v3.4s

    mov     v6.16b, v24.16b             // c4
    mov     v7.16b, v24.16b
    mov     v16.16b, v23.16b            // c3
    mov     v17.16b, v23.16b
    fmla    v6.4s, v18.4s, v2.4s        // c4 + ...
    fmla    v7.4s, v19.4s, v3.4s
    fmla    v16.4s, v20.4s, v2.4s       // oA = c3 + ...
    fmla    v17.4s, v21.4s, v3.4s       // oB = c3 + ...

    mov     v18.16b, v15.16b            // c2
    mov     v19.16b, v15.16b
    fmla    v18.4s, v6.4s, v2.4s        // eA = c2 + ...
    fmla    v19.4s, v7.4s, v3.4s        // eB = c2 + ...

    fmla    v18.4s, v16.4s, v0.4s       // pA = eA + fA*oA
    fmla    v19.4s, v17.4s, v1.4s       // pB = eB + fB*oB

    fmla    v0.4s, v2.4s, v18.4s        // fA + f2A*pA
    fmla    v1.4s, v3.4s, v19.4s        // fB + f2B*pB
    fmla    v0.4s, v4.4s, v14.4s        // + eA*LN2_LO
    fmla    v1.4s, v5.4s, v14.4s        // + eB*LN2_LO
    fmla    v0.4s, v4.4s, v13.4s        // + eA*LN2_HI
    fmla    v1.4s, v5.4s, v13.4s        // + eB*LN2_HI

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
    sub     v2.4s, v0.4s, v8.4s
    cmhs    v4.4s, v2.4s, v9.4s
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    sub     v2.4s, v0.4s, v10.4s
    sshr    v4.4s, v2.4s, #23
    scvtf   v4.4s, v4.4s
    and     v2.16b, v2.16b, v11.16b
    add     v2.4s, v2.4s, v10.4s
    fsub    v0.4s, v2.4s, v12.4s
    fmul    v2.4s, v0.4s, v0.4s
    mov     v6.16b, v28.16b
    mov     v16.16b, v27.16b
    fmla    v6.4s, v30.4s, v2.4s
    fmla    v16.4s, v29.4s, v2.4s
    mov     v18.16b, v26.16b
    mov     v20.16b, v25.16b
    fmla    v18.4s, v6.4s, v2.4s
    fmla    v20.4s, v16.4s, v2.4s
    mov     v6.16b, v24.16b
    mov     v16.16b, v23.16b
    fmla    v6.4s, v18.4s, v2.4s
    fmla    v16.4s, v20.4s, v2.4s
    mov     v18.16b, v15.16b
    fmla    v18.4s, v6.4s, v2.4s
    fmla    v18.4s, v16.4s, v0.4s
    fmla    v0.4s, v2.4s, v18.4s
    fmla    v0.4s, v4.4s, v14.4s
    fmla    v0.4s, v4.4s, v13.4s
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
// Scalar fallback: s0 = x -> s0 = log(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15, v23..v30.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0
    movz    w13, #0x7f80, lsl #16
    and     w14, w12, #0x7fffffff
    cbz     w14, Lsc_zero               // ±0.0 -> -inf + FE_DIVBYZERO
    cmp     w14, w13
    b.hi    Lsc_nan                     // NaN -> x + x
    tbnz    w12, #31, Lsc_neg           // x < 0 (incl. -inf) -> qNaN + FE_INVALID
    cmp     w12, w13
    b.eq    Lsc_ret                     // +inf -> +inf

    // Positive finite: check if subnormal (bits < 0x00800000).
    mov     w15, #0
    movz    w14, #0x0080, lsl #16
    cmp     w12, w14
    b.hs    Lsc_norm
    movz    w14, #0x4b80, lsl #16       // 2^24
    fmov    s1, w14
    fmul    s0, s0, s1
    fmov    w12, s0
    mov     w15, #-24

Lsc_norm:
    fmov    w13, s10                    // OFF = 0x3f3504f3
    sub     w12, w12, w13
    asr     w14, w12, #23
    add     w14, w14, w15               // e
    scvtf   s4, w14
    and     w12, w12, #0x007fffff
    add     w12, w12, w13
    fmov    s0, w12
    fsub    s0, s0, s12                 // f = m - 1.0f
    fmul    s2, s0, s0                  // f2
    fmadd   s6, s30, s2, s28
    fmadd   s7, s29, s2, s27
    fmadd   s6, s6, s2, s26
    fmadd   s7, s7, s2, s25
    fmadd   s6, s6, s2, s24
    fmadd   s7, s7, s2, s23
    fmadd   s6, s6, s2, s15
    fmadd   s6, s7, s0, s6
    fmadd   s0, s2, s6, s0
    fmadd   s0, s4, s14, s0             // + e*LN2_LO
    fmadd   s0, s4, s13, s0             // + e*LN2_HI
Lsc_ret:
    br      x16

Lsc_zero:
    fmov    s0, #-1.0
    fmov    s1, wzr
    fdiv    s0, s0, s1                  // -inf + FE_DIVBYZERO
    br      x16

Lsc_neg:
    fmov    s0, wzr
    fdiv    s0, s0, s0                  // qNaN + FE_INVALID
    br      x16

Lsc_nan:
    fadd    s0, s0, s0                  // quiet sNaN + FE_INVALID
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x00800000, 0x00800000, 0x00800000, 0x00800000   // #0: MIN_NORM
    .long 0x7f000000, 0x7f000000, 0x7f000000, 0x7f000000   // #16: NORM_SPAN
    .long 0x3f3504f3, 0x3f3504f3, 0x3f3504f3, 0x3f3504f3   // #32: OFF (sqrt(2)/2)
    .long 0x007fffff, 0x007fffff, 0x007fffff, 0x007fffff   // #48: MANT_MASK
    .long 0x3f317200, 0x3f317200, 0x3f317200, 0x3f317200   // #64: LN2_HI
    .long 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e   // #80: LN2_LO
    .long 0xbefffffc, 0xbefffffc, 0xbefffffc, 0xbefffffc   // #96: c2
    .long 0x3eaaaaa8, 0x3eaaaaa8, 0x3eaaaaa8, 0x3eaaaaa8   // #112: c3
    .long 0xbe800214, 0xbe800214, 0xbe800214, 0xbe800214   // #128: c4
    .long 0x3e4cd23c, 0x3e4cd23c, 0x3e4cd23c, 0x3e4cd23c   // #144: c5
    .long 0xbe2a13d7, 0xbe2a13d7, 0xbe2a13d7, 0xbe2a13d7   // #160: c6
    .long 0x3e113415, 0x3e113415, 0x3e113415, 0x3e113415   // #176: c7
    .long 0xbe0795d0, 0xbe0795d0, 0xbe0795d0, 0xbe0795d0   // #192: c8
    .long 0x3e043eb5, 0x3e043eb5, 0x3e043eb5, 0x3e043eb5   // #208: c9
    .long 0xbd9c7423, 0xbd9c7423, 0xbd9c7423, 0xbd9c7423   // #224: c10
