// void erf_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = erf(x[i]) within 2 ULP of scipy.special.erf.
//
// Clean-room IEEE-754 single-precision error function with pre-FP integer masking
// (zero flags on sNaN):
//   - is_nan: |x| > 0x7f800000 -> bits | 0x00400000
//   - tiny:   |x| < 2^-12 -> x * C0_HI (preserves +-0.0)
//   - sat:    |x| >= 3.9192059f -> +-1.0f (incl +-inf)
//   - small:  2^-12 <= |x| < 1.0f -> sign * fma(a, C0_HI, fma(a*t, P5(t), a*C0_LO))
//   - tail:   1.0f <= |x| < 3.9192059f -> sign * (1 - exp(-a^2) * P3(a)/Q4(a))
//             with exact TwoProd(a, a) and Cody-Waite degree-6 exp.
//
// Main loop processes 8 elements (two 4-lane NEON vectors), loading both before
// storing so out may alias x safely.

.text
.globl _erf_inexact_f32
.p2align 2
_erf_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK = 0x7fffffff
    ldr     q9,  [x9, #16]              // TINY_B   = 2^-12
    ldr     q10, [x9, #32]              // SAT_B    = 3.9192059f
    ldr     q11, [x9, #48]              // INF_BITS = 0x7f800000
    fmov    v12.4s, #1.0                // SW_B = 1.0f AND constant 1.0f
    ldr     q13, [x9, #64]              // C0_HI
    ldr     q14, [x9, #80]              // C0_LO

.p2align 4
Lvec8:
    cmp     x2, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // orig xA, xB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|

    cmhi    v4.4s, v2.4s, v11.4s        // is_nanA
    cmhi    v5.4s, v3.4s, v11.4s        // is_nanB
    cmhi    v6.4s, v9.4s, v2.4s         // tinyA
    cmhi    v7.4s, v9.4s, v3.4s         // tinyB
    orr     v16.16b, v4.16b, v6.16b
    orr     v17.16b, v5.16b, v7.16b
    cmhs    v18.4s, v2.4s, v10.4s       // satA
    cmhs    v19.4s, v3.4s, v10.4s       // satB
    orr     v20.16b, v16.16b, v18.16b
    orr     v21.16b, v17.16b, v19.16b
    orr     v22.16b, v20.16b, v21.16b
    umaxp   v22.4s, v22.4s, v22.4s
    fmov    x10, d22
    cbnz    x10, Lvec8_both

    cmhs    v4.4s, v2.4s, v12.4s        // is_tailA
    cmhs    v5.4s, v3.4s, v12.4s        // is_tailB
    orr     v6.16b, v4.16b, v5.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbz     x10, Lvec8_small

    and     v6.16b, v4.16b, v5.16b
    mvn     v6.16b, v6.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbnz    x10, Lvec8_both_clean

Lvec8_tail:
    bic     v16.16b, v0.16b, v8.16b
    bic     v17.16b, v1.16b, v8.16b

    // erfcx(a) = P3(a) / Q4(a)
    ldr     q22, [x9, #240]             // p3
    ldr     q23, [x9, #320]             // q4
    ldr     q18, [x9, #224]             // p2
    ldr     q19, [x9, #304]             // q3
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v2.4s
    fmla    v20.4s, v22.4s, v3.4s
    fmla    v19.4s, v23.4s, v2.4s
    fmla    v21.4s, v23.4s, v3.4s
    ldr     q22, [x9, #208]             // p1
    ldr     q23, [x9, #288]             // q2
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.4s, v18.4s, v2.4s
    fmla    v24.4s, v20.4s, v3.4s
    fmla    v23.4s, v19.4s, v2.4s
    fmla    v25.4s, v21.4s, v3.4s
    ldr     q18, [x9, #192]             // p0
    ldr     q19, [x9, #272]             // q1
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v2.4s       // P(aA)
    fmla    v20.4s, v24.4s, v3.4s       // P(aB)
    fmla    v19.4s, v23.4s, v2.4s
    fmla    v21.4s, v25.4s, v3.4s
    mov     v22.16b, v12.16b            // q0 = 1.0f
    mov     v24.16b, v12.16b
    fmla    v22.4s, v19.4s, v2.4s       // Q(aA)
    fmla    v24.4s, v21.4s, v3.4s       // Q(aB)
    fdiv    v26.4s, v18.4s, v22.4s      // erfcx(aA)
    fdiv    v27.4s, v20.4s, v24.4s      // erfcx(aB)

    // TwoProd(a, a)
    fmul    v4.4s, v2.4s, v2.4s
    fmul    v5.4s, v3.4s, v3.4s
    fneg    v6.4s, v4.4s
    fneg    v7.4s, v5.4s
    fmla    v6.4s, v2.4s, v2.4s         // s_loA
    fmla    v7.4s, v3.4s, v3.4s         // s_loB
    fneg    v0.4s, v4.4s                // zA
    fneg    v1.4s, v5.4s                // zB

    ldr     q18, [x9, #336]             // INV_LN2
    ldr     q19, [x9, #352]             // MAGIC_BIAS
    ldr     q20, [x9, #368]             // LN2_HI
    ldr     q21, [x9, #384]             // LN2_LO
    mov     v2.16b, v19.16b
    mov     v3.16b, v19.16b
    fmla    v2.4s, v0.4s, v18.4s
    fmla    v3.4s, v1.4s, v18.4s
    fsub    v4.4s, v2.4s, v19.4s
    fsub    v5.4s, v3.4s, v19.4s
    shl     v2.4s, v2.4s, #23
    shl     v3.4s, v3.4s, #23
    fmls    v0.4s, v4.4s, v20.4s
    fmls    v1.4s, v5.4s, v20.4s
    fmls    v0.4s, v4.4s, v21.4s
    fmls    v1.4s, v5.4s, v21.4s
    fsub    v0.4s, v0.4s, v6.4s         // rA
    fsub    v1.4s, v1.4s, v7.4s         // rB
    fmul    v4.4s, v0.4s, v0.4s         // r2A
    fmul    v5.4s, v1.4s, v1.4s         // r2B

    // deg-6 exp(r): e2..e6 at #400..#464
    ldr     q22, [x9, #464]             // e6
    ldr     q23, [x9, #448]             // e5
    ldr     q18, [x9, #432]             // e4
    ldr     q19, [x9, #416]             // e3
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v4.4s
    fmla    v20.4s, v22.4s, v5.4s
    fmla    v19.4s, v23.4s, v4.4s
    fmla    v21.4s, v23.4s, v5.4s
    fmov    v22.4s, #0.5
    mov     v24.16b, v22.16b
    fmla    v22.4s, v18.4s, v4.4s
    fmla    v24.4s, v20.4s, v5.4s
    fmla    v22.4s, v19.4s, v0.4s
    fmla    v24.4s, v21.4s, v1.4s
    fmla    v0.4s, v4.4s, v22.4s
    fmla    v1.4s, v5.4s, v24.4s
    fadd    v0.4s, v0.4s, v12.4s
    fadd    v1.4s, v1.4s, v12.4s
    fmul    v0.4s, v0.4s, v2.4s         // exp(-aA^2)
    fmul    v1.4s, v1.4s, v3.4s         // exp(-aB^2)
    mov     v2.16b, v12.16b
    mov     v3.16b, v12.16b
    fmls    v2.4s, v0.4s, v26.4s
    fmls    v3.4s, v1.4s, v27.4s
    orr     v2.16b, v2.16b, v16.16b
    orr     v3.16b, v3.16b, v17.16b
    stp     q2, q3, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

Lvec8_small:
    bic     v16.16b, v0.16b, v8.16b
    bic     v17.16b, v1.16b, v8.16b
    fmul    v4.4s, v2.4s, v2.4s
    fmul    v5.4s, v3.4s, v3.4s
    ldr     q22, [x9, #176]             // s5
    ldr     q23, [x9, #160]             // s4
    mov     v24.16b, v23.16b
    mov     v25.16b, v23.16b
    fmla    v24.4s, v22.4s, v4.4s
    fmla    v25.4s, v22.4s, v5.4s
    ldr     q22, [x9, #144]             // s3
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.4s, v24.4s, v4.4s
    fmla    v19.4s, v25.4s, v5.4s
    ldr     q22, [x9, #128]             // s2
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.4s, v18.4s, v4.4s
    fmla    v25.4s, v19.4s, v5.4s
    ldr     q22, [x9, #112]             // s1
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.4s, v24.4s, v4.4s
    fmla    v19.4s, v25.4s, v5.4s
    ldr     q22, [x9, #96]              // s0
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.4s, v18.4s, v4.4s
    fmla    v25.4s, v19.4s, v5.4s
    fmul    v4.4s, v2.4s, v4.4s
    fmul    v5.4s, v3.4s, v5.4s
    fmul    v18.4s, v2.4s, v14.4s
    fmul    v19.4s, v3.4s, v14.4s
    fmla    v18.4s, v4.4s, v24.4s
    fmla    v19.4s, v5.4s, v25.4s
    fmla    v18.4s, v2.4s, v13.4s
    fmla    v19.4s, v3.4s, v13.4s
    orr     v18.16b, v18.16b, v16.16b
    orr     v19.16b, v19.16b, v17.16b
    stp     q18, q19, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

Lvec8_both:
    bic     v2.16b, v2.16b, v20.16b
    bic     v3.16b, v3.16b, v21.16b
Lvec8_both_clean:
    // small -> v16, v17
    fmul    v4.4s, v2.4s, v2.4s
    fmul    v5.4s, v3.4s, v3.4s
    ldr     q22, [x9, #176]
    ldr     q23, [x9, #160]
    mov     v24.16b, v23.16b
    mov     v25.16b, v23.16b
    fmla    v24.4s, v22.4s, v4.4s
    fmla    v25.4s, v22.4s, v5.4s
    ldr     q22, [x9, #144]
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.4s, v24.4s, v4.4s
    fmla    v19.4s, v25.4s, v5.4s
    ldr     q22, [x9, #128]
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.4s, v18.4s, v4.4s
    fmla    v25.4s, v19.4s, v5.4s
    ldr     q22, [x9, #112]
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.4s, v24.4s, v4.4s
    fmla    v19.4s, v25.4s, v5.4s
    ldr     q22, [x9, #96]
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.4s, v18.4s, v4.4s
    fmla    v25.4s, v19.4s, v5.4s
    fmul    v4.4s, v2.4s, v4.4s
    fmul    v5.4s, v3.4s, v5.4s
    fmul    v16.4s, v2.4s, v14.4s
    fmul    v17.4s, v3.4s, v14.4s
    fmla    v16.4s, v4.4s, v24.4s
    fmla    v17.4s, v5.4s, v25.4s
    fmla    v16.4s, v2.4s, v13.4s
    fmla    v17.4s, v3.4s, v13.4s

    // tail -> v26, v27
    ldr     q22, [x9, #240]
    ldr     q23, [x9, #320]
    ldr     q18, [x9, #224]
    ldr     q19, [x9, #304]
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v2.4s
    fmla    v20.4s, v22.4s, v3.4s
    fmla    v19.4s, v23.4s, v2.4s
    fmla    v21.4s, v23.4s, v3.4s
    ldr     q22, [x9, #208]
    ldr     q23, [x9, #288]
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.4s, v18.4s, v2.4s
    fmla    v24.4s, v20.4s, v3.4s
    fmla    v23.4s, v19.4s, v2.4s
    fmla    v25.4s, v21.4s, v3.4s
    ldr     q18, [x9, #192]
    ldr     q19, [x9, #272]
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v2.4s
    fmla    v20.4s, v24.4s, v3.4s
    fmla    v19.4s, v23.4s, v2.4s
    fmla    v21.4s, v25.4s, v3.4s
    mov     v22.16b, v12.16b
    mov     v24.16b, v12.16b
    fmla    v22.4s, v19.4s, v2.4s
    fmla    v24.4s, v21.4s, v3.4s
    fdiv    v26.4s, v18.4s, v22.4s
    fdiv    v27.4s, v20.4s, v24.4s

    fmul    v4.4s, v2.4s, v2.4s
    fmul    v5.4s, v3.4s, v3.4s
    fneg    v6.4s, v4.4s
    fneg    v7.4s, v5.4s
    fmla    v6.4s, v2.4s, v2.4s
    fmla    v7.4s, v3.4s, v3.4s
    fneg    v2.4s, v4.4s
    fneg    v3.4s, v5.4s

    ldr     q18, [x9, #336]
    ldr     q19, [x9, #352]
    ldr     q20, [x9, #368]
    ldr     q21, [x9, #384]
    mov     v4.16b, v19.16b
    mov     v5.16b, v19.16b
    fmla    v4.4s, v2.4s, v18.4s
    fmla    v5.4s, v3.4s, v18.4s
    fsub    v18.4s, v4.4s, v19.4s
    fsub    v19.4s, v5.4s, v19.4s
    shl     v4.4s, v4.4s, #23
    shl     v5.4s, v5.4s, #23
    fmls    v2.4s, v18.4s, v20.4s
    fmls    v3.4s, v19.4s, v20.4s
    fmls    v2.4s, v18.4s, v21.4s
    fmls    v3.4s, v19.4s, v21.4s
    fsub    v2.4s, v2.4s, v6.4s
    fsub    v3.4s, v3.4s, v7.4s
    fmul    v6.4s, v2.4s, v2.4s
    fmul    v7.4s, v3.4s, v3.4s

    ldr     q22, [x9, #464]
    ldr     q23, [x9, #448]
    ldr     q18, [x9, #432]
    ldr     q19, [x9, #416]
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.4s, v22.4s, v6.4s
    fmla    v20.4s, v22.4s, v7.4s
    fmla    v19.4s, v23.4s, v6.4s
    fmla    v21.4s, v23.4s, v7.4s
    fmov    v22.4s, #0.5
    mov     v24.16b, v22.16b
    fmla    v22.4s, v18.4s, v6.4s
    fmla    v24.4s, v20.4s, v7.4s
    fmla    v22.4s, v19.4s, v2.4s
    fmla    v24.4s, v21.4s, v3.4s
    fmla    v2.4s, v6.4s, v22.4s
    fmla    v3.4s, v7.4s, v24.4s
    fadd    v2.4s, v2.4s, v12.4s
    fadd    v3.4s, v3.4s, v12.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s
    mov     v24.16b, v12.16b
    mov     v25.16b, v12.16b
    fmls    v24.4s, v2.4s, v26.4s
    fmls    v25.4s, v3.4s, v27.4s

    bic     v18.16b, v0.16b, v8.16b
    bic     v19.16b, v1.16b, v8.16b
    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    cmhs    v4.4s, v2.4s, v12.4s
    cmhs    v5.4s, v3.4s, v12.4s
    bsl     v4.16b, v24.16b, v16.16b
    bsl     v5.16b, v25.16b, v17.16b
    cmhs    v6.4s, v2.4s, v10.4s
    cmhs    v7.4s, v3.4s, v10.4s
    bsl     v6.16b, v12.16b, v4.16b
    bsl     v7.16b, v12.16b, v5.16b
    orr     v6.16b, v6.16b, v18.16b
    orr     v7.16b, v7.16b, v19.16b
    fmul    v16.4s, v0.4s, v13.4s
    fmul    v17.4s, v1.4s, v13.4s
    cmhi    v4.4s, v9.4s, v2.4s
    cmhi    v5.4s, v9.4s, v3.4s
    bsl     v4.16b, v16.16b, v6.16b
    bsl     v5.16b, v17.16b, v7.16b
    cmhi    v6.4s, v2.4s, v11.4s
    cmhi    v7.4s, v3.4s, v11.4s
    ldr     q16, [x9, #480]             // QNAN_BIT
    orr     v0.16b, v0.16b, v16.16b
    orr     v1.16b, v1.16b, v16.16b
    bsl     v6.16b, v0.16b, v4.16b
    bsl     v7.16b, v1.16b, v5.16b

    stp     q6, q7, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

Lvec4:
    // Scalar tail for 0..7 remaining elements.
    cbz     x2, Ldone
Ltail_loop:
    ldr     s0, [x0], #4
    fmov    w12, s0
    and     w13, w12, #0x7fffffff
    movz    w14, #0x7f80, lsl #16
    cmp     w13, w14
    b.hi    Lt_nan
    ldr     w14, [x9, #16]
    cmp     w13, w14
    b.lo    Lt_tiny
    ldr     w14, [x9, #32]
    cmp     w13, w14
    b.hs    Lt_sat
    and     w15, w12, #0x80000000
    fmov    s2, w13
    movz    w14, #0x3f80, lsl #16
    cmp     w13, w14
    b.hs    Lt_tail

    fmul    s4, s2, s2
    ldr     s24, [x9, #176]
    ldr     s22, [x9, #160]
    fmadd   s24, s24, s4, s22
    ldr     s22, [x9, #144]
    fmadd   s24, s24, s4, s22
    ldr     s22, [x9, #128]
    fmadd   s24, s24, s4, s22
    ldr     s22, [x9, #112]
    fmadd   s24, s24, s4, s22
    ldr     s22, [x9, #96]
    fmadd   s24, s24, s4, s22
    fmul    s4, s2, s4
    fmul    s16, s2, s14
    fmadd   s16, s4, s24, s16
    fmadd   s0, s2, s13, s16
    fmov    w12, s0
    orr     w12, w12, w15
    fmov    s0, w12
    b       Lt_store

Lt_tail:
    ldr     s18, [x9, #240]             // p3
    ldr     s19, [x9, #320]             // q4
    ldr     s22, [x9, #224]
    ldr     s23, [x9, #304]
    fmadd   s18, s18, s2, s22
    fmadd   s19, s19, s2, s23
    ldr     s22, [x9, #208]
    ldr     s23, [x9, #288]
    fmadd   s18, s18, s2, s22
    fmadd   s19, s19, s2, s23
    ldr     s22, [x9, #192]
    ldr     s23, [x9, #272]
    fmadd   s18, s18, s2, s22
    fmadd   s19, s19, s2, s23
    fmadd   s19, s19, s2, s12
    fdiv    s26, s18, s19               // erfcx(a)

    fmul    s4, s2, s2
    fneg    s6, s4
    fmadd   s6, s2, s2, s6              // s_lo
    fneg    s2, s4                      // z
    ldr     s18, [x9, #336]
    ldr     s19, [x9, #352]
    ldr     s20, [x9, #368]
    ldr     s21, [x9, #384]
    fmadd   s4, s2, s18, s19
    fsub    s18, s4, s19
    fmov    w12, s4
    lsl     w12, w12, #23
    fmov    s4, w12
    fmsub   s2, s18, s20, s2
    fmsub   s2, s18, s21, s2
    fsub    s2, s2, s6
    fmul    s6, s2, s2
    ldr     s24, [x9, #464]             // e6
    ldr     s22, [x9, #448]
    fmadd   s24, s24, s2, s22
    ldr     s22, [x9, #432]
    fmadd   s24, s24, s2, s22
    ldr     s22, [x9, #416]
    fmadd   s24, s24, s2, s22
    fmov    s22, #0.5
    fmadd   s24, s24, s2, s22
    fmadd   s2, s6, s24, s2
    fadd    s2, s2, s12
    fmul    s2, s2, s4
    fmsub   s0, s2, s26, s12
    fmov    w12, s0
    orr     w12, w12, w15
    fmov    s0, w12
    b       Lt_store

Lt_tiny:
    fmul    s0, s0, s13
    b       Lt_store
Lt_sat:
    and     w15, w12, #0x80000000
    movz    w14, #0x3f80, lsl #16
    orr     w12, w14, w15
    fmov    s0, w12
    b       Lt_store
Lt_nan:
    orr     w12, w12, #0x00400000
    fmov    s0, w12
Lt_store:
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff  //   0: ABS_MASK
    .long 0x39800000, 0x39800000, 0x39800000, 0x39800000  //  16: TINY_B = 2^-12
    .long 0x407ad445, 0x407ad445, 0x407ad445, 0x407ad445  //  32: SAT_B  = 3.9192059f
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000  //  48: INF_BITS
    .long 0x3f906ebb, 0x3f906ebb, 0x3f906ebb, 0x3f906ebb  //  64: C0_HI
    .long 0xb37bd649, 0xb37bd649, 0xb37bd649, 0xb37bd649  //  80: C0_LO
    // small [0, 1.0f] deg-5: #96..#176
    .long 0xbec093a3, 0xbec093a3, 0xbec093a3, 0xbec093a3  //  96: s0
    .long 0x3de7175e, 0x3de7175e, 0x3de7175e, 0x3de7175e  // 112: s1
    .long 0xbcdc0d11, 0xbcdc0d11, 0xbcdc0d11, 0xbcdc0d11  // 128: s2
    .long 0x3baa8b2c, 0x3baa8b2c, 0x3baa8b2c, 0x3baa8b2c  // 144: s3
    .long 0xba55f62a, 0xba55f62a, 0xba55f62a, 0xba55f62a  // 160: s4
    .long 0x38afbc78, 0x38afbc78, 0x38afbc78, 0x38afbc78  // 176: s5
    // tail [1.0f, 3.92f] erfcx [3/4]: P #192..#240, Q #256..#320
    .long 0x3f7fefb7, 0x3f7fefb7, 0x3f7fefb7, 0x3f7fefb7  // 192: p0
    .long 0x3f886350, 0x3f886350, 0x3f886350, 0x3f886350  // 208: p1
    .long 0x3f048656, 0x3f048656, 0x3f048656, 0x3f048656  // 224: p2
    .long 0x3debcd1e, 0x3debcd1e, 0x3debcd1e, 0x3debcd1e  // 240: p3
    .long 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000  // 256: q0 = 1.0f
    .long 0x400c4d3c, 0x400c4d3c, 0x400c4d3c, 0x400c4d3c  // 272: q1
    .long 0x3fff97b5, 0x3fff97b5, 0x3fff97b5, 0x3fff97b5  // 288: q2
    .long 0x3f6abe4a, 0x3f6abe4a, 0x3f6abe4a, 0x3f6abe4a  // 304: q3
    .long 0x3e50ffd7, 0x3e50ffd7, 0x3e50ffd7, 0x3e50ffd7  // 320: q4
    // exp constants: #336..#464
    .long 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b  // 336: INV_LN2
    .long 0x4b40007f, 0x4b40007f, 0x4b40007f, 0x4b40007f  // 352: MAGIC_BIAS
    .long 0x3f317200, 0x3f317200, 0x3f317200, 0x3f317200  // 368: LN2_HI
    .long 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e  // 384: LN2_LO
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000  // 400: e2 = 0.5f
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47  // 416: e3
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f  // 432: e4
    .long 0x3c091da6, 0x3c091da6, 0x3c091da6, 0x3c091da6  // 448: e5
    .long 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2  // 464: e6
    .long 0x00400000, 0x00400000, 0x00400000, 0x00400000  // 480: QNAN_BIT
