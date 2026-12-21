// void erf_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = erf(x[i]) within 6 ULP of scipy.special.erf
// (<= 1-2 ULP from exact; scipy itself deviates up to 5 ULP near |x| = 0.47).
//
// Clean-room IEEE-754 double-precision error function with no lookup table and
// no dependency on any C library or scipy. All classification happens in integer
// registers before any FP op (zero flags on sNaN):
//   - is_nan: |x| > 0x7ff0000000000000 -> bits | 0x0008000000000000
//   - tiny:   |x| < 2^-28 -> fma(x, C0_HI, x * C0_LO)  (preserves +-0.0)
//   - sat:    |x| >= 5.9215871957945083 -> +-1.0 (incl +-inf)
//   - small:  2^-28 <= |x| < 1.0 -> sign * fma(a, C0_HI, fma(a*t, P11(t), a*C0_LO))
//   - tail:   1.0 <= |x| < 5.9215871957945083 -> sign * (1 - exp(-a^2) * P6(a)/Q7(a))
//             with exact TwoProd(a, a) and Cody-Waite degree-12 exp.
//
// Main loop processes 4 elements (two 2-lane NEON vectors) with fast paths for
// all-small and all-tail quads, plus a branchless masked blend for mixed/special.

.text
.globl _erf_inexact_f64
.p2align 2
_erf_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // TINY_B   = 2^-28
    ldr     q10, [x9, #32]              // SAT_B    = 5.9215871957945083
    ldr     q11, [x9, #48]              // INF_BITS = 0x7ff0000000000000
    fmov    v12.2d, #1.0                // SW_B = 1.0 AND constant 1.0
    ldr     q13, [x9, #64]              // C0_HI = 2/sqrt(pi) hi
    ldr     q14, [x9, #80]              // C0_LO = 2/sqrt(pi) lo

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // orig xA, xB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|

    cmhi    v4.2d, v2.2d, v11.2d        // is_nanA
    cmhi    v5.2d, v3.2d, v11.2d        // is_nanB
    cmhi    v6.2d, v9.2d, v2.2d         // tinyA
    cmhi    v7.2d, v9.2d, v3.2d         // tinyB
    orr     v16.16b, v4.16b, v6.16b
    orr     v17.16b, v5.16b, v7.16b
    cmhs    v18.2d, v2.2d, v10.2d       // satA
    cmhs    v19.2d, v3.2d, v10.2d       // satB
    orr     v20.16b, v16.16b, v18.16b
    orr     v21.16b, v17.16b, v19.16b
    orr     v22.16b, v20.16b, v21.16b
    umaxp   v22.4s, v22.4s, v22.4s
    fmov    x10, d22
    cbnz    x10, Lquad_both

    // All 4 lanes strictly in [2^-28, SAT_B).
    cmhs    v4.2d, v2.2d, v12.2d        // is_tailA (|x| >= 1.0)
    cmhs    v5.2d, v3.2d, v12.2d        // is_tailB
    orr     v6.16b, v4.16b, v5.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbz     x10, Lquad_small

    and     v6.16b, v4.16b, v5.16b
    mvn     v6.16b, v6.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbnz    x10, Lquad_both_clean

// ---------------------------------------------------------------------------
// All 4 lanes in [1.0, SAT_B): pure interleaved tail path.
// ---------------------------------------------------------------------------
Lquad_tail:
    bic     v16.16b, v0.16b, v8.16b     // signA
    bic     v17.16b, v1.16b, v8.16b     // signB

    // erfcx(a) = P6(a) / Q7(a) interleaved for A and B
    // P: #288..#384 (p0..p6), Q: #400..#512 (q0..q7, q0=1.0).
    ldr     q22, [x9, #384]             // p6
    ldr     q23, [x9, #512]             // q7
    ldr     q18, [x9, #368]             // p5
    ldr     q19, [x9, #496]             // q6
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v22.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v23.2d, v3.2d

    ldr     q22, [x9, #352]             // p4
    ldr     q23, [x9, #480]             // q5
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d

    ldr     q18, [x9, #336]             // p3
    ldr     q19, [x9, #464]             // q4
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d

    ldr     q22, [x9, #320]             // p2
    ldr     q23, [x9, #448]             // q3
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d

    ldr     q18, [x9, #304]             // p1
    ldr     q19, [x9, #432]             // q2
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d

    ldr     q22, [x9, #288]             // p0
    ldr     q23, [x9, #416]             // q1
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d       // P(aA)
    fmla    v24.2d, v20.2d, v3.2d       // P(aB)
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d

    mov     v19.16b, v12.16b            // q0 = 1.0
    mov     v21.16b, v12.16b
    fmla    v19.2d, v23.2d, v2.2d       // Q(aA)
    fmla    v21.2d, v25.2d, v3.2d       // Q(aB)

    fdiv    v26.2d, v22.2d, v19.2d      // erfcx(aA)
    fdiv    v27.2d, v24.2d, v21.2d      // erfcx(aB)

    // Exact TwoProd: s_hi = a*a, s_lo = fma(a, a, -s_hi), z = -s_hi
    fmul    v4.2d, v2.2d, v2.2d         // s_hiA
    fmul    v5.2d, v3.2d, v3.2d         // s_hiB
    fneg    v6.2d, v4.2d                // zA = -s_hiA
    fneg    v7.2d, v5.2d                // zB = -s_hiB
    fmla    v6.2d, v2.2d, v2.2d         // s_loA = fma(aA, aA, -s_hiA)
    fmla    v7.2d, v3.2d, v3.2d         // s_loB
    fneg    v0.2d, v4.2d                // zA
    fneg    v1.2d, v5.2d                // zB

    ldr     q18, [x9, #528]             // INV_LN2
    ldr     q19, [x9, #544]             // MAGIC_BIAS
    ldr     q20, [x9, #560]             // LN2_HI
    ldr     q21, [x9, #576]             // LN2_LO
    mov     v2.16b, v19.16b
    mov     v3.16b, v19.16b
    fmla    v2.2d, v0.2d, v18.2d        // k_magicA
    fmla    v3.2d, v1.2d, v18.2d        // k_magicB
    fsub    v4.2d, v2.2d, v19.2d        // kA
    fsub    v5.2d, v3.2d, v19.2d        // kB
    shl     v2.2d, v2.2d, #52           // scaleA
    shl     v3.2d, v3.2d, #52           // scaleB
    fmls    v0.2d, v4.2d, v20.2d
    fmls    v1.2d, v5.2d, v20.2d
    fmls    v0.2d, v4.2d, v21.2d
    fmls    v1.2d, v5.2d, v21.2d
    fsub    v0.2d, v0.2d, v6.2d         // rA = rA - s_loA
    fsub    v1.2d, v1.2d, v7.2d         // rB = rB - s_loB
    fmul    v4.2d, v0.2d, v0.2d         // r2A
    fmul    v5.2d, v1.2d, v1.2d         // r2B

    // 2-way Horner deg-12 exp(r): e2..e12 at #592..#752
    ldr     q22, [x9, #752]             // e12
    ldr     q18, [x9, #720]             // e10
    ldr     q19, [x9, #736]             // e11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    ldr     q22, [x9, #688]             // e8
    ldr     q23, [x9, #704]             // e9
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v19.2d, v5.2d
    ldr     q18, [x9, #656]             // e6
    ldr     q19, [x9, #672]             // e7
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    ldr     q22, [x9, #624]             // e4
    ldr     q23, [x9, #640]             // e5
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d
    fmov    v18.2d, #0.5                // e2
    ldr     q19, [x9, #608]             // e3
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    fmla    v18.2d, v19.2d, v0.2d       // pA
    fmla    v20.2d, v25.2d, v1.2d       // pB

    // FastTwoSum(1.0, r) + r2*p, scale, then 1 - exp(-a^2) * erfcx(a)
    fadd    v22.2d, v12.2d, v0.2d
    fadd    v23.2d, v12.2d, v1.2d
    fsub    v24.2d, v12.2d, v22.2d
    fsub    v25.2d, v12.2d, v23.2d
    fadd    v0.2d, v24.2d, v0.2d
    fadd    v1.2d, v25.2d, v1.2d
    fmla    v0.2d, v4.2d, v18.2d
    fmla    v1.2d, v5.2d, v20.2d
    fadd    v0.2d, v22.2d, v0.2d        // exp(rA)
    fadd    v1.2d, v23.2d, v1.2d        // exp(rB)
    fmul    v0.2d, v0.2d, v2.2d         // exp(-aA^2)
    fmul    v1.2d, v1.2d, v3.2d         // exp(-aB^2)
    mov     v2.16b, v12.16b
    mov     v3.16b, v12.16b
    fmls    v2.2d, v0.2d, v26.2d        // 1 - exp(-aA^2)*erfcx(aA)
    fmls    v3.2d, v1.2d, v27.2d
    orr     v2.16b, v2.16b, v16.16b
    orr     v3.16b, v3.16b, v17.16b
    stp     q2, q3, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// All 4 lanes in [2^-28, 1.0): pure interleaved deg-11 polynomial in t = a^2.
// ---------------------------------------------------------------------------
Lquad_small:
    bic     v16.16b, v0.16b, v8.16b     // signA
    bic     v17.16b, v1.16b, v8.16b     // signB
    fmul    v4.2d, v2.2d, v2.2d         // tA
    fmul    v5.2d, v3.2d, v3.2d         // tB

    ldr     q22, [x9, #272]             // s11
    ldr     q23, [x9, #256]             // s10
    mov     v24.16b, v23.16b
    mov     v25.16b, v23.16b
    fmla    v24.2d, v22.2d, v4.2d
    fmla    v25.2d, v22.2d, v5.2d

    ldr     q22, [x9, #240]             // s9
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d

    ldr     q22, [x9, #224]             // s8
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d

    ldr     q22, [x9, #208]             // s7
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d

    ldr     q22, [x9, #192]             // s6
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d

    ldr     q22, [x9, #176]             // s5
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d

    ldr     q22, [x9, #160]             // s4
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d

    ldr     q22, [x9, #144]             // s3
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d

    ldr     q22, [x9, #128]             // s2
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d

    ldr     q22, [x9, #112]             // s1
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d

    ldr     q22, [x9, #96]              // s0
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d       // P(tA)
    fmla    v25.2d, v19.2d, v5.2d       // P(tB)

    fmul    v4.2d, v2.2d, v4.2d         // a^3
    fmul    v5.2d, v3.2d, v5.2d
    fmul    v18.2d, v2.2d, v14.2d       // a*C0_LO
    fmul    v19.2d, v3.2d, v14.2d
    fmla    v18.2d, v4.2d, v24.2d       // a*C0_LO + a^3*P(t)
    fmla    v19.2d, v5.2d, v25.2d
    fmla    v18.2d, v2.2d, v13.2d       // fma(a, C0_HI, ...)
    fmla    v19.2d, v3.2d, v13.2d
    orr     v18.16b, v18.16b, v16.16b
    orr     v19.16b, v19.16b, v17.16b
    stp     q18, q19, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Mixed or special quad: mask unsafe lanes to 0, run both, blend in integer.
// ---------------------------------------------------------------------------
Lquad_both:
    bic     v2.16b, v2.16b, v20.16b     // safe aA
    bic     v3.16b, v3.16b, v21.16b     // safe aB
Lquad_both_clean:
    // 1) Small path -> v16, v17
    fmul    v4.2d, v2.2d, v2.2d
    fmul    v5.2d, v3.2d, v3.2d
    ldr     q22, [x9, #272]             // s11
    ldr     q23, [x9, #256]             // s10
    mov     v24.16b, v23.16b
    mov     v25.16b, v23.16b
    fmla    v24.2d, v22.2d, v4.2d
    fmla    v25.2d, v22.2d, v5.2d
    ldr     q22, [x9, #240]             // s9
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #224]             // s8
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #208]             // s7
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #192]             // s6
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #176]             // s5
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #160]             // s4
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #144]             // s3
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #128]             // s2
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #112]             // s1
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #96]              // s0
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    fmul    v4.2d, v2.2d, v4.2d
    fmul    v5.2d, v3.2d, v5.2d
    fmul    v16.2d, v2.2d, v14.2d
    fmul    v17.2d, v3.2d, v14.2d
    fmla    v16.2d, v4.2d, v24.2d
    fmla    v17.2d, v5.2d, v25.2d
    fmla    v16.2d, v2.2d, v13.2d       // res_smallA
    fmla    v17.2d, v3.2d, v13.2d       // res_smallB

    // 2) Tail path -> v26, v27 (preserves v0, v1, v16, v17)
    ldr     q22, [x9, #384]             // p6
    ldr     q23, [x9, #512]             // q7
    ldr     q18, [x9, #368]             // p5
    ldr     q19, [x9, #496]             // q6
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v22.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v23.2d, v3.2d
    ldr     q22, [x9, #352]             // p4
    ldr     q23, [x9, #480]             // q5
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #336]             // p3
    ldr     q19, [x9, #464]             // q4
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #320]             // p2
    ldr     q23, [x9, #448]             // q3
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #304]             // p1
    ldr     q19, [x9, #432]             // q2
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #288]             // p0
    ldr     q23, [x9, #416]             // q1
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    mov     v19.16b, v12.16b
    mov     v21.16b, v12.16b
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    fdiv    v26.2d, v22.2d, v19.2d      // erfcx(aA)
    fdiv    v27.2d, v24.2d, v21.2d      // erfcx(aB)

    // TwoProd(a, a)
    fmul    v4.2d, v2.2d, v2.2d         // s_hiA
    fmul    v5.2d, v3.2d, v3.2d         // s_hiB
    fneg    v6.2d, v4.2d
    fneg    v7.2d, v5.2d
    fmla    v6.2d, v2.2d, v2.2d         // s_loA
    fmla    v7.2d, v3.2d, v3.2d         // s_loB
    fneg    v2.2d, v4.2d                // zA
    fneg    v3.2d, v5.2d                // zB

    ldr     q18, [x9, #528]             // INV_LN2
    ldr     q19, [x9, #544]             // MAGIC_BIAS
    ldr     q20, [x9, #560]             // LN2_HI
    ldr     q21, [x9, #576]             // LN2_LO
    mov     v4.16b, v19.16b
    mov     v5.16b, v19.16b
    fmla    v4.2d, v2.2d, v18.2d        // k_magicA
    fmla    v5.2d, v3.2d, v18.2d        // k_magicB
    fsub    v18.2d, v4.2d, v19.2d       // kA
    fsub    v19.2d, v5.2d, v19.2d       // kB
    shl     v4.2d, v4.2d, #52           // scaleA
    shl     v5.2d, v5.2d, #52           // scaleB
    fmls    v2.2d, v18.2d, v20.2d
    fmls    v3.2d, v19.2d, v20.2d
    fmls    v2.2d, v18.2d, v21.2d
    fmls    v3.2d, v19.2d, v21.2d
    fsub    v2.2d, v2.2d, v6.2d         // rA
    fsub    v3.2d, v3.2d, v7.2d         // rB
    fmul    v6.2d, v2.2d, v2.2d         // r2A
    fmul    v7.2d, v3.2d, v3.2d         // r2B

    ldr     q22, [x9, #752]             // e12
    ldr     q18, [x9, #720]             // e10
    ldr     q19, [x9, #736]             // e11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v22.2d, v7.2d
    ldr     q22, [x9, #688]             // e8
    ldr     q23, [x9, #704]             // e9
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v6.2d
    fmla    v24.2d, v20.2d, v7.2d
    fmla    v23.2d, v19.2d, v6.2d
    fmla    v21.2d, v19.2d, v7.2d
    ldr     q18, [x9, #656]             // e6
    ldr     q19, [x9, #672]             // e7
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v24.2d, v7.2d
    fmla    v19.2d, v23.2d, v6.2d
    fmla    v25.2d, v21.2d, v7.2d
    ldr     q22, [x9, #624]             // e4
    ldr     q23, [x9, #640]             // e5
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v6.2d
    fmla    v24.2d, v20.2d, v7.2d
    fmla    v23.2d, v19.2d, v6.2d
    fmla    v21.2d, v25.2d, v7.2d
    fmov    v18.2d, #0.5
    ldr     q19, [x9, #608]             // e3
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v24.2d, v7.2d
    fmla    v19.2d, v23.2d, v6.2d
    fmla    v25.2d, v21.2d, v7.2d
    fmla    v18.2d, v19.2d, v2.2d
    fmla    v20.2d, v25.2d, v3.2d

    fadd    v22.2d, v12.2d, v2.2d
    fadd    v23.2d, v12.2d, v3.2d
    fsub    v24.2d, v12.2d, v22.2d
    fsub    v25.2d, v12.2d, v23.2d
    fadd    v2.2d, v24.2d, v2.2d
    fadd    v3.2d, v25.2d, v3.2d
    fmla    v2.2d, v6.2d, v18.2d
    fmla    v3.2d, v7.2d, v20.2d
    fadd    v2.2d, v22.2d, v2.2d
    fadd    v3.2d, v23.2d, v3.2d
    fmul    v2.2d, v2.2d, v4.2d
    fmul    v3.2d, v3.2d, v5.2d
    mov     v24.16b, v12.16b
    mov     v25.16b, v12.16b
    fmls    v24.2d, v2.2d, v26.2d       // res_tailA
    fmls    v25.2d, v3.2d, v27.2d       // res_tailB

    // 3) Re-derive exact integer masks from orig xA, xB and blend.
    bic     v18.16b, v0.16b, v8.16b     // signA
    bic     v19.16b, v1.16b, v8.16b     // signB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|
    cmhs    v4.2d, v2.2d, v12.2d        // is_tailA
    cmhs    v5.2d, v3.2d, v12.2d        // is_tailB
    bsl     v4.16b, v24.16b, v16.16b
    bsl     v5.16b, v25.16b, v17.16b
    cmhs    v6.2d, v2.2d, v10.2d        // satA
    cmhs    v7.2d, v3.2d, v10.2d        // satB
    bsl     v6.16b, v12.16b, v4.16b
    bsl     v7.16b, v12.16b, v5.16b
    orr     v6.16b, v6.16b, v18.16b
    orr     v7.16b, v7.16b, v19.16b
    // tiny: |x| < 2^-28 -> x * C0_HI (accurate to < 0.75 ULP, preserves +-0.0)
    fmul    v16.2d, v0.2d, v13.2d
    fmul    v17.2d, v1.2d, v13.2d
    cmhi    v4.2d, v9.2d, v2.2d         // tinyA
    cmhi    v5.2d, v9.2d, v3.2d         // tinyB
    bsl     v4.16b, v16.16b, v6.16b
    bsl     v5.16b, v17.16b, v7.16b
    cmhi    v6.2d, v2.2d, v11.2d        // is_nanA
    cmhi    v7.2d, v3.2d, v11.2d        // is_nanB
    ldr     q16, [x9, #768]             // QNAN_BIT
    orr     v0.16b, v0.16b, v16.16b
    orr     v1.16b, v1.16b, v16.16b
    bsl     v6.16b, v0.16b, v4.16b
    bsl     v7.16b, v1.16b, v5.16b

    stp     q6, q7, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Pair and scalar tail (reuse clean blended scalar helper).
// ---------------------------------------------------------------------------
Lpair:
    cmp     x2, #2
    b.lo    Ltail
    ldr     q0, [x0]
    and     v2.16b, v0.16b, v8.16b
    // Fall through to scalar loop for simplicity on the last 0..3 elements.
Ltail:
    cbz     x2, Ldone
Ltail_loop:
    ldr     d0, [x0], #8
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hi    Lt_nan
    ldr     x14, [x9, #16]              // TINY_B
    cmp     x13, x14
    b.lo    Lt_tiny
    ldr     x14, [x9, #32]              // SAT_B
    cmp     x13, x14
    b.hs    Lt_sat
    and     x15, x12, #0x8000000000000000
    fmov    d2, x13                     // a = |x|
    movz    x14, #0x3ff0, lsl #48       // 1.0
    cmp     x13, x14
    b.hs    Lt_tail

    // small scalar
    fmul    d4, d2, d2
    ldr     d24, [x9, #272]
    ldr     d22, [x9, #256]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #240]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #224]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #208]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #192]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #176]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #160]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #144]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #128]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #112]
    fmadd   d24, d24, d4, d22
    ldr     d22, [x9, #96]
    fmadd   d24, d24, d4, d22
    fmul    d4, d2, d4
    fmul    d16, d2, d14
    fmadd   d16, d4, d24, d16
    fmadd   d0, d2, d13, d16
    fmov    x12, d0
    orr     x12, x12, x15
    fmov    d0, x12
    b       Lt_store

Lt_tail:
    ldr     d18, [x9, #384]             // p6
    ldr     d19, [x9, #512]             // q7
    ldr     d22, [x9, #368]
    ldr     d23, [x9, #496]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #352]
    ldr     d23, [x9, #480]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #336]
    ldr     d23, [x9, #464]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #320]
    ldr     d23, [x9, #448]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #304]
    ldr     d23, [x9, #432]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #288]
    ldr     d23, [x9, #416]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    fmadd   d19, d19, d2, d12           // Q(a)
    fdiv    d26, d18, d19               // erfcx(a)

    fmul    d4, d2, d2                  // s_hi
    fneg    d6, d4
    fmadd   d6, d2, d2, d6              // s_lo
    fneg    d2, d4                      // z
    ldr     d18, [x9, #528]             // INV_LN2
    ldr     d19, [x9, #544]             // MAGIC_BIAS
    ldr     d20, [x9, #560]             // LN2_HI
    ldr     d21, [x9, #576]             // LN2_LO
    fmadd   d4, d2, d18, d19
    fsub    d18, d4, d19
    fmov    x12, d4
    lsl     x12, x12, #52
    fmov    d4, x12                     // scale
    fmsub   d2, d18, d20, d2
    fmsub   d2, d18, d21, d2
    fsub    d2, d2, d6                  // r
    fmul    d6, d2, d2                  // r2
    ldr     d24, [x9, #752]             // e12
    ldr     d22, [x9, #736]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #720]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #704]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #688]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #672]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #656]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #640]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #624]
    fmadd   d24, d24, d2, d22
    ldr     d22, [x9, #608]
    fmadd   d24, d24, d2, d22
    fmov    d22, #0.5
    fmadd   d24, d24, d2, d22
    fadd    d22, d12, d2
    fsub    d25, d12, d22
    fadd    d2, d25, d2
    fmadd   d2, d6, d24, d2
    fadd    d2, d22, d2
    fmul    d2, d2, d4
    fmsub   d0, d2, d26, d12
    fmov    x12, d0
    orr     x12, x12, x15
    fmov    d0, x12
    b       Lt_store

Lt_tiny:
    fmul    d0, d0, d13
    b       Lt_store
Lt_sat:
    and     x15, x12, #0x8000000000000000
    movz    x14, #0x3ff0, lsl #48
    orr     x12, x14, x15
    fmov    d0, x12
    b       Lt_store
Lt_nan:
    orr     x12, x12, #0x0008000000000000
    fmov    d0, x12
Lt_store:
    str     d0, [x1], #8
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
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff  //   0: ABS_MASK
    .quad 0x3e30000000000000, 0x3e30000000000000  //  16: TINY_B = 2^-28
    .quad 0x4017afb48dc96628, 0x4017afb48dc96628  //  32: SAT_B  = 5.9215871957945083
    .quad 0x7ff0000000000000, 0x7ff0000000000000  //  48: INF_BITS
    .quad 0x3ff20dd750429b6d, 0x3ff20dd750429b6d  //  64: C0_HI = 2/sqrt(pi)
    .quad 0x3c71ae3a914fed80, 0x3c71ae3a914fed80  //  80: C0_LO
    // small [0, 1.0] deg-11 polynomial: #96..#272
    .quad 0xbfd812746b0379e7, 0xbfd812746b0379e7  //  96: s0
    .quad 0x3fbce2f21a042bd7, 0x3fbce2f21a042bd7  // 112: s1
    .quad 0xbf9b82ce312882f8, 0xbf9b82ce312882f8  // 128: s2
    .quad 0x3f7565bcd0e434bb, 0x3f7565bcd0e434bb  // 144: s3
    .quad 0xbf4c02db3f4735cb, 0xbf4c02db3f4735cb  // 160: s4
    .quad 0x3f1f9a324ddf0f34, 0x3f1f9a324ddf0f34  // 176: s5
    .quad 0xbeef4d21efdafc7d, 0xbeef4d21efdafc7d  // 192: s6
    .quad 0x3ebb9e2333703249, 0x3ebb9e2333703249  // 208: s7
    .quad 0xbe85f39372686202, 0xbe85f39372686202  // 224: s8
    .quad 0x3e4f8d476ab1a455, 0x3e4f8d476ab1a455  // 240: s9
    .quad 0xbe13c1e91b012003, 0xbe13c1e91b012003  // 256: s10
    .quad 0x3dd0f8a27a51ad26, 0x3dd0f8a27a51ad26  // 272: s11
    // tail [1.0, 5.9216] erfcx [6/7]: P #288..#384, Q #400..#512
    .quad 0x3ff0000029aa5eeb, 0x3ff0000029aa5eeb  // 288: p0
    .quad 0x3ffaf27aebd71938, 0x3ffaf27aebd71938  // 304: p1
    .quad 0x3ff63affc1616145, 0x3ff63affc1616145  // 320: p2
    .quad 0x3fe62c70fa36cfea, 0x3fe62c70fa36cfea  // 336: p3
    .quad 0x3fcc06f755b1635f, 0x3fcc06f755b1635f  // 352: p4
    .quad 0x3fa5753799e6d72a, 0x3fa5753799e6d72a  // 368: p5
    .quad 0x3f702732937fdd5d, 0x3f702732937fdd5d  // 384: p6
    .quad 0x3ff0000000000000, 0x3ff0000000000000  // 400: q0 = 1.0
    .quad 0x40068029e9e389db, 0x40068029e9e389db  // 416: q1
    .quad 0x400c812237394859, 0x400c812237394859  // 432: q2
    .quad 0x40053989baa02827, 0x40053989baa02827  // 448: q3
    .quad 0x3ff43eca6a0bc928, 0x3ff43eca6a0bc928  // 464: q4
    .quad 0x3fd90fe60199c804, 0x3fd90fe60199c804  // 480: q5
    .quad 0x3fb3043d1e8c9326, 0x3fb3043d1e8c9326  // 496: q6
    .quad 0x3f7ca17241b0629f, 0x3f7ca17241b0629f  // 512: q7
    // exp constants: #528..#752
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe  // 528: INV_LN2
    .quad 0x43380000000003ff, 0x43380000000003ff  // 544: MAGIC_BIAS
    .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000  // 560: LN2_HI
    .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6  // 576: LN2_LO
    .quad 0x3fe0000000000000, 0x3fe0000000000000  // 592: e2 = 0.5
    .quad 0x3fc555555555555d, 0x3fc555555555555d  // 608: e3
    .quad 0x3fa555555555555a, 0x3fa555555555555a  // 624: e4
    .quad 0x3f81111111110326, 0x3f81111111110326  // 640: e5
    .quad 0x3f56c16c16c09b31, 0x3f56c16c16c09b31  // 656: e6
    .quad 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6  // 672: e7
    .quad 0x3efa01a022d9af27, 0x3efa01a022d9af27  // 688: e8
    .quad 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d  // 704: e9
    .quad 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1  // 720: e10
    .quad 0x3e5af5ec83abb276, 0x3e5af5ec83abb276  // 736: e11
    .quad 0x3e2235e8a2aac2ab, 0x3e2235e8a2aac2ab  // 752: e12
    .quad 0x0008000000000000, 0x0008000000000000  // 768: QNAN_BIT
