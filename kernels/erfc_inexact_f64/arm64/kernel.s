// void erfc_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = erfc(x[i]) within 4 ULP of exact (10 ULP
// against libm `math.erfc`, which itself moves up to 6 ULP on [0.5, 3.0)) across
// the full IEEE-754 float64 domain (including accurate subnormals on [26.54, 27.285)).
//
// Clean-room table-free implementation with pre-FP integer classification
// (zero FP flags on sNaN):
//   - is_nan: |x| > 0x7ff0000000000000 -> bits | 0x0008000000000000
//   - x <= -5.8635847487551684 -> 2.0 (incl -inf)
//   - x >= 27.285              -> +0.0 (incl +inf)
//   - |x| < 0.5                -> FastTwoSum(1.0, -x*C0_HI) - fma(x, C0_LO, x*t*P8(t))
//   - 0.5 <= |x| < 3.0         -> exp(-x^2) * P7(|x|)/Q7(|x|) (mirrored for x < 0)
//   - 3.0 <= x < 26.54         -> exp(-x^2) * P6(1/x^2)/(x*Q6(1/x^2))
//   - 26.54 <= x < 27.285      -> scalar split-exponent 2^k1 * 2^k2 subnormal path
//
// Main loop processes 4 elements (two 2-lane NEON vectors) with fast paths for
// homogeneous small, mid, and positive-tail quads; mixed/special quads route
// through Lscalar. Out may alias x safely.

.text
.globl _erfc_inexact_f64
.p2align 2
_erfc_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // HALF     = 0.5 (0x3fe0000000000000)
    ldr     q10, [x9, #32]              // THREE    = 3.0 (0x4008000000000000)
    ldr     q11, [x9, #48]              // TAIL_MAX = 26.54 (0x403a8a3d70a3d70a)
    fmov    v12.2d, #1.0                // 1.0
    fmov    v13.2d, #2.0                // 2.0
    ldr     q14, [x9, #64]              // C0_HI
    ldr     q15, [x9, #80]              // C0_LO

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Ltail

    ldp     q0, q1, [x0]                // xA, xB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|

    // Fast path 1: all 4 lanes have |x| < 0.5 (also guarantees not NaN/inf).
    cmhs    v4.2d, v2.2d, v9.2d
    cmhs    v5.2d, v3.2d, v9.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbz     x10, Lquad_small

    // Fast path 2: all 4 lanes have 3.0 <= x < 26.54 (positive; check raw x >= 3.0 and x < 26.54 unsigned!).
    // Since sign bit is 0 for positive numbers, unsigned compare against [3.0, 26.54) rejects neg/NaN/inf!
    cmhs    v4.2d, v0.2d, v10.2d        // xA >= 3.0 (unsigned)
    cmhs    v5.2d, v1.2d, v10.2d
    and     v4.16b, v4.16b, v5.16b
    cmhi    v6.2d, v11.2d, v0.2d        // xA < 26.54 (unsigned)
    cmhi    v7.2d, v11.2d, v1.2d
    and     v6.16b, v6.16b, v7.16b
    and     v4.16b, v4.16b, v6.16b
    mvn     v4.16b, v4.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbz     x10, Lquad_tail_pos

    // Fast path 3: all 4 lanes have 0.5 <= |x| < 3.0 (both signs!).
    cmhs    v4.2d, v2.2d, v9.2d
    cmhs    v5.2d, v3.2d, v9.2d
    and     v4.16b, v4.16b, v5.16b
    cmhi    v6.2d, v10.2d, v2.2d
    cmhi    v7.2d, v10.2d, v3.2d
    and     v6.16b, v6.16b, v7.16b
    and     v4.16b, v4.16b, v6.16b
    mvn     v4.16b, v4.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbz     x10, Lquad_mid

    // Mixed or special quad -> scalar fallback for 4 elements.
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
// All 4 lanes have |x| < 0.5: FastTwoSum(1, -x*C0_HI) - fma(x, C0_LO, x*t*P8(t))
// ---------------------------------------------------------------------------
Lquad_small:
    fmul    v4.2d, v0.2d, v0.2d         // tA
    fmul    v5.2d, v1.2d, v1.2d         // tB

    ldr     q22, [x9, #224]             // s8
    ldr     q23, [x9, #208]             // s7
    mov     v24.16b, v23.16b
    mov     v25.16b, v23.16b
    fmla    v24.2d, v22.2d, v4.2d
    fmla    v25.2d, v22.2d, v5.2d
    ldr     q22, [x9, #192]             // s6
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #176]             // s5
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #160]             // s4
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #144]             // s3
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #128]             // s2
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v25.2d, v5.2d
    ldr     q22, [x9, #112]             // s1
    mov     v24.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v24.2d, v18.2d, v4.2d
    fmla    v25.2d, v19.2d, v5.2d
    ldr     q22, [x9, #96]              // s0
    mov     v18.16b, v22.16b
    mov     v19.16b, v22.16b
    fmla    v18.2d, v24.2d, v4.2d       // P(tA)
    fmla    v19.2d, v25.2d, v5.2d       // P(tB)

    fmul    v4.2d, v0.2d, v4.2d         // x^3 A
    fmul    v5.2d, v1.2d, v5.2d         // x^3 B
    fmul    v2.2d, v0.2d, v14.2d        // x*C0_HI A
    fmul    v3.2d, v1.2d, v14.2d
    fneg    v2.2d, v2.2d                // a = -x*C0_HI
    fneg    v3.2d, v3.2d
    fadd    v6.2d, v12.2d, v2.2d        // sh = 1 + a
    fadd    v7.2d, v12.2d, v3.2d
    fsub    v24.2d, v12.2d, v6.2d       // 1 - sh
    fsub    v25.2d, v12.2d, v7.2d
    fadd    v2.2d, v24.2d, v2.2d        // sl = (1 - sh) + a
    fadd    v3.2d, v25.2d, v3.2d
    fmul    v0.2d, v0.2d, v15.2d        // x*C0_LO
    fmul    v1.2d, v1.2d, v15.2d
    fmla    v0.2d, v4.2d, v18.2d        // fma(x, C0_LO, x^3*P(t))
    fmla    v1.2d, v5.2d, v19.2d
    fsub    v2.2d, v2.2d, v0.2d
    fsub    v3.2d, v3.2d, v1.2d
    fadd    v0.2d, v6.2d, v2.2d
    fadd    v1.2d, v7.2d, v3.2d
    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// All 4 lanes have 0.5 <= |x| < 3.0: erfcx [7/7] * exp(-a^2)
// ---------------------------------------------------------------------------
Lquad_mid:
    // Save signs in v16, v17.
    bic     v16.16b, v0.16b, v8.16b
    bic     v17.16b, v1.16b, v8.16b
    // mid P: #240..#352 (p0..p7), Q: #368..#480 (q0..q7, q0=1.0)
    ldr     q22, [x9, #352]             // p7
    ldr     q23, [x9, #480]             // q7
    ldr     q18, [x9, #336]             // p6
    ldr     q19, [x9, #464]             // q6
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v22.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v23.2d, v3.2d
    ldr     q22, [x9, #320]             // p5
    ldr     q23, [x9, #448]             // q5
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #304]             // p4
    ldr     q19, [x9, #432]             // q4
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #288]             // p3
    ldr     q23, [x9, #416]             // q3
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #272]             // p2
    ldr     q19, [x9, #400]             // q2
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #256]             // p1
    ldr     q23, [x9, #384]             // q1
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #240]             // p0
    mov     v19.16b, v12.16b            // q0 = 1.0
    mov     v20.16b, v18.16b
    mov     v21.16b, v12.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    fdiv    v26.2d, v18.2d, v19.2d      // erfcx(aA)
    fdiv    v27.2d, v20.2d, v21.2d      // erfcx(aB)

    // Exact TwoProd(a, a) + exp(-a^2)
    fmul    v4.2d, v2.2d, v2.2d
    fmul    v5.2d, v3.2d, v3.2d
    fneg    v6.2d, v4.2d
    fneg    v7.2d, v5.2d
    fmla    v6.2d, v2.2d, v2.2d         // s_loA
    fmla    v7.2d, v3.2d, v3.2d         // s_loB
    fneg    v0.2d, v4.2d                // zA
    fneg    v1.2d, v5.2d                // zB

    ldr     q18, [x9, #704]             // INV_LN2
    ldr     q19, [x9, #720]             // MAGIC_BIAS
    ldr     q20, [x9, #736]             // LN2_HI
    ldr     q21, [x9, #752]             // LN2_LO
    mov     v2.16b, v19.16b
    mov     v3.16b, v19.16b
    fmla    v2.2d, v0.2d, v18.2d
    fmla    v3.2d, v1.2d, v18.2d
    fsub    v4.2d, v2.2d, v19.2d
    fsub    v5.2d, v3.2d, v19.2d
    shl     v2.2d, v2.2d, #52
    shl     v3.2d, v3.2d, #52
    fmls    v0.2d, v4.2d, v20.2d
    fmls    v1.2d, v5.2d, v20.2d
    fmls    v0.2d, v4.2d, v21.2d
    fmls    v1.2d, v5.2d, v21.2d
    fsub    v0.2d, v0.2d, v6.2d
    fsub    v1.2d, v1.2d, v7.2d
    fmul    v4.2d, v0.2d, v0.2d
    fmul    v5.2d, v1.2d, v1.2d

    ldr     q22, [x9, #928]             // e12
    ldr     q18, [x9, #896]             // e10
    ldr     q19, [x9, #912]             // e11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    ldr     q22, [x9, #864]             // e8
    ldr     q23, [x9, #880]             // e9
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v19.2d, v5.2d
    ldr     q18, [x9, #832]             // e6
    ldr     q19, [x9, #848]             // e7
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    ldr     q22, [x9, #800]             // e4
    ldr     q23, [x9, #816]             // e5
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d
    fmov    v18.2d, #0.5
    ldr     q19, [x9, #784]             // e3
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    fmla    v18.2d, v19.2d, v0.2d
    fmla    v20.2d, v25.2d, v1.2d

    fadd    v22.2d, v12.2d, v0.2d
    fadd    v23.2d, v12.2d, v1.2d
    fsub    v24.2d, v12.2d, v22.2d
    fsub    v25.2d, v12.2d, v23.2d
    fadd    v0.2d, v24.2d, v0.2d
    fadd    v1.2d, v25.2d, v1.2d
    fmla    v0.2d, v4.2d, v18.2d
    fmla    v1.2d, v5.2d, v20.2d
    fadd    v0.2d, v22.2d, v0.2d
    fadd    v1.2d, v23.2d, v1.2d
    fmul    v0.2d, v0.2d, v2.2d
    fmul    v1.2d, v1.2d, v3.2d
    fmul    v0.2d, v0.2d, v26.2d        // rA = exp(-aA^2)*erfcx(aA)
    fmul    v1.2d, v1.2d, v27.2d        // rB

    // If x < 0, return 2.0 - r.
    fsub    v2.2d, v13.2d, v0.2d
    fsub    v3.2d, v13.2d, v1.2d
    sshr    v16.2d, v16.2d, #63
    sshr    v17.2d, v17.2d, #63
    bsl     v16.16b, v2.16b, v0.16b
    bsl     v17.16b, v3.16b, v1.16b
    stp     q16, q17, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// All 4 lanes have 3.0 <= x < 26.54 (positive): a*erfcx [6/6] in w = 1/a^2
// ---------------------------------------------------------------------------
Lquad_tail_pos:
    fmul    v4.2d, v0.2d, v0.2d         // s_hiA = a*a
    fmul    v5.2d, v1.2d, v1.2d         // s_hiB
    fneg    v16.2d, v4.2d
    fneg    v17.2d, v5.2d
    fmla    v16.2d, v0.2d, v0.2d        // s_loA
    fmla    v17.2d, v1.2d, v1.2d        // s_loB
    fdiv    v2.2d, v12.2d, v4.2d        // wA = 1 / (a*a)
    fdiv    v3.2d, v12.2d, v5.2d        // wB

    // tail P: #496..#592 (p0..p6), Q: #608..#688 (q1..q6; q0 = 1.0)
    ldr     q22, [x9, #592]             // p6
    ldr     q23, [x9, #688]             // q6
    ldr     q18, [x9, #576]             // p5
    ldr     q19, [x9, #672]             // q5
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v22.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v23.2d, v3.2d
    ldr     q22, [x9, #560]             // p4
    ldr     q23, [x9, #656]             // q4
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #544]             // p3
    ldr     q19, [x9, #640]             // q3
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #528]             // p2
    ldr     q23, [x9, #624]             // q2
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v2.2d
    fmla    v24.2d, v20.2d, v3.2d
    fmla    v23.2d, v19.2d, v2.2d
    fmla    v25.2d, v21.2d, v3.2d
    ldr     q18, [x9, #512]             // p1
    ldr     q19, [x9, #608]             // q1
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v2.2d
    fmla    v20.2d, v24.2d, v3.2d
    fmla    v19.2d, v23.2d, v2.2d
    fmla    v21.2d, v25.2d, v3.2d
    ldr     q22, [x9, #496]             // p0
    mov     v23.16b, v12.16b            // q0 = 1.0
    mov     v24.16b, v22.16b
    mov     v25.16b, v12.16b
    fmla    v22.2d, v18.2d, v2.2d       // P(wA)
    fmla    v24.2d, v20.2d, v3.2d       // P(wB)
    fmla    v23.2d, v19.2d, v2.2d       // Q(wA)
    fmla    v25.2d, v21.2d, v3.2d       // Q(wB)
    fmul    v23.2d, v0.2d, v23.2d       // a * Q(wA)
    fmul    v25.2d, v1.2d, v25.2d       // a * Q(wB)
    fdiv    v26.2d, v22.2d, v23.2d      // erfcx(aA)
    fdiv    v27.2d, v24.2d, v25.2d      // erfcx(aB)

    // exp(-a^2) with exact s_lo
    fneg    v0.2d, v4.2d                // zA = -s_hiA
    fneg    v1.2d, v5.2d                // zB
    ldr     q18, [x9, #704]             // INV_LN2
    ldr     q19, [x9, #720]             // MAGIC_BIAS
    ldr     q20, [x9, #736]             // LN2_HI
    ldr     q21, [x9, #752]             // LN2_LO
    mov     v2.16b, v19.16b
    mov     v3.16b, v19.16b
    fmla    v2.2d, v0.2d, v18.2d
    fmla    v3.2d, v1.2d, v18.2d
    fsub    v4.2d, v2.2d, v19.2d
    fsub    v5.2d, v3.2d, v19.2d
    shl     v2.2d, v2.2d, #52
    shl     v3.2d, v3.2d, #52
    fmls    v0.2d, v4.2d, v20.2d
    fmls    v1.2d, v5.2d, v20.2d
    fmls    v0.2d, v4.2d, v21.2d
    fmls    v1.2d, v5.2d, v21.2d
    fsub    v0.2d, v0.2d, v16.2d
    fsub    v1.2d, v1.2d, v17.2d
    fmul    v4.2d, v0.2d, v0.2d
    fmul    v5.2d, v1.2d, v1.2d

    ldr     q22, [x9, #928]             // e12
    ldr     q18, [x9, #896]             // e10
    ldr     q19, [x9, #912]             // e11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    ldr     q22, [x9, #864]             // e8
    ldr     q23, [x9, #880]             // e9
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v19.2d, v5.2d
    ldr     q18, [x9, #832]             // e6
    ldr     q19, [x9, #848]             // e7
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    ldr     q22, [x9, #800]             // e4
    ldr     q23, [x9, #816]             // e5
    mov     v24.16b, v22.16b
    mov     v21.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d
    fmov    v18.2d, #0.5
    ldr     q19, [x9, #784]             // e3
    mov     v20.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    fmla    v18.2d, v19.2d, v0.2d
    fmla    v20.2d, v25.2d, v1.2d

    fadd    v22.2d, v12.2d, v0.2d
    fadd    v23.2d, v12.2d, v1.2d
    fsub    v24.2d, v12.2d, v22.2d
    fsub    v25.2d, v12.2d, v23.2d
    fadd    v0.2d, v24.2d, v0.2d
    fadd    v1.2d, v25.2d, v1.2d
    fmla    v0.2d, v4.2d, v18.2d
    fmla    v1.2d, v5.2d, v20.2d
    fadd    v0.2d, v22.2d, v0.2d
    fadd    v1.2d, v23.2d, v1.2d
    fmul    v0.2d, v0.2d, v2.2d
    fmul    v1.2d, v1.2d, v3.2d
    fmul    v0.2d, v0.2d, v26.2d
    fmul    v1.2d, v1.2d, v27.2d
    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 remaining elements.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Scalar fallback: d0 = x -> d0 = erfc(x), returns via x16.
// Preserves x0..x2, x9, x11, d8..d15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hi    Lsc_nan

    // |x| < 0.5
    ldr     x14, [x9, #16]              // HALF = 0.5
    cmp     x13, x14
    b.lo    Lsc_small

    // Check negative saturation: x <= -5.8635847487551684 -> 2.0.
    tbnz    x12, #63, Lsc_neg

    // Positive: x >= 27.285 -> +0.0.
    ldr     x14, [x9, #944]             // ZERO_BOUND = 27.285
    cmp     x13, x14
    b.hs    Lsc_zero

    // 0.5 <= x < 3.0 -> mid [7/7].
    fmov    d2, x13                     // a = x
    ldr     x14, [x9, #32]              // THREE = 3.0
    cmp     x13, x14
    b.lo    Lsc_mid_eval

    // 3.0 <= x < 27.285 -> tail [6/6] with split-exponent scaling (safe for subnormals!).
    fmul    d4, d2, d2                  // s_hi = a*a
    fneg    d16, d4
    fmadd   d16, d2, d2, d16            // s_lo
    fdiv    d3, d12, d4                 // w = 1/(a*a)
    ldr     d18, [x9, #592]             // p6
    ldr     d19, [x9, #688]             // q6
    ldr     d22, [x9, #576]
    ldr     d23, [x9, #672]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #560]
    ldr     d23, [x9, #656]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #544]
    ldr     d23, [x9, #640]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #528]
    ldr     d23, [x9, #624]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #512]
    ldr     d23, [x9, #608]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #496]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d12
    fmul    d19, d2, d19
    fdiv    d26, d18, d19               // erfcx(a)

    fneg    d0, d4                      // z = -s_hi
    ldr     d18, [x9, #704]             // INV_LN2
    ldr     d20, [x9, #736]             // LN2_HI
    ldr     d21, [x9, #752]             // LN2_LO
    fmul    d1, d0, d18
    frintn  d1, d1                      // k (double)
    fcvtzs  x12, d1                     // k (int64)
    fmsub   d0, d1, d20, d0
    fmsub   d0, d1, d21, d0
    fsub    d0, d0, d16                 // r
    fmul    d4, d0, d0                  // r2
    ldr     d24, [x9, #928]             // e12
    ldr     d22, [x9, #912]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #896]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #880]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #864]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #848]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #832]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #816]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #800]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #784]
    fmadd   d24, d24, d0, d22
    fmov    d22, #0.5
    fmadd   d24, d24, d0, d22
    fadd    d22, d12, d0
    fsub    d25, d12, d22
    fadd    d0, d25, d0
    fmadd   d0, d4, d24, d0
    fadd    d0, d22, d0                 // exp(r)
    fmul    d0, d0, d26                 // exp(r) * erfcx(a)

    // Split k = k1 + k2 so both 2^k1 and 2^k2 are normal doubles.
    asr     x13, x12, #1
    sub     x14, x12, x13
    add     x13, x13, #1023
    add     x14, x14, #1023
    lsl     x13, x13, #52
    lsl     x14, x14, #52
    fmov    d1, x13
    fmov    d2, x14
    fmul    d0, d0, d1
    fmul    d0, d0, d2
    br      x16

Lsc_neg:
    ldr     x14, [x9, #952]             // NEG_SAT_ABS = | -5.8635847487551684 |
    cmp     x13, x14
    b.hs    Lsc_two
    fmov    d2, x13                     // a = -x
    // For -5.8636 < x <= -0.5, compute erfc(a) (tiny) and return 2.0 - r.
    ldr     x14, [x9, #32]              // THREE = 3.0
    cmp     x13, x14
    b.hs    Lsc_neg_tail
    b       Lsc_mid_neg

Lsc_neg_tail:
    fmul    d4, d2, d2
    fneg    d16, d4
    fmadd   d16, d2, d2, d16
    fdiv    d3, d12, d4
    ldr     d18, [x9, #592]
    ldr     d19, [x9, #688]
    ldr     d22, [x9, #576]
    ldr     d23, [x9, #672]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #560]
    ldr     d23, [x9, #656]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #544]
    ldr     d23, [x9, #640]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #528]
    ldr     d23, [x9, #624]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #512]
    ldr     d23, [x9, #608]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d23
    ldr     d22, [x9, #496]
    fmadd   d18, d18, d3, d22
    fmadd   d19, d19, d3, d12
    fmul    d19, d2, d19
    fdiv    d26, d18, d19
    fneg    d0, d4
    ldr     d18, [x9, #704]
    ldr     d19, [x9, #720]
    ldr     d20, [x9, #736]
    ldr     d21, [x9, #752]
    fmadd   d4, d0, d18, d19
    fsub    d18, d4, d19
    fmov    x12, d4
    lsl     x12, x12, #52
    fmov    d4, x12
    fmsub   d0, d18, d20, d0
    fmsub   d0, d18, d21, d0
    fsub    d0, d0, d16
    fmul    d6, d0, d0
    ldr     d24, [x9, #928]
    ldr     d22, [x9, #912]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #896]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #880]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #864]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #848]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #832]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #816]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #800]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #784]
    fmadd   d24, d24, d0, d22
    fmov    d22, #0.5
    fmadd   d24, d24, d0, d22
    fadd    d22, d12, d0
    fsub    d25, d12, d22
    fadd    d0, d25, d0
    fmadd   d0, d6, d24, d0
    fadd    d0, d22, d0
    fmul    d0, d0, d4
    fmul    d0, d0, d26
    fsub    d0, d13, d0
    br      x16

Lsc_mid_eval:
    mov     x15, #0
    b       Lsc_mid_common
Lsc_mid_neg:
    mov     x15, #1
Lsc_mid_common:
    ldr     d18, [x9, #352]             // p7
    ldr     d19, [x9, #480]             // q7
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
    ldr     d22, [x9, #272]
    ldr     d23, [x9, #400]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #256]
    ldr     d23, [x9, #384]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d23
    ldr     d22, [x9, #240]
    fmadd   d18, d18, d2, d22
    fmadd   d19, d19, d2, d12
    fdiv    d26, d18, d19

    fmul    d4, d2, d2
    fneg    d16, d4
    fmadd   d16, d2, d2, d16
    fneg    d0, d4
    ldr     d18, [x9, #704]
    ldr     d19, [x9, #720]
    ldr     d20, [x9, #736]
    ldr     d21, [x9, #752]
    fmadd   d4, d0, d18, d19
    fsub    d18, d4, d19
    fmov    x12, d4
    lsl     x12, x12, #52
    fmov    d4, x12
    fmsub   d0, d18, d20, d0
    fmsub   d0, d18, d21, d0
    fsub    d0, d0, d16
    fmul    d6, d0, d0
    ldr     d24, [x9, #928]
    ldr     d22, [x9, #912]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #896]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #880]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #864]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #848]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #832]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #816]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #800]
    fmadd   d24, d24, d0, d22
    ldr     d22, [x9, #784]
    fmadd   d24, d24, d0, d22
    fmov    d22, #0.5
    fmadd   d24, d24, d0, d22
    fadd    d22, d12, d0
    fsub    d25, d12, d22
    fadd    d0, d25, d0
    fmadd   d0, d6, d24, d0
    fadd    d0, d22, d0
    fmul    d0, d0, d4
    fmul    d0, d0, d26
    cbz     x15, Lsc_ret
    fsub    d0, d13, d0
Lsc_ret:
    br      x16

Lsc_small:
    fmul    d4, d0, d0
    ldr     d24, [x9, #224]             // s8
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
    fmul    d4, d0, d4
    fmul    d2, d0, d14
    fneg    d2, d2
    fadd    d6, d12, d2
    fsub    d25, d12, d6
    fadd    d2, d25, d2
    fmul    d0, d0, d15
    fmadd   d0, d4, d24, d0
    fsub    d2, d2, d0
    fadd    d0, d6, d2
    br      x16

Lsc_two:
    fmov    d0, #2.0
    br      x16
Lsc_zero:
    movi    d0, #0
    br      x16
Lsc_nan:
    orr     x12, x12, #0x0008000000000000
    fmov    d0, x12
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff  //   0: ABS_MASK
    .quad 0x3fe0000000000000, 0x3fe0000000000000  //  16: HALF = 0.5
    .quad 0x4008000000000000, 0x4008000000000000  //  32: THREE = 3.0
    .quad 0x403a8a3d70a3d70a, 0x403a8a3d70a3d70a  //  48: TAIL_MAX = 26.54
    .quad 0x3ff20dd750429b6d, 0x3ff20dd750429b6d  //  64: C0_HI
    .quad 0x3c71ae3a914fed80, 0x3c71ae3a914fed80  //  80: C0_LO
    // small [0, 0.5] deg-8: #96..#224
    .quad 0xbfd812746b0379e7, 0xbfd812746b0379e7  //  96: s0
    .quad 0x3fbce2f21a042bcf, 0x3fbce2f21a042bcf  // 112: s1
    .quad 0xbf9b82ce31286cbc, 0xbf9b82ce31286cbc  // 128: s2
    .quad 0x3f7565bcd0d2ff6e, 0x3f7565bcd0d2ff6e  // 144: s3
    .quad 0xbf4c02db335c071d, 0xbf4c02db335c071d  // 160: s4
    .quad 0x3f1f9a2dd9e25187, 0x3f1f9a2dd9e25187  // 176: s5
    .quad 0xbeef4c2b861c2c9c, 0xbeef4c2b861c2c9c  // 192: s6
    .quad 0x3ebb7f36af42c55e, 0x3ebb7f36af42c55e  // 208: s7
    .quad 0xbe83d8e8315e4dde, 0xbe83d8e8315e4dde  // 224: s8
    // mid [0.5, 3.0] erfcx [7/7]: P #240..#352, Q #368..#480
    .quad 0x3ff00000000405fc, 0x3ff00000000405fc  // 240: p0
    .quad 0x3ff77282def20298, 0x3ff77282def20298  // 256: p1
    .quad 0x3ff13ff0b0437899, 0x3ff13ff0b0437899  // 272: p2
    .quad 0x3fde6d7485a8bf5e, 0x3fde6d7485a8bf5e  // 288: p3
    .quad 0x3fc0c14932753139, 0x3fc0c14932753139  // 304: p4
    .quad 0x3f95c3102874ed53, 0x3f95c3102874ed53  // 320: p5
    .quad 0x3f5a46d3d84f3d39, 0x3f5a46d3d84f3d39  // 336: p6
    .quad 0xbe10ee8a2eb995b0, 0xbe10ee8a2eb995b0  // 352: p7
    .quad 0x3ff0000000000000, 0x3ff0000000000000  // 368: q0 = 1.0
    .quad 0x4004c02d17bb2866, 0x4004c02d17bb2866  // 384: q1
    .quad 0x40080a1e74f1089e, 0x40080a1e74f1089e  // 400: q2
    .quad 0x4000324c955141bc, 0x4000324c955141bc  // 416: q3
    .quad 0x3feb92a1cb0c8ced, 0x3feb92a1cb0c8ced  // 432: q4
    .quad 0x3fcde0a0a938c3c0, 0x3fcde0a0a938c3c0  // 448: q5
    .quad 0x3fa34964a6370591, 0x3fa34964a6370591  // 464: q6
    .quad 0x3f67495a8313ab54, 0x3f67495a8313ab54  // 480: q7
    // tail [3.0, 27.285] a*erfcx [6/6] in w=1/a^2: P #496..#592, Q #608..#688 (q0=1.0)
    .quad 0x3fe20dd750429b6d, 0x3fe20dd750429b6d  // 496: p0
    .quad 0x402eb4d9e66082ba, 0x402eb4d9e66082ba  // 512: p1
    .quad 0x4061f71c3e327fbf, 0x4061f71c3e327fbf  // 528: p2
    .quad 0x4081a94c23bc30a2, 0x4081a94c23bc30a2  // 544: p3
    .quad 0x408c606d3813ffe4, 0x408c606d3813ffe4  // 560: p4
    .quad 0x407dcde6fe35282c, 0x407dcde6fe35282c  // 576: p5
    .quad 0x4041d3ea304fc08c, 0x4041d3ea304fc08c  // 592: p6
    .quad 0x403bb67f7aa5689f, 0x403bb67f7aa5689f  // 608: q1
    .quad 0x4070bd8ef77a6a22, 0x4070bd8ef77a6a22  // 624: q2
    .quad 0x409172f3a0c26ceb, 0x409172f3a0c26ceb  // 640: q3
    .quad 0x409f7175f26bc2ef, 0x409f7175f26bc2ef  // 656: q4
    .quad 0x40954ef23782463e, 0x40954ef23782463e  // 672: q5
    .quad 0x406c7cf8610db110, 0x406c7cf8610db110  // 688: q6
    // exp constants: #704..#928
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe  // 704: INV_LN2
    .quad 0x43380000000003ff, 0x43380000000003ff  // 720: MAGIC_BIAS
    .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000  // 736: LN2_HI
    .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6  // 752: LN2_LO
    .quad 0x3fe0000000000000, 0x3fe0000000000000  // 768: e2 = 0.5
    .quad 0x3fc555555555555d, 0x3fc555555555555d  // 784: e3
    .quad 0x3fa555555555555a, 0x3fa555555555555a  // 800: e4
    .quad 0x3f81111111110326, 0x3f81111111110326  // 816: e5
    .quad 0x3f56c16c16c09b31, 0x3f56c16c16c09b31  // 832: e6
    .quad 0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6  // 848: e7
    .quad 0x3efa01a022d9af27, 0x3efa01a022d9af27  // 864: e8
    .quad 0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d  // 880: e9
    .quad 0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1  // 896: e10
    .quad 0x3e5af5ec83abb276, 0x3e5af5ec83abb276  // 912: e11
    .quad 0x3e2235e8a2aac2ab, 0x3e2235e8a2aac2ab  // 928: e12
    .quad 0x403b48f5c28f5c29                      // 944: ZERO_BOUND = 27.285
    .quad 0x4017744f8f74e94b                      // 952: NEG_SAT_ABS = 5.8635847487551684
