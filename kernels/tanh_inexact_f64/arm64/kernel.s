// void tanh_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = tanh(x[i]) within 1 ULP.
//
// Clean-room table-free IEEE-754 double-precision hyperbolic tangent with
// pre-FP integer masking (zero flags on sNaN and subnormals, matching NumPy
// on both ARM64 macOS and x86-64 Linux):
//   - is_nan:  bits | 0x0008000000000000 (integer quiet, zero flags)
//   - tiny:    |x| < 2^-28  -> x (preserves +-0.0 and subnormals)
//   - sat:     |x| >= 19.061547465398498 -> +-1.0 (incl +-inf)
//   - small:   2^-28 <= |x| < 0.75 -> a + a^3 * P5(a^2) / Q5(a^2)  (Pade [5/5])
//   - medium:  0.75 <= |x| < 19.062 -> 1 - 2 / (exp(2*a) + 1)      (deg-13 exp)
//
// Main loop processes 4 elements (two independent 2-lane NEON vectors) with
// region fast paths when all 4 lanes are strictly small or strictly medium,
// and an interleaved dual path for mixed/special quads. Out may alias x.

.text
.globl _tanh_inexact_f64
.p2align 2
_tanh_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // TINY_B   = 2^-28 (0x3e30000000000000)
    ldr     q10, [x9, #32]              // SAT_B    = 19.061547465398498
    ldr     q11, [x9, #48]              // INF_BITS = 0x7ff0000000000000
    ldr     q12, [x9, #64]              // SW_B     = 0.75 (0x3fe8000000000000)
    fmov    v13.2d, #1.0                // 1.0
    fmov    v14.2d, #2.0                // 2.0

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // orig xA, xB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|

    // Classify in integer registers BEFORE any FP instruction.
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
    orr     v22.16b, v20.16b, v21.16b   // any nan/tiny/sat?
    umaxp   v22.4s, v22.4s, v22.4s
    fmov    x10, d22
    cbnz    x10, Lquad_both

    // All 4 lanes are strictly in [2^-28, SAT_B).
    cmhs    v4.2d, v2.2d, v12.2d        // is_medA
    cmhs    v5.2d, v3.2d, v12.2d        // is_medB
    orr     v6.16b, v4.16b, v5.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbz     x10, Lquad_small

    and     v6.16b, v4.16b, v5.16b
    mvn     v6.16b, v6.16b
    umaxp   v6.4s, v6.4s, v6.4s
    fmov    x10, d6
    cbnz    x10, Lquad_both_clean

// All 4 lanes in [0.75, SAT_B): pure interleaved deg-13 exp(2*a) + 1 - 2/(ex+1).
Lquad_med:
    bic     v16.16b, v0.16b, v8.16b     // signA
    bic     v17.16b, v1.16b, v8.16b     // signB
    fadd    v0.2d, v2.2d, v2.2d         // zA = 2*aA
    fadd    v1.2d, v3.2d, v3.2d         // zB = 2*aB
    ldr     q18, [x9, #256]             // INV_LN2
    ldr     q19, [x9, #272]             // MAGIC_BIAS
    ldr     q20, [x9, #288]             // LN2_HI
    ldr     q21, [x9, #304]             // LN2_LO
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
    fmls    v0.2d, v4.2d, v21.2d        // rA
    fmls    v1.2d, v5.2d, v21.2d        // rB
    fmul    v4.2d, v0.2d, v0.2d         // r2A
    fmul    v5.2d, v1.2d, v1.2d         // r2B

    // Interleaved 2-way Horner for deg-13 exp(r)
    ldr     q22, [x9, #464]             // e12
    ldr     q23, [x9, #480]             // e13
    ldr     q18, [x9, #432]             // e10
    ldr     q19, [x9, #448]             // e11
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v23.2d, v5.2d

    ldr     q22, [x9, #400]             // e8
    ldr     q23, [x9, #416]             // e9
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    ldr     q18, [x9, #368]             // e6
    ldr     q19, [x9, #384]             // e7
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    ldr     q22, [x9, #336]             // e4
    ldr     q23, [x9, #352]             // e5
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    fmov    v18.2d, #0.5                // e2
    ldr     q19, [x9, #320]             // e3
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    fmla    v18.2d, v19.2d, v0.2d       // pA
    fmla    v20.2d, v21.2d, v1.2d       // pB

    // FastTwoSum(1.0, r) + r2*p, scale, then 1 - 2/(ex + 1).
    fadd    v22.2d, v13.2d, v0.2d       // shA
    fadd    v23.2d, v13.2d, v1.2d       // shB
    fsub    v24.2d, v13.2d, v22.2d
    fsub    v25.2d, v13.2d, v23.2d
    fadd    v0.2d, v24.2d, v0.2d        // slA
    fadd    v1.2d, v25.2d, v1.2d        // slB
    fmla    v0.2d, v4.2d, v18.2d
    fmla    v1.2d, v5.2d, v20.2d
    fadd    v0.2d, v22.2d, v0.2d        // exp(rA)
    fadd    v1.2d, v23.2d, v1.2d        // exp(rB)
    fmul    v0.2d, v0.2d, v2.2d         // exp(2aA)
    fmul    v1.2d, v1.2d, v3.2d         // exp(2aB)
    fadd    v0.2d, v0.2d, v13.2d        // exp(2aA) + 1
    fadd    v1.2d, v1.2d, v13.2d        // exp(2aB) + 1
    fdiv    v0.2d, v14.2d, v0.2d
    fdiv    v1.2d, v14.2d, v1.2d
    fsub    v0.2d, v13.2d, v0.2d
    fsub    v1.2d, v13.2d, v1.2d
    orr     v0.16b, v0.16b, v16.16b
    orr     v1.16b, v1.16b, v17.16b
    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// All 4 lanes in [2^-28, 0.75): pure interleaved Pade [5/5] rational.
Lquad_small:
    bic     v16.16b, v0.16b, v8.16b     // signA
    bic     v17.16b, v1.16b, v8.16b     // signB
    fmul    v4.2d, v2.2d, v2.2d         // tA = a^2
    fmul    v5.2d, v3.2d, v3.2d         // tB = b^2

    ldr     q22, [x9, #160]             // p5
    ldr     q23, [x9, #240]             // q5
    ldr     q18, [x9, #144]             // p4
    ldr     q19, [x9, #224]             // q4
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v23.2d, v5.2d

    ldr     q22, [x9, #128]             // p3
    ldr     q23, [x9, #208]             // q3
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    ldr     q18, [x9, #112]             // p2
    ldr     q19, [x9, #192]             // q2
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    ldr     q22, [x9, #96]              // p1
    ldr     q23, [x9, #176]             // q1
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    ldr     q18, [x9, #80]              // p0
    mov     v19.16b, v13.16b            // q0 = 1.0
    mov     v20.16b, v18.16b
    mov     v21.16b, v13.16b
    fmla    v18.2d, v22.2d, v4.2d       // P(tA)
    fmla    v20.2d, v24.2d, v5.2d       // P(tB)
    fmla    v19.2d, v23.2d, v4.2d       // Q(tA)
    fmla    v21.2d, v25.2d, v5.2d       // Q(tB)

    fdiv    v18.2d, v18.2d, v19.2d      // P/Q A
    fdiv    v20.2d, v20.2d, v21.2d      // P/Q B
    fmul    v4.2d, v2.2d, v4.2d         // a^3
    fmul    v5.2d, v3.2d, v5.2d         // b^3
    fmla    v2.2d, v4.2d, v18.2d
    fmla    v3.2d, v5.2d, v20.2d
    orr     v2.16b, v2.16b, v16.16b
    orr     v3.16b, v3.16b, v17.16b
    stp     q2, q3, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

// Mixed/special quad: mask unsafe lanes to 0, run both interleaved, blend.
Lquad_both:
    bic     v2.16b, v2.16b, v20.16b     // safe aA
    bic     v3.16b, v3.16b, v21.16b     // safe aB
Lquad_both_clean:
    // Save orig xA, xB in v0, v1; safe aA, aB in v2, v3.
    // 1) Pade [5/5] -> res_small in v16, v17
    fmul    v4.2d, v2.2d, v2.2d         // tA
    fmul    v5.2d, v3.2d, v3.2d         // tB
    ldr     q22, [x9, #160]             // p5
    ldr     q23, [x9, #240]             // q5
    ldr     q18, [x9, #144]             // p4
    ldr     q19, [x9, #224]             // q4
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v23.2d, v5.2d
    ldr     q22, [x9, #128]             // p3
    ldr     q23, [x9, #208]             // q3
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    ldr     q18, [x9, #112]             // p2
    ldr     q19, [x9, #192]             // q2
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d
    ldr     q22, [x9, #96]              // p1
    ldr     q23, [x9, #176]             // q1
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v24.2d, v20.2d, v5.2d
    fmla    v23.2d, v19.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d
    ldr     q18, [x9, #80]              // p0
    mov     v19.16b, v13.16b            // q0 = 1.0
    mov     v20.16b, v18.16b
    mov     v21.16b, v13.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v20.2d, v24.2d, v5.2d
    fmla    v19.2d, v23.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d
    fdiv    v18.2d, v18.2d, v19.2d
    fdiv    v20.2d, v20.2d, v21.2d
    fmul    v4.2d, v2.2d, v4.2d
    fmul    v5.2d, v3.2d, v5.2d
    mov     v16.16b, v2.16b
    mov     v17.16b, v3.16b
    fmla    v16.2d, v4.2d, v18.2d       // res_smallA
    fmla    v17.2d, v5.2d, v20.2d       // res_smallB

    // 2) deg-13 exp(2*a) + 1 - 2/(ex + 1) -> res_med in v26, v27
    fadd    v2.2d, v2.2d, v2.2d         // zA
    fadd    v3.2d, v3.2d, v3.2d         // zB
    ldr     q18, [x9, #256]             // INV_LN2
    ldr     q19, [x9, #272]             // MAGIC_BIAS
    ldr     q20, [x9, #288]             // LN2_HI
    ldr     q21, [x9, #304]             // LN2_LO
    mov     v4.16b, v19.16b
    mov     v5.16b, v19.16b
    fmla    v4.2d, v2.2d, v18.2d        // k_magicA
    fmla    v5.2d, v3.2d, v18.2d        // k_magicB
    fsub    v6.2d, v4.2d, v19.2d        // kA
    fsub    v7.2d, v5.2d, v19.2d        // kB
    shl     v4.2d, v4.2d, #52           // scaleA
    shl     v5.2d, v5.2d, #52           // scaleB
    fmls    v2.2d, v6.2d, v20.2d
    fmls    v3.2d, v7.2d, v20.2d
    fmls    v2.2d, v6.2d, v21.2d        // rA
    fmls    v3.2d, v7.2d, v21.2d        // rB
    fmul    v6.2d, v2.2d, v2.2d         // r2A
    fmul    v7.2d, v3.2d, v3.2d         // r2B
    ldr     q22, [x9, #464]             // e12
    ldr     q23, [x9, #480]             // e13
    ldr     q18, [x9, #432]             // e10
    ldr     q19, [x9, #448]             // e11
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v22.2d, v7.2d
    fmla    v19.2d, v23.2d, v6.2d
    fmla    v21.2d, v23.2d, v7.2d
    ldr     q22, [x9, #400]             // e8
    ldr     q23, [x9, #416]             // e9
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v6.2d
    fmla    v24.2d, v20.2d, v7.2d
    fmla    v23.2d, v19.2d, v6.2d
    fmla    v25.2d, v21.2d, v7.2d
    ldr     q18, [x9, #368]             // e6
    ldr     q19, [x9, #384]             // e7
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v24.2d, v7.2d
    fmla    v19.2d, v23.2d, v6.2d
    fmla    v21.2d, v25.2d, v7.2d
    ldr     q22, [x9, #336]             // e4
    ldr     q23, [x9, #352]             // e5
    mov     v24.16b, v22.16b
    mov     v25.16b, v23.16b
    fmla    v22.2d, v18.2d, v6.2d
    fmla    v24.2d, v20.2d, v7.2d
    fmla    v23.2d, v19.2d, v6.2d
    fmla    v25.2d, v21.2d, v7.2d
    fmov    v18.2d, #0.5                // e2
    ldr     q19, [x9, #320]             // e3
    mov     v20.16b, v18.16b
    mov     v21.16b, v19.16b
    fmla    v18.2d, v22.2d, v6.2d
    fmla    v20.2d, v24.2d, v7.2d
    fmla    v19.2d, v23.2d, v6.2d
    fmla    v21.2d, v25.2d, v7.2d
    fmla    v18.2d, v19.2d, v2.2d
    fmla    v20.2d, v21.2d, v3.2d
    fadd    v22.2d, v13.2d, v2.2d       // shA
    fadd    v23.2d, v13.2d, v3.2d       // shB
    fsub    v24.2d, v13.2d, v22.2d
    fsub    v25.2d, v13.2d, v23.2d
    fadd    v2.2d, v24.2d, v2.2d
    fadd    v3.2d, v25.2d, v3.2d
    fmla    v2.2d, v6.2d, v18.2d
    fmla    v3.2d, v7.2d, v20.2d
    fadd    v2.2d, v22.2d, v2.2d
    fadd    v3.2d, v23.2d, v3.2d
    fmul    v2.2d, v2.2d, v4.2d
    fmul    v3.2d, v3.2d, v5.2d
    fadd    v2.2d, v2.2d, v13.2d
    fadd    v3.2d, v3.2d, v13.2d
    fdiv    v2.2d, v14.2d, v2.2d
    fdiv    v3.2d, v14.2d, v3.2d
    fsub    v26.2d, v13.2d, v2.2d       // res_medA
    fsub    v27.2d, v13.2d, v3.2d       // res_medB

    // 3) Re-derive exact integer masks from orig xA, xB and blend.
    bic     v18.16b, v0.16b, v8.16b     // signA
    bic     v19.16b, v1.16b, v8.16b     // signB
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|
    cmhs    v4.2d, v2.2d, v12.2d        // is_medA
    cmhs    v5.2d, v3.2d, v12.2d        // is_medB
    bsl     v4.16b, v26.16b, v16.16b
    bsl     v5.16b, v27.16b, v17.16b
    cmhs    v6.2d, v2.2d, v10.2d        // satA
    cmhs    v7.2d, v3.2d, v10.2d        // satB
    bsl     v6.16b, v13.16b, v4.16b
    bsl     v7.16b, v13.16b, v5.16b
    orr     v6.16b, v6.16b, v18.16b
    orr     v7.16b, v7.16b, v19.16b
    cmhi    v4.2d, v9.2d, v2.2d         // tinyA
    cmhi    v5.2d, v9.2d, v3.2d         // tinyB
    bsl     v4.16b, v0.16b, v6.16b
    bsl     v5.16b, v1.16b, v7.16b
    cmhi    v6.2d, v2.2d, v11.2d        // is_nanA
    cmhi    v7.2d, v3.2d, v11.2d        // is_nanB
    ldr     q16, [x9, #496]             // QNAN_BIT
    orr     v0.16b, v0.16b, v16.16b
    orr     v1.16b, v1.16b, v16.16b
    bsl     v6.16b, v0.16b, v4.16b
    bsl     v7.16b, v1.16b, v5.16b

    stp     q6, q7, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

.p2align 4
Lpair:
    cmp     x2, #2
    b.lo    Ltail

    ldr     q0, [x0]
    bic     v1.16b, v0.16b, v8.16b
    and     v2.16b, v0.16b, v8.16b
    cmhi    v3.2d, v2.2d, v11.2d        // is_nan
    cmhi    v4.2d, v9.2d, v2.2d         // tiny
    cmhs    v5.2d, v2.2d, v10.2d        // sat
    cmhs    v6.2d, v2.2d, v12.2d        // is_med
    orr     v7.16b, v4.16b, v5.16b
    bic     v2.16b, v2.16b, v7.16b      // safe a

    // Pade [5/5] -> v15
    fmul    v16.2d, v2.2d, v2.2d
    ldr     q22, [x9, #160]
    ldr     q23, [x9, #240]
    ldr     q18, [x9, #144]
    ldr     q19, [x9, #224]
    fmla    v18.2d, v22.2d, v16.2d
    fmla    v19.2d, v23.2d, v16.2d
    ldr     q22, [x9, #128]
    ldr     q23, [x9, #208]
    fmla    v22.2d, v18.2d, v16.2d
    fmla    v23.2d, v19.2d, v16.2d
    ldr     q18, [x9, #112]
    ldr     q19, [x9, #192]
    fmla    v18.2d, v22.2d, v16.2d
    fmla    v19.2d, v23.2d, v16.2d
    ldr     q22, [x9, #96]
    ldr     q23, [x9, #176]
    fmla    v22.2d, v18.2d, v16.2d
    fmla    v23.2d, v19.2d, v16.2d
    ldr     q18, [x9, #80]
    mov     v19.16b, v13.16b
    fmla    v18.2d, v22.2d, v16.2d
    fmla    v19.2d, v23.2d, v16.2d
    fdiv    v18.2d, v18.2d, v19.2d
    fmul    v16.2d, v2.2d, v16.2d
    mov     v15.16b, v2.16b
    fmla    v15.2d, v16.2d, v18.2d

    // deg-13 exp(2*a) + 1 - 2/(ex+1) -> v22
    fadd    v16.2d, v2.2d, v2.2d
    ldr     q18, [x9, #256]
    ldr     q19, [x9, #272]
    ldr     q20, [x9, #288]
    ldr     q21, [x9, #304]
    mov     v17.16b, v19.16b
    fmla    v17.2d, v16.2d, v18.2d
    fsub    v18.2d, v17.2d, v19.2d
    shl     v17.2d, v17.2d, #52
    fmls    v16.2d, v18.2d, v20.2d
    fmls    v16.2d, v18.2d, v21.2d
    fmul    v18.2d, v16.2d, v16.2d
    ldr     q22, [x9, #464]
    ldr     q23, [x9, #480]
    ldr     q24, [x9, #432]
    ldr     q25, [x9, #448]
    fmla    v24.2d, v22.2d, v18.2d
    fmla    v25.2d, v23.2d, v18.2d
    ldr     q22, [x9, #400]
    ldr     q23, [x9, #416]
    fmla    v22.2d, v24.2d, v18.2d
    fmla    v23.2d, v25.2d, v18.2d
    ldr     q24, [x9, #368]
    ldr     q25, [x9, #384]
    fmla    v24.2d, v22.2d, v18.2d
    fmla    v25.2d, v23.2d, v18.2d
    ldr     q22, [x9, #336]
    ldr     q23, [x9, #352]
    fmla    v22.2d, v24.2d, v18.2d
    fmla    v23.2d, v25.2d, v18.2d
    fmov    v24.2d, #0.5
    ldr     q25, [x9, #320]
    fmla    v24.2d, v22.2d, v18.2d
    fmla    v25.2d, v23.2d, v18.2d
    fmla    v24.2d, v25.2d, v16.2d
    fadd    v22.2d, v13.2d, v16.2d
    fsub    v25.2d, v13.2d, v22.2d
    fadd    v25.2d, v25.2d, v16.2d
    fmla    v25.2d, v18.2d, v24.2d
    fadd    v22.2d, v22.2d, v25.2d
    fmul    v22.2d, v22.2d, v17.2d
    fadd    v22.2d, v22.2d, v13.2d
    fdiv    v22.2d, v14.2d, v22.2d
    fsub    v22.2d, v13.2d, v22.2d

    bsl     v6.16b, v22.16b, v15.16b
    bsl     v5.16b, v13.16b, v6.16b
    orr     v5.16b, v5.16b, v1.16b
    bsl     v4.16b, v0.16b, v5.16b
    ldr     q16, [x9, #496]
    orr     v0.16b, v0.16b, v16.16b
    bsl     v3.16b, v0.16b, v4.16b

    str     q3, [x1], #16
    add     x0, x0, #16
    sub     x2, x2, #2

Ltail:
    cbz     x2, Ldone
    ldr     d0, [x0]
    bic     v1.16b, v0.16b, v8.16b
    and     v2.16b, v0.16b, v8.16b
    cmhi    v3.2d, v2.2d, v11.2d
    cmhi    v4.2d, v9.2d, v2.2d
    cmhs    v5.2d, v2.2d, v10.2d
    cmhs    v6.2d, v2.2d, v12.2d
    orr     v7.16b, v4.16b, v5.16b
    bic     v2.16b, v2.16b, v7.16b

    fmul    d16, d2, d2
    ldr     d22, [x9, #160]
    ldr     d23, [x9, #240]
    ldr     d18, [x9, #144]
    ldr     d19, [x9, #224]
    fmadd   d18, d22, d16, d18
    fmadd   d19, d23, d16, d19
    ldr     d22, [x9, #128]
    ldr     d23, [x9, #208]
    fmadd   d22, d18, d16, d22
    fmadd   d23, d19, d16, d23
    ldr     d18, [x9, #112]
    ldr     d19, [x9, #192]
    fmadd   d18, d22, d16, d18
    fmadd   d19, d23, d16, d19
    ldr     d22, [x9, #96]
    ldr     d23, [x9, #176]
    fmadd   d22, d18, d16, d22
    fmadd   d23, d19, d16, d23
    ldr     d18, [x9, #80]
    fmov    d19, #1.0
    fmadd   d18, d22, d16, d18
    fmadd   d19, d23, d16, d19
    fdiv    d18, d18, d19
    fmul    d16, d2, d16
    fmadd   d15, d16, d18, d2

    fadd    d16, d2, d2
    ldr     d18, [x9, #256]
    ldr     d19, [x9, #272]
    ldr     d20, [x9, #288]
    ldr     d21, [x9, #304]
    fmadd   d17, d16, d18, d19
    fsub    d18, d17, d19
    fmov    x10, d17
    lsl     x10, x10, #52
    fmov    d17, x10
    fmsub   d16, d18, d20, d16
    fmsub   d16, d18, d21, d16
    fmul    d18, d16, d16
    ldr     d22, [x9, #464]
    ldr     d23, [x9, #480]
    ldr     d24, [x9, #432]
    ldr     d25, [x9, #448]
    fmadd   d24, d22, d18, d24
    fmadd   d25, d23, d18, d25
    ldr     d22, [x9, #400]
    ldr     d23, [x9, #416]
    fmadd   d22, d24, d18, d22
    fmadd   d23, d25, d18, d23
    ldr     d24, [x9, #368]
    ldr     d25, [x9, #384]
    fmadd   d24, d22, d18, d24
    fmadd   d25, d23, d18, d25
    ldr     d22, [x9, #336]
    ldr     d23, [x9, #352]
    fmadd   d22, d24, d18, d22
    fmadd   d23, d25, d18, d23
    fmov    d24, #0.5
    ldr     d25, [x9, #320]
    fmadd   d24, d22, d18, d24
    fmadd   d25, d23, d18, d25
    fmadd   d24, d25, d16, d24
    fadd    d22, d13, d16
    fsub    d25, d13, d22
    fadd    d25, d25, d16
    fmadd   d25, d18, d24, d25
    fadd    d22, d22, d25
    fmul    d22, d22, d17
    fadd    d22, d22, d13
    fdiv    d22, d14, d22
    fsub    d22, d13, d22

    bsl     v6.16b, v22.16b, v15.16b
    bsl     v5.16b, v13.16b, v6.16b
    orr     v5.16b, v5.16b, v1.16b
    bsl     v4.16b, v0.16b, v5.16b
    ldr     q16, [x9, #496]
    orr     v0.16b, v0.16b, v16.16b
    bsl     v3.16b, v0.16b, v4.16b
    str     d3, [x1]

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
    .quad 0x40330fc1931f09ca, 0x40330fc1931f09ca  //  32: SAT_B  = 19.061547465398498
    .quad 0x7ff0000000000000, 0x7ff0000000000000  //  48: INF_BITS
    .quad 0x3fe8000000000000, 0x3fe8000000000000  //  64: SW_B = 0.75
    .quad 0xbfd5555555555555, 0xbfd5555555555555  //  80: p0
    .quad 0xbf9a7cf9c57dfccf, 0xbf9a7cf9c57dfccf  //  96: p1
    .quad 0xbf418b0bdf9ff546, 0xbf418b0bdf9ff546  // 112: p2
    .quad 0xbecf15d1abafa523, 0xbecf15d1abafa523  // 128: p3
    .quad 0xbe3ee5ed48b22a94, 0xbe3ee5ed48b22a94  // 144: p4
    .quad 0xbd2af8e50a449197, 0xbd2af8e50a449197  // 160: p5
    .quad 0x3fde91086ea13900, 0x3fde91086ea13900  // 176: q1
    .quad 0x3f9f7ae26e67a8c1, 0x3f9f7ae26e67a8c1  // 192: q2
    .quad 0x3f4358b54dfb2355, 0x3f4358b54dfb2355  // 208: q3
    .quad 0x3ed0670f107dc801, 0x3ed0670f107dc801  // 224: q4
    .quad 0x3e3f84201c11e3c0, 0x3e3f84201c11e3c0  // 240: q5
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe  // 256: INV_LN2
    .quad 0x43380000000003ff, 0x43380000000003ff  // 272: MAGIC_BIAS = 1.5*2^52 + 1023
    .quad 0x3fe62e42fefa3000, 0x3fe62e42fefa3000  // 288: LN2_HI (Cody-Waite 42-bit)
    .quad 0x3d53de6af278ece6, 0x3d53de6af278ece6  // 304: LN2_LO
    .quad 0x3fc5555555555555, 0x3fc5555555555555  // 320: e3 = 1/3!
    .quad 0x3fa5555555555555, 0x3fa5555555555555  // 336: e4 = 1/4!
    .quad 0x3f81111111111111, 0x3f81111111111111  // 352: e5 = 1/5!
    .quad 0x3f56c16c16c16c17, 0x3f56c16c16c16c17  // 368: e6 = 1/6!
    .quad 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a  // 384: e7 = 1/7!
    .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a  // 400: e8 = 1/8!
    .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734  // 416: e9 = 1/9!
    .quad 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c  // 432: e10 = 1/10!
    .quad 0x3e5ae64567f544e4, 0x3e5ae64567f544e4  // 448: e11 = 1/11!
    .quad 0x3e21eed8eff8d898, 0x3e21eed8eff8d898  // 464: e12 = 1/12!
    .quad 0x3de6124613a86d09, 0x3de6124613a86d09  // 480: e13 = 1/13!
    .quad 0x0008000000000000, 0x0008000000000000  // 496: QNAN_BIT
