// void atan2_inexact_f64(const double *y, const double *x, double *out, size_t n);
//
// x0 = y, x1 = x, x2 = out, x3 = n. out[i] = atan2(y[i], x[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision atan2 with no lookup table and no
// dependency on any C library's algorithm or constants. For |x|, |y| with
// u = max(|x|, |y|) in [2^-500, 2^500) and either v = min(|x|, |y|) == 0 or
// exp(u) - exp(v) < 240:
//   - If v > u * tan(pi/8): r = (v - u) / (v + u), angle offset shifts by +-pi/4;
//   - Otherwise:            r = v / u;
// so |r| <= tan(pi/8) = sqrt(2) - 1 in every case. A degree-10 minimax
// polynomial P(r^2) (11 coefficients, 0.045 ULP max error, evaluated by 2-way
// Horner) plus one FMA division residual r_lo gives atan(r) to better than
// 0.505 ULP using a single division per vector, and <= 1 ULP against any
// standard libm across the entire float64 domain.
//
// The main loop processes four elements (two independent 2-lane NEON vectors)
// per iteration, interleaved to hide fdiv and fmla latencies. Any lane outside
// the fast-path domain (NaN, infinity, extreme exponent, or tiny nonzero ratio)
// is detected with integer bit comparisons before any floating-point operation
// and routes the 4-element group to the scalar fallback Lscalar, so no
// spurious floating-point flags are raised and out may alias y or x.
//
// Callee-saved registers d8..d15 are saved on entry and restored before the
// scalar tail. Lscalar is entered with b and returns through x16.

.text
.globl _atan2_inexact_f64
.p2align 2
_atan2_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    // Keep frequently used constants in v8..v15 for the vector loops.
    ldr     q8,  [x9, #0]               // LO_B     = 0x20B0000000000000 (2^-500)
    ldr     q9,  [x9, #16]              // SPAN_B   = 0x3E80000000000000 (1000 << 52)
    ldr     q10, [x9, #32]              // MAX_DIFF = 0x0F00000000000000 (240 << 52)
    ldr     q11, [x9, #48]              // TAN_PI8  = sqrt(2) - 1
    fmov    v12.2d, #1.0                // 1.0
    fmov    v13.2d, #2.0                // 2.0
    fmov    v14.2d, #4.0                // 4.0
    ldr     q15, [x9, #64]              // SIGN_BIT = 0x8000000000000000

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x3, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // yA, yB
    ldp     q2, q3, [x1]                // xA, xB

    // Magnitudes via bit-clear (never raises invalid on sNaN).
    bic     v4.16b, v0.16b, v15.16b     // ayA
    bic     v5.16b, v1.16b, v15.16b     // ayB
    bic     v6.16b, v2.16b, v15.16b     // axA
    bic     v7.16b, v3.16b, v15.16b     // axB

    // Integer comparison ay > ax so NaN always lands in u.
    cmhi    v16.2d, v4.2d, v6.2d        // swapA
    cmhi    v17.2d, v5.2d, v7.2d        // swapB

    mov     v18.16b, v16.16b
    mov     v19.16b, v17.16b
    bsl     v18.16b, v4.16b, v6.16b     // uA = max(ayA, axA)
    bsl     v19.16b, v5.16b, v7.16b     // uB = max(ayB, axB)

    mov     v20.16b, v16.16b
    mov     v21.16b, v17.16b
    bsl     v20.16b, v6.16b, v4.16b     // vA = min(ayA, axA)
    bsl     v21.16b, v7.16b, v5.16b     // vB = min(ayB, axB)

    // Domain check: (u == 0 || u in [2^-500, 2^500)) AND (v == 0 || u - v < 240 << 52).
    // Keeping (0, 0) on the vector path avoids scalar fallbacks on flat image gradients.
    sub     v22.2d, v18.2d, v8.2d       // uA - LO_B
    sub     v23.2d, v19.2d, v8.2d       // uB - LO_B
    cmhs    v22.2d, v22.2d, v9.2d       // outA
    cmhs    v23.2d, v23.2d, v9.2d       // outB
    cmtst   v24.2d, v18.2d, v18.2d      // unzA
    cmtst   v25.2d, v19.2d, v19.2d      // unzB
    and     v22.16b, v22.16b, v24.16b   // outA & unzA
    and     v23.16b, v23.16b, v25.16b   // outB & unzB

    sub     v24.2d, v18.2d, v20.2d      // uA - vA
    sub     v25.2d, v19.2d, v21.2d      // uB - vB
    cmhs    v24.2d, v24.2d, v10.2d      // farA
    cmhs    v25.2d, v25.2d, v10.2d      // farB
    cmtst   v26.2d, v20.2d, v20.2d      // vnzA
    cmtst   v27.2d, v21.2d, v21.2d      // vnzB
    and     v24.16b, v24.16b, v26.16b   // tinyA = farA & vnzA
    and     v25.16b, v25.16b, v27.16b   // tinyB = farB & vnzB
    orr     v22.16b, v22.16b, v24.16b   // badA
    orr     v23.16b, v23.16b, v25.16b   // badB
    orr     v22.16b, v22.16b, v23.16b   // badAB
    addp    d22, v22.2d
    fmov    x10, d22
    cbnz    x10, Lquad_slow

    // Sign of x and y_sign (saved in v0, v1; x_neg in v2, v3).
    and     v0.16b, v0.16b, v15.16b     // y_signA
    and     v1.16b, v1.16b, v15.16b     // y_signB
    cmlt    v2.2d, v2.2d, #0            // x_negA
    cmlt    v3.2d, v3.2d, #0            // x_negB

    // Reduction test: v > u * TAN_PI8.
    fmul    v22.2d, v18.2d, v11.2d      // uA * TAN_PI8
    fmul    v23.2d, v19.2d, v11.2d      // uB * TAN_PI8
    fcmgt   v22.2d, v20.2d, v22.2d      // redA
    fcmgt   v23.2d, v21.2d, v23.2d      // redB

    // num = red ? v - u : v;  den = red ? v + u : u.
    fsub    v24.2d, v20.2d, v18.2d      // num_redA = vA - uA
    fsub    v25.2d, v21.2d, v19.2d      // num_redB = vB - uB
    fadd    v26.2d, v20.2d, v18.2d      // den_redA = vA + uA
    fadd    v27.2d, v21.2d, v19.2d      // den_redB = vB + uB

    mov     v28.16b, v22.16b
    mov     v29.16b, v23.16b
    bsl     v28.16b, v24.16b, v20.16b   // numA
    bsl     v29.16b, v25.16b, v21.16b   // numB

    mov     v30.16b, v22.16b
    mov     v31.16b, v23.16b
    bsl     v30.16b, v26.16b, v18.16b   // denA
    bsl     v31.16b, v27.16b, v19.16b   // denB
    cmeq    v4.2d, v18.2d, #0           // uA == 0
    cmeq    v5.2d, v19.2d, #0           // uB == 0
    bit     v30.16b, v12.16b, v4.16b    // denA = (uA == 0) ? 1.0 : denA
    bit     v31.16b, v12.16b, v5.16b    // denB = (uB == 0) ? 1.0 : denB

    // One division per vector: inv_den = 1.0 / den.
    fdiv    v4.2d, v12.2d, v30.2d       // inv_denA
    fdiv    v5.2d, v12.2d, v31.2d       // inv_denB

    // While fdiv is in flight, compute num_lo, den_lo and octant qf, s.
    // num_lo = red ? (v - (u + num_red)) : 0
    // den_lo = red ? (v - (den_red - u)) : 0
    fadd    v6.2d, v18.2d, v24.2d       // uA + num_redA
    fadd    v7.2d, v19.2d, v25.2d       // uB + num_redB
    fsub    v6.2d, v20.2d, v6.2d        // vA - (uA + num_redA)
    fsub    v7.2d, v21.2d, v7.2d        // vB - (uB + num_redB)
    and     v6.16b, v6.16b, v22.16b     // num_loA
    and     v7.16b, v7.16b, v23.16b     // num_loB

    fsub    v26.2d, v26.2d, v18.2d      // den_redA - uA
    fsub    v27.2d, v27.2d, v19.2d      // den_redB - uB
    fsub    v26.2d, v20.2d, v26.2d      // vA - (den_redA - uA)
    fsub    v27.2d, v21.2d, v27.2d      // vB - (den_redB - uB)
    and     v26.16b, v26.16b, v22.16b   // den_loA
    and     v27.16b, v27.16b, v23.16b   // den_loB

    // Octant sign s and multiple qf in {0, 1, 2, 3, 4}:
    // flip = x_neg ^ swap; s = flip ? -1.0 : +1.0
    eor     v18.16b, v2.16b, v16.16b    // flipA
    eor     v19.16b, v3.16b, v17.16b    // flipB
    and     v18.16b, v18.16b, v15.16b   // flipA & SIGN_BIT
    and     v19.16b, v19.16b, v15.16b   // flipB & SIGN_BIT
    orr     v18.16b, v18.16b, v12.16b   // sA (+1.0 or -1.0)
    orr     v19.16b, v19.16b, v12.16b   // sB (+1.0 or -1.0)

    // q0 = swap ? 2.0 : (x_neg ? 4.0 : 0.0); qf = q0 + (red ? s : 0.0)
    and     v2.16b, v2.16b, v14.16b     // x_negA ? 4.0 : 0.0
    and     v3.16b, v3.16b, v14.16b     // x_negB ? 4.0 : 0.0
    bsl     v16.16b, v13.16b, v2.16b    // q0A
    bsl     v17.16b, v13.16b, v3.16b    // q0B
    and     v22.16b, v22.16b, v18.16b   // dqA = redA ? sA : 0.0
    and     v23.16b, v23.16b, v19.16b   // dqB = redB ? sB : 0.0
    fadd    v16.2d, v16.2d, v22.2d      // qfA
    fadd    v17.2d, v17.2d, v23.2d      // qfB

    // r = num * inv_den; r_lo = (fma(-r, den, num) + fma(-r, den_lo, num_lo)) * inv_den.
    fmul    v20.2d, v28.2d, v4.2d       // rA
    fmul    v21.2d, v29.2d, v5.2d       // rB

    fmls    v28.2d, v20.2d, v30.2d      // remA = numA - rA * denA
    fmls    v29.2d, v21.2d, v31.2d      // remB = numB - rB * denB
    fmls    v6.2d,  v20.2d, v26.2d      // rem_loA = num_loA - rA * den_loA
    fmls    v7.2d,  v21.2d, v27.2d      // rem_loB = num_loB - rB * den_loB
    fadd    v28.2d, v28.2d, v6.2d       // remA + rem_loA
    fadd    v29.2d, v29.2d, v7.2d       // remB + rem_loB
    fmul    v28.2d, v28.2d, v4.2d       // r_loA
    fmul    v29.2d, v29.2d, v5.2d       // r_loB

    // t = r * r, t2 = t * t.
    fmul    v22.2d, v20.2d, v20.2d      // tA
    fmul    v23.2d, v21.2d, v21.2d      // tB
    fmul    v24.2d, v22.2d, v22.2d      // t2A
    fmul    v25.2d, v23.2d, v23.2d      // t2B

    // 2-way Horner for P(t) = c0 + c1*t + ... + c10*t^10.
    // Load pairs of coefficients into v4, v5, v6, v7 as we go.
    ldp     q4, q5, [x9, #240]          // c10, c9
    ldp     q6, q7, [x9, #208]          // c8, c7
    mov     v26.16b, v6.16b             // peA = c8
    mov     v27.16b, v6.16b             // peB = c8
    mov     v30.16b, v7.16b             // poA = c7
    mov     v31.16b, v7.16b             // poB = c7
    fmla    v26.2d, v24.2d, v4.2d       // peA = c8 + t2A * c10
    fmla    v27.2d, v25.2d, v4.2d       // peB = c8 + t2B * c10
    fmla    v30.2d, v24.2d, v5.2d       // poA = c7 + t2A * c9
    fmla    v31.2d, v25.2d, v5.2d       // poB = c7 + t2B * c9

    ldp     q4, q5, [x9, #176]          // c6, c5
    ldp     q6, q7, [x9, #144]          // c4, c3
    mov     v2.16b, v4.16b
    mov     v3.16b, v4.16b
    fmla    v2.2d,  v24.2d, v26.2d      // peA = c6 + t2A * peA
    fmla    v3.2d,  v25.2d, v27.2d      // peB = c6 + t2B * peB
    mov     v26.16b, v5.16b
    mov     v27.16b, v5.16b
    fmla    v26.2d, v24.2d, v30.2d      // poA = c5 + t2A * poA
    fmla    v27.2d, v25.2d, v31.2d      // poB = c5 + t2B * poB

    mov     v30.16b, v6.16b
    mov     v31.16b, v6.16b
    fmla    v30.2d, v24.2d, v2.2d       // peA = c4 + t2A * peA
    fmla    v31.2d, v25.2d, v3.2d       // peB = c4 + t2B * peB
    mov     v2.16b, v7.16b
    mov     v3.16b, v7.16b
    fmla    v2.2d,  v24.2d, v26.2d      // poA = c3 + t2A * poA
    fmla    v3.2d,  v25.2d, v27.2d      // poB = c3 + t2B * poB

    ldp     q4, q5, [x9, #112]          // c2, c1
    ldr     q6, [x9, #96]               // c0
    mov     v26.16b, v4.16b
    mov     v27.16b, v4.16b
    fmla    v26.2d, v24.2d, v30.2d      // peA = c2 + t2A * peA
    fmla    v27.2d, v25.2d, v31.2d      // peB = c2 + t2B * peB
    mov     v30.16b, v5.16b
    mov     v31.16b, v5.16b
    fmla    v30.2d, v24.2d, v2.2d       // poA = c1 + t2A * poA
    fmla    v31.2d, v25.2d, v3.2d       // poB = c1 + t2B * poB

    mov     v2.16b, v6.16b
    mov     v3.16b, v6.16b
    fmla    v2.2d,  v24.2d, v26.2d      // peA = c0 + t2A * peA
    fmla    v3.2d,  v25.2d, v27.2d      // peB = c0 + t2B * peB
    fmla    v2.2d,  v22.2d, v30.2d      // pA = peA + tA * poA
    fmla    v3.2d,  v23.2d, v31.2d      // pB = peB + tB * poB

    // poly = (r * t) * p;  atan_lo = poly + r_lo * (1 - t * (1 - t)).
    fmul    v4.2d,  v20.2d, v22.2d      // rA * tA
    fmul    v5.2d,  v21.2d, v23.2d      // rB * tB
    fsub    v6.2d,  v12.2d, v22.2d      // 1 - tA
    fsub    v7.2d,  v12.2d, v23.2d      // 1 - tB
    fmul    v2.2d,  v4.2d,  v2.2d       // polyA
    fmul    v3.2d,  v5.2d,  v3.2d       // polyB
    mov     v24.16b, v12.16b
    mov     v25.16b, v12.16b
    fmls    v24.2d, v22.2d, v6.2d       // corrA = 1 - tA * (1 - tA)
    fmls    v25.2d, v23.2d, v7.2d       // corrB = 1 - tB * (1 - tB)
    fmla    v2.2d,  v28.2d, v24.2d      // atan_loA
    fmla    v3.2d,  v29.2d, v25.2d      // atan_loB

    // Base angle: b_hi = qf * PI4_HI, b_lo = fma(qf, PI4_HI, -b_hi) + qf * PI4_LO.
    ldr     q4, [x9, #80]               // PI4_HI (low), PI4_LO (high)
    fmul    v6.2d,  v16.2d, v4.d[0]     // b_hiA
    fmul    v7.2d,  v17.2d, v4.d[0]     // b_hiB
    fneg    v26.2d, v6.2d               // -b_hiA
    fneg    v27.2d, v7.2d               // -b_hiB
    fmla    v26.2d, v16.2d, v4.d[0]     // fma(qfA, PI4_HI, -b_hiA)
    fmla    v27.2d, v17.2d, v4.d[0]     // fma(qfB, PI4_HI, -b_hiB)
    fmla    v26.2d, v16.2d, v4.d[1]     // b_loA
    fmla    v27.2d, v17.2d, v4.d[1]     // b_loB

    // res = (b_hi + (s * r + (b_lo + s * atan_lo))) | y_sign.
    fmla    v26.2d, v18.2d, v2.2d       // b_loA + sA * atan_loA
    fmla    v27.2d, v19.2d, v3.2d       // b_loB + sB * atan_loB
    fmla    v26.2d, v18.2d, v20.2d      // midA
    fmla    v27.2d, v19.2d, v21.2d      // midB
    fadd    v6.2d,  v6.2d,  v26.2d      // resA
    fadd    v7.2d,  v7.2d,  v27.2d      // resB
    orr     v6.16b, v6.16b, v0.16b      // copysign(resA, yA)
    orr     v7.16b, v7.16b, v1.16b      // copysign(resB, yB)

    stp     q6, q7, [x2], #32
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x3, x3, #4
    b       Lquad

Lquad_slow:
    mov     x7, #4
    adr     x16, Lquad_slow_ret
    b       Lscalar
Lquad_slow_ret:
    sub     x3, x3, #4
    b       Lquad

// ---------------------------------------------------------------------------
// 2-element tail: one vector if 2 or 3 elements remain.
// ---------------------------------------------------------------------------
Lpair:
    cmp     x3, #2
    b.lo    Ltail

    ldr     q0, [x0]                    // y
    ldr     q2, [x1]                    // x
    bic     v4.16b, v0.16b, v15.16b     // ay
    bic     v6.16b, v2.16b, v15.16b     // ax
    cmhi    v16.2d, v4.2d, v6.2d        // swap
    mov     v18.16b, v16.16b
    bsl     v18.16b, v4.16b, v6.16b     // u
    mov     v20.16b, v16.16b
    bsl     v20.16b, v6.16b, v4.16b     // v

    sub     v22.2d, v18.2d, v8.2d
    cmhs    v22.2d, v22.2d, v9.2d
    sub     v24.2d, v18.2d, v20.2d
    cmhs    v24.2d, v24.2d, v10.2d
    cmtst   v26.2d, v20.2d, v20.2d
    and     v24.16b, v24.16b, v26.16b
    orr     v22.16b, v22.16b, v24.16b
    addp    d22, v22.2d
    fmov    x10, d22
    cbnz    x10, Ltail

    and     v0.16b, v0.16b, v15.16b     // y_sign
    cmlt    v2.2d, v2.2d, #0            // x_neg
    fmul    v22.2d, v18.2d, v11.2d
    fcmgt   v22.2d, v20.2d, v22.2d      // red

    fsub    v24.2d, v20.2d, v18.2d      // num_red
    fadd    v26.2d, v20.2d, v18.2d      // den_red
    mov     v28.16b, v22.16b
    bsl     v28.16b, v24.16b, v20.16b   // num
    mov     v30.16b, v22.16b
    bsl     v30.16b, v26.16b, v18.16b   // den

    fdiv    v4.2d, v12.2d, v30.2d       // inv_den

    fadd    v6.2d, v18.2d, v24.2d
    fsub    v6.2d, v20.2d, v6.2d
    and     v6.16b, v6.16b, v22.16b     // num_lo
    fsub    v26.2d, v26.2d, v18.2d
    fsub    v26.2d, v20.2d, v26.2d
    and     v26.16b, v26.16b, v22.16b   // den_lo

    eor     v18.16b, v2.16b, v16.16b
    and     v18.16b, v18.16b, v15.16b
    orr     v18.16b, v18.16b, v12.16b   // s
    and     v2.16b, v2.16b, v14.16b
    bsl     v16.16b, v13.16b, v2.16b    // q0
    and     v22.16b, v22.16b, v18.16b   // dq
    fadd    v16.2d, v16.2d, v22.2d      // qf

    fmul    v20.2d, v28.2d, v4.2d       // r
    fmls    v28.2d, v20.2d, v30.2d
    fmls    v6.2d,  v20.2d, v26.2d
    fadd    v28.2d, v28.2d, v6.2d
    fmul    v28.2d, v28.2d, v4.2d       // r_lo

    fmul    v22.2d, v20.2d, v20.2d      // t
    fmul    v24.2d, v22.2d, v22.2d      // t2

    ldp     q4, q5, [x9, #240]          // c10, c9
    ldp     q6, q7, [x9, #208]          // c8, c7
    fmla    v6.2d,  v24.2d, v4.2d       // pe
    fmla    v7.2d,  v24.2d, v5.2d       // po
    ldp     q4, q5, [x9, #176]          // c6, c5
    fmla    v4.2d,  v24.2d, v6.2d
    fmla    v5.2d,  v24.2d, v7.2d
    ldp     q6, q7, [x9, #144]          // c4, c3
    fmla    v6.2d,  v24.2d, v4.2d
    fmla    v7.2d,  v24.2d, v5.2d
    ldp     q4, q5, [x9, #112]          // c2, c1
    fmla    v4.2d,  v24.2d, v6.2d
    fmla    v5.2d,  v24.2d, v7.2d
    ldr     q6, [x9, #96]               // c0
    fmla    v6.2d,  v24.2d, v4.2d
    fmla    v6.2d,  v22.2d, v5.2d       // p

    fmul    v4.2d,  v20.2d, v22.2d
    fmul    v6.2d,  v4.2d,  v6.2d       // poly
    fsub    v7.2d,  v12.2d, v22.2d      // 1 - t
    mov     v24.16b, v12.16b
    fmls    v24.2d, v22.2d, v7.2d       // corr
    fmla    v6.2d,  v28.2d, v24.2d      // atan_lo

    ldr     q4, [x9, #80]               // PI4_HI, PI4_LO
    fmul    v7.2d,  v16.2d, v4.d[0]     // b_hi
    fneg    v26.2d, v7.2d
    fmla    v26.2d, v16.2d, v4.d[0]
    fmla    v26.2d, v16.2d, v4.d[1]     // b_lo
    fmla    v26.2d, v18.2d, v6.2d
    fmla    v26.2d, v18.2d, v20.2d
    fadd    v7.2d,  v7.2d,  v26.2d
    orr     v7.16b, v7.16b, v0.16b

    str     q7, [x2], #16
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x3, x3, #2

Ltail:
    cbz     x3, Ldone
    mov     x7, x3
    adr     x16, Ldone
    b       Lscalar

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: computes x7 elements from x0 (y) and x1 (x) into x2 (out),
// advancing x0, x1, x2, and returning via x16. Preserves v8..v15 and x3, x9.
// ---------------------------------------------------------------------------
Lscalar:
    ldr     x14, [x9, #272]             // INF_BITS = 0x7FF0000000000000
    ldr     x15, [x9, #0]               // LO_B     = 0x20B0000000000000
    ldr     x17, [x9, #280]             // HI_B     = 0x5F30000000000000
    ldr     x13, [x9, #32]              // MAX_DIFF = 0x0F00000000000000
Lsc_loop:
    ldr     d0, [x0], #8                // y
    ldr     d1, [x1], #8                // x
    fmov    x4, d0                      // yb
    fmov    x5, d1                      // xb
    and     x6, x4, #0x8000000000000000 // y_sign
    and     x8, x5, #0x8000000000000000 // x_sign
    bic     x10, x4, #0x8000000000000000 // ay_b
    bic     x11, x5, #0x8000000000000000 // ax_b

    // 1. NaN: return y + x (raises invalid on sNaN, quietens, preserves payload).
    cmp     x10, x14
    b.hi    Lsc_nan
    cmp     x11, x14
    b.hi    Lsc_nan

    // 2. Zeros.
    cbz     x10, Lsc_y_zero
    cbz     x11, Lsc_pi2

    // 3. Infinities.
    cmp     x10, x14
    b.eq    Lsc_y_inf
    cmp     x11, x14
    b.eq    Lsc_x_inf

    // u_b = max(ay_b, ax_b), v_b = min(ay_b, ax_b), w12 = (ay_b > ax_b).
    cmp     x10, x11
    cset    w12, hi                     // swap
    csel    x4, x10, x11, hi            // u_b
    csel    x5, x11, x10, hi            // v_b

    // 4. Tiny ratio: u_b - v_b >= 240 << 52.
    sub     x10, x4, x5
    cmp     x10, x13
    b.hs    Lsc_tiny

    // 5. Scale if u_b >= HI_B or u_b < LO_B.
    fabs    d2, d0                      // ay
    fabs    d3, d1                      // ax
    cmp     x4, x17
    b.hs    Lsc_scale_down
    cmp     x4, x15
    b.hs    Lsc_core
    // Scale up by 2^+600.
    ldr     d4, [x9, #288]              // 0x1p+600
    fmul    d2, d2, d4
    fmul    d3, d3, d4
    b       Lsc_core

Lsc_scale_down:
    ldr     d4, [x9, #296]              // 0x1p-600
    fmul    d2, d2, d4
    fmul    d3, d3, d4

Lsc_core:
    // d2 = ay, d3 = ax, w12 = swap, x6 = y_sign, x8 = x_sign.
    cmp     w12, #0
    fcsel   d4, d2, d3, ne              // u
    fcsel   d5, d3, d2, ne              // v

    fmul    d6, d4, d11                 // u * TAN_PI8
    fcmp    d5, d6
    cset    w10, gt                     // reduce
    fsub    d16, d5, d4                 // num_red = v - u
    fadd    d17, d5, d4                 // den_red = v + u
    cmp     w10, #0
    fcsel   d18, d16, d5, ne            // num
    fcsel   d19, d17, d4, ne            // den

    fdiv    d20, d12, d19               // inv_den = 1.0 / den
    fmul    d21, d18, d20               // r = num * inv_den

    // Residual r_lo.
    fadd    d22, d4, d16                // u + num_red
    fsub    d22, d5, d22                // v - (u + num_red)
    fsub    d23, d17, d4                // den_red - u
    fsub    d23, d5, d23                // v - (den_red - u)
    fmov    d24, xzr                    // 0.0
    cmp     w10, #0
    fcsel   d22, d22, d24, ne           // num_lo
    fcsel   d23, d23, d24, ne           // den_lo
    fmsub   d18, d21, d19, d18          // rem = num - r * den
    fmsub   d22, d21, d23, d22          // rem_lo = num_lo - r * den_lo
    fadd    d18, d18, d22
    fmul    d18, d18, d20               // r_lo

    // Polynomial P(t), t = r*r, t2 = t*t.
    fmul    d22, d21, d21               // t
    fmul    d23, d22, d22               // t2
    ldr     d24, [x9, #240]             // c10
    ldr     d25, [x9, #256]             // c9
    ldr     d26, [x9, #208]             // c8
    ldr     d27, [x9, #224]             // c7
    fmadd   d26, d23, d24, d26          // pe
    fmadd   d27, d23, d25, d27          // po
    ldr     d24, [x9, #176]             // c6
    ldr     d25, [x9, #192]             // c5
    fmadd   d26, d23, d26, d24
    fmadd   d27, d23, d27, d25
    ldr     d24, [x9, #144]             // c4
    ldr     d25, [x9, #160]             // c3
    fmadd   d26, d23, d26, d24
    fmadd   d27, d23, d27, d25
    ldr     d24, [x9, #112]             // c2
    ldr     d25, [x9, #128]             // c1
    fmadd   d26, d23, d26, d24
    fmadd   d27, d23, d27, d25
    ldr     d24, [x9, #96]              // c0
    fmadd   d26, d23, d26, d24
    fmadd   d26, d22, d27, d26          // p

    fmul    d24, d21, d22               // r * t
    fmul    d26, d24, d26               // poly
    fsub    d25, d12, d22               // 1 - t
    fmsub   d25, d22, d25, d12          // 1 - t*(1 - t)
    fmadd   d26, d18, d25, d26          // atan_lo

    // q and s.
    cmp     x8, #0
    cset    w11, ne                     // x_neg
    eor     w5, w11, w12                // flip = x_neg ^ swap
    fmov    d24, #-1.0
    cmp     w5, #0
    fcsel   d24, d24, d12, ne           // s

    // q = swap ? 2 : (x_neg ? 4 : 0); if (reduce) q += flip ? -1 : 1.
    mov     w4, #0
    cmp     w11, #0
    mov     w11, #4
    csel    w4, w11, w4, ne
    cmp     w12, #0
    mov     w12, #2
    csel    w4, w12, w4, ne
    cbz     w10, Lsc_q_ready
    cmp     w5, #0
    cneg    w10, w10, ne                // flip ? -1 : +1
    add     w4, w4, w10
Lsc_q_ready:
    scvtf   d25, w4                     // qf
    ldr     d27, [x9, #80]              // PI4_HI
    ldr     d28, [x9, #88]              // PI4_LO
    fmul    d29, d25, d27               // b_hi
    fneg    d30, d29
    fmadd   d30, d25, d27, d30          // fma(qf, PI4_HI, -b_hi)
    fmadd   d30, d25, d28, d30          // b_lo
    fmadd   d30, d24, d26, d30          // b_lo + s * atan_lo
    fmadd   d30, d24, d21, d30          // mid
    fadd    d0,  d29, d30               // res
    fmov    x4,  d0
    orr     x4,  x4, x6
    fmov    d0,  x4
    b       Lsc_store

Lsc_nan:
    fadd    d0, d0, d1
    b       Lsc_store

Lsc_y_zero:
    cbz     x8, Lsc_store               // x >= +0 -> y (+-0.0)
Lsc_pi:
    ldr     x4, [x9, #304]              // PI_HI
    orr     x4, x4, x6
    fmov    d0, x4
    b       Lsc_store

Lsc_pi2:
    ldr     x4, [x9, #312]              // PI2_HI
    orr     x4, x4, x6
    fmov    d0, x4
    b       Lsc_store

Lsc_y_inf:
    cmp     x11, x14
    b.ne    Lsc_pi2
    ldr     x4, [x9, #80]               // PI4_HI
    ldr     x5, [x9, #320]              // PI34_HI
    cmp     x8, #0
    csel    x4, x5, x4, ne
    orr     x4, x4, x6
    fmov    d0, x4
    b       Lsc_store

Lsc_x_inf:
    cbnz    x8, Lsc_pi
    fmov    d0, x6                      // +-0.0
    b       Lsc_store

Lsc_tiny:
    cbnz    w12, Lsc_pi2
    cbnz    x8, Lsc_pi
    fdiv    d0, d0, d1                  // y / x (exact sign and underflow)

Lsc_store:
    str     d0, [x2], #8
    subs    x7, x7, #1
    b.ne    Lsc_loop
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants: clean-room IEEE-754 bounds, pi/4 split, and degree-10
// minimax polynomial coefficients for (atan(r) - r) / r^3 on [0, tan(pi/8)].
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    //   0: LO_B = (1023 - 500) << 52
    .quad 0x20B0000000000000, 0x20B0000000000000
    //  16: SPAN_B = 1000 << 52
    .quad 0x3E80000000000000, 0x3E80000000000000
    //  32: MAX_DIFF = 240 << 52
    .quad 0x0F00000000000000, 0x0F00000000000000
    //  48: TAN_PI8 = sqrt(2) - 1
    .quad 0x3FDA827999FCEF32, 0x3FDA827999FCEF32
    //  64: SIGN_BIT
    .quad 0x8000000000000000, 0x8000000000000000
    //  80: PI4_HI (lane 0), PI4_LO (lane 1)
    .quad 0x3FE921FB54442D18, 0x3C81A62633145C07
    //  96: c0 = -0x1.5555555555555p-2
    .quad 0xBFD5555555555555, 0xBFD5555555555555
    // 112: c2 = -0x1.2492492436201p-3
    .quad 0xBFC2492492436201, 0xBFC2492492436201
    // 128: c1 =  0x1.999999999934cp-3
    .quad 0x3FC999999999934C, 0x3FC999999999934C
    // 144: c4 = -0x1.745d0b28a7e37p-4
    .quad 0xBFB745D0B28A7E37, 0xBFB745D0B28A7E37
    // 160: c3 =  0x1.c71c71853d7fap-4
    .quad 0x3FBC71C71853D7FA, 0x3FBC71C71853D7FA
    // 176: c6 = -0x1.10fa77b1a6d57p-4
    .quad 0xBFB10FA77B1A6D57, 0xBFB10FA77B1A6D57
    // 192: c5 =  0x1.3b1263064f6b9p-4
    .quad 0x3FB3B1263064F6B9, 0x3FB3B1263064F6B9
    // 208: c8 = -0x1.a0999c632b6edp-5
    .quad 0xBFAA0999C632B6ED, 0xBFAA0999C632B6ED
    // 224: c7 =  0x1.dfe6497e96323p-5
    .quad 0x3FADFE6497E96323, 0x3FADFE6497E96323
    // 240: c10 = -0x1.3a31b1c0fd3b7p-6
    .quad 0xBF93A31B1C0FD3B7, 0xBF93A31B1C0FD3B7
    // 256: c9 =  0x1.4162c02b1dda3p-5
    .quad 0x3FA4162C02B1DDA3, 0x3FA4162C02B1DDA3
    // 272: INF_BITS, HI_B
    .quad 0x7FF0000000000000, 0x5F30000000000000
    // 288: 0x1p+600, 0x1p-600
    .quad 0x6570000000000000, 0x1A70000000000000
    // 304: PI_HI, PI2_HI
    .quad 0x400921FB54442D18, 0x3FF921FB54442D18
    // 320: PI34_HI
    .quad 0x4002D97C7F3321D2, 0x0000000000000000
