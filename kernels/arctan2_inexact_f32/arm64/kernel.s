// void arctan2_inexact_f32(const float *y, const float *x, float *out, size_t n);
//
// x0 = y, x1 = x, x2 = out, x3 = n. out[i] = atan2(y[i], x[i]) within 1 ULP
// of exact (<= 2 ULP vs NumPy on macOS ARM64).
//
// Clean-room IEEE-754 single-precision atan2 with no lookup table and no
// dependency on any C library. Mirrors atan2_inexact_f64:
//   - Fast path: u = max(|y|, |x|), v = min(|y|, |x|) via integer compare so
//     NaN always lands in u; fast iff (u == 0 || u in [2^-60, 2^60)) and
//     (v == 0 || exp(u) - exp(v) < 30).
//   - Octant reduction at tan(pi/8) = sqrt(2) - 1, single fdiv, 1-FMA residual
//     r_lo, degree-9 odd minimax polynomial in t = r^2 via 2-way Horner,
//     reconstructed with PI4_HI + PI4_LO and sign(y).
//   - Slow path: NaN -> y + x (FE_INVALID on sNaN), ±inf -> exact IEEE quadrant
//     angles (no flags), finite extreme/tiny ratios -> promote to float64,
//     compute atan2 in double, narrow via fcvt (exact subnormals + FE_UNDERFLOW).

.text
.globl _arctan2_inexact_f32
.p2align 2
_arctan2_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // LO_B     = 0x21800000 (2^-60)
    ldr     q9,  [x9, #16]              // SPAN_B   = 0x3c000000 (120 << 23)
    ldr     q10, [x9, #32]              // MAX_DIFF = 0x0f000000 (30 << 23)
    ldr     q11, [x9, #48]              // TAN_PI8  = 0x3ed413cd
    fmov    v12.4s, #1.0                // 1.0f
    fmov    v13.4s, #2.0                // 2.0f
    fmov    v14.4s, #4.0                // 4.0f
    ldr     q15, [x9, #64]              // SIGN_BIT = 0x80000000

// ---------------------------------------------------------------------------
// Main loop: 8 elements (two 4-lane NEON vectors) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lvec8:
    cmp     x3, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // yA, yB
    ldp     q2, q3, [x1]                // xA, xB

    bic     v4.16b, v0.16b, v15.16b     // ayA
    bic     v5.16b, v1.16b, v15.16b     // ayB
    bic     v6.16b, v2.16b, v15.16b     // axA
    bic     v7.16b, v3.16b, v15.16b     // axB

    cmhi    v16.4s, v4.4s, v6.4s        // swapA = (ayA > axA)
    cmhi    v17.4s, v5.4s, v7.4s        // swapB
    mov     v18.16b, v16.16b
    mov     v19.16b, v17.16b
    bsl     v18.16b, v4.16b, v6.16b     // uA = max(ayA, axA)
    bsl     v19.16b, v5.16b, v7.16b     // uB
    mov     v20.16b, v16.16b
    mov     v21.16b, v17.16b
    bsl     v20.16b, v6.16b, v4.16b     // vA = min(ayA, axA)
    bsl     v21.16b, v7.16b, v5.16b     // vB

    // Domain check: (u == 0 || u in [2^-60, 2^60)) && (v == 0 || u - v < 30<<23).
    sub     v22.4s, v18.4s, v8.4s
    sub     v23.4s, v19.4s, v8.4s
    cmhs    v22.4s, v22.4s, v9.4s
    cmhs    v23.4s, v23.4s, v9.4s
    cmtst   v24.4s, v18.4s, v18.4s      // unzA
    cmtst   v25.4s, v19.4s, v19.4s      // unzB
    and     v22.16b, v22.16b, v24.16b
    and     v23.16b, v23.16b, v25.16b

    sub     v26.4s, v18.4s, v20.4s
    sub     v27.4s, v19.4s, v21.4s
    cmhs    v26.4s, v26.4s, v10.4s
    cmhs    v27.4s, v27.4s, v10.4s
    cmtst   v28.4s, v20.4s, v20.4s
    cmtst   v29.4s, v21.4s, v21.4s
    and     v26.16b, v26.16b, v28.16b
    and     v27.16b, v27.16b, v29.16b
    orr     v22.16b, v22.16b, v26.16b
    orr     v23.16b, v23.16b, v27.16b
    orr     v22.16b, v22.16b, v23.16b
    umaxp   v22.4s, v22.4s, v22.4s
    fmov    x10, d22
    cbnz    x10, Lvec8_slow

    // Save y_sign in v0/v1, x_neg in v2/v3.
    and     v0.16b, v0.16b, v15.16b
    and     v1.16b, v1.16b, v15.16b
    cmlt    v2.4s, v2.4s, #0
    cmlt    v3.4s, v3.4s, #0

    // Reduction test: v > u * TAN_PI8.
    fmul    v22.4s, v18.4s, v11.4s
    fmul    v23.4s, v19.4s, v11.4s
    fcmgt   v22.4s, v20.4s, v22.4s      // redA
    fcmgt   v23.4s, v21.4s, v23.4s      // redB

    // num = red ? v - u : v; den = (u == 0) ? 1 : (red ? v + u : u).
    fsub    v26.4s, v20.4s, v18.4s      // num_redA
    fsub    v27.4s, v21.4s, v19.4s      // num_redB
    fadd    v28.4s, v20.4s, v18.4s      // den_redA
    fadd    v29.4s, v21.4s, v19.4s      // den_redB

    mov     v4.16b, v22.16b
    mov     v5.16b, v23.16b
    bsl     v4.16b, v26.16b, v20.16b    // numA
    bsl     v5.16b, v27.16b, v21.16b    // numB
    mov     v6.16b, v22.16b
    mov     v7.16b, v23.16b
    bsl     v6.16b, v28.16b, v18.16b    // den_rawA
    bsl     v7.16b, v29.16b, v19.16b    // den_rawB
    bsl     v24.16b, v6.16b, v12.16b    // denA
    bsl     v25.16b, v7.16b, v12.16b    // denB

    // Single fdiv per vector.
    fdiv    v6.4s, v12.4s, v24.4s       // inv_denA
    fdiv    v7.4s, v12.4s, v25.4s       // inv_denB

    // Exact residuals for reduced lanes: num_lo = v - (u + num_red), den_lo = v - (den_red - u).
    fadd    v26.4s, v18.4s, v26.4s
    fadd    v27.4s, v19.4s, v27.4s
    fsub    v26.4s, v20.4s, v26.4s
    fsub    v27.4s, v21.4s, v27.4s
    and     v26.16b, v26.16b, v22.16b   // num_loA
    and     v27.16b, v27.16b, v23.16b   // num_loB

    fsub    v28.4s, v28.4s, v18.4s
    fsub    v29.4s, v29.4s, v19.4s
    fsub    v28.4s, v20.4s, v28.4s
    fsub    v29.4s, v21.4s, v29.4s
    and     v28.16b, v28.16b, v22.16b   // den_loA
    and     v29.16b, v29.16b, v23.16b   // den_loB

    // r = num * inv_den; r_lo = ((num - r*den) + (num_lo - r*den_lo)) * inv_den.
    fmul    v18.4s, v4.4s, v6.4s        // rA
    fmul    v19.4s, v5.4s, v7.4s        // rB
    fmls    v4.4s, v18.4s, v24.4s       // remA
    fmls    v5.4s, v19.4s, v25.4s       // remB
    fmls    v26.4s, v18.4s, v28.4s      // rem_loA
    fmls    v27.4s, v19.4s, v29.4s      // rem_loB
    fadd    v4.4s, v4.4s, v26.4s
    fadd    v5.4s, v5.4s, v27.4s
    fmul    v4.4s, v4.4s, v6.4s         // r_loA
    fmul    v5.4s, v5.4s, v7.4s         // r_loB

    // Octant sign s = (x_neg ^ swap) ? -1 : +1 in v20/v21; qf in v22/v23.
    eor     v20.16b, v2.16b, v16.16b
    eor     v21.16b, v3.16b, v17.16b
    and     v20.16b, v20.16b, v15.16b
    and     v21.16b, v21.16b, v15.16b
    orr     v20.16b, v20.16b, v12.16b   // sA
    orr     v21.16b, v21.16b, v12.16b   // sB
    and     v2.16b, v2.16b, v14.16b     // x_neg ? 4 : 0
    and     v3.16b, v3.16b, v14.16b
    bsl     v16.16b, v13.16b, v2.16b    // q0A = swap ? 2 : (x_neg ? 4 : 0)
    bsl     v17.16b, v13.16b, v3.16b    // q0B
    and     v22.16b, v22.16b, v20.16b   // red ? s : 0
    and     v23.16b, v23.16b, v21.16b
    fadd    v22.4s, v16.4s, v22.4s      // qfA
    fadd    v23.4s, v17.4s, v23.4s      // qfB

    // Polynomial in t = r^2, t2 = t^2: a1..a4 at #80..#128.
    fmul    v6.4s, v18.4s, v18.4s       // tA
    fmul    v7.4s, v19.4s, v19.4s       // tB
    fmul    v24.4s, v6.4s, v6.4s        // t2A
    fmul    v25.4s, v7.4s, v7.4s        // t2B
    ldr     q26, [x9, #128]             // a4
    ldr     q27, [x9, #112]             // a3
    ldr     q28, [x9, #96]              // a2
    ldr     q29, [x9, #80]              // a1
    mov     v16.16b, v28.16b
    mov     v17.16b, v28.16b
    fmla    v16.4s, v26.4s, v24.4s      // a2 + a4*t2A
    fmla    v17.4s, v26.4s, v25.4s      // a2 + a4*t2B
    mov     v28.16b, v29.16b
    fmla    v28.4s, v27.4s, v24.4s      // a1 + a3*t2A
    fmla    v29.4s, v27.4s, v25.4s      // a1 + a3*t2B
    fmla    v28.4s, v16.4s, v6.4s       // pA
    fmla    v29.4s, v17.4s, v7.4s       // pB

    // at_lo = r*t*p + r_lo; out = fma(qf, PI4_HI, fma(qf, PI4_LO, fma(s, r, s*at_lo))).
    fmul    v6.4s, v18.4s, v6.4s        // r3A
    fmul    v7.4s, v19.4s, v7.4s        // r3B
    fmla    v4.4s, v6.4s, v28.4s        // at_loA
    fmla    v5.4s, v7.4s, v29.4s        // at_loB
    fmul    v4.4s, v20.4s, v4.4s        // s*at_loA
    fmul    v5.4s, v21.4s, v5.4s        // s*at_loB
    fmla    v4.4s, v20.4s, v18.4s       // s*rA + s*at_loA
    fmla    v5.4s, v21.4s, v19.4s       // s*rB + s*at_loB

    ldr     q26, [x9, #144]             // PI4_HI
    ldr     q27, [x9, #160]             // PI4_LO
    fmla    v4.4s, v22.4s, v27.4s
    fmla    v5.4s, v23.4s, v27.4s
    fmla    v4.4s, v22.4s, v26.4s
    fmla    v5.4s, v23.4s, v26.4s
    bic     v4.16b, v4.16b, v15.16b
    bic     v5.16b, v5.16b, v15.16b
    orr     v0.16b, v4.16b, v0.16b
    orr     v1.16b, v5.16b, v1.16b

    stp     q0, q1, [x2]
    add     x0, x0, #32
    add     x1, x1, #32
    add     x2, x2, #32
    sub     x3, x3, #8
    b       Lvec8

Lvec8_slow:
    mov     x11, #8
Lvec8_sl:
    ldr     s0, [x0], #4
    ldr     s1, [x1], #4
    adr     x16, Lvec8_sr
    b       Lscalar
Lvec8_sr:
    str     s0, [x2], #4
    subs    x11, x11, #1
    b.ne    Lvec8_sl
    sub     x3, x3, #8
    b       Lvec8

// ---------------------------------------------------------------------------
// 4-element step.
// ---------------------------------------------------------------------------
Lvec4:
    cmp     x3, #4
    b.lo    Ltail_setup

    ldr     q0, [x0]
    ldr     q2, [x1]
    bic     v4.16b, v0.16b, v15.16b
    bic     v6.16b, v2.16b, v15.16b
    cmhi    v16.4s, v4.4s, v6.4s
    mov     v18.16b, v16.16b
    bsl     v18.16b, v4.16b, v6.16b
    mov     v20.16b, v16.16b
    bsl     v20.16b, v6.16b, v4.16b
    sub     v22.4s, v18.4s, v8.4s
    cmhs    v22.4s, v22.4s, v9.4s
    cmtst   v24.4s, v18.4s, v18.4s
    and     v22.16b, v22.16b, v24.16b
    sub     v26.4s, v18.4s, v20.4s
    cmhs    v26.4s, v26.4s, v10.4s
    cmtst   v28.4s, v20.4s, v20.4s
    and     v26.16b, v26.16b, v28.16b
    orr     v22.16b, v22.16b, v26.16b
    umaxp   v22.4s, v22.4s, v22.4s
    fmov    x10, d22
    cbnz    x10, Ltail_setup

    and     v0.16b, v0.16b, v15.16b
    cmlt    v2.4s, v2.4s, #0
    fmul    v22.4s, v18.4s, v11.4s
    fcmgt   v22.4s, v20.4s, v22.4s
    fsub    v26.4s, v20.4s, v18.4s
    fadd    v28.4s, v20.4s, v18.4s
    mov     v4.16b, v22.16b
    bsl     v4.16b, v26.16b, v20.16b
    mov     v6.16b, v22.16b
    bsl     v6.16b, v28.16b, v18.16b
    bsl     v24.16b, v6.16b, v12.16b
    fdiv    v6.4s, v12.4s, v24.4s
    fadd    v26.4s, v18.4s, v26.4s
    fsub    v26.4s, v20.4s, v26.4s
    and     v26.16b, v26.16b, v22.16b
    fsub    v28.4s, v28.4s, v18.4s
    fsub    v28.4s, v20.4s, v28.4s
    and     v28.16b, v28.16b, v22.16b
    fmul    v18.4s, v4.4s, v6.4s
    fmls    v4.4s, v18.4s, v24.4s
    fmls    v26.4s, v18.4s, v28.4s
    fadd    v4.4s, v4.4s, v26.4s
    fmul    v4.4s, v4.4s, v6.4s
    eor     v20.16b, v2.16b, v16.16b
    and     v20.16b, v20.16b, v15.16b
    orr     v20.16b, v20.16b, v12.16b
    and     v2.16b, v2.16b, v14.16b
    bsl     v16.16b, v13.16b, v2.16b
    and     v22.16b, v22.16b, v20.16b
    fadd    v22.4s, v16.4s, v22.4s
    fmul    v6.4s, v18.4s, v18.4s
    fmul    v24.4s, v6.4s, v6.4s
    ldr     q26, [x9, #128]
    ldr     q27, [x9, #112]
    ldr     q28, [x9, #96]
    ldr     q29, [x9, #80]
    fmla    v28.4s, v26.4s, v24.4s
    fmla    v29.4s, v27.4s, v24.4s
    fmla    v29.4s, v28.4s, v6.4s
    fmul    v6.4s, v18.4s, v6.4s
    fmla    v4.4s, v6.4s, v29.4s
    fmul    v4.4s, v20.4s, v4.4s
    fmla    v4.4s, v20.4s, v18.4s
    ldr     q26, [x9, #144]
    ldr     q27, [x9, #160]
    fmla    v4.4s, v22.4s, v27.4s
    fmla    v4.4s, v22.4s, v26.4s
    bic     v4.16b, v4.16b, v15.16b
    orr     v0.16b, v4.16b, v0.16b
    str     q0, [x2]
    add     x0, x0, #16
    add     x1, x1, #16
    add     x2, x2, #16
    sub     x3, x3, #4

// ---------------------------------------------------------------------------
// Scalar tail: 0..7 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
    cbz     x3, Ldone
Ltail_loop:
    ldr     s0, [x0], #4
    ldr     s1, [x1], #4
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     s0, [x2], #4
    subs    x3, x3, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: s0 = y, s1 = x -> s0 = atan2(y, x), returns via x16.
// Handles NaN, ±inf, zeros, and all finite pairs (via float64 promotion so
// zero scaling is needed and exact subnormals + FE_UNDERFLOW happen naturally).
// Preserves x0..x3, x9, x11, v8..v15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0                     // y bits
    fmov    w13, s1                     // x bits
    and     w14, w12, #0x7fffffff       // ay
    and     w15, w13, #0x7fffffff       // ax
    movz    w17, #0x7f80, lsl #16       // INF_BITS

    cmp     w14, w17
    b.hi    Lsc_nan
    cmp     w15, w17
    b.hi    Lsc_nan

    // Check infinities.
    cmp     w14, w17
    b.eq    Lsc_y_inf
    cmp     w15, w17
    b.eq    Lsc_x_inf

    // Both finite: promote to float64 (every nonzero float32 is normal in double!).
    fcvt    d0, s0                      // y_d
    fcvt    d1, s1                      // x_d
    fabs    d2, d0                      // ay_d
    fabs    d3, d1                      // ax_d
    fcmp    d2, d3
    cset    x10, gt                     // swap
    fcsel   d4, d2, d3, gt              // u
    fcsel   d5, d3, d2, gt              // v
    fcmp    d4, #0.0
    b.eq    Lsc_both_zero

    add     x4, x9, #176
    ldr     d6, [x4, #0]                // TAN_PI8_D
    fmul    d7, d4, d6
    fcmp    d5, d7
    b.le    Lsc_d_nored
    mov     x5, #1
    fsub    d6, d5, d4                  // v - u
    fadd    d7, d5, d4                  // v + u
    fdiv    d5, d6, d7                  // r
    b       Lsc_d_poly
Lsc_d_nored:
    mov     x5, #0
    fdiv    d5, d5, d4                  // r = v / u

Lsc_d_poly:
    fmul    d6, d5, d5                  // t = r^2
    add     x6, x4, #16
    ldp     d2, d3, [x6, #0]            // da8, da7
    fmadd   d2, d2, d6, d3
    ldp     d3, d4, [x6, #16]           // da6, da5
    fmadd   d2, d2, d6, d3
    fmadd   d2, d2, d6, d4
    ldp     d3, d4, [x6, #32]           // da4, da3
    fmadd   d2, d2, d6, d3
    fmadd   d2, d2, d6, d4
    ldp     d3, d4, [x6, #48]           // da2, da1
    fmadd   d2, d2, d6, d3
    fmadd   d2, d2, d6, d4
    fmul    d6, d6, d5                  // r^3
    fmadd   d0, d2, d6, d5              // atan(r)

    // Angle assembly from (swap=x10, red=x5, x_neg=w13>>31).
    lsr     w13, w13, #31
    eor     x17, x13, x10               // flip = x_neg ^ swap
    cmp     x17, #0
    b.eq    Lsc_d_pos_s
    fneg    d0, d0
Lsc_d_pos_s:
    // q = (swap ? 2 : (x_neg ? 4 : 0)) + (red ? (flip ? -1 : 1) : 0)
    cbnz    x10, Lsc_q2
    lsl     x4, x13, #2                 // x_neg ? 4 : 0
    b       Lsc_qred
Lsc_q2:
    mov     x4, #2
Lsc_qred:
    cbz     x5, Lsc_qmul
    cbz     x17, Lsc_qadd1
    sub     x4, x4, #1
    b       Lsc_qmul
Lsc_qadd1:
    add     x4, x4, #1
Lsc_qmul:
    cbz     x4, Lsc_d_done
    scvtf   d1, x4
    ldr     d2, [x9, #184]              // PI4_D
    fmadd   d0, d1, d2, d0
Lsc_d_done:
    fcvt    s0, d0
    fmov    w14, s0
    and     w14, w14, #0x7fffffff
    and     w12, w12, #0x80000000
    orr     w14, w14, w12
    fmov    s0, w14
    br      x16

Lsc_both_zero:
    tbz     w13, #31, Lsc_ret_zero
    ldr     s0, [x9, #256]              // PI_F
    and     w12, w12, #0x80000000
    fmov    w14, s0
    orr     w14, w14, w12
    fmov    s0, w14
    br      x16
Lsc_ret_zero:
    and     w12, w12, #0x80000000
    fmov    s0, w12
    br      x16

Lsc_nan:
    fadd    s0, s0, s1                  // quiet sNaN + FE_INVALID
    br      x16

Lsc_y_inf:
    cmp     w15, w17
    b.eq    Lsc_both_inf
    ldr     s0, [x9, #260]              // PI2_F
    b       Lsc_apply_ysign
Lsc_both_inf:
    tbnz    w13, #31, Lsc_3pi4
    ldr     s0, [x9, #264]              // PI4_F
    b       Lsc_apply_ysign
Lsc_3pi4:
    ldr     s0, [x9, #268]              // THREE_PI4_F
    b       Lsc_apply_ysign
Lsc_x_inf:
    tbnz    w13, #31, Lsc_pi
    fmov    s0, wzr
    b       Lsc_apply_ysign
Lsc_pi:
    ldr     s0, [x9, #256]              // PI_F
Lsc_apply_ysign:
    fmov    w14, s0
    and     w12, w12, #0x80000000
    orr     w14, w14, w12
    fmov    s0, w14
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x21800000, 0x21800000, 0x21800000, 0x21800000   //   0: LO_B (2^-60)
    .long 0x3c000000, 0x3c000000, 0x3c000000, 0x3c000000   //  16: SPAN_B (120 << 23)
    .long 0x0f000000, 0x0f000000, 0x0f000000, 0x0f000000   //  32: MAX_DIFF (30 << 23)
    .long 0x3ed413cd, 0x3ed413cd, 0x3ed413cd, 0x3ed413cd   //  48: TAN_PI8
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   //  64: SIGN_BIT
    .long 0xbeaaaa2d, 0xbeaaaa2d, 0xbeaaaa2d, 0xbeaaaa2d   //  80: a1
    .long 0x3e4c9349, 0x3e4c9349, 0x3e4c9349, 0x3e4c9349   //  96: a2
    .long 0xbe0e2471, 0xbe0e2471, 0xbe0e2471, 0xbe0e2471   // 112: a3
    .long 0x3da525de, 0x3da525de, 0x3da525de, 0x3da525de   // 128: a4
    .long 0x3f490fdb, 0x3f490fdb, 0x3f490fdb, 0x3f490fdb   // 144: PI4_HI
    .long 0xb2bbbd2e, 0xb2bbbd2e, 0xb2bbbd2e, 0xb2bbbd2e   // 160: PI4_LO
    // 176: double constants for scalar promotion path
    .quad 0x3fda827999fcef32                               // 176: TAN_PI8_D
    .quad 0x3fe921fb54442d18                               // 184: PI4_D
    // 192: double atan(r) - r = r^3 * sum(da_k * r^(2k-2)) on [-tan(pi/8), tan(pi/8)]
    .quad 0x3fb0010010010010                               // da8  =  1/17 (Taylor to < 1e-13)
    .quad 0xbfb1111111111111                               // da7  = -1/15
    .quad 0x3fb3b13b13b13b14                               // da6  =  1/13
    .quad 0xbfb745d1745d1746                               // da5  = -1/11
    .quad 0x3fbc71c71c71c71c                               // da4  =  1/9
    .quad 0xbfc2492492492492                               // da3  = -1/7
    .quad 0x3fc999999999999a                               // da2  =  1/5
    .quad 0xbfd5555555555555                               // da1  = -1/3
    // 256: float special angles
    .long 0x40490fdb                                       // 256: PI_F
    .long 0x3fc90fdb                                       // 260: PI2_F
    .long 0x3f490fdb                                       // 264: PI4_F
    .long 0x4016cbe4                                       // 268: THREE_PI4_F
