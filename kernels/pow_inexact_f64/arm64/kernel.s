// void pow_inexact_f64(const double *x, const double *y, double *out, size_t n);
//
// x0 = x, x1 = y, x2 = out, x3 = n.  out[i] = x[i] ** y[i] within 1 ULP.
//
// Clean-room IEEE-754 float64 general power using a 128-entry read-only table
// for log2(x) with Sterbenz-exact u = m - c_i, double-double r = u / c_i,
// 2-way Horner degree-9 polynomial for log2(1+r), FastTwoSum(t1h, t2h),
// FMA TwoProd y * (L_hi + L_lo), TwoSum fractional reduction, and 2-way Horner
// degree-14 exp(z) reconstruction.
//
// Main loop Lquad processes 4 elements (two independent 2-lane NEON vectors)
// per iteration to saturate M1 Pro's 4 NEON pipes, with NEON domain checks and
// decomposition. Zero external calls. Loads x and y before storing out so out
// may alias x safely. Scalar fallback Lscalar matches macOS libm sNaN rules:
// pow(sNaN, 0.0) == 1.0 and pow(1.0, sNaN) == 1.0.

.text
.globl _pow_inexact_f64
.p2align 2
_pow_inexact_f64:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF
    adrp    x10, Ltbl_inv_c@PAGE
    add     x10, x10, Ltbl_inv_c@PAGEOFF
    adrp    x11, Ltbl_log_hi@PAGE
    add     x11, x11, Ltbl_log_hi@PAGEOFF
    adrp    x12, Ltbl_log_lo@PAGE
    add     x12, x12, Ltbl_log_lo@PAGEOFF

    ldr     q8,  [x9, #0]               // C1_HI
    ldr     q9,  [x9, #16]              // C1_LO
    ldr     q10, [x9, #32]              // C2_HI
    ldr     q11, [x9, #48]              // C2_LO
    ldr     q12, [x9, #176]             // LN2_HI
    ldr     q13, [x9, #192]             // LN2_LO
    fmov    v14.2d, #1.0                // ONE
    ldr     q15, [x9, #208]             // MAGIC_BIAS

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x3, #4
    b.lo    Lpair

    // Load both inputs ahead of any store (safe for out == x or out == y).
    ldp     q0, q1, [x0]                // xA, xB
    ldp     q2, q3, [x1]                // yA, yB

    // NEON integer domain check: x normal positive AND |y| < 2^30.
    ldr     q16, [x9, #432]             // NORM_MIN
    ldr     q17, [x9, #448]             // NORM_SPAN
    ldr     q18, [x9, #464]             // Y_MAX
    ldr     q19, [x9, #480]             // ABS_MASK

    sub     v4.2d, v0.2d, v16.2d
    sub     v5.2d, v1.2d, v16.2d
    cmhs    v4.2d, v4.2d, v17.2d        // xA out of (0, inf) normal
    cmhs    v5.2d, v5.2d, v17.2d        // xB out of (0, inf) normal
    and     v6.16b, v2.16b, v19.16b
    and     v7.16b, v3.16b, v19.16b
    cmhs    v6.2d, v6.2d, v18.2d        // |yA| >= 2^30
    cmhs    v7.2d, v7.2d, v18.2d        // |yB| >= 2^30
    orr     v4.16b, v4.16b, v5.16b
    orr     v6.16b, v6.16b, v7.16b
    orr     v4.16b, v4.16b, v6.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x13, d4
    cbnz    x13, Lquad_slow

    // NEON decomposition: eA/eB (int64), mA/mB, idxA/idxB (in 0..127), cA/cB.
    ldr     q17, [x9, #512]             // MANT_MASK
    ldr     q18, [x9, #528]             // ONE_BITS
    ldr     q19, [x9, #544]             // HALF_BIN (1 << 44)
    ldr     q20, [x9, #560]             // BIAS_INT (1023)
    ldr     q21, [x9, #576]             // INT_128

    ushr    v4.2d, v0.2d, #52
    ushr    v5.2d, v1.2d, #52
    sub     v4.2d, v4.2d, v20.2d        // eA
    sub     v5.2d, v5.2d, v20.2d        // eB

    and     v0.16b, v0.16b, v17.16b     // fracA
    and     v1.16b, v1.16b, v17.16b     // fracB
    orr     v6.16b, v0.16b, v18.16b     // mA
    orr     v7.16b, v1.16b, v18.16b     // mB

    add     v0.2d, v0.2d, v19.2d
    add     v1.2d, v1.2d, v19.2d
    ushr    v0.2d, v0.2d, #45           // idxA in [0, 128]
    ushr    v1.2d, v1.2d, #45           // idxB in [0, 128]

    cmeq    v20.2d, v0.2d, v21.2d       // wrapA (-1 when idx==128)
    cmeq    v21.2d, v1.2d, v21.2d       // wrapB
    bic     v0.16b, v0.16b, v20.16b     // idxA in [0, 127]
    bic     v1.16b, v1.16b, v21.16b     // idxB in [0, 127]
    sub     v4.2d, v4.2d, v20.2d        // eA += wrapA
    sub     v5.2d, v5.2d, v21.2d        // eB += wrapB
    and     v20.16b, v20.16b, v16.16b   // 0x0010... if wrapA
    and     v21.16b, v21.16b, v16.16b   // 0x0010... if wrapB
    sub     v6.2d, v6.2d, v20.2d        // mA *= 0.5 if wrapA
    sub     v7.2d, v7.2d, v21.2d        // mB *= 0.5 if wrapB

    // Extract 4 indices in bytes (idx << 3) and gather from 3 KB L1 table.
    shl     v0.2d, v0.2d, #3            // byte offset A
    shl     v1.2d, v1.2d, #3            // byte offset B
    fmov    x4, d0
    mov     x5, v0.d[1]
    fmov    x6, d1
    mov     x7, v1.d[1]

    // Reconstruct exact cA/cB = 1 + (idx << 45).
    shl     v0.2d, v0.2d, #42           // (idx << 3) << 42 == idx << 45
    shl     v1.2d, v1.2d, #42
    orr     v16.16b, v0.16b, v18.16b    // cA
    orr     v17.16b, v1.16b, v18.16b    // cB

    // u = m - c (Sterbenz-exact) while gathering table entries.
    fsub    v6.2d, v6.2d, v16.2d        // uA
    fsub    v7.2d, v7.2d, v17.2d        // uB

    // Convert eA, eB to float64.
    scvtf   v4.2d, v4.2d                // eA (double)
    scvtf   v5.2d, v5.2d                // eB (double)

    // Gather inv_cA (v0), inv_cB (v1), log_hiA (v18), log_hiB (v19), log_loA (v20), log_loB (v21).
    ldr     d0,  [x10, x4]
    ldr     d1,  [x10, x6]
    ldr     d18, [x11, x4]
    ldr     d19, [x11, x6]
    ldr     d20, [x12, x4]
    ldr     d21, [x12, x6]

    ldr     d22, [x10, x5]
    ldr     d23, [x10, x7]
    ldr     d24, [x11, x5]
    ldr     d25, [x11, x7]
    ldr     d26, [x12, x5]
    ldr     d27, [x12, x7]

    mov     v0.d[1],  v22.d[0]          // inv_cA
    mov     v1.d[1],  v23.d[0]          // inv_cB
    mov     v18.d[1], v24.d[0]          // log_hiA
    mov     v19.d[1], v25.d[0]          // log_hiB
    mov     v20.d[1], v26.d[0]          // log_loA
    mov     v21.d[1], v27.d[0]          // log_loB

    // b_hi = e + log_hi (exact) while computing r_hi, r_lo.
    fadd    v4.2d, v4.2d, v18.2d        // b_hiA
    fadd    v5.2d, v5.2d, v19.2d        // b_hiB

    // 106-bit r = u / c.
    fmul    v18.2d, v6.2d, v0.2d        // r_hiA
    fmul    v19.2d, v7.2d, v1.2d        // r_hiB
    fmls    v6.2d, v18.2d, v16.2d       // uA - r_hiA * cA
    fmls    v7.2d, v19.2d, v17.2d       // uB - r_hiB * cB
    fmul    v16.2d, v6.2d, v0.2d        // r_loA
    fmul    v17.2d, v7.2d, v1.2d        // r_loB

    // r2A, r2B
    fmul    v22.2d, v18.2d, v18.2d      // r2A
    fmul    v23.2d, v19.2d, v19.2d      // r2B

    // 2-way Horner for log2(1+r) terms c3..c9 in r2:
    //   even = c3 + r2*(c5 + r2*(c7 + r2*c9))
    //   odd  = c4 + r2*(c6 + r2*c8)
    ldr     q24, [x9, #160]             // c9
    ldr     q25, [x9, #128]             // c7
    mov     v26.16b, v25.16b
    ldr     q27, [x9, #144]             // c8
    ldr     q28, [x9, #112]             // c6
    mov     v29.16b, v28.16b
    fmla    v25.2d, v24.2d, v22.2d      // eA = c7 + c9*r2A
    fmla    v26.2d, v24.2d, v23.2d      // eB
    fmla    v28.2d, v27.2d, v22.2d      // oA = c6 + c8*r2A
    fmla    v29.2d, v27.2d, v23.2d      // oB

    ldr     q24, [x9, #96]              // c5
    mov     v27.16b, v24.16b
    fmla    v24.2d, v25.2d, v22.2d      // eA = c5 + eA*r2A
    fmla    v27.2d, v26.2d, v23.2d      // eB
    ldr     q25, [x9, #80]              // c4
    mov     v26.16b, v25.16b
    fmla    v25.2d, v28.2d, v22.2d      // oA = c4 + oA*r2A
    fmla    v26.2d, v29.2d, v23.2d      // oB

    ldr     q28, [x9, #64]              // c3
    mov     v29.16b, v28.16b
    fmla    v28.2d, v24.2d, v22.2d      // eA = c3 + eA*r2A
    fmla    v29.2d, v27.2d, v23.2d      // eB
    fmla    v28.2d, v25.2d, v18.2d      // pA = eA + r_hiA*oA
    fmla    v29.2d, v26.2d, v19.2d      // pB = eB + r_hiB*oB

    // t1 = r * C1 = (t1h, t1l) -> v24/v25 (hi), v26/v27 (lo)
    fmul    v24.2d, v18.2d, v8.2d
    fmul    v25.2d, v19.2d, v8.2d
    fneg    v26.2d, v24.2d
    fneg    v27.2d, v25.2d
    fmla    v26.2d, v18.2d, v8.2d
    fmla    v27.2d, v19.2d, v8.2d
    fmla    v26.2d, v18.2d, v9.2d
    fmla    v27.2d, v19.2d, v9.2d
    fmla    v26.2d, v16.2d, v8.2d
    fmla    v27.2d, v17.2d, v8.2d

    // t2 = r^2 * (C2 + r*p) = (t2h, t2l) -> v30/v31 (hi), v16/v17 (lo)
    fmul    v30.2d, v22.2d, v10.2d
    fmul    v31.2d, v23.2d, v10.2d
    fneg    v16.2d, v30.2d
    fneg    v17.2d, v31.2d
    fmla    v16.2d, v22.2d, v10.2d
    fmla    v17.2d, v23.2d, v10.2d
    fmla    v16.2d, v22.2d, v11.2d
    fmla    v17.2d, v23.2d, v11.2d
    fmul    v22.2d, v22.2d, v18.2d      // r3A
    fmul    v23.2d, v23.2d, v19.2d      // r3B
    fmla    v16.2d, v22.2d, v28.2d      // t2lA
    fmla    v17.2d, v23.2d, v29.2d      // t2lB

    // FastTwoSum(t1h, t2h) + (t1l + t2l) -> (s_hi, s_lo)  [|t1h| >= |t2h| always]
    fadd    v0.2d, v24.2d, v30.2d       // shA
    fadd    v1.2d, v25.2d, v31.2d       // shB
    fsub    v24.2d, v24.2d, v0.2d       // t1hA - shA
    fsub    v25.2d, v25.2d, v1.2d       // t1hB - shB
    fadd    v24.2d, v24.2d, v30.2d
    fadd    v25.2d, v25.2d, v31.2d
    fadd    v26.2d, v26.2d, v16.2d      // t1lA + t2lA
    fadd    v27.2d, v27.2d, v17.2d      // t1lB + t2lB
    fadd    v26.2d, v24.2d, v26.2d      // slA
    fadd    v27.2d, v25.2d, v27.2d      // slB
    fadd    v16.2d, v0.2d, v26.2d       // s_hiA
    fadd    v17.2d, v1.2d, v27.2d       // s_hiB
    fsub    v0.2d, v0.2d, v16.2d
    fsub    v1.2d, v1.2d, v17.2d
    fadd    v18.2d, v0.2d, v26.2d       // s_loA
    fadd    v19.2d, v1.2d, v27.2d       // s_loB

    // TwoSum(b_hi, s_hi) + (log_lo + s_lo) -> (L_hi, L_lo)
    fadd    v0.2d, v4.2d, v16.2d        // shA
    fadd    v1.2d, v5.2d, v17.2d        // shB
    fsub    v22.2d, v0.2d, v4.2d        // vA
    fsub    v23.2d, v1.2d, v5.2d        // vB
    fsub    v24.2d, v0.2d, v22.2d
    fsub    v25.2d, v1.2d, v23.2d
    fsub    v4.2d, v4.2d, v24.2d
    fsub    v5.2d, v5.2d, v25.2d
    fsub    v16.2d, v16.2d, v22.2d
    fsub    v17.2d, v17.2d, v23.2d
    fadd    v4.2d, v4.2d, v16.2d
    fadd    v5.2d, v5.2d, v17.2d
    fadd    v20.2d, v20.2d, v18.2d      // log_loA + s_loA
    fadd    v21.2d, v21.2d, v19.2d      // log_loB + s_loB
    fadd    v20.2d, v4.2d, v20.2d       // slA
    fadd    v21.2d, v5.2d, v21.2d       // slB
    fadd    v4.2d, v0.2d, v20.2d        // L_hiA
    fadd    v5.2d, v1.2d, v21.2d        // L_hiB
    fsub    v0.2d, v0.2d, v4.2d
    fsub    v1.2d, v1.2d, v5.2d
    fadd    v6.2d, v0.2d, v20.2d        // L_loA
    fadd    v7.2d, v1.2d, v21.2d        // L_loB

    // TwoProd: p_hi = y * L_hi; check |p_hi| > 1020.0 in NEON.
    fmul    v0.2d, v2.2d, v4.2d         // p_hiA
    fmul    v1.2d, v3.2d, v5.2d         // p_hiB
    ldr     q16, [x9, #480]             // ABS_MASK
    ldr     q17, [x9, #496]             // P_MAX = 1020.0
    and     v18.16b, v0.16b, v16.16b
    and     v19.16b, v1.16b, v16.16b
    cmhi    v18.2d, v18.2d, v17.2d
    cmhi    v19.2d, v19.2d, v17.2d
    orr     v18.16b, v18.16b, v19.16b
    umaxp   v18.4s, v18.4s, v18.4s
    fmov    x13, d18
    cbnz    x13, Lquad_slow

    fneg    v16.2d, v0.2d
    fneg    v17.2d, v1.2d
    fmla    v16.2d, v2.2d, v4.2d        // fma(yA, L_hiA, -p_hiA)
    fmla    v17.2d, v3.2d, v5.2d        // fma(yB, L_hiB, -p_hiB)
    fmla    v16.2d, v2.2d, v6.2d        // p_loA
    fmla    v17.2d, v3.2d, v7.2d        // p_loB

    // k_magic = p_hi + MAGIC_BIAS; k = k_magic - MAGIC_BIAS; scale = k_magic << 52.
    fadd    v2.2d, v0.2d, v15.2d        // k_magicA
    fadd    v3.2d, v1.2d, v15.2d        // k_magicB
    fsub    v4.2d, v2.2d, v15.2d        // kA
    fsub    v5.2d, v3.2d, v15.2d        // kB
    shl     v2.2d, v2.2d, #52           // scaleA
    shl     v3.2d, v3.2d, #52           // scaleB

    // TwoSum(p_hi - k, p_lo) -> (f_hi, f_lo)
    fsub    v0.2d, v0.2d, v4.2d         // f0A
    fsub    v1.2d, v1.2d, v5.2d         // f0B
    fadd    v6.2d, v0.2d, v16.2d        // f_hiA
    fadd    v7.2d, v1.2d, v17.2d        // f_hiB
    fsub    v18.2d, v6.2d, v0.2d        // vA
    fsub    v19.2d, v7.2d, v1.2d        // vB
    fsub    v20.2d, v6.2d, v18.2d
    fsub    v21.2d, v7.2d, v19.2d
    fsub    v0.2d, v0.2d, v20.2d
    fsub    v1.2d, v1.2d, v21.2d
    fsub    v16.2d, v16.2d, v18.2d
    fsub    v17.2d, v17.2d, v19.2d
    fadd    v4.2d, v0.2d, v16.2d        // f_loA
    fadd    v5.2d, v1.2d, v17.2d        // f_loB

    // z = (f_hi, f_lo) * (LN2_HI, LN2_LO)
    fmul    v0.2d, v6.2d, v12.2d        // z_hiA
    fmul    v1.2d, v7.2d, v12.2d        // z_hiB
    fneg    v16.2d, v0.2d
    fneg    v17.2d, v1.2d
    fmla    v16.2d, v6.2d, v12.2d
    fmla    v17.2d, v7.2d, v12.2d
    fmla    v16.2d, v6.2d, v13.2d
    fmla    v17.2d, v7.2d, v13.2d
    fmla    v16.2d, v4.2d, v12.2d       // z_loA
    fmla    v17.2d, v5.2d, v12.2d       // z_loB

    // 2-way Horner degree 14 for exp(z) in z2 = z_hi^2.
    fmul    v4.2d, v0.2d, v0.2d         // z2A
    fmul    v5.2d, v1.2d, v1.2d         // z2B
    ldr     q24, [x9, #416]             // c14
    ldr     q25, [x9, #400]             // c13
    ldr     q18, [x9, #384]             // c12
    mov     v19.16b, v18.16b
    ldr     q20, [x9, #368]             // c11
    mov     v21.16b, v20.16b
    fmla    v18.2d, v24.2d, v4.2d
    fmla    v19.2d, v24.2d, v5.2d
    fmla    v20.2d, v25.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    ldr     q22, [x9, #352]             // c10
    mov     v23.16b, v22.16b
    ldr     q24, [x9, #336]             // c9
    mov     v25.16b, v24.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v23.2d, v19.2d, v5.2d
    fmla    v24.2d, v20.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    ldr     q18, [x9, #320]             // c8
    mov     v19.16b, v18.16b
    ldr     q20, [x9, #304]             // c7
    mov     v21.16b, v20.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v19.2d, v23.2d, v5.2d
    fmla    v20.2d, v24.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    ldr     q22, [x9, #288]             // c6
    mov     v23.16b, v22.16b
    ldr     q24, [x9, #272]             // c5
    mov     v25.16b, v24.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v23.2d, v19.2d, v5.2d
    fmla    v24.2d, v20.2d, v4.2d
    fmla    v25.2d, v21.2d, v5.2d

    ldr     q18, [x9, #256]             // c4
    mov     v19.16b, v18.16b
    ldr     q20, [x9, #240]             // c3
    mov     v21.16b, v20.16b
    fmla    v18.2d, v22.2d, v4.2d
    fmla    v19.2d, v23.2d, v5.2d
    fmla    v20.2d, v24.2d, v4.2d
    fmla    v21.2d, v25.2d, v5.2d

    ldr     q22, [x9, #224]             // c2 = 0.5
    mov     v23.16b, v22.16b
    fmla    v22.2d, v18.2d, v4.2d
    fmla    v23.2d, v19.2d, v5.2d
    fmla    v22.2d, v20.2d, v0.2d       // epA
    fmla    v23.2d, v21.2d, v1.2d       // epB

    // FastTwoSum(1.0, z_hi) + z_lo + z2 * ep
    fadd    v6.2d, v14.2d, v0.2d        // shA
    fadd    v7.2d, v14.2d, v1.2d        // shB
    fsub    v18.2d, v14.2d, v6.2d
    fsub    v19.2d, v14.2d, v7.2d
    fadd    v0.2d, v18.2d, v0.2d
    fadd    v1.2d, v19.2d, v1.2d
    fadd    v0.2d, v0.2d, v16.2d
    fadd    v1.2d, v1.2d, v17.2d
    fmla    v0.2d, v4.2d, v22.2d
    fmla    v1.2d, v5.2d, v23.2d
    fadd    v0.2d, v6.2d, v0.2d
    fadd    v1.2d, v7.2d, v1.2d
    fmul    v0.2d, v0.2d, v2.2d
    fmul    v1.2d, v1.2d, v3.2d

    stp     q0, q1, [x2]
    add     x0, x0, #32
    add     x1, x1, #32
    add     x2, x2, #32
    sub     x3, x3, #4
    b       Lquad

Lquad_slow:
    mov     x8, #4
Lquad_slow_loop:
    ldr     d0, [x0], #8
    ldr     d1, [x1], #8
    adr     x16, Lquad_slow_ret
    b       Lscalar
Lquad_slow_ret:
    str     d0, [x2], #8
    subs    x8, x8, #1
    b.ne    Lquad_slow_loop
    sub     x3, x3, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Pair tail: 2 elements.
// ---------------------------------------------------------------------------
Lpair:
    cmp     x3, #2
    b.lo    Ltail

    ldr     q0, [x0]
    ldr     q1, [x1]
    ldr     q16, [x9, #432]
    ldr     q17, [x9, #448]
    ldr     q18, [x9, #464]
    ldr     q19, [x9, #480]
    sub     v4.2d, v0.2d, v16.2d
    cmhs    v4.2d, v4.2d, v17.2d
    and     v6.16b, v1.16b, v19.16b
    cmhs    v6.2d, v6.2d, v18.2d
    orr     v4.16b, v4.16b, v6.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x13, d4
    cbnz    x13, Ltail_loop

    ldr     q17, [x9, #512]
    ldr     q18, [x9, #528]
    ldr     q19, [x9, #544]
    ldr     q20, [x9, #560]
    ldr     q21, [x9, #576]

    ushr    v4.2d, v0.2d, #52
    sub     v4.2d, v4.2d, v20.2d
    and     v0.16b, v0.16b, v17.16b
    orr     v6.16b, v0.16b, v18.16b
    add     v0.2d, v0.2d, v19.2d
    ushr    v0.2d, v0.2d, #45
    cmeq    v20.2d, v0.2d, v21.2d
    bic     v0.16b, v0.16b, v20.16b
    sub     v4.2d, v4.2d, v20.2d
    and     v20.16b, v20.16b, v16.16b
    sub     v6.2d, v6.2d, v20.2d

    shl     v0.2d, v0.2d, #3
    fmov    x4, d0
    mov     x5, v0.d[1]
    shl     v0.2d, v0.2d, #42
    orr     v16.16b, v0.16b, v18.16b
    fsub    v2.2d, v6.2d, v16.2d
    scvtf   v7.2d, v4.2d

    ldr     d4, [x10, x4]
    ldr     d5, [x11, x4]
    ldr     d6, [x12, x4]
    ldr     d18, [x10, x5]
    ldr     d19, [x11, x5]
    ldr     d20, [x12, x5]
    mov     v4.d[1], v18.d[0]
    mov     v5.d[1], v19.d[0]
    mov     v6.d[1], v20.d[0]

    fmul    v18.2d, v2.2d, v4.2d
    fmls    v2.2d, v18.2d, v16.2d
    fmul    v17.2d, v2.2d, v4.2d
    fmul    v21.2d, v18.2d, v18.2d

    // 2-way Horner c3..c9
    ldr     q24, [x9, #160]
    ldr     q25, [x9, #128]
    ldr     q27, [x9, #144]
    ldr     q28, [x9, #112]
    fmla    v25.2d, v24.2d, v21.2d
    fmla    v28.2d, v27.2d, v21.2d
    ldr     q24, [x9, #96]
    ldr     q27, [x9, #80]
    fmla    v24.2d, v25.2d, v21.2d
    fmla    v27.2d, v28.2d, v21.2d
    ldr     q25, [x9, #64]
    fmla    v25.2d, v24.2d, v21.2d
    fmla    v25.2d, v27.2d, v18.2d

    fmul    v19.2d, v18.2d, v8.2d
    fneg    v20.2d, v19.2d
    fmla    v20.2d, v18.2d, v8.2d
    fmla    v20.2d, v18.2d, v9.2d
    fmla    v20.2d, v17.2d, v8.2d

    fmul    v22.2d, v21.2d, v10.2d
    fneg    v23.2d, v22.2d
    fmla    v23.2d, v21.2d, v10.2d
    fmla    v23.2d, v21.2d, v11.2d
    fmul    v21.2d, v21.2d, v18.2d
    fmla    v23.2d, v21.2d, v25.2d

    fadd    v24.2d, v19.2d, v22.2d
    fsub    v19.2d, v19.2d, v24.2d
    fadd    v19.2d, v19.2d, v22.2d
    fadd    v20.2d, v20.2d, v23.2d
    fadd    v20.2d, v19.2d, v20.2d
    fadd    v25.2d, v24.2d, v20.2d
    fsub    v24.2d, v24.2d, v25.2d
    fadd    v26.2d, v24.2d, v20.2d

    fadd    v7.2d, v7.2d, v5.2d
    fadd    v24.2d, v7.2d, v25.2d
    fsub    v27.2d, v24.2d, v7.2d
    fsub    v28.2d, v24.2d, v27.2d
    fsub    v7.2d, v7.2d, v28.2d
    fsub    v25.2d, v25.2d, v27.2d
    fadd    v7.2d, v7.2d, v25.2d
    fadd    v6.2d, v6.2d, v26.2d
    fadd    v6.2d, v7.2d, v6.2d
    fadd    v2.2d, v24.2d, v6.2d
    fsub    v24.2d, v24.2d, v2.2d
    fadd    v3.2d, v24.2d, v6.2d

    fmul    v4.2d, v1.2d, v2.2d
    ldr     q16, [x9, #480]
    ldr     q17, [x9, #496]
    and     v18.16b, v4.16b, v16.16b
    cmhi    v18.2d, v18.2d, v17.2d
    umaxp   v18.4s, v18.4s, v18.4s
    fmov    x13, d18
    cbnz    x13, Ltail_loop

    fneg    v5.2d, v4.2d
    fmla    v5.2d, v1.2d, v2.2d
    fmla    v5.2d, v1.2d, v3.2d

    fadd    v2.2d, v4.2d, v15.2d
    fsub    v3.2d, v2.2d, v15.2d
    shl     v2.2d, v2.2d, #52
    fsub    v4.2d, v4.2d, v3.2d
    fadd    v6.2d, v4.2d, v5.2d
    fsub    v7.2d, v6.2d, v4.2d
    fsub    v16.2d, v6.2d, v7.2d
    fsub    v4.2d, v4.2d, v16.2d
    fsub    v5.2d, v5.2d, v7.2d
    fadd    v7.2d, v4.2d, v5.2d

    fmul    v0.2d, v6.2d, v12.2d
    fneg    v1.2d, v0.2d
    fmla    v1.2d, v6.2d, v12.2d
    fmla    v1.2d, v6.2d, v13.2d
    fmla    v1.2d, v7.2d, v12.2d

    fmul    v3.2d, v0.2d, v0.2d
    ldr     q16, [x9, #416]
    ldr     q17, [x9, #400]
    ldr     q18, [x9, #384]
    fmla    v18.2d, v16.2d, v3.2d
    ldr     q19, [x9, #368]
    fmla    v19.2d, v17.2d, v3.2d
    ldr     q16, [x9, #352]
    fmla    v16.2d, v18.2d, v3.2d
    ldr     q17, [x9, #336]
    fmla    v17.2d, v19.2d, v3.2d
    ldr     q18, [x9, #320]
    fmla    v18.2d, v16.2d, v3.2d
    ldr     q19, [x9, #304]
    fmla    v19.2d, v17.2d, v3.2d
    ldr     q16, [x9, #288]
    fmla    v16.2d, v18.2d, v3.2d
    ldr     q17, [x9, #272]
    fmla    v17.2d, v19.2d, v3.2d
    ldr     q18, [x9, #256]
    fmla    v18.2d, v16.2d, v3.2d
    ldr     q19, [x9, #240]
    fmla    v19.2d, v17.2d, v3.2d
    ldr     q16, [x9, #224]
    fmla    v16.2d, v18.2d, v3.2d
    fmla    v16.2d, v19.2d, v0.2d

    fadd    v4.2d, v14.2d, v0.2d
    fsub    v5.2d, v14.2d, v4.2d
    fadd    v0.2d, v5.2d, v0.2d
    fadd    v0.2d, v0.2d, v1.2d
    fmla    v0.2d, v3.2d, v16.2d
    fadd    v0.2d, v4.2d, v0.2d
    fmul    v0.2d, v0.2d, v2.2d

    str     q0, [x2]
    add     x0, x0, #16
    add     x1, x1, #16
    add     x2, x2, #16
    sub     x3, x3, #2

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 elements remaining.
// ---------------------------------------------------------------------------
Ltail:
    cbz     x3, Ldone
Ltail_loop:
    ldr     d0, [x0], #8
    ldr     d1, [x1], #8
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     d0, [x2], #8
    subs    x3, x3, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback (identical to v1; matches macOS libm sNaN semantics).
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x4, d0
    fmov    x5, d1
    and     x6, x4, #0x7fffffffffffffff
    and     x7, x5, #0x7fffffffffffffff
    cbz     x7, Lsc_one_pos
    movz    x13, #0x3ff0, lsl #48
    cmp     x4, x13
    b.eq    Lsc_one_pos
    movz    x14, #0x7ff0, lsl #48
    cmp     x6, x14
    b.hi    Lsc_nan
    cmp     x7, x14
    b.hi    Lsc_nan
    cmp     x7, x14
    b.eq    Lsc_y_inf
    cbz     x6, Lsc_x_zero
    cmp     x6, x14
    b.eq    Lsc_x_inf

    mov     x17, #0
    tbz     x4, #63, Lsc_x_pos
    frintz  d2, d1
    fcmp    d1, d2
    b.ne    Lsc_invalid
    movz    x15, #0x4340, lsl #48
    cmp     x7, x15
    b.hs    Lsc_neg_even
    fcvtzs  x15, d1
    tbz     x15, #0, Lsc_neg_even
    movz    x17, #0x8000, lsl #48
Lsc_neg_even:
    mov     x4, x6
    fmov    d0, x4
    cmp     x4, x13
    b.eq    Lsc_one_signed

Lsc_x_pos:
    movz    x15, #0x43f0, lsl #48
    cmp     x7, x15
    b.hs    Lsc_huge_y

    mov     x15, #0
    movz    x14, #0x0010, lsl #48
    cmp     x4, x14
    b.hs    Lsc_x_normal
    movz    x14, #0x4350, lsl #48
    fmov    d2, x14
    fmul    d0, d0, d2
    fmov    x4, d0
    mov     x15, #-54

Lsc_x_normal:
    lsr     x14, x4, #52
    sub     x14, x14, #1023
    add     x14, x14, x15
    movz    x13, #0x000f, lsl #48
    movk    x13, #0xffff, lsl #32
    movk    x13, #0xffff, lsl #16
    movk    x13, #0xffff
    and     x6, x4, x13
    movz    x13, #0x3ff0, lsl #48
    orr     x4, x6, x13
    movz    x15, #0x0000, lsl #48
    movk    x15, #0x1000, lsl #32
    add     x6, x6, x15
    lsr     x6, x6, #45
    cmp     x6, #128
    b.ne    Lsc_nowrap
    mov     x6, #0
    add     x14, x14, #1
    movz    x15, #0x0010, lsl #48
    sub     x4, x4, x15
Lsc_nowrap:
    lsl     x15, x6, #45
    orr     x15, x15, x13
    fmov    d2, x4
    fmov    d3, x15
    lsl     x6, x6, #3
    ldr     d4, [x10, x6]
    ldr     d5, [x11, x6]
    ldr     d6, [x12, x6]
    scvtf   d7, x14

    fsub    d2, d2, d3
    fmul    d16, d2, d4
    fmsub   d2, d16, d3, d2
    fmul    d17, d2, d4

    ldr     d18, [x9, #160]
    ldr     d19, [x9, #144]
    fmadd   d19, d18, d16, d19
    ldr     d18, [x9, #128]
    fmadd   d18, d19, d16, d18
    ldr     d19, [x9, #112]
    fmadd   d19, d18, d16, d19
    ldr     d18, [x9, #96]
    fmadd   d18, d19, d16, d18
    ldr     d19, [x9, #80]
    fmadd   d19, d18, d16, d19
    ldr     d18, [x9, #64]
    fmadd   d18, d19, d16, d18

    fmul    d19, d16, d8
    fneg    d20, d19
    fmadd   d20, d16, d8, d20
    fmadd   d20, d16, d9, d20
    fmadd   d20, d17, d8, d20

    fmul    d21, d16, d16
    fmul    d22, d21, d10
    fneg    d23, d22
    fmadd   d23, d21, d10, d23
    fmadd   d23, d21, d11, d23
    fmul    d21, d21, d16
    fmadd   d23, d21, d18, d23

    fadd    d24, d19, d22
    fsub    d19, d19, d24
    fadd    d19, d19, d22
    fadd    d20, d20, d23
    fadd    d20, d19, d20
    fadd    d25, d24, d20
    fsub    d24, d24, d25
    fadd    d26, d24, d20

    fadd    d7, d7, d5
    fadd    d24, d7, d25
    fsub    d27, d24, d7
    fsub    d28, d24, d27
    fsub    d7, d7, d28
    fsub    d25, d25, d27
    fadd    d7, d7, d25
    fadd    d6, d6, d26
    fadd    d6, d7, d6
    fadd    d2, d24, d6
    fsub    d24, d24, d2
    fadd    d3, d24, d6

    fmul    d4, d1, d2
    movz    x14, #0x4090, lsl #48
    movk    x14, #0x0200, lsl #32
    fmov    d16, x14
    fcmp    d4, d16
    b.gt    Lsc_overflow
    movz    x14, #0xc090, lsl #48
    movk    x14, #0xce00, lsl #32
    fmov    d16, x14
    fcmp    d4, d16
    b.lt    Lsc_underflow

    fneg    d5, d4
    fmadd   d5, d1, d2, d5
    fmadd   d5, d1, d3, d5

    frintn  d2, d4
    fcvtzs  x14, d2
    fsub    d4, d4, d2
    fadd    d6, d4, d5
    fsub    d7, d6, d4
    fsub    d16, d6, d7
    fsub    d4, d4, d16
    fsub    d5, d5, d7
    fadd    d7, d4, d5

    fmul    d0, d6, d12
    fneg    d1, d0
    fmadd   d1, d6, d12, d1
    fmadd   d1, d6, d13, d1
    fmadd   d1, d7, d12, d1

    ldr     d16, [x9, #416]
    ldr     d17, [x9, #400]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #384]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #368]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #352]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #336]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #320]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #304]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #288]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #272]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #256]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #240]
    fmadd   d16, d16, d0, d17
    ldr     d17, [x9, #224]
    fmadd   d16, d16, d0, d17

    fmul    d3, d0, d0
    fadd    d4, d14, d0
    fsub    d5, d14, d4
    fadd    d0, d5, d0
    fadd    d0, d0, d1
    fmadd   d0, d3, d16, d0
    fadd    d0, d4, d0

    mov     x15, #-1021
    cmp     x14, x15
    b.lt    Lsc_split_scale
    cmp     x14, #1023
    b.gt    Lsc_split_scale
    add     x14, x14, #1023
    lsl     x14, x14, #52
    fmov    d1, x14
    fmul    d0, d0, d1
    b       Lsc_apply_sign

Lsc_split_scale:
    asr     x15, x14, #1
    sub     x14, x14, x15
    add     x15, x15, #1023
    add     x14, x14, #1023
    lsl     x15, x15, #52
    lsl     x14, x14, #52
    fmov    d1, x15
    fmov    d2, x14
    fmul    d0, d0, d1
    fmul    d0, d0, d2
    b       Lsc_apply_sign

Lsc_huge_y:
    movz    x13, #0x3ff0, lsl #48
    cmp     x4, x13
    cset    x14, hi
    lsr     x15, x5, #63
    eor     x14, x14, x15
    cbnz    x14, Lsc_overflow
    b       Lsc_underflow

Lsc_overflow:
    movz    x14, #0x7fef, lsl #48
    movk    x14, #0xffff, lsl #32
    movk    x14, #0xffff, lsl #16
    movk    x14, #0xffff
    fmov    d0, x14
    fmul    d0, d0, d0
    b       Lsc_apply_sign

Lsc_underflow:
    movz    x14, #0x0010, lsl #48
    fmov    d0, x14
    fmul    d0, d0, d0

Lsc_apply_sign:
    cbz     x17, Lsc_ret
    fneg    d0, d0
Lsc_ret:
    br      x16

Lsc_one_pos:
    fmov    d0, #1.0
    br      x16

Lsc_one_signed:
    movz    x14, #0x3ff0, lsl #48
    orr     x14, x14, x17
    fmov    d0, x14
    br      x16

Lsc_nan:
    fadd    d0, d0, d1
    br      x16

Lsc_invalid:
    movi    d0, #0
    fdiv    d0, d0, d0
    br      x16

Lsc_y_inf:
    cmp     x6, x13
    b.eq    Lsc_one_pos
    cset    x14, hi
    lsr     x15, x5, #63
    eor     x14, x14, x15
    cbz     x14, Lsc_ret_zero_pos
    movz    x14, #0x7ff0, lsl #48
    fmov    d0, x14
    br      x16
Lsc_ret_zero_pos:
    movi    d0, #0
    br      x16

Lsc_x_zero:
    mov     x17, #0
    tbz     x4, #63, Lsc_x0_sign_done
    frintz  d2, d1
    fcmp    d1, d2
    b.ne    Lsc_x0_sign_done
    movz    x15, #0x4340, lsl #48
    cmp     x7, x15
    b.hs    Lsc_x0_sign_done
    fcvtzs  x15, d1
    tbz     x15, #0, Lsc_x0_sign_done
    movz    x17, #0x8000, lsl #48
Lsc_x0_sign_done:
    tbnz    x5, #63, Lsc_x0_negy
    fmov    d0, x17
    br      x16
Lsc_x0_negy:
    movz    x14, #0x3ff0, lsl #48
    orr     x14, x14, x17
    fmov    d0, x14
    movi    d1, #0
    fdiv    d0, d0, d1
    br      x16

Lsc_x_inf:
    mov     x17, #0
    tbz     x4, #63, Lsc_xi_sign_done
    frintz  d2, d1
    fcmp    d1, d2
    b.ne    Lsc_xi_sign_done
    movz    x15, #0x4340, lsl #48
    cmp     x7, x15
    b.hs    Lsc_xi_sign_done
    fcvtzs  x15, d1
    tbz     x15, #0, Lsc_xi_sign_done
    movz    x17, #0x8000, lsl #48
Lsc_xi_sign_done:
    tbnz    x5, #63, Lsc_xi_negy
    movz    x14, #0x7ff0, lsl #48
    orr     x14, x14, x17
    fmov    d0, x14
    br      x16
Lsc_xi_negy:
    fmov    d0, x17
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants and 128-entry log2 table (3 KB total).
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe  //   0
    .quad 0x3c7777d0ffda0d24, 0x3c7777d0ffda0d24  //  16
    .quad 0xbfe71547652b82fe, 0xbfe71547652b82fe  //  32
    .quad 0xbc6777d0ffda0d24, 0xbc6777d0ffda0d24  //  48
    .quad 0x3fdec709dc3a03fd, 0x3fdec709dc3a03fd  //  64
    .quad 0xbfd71547652b82fe, 0xbfd71547652b82fe  //  80
    .quad 0x3fd2776c50ef9bfe, 0x3fd2776c50ef9bfe  //  96
    .quad 0xbfcec709dc3a03fd, 0xbfcec709dc3a03fd  // 112
    .quad 0x3fca61762a7aded9, 0x3fca61762a7aded9  // 128
    .quad 0xbfc71547652b82fe, 0xbfc71547652b82fe  // 144
    .quad 0x3fc484b13d7c02a9, 0x3fc484b13d7c02a9  // 160
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef  // 176
    .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f  // 192
    .quad 0x43380000000003ff, 0x43380000000003ff  // 208
    .quad 0x3fe0000000000000, 0x3fe0000000000000  // 224
    .quad 0x3fc5555555555555, 0x3fc5555555555555  // 240
    .quad 0x3fa5555555555555, 0x3fa5555555555555  // 256
    .quad 0x3f81111111111111, 0x3f81111111111111  // 272
    .quad 0x3f56c16c16c16c17, 0x3f56c16c16c16c17  // 288
    .quad 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a  // 304
    .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a  // 320
    .quad 0x3ec71de3a556c734, 0x3ec71de3a556c734  // 336
    .quad 0x3e927e4fb7789f5c, 0x3e927e4fb7789f5c  // 352
    .quad 0x3e5ae64567f544e4, 0x3e5ae64567f544e4  // 368
    .quad 0x3e21eed8eff8d898, 0x3e21eed8eff8d898  // 384
    .quad 0x3de6124613a86d09, 0x3de6124613a86d09  // 400
    .quad 0x3da93974a8c07c9d, 0x3da93974a8c07c9d  // 416
    .quad 0x0010000000000000, 0x0010000000000000  // 432
    .quad 0x7fe0000000000000, 0x7fe0000000000000  // 448
    .quad 0x41d0000000000000, 0x41d0000000000000  // 464
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff  // 480
    .quad 0x408fe00000000000, 0x408fe00000000000  // 496
    .quad 0x000fffffffffffff, 0x000fffffffffffff  // 512
    .quad 0x3ff0000000000000, 0x3ff0000000000000  // 528
    .quad 0x0000100000000000, 0x0000100000000000  // 544
    .quad 0x00000000000003ff, 0x00000000000003ff  // 560
    .quad 0x0000000000000080, 0x0000000000000080  // 576

.p2align 4
Ltbl_inv_c:
    .quad 0x3ff0000000000000, 0x3fefc07f01fc07f0, 0x3fef81f81f81f820, 0x3fef44659e4a4271
    .quad 0x3fef07c1f07c1f08, 0x3feecc07b301ecc0, 0x3fee9131abf0b767, 0x3fee573ac901e574
    .quad 0x3fee1e1e1e1e1e1e, 0x3fede5d6e3f8868a, 0x3fedae6076b981db, 0x3fed77b654b82c34
    .quad 0x3fed41d41d41d41d, 0x3fed0cb58f6ec074, 0x3fecd85689039b0b, 0x3feca4b3055ee191
    .quad 0x3fec71c71c71c71c, 0x3fec3f8f01c3f8f0, 0x3fec0e070381c0e0, 0x3febdd2b899406f7
    .quad 0x3febacf914c1bad0, 0x3feb7d6c3dda338b, 0x3feb4e81b4e81b4f, 0x3feb2036406c80d9
    .quad 0x3feaf286bca1af28, 0x3feac5701ac5701b, 0x3fea98ef606a63be, 0x3fea6d01a6d01a6d
    .quad 0x3fea41a41a41a41a, 0x3fea16d3f97a4b02, 0x3fe9ec8e951033d9, 0x3fe9c2d14ee4a102
    .quad 0x3fe999999999999a, 0x3fe970e4f80cb872, 0x3fe948b0fcd6e9e0, 0x3fe920fb49d0e229
    .quad 0x3fe8f9c18f9c18fa, 0x3fe8d3018d3018d3, 0x3fe8acb90f6bf3aa, 0x3fe886e5f0abb04a
    .quad 0x3fe8618618618618, 0x3fe83c977ab2bedd, 0x3fe8181818181818, 0x3fe7f405fd017f40
    .quad 0x3fe7d05f417d05f4, 0x3fe7ad2208e0ecc3, 0x3fe78a4c8178a4c8, 0x3fe767dce434a9b1
    .quad 0x3fe745d1745d1746, 0x3fe724287f46debc, 0x3fe702e05c0b8170, 0x3fe6e1f76b4337c7
    .quad 0x3fe6c16c16c16c17, 0x3fe6a13cd1537290, 0x3fe6816816816817, 0x3fe661ec6a5122f9
    .quad 0x3fe642c8590b2164, 0x3fe623fa77016240, 0x3fe6058160581606, 0x3fe5e75bb8d015e7
    .quad 0x3fe5c9882b931057, 0x3fe5ac056b015ac0, 0x3fe58ed2308158ed, 0x3fe571ed3c506b3a
    .quad 0x3fe5555555555555, 0x3fe5390948f40feb, 0x3fe51d07eae2f815, 0x3fe5015015015015
    .quad 0x3fe4e5e0a72f0539, 0x3fe4cab88725af6e, 0x3fe4afd6a052bf5b, 0x3fe49539e3b2d067
    .quad 0x3fe47ae147ae147b, 0x3fe460cbc7f5cf9a, 0x3fe446f86562d9fb, 0x3fe42d6625d51f87
    .quad 0x3fe4141414141414, 0x3fe3fb013fb013fb, 0x3fe3e22cbce4a902, 0x3fe3c995a47babe7
    .quad 0x3fe3b13b13b13b14, 0x3fe3991c2c187f63, 0x3fe3813813813814, 0x3fe3698df3de0748
    .quad 0x3fe3521cfb2b78c1, 0x3fe33ae45b57bcb2, 0x3fe323e34a2b10bf, 0x3fe30d190130d190
    .quad 0x3fe2f684bda12f68, 0x3fe2e025c04b8097, 0x3fe2c9fb4d812ca0, 0x3fe2b404ad012b40
    .quad 0x3fe29e4129e4129e, 0x3fe288b01288b013, 0x3fe27350b8812735, 0x3fe25e22708092f1
    .quad 0x3fe2492492492492, 0x3fe23456789abcdf, 0x3fe21fb78121fb78, 0x3fe20b470c67c0d9
    .quad 0x3fe1f7047dc11f70, 0x3fe1e2ef3b3fb874, 0x3fe1cf06ada2811d, 0x3fe1bb4a4046ed29
    .quad 0x3fe1a7b9611a7b96, 0x3fe19453808ca29c, 0x3fe1811811811812, 0x3fe16e0689427379
    .quad 0x3fe15b1e5f75270d, 0x3fe1485f0e0acd3b, 0x3fe135c81135c811, 0x3fe12358e75d3033
    .quad 0x3fe1111111111111, 0x3fe0fef010fef011, 0x3fe0ecf56be69c90, 0x3fe0db20a88f4696
    .quad 0x3fe0c9714fbcda3b, 0x3fe0b7e6ec259dc8, 0x3fe0a6810a6810a7, 0x3fe0953f39010954
    .quad 0x3fe0842108421084, 0x3fe073260a47f7c6, 0x3fe0624dd2f1a9fc, 0x3fe05197f7d73404
    .quad 0x3fe0410410410410, 0x3fe03091b51f5e1a, 0x3fe0204081020408, 0x3fe0101010101010

.p2align 4
Ltbl_log_hi:
    .quad 0x0000000000000000, 0x3f86fe50b6f00000, 0x3f96e79685c20000, 0x3fa11cd1d5130000
    .quad 0x3fa6bad3758f0000, 0x3fac4dfab90b0000, 0x3fb0eb389fa28000, 0x3fb3aa2fdd280000
    .quad 0x3fb663f6fac90000, 0x3fb918a16e460000, 0x3fbbc84240ad8000, 0x3fbe72ec117f8000
    .quad 0x3fc08c588cda8000, 0x3fc1dcd197554000, 0x3fc32ae9e278c000, 0x3fc476a9f9840000
    .quad 0x3fc5c01a39fbc000, 0x3fc70742d4ef0000, 0x3fc84c2bd02f0000, 0x3fc98edd077e8000
    .quad 0x3fcacf5e2db50000, 0x3fcc0db6cdd94000, 0x3fcd49ee4c324000, 0x3fce840be74e8000
    .quad 0x3fcfbc16b9028000, 0x3fd0790adbb04000, 0x3fd11307dad30000, 0x3fd1ac05b2920000
    .quad 0x3fd24407ab0e0000, 0x3fd2db10fc4da000, 0x3fd37124cea4c000, 0x3fd406463b1b0000
    .quad 0x3fd49a784bcd2000, 0x3fd52dbdfc4ca000, 0x3fd5c01a39fbe000, 0x3fd6518fe4678000
    .quad 0x3fd6e221cd9d0000, 0x3fd771d2ba7f0000, 0x3fd800a563162000, 0x3fd88e9c72e0c000
    .quad 0x3fd91bba891f2000, 0x3fd9a802391e2000, 0x3fda33760a7f6000, 0x3fdabe18797f2000
    .quad 0x3fdb47ebf7388000, 0x3fdbd0f2e9e7a000, 0x3fdc592fad296000, 0x3fdce0a4923a6000
    .quad 0x3fdd6753e032e000, 0x3fdded3fd4424000, 0x3fde726aa1e76000, 0x3fdef6d67328e000
    .quad 0x3fdf7a8568cb0000, 0x3fdffd799a840000, 0x3fe03fda8b97a000, 0x3fe0809cf27f7000
    .quad 0x3fe0c10500d64000, 0x3fe10113b153d000, 0x3fe140c9faa1e000, 0x3fe18028cf729000
    .quad 0x3fe1bf311e95d000, 0x3fe1fde3d30e8000, 0x3fe23c41d4272000, 0x3fe27a4c0585d000
    .quad 0x3fe2b803473f8000, 0x3fe2f56875eb4000, 0x3fe3327c6ab4a000, 0x3fe36f3ffb6d9000
    .quad 0x3fe3abb3faa02000, 0x3fe3e7d9379f7000, 0x3fe423b07e987000, 0x3fe45f3a98a20000
    .quad 0x3fe49a784bcd2000, 0x3fe4d56a5b33d000, 0x3fe510118708b000, 0x3fe54a6e8ca54000
    .quad 0x3fe584822698a000, 0x3fe5be4d0cb51000, 0x3fe5f7cff41e1000, 0x3fe6310b8f553000
    .quad 0x3fe66a008e479000, 0x3fe6a2af9e5a1000, 0x3fe6db196a762000, 0x3fe7133e9b157000
    .quad 0x3fe74b1fd64e0000, 0x3fe782bdbfdda000, 0x3fe7ba18f9350000, 0x3fe7f1322182d000
    .quad 0x3fe82809d5be7000, 0x3fe85ea0b0b28000, 0x3fe894f74b06f000, 0x3fe8cb0e3b4b4000
    .quad 0x3fe900e616000000, 0x3fe9367f6da0b000, 0x3fe96bdad2acb000, 0x3fe9a0f8d3b0e000
    .quad 0x3fe9d5d9fd501000, 0x3fea0a7eda4c1000, 0x3fea3ee7f38e2000, 0x3fea7315d02f2000
    .quad 0x3feaa708f5801000, 0x3feadac1e711d000, 0x3feb0e4126bcd000, 0x3feb418734a90000
    .quad 0x3feb74948f553000, 0x3feba769b39e5000, 0x3febda071cc68000, 0x3fec0c6d447c6000
    .quad 0x3fec3e9ca2e1a000, 0x3fec7095ae91e000, 0x3feca258dca93000, 0x3fecd3e6a0ca9000
    .quad 0x3fed053f6d261000, 0x3fed3663b27f3000, 0x3fed6753e032f000, 0x3fed9810643d6000
    .quad 0x3fedc899ab3ff000, 0x3fedf8f02086b000, 0x3fee29142e0e0000, 0x3fee59063c882000
    .quad 0x3fee88c6b3627000, 0x3feeb855f8ca9000, 0x3feee7b471b3b000, 0x3fef16e281db7000
    .quad 0x3fef45e08bcf0000, 0x3fef74aef0efb000, 0x3fefa34e1177c000, 0x3fefd1be4c7f3000

.p2align 4
Ltbl_log_lo:
    .quad 0x0000000000000000, 0xbd3ef5d00e390a00, 0x3d4a45314dc4fc42, 0x3d3a0976c0a2827d
    .quad 0xbcf3c6764fc87b4a, 0xbd452842c1c1e586, 0x3d3f9ab3cf74baba, 0xbd2c7a4ff65ddbc9
    .quad 0x3d33167ccc538261, 0x3d49ad57391924a7, 0x3d45dd31d962d373, 0x3d42d90e5edaecee
    .quad 0xbd2871a7610e40bd, 0xbd4484a15babcf88, 0xbd41e5e0ae0d3f8a, 0xbd31659d8e2d7d38
    .quad 0x3d46879fa00b120a, 0x3d13f94e00e7d6bc, 0x3d1d97ee9124773b, 0xbd3e41fa0a62e6ae
    .quad 0xbd436c101ee13440, 0x3d3bdc81c4db3134, 0x3d496fc8f4b56502, 0xbd45b338360c2ae2
    .quad 0xbd47f5dc57266758, 0xbd4fed21f9cb2cc5, 0x3d46eb9612e0b4f3, 0xbd4f1f5ae718f241
    .quad 0x3d3ce60916e52e91, 0xbd354243b21709ce, 0x3d4bd9b32266d92c, 0x3d3125d6cbcd1095
    .quad 0xbd31d406db502403, 0xbd429904613e33c0, 0xbd42f0c0bfe9dbec, 0xbd31646b761c48de
    .quad 0x3d49bcaf1aa4168a, 0xbd33106e404cabb7, 0xbd2d5e6a8a4fb059, 0xbd4bb4b69336b66e
    .quad 0xbd41ee969a95f529, 0x3d2979a5db68721d, 0x3cf4275f1035e5e8, 0xbd06e3cb71b554e7
    .quad 0x3d250520a377c7ec, 0xbd4f9ea977a639c0, 0xbd32a606046ad444, 0xbd3e0cda8bd74461
    .quad 0x3d441dfc7d7c3321, 0xbd43676289cd3dd4, 0xbd465be75cc3da17, 0x3d2103e8f00d41c8
    .quad 0x3d3b3b3864c60011, 0xbcf9518ce032f41d, 0xbd4a0331af2e6fea, 0x3cfea92d9e0e8ac2
    .quad 0xbd45669df6a2b592, 0xbd4c56138c894641, 0x3d450e785694a8c6, 0x3d4da93ae3a5f451
    .quad 0x3cdbc76a2753b99b, 0x3d22642415d47384, 0x3d4f20203b3186a6, 0xbd401fea1ec47c71
    .quad 0xbd44bc302ffa76fb, 0xbd1b3d7b0e65d2ce, 0xbd3ac9bca36fd02e, 0x3d262404772a151d
    .quad 0x3d266cccab240e90, 0x3ce66ae2a7ada553, 0xbd455a63e278bad5, 0x3d4ce2935fff809a
    .quad 0xbd41d406db502403, 0xbd23bb5921006679, 0xbd4c1c885adb21d3, 0x3d3c6d8d86531d56
    .quad 0xbd3661e393a16b95, 0x3d40d2abacfc0489, 0xbd49451cd394fe8d, 0x3d02101a9685c779
    .quad 0xbd4cd0cb4492f1bc, 0xbd1ebefecd51a1bf, 0xbd4ad89a083e072a, 0xbd3c20d74c0211bf
    .quad 0x3d4d4f1b95e0ff45, 0x3d495def21f8497b, 0x3d37204f55bbf90d, 0xbd1d45da26510033
    .quad 0x3d0cb6f70109b0f1, 0xbd4367bde40c5e6d, 0xbd0d2fe4574e09b9, 0xbd4109325dd5e814
    .quad 0x3d3667f21fa8423f, 0xbd43458cde69308c, 0x3d47d7bfb12454c5, 0x3d03f7a55cd2af4c
    .quad 0x3d166cccab240e90, 0x3d22ce6312ebb81d, 0xbd4f84be19cb9578, 0x3d18f7aac147fdc1
    .quad 0x3d434df378df21ad, 0xbd4f34baa74a7942, 0xbd4e50a1644ac794, 0x3d117b2f1731efbe
    .quad 0x3d36d25a5b8a19b2, 0xbd4a6fc41e0487ad, 0xbd2924ae921f7eca, 0xbd3164e932b2d51c
    .quad 0x3d054cda62d3926e, 0x3d2c760bc9b188c4, 0x3d38b1aff71c8605, 0xbd4be4f6f22dbbad
    .quad 0xbd4da6339da288fc, 0x3d2d5297837adb4b, 0xbd47c407050799bf, 0x3d48530f101bad19
    .quad 0x3d45b1799ceaeb51, 0xbd1a768216f872eb, 0x3d2401fbaaa67e3c, 0x3d3672b0c88d4dd6
    .quad 0xbd4635577970e040, 0xbd4c13cad28e6311, 0xbd4abe0a48f83604, 0x3d48c0ec864a3085
    .quad 0x3d495539356f93dc, 0xbd048a179268271d, 0x3d319b14945cf6ba, 0xbd441af53778c7cc
