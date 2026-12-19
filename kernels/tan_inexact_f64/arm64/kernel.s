// void tan_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = tan(x[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision tangent:
//   - Fast path (2^-200 <= |x| < 2^20): 3-piece Cody-Waite reduction mod pi/2
//     (exact Knuth TwoSum + PI2_3 tail) yielding q = k & 1 and (r, rl).
//   - Parallel sin(r) and cos(r) polynomials with (hi, lo) tails:
//       s_hi = r, s_lo = rl*c_hi + r^3*P_s(r^2)   (refined with r^2_lo)
//       c_hi = 1 - 0.5*r^2, c_lo = ((1 - c_hi) - 0.5*r^2) - r*rl + r^4*P_c(r^2)
//   - Select (num, den) by q & 1:
//       q even: (s, c),  q odd: (-c, s)
//   - Single refined division:
//       inv = 1/den_hi; w = num_hi*inv;
//       rem = fma(-w, den_hi, num_hi) + fma(-w, den_lo, num_lo);
//       res = fma(rem, inv, w).
//   - Slow path handles +-0, subnormals (FE_UNDERFLOW), tiny |x| < 2^-200,
//     large |x| >= 2^20 (clean-room Payne-Hanek mod pi/2), +-inf (FE_INVALID),
//     and NaN (x + x).
//
// Out may alias x exactly.

.text
.globl _tan_inexact_f64
.p2align 2
_tan_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK  = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // LO_BOUND  = 2^-200
    ldr     q10, [x9, #32]              // SPAN      = 2^20 - 2^-200
    ldr     q11, [x9, #48]              // INV_PI2   = 2/pi
    ldr     q12, [x9, #64]              // MAGIC     = 1.5*2^52
    ldr     q13, [x9, #80]              // PI2_1
    ldr     q14, [x9, #96]              // PI2_2
    ldr     q15, [x9, #112]             // PI2_3

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Domain check: 2^-200 <= |x| < 2^20
    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    sub     v2.2d, v2.2d, v9.2d
    sub     v3.2d, v3.2d, v9.2d
    cmhs    v2.2d, v2.2d, v10.2d
    cmhs    v3.2d, v3.2d, v10.2d
    orr     v2.16b, v2.16b, v3.16b
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbnz    x10, Lquad_slow

    // Interleaved Cody-Waite reduction mod pi/2 (Knuth TwoSum + PI2_3)
    mov     v2.16b, v12.16b
    mov     v3.16b, v12.16b
    fmla    v2.2d, v0.2d, v11.2d        // k_magicA
    fmla    v3.2d, v1.2d, v11.2d        // k_magicB
    fsub    v4.2d, v2.2d, v12.2d        // kA
    fsub    v5.2d, v3.2d, v12.2d        // kB
    shl     v6.2d, v2.2d, #63
    shl     v7.2d, v3.2d, #63
    sshr    v6.2d, v6.2d, #63           // q_oddA
    sshr    v7.2d, v7.2d, #63           // q_oddB

    fmls    v0.2d, v4.2d, v13.2d        // r1A
    fmls    v1.2d, v5.2d, v13.2d        // r1B
    fneg    v16.2d, v4.2d
    fneg    v17.2d, v5.2d
    fmul    v16.2d, v16.2d, v14.2d      // wA
    fmul    v17.2d, v17.2d, v14.2d      // wB
    fadd    v18.2d, v0.2d, v16.2d       // r2A
    fadd    v19.2d, v1.2d, v17.2d       // r2B
    fsub    v20.2d, v18.2d, v0.2d       // vA
    fsub    v21.2d, v19.2d, v1.2d       // vB
    fsub    v22.2d, v18.2d, v20.2d      // r2A - vA
    fsub    v23.2d, v19.2d, v21.2d      // r2B - vB
    fsub    v0.2d, v0.2d, v22.2d
    fsub    v1.2d, v1.2d, v23.2d
    fsub    v16.2d, v16.2d, v20.2d
    fsub    v17.2d, v17.2d, v21.2d
    fadd    v0.2d, v0.2d, v16.2d        // e2A
    fadd    v1.2d, v1.2d, v17.2d        // e2B
    fmls    v0.2d, v4.2d, v15.2d        // r_loA
    fmls    v1.2d, v5.2d, v15.2d        // r_loB
    fadd    v2.2d, v18.2d, v0.2d        // rA
    fadd    v3.2d, v19.2d, v1.2d        // rB
    fsub    v18.2d, v18.2d, v2.2d
    fsub    v19.2d, v19.2d, v3.2d
    fadd    v0.2d, v18.2d, v0.2d        // rlA
    fadd    v1.2d, v19.2d, v1.2d        // rlB

    // r2_hi, r2_lo, rr, rr2
    fmul    v4.2d, v2.2d, v2.2d         // r2_hiA
    fmul    v5.2d, v3.2d, v3.2d         // r2_hiB
    fneg    v16.2d, v4.2d
    fneg    v17.2d, v5.2d
    fmla    v16.2d, v2.2d, v2.2d
    fmla    v17.2d, v3.2d, v3.2d
    fadd    v18.2d, v2.2d, v2.2d
    fadd    v19.2d, v3.2d, v3.2d
    fmla    v16.2d, v18.2d, v0.2d       // r2_loA
    fmla    v17.2d, v19.2d, v1.2d       // r2_loB
    fadd    v18.2d, v4.2d, v16.2d       // rrA
    fadd    v19.2d, v5.2d, v17.2d       // rrB
    fmul    v20.2d, v18.2d, v18.2d      // rr2A
    fmul    v21.2d, v19.2d, v19.2d      // rr2B

    // Interleaved 2-way Horner P_s(rr) -> v22, v23
    ldr     q26, [x9, #240]             // s15
    ldr     q27, [x9, #224]             // s13
    ldr     q22, [x9, #208]             // s11
    ldr     q24, [x9, #192]             // s9
    mov     v23.16b, v22.16b
    mov     v25.16b, v24.16b
    fmla    v22.2d, v26.2d, v20.2d
    fmla    v23.2d, v26.2d, v21.2d
    fmla    v24.2d, v27.2d, v20.2d
    fmla    v25.2d, v27.2d, v21.2d
    ldr     q26, [x9, #176]             // s7
    ldr     q27, [x9, #160]             // s5
    mov     v28.16b, v26.16b
    mov     v29.16b, v27.16b
    fmla    v26.2d, v22.2d, v20.2d
    fmla    v28.2d, v23.2d, v21.2d
    fmla    v27.2d, v24.2d, v20.2d
    fmla    v29.2d, v25.2d, v21.2d
    ldr     q22, [x9, #144]             // s3
    mov     v23.16b, v22.16b
    fmla    v22.2d, v26.2d, v20.2d      // eA
    fmla    v23.2d, v28.2d, v21.2d      // eB
    fmla    v22.2d, v27.2d, v18.2d      // P_sA
    fmla    v23.2d, v29.2d, v19.2d      // P_sB

    // Interleaved 2-way Horner P_c(rr) -> v24, v25
    ldr     q26, [x9, #352]             // c16
    ldr     q27, [x9, #336]             // c14
    ldr     q24, [x9, #320]             // c12
    ldr     q28, [x9, #304]             // c10
    mov     v25.16b, v24.16b
    mov     v29.16b, v28.16b
    fmla    v24.2d, v26.2d, v20.2d
    fmla    v25.2d, v26.2d, v21.2d
    fmla    v28.2d, v27.2d, v20.2d
    fmla    v29.2d, v27.2d, v21.2d
    ldr     q26, [x9, #288]             // c8
    ldr     q27, [x9, #272]             // c6
    mov     v30.16b, v26.16b
    mov     v31.16b, v27.16b
    fmla    v26.2d, v24.2d, v20.2d
    fmla    v30.2d, v25.2d, v21.2d
    fmla    v27.2d, v28.2d, v20.2d
    fmla    v31.2d, v29.2d, v21.2d
    ldr     q24, [x9, #256]             // c4
    mov     v25.16b, v24.16b
    fmla    v24.2d, v26.2d, v20.2d      // eA
    fmla    v25.2d, v30.2d, v21.2d      // eB
    fmla    v24.2d, v27.2d, v18.2d      // P_cA
    fmla    v25.2d, v31.2d, v19.2d      // P_cB

    // (s_hi, s_lo) -> (v20, v22) for A, (v21, v23) for B
    fmul    v26.2d, v2.2d, v4.2d        // r3A
    fmul    v27.2d, v3.2d, v5.2d        // r3B
    fneg    v28.2d, v26.2d
    fneg    v29.2d, v27.2d
    fmla    v28.2d, v2.2d, v4.2d
    fmla    v29.2d, v3.2d, v5.2d
    fmla    v28.2d, v2.2d, v16.2d
    fmla    v29.2d, v3.2d, v17.2d
    fmla    v28.2d, v0.2d, v4.2d
    fmla    v29.2d, v1.2d, v5.2d
    ldr     q30, [x9, #144]             // s3
    fmul    v28.2d, v28.2d, v30.2d
    fmul    v29.2d, v29.2d, v30.2d
    fmla    v28.2d, v26.2d, v22.2d
    fmla    v29.2d, v27.2d, v23.2d
    fadd    v28.2d, v0.2d, v28.2d       // s_raw_loA
    fadd    v29.2d, v1.2d, v29.2d       // s_raw_loB
    fadd    v20.2d, v2.2d, v28.2d       // s_hiA
    fadd    v21.2d, v3.2d, v29.2d       // s_hiB
    fsub    v22.2d, v2.2d, v20.2d
    fsub    v23.2d, v3.2d, v21.2d
    fadd    v22.2d, v22.2d, v28.2d      // s_loA
    fadd    v23.2d, v23.2d, v29.2d      // s_loB

    // (c_hi, c_lo) -> (v24, v28) for A, (v25, v29) for B
    fmov    v26.2d, #-0.5
    fmov    v27.2d, #1.0
    fmul    v4.2d, v4.2d, v26.2d        // hA
    fmul    v5.2d, v5.2d, v26.2d        // hB
    fmul    v16.2d, v16.2d, v26.2d      // hlA
    fmul    v17.2d, v17.2d, v26.2d      // hlB
    fadd    v0.2d, v27.2d, v4.2d        // tA
    fadd    v1.2d, v27.2d, v5.2d        // tB
    fsub    v2.2d, v27.2d, v0.2d
    fsub    v3.2d, v27.2d, v1.2d
    fadd    v2.2d, v2.2d, v4.2d
    fadd    v3.2d, v3.2d, v5.2d
    fadd    v2.2d, v2.2d, v16.2d
    fadd    v3.2d, v3.2d, v17.2d
    fmul    v18.2d, v18.2d, v18.2d      // rrA^2
    fmul    v19.2d, v19.2d, v19.2d      // rrB^2
    fmla    v2.2d, v18.2d, v24.2d       // c_raw_loA
    fmla    v3.2d, v19.2d, v25.2d       // c_raw_loB
    fadd    v24.2d, v0.2d, v2.2d        // c_hiA
    fadd    v25.2d, v1.2d, v3.2d        // c_hiB
    fsub    v28.2d, v0.2d, v24.2d
    fsub    v29.2d, v1.2d, v25.2d
    fadd    v28.2d, v28.2d, v2.2d       // c_loA
    fadd    v29.2d, v29.2d, v3.2d       // c_loB

    // Select (num_hi, num_lo) in (v4, v16) / (v5, v17)
    //        (den_hi, den_lo) in (v18, v30) / (v19, v31)
    fneg    v0.2d, v24.2d               // -c_hiA
    fneg    v1.2d, v25.2d               // -c_hiB
    fneg    v2.2d, v28.2d               // -c_loA
    fneg    v3.2d, v29.2d               // -c_loB
    mov     v4.16b, v6.16b
    mov     v5.16b, v7.16b
    mov     v16.16b, v6.16b
    mov     v17.16b, v7.16b
    mov     v18.16b, v6.16b
    mov     v19.16b, v7.16b
    mov     v30.16b, v6.16b
    mov     v31.16b, v7.16b
    bsl     v4.16b, v0.16b, v20.16b     // num_hiA
    bsl     v5.16b, v1.16b, v21.16b     // num_hiB
    bsl     v16.16b, v2.16b, v22.16b    // num_loA
    bsl     v17.16b, v3.16b, v23.16b    // num_loB
    bsl     v18.16b, v20.16b, v24.16b   // den_hiA
    bsl     v19.16b, v21.16b, v25.16b   // den_hiB
    bsl     v30.16b, v22.16b, v28.16b   // den_loA
    bsl     v31.16b, v23.16b, v29.16b   // den_loB

    // Back-to-back fdiv hides latency; single FMA refinement.
    fdiv    v0.2d, v27.2d, v18.2d       // invA
    fdiv    v1.2d, v27.2d, v19.2d       // invB
    fmul    v2.2d, v4.2d, v0.2d         // wA
    fmul    v3.2d, v5.2d, v1.2d         // wB
    fmls    v4.2d, v2.2d, v18.2d
    fmls    v5.2d, v3.2d, v19.2d
    fmls    v16.2d, v2.2d, v30.2d
    fmls    v17.2d, v3.2d, v31.2d
    fadd    v4.2d, v4.2d, v16.2d
    fadd    v5.2d, v5.2d, v17.2d
    fmla    v2.2d, v4.2d, v0.2d         // resA
    fmla    v3.2d, v5.2d, v1.2d         // resB

    stp     q2, q3, [x1]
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

.p2align 4
Lpair:
    cmp     x2, #2
    b.lo    Ltail

    ldr     q0, [x0]                    // x

    // Domain check: 2^-200 <= |x| < 2^20
    and     v2.16b, v0.16b, v8.16b
    sub     v2.2d, v2.2d, v9.2d
    cmhs    v2.2d, v2.2d, v10.2d
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbnz    x10, Lpair_slow

    // Cody-Waite reduction mod pi/2 (exact Knuth TwoSum for r2 = r1 - k*PI2_2)
    mov     v1.16b, v12.16b
    fmla    v1.2d, v0.2d, v11.2d        // k_magic = fma(x, 2/pi, MAGIC)
    fsub    v2.2d, v1.2d, v12.2d        // k
    shl     v6.2d, v1.2d, #63
    sshr    v6.2d, v6.2d, #63           // q_odd = (k & 1) ? ~0 : 0

    fmls    v0.2d, v2.2d, v13.2d        // r1 = x - k*PI2_1
    fneg    v3.2d, v2.2d
    fmul    v3.2d, v3.2d, v14.2d        // w = -k*PI2_2
    fadd    v4.2d, v0.2d, v3.2d         // r2 = r1 + w
    fsub    v5.2d, v4.2d, v0.2d         // v = r2 - r1
    fsub    v7.2d, v4.2d, v5.2d         // r2 - v
    fsub    v0.2d, v0.2d, v7.2d         // r1 - (r2 - v)
    fsub    v3.2d, v3.2d, v5.2d         // w - v
    fadd    v0.2d, v0.2d, v3.2d         // e2
    fmls    v0.2d, v2.2d, v15.2d        // r_lo = e2 - k*PI2_3
    fadd    v1.2d, v4.2d, v0.2d         // r
    fsub    v4.2d, v4.2d, v1.2d         // r2 - r
    fadd    v0.2d, v4.2d, v0.2d         // rl

    // Evaluate parallel sin(r, rl) and cos(r, rl) polynomials
    fmul    v2.2d, v1.2d, v1.2d         // r2_hi
    fneg    v3.2d, v2.2d
    fmla    v3.2d, v1.2d, v1.2d         // r2_lo_part = fma(r, r, -r2_hi)
    fadd    v4.2d, v1.2d, v1.2d
    fmla    v3.2d, v4.2d, v0.2d         // r2_lo = r2_lo_part + 2*r*rl
    fadd    v4.2d, v2.2d, v3.2d         // rr = r2_hi + r2_lo

    // sin poly P_s(rr) in v16 (7 terms: s3..s15)
    ldr     q16, [x9, #240]             // s15
    ldr     q17, [x9, #224]             // s13
    fmla    v17.2d, v16.2d, v4.2d
    ldr     q16, [x9, #208]             // s11
    fmla    v16.2d, v17.2d, v4.2d
    ldr     q17, [x9, #192]             // s9
    fmla    v17.2d, v16.2d, v4.2d
    ldr     q16, [x9, #176]             // s7
    fmla    v16.2d, v17.2d, v4.2d
    ldr     q17, [x9, #160]             // s5
    fmla    v17.2d, v16.2d, v4.2d
    ldr     q16, [x9, #144]             // s3
    fmla    v16.2d, v17.2d, v4.2d       // P_s(rr)

    // cos poly P_c(rr) in v18 (7 terms: c4..c16)
    ldr     q18, [x9, #352]             // c16
    ldr     q19, [x9, #336]             // c14
    fmla    v19.2d, v18.2d, v4.2d
    ldr     q18, [x9, #320]             // c12
    fmla    v18.2d, v19.2d, v4.2d
    ldr     q19, [x9, #304]             // c10
    fmla    v19.2d, v18.2d, v4.2d
    ldr     q18, [x9, #288]             // c8
    fmla    v18.2d, v19.2d, v4.2d
    ldr     q19, [x9, #272]             // c6
    fmla    v19.2d, v18.2d, v4.2d
    ldr     q18, [x9, #256]             // c4
    fmla    v18.2d, v19.2d, v4.2d       // P_c(rr)

    // Build (s_hi, s_lo):
    //   r3 = r * r2_hi; r3_lo = fma(r, r2_hi, -r3) + r*r2_lo + rl*r2_hi
    //   s_lo = rl + r3*P_s + s3*r3_lo  (where s3 = -1/6)
    fmul    v17.2d, v1.2d, v2.2d        // r3
    fneg    v19.2d, v17.2d
    fmla    v19.2d, v1.2d, v2.2d        // r*r2_hi - r3
    fmla    v19.2d, v1.2d, v3.2d        // + r*r2_lo
    fmla    v19.2d, v0.2d, v2.2d        // + rl*r2_hi
    ldr     q20, [x9, #144]             // s3
    fmul    v19.2d, v19.2d, v20.2d      // s3*r3_lo
    fmla    v19.2d, v17.2d, v16.2d      // + r3*P_s
    fadd    v19.2d, v0.2d, v19.2d       // s_raw_lo
    fadd    v20.2d, v1.2d, v19.2d       // s_hi
    fsub    v21.2d, v1.2d, v20.2d       // r - s_hi
    fadd    v21.2d, v21.2d, v19.2d      // s_lo

    // Build (c_hi, c_lo):
    //   h = -0.5*r2_hi; hl = -0.5*r2_lo
    //   t = 1 + h; tl = ((1 - t) + h) + hl + rr^2 * P_c
    fmov    v22.2d, #-0.5
    fmov    v23.2d, #1.0
    fmul    v2.2d, v2.2d, v22.2d        // h
    fmul    v3.2d, v3.2d, v22.2d        // hl
    fadd    v24.2d, v23.2d, v2.2d       // t
    fsub    v25.2d, v23.2d, v24.2d      // 1 - t
    fadd    v25.2d, v25.2d, v2.2d       // (1 - t) + h
    fadd    v25.2d, v25.2d, v3.2d       // + hl
    fmul    v4.2d, v4.2d, v4.2d         // rr^2
    fmla    v25.2d, v4.2d, v18.2d       // c_raw_lo
    fadd    v26.2d, v24.2d, v25.2d      // c_hi
    fsub    v27.2d, v24.2d, v26.2d      // t - c_hi
    fadd    v27.2d, v27.2d, v25.2d      // c_lo

    // Select (num_hi, num_lo) = q_odd ? (-c_hi, -c_lo) : (s_hi, s_lo)
    //        (den_hi, den_lo) = q_odd ? ( s_hi,  s_lo) : (c_hi, c_lo)
    fneg    v28.2d, v26.2d
    fneg    v29.2d, v27.2d
    mov     v0.16b, v6.16b
    mov     v1.16b, v6.16b
    mov     v2.16b, v6.16b
    bsl     v0.16b, v28.16b, v20.16b    // num_hi
    bsl     v1.16b, v29.16b, v21.16b    // num_lo
    bsl     v2.16b, v20.16b, v26.16b    // den_hi
    bsl     v6.16b, v21.16b, v27.16b    // den_lo

    // Single refined division:
    //   inv = 1 / den_hi; w = num_hi * inv
    //   rem = fma(-w, den_hi, num_hi) + fma(-w, den_lo, num_lo)
    //   res = fma(rem, inv, w)
    fdiv    v3.2d, v23.2d, v2.2d        // inv
    fmul    v4.2d, v0.2d, v3.2d         // w
    fmls    v0.2d, v4.2d, v2.2d         // num_hi - w*den_hi
    fmls    v1.2d, v4.2d, v6.2d         // num_lo - w*den_lo
    fadd    v0.2d, v0.2d, v1.2d         // rem
    fmla    v4.2d, v0.2d, v3.2d         // res

    str     q4, [x1], #16
    add     x0, x0, #16
    sub     x2, x2, #2
    b       Lpair

Lpair_slow:
    mov     x11, #2
Lpair_slow_loop:
    ldr     d0, [x0], #8
    adr     x16, Lpair_slow_ret
    b       Lscalar
Lpair_slow_ret:
    str     d0, [x1], #8
    subs    x11, x11, #1
    b.ne    Lpair_slow_loop
    sub     x2, x2, #2
    b       Lpair

Ltail:
    cbz     x2, Ldone
    ldr     d0, [x0]
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     d0, [x1]

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// Scalar fallback: d0 = x, returns in d0, jumps to x16.
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    // +-0.0 -> x
    cbz     x13, Ls_ret
    // Subnormal -> touch x*x (FE_UNDERFLOW), return x
    movz    x14, #0x0010, lsl #48
    cmp     x13, x14
    b.lo    Ls_subnormal
    // Tiny normal |x| < 2^-200 -> return x (exact to 0.5 ULP, no flags)
    movz    x14, #0x3370, lsl #48
    cmp     x13, x14
    b.lo    Ls_ret
    // inf / NaN
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hs    Ls_inf_nan
    // Huge |x| >= 2^20 -> Payne-Hanek
    movz    x14, #0x4130, lsl #48
    cmp     x13, x14
    b.hs    Ls_ph

    // Cody-Waite scalar
    fmadd   d1, d0, d11, d12            // k_magic
    fsub    d2, d1, d12                 // k
    fmov    x14, d1                     // q = k_magic & 1
    fmsub   d3, d2, d13, d0             // r1
    fneg    d4, d2
    fmul    d4, d4, d14                 // w
    fadd    d5, d3, d4                  // r2
    fsub    d6, d5, d3
    fsub    d7, d5, d6
    fsub    d3, d3, d7
    fsub    d4, d4, d6
    fadd    d3, d3, d4                  // e2
    fmsub   d3, d2, d15, d3             // r_lo
    fadd    d0, d5, d3                  // r
    fsub    d5, d5, d0
    fadd    d1, d5, d3                  // rl
    b       Ls_eval

Ls_subnormal:
    fmul    d1, d0, d0
Ls_ret:
    br      x16

Ls_inf_nan:
    b.eq    Ls_inf
    fadd    d0, d0, d0
    br      x16
Ls_inf:
    fsub    d0, d0, d0                  // qNaN + FE_INVALID
    br      x16

Ls_ph:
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
Lph_mul_pi2:
    ldr     d2, [x9, #368]              // PI2_HI
    ldr     d3, [x9, #376]              // PI2_LO
    fmul    d4, d0, d2
    fneg    d5, d4
    fmadd   d5, d0, d2, d5
    fmul    d6, d1, d2
    fmadd   d6, d0, d3, d6
    fadd    d5, d5, d6
    fadd    d0, d4, d5
    fsub    d4, d4, d0
    fadd    d1, d4, d5

// d0 = r, d1 = rl, x14 bit 0 = q_odd
Ls_eval:
    fmul    d2, d0, d0                  // r2_hi
    fneg    d3, d2
    fmadd   d3, d0, d0, d3
    fadd    d4, d0, d0
    fmadd   d3, d4, d1, d3              // r2_lo
    fadd    d4, d2, d3                  // rr

    // P_s(rr)
    ldr     d16, [x9, #240]
    ldr     d17, [x9, #224]
    fmadd   d17, d16, d4, d17
    ldr     d16, [x9, #208]
    fmadd   d16, d17, d4, d16
    ldr     d17, [x9, #192]
    fmadd   d17, d16, d4, d17
    ldr     d16, [x9, #176]
    fmadd   d16, d17, d4, d16
    ldr     d17, [x9, #160]
    fmadd   d17, d16, d4, d17
    ldr     d16, [x9, #144]
    fmadd   d16, d17, d4, d16

    // P_c(rr)
    ldr     d18, [x9, #352]
    ldr     d19, [x9, #336]
    fmadd   d19, d18, d4, d19
    ldr     d18, [x9, #320]
    fmadd   d18, d19, d4, d18
    ldr     d19, [x9, #304]
    fmadd   d19, d18, d4, d19
    ldr     d18, [x9, #288]
    fmadd   d18, d19, d4, d18
    ldr     d19, [x9, #272]
    fmadd   d19, d18, d4, d19
    ldr     d18, [x9, #256]
    fmadd   d18, d19, d4, d18

    // (s_hi, s_lo)
    fmul    d17, d0, d2
    fneg    d19, d17
    fmadd   d19, d0, d2, d19
    fmadd   d19, d0, d3, d19
    fmadd   d19, d1, d2, d19
    ldr     d20, [x9, #144]
    fmul    d19, d19, d20
    fmadd   d19, d17, d16, d19
    fadd    d19, d1, d19
    fadd    d20, d0, d19
    fsub    d21, d0, d20
    fadd    d21, d21, d19

    // (c_hi, c_lo)
    fmov    d22, #-0.5
    fmov    d23, #1.0
    fmul    d2, d2, d22
    fmul    d3, d3, d22
    fadd    d24, d23, d2
    fsub    d25, d23, d24
    fadd    d25, d25, d2
    fadd    d25, d25, d3
    fmul    d4, d4, d4
    fmadd   d25, d4, d18, d25
    fadd    d26, d24, d25
    fsub    d27, d24, d26
    fadd    d27, d27, d25

    tst     x14, #1
    b.ne    Ls_odd
    // even: num = s, den = c
    fmov    d0, d20
    fmov    d1, d21
    fmov    d2, d26
    fmov    d6, d27
    b       Ls_div
Ls_odd:
    // odd: num = -c, den = s
    fneg    d0, d26
    fneg    d1, d27
    fmov    d2, d20
    fmov    d6, d21
Ls_div:
    fdiv    d3, d23, d2
    fmul    d4, d0, d3
    fmsub   d0, d4, d2, d0
    fmsub   d1, d4, d6, d1
    fadd    d0, d0, d1
    fmadd   d0, d0, d3, d4
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x7fffffffffffffff, 0x7fffffffffffffff  //   0: ABS_MASK
    .quad   0x3370000000000000, 0x3370000000000000  //  16: LO_BOUND (2^-200)
    .quad   0x0dc0000000000000, 0x0dc0000000000000  //  32: SPAN (2^20 - 2^-200)
    .quad   0x3fe45f306dc9c883, 0x3fe45f306dc9c883  //  48: INV_PI2 (2/pi)
    .quad   0x4338000000000000, 0x4338000000000000  //  64: MAGIC (1.5*2^52)
    .quad   0x3ff921fb54400000, 0x3ff921fb54400000  //  80: PI2_1
    .quad   0x3dd0b4611a600000, 0x3dd0b4611a600000  //  96: PI2_2
    .quad   0x3ba3198a2e037073, 0x3ba3198a2e037073  // 112: PI2_3
    .quad   1, 1                                    // 128: unused pad
    .quad   0xbfc5555555555555, 0xbfc5555555555555  // 144: s3
    .quad   0x3f81111111111110, 0x3f81111111111110  // 160: s5
    .quad   0xbf2a01a01a019938, 0xbf2a01a01a019938  // 176: s7
    .quad   0x3ec71de3a5460a17, 0x3ec71de3a5460a17  // 192: s9
    .quad   0xbe5ae645412d7c83, 0xbe5ae645412d7c83  // 208: s11
    .quad   0x3de61217f18c2927, 0x3de61217f18c2927  // 224: s13
    .quad   0xbd6ab17db2f2454b, 0xbd6ab17db2f2454b  // 240: s15
    .quad   0x3fa5555555555555, 0x3fa5555555555555  // 256: c4
    .quad   0xbf56c16c16c16c16, 0xbf56c16c16c16c16  // 272: c6
    .quad   0x3efa01a01a019d0b, 0x3efa01a01a019d0b  // 288: c8
    .quad   0xbe927e4fb7712db0, 0xbe927e4fb7712db0  // 304: c10
    .quad   0x3e21eed8deb9f073, 0x3e21eed8deb9f073  // 320: c12
    .quad   0xbda9394ba17742b1, 0xbda9394ba17742b1  // 336: c14
    .quad   0x3d2ab7860bd01707, 0x3d2ab7860bd01707  // 352: c16
    .quad   0x3ff921fb54442d18                      // 368: PI2_HI
    .quad   0x3c91a62633145c07                      // 376: PI2_LO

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
