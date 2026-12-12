// void cbrt_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = cbrt(x[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision cube root with no lookup table and no
// dependency on any C library. For normal nonzero x:
//   e = biased exponent of |x| in [1, 2046]
//   u = e + 2046, q = (u * 0x5556) >> 16 == u / 3, rem = u - 3*q in {0, 1, 2}
//   m = |x| normalized to [1, 2), m_scaled = m * 2^rem in [1, 8)
//   y0 = P_5(m) (2-way Horner, ~20-bit accuracy), y = y0 * 2^(rem/3)
//   One TwoProd-residual Halley step:
//     y2_hi = y*y, y2_lo = fma(y, y, -y2_hi)
//     r = fma(y2_hi, y, -m_scaled) + y2_lo * y
//     y1 = y - y * (r / (2*(y2_hi*y) + m_scaled))    (< 0.501 ULP)
//   out = copysign(y1 * 2^(q - 1023), x)
//
// Main loop processes 4 elements (two independent 2-lane NEON vectors) per
// iteration, interleaved to hide fdiv latency, loading ahead of stores so out
// may alias x. Subnormals, zeros, infinities and NaNs route to Lscalar.

.text
.globl _cbrt_inexact_f64
.p2align 2
_cbrt_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // SIGN_BIT = 0x8000000000000000
    ldr     q9,  [x9, #16]              // MIN_NORM = 0x0010000000000000
    ldr     q10, [x9, #32]              // NORM_SPAN = 0x7fe0000000000000
    ldr     q11, [x9, #48]              // MANT_MASK = 0x000fffffffffffff
    ldr     q12, [x9, #64]              // EXP_ONE   = 0x3ff0000000000000
    ldr     q13, [x9, #80]              // U_BIAS    = 2046
    ldr     q14, [x9, #96]              // DIV3_MUL  = 0x5556 (32-bit lanes)
    fmov    v15.2d, #2.0                // 2.0

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Strip sign, check normal nonzero: (ax - MIN_NORM) < NORM_SPAN.
    bic     v2.16b, v0.16b, v8.16b      // axA
    bic     v3.16b, v1.16b, v8.16b      // axB
    sub     v4.2d, v2.2d, v9.2d
    sub     v5.2d, v3.2d, v9.2d
    cmhs    v4.2d, v4.2d, v10.2d
    cmhs    v5.2d, v5.2d, v10.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    // Save signs in v0, v1.
    and     v0.16b, v0.16b, v8.16b      // signA
    and     v1.16b, v1.16b, v8.16b      // signB

    // Exponent division by 3: e = ax >> 52; u = e + 2046; q = (u * 0x5556) >> 16; rem = u - 3*q.
    ushr    v4.2d, v2.2d, #52           // eA
    ushr    v5.2d, v3.2d, #52           // eB
    add     v4.2d, v4.2d, v13.2d        // uA
    add     v5.2d, v5.2d, v13.2d        // uB
    mul     v6.4s, v4.4s, v14.4s        // uA * 0x5556 (low 32 bits of each 64-bit lane)
    mul     v7.4s, v5.4s, v14.4s        // uB * 0x5556
    ushr    v6.2d, v6.2d, #16           // qA
    ushr    v7.2d, v7.2d, #16           // qB

    shl     v16.2d, v6.2d, #1           // 2*qA
    shl     v17.2d, v7.2d, #1           // 2*qB
    add     v16.2d, v16.2d, v6.2d       // 3*qA
    add     v17.2d, v17.2d, v7.2d       // 3*qB
    sub     v4.2d, v4.2d, v16.2d        // remA in {0, 1, 2}
    sub     v5.2d, v5.2d, v17.2d        // remB in {0, 1, 2}

    // Exponent bias shift (q - 1023) << 52 stored in v6, v7.
    ldr     q16, [x9, #112]             // 1023
    sub     v6.2d, v6.2d, v16.2d
    sub     v7.2d, v7.2d, v16.2d
    shl     v6.2d, v6.2d, #52           // exp_deltaA
    shl     v7.2d, v7.2d, #52           // exp_deltaB

    // Normalize m in [1, 2) and m_scaled = m * 2^rem in [1, 8).
    and     v2.16b, v2.16b, v11.16b     // mantA
    and     v3.16b, v3.16b, v11.16b     // mantB
    orr     v2.16b, v2.16b, v12.16b     // mA
    orr     v3.16b, v3.16b, v12.16b     // mB
    shl     v16.2d, v4.2d, #52          // remA << 52
    shl     v17.2d, v5.2d, #52          // remB << 52
    add     v18.2d, v2.2d, v16.2d       // m_scaledA
    add     v19.2d, v3.2d, v17.2d       // m_scaledB

    // Select scale in {1.0, cbrt(2), cbrt(4)} by rem.
    ldr     q20, [x9, #128]             // 1 (int64)
    ldr     q21, [x9, #144]             // 2 (int64)
    cmeq    v22.2d, v4.2d, v20.2d       // remA == 1
    cmeq    v23.2d, v5.2d, v20.2d       // remB == 1
    cmeq    v24.2d, v4.2d, v21.2d       // remA == 2
    cmeq    v25.2d, v5.2d, v21.2d       // remB == 2

    ldr     q26, [x9, #160]             // cbrt(2)
    ldr     q27, [x9, #176]             // cbrt(4)
    fmov    v28.2d, #1.0
    mov     v4.16b, v22.16b
    mov     v5.16b, v23.16b
    bsl     v4.16b, v26.16b, v28.16b    // (remA==1) ? cbrt(2) : 1.0
    bsl     v5.16b, v26.16b, v28.16b
    bsl     v24.16b, v27.16b, v4.16b    // scaleA
    bsl     v25.16b, v27.16b, v5.16b    // scaleB

    // Degree-5 initial poly P(m) via 2-way Horner.
    fmul    v20.2d, v2.2d, v2.2d        // m2A
    fmul    v21.2d, v3.2d, v3.2d        // m2B

    ldr     q26, [x9, #256]             // c4
    ldr     q27, [x9, #272]             // c5
    ldr     q28, [x9, #224]             // c2
    ldr     q29, [x9, #240]             // c3
    mov     v30.16b, v28.16b
    mov     v31.16b, v29.16b
    fmla    v28.2d, v26.2d, v20.2d      // c2 + c4*m2A
    fmla    v30.2d, v26.2d, v21.2d      // c2 + c4*m2B
    fmla    v29.2d, v27.2d, v20.2d      // c3 + c5*m2A
    fmla    v31.2d, v27.2d, v21.2d      // c3 + c5*m2B

    ldr     q26, [x9, #192]             // c0
    ldr     q27, [x9, #208]             // c1
    mov     v4.16b, v26.16b
    mov     v5.16b, v27.16b
    fmla    v26.2d, v28.2d, v20.2d      // eA = c0 + m2A*(c2 + c4*m2A)
    fmla    v4.2d,  v30.2d, v21.2d      // eB
    fmla    v27.2d, v29.2d, v20.2d      // oA = c1 + m2A*(c3 + c5*m2A)
    fmla    v5.2d,  v31.2d, v21.2d      // oB

    fmla    v26.2d, v27.2d, v2.2d       // y0A
    fmla    v4.2d,  v5.2d,  v3.2d       // y0B
    fmul    v2.2d,  v26.2d, v24.2d      // yA = y0A * scaleA
    fmul    v3.2d,  v4.2d,  v25.2d      // yB = y0B * scaleB

    // TwoProd Halley step:
    //   y2_hi = y*y, y2_lo = fma(y, y, -y2_hi)
    //   t = y2_hi * y
    //   r = (y2_hi*y - m_scaled) + y2_lo * y
    //   denom = 2*t + m_scaled
    //   y1 = y - y * (r / denom)
    fmul    v20.2d, v2.2d, v2.2d        // y2_hiA
    fmul    v21.2d, v3.2d, v3.2d        // y2_hiB
    fneg    v22.2d, v20.2d
    fneg    v23.2d, v21.2d
    fmla    v22.2d, v2.2d, v2.2d        // y2_loA = yA*yA - y2_hiA
    fmla    v23.2d, v3.2d, v3.2d        // y2_loB = yB*yB - y2_hiB

    fmul    v24.2d, v20.2d, v2.2d       // tA = y2_hiA * yA
    fmul    v25.2d, v21.2d, v3.2d       // tB = y2_hiB * yB

    fneg    v26.2d, v18.2d              // -m_scaledA
    fneg    v27.2d, v19.2d              // -m_scaledB
    fmla    v26.2d, v20.2d, v2.2d       // fma(y2_hiA, yA, -m_scaledA)
    fmla    v27.2d, v21.2d, v3.2d       // fma(y2_hiB, yB, -m_scaledB)
    fmla    v26.2d, v22.2d, v2.2d       // rA
    fmla    v27.2d, v23.2d, v3.2d       // rB

    fmla    v18.2d, v24.2d, v15.2d      // denomA = m_scaledA + 2*tA
    fmla    v19.2d, v25.2d, v15.2d      // denomB = m_scaledB + 2*tB
    fdiv    v26.2d, v26.2d, v18.2d      // rA / denomA
    fdiv    v27.2d, v27.2d, v19.2d      // rB / denomB
    fmls    v2.2d,  v2.2d,  v26.2d      // y1A = yA - yA*(rA/denomA)
    fmls    v3.2d,  v3.2d,  v27.2d      // y1B

    // Apply exponent shift and restore sign.
    add     v2.2d, v2.2d, v6.2d
    add     v3.2d, v3.2d, v7.2d
    orr     v0.16b, v2.16b, v0.16b
    orr     v1.16b, v3.16b, v1.16b

    stp     q0, q1, [x1]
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

// ---------------------------------------------------------------------------
// Pair tail: 2 elements.
// ---------------------------------------------------------------------------
Lpair:
    cmp     x2, #2
    b.lo    Ltail_setup

    ldr     q0, [x0]
    bic     v2.16b, v0.16b, v8.16b
    sub     v4.2d, v2.2d, v9.2d
    cmhs    v4.2d, v4.2d, v10.2d
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    and     v0.16b, v0.16b, v8.16b
    ushr    v4.2d, v2.2d, #52
    add     v4.2d, v4.2d, v13.2d
    mul     v6.4s, v4.4s, v14.4s
    ushr    v6.2d, v6.2d, #16
    shl     v16.2d, v6.2d, #1
    add     v16.2d, v16.2d, v6.2d
    sub     v4.2d, v4.2d, v16.2d

    ldr     q16, [x9, #112]
    sub     v6.2d, v6.2d, v16.2d
    shl     v6.2d, v6.2d, #52

    and     v2.16b, v2.16b, v11.16b
    orr     v2.16b, v2.16b, v12.16b
    shl     v16.2d, v4.2d, #52
    add     v18.2d, v2.2d, v16.2d

    ldr     q20, [x9, #128]
    ldr     q21, [x9, #144]
    cmeq    v22.2d, v4.2d, v20.2d
    cmeq    v24.2d, v4.2d, v21.2d
    ldr     q26, [x9, #160]
    ldr     q27, [x9, #176]
    fmov    v28.2d, #1.0
    bsl     v22.16b, v26.16b, v28.16b
    bsl     v24.16b, v27.16b, v22.16b

    fmul    v20.2d, v2.2d, v2.2d
    ldr     q26, [x9, #256]
    ldr     q27, [x9, #272]
    ldr     q28, [x9, #224]
    ldr     q29, [x9, #240]
    fmla    v28.2d, v26.2d, v20.2d
    fmla    v29.2d, v27.2d, v20.2d
    ldr     q26, [x9, #192]
    ldr     q27, [x9, #208]
    fmla    v26.2d, v28.2d, v20.2d
    fmla    v27.2d, v29.2d, v20.2d
    fmla    v26.2d, v27.2d, v2.2d
    fmul    v2.2d,  v26.2d, v24.2d

    fmul    v20.2d, v2.2d, v2.2d
    fneg    v22.2d, v20.2d
    fmla    v22.2d, v2.2d, v2.2d
    fmul    v24.2d, v20.2d, v2.2d
    fneg    v26.2d, v18.2d
    fmla    v26.2d, v20.2d, v2.2d
    fmla    v26.2d, v22.2d, v2.2d
    fmla    v18.2d, v24.2d, v15.2d
    fdiv    v26.2d, v26.2d, v18.2d
    fmls    v2.2d,  v2.2d,  v26.2d

    add     v2.2d, v2.2d, v6.2d
    orr     v0.16b, v2.16b, v0.16b
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #2

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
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
// Scalar fallback: d0 = x -> d0 = cbrt(x), returns via x16.
// Preserves x0..x2, x9, x11, d8..d15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    cbz     x13, Lsc_ret                // +/-0.0 -> +/-0.0 (no flag)
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hs    Lsc_inf_nan

    // Save sign bit in x15, extra exponent adjustment in x17 (0 or -18 for subnormals).
    and     x15, x12, #0x8000000000000000
    mov     x17, #0
    lsr     x14, x13, #52
    cbnz    x14, Lsc_normal
    // Subnormal: multiply |x| by 2^54 to normalize, adjust exponent by -18 at end.
    fmov    d0, x13
    ldr     d1, [x9, #288]              // 2^54
    fmul    d0, d0, d1
    fmov    x13, d0
    lsr     x14, x13, #52
    mov     x17, #-18

Lsc_normal:
    // u = e + 2046; q = (u * 0x5556) >> 16; rem = u - 3*q.
    add     x14, x14, #2046
    mov     x10, #0x5556
    mul     x10, x14, x10
    lsr     x10, x10, #16               // q
    add     x12, x10, x10, lsl #1       // 3*q
    sub     x14, x14, x12               // rem in {0, 1, 2}

    sub     x10, x10, #1023
    add     x10, x10, x17               // q - 1023 (+ -18 if subnormal)
    lsl     x10, x10, #52               // exp_delta

    and     x13, x13, #0x000fffffffffffff
    movz    x12, #0x3ff0, lsl #48
    orr     x13, x13, x12               // m bits
    fmov    d0, x13                     // m in [1, 2)
    add     x13, x13, x14, lsl #52      // m_scaled bits
    fmov    d1, x13                     // m_scaled in [1, 8)

    // Degree-5 Horner on m.
    ldr     d2, [x9, #272]              // c5
    ldr     d3, [x9, #256]              // c4
    fmadd   d2, d2, d0, d3
    ldr     d3, [x9, #240]              // c3
    fmadd   d2, d2, d0, d3
    ldr     d3, [x9, #224]              // c2
    fmadd   d2, d2, d0, d3
    ldr     d3, [x9, #208]              // c1
    fmadd   d2, d2, d0, d3
    ldr     d3, [x9, #192]              // c0
    fmadd   d2, d2, d0, d3              // y0

    // Multiply y0 by 1.0, cbrt(2), or cbrt(4).
    cbz     x14, Lsc_halley
    cmp     x14, #1
    b.ne    Lsc_rem2
    ldr     d3, [x9, #160]              // cbrt(2)
    fmul    d2, d2, d3
    b       Lsc_halley
Lsc_rem2:
    ldr     d3, [x9, #176]              // cbrt(4)
    fmul    d2, d2, d3

Lsc_halley:
    fmul    d3, d2, d2                  // y2_hi
    fneg    d4, d3
    fmadd   d4, d2, d2, d4              // y2_lo
    fmul    d5, d3, d2                  // t = y2_hi * y
    fneg    d6, d1                      // -m_scaled
    fmadd   d6, d3, d2, d6              // fma(y2_hi, y, -m_scaled)
    fmadd   d6, d4, d2, d6              // r
    fmadd   d1, d5, d15, d1             // denom = m_scaled + 2*t
    fdiv    d6, d6, d1
    fmsub   d2, d2, d6, d2              // y1 = y - y*(r/denom)

    fmov    x13, d2
    add     x13, x13, x10               // apply exp_delta
    orr     x13, x13, x15               // restore sign
    fmov    d0, x13
    br      x16

Lsc_inf_nan:
    b.eq    Lsc_ret                     // +/-inf -> +/-inf (no flag)
    fadd    d0, d0, d0                  // quiet sNaN + FE_INVALID
Lsc_ret:
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants (16-byte aligned pairs).
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x8000000000000000, 0x8000000000000000  //   0: SIGN_BIT
    .quad   0x0010000000000000, 0x0010000000000000  //  16: MIN_NORM
    .quad   0x7fe0000000000000, 0x7fe0000000000000  //  32: NORM_SPAN
    .quad   0x000fffffffffffff, 0x000fffffffffffff  //  48: MANT_MASK
    .quad   0x3ff0000000000000, 0x3ff0000000000000  //  64: EXP_ONE
    .quad   2046, 2046                              //  80: U_BIAS
    .long   0x5556, 0, 0x5556, 0                    //  96: DIV3_MUL (32-bit lanes)
    .quad   1023, 1023                              // 112: EXP_BIAS
    .quad   1, 1                                    // 128: INT_ONE
    .quad   2, 2                                    // 144: INT_TWO
    .quad   0x3ff428a2f98d728b, 0x3ff428a2f98d728b  // 160: cbrt(2)
    .quad   0x3ff965fea53d6e3c, 0x3ff965fea53d6e3c  // 176: cbrt(4)
    .quad   0x3fde5e3e8e50e0f4, 0x3fde5e3e8e50e0f4  // 192: c0
    .quad   0x3feab0380525f8d3, 0x3feab0380525f8d3  // 208: c1
    .quad   0xbfdda90205e97180, 0xbfdda90205e97180  // 224: c2
    .quad   0x3fc97245c6326726, 0x3fc97245c6326726  // 240: c3
    .quad   0xbfa91bbff1b4cf47, 0xbfa91bbff1b4cf47  // 256: c4
    .quad   0x3f752bc637b8128e, 0x3f752bc637b8128e  // 272: c5
    .quad   0x4350000000000000                      // 288: 2^54
