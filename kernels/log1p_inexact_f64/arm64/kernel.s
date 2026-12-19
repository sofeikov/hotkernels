// void log1p_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = log1p(x[i]) within 1 ULP.
//
// Clean-room table-free IEEE-754 double-precision log(1 + x):
//   - Small range (sqrt(2)/2 - 1 < x < sqrt(2) - 1, |x| >= DBL_MIN):
//       FastTwoSum(2.0, x) -> (s_hi, s_lo)
//       u = x / s_hi, u_lo = (fma(-u, s_hi, x) - u * s_lo) / s_hi
//       log1p(x) = 2*u + (2*u_lo + 2*u*u^2 * P(u^2))
//   - General finite range (x > -1.0, handled in scalar/slow path):
//       TwoSum(1.0, x) -> (y, c), corr = c / y (or y = x, corr = 0 for x >= 2^53)
//       log1p(x) = log(y) + corr
//
// Fast vector path handles normal small-range values (common in ML/stats);
// everything else routes cleanly to Lscalar. Out may alias x exactly.

.text
.globl _log1p_inexact_f64
.p2align 2
_log1p_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // MIN_NORMAL = 0x0010000000000000
    ldr     q10, [x9, #32]              // SMALL_HI   = 0x3fda827999fcef32 (~0.41421)
    ldr     q11, [x9, #48]              // SMALL_LO   = 0xbfd2bec333018867 (~-0.29289)
    fmov    v12.2d, #2.0                // 2.0
    fmov    v15.2d, #1.0                // 1.0

.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Integer check: DBL_MIN <= |x| <= 0.25 (guarantees x in (SMALL_LO, SMALL_HI), no NaN/subnormal/inf)
    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    sub     v2.2d, v2.2d, v9.2d
    sub     v3.2d, v3.2d, v9.2d
    ldr     q13, [x9, #64]              // SMALL_SPAN = 0x3fd0000000000000 - MIN_NORMAL (0.25)
    cmhs    v4.2d, v2.2d, v13.2d
    cmhs    v5.2d, v3.2d, v13.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_gen_chk

    // FastTwoSum(2.0, x) -> (s_hi, s_lo)
    fadd    v2.2d, v12.2d, v0.2d        // s_hiA
    fadd    v3.2d, v12.2d, v1.2d        // s_hiB
    fsub    v4.2d, v12.2d, v2.2d        // 2 - s_hiA
    fsub    v5.2d, v12.2d, v3.2d        // 2 - s_hiB
    fadd    v4.2d, v4.2d, v0.2d         // s_loA
    fadd    v5.2d, v5.2d, v1.2d         // s_loB

    fdiv    v6.2d, v15.2d, v2.2d        // inv_sA
    fdiv    v7.2d, v15.2d, v3.2d        // inv_sB
    fmul    v16.2d, v0.2d, v6.2d        // uA
    fmul    v17.2d, v1.2d, v7.2d        // uB

    // u_lo = ((x - u*s_hi) - u*s_lo) * inv_s
    fmls    v0.2d, v16.2d, v2.2d
    fmls    v1.2d, v17.2d, v3.2d
    fmls    v0.2d, v16.2d, v4.2d
    fmls    v1.2d, v17.2d, v5.2d
    fmul    v0.2d, v0.2d, v6.2d         // u_loA
    fmul    v1.2d, v1.2d, v7.2d         // u_loB

    fmul    v2.2d, v16.2d, v16.2d       // tA
    fmul    v3.2d, v17.2d, v17.2d       // tB
    fmul    v6.2d, v2.2d, v2.2d         // t2A
    fmul    v7.2d, v3.2d, v3.2d         // t2B

    // 2-way Horner using log_inexact_f64's exact polynomial
    ldr     q20, [x9, #256]             // c8
    ldr     q22, [x9, #272]             // c9
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b

    ldr     q18, [x9, #224]             // c6
    ldr     q19, [x9, #240]             // c7
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d

    ldr     q20, [x9, #192]             // c4
    ldr     q22, [x9, #208]             // c5
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d

    ldr     q18, [x9, #160]             // c2
    ldr     q19, [x9, #176]             // c3
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d

    ldr     q20, [x9, #128]             // c0
    ldr     q22, [x9, #144]             // c1
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d

    fmla    v20.2d, v22.2d, v2.2d       // pA
    fmla    v21.2d, v23.2d, v3.2d       // pB

    // res = w + (w_lo + w*t*p)
    fadd    v16.2d, v16.2d, v16.2d      // wA
    fadd    v17.2d, v17.2d, v17.2d      // wB
    fadd    v0.2d, v0.2d, v0.2d         // w_loA
    fadd    v1.2d, v1.2d, v1.2d         // w_loB
    fmul    v2.2d, v16.2d, v2.2d
    fmul    v3.2d, v17.2d, v3.2d
    fmla    v0.2d, v2.2d, v20.2d
    fmla    v1.2d, v3.2d, v21.2d
    fadd    v0.2d, v16.2d, v0.2d
    fadd    v1.2d, v17.2d, v1.2d

    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

Lquad_gen_chk:
    // General vector fast path: all 4 lanes in [-0.999999, -2^-45] U [2^-45, 2^53)
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|
    ldr     q26, [x9, #320]             // GEN_MIN = 2^-45
    cmhi    v4.2d, v26.2d, v2.2d        // |xA| < 2^-45
    cmhi    v5.2d, v26.2d, v3.2d        // |xB| < 2^-45
    // Upper bound per lane: sign ? 0.999999 : (2^53 - 1)
    ldr     q27, [x9, #336]             // NEG_MAX = 0.999999
    ldr     q28, [x9, #352]             // POS_MAX = 2^53 - 1
    cmlt    v6.2d, v0.2d, #0            // signA
    cmlt    v7.2d, v1.2d, #0            // signB
    bsl     v6.16b, v27.16b, v28.16b    // limA
    bsl     v7.16b, v27.16b, v28.16b    // limB
    cmhi    v6.2d, v2.2d, v6.2d         // |xA| > limA
    cmhi    v7.2d, v3.2d, v7.2d         // |xB| > limB
    orr     v4.16b, v4.16b, v5.16b
    orr     v6.16b, v6.16b, v7.16b
    orr     v4.16b, v4.16b, v6.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    // Exact Knuth TwoSum(1.0, x) -> (y, c), corr = c / y
    fadd    v2.2d, v15.2d, v0.2d        // yA
    fadd    v3.2d, v15.2d, v1.2d        // yB
    fsub    v4.2d, v2.2d, v15.2d        // vA = yA - 1
    fsub    v5.2d, v3.2d, v15.2d        // vB = yB - 1
    fsub    v6.2d, v2.2d, v4.2d         // yA - vA
    fsub    v7.2d, v3.2d, v5.2d         // yB - vB
    fsub    v6.2d, v15.2d, v6.2d        // 1 - (yA - vA)
    fsub    v7.2d, v15.2d, v7.2d        // 1 - (yB - vB)
    fsub    v0.2d, v0.2d, v4.2d         // xA - vA
    fsub    v1.2d, v1.2d, v5.2d         // xB - vB
    fadd    v0.2d, v6.2d, v0.2d         // cA
    fadd    v1.2d, v7.2d, v1.2d         // cB
    fdiv    v26.2d, v0.2d, v2.2d        // corrA
    fdiv    v27.2d, v1.2d, v3.2d        // corrB

    // Normalize y = 2^k * m, m in [sqrt(2)/2, sqrt(2)]
    ldr     d4, [x9, #288]              // NORM_BIAS
    dup     v4.2d, v4.d[0]
    add     v2.2d, v2.2d, v4.2d         // biasedA
    add     v3.2d, v3.2d, v4.2d         // biasedB
    sshr    v28.2d, v2.2d, #52
    sshr    v29.2d, v3.2d, #52
    ldr     q5, [x9, #112]              // 1023 (int64)
    sub     v28.2d, v28.2d, v5.2d       // kA (int64)
    sub     v29.2d, v29.2d, v5.2d       // kB (int64)
    scvtf   v28.2d, v28.2d              // kA (double)
    scvtf   v29.2d, v29.2d              // kB (double)
    ldr     d4, [x9, #296]              // MANT_MASK
    dup     v4.2d, v4.d[0]
    ldr     d5, [x9, #304]              // SQRT2_HALF
    dup     v5.2d, v5.d[0]
    and     v2.16b, v2.16b, v4.16b
    and     v3.16b, v3.16b, v4.16b
    add     v2.2d, v2.2d, v5.2d         // mA
    add     v3.2d, v3.2d, v5.2d         // mB

    // f = m - 1, exact FastTwoSum(2.0, f) -> (s_hi, s_lo)
    fsub    v0.2d, v2.2d, v15.2d        // fA
    fsub    v1.2d, v3.2d, v15.2d        // fB
    fadd    v2.2d, v12.2d, v0.2d        // s_hiA
    fadd    v3.2d, v12.2d, v1.2d        // s_hiB
    fsub    v4.2d, v12.2d, v2.2d
    fsub    v5.2d, v12.2d, v3.2d
    fadd    v4.2d, v4.2d, v0.2d         // s_loA
    fadd    v5.2d, v5.2d, v1.2d         // s_loB
    fdiv    v6.2d, v15.2d, v2.2d        // inv_sA
    fdiv    v7.2d, v15.2d, v3.2d        // inv_sB
    fmul    v16.2d, v0.2d, v6.2d        // uA
    fmul    v17.2d, v1.2d, v7.2d        // uB
    fmls    v0.2d, v16.2d, v2.2d
    fmls    v1.2d, v17.2d, v3.2d
    fmls    v0.2d, v16.2d, v4.2d
    fmls    v1.2d, v17.2d, v5.2d
    fmul    v0.2d, v0.2d, v6.2d         // u_loA
    fmul    v1.2d, v1.2d, v7.2d         // u_loB

    fmul    v2.2d, v16.2d, v16.2d       // tA
    fmul    v3.2d, v17.2d, v17.2d       // tB
    fmul    v6.2d, v2.2d, v2.2d         // t2A
    fmul    v7.2d, v3.2d, v3.2d         // t2B

    // 2-way Horner for P(t)
    ldr     q20, [x9, #256]             // c8
    ldr     q22, [x9, #272]             // c9
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    ldr     q18, [x9, #224]             // c6
    ldr     q19, [x9, #240]             // c7
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d
    ldr     q20, [x9, #192]             // c4
    ldr     q22, [x9, #208]             // c5
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d
    ldr     q18, [x9, #160]             // c2
    ldr     q19, [x9, #176]             // c3
    mov     v24.16b, v18.16b
    mov     v25.16b, v19.16b
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v24.2d, v21.2d, v7.2d
    fmla    v19.2d, v22.2d, v6.2d
    fmla    v25.2d, v23.2d, v7.2d
    ldr     q20, [x9, #128]             // c0
    ldr     q22, [x9, #144]             // c1
    mov     v21.16b, v20.16b
    mov     v23.16b, v22.16b
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v21.2d, v24.2d, v7.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v23.2d, v25.2d, v7.2d
    fmla    v20.2d, v22.2d, v2.2d       // pA
    fmla    v21.2d, v23.2d, v3.2d       // pB

    // poly = w_lo + w*t*p + corr
    fadd    v16.2d, v16.2d, v16.2d      // wA
    fadd    v17.2d, v17.2d, v17.2d      // wB
    fadd    v0.2d, v0.2d, v0.2d         // w_loA
    fadd    v1.2d, v1.2d, v1.2d         // w_loB
    fmul    v2.2d, v16.2d, v2.2d
    fmul    v3.2d, v17.2d, v3.2d
    fmla    v0.2d, v2.2d, v20.2d
    fmla    v1.2d, v3.2d, v21.2d
    fadd    v0.2d, v0.2d, v26.2d        // + corrA
    fadd    v1.2d, v1.2d, v27.2d        // + corrB

    // FastTwoSum(k*LN2_HI, w) + (poly + k*LN2_LO)
    ldr     q4, [x9, #80]               // LN2_HI
    ldr     q5, [x9, #96]               // LN2_LO
    fmul    v2.2d, v28.2d, v4.2d        // hiA
    fmul    v3.2d, v29.2d, v4.2d        // hiB
    fmul    v4.2d, v28.2d, v5.2d        // lo_kA
    fmul    v5.2d, v29.2d, v5.2d        // lo_kB
    fadd    v6.2d, v2.2d, v16.2d        // shA
    fadd    v7.2d, v3.2d, v17.2d        // shB
    fsub    v2.2d, v2.2d, v6.2d
    fsub    v3.2d, v3.2d, v7.2d
    fadd    v2.2d, v2.2d, v16.2d        // slA
    fadd    v3.2d, v3.2d, v17.2d        // slB
    fadd    v0.2d, v0.2d, v4.2d
    fadd    v1.2d, v1.2d, v5.2d
    fadd    v0.2d, v2.2d, v0.2d
    fadd    v1.2d, v3.2d, v1.2d
    fadd    v0.2d, v6.2d, v0.2d
    fadd    v1.2d, v7.2d, v1.2d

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

Lpair:
    cmp     x2, #2
    b.lo    Ltail

    ldr     q0, [x0]
    and     v2.16b, v0.16b, v8.16b
    sub     v2.2d, v2.2d, v9.2d
    ldr     q13, [x9, #64]
    cmhs    v4.2d, v2.2d, v13.2d
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail

    fadd    v2.2d, v12.2d, v0.2d
    fsub    v4.2d, v12.2d, v2.2d
    fadd    v4.2d, v4.2d, v0.2d
    fdiv    v6.2d, v15.2d, v2.2d
    fmul    v16.2d, v0.2d, v6.2d
    fmls    v0.2d, v16.2d, v2.2d
    fmls    v0.2d, v16.2d, v4.2d
    fmul    v0.2d, v0.2d, v6.2d
    fmul    v2.2d, v16.2d, v16.2d
    fmul    v6.2d, v2.2d, v2.2d

    ldr     q20, [x9, #256]
    ldr     q22, [x9, #272]
    ldr     q18, [x9, #224]
    ldr     q19, [x9, #240]
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v19.2d, v22.2d, v6.2d
    ldr     q20, [x9, #192]
    ldr     q22, [x9, #208]
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v22.2d, v19.2d, v6.2d
    ldr     q18, [x9, #160]
    ldr     q19, [x9, #176]
    fmla    v18.2d, v20.2d, v6.2d
    fmla    v19.2d, v22.2d, v6.2d
    ldr     q20, [x9, #128]
    ldr     q22, [x9, #144]
    fmla    v20.2d, v18.2d, v6.2d
    fmla    v22.2d, v19.2d, v6.2d
    fmla    v20.2d, v22.2d, v2.2d

    fadd    v16.2d, v16.2d, v16.2d
    fadd    v0.2d, v0.2d, v0.2d
    fmul    v2.2d, v16.2d, v2.2d
    fmla    v0.2d, v2.2d, v20.2d
    fadd    v0.2d, v16.2d, v0.2d

    str     q0, [x1], #16
    add     x0, x0, #16
    sub     x2, x2, #2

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

// Scalar fallback: d0 = x, returns in d0, jumps to x16.
Lscalar:
    fmov    x10, d0
    and     x12, x10, #0x7fffffffffffffff
    mov     x13, #0x7ff0000000000000
    // NaN
    cmp     x12, x13
    b.hi    Ls_nan
    // +-0.0 -> x (no flags)
    cbz     x12, Ls_ret
    // Subnormal: touch x*x to raise FE_UNDERFLOW, return x
    mov     x14, #0x0010000000000000
    cmp     x12, x14
    b.lo    Ls_subnormal
    // x == -1.0 -> -inf + FE_DIVBYZERO
    mov     x14, #0xbff0000000000000
    cmp     x10, x14
    b.eq    Ls_divzero
    // x < -1.0 (incl -inf): negative and magnitude > 1.0 -> qNaN + FE_INVALID
    tbnz    x10, #63, Ls_chk_neg_gt1
    // +inf -> +inf
    cmp     x10, x13
    b.eq    Ls_ret
    b       Ls_finite

Ls_chk_neg_gt1:
    mov     x14, #0x3ff0000000000000
    cmp     x12, x14
    b.hi    Ls_invalid

Ls_finite:
    // Small range: d10 = SMALL_HI, d11 = SMALL_LO
    fcmp    d0, d11
    b.le    Ls_general
    fcmp    d0, d10
    b.ge    Ls_general

    // FastTwoSum(2.0, x)
    fadd    d2, d12, d0                 // s_hi
    fsub    d4, d12, d2
    fadd    d4, d4, d0                  // s_lo
    fdiv    d6, d15, d2                 // inv_s
    fmul    d16, d0, d6                 // u
    fmsub   d0, d16, d2, d0
    fmsub   d0, d16, d4, d0
    fmul    d0, d0, d6                  // u_lo
    fmul    d2, d16, d16                // t
    fmul    d6, d2, d2                  // t2
    adr     x15, Ls_small_poly_ret
    b       Ls_log_poly
Ls_small_poly_ret:
    fadd    d16, d16, d16               // w
    fadd    d0, d0, d0                  // w_lo
    fmul    d2, d16, d2
    fmadd   d0, d2, d20, d0
    fadd    d0, d16, d0
    br      x16

Ls_general:
    // TwoSum(1.0, x) -> (y, c), corr = c / y (for x >= 2^53: y = x, corr = 0)
    mov     x14, #0x4340000000000000    // 2^53
    cmp     x12, x14
    b.hs    Ls_huge
    fadd    d1, d15, d0                 // y = 1.0 + x
    fsub    d2, d1, d15                 // v = y - 1.0
    fsub    d3, d1, d2                  // y - v
    fsub    d3, d15, d3                 // 1.0 - (y - v)
    fsub    d4, d0, d2                  // x - v
    fadd    d3, d3, d4                  // c
    fdiv    d13, d3, d1                 // corr = c / y
    b       Ls_do_log
Ls_huge:
    fmov    d1, d0
    movi    d13, #0                     // corr = 0

Ls_do_log:
    fmov    x10, d1
    ldr     x14, [x9, #288]             // NORM_BIAS
    add     x10, x10, x14
    asr     x13, x10, #52
    sub     x13, x13, #1023
    scvtf   d4, x13                     // k
    ldr     x14, [x9, #296]             // MANT_MASK
    and     x10, x10, x14
    ldr     x14, [x9, #304]             // SQRT2_HALF
    add     x10, x10, x14
    fmov    d2, x10                     // m

    fsub    d0, d2, d15                 // f
    fadd    d2, d12, d0                 // s_hi
    fsub    d3, d12, d2
    fadd    d3, d3, d0                  // s_lo
    fdiv    d6, d15, d2                 // inv_s
    fmul    d16, d0, d6                 // u
    fmsub   d0, d16, d2, d0
    fmsub   d0, d16, d3, d0
    fmul    d0, d0, d6                  // u_lo
    fmul    d2, d16, d16                // t
    fmul    d6, d2, d2                  // t2
    adr     x15, Ls_gen_poly_ret
    b       Ls_log_poly
Ls_gen_poly_ret:
    fadd    d16, d16, d16               // w
    fadd    d0, d0, d0                  // w_lo
    fmul    d2, d16, d2
    fmadd   d0, d2, d20, d0             // poly
    fadd    d0, d0, d13                 // poly + corr

    ldr     d1, [x9, #80]               // LN2_HI
    ldr     d3, [x9, #96]               // LN2_LO
    fmul    d2, d4, d1                  // hi = k * LN2_HI
    fmul    d4, d4, d3                  // lo_k = k * LN2_LO
    fadd    d6, d2, d16                 // sh
    fsub    d2, d2, d6                  // hi - sh
    fadd    d2, d2, d16                 // sl
    fadd    d0, d0, d4                  // poly + corr + lo_k
    fadd    d0, d2, d0
    fadd    d0, d6, d0
    br      x16

Ls_log_poly:
    ldr     d20, [x9, #256]
    ldr     d22, [x9, #272]
    ldr     d18, [x9, #224]
    ldr     d19, [x9, #240]
    fmadd   d18, d20, d6, d18
    fmadd   d19, d22, d6, d19
    ldr     d20, [x9, #192]
    ldr     d22, [x9, #208]
    fmadd   d20, d18, d6, d20
    fmadd   d22, d19, d6, d22
    ldr     d18, [x9, #160]
    ldr     d19, [x9, #176]
    fmadd   d18, d20, d6, d18
    fmadd   d19, d22, d6, d19
    ldr     d20, [x9, #128]
    ldr     d22, [x9, #144]
    fmadd   d20, d18, d6, d20
    fmadd   d22, d19, d6, d22
    fmadd   d20, d22, d2, d20
    br      x15

Ls_subnormal:
    fmul    d1, d0, d0                  // raises FE_UNDERFLOW
    br      x16

Ls_divzero:
    fmov    d0, #-1.0
    fmov    d1, #0.0
    fdiv    d0, d0, d1
    br      x16

Ls_invalid:
    fmov    d0, #0.0
    fdiv    d0, d0, d0
    br      x16

Ls_nan:
    fadd    d0, d0, d0
Ls_ret:
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff  // 0:   ABS_MASK
    .quad 0x0010000000000000, 0x0010000000000000  // 16:  MIN_NORMAL
    .quad 0x3fda827999fcef32, 0x3fda827999fcef32  // 32:  SMALL_HI = sqrt(2) - 1
    .quad 0xbfd2bec333018867, 0xbfd2bec333018867  // 48:  SMALL_LO = sqrt(2)/2 - 1
    .quad 0x3fc0000000000000, 0x3fc0000000000000  // 64:  SMALL_SPAN = 0.25 - MIN_NORMAL
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef  // 80:  LN2_HI
    .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f  // 96:  LN2_LO
    .quad 1023, 1023                              // 112: EXPONENT_BIAS
    .quad 0x3fd5555555555555, 0x3fd5555555555555  // 128: c0
    .quad 0x3fc999999999999a, 0x3fc999999999999a  // 144: c1
    .quad 0x3fc2492492492485, 0x3fc2492492492485  // 160: c2
    .quad 0x3fbc71c71c71f27e, 0x3fbc71c71c71f27e  // 176: c3
    .quad 0x3fb745d17437c77f, 0x3fb745d17437c77f  // 192: c4
    .quad 0x3fb3b13b261b979b, 0x3fb3b13b261b979b  // 208: c5
    .quad 0x3fb1110b8aadee51, 0x3fb1110b8aadee51  // 224: c6
    .quad 0x3fae202a01d15e37, 0x3fae202a01d15e37  // 240: c7
    .quad 0x3faab832a95c2cbb, 0x3faab832a95c2cbb  // 256: c8
    .quad 0x3fabee05de7df1f6, 0x3fabee05de7df1f6  // 272: c9
    .quad 0x00095f619980c433                      // 288: NORM_BIAS
    .quad 0x000fffffffffffff                      // 296: MANT_MASK
    .quad 0x3fe6a09e667f3bcd                      // 304: SQRT2_HALF
.p2align 4
    .quad 0x3d20000000000000, 0x3d20000000000000  // 320: GEN_MIN = 2^-45
    .quad 0x3fefffbe76c8b439, 0x3fefffbe76c8b439  // 336: NEG_MAX = 0.999999
    .quad 0x433fffffffffffff, 0x433fffffffffffff  // 352: POS_MAX = 2^53 - 1
