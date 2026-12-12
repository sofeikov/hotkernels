// void exp_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = exp(x[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision exp with no lookup table and no
// dependency on any C library. For |x| <= 708.0:
//   k = rint(x / ln(2))    via MAGIC_BIAS = 1.5*2^52 + 1023
//   r = (x - k*LN2_HI) - k*LN2_LO    (|r| <= ln(2)/2)
//   exp(r) = 1 + r + r^2 * (P_even(r^2) + r * P_odd(r^2))  (degree 11)
//   scale = 2^k via (bits(k + MAGIC_BIAS) << 52)
//   out = exp(r) * scale
//
// Main loop processes 4 elements (two independent 2-lane NEON vectors) per
// iteration, loading ahead of stores so out may alias x safely. Any lane with
// |x| > 708.0 or NaN is detected with an unsigned integer compare before any
// FP op and routed to the scalar slow path Lscalar, which handles subnormal
// and near-overflow values by split-exponent scaling (2^k1 * 2^k2) and raises
// exact IEEE-754 overflow/underflow/invalid flags.

.text
.globl _exp_inexact_f64
.p2align 2
_exp_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // FAST_MAX   = 708.0 (0x4086200000000000)
    ldr     q10, [x9, #32]              // INV_LN2
    ldr     q11, [x9, #48]              // MAGIC_BIAS = 1.5*2^52 + 1023
    ldr     q12, [x9, #64]              // LN2_HI
    ldr     q13, [x9, #80]              // LN2_LO
    fmov    v14.2d, #1.0                // 1.0
    ldr     q15, [x9, #96]              // c2

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Integer domain check: |x| > 708.0 (also catches inf and NaN).
    and     v2.16b, v0.16b, v8.16b      // |xA|
    and     v3.16b, v1.16b, v8.16b      // |xB|
    cmhi    v4.2d, v2.2d, v9.2d
    cmhi    v5.2d, v3.2d, v9.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    // k_magic = fma(x, INV_LN2, MAGIC_BIAS); k = k_magic - MAGIC_BIAS; scale = k_magic << 52.
    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.2d, v0.2d, v10.2d        // k_magicA
    fmla    v3.2d, v1.2d, v10.2d        // k_magicB

    fsub    v4.2d, v2.2d, v11.2d        // kA
    fsub    v5.2d, v3.2d, v11.2d        // kB
    shl     v2.2d, v2.2d, #52           // scaleA = 2^kA
    shl     v3.2d, v3.2d, #52           // scaleB = 2^kB

    // r = (x - k * LN2_HI) - k * LN2_LO.
    fmls    v0.2d, v4.2d, v12.2d
    fmls    v1.2d, v5.2d, v12.2d
    fmls    v0.2d, v4.2d, v13.2d        // rA
    fmls    v1.2d, v5.2d, v13.2d        // rB

    fmul    v4.2d, v0.2d, v0.2d         // r2A
    fmul    v5.2d, v1.2d, v1.2d         // r2B

    // 2-way Horner: even (c2,c4,c6,c8,c10,c12) and odd (c3,c5,c7,c9,c11).
    ldr     q16, [x9, #256]             // c12
    ldr     q18, [x9, #224]             // c10
    ldr     q17, [x9, #240]             // c11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v16.2d, v4.2d       // eA = c10 + c12*r2A
    fmla    v20.2d, v16.2d, v5.2d       // eB

    ldr     q16, [x9, #192]             // c8
    ldr     q19, [x9, #208]             // c9
    mov     v22.16b, v16.16b
    mov     v21.16b, v19.16b
    fmla    v16.2d, v18.2d, v4.2d       // eA = c8 + eA*r2A
    fmla    v22.2d, v20.2d, v5.2d       // eB
    fmla    v19.2d, v17.2d, v4.2d       // oA = c9 + c11*r2A
    fmla    v21.2d, v17.2d, v5.2d       // oB

    ldr     q18, [x9, #160]             // c6
    ldr     q17, [x9, #176]             // c7
    mov     v20.16b, v18.16b
    mov     v23.16b, v17.16b
    fmla    v18.2d, v16.2d, v4.2d       // eA = c6 + eA*r2A
    fmla    v20.2d, v22.2d, v5.2d       // eB
    fmla    v17.2d, v19.2d, v4.2d       // oA = c7 + oA*r2A
    fmla    v23.2d, v21.2d, v5.2d       // oB

    ldr     q16, [x9, #128]             // c4
    ldr     q19, [x9, #144]             // c5
    mov     v22.16b, v16.16b
    mov     v21.16b, v19.16b
    fmla    v16.2d, v18.2d, v4.2d       // eA = c4 + eA*r2A
    fmla    v22.2d, v20.2d, v5.2d       // eB
    fmla    v19.2d, v17.2d, v4.2d       // oA = c5 + oA*r2A
    fmla    v21.2d, v23.2d, v5.2d       // oB

    ldr     q17, [x9, #112]             // c3
    mov     v18.16b, v15.16b            // c2 = 0.5
    mov     v20.16b, v15.16b            // c2 = 0.5
    mov     v23.16b, v17.16b            // c3
    fmla    v18.2d, v16.2d, v4.2d       // eA = c2 + eA*r2A
    fmla    v20.2d, v22.2d, v5.2d       // eB
    fmla    v17.2d, v19.2d, v4.2d       // oA = c3 + oA*r2A
    fmla    v23.2d, v21.2d, v5.2d       // oB

    // p = e + r * o; FastTwoSum(1.0, r) -> s_hi + (s_lo + r2 * p); out = poly * scale.
    fmla    v18.2d, v17.2d, v0.2d       // pA
    fmla    v20.2d, v23.2d, v1.2d       // pB
    fadd    v16.2d, v14.2d, v0.2d       // s_hiA = 1.0 + rA
    fadd    v17.2d, v14.2d, v1.2d       // s_hiB = 1.0 + rB
    fsub    v19.2d, v14.2d, v16.2d      // 1.0 - s_hiA
    fsub    v21.2d, v14.2d, v17.2d      // 1.0 - s_hiB
    fadd    v0.2d, v19.2d, v0.2d        // s_loA = (1.0 - s_hiA) + rA
    fadd    v1.2d, v21.2d, v1.2d        // s_loB = (1.0 - s_hiB) + rB
    fmla    v0.2d, v4.2d, v18.2d        // s_loA + r2A*pA
    fmla    v1.2d, v5.2d, v20.2d        // s_loB + r2B*pB
    fadd    v0.2d, v16.2d, v0.2d        // polyA
    fadd    v1.2d, v17.2d, v1.2d        // polyB
    fmul    v0.2d, v0.2d, v2.2d         // outA
    fmul    v1.2d, v1.2d, v3.2d         // outB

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
    and     v2.16b, v0.16b, v8.16b
    cmhi    v4.2d, v2.2d, v9.2d
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    mov     v2.16b, v11.16b
    fmla    v2.2d, v0.2d, v10.2d
    fsub    v4.2d, v2.2d, v11.2d
    shl     v2.2d, v2.2d, #52

    fmls    v0.2d, v4.2d, v12.2d
    fmls    v0.2d, v4.2d, v13.2d
    fmul    v4.2d, v0.2d, v0.2d

    ldr     q16, [x9, #256]             // c12
    ldr     q18, [x9, #224]             // c10
    ldr     q17, [x9, #240]             // c11
    fmla    v18.2d, v16.2d, v4.2d

    ldr     q16, [x9, #192]             // c8
    ldr     q19, [x9, #208]             // c9
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v19.2d, v17.2d, v4.2d

    ldr     q18, [x9, #160]             // c6
    ldr     q17, [x9, #176]             // c7
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v17.2d, v19.2d, v4.2d

    ldr     q16, [x9, #128]             // c4
    ldr     q19, [x9, #144]             // c5
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v19.2d, v17.2d, v4.2d

    mov     v18.16b, v15.16b            // c2 = 0.5
    ldr     q17, [x9, #112]             // c3
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v17.2d, v19.2d, v4.2d

    fmla    v18.2d, v17.2d, v0.2d
    fadd    v16.2d, v14.2d, v0.2d
    fsub    v19.2d, v14.2d, v16.2d
    fadd    v0.2d, v19.2d, v0.2d
    fmla    v0.2d, v4.2d, v18.2d
    fadd    v0.2d, v16.2d, v0.2d
    fmul    v0.2d, v0.2d, v2.2d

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
// Scalar fallback: d0 = x -> d0 = exp(x), returns via x16.
// Preserves x0..x2, x9, x11, d8..d15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hs    Lsc_inf_nan

    // Check finite overflow (> 709.782712893384) and underflow (< -745.1332191019412).
    ldr     d1, [x9, #272]              // OVER_LIM  = 709.7827128933840
    fcmp    d0, d1
    b.gt    Lsc_overflow
    ldr     d1, [x9, #280]              // UNDER_LIM = -745.1332191019412
    fcmp    d0, d1
    b.lt    Lsc_underflow

    // Compute k = rint(x * INV_LN2), exact split scaling 2^k1 * 2^k2.
    fmul    d1, d0, d10                 // x * INV_LN2
    frintn  d1, d1                      // k (double)
    fcvtzs  x12, d1                     // k (int64, in [-1075, 1024])

    fmsub   d0, d1, d12, d0             // x - k * LN2_HI
    fmsub   d0, d1, d13, d0             // r = (x - k*LN2_HI) - k*LN2_LO
    fmul    d2, d0, d0                  // r2

    // Horner degree 12
    ldr     d3, [x9, #256]              // c12
    ldr     d4, [x9, #240]              // c11
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #224]              // c10
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #208]              // c9
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #192]              // c8
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #176]              // c7
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #160]              // c6
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #144]              // c5
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #128]              // c4
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #112]              // c3
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d15             // c2 = 0.5

    fadd    d4, d14, d0                 // s_hi = 1.0 + r
    fsub    d5, d14, d4                 // 1.0 - s_hi
    fadd    d0, d5, d0                  // s_lo = (1.0 - s_hi) + r
    fmadd   d0, d2, d3, d0              // s_lo + r2 * p
    fadd    d0, d4, d0                  // poly = s_hi + (s_lo + r2*p)

    // Split k = k1 + k2 so both 2^k1 and 2^k2 are normal floats.
    asr     x13, x12, #1                // k1 = k >> 1
    sub     x14, x12, x13               // k2 = k - k1
    add     x13, x13, #1023
    add     x14, x14, #1023
    lsl     x13, x13, #52
    lsl     x14, x14, #52
    fmov    d1, x13
    fmov    d2, x14
    fmul    d0, d0, d1
    fmul    d0, d0, d2
    br      x16

Lsc_overflow:
    ldr     d0, [x9, #288]              // DBL_MAX
    fmul    d0, d0, d0                  // +inf + FE_OVERFLOW
    br      x16

Lsc_underflow:
    ldr     d0, [x9, #296]              // DBL_MIN
    fmul    d0, d0, d0                  // +0.0 + FE_UNDERFLOW
    br      x16

Lsc_inf_nan:
    b.hi    Lsc_nan
    // +/-inf: +inf -> +inf (no flag), -inf -> +0.0 (no flag).
    tbnz    x12, #63, Lsc_neg_inf
    br      x16
Lsc_neg_inf:
    movi    d0, #0
    br      x16
Lsc_nan:
    fadd    d0, d0, d0                  // quiet sNaN + FE_INVALID, preserve qNaN
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants (16-byte aligned pairs for NEON ldr q).
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x7fffffffffffffff, 0x7fffffffffffffff  //   0: ABS_MASK
    .quad   0x4086200000000000, 0x4086200000000000  //  16: FAST_MAX = 708.0
    .quad   0x3ff71547652b82fe, 0x3ff71547652b82fe  //  32: INV_LN2
    .quad   0x43380000000003ff, 0x43380000000003ff  //  48: MAGIC_BIAS = 1.5*2^52 + 1023
    .quad   0x3fe62e42fefa3000, 0x3fe62e42fefa3000  //  64: LN2_HI
    .quad   0x3d53de6af278ece6, 0x3d53de6af278ece6  //  80: LN2_LO
    .quad   0x3fe0000000000000, 0x3fe0000000000000  //  96: c2 = 0.5 (exact)
    .quad   0x3fc555555555555d, 0x3fc555555555555d  // 112: c3
    .quad   0x3fa555555555555a, 0x3fa555555555555a  // 128: c4
    .quad   0x3f81111111110326, 0x3f81111111110326  // 144: c5
    .quad   0x3f56c16c16c09b31, 0x3f56c16c16c09b31  // 160: c6
    .quad   0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6  // 176: c7
    .quad   0x3efa01a022d9af27, 0x3efa01a022d9af27  // 192: c8
    .quad   0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d  // 208: c9
    .quad   0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1  // 224: c10
    .quad   0x3e5af5ec83abb276, 0x3e5af5ec83abb276  // 240: c11
    .quad   0x3e2235e8a2aac2ab, 0x3e2235e8a2aac2ab  // 256: c12
    .quad   0x40862e42fefa39ef                      // 272: OVER_LIM  = 709.7827128933840
    .quad   0xc0874910d52d3052                      // 280: UNDER_LIM = -745.1332191019412
    .quad   0x7fefffffffffffff                      // 288: DBL_MAX
    .quad   0x0010000000000000                      // 296: DBL_MIN
