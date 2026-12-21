// void erfc_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = erfc(x[i]) within 2 ULP of scipy.special.erfc.
//
// Clean-room table-free implementation with pre-FP integer classification:
//   - is_nan: |x| > 0x7f800000 -> bits | 0x00400000 (quiet, zero flags)
//   - x <= -3.8325069f -> 2.0f (incl -inf)
//   - x >= 10.0541954f -> +0.0f (incl +inf)
//   - |x| < 0.5f       -> float32 FastTwoSum(1.0f, -x*C0_HI) - fma(x, C0_LO, x^3*P4(x^2))
//   - 0.5f <= |x| < 10.0541954f -> promotes to float64 (a^2 is exact!), evaluates
//     [4/5] rational erfcx(a) and degree-8 exp(-a^2) (always normal 2^k), mirrors
//     2.0 - r for negative x, and narrows back to float32 (exact subnormals!).
//
// Fast path processes 4 elements at a time in pure f32 (if all |x| < 0.5f) or
// two 2-lane f64 NEON vectors (if all 0.5f <= |x| < 10.0541954f).

.text
.globl _erfc_inexact_f32
.p2align 2
_erfc_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK_S  = 0x7fffffff
    ldr     q9,  [x9, #16]              // HALF_S      = 0.5f (0x3f000000)
    ldr     q10, [x9, #32]              // ZERO_S      = 10.0541954f (0x4120ddfc)
    ldr     q11, [x9, #48]              // INV_LN2_D
    ldr     q12, [x9, #64]              // MAGIC_BIAS_D
    ldr     q13, [x9, #80]              // LN2_HI_D
    ldr     q14, [x9, #96]              // LN2_LO_D
    fmov    v15.2d, #1.0                // 1.0 (double)

.p2align 4
Lvec4:
    cmp     x2, #4
    b.lo    Ltail

    ldr     q0, [x0]                    // 4 float32 inputs
    and     v1.16b, v0.16b, v8.16b      // |x|

    // Fast path 1: all 4 lanes |x| < 0.5f.
    cmhs    v2.4s, v1.4s, v9.4s
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbz     x10, Lvec4_small

    // Fast path 2: all 4 lanes 0.5f <= |x| < 10.0541954f (rejects NaN/inf/sat/small).
    cmhs    v2.4s, v1.4s, v9.4s         // |x| >= 0.5f
    cmhi    v3.4s, v10.4s, v1.4s        // |x| < 10.0541954f
    and     v2.16b, v2.16b, v3.16b
    mvn     v2.16b, v2.16b
    umaxp   v2.4s, v2.4s, v2.4s
    fmov    x10, d2
    cbz     x10, Lvec4_tail_f64

    // Mixed/special -> scalar fallback for 4 elements.
    mov     x11, #4
Lvec4_slow_loop:
    ldr     s0, [x0], #4
    adr     x16, Lvec4_slow_ret
    b       Lscalar
Lvec4_slow_ret:
    str     s0, [x1], #4
    subs    x11, x11, #1
    b.ne    Lvec4_slow_loop
    sub     x2, x2, #4
    b       Lvec4

// ---------------------------------------------------------------------------
// All 4 lanes |x| < 0.5f: pure float32 FastTwoSum + deg-4 polynomial.
// ---------------------------------------------------------------------------
Lvec4_small:
    fmov    v16.4s, #1.0
    ldr     q17, [x9, #112]             // C0_HI_S
    ldr     q18, [x9, #128]             // C0_LO_S
    fmul    v2.4s, v0.4s, v0.4s         // t = x^2
    ldr     q22, [x9, #208]             // s4
    ldr     q23, [x9, #192]             // s3
    fmla    v23.4s, v22.4s, v2.4s
    ldr     q22, [x9, #176]             // s2
    fmla    v22.4s, v23.4s, v2.4s
    ldr     q23, [x9, #160]             // s1
    fmla    v23.4s, v22.4s, v2.4s
    ldr     q22, [x9, #144]             // s0
    fmla    v22.4s, v23.4s, v2.4s       // P(t)
    fmul    v2.4s, v0.4s, v2.4s         // x^3
    fmul    v3.4s, v0.4s, v17.4s        // x*C0_HI
    fneg    v3.4s, v3.4s                // a = -x*C0_HI
    fadd    v4.4s, v16.4s, v3.4s        // sh = 1 + a
    fsub    v5.4s, v16.4s, v4.4s        // 1 - sh
    fadd    v3.4s, v5.4s, v3.4s         // sl
    fmul    v0.4s, v0.4s, v18.4s        // x*C0_LO
    fmla    v0.4s, v2.4s, v22.4s        // fma(x, C0_LO, x^3*P(t))
    fsub    v3.4s, v3.4s, v0.4s
    fadd    v0.4s, v4.4s, v3.4s
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #4
    b       Lvec4

// ---------------------------------------------------------------------------
// All 4 lanes 0.5f <= |x| < 10.0541954f: two 2-lane float64 evaluations.
// ---------------------------------------------------------------------------
Lvec4_tail_f64:
    // Save signs in v16 (low 2) and v17 (high 2) after widening to double.
    fcvtl   v2.2d, v0.2s                // xA (double)
    fcvtl2  v3.2d, v0.4s                // xB (double)
    ldr     q16, [x9, #224]             // ABS_MASK_D
    bic     v18.16b, v2.16b, v16.16b    // signA
    bic     v19.16b, v3.16b, v16.16b    // signB
    and     v2.16b, v2.16b, v16.16b     // aA = |xA|
    and     v3.16b, v3.16b, v16.16b     // aB = |xB|

    // f64 erfcx [4/5]: P #240..#304 (p0..p4), Q #320..#384 (q1..q5; q0=1.0)
    ldr     q22, [x9, #304]             // p4
    ldr     q23, [x9, #384]             // q5
    ldr     q20, [x9, #288]             // p3
    ldr     q21, [x9, #368]             // q4
    mov     v24.16b, v20.16b
    mov     v25.16b, v21.16b
    fmla    v20.2d, v22.2d, v2.2d
    fmla    v24.2d, v22.2d, v3.2d
    fmla    v21.2d, v23.2d, v2.2d
    fmla    v25.2d, v23.2d, v3.2d
    ldr     q22, [x9, #272]             // p2
    ldr     q23, [x9, #352]             // q3
    mov     v26.16b, v22.16b
    mov     v27.16b, v23.16b
    fmla    v22.2d, v20.2d, v2.2d
    fmla    v26.2d, v24.2d, v3.2d
    fmla    v23.2d, v21.2d, v2.2d
    fmla    v27.2d, v25.2d, v3.2d
    ldr     q20, [x9, #256]             // p1
    ldr     q21, [x9, #336]             // q2
    mov     v24.16b, v20.16b
    mov     v25.16b, v21.16b
    fmla    v20.2d, v22.2d, v2.2d
    fmla    v24.2d, v26.2d, v3.2d
    fmla    v21.2d, v23.2d, v2.2d
    fmla    v25.2d, v27.2d, v3.2d
    ldr     q22, [x9, #240]             // p0
    ldr     q23, [x9, #320]             // q1
    mov     v26.16b, v22.16b
    mov     v27.16b, v23.16b
    fmla    v22.2d, v20.2d, v2.2d       // P(aA)
    fmla    v26.2d, v24.2d, v3.2d       // P(aB)
    fmla    v23.2d, v21.2d, v2.2d
    fmla    v27.2d, v25.2d, v3.2d
    mov     v20.16b, v15.16b            // q0 = 1.0
    mov     v24.16b, v15.16b
    fmla    v20.2d, v23.2d, v2.2d       // Q(aA)
    fmla    v24.2d, v27.2d, v3.2d       // Q(aB)
    fdiv    v16.2d, v22.2d, v20.2d      // erfcx(aA)
    fdiv    v17.2d, v26.2d, v24.2d      // erfcx(aB)

    // z = -a*a (exact in float64!)
    fmul    v2.2d, v2.2d, v2.2d
    fmul    v3.2d, v3.2d, v3.2d
    fneg    v2.2d, v2.2d
    fneg    v3.2d, v3.2d

    mov     v4.16b, v12.16b
    mov     v5.16b, v12.16b
    fmla    v4.2d, v2.2d, v11.2d        // k_magicA
    fmla    v5.2d, v3.2d, v11.2d
    fsub    v6.2d, v4.2d, v12.2d        // kA
    fsub    v7.2d, v5.2d, v12.2d
    shl     v4.2d, v4.2d, #52           // scaleA
    shl     v5.2d, v5.2d, #52
    fmls    v2.2d, v6.2d, v13.2d
    fmls    v3.2d, v7.2d, v13.2d
    fmls    v2.2d, v6.2d, v14.2d        // rA
    fmls    v3.2d, v7.2d, v14.2d        // rB

    // deg-8 exp(r) in double: d_c2..d_c8 at #400..#496
    ldr     q22, [x9, #496]             // d_c8
    ldr     q23, [x9, #480]             // d_c7
    mov     v20.16b, v23.16b
    mov     v24.16b, v23.16b
    fmla    v20.2d, v22.2d, v2.2d
    fmla    v24.2d, v22.2d, v3.2d
    ldr     q22, [x9, #464]             // d_c6
    mov     v21.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v21.2d, v20.2d, v2.2d
    fmla    v25.2d, v24.2d, v3.2d
    ldr     q22, [x9, #448]             // d_c5
    mov     v20.16b, v22.16b
    mov     v24.16b, v22.16b
    fmla    v20.2d, v21.2d, v2.2d
    fmla    v24.2d, v25.2d, v3.2d
    ldr     q22, [x9, #432]             // d_c4
    mov     v21.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v21.2d, v20.2d, v2.2d
    fmla    v25.2d, v24.2d, v3.2d
    ldr     q22, [x9, #416]             // d_c3
    mov     v20.16b, v22.16b
    mov     v24.16b, v22.16b
    fmla    v20.2d, v21.2d, v2.2d
    fmla    v24.2d, v25.2d, v3.2d
    fmov    v22.2d, #0.5                // d_c2
    mov     v21.16b, v22.16b
    mov     v25.16b, v22.16b
    fmla    v21.2d, v20.2d, v2.2d
    fmla    v25.2d, v24.2d, v3.2d

    fmul    v6.2d, v2.2d, v2.2d
    fmul    v7.2d, v3.2d, v3.2d
    fmla    v2.2d, v6.2d, v21.2d
    fmla    v3.2d, v7.2d, v25.2d
    fadd    v2.2d, v2.2d, v15.2d
    fadd    v3.2d, v3.2d, v15.2d
    fmul    v2.2d, v2.2d, v4.2d         // exp(-aA^2)
    fmul    v3.2d, v3.2d, v5.2d
    fmul    v2.2d, v2.2d, v16.2d        // rA
    fmul    v3.2d, v3.2d, v17.2d        // rB

    fmov    v22.2d, #2.0
    fsub    v4.2d, v22.2d, v2.2d
    fsub    v5.2d, v22.2d, v3.2d
    sshr    v18.2d, v18.2d, #63
    sshr    v19.2d, v19.2d, #63
    bsl     v18.16b, v4.16b, v2.16b
    bsl     v19.16b, v5.16b, v3.16b
    fcvtn   v0.2s, v18.2d
    fcvtn2  v0.4s, v19.2d
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #4
    b       Lvec4

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 remaining elements.
// ---------------------------------------------------------------------------
Ltail:
    cbz     x2, Ldone
Ltail_loop:
    ldr     s0, [x0], #4
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: s0 = x -> s0 = erfc(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0
    and     w13, w12, #0x7fffffff
    movz    w14, #0x7f80, lsl #16
    cmp     w13, w14
    b.hi    Lsc_nan

    ldr     w14, [x9, #16]              // HALF_S = 0.5f
    cmp     w13, w14
    b.lo    Lsc_small

    tbnz    w12, #31, Lsc_neg
    ldr     w14, [x9, #32]              // ZERO_S = 10.0541954f
    cmp     w13, w14
    b.hs    Lsc_zero
    mov     x15, #0
    b       Lsc_tail_f64

Lsc_neg:
    ldr     w14, [x9, #512]             // NEG_SAT_ABS_S = | -3.8325069f |
    cmp     w13, w14
    b.hs    Lsc_two
    mov     x15, #1

Lsc_tail_f64:
    fmov    s0, w13                     // a = |x|
    fcvt    d2, s0
    ldr     d22, [x9, #304]             // p4
    ldr     d23, [x9, #384]             // q5
    ldr     d20, [x9, #288]
    ldr     d21, [x9, #368]
    fmadd   d20, d22, d2, d20
    fmadd   d21, d23, d2, d21
    ldr     d22, [x9, #272]
    ldr     d23, [x9, #352]
    fmadd   d22, d20, d2, d22
    fmadd   d23, d21, d2, d23
    ldr     d20, [x9, #256]
    ldr     d21, [x9, #336]
    fmadd   d20, d22, d2, d20
    fmadd   d21, d23, d2, d21
    ldr     d22, [x9, #240]
    ldr     d23, [x9, #320]
    fmadd   d22, d20, d2, d22
    fmadd   d23, d21, d2, d23
    fmadd   d23, d23, d2, d15
    fdiv    d16, d22, d23               // erfcx(a)

    fmul    d2, d2, d2
    fneg    d2, d2                      // z = -a^2
    fmadd   d4, d2, d11, d12
    fsub    d6, d4, d12
    fmov    x14, d4
    lsl     x14, x14, #52
    fmov    d4, x14                     // scale
    fmsub   d2, d6, d13, d2
    fmsub   d2, d6, d14, d2             // r
    ldr     d20, [x9, #496]             // d_c8
    ldr     d21, [x9, #480]
    fmadd   d20, d20, d2, d21
    ldr     d21, [x9, #464]
    fmadd   d20, d20, d2, d21
    ldr     d21, [x9, #448]
    fmadd   d20, d20, d2, d21
    ldr     d21, [x9, #432]
    fmadd   d20, d20, d2, d21
    ldr     d21, [x9, #416]
    fmadd   d20, d20, d2, d21
    fmov    d21, #0.5
    fmadd   d20, d20, d2, d21
    fmul    d6, d2, d2
    fmadd   d2, d6, d20, d2
    fadd    d2, d2, d15
    fmul    d2, d2, d4
    fmul    d2, d2, d16
    cbz     x15, Lsc_narrow
    fmov    d22, #2.0
    fsub    d2, d22, d2
Lsc_narrow:
    fcvt    s0, d2
    br      x16

Lsc_small:
    fmov    s16, #1.0
    ldr     s17, [x9, #112]             // C0_HI_S
    ldr     s18, [x9, #128]             // C0_LO_S
    fmul    s2, s0, s0
    ldr     s22, [x9, #208]             // s4
    ldr     s23, [x9, #192]
    fmadd   s22, s22, s2, s23
    ldr     s23, [x9, #176]
    fmadd   s22, s22, s2, s23
    ldr     s23, [x9, #160]
    fmadd   s22, s22, s2, s23
    ldr     s23, [x9, #144]
    fmadd   s22, s22, s2, s23
    fmul    s2, s0, s2
    fmul    s3, s0, s17
    fneg    s3, s3
    fadd    s4, s16, s3
    fsub    s5, s16, s4
    fadd    s3, s5, s3
    fmul    s0, s0, s18
    fmadd   s0, s2, s22, s0
    fsub    s3, s3, s0
    fadd    s0, s4, s3
    br      x16

Lsc_two:
    fmov    s0, #2.0
    br      x16
Lsc_zero:
    fmov    s0, wzr
    br      x16
Lsc_nan:
    orr     w12, w12, #0x00400000
    fmov    s0, w12
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff  //   0: ABS_MASK_S
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000  //  16: HALF_S = 0.5f
    .long 0x4120ddfc, 0x4120ddfc, 0x4120ddfc, 0x4120ddfc  //  32: ZERO_S = 10.0541954f
    .quad 0x3ff71547652b82fe, 0x3ff71547652b82fe          //  48: INV_LN2_D
    .quad 0x43380000000003ff, 0x43380000000003ff          //  64: MAGIC_BIAS_D
    .quad 0x3fe62e42fefa39ef, 0x3fe62e42fefa39ef          //  80: LN2_HI_D
    .quad 0x3c7abc9e3b39803f, 0x3c7abc9e3b39803f          //  96: LN2_LO_D
    .long 0x3f906ebb, 0x3f906ebb, 0x3f906ebb, 0x3f906ebb  // 112: C0_HI_S
    .long 0xb37bd649, 0xb37bd649, 0xb37bd649, 0xb37bd649  // 128: C0_LO_S
    // small [0, 0.5f] deg-4: #144..#208
    .long 0xbec093a3, 0xbec093a3, 0xbec093a3, 0xbec093a3  // 144: s0
    .long 0x3de7178b, 0x3de7178b, 0x3de7178b, 0x3de7178b  // 160: s1
    .long 0xbcdc1393, 0xbcdc1393, 0xbcdc1393, 0xbcdc1393  // 176: s2
    .long 0x3baaac71, 0x3baaac71, 0x3baaac71, 0x3baaac71  // 192: s3
    .long 0xba4d4ba4, 0xba4d4ba4, 0xba4d4ba4, 0xba4d4ba4  // 208: s4
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff          // 224: ABS_MASK_D
    // f64 erfcx [4/5] for [0.5, 10.055]: P #240..#304, Q #320..#384 (q0=1.0)
    .quad 0x3ff0000b9065871e, 0x3ff0000b9065871e          // 240: p0
    .quad 0x3ff51941f36d2e50, 0x3ff51941f36d2e50          // 256: p1
    .quad 0x3fea5a2310b956e7, 0x3fea5a2310b956e7          // 272: p2
    .quad 0x3fd1ae3ad8cf09ed, 0x3fd1ae3ad8cf09ed          // 288: p3
    .quad 0x3fa6bba927426c8f, 0x3fa6bba927426c8f          // 304: p4
    .quad 0x400393c49b0962a7, 0x400393c49b0962a7          // 320: q1
    .quad 0x4004acbe634869ed, 0x4004acbe634869ed          // 336: q2
    .quad 0x3ff7faee42b06fd3, 0x3ff7faee42b06fd3          // 352: q3
    .quad 0x3fdf56b77192d76b, 0x3fdf56b77192d76b          // 368: q4
    .quad 0x3fb42585d9cdda07, 0x3fb42585d9cdda07          // 384: q5
    // d_c2..d_c8: #400..#496
    .quad 0x3fe0000000000000, 0x3fe0000000000000          // 400: d_c2
    .quad 0x3fc5555555555555, 0x3fc5555555555555          // 416: d_c3
    .quad 0x3fa5555555555555, 0x3fa5555555555555          // 432: d_c4
    .quad 0x3f81111111111111, 0x3f81111111111111          // 448: d_c5
    .quad 0x3f56c16c16c16c17, 0x3f56c16c16c16c17          // 464: d_c6
    .quad 0x3f2a01a01a01a01a, 0x3f2a01a01a01a01a          // 480: d_c7
    .quad 0x3efa01a01a01a01a, 0x3efa01a01a01a01a          // 496: d_c8
    .long 0x407547cb                                      // 512: NEG_SAT_ABS_S = 3.8325069f
