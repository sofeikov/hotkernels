// void tanh_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = tanh(x[i]) within 1 ULP of exact
// (<= 2 ULP vs NumPy).
//
// Fully branchless clean-room IEEE-754 single-precision tanh with no lookup
// table and no dependency on any C library.
//   - Special lanes (|x| < 2^-12, |x| >= 9.010914f, or NaN) are masked to 0.0f
//     in integer registers before any FP op, so sNaN raises no FE_INVALID and
//     subnormals raise no FE_UNDERFLOW (matching NumPy on both ARM64 and x86-64).
//   - Small range (|x| < 0.625f): degree-11 odd minimax polynomial
//     a + a^3 * (t1 + a^2*(t2 + a^2*(t3 + a^2*(t4 + a^2*t5)))).
//   - Medium range (0.625f <= |x| < 9.010914f): 1.0f - 2.0f / (exp(2*a) + 1.0f)
//     using the degree-6 exp polynomial on z = 2*a (always normal in float32).
//   - Final blend: NaN -> bits | 0x00400000, tiny -> x, sat -> copysign(1, x),
//     otherwise copysign(res, x).
//
// Keeps every constant in registers v8..v15, v22..v31 so the vector loop
// performs zero constant loads per iteration.

.text
.globl _tanh_inexact_f32
.p2align 2
_tanh_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // SIGN_BIT  = 0x80000000
    ldr     q9,  [x9, #16]              // TINY      = 0x39800000 (2^-12)
    ldr     q10, [x9, #32]              // SAT       = 0x41102cb4 (9.010914f)
    ldr     q11, [x9, #48]              // INF_BITS  = 0x7f800000
    ldr     q12, [x9, #64]              // SMALL_CUT = 0x3f200000 (0.625f)
    ldr     q13, [x9, #80]              // INV_LN2   = 0x3fb8aa3b
    ldr     q14, [x9, #96]              // MAGIC     = 0x4b40007f
    ldr     q15, [x9, #112]             // LN2_HI    = 0x3f317200

    ldr     q22, [x9, #128]             // LN2_LO    = 0x35bfbe8e
    ldr     q23, [x9, #144]             // QNAN_BIT  = 0x00400000
    fmov    v24.4s, #1.0                // 1.0f
    fmov    v25.4s, #2.0                // 2.0f
    ldr     q26, [x9, #160]             // c2
    ldr     q27, [x9, #176]             // c3
    ldr     q28, [x9, #192]             // c4
    ldr     q29, [x9, #208]             // c5
    ldr     q30, [x9, #224]             // c6

// ---------------------------------------------------------------------------
// Main loop: 4 elements per iteration, zero constant loads inside loop for exp.
// ---------------------------------------------------------------------------
.p2align 4
Lvec4:
    cmp     x2, #4
    b.lo    Ltail_setup

    ldr     q0, [x0]                    // x
    and     v1.16b, v0.16b, v8.16b      // sign
    bic     v2.16b, v0.16b, v8.16b      // a = |x|

    cmhi    v3.4s, v9.4s, v2.4s         // tiny = (a < 2^-12)
    cmhs    v4.4s, v2.4s, v10.4s        // sat  = (a >= 9.010914f, incl inf/NaN)
    cmhi    v5.4s, v2.4s, v11.4s        // nan  = (a > inf)
    orr     v6.16b, v3.16b, v4.16b      // special = tiny | sat
    bic     v2.16b, v2.16b, v6.16b      // safe_a (0.0f for tiny/sat/nan)

    // Large path: exp(2*safe_a) in v7.
    fadd    v7.4s, v2.4s, v2.4s         // z = 2*safe_a
    mov     v16.16b, v14.16b
    fmla    v16.4s, v7.4s, v13.4s       // km
    fsub    v17.4s, v16.4s, v14.4s      // k
    shl     v16.4s, v16.4s, #23         // scale = 2^k
    fmls    v7.4s, v17.4s, v15.4s
    fmls    v7.4s, v17.4s, v22.4s       // r
    fmul    v17.4s, v7.4s, v7.4s        // r2
    mov     v18.16b, v28.16b            // c4
    mov     v19.16b, v27.16b            // c3
    fmla    v18.4s, v30.4s, v17.4s      // c4 + c6*r2
    fmla    v19.4s, v29.4s, v17.4s      // o = c3 + c5*r2
    mov     v20.16b, v26.16b            // c2
    fmla    v20.4s, v18.4s, v17.4s      // e = c2 + r2*(c4+c6*r2)
    fmla    v20.4s, v19.4s, v7.4s       // p = e + r*o
    fmla    v7.4s, v17.4s, v20.4s       // r + r2*p
    fadd    v7.4s, v7.4s, v24.4s        // exp(r)
    fmul    v7.4s, v7.4s, v16.4s        // exp(2*safe_a)
    fadd    v7.4s, v7.4s, v24.4s        // exp(2*safe_a) + 1
    fdiv    v7.4s, v25.4s, v7.4s        // 2 / (exp + 1)
    fsub    v7.4s, v24.4s, v7.4s        // res_large = 1 - 2/(exp + 1)

    // Small path: degree-11 odd minimax poly on safe_a (t1..t5 at #240..#304).
    cmhi    v6.4s, v12.4s, v2.4s        // is_small = (safe_a < 0.625f)
    fmul    v16.4s, v2.4s, v2.4s        // a2
    fmul    v17.4s, v16.4s, v16.4s      // a4
    ldr     q18, [x9, #240]             // t1
    ldr     q19, [x9, #256]             // t2
    ldr     q20, [x9, #272]             // t3
    ldr     q21, [x9, #288]             // t4
    ldr     q31, [x9, #304]             // t5
    fmla    v20.4s, v31.4s, v17.4s      // t3 + t5*a4
    fmla    v19.4s, v21.4s, v17.4s      // t2 + t4*a4
    fmla    v18.4s, v20.4s, v17.4s      // t1 + a4*(t3+t5*a4)
    fmla    v18.4s, v19.4s, v16.4s      // p_small
    fmul    v16.4s, v2.4s, v16.4s       // a3
    fmla    v2.4s, v16.4s, v18.4s       // res_small = a + a3*p_small

    // Blend: res = is_small ? res_small : res_large; apply sign.
    bsl     v6.16b, v2.16b, v7.16b
    orr     v6.16b, v6.16b, v1.16b

    // sat -> copysign(1.0f, x), tiny -> x, nan -> bits | 0x00400000.
    orr     v1.16b, v1.16b, v24.16b     // copysign(1.0f, x)
    bsl     v4.16b, v1.16b, v6.16b
    bsl     v3.16b, v0.16b, v4.16b
    orr     v0.16b, v0.16b, v23.16b     // quiet NaN (integer, zero FP flags)
    bsl     v5.16b, v0.16b, v3.16b

    str     q5, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #4
    b       Lvec4

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
    cbz     x2, Ldone
Ltail_loop:
    ldr     s0, [x0], #4
    fmov    w12, s0
    and     w13, w12, #0x80000000       // sign
    and     w14, w12, #0x7fffffff       // a
    movz    w15, #0x7f80, lsl #16
    cmp     w14, w15
    b.hi    Ltail_nan
    movz    w15, #0x3980, lsl #16       // 2^-12
    cmp     w14, w15
    b.lo    Ltail_store                 // tiny -> x
    movz    w15, #0x4110, lsl #16
    movk    w15, #0x2cb4                // 9.010914f
    cmp     w14, w15
    b.hs    Ltail_sat

    fmov    s1, w14                     // a
    movz    w15, #0x3f20, lsl #16       // 0.625f
    cmp     w14, w15
    b.lo    Ltail_small

    // Medium scalar: 1 - 2 / (exp(2*a) + 1)
    fadd    s2, s1, s1
    fmadd   s3, s2, s13, s14
    fsub    s4, s3, s14
    fmov    w15, s3
    lsl     w15, w15, #23
    fmov    s3, w15
    fmsub   s2, s4, s15, s2
    fmsub   s2, s4, s22, s2
    fmul    s4, s2, s2
    fmadd   s5, s30, s4, s28
    fmadd   s6, s29, s4, s27
    fmadd   s5, s5, s4, s26
    fmadd   s5, s6, s2, s5
    fmadd   s2, s4, s5, s2
    fadd    s2, s2, s24
    fmul    s2, s2, s3
    fadd    s2, s2, s24
    fdiv    s2, s25, s2
    fsub    s0, s24, s2
    b       Ltail_sign

Ltail_small:
    fmul    s2, s1, s1                  // a2
    fmul    s3, s2, s2                  // a4
    ldr     s4, [x9, #240]              // t1
    ldr     s5, [x9, #256]              // t2
    ldr     s6, [x9, #272]              // t3
    ldr     s7, [x9, #288]              // t4
    ldr     s16, [x9, #304]             // t5
    fmadd   s6, s16, s3, s6
    fmadd   s5, s7, s3, s5
    fmadd   s4, s6, s3, s4
    fmadd   s4, s5, s2, s4
    fmul    s2, s1, s2                  // a3
    fmadd   s0, s2, s4, s1
Ltail_sign:
    fmov    w14, s0
    orr     w14, w14, w13
    fmov    s0, w14
    b       Ltail_store

Ltail_sat:
    movz    w14, #0x3f80, lsl #16
    orr     w14, w14, w13
    fmov    s0, w14
    b       Ltail_store

Ltail_nan:
    orr     w12, w12, #0x00400000
    fmov    s0, w12

Ltail_store:
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   //   0: SIGN_BIT
    .long 0x39800000, 0x39800000, 0x39800000, 0x39800000   //  16: TINY (2^-12)
    .long 0x41102cb4, 0x41102cb4, 0x41102cb4, 0x41102cb4   //  32: SAT (9.010914f)
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   //  48: INF_BITS
    .long 0x3f200000, 0x3f200000, 0x3f200000, 0x3f200000   //  64: SMALL_CUT (0.625f)
    .long 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b, 0x3fb8aa3b   //  80: INV_LN2
    .long 0x4b40007f, 0x4b40007f, 0x4b40007f, 0x4b40007f   //  96: MAGIC_BIAS
    .long 0x3f317200, 0x3f317200, 0x3f317200, 0x3f317200   // 112: LN2_HI
    .long 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e, 0x35bfbe8e   // 128: LN2_LO
    .long 0x00400000, 0x00400000, 0x00400000, 0x00400000   // 144: QNAN_BIT
    .long 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000   // 160: c2
    .long 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47, 0x3e2aaa47   // 176: c3
    .long 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f, 0x3d2aaa2f   // 192: c4
    .long 0x3c091da6, 0x3c091da6, 0x3c091da6, 0x3c091da6   // 208: c5
    .long 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2, 0x3ab6d9f2   // 224: c6
    .long 0xbeaaaa9a, 0xbeaaaa9a, 0xbeaaaa9a, 0xbeaaaa9a   // 240: t1
    .long 0x3e0883c0, 0x3e0883c0, 0x3e0883c0, 0x3e0883c0   // 256: t2
    .long 0xbd5c2375, 0xbd5c2375, 0xbd5c2375, 0xbd5c2375   // 272: t3
    .long 0x3ca932ed, 0x3ca932ed, 0x3ca932ed, 0x3ca932ed   // 288: t4
    .long 0xbbbb7407, 0xbbbb7407, 0xbbbb7407, 0xbbbb7407   // 304: t5
