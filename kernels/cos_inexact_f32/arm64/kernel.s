// void cos_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = cos(x[i]) within 1 ULP of exact
// (<= 2 ULP vs NumPy).
//
// Clean-room IEEE-754 single-precision cosine with no dependency on any C
// library.
//   - Fast path (0 <= |x| < 16384.0f): 4-term exact Cody-Waite reduction
//     modulo pi/2 (10+10+10+24 bits) with one Knuth TwoSum and FastTwoSum
//     into (r, rl), then branchless unified degree-4-in-r^2 2-way Horner
//     polynomial selecting sine (s3..s9) or cosine (c4..c10) by (q & 1),
//     FastTwoSum(1.0, -0.5*r^2) for cosine, rl compensation, and quadrant
//     sign XOR.
//   - Slow path: exact 192-bit Payne-Hanek range reduction in float64 for
//     |x| >= 16384.0f (up to FLT_MAX), NaN + FE_INVALID for ±inf, quieted NaN
//     for NaN. Subnormals stay on the fast path so r*r raises FE_UNDERFLOW
//     while returning exact 1.0f, matching NumPy on both ARM64 and x86-64.

.text
.globl _cos_inexact_f32
.p2align 2
_cos_inexact_f32:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    stp     x19, x20, [sp, #-16]!
    mov     x19, #0                     // sticky deferred flags: bit0=INVALID, bit1=UNDERFLOW

    ldr     q8,  [x9, #0]               // SIGN_BIT = 0x80000000
    ldr     q9,  [x9, #16]              // FAST_LIM = 0x46800000 (16384.0f)
    ldr     q10, [x9, #32]              // INV_PI2  = 0x3f22f983
    ldr     q11, [x9, #48]              // MAGIC    = 0x4b400000 (1.5*2^23)
    ldr     q12, [x9, #64]              // PI2_1    = 0x3fc90000
    ldr     q13, [x9, #80]              // PI2_2    = 0x39fd8000
    ldr     q14, [x9, #96]              // PI2_3    = 0x34a88000
    ldr     q15, [x9, #112]             // PI2_4    = 0x2e85a309

    movi    v31.4s, #1                  // INT_ONE

// ---------------------------------------------------------------------------
// Main loop: 8 elements (two 4-lane NEON vectors) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lvec8:
    cmp     x2, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // xA, xB

    bic     v0.16b, v0.16b, v8.16b      // axA = |xA|
    bic     v1.16b, v1.16b, v8.16b      // axB = |xB|
    cmhs    v4.4s, v0.4s, v9.4s         // axA >= 16384 (incl inf, NaN)
    cmhs    v5.4s, v1.4s, v9.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lvec8_patch

    // k_magic = fma(ax, INV_PI2, MAGIC); k = k_magic - MAGIC.
    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s        // kmA
    fmla    v3.4s, v1.4s, v10.4s        // kmB
    fsub    v4.4s, v2.4s, v11.4s        // kA
    fsub    v5.4s, v3.4s, v11.4s        // kB

    // pick_sin = (q & 1) ? all1 : 0 in v6, v7; neg_mask = ((q+1)&2)<<30 in v2, v3.
    shl     v6.4s, v2.4s, #31
    shl     v7.4s, v3.4s, #31
    sshr    v6.4s, v6.4s, #31           // pick_sinA
    sshr    v7.4s, v7.4s, #31           // pick_sinB
    add     v2.4s, v2.4s, v31.4s
    add     v3.4s, v3.4s, v31.4s
    shl     v2.4s, v2.4s, #30
    shl     v3.4s, v3.4s, #30
    and     v2.16b, v2.16b, v8.16b      // neg_maskA
    and     v3.16b, v3.16b, v8.16b      // neg_maskB

    // 4-term Cody-Waite (10+10+10+24 bits) with one Knuth TwoSum + FastTwoSum:
    //   r2 = fma(-k, PI2_2, fma(-k, PI2_1, ax))   (both exact for |k| < 2^14)
    //   w = -k * PI2_3; TwoSum(r2, w) -> (r3, e3)
    //   r_lo = fma(-k, PI2_4, e3)
    //   FastTwoSum(r3, r_lo) -> (r in v16/v17, rl in v0/v1)
    fmls    v0.4s, v4.4s, v12.4s        // r1A
    fmls    v1.4s, v5.4s, v12.4s        // r1B
    fmls    v0.4s, v4.4s, v13.4s        // r2A
    fmls    v1.4s, v5.4s, v13.4s        // r2B
    fneg    v16.4s, v4.4s               // -kA
    fneg    v17.4s, v5.4s               // -kB
    fmul    v18.4s, v16.4s, v14.4s      // wA
    fmul    v19.4s, v17.4s, v14.4s      // wB
    fadd    v20.4s, v0.4s, v18.4s       // r3A
    fadd    v21.4s, v1.4s, v19.4s       // r3B
    fsub    v22.4s, v20.4s, v0.4s       // vA
    fsub    v23.4s, v21.4s, v1.4s       // vB
    fsub    v24.4s, v20.4s, v22.4s      // r3A - vA
    fsub    v25.4s, v21.4s, v23.4s      // r3B - vB
    fsub    v0.4s, v0.4s, v24.4s
    fsub    v1.4s, v1.4s, v25.4s
    fsub    v18.4s, v18.4s, v22.4s
    fsub    v19.4s, v19.4s, v23.4s
    fadd    v0.4s, v0.4s, v18.4s        // e3A
    fadd    v1.4s, v1.4s, v19.4s        // e3B
    fmls    v0.4s, v4.4s, v15.4s        // r_loA
    fmls    v1.4s, v5.4s, v15.4s        // r_loB
    fadd    v16.4s, v20.4s, v0.4s       // rA
    fadd    v17.4s, v21.4s, v1.4s       // rB
    fsub    v20.4s, v20.4s, v16.4s
    fsub    v21.4s, v21.4s, v17.4s
    fadd    v0.4s, v20.4s, v0.4s        // rlA
    fadd    v1.4s, v21.4s, v1.4s        // rlB

    // Powers: r2 in v4/v5, r4 in v18/v19, r3 in v20/v21.
    fmul    v4.4s, v16.4s, v16.4s       // r2A
    fmul    v5.4s, v17.4s, v17.4s       // r2B
    fmul    v18.4s, v4.4s, v4.4s        // r4A
    fmul    v19.4s, v5.4s, v5.4s        // r4B
    fmul    v20.4s, v16.4s, v4.4s       // r3A
    fmul    v21.4s, v17.4s, v5.4s       // r3B

    // Unified degree-4-in-r2 2-way Horner:
    //   odd  = (pick_sin ? s9 : c10)*r4 + (pick_sin ? s5 : c6)
    //   even = (pick_sin ? s7 : c8)*r4  + (pick_sin ? s3 : c4)
    //   p    = odd * r2 + even
    ldr     q24, [x9, #176]             // s9
    ldr     q25, [x9, #240]             // c10
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    mov     v23.16b, v7.16b
    bsl     v23.16b, v24.16b, v25.16b

    ldr     q24, [x9, #144]             // s5
    ldr     q25, [x9, #208]             // c6
    mov     v26.16b, v6.16b
    bsl     v26.16b, v24.16b, v25.16b
    mov     v27.16b, v7.16b
    bsl     v27.16b, v24.16b, v25.16b
    fmla    v26.4s, v22.4s, v18.4s      // hiA
    fmla    v27.4s, v23.4s, v19.4s      // hiB

    ldr     q24, [x9, #160]             // s7
    ldr     q25, [x9, #224]             // c8
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    mov     v23.16b, v7.16b
    bsl     v23.16b, v24.16b, v25.16b

    ldr     q24, [x9, #128]             // s3
    ldr     q25, [x9, #192]             // c4
    mov     v28.16b, v6.16b
    bsl     v28.16b, v24.16b, v25.16b
    mov     v29.16b, v7.16b
    bsl     v29.16b, v24.16b, v25.16b
    fmla    v28.4s, v22.4s, v18.4s      // loA
    fmla    v29.4s, v23.4s, v19.4s      // loB

    fmla    v28.4s, v26.4s, v4.4s       // pA
    fmla    v29.4s, v27.4s, v5.4s       // pB

    // Cosine compensated main term: FastTwoSum(1.0f, -0.5f*r2).
    fmov    v24.4s, #-0.5
    fmov    v25.4s, #1.0
    fmul    v4.4s, v4.4s, v24.4s        // tA = -0.5*r2A
    fmul    v5.4s, v5.4s, v24.4s        // tB
    fadd    v26.4s, v25.4s, v4.4s       // shA
    fadd    v27.4s, v25.4s, v5.4s       // shB
    fsub    v30.4s, v25.4s, v26.4s      // 1 - shA
    fsub    v22.4s, v25.4s, v27.4s      // 1 - shB
    fadd    v30.4s, v30.4s, v4.4s       // slA
    fadd    v22.4s, v22.4s, v5.4s       // slB
    fmls    v30.4s, v16.4s, v0.4s       // slA - rA*rlA
    fmls    v22.4s, v17.4s, v1.4s       // slB - rB*rlB

    // Blend sin/cos base, power, and residual term.
    mov     v24.16b, v6.16b
    bsl     v24.16b, v16.16b, v26.16b   // baseA = pick_sin ? rA : shA
    mov     v25.16b, v7.16b
    bsl     v25.16b, v17.16b, v27.16b   // baseB
    mov     v26.16b, v6.16b
    bsl     v26.16b, v20.16b, v18.16b   // powA = pick_sin ? r3A : r4A
    mov     v27.16b, v7.16b
    bsl     v27.16b, v21.16b, v19.16b   // powB
    bsl     v6.16b, v0.16b, v30.16b     // loA = pick_sin ? rlA : slA-rA*rlA
    bsl     v7.16b, v1.16b, v22.16b     // loB
    fmla    v6.4s, v26.4s, v28.4s
    fmla    v7.4s, v27.4s, v29.4s
    fadd    v0.4s, v24.4s, v6.4s
    fadd    v1.4s, v25.4s, v7.4s
    eor     v0.16b, v0.16b, v2.16b
    eor     v1.16b, v1.16b, v3.16b

    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

Lvec8_patch:
    // Reload signed original inputs before any store (safe even when out == x).
    ldp     q0, q1, [x0]
    sub     sp, sp, #32
    stp     q0, q1, [sp]

    bic     v2.16b, v0.16b, v8.16b      // axA
    bic     v3.16b, v1.16b, v8.16b      // axB
    ldr     q20, [x9, #368]             // MED_LIM = 0x4d800000 (2^28)
    cmhs    v4.4s, v2.4s, v9.4s         // ge16A
    cmhs    v5.4s, v3.4s, v9.4s         // ge16B
    cmhs    v6.4s, v2.4s, v20.4s        // hugeA (|x| >= 2^28, incl inf/NaN)
    cmhs    v7.4s, v3.4s, v20.4s        // hugeB

    eor     v16.16b, v4.16b, v6.16b
    eor     v17.16b, v5.16b, v7.16b
    orr     v16.16b, v16.16b, v17.16b
    umaxp   v16.4s, v16.4s, v16.4s
    fmov    x10, d16
    cbnz    x10, Lvec8_p_f64

    // --- Path A: f32 fast path (only huge/inf/NaN lanes sanitized) ---
    bic     v0.16b, v2.16b, v6.16b
    bic     v1.16b, v3.16b, v7.16b
    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s
    fmla    v3.4s, v1.4s, v10.4s
    fsub    v4.4s, v2.4s, v11.4s
    fsub    v5.4s, v3.4s, v11.4s
    shl     v6.4s, v2.4s, #31
    shl     v7.4s, v3.4s, #31
    sshr    v6.4s, v6.4s, #31
    sshr    v7.4s, v7.4s, #31
    add     v2.4s, v2.4s, v31.4s
    add     v3.4s, v3.4s, v31.4s
    shl     v2.4s, v2.4s, #30
    shl     v3.4s, v3.4s, #30
    and     v2.16b, v2.16b, v8.16b
    and     v3.16b, v3.16b, v8.16b
    fmls    v0.4s, v4.4s, v12.4s
    fmls    v1.4s, v5.4s, v12.4s
    fmls    v0.4s, v4.4s, v13.4s
    fmls    v1.4s, v5.4s, v13.4s
    fneg    v16.4s, v4.4s
    fneg    v17.4s, v5.4s
    fmul    v18.4s, v16.4s, v14.4s
    fmul    v19.4s, v17.4s, v14.4s
    fadd    v20.4s, v0.4s, v18.4s
    fadd    v21.4s, v1.4s, v19.4s
    fsub    v22.4s, v20.4s, v0.4s
    fsub    v23.4s, v21.4s, v1.4s
    fsub    v24.4s, v20.4s, v22.4s
    fsub    v25.4s, v21.4s, v23.4s
    fsub    v0.4s, v0.4s, v24.4s
    fsub    v1.4s, v1.4s, v25.4s
    fsub    v18.4s, v18.4s, v22.4s
    fsub    v19.4s, v19.4s, v23.4s
    fadd    v0.4s, v0.4s, v18.4s
    fadd    v1.4s, v1.4s, v19.4s
    fmls    v0.4s, v4.4s, v15.4s
    fmls    v1.4s, v5.4s, v15.4s
    fadd    v16.4s, v20.4s, v0.4s
    fadd    v17.4s, v21.4s, v1.4s
    fsub    v20.4s, v20.4s, v16.4s
    fsub    v21.4s, v21.4s, v17.4s
    fadd    v0.4s, v20.4s, v0.4s
    fadd    v1.4s, v21.4s, v1.4s
    fmul    v4.4s, v16.4s, v16.4s
    fmul    v5.4s, v17.4s, v17.4s
    fmul    v18.4s, v4.4s, v4.4s
    fmul    v19.4s, v5.4s, v5.4s
    fmul    v20.4s, v16.4s, v4.4s
    fmul    v21.4s, v17.4s, v5.4s
    ldr     q24, [x9, #176]
    ldr     q25, [x9, #240]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    mov     v23.16b, v7.16b
    bsl     v23.16b, v24.16b, v25.16b
    ldr     q24, [x9, #144]
    ldr     q25, [x9, #208]
    mov     v26.16b, v6.16b
    bsl     v26.16b, v24.16b, v25.16b
    mov     v27.16b, v7.16b
    bsl     v27.16b, v24.16b, v25.16b
    fmla    v26.4s, v22.4s, v18.4s
    fmla    v27.4s, v23.4s, v19.4s
    ldr     q24, [x9, #160]
    ldr     q25, [x9, #224]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    mov     v23.16b, v7.16b
    bsl     v23.16b, v24.16b, v25.16b
    ldr     q24, [x9, #128]
    ldr     q25, [x9, #192]
    mov     v28.16b, v6.16b
    bsl     v28.16b, v24.16b, v25.16b
    mov     v29.16b, v7.16b
    bsl     v29.16b, v24.16b, v25.16b
    fmla    v28.4s, v22.4s, v18.4s
    fmla    v29.4s, v23.4s, v19.4s
    fmla    v28.4s, v26.4s, v4.4s
    fmla    v29.4s, v27.4s, v5.4s
    fmov    v24.4s, #-0.5
    fmov    v25.4s, #1.0
    fmul    v4.4s, v4.4s, v24.4s
    fmul    v5.4s, v5.4s, v24.4s
    fadd    v26.4s, v25.4s, v4.4s
    fadd    v27.4s, v25.4s, v5.4s
    fsub    v30.4s, v25.4s, v26.4s
    fsub    v22.4s, v25.4s, v27.4s
    fadd    v30.4s, v30.4s, v4.4s
    fadd    v22.4s, v22.4s, v5.4s
    fmls    v30.4s, v16.4s, v0.4s
    fmls    v22.4s, v17.4s, v1.4s
    mov     v24.16b, v6.16b
    bsl     v24.16b, v16.16b, v26.16b
    mov     v25.16b, v7.16b
    bsl     v25.16b, v17.16b, v27.16b
    mov     v26.16b, v6.16b
    bsl     v26.16b, v20.16b, v18.16b
    mov     v27.16b, v7.16b
    bsl     v27.16b, v21.16b, v19.16b
    bsl     v6.16b, v0.16b, v30.16b
    bsl     v7.16b, v1.16b, v22.16b
    fmla    v6.4s, v26.4s, v28.4s
    fmla    v7.4s, v27.4s, v29.4s
    fadd    v0.4s, v24.4s, v6.4s
    fadd    v1.4s, v25.4s, v7.4s
    eor     v0.16b, v0.16b, v2.16b
    eor     v1.16b, v1.16b, v3.16b
    b       Lvec8_p_specials

    // --- Path B: vectorized float64 3-term Cody-Waite for |x| < 2^28 ---
Lvec8_p_f64:
    // Defer FE_UNDERFLOW if any lane is a nonzero subnormal (0 < |x| < 2^-126).
    movi    v16.4s, #1
    ldr     q17, [x9, #432]             // SUB_SPAN = 0x007fffff
    sub     v18.4s, v2.4s, v16.4s
    sub     v19.4s, v3.4s, v16.4s
    cmhi    v18.4s, v17.4s, v18.4s
    cmhi    v19.4s, v17.4s, v19.4s
    orr     v18.16b, v18.16b, v19.16b
    umaxp   v18.4s, v18.4s, v18.4s
    fmov    x10, d18
    cbz     x10, Lvec8_p_f64_nosub
    orr     x19, x19, #2                // defer FE_UNDERFLOW
Lvec8_p_f64_nosub:

    // Sanitize huge/inf/NaN lanes to +0.0f (cos(0.0f) = 1.0f, zero flags).
    bic     v2.16b, v2.16b, v6.16b
    bic     v3.16b, v3.16b, v7.16b

    add     x10, x9, #448
    ld1r    {v24.2d}, [x10], #8         // INV_PI2_D
    ld1r    {v25.2d}, [x10], #8         // P1
    ld1r    {v26.2d}, [x10], #8         // P2
    ld1r    {v27.2d}, [x10], #8         // P3

    mov     x11, #2
    mov     v28.16b, v2.16b             // cur ax_f32
Lvec8_p_f64_half:
    fcvtl   v4.2d, v28.2s
    fcvtl2  v5.2d, v28.4s
    fmul    v6.2d, v4.2d, v24.2d
    fmul    v7.2d, v5.2d, v24.2d
    frintn  v6.2d, v6.2d
    frintn  v7.2d, v7.2d
    fcvtzs  v16.2d, v6.2d               // q01
    fcvtzs  v17.2d, v7.2d               // q23
    fmls    v4.2d, v6.2d, v25.2d
    fmls    v5.2d, v7.2d, v25.2d
    fmls    v4.2d, v6.2d, v26.2d
    fmls    v5.2d, v7.2d, v26.2d
    fmls    v4.2d, v6.2d, v27.2d
    fmls    v5.2d, v7.2d, v27.2d

    // cos: pick_sin = ((q & 1) != 0); neg_d = (((q + 1) & 2) << 62).
    shl     v6.2d, v16.2d, #63
    shl     v7.2d, v17.2d, #63
    sshr    v6.2d, v6.2d, #63           // pick_sin01
    sshr    v7.2d, v7.2d, #63           // pick_sin23
    mov     x10, #1
    dup     v29.2d, x10
    add     v16.2d, v16.2d, v29.2d
    add     v17.2d, v17.2d, v29.2d
    shl     v16.2d, v16.2d, #62
    shl     v17.2d, v17.2d, #62
    add     x10, x9, #480
    ld1r    {v30.2d}, [x10]             // SIGN_D
    and     v16.16b, v16.16b, v30.16b
    and     v17.16b, v17.16b, v30.16b

    fmul    v18.2d, v4.2d, v4.2d
    fmul    v19.2d, v5.2d, v5.2d

    add     x10, x9, #272               // &ds11
    add     x12, x9, #320               // &dc12
    ld1r    {v22.2d}, [x10], #8         // ds11
    ld1r    {v23.2d}, [x12], #8         // dc12
    mov     v20.16b, v6.16b
    bsl     v20.16b, v22.16b, v23.16b
    mov     v21.16b, v7.16b
    bsl     v21.16b, v22.16b, v23.16b

    ld1r    {v22.2d}, [x10], #8         // ds9
    ld1r    {v23.2d}, [x12], #8         // dc10
    mov     v30.16b, v6.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v20.2d, v18.2d
    mov     v20.16b, v30.16b
    mov     v30.16b, v7.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v21.2d, v19.2d
    mov     v21.16b, v30.16b

    ld1r    {v22.2d}, [x10], #8         // ds7
    ld1r    {v23.2d}, [x12], #8         // dc8
    mov     v30.16b, v6.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v20.2d, v18.2d
    mov     v20.16b, v30.16b
    mov     v30.16b, v7.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v21.2d, v19.2d
    mov     v21.16b, v30.16b

    ld1r    {v22.2d}, [x10], #8         // ds5
    ld1r    {v23.2d}, [x12], #8         // dc6
    mov     v30.16b, v6.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v20.2d, v18.2d
    mov     v20.16b, v30.16b
    mov     v30.16b, v7.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v21.2d, v19.2d
    mov     v21.16b, v30.16b

    ld1r    {v22.2d}, [x10], #8         // ds3
    ld1r    {v23.2d}, [x12], #8         // dc4
    mov     v30.16b, v6.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v20.2d, v18.2d
    mov     v20.16b, v30.16b
    mov     v30.16b, v7.16b
    bsl     v30.16b, v22.16b, v23.16b
    fmla    v30.2d, v21.2d, v19.2d
    mov     v21.16b, v30.16b

    fmov    v22.2d, #-0.5
    fmov    v23.2d, #1.0
    mov     v30.16b, v22.16b
    fmla    v30.2d, v20.2d, v18.2d
    fmla    v22.2d, v21.2d, v19.2d
    fmla    v23.2d, v18.2d, v30.2d      // cos01
    fmov    v30.2d, #1.0
    fmla    v30.2d, v19.2d, v22.2d      // cos23
    fmul    v18.2d, v18.2d, v4.2d
    fmul    v19.2d, v19.2d, v5.2d
    fmla    v4.2d, v18.2d, v20.2d       // sin01
    fmla    v5.2d, v19.2d, v21.2d       // sin23
    bsl     v6.16b, v4.16b, v23.16b
    bsl     v7.16b, v5.16b, v30.16b
    eor     v6.16b, v6.16b, v16.16b
    eor     v7.16b, v7.16b, v17.16b
    fcvtn   v4.2s, v6.2d
    fcvtn2  v4.4s, v7.2d

    subs    x11, x11, #1
    b.eq    Lvec8_p_f64_done
    mov     v0.16b, v4.16b
    mov     v28.16b, v3.16b
    b       Lvec8_p_f64_half
Lvec8_p_f64_done:
    mov     v1.16b, v4.16b

    // --- Shared special patching: NaN, ±inf, and remaining |x| >= 2^28 ---
Lvec8_p_specials:
    ldp     q2, q3, [sp]
    ldr     q20, [x9, #368]             // MED_LIM = 0x4d800000 (2^28)
    ldr     q21, [x9, #384]             // INF_BITS = 0x7f800000
    bic     v4.16b, v2.16b, v8.16b
    bic     v5.16b, v3.16b, v8.16b
    cmhs    v6.4s, v4.4s, v20.4s        // hugeA
    cmhs    v7.4s, v5.4s, v20.4s        // hugeB

    cmhi    v16.4s, v4.4s, v21.4s       // nanA
    cmhi    v17.4s, v5.4s, v21.4s       // nanB
    and     v18.16b, v2.16b, v16.16b
    and     v19.16b, v3.16b, v17.16b
    fadd    v18.4s, v18.4s, v18.4s
    fadd    v19.4s, v19.4s, v19.4s
    bit     v0.16b, v18.16b, v16.16b
    bit     v1.16b, v19.16b, v17.16b
    bic     v6.16b, v6.16b, v16.16b
    bic     v7.16b, v7.16b, v17.16b

    cmeq    v16.4s, v4.4s, v21.4s       // infA
    cmeq    v17.4s, v5.4s, v21.4s       // infB
    orr     v18.16b, v16.16b, v17.16b
    umaxp   v18.4s, v18.4s, v18.4s
    fmov    x10, d18
    cbz     x10, Lvec8_p_no_inf
    orr     x19, x19, #1                // defer FE_INVALID
    ldr     q18, [x9, #496]             // QNAN = 0x7fc00000
    bit     v0.16b, v18.16b, v16.16b
    bit     v1.16b, v18.16b, v17.16b
    bic     v6.16b, v6.16b, v16.16b
    bic     v7.16b, v7.16b, v17.16b
Lvec8_p_no_inf:

    stp     q0, q1, [x1]

    orr     v4.16b, v6.16b, v7.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbz     x10, Lvec8_p_done

    ldr     q16, [x9, #400]             // BITW0 = {1, 2, 4, 8}
    ldr     q17, [x9, #416]             // BITW1 = {16, 32, 64, 128}
    and     v6.16b, v6.16b, v16.16b
    and     v7.16b, v7.16b, v17.16b
    orr     v6.16b, v6.16b, v7.16b
    addv    s4, v6.4s
    fmov    w20, s4
Lvec8_p_loop:
    rbit    w11, w20
    clz     w11, w11
    sub     w10, w20, #1
    and     w20, w20, w10
    ldr     s0, [sp, x11, lsl #2]
    adr     x16, Lvec8_p_ret
    b       Lscalar
Lvec8_p_ret:
    str     s0, [x1, x11, lsl #2]
    cbnz    w20, Lvec8_p_loop

Lvec8_p_done:
    add     sp, sp, #32
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #8
    b       Lvec8

// ---------------------------------------------------------------------------
// 4-element step.
// ---------------------------------------------------------------------------
Lvec4:
    cmp     x2, #4
    b.lo    Ltail_setup

    ldr     q0, [x0]
    bic     v0.16b, v0.16b, v8.16b
    cmhs    v4.4s, v0.4s, v9.4s
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    mov     v2.16b, v11.16b
    fmla    v2.4s, v0.4s, v10.4s
    fsub    v4.4s, v2.4s, v11.4s
    shl     v6.4s, v2.4s, #31
    sshr    v6.4s, v6.4s, #31
    add     v2.4s, v2.4s, v31.4s
    shl     v2.4s, v2.4s, #30
    and     v2.16b, v2.16b, v8.16b

    fmls    v0.4s, v4.4s, v12.4s
    fmls    v0.4s, v4.4s, v13.4s
    fneg    v16.4s, v4.4s
    fmul    v18.4s, v16.4s, v14.4s
    fadd    v20.4s, v0.4s, v18.4s
    fsub    v22.4s, v20.4s, v0.4s
    fsub    v24.4s, v20.4s, v22.4s
    fsub    v0.4s, v0.4s, v24.4s
    fsub    v18.4s, v18.4s, v22.4s
    fadd    v0.4s, v0.4s, v18.4s
    fmls    v0.4s, v4.4s, v15.4s
    fadd    v16.4s, v20.4s, v0.4s
    fsub    v20.4s, v20.4s, v16.4s
    fadd    v0.4s, v20.4s, v0.4s

    fmul    v4.4s, v16.4s, v16.4s
    fmul    v18.4s, v4.4s, v4.4s
    fmul    v20.4s, v16.4s, v4.4s

    ldr     q24, [x9, #176]
    ldr     q25, [x9, #240]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    ldr     q24, [x9, #144]
    ldr     q25, [x9, #208]
    mov     v26.16b, v6.16b
    bsl     v26.16b, v24.16b, v25.16b
    fmla    v26.4s, v22.4s, v18.4s

    ldr     q24, [x9, #160]
    ldr     q25, [x9, #224]
    mov     v22.16b, v6.16b
    bsl     v22.16b, v24.16b, v25.16b
    ldr     q24, [x9, #128]
    ldr     q25, [x9, #192]
    mov     v28.16b, v6.16b
    bsl     v28.16b, v24.16b, v25.16b
    fmla    v28.4s, v22.4s, v18.4s
    fmla    v28.4s, v26.4s, v4.4s

    fmov    v24.4s, #-0.5
    fmov    v25.4s, #1.0
    fmul    v4.4s, v4.4s, v24.4s
    fadd    v26.4s, v25.4s, v4.4s
    fsub    v30.4s, v25.4s, v26.4s
    fadd    v30.4s, v30.4s, v4.4s
    fmls    v30.4s, v16.4s, v0.4s

    mov     v24.16b, v6.16b
    bsl     v24.16b, v16.16b, v26.16b
    mov     v26.16b, v6.16b
    bsl     v26.16b, v20.16b, v18.16b
    bsl     v6.16b, v0.16b, v30.16b
    fmla    v6.4s, v26.4s, v28.4s
    fadd    v0.4s, v24.4s, v6.4s
    eor     v0.16b, v0.16b, v2.16b
    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #4

// ---------------------------------------------------------------------------
// Scalar tail: 0..7 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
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
    cbz     x19, Ldone_no_flags
    tbz     x19, #0, Ldone_no_inv
    fmov    s0, wzr
    fdiv    s0, s0, s0                  // raise deferred FE_INVALID once
Ldone_no_inv:
    tbz     x19, #1, Ldone_no_flags
    ldr     s0, [x9, #488]              // FLT_MIN
    fmul    s0, s0, s0                  // raise deferred FE_UNDERFLOW once
Ldone_no_flags:
    ldp     x19, x20, [sp], #16
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: s0 = x -> s0 = cos(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15, v31.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    w12, s0
    and     w13, w12, #0x7fffffff
    movz    w14, #0x7f80, lsl #16
    cmp     w13, w14
    b.hs    Lsc_inf_nan
    movz    w14, #0x4680, lsl #16       // 16384.0f
    cmp     w13, w14
    b.hs    Lsc_ph

    // Scalar fast path (includes subnormals so r*r raises FE_UNDERFLOW).
    fmov    s0, w13                     // ax = |x|
    fmadd   s1, s0, s10, s11
    fsub    s2, s1, s11
    fmov    w14, s1
    and     w14, w14, #3
    fmsub   s0, s2, s12, s0
    fmsub   s0, s2, s13, s0
    fneg    s3, s2
    fmul    s3, s3, s14
    fadd    s4, s0, s3
    fsub    s5, s4, s0
    fsub    s6, s4, s5
    fsub    s0, s0, s6
    fsub    s3, s3, s5
    fadd    s0, s0, s3
    fmsub   s0, s2, s15, s0
    fadd    s1, s4, s0                  // r
    fsub    s4, s4, s1
    fadd    s2, s4, s0                  // rl
    fcvt    d0, s1
    fcvt    d1, s2
    fadd    d0, d0, d1
    b       Lsc_eval_d

Lsc_inf_nan:
    b.eq    Lsc_inf
    fadd    s0, s0, s0
    br      x16
Lsc_inf:
    fsub    s0, s0, s0
    br      x16

// Exact 192-bit Payne-Hanek in float64 for |x| >= 16384.0f up to FLT_MAX.
Lsc_ph:
    fmov    s0, w13
    fcvt    d0, s0
    fmov    x13, d0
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
    and     x14, x14, #3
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
    mov     x3, #1024
    sub     x3, x3, x10
    b       Lph_to_fp
Lph_f0_zero:
    cbz     x5, Lph_zero
    clz     x10, x5
    lsl     x6, x5, x10
    mov     x3, #962
    sub     x3, x3, x10
Lph_to_fp:
    lsr     x4, x6, #11
    and     x4, x4, #0x000fffffffffffff
    orr     x4, x4, x3, lsl #52
    fmov    d0, x4
    cbz     x17, Lph_mul_pi2
    fneg    d0, d0
    b       Lph_mul_pi2
Lph_zero:
    fmov    d0, xzr
Lph_mul_pi2:
    ldr     d1, [x9, #256]              // PI2_D
    fmul    d0, d0, d1

// Evaluate cos/sin(d0) in double (accurate to ~1e-13 >> float32 precision).
Lsc_eval_d:
    fmul    d1, d0, d0                  // r2
    add     x10, x9, #272
    tbnz    x14, #0, Lsc_sin_d
    ldp     d2, d3, [x10, #48]          // dc12, dc10
    fmadd   d2, d2, d1, d3
    ldp     d3, d4, [x10, #64]          // dc8, dc6
    fmadd   d2, d2, d1, d3
    fmadd   d2, d2, d1, d4
    ldr     d3, [x10, #80]              // dc4
    fmadd   d2, d2, d1, d3
    fmov    d3, #-0.5
    fmadd   d2, d2, d1, d3
    fmov    d3, #1.0
    fmadd   d0, d2, d1, d3
    b       Lsc_qsign
Lsc_sin_d:
    ldp     d2, d3, [x10, #0]           // ds11, ds9
    fmadd   d2, d2, d1, d3
    ldp     d3, d4, [x10, #16]          // ds7, ds5
    fmadd   d2, d2, d1, d3
    fmadd   d2, d2, d1, d4
    ldr     d3, [x10, #32]              // ds3
    fmadd   d2, d2, d1, d3
    fmul    d1, d1, d0                  // r3
    fmadd   d0, d2, d1, d0
Lsc_qsign:
    add     x14, x14, #1
    tst     x14, #2
    b.eq    Lsc_cvt
    fneg    d0, d0
Lsc_cvt:
    fcvt    s0, d0
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000   //   0: SIGN_BIT
    .long 0x46800000, 0x46800000, 0x46800000, 0x46800000   //  16: FAST_LIM (16384.0f)
    .long 0x3f22f983, 0x3f22f983, 0x3f22f983, 0x3f22f983   //  32: INV_PI2
    .long 0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000   //  48: MAGIC (1.5*2^23)
    .long 0x3fc90000, 0x3fc90000, 0x3fc90000, 0x3fc90000   //  64: PI2_1
    .long 0x39fd8000, 0x39fd8000, 0x39fd8000, 0x39fd8000   //  80: PI2_2
    .long 0x34a88000, 0x34a88000, 0x34a88000, 0x34a88000   //  96: PI2_3
    .long 0x2e85a309, 0x2e85a309, 0x2e85a309, 0x2e85a309   // 112: PI2_4
    .long 0xbe2aaaab, 0xbe2aaaab, 0xbe2aaaab, 0xbe2aaaab   // 128: s3
    .long 0x3c088884, 0x3c088884, 0x3c088884, 0x3c088884   // 144: s5
    .long 0xb95007d7, 0xb95007d7, 0xb95007d7, 0xb95007d7   // 160: s7
    .long 0x36366dc8, 0x36366dc8, 0x36366dc8, 0x36366dc8   // 176: s9
    .long 0x3d2aaaab, 0x3d2aaaab, 0x3d2aaaab, 0x3d2aaaab   // 192: c4
    .long 0xbab60b5c, 0xbab60b5c, 0xbab60b5c, 0xbab60b5c   // 208: c6
    .long 0x37d00890, 0x37d00890, 0x37d00890, 0x37d00890   // 224: c8
    .long 0xb4921563, 0xb4921563, 0xb4921563, 0xb4921563   // 240: c10
    .quad 0x3ff921fb54442d18                               // 256: PI2_D
    .quad 0                                                // pad to 272
    // 272: double sin/cos Taylor coeffs for scalar Payne-Hanek path
    .quad 0xbe5ae64567f544e4                               // +0:  ds11
    .quad 0x3ec71de3a556c734                               // +8:  ds9
    .quad 0xbf2a01a01a01a01a                               // +16: ds7
    .quad 0x3f81111111111111                               // +24: ds5
    .quad 0xbfc5555555555555                               // +32: ds3
    .quad 0                                                // pad
    .quad 0x3e21eed8eff8d898                               // +48: dc12
    .quad 0xbe927e4fb7789f5c                               // +56: dc10
    .quad 0x3efa01a01a01a01a                               // +64: dc8
    .quad 0xbf56c16c16c16c17                               // +72: dc6
    .quad 0x3fa5555555555555                               // +80: dc4
    .quad 0                                                // pad to 368
    .long 0x4d800000, 0x4d800000, 0x4d800000, 0x4d800000   // 368: MED_LIM (2^28)
    .long 0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000   // 384: INF_BITS
    .long 1, 2, 4, 8                                       // 400: BITW0
    .long 16, 32, 64, 128                                  // 416: BITW1
    .long 0x007fffff, 0x007fffff, 0x007fffff, 0x007fffff   // 432: SUB_SPAN
    .quad 0x3fe45f306dc9c883                               // 448: INV_PI2_D
    .quad 0x3ff921fb60000000                               // 456: P1 (24 sig bits)
    .quad 0xbe6777a5c0000000                               // 464: P2 (24 sig bits)
    .quad 0xbcdee59d9cceba40                               // 472: P3 (53 sig bits)
    .quad 0x8000000000000000                               // 480: SIGN_D
    .long 0x00800000, 0                                    // 488: FLT_MIN
    .long 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000   // 496: QNAN

.p2align 3
Ltwo_over_pi:
    .quad 0x0000000000000000
    .quad 0xa2f9836e4e441529, 0xfc2757d1f534ddc0, 0xdb6295993c439041
    .quad 0xfe5163abdebbc561, 0xb7246e3a424dd2e0, 0x06492eea09d1921c
