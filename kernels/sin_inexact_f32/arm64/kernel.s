// void sin_inexact_f32(const float *x, float *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = sin(x[i]) within 1 ULP of exact
// (<= 2 ULP vs NumPy).
//
// Clean-room IEEE-754 single-precision sine with no dependency on any C
// library. Identical structure to cos_inexact_f32:
//   - Fast path (0 <= |x| < 16384.0f): 4-term exact Cody-Waite reduction
//     modulo pi/2 (10+10+10+24 bits) with one Knuth TwoSum and FastTwoSum,
//     branchless unified degree-4-in-r^2 polynomial selecting sine (q even) or
//     cosine (q odd), and neg_mask = ((q & 2) << 30) ^ sign(x) so sin(-0) = -0.
//   - Slow path: exact 192-bit Payne-Hanek in float64 for |x| >= 16384.0f.
//     Subnormals stay on the fast path so r*r raises FE_UNDERFLOW while
//     returning x, matching NumPy on both ARM64 and x86-64.

.text
.globl _sin_inexact_f32
.p2align 2
_sin_inexact_f32:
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

// ---------------------------------------------------------------------------
// Main loop: 8 elements (two 4-lane NEON vectors) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lvec8:
    cmp     x2, #8
    b.lo    Lvec4

    ldp     q0, q1, [x0]                // xA, xB

    and     v2.16b, v0.16b, v8.16b      // signA
    and     v3.16b, v1.16b, v8.16b      // signB
    bic     v0.16b, v0.16b, v8.16b      // axA = |xA|
    bic     v1.16b, v1.16b, v8.16b      // axB = |xB|
    cmhs    v4.4s, v0.4s, v9.4s
    cmhs    v5.4s, v1.4s, v9.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lvec8_patch

    // k_magic = fma(ax, INV_PI2, MAGIC); k = k_magic - MAGIC.
    mov     v4.16b, v11.16b
    mov     v5.16b, v11.16b
    fmla    v4.4s, v0.4s, v10.4s        // kmA
    fmla    v5.4s, v1.4s, v10.4s        // kmB

    // pick_sin = ((q & 1) == 0) in v6, v7.
    shl     v6.4s, v4.4s, #31
    shl     v7.4s, v5.4s, #31
    sshr    v6.4s, v6.4s, #31
    sshr    v7.4s, v7.4s, #31
    mvn     v6.16b, v6.16b              // pick_sinA = (q even)
    mvn     v7.16b, v7.16b              // pick_sinB

    // neg_mask = ((q & 2) << 30) ^ sign(x) in v2, v3.
    shl     v16.4s, v4.4s, #30
    shl     v17.4s, v5.4s, #30
    and     v16.16b, v16.16b, v8.16b
    and     v17.16b, v17.16b, v8.16b
    eor     v2.16b, v2.16b, v16.16b     // neg_maskA
    eor     v3.16b, v3.16b, v17.16b     // neg_maskB

    fsub    v4.4s, v4.4s, v11.4s        // kA
    fsub    v5.4s, v5.4s, v11.4s        // kB

    // 4-term Cody-Waite + one Knuth TwoSum + FastTwoSum into (r=v16/v17, rl=v0/v1).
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
    fadd    v16.4s, v20.4s, v0.4s       // rA
    fadd    v17.4s, v21.4s, v1.4s       // rB
    fsub    v20.4s, v20.4s, v16.4s
    fsub    v21.4s, v21.4s, v17.4s
    fadd    v0.4s, v20.4s, v0.4s        // rlA
    fadd    v1.4s, v21.4s, v1.4s        // rlB

    fmul    v4.4s, v16.4s, v16.4s       // r2A
    fmul    v5.4s, v17.4s, v17.4s       // r2B
    fmul    v18.4s, v4.4s, v4.4s        // r4A
    fmul    v19.4s, v5.4s, v5.4s        // r4B
    fmul    v20.4s, v16.4s, v4.4s       // r3A
    fmul    v21.4s, v17.4s, v5.4s       // r3B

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
    fmla    v26.4s, v22.4s, v18.4s
    fmla    v27.4s, v23.4s, v19.4s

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
    cmhs    v4.4s, v2.4s, v9.4s         // ge16A (|x| >= 16384, incl inf/NaN)
    cmhs    v5.4s, v3.4s, v9.4s         // ge16B
    cmhs    v6.4s, v2.4s, v20.4s        // hugeA (|x| >= 2^28, incl inf/NaN)
    cmhs    v7.4s, v3.4s, v20.4s        // hugeB

    // If every lane >= 16384 is actually >= 2^28 (e.g. scattered NaN/Inf),
    // run the f32 fast path with huge lanes sanitized to +0.0f.
    eor     v16.16b, v4.16b, v6.16b
    eor     v17.16b, v5.16b, v7.16b
    orr     v16.16b, v16.16b, v17.16b
    umaxp   v16.4s, v16.4s, v16.4s
    fmov    x10, d16
    cbnz    x10, Lvec8_p_f64

    // --- Path A: f32 fast path (only huge/inf/NaN lanes sanitized) ---
    bic     v0.16b, v0.16b, v6.16b
    bic     v1.16b, v1.16b, v7.16b
    and     v2.16b, v0.16b, v8.16b      // signA
    and     v3.16b, v1.16b, v8.16b      // signB
    bic     v0.16b, v0.16b, v8.16b      // axA
    bic     v1.16b, v1.16b, v8.16b      // axB
    mov     v4.16b, v11.16b
    mov     v5.16b, v11.16b
    fmla    v4.4s, v0.4s, v10.4s
    fmla    v5.4s, v1.4s, v10.4s
    shl     v6.4s, v4.4s, #31
    shl     v7.4s, v5.4s, #31
    sshr    v6.4s, v6.4s, #31
    sshr    v7.4s, v7.4s, #31
    mvn     v6.16b, v6.16b
    mvn     v7.16b, v7.16b
    shl     v16.4s, v4.4s, #30
    shl     v17.4s, v5.4s, #30
    and     v16.16b, v16.16b, v8.16b
    and     v17.16b, v17.16b, v8.16b
    eor     v2.16b, v2.16b, v16.16b
    eor     v3.16b, v3.16b, v17.16b
    fsub    v4.4s, v4.4s, v11.4s
    fsub    v5.4s, v5.4s, v11.4s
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

    // Sanitize huge/inf/NaN lanes to +0.0f.
    bic     v0.16b, v0.16b, v6.16b
    bic     v1.16b, v1.16b, v7.16b

    // Save orig signs in v2, v3; strip signs from v0, v1.
    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    bic     v0.16b, v0.16b, v8.16b
    bic     v1.16b, v1.16b, v8.16b

    // Load 3-term Cody-Waite f64 constants (exact for |x| < 2^28).
    add     x10, x9, #448
    ld1r    {v24.2d}, [x10], #8         // INV_PI2_D
    ld1r    {v25.2d}, [x10], #8         // P1
    ld1r    {v26.2d}, [x10], #8         // P2
    ld1r    {v27.2d}, [x10], #8         // P3

    // Helper pass: v0 -> result in v0, then v1 -> result in v1.
    mov     x11, #2
    mov     v28.16b, v0.16b             // cur ax_f32
    mov     v29.16b, v2.16b             // cur sign_f32
Lvec8_p_f64_half:
    fcvtl   v4.2d, v28.2s               // x01
    fcvtl2  v5.2d, v28.4s               // x23
    fmul    v6.2d, v4.2d, v24.2d
    fmul    v7.2d, v5.2d, v24.2d
    frintn  v6.2d, v6.2d                // k01
    frintn  v7.2d, v7.2d                // k23
    fcvtzs  v16.2d, v6.2d               // q01
    fcvtzs  v17.2d, v7.2d               // q23
    fmls    v4.2d, v6.2d, v25.2d        // r = ((x - k*P1) - k*P2) - k*P3
    fmls    v5.2d, v7.2d, v25.2d
    fmls    v4.2d, v6.2d, v26.2d
    fmls    v5.2d, v7.2d, v26.2d
    fmls    v4.2d, v6.2d, v27.2d
    fmls    v5.2d, v7.2d, v27.2d

    // pick_sin = ((q & 1) == 0); neg_d = ((q & 2) << 62).
    shl     v6.2d, v16.2d, #63
    shl     v7.2d, v17.2d, #63
    sshr    v6.2d, v6.2d, #63
    sshr    v7.2d, v7.2d, #63
    mvn     v6.16b, v6.16b              // pick_sin01
    mvn     v7.16b, v7.16b              // pick_sin23
    shl     v16.2d, v16.2d, #62
    shl     v17.2d, v17.2d, #62
    add     x10, x9, #480
    ld1r    {v30.2d}, [x10]             // SIGN_D = 0x8000000000000000
    and     v16.16b, v16.16b, v30.16b   // neg_d01
    and     v17.16b, v17.16b, v30.16b   // neg_d23

    fmul    v18.2d, v4.2d, v4.2d        // r2_01
    fmul    v19.2d, v5.2d, v5.2d        // r2_23

    // Unified Horner: sin uses ds11..ds3, cos uses dc12..dc4.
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

    // sin = r + r2 * r * poly; cos = 1 + r2 * (-0.5 + r2 * poly)
    fmov    v22.2d, #-0.5
    fmov    v23.2d, #1.0
    mov     v30.16b, v22.16b
    fmla    v30.2d, v20.2d, v18.2d      // -0.5 + r2*poly01
    fmla    v22.2d, v21.2d, v19.2d      // -0.5 + r2*poly23
    fmla    v23.2d, v18.2d, v30.2d      // cos01
    fmov    v30.2d, #1.0
    fmla    v30.2d, v19.2d, v22.2d      // cos23
    fmul    v18.2d, v18.2d, v4.2d       // r3_01
    fmul    v19.2d, v19.2d, v5.2d       // r3_23
    fmla    v4.2d, v18.2d, v20.2d       // sin01
    fmla    v5.2d, v19.2d, v21.2d       // sin23
    bsl     v6.16b, v4.16b, v23.16b     // res01
    bsl     v7.16b, v5.16b, v30.16b     // res23
    eor     v6.16b, v6.16b, v16.16b
    eor     v7.16b, v7.16b, v17.16b
    fcvtn   v4.2s, v6.2d
    fcvtn2  v4.4s, v7.2d
    eor     v4.16b, v4.16b, v29.16b     // restore original sign(x) for sin

    subs    x11, x11, #1
    b.eq    Lvec8_p_f64_done
    mov     v0.16b, v4.16b
    mov     v28.16b, v1.16b
    mov     v29.16b, v3.16b
    b       Lvec8_p_f64_half
Lvec8_p_f64_done:
    mov     v1.16b, v4.16b

    // --- Shared special patching: NaN, ±inf, and remaining |x| >= 2^28 ---
Lvec8_p_specials:
    ldp     q2, q3, [sp]                // reload original signed xA, xB
    ldr     q20, [x9, #368]             // MED_LIM = 0x4d800000 (2^28)
    ldr     q21, [x9, #384]             // INF_BITS = 0x7f800000
    bic     v4.16b, v2.16b, v8.16b      // |xA|
    bic     v5.16b, v3.16b, v8.16b      // |xB|
    cmhs    v6.4s, v4.4s, v20.4s        // hugeA
    cmhs    v7.4s, v5.4s, v20.4s        // hugeB

    // NaNs -> masked x + x (quiets sNaN + FE_INVALID, preserves payload).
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

    // ±inf -> qNaN + deferred FE_INVALID.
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

    // Patch only remaining finite |x| >= 2^28 lanes with Payne-Hanek.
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
    and     v2.16b, v0.16b, v8.16b
    bic     v0.16b, v0.16b, v8.16b
    cmhs    v4.4s, v0.4s, v9.4s
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    mov     v4.16b, v11.16b
    fmla    v4.4s, v0.4s, v10.4s
    shl     v6.4s, v4.4s, #31
    sshr    v6.4s, v6.4s, #31
    mvn     v6.16b, v6.16b
    shl     v16.4s, v4.4s, #30
    and     v16.16b, v16.16b, v8.16b
    eor     v2.16b, v2.16b, v16.16b
    fsub    v4.4s, v4.4s, v11.4s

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
// Scalar fallback: s0 = x -> s0 = sin(x), returns via x16.
// Preserves x0..x2, x9, x11, v8..v15.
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
    fmov    s0, w13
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
    ldr     d1, [x9, #256]
    fmul    d0, d0, d1

Lsc_eval_d:
    fmul    d1, d0, d0
    add     x10, x9, #272
    tbnz    x14, #0, Lsc_cos_d
    ldp     d2, d3, [x10, #0]           // ds11, ds9
    fmadd   d2, d2, d1, d3
    ldp     d3, d4, [x10, #16]          // ds7, ds5
    fmadd   d2, d2, d1, d3
    fmadd   d2, d2, d1, d4
    ldr     d3, [x10, #32]              // ds3
    fmadd   d2, d2, d1, d3
    fmul    d1, d1, d0
    fmadd   d0, d2, d1, d0
    b       Lsc_qsign
Lsc_cos_d:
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
Lsc_qsign:
    fcvt    s0, d0
    fmov    w13, s0
    lsl     w14, w14, #30
    and     w14, w14, #0x80000000
    and     w12, w12, #0x80000000
    eor     w14, w14, w12
    eor     w13, w13, w14
    fmov    s0, w13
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
    .quad 0
    .quad 0xbe5ae64567f544e4                               // 272: ds11
    .quad 0x3ec71de3a556c734
    .quad 0xbf2a01a01a01a01a
    .quad 0x3f81111111111111
    .quad 0xbfc5555555555555
    .quad 0
    .quad 0x3e21eed8eff8d898                               // 320: dc12
    .quad 0xbe927e4fb7789f5c
    .quad 0x3efa01a01a01a01a
    .quad 0xbf56c16c16c16c17
    .quad 0x3fa5555555555555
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
