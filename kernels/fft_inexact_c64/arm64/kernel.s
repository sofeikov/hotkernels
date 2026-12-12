// fft_inexact_c64 — ARM64 NEON clean-room single-precision FFT leaf kernel
//
// Prototype:
//   size_t fft_inexact_c64(
//       const float _Complex *x,       // x0: read-only input, n complex64
//       const float _Complex *tw,      // x1: read-only stage-packed twiddles, n complex64
//       float _Complex *out,           // x2: output buffer, n complex64
//       float _Complex *scratch,       // x3: working buffer, n complex64
//       size_t n,                      // x4: power-of-two length >= 1
//       int64_t direction,             // x5: < 0 forward FFT, > 0 inverse FFT
//       float scale                    // s0: real output scale factor
//   );
//
// Algorithm:
//   Out-of-place auto-sorting Stockham radix-4 FFT with trailing radix-2 stage
//   when log2(n) is odd. Processes 4 complex64 elements per NEON `ld2.4s`/`st2.4s`
//   iteration (and 2 elements per arm for n = 8 Stage 0).
//   Stage 0 checks raw IEEE-754 float32 exponent bits via integer NEON
//   (`and` + `umax.4s`) without touching FP flags; any component with biased
//   exponent >= 0xE0 (|v| >= 2^97, inf, or any NaN) returns HK_KERNEL_DECLINED (-1).
//
// Callee-saved registers used: x19..x28 (saved/restored in 80-byte frame).
// No v8..v15 registers touched. No external calls, no writable data.

.section __TEXT,__const
.p2align 4
Lconst_abs_f32:
    .long 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
Lconst_sign32:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000

.section __TEXT,__text,regular,pure_instructions
.globl _fft_inexact_c64
.p2align 2

_fft_inexact_c64:
    cmp     x4, #4
    b.hi    Llarge_entry
    cmp     x4, #1
    b.eq    Ln1
    cmp     x4, #2
    b.eq    Ln2
    b       Ln4

// ---- n == 1 ---------------------------------------------------------------
Ln1:
    ldr     w8, [x0]
    ldr     w9, [x0, #4]
    mov     w12, #0x70000000
    and     w10, w8, #0x7FFFFFFF
    cmp     w10, w12
    b.hs    Ldecline_nosave
    and     w11, w9, #0x7FFFFFFF
    cmp     w11, w12
    b.hs    Ldecline_nosave
    fmov    s1, w8
    fmov    s2, w9
    fmul    s1, s1, s0
    fmul    s2, s2, s0
    str     s1, [x2]
    str     s2, [x2, #4]
    mov     x0, #0
    ret

// ---- n == 2 ---------------------------------------------------------------
Ln2:
    ldr     q1, [x0]                    // 2 complex64 = 16 bytes
    adrp    x8, Lconst_abs_f32@PAGE
    ldr     q3, [x8, Lconst_abs_f32@PAGEOFF]
    and     v4.16b, v1.16b, v3.16b
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline_nosave
    dup     v0.2s, v0.s[0]
    ldr     d2, [x0, #8]
    fadd    v3.2s, v1.2s, v2.2s
    fsub    v4.2s, v1.2s, v2.2s
    fmul    v3.2s, v3.2s, v0.2s
    fmul    v4.2s, v4.2s, v0.2s
    str     d3, [x2]
    str     d4, [x2, #8]
    mov     x0, #0
    ret

// ---- n == 4 ---------------------------------------------------------------
Ln4:
    adrp    x8, Lconst_abs_f32@PAGE
    ldr     q3, [x8, Lconst_abs_f32@PAGEOFF]
    ldp     q16, q17, [x0]              // 4 complex64 = 32 bytes
    and     v4.16b, v16.16b, v3.16b
    and     v5.16b, v17.16b, v3.16b
    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline_nosave

    // Deinterleave: v20 = [a_r, b_r, c_r, d_r], v21 = [a_i, b_i, c_i, d_i]
    uzp1    v20.4s, v16.4s, v17.4s
    uzp2    v21.4s, v16.4s, v17.4s
    cmp     x5, #0
    b.le    Ln4_fwd
    fneg    v21.4s, v21.4s
Ln4_fwd:
    mov     s16, v20.s[0]               // a_r
    mov     s17, v21.s[0]               // a_i
    mov     s18, v20.s[1]               // b_r
    mov     s19, v21.s[1]               // b_i
    mov     s22, v20.s[2]               // c_r
    mov     s23, v21.s[2]               // c_i
    mov     s24, v20.s[3]               // d_r
    mov     s25, v21.s[3]               // d_i

    fadd    s26, s16, s22               // t0_r
    fadd    s27, s17, s23               // t0_i
    fsub    s28, s16, s22               // t1_r
    fsub    s29, s17, s23               // t1_i
    fadd    s30, s18, s24               // t2_r
    fadd    s31, s19, s25               // t2_i
    fsub    s16, s18, s24               // t3_r
    fsub    s17, s19, s25               // t3_i

    fadd    s18, s26, s30               // y0_r
    fadd    s19, s27, s31               // y0_i
    fsub    s20, s26, s30               // y2_r
    fsub    s21, s27, s31               // y2_i
    fadd    s22, s28, s17               // y1_r
    fsub    s23, s29, s16               // y1_i
    fsub    s24, s28, s17               // y3_r
    fadd    s25, s29, s16               // y3_i

    fmov    s1, s0
    cmp     x5, #0
    b.le    Ln4_store
    fneg    s1, s0
Ln4_store:
    fmul    s18, s18, s0
    fmul    s19, s19, s1
    fmul    s22, s22, s0
    fmul    s23, s23, s1
    fmul    s20, s20, s0
    fmul    s21, s21, s1
    fmul    s24, s24, s0
    fmul    s25, s25, s1
    stp     s18, s19, [x2]
    stp     s22, s23, [x2, #8]
    stp     s20, s21, [x2, #16]
    stp     s24, s25, [x2, #24]
    mov     x0, #0
    ret

Ldecline_nosave:
    mov     x0, #-1
    ret

// ---- n >= 8 ---------------------------------------------------------------
Llarge_entry:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    mov     x19, x0                     // x
    mov     x20, x1                     // twp
    mov     x21, x2                     // out
    mov     x22, x3                     // scratch
    mov     x23, x4                     // n
    cmp     x5, #0
    cset    x24, gt                     // inv

    // v0 = [scale, ...], v1 = [inv ? -scale : scale, ...]
    dup     v0.4s, v0.s[0]
    mov     v1.16b, v0.16b
    cbz     x24, Lscale_ready
    fneg    v1.4s, v1.4s
Lscale_ready:

    clz     x8, x23
    mov     x9, #63
    sub     x9, x9, x8                  // p = log2(n)
    add     x9, x9, #1
    lsr     x9, x9, #1                  // stages = (p + 1) >> 1
    tst     x9, #1
    csel    x25, x21, x22, ne           // dst
    csel    x26, x22, x21, ne           // other

    adrp    x8, Lconst_abs_f32@PAGE
    ldr     q3, [x8, Lconst_abs_f32@PAGEOFF]
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v2.16b, #0
    cbz     x24, Lstage0_conj_ready
    adrp    x8, Lconst_sign32@PAGE
    ldr     q2, [x8, Lconst_sign32@PAGEOFF]
Lstage0_conj_ready:

    cmp     x23, #8
    b.eq    Ln8_stage0

    // ---- Stage 0 for n >= 16 (q0 = n / 4 >= 4, 4 butterflies per iter) ----
    lsr     x12, x23, #2                // q0 = n / 4
    lsl     x13, x12, #3                // q0_bytes = q0 * 8
    mov     x8, x19
    add     x9, x8, x13
    add     x10, x9, x13
    add     x11, x10, x13
    mov     x14, x25
    lsr     x15, x12, #2                // q0 / 4 >= 1

.p2align 4
Lstage0_loop:
    ld2     {v16.4s, v17.4s}, [x8], #32
    ld2     {v18.4s, v19.4s}, [x9], #32
    ld2     {v20.4s, v21.4s}, [x10], #32
    ld2     {v22.4s, v23.4s}, [x11], #32

    and     v24.16b, v16.16b, v3.16b
    and     v25.16b, v17.16b, v3.16b
    and     v26.16b, v18.16b, v3.16b
    and     v27.16b, v19.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v5.4s, v5.4s, v25.4s
    umax    v4.4s, v4.4s, v26.4s
    umax    v5.4s, v5.4s, v27.4s

    and     v24.16b, v20.16b, v3.16b
    and     v25.16b, v21.16b, v3.16b
    and     v26.16b, v22.16b, v3.16b
    and     v27.16b, v23.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v5.4s, v5.4s, v25.4s
    umax    v4.4s, v4.4s, v26.4s
    umax    v5.4s, v5.4s, v27.4s

    eor     v17.16b, v17.16b, v2.16b
    eor     v19.16b, v19.16b, v2.16b
    eor     v21.16b, v21.16b, v2.16b
    eor     v23.16b, v23.16b, v2.16b

    fadd    v24.4s, v16.4s, v20.4s      // t0_r
    fadd    v25.4s, v17.4s, v21.4s      // t0_i
    fsub    v26.4s, v16.4s, v20.4s      // t1_r
    fsub    v27.4s, v17.4s, v21.4s      // t1_i
    fadd    v28.4s, v18.4s, v22.4s      // t2_r
    fadd    v29.4s, v19.4s, v23.4s      // t2_i
    fsub    v30.4s, v18.4s, v22.4s      // t3_r
    fsub    v31.4s, v19.4s, v23.4s      // t3_i

    fadd    v16.4s, v24.4s, v28.4s      // y0_r
    fadd    v17.4s, v25.4s, v29.4s      // y0_i
    fsub    v18.4s, v24.4s, v28.4s      // y2_r
    fsub    v19.4s, v25.4s, v29.4s      // y2_i
    fadd    v20.4s, v26.4s, v31.4s      // y1_r
    fsub    v21.4s, v27.4s, v30.4s      // y1_i
    fsub    v22.4s, v26.4s, v31.4s      // y3_r
    fadd    v23.4s, v27.4s, v30.4s      // y3_i

    // 4x4 transpose real and imag, then st2 {r, i}.4s x 4 (128 bytes).
    trn1    v24.4s, v16.4s, v20.4s      // [y0_r0, y1_r0, y0_r2, y1_r2]
    trn2    v25.4s, v16.4s, v20.4s      // [y0_r1, y1_r1, y0_r3, y1_r3]
    trn1    v26.4s, v18.4s, v22.4s      // [y2_r0, y3_r0, y2_r2, y3_r2]
    trn2    v27.4s, v18.4s, v22.4s      // [y2_r1, y3_r1, y2_r3, y3_r3]

    trn1    v28.4s, v17.4s, v21.4s      // [y0_i0, y1_i0, y0_i2, y1_i2]
    trn2    v29.4s, v17.4s, v21.4s      // [y0_i1, y1_i1, y0_i3, y1_i3]
    trn1    v30.4s, v19.4s, v23.4s      // [y2_i0, y3_i0, y2_i2, y3_i2]
    trn2    v31.4s, v19.4s, v23.4s      // [y2_i1, y3_i1, y2_i3, y3_i3]

    trn1    v16.2d, v24.2d, v26.2d      // out0_r
    trn1    v17.2d, v28.2d, v30.2d      // out0_i
    st2     {v16.4s, v17.4s}, [x14], #32

    trn1    v18.2d, v25.2d, v27.2d      // out1_r
    trn1    v19.2d, v29.2d, v31.2d      // out1_i
    st2     {v18.4s, v19.4s}, [x14], #32

    trn2    v20.2d, v24.2d, v26.2d      // out2_r
    trn2    v21.2d, v28.2d, v30.2d      // out2_i
    st2     {v20.4s, v21.4s}, [x14], #32

    trn2    v22.2d, v25.2d, v27.2d      // out3_r
    trn2    v23.2d, v29.2d, v31.2d      // out3_i
    st2     {v22.4s, v23.4s}, [x14], #32

    subs    x15, x15, #1
    b.ne    Lstage0_loop
    b       Lstage0_exp_check

// ---- Stage 0 for n == 8 (q0 = 2, 2 butterflies) --------------------------
Ln8_stage0:
    ld2     {v16.2s, v17.2s}, [x19]
    add     x8, x19, #16
    ld2     {v18.2s, v19.2s}, [x8]
    add     x8, x8, #16
    ld2     {v20.2s, v21.2s}, [x8]
    add     x8, x8, #16
    ld2     {v22.2s, v23.2s}, [x8]

    and     v24.16b, v16.16b, v3.16b
    and     v25.16b, v17.16b, v3.16b
    and     v26.16b, v18.16b, v3.16b
    and     v27.16b, v19.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v5.4s, v5.4s, v25.4s
    umax    v4.4s, v4.4s, v26.4s
    umax    v5.4s, v5.4s, v27.4s

    and     v24.16b, v20.16b, v3.16b
    and     v25.16b, v21.16b, v3.16b
    and     v26.16b, v22.16b, v3.16b
    and     v27.16b, v23.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v5.4s, v5.4s, v25.4s
    umax    v4.4s, v4.4s, v26.4s
    umax    v5.4s, v5.4s, v27.4s

    eor     v17.8b, v17.8b, v2.8b
    eor     v19.8b, v19.8b, v2.8b
    eor     v21.8b, v21.8b, v2.8b
    eor     v23.8b, v23.8b, v2.8b

    fadd    v24.2s, v16.2s, v20.2s
    fadd    v25.2s, v17.2s, v21.2s
    fsub    v26.2s, v16.2s, v20.2s
    fsub    v27.2s, v17.2s, v21.2s
    fadd    v28.2s, v18.2s, v22.2s
    fadd    v29.2s, v19.2s, v23.2s
    fsub    v30.2s, v18.2s, v22.2s
    fsub    v31.2s, v19.2s, v23.2s

    fadd    v16.2s, v24.2s, v28.2s      // y0_r
    fadd    v17.2s, v25.2s, v29.2s      // y0_i
    fsub    v18.2s, v24.2s, v28.2s      // y2_r
    fsub    v19.2s, v25.2s, v29.2s      // y2_i
    fadd    v20.2s, v26.2s, v31.2s      // y1_r
    fsub    v21.2s, v27.2s, v30.2s      // y1_i
    fsub    v22.2s, v26.2s, v31.2s      // y3_r
    fadd    v23.2s, v27.2s, v30.2s      // y3_i

    trn1    v24.2s, v16.2s, v20.2s
    trn1    v25.2s, v17.2s, v21.2s
    trn1    v26.2s, v18.2s, v22.2s
    trn1    v27.2s, v19.2s, v23.2s
    mov     x14, x25
    ins     v24.d[1], v26.d[0]          // [y0_r0, y1_r0, y2_r0, y3_r0]
    ins     v25.d[1], v27.d[0]          // [y0_i0, y1_i0, y2_i0, y3_i0]
    st2     {v24.4s, v25.4s}, [x14], #32

    trn2    v24.2s, v16.2s, v20.2s
    trn2    v25.2s, v17.2s, v21.2s
    trn2    v26.2s, v18.2s, v22.2s
    trn2    v27.2s, v19.2s, v23.2s
    ins     v24.d[1], v26.d[0]          // [y0_r1, y1_r1, y2_r1, y3_r1]
    ins     v25.d[1], v27.d[0]          // [y0_i1, y1_i1, y2_i1, y3_i1]
    st2     {v24.4s, v25.4s}, [x14]

Lstage0_exp_check:
    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline

    mov     x8, x26
    mov     x26, x25
    mov     x25, x8

    mov     x27, #4                     // m = 4

Lradix4_stage_check:
    lsl     x8, x27, #2
    cmp     x8, x23
    b.hi    Lcheck_radix2
    b.eq    Lradix4_final_stage

    // ---- Intermediate radix-4 stage (m >= 4, 4 butterflies per j) ---------
    lsl     x16, x23, #1                // quarter_bytes = (n / 4) * 8 = n * 2
    lsl     x17, x27, #3                // m_bytes = m * 8
    mov     x8, x26
    add     x28, x26, x16
    mov     x12, x25

Lradix4_mid_k:
    add     x9, x8, x16
    add     x10, x9, x16
    add     x11, x10, x16
    add     x13, x12, x17
    add     x14, x13, x17
    add     x15, x14, x17
    mov     x0, x20
    add     x1, x0, x17
    add     x2, x1, x17
    lsr     x3, x27, #2                 // j_cnt = m / 4 >= 1

.p2align 4
Lradix4_mid_j:
    ld2     {v16.4s, v17.4s}, [x8], #32
    ld2     {v18.4s, v19.4s}, [x9], #32
    ld2     {v20.4s, v21.4s}, [x10], #32
    ld2     {v22.4s, v23.4s}, [x11], #32

    ld2     {v24.4s, v25.4s}, [x0], #32
    fmul    v26.4s, v18.4s, v24.4s
    fmul    v27.4s, v18.4s, v25.4s
    fmls    v26.4s, v19.4s, v25.4s
    fmla    v27.4s, v19.4s, v24.4s

    ld2     {v24.4s, v25.4s}, [x1], #32
    fmul    v28.4s, v20.4s, v24.4s
    fmul    v29.4s, v20.4s, v25.4s
    fmls    v28.4s, v21.4s, v25.4s
    fmla    v29.4s, v21.4s, v24.4s

    ld2     {v24.4s, v25.4s}, [x2], #32
    fmul    v30.4s, v22.4s, v24.4s
    fmul    v31.4s, v22.4s, v25.4s
    fmls    v30.4s, v23.4s, v25.4s
    fmla    v31.4s, v23.4s, v24.4s

    fadd    v18.4s, v16.4s, v28.4s
    fadd    v19.4s, v17.4s, v29.4s
    fsub    v20.4s, v16.4s, v28.4s
    fsub    v21.4s, v17.4s, v29.4s
    fadd    v22.4s, v26.4s, v30.4s
    fadd    v23.4s, v27.4s, v31.4s
    fsub    v24.4s, v26.4s, v30.4s
    fsub    v25.4s, v27.4s, v31.4s

    fadd    v16.4s, v18.4s, v22.4s
    fadd    v17.4s, v19.4s, v23.4s
    st2     {v16.4s, v17.4s}, [x12], #32

    fsub    v18.4s, v18.4s, v22.4s
    fsub    v19.4s, v19.4s, v23.4s
    st2     {v18.4s, v19.4s}, [x14], #32

    fadd    v26.4s, v20.4s, v25.4s
    fsub    v27.4s, v21.4s, v24.4s
    st2     {v26.4s, v27.4s}, [x13], #32

    fsub    v20.4s, v20.4s, v25.4s
    fadd    v21.4s, v21.4s, v24.4s
    st2     {v20.4s, v21.4s}, [x15], #32

    subs    x3, x3, #1
    b.ne    Lradix4_mid_j

    mov     x12, x15
    cmp     x8, x28
    b.lo    Lradix4_mid_k

    add     x20, x20, x17
    add     x20, x20, x17, lsl #1
    lsl     x27, x27, #2
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8
    b       Lradix4_stage_check

// ---- Final radix-4 stage (4 * m == n, q == 1) ---------------------------
Lradix4_final_stage:
    lsl     x17, x27, #3
    mov     x8, x26
    add     x9, x8, x17
    add     x10, x9, x17
    add     x11, x10, x17
    mov     x12, x25
    add     x13, x12, x17
    add     x14, x13, x17
    add     x15, x14, x17
    mov     x0, x20
    add     x1, x0, x17
    add     x2, x1, x17
    lsr     x3, x27, #2                 // m / 4 >= 1

.p2align 4
Lradix4_final_j:
    ld2     {v16.4s, v17.4s}, [x8], #32
    ld2     {v18.4s, v19.4s}, [x9], #32
    ld2     {v20.4s, v21.4s}, [x10], #32
    ld2     {v22.4s, v23.4s}, [x11], #32

    ld2     {v24.4s, v25.4s}, [x0], #32
    fmul    v26.4s, v18.4s, v24.4s
    fmul    v27.4s, v18.4s, v25.4s
    fmls    v26.4s, v19.4s, v25.4s
    fmla    v27.4s, v19.4s, v24.4s

    ld2     {v24.4s, v25.4s}, [x1], #32
    fmul    v28.4s, v20.4s, v24.4s
    fmul    v29.4s, v20.4s, v25.4s
    fmls    v28.4s, v21.4s, v25.4s
    fmla    v29.4s, v21.4s, v24.4s

    ld2     {v24.4s, v25.4s}, [x2], #32
    fmul    v30.4s, v22.4s, v24.4s
    fmul    v31.4s, v22.4s, v25.4s
    fmls    v30.4s, v23.4s, v25.4s
    fmla    v31.4s, v23.4s, v24.4s

    fadd    v18.4s, v16.4s, v28.4s
    fadd    v19.4s, v17.4s, v29.4s
    fsub    v20.4s, v16.4s, v28.4s
    fsub    v21.4s, v17.4s, v29.4s
    fadd    v22.4s, v26.4s, v30.4s
    fadd    v23.4s, v27.4s, v31.4s
    fsub    v24.4s, v26.4s, v30.4s
    fsub    v25.4s, v27.4s, v31.4s

    fadd    v16.4s, v18.4s, v22.4s
    fadd    v17.4s, v19.4s, v23.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v1.4s
    st2     {v16.4s, v17.4s}, [x12], #32

    fsub    v18.4s, v18.4s, v22.4s
    fsub    v19.4s, v19.4s, v23.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v1.4s
    st2     {v18.4s, v19.4s}, [x14], #32

    fadd    v26.4s, v20.4s, v25.4s
    fsub    v27.4s, v21.4s, v24.4s
    fmul    v26.4s, v26.4s, v0.4s
    fmul    v27.4s, v27.4s, v1.4s
    st2     {v26.4s, v27.4s}, [x13], #32

    fsub    v20.4s, v20.4s, v25.4s
    fadd    v21.4s, v21.4s, v24.4s
    fmul    v20.4s, v20.4s, v0.4s
    fmul    v21.4s, v21.4s, v1.4s
    st2     {v20.4s, v21.4s}, [x15], #32

    subs    x3, x3, #1
    b.ne    Lradix4_final_j
    b       Ldone

// ---- Optional trailing radix-2 stage (m == n / 2 >= 4) --------------------
Lcheck_radix2:
    cmp     x27, x23
    b.hs    Ldone

    lsl     x17, x27, #3
    mov     x8, x26
    add     x9, x8, x17
    mov     x12, x25
    add     x13, x12, x17
    mov     x0, x20
    lsr     x3, x27, #2                 // m / 4 >= 1

.p2align 4
Lradix2_j:
    ld2     {v16.4s, v17.4s}, [x8], #32
    ld2     {v18.4s, v19.4s}, [x9], #32
    ld2     {v24.4s, v25.4s}, [x0], #32

    fmul    v26.4s, v18.4s, v24.4s
    fmul    v27.4s, v18.4s, v25.4s
    fmls    v26.4s, v19.4s, v25.4s
    fmla    v27.4s, v19.4s, v24.4s

    fadd    v20.4s, v16.4s, v26.4s
    fadd    v21.4s, v17.4s, v27.4s
    fsub    v22.4s, v16.4s, v26.4s
    fsub    v23.4s, v17.4s, v27.4s

    fmul    v20.4s, v20.4s, v0.4s
    fmul    v21.4s, v21.4s, v1.4s
    fmul    v22.4s, v22.4s, v0.4s
    fmul    v23.4s, v23.4s, v1.4s

    st2     {v20.4s, v21.4s}, [x12], #32
    st2     {v22.4s, v23.4s}, [x13], #32

    subs    x3, x3, #1
    b.ne    Lradix2_j

Ldone:
    mov     x0, #0
    b       Lepilogue

Ldecline:
    mov     x0, #-1

Lepilogue:
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret
