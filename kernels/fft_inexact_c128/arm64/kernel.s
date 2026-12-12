// fft_inexact_c128 — ARM64 NEON clean-room leaf kernel
//
// Prototype:
//   size_t fft_inexact_c128(
//       const double _Complex *x,      // x0: read-only input, n complex128
//       const double _Complex *tw,     // x1: read-only stage-packed twiddles, n complex128
//       double _Complex *out,          // x2: output buffer, n complex128
//       double _Complex *scratch,      // x3: working buffer, n complex128
//       size_t n,                      // x4: power-of-two length >= 1
//       int64_t direction,             // x5: < 0 forward FFT, > 0 inverse FFT
//       double scale                   // d0: real output scale factor
//   );
//
// Algorithm:
//   Out-of-place auto-sorting Stockham radix-4 FFT with an optional trailing
//   radix-2 stage when log2(n) is odd. No bit-reversal pass. Ping-pong parity
//   is chosen so the final stage always writes directly into `out`.
//   Inverse transforms (direction > 0) conjugate inputs in Stage 0 and outputs
//   in the final stage, sharing the forward twiddle table and all intermediate
//   radix-4 code.
//   Stage 0 checks raw IEEE-754 exponent bits via integer NEON (`and` + `umax`)
//   without touching FP flags; if any input component has biased exponent
//   >= 0x700 (|v| >= 2^769, inf, or any NaN), returns HK_KERNEL_DECLINED (-1).
//
// Callee-saved registers used: x19..x28 (saved/restored in 80-byte frame).
// No v8..v15 registers touched. No external calls, no writable data.

.section __TEXT,__const
.p2align 4
Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
Lconst_sign64:
    .quad 0x8000000000000000, 0x8000000000000000

.section __TEXT,__text,regular,pure_instructions
.globl _fft_inexact_c128
.p2align 2

_fft_inexact_c128:
    // Fast scalar paths for n = 1, 2, 4 before saving callee-saved registers.
    cmp     x4, #4
    b.hi    Llarge_entry
    cmp     x4, #1
    b.eq    Ln1
    cmp     x4, #2
    b.eq    Ln2
    b       Ln4

// ---- n == 1 ---------------------------------------------------------------
Ln1:
    ldr     x8, [x0]
    ldr     x9, [x0, #8]
    lsr     x10, x8, #52
    and     x10, x10, #0x7FF
    cmp     x10, #0x700
    b.hs    Ldecline_nosave
    lsr     x11, x9, #52
    and     x11, x11, #0x7FF
    cmp     x11, #0x700
    b.hs    Ldecline_nosave
    fmov    d1, x8
    fmov    d2, x9
    fmul    d1, d1, d0
    fmul    d2, d2, d0
    str     d1, [x2]
    str     d2, [x2, #8]
    mov     x0, #0
    ret

// ---- n == 2 ---------------------------------------------------------------
Ln2:
    ldp     x8, x9, [x0]
    ldp     x10, x11, [x0, #16]
    mov     x12, #0x7FF0000000000000
    mov     x13, #0x7000000000000000
    and     x14, x8, x12
    cmp     x14, x13
    b.hs    Ldecline_nosave
    and     x14, x9, x12
    cmp     x14, x13
    b.hs    Ldecline_nosave
    and     x14, x10, x12
    cmp     x14, x13
    b.hs    Ldecline_nosave
    and     x14, x11, x12
    cmp     x14, x13
    b.hs    Ldecline_nosave
    dup     v0.2d, v0.d[0]
    ldr     q1, [x0]
    ldr     q2, [x0, #16]
    fadd    v3.2d, v1.2d, v2.2d
    fsub    v4.2d, v1.2d, v2.2d
    fmul    v3.2d, v3.2d, v0.2d
    fmul    v4.2d, v4.2d, v0.2d
    stp     q3, q4, [x2]
    mov     x0, #0
    ret

// ---- n == 4 ---------------------------------------------------------------
Ln4:
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    and     v4.16b, v16.16b, v3.16b
    and     v5.16b, v17.16b, v3.16b
    and     v6.16b, v18.16b, v3.16b
    and     v7.16b, v19.16b, v3.16b
    umax    v4.4s, v4.4s, v5.4s
    umax    v6.4s, v6.4s, v7.4s
    umax    v4.4s, v4.4s, v6.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline_nosave

    // Extract scalars: a=(d16,d20), b=(d17,d21), c=(d18,d22), d=(d19,d23)
    // Using ld2 on 4 elements: x[0..1], x[2..3] -> simpler: uzp1/uzp2 on q16..q19
    uzp1    v20.2d, v16.2d, v18.2d      // [a_r, c_r]
    uzp2    v21.2d, v16.2d, v18.2d      // [a_i, c_i]
    uzp1    v22.2d, v17.2d, v19.2d      // [b_r, d_r]
    uzp2    v23.2d, v17.2d, v19.2d      // [b_i, d_i]
    // Conjugate inputs if direction > 0
    cmp     x5, #0
    b.le    Ln4_fwd
    fneg    v21.2d, v21.2d
    fneg    v23.2d, v23.2d
Ln4_fwd:
    // a_r=d20[0], c_r=d20[1], a_i=d21[0], c_i=d21[1]
    // b_r=d22[0], d_r=d22[1], b_i=d23[0], d_i=d23[1]
    mov     d16, v20.d[1]               // c_r
    mov     d17, v21.d[1]               // c_i
    mov     d18, v22.d[1]               // d_r
    mov     d19, v23.d[1]               // d_i
    // t0 = a + c, t1 = a - c
    fadd    d24, d20, d16               // t0_r
    fadd    d25, d21, d17               // t0_i
    fsub    d26, d20, d16               // t1_r
    fsub    d27, d21, d17               // t1_i
    // t2 = b + d, t3 = b - d
    fadd    d28, d22, d18               // t2_r
    fadd    d29, d23, d19               // t2_i
    fsub    d30, d22, d18               // t3_r
    fsub    d31, d23, d19               // t3_i
    // y0 = t0 + t2, y2 = t0 - t2
    fadd    d16, d24, d28               // y0_r
    fadd    d17, d25, d29               // y0_i
    fsub    d18, d24, d28               // y2_r
    fsub    d19, d25, d29               // y2_i
    // y1 = (t1_r + t3_i, t1_i - t3_r), y3 = (t1_r - t3_i, t1_i + t3_r)
    fadd    d20, d26, d31               // y1_r
    fsub    d21, d27, d30               // y1_i
    fsub    d22, d26, d31               // y3_r
    fadd    d23, d27, d30               // y3_i
    // Apply scale (and conjugate output if direction > 0)
    fmov    d1, d0                      // sr = scale
    cmp     x5, #0
    b.le    Ln4_store
    fneg    d1, d0                      // si = -scale
Ln4_store:
    fmul    d16, d16, d0
    fmul    d17, d17, d1
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    fmul    d18, d18, d0
    fmul    d19, d19, d1
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d16, d17, [x2]
    stp     d20, d21, [x2, #16]
    stp     d18, d19, [x2, #32]
    stp     d22, d23, [x2, #48]
    mov     x0, #0
    ret

Ldecline_nosave:
    mov     x0, #-1
    ret

// ---- n >= 8 (always >= 2 stages, q0 = n/4 >= 2 is even) -------------------
Llarge_entry:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    // Save arguments in callee-saved registers:
    // x19 = x, x20 = twp, x21 = out, x22 = scratch, x23 = n, x24 = inv (0 or 1)
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    cmp     x5, #0
    cset    x24, gt

    // Prepare final scaling vectors:
    // v0 = [scale, scale], v1 = [inv ? -scale : scale, ...]
    dup     v0.2d, v0.d[0]
    mov     v1.16b, v0.16b
    cbz     x24, Lscale_ready
    fneg    v1.2d, v1.2d
Lscale_ready:

    // Compute p = log2(n) = 63 - clz(n), stages = (p + 1) >> 1.
    clz     x8, x23
    mov     x9, #63
    sub     x9, x9, x8                  // p = log2(n)
    add     x9, x9, #1
    lsr     x9, x9, #1                  // stages = (p + 1) >> 1

    // Ping-pong parity: if stages is odd, Stage 0 writes to out (x21), else scratch (x22).
    // x25 = dst, x26 = src (next buffer)
    tst     x9, #1
    csel    x25, x21, x22, ne           // dst
    csel    x26, x22, x21, ne           // other

    // ---- Stage 0: radix-4, m = 1, q0 = n / 4 (always >= 2 and even) -------
    // Load exponent mask into v3, zero accumulators v4, v5.
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    movi    v5.16b, #0

    // Conjugation sign mask in v2: 0x8000000000000000 if inv != 0, else 0.
    movi    v2.16b, #0
    cbz     x24, Lstage0_mask_ready
    adrp    x8, Lconst_sign64@PAGE
    ldr     q2, [x8, Lconst_sign64@PAGEOFF]
Lstage0_mask_ready:

    lsr     x12, x23, #2                // q0 = n / 4
    lsl     x13, x12, #4                // q0_bytes = q0 * 16
    mov     x8, x19                     // pa = x
    add     x9, x8, x13                 // pb = x + q0
    add     x10, x9, x13                // pc = x + 2*q0
    add     x11, x10, x13               // pd = x + 3*q0
    mov     x14, x25                    // dst_ptr = dst
    lsr     x15, x12, #1                // loop_cnt = q0 / 2 (>= 1)

.p2align 4
Lstage0_loop:
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v20.2d, v21.2d}, [x10], #32
    ld2     {v22.2d, v23.2d}, [x11], #32

    // Check IEEE-754 exponent bits without touching FP flags.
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

    // Branchless input conjugation for inverse FFT.
    eor     v17.16b, v17.16b, v2.16b
    eor     v19.16b, v19.16b, v2.16b
    eor     v21.16b, v21.16b, v2.16b
    eor     v23.16b, v23.16b, v2.16b

    // Radix-4 butterfly (w = 1):
    // t0 = a + c, t1 = a - c, t2 = b + d, t3 = b - d
    fadd    v24.2d, v16.2d, v20.2d      // t0_r
    fadd    v25.2d, v17.2d, v21.2d      // t0_i
    fsub    v26.2d, v16.2d, v20.2d      // t1_r
    fsub    v27.2d, v17.2d, v21.2d      // t1_i
    fadd    v28.2d, v18.2d, v22.2d      // t2_r
    fadd    v29.2d, v19.2d, v23.2d      // t2_i
    fsub    v30.2d, v18.2d, v22.2d      // t3_r
    fsub    v31.2d, v19.2d, v23.2d      // t3_i

    fadd    v16.2d, v24.2d, v28.2d      // y0_r
    fadd    v17.2d, v25.2d, v29.2d      // y0_i
    fsub    v18.2d, v24.2d, v28.2d      // y2_r
    fsub    v19.2d, v25.2d, v29.2d      // y2_i
    fadd    v20.2d, v26.2d, v31.2d      // y1_r = t1_r + t3_i
    fsub    v21.2d, v27.2d, v30.2d      // y1_i = t1_i - t3_r
    fsub    v22.2d, v26.2d, v31.2d      // y3_r = t1_r - t3_i
    fadd    v23.2d, v27.2d, v30.2d      // y3_i = t1_i + t3_r

    // Transpose 2 butterflies and store 8 contiguous complex128 (128 bytes).
    trn1    v24.2d, v16.2d, v20.2d      // [y0_r[0], y1_r[0]]
    trn1    v25.2d, v17.2d, v21.2d      // [y0_i[0], y1_i[0]]
    st2     {v24.2d, v25.2d}, [x14], #32
    trn1    v26.2d, v18.2d, v22.2d      // [y2_r[0], y3_r[0]]
    trn1    v27.2d, v19.2d, v23.2d      // [y2_i[0], y3_i[0]]
    st2     {v26.2d, v27.2d}, [x14], #32

    trn2    v24.2d, v16.2d, v20.2d      // [y0_r[1], y1_r[1]]
    trn2    v25.2d, v17.2d, v21.2d      // [y0_i[1], y1_i[1]]
    st2     {v24.2d, v25.2d}, [x14], #32
    trn2    v26.2d, v18.2d, v22.2d      // [y2_r[1], y3_r[1]]
    trn2    v27.2d, v19.2d, v23.2d      // [y2_i[1], y3_i[1]]
    st2     {v26.2d, v27.2d}, [x14], #32

    subs    x15, x15, #1
    b.ne    Lstage0_loop

    // Check accumulated max exponent from Stage 0.
    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline

    // Swap src (x26) and dst (x25): now x26 = Stage 0 output, x25 = next dst.
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8

    // Specialized unrolled m = 4 stage when n >= 32 (4 * 4 < n):
    // keeps w1_lo, w2_lo, w3_lo, w1_hi resident in v2..v7 and v0..v1,
    // eliminates the inner j loop, and steps all 4 read/write pointers directly.
    cmp     x23, #16
    b.ls    Lradix4_m4_default

    fmov    x19, d0                     // save scalar scale (v0,v1 overwritten below)
    lsl     x16, x23, #2                // quarter_bytes = (n / 4) * 16 = n * 4
    mov     x8, x26                     // pa
    add     x9, x8, x16                 // pb
    add     x10, x9, x16                // pc
    add     x11, x10, x16               // pd

    mov     x12, x25                    // d0
    add     x13, x12, #64               // d1
    add     x14, x13, #64               // d2
    add     x15, x14, #64               // d3

    // Load all j=0,1 twiddles and j=2,3 w1 once; j=2,3 w2,w3 stay warm in L1D.
    add     x0, x20, #64                // twp + 64 (w2_lo)
    add     x1, x20, #128               // twp + 128 (w3_lo)
    ld2     {v2.2d, v3.2d}, [x20]       // w1_lo
    ld2     {v4.2d, v5.2d}, [x0]        // w2_lo
    ld2     {v6.2d, v7.2d}, [x1]        // w3_lo
    add     x0, x20, #32                // twp + 32 (w1_hi)
    ld2     {v0.2d, v1.2d}, [x0]        // w1_hi
    add     x1, x20, #96                // twp + 96 (w2_hi)
    add     x2, x20, #160               // twp + 160 (w3_hi)

    mov     x17, #224                   // dst stride across k after j=2,3 store (256 - 32)
    lsr     x3, x23, #4                 // k_cnt = n / 16 (>= 2)

.p2align 4
Lradix4_m4_k:
    // j = 0, 1 using resident w1_lo (v2,v3), w2_lo (v4,v5), w3_lo (v6,v7)
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v20.2d, v21.2d}, [x10], #32
    ld2     {v22.2d, v23.2d}, [x11], #32

    fmul    v26.2d, v18.2d, v2.2d
    fmul    v27.2d, v18.2d, v3.2d
    fmul    v28.2d, v20.2d, v4.2d
    fmul    v29.2d, v20.2d, v5.2d
    fmul    v30.2d, v22.2d, v6.2d
    fmul    v31.2d, v22.2d, v7.2d
    fmls    v26.2d, v19.2d, v3.2d
    fmla    v27.2d, v19.2d, v2.2d
    fmls    v28.2d, v21.2d, v5.2d
    fmla    v29.2d, v21.2d, v4.2d
    fmls    v30.2d, v23.2d, v7.2d
    fmla    v31.2d, v23.2d, v6.2d

    fadd    v18.2d, v16.2d, v28.2d
    fadd    v19.2d, v17.2d, v29.2d
    fsub    v20.2d, v16.2d, v28.2d
    fsub    v21.2d, v17.2d, v29.2d
    fadd    v22.2d, v26.2d, v30.2d
    fadd    v23.2d, v27.2d, v31.2d
    fsub    v24.2d, v26.2d, v30.2d
    fsub    v25.2d, v27.2d, v31.2d

    fadd    v16.2d, v18.2d, v22.2d
    fadd    v17.2d, v19.2d, v23.2d
    st2     {v16.2d, v17.2d}, [x12], #32
    fsub    v18.2d, v18.2d, v22.2d
    fsub    v19.2d, v19.2d, v23.2d
    st2     {v18.2d, v19.2d}, [x14], #32
    fadd    v26.2d, v20.2d, v25.2d
    fsub    v27.2d, v21.2d, v24.2d
    st2     {v26.2d, v27.2d}, [x13], #32
    fsub    v20.2d, v20.2d, v25.2d
    fadd    v21.2d, v21.2d, v24.2d
    st2     {v20.2d, v21.2d}, [x15], #32

    // j = 2, 3 using resident w1_hi (v0,v1) + w2_hi ([x1]), w3_hi ([x2])
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v20.2d, v21.2d}, [x10], #32
    ld2     {v22.2d, v23.2d}, [x11], #32

    fmul    v26.2d, v18.2d, v0.2d
    fmul    v27.2d, v18.2d, v1.2d
    fmls    v26.2d, v19.2d, v1.2d
    fmla    v27.2d, v19.2d, v0.2d

    ld2     {v24.2d, v25.2d}, [x1]
    fmul    v28.2d, v20.2d, v24.2d
    fmul    v29.2d, v20.2d, v25.2d
    fmls    v28.2d, v21.2d, v25.2d
    fmla    v29.2d, v21.2d, v24.2d

    ld2     {v24.2d, v25.2d}, [x2]
    fmul    v30.2d, v22.2d, v24.2d
    fmul    v31.2d, v22.2d, v25.2d
    fmls    v30.2d, v23.2d, v25.2d
    fmla    v31.2d, v23.2d, v24.2d

    fadd    v18.2d, v16.2d, v28.2d
    fadd    v19.2d, v17.2d, v29.2d
    fsub    v20.2d, v16.2d, v28.2d
    fsub    v21.2d, v17.2d, v29.2d
    fadd    v22.2d, v26.2d, v30.2d
    fadd    v23.2d, v27.2d, v31.2d
    fsub    v24.2d, v26.2d, v30.2d
    fsub    v25.2d, v27.2d, v31.2d

    fadd    v16.2d, v18.2d, v22.2d
    fadd    v17.2d, v19.2d, v23.2d
    st2     {v16.2d, v17.2d}, [x12], x17
    fsub    v18.2d, v18.2d, v22.2d
    fsub    v19.2d, v19.2d, v23.2d
    st2     {v18.2d, v19.2d}, [x14], x17
    fadd    v26.2d, v20.2d, v25.2d
    fsub    v27.2d, v21.2d, v24.2d
    st2     {v26.2d, v27.2d}, [x13], x17
    fsub    v20.2d, v20.2d, v25.2d
    fadd    v21.2d, v21.2d, v24.2d
    st2     {v20.2d, v21.2d}, [x15], x17

    subs    x3, x3, #1
    b.ne    Lradix4_m4_k

    // Restore scale vectors v0, v1 and advance twp, m=16, swap src/dst.
    fmov    d0, x19
    dup     v0.2d, v0.d[0]
    mov     v1.16b, v0.16b
    cbz     x24, Lradix4_m4_scale_ok
    fneg    v1.2d, v1.2d
Lradix4_m4_scale_ok:
    add     x20, x20, #192              // 3 * (4 * 16)
    mov     x27, #16
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8
    b       Lradix4_stage_check

Lradix4_m4_default:
    // ---- Remaining radix-4 stages: m = 4, 16, ..., while 4*m <= n ----------
    // x27 = m
    mov     x27, #4

Lradix4_stage_check:
    lsl     x8, x27, #2                 // 4 * m
    cmp     x8, x23
    b.hi    Lcheck_radix2
    b.eq    Lradix4_final_stage

    // ---- Intermediate radix-4 stage (4 * m < n, no scaling) ---------------
    // q = n / (4 * m), q_m_bytes = (n / 4) * 16 = n * 4
    // m_bytes = m * 16, step_dst = 4 * m_bytes
    lsl     x16, x23, #2                // quarter_bytes = (n / 4) * 16 = n * 4
    lsl     x17, x27, #4                // m_bytes = m * 16
    // q = n / (4*m): count outer iterations by stepping pa from src to src + quarter_bytes
    mov     x8, x26                     // pa_base = src
    add     x28, x26, x16               // pa_end = src + quarter_bytes
    mov     x12, x25                    // d0_base = dst

Lradix4_mid_k:
    add     x9, x8, x16                 // pb = pa + quarter_bytes
    add     x10, x9, x16                // pc = pb + quarter_bytes
    add     x11, x10, x16               // pd = pc + quarter_bytes

    add     x13, x12, x17               // d1 = d0 + m_bytes
    add     x14, x13, x17               // d2 = d1 + m_bytes
    add     x15, x14, x17               // d3 = d2 + m_bytes

    mov     x0, x20                     // w1 = twp
    add     x1, x0, x17                 // w2 = twp + m_bytes
    add     x2, x1, x17                 // w3 = twp + 2 * m_bytes
    lsr     x3, x27, #1                 // j_cnt = m / 2 (m >= 4, always >= 2)

.p2align 4
Lradix4_mid_j:
    ld2     {v16.2d, v17.2d}, [x8], #32         // a_r, a_i
    ld2     {v18.2d, v19.2d}, [x9], #32         // b0_r, b0_i
    ld2     {v20.2d, v21.2d}, [x10], #32        // c0_r, c0_i
    ld2     {v22.2d, v23.2d}, [x11], #32        // d0_r, d0_i

    // b = b0 * w1 -> (v26, v27)
    ld2     {v24.2d, v25.2d}, [x0], #32
    fmul    v26.2d, v18.2d, v24.2d
    fmul    v27.2d, v18.2d, v25.2d
    fmls    v26.2d, v19.2d, v25.2d
    fmla    v27.2d, v19.2d, v24.2d

    // c = c0 * w2 -> (v28, v29)
    ld2     {v24.2d, v25.2d}, [x1], #32
    fmul    v28.2d, v20.2d, v24.2d
    fmul    v29.2d, v20.2d, v25.2d
    fmls    v28.2d, v21.2d, v25.2d
    fmla    v29.2d, v21.2d, v24.2d

    // d = d0 * w3 -> (v30, v31)
    ld2     {v24.2d, v25.2d}, [x2], #32
    fmul    v30.2d, v22.2d, v24.2d
    fmul    v31.2d, v22.2d, v25.2d
    fmls    v30.2d, v23.2d, v25.2d
    fmla    v31.2d, v23.2d, v24.2d

    // Butterfly:
    fadd    v18.2d, v16.2d, v28.2d              // t0_r
    fadd    v19.2d, v17.2d, v29.2d              // t0_i
    fsub    v20.2d, v16.2d, v28.2d              // t1_r
    fsub    v21.2d, v17.2d, v29.2d              // t1_i
    fadd    v22.2d, v26.2d, v30.2d              // t2_r
    fadd    v23.2d, v27.2d, v31.2d              // t2_i
    fsub    v24.2d, v26.2d, v30.2d              // t3_r
    fsub    v25.2d, v27.2d, v31.2d              // t3_i

    fadd    v16.2d, v18.2d, v22.2d              // y0_r
    fadd    v17.2d, v19.2d, v23.2d              // y0_i
    st2     {v16.2d, v17.2d}, [x12], #32

    fsub    v18.2d, v18.2d, v22.2d              // y2_r
    fsub    v19.2d, v19.2d, v23.2d              // y2_i
    st2     {v18.2d, v19.2d}, [x14], #32

    fadd    v26.2d, v20.2d, v25.2d              // y1_r
    fsub    v27.2d, v21.2d, v24.2d              // y1_i
    st2     {v26.2d, v27.2d}, [x13], #32

    fsub    v20.2d, v20.2d, v25.2d              // y3_r
    fadd    v21.2d, v21.2d, v24.2d              // y3_i
    st2     {v20.2d, v21.2d}, [x15], #32

    subs    x3, x3, #1
    b.ne    Lradix4_mid_j

    // x8 has advanced by m_bytes (ready for next k); x15 has advanced to d0 + 4*m_bytes!
    mov     x12, x15
    cmp     x8, x28
    b.lo    Lradix4_mid_k

    // Advance twp by 3 * m_bytes, m *= 4, swap src/dst.
    add     x20, x20, x17
    add     x20, x20, x17, lsl #1
    lsl     x27, x27, #2
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8
    b       Lradix4_stage_check

// ---- Final radix-4 stage (4 * m == n, q == 1, fused scale & inv) ----------
Lradix4_final_stage:
    lsl     x17, x27, #4                // m_bytes = (n / 4) * 16
    mov     x8, x26                     // pa = src
    add     x9, x8, x17                 // pb
    add     x10, x9, x17                // pc
    add     x11, x10, x17               // pd

    mov     x12, x25                    // d0 = dst (= out)
    add     x13, x12, x17               // d1
    add     x14, x13, x17               // d2
    add     x15, x14, x17               // d3

    mov     x0, x20                     // w1
    add     x1, x0, x17                 // w2
    add     x2, x1, x17                 // w3
    lsr     x3, x27, #1                 // j_cnt = m / 2

.p2align 4
Lradix4_final_j:
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v20.2d, v21.2d}, [x10], #32
    ld2     {v22.2d, v23.2d}, [x11], #32

    ld2     {v24.2d, v25.2d}, [x0], #32
    fmul    v26.2d, v18.2d, v24.2d
    fmul    v27.2d, v18.2d, v25.2d
    fmls    v26.2d, v19.2d, v25.2d
    fmla    v27.2d, v19.2d, v24.2d

    ld2     {v24.2d, v25.2d}, [x1], #32
    fmul    v28.2d, v20.2d, v24.2d
    fmul    v29.2d, v20.2d, v25.2d
    fmls    v28.2d, v21.2d, v25.2d
    fmla    v29.2d, v21.2d, v24.2d

    ld2     {v24.2d, v25.2d}, [x2], #32
    fmul    v30.2d, v22.2d, v24.2d
    fmul    v31.2d, v22.2d, v25.2d
    fmls    v30.2d, v23.2d, v25.2d
    fmla    v31.2d, v23.2d, v24.2d

    fadd    v18.2d, v16.2d, v28.2d
    fadd    v19.2d, v17.2d, v29.2d
    fsub    v20.2d, v16.2d, v28.2d
    fsub    v21.2d, v17.2d, v29.2d
    fadd    v22.2d, v26.2d, v30.2d
    fadd    v23.2d, v27.2d, v31.2d
    fsub    v24.2d, v26.2d, v30.2d
    fsub    v25.2d, v27.2d, v31.2d

    fadd    v16.2d, v18.2d, v22.2d
    fadd    v17.2d, v19.2d, v23.2d
    fmul    v16.2d, v16.2d, v0.2d
    fmul    v17.2d, v17.2d, v1.2d
    st2     {v16.2d, v17.2d}, [x12], #32

    fsub    v18.2d, v18.2d, v22.2d
    fsub    v19.2d, v19.2d, v23.2d
    fmul    v18.2d, v18.2d, v0.2d
    fmul    v19.2d, v19.2d, v1.2d
    st2     {v18.2d, v19.2d}, [x14], #32

    fadd    v26.2d, v20.2d, v25.2d
    fsub    v27.2d, v21.2d, v24.2d
    fmul    v26.2d, v26.2d, v0.2d
    fmul    v27.2d, v27.2d, v1.2d
    st2     {v26.2d, v27.2d}, [x13], #32

    fsub    v20.2d, v20.2d, v25.2d
    fadd    v21.2d, v21.2d, v24.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    st2     {v20.2d, v21.2d}, [x15], #32

    subs    x3, x3, #1
    b.ne    Lradix4_final_j

    b       Ldone

// ---- Optional trailing radix-2 stage (m == n / 2, q == 1) -----------------
Lcheck_radix2:
    cmp     x27, x23
    b.hs    Ldone

    lsl     x17, x27, #4                // m_bytes = (n / 2) * 16
    mov     x8, x26                     // pa = src
    add     x9, x8, x17                 // pb = src + m_bytes
    mov     x12, x25                    // d0 = dst (= out)
    add     x13, x12, x17               // d1 = dst + m_bytes
    mov     x0, x20                     // w1 = twp
    lsr     x3, x27, #1                 // j_cnt = m / 2 (>= 2)

.p2align 4
Lradix2_j:
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v24.2d, v25.2d}, [x0], #32

    fmul    v26.2d, v18.2d, v24.2d
    fmul    v27.2d, v18.2d, v25.2d
    fmls    v26.2d, v19.2d, v25.2d
    fmla    v27.2d, v19.2d, v24.2d

    fadd    v20.2d, v16.2d, v26.2d
    fadd    v21.2d, v17.2d, v27.2d
    fsub    v22.2d, v16.2d, v26.2d
    fsub    v23.2d, v17.2d, v27.2d

    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    fmul    v22.2d, v22.2d, v0.2d
    fmul    v23.2d, v23.2d, v1.2d

    st2     {v20.2d, v21.2d}, [x12], #32
    st2     {v22.2d, v23.2d}, [x13], #32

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
