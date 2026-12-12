// fft_cols_inexact_c128 — ARM64 NEON clean-room cross-column leaf kernel
//
// Prototype:
//   size_t fft_cols_inexact_c128(
//       const double _Complex *x,      // x0: read-only input, (rows, cols) C-contiguous
//       const double _Complex *tw,     // x1: read-only stage-packed twiddles, rows complex128
//       double _Complex *out,          // x2: output buffer, (rows, cols) C-contiguous
//       double _Complex *scratch,      // x3: working buffer, rows * min(cols, 16) complex128
//       size_t rows,                   // x4: power-of-two transform length in [1, 262_144]
//       size_t cols,                   // x5: column count >= 1
//       int64_t direction,             // x6: < 0 forward FFT, > 0 inverse FFT
//       double scale                   // d0: real output scale factor
//   );
//
// Algorithm:
//   Zero-transpose cross-column auto-sorting Stockham radix-4 FFT with an
//   optional trailing radix-2 stage when log2(rows) is odd. Within each row
//   step, all columns of the active strip share one broadcast twiddle load
//   (`ld2r`) and execute in parallel across SIMD lanes (`ld2`/`st2` for pairs
//   of columns, scalar `ldp`/`stp` for any odd tail column).
//   When cols <= 16, all columns run in a single strip ping-ponging between
//   `out` and `scratch`. When cols > 16, columns are tiled in 8-column strips
//   ping-ponging between two `(rows, 8)` halves of `scratch`, writing the
//   final stage directly into `out`.
//   Stage 0 checks IEEE-754 exponent bits without touching FP flags; if any
//   component has biased exponent >= 0x700 (|v| >= 2^769, inf, or any NaN),
//   returns HK_KERNEL_DECLINED (-1).
//
// Callee-saved registers used: x19..x28 (saved/restored in 144-byte frame).
// No v8..v15 registers touched. No external calls, no writable data.

.section __TEXT,__const
.p2align 4
Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
Lconst_sign64:
    .quad 0x8000000000000000, 0x8000000000000000

.section __TEXT,__text,regular,pure_instructions
.globl _fft_cols_inexact_c128
.p2align 2

_fft_cols_inexact_c128:
    cmp     x4, #2
    b.hi    Lrows_ge4
    b.eq    Lrows2

// ---- rows == 1: scale all cols elements directly --------------------------
Lrows1:
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    dup     v0.2d, v0.d[0]
    lsr     x9, x5, #1                  // pairs = cols / 2
    mov     x10, x0
    mov     x11, x2
    cbz     x9, Lrows1_tail
Lrows1_pair:
    ldp     q16, q17, [x10], #32
    and     v24.16b, v16.16b, v3.16b
    and     v25.16b, v17.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v4.4s, v4.4s, v25.4s
    fmul    v16.2d, v16.2d, v0.2d
    fmul    v17.2d, v17.2d, v0.2d
    stp     q16, q17, [x11], #32
    subs    x9, x9, #1
    b.ne    Lrows1_pair
Lrows1_tail:
    tst     x5, #1
    b.eq    Lrows1_check
    ldr     q16, [x10]
    and     v24.16b, v16.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    fmul    v16.2d, v16.2d, v0.2d
    str     q16, [x11]
Lrows1_check:
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline_nosave
    mov     x0, #0
    ret

// ---- rows == 2: radix-2 across all cols elements --------------------------
Lrows2:
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    dup     v0.2d, v0.d[0]
    lsl     x12, x5, #4                 // stride_bytes = cols * 16
    mov     x8, x0                      // r0
    add     x9, x0, x12                 // r1
    mov     x10, x2                     // d0
    add     x11, x2, x12                // d1
    lsr     x13, x5, #1                 // pairs = cols / 2
    cbz     x13, Lrows2_tail
Lrows2_pair:
    ldp     q16, q17, [x8], #32
    ldp     q18, q19, [x9], #32
    and     v24.16b, v16.16b, v3.16b
    and     v25.16b, v17.16b, v3.16b
    and     v26.16b, v18.16b, v3.16b
    and     v27.16b, v19.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v4.4s, v4.4s, v25.4s
    umax    v4.4s, v4.4s, v26.4s
    umax    v4.4s, v4.4s, v27.4s
    fadd    v20.2d, v16.2d, v18.2d
    fadd    v21.2d, v17.2d, v19.2d
    fsub    v22.2d, v16.2d, v18.2d
    fsub    v23.2d, v17.2d, v19.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v0.2d
    fmul    v22.2d, v22.2d, v0.2d
    fmul    v23.2d, v23.2d, v0.2d
    stp     q20, q21, [x10], #32
    stp     q22, q23, [x11], #32
    subs    x13, x13, #1
    b.ne    Lrows2_pair
Lrows2_tail:
    tst     x5, #1
    b.eq    Lrows2_check
    ldr     q16, [x8]
    ldr     q18, [x9]
    and     v24.16b, v16.16b, v3.16b
    and     v26.16b, v18.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v4.4s, v4.4s, v26.4s
    fadd    v20.2d, v16.2d, v18.2d
    fsub    v22.2d, v16.2d, v18.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v22.2d, v22.2d, v0.2d
    str     q20, [x10]
    str     q22, [x11]
Lrows2_check:
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline_nosave
    mov     x0, #0
    ret

Ldecline_nosave:
    mov     x0, #-1
    ret

// ---- rows >= 4: save callee-saved registers and allocate 64B locals -------
Lrows_ge4:
    stp     x19, x20, [sp, #-144]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    // [sp, #80..#143] = 64 bytes of stack locals:
    //   #80  : xs
    //   #88  : outs
    //   #96  : src
    //   #104 : dst
    //   #112 : buf_stride_bytes (16 * b)
    //   #120 : twp
    //   #128 : pa_end
    //   #136 : stages

    mov     x19, x0                     // x
    mov     x20, x1                     // tw
    mov     x21, x2                     // out
    mov     x22, x3                     // scratch
    mov     x23, x4                     // rows
    mov     x24, x5                     // cols
    cmp     x6, #0
    cset    x25, gt                     // inv (0 or 1)

    // v0 = [scale, scale], v1 = [inv ? -scale : scale, ...]
    dup     v0.2d, v0.d[0]
    mov     v1.16b, v0.16b
    cbz     x25, Lscale_ready
    fneg    v1.2d, v1.2d
Lscale_ready:

    // Compute stages = (63 - clz(rows) + 1) >> 1.
    clz     x8, x23
    mov     x9, #63
    sub     x9, x9, x8
    add     x9, x9, #1
    lsr     x9, x9, #1
    str     x9, [sp, #136]              // stages

    // Start strip loop: c0 = 0
    mov     x26, #0

Lstrip_loop:
    cmp     x24, #16
    b.hi    Lstrip_tiled
    // cols <= 16: single strip of b = cols
    mov     x27, x24
    mov     x28, #1                     // direct_pingpong = 1
    b       Lstrip_start
Lstrip_tiled:
    sub     x8, x24, x26                // remaining = cols - c0
    cmp     x8, #8
    mov     x9, #8
    csel    x27, x8, x9, ls             // b = min(8, cols - c0)
    mov     x28, #0                     // direct_pingpong = 0

Lstrip_start:
    lsl     x8, x26, #4                 // c0 * 16
    add     x9, x19, x8                 // xs = x + c0 * 16
    add     x10, x21, x8                // outs = out + c0 * 16
    str     x9, [sp, #80]               // xs
    str     x10, [sp, #88]              // outs

    lsl     x11, x27, #4                // buf_stride = b * 16
    str     x11, [sp, #112]             // buf_stride

    // Choose initial ping-pong buffers (src, dst) for Stage 0.
    // Note: rows == 4 writes directly to `outs` regardless.
    ldr     x12, [sp, #136]             // stages
    cbz     x28, Linit_tiled_bufs
    tst     x12, #1
    csel    x13, x10, x22, ne           // dst = odd ? outs : scratch
    csel    x14, x22, x10, ne           // src = odd ? scratch : outs
    b       Linit_bufs_done
Linit_tiled_bufs:
    lsl     x15, x23, #7                // 8 * rows * 16 = 128 * rows
    mov     x13, x22                    // dst = scratch
    add     x14, x22, x15               // src = scratch + 8 * rows
Linit_bufs_done:
    str     x13, [sp, #104]             // dst
    str     x14, [sp, #96]              // src

    // ---- Stage 0: radix-4, m = 1, q0 = rows / 4 --------------------------
    // Check if rows == 4 (single stage -> write directly to outs with scale).
    cmp     x23, #4
    b.eq    Lstage0_single
    mov     x14, x13                    // stage0_dst = dst
    mov     x15, x11                    // stage0_dst_stride = buf_stride
    cbz     x28, Lstage0_strides_ready
    tst     x12, #1
    lsl     x16, x24, #4                // cols * 16
    csel    x15, x16, x11, ne           // if direct & odd, dst is outs (stride cols*16)
    b       Lstage0_strides_ready
Lstage0_single:
    mov     x14, x10                    // outs
    lsl     x15, x24, #4                // cols * 16

Lstage0_strides_ready:
    // Load exponent mask (v3), zero accumulators (v4, v5), conj sign mask (v2).
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v2.16b, #0
    cbz     x25, Lstage0_conj_ready
    adrp    x8, Lconst_sign64@PAGE
    ldr     q2, [x8, Lconst_sign64@PAGEOFF]
Lstage0_conj_ready:
    // v6 = stage0_rscale (1.0 or scale), v7 = stage0_iscale (1.0 or +/-scale).
    cmp     x23, #4
    b.eq    Lstage0_use_final_scale
    fmov    d6, #1.0
    dup     v6.2d, v6.d[0]
    mov     v7.16b, v6.16b
    b       Lstage0_loop_prep
Lstage0_use_final_scale:
    mov     v6.16b, v0.16b
    mov     v7.16b, v1.16b

Lstage0_loop_prep:
    // x_stride = cols * 16 (in x16), dst_stride = x15.
    // q0 = rows / 4, q0_x_bytes = q0 * x_stride.
    lsl     x16, x24, #4                // x_stride = cols * 16
    lsr     x17, x23, #2                // q0 = rows / 4
    mul     x0, x17, x16                // q0_x_bytes
    ldr     x1, [sp, #80]               // pa_k = xs
    mov     x2, x14                     // d0_k = stage0_dst
    lsl     x3, x15, #2                 // 4 * dst_stride

    // Strip width gaps after `pairs` * 32 bytes:
    and     x4, x27, #~1                // even_cols = b & ~1
    lsl     x4, x4, #4                  // pair_bytes = (b >> 1) * 32
    sub     x5, x16, x4                 // x_gap = x_stride - pair_bytes
    sub     x6, x15, x4                 // dst_gap = dst_stride - pair_bytes
    lsr     x7, x27, #1                 // pairs = b >> 1

    // Registers inside Stage 0:
    //   x17 = k_cnt
    //   x1  = pa (and advances by x_gap per k)
    //   x2  = d0 (and advances by 3*dst_stride + dst_gap per k)
    //   x8..x11 = pa, pb, pc, pd (or pa_k, pb, pc, pd)
    //   x12..x15 = d0, d1, d2, d3
    // Wait: keep x1 = pa, x8 = pb, x9 = pc, x10 = pd,
    //            x2 = d0, x11 = d1, x12 = d2, x13 = d3.
    add     x8, x1, x0                  // pb = xs + q0_x_bytes
    add     x9, x8, x0                  // pc = pb + q0_x_bytes
    add     x10, x9, x0                 // pd = pc + q0_x_bytes
    add     x11, x2, x15                // d1 = d0 + dst_stride
    add     x12, x11, x15               // d2 = d1 + dst_stride
    add     x13, x12, x15               // d3 = d2 + dst_stride
    add     x14, x6, x15, lsl #1
    add     x14, x14, x15               // d_k_gap = 3 * dst_stride + dst_gap

.p2align 4
Lstage0_k:
    mov     x0, x7                      // c_cnt = pairs
    cbz     x0, Lstage0_tail

.p2align 4
Lstage0_pair:
    ld2     {v16.2d, v17.2d}, [x1], #32
    ld2     {v18.2d, v19.2d}, [x8], #32
    ld2     {v20.2d, v21.2d}, [x9], #32
    ld2     {v22.2d, v23.2d}, [x10], #32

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
    fmul    v16.2d, v16.2d, v6.2d
    fmul    v17.2d, v17.2d, v7.2d
    st2     {v16.2d, v17.2d}, [x2], #32

    fsub    v18.2d, v24.2d, v28.2d      // y2_r
    fsub    v19.2d, v25.2d, v29.2d      // y2_i
    fmul    v18.2d, v18.2d, v6.2d
    fmul    v19.2d, v19.2d, v7.2d
    st2     {v18.2d, v19.2d}, [x12], #32

    fadd    v20.2d, v26.2d, v31.2d      // y1_r
    fsub    v21.2d, v27.2d, v30.2d      // y1_i
    fmul    v20.2d, v20.2d, v6.2d
    fmul    v21.2d, v21.2d, v7.2d
    st2     {v20.2d, v21.2d}, [x11], #32

    fsub    v22.2d, v26.2d, v31.2d      // y3_r
    fadd    v23.2d, v27.2d, v30.2d      // y3_i
    fmul    v22.2d, v22.2d, v6.2d
    fmul    v23.2d, v23.2d, v7.2d
    st2     {v22.2d, v23.2d}, [x13], #32

    subs    x0, x0, #1
    b.ne    Lstage0_pair

Lstage0_tail:
    tst     x27, #1
    b.eq    Lstage0_next_k
    ldp     d16, d17, [x1]
    ldp     d18, d19, [x8]
    ldp     d20, d21, [x9]
    ldp     d22, d23, [x10]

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

    fadd    d24, d16, d20
    fadd    d25, d17, d21
    fsub    d26, d16, d20
    fsub    d27, d17, d21
    fadd    d28, d18, d22
    fadd    d29, d19, d23
    fsub    d30, d18, d22
    fsub    d31, d19, d23

    fadd    d16, d24, d28
    fadd    d17, d25, d29
    fmul    d16, d16, d6
    fmul    d17, d17, d7
    stp     d16, d17, [x2]

    fsub    d18, d24, d28
    fsub    d19, d25, d29
    fmul    d18, d18, d6
    fmul    d19, d19, d7
    stp     d18, d19, [x12]

    fadd    d20, d26, d31
    fsub    d21, d27, d30
    fmul    d20, d20, d6
    fmul    d21, d21, d7
    stp     d20, d21, [x11]

    fsub    d22, d26, d31
    fadd    d23, d27, d30
    fmul    d22, d22, d6
    fmul    d23, d23, d7
    stp     d22, d23, [x13]

Lstage0_next_k:
    add     x1, x1, x5
    add     x8, x8, x5
    add     x9, x9, x5
    add     x10, x10, x5
    add     x2, x2, x14
    add     x11, x11, x14
    add     x12, x12, x14
    add     x13, x13, x14
    subs    x17, x17, #1
    b.ne    Lstage0_k

    // Check Stage-0 max exponent bits across all elements of this strip.
    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline

    cmp     x23, #4
    b.eq    Lstrip_next

    // Swap src and dst: now src holds Stage 0 output.
    ldr     x8, [sp, #96]
    ldr     x9, [sp, #104]
    str     x9, [sp, #96]
    str     x8, [sp, #104]
    str     x20, [sp, #120]             // twp = tw

    // ---- Remaining radix-4 stages: m = 4, 16, ..., while 4*m <= rows -----
    // x19=x, x20=tw, x21=out, x22=scratch, x23=rows, x24=cols, x25=inv,
    // x26=c0, x27=b, x28=direct_pingpong. Keep `m` in [sp, #144]? No, use x0!
    // Wait: put `m` in stack? No, let's use a local? Let's check free regs:
    // Actually we didn't reserve a stack slot for `m`! Let's reuse [sp, #136]
    // (`stages` is no longer needed after Stage 0!).
    mov     x8, #4
    str     x8, [sp, #136]              // m = 4

Lradix4_stage_check:
    ldr     x17, [sp, #136]             // m
    lsl     x8, x17, #2                 // 4 * m
    cmp     x8, x23
    b.hi    Lcheck_radix2
    b.eq    Lradix4_final_stage

    // ---- Intermediate radix-4 stage (4 * m < rows, unscaled, src & dst stride = buf_stride)
    ldr     x16, [sp, #112]             // buf_stride = b * 16
    lsr     x8, x23, #2                 // rows / 4
    mul     x0, x8, x16                 // quarter_bytes = (rows / 4) * buf_stride
    mul     x1, x17, x16                // m_bytes = m * buf_stride
    ldr     x2, [sp, #96]               // pa = src
    add     x3, x2, x0                  // pa_end = src + quarter_bytes
    str     x3, [sp, #128]              // save pa_end
    ldr     x4, [sp, #104]              // d0 = dst

    // Gaps after pair loop: buf_stride - (b >> 1) * 32
    and     x5, x27, #~1
    lsl     x5, x5, #4                  // pair_bytes
    sub     x6, x16, x5                 // gap = buf_stride - pair_bytes
    lsr     x7, x27, #1                 // pairs

    // Register plan inside Lradix4_mid:
    //   x2  = pa
    //   x8  = pb
    //   x9  = pc
    //   x10 = pd
    //   x4  = d0
    //   x11 = d1
    //   x12 = d2
    //   x13 = d3
    //   x14 = w1, x15 = w2, x16 = w3
    //   x3  = j_cnt (m down to 1)
    //   x17 = c_cnt / scratch
    //   x0  = quarter_bytes (kept), x1 = m_bytes (kept), x5 = 3 * m_bytes (computed),
    //   x6  = gap (kept), x7 = pairs (kept)
    add     x5, x1, x1, lsl #1          // 3 * m_bytes

Lradix4_mid_k:
    add     x8, x2, x0                  // pb = pa + quarter_bytes
    add     x9, x8, x0                  // pc = pb + quarter_bytes
    add     x10, x9, x0                 // pd = pc + quarter_bytes

    add     x11, x4, x1                 // d1 = d0 + m_bytes
    add     x12, x11, x1                // d2 = d1 + m_bytes
    add     x13, x12, x1                // d3 = d2 + m_bytes

    ldr     x14, [sp, #120]             // w1 = twp
    ldr     x3, [sp, #136]              // m
    lsl     x17, x3, #4                 // m * 16
    add     x15, x14, x17               // w2 = w1 + m * 16
    add     x16, x15, x17               // w3 = w2 + m * 16

.p2align 4
Lradix4_mid_j:
    ld2r    {v2.2d, v3.2d}, [x14], #16  // w1_r, w1_i
    ld2r    {v4.2d, v5.2d}, [x15], #16  // w2_r, w2_i
    ld2r    {v6.2d, v7.2d}, [x16], #16  // w3_r, w3_i

    mov     x17, x7                     // pairs
    cbz     x17, Lradix4_mid_tail

.p2align 4
Lradix4_mid_c:
    ld2     {v16.2d, v17.2d}, [x2], #32
    ld2     {v18.2d, v19.2d}, [x8], #32
    ld2     {v20.2d, v21.2d}, [x9], #32
    ld2     {v22.2d, v23.2d}, [x10], #32

    fmul    v26.2d, v18.2d, v2.2d
    fmul    v27.2d, v18.2d, v3.2d
    fmls    v26.2d, v19.2d, v3.2d
    fmla    v27.2d, v19.2d, v2.2d

    fmul    v28.2d, v20.2d, v4.2d
    fmul    v29.2d, v20.2d, v5.2d
    fmls    v28.2d, v21.2d, v5.2d
    fmla    v29.2d, v21.2d, v4.2d

    fmul    v30.2d, v22.2d, v6.2d
    fmul    v31.2d, v22.2d, v7.2d
    fmls    v30.2d, v23.2d, v7.2d
    fmla    v31.2d, v23.2d, v6.2d

    fadd    v18.2d, v16.2d, v28.2d      // t0_r
    fadd    v19.2d, v17.2d, v29.2d      // t0_i
    fsub    v20.2d, v16.2d, v28.2d      // t1_r
    fsub    v21.2d, v17.2d, v29.2d      // t1_i
    fadd    v22.2d, v26.2d, v30.2d      // t2_r
    fadd    v23.2d, v27.2d, v31.2d      // t2_i
    fsub    v24.2d, v26.2d, v30.2d      // t3_r
    fsub    v25.2d, v27.2d, v31.2d      // t3_i

    fadd    v16.2d, v18.2d, v22.2d      // y0_r
    fadd    v17.2d, v19.2d, v23.2d      // y0_i
    st2     {v16.2d, v17.2d}, [x4], #32

    fsub    v26.2d, v18.2d, v22.2d      // y2_r
    fsub    v27.2d, v19.2d, v23.2d      // y2_i
    st2     {v26.2d, v27.2d}, [x12], #32

    fadd    v28.2d, v20.2d, v25.2d      // y1_r
    fsub    v29.2d, v21.2d, v24.2d      // y1_i
    st2     {v28.2d, v29.2d}, [x11], #32

    fsub    v20.2d, v20.2d, v25.2d      // y3_r
    fadd    v21.2d, v21.2d, v24.2d      // y3_i
    st2     {v20.2d, v21.2d}, [x13], #32

    subs    x17, x17, #1
    b.ne    Lradix4_mid_c

Lradix4_mid_tail:
    tst     x27, #1
    b.eq    Lradix4_mid_next_j
    ldp     d16, d17, [x2]
    ldp     d18, d19, [x8]
    ldp     d20, d21, [x9]
    ldp     d22, d23, [x10]

    fmul    d26, d18, d2
    fmul    d27, d18, d3
    fmsub   d26, d19, d3, d26
    fmadd   d27, d19, d2, d27

    fmul    d28, d20, d4
    fmul    d29, d20, d5
    fmsub   d28, d21, d5, d28
    fmadd   d29, d21, d4, d29

    fmul    d30, d22, d6
    fmul    d31, d22, d7
    fmsub   d30, d23, d7, d30
    fmadd   d31, d23, d6, d31

    fadd    d18, d16, d28
    fadd    d19, d17, d29
    fsub    d20, d16, d28
    fsub    d21, d17, d29
    fadd    d22, d26, d30
    fadd    d23, d27, d31
    fsub    d24, d26, d30
    fsub    d25, d27, d31

    fadd    d16, d18, d22
    fadd    d17, d19, d23
    stp     d16, d17, [x4]

    fsub    d26, d18, d22
    fsub    d27, d19, d23
    stp     d26, d27, [x12]

    fadd    d28, d20, d25
    fsub    d29, d21, d24
    stp     d28, d29, [x11]

    fsub    d20, d20, d25
    fadd    d21, d21, d24
    stp     d20, d21, [x13]

Lradix4_mid_next_j:
    add     x2, x2, x6
    add     x8, x8, x6
    add     x9, x9, x6
    add     x10, x10, x6
    add     x4, x4, x6
    add     x11, x11, x6
    add     x12, x12, x6
    add     x13, x13, x6
    subs    x3, x3, #1
    b.ne    Lradix4_mid_j

    // x2 has advanced by m_bytes (ready for next k); x4 advances by 3*m_bytes.
    add     x4, x4, x5
    ldr     x3, [sp, #128]              // pa_end
    cmp     x2, x3
    b.lo    Lradix4_mid_k

    // Advance twp by 3 * m * 16, m *= 4, swap src/dst.
    ldr     x17, [sp, #136]             // m
    lsl     x8, x17, #4                 // m * 16
    add     x8, x8, x8, lsl #1          // 3 * m * 16
    ldr     x9, [sp, #120]
    add     x9, x9, x8
    str     x9, [sp, #120]
    lsl     x17, x17, #2
    str     x17, [sp, #136]

    ldr     x8, [sp, #96]
    ldr     x9, [sp, #104]
    str     x9, [sp, #96]
    str     x8, [sp, #104]
    b       Lradix4_stage_check

// ---- Final radix-4 stage (4 * m == rows, q == 1, write to `outs`) -------
Lradix4_final_stage:
    // x17 holds m (= rows / 4).
    ldr     x16, [sp, #112]             // buf_stride = b * 16
    lsl     x0, x24, #4                 // o_stride = cols * 16
    mul     x1, x17, x16                // m_src_bytes = m * buf_stride
    mul     x3, x17, x0                 // m_dst_bytes = m * o_stride

    ldr     x2, [sp, #96]               // pa = src
    add     x8, x2, x1                  // pb
    add     x9, x8, x1                  // pc
    add     x10, x9, x1                 // pd

    ldr     x4, [sp, #88]               // d0 = outs
    add     x11, x4, x3                 // d1
    add     x12, x11, x3                // d2
    add     x13, x12, x3                // d3

    ldr     x14, [sp, #120]             // w1 = twp
    lsl     x1, x17, #4                 // m * 16
    add     x15, x14, x1                // w2
    add     x1, x15, x1                 // w3 (in x1)
    mov     x3, x17                     // j_cnt = m

    and     x5, x27, #~1
    lsl     x5, x5, #4                  // pair_bytes
    sub     x6, x16, x5                 // src_gap
    sub     x5, x0, x5                  // dst_gap = o_stride - pair_bytes
    lsr     x7, x27, #1                 // pairs

.p2align 4
Lradix4_final_j:
    ld2r    {v2.2d, v3.2d}, [x14], #16
    ld2r    {v4.2d, v5.2d}, [x15], #16
    ld2r    {v6.2d, v7.2d}, [x1], #16

    mov     x17, x7
    cbz     x17, Lradix4_final_tail

.p2align 4
Lradix4_final_c:
    ld2     {v16.2d, v17.2d}, [x2], #32
    ld2     {v18.2d, v19.2d}, [x8], #32
    ld2     {v20.2d, v21.2d}, [x9], #32
    ld2     {v22.2d, v23.2d}, [x10], #32

    fmul    v26.2d, v18.2d, v2.2d
    fmul    v27.2d, v18.2d, v3.2d
    fmls    v26.2d, v19.2d, v3.2d
    fmla    v27.2d, v19.2d, v2.2d

    fmul    v28.2d, v20.2d, v4.2d
    fmul    v29.2d, v20.2d, v5.2d
    fmls    v28.2d, v21.2d, v5.2d
    fmla    v29.2d, v21.2d, v4.2d

    fmul    v30.2d, v22.2d, v6.2d
    fmul    v31.2d, v22.2d, v7.2d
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
    fmul    v16.2d, v16.2d, v0.2d
    fmul    v17.2d, v17.2d, v1.2d
    st2     {v16.2d, v17.2d}, [x4], #32

    fsub    v26.2d, v18.2d, v22.2d
    fsub    v27.2d, v19.2d, v23.2d
    fmul    v26.2d, v26.2d, v0.2d
    fmul    v27.2d, v27.2d, v1.2d
    st2     {v26.2d, v27.2d}, [x12], #32

    fadd    v28.2d, v20.2d, v25.2d
    fsub    v29.2d, v21.2d, v24.2d
    fmul    v28.2d, v28.2d, v0.2d
    fmul    v29.2d, v29.2d, v1.2d
    st2     {v28.2d, v29.2d}, [x11], #32

    fsub    v20.2d, v20.2d, v25.2d
    fadd    v21.2d, v21.2d, v24.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    st2     {v20.2d, v21.2d}, [x13], #32

    subs    x17, x17, #1
    b.ne    Lradix4_final_c

Lradix4_final_tail:
    tst     x27, #1
    b.eq    Lradix4_final_next_j
    ldp     d16, d17, [x2]
    ldp     d18, d19, [x8]
    ldp     d20, d21, [x9]
    ldp     d22, d23, [x10]

    fmul    d26, d18, d2
    fmul    d27, d18, d3
    fmsub   d26, d19, d3, d26
    fmadd   d27, d19, d2, d27

    fmul    d28, d20, d4
    fmul    d29, d20, d5
    fmsub   d28, d21, d5, d28
    fmadd   d29, d21, d4, d29

    fmul    d30, d22, d6
    fmul    d31, d22, d7
    fmsub   d30, d23, d7, d30
    fmadd   d31, d23, d6, d31

    fadd    d18, d16, d28
    fadd    d19, d17, d29
    fsub    d20, d16, d28
    fsub    d21, d17, d29
    fadd    d22, d26, d30
    fadd    d23, d27, d31
    fsub    d24, d26, d30
    fsub    d25, d27, d31

    fadd    d16, d18, d22
    fadd    d17, d19, d23
    fmul    d16, d16, d0
    fmul    d17, d17, d1
    stp     d16, d17, [x4]

    fsub    d26, d18, d22
    fsub    d27, d19, d23
    fmul    d26, d26, d0
    fmul    d27, d27, d1
    stp     d26, d27, [x12]

    fadd    d28, d20, d25
    fsub    d29, d21, d24
    fmul    d28, d28, d0
    fmul    d29, d29, d1
    stp     d28, d29, [x11]

    fsub    d20, d20, d25
    fadd    d21, d21, d24
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    stp     d20, d21, [x13]

Lradix4_final_next_j:
    add     x2, x2, x6
    add     x8, x8, x6
    add     x9, x9, x6
    add     x10, x10, x6
    add     x4, x4, x5
    add     x11, x11, x5
    add     x12, x12, x5
    add     x13, x13, x5
    subs    x3, x3, #1
    b.ne    Lradix4_final_j

    b       Lstrip_next

// ---- Optional trailing radix-2 stage (m == rows / 2, write to `outs`) ---
Lcheck_radix2:
    cmp     x17, x23
    b.hs    Lstrip_next

    ldr     x16, [sp, #112]             // buf_stride = b * 16
    lsl     x0, x24, #4                 // o_stride = cols * 16
    mul     x1, x17, x16                // m_src_bytes = m * buf_stride
    mul     x3, x17, x0                 // m_dst_bytes = m * o_stride

    ldr     x2, [sp, #96]               // pa = src
    add     x8, x2, x1                  // pb
    ldr     x4, [sp, #88]               // d0 = outs
    add     x11, x4, x3                 // d1
    ldr     x14, [sp, #120]             // w1 = twp
    mov     x3, x17                     // j_cnt = m

    and     x5, x27, #~1
    lsl     x5, x5, #4                  // pair_bytes
    sub     x6, x16, x5                 // src_gap
    sub     x5, x0, x5                  // dst_gap
    lsr     x7, x27, #1                 // pairs

.p2align 4
Lradix2_j:
    ld2r    {v2.2d, v3.2d}, [x14], #16  // w_r, w_i
    mov     x17, x7
    cbz     x17, Lradix2_tail

.p2align 4
Lradix2_c:
    ld2     {v16.2d, v17.2d}, [x2], #32
    ld2     {v18.2d, v19.2d}, [x8], #32

    fmul    v26.2d, v18.2d, v2.2d
    fmul    v27.2d, v18.2d, v3.2d
    fmls    v26.2d, v19.2d, v3.2d
    fmla    v27.2d, v19.2d, v2.2d

    fadd    v20.2d, v16.2d, v26.2d
    fadd    v21.2d, v17.2d, v27.2d
    fsub    v22.2d, v16.2d, v26.2d
    fsub    v23.2d, v17.2d, v27.2d

    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    fmul    v22.2d, v22.2d, v0.2d
    fmul    v23.2d, v23.2d, v1.2d

    st2     {v20.2d, v21.2d}, [x4], #32
    st2     {v22.2d, v23.2d}, [x11], #32

    subs    x17, x17, #1
    b.ne    Lradix2_c

Lradix2_tail:
    tst     x27, #1
    b.eq    Lradix2_next_j
    ldp     d16, d17, [x2]
    ldp     d18, d19, [x8]

    fmul    d26, d18, d2
    fmul    d27, d18, d3
    fmsub   d26, d19, d3, d26
    fmadd   d27, d19, d2, d27

    fadd    d20, d16, d26
    fadd    d21, d17, d27
    fsub    d22, d16, d26
    fsub    d23, d17, d27

    fmul    d20, d20, d0
    fmul    d21, d21, d1
    fmul    d22, d22, d0
    fmul    d23, d23, d1

    stp     d20, d21, [x4]
    stp     d22, d23, [x11]

Lradix2_next_j:
    add     x2, x2, x6
    add     x8, x8, x6
    add     x4, x4, x5
    add     x11, x11, x5
    subs    x3, x3, #1
    b.ne    Lradix2_j

Lstrip_next:
    add     x26, x26, x27
    cmp     x26, x24
    b.lo    Lstrip_loop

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
    ldp     x19, x20, [sp], #144
    ret
