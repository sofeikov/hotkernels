// fft_smooth_inexact_c128 — ARM64 NEON clean-room mixed-radix 2-3-4-5 FFT kernel
//
// Prototype:
//   size_t fft_smooth_inexact_c128(
//       const double _Complex *x,      // x0: read-only input, n complex128
//       const double _Complex *tw,     // x1: read-only stage-packed twiddles, n complex128
//       double _Complex *out,          // x2: output buffer, n complex128
//       double _Complex *scratch,      // x3: working buffer, n complex128
//       size_t n,                      // x4: 2-3-5 smooth length in [1, 1_048_576]
//       int64_t direction,             // x5: < 0 forward FFT, > 0 inverse FFT
//       double scale                   // d0: real output scale factor
//   );
//
// Algorithm:
//   Out-of-place auto-sorting Stockham mixed-radix FFT factoring `n`
//   deterministically as all radix-4 stages, optional radix-2, all radix-3,
//   then all radix-5. Stage 0 uses trivial unit twiddles; each subsequent
//   stage of radix r and width m reads (r - 1) * m contiguous twiddle entries
//   sequentially. Ping-pong parity is chosen so the final stage writes
//   directly into `out`.
//   Stage 0 checks raw IEEE-754 exponent bits without touching FP flags and
//   returns HK_KERNEL_DECLINED (-1) if any component has biased exponent >= 0x700.
//
// Callee-saved registers used: x19..x28 (saved/restored in 144-byte frame).
// No v8..v15 registers touched. No external calls, no writable data.

.section __TEXT,__const
.p2align 4
Lconst_abs_hi:
    .long 0x00000000, 0x7FFFFFFF, 0x00000000, 0x7FFFFFFF
Lconst_sign64:
    .quad 0x8000000000000000, 0x8000000000000000
Lconst_half:
    .double 0.5
Lconst_s3:
    .double 0.8660254037844386467637231707529361834714
Lconst_c51:
    .double 0.3090169943749474241022934171828190588602
Lconst_c52:
    .double -0.8090169943749474241022934171828190588602
Lconst_s51:
    .double 0.9510565162951535721164393333793821434057
Lconst_s52:
    .double 0.5877852522924731291687059546390727685977

.section __TEXT,__text,regular,pure_instructions
.globl _fft_smooth_inexact_c128
.p2align 2

_fft_smooth_inexact_c128:
    cmp     x4, #1
    b.ne    Lnot_n1

// ---- n == 1 ---------------------------------------------------------------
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

Ldecline_nosave:
    mov     x0, #-1
    ret

// ---- n >= 2 ---------------------------------------------------------------
Lnot_n1:
    stp     x19, x20, [sp, #-144]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    // [sp, #80..#143]:
    //   #80..#103 : radices[24] (bytes)
    //   #104      : stage index s / saved scale
    //   #112      : stages count
    //   #120      : d0_scale (f64)

    mov     x19, x0                     // x
    mov     x20, x1                     // twp
    mov     x21, x2                     // out
    mov     x22, x3                     // scratch
    mov     x23, x4                     // n
    cmp     x5, #0
    cset    x24, gt                     // inv (0 or 1)
    str     d0, [sp, #120]              // save scale

    // Factor n deterministically into radices[0..stages-1] at [sp, #80..].
    add     x8, sp, #80
    mov     x9, #0                      // stages = 0
    mov     x10, x23                    // rem = n

Lfac4:
    tst     x10, #3
    b.ne    Lfac2
    mov     w11, #4
    strb    w11, [x8, x9]
    add     x9, x9, #1
    lsr     x10, x10, #2
    b       Lfac4
Lfac2:
    tst     x10, #1
    b.ne    Lfac3_init
    mov     w11, #2
    strb    w11, [x8, x9]
    add     x9, x9, #1
    lsr     x10, x10, #1
Lfac3_init:
    mov     x12, #3
    mov     w11, #3
Lfac3:
    udiv    x13, x10, x12
    msub    x14, x13, x12, x10
    cbnz    x14, Lfac5_init
    strb    w11, [x8, x9]
    add     x9, x9, #1
    mov     x10, x13
    b       Lfac3
Lfac5_init:
    mov     x12, #5
    mov     w11, #5
Lfac5:
    cmp     x10, #1
    b.eq    Lfac_done
    udiv    x13, x10, x12
    strb    w11, [x8, x9]
    add     x9, x9, #1
    mov     x10, x13
    b       Lfac5

Lfac_done:
    str     x9, [sp, #112]              // stages
    // Ping-pong parity: if stages is odd, Stage 0 writes to out (x21), else scratch (x22).
    tst     x9, #1
    csel    x25, x21, x22, ne           // dst
    csel    x26, x22, x21, ne           // src (other)

    // r0 = radices[0]
    ldrb    w27, [sp, #80]
    // Check fast Stage 0 path: r0 == 4, stages >= 2, (n / 4) is even.
    cmp     w27, #4
    b.ne    Lstage0_scan_exp
    cmp     x9, #2
    b.lo    Lstage0_scan_exp
    lsr     x12, x23, #2                // q0 = n / 4
    tst     x12, #1
    b.ne    Lstage0_scan_exp

// ---- Fast vectorized Stage 0 (r0 == 4, q0 even, stages >= 2) --------------
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v2.16b, #0
    cbz     x24, Lf0_conj_ready
    adrp    x8, Lconst_sign64@PAGE
    ldr     q2, [x8, Lconst_sign64@PAGEOFF]
Lf0_conj_ready:
    lsl     x13, x12, #4                // q0 * 16
    mov     x8, x19
    add     x9, x8, x13
    add     x10, x9, x13
    add     x11, x10, x13
    mov     x14, x25
    lsr     x15, x12, #1                // q0 / 2 >= 1

.p2align 4
Lf0_loop:
    ld2     {v16.2d, v17.2d}, [x8], #32
    ld2     {v18.2d, v19.2d}, [x9], #32
    ld2     {v20.2d, v21.2d}, [x10], #32
    ld2     {v22.2d, v23.2d}, [x11], #32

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

    fadd    v24.2d, v16.2d, v20.2d
    fadd    v25.2d, v17.2d, v21.2d
    fsub    v26.2d, v16.2d, v20.2d
    fsub    v27.2d, v17.2d, v21.2d
    fadd    v28.2d, v18.2d, v22.2d
    fadd    v29.2d, v19.2d, v23.2d
    fsub    v30.2d, v18.2d, v22.2d
    fsub    v31.2d, v19.2d, v23.2d

    fadd    v16.2d, v24.2d, v28.2d
    fadd    v17.2d, v25.2d, v29.2d
    fsub    v18.2d, v24.2d, v28.2d
    fsub    v19.2d, v25.2d, v29.2d
    fadd    v20.2d, v26.2d, v31.2d
    fsub    v21.2d, v27.2d, v30.2d
    fsub    v22.2d, v26.2d, v31.2d
    fadd    v23.2d, v27.2d, v30.2d

    trn1    v24.2d, v16.2d, v20.2d
    trn1    v25.2d, v17.2d, v21.2d
    st2     {v24.2d, v25.2d}, [x14], #32
    trn1    v26.2d, v18.2d, v22.2d
    trn1    v27.2d, v19.2d, v23.2d
    st2     {v26.2d, v27.2d}, [x14], #32

    trn2    v24.2d, v16.2d, v20.2d
    trn2    v25.2d, v17.2d, v21.2d
    st2     {v24.2d, v25.2d}, [x14], #32
    trn2    v26.2d, v18.2d, v22.2d
    trn2    v27.2d, v19.2d, v23.2d
    st2     {v26.2d, v27.2d}, [x14], #32

    subs    x15, x15, #1
    b.ne    Lf0_loop

    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline
    b       Lstage0_done

// ---- Generic Stage 0 exponent scan + dispatch -----------------------------
Lstage0_scan_exp:
    adrp    x8, Lconst_abs_hi@PAGE
    ldr     q3, [x8, Lconst_abs_hi@PAGEOFF]
    movi    v4.16b, #0
    movi    v5.16b, #0
    mov     x8, x19
    lsr     x9, x23, #1                 // n / 2 pairs
    cbz     x9, Lscan_tail
Lscan_loop:
    ldp     q16, q17, [x8], #32
    and     v24.16b, v16.16b, v3.16b
    and     v25.16b, v17.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
    umax    v5.4s, v5.4s, v25.4s
    subs    x9, x9, #1
    b.ne    Lscan_loop
Lscan_tail:
    tst     x23, #1
    b.eq    Lscan_check
    ldr     q16, [x8]
    and     v24.16b, v16.16b, v3.16b
    umax    v4.4s, v4.4s, v24.4s
Lscan_check:
    umax    v4.4s, v4.4s, v5.4s
    umaxv   s4, v4.4s
    fmov    w8, s4
    mov     w9, #0x70000000
    cmp     w8, w9
    b.hs    Ldecline

    // Prepare Stage 0 scale: 1.0 if stages > 1, else (scale, inv ? -scale : scale).
    ldr     x9, [sp, #112]              // stages
    cmp     x9, #1
    b.eq    Lstage0_single_scale
    fmov    d0, #1.0
    fmov    d1, d0
    b       Lstage0_scalar_dispatch
Lstage0_single_scale:
    ldr     d0, [sp, #120]
    fmov    d1, d0
    cbz     x24, Lstage0_scalar_dispatch
    fneg    d1, d1

Lstage0_scalar_dispatch:
    // d2 = input conj sign multiplier (+1.0 or -1.0)
    fmov    d2, #1.0
    cbz     x24, Lstage0_sign_ok
    fneg    d2, d2
Lstage0_sign_ok:
    udiv    x12, x23, x27               // q0 = n / r0
    lsl     x13, x12, #4                // q0_bytes = q0 * 16
    mov     x8, x19                     // pa
    mov     x14, x25                    // dst_ptr

    cmp     w27, #4
    b.eq    Ls0_r4
    cmp     w27, #2
    b.eq    Ls0_r2
    cmp     w27, #3
    b.eq    Ls0_r3
    b       Ls0_r5

Ls0_r4:
    add     x9, x8, x13
    add     x10, x9, x13
    add     x11, x10, x13
Ls0_r4_k:
    ldp     d16, d17, [x8], #16
    ldp     d18, d19, [x9], #16
    ldp     d20, d21, [x10], #16
    ldp     d22, d23, [x11], #16
    fmul    d17, d17, d2
    fmul    d19, d19, d2
    fmul    d21, d21, d2
    fmul    d23, d23, d2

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
    fadd    d18, d26, d31
    fsub    d19, d27, d30
    fsub    d20, d24, d28
    fsub    d21, d25, d29
    fsub    d22, d26, d31
    fadd    d23, d27, d30

    fmul    d16, d16, d0
    fmul    d17, d17, d1
    fmul    d18, d18, d0
    fmul    d19, d19, d1
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d16, d17, [x14], #16
    stp     d18, d19, [x14], #16
    stp     d20, d21, [x14], #16
    stp     d22, d23, [x14], #16
    subs    x12, x12, #1
    b.ne    Ls0_r4_k
    b       Lstage0_done

Ls0_r2:
    add     x9, x8, x13
Ls0_r2_k:
    ldp     d16, d17, [x8], #16
    ldp     d18, d19, [x9], #16
    fmul    d17, d17, d2
    fmul    d19, d19, d2
    fadd    d20, d16, d18
    fadd    d21, d17, d19
    fsub    d22, d16, d18
    fsub    d23, d17, d19
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d20, d21, [x14], #16
    stp     d22, d23, [x14], #16
    subs    x12, x12, #1
    b.ne    Ls0_r2_k
    b       Lstage0_done

Ls0_r3:
    adrp    x15, Lconst_half@PAGE
    ldr     d3, [x15, Lconst_half@PAGEOFF]
    adrp    x15, Lconst_s3@PAGE
    ldr     d4, [x15, Lconst_s3@PAGEOFF]
    add     x9, x8, x13
    add     x10, x9, x13
Ls0_r3_k:
    ldp     d16, d17, [x8], #16         // x0
    ldp     d18, d19, [x9], #16         // x1
    ldp     d20, d21, [x10], #16        // x2
    fmul    d17, d17, d2
    fmul    d19, d19, d2
    fmul    d21, d21, d2

    fadd    d22, d18, d20               // t1_r
    fadd    d23, d19, d21               // t1_i
    fsub    d24, d18, d20               // t2_r
    fsub    d25, d19, d21               // t2_i

    fadd    d26, d16, d22               // y0_r
    fadd    d27, d17, d23               // y0_i
    fmsub   d28, d22, d3, d16           // m1_r = x0_r - 0.5*t1_r
    fmsub   d29, d23, d3, d17           // m1_i = x0_i - 0.5*t1_i
    fmul    d30, d25, d4                // m2_r = s3 * t2_i
    fmul    d31, d24, d4                // +s3 * t2_r (sub for y1_i, add for y2_i)

    fmul    d26, d26, d0
    fmul    d27, d27, d1
    stp     d26, d27, [x14], #16

    fadd    d18, d28, d30
    fsub    d19, d29, d31
    fmul    d18, d18, d0
    fmul    d19, d19, d1
    stp     d18, d19, [x14], #16

    fsub    d20, d28, d30
    fadd    d21, d29, d31
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    stp     d20, d21, [x14], #16
    subs    x12, x12, #1
    b.ne    Ls0_r3_k
    b       Lstage0_done

Ls0_r5:
    adrp    x15, Lconst_c51@PAGE
    ldr     d3, [x15, Lconst_c51@PAGEOFF]
    adrp    x15, Lconst_c52@PAGE
    ldr     d4, [x15, Lconst_c52@PAGEOFF]
    adrp    x15, Lconst_s51@PAGE
    ldr     d5, [x15, Lconst_s51@PAGEOFF]
    adrp    x15, Lconst_s52@PAGE
    ldr     d6, [x15, Lconst_s52@PAGEOFF]
    add     x9, x8, x13
    add     x10, x9, x13
    add     x11, x10, x13
    add     x15, x11, x13
Ls0_r5_k:
    ldp     d16, d17, [x8], #16         // x0
    ldp     d18, d19, [x9], #16         // x1
    ldp     d20, d21, [x10], #16        // x2
    ldp     d22, d23, [x11], #16        // x3
    ldp     d24, d25, [x15], #16        // x4
    fmul    d17, d17, d2
    fmul    d19, d19, d2
    fmul    d21, d21, d2
    fmul    d23, d23, d2
    fmul    d25, d25, d2

    fadd    d26, d18, d24               // t1_r
    fadd    d27, d19, d25               // t1_i
    fsub    d18, d18, d24               // t3_r
    fsub    d19, d19, d25               // t3_i
    fadd    d28, d20, d22               // t2_r
    fadd    d29, d21, d23               // t2_i
    fsub    d20, d20, d22               // t4_r
    fsub    d21, d21, d23               // t4_i

    // y0 = (x0 + t1 + t2) * (d0, d1)
    fadd    d22, d26, d28
    fadd    d23, d27, d29
    fadd    d22, d16, d22
    fadd    d23, d17, d23
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d22, d23, [x14], #16

    // r1 = x0 + c51*t1 + c52*t2 -> (d22, d23)
    fmadd   d22, d26, d3, d16
    fmadd   d22, d28, d4, d22
    fmadd   d23, d27, d3, d17
    fmadd   d23, d29, d4, d23
    // r2 = x0 + c52*t1 + c51*t2 -> (d24, d25)
    fmadd   d24, d26, d4, d16
    fmadd   d24, d28, d3, d24
    fmadd   d25, d27, d4, d17
    fmadd   d25, d29, d3, d25

    // i1_r = s51*t3_i + s52*t4_i -> d26, i1_neg_i = s51*t3_r + s52*t4_r -> d27
    fmul    d26, d19, d5
    fmadd   d26, d21, d6, d26
    fmul    d27, d18, d5
    fmadd   d27, d20, d6, d27
    // i2_r = s52*t3_i - s51*t4_i -> d28, i2_neg_i = s52*t3_r - s51*t4_r -> d29
    fmul    d28, d19, d6
    fmsub   d28, d21, d5, d28
    fmul    d29, d18, d6
    fmsub   d29, d20, d5, d29

    // y1, y2, y3, y4
    fadd    d30, d22, d26
    fsub    d31, d23, d27
    fmul    d30, d30, d0
    fmul    d31, d31, d1
    stp     d30, d31, [x14], #16

    fadd    d30, d24, d28
    fsub    d31, d25, d29
    fmul    d30, d30, d0
    fmul    d31, d31, d1
    stp     d30, d31, [x14], #16

    fsub    d30, d24, d28
    fadd    d31, d25, d29
    fmul    d30, d30, d0
    fmul    d31, d31, d1
    stp     d30, d31, [x14], #16

    fsub    d30, d22, d26
    fadd    d31, d23, d27
    fmul    d30, d30, d0
    fmul    d31, d31, d1
    stp     d30, d31, [x14], #16

    subs    x12, x12, #1
    b.ne    Ls0_r5_k

// ---- End of Stage 0 -------------------------------------------------------
Lstage0_done:
    ldr     x9, [sp, #112]              // stages
    cmp     x9, #1
    b.eq    Ldone

    // Swap src and dst: x26 holds Stage 0 output, x25 holds next dst.
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8

    mov     x27, x27                    // m = r0
    mov     x28, #1                     // s = 1

Lstage_loop:
    ldr     x9, [sp, #112]              // stages
    cmp     x28, x9
    b.hs    Ldone

    // Set v0 = [sr, sr], v1 = [si, si]: 1.0 unless s + 1 == stages.
    add     x8, x28, #1
    cmp     x8, x9
    b.eq    Lstage_final_scale
    fmov    d0, #1.0
    dup     v0.2d, v0.d[0]
    mov     v1.16b, v0.16b
    b       Lstage_scale_ok
Lstage_final_scale:
    ldr     d0, [sp, #120]
    dup     v0.2d, v0.d[0]
    mov     v1.16b, v0.16b
    cbz     x24, Lstage_scale_ok
    fneg    v1.2d, v1.2d
Lstage_scale_ok:

    add     x8, sp, #80
    ldrb    w19, [x8, x28]              // r = radices[s] (x19 no longer needed!)
    mul     x10, x19, x27               // r * m
    udiv    x16, x23, x10               // q = n / (r * m)
    lsl     x17, x27, #4                // m_bytes = m * 16

    cmp     w19, #4
    b.eq    Lstage_r4
    cmp     w19, #2
    b.eq    Lstage_r2
    cmp     w19, #3
    b.eq    Lstage_r3
    b       Lstage_r5

// ---- Stage radix 4 (m is always even >= 4) --------------------------------
Lstage_r4:
    lsl     x15, x23, #2                // quarter_bytes = (n / 4) * 16 = n * 4
    mov     x8, x26                     // pa = src
    mov     x12, x25                    // d0 = dst
    // q in x16
Lstage_r4_k:
    add     x9, x8, x15
    add     x10, x9, x15
    add     x11, x10, x15
    add     x13, x12, x17
    add     x14, x13, x17
    add     x4, x14, x17
    mov     x0, x20                     // w1
    add     x1, x0, x17                 // w2
    add     x2, x1, x17                 // w3
    lsr     x3, x27, #1                 // j_cnt = m / 2 >= 2
.p2align 4
Lstage_r4_j:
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

    fsub    v26.2d, v18.2d, v22.2d
    fsub    v27.2d, v19.2d, v23.2d
    fmul    v26.2d, v26.2d, v0.2d
    fmul    v27.2d, v27.2d, v1.2d
    st2     {v26.2d, v27.2d}, [x14], #32

    fadd    v28.2d, v20.2d, v25.2d
    fsub    v29.2d, v21.2d, v24.2d
    fmul    v28.2d, v28.2d, v0.2d
    fmul    v29.2d, v29.2d, v1.2d
    st2     {v28.2d, v29.2d}, [x13], #32

    fsub    v20.2d, v20.2d, v25.2d
    fadd    v21.2d, v21.2d, v24.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    st2     {v20.2d, v21.2d}, [x4], #32

    subs    x3, x3, #1
    b.ne    Lstage_r4_j

    mov     x12, x4                     // x12 = d0 + 4*m_bytes
    subs    x16, x16, #1
    b.ne    Lstage_r4_k

    add     x20, x20, x17
    add     x20, x20, x17, lsl #1       // twp += 3 * m_bytes
    b       Lstage_next

// ---- Stage radix 2 (m is always even >= 4) --------------------------------
Lstage_r2:
    lsl     x15, x23, #3                // half_bytes = (n / 2) * 16 = n * 8
    mov     x8, x26                     // pa = src
    mov     x12, x25                    // d0 = dst
Lstage_r2_k:
    add     x9, x8, x15
    add     x13, x12, x17
    mov     x0, x20                     // w1
    lsr     x3, x27, #1                 // j_cnt = m / 2 >= 2
.p2align 4
Lstage_r2_j:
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
    b.ne    Lstage_r2_j

    mov     x12, x13
    subs    x16, x16, #1
    b.ne    Lstage_r2_k

    add     x20, x20, x17               // twp += m_bytes
    b       Lstage_next

// ---- Stage radix 3 (m >= 2, even or odd) ----------------------------------
Lstage_r3:
    adrp    x0, Lconst_half@PAGE
    ldr     d2, [x0, Lconst_half@PAGEOFF]
    dup     v2.2d, v2.d[0]
    adrp    x0, Lconst_s3@PAGE
    ldr     d3, [x0, Lconst_s3@PAGEOFF]
    dup     v3.2d, v3.d[0]

    mul     x15, x16, x17               // q_m_bytes = (n / 3) * 16
    mov     x8, x26                     // pa = src
    mov     x12, x25                    // d0 = dst

Lstage_r3_k:
    add     x9, x8, x15                 // pb
    add     x10, x9, x15                // pc
    add     x13, x12, x17               // d1
    add     x14, x13, x17               // d2
    mov     x0, x20                     // w1
    add     x1, x0, x17                 // w2
    lsr     x3, x27, #1                 // pairs = m / 2
    cbz     x3, Lstage_r3_tail

.p2align 4
Lstage_r3_j:
    ld2     {v16.2d, v17.2d}, [x8], #32         // x0
    ld2     {v18.2d, v19.2d}, [x9], #32         // b0
    ld2     {v20.2d, v21.2d}, [x10], #32        // c0

    ld2     {v24.2d, v25.2d}, [x0], #32
    fmul    v26.2d, v18.2d, v24.2d
    fmul    v27.2d, v18.2d, v25.2d
    fmls    v26.2d, v19.2d, v25.2d
    fmla    v27.2d, v19.2d, v24.2d              // x1 in (v26, v27)

    ld2     {v24.2d, v25.2d}, [x1], #32
    fmul    v28.2d, v20.2d, v24.2d
    fmul    v29.2d, v20.2d, v25.2d
    fmls    v28.2d, v21.2d, v25.2d
    fmla    v29.2d, v21.2d, v24.2d              // x2 in (v28, v29)

    fadd    v18.2d, v26.2d, v28.2d              // t1_r
    fadd    v19.2d, v27.2d, v29.2d              // t1_i
    fsub    v20.2d, v26.2d, v28.2d              // t2_r
    fsub    v21.2d, v27.2d, v29.2d              // t2_i

    fadd    v22.2d, v16.2d, v18.2d              // y0_r
    fadd    v23.2d, v17.2d, v19.2d              // y0_i
    fmul    v22.2d, v22.2d, v0.2d
    fmul    v23.2d, v23.2d, v1.2d
    st2     {v22.2d, v23.2d}, [x12], #32

    mov     v24.16b, v16.16b
    mov     v25.16b, v17.16b
    fmls    v24.2d, v18.2d, v2.2d               // m1_r = x0_r - 0.5*t1_r
    fmls    v25.2d, v19.2d, v2.2d               // m1_i = x0_i - 0.5*t1_i
    fmul    v26.2d, v21.2d, v3.2d               // m2_r = s3 * t2_i
    fmul    v27.2d, v20.2d, v3.2d               // -m2_i = s3 * t2_r

    fadd    v28.2d, v24.2d, v26.2d
    fsub    v29.2d, v25.2d, v27.2d
    fmul    v28.2d, v28.2d, v0.2d
    fmul    v29.2d, v29.2d, v1.2d
    st2     {v28.2d, v29.2d}, [x13], #32

    fsub    v30.2d, v24.2d, v26.2d
    fadd    v31.2d, v25.2d, v27.2d
    fmul    v30.2d, v30.2d, v0.2d
    fmul    v31.2d, v31.2d, v1.2d
    st2     {v30.2d, v31.2d}, [x14], #32

    subs    x3, x3, #1
    b.ne    Lstage_r3_j

Lstage_r3_tail:
    tst     x27, #1
    b.eq    Lstage_r3_next_k
    ldp     d16, d17, [x8], #16
    ldp     d18, d19, [x9]
    ldp     d20, d21, [x10]
    ldp     d24, d25, [x0]
    fmul    d26, d18, d24
    fmul    d27, d18, d25
    fmsub   d26, d19, d25, d26
    fmadd   d27, d19, d24, d27
    ldp     d24, d25, [x1]
    fmul    d28, d20, d24
    fmul    d29, d20, d25
    fmsub   d28, d21, d25, d28
    fmadd   d29, d21, d24, d29

    fadd    d18, d26, d28
    fadd    d19, d27, d29
    fsub    d20, d26, d28
    fsub    d21, d27, d29

    fadd    d22, d16, d18
    fadd    d23, d17, d19
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d22, d23, [x12]

    fmsub   d24, d18, d2, d16
    fmsub   d25, d19, d2, d17
    fmul    d26, d21, d3
    fmul    d27, d20, d3

    fadd    d28, d24, d26
    fsub    d29, d25, d27
    fmul    d28, d28, d0
    fmul    d29, d29, d1
    stp     d28, d29, [x13]

    fsub    d30, d24, d26
    fadd    d31, d25, d27
    fmul    d30, d30, d0
    fmul    d31, d31, d1
    stp     d30, d31, [x14], #16

Lstage_r3_next_k:
    mov     x12, x14
    subs    x16, x16, #1
    b.ne    Lstage_r3_k

    add     x20, x20, x17, lsl #1       // twp += 2 * m_bytes
    b       Lstage_next

// ---- Stage radix 5 (m >= 2, even or odd) ----------------------------------
Lstage_r5:
    adrp    x0, Lconst_c51@PAGE
    ldr     d2, [x0, Lconst_c51@PAGEOFF]
    dup     v2.2d, v2.d[0]
    adrp    x0, Lconst_c52@PAGE
    ldr     d3, [x0, Lconst_c52@PAGEOFF]
    dup     v3.2d, v3.d[0]
    adrp    x0, Lconst_s51@PAGE
    ldr     d4, [x0, Lconst_s51@PAGEOFF]
    dup     v4.2d, v4.d[0]
    adrp    x0, Lconst_s52@PAGE
    ldr     d5, [x0, Lconst_s52@PAGEOFF]
    dup     v5.2d, v5.d[0]

    mul     x15, x16, x17               // q_m_bytes = (n / 5) * 16
    mov     x8, x26                     // pa = src
    mov     x12, x25                    // d0 = dst

Lstage_r5_k:
    add     x9, x8, x15                 // pb
    add     x10, x9, x15                // pc
    add     x11, x10, x15               // pd
    add     x4, x11, x15                // pe

    add     x13, x12, x17               // d1
    add     x14, x13, x17               // d2
    add     x5, x14, x17                // d3
    add     x6, x5, x17                 // d4

    mov     x0, x20                     // w1
    add     x1, x0, x17                 // w2
    add     x2, x1, x17                 // w3
    add     x7, x2, x17                 // w4
    lsr     x3, x27, #1                 // pairs = m / 2
    cbz     x3, Lstage_r5_tail

.p2align 4
Lstage_r5_j:
    ld2     {v16.2d, v17.2d}, [x8], #32         // x0

    ld2     {v18.2d, v19.2d}, [x9], #32         // b0
    ld2     {v6.2d, v7.2d}, [x0], #32
    fmul    v20.2d, v18.2d, v6.2d
    fmul    v21.2d, v18.2d, v7.2d
    fmls    v20.2d, v19.2d, v7.2d
    fmla    v21.2d, v19.2d, v6.2d               // x1 in (v20, v21)

    ld2     {v18.2d, v19.2d}, [x10], #32        // c0
    ld2     {v6.2d, v7.2d}, [x1], #32
    fmul    v22.2d, v18.2d, v6.2d
    fmul    v23.2d, v18.2d, v7.2d
    fmls    v22.2d, v19.2d, v7.2d
    fmla    v23.2d, v19.2d, v6.2d               // x2 in (v22, v23)

    ld2     {v18.2d, v19.2d}, [x11], #32        // d0
    ld2     {v6.2d, v7.2d}, [x2], #32
    fmul    v24.2d, v18.2d, v6.2d
    fmul    v25.2d, v18.2d, v7.2d
    fmls    v24.2d, v19.2d, v7.2d
    fmla    v25.2d, v19.2d, v6.2d               // x3 in (v24, v25)

    ld2     {v18.2d, v19.2d}, [x4], #32         // e0
    ld2     {v6.2d, v7.2d}, [x7], #32
    fmul    v26.2d, v18.2d, v6.2d
    fmul    v27.2d, v18.2d, v7.2d
    fmls    v26.2d, v19.2d, v7.2d
    fmla    v27.2d, v19.2d, v6.2d               // x4 in (v26, v27)

    fadd    v28.2d, v20.2d, v26.2d              // t1_r
    fadd    v29.2d, v21.2d, v27.2d              // t1_i
    fsub    v20.2d, v20.2d, v26.2d              // t3_r
    fsub    v21.2d, v21.2d, v27.2d              // t3_i
    fadd    v30.2d, v22.2d, v24.2d              // t2_r
    fadd    v31.2d, v23.2d, v25.2d              // t2_i
    fsub    v22.2d, v22.2d, v24.2d              // t4_r
    fsub    v23.2d, v23.2d, v25.2d              // t4_i

    fadd    v18.2d, v28.2d, v30.2d
    fadd    v19.2d, v29.2d, v31.2d
    fadd    v18.2d, v16.2d, v18.2d
    fadd    v19.2d, v17.2d, v19.2d
    fmul    v18.2d, v18.2d, v0.2d
    fmul    v19.2d, v19.2d, v1.2d
    st2     {v18.2d, v19.2d}, [x12], #32

    mov     v24.16b, v16.16b
    mov     v25.16b, v17.16b
    fmla    v24.2d, v28.2d, v2.2d
    fmla    v25.2d, v29.2d, v2.2d
    fmla    v24.2d, v30.2d, v3.2d
    fmla    v25.2d, v31.2d, v3.2d               // r1

    mov     v26.16b, v16.16b
    mov     v27.16b, v17.16b
    fmla    v26.2d, v28.2d, v3.2d
    fmla    v27.2d, v29.2d, v3.2d
    fmla    v26.2d, v30.2d, v2.2d
    fmla    v27.2d, v31.2d, v2.2d               // r2

    fmul    v28.2d, v21.2d, v4.2d
    fmla    v28.2d, v23.2d, v5.2d               // i1_r
    fmul    v29.2d, v20.2d, v4.2d
    fmla    v29.2d, v22.2d, v5.2d               // i1_neg_i

    fmul    v30.2d, v21.2d, v5.2d
    fmls    v30.2d, v23.2d, v4.2d               // i2_r
    fmul    v31.2d, v20.2d, v5.2d
    fmls    v31.2d, v22.2d, v4.2d               // i2_neg_i

    fadd    v16.2d, v24.2d, v28.2d
    fsub    v17.2d, v25.2d, v29.2d
    fmul    v16.2d, v16.2d, v0.2d
    fmul    v17.2d, v17.2d, v1.2d
    st2     {v16.2d, v17.2d}, [x13], #32

    fsub    v18.2d, v24.2d, v28.2d
    fadd    v19.2d, v25.2d, v29.2d
    fmul    v18.2d, v18.2d, v0.2d
    fmul    v19.2d, v19.2d, v1.2d
    st2     {v18.2d, v19.2d}, [x6], #32

    fadd    v20.2d, v26.2d, v30.2d
    fsub    v21.2d, v27.2d, v31.2d
    fmul    v20.2d, v20.2d, v0.2d
    fmul    v21.2d, v21.2d, v1.2d
    st2     {v20.2d, v21.2d}, [x14], #32

    fsub    v22.2d, v26.2d, v30.2d
    fadd    v23.2d, v27.2d, v31.2d
    fmul    v22.2d, v22.2d, v0.2d
    fmul    v23.2d, v23.2d, v1.2d
    st2     {v22.2d, v23.2d}, [x5], #32

    subs    x3, x3, #1
    b.ne    Lstage_r5_j

Lstage_r5_tail:
    tst     x27, #1
    b.eq    Lstage_r5_next_k
    ldp     d16, d17, [x8], #16
    ldp     d18, d19, [x9]
    ldp     d6, d7, [x0]
    fmul    d20, d18, d6
    fmul    d21, d18, d7
    fmsub   d20, d19, d7, d20
    fmadd   d21, d19, d6, d21

    ldp     d18, d19, [x10]
    ldp     d6, d7, [x1]
    fmul    d22, d18, d6
    fmul    d23, d18, d7
    fmsub   d22, d19, d7, d22
    fmadd   d23, d19, d6, d23

    ldp     d18, d19, [x11]
    ldp     d6, d7, [x2]
    fmul    d24, d18, d6
    fmul    d25, d18, d7
    fmsub   d24, d19, d7, d24
    fmadd   d25, d19, d6, d25

    ldp     d18, d19, [x4]
    ldp     d6, d7, [x7]
    fmul    d26, d18, d6
    fmul    d27, d18, d7
    fmsub   d26, d19, d7, d26
    fmadd   d27, d19, d6, d27

    fadd    d28, d20, d26
    fadd    d29, d21, d27
    fsub    d20, d20, d26
    fsub    d21, d21, d27
    fadd    d30, d22, d24
    fadd    d31, d23, d25
    fsub    d22, d22, d24
    fsub    d23, d23, d25

    fadd    d18, d28, d30
    fadd    d19, d29, d31
    fadd    d18, d16, d18
    fadd    d19, d17, d19
    fmul    d18, d18, d0
    fmul    d19, d19, d1
    stp     d18, d19, [x12]

    fmadd   d24, d28, d2, d16
    fmadd   d24, d30, d3, d24
    fmadd   d25, d29, d2, d17
    fmadd   d25, d31, d3, d25

    fmadd   d26, d28, d3, d16
    fmadd   d26, d30, d2, d26
    fmadd   d27, d29, d3, d17
    fmadd   d27, d31, d2, d27

    fmul    d28, d21, d4
    fmadd   d28, d23, d5, d28
    fmul    d29, d20, d4
    fmadd   d29, d22, d5, d29

    fmul    d30, d21, d5
    fmsub   d30, d23, d4, d30
    fmul    d31, d20, d5
    fmsub   d31, d22, d4, d31

    fadd    d16, d24, d28
    fsub    d17, d25, d29
    fmul    d16, d16, d0
    fmul    d17, d17, d1
    stp     d16, d17, [x13]

    fsub    d18, d24, d28
    fadd    d19, d25, d29
    fmul    d18, d18, d0
    fmul    d19, d19, d1
    stp     d18, d19, [x6], #16

    fadd    d20, d26, d30
    fsub    d21, d27, d31
    fmul    d20, d20, d0
    fmul    d21, d21, d1
    stp     d20, d21, [x14]

    fsub    d22, d26, d30
    fadd    d23, d27, d31
    fmul    d22, d22, d0
    fmul    d23, d23, d1
    stp     d22, d23, [x5]

Lstage_r5_next_k:
    mov     x12, x6
    subs    x16, x16, #1
    b.ne    Lstage_r5_k

    add     x20, x20, x17, lsl #2       // twp += 4 * m_bytes

Lstage_next:
    mul     x27, x27, x19               // m *= r
    mov     x8, x26
    mov     x26, x25
    mov     x25, x8
    add     x28, x28, #1
    b       Lstage_loop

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
