// size_t fmax_reduce_f64(const double *x, double *result, size_t n);
//
// x0 = x, x1 = result, x2 = n (at least 1). Writes to *result the largest
// element that is not a NaN, and a NaN only if every element is one:
// np.fmax.reduce(x). Returns 0, or -1 (HK_KERNEL_DECLINED) if x holds a
// signalling NaN.
//
// `fmaxnm` is the IEEE maxNum: a quiet NaN against a number gives the number,
// and a signalling NaN operand sets FPSR.IOC (bit 0) while quiet NaNs and
// numbers never do.
//
// Signalling NaN detection splits by size:
//   - n = 1: direct integer bit test on x[0].
//   - n = 2..128: avoids the ~10 ns cost of reading FPSR twice by screening
//     the top 16-bit halfword of each double in NEON: `(top16 << 1) + 0x0020`
//     is below `0x0010` iff the element is a signalling NaN or an infinity
//     (finite values are >= 0x0020, quiet NaNs are in [0x0010, 0x001f]). Only
//     when that minimum is below 0x0010 does a scalar scan confirm whether a
//     signalling NaN is present.
//   - n >= 129: every element enters at least one `fmaxnm`, so reading FPSR
//     on entry and exit catches any signalling NaN with zero instructions
//     added to the reduction loop. A pre-existing IOC bit is cleared before
//     running and restored on return.
//
// This kernel takes the elements in another order, and some of them twice.
// That gives NumPy's bits only within the spec's domain, which the caller
// guarantees:
//   - a zero maximum has no -0.0 beside it (fmaxnm gives +0.0 for +0.0 and
//     -0.0 in either order anyway);
//   - an all-NaN run has one bit pattern, so whichever NaN survives is it
//     (two quiet NaNs give the first operand; FPCR.DN is clear on macOS).

// Screen eight vectors of doubles (16 elements) into v29.8h (minimum of
// `(top16 << 1) + 0x0020`, with v28.8h = 0x0020). Clobbers v24..v27.
.macro SCREEN16 a, b, c, d, e, f, g, h, first=0
    uzp2    v24.4s, \a\().4s, \b\().4s
    uzp2    v25.4s, \c\().4s, \d\().4s
    uzp2    v26.4s, \e\().4s, \f\().4s
    uzp2    v27.4s, \g\().4s, \h\().4s
    uzp2    v24.8h, v24.8h, v25.8h
    uzp2    v26.8h, v26.8h, v27.8h
    add     v24.8h, v24.8h, v24.8h
    add     v26.8h, v26.8h, v26.8h
    add     v24.8h, v24.8h, v28.8h
    add     v26.8h, v26.8h, v28.8h
.if \first
    umin    v29.8h, v24.8h, v26.8h
.else
    umin    v24.8h, v24.8h, v26.8h
    umin    v29.8h, v29.8h, v24.8h
.endif
.endm

.text
.globl _fmax_reduce_f64
.p2align 2
_fmax_reduce_f64:
    add     x5, x0, x2, lsl #3          // end of the array
    sub     x3, x2, #1
    cmp     x3, #128
    b.hs    Lbig
    movi    v28.8h, #0x20
    cmp     x3, #32
    b.hs    Lmid
    tbnz    x3, #4, L17to32
    tbnz    x3, #3, L9to16
    tbnz    x3, #2, L5to8
    cbz     x3, Lone
    // 2..4
    ldr     q0, [x0]
    ldur    q1, [x5, #-16]
    uzp2    v24.4s, v0.4s, v1.4s
    fmaxnm  v0.2d, v0.2d, v1.2d
    uzp2    v24.8h, v24.8h, v24.8h
    fmaxnmp d0, v0.2d
    add     v24.8h, v24.8h, v24.8h
    add     v29.8h, v24.8h, v28.8h
    b       Lfinish_small

Lone:
    ldr     x9, [x0]
    and     x10, x9, #0x7fffffffffffffff
    movz    x11, #0x7ff0, lsl #48
    sub     x10, x10, x11
    cbz     x10, Lone_ok                // +/-Inf
    lsr     x10, x10, #51
    cbz     x10, Lone_decline           // 1 <= mag - Inf < 2^51 -> signalling NaN
Lone_ok:
    str     x9, [x1]
    mov     x0, #0
    ret
Lone_decline:
    mov     x0, #-1
    ret

L5to8:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x5, #-32]
    uzp2    v24.4s, v0.4s, v1.4s
    uzp2    v25.4s, v2.4s, v3.4s
    fmaxnm  v0.2d, v0.2d, v1.2d
    fmaxnm  v2.2d, v2.2d, v3.2d
    uzp2    v24.8h, v24.8h, v25.8h
    fmaxnm  v0.2d, v0.2d, v2.2d
    add     v24.8h, v24.8h, v24.8h
    fmaxnmp d0, v0.2d
    add     v29.8h, v24.8h, v28.8h
    b       Lfinish_small

L9to16:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x5, #-64]
    ldp     q6, q7, [x5, #-32]
    SCREEN16 v0, v1, v2, v3, v4, v5, v6, v7, 1
    fmaxnm  v0.2d, v0.2d, v1.2d
    fmaxnm  v2.2d, v2.2d, v3.2d
    fmaxnm  v4.2d, v4.2d, v5.2d
    fmaxnm  v6.2d, v6.2d, v7.2d
    fmaxnm  v0.2d, v0.2d, v2.2d
    fmaxnm  v4.2d, v4.2d, v6.2d
    fmaxnm  v0.2d, v0.2d, v4.2d
    fmaxnmp d0, v0.2d
    b       Lfinish_small

L17to32:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x5, #-128]
    ldp     q18, q19, [x5, #-96]
    ldp     q20, q21, [x5, #-64]
    ldp     q22, q23, [x5, #-32]
    SCREEN16 v0, v1, v2, v3, v4, v5, v6, v7, 1
    b       Lfold16_small

Lmid:
    // 33..128: screen each 16-element step in NEON; keep x0 for cold scan.
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    SCREEN16 v0, v1, v2, v3, v4, v5, v6, v7, 1
    add     x6, x0, #128
    sub     x4, x5, #128
    cmp     x6, x4
    b.hs    Lmid_last
Lmid_loop:
    ldp     q16, q17, [x6]
    ldp     q18, q19, [x6, #32]
    ldp     q20, q21, [x6, #64]
    ldp     q22, q23, [x6, #96]
    add     x6, x6, #128
    fmaxnm  v0.2d, v0.2d, v16.2d
    fmaxnm  v1.2d, v1.2d, v17.2d
    fmaxnm  v2.2d, v2.2d, v18.2d
    fmaxnm  v3.2d, v3.2d, v19.2d
    fmaxnm  v4.2d, v4.2d, v20.2d
    fmaxnm  v5.2d, v5.2d, v21.2d
    fmaxnm  v6.2d, v6.2d, v22.2d
    fmaxnm  v7.2d, v7.2d, v23.2d
    SCREEN16 v16, v17, v18, v19, v20, v21, v22, v23
    cmp     x6, x4
    b.lo    Lmid_loop
Lmid_last:
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
Lfold16_small:
    SCREEN16 v16, v17, v18, v19, v20, v21, v22, v23
    fmaxnm  v0.2d, v0.2d, v16.2d
    fmaxnm  v1.2d, v1.2d, v17.2d
    fmaxnm  v2.2d, v2.2d, v18.2d
    fmaxnm  v3.2d, v3.2d, v19.2d
    fmaxnm  v4.2d, v4.2d, v20.2d
    fmaxnm  v5.2d, v5.2d, v21.2d
    fmaxnm  v6.2d, v6.2d, v22.2d
    fmaxnm  v7.2d, v7.2d, v23.2d
    fmaxnm  v0.2d, v0.2d, v1.2d
    fmaxnm  v2.2d, v2.2d, v3.2d
    fmaxnm  v4.2d, v4.2d, v5.2d
    fmaxnm  v6.2d, v6.2d, v7.2d
    fmaxnm  v0.2d, v0.2d, v2.2d
    fmaxnm  v4.2d, v4.2d, v6.2d
    fmaxnm  v0.2d, v0.2d, v4.2d
    fmaxnmp d0, v0.2d
Lfinish_small:
    str     d0, [x1]
    uminv   h29, v29.8h
    umov    w10, v29.h[0]
    cmp     w10, #0x10
    b.lo    Lcheck_snan
    mov     x0, #0
    ret

    // Cold path for n = 2..128 when an infinity or signalling NaN was seen.
Lcheck_snan:
    movz    x11, #0x7ff0, lsl #48
Lcheck_loop:
    ldr     x9, [x0], #8
    and     x10, x9, #0x7fffffffffffffff
    sub     x10, x10, x11
    cbz     x10, Lcheck_next            // +/-Inf
    lsr     x10, x10, #51
    cbz     x10, Lone_decline           // signalling NaN
Lcheck_next:
    cmp     x0, x5
    b.lo    Lcheck_loop
    mov     x0, #0
    ret

Lbig:
    // 129..: use FPSR.IOC so Lloop stays untouched.
    mrs     x9, fpsr
    tbnz    x9, #0, Lclear_ioc
Lclean_ioc:
    // Eight accumulators v0..v7 start as the first 16 elements.
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #128
    sub     x4, x5, #128                // start of the last step
    cmp     x0, x4
    b.hs    Llast
Lloop:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    add     x0, x0, #128
    fmaxnm  v0.2d, v0.2d, v16.2d
    fmaxnm  v1.2d, v1.2d, v17.2d
    fmaxnm  v2.2d, v2.2d, v18.2d
    fmaxnm  v3.2d, v3.2d, v19.2d
    fmaxnm  v4.2d, v4.2d, v20.2d
    fmaxnm  v5.2d, v5.2d, v21.2d
    fmaxnm  v6.2d, v6.2d, v22.2d
    fmaxnm  v7.2d, v7.2d, v23.2d
    cmp     x0, x4
    b.lo    Lloop
Llast:
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
    // v0..v7 and v16..v23 to one value.
    fmaxnm  v0.2d, v0.2d, v16.2d
    fmaxnm  v1.2d, v1.2d, v17.2d
    fmaxnm  v2.2d, v2.2d, v18.2d
    fmaxnm  v3.2d, v3.2d, v19.2d
    fmaxnm  v4.2d, v4.2d, v20.2d
    fmaxnm  v5.2d, v5.2d, v21.2d
    fmaxnm  v6.2d, v6.2d, v22.2d
    fmaxnm  v7.2d, v7.2d, v23.2d
    fmaxnm  v0.2d, v0.2d, v1.2d
    fmaxnm  v2.2d, v2.2d, v3.2d
    fmaxnm  v4.2d, v4.2d, v5.2d
    fmaxnm  v6.2d, v6.2d, v7.2d
    fmaxnm  v0.2d, v0.2d, v2.2d
    fmaxnm  v4.2d, v4.2d, v6.2d
    fmaxnm  v0.2d, v0.2d, v4.2d
    fmaxnmp d0, v0.2d
    str     d0, [x1]
    mrs     x10, fpsr
    orr     x11, x9, x10
    tbnz    x11, #0, Lslow_exit
    mov     x0, #0
    ret
Lclear_ioc:
    bic     x10, x9, #1
    msr     fpsr, x10
    b       Lclean_ioc
Lslow_exit:
    msr     fpsr, x9
    tst     x10, #1
    csetm   x0, ne
    ret
