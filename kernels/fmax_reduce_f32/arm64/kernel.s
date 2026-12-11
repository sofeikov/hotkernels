// size_t fmax_reduce_f32(const float *x, float *result, size_t n);
//
// x0 = x, x1 = result, x2 = n (at least 1). Writes to *result the largest
// element that is not a NaN, and a NaN only if every element is one:
// np.fmax.reduce(x). Returns 0, or -1 (HK_KERNEL_DECLINED) if x holds a
// signalling NaN.
//
// fmax_reduce_f64 for float32: four lanes to a vector where that kernel has
// two. Signalling NaN detection splits by size:
//   - n = 1: direct 32-bit integer test on x[0].
//   - n = 2..256: NEON top-halfword screen `(top16 << 1) + 0x0100 < 0x0080`
//     (signalling NaN or infinity only; finite >= 0x0100, quiet NaN in
//     [0x0080, 0x00fe]), confirmed by a scalar scan on hit.
//   - n >= 257: FPSR.IOC checked on entry and exit, zero instructions added
//     to Lloop.

// Screen eight vectors of floats (32 elements) into v29.8h (minimum of
// `(top16 << 1) + 0x0100`, with v28.8h = 0x0100). Clobbers v24..v27.
.macro SCREEN32 a, b, c, d, e, f, g, h, first=0
    uzp2    v24.8h, \a\().8h, \b\().8h
    uzp2    v25.8h, \c\().8h, \d\().8h
    uzp2    v26.8h, \e\().8h, \f\().8h
    uzp2    v27.8h, \g\().8h, \h\().8h
    add     v24.8h, v24.8h, v24.8h
    add     v25.8h, v25.8h, v25.8h
    add     v26.8h, v26.8h, v26.8h
    add     v27.8h, v27.8h, v27.8h
    add     v24.8h, v24.8h, v28.8h
    add     v25.8h, v25.8h, v28.8h
    add     v26.8h, v26.8h, v28.8h
    add     v27.8h, v27.8h, v28.8h
    umin    v24.8h, v24.8h, v25.8h
    umin    v26.8h, v26.8h, v27.8h
.if \first
    umin    v29.8h, v24.8h, v26.8h
.else
    umin    v24.8h, v24.8h, v26.8h
    umin    v29.8h, v29.8h, v24.8h
.endif
.endm

.text
.globl _fmax_reduce_f32
.p2align 2
_fmax_reduce_f32:
    add     x5, x0, x2, lsl #2          // end of the array
    sub     x3, x2, #1
    cmp     x3, #256
    b.hs    Lbig
    movi    v28.8h, #1, lsl #8          // 0x0100 in every lane
    cmp     x3, #64
    b.hs    Lmid
    tbnz    x3, #5, L33to64
    tbnz    x3, #4, L17to32
    tbnz    x3, #3, L9to16
    tbnz    x3, #2, L5to8
    cbz     x3, Lone
    // 2..4 (8-byte loads into d0, d1: lanes 0..3 of v24.4h hold the 4 top16s)
    ldr     d0, [x0]
    ldur    d1, [x5, #-8]
    uzp2    v24.4h, v0.4h, v1.4h
    fmaxnm  v0.2s, v0.2s, v1.2s
    add     v24.4h, v24.4h, v24.4h
    fmaxnmp s0, v0.2s
    add     v24.4h, v24.4h, v28.4h
    str     s0, [x1]
    uminv   h24, v24.4h
    umov    w10, v24.h[0]
    cmp     w10, #0x80
    b.lo    Lcheck_snan
    mov     x0, #0
    ret

Lone:
    ldr     w9, [x0]
    and     w10, w9, #0x7fffffff
    movz    w11, #0x7f80, lsl #16
    sub     w10, w10, w11
    cbz     w10, Lone_ok                // +/-Inf
    lsr     w10, w10, #22
    cbz     w10, Lone_decline           // 1 <= mag - Inf < 2^22 -> signalling NaN
Lone_ok:
    str     w9, [x1]
    mov     x0, #0
    ret
Lone_decline:
    mov     x0, #-1
    ret

L5to8:
    ldr     q0, [x0]
    ldur    q1, [x5, #-16]
    uzp2    v24.8h, v0.8h, v1.8h
    fmaxnm  v0.4s, v0.4s, v1.4s
    add     v24.8h, v24.8h, v24.8h
    fmaxnmv s0, v0.4s
    add     v29.8h, v24.8h, v28.8h
    b       Lfinish_small

L9to16:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x5, #-32]
    uzp2    v24.8h, v0.8h, v1.8h
    uzp2    v25.8h, v2.8h, v3.8h
    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    add     v24.8h, v24.8h, v24.8h
    add     v25.8h, v25.8h, v25.8h
    add     v24.8h, v24.8h, v28.8h
    add     v25.8h, v25.8h, v28.8h
    fmaxnm  v0.4s, v0.4s, v2.4s
    umin    v29.8h, v24.8h, v25.8h
    fmaxnmv s0, v0.4s
    b       Lfinish_small

L17to32:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x5, #-64]
    ldp     q6, q7, [x5, #-32]
    SCREEN32 v0, v1, v2, v3, v4, v5, v6, v7, 1
    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fmaxnm  v0.4s, v0.4s, v2.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnm  v0.4s, v0.4s, v4.4s
    fmaxnmv s0, v0.4s
    b       Lfinish_small

L33to64:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x5, #-128]
    ldp     q18, q19, [x5, #-96]
    ldp     q20, q21, [x5, #-64]
    ldp     q22, q23, [x5, #-32]
    SCREEN32 v0, v1, v2, v3, v4, v5, v6, v7, 1
    b       Lfold_small

Lmid:
    // 65..256: screen each 32-element step in NEON; keep x0 for cold scan.
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    SCREEN32 v0, v1, v2, v3, v4, v5, v6, v7, 1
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
    fmaxnm  v0.4s, v0.4s, v16.4s
    fmaxnm  v1.4s, v1.4s, v17.4s
    fmaxnm  v2.4s, v2.4s, v18.4s
    fmaxnm  v3.4s, v3.4s, v19.4s
    fmaxnm  v4.4s, v4.4s, v20.4s
    fmaxnm  v5.4s, v5.4s, v21.4s
    fmaxnm  v6.4s, v6.4s, v22.4s
    fmaxnm  v7.4s, v7.4s, v23.4s
    SCREEN32 v16, v17, v18, v19, v20, v21, v22, v23
    cmp     x6, x4
    b.lo    Lmid_loop
Lmid_last:
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
Lfold_small:
    SCREEN32 v16, v17, v18, v19, v20, v21, v22, v23
    fmaxnm  v0.4s, v0.4s, v16.4s
    fmaxnm  v1.4s, v1.4s, v17.4s
    fmaxnm  v2.4s, v2.4s, v18.4s
    fmaxnm  v3.4s, v3.4s, v19.4s
    fmaxnm  v4.4s, v4.4s, v20.4s
    fmaxnm  v5.4s, v5.4s, v21.4s
    fmaxnm  v6.4s, v6.4s, v22.4s
    fmaxnm  v7.4s, v7.4s, v23.4s
    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fmaxnm  v0.4s, v0.4s, v2.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnm  v0.4s, v0.4s, v4.4s
    fmaxnmv s0, v0.4s
Lfinish_small:
    str     s0, [x1]
    uminv   h29, v29.8h
    umov    w10, v29.h[0]
    cmp     w10, #0x80
    b.lo    Lcheck_snan
    mov     x0, #0
    ret

    // Cold path for n = 2..256 when an infinity or signalling NaN was seen.
Lcheck_snan:
    movz    w11, #0x7f80, lsl #16
Lcheck_loop:
    ldr     w9, [x0], #4
    and     w10, w9, #0x7fffffff
    sub     w10, w10, w11
    cbz     w10, Lcheck_next            // +/-Inf
    lsr     w10, w10, #22
    cbz     w10, Lone_decline           // signalling NaN
Lcheck_next:
    cmp     x0, x5
    b.lo    Lcheck_loop
    mov     x0, #0
    ret

Lbig:
    // 257..: use FPSR.IOC so Lloop stays untouched.
    mrs     x9, fpsr
    tbnz    x9, #0, Lclear_ioc
Lclean_ioc:
    // Eight accumulators v0..v7 start as the first 32 elements.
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
    fmaxnm  v0.4s, v0.4s, v16.4s
    fmaxnm  v1.4s, v1.4s, v17.4s
    fmaxnm  v2.4s, v2.4s, v18.4s
    fmaxnm  v3.4s, v3.4s, v19.4s
    fmaxnm  v4.4s, v4.4s, v20.4s
    fmaxnm  v5.4s, v5.4s, v21.4s
    fmaxnm  v6.4s, v6.4s, v22.4s
    fmaxnm  v7.4s, v7.4s, v23.4s
    cmp     x0, x4
    b.lo    Lloop
Llast:
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
    // v0..v7 and v16..v23 to one value.
    fmaxnm  v0.4s, v0.4s, v16.4s
    fmaxnm  v1.4s, v1.4s, v17.4s
    fmaxnm  v2.4s, v2.4s, v18.4s
    fmaxnm  v3.4s, v3.4s, v19.4s
    fmaxnm  v4.4s, v4.4s, v20.4s
    fmaxnm  v5.4s, v5.4s, v21.4s
    fmaxnm  v6.4s, v6.4s, v22.4s
    fmaxnm  v7.4s, v7.4s, v23.4s
    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fmaxnm  v0.4s, v0.4s, v2.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnm  v0.4s, v0.4s, v4.4s
    fmaxnmv s0, v0.4s
    str     s0, [x1]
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
