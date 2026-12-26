// void maskfill_f32(float *x, const bool *mask, size_t n, float value);
// x0 = x (in place), x1 = mask (any non-zero byte is True), x2 = n, s0 = value.
//
// Adaptive port of maskfill_f64/arm64/kernel.s to 32-bit elements (16 elements
// = 64 bytes per block).
//
// - Sparse (<= 1 set bit per 8-byte mask half; Lloop2/Ltest1): clz(w) & ~7
//   gives 56 - 8k regardless of which bit (1..128) is set in byte k. Shifting
//   right by 1 gives 28 - 4k, so each half does one 4-byte store of value with
//   no load from x and no branch per element.
// - Two bits per half (<= 2 set bits per half; Ldense_lo/Ldense_hi): two 4-byte
//   stores per half to the highest and lowest set bytes.
// - Dense (FILL): one 4-byte store per element, an unselected one's to the
//   block's highest selected element. As there, no path loads an element of x
//   or writes one the mask does not select (issue 674).
.section __TEXT,__const
.p2align 4
Lpositions:
    .byte 1,2,3,4,5,6,7,8, 9,10,11,12,13,14,15,16

// Store value to the selected ones of the 16 elements at x0; v1 holds their 16
// raw mask bytes. Each element gets one store: a selected one to itself, any
// other to the block's highest selected element, so nothing else is written.
// Positions count from 1, so a highest position of 0 means none is selected.
// Uses x2, x4 to x7, x9, x11 and v1 to v3.
.macro FILL
    cmtst   v1.16b, v1.16b, v1.16b  // 0xFF where the mask byte is set
    and     v2.16b, v1.16b, v16.16b // position where selected, else 0
    umaxv   b3, v2.16b              // the highest selected position
    fmov    w2, s3
    cbz     w2, 1f                  // no element selected
    dup     v3.16b, v3.b[0]
    bsl     v1.16b, v16.16b, v3.16b // selected ? own position : the highest
    fmov    x4, d1
    mov     x5, v1.d[1]
    sub     x2, x0, #4             // element at position 1 is x[0]
    and     x6, x4, #0xff
    ubfx    x7, x4, #8, #8
    ubfx    x9, x4, #16, #8
    ubfx    x11, x4, #24, #8
    str     s0, [x2, x6, lsl #2]
    str     s0, [x2, x7, lsl #2]
    str     s0, [x2, x9, lsl #2]
    str     s0, [x2, x11, lsl #2]
    ubfx    x6, x4, #32, #8
    ubfx    x7, x4, #40, #8
    ubfx    x9, x4, #48, #8
    lsr     x11, x4, #56
    str     s0, [x2, x6, lsl #2]
    str     s0, [x2, x7, lsl #2]
    str     s0, [x2, x9, lsl #2]
    str     s0, [x2, x11, lsl #2]
    and     x6, x5, #0xff
    ubfx    x7, x5, #8, #8
    ubfx    x9, x5, #16, #8
    ubfx    x11, x5, #24, #8
    str     s0, [x2, x6, lsl #2]
    str     s0, [x2, x7, lsl #2]
    str     s0, [x2, x9, lsl #2]
    str     s0, [x2, x11, lsl #2]
    ubfx    x6, x5, #32, #8
    ubfx    x7, x5, #40, #8
    ubfx    x9, x5, #48, #8
    lsr     x11, x5, #56
    str     s0, [x2, x6, lsl #2]
    str     s0, [x2, x7, lsl #2]
    str     s0, [x2, x9, lsl #2]
    str     s0, [x2, x11, lsl #2]
1:
.endm

.text
.globl _maskfill_f32
.p2align 2
_maskfill_f32:
    cmp     x2, #16
    b.lo    Lsmall
    adrp    x8, Lpositions@PAGE
    ldr     q16, [x8, Lpositions@PAGEOFF]
    add     x12, x0, x2, lsl #2         // end of x
    add     x13, x1, x2                 // end of mask
    sub     x3, x2, #32
    mov     x14, #1
    mov     x16, #1
    mov     x17, #2
    add     x15, x1, #16

Lrun:
    ldr     q1, [x1], #16
    FILL
    add     x0, x0, #64
    subs    x14, x14, #1
    b.ne    Lrun
    tbnz    x3, #63, Ltail

Lscan:
    ldp     x4, x5, [x1], #16
    orr     x6, x4, x5
    cbnz    x6, Lfound
    add     x0, x0, #64
    subs    x3, x3, #16
    b.hs    Lscan
Ltail:
    cmn     x3, #16
    b.eq    Ldone
    sub     x0, x12, #64
    sub     x1, x13, #16
    mov     x3, #0
    b       Lscan

Lfound:
    clz     x6, x5
    bic     x6, x6, #7
    sub     x10, x0, x6, lsr #1
    add     x10, x10, #32               // second half's element for [x10, #28]
    clz     x7, x4
    bic     x7, x7, #7
    sub     x8, x0, x7, lsr #1
    sub     x8, x8, #32                 // first half's element for [x8, #60]
    b       Ltest1

.p2align 5
Lloop2:
    ldp     x4, x5, [x1], #16
    subs    x6, x4, #1
    clz     x7, x4
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x10, x7, x10, hs
    tst     x6, x4
    b.ne    Ldense_lo_b1
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x8, x7, x8, hs
    tst     x6, x5
    b.ne    Ldense_hi_b1
    str     s0, [x10, #28]
    str     s0, [x8, #60]
    add     x0, x0, #64
    ldp     x4, x5, [x1], #16
    subs    x6, x4, #1
    clz     x7, x4
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x10, x7, x10, hs
    tst     x6, x4
    b.ne    Ldense_lo
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x8, x7, x8, hs
    tst     x6, x5
    b.ne    Ldense_hi
    str     s0, [x10, #28]
    str     s0, [x8, #60]
    add     x0, x0, #64
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.mi    Ltail

Lloop1:
    ldp     x4, x5, [x1], #16
Ltest1:
    subs    x6, x4, #1
    clz     x7, x4
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x10, x7, x10, hs
    tst     x6, x4
    b.ne    Ldense_lo
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7, lsr #1
    csel    x8, x7, x8, hs
    tst     x6, x5
    b.ne    Ldense_hi
    str     s0, [x10, #28]
    str     s0, [x8, #60]
    add     x0, x0, #64
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Ldense_hi_b1:
    add     x3, x3, #16
Ldense_hi:
    sub     x7, x1, #16
    cmp     x7, x15
    csinc   x17, xzr, x17, ne
    mov     x15, x1
    cmp     x17, #2
    b.hs    Lgrow
    mov     x16, #1
    and     x6, x6, x5
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    str     s0, [x10, #28]
    str     s0, [x8, #60]
    rbit    x6, x5
    clz     x6, x6
    bic     x6, x6, #7
    add     x6, x0, x6, lsr #1
    str     s0, [x6, #32]
    add     x0, x0, #64
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Ldense_lo_b1:
    add     x3, x3, #16
Ldense_lo:
    sub     x7, x1, #16
    cmp     x7, x15
    csinc   x17, xzr, x17, ne
    mov     x15, x1
    cmp     x17, #2
    b.hs    Lgrow
    mov     x16, #1
    and     x6, x6, x4
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    sub     x6, x5, #1
    and     x6, x6, x5
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    str     s0, [x10, #28]
    rbit    x6, x4
    clz     x6, x6
    bic     x6, x6, #7
    add     x6, x0, x6, lsr #1
    str     s0, [x6]
    clz     x6, x5
    bic     x6, x6, #7
    sub     x6, x0, x6, lsr #1
    cmp     x5, #0
    csel    x8, x6, x8, ne
    str     s0, [x8, #60]
    rbit    x6, x5
    clz     x6, x6
    bic     x6, x6, #7
    add     x6, x0, x6, lsr #1
    add     x7, x8, #28
    csel    x6, x6, x7, ne
    str     s0, [x6, #32]
    add     x0, x0, #64
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Lfill:
    ldur    q1, [x1, #-16]
    FILL
    add     x0, x0, #64
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Lgrow:
    mov     x1, x7
    lsl     x6, x16, #2
    mov     x7, #64
    cmp     x6, #64
    csel    x16, x6, x7, lo
    lsr     x14, x3, #4
    add     x14, x14, #1
    cmp     x14, x16
    csel    x14, x14, x16, lo
    sub     x3, x3, x14, lsl #4
    add     x15, x1, x14, lsl #4
    b       Lrun

Lsmall:
    cbz     x2, Ldone
    fmov    w3, s0
Lscalar:
    ldrb    w4, [x1], #1
    ldr     w5, [x0]
    cmp     w4, #0
    csel    w5, w3, w5, ne
    str     w5, [x0], #4
    subs    x2, x2, #1
    b.ne    Lscalar
Ldone:
    ret
