// void where_f32(const bool *c, const float *a, const float *b, float *out, size_t n);
// x0 = c, x1 = a, x2 = b, x3 = out, x4 = n. out[i] = c[i] ? a[i] : b[i].
//
// The elements are moved and never computed with: only loads, stores, tbl
// and bsl touch the data of a and b, so a NaN keeps its payload and a zero
// its sign.
//
// A byte of c is true when it is not zero, whatever its value.
//
// Sixteen elements are a half block: their sixteen bytes of c are loaded once
// and turned into 0xff (true) or 0x00 (false) by cmtst; four tbl then spread
// each byte over the four bytes of a 32-bit lane, and bsl takes each lane
// from a or from b. A block is two halves, 32 elements: 128 bytes of each of
// a, b and out, one cache line of this core.
//
// a and b are read with ldnp, which reads the same bytes as ldp.
//
// The elements left after the whole blocks are done by one more block that
// ends exactly at the end of the four buffers. It writes again some elements
// the block before it wrote, with the same values: out never overlaps an
// input. From 16 to 31 elements two half blocks do the same, the second
// ending at the end. Under sixteen elements a scalar loop with csel does the
// work.

.section __TEXT,__const
.p2align 4
// tbl indices: vector k of a half block takes mask bytes 4k to 4k+3, four times each.
Lidx:
    .byte 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3
    .byte 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7
    .byte 8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11
    .byte 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15

// Elements per half block and per block.
.set HALF_N, 16
.set BLOCK_N, 32

// One half block, HALF_N elements from element \e of the block.
// \c, \a, \b, \o = registers that point at the block in c, a, b and out.
// v16 to v19 hold the tbl indices.
.macro HALF c, a, b, o, e
    ldr     q0, [\c, #\e]
    ldnp    q24, q25, [\a, #\e * 4]
    ldnp    q28, q29, [\b, #\e * 4]
    ldnp    q26, q27, [\a, #\e * 4 + 32]
    ldnp    q30, q31, [\b, #\e * 4 + 32]
    cmtst   v0.16b, v0.16b, v0.16b      // 0xff where c is true
    tbl     v1.16b, {v0.16b}, v16.16b
    tbl     v2.16b, {v0.16b}, v17.16b
    tbl     v3.16b, {v0.16b}, v18.16b
    tbl     v4.16b, {v0.16b}, v19.16b
    bsl     v1.16b, v24.16b, v28.16b    // a where the lane mask is set, else b
    bsl     v2.16b, v25.16b, v29.16b
    bsl     v3.16b, v26.16b, v30.16b
    bsl     v4.16b, v27.16b, v31.16b
    stp     q1, q2, [\o, #\e * 4]
    stp     q3, q4, [\o, #\e * 4 + 32]
.endm

.text
.globl _where_f32
.p2align 2
_where_f32:
    cmp     x4, #HALF_N
    b.lo    Lsmall
    adrp    x8, Lidx@PAGE
    add     x8, x8, Lidx@PAGEOFF
    ldp     q16, q17, [x8]
    ldp     q18, q19, [x8, #32]
    // The last half block, in each buffer.
    add     x10, x0, x4
    sub     x10, x10, #HALF_N
    add     x11, x1, x4, lsl #2
    sub     x11, x11, #HALF_N * 4
    add     x12, x2, x4, lsl #2
    sub     x12, x12, #HALF_N * 4
    add     x13, x3, x4, lsl #2
    sub     x13, x13, #HALF_N * 4
    cmp     x4, #BLOCK_N
    b.lo    Lhalves
    // The last whole block starts one half block before the last half block.
    sub     x10, x10, #HALF_N
    sub     x11, x11, #HALF_N * 4
    sub     x12, x12, #HALF_N * 4
    sub     x13, x13, #HALF_N * 4
    cmp     x0, x10
    b.hs    Llast
Lblock:
    HALF    x0, x1, x2, x3, 0
    HALF    x0, x1, x2, x3, HALF_N
    add     x0, x0, #BLOCK_N
    add     x1, x1, #BLOCK_N * 4
    add     x2, x2, #BLOCK_N * 4
    add     x3, x3, #BLOCK_N * 4
    cmp     x0, x10
    b.lo    Lblock
Llast:
    HALF    x10, x11, x12, x13, 0
    HALF    x10, x11, x12, x13, HALF_N
    ret

    // 16 to 31 elements: the first half block and the last one.
Lhalves:
    HALF    x0, x1, x2, x3, 0
    HALF    x10, x11, x12, x13, 0
    ret

Lsmall:
    cbz     x4, Ldone
Lone:
    ldrb    w5, [x0], #1
    ldr     w6, [x1], #4
    ldr     w7, [x2], #4
    cmp     w5, #0
    csel    w6, w6, w7, ne
    str     w6, [x3], #4
    subs    x4, x4, #1
    b.ne    Lone
Ldone:
    ret
