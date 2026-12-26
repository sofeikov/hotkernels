// void maskfill_f64(double *x, const bool *mask, size_t n, double value);
// x0 = x (in place), x1 = mask (any non-zero byte is True), x2 = n, d0 = value.
//
// Works in blocks of 16 elements. The 16 mask bytes of a block are read as two
// 64-bit words, one per half, and the block is handled in one of three ways.
//
// Sparse (at most one set bit in each half; Lloop2/Ltest1). A word w with at
// most one bit set satisfies w & (w - 1) == 0, and clz(w) & ~7 gives 56 - 8k
// for the byte k holding that bit, regardless of which bit (1, 2, ..., 128) is
// set. Each half does one 8-byte store of value: to its selected element, or,
// when it has none, to the element that half selected most recently (which
// already holds value). Nothing is loaded from x, no unselected element is
// written, and there is no branch per element.
//
// Two bits per half (at most two set bits in each half; Ldense). The same with
// two stores per half, to the bytes of its highest (clz & ~7) and lowest
// (rbit + clz & ~7) set bits; a single byte with two bits set stores to that
// element twice.
//
// Fill (three or more set bits in a half; FILL). One 8-byte store per element:
// a selected element's goes to itself, an unselected one's to the highest
// selected element of the block, which gets value anyway. The 16 positions are
// chosen at once as bytes, with cmtst, umaxv and bsl, and taken out of two
// 64-bit words. A block with no mask byte set is left alone.
//
// So no path loads an element of x or writes one the mask does not select, and
// a write to such an element by another thread or process is never undone
// (issue 674). NEON has no masked store; until then the dense blocks were
// loaded, blended and stored back whole.
//
// The first block is always filled. After that every block is tested, until
// three blocks in a row have failed the sparse test (the first block counts
// as two that failed). The third starts a run of
// four filled blocks that are not tested (Lgrow, Lrun), and each run that is
// followed directly by another failing block is followed by a run four times
// as long, up to 64 blocks. So a dense mask pays for one test per 64 blocks,
// and a sparse mask loses little to a few dense blocks.
//
// The address of a selected element is not known until one is found, so after
// a run Lscan skips blocks with no mask byte set (touching nothing) and starts
// the address chains at the first block that has one.
//
// The leftover (n mod 16) is handled by one more block that ends exactly at
// the end of the arrays and overlaps the previous one; doing a block twice
// gives the same result. Fewer than 16 elements take a scalar loop.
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
    sub     x2, x0, #8             // element at position 1 is x[0]
    and     x6, x4, #0xff
    ubfx    x7, x4, #8, #8
    ubfx    x9, x4, #16, #8
    ubfx    x11, x4, #24, #8
    str     d0, [x2, x6, lsl #3]
    str     d0, [x2, x7, lsl #3]
    str     d0, [x2, x9, lsl #3]
    str     d0, [x2, x11, lsl #3]
    ubfx    x6, x4, #32, #8
    ubfx    x7, x4, #40, #8
    ubfx    x9, x4, #48, #8
    lsr     x11, x4, #56
    str     d0, [x2, x6, lsl #3]
    str     d0, [x2, x7, lsl #3]
    str     d0, [x2, x9, lsl #3]
    str     d0, [x2, x11, lsl #3]
    and     x6, x5, #0xff
    ubfx    x7, x5, #8, #8
    ubfx    x9, x5, #16, #8
    ubfx    x11, x5, #24, #8
    str     d0, [x2, x6, lsl #3]
    str     d0, [x2, x7, lsl #3]
    str     d0, [x2, x9, lsl #3]
    str     d0, [x2, x11, lsl #3]
    ubfx    x6, x5, #32, #8
    ubfx    x7, x5, #40, #8
    ubfx    x9, x5, #48, #8
    lsr     x11, x5, #56
    str     d0, [x2, x6, lsl #3]
    str     d0, [x2, x7, lsl #3]
    str     d0, [x2, x9, lsl #3]
    str     d0, [x2, x11, lsl #3]
1:
.endm

.text
.globl _maskfill_f64
.p2align 2
_maskfill_f64:
    cmp     x2, #16
    b.lo    Lsmall
    adrp    x8, Lpositions@PAGE
    ldr     q16, [x8, Lpositions@PAGEOFF]
    add     x12, x0, x2, lsl #3     // end of x
    add     x13, x1, x2             // end of mask
    // x3 = (elements from x1 onwards) - 16, for the x1 that follows the
    // current run; negative when no full block is left.
    sub     x3, x2, #32
    mov     x14, #1                 // blocks in this run
    mov     x16, #1                 // length the last run asked for
    mov     x17, #2                 // so that a dense second block starts a run
    add     x15, x1, #16            // mask address where the last run ends

Lrun:                               // fill x14 blocks without testing them
    ldr     q1, [x1], #16
    FILL
    add     x0, x0, #128
    subs    x14, x14, #1
    b.ne    Lrun
    tbnz    x3, #63, Ltail

Lscan:                              // skip blocks with no mask byte set
    ldp     x4, x5, [x1], #16
    orr     x6, x4, x5
    cbnz    x6, Lfound
    add     x0, x0, #128
    subs    x3, x3, #16
    b.hs    Lscan
Ltail:
    cmn     x3, #16                 // x3 = leftover - 16
    b.eq    Ldone
    sub     x0, x12, #128           // last 16 elements, overlapping
    sub     x1, x13, #16
    mov     x3, #0
    b       Lscan

Lfound:
    // Start the two address chains from this block, which has a selected
    // element. Each half's chain is given the other half's highest selected
    // element (clz & ~7 = 56 - 8k for any non-zero byte k); if that half is
    // empty the value is wrong, but then this half is not empty and Ltest1
    // replaces it before it is used.
    clz     x6, x5
    bic     x6, x6, #7
    sub     x10, x0, x6
    add     x10, x10, #64           // second half's element, for the first half
    clz     x7, x4
    bic     x7, x7, #7
    sub     x8, x0, x7
    sub     x8, x8, #64             // first half's element, for the second half
    b       Ltest1

.p2align 5
Lloop2:
    // Two blocks of 16 elements per iteration. On entry x3 = (remaining
    // elements from block 1 onwards) - 32 >= 0, so both blocks are full.
    // For a word w with at most one bit set, at byte k bit b:
    // clz(w) & ~7 = 56 - 8k regardless of b, so any power-of-two byte (1, 2,
    // 4, ..., 128) maps to the exact element address x0 - (56 - 8k) + 56.
    // A byte with two or more bits set fails w & (w - 1) == 0 and goes to
    // Ldense_lo or Ldense_hi.
    ldp     x4, x5, [x1], #16
    subs    x6, x4, #1
    clz     x7, x4
    bic     x7, x7, #7
    sub     x7, x0, x7
    csel    x10, x7, x10, hs        // block 1, first half
    tst     x6, x4
    b.ne    Ldense_lo_b1
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7
    csel    x8, x7, x8, hs          // block 1, second half
    tst     x6, x5
    b.ne    Ldense_hi_b1
    str     d0, [x10, #56]
    str     d0, [x8, #120]
    add     x0, x0, #128
    ldp     x4, x5, [x1], #16
    subs    x6, x4, #1
    clz     x7, x4
    bic     x7, x7, #7
    sub     x7, x0, x7
    csel    x10, x7, x10, hs        // block 2, first half
    tst     x6, x4
    b.ne    Ldense_lo
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7
    csel    x8, x7, x8, hs          // block 2, second half
    tst     x6, x5
    b.ne    Ldense_hi
    str     d0, [x10, #56]
    str     d0, [x8, #120]
    add     x0, x0, #128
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
    sub     x7, x0, x7
    csel    x10, x7, x10, hs
    tst     x6, x4
    b.ne    Ldense_lo
    subs    x6, x5, #1
    clz     x7, x5
    bic     x7, x7, #7
    sub     x7, x0, x7
    csel    x8, x7, x8, hs
    tst     x6, x5
    b.ne    Ldense_hi
    str     d0, [x10, #56]
    str     d0, [x8, #120]
    add     x0, x0, #128
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Ldense_hi_b1:
    add     x3, x3, #16             // restore (elements from block 1) - 16
Ldense_hi:
    // First half (x4) already passed (<= 1 bit) and x10 is updated; second
    // half (x5) has >= 2 bits, x8 is already updated, and x6 = x5 - 1.
    sub     x7, x1, #16             // this block's mask bytes
    cmp     x7, x15
    csinc   x17, xzr, x17, ne
    mov     x15, x1
    cmp     x17, #2
    b.hs    Lgrow                   // third in a row: start a run
    mov     x16, #1                 // that run will be four blocks
    and     x6, x6, x5
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    str     d0, [x10, #56]          // first half (<= 1 bit)
    str     d0, [x8, #120]          // second half, highest
    rbit    x6, x5
    clz     x6, x6
    bic     x6, x6, #7
    add     x6, x0, x6
    str     d0, [x6, #64]           // second half, lowest (x5 != 0)
    add     x0, x0, #128
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Ldense_lo_b1:
    add     x3, x3, #16             // restore (elements from block 1) - 16
Ldense_lo:
    // First half (x4) has >= 2 bits, x10 is already updated, and x6 = x4 - 1.
    sub     x7, x1, #16             // this block's mask bytes
    cmp     x7, x15
    csinc   x17, xzr, x17, ne
    mov     x15, x1
    cmp     x17, #2
    b.hs    Lgrow                   // third in a row: start a run
    mov     x16, #1                 // that run will be four blocks
    and     x6, x6, x4
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    sub     x6, x5, #1
    and     x6, x6, x5
    sub     x7, x6, #1
    tst     x7, x6
    b.ne    Lfill
    str     d0, [x10, #56]          // first half, highest (x10 already updated)
    rbit    x6, x4
    clz     x6, x6
    bic     x6, x6, #7              // 8 * index of the lowest non-zero byte
    add     x6, x0, x6
    str     d0, [x6]                // first half, lowest (x4 != 0)
    clz     x6, x5
    bic     x6, x6, #7
    sub     x6, x0, x6
    cmp     x5, #0
    csel    x8, x6, x8, ne
    str     d0, [x8, #120]          // second half, highest
    rbit    x6, x5
    clz     x6, x6
    bic     x6, x6, #7
    add     x6, x0, x6
    add     x7, x8, #56
    csel    x6, x6, x7, ne
    str     d0, [x6, #64]           // second half, lowest
    add     x0, x0, #128
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Lfill:
    // Fill this block alone and carry on testing. x10 and x8 stay valid:
    // with more than one byte set clz still finds a selected element.
    ldur    q1, [x1, #-16]
    FILL
    add     x0, x0, #128
    subs    x3, x3, #32
    b.hs    Lloop2
    adds    x3, x3, #16
    b.pl    Lloop1
    b       Ltail

Lgrow:
    // Fill four times as many blocks as the last run asked for (at most 64),
    // but never more than the full blocks that are left.
    mov     x1, x7                  // back to this block
    lsl     x6, x16, #2
    mov     x7, #64
    cmp     x6, #64
    csel    x16, x6, x7, lo
    lsr     x14, x3, #4
    add     x14, x14, #1            // full blocks left, this one included
    cmp     x14, x16
    csel    x14, x14, x16, lo
    sub     x3, x3, x14, lsl #4
    add     x15, x1, x14, lsl #4
    b       Lrun

Lsmall:
    cbz     x2, Ldone
    fmov    x3, d0                  // value bits
Lscalar:
    ldrb    w4, [x1], #1
    ldr     x5, [x0]
    cmp     w4, #0
    csel    x5, x3, x5, ne
    str     x5, [x0], #8
    subs    x2, x2, #1
    b.ne    Lscalar
Ldone:
    ret
