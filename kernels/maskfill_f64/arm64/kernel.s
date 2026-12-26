// void maskfill_f64(double *x, const bool *mask, size_t n, double value);
// x0 = x (in place), x1 = mask (any non-zero byte is True), x2 = n, d0 = value.
//
// Stores value to each selected element exactly once, as NumPy does, and to
// nothing else in x; no element of x is loaded. Another thread or process may
// go on writing x meanwhile: a write to an element the mask leaves alone is
// never undone, and neither is a write made to a selected element after it was
// filled (issue 674). NEON has no masked store, so a block of x that holds an
// element the mask leaves alone cannot be stored whole. maskfill_f32 is the
// same kernel for the other size.
//
// The mask is packed to one bit per element, 64 at a time, and the stores are
// made in one of three ways. None has a branch that depends on one element, and
// the choice between them affects the speed alone.
//
// Few (Lfew): at most TAKE of the 64 are selected. Their positions are taken
// from the bits one after another, always TAKE times. When no bit is left the
// store goes to a slot on the stack. After EMPTY steps in a row with nothing
// selected, or when nothing is in the first, Lempty looks for the next step
// that has something, which costs less.
//
// List (Llist): more are selected, and at least LIST_MIN_N elements are left.
// The positions in a block of elements are listed first, and then stored to one
// after another. The last eight stores of a block go to a slot where the list
// has ended. Each eight bits of the packed mask are a row of Lpack, which holds
// the positions of its set bits. All eight entries of the row are written to the
// list, and the next row goes after the ones that count: where, the running sum
// of the set bits says. The list is on the stack. It holds BLOCK elements'
// positions, counted from the block's first element, and those of a leftover of
// up to 63. The first block after Lfew is FIRST steps of 64. When fewer than one
// element in SHARE of a block is selected, Lfew goes on. A step with all 64
// selected is not listed but stored to at once in whole vectors (Lfull).
//
// One store per element (Lone), for fewer elements than that and for n below 64:
// a selected element's store goes to the element, any other's to the slot.
//     address = slot + ((element - slot) & m)    m all ones where selected, or 0
//
// Stack: FRAME bytes, less than a page.

.set SHIFT, 3                    // log2 of an element's bytes
.set TAKE, 8
.set BLOCK, 1024                 // elements listed before they are stored to
.set FIRST, 4
.set EMPTY_SHIFT, 3              // log2 of EMPTY
.set EMPTY, 1 << EMPTY_SHIFT
.set SHARE, 8
.set LIST_MIN_N, 256
.set LIST_BYTES, 2 * (BLOCK + 64)
.set SLOT, LIST_BYTES            // eight slots for stores that are not wanted
.set FRAME, LIST_BYTES + 64

.section __TEXT,__const
.p2align 4
Lpack:                           // row m: the positions of m's set bits, then zeros
    .hword  0,0,0,0,0,0,0,0
    .hword  0,0,0,0,0,0,0,0
    .hword  1,0,0,0,0,0,0,0
    .hword  0,1,0,0,0,0,0,0
    .hword  2,0,0,0,0,0,0,0
    .hword  0,2,0,0,0,0,0,0
    .hword  1,2,0,0,0,0,0,0
    .hword  0,1,2,0,0,0,0,0
    .hword  3,0,0,0,0,0,0,0
    .hword  0,3,0,0,0,0,0,0
    .hword  1,3,0,0,0,0,0,0
    .hword  0,1,3,0,0,0,0,0
    .hword  2,3,0,0,0,0,0,0
    .hword  0,2,3,0,0,0,0,0
    .hword  1,2,3,0,0,0,0,0
    .hword  0,1,2,3,0,0,0,0
    .hword  4,0,0,0,0,0,0,0
    .hword  0,4,0,0,0,0,0,0
    .hword  1,4,0,0,0,0,0,0
    .hword  0,1,4,0,0,0,0,0
    .hword  2,4,0,0,0,0,0,0
    .hword  0,2,4,0,0,0,0,0
    .hword  1,2,4,0,0,0,0,0
    .hword  0,1,2,4,0,0,0,0
    .hword  3,4,0,0,0,0,0,0
    .hword  0,3,4,0,0,0,0,0
    .hword  1,3,4,0,0,0,0,0
    .hword  0,1,3,4,0,0,0,0
    .hword  2,3,4,0,0,0,0,0
    .hword  0,2,3,4,0,0,0,0
    .hword  1,2,3,4,0,0,0,0
    .hword  0,1,2,3,4,0,0,0
    .hword  5,0,0,0,0,0,0,0
    .hword  0,5,0,0,0,0,0,0
    .hword  1,5,0,0,0,0,0,0
    .hword  0,1,5,0,0,0,0,0
    .hword  2,5,0,0,0,0,0,0
    .hword  0,2,5,0,0,0,0,0
    .hword  1,2,5,0,0,0,0,0
    .hword  0,1,2,5,0,0,0,0
    .hword  3,5,0,0,0,0,0,0
    .hword  0,3,5,0,0,0,0,0
    .hword  1,3,5,0,0,0,0,0
    .hword  0,1,3,5,0,0,0,0
    .hword  2,3,5,0,0,0,0,0
    .hword  0,2,3,5,0,0,0,0
    .hword  1,2,3,5,0,0,0,0
    .hword  0,1,2,3,5,0,0,0
    .hword  4,5,0,0,0,0,0,0
    .hword  0,4,5,0,0,0,0,0
    .hword  1,4,5,0,0,0,0,0
    .hword  0,1,4,5,0,0,0,0
    .hword  2,4,5,0,0,0,0,0
    .hword  0,2,4,5,0,0,0,0
    .hword  1,2,4,5,0,0,0,0
    .hword  0,1,2,4,5,0,0,0
    .hword  3,4,5,0,0,0,0,0
    .hword  0,3,4,5,0,0,0,0
    .hword  1,3,4,5,0,0,0,0
    .hword  0,1,3,4,5,0,0,0
    .hword  2,3,4,5,0,0,0,0
    .hword  0,2,3,4,5,0,0,0
    .hword  1,2,3,4,5,0,0,0
    .hword  0,1,2,3,4,5,0,0
    .hword  6,0,0,0,0,0,0,0
    .hword  0,6,0,0,0,0,0,0
    .hword  1,6,0,0,0,0,0,0
    .hword  0,1,6,0,0,0,0,0
    .hword  2,6,0,0,0,0,0,0
    .hword  0,2,6,0,0,0,0,0
    .hword  1,2,6,0,0,0,0,0
    .hword  0,1,2,6,0,0,0,0
    .hword  3,6,0,0,0,0,0,0
    .hword  0,3,6,0,0,0,0,0
    .hword  1,3,6,0,0,0,0,0
    .hword  0,1,3,6,0,0,0,0
    .hword  2,3,6,0,0,0,0,0
    .hword  0,2,3,6,0,0,0,0
    .hword  1,2,3,6,0,0,0,0
    .hword  0,1,2,3,6,0,0,0
    .hword  4,6,0,0,0,0,0,0
    .hword  0,4,6,0,0,0,0,0
    .hword  1,4,6,0,0,0,0,0
    .hword  0,1,4,6,0,0,0,0
    .hword  2,4,6,0,0,0,0,0
    .hword  0,2,4,6,0,0,0,0
    .hword  1,2,4,6,0,0,0,0
    .hword  0,1,2,4,6,0,0,0
    .hword  3,4,6,0,0,0,0,0
    .hword  0,3,4,6,0,0,0,0
    .hword  1,3,4,6,0,0,0,0
    .hword  0,1,3,4,6,0,0,0
    .hword  2,3,4,6,0,0,0,0
    .hword  0,2,3,4,6,0,0,0
    .hword  1,2,3,4,6,0,0,0
    .hword  0,1,2,3,4,6,0,0
    .hword  5,6,0,0,0,0,0,0
    .hword  0,5,6,0,0,0,0,0
    .hword  1,5,6,0,0,0,0,0
    .hword  0,1,5,6,0,0,0,0
    .hword  2,5,6,0,0,0,0,0
    .hword  0,2,5,6,0,0,0,0
    .hword  1,2,5,6,0,0,0,0
    .hword  0,1,2,5,6,0,0,0
    .hword  3,5,6,0,0,0,0,0
    .hword  0,3,5,6,0,0,0,0
    .hword  1,3,5,6,0,0,0,0
    .hword  0,1,3,5,6,0,0,0
    .hword  2,3,5,6,0,0,0,0
    .hword  0,2,3,5,6,0,0,0
    .hword  1,2,3,5,6,0,0,0
    .hword  0,1,2,3,5,6,0,0
    .hword  4,5,6,0,0,0,0,0
    .hword  0,4,5,6,0,0,0,0
    .hword  1,4,5,6,0,0,0,0
    .hword  0,1,4,5,6,0,0,0
    .hword  2,4,5,6,0,0,0,0
    .hword  0,2,4,5,6,0,0,0
    .hword  1,2,4,5,6,0,0,0
    .hword  0,1,2,4,5,6,0,0
    .hword  3,4,5,6,0,0,0,0
    .hword  0,3,4,5,6,0,0,0
    .hword  1,3,4,5,6,0,0,0
    .hword  0,1,3,4,5,6,0,0
    .hword  2,3,4,5,6,0,0,0
    .hword  0,2,3,4,5,6,0,0
    .hword  1,2,3,4,5,6,0,0
    .hword  0,1,2,3,4,5,6,0
    .hword  7,0,0,0,0,0,0,0
    .hword  0,7,0,0,0,0,0,0
    .hword  1,7,0,0,0,0,0,0
    .hword  0,1,7,0,0,0,0,0
    .hword  2,7,0,0,0,0,0,0
    .hword  0,2,7,0,0,0,0,0
    .hword  1,2,7,0,0,0,0,0
    .hword  0,1,2,7,0,0,0,0
    .hword  3,7,0,0,0,0,0,0
    .hword  0,3,7,0,0,0,0,0
    .hword  1,3,7,0,0,0,0,0
    .hword  0,1,3,7,0,0,0,0
    .hword  2,3,7,0,0,0,0,0
    .hword  0,2,3,7,0,0,0,0
    .hword  1,2,3,7,0,0,0,0
    .hword  0,1,2,3,7,0,0,0
    .hword  4,7,0,0,0,0,0,0
    .hword  0,4,7,0,0,0,0,0
    .hword  1,4,7,0,0,0,0,0
    .hword  0,1,4,7,0,0,0,0
    .hword  2,4,7,0,0,0,0,0
    .hword  0,2,4,7,0,0,0,0
    .hword  1,2,4,7,0,0,0,0
    .hword  0,1,2,4,7,0,0,0
    .hword  3,4,7,0,0,0,0,0
    .hword  0,3,4,7,0,0,0,0
    .hword  1,3,4,7,0,0,0,0
    .hword  0,1,3,4,7,0,0,0
    .hword  2,3,4,7,0,0,0,0
    .hword  0,2,3,4,7,0,0,0
    .hword  1,2,3,4,7,0,0,0
    .hword  0,1,2,3,4,7,0,0
    .hword  5,7,0,0,0,0,0,0
    .hword  0,5,7,0,0,0,0,0
    .hword  1,5,7,0,0,0,0,0
    .hword  0,1,5,7,0,0,0,0
    .hword  2,5,7,0,0,0,0,0
    .hword  0,2,5,7,0,0,0,0
    .hword  1,2,5,7,0,0,0,0
    .hword  0,1,2,5,7,0,0,0
    .hword  3,5,7,0,0,0,0,0
    .hword  0,3,5,7,0,0,0,0
    .hword  1,3,5,7,0,0,0,0
    .hword  0,1,3,5,7,0,0,0
    .hword  2,3,5,7,0,0,0,0
    .hword  0,2,3,5,7,0,0,0
    .hword  1,2,3,5,7,0,0,0
    .hword  0,1,2,3,5,7,0,0
    .hword  4,5,7,0,0,0,0,0
    .hword  0,4,5,7,0,0,0,0
    .hword  1,4,5,7,0,0,0,0
    .hword  0,1,4,5,7,0,0,0
    .hword  2,4,5,7,0,0,0,0
    .hword  0,2,4,5,7,0,0,0
    .hword  1,2,4,5,7,0,0,0
    .hword  0,1,2,4,5,7,0,0
    .hword  3,4,5,7,0,0,0,0
    .hword  0,3,4,5,7,0,0,0
    .hword  1,3,4,5,7,0,0,0
    .hword  0,1,3,4,5,7,0,0
    .hword  2,3,4,5,7,0,0,0
    .hword  0,2,3,4,5,7,0,0
    .hword  1,2,3,4,5,7,0,0
    .hword  0,1,2,3,4,5,7,0
    .hword  6,7,0,0,0,0,0,0
    .hword  0,6,7,0,0,0,0,0
    .hword  1,6,7,0,0,0,0,0
    .hword  0,1,6,7,0,0,0,0
    .hword  2,6,7,0,0,0,0,0
    .hword  0,2,6,7,0,0,0,0
    .hword  1,2,6,7,0,0,0,0
    .hword  0,1,2,6,7,0,0,0
    .hword  3,6,7,0,0,0,0,0
    .hword  0,3,6,7,0,0,0,0
    .hword  1,3,6,7,0,0,0,0
    .hword  0,1,3,6,7,0,0,0
    .hword  2,3,6,7,0,0,0,0
    .hword  0,2,3,6,7,0,0,0
    .hword  1,2,3,6,7,0,0,0
    .hword  0,1,2,3,6,7,0,0
    .hword  4,6,7,0,0,0,0,0
    .hword  0,4,6,7,0,0,0,0
    .hword  1,4,6,7,0,0,0,0
    .hword  0,1,4,6,7,0,0,0
    .hword  2,4,6,7,0,0,0,0
    .hword  0,2,4,6,7,0,0,0
    .hword  1,2,4,6,7,0,0,0
    .hword  0,1,2,4,6,7,0,0
    .hword  3,4,6,7,0,0,0,0
    .hword  0,3,4,6,7,0,0,0
    .hword  1,3,4,6,7,0,0,0
    .hword  0,1,3,4,6,7,0,0
    .hword  2,3,4,6,7,0,0,0
    .hword  0,2,3,4,6,7,0,0
    .hword  1,2,3,4,6,7,0,0
    .hword  0,1,2,3,4,6,7,0
    .hword  5,6,7,0,0,0,0,0
    .hword  0,5,6,7,0,0,0,0
    .hword  1,5,6,7,0,0,0,0
    .hword  0,1,5,6,7,0,0,0
    .hword  2,5,6,7,0,0,0,0
    .hword  0,2,5,6,7,0,0,0
    .hword  1,2,5,6,7,0,0,0
    .hword  0,1,2,5,6,7,0,0
    .hword  3,5,6,7,0,0,0,0
    .hword  0,3,5,6,7,0,0,0
    .hword  1,3,5,6,7,0,0,0
    .hword  0,1,3,5,6,7,0,0
    .hword  2,3,5,6,7,0,0,0
    .hword  0,2,3,5,6,7,0,0
    .hword  1,2,3,5,6,7,0,0
    .hword  0,1,2,3,5,6,7,0
    .hword  4,5,6,7,0,0,0,0
    .hword  0,4,5,6,7,0,0,0
    .hword  1,4,5,6,7,0,0,0
    .hword  0,1,4,5,6,7,0,0
    .hword  2,4,5,6,7,0,0,0
    .hword  0,2,4,5,6,7,0,0
    .hword  1,2,4,5,6,7,0,0
    .hword  0,1,2,4,5,6,7,0
    .hword  3,4,5,6,7,0,0,0
    .hword  0,3,4,5,6,7,0,0
    .hword  1,3,4,5,6,7,0,0
    .hword  0,1,3,4,5,6,7,0
    .hword  2,3,4,5,6,7,0,0
    .hword  0,2,3,4,5,6,7,0
    .hword  1,2,3,4,5,6,7,0
    .hword  0,1,2,3,4,5,6,7
Lbits:
    .byte   1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
Lfirst:                          // 16 bytes after Lbits: position of the first element of rows 0 to 3
    .hword  0,0,0,0,0,0,0,0, 8,8,8,8,8,8,8,8
    .hword  16,16,16,16,16,16,16,16, 24,24,24,24,24,24,24,24

// Pack the 64 mask bytes at x1 into x7 and v0.8b, element i to bit i.
// Uses v0 to v3; v16 holds Lbits.
.macro BITS
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    cmtst   v0.16b, v0.16b, v0.16b  // 0xFF where the mask byte is not zero
    cmtst   v1.16b, v1.16b, v1.16b
    cmtst   v2.16b, v2.16b, v2.16b
    cmtst   v3.16b, v3.16b, v3.16b
    and     v0.16b, v0.16b, v16.16b
    and     v1.16b, v1.16b, v16.16b
    and     v2.16b, v2.16b, v16.16b
    and     v3.16b, v3.16b, v16.16b
    addp    v0.16b, v0.16b, v1.16b
    addp    v2.16b, v2.16b, v3.16b
    addp    v0.16b, v0.16b, v2.16b
    addp    v0.16b, v0.16b, v0.16b
    fmov    x7, d0
.endm

// Add row \row of x7 to the list, its positions counted from those in \first,
// which moves on by the 32 elements to the next row that uses it.
.macro ROW row, first
    ubfx    x9, x7, #(8 * \row), #8
    ldr     q2, [x3, x9, lsl #4]
    add     v2.8h, v2.8h, \first\().8h
    add     \first\().8h, \first\().8h, v18.8h
    .if \row == 0
    str     q2, [x5]
    .else
    ubfx    x10, x8, #(8 * (\row - 1)), #8 // set bits in the rows before
    add     x10, x5, x10, lsl #1
    str     q2, [x10]
    .endif
.endm

// Add the 64 elements in x7 and v0 to the list at x5, and move x5 past them.
// Uses x8 to x10, v1 and v2.
.macro LIST
    cnt     v1.8b, v0.8b
    fmov    x8, d1
    mul     x8, x8, x17             // byte k: set bits in rows 0 to k, at most 64
    ROW     0, v17
    ROW     1, v19
    ROW     2, v20
    ROW     3, v21
    ROW     4, v17
    ROW     5, v19
    ROW     6, v20
    ROW     7, v21
    lsr     x10, x8, #56
    add     x5, x5, x10, lsl #1
.endm

// One store for each of eight elements. x4 holds a byte for each, 0xFF where it
// is selected and 0 where not; x17 is the first one's address less that of the
// slots, and x9 to x16 the addresses of the slots. Uses x5.
.macro ONE8
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
    sbfx    x5, x4, #(8 * \k), #8
    and     x5, x5, x17
    .if \k == 0
    str     d31, [x9, x5]
    .elseif \k == 1
    str     d31, [x10, x5]
    .elseif \k == 2
    str     d31, [x11, x5]
    .elseif \k == 3
    str     d31, [x12, x5]
    .elseif \k == 4
    str     d31, [x13, x5]
    .elseif \k == 5
    str     d31, [x14, x5]
    .elseif \k == 6
    str     d31, [x15, x5]
    .else
    str     d31, [x16, x5]
    .endif
    .endr
.endm

// Store to the element of the highest bit set in x7, whose bits are in reverse
// order, and clear that bit. If no bit is set, clz gives 64 and the store goes to
// x15 + (64 << SHIFT), the slot. The condition is ne if x7 is not zero, before
// and after. x14 is the top bit alone.
.macro TAKE1
    clz     x9, x7
    csel    x10, x0, x15, ne
    lsr     x11, x14, x9
    str     d31, [x10, x9, lsl #SHIFT]
    bics    x7, x7, x11
.endm

.text
.globl _maskfill_f64
.p2align 2
_maskfill_f64:
    fmov    d31, d0
    sub     sp, sp, #FRAME
    cmp     x2, #64
    b.lo    Lone
    adrp    x3, Lpack@PAGE
    add     x3, x3, Lpack@PAGEOFF
    add     x9, x3, #4096           // Lbits: Lpack is 256 rows of 16 bytes
    ldr     q16, [x9]

Lfew_start:                         // x2 elements left, at least 64
    add     x15, sp, #SLOT
    sub     x15, x15, #(64 << SHIFT)
    mov     x14, #(1 << 63)
    mov     w13, #(EMPTY - 1)       // steps in a row with nothing selected
    sub     x2, x2, #64
Lfew:                               // x2 = elements left, less 64
    BITS
    cnt     v1.8b, v0.8b
    addv    b1, v1.8b
    fmov    w8, s1
    cmp     w8, #TAKE
    b.hi    Lmany
    cmp     w8, #0
    csinc   w13, wzr, w13, ne
    tbnz    w13, #EMPTY_SHIFT, Lempty
    rbit    x7, x7
    .rept TAKE
    TAKE1
    .endr
    add     x1, x1, #64
    add     x0, x0, #(64 << SHIFT)
    subs    x2, x2, #64
    b.hs    Lfew
    b       Lfew_last
Lempty:                             // skip these 64 and all that are like them
    add     x1, x1, #64
    add     x0, x0, #(64 << SHIFT)
    subs    x2, x2, #64
    b.lo    Lfew_last
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    orr     v0.16b, v0.16b, v1.16b
    orr     v2.16b, v2.16b, v3.16b
    orr     v0.16b, v0.16b, v2.16b
    umaxp   v0.16b, v0.16b, v0.16b
    fmov    x8, d0
    cbz     x8, Lempty
    b       Lfew
Lfew_last:
    adds    x2, x2, #64
    b.eq    Ldone
    // 1 to 63 elements are left. Take the last 64 mask bytes and clear the bits
    // of the elements done already, so that none is stored to twice.
    mov     x12, #64
    sub     x12, x12, x2            // elements done already
    sub     x1, x1, x12
    BITS
    lsr     x7, x7, x12
    lsl     x7, x7, x12
    fmov    d1, x7
    cnt     v1.8b, v1.8b
    addv    b1, v1.8b
    fmov    w8, s1
    cmp     w8, #TAKE
    add     x1, x1, x12
    b.hi    Lone
    sub     x0, x0, x12, lsl #SHIFT
    rbit    x7, x7
    cmp     x7, #0
    .rept TAKE
    TAKE1
    .endr
    b       Ldone

Lmany:                              // more than TAKE of these 64 are selected
    add     x2, x2, #64
    cmp     x2, #LIST_MIN_N
    b.lo    Lone
Llist:
    add     x9, x3, #4096
    ldp     q22, q23, [x9, #16]     // Lfirst
    ldp     q24, q25, [x9, #48]
    movi    v18.8h, #32
    movi    v26.8h, #64
    dup     v31.2d, v31.d[0]
    mov     x17, #0x0101010101010101
    mov     x12, #FIRST
    // x12 steps of 64 in a block at most; x6 elements not listed yet, x11 steps
    // left in the block, x13 its elements; v17, v19, v20, v21 the first positions
    // of the next four rows
Lblock:
    mov     x5, sp
    mov     x14, #0                 // twice the elements stored to without a list
    mov     v17.16b, v22.16b
    mov     v19.16b, v23.16b
    mov     v20.16b, v24.16b
    mov     v21.16b, v25.16b
    lsr     x11, x2, #6
    cmp     x11, x12
    csel    x11, x11, x12, lo
    lsl     x13, x11, #6
    sub     x6, x2, x13
Lstep:
    BITS
    add     x1, x1, #64
    cmn     x7, #1
    b.eq    Lfull
    LIST
    subs    x11, x11, #1
    b.ne    Lstep
Lstep_done:
    sub     x12, x6, #1
    cmp     x12, #63
    b.hs    Lstore                  // nothing left, or another block
    // 1 to 63 elements are left. Take the last 64 mask bytes and clear the bits
    // of the elements listed already, so that none is listed twice.
    mov     x12, #64
    sub     x12, x12, x6            // elements listed already
    sub     x1, x1, x12
    BITS
    mov     x9, #-1
    lsl     x9, x9, x12
    and     x7, x7, x9
    fmov    d0, x7
    sub     x9, x13, x12            // position of the first of the 64
    dup     v1.8h, w9
    add     v17.8h, v22.8h, v1.8h
    add     v19.8h, v23.8h, v1.8h
    add     v20.8h, v24.8h, v1.8h
    add     v21.8h, v25.8h, v1.8h
    LIST
    mov     x6, #0
    b       Lstore
Lfull:                              // all 64 are selected: whole vectors
    sub     x9, x13, x11, lsl #6    // position of the first of the 64
    add     x9, x0, x9, lsl #SHIFT
    .rept 2 << SHIFT
    stp     q31, q31, [x9], #32
    .endr
    add     x14, x14, #128
    add     v17.8h, v17.8h, v26.8h
    add     v19.8h, v19.8h, v26.8h
    add     v20.8h, v20.8h, v26.8h
    add     v21.8h, v21.8h, v26.8h
    subs    x11, x11, #1
    b.ne    Lstep
    b       Lstep_done

Lstore:                             // to the elements listed from sp to x5
    mov     x4, sp
    sub     x7, x5, x4              // twice their number
    mov     x9, #(SHARE / 2)
    add     x10, x7, x14
    mul     x9, x10, x9
    cmp     x9, x13
    cset    w2, hs                  // 1: go on with lists after this block
    add     x3, x0, x13, lsl #SHIFT // the next block of x
    subs    x7, x7, #16
    b.lo    Lrest
Leight:
    ldrh    w9, [x4]
    ldrh    w10, [x4, #2]
    ldrh    w11, [x4, #4]
    ldrh    w12, [x4, #6]
    ldrh    w13, [x4, #8]
    ldrh    w14, [x4, #10]
    ldrh    w15, [x4, #12]
    ldrh    w16, [x4, #14]
    add     x4, x4, #16
    str     d31, [x0, x9, lsl #SHIFT]
    str     d31, [x0, x10, lsl #SHIFT]
    str     d31, [x0, x11, lsl #SHIFT]
    str     d31, [x0, x12, lsl #SHIFT]
    str     d31, [x0, x13, lsl #SHIFT]
    str     d31, [x0, x14, lsl #SHIFT]
    str     d31, [x0, x15, lsl #SHIFT]
    str     d31, [x0, x16, lsl #SHIFT]
    subs    x7, x7, #16
    b.hs    Leight
Lrest:
    // 0 to 7 entries are left: eight stores, those past the last entry to a
    // slot. x7 is twice their number, less 16. x8 is a byte of ones for each.
    add     x9, sp, #SLOT           // the slot
    sub     x10, x0, x9             // x less the slot
    add     x7, x7, #16
    lsl     x7, x7, #2
    mov     x8, #-1
    lsl     x8, x8, x7
    mvn     x8, x8
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
    ldrh    w11, [x4, #(2 * \k)]
    sbfx    x12, x8, #(8 * \k), #8
    add     x11, x10, x11, lsl #SHIFT
    and     x11, x11, x12
    str     d31, [x9, x11]
    .endr
    mov     x0, x3
    cbz     x6, Ldone
    adrp    x3, Lpack@PAGE
    add     x3, x3, Lpack@PAGEOFF
    mov     x12, #(BLOCK / 64)
    cmp     w2, #0
    mov     x2, x6
    b.eq    Lfew_start
    cmp     x2, #LIST_MIN_N
    b.hs    Lblock

Lone:                               // one store for each of x2 elements, 0 or more
    add     x9, sp, #SLOT
    add     x10, x9, #(1 << SHIFT)
    add     x11, x9, #(2 << SHIFT)
    add     x12, x9, #(3 << SHIFT)
    add     x13, x9, #(4 << SHIFT)
    add     x14, x9, #(5 << SHIFT)
    add     x15, x9, #(6 << SHIFT)
    add     x16, x9, #(7 << SHIFT)
    sub     x17, x0, x9
    subs    x2, x2, #16
    b.lo    Lone_eight
Lone_sixteen:
    ldr     q1, [x1], #16
    cmtst   v1.16b, v1.16b, v1.16b
    fmov    x4, d1
    mov     x6, v1.d[1]
    ONE8
    add     x17, x17, #(8 << SHIFT)
    mov     x4, x6
    ONE8
    add     x17, x17, #(8 << SHIFT)
    subs    x2, x2, #16
    b.hs    Lone_sixteen
Lone_eight:                         // x2 = elements left, less 16
    tbz     x2, #3, Lone_last
    ldr     d1, [x1], #8
    cmtst   v1.8b, v1.8b, v1.8b
    fmov    x4, d1
    ONE8
    add     x17, x17, #(8 << SHIFT)
Lone_last:
    ands    x2, x2, #7
    b.eq    Ldone
    mov     x4, #0                  // the last 1 to 7 mask bytes, first lowest
Lone_byte:
    sub     x2, x2, #1
    ldrb    w5, [x1, x2]
    orr     x4, x5, x4, lsl #8
    cbnz    x2, Lone_byte
    fmov    d1, x4
    cmtst   v1.8b, v1.8b, v1.8b
    fmov    x4, d1
    ONE8
Ldone:
    add     sp, sp, #FRAME
    ret
