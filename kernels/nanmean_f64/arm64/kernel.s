// double nanmean_f64(const double *x, size_t n);
//
// x0 = x, x1 = n >= 1. Returns np.nanmean(x), NumPy's bits: the sum of x
// with +0.0 in place of every NaN, made with the same additions in NumPy's
// pairwise order as np.sum makes on NumPy's NaN-free copy (see spec.py), from
// +0.0, divided by the count of elements that are not NaN.
//
// A NaN is replaced by a mask: fcmeq of a vector with itself is all ones in
// a lane that is not NaN and zero in one that is, and AND with it turns a NaN
// into +0.0 and leaves a number as it is. The same masks, all ones being -1
// as an integer, are subtracted from four counters, which so count the
// numbers. fcmeq is a quiet comparison: it raises invalid for a signalling
// NaN only, which the binding sends to NumPy.
//
// NumPy's tree, n = 8m + t:
//   n < 8        one after another
//   8..128       one leaf: eight running sums, element i into sum i mod 8,
//                in v16..v19 (lanes 0..1, 2..3, 4..5, 6..7), combined as
//                ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then its
//                last t elements one after another
//   above 128    split at n / 2 rounded down to a multiple of 8; the sums of
//                the two halves are added, left + right
//
// The tree is walked with a stack of nodes below sp: a node longer than a
// leaf pushes a marker and its right half and goes on with its left half; a
// leaf pushes its sum on a stack of sums; a marker taken off the node stack
// adds the top two sums. A leaf of a larger array has 64 to 128 elements.

// Bytes of one vector of eight elements.
.set VEC, 64
// Elements of one vector, and of the longest leaf.
.set LANES, 8
.set LEAF_MAX, 128
// Layout of the bytes below sp the walk uses, as offsets from the moved sp.
// Each level of the tree pushes at most two nodes of 16 bytes, and a tree
// over 2^64 elements with leaves of at least 64 has fewer than 64 levels.
.set NODES, 0                   // node stack: (pointer, length), 16 bytes
.set SUMS, 2048                 // stack of sums, 8 bytes each
.set FRAME, 2576

// Turn the NaNs of v\a..v\d into +0.0 and count the other lanes in v20..v23.
.macro CLEAN a, b, c, d
    fcmeq   v4.2d, v\a\().2d, v\a\().2d
    fcmeq   v5.2d, v\b\().2d, v\b\().2d
    fcmeq   v6.2d, v\c\().2d, v\c\().2d
    fcmeq   v7.2d, v\d\().2d, v\d\().2d
    and     v\a\().16b, v\a\().16b, v4.16b
    and     v\b\().16b, v\b\().16b, v5.16b
    and     v\c\().16b, v\c\().16b, v6.16b
    and     v\d\().16b, v\d\().16b, v7.16b
    sub     v20.2d, v20.2d, v4.2d
    sub     v21.2d, v21.2d, v5.2d
    sub     v22.2d, v22.2d, v6.2d
    sub     v23.2d, v23.2d, v7.2d
.endm

// Add the x7 elements at x6 to d0 one after another, a NaN as +0.0, and
// count the numbers in d24, apart from v20..v23: a write to a scalar register
// clears the rest of the vector. Leaves x6 after them.
.macro TAIL
    cbz     x7, 2f
1:
    ldr     d1, [x6], #8
    fcmeq   d2, d1, d1
    and     v1.8b, v1.8b, v2.8b
    fadd    d0, d0, d1
    sub     d24, d24, d2
    subs    x7, x7, #1
    b.ne    1b
2:
.endm

    .text
    .globl  _nanmean_f64
    .p2align 2
_nanmean_f64:
    movi    v20.2d, #0
    movi    v21.2d, #0
    movi    v22.2d, #0
    movi    v23.2d, #0
    movi    d24, #0
    mov     x6, x0
    cmp     x1, #LANES
    b.hs    Lwalk
    // Fewer than eight elements: one after another from +0.0.
    movi    d0, #0
    mov     x7, x1
    TAIL
    b       Lfinish

Lwalk:
    sub     sp, sp, #FRAME
    add     x10, sp, #NODES         // top of the node stack
    add     x11, sp, #SUMS          // top of the stack of sums
    mov     x7, x1

    // A node of x7 elements at x6.
Lnode:
    cmp     x7, #LEAF_MAX
    b.ls    Lleaf
    lsr     x8, x7, #1
    and     x8, x8, #~(LANES - 1)   // the left half
    add     x12, x6, x8, lsl #3
    sub     x13, x7, x8
    stp     xzr, xzr, [x10], #16    // marker: length 0
    stp     x12, x13, [x10], #16    // the right half
    mov     x7, x8
    b       Lnode

    // A leaf of x7 >= 8 elements at x6: eight running sums from its first
    // eight elements, one vector at a time.
Lleaf:
    ldp     q16, q17, [x6]
    ldp     q18, q19, [x6, #32]
    add     x6, x6, #VEC
    CLEAN   16, 17, 18, 19
    lsr     x8, x7, #3
    and     x7, x7, #(LANES - 1)
    subs    x8, x8, #1
    b.eq    2f
1:
    ldp     q0, q1, [x6]
    ldp     q2, q3, [x6, #32]
    add     x6, x6, #VEC
    CLEAN   0, 1, 2, 3
    fadd    v16.2d, v16.2d, v0.2d
    fadd    v17.2d, v17.2d, v1.2d
    fadd    v18.2d, v18.2d, v2.2d
    fadd    v19.2d, v19.2d, v3.2d
    subs    x8, x8, #1
    b.ne    1b
2:
    faddp   v16.2d, v16.2d, v17.2d
    faddp   v18.2d, v18.2d, v19.2d
    faddp   v16.2d, v16.2d, v18.2d
    faddp   d0, v16.2d
    TAIL
    str     d0, [x11], #8

    // Take the next node off the stack; a marker adds the top two sums.
Lnext:
    add     x9, sp, #NODES
    cmp     x10, x9
    b.eq    Lwalked
    ldp     x6, x7, [x10, #-16]!
    cbnz    x7, Lnode
    ldp     d1, d2, [x11, #-16]!
    fadd    d0, d1, d2
    str     d0, [x11], #8
    b       Lnext

Lwalked:
    // d0 is the last sum pushed: the root's.
    add     sp, sp, #FRAME

Lfinish:
    // The reduction starts from +0.0: a sum of negative zeros is +0.0.
    movi    d1, #0
    fadd    d0, d1, d0
    add     v20.2d, v20.2d, v21.2d
    add     v22.2d, v22.2d, v23.2d
    add     v20.2d, v20.2d, v22.2d
    addp    d20, v20.2d
    add     d20, d20, d24
    ucvtf   d1, d20
    fdiv    d0, d0, d1
    ret
