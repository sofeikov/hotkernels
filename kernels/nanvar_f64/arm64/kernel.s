// double nanvar_f64(const double *x, size_t n, int64_t ddof);
//
// x0 = x, x1 = n >= 1, x2 = ddof. Returns np.nanvar(x, ddof=ddof), NumPy's
// bits (see spec.py). Two walks of NumPy's pairwise tree over x:
//
// 1. The sum of x with +0.0 in place of every NaN, and the count of the
//    numbers, as nanmean_f64 makes them; the mean is (0 + sum) / count.
// 2. If count - ddof > 0, the sum of (x - mean) * (x - mean), two roundings,
//    with +0.0 in place of every NaN's term; the result is
//    (0 + sum) / (count - ddof). Otherwise NaN, the positive quiet NaN NumPy
//    writes there, and the second walk is not made.
//
// A NaN is replaced by a mask: fcmeq of a vector with itself is all ones in
// a lane that is not NaN and zero in one that is, and AND with it turns a NaN
// (or the NaN its term becomes) into +0.0 and leaves a number as it is. In
// the first walk the same masks, all ones being -1 as an integer, are
// subtracted from four counters, which so count the numbers. fcmeq is a
// quiet comparison: it raises invalid for a signalling NaN only, which the
// binding sends to NumPy. When the mean is finite the second walk needs no
// mask: x - mean is NaN only where x is, so is its square, and fmaxnm with
// +0.0 turns that NaN into +0.0 and leaves every square, +0.0 or more, as it
// is. A mean that is not finite (an infinity in x, an overflow, no number)
// takes the masks.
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
// Layout of the bytes below sp the walks use, as offsets from the moved sp.
// Each level of the tree pushes at most two nodes of 16 bytes, and a tree
// over 2^64 elements with leaves of at least 64 has fewer than 64 levels.
.set NODES, 0                   // node stack: (pointer, length), 16 bytes
.set SUMS, 2048                 // stack of sums, 8 bytes each
.set FRAME, 2576
// The upper 16 bits of np.nan, the positive quiet NaN: 0x7ff8000000000000.
.set QNAN_TOP, 0x7ff8

// First walk: turn the NaNs of v\a..v\d into +0.0 and count the other lanes
// in v20..v23.
.macro TERMS1 a, b, c, d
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

// Second walk: turn v\a..v\d into their terms, (x - mean)^2 with the mean in
// both lanes of v25, and +0.0 where x is NaN.
.macro TERMS2 a, b, c, d
    fcmeq   v4.2d, v\a\().2d, v\a\().2d
    fcmeq   v5.2d, v\b\().2d, v\b\().2d
    fcmeq   v6.2d, v\c\().2d, v\c\().2d
    fcmeq   v7.2d, v\d\().2d, v\d\().2d
    fsub    v\a\().2d, v\a\().2d, v25.2d
    fsub    v\b\().2d, v\b\().2d, v25.2d
    fsub    v\c\().2d, v\c\().2d, v25.2d
    fsub    v\d\().2d, v\d\().2d, v25.2d
    fmul    v\a\().2d, v\a\().2d, v\a\().2d
    fmul    v\b\().2d, v\b\().2d, v\b\().2d
    fmul    v\c\().2d, v\c\().2d, v\c\().2d
    fmul    v\d\().2d, v\d\().2d, v\d\().2d
    and     v\a\().16b, v\a\().16b, v4.16b
    and     v\b\().16b, v\b\().16b, v5.16b
    and     v\c\().16b, v\c\().16b, v6.16b
    and     v\d\().16b, v\d\().16b, v7.16b
.endm

// The term of the element in d1, for TAIL: in the first walk the element or
// +0.0, counted in d24 when it is a number (apart from v20..v23: a write to a
// scalar register clears the rest of the vector); in the second its square
// deviation or +0.0.
.macro TERM1
    fcmeq   d2, d1, d1
    and     v1.8b, v1.8b, v2.8b
    sub     d24, d24, d2
.endm

.macro TERM2
    fcmeq   d2, d1, d1
    fsub    d1, d1, d25
    fmul    d1, d1, d1
    and     v1.8b, v1.8b, v2.8b
.endm

// Second walk when the mean is finite: x - mean is then NaN only where x is,
// and so is its square, which is otherwise +0.0 or more. fmaxnm with +0.0 (in
// v26) turns that NaN into +0.0 and leaves every other square as it is: one
// instruction where the mask takes two.
.macro TERMS3 a, b, c, d
    fsub    v\a\().2d, v\a\().2d, v25.2d
    fsub    v\b\().2d, v\b\().2d, v25.2d
    fsub    v\c\().2d, v\c\().2d, v25.2d
    fsub    v\d\().2d, v\d\().2d, v25.2d
    fmul    v\a\().2d, v\a\().2d, v\a\().2d
    fmul    v\b\().2d, v\b\().2d, v\b\().2d
    fmul    v\c\().2d, v\c\().2d, v\c\().2d
    fmul    v\d\().2d, v\d\().2d, v\d\().2d
    fmaxnm  v\a\().2d, v\a\().2d, v26.2d
    fmaxnm  v\b\().2d, v\b\().2d, v26.2d
    fmaxnm  v\c\().2d, v\c\().2d, v26.2d
    fmaxnm  v\d\().2d, v\d\().2d, v26.2d
.endm

.macro TERM3
    fsub    d1, d1, d25
    fmul    d1, d1, d1
    fmaxnm  d1, d1, d26
.endm

// Add the terms of the x7 elements at x6 to d0 one after another. Leaves x6
// after them.
.macro TAIL term
    cbz     x7, 2f
1:
    ldr     d1, [x6], #8
    \term
    fadd    d0, d0, d1
    subs    x7, x7, #1
    b.ne    1b
2:
.endm

// One walk of the tree over the x1 >= 8 elements at x0, with TERMS\k and
// TERM\k, leaving its sum in d0. The frame is in place.
.macro WALK k
    mov     x6, x0
    mov     x7, x1
    add     x10, sp, #NODES         // top of the node stack
    add     x11, sp, #SUMS          // top of the stack of sums

    // A node of x7 elements at x6.
Lnode\k:
    cmp     x7, #LEAF_MAX
    b.ls    Lleaf\k
    lsr     x8, x7, #1
    and     x8, x8, #~(LANES - 1)   // the left half
    add     x12, x6, x8, lsl #3
    sub     x13, x7, x8
    stp     xzr, xzr, [x10], #16    // marker: length 0
    stp     x12, x13, [x10], #16    // the right half
    mov     x7, x8
    b       Lnode\k

    // A leaf of x7 >= 8 elements at x6: eight running sums from the terms of
    // its first eight elements, one vector at a time.
Lleaf\k:
    ldp     q16, q17, [x6]
    ldp     q18, q19, [x6, #32]
    add     x6, x6, #VEC
    TERMS\k 16, 17, 18, 19
    lsr     x8, x7, #3
    and     x7, x7, #(LANES - 1)
    subs    x8, x8, #1
    b.eq    Lcombine\k
Lvector\k:
    ldp     q0, q1, [x6]
    ldp     q2, q3, [x6, #32]
    add     x6, x6, #VEC
    TERMS\k 0, 1, 2, 3
    fadd    v16.2d, v16.2d, v0.2d
    fadd    v17.2d, v17.2d, v1.2d
    fadd    v18.2d, v18.2d, v2.2d
    fadd    v19.2d, v19.2d, v3.2d
    subs    x8, x8, #1
    b.ne    Lvector\k
Lcombine\k:
    faddp   v16.2d, v16.2d, v17.2d
    faddp   v18.2d, v18.2d, v19.2d
    faddp   v16.2d, v16.2d, v18.2d
    faddp   d0, v16.2d
    TAIL    TERM\k
    str     d0, [x11], #8

    // Take the next node off the stack; a marker adds the top two sums.
Lnext\k:
    add     x9, sp, #NODES
    cmp     x10, x9
    b.eq    Lwalked\k
    ldp     x6, x7, [x10, #-16]!
    cbnz    x7, Lnode\k
    ldp     d1, d2, [x11, #-16]!
    fadd    d0, d1, d2
    str     d0, [x11], #8
    b       Lnext\k
    // d0 is the last sum pushed: the root's.
Lwalked\k:
.endm

    .text
    .globl  _nanvar_f64
    .p2align 2
_nanvar_f64:
    movi    v20.2d, #0
    movi    v21.2d, #0
    movi    v22.2d, #0
    movi    v23.2d, #0
    movi    d24, #0
    sub     sp, sp, #FRAME
    cmp     x1, #LANES
    b.hs    Lwalk1
    // Fewer than eight elements: one after another from +0.0.
    movi    d0, #0
    mov     x6, x0
    mov     x7, x1
    TAIL    TERM1
    b       Lmean
Lwalk1:
    WALK    1

Lmean:
    // The reduction starts from +0.0: a sum of negative zeros is +0.0.
    movi    d1, #0
    fadd    d0, d1, d0
    add     v20.2d, v20.2d, v21.2d
    add     v22.2d, v22.2d, v23.2d
    add     v20.2d, v20.2d, v22.2d
    addp    d20, v20.2d
    add     d20, d20, d24
    fmov    x3, d20                 // the count
    ucvtf   d1, x3
    fdiv    d0, d0, d1
    dup     v25.2d, v0.d[0]         // the mean, in both lanes
    // count - ddof in int64, as NumPy forms it; nothing to sum without a
    // degree of freedom.
    sub     x3, x3, x2
    cmp     x3, #0
    b.le    Lno_freedom
    // A mean that is not finite (all exponent bits set) takes the masks.
    fmov    x4, d0
    ubfx    x4, x4, #52, #11
    cmp     x4, #0x7ff
    b.eq    Lmasked
    movi    v26.2d, #0
    cmp     x1, #LANES
    b.hs    Lwalk3
    movi    d0, #0
    mov     x6, x0
    mov     x7, x1
    TAIL    TERM3
    b       Lvariance
Lwalk3:
    WALK    3
    b       Lvariance

Lmasked:
    cmp     x1, #LANES
    b.hs    Lwalk2
    movi    d0, #0
    mov     x6, x0
    mov     x7, x1
    TAIL    TERM2
    b       Lvariance
Lwalk2:
    WALK    2

Lvariance:
    movi    d1, #0
    fadd    d0, d1, d0
    scvtf   d1, x3
    fdiv    d0, d0, d1
    add     sp, sp, #FRAME
    ret

Lno_freedom:
    movz    x3, #QNAN_TOP, lsl #48
    fmov    d0, x3
    add     sp, sp, #FRAME
    ret
