// double nanmax_all_f64(const double *a, size_t n);
//
// x0 = a, x1 = n >= 1. Returns in d0 bottleneck's nanmax of the n elements,
// in memory order.
//
// bottleneck starts at -inf and replaces it with each element v, in order,
// for which v >= extreme. A NaN never compares; among equal elements the last
// wins, which decides the sign of a zero; with no comparison held the result
// is NaN. Every result but a zero has one bit pattern among the elements
// equal to it, so the order matters for a zero alone, and the elements can be
// taken in any grouping:
//
//   n >= 16   eight accumulators of two lanes, v16 to v23, from -inf; per
//             vector `fcmle` (extreme <= v) and `bit`, bottleneck's test. The
//             elements left after the blocks of 16 are one more block ending
//             at the last element, overlapping elements already taken, which
//             changes no value.
//   n >= 2    one accumulator, pairs of elements, the last pair ending at the
//             last element.
//   n == 1    the element against -inf, in d0.
//
// The lanes are combined by `fminnm`: none holds a NaN, so that is the
// largest value, whatever the sign of a zero. Then:
//   zero   the result is the last zero of the array, found from the end.
//   -inf   every element is -inf or NaN: -inf if one is a number, else NaN
//          (bottleneck's NPY_NAN, the positive quiet NaN).
// `fcmle` raises no flag for a quiet NaN and the invalid-operation flag for a
// signalling one, which it takes as no comparison, as bottleneck's `>=` does.

// Bits of -inf and of the positive quiet NaN.
.set MINUS_INF_HI, 0xfff0
.set QUIET_NAN_HI, 0x7ff8
// Elements per block of the main loop: eight vectors of two.
.set BLOCK, 16

.text
.globl _nanmax_all_f64
.p2align 2
_nanmax_all_f64:
    movz    x9, #MINUS_INF_HI, lsl #48   // -inf, kept for the test at the end
    cmp     x1, #2
    b.lo    Lone
    dup     v16.2d, x9
    cmp     x1, #BLOCK
    b.lo    Lpairs

    mov     v17.16b, v16.16b
    mov     v18.16b, v16.16b
    mov     v19.16b, v16.16b
    mov     v20.16b, v16.16b
    mov     v21.16b, v16.16b
    mov     v22.16b, v16.16b
    mov     v23.16b, v16.16b
    mov     x10, x0
    and     x11, x1, #~(BLOCK - 1)
    add     x11, x0, x11, lsl #3        // end of the whole blocks
    add     x12, x0, x1, lsl #3         // end of the array
Lloop:
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #(BLOCK * 8)
Lblock:
    fcmle   v24.2d, v16.2d, v0.2d
    fcmle   v25.2d, v17.2d, v1.2d
    fcmle   v26.2d, v18.2d, v2.2d
    fcmle   v27.2d, v19.2d, v3.2d
    fcmle   v28.2d, v20.2d, v4.2d
    fcmle   v29.2d, v21.2d, v5.2d
    fcmle   v30.2d, v22.2d, v6.2d
    fcmle   v31.2d, v23.2d, v7.2d
    bit     v16.16b, v0.16b, v24.16b
    bit     v17.16b, v1.16b, v25.16b
    bit     v18.16b, v2.16b, v26.16b
    bit     v19.16b, v3.16b, v27.16b
    bit     v20.16b, v4.16b, v28.16b
    bit     v21.16b, v5.16b, v29.16b
    bit     v22.16b, v6.16b, v30.16b
    bit     v23.16b, v7.16b, v31.16b
    cmp     x10, x11
    b.lo    Lloop
    // One more block ending at the last element, if any are left; x10 goes
    // past x11 so that the next pass ends.
    cmp     x10, x12
    b.hs    Lcombine
    sub     x10, x12, #(BLOCK * 8)
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    mov     x10, x12
    b       Lblock
Lcombine:
    fmaxnm  v16.2d, v16.2d, v17.2d
    fmaxnm  v18.2d, v18.2d, v19.2d
    fmaxnm  v20.2d, v20.2d, v21.2d
    fmaxnm  v22.2d, v22.2d, v23.2d
    fmaxnm  v16.2d, v16.2d, v18.2d
    fmaxnm  v20.2d, v20.2d, v22.2d
    fmaxnm  v16.2d, v16.2d, v20.2d
    fmaxnmp d0, v16.2d
    b       Lfix

Lpairs:
    // 2 <= n < 16: pairs, the last one ending at the last element.
    mov     x10, x0
    add     x12, x0, x1, lsl #3
    sub     x11, x12, #16               // start of the last pair
1:
    ldr     q0, [x10], #16
    fcmle   v24.2d, v16.2d, v0.2d
    bit     v16.16b, v0.16b, v24.16b
    cmp     x10, x11
    b.lo    1b
    ldr     q0, [x11]
    fcmle   v24.2d, v16.2d, v0.2d
    bit     v16.16b, v0.16b, v24.16b
    fmaxnmp d0, v16.2d
    b       Lfix

Lone:
    ldr     d1, [x0]
    fmov    d2, x9
    fcmp    d1, d2
    fcsel   d0, d1, d2, ge              // the element if it is >= -inf
Lfix:
    fcmp    d0, #0.0
    b.eq    Lzero
    fmov    x13, d0
    cmp     x13, x9
    b.eq    Linf
    ret

Lzero:
    // The sign is the last zero's: look for it from the end.
    add     x10, x0, x1, lsl #3
1:
    ldr     d0, [x10, #-8]!
    fcmp    d0, #0.0
    b.ne    1b
    ret

Linf:
    // -inf if any element is a number, NaN if none is.
    mov     x10, x0
1:
    ldr     d1, [x10], #8
    fcmp    d1, d1
    b.vc    Lret                        // ordered: a number, so -inf is the answer
    subs    x1, x1, #1
    b.ne    1b
    movz    x9, #QUIET_NAN_HI, lsl #48
    fmov    d0, x9
Lret:
    ret
