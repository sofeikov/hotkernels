// size_t nanmax_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step);
//
// x0 = a, x1 = out, x2 = n, x3 = cols, x4 = step. Element (i, j) of the
// matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1 rows
// (none when n < cols: return 0, write nothing). Writes bottleneck's nanmax
// of each row to out and returns rows. cols >= 1, step >= 1.
//
// bottleneck starts each row at -inf and replaces it with each element v, in
// order, for which v >= extreme. A NaN never compares; among equal elements
// the last wins, which decides the sign of a zero; a row where no comparison
// held gives NaN. Every result but a zero has one bit pattern among the
// elements equal to it, so the order matters for a zero alone, and the
// elements of a row can be taken in any grouping. Each row is reduced on its
// own, by one of three loops chosen by the width:
//
//   cols >= 16   eight accumulators of two lanes, v16 to v23, from -inf; per
//                vector `fcmle` (extreme <= v) and `bit`, bottleneck's test.
//                The elements left after the blocks of 16 are one more block
//                ending at the row's last element, overlapping elements
//                already taken, which changes no value.
//   cols >= 2    one accumulator, pairs of elements, the last pair ending at
//                the row's last element.
//   cols == 1    the element, or NaN for a NaN.
//
// The lanes are combined by `fmaxnm`: none holds a NaN, so that is the
// largest value, whatever the sign of a zero. Then:
//   zero   the result is the row's last zero, found from its end.
//   -inf   every element is -inf or NaN: -inf if one is a number, else NaN
//          (bottleneck's NPY_NAN, the positive quiet NaN).
// `fcmle` raises no flag for a quiet NaN and the invalid-operation flag for a
// signalling one, which it takes as no comparison, as bottleneck's `>=` does.
//
// Registers: x5 rows, x6 bytes from row to row, x7 the row, x8 the next
// result, x9 -inf's bits, x13 bytes of the row's whole blocks of 16, x14
// bytes of a row, x15 rows left; x10 to x12 and x16 within a row.

// Bits of -inf and of the positive quiet NaN.
.set MINUS_INF_HI, 0xfff0
.set QUIET_NAN_HI, 0x7ff8
// Elements per block of the widest loop: eight vectors of two.
.set BLOCK, 16

.text
.globl _nanmax_rows_f64
.p2align 2
_nanmax_rows_f64:
    cmp     x2, x3
    b.lo    Lnone
    sub     x5, x2, x3
    udiv    x5, x5, x4
    add     x5, x5, #1                  // rows
    lsl     x6, x4, #3
    mov     x7, x0
    mov     x8, x1
    mov     x15, x5
    movz    x9, #MINUS_INF_HI, lsl #48
    lsl     x14, x3, #3
    cmp     x3, #2
    b.lo    Lcol
    cmp     x3, #BLOCK
    b.lo    Lnarrow
    and     x13, x3, #~(BLOCK - 1)
    lsl     x13, x13, #3

Lwide:
    dup     v16.2d, x9
    mov     v17.16b, v16.16b
    mov     v18.16b, v16.16b
    mov     v19.16b, v16.16b
    mov     v20.16b, v16.16b
    mov     v21.16b, v16.16b
    mov     v22.16b, v16.16b
    mov     v23.16b, v16.16b
    mov     x10, x7
    add     x11, x7, x13                // end of the whole blocks
    add     x12, x7, x14                // end of the row
Lwide_loop:
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    add     x10, x10, #(BLOCK * 8)
Lwide_block:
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
    b.lo    Lwide_loop
    // One more block ending at the row's last element, if any are left; x10
    // goes past x11 so that the next pass ends.
    cmp     x10, x12
    b.hs    Lwide_combine
    sub     x10, x12, #(BLOCK * 8)
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    ldp     q4, q5, [x10, #64]
    ldp     q6, q7, [x10, #96]
    mov     x10, x12
    b       Lwide_block
Lwide_combine:
    fmaxnm  v16.2d, v16.2d, v17.2d
    fmaxnm  v18.2d, v18.2d, v19.2d
    fmaxnm  v20.2d, v20.2d, v21.2d
    fmaxnm  v22.2d, v22.2d, v23.2d
    fmaxnm  v16.2d, v16.2d, v18.2d
    fmaxnm  v20.2d, v20.2d, v22.2d
    fmaxnm  v16.2d, v16.2d, v20.2d
    fmaxnmp d0, v16.2d
    fcmp    d0, #0.0
    b.eq    Lwide_zero
    fmov    x16, d0
    cmp     x16, x9
    b.eq    Lwide_inf
Lwide_store:
    str     d0, [x8], #8
    add     x7, x7, x6
    subs    x15, x15, #1
    b.ne    Lwide
    mov     x0, x5
    ret
Lwide_zero:
    // The sign is the row's last zero's: look for it from the end.
    add     x10, x7, x14
1:
    ldr     d0, [x10, #-8]!
    fcmp    d0, #0.0
    b.ne    1b
    b       Lwide_store
Lwide_inf:
    // -inf if any element of the row is a number, NaN if none is.
    mov     x10, x7
    mov     x16, x3
1:
    ldr     d1, [x10], #8
    fcmp    d1, d1
    b.vc    Lwide_store                 // ordered: a number, so -inf is the answer
    subs    x16, x16, #1
    b.ne    1b
    movz    x16, #QUIET_NAN_HI, lsl #48
    fmov    d0, x16
    b       Lwide_store

Lnarrow:
    // 2 <= cols < 16: pairs, the last one ending at the row's last element.
    dup     v16.2d, x9
    mov     x10, x7
    add     x12, x7, x14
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
    fcmp    d0, #0.0
    b.eq    Lnarrow_zero
    fmov    x16, d0
    cmp     x16, x9
    b.eq    Lnarrow_inf
Lnarrow_store:
    str     d0, [x8], #8
    add     x7, x7, x6
    subs    x15, x15, #1
    b.ne    Lnarrow
    mov     x0, x5
    ret
Lnarrow_zero:
    add     x10, x7, x14
1:
    ldr     d0, [x10, #-8]!
    fcmp    d0, #0.0
    b.ne    1b
    b       Lnarrow_store
Lnarrow_inf:
    mov     x10, x7
    mov     x16, x3
1:
    ldr     d1, [x10], #8
    fcmp    d1, d1
    b.vc    Lnarrow_store
    subs    x16, x16, #1
    b.ne    1b
    movz    x16, #QUIET_NAN_HI, lsl #48
    fmov    d0, x16
    b       Lnarrow_store

Lcol:
    // One element per row: the element, or NaN for a NaN.
    movz    x16, #QUIET_NAN_HI, lsl #48
    fmov    d1, x16
1:
    ldr     d0, [x7]
    add     x7, x7, x6
    fcmp    d0, d0
    fcsel   d0, d0, d1, vc              // ordered: the element
    str     d0, [x8], #8
    subs    x15, x15, #1
    b.ne    1b
    mov     x0, x5
    ret

Lnone:
    mov     x0, #0
    ret
