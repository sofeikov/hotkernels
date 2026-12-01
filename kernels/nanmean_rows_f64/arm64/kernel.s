// size_t nanmean_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step);
//
// x0 = a, x1 = out, x2 = n, x3 = cols, x4 = step. Element (i, j) of the
// matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1 rows
// (none when n < cols: return 0, write nothing). Writes bottleneck's nanmean
// of each row to out and returns rows. cols >= 1, step >= 1.
//
// bottleneck sums each row in order from +0.0, NaN skipped, and divides by
// the count: one chain of additions per row, each waiting for the one before.
// The kernel keeps each row's chain and runs eight rows' chains side by side,
// a column at a time, in four vectors of two rows: v16 holds rows 0 and 1 of
// the block, v17 rows 2 and 3, and so on. Each row is loaded through a pointer
// of its own, x8 to x15, the second row of a pair into the high lane with
// `ld1`. A block past the last row repeats the last row in its spare lanes,
// which computes the same result again and stores it to the same place.
//
// Two passes over a block:
//   fast    plain sums, no NaN test: one `fadd` per vector. A NaN anywhere in
//           a row makes its sum NaN, so every CHUNK columns the four sums are
//           tested (`fmax` keeps a NaN), and a NaN sends the block to the
//           exact pass from its first column. Without one every count is
//           cols, and the sums are the exact pass's: x + NaN never happened.
//   exact   bottleneck's sum: `fcmeq` of each element with itself, `and` to
//           make a NaN +0.0 (the same as skipping it: the sum starts at +0.0,
//           never becomes -0.0, and x + 0.0 is x), `fadd`, and the mask
//           subtracted from a count (all ones is -1).
// A block that needed the exact pass starts the next one in it too (the mode
// in d31), until a block finds no NaN.
//
// The mean is sum / count, the count converted to a double; a row with no
// number gets NaN (the positive quiet NaN) without a division by zero.
//
// Registers: x2 rows - 1, x4 bytes from row to row, x5 the block's first row,
// x6 columns left in the fast pass, x7 where x8 ends this chunk or pass, x8 to
// x15 the rows' pointers, x16 and x17 scratch. v16 to v19 sums, v20 to v23
// counts, v26 cols as a double, v27 NaN, v28 cols as an integer, d31 the mode.

// Bits of the positive quiet NaN.
.set QUIET_NAN_HI, 0x7ff8
// Columns of the fast pass between tests for a NaN.
.set CHUNK, 64

// The pointer of row \r of the block, \reg: a + min(x5 + \r, x2) * x4.
.macro ROW r, reg
    add     x16, x5, #\r
    cmp     x16, x2
    csel    x16, x16, x2, ls
    madd    \reg, x16, x4, x0
.endm

// The eight row pointers of the block at row x5.
.macro ROWS
    ROW     0, x8
    ROW     1, x9
    ROW     2, x10
    ROW     3, x11
    ROW     4, x12
    ROW     5, x13
    ROW     6, x14
    ROW     7, x15
.endm

// One column of the eight rows into v0 to v3, two rows each.
.macro LOAD
    ldr     d0, [x8], #8
    ldr     d1, [x10], #8
    ldr     d2, [x12], #8
    ldr     d3, [x14], #8
    ld1     {v0.d}[1], [x9], #8
    ld1     {v1.d}[1], [x11], #8
    ld1     {v2.d}[1], [x13], #8
    ld1     {v3.d}[1], [x15], #8
.endm

// Store result lane \lane of v\v, row \r of the block, at out[min(x5 + \r, x2)].
.macro PUT r, v, lane
    add     x16, x5, #\r
    cmp     x16, x2
    csel    x16, x16, x2, ls
    add     x16, x1, x16, lsl #3
    st1     {v\v\().d}[\lane], [x16]
.endm

.text
.globl _nanmean_rows_f64
.p2align 2
_nanmean_rows_f64:
    cmp     x2, x3
    b.lo    Lnone
    sub     x2, x2, x3
    udiv    x2, x2, x4                  // rows - 1
    lsl     x4, x4, #3
    mov     x5, #0
    ucvtf   d26, x3
    dup     v26.2d, v26.d[0]
    dup     v28.2d, x3
    movz    x16, #QUIET_NAN_HI, lsl #48
    dup     v27.2d, x16
    movi    d31, #0                     // fast

Lblock:
    ROWS
    fmov    x16, d31
    cbnz    x16, Lexact

    movi    v16.2d, #0
    movi    v17.2d, #0
    movi    v18.2d, #0
    movi    v19.2d, #0
    mov     x6, x3
Lchunk:
    mov     x16, #CHUNK
    cmp     x6, x16
    csel    x16, x6, x16, lo
    sub     x6, x6, x16
    add     x7, x8, x16, lsl #3
Lfast:
    LOAD
    fadd    v16.2d, v16.2d, v0.2d
    fadd    v17.2d, v17.2d, v1.2d
    fadd    v18.2d, v18.2d, v2.2d
    fadd    v19.2d, v19.2d, v3.2d
    cmp     x8, x7
    b.lo    Lfast
    fmax    v24.2d, v16.2d, v17.2d
    fmax    v25.2d, v18.2d, v19.2d
    fmax    v24.2d, v24.2d, v25.2d
    fmaxp   d24, v24.2d
    fcmp    d24, d24
    b.vs    Lnan
    cbnz    x6, Lchunk
    fdiv    v16.2d, v16.2d, v26.2d
    fdiv    v17.2d, v17.2d, v26.2d
    fdiv    v18.2d, v18.2d, v26.2d
    fdiv    v19.2d, v19.2d, v26.2d
    b       Lstore

Lnan:
    // A NaN: this block, and the next ones, from the first column exactly.
    mov     x16, #1
    fmov    d31, x16
    ROWS
Lexact:
    movi    v16.2d, #0
    movi    v17.2d, #0
    movi    v18.2d, #0
    movi    v19.2d, #0
    movi    v20.2d, #0
    movi    v21.2d, #0
    movi    v22.2d, #0
    movi    v23.2d, #0
    add     x7, x8, x3, lsl #3
Lexact_loop:
    LOAD
    fcmeq   v4.2d, v0.2d, v0.2d
    fcmeq   v5.2d, v1.2d, v1.2d
    fcmeq   v6.2d, v2.2d, v2.2d
    fcmeq   v7.2d, v3.2d, v3.2d
    and     v0.16b, v0.16b, v4.16b
    and     v1.16b, v1.16b, v5.16b
    and     v2.16b, v2.16b, v6.16b
    and     v3.16b, v3.16b, v7.16b
    fadd    v16.2d, v16.2d, v0.2d
    fadd    v17.2d, v17.2d, v1.2d
    fadd    v18.2d, v18.2d, v2.2d
    fadd    v19.2d, v19.2d, v3.2d
    sub     v20.2d, v20.2d, v4.2d
    sub     v21.2d, v21.2d, v5.2d
    sub     v22.2d, v22.2d, v6.2d
    sub     v23.2d, v23.2d, v7.2d
    cmp     x8, x7
    b.lo    Lexact_loop
    // No NaN in the block: the next one tries the fast pass again.
    cmeq    v4.2d, v20.2d, v28.2d
    cmeq    v5.2d, v21.2d, v28.2d
    cmeq    v6.2d, v22.2d, v28.2d
    cmeq    v7.2d, v23.2d, v28.2d
    and     v4.16b, v4.16b, v5.16b
    and     v6.16b, v6.16b, v7.16b
    and     v4.16b, v4.16b, v6.16b
    uminv   s4, v4.4s
    fmov    w16, s4
    cbz     w16, 1f
    movi    d31, #0
1:
    // sum / count, with a count of 0 made 1 for the division and its result NaN.
    cmeq    v4.2d, v20.2d, #0
    cmeq    v5.2d, v21.2d, #0
    cmeq    v6.2d, v22.2d, #0
    cmeq    v7.2d, v23.2d, #0
    sub     v20.2d, v20.2d, v4.2d
    sub     v21.2d, v21.2d, v5.2d
    sub     v22.2d, v22.2d, v6.2d
    sub     v23.2d, v23.2d, v7.2d
    scvtf   v20.2d, v20.2d
    scvtf   v21.2d, v21.2d
    scvtf   v22.2d, v22.2d
    scvtf   v23.2d, v23.2d
    fdiv    v16.2d, v16.2d, v20.2d
    fdiv    v17.2d, v17.2d, v21.2d
    fdiv    v18.2d, v18.2d, v22.2d
    fdiv    v19.2d, v19.2d, v23.2d
    bit     v16.16b, v27.16b, v4.16b
    bit     v17.16b, v27.16b, v5.16b
    bit     v18.16b, v27.16b, v6.16b
    bit     v19.16b, v27.16b, v7.16b

Lstore:
    add     x16, x5, #7
    cmp     x16, x2
    b.hi    Lpartial
    add     x16, x1, x5, lsl #3
    stp     q16, q17, [x16]
    stp     q18, q19, [x16, #32]
    add     x5, x5, #8
    cmp     x5, x2
    b.ls    Lblock
    add     x0, x2, #1
    ret
Lpartial:
    // The last block, with fewer than eight rows: the spare lanes repeat the
    // last row and store the same value again.
    PUT     0, 16, 0
    PUT     1, 16, 1
    PUT     2, 17, 0
    PUT     3, 17, 1
    PUT     4, 18, 0
    PUT     5, 18, 1
    PUT     6, 19, 0
    PUT     7, 19, 1
    add     x0, x2, #1
    ret

Lnone:
    mov     x0, #0
    ret
