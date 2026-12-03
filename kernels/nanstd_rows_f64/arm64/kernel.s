// size_t nanstd_rows_f64(const double *a, double *out, size_t n, size_t cols, size_t step, int64_t ddof);
//
// x0 = a, x1 = out, x2 = n, x3 = cols, x4 = step, x5 = ddof. Element (i, j)
// of the matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1
// rows (none when n < cols: return 0, write nothing). Writes bottleneck's
// nanstd of each row to out and returns rows. cols >= 1, step >= 1.
//
// bottleneck makes two passes over each row in order: the sum from +0.0 and
// the count of the elements that are not NaN; then, if the count exceeds
// ddof, the sum from +0.0 of (v - mean) * (v - mean) over the same elements,
// with mean = sum / count, and sqrt(sum / (count - ddof)); NaN otherwise. Its
// ARM64 build fuses the square and the add into one `fmadd`, rounded once, and
// so does this kernel (`fmla`). Each pass is one chain of additions per row.
// The kernel keeps each row's chains and runs eight rows' chains side by
// side, a column at a time, in four vectors of two rows: v16 holds rows 0 and
// 1 of the block, v17 rows 2 and 3, and so on. Each row is loaded through a
// pointer of its own, x8 to x15, the second row of a pair into the high lane
// with `ld1`. A block past the last row repeats the last row in its spare
// lanes, which computes the same result again and stores it to the same place.
//
// The first pass is nanmean_rows_f64's:
//   fast    plain sums, no NaN test: one `fadd` per vector. A NaN anywhere in
//           a row makes its sum NaN, so every CHUNK columns the four sums are
//           tested (`fmax` keeps a NaN), and a NaN sends the block to the
//           exact pass from its first column. Without one every count is cols.
//   exact   `fcmeq` of each element with itself, `and` to make a NaN +0.0
//           (the same as skipping it: the sum starts at +0.0, never becomes
//           -0.0, and x + 0.0 is x), `fadd`, and the mask subtracted from a
//           count (all ones is -1).
// A block that needed the exact pass starts the next one in it too (the mode
// in d31), until a block finds no NaN.
//
// The second pass always masks: `fsub` of the mean, `and` with the element's
// own `fcmeq`, `fmla`. A NaN adds 0 * 0 = +0.0. Its chain waits on `fmla`,
// so the test costs nothing.
//
// No division by zero: a count of 0 is made 1 for the mean, and a count that
// does not exceed ddof makes the divisor 1 and the result NaN (the positive
// quiet NaN).
//
// Registers: x2 rows - 1, x4 bytes from row to row, x5 the block's first row,
// x6 columns left in the fast pass, x7 where x8 ends this chunk or pass, x8 to
// x15 the rows' pointers, x16 and x17 scratch. v16 to v19 sums, then means;
// v20 to v23 counts; v24 to v27 the second sums; v28 cols as an integer, v29
// ddof, v30 NaN, d31 the mode.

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

// The mean of pair \k: sum v\s / count v\c, a count of 0 made 1, into v\s.
.macro MEAN s, c, t, z
    cmeq    v\z\().2d, v\c\().2d, #0
    sub     v\t\().2d, v\c\().2d, v\z\().2d
    scvtf   v\t\().2d, v\t\().2d
    fdiv    v\s\().2d, v\s\().2d, v\t\().2d
.endm

// The result of a pair: sqrt(v\q / (count v\c - ddof)) where the count
// exceeds ddof, NaN elsewhere, into v\q. v\m is scratch, v\c is spent.
.macro RESULT q, c, m
    cmge    v\m\().2d, v29.2d, v\c\().2d        // count <= ddof: no result
    sub     v\c\().2d, v\c\().2d, v29.2d
    bic     v\c\().16b, v\c\().16b, v\m\().16b
    sub     v\c\().2d, v\c\().2d, v\m\().2d     // the divisor 1 there
    scvtf   v\c\().2d, v\c\().2d
    fdiv    v\q\().2d, v\q\().2d, v\c\().2d
    fsqrt   v\q\().2d, v\q\().2d
    bit     v\q\().16b, v30.16b, v\m\().16b
.endm

.text
.globl _nanstd_rows_f64
.p2align 2
_nanstd_rows_f64:
    cmp     x2, x3
    b.lo    Lnone
    dup     v29.2d, x5
    sub     x2, x2, x3
    udiv    x2, x2, x4                  // rows - 1
    lsl     x4, x4, #3
    mov     x5, #0
    dup     v28.2d, x3
    movz    x16, #QUIET_NAN_HI, lsl #48
    dup     v30.2d, x16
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
    mov     v20.16b, v28.16b
    mov     v21.16b, v28.16b
    mov     v22.16b, v28.16b
    mov     v23.16b, v28.16b
    b       Lsecond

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
    cbz     w16, Lsecond
    movi    d31, #0

Lsecond:
    MEAN    16, 20, 0, 4
    MEAN    17, 21, 1, 5
    MEAN    18, 22, 2, 6
    MEAN    19, 23, 3, 7
    // Back to the rows' first elements.
    sub     x8, x8, x3, lsl #3
    sub     x9, x9, x3, lsl #3
    sub     x10, x10, x3, lsl #3
    sub     x11, x11, x3, lsl #3
    sub     x12, x12, x3, lsl #3
    sub     x13, x13, x3, lsl #3
    sub     x14, x14, x3, lsl #3
    sub     x15, x15, x3, lsl #3
    movi    v24.2d, #0
    movi    v25.2d, #0
    movi    v26.2d, #0
    movi    v27.2d, #0
    add     x7, x8, x3, lsl #3
Lsecond_loop:
    LOAD
    fcmeq   v4.2d, v0.2d, v0.2d
    fcmeq   v5.2d, v1.2d, v1.2d
    fcmeq   v6.2d, v2.2d, v2.2d
    fcmeq   v7.2d, v3.2d, v3.2d
    fsub    v0.2d, v0.2d, v16.2d
    fsub    v1.2d, v1.2d, v17.2d
    fsub    v2.2d, v2.2d, v18.2d
    fsub    v3.2d, v3.2d, v19.2d
    and     v0.16b, v0.16b, v4.16b
    and     v1.16b, v1.16b, v5.16b
    and     v2.16b, v2.16b, v6.16b
    and     v3.16b, v3.16b, v7.16b
    fmla    v24.2d, v0.2d, v0.2d
    fmla    v25.2d, v1.2d, v1.2d
    fmla    v26.2d, v2.2d, v2.2d
    fmla    v27.2d, v3.2d, v3.2d
    cmp     x8, x7
    b.lo    Lsecond_loop
    RESULT  24, 20, 4
    RESULT  25, 21, 5
    RESULT  26, 22, 6
    RESULT  27, 23, 7

    add     x16, x5, #7
    cmp     x16, x2
    b.hi    Lpartial
    add     x16, x1, x5, lsl #3
    stp     q24, q25, [x16]
    stp     q26, q27, [x16, #32]
    add     x5, x5, #8
    cmp     x5, x2
    b.ls    Lblock
    add     x0, x2, #1
    ret
Lpartial:
    // The last block, with fewer than eight rows: the spare lanes repeat the
    // last row and store the same value again.
    PUT     0, 24, 0
    PUT     1, 24, 1
    PUT     2, 25, 0
    PUT     3, 25, 1
    PUT     4, 26, 0
    PUT     5, 26, 1
    PUT     6, 27, 0
    PUT     7, 27, 1
    add     x0, x2, #1
    ret

Lnone:
    mov     x0, #0
    ret
