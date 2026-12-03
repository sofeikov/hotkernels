.intel_syntax noprefix
# size_t nanmax_cols_f64(const double *a, double *out, size_t n, size_t cols,
#                        size_t step);
#
# rdi = a, rsi = out, rdx = n, rcx = cols, r8 = step. Element (i, j) of the
# matrix is a[i * step + j], j < cols, for rows = (n - cols) / step + 1 rows
# (none when n < cols: return 0, write nothing). Writes bottleneck's nanmax
# of each column to out and returns cols. cols >= 1, step >= 1.
#
# bottleneck starts each column at -inf and replaces it with each element v,
# in row order, for which v >= extreme. A NaN never compares; among equal
# elements the last wins, which decides the sign of a zero. Here the same
# test is made in the same order, `vcmppd` (GE_OQ) and `vblendvpd`, so the
# results are bottleneck's bits. There is no "found" flag: a column that ends
# at -inf is read again at the end, and given NaN, the positive quiet NaN, if
# it holds no number.
#
# Columns are taken in blocks of W = 32, 16, 8, 4, 2 or 1, the largest that
# is not wider than the matrix, chosen once per call: W / 4 accumulators of
# four columns, ymm0 up (xmm0 for 2, its low lane for 1). Blocks start at
# column 0, W, 2W, ...; the columns left over are one more block that ends at
# the last column and overlaps the one before. Doing a column twice over the
# same rows gives the same bits, so the overlap is harmless.
#
# The rows are taken in tiles of about TILE_BYTES, so that a matrix wider
# than one block is read from memory once: for each tile, each block starts
# from out (from -inf in the first tile), runs over the tile's rows in order
# and is stored back to out.
#
# Registers: rdi the tile's first row, rsi out, rcx cols, r8 bytes from row to
# row, rdx rows from the tile on, r11 rows in the tile, rax the block's first
# column, r10 the row, r9 rows left in the block. Below rsp (red zone):
# TILE_ROWS rows per tile, A_START a, ROWS rows.

# Bytes of rows per tile: two thirds of the first-level data cache (48 KB).
.set TILE_BYTES, 32768
# Fewest rows in a tile, for rows wider than TILE_BYTES.
.set MIN_TILE_ROWS, 8
# Red-zone slots.
.set TILE_ROWS, -8
.set A_START, -16
.set ROWS, -24
# vcmppd predicate: greater than or equal, ordered, quiet.
.set GE_OQ, 0x1d

.section .rodata
.p2align 3
.Lneginf:
    .quad 0xfff0000000000000
.Lnan:
    .quad 0x7ff8000000000000

.text

# One vector of a row: v = the element, t = (v >= acc), acc = t ? v : acc.
.macro XROW ld, v, t, acc, off
    \ld     \v, [r10 + \off]
    vcmppd  \t, \v, \acc, GE_OQ
    vblendvpd \acc, \acc, \v, \t
.endm

# ---- The rows of one tile, in blocks of W columns.
#      ld: the load of one accumulator; r: the vector registers' prefix.
.macro PATH W, K, ld, r
.Ltile\W:
    mov     r11, [rsp + TILE_ROWS]
    cmp     r11, rdx
    cmova   r11, rdx                    # rows in this tile
    xor     eax, eax
.Lblock\W:
    lea     r10, [rax + \W]
    cmp     r10, rcx
    jbe     1f
    mov     rax, rcx                    # the last block ends at the last column
    sub     rax, \W
1:
    lea     r10, [rsi + rax * 8]
    cmp     rdi, [rsp + A_START]
    je      2f
    \ld     \r\()0, [r10]
    .if \K > 1
    \ld     \r\()1, [r10 + 32]
    .endif
    .if \K > 2
    \ld     \r\()2, [r10 + 64]
    \ld     \r\()3, [r10 + 96]
    .endif
    .if \K > 4
    \ld     \r\()4, [r10 + 128]
    \ld     \r\()5, [r10 + 160]
    \ld     \r\()6, [r10 + 192]
    \ld     \r\()7, [r10 + 224]
    .endif
    jmp     3f
2:  # the first tile: from -inf
    vbroadcastsd ymm0, [rip + .Lneginf]
    .irp k, 1, 2, 3, 4, 5, 6, 7
    .if \k < \K
    vmovapd ymm\k, ymm0
    .endif
    .endr
3:
    lea     r10, [rdi + rax * 8]
    mov     r9, r11
.p2align 4
.Lrow\W:
    .if \W >= 4
    XROW vmovupd, ymm8, ymm9, ymm0, 0
    .endif
    .if \W >= 8
    XROW vmovupd, ymm10, ymm11, ymm1, 32
    .endif
    .if \W >= 16
    XROW vmovupd, ymm12, ymm13, ymm2, 64
    XROW vmovupd, ymm14, ymm15, ymm3, 96
    .endif
    .if \W >= 32
    XROW vmovupd, ymm8, ymm9, ymm4, 128
    XROW vmovupd, ymm10, ymm11, ymm5, 160
    XROW vmovupd, ymm12, ymm13, ymm6, 192
    XROW vmovupd, ymm14, ymm15, ymm7, 224
    .endif
    .if \W == 2
    XROW vmovupd, xmm8, xmm9, xmm0, 0
    .endif
    .if \W == 1
    XROW vmovsd, xmm8, xmm9, xmm0, 0
    .endif
    add     r10, r8
    dec     r9
    jnz     .Lrow\W
    lea     r10, [rsi + rax * 8]
    .if \W >= 4
    vmovupd [r10], ymm0
    .endif
    .if \W >= 8
    vmovupd [r10 + 32], ymm1
    .endif
    .if \W >= 16
    vmovupd [r10 + 64], ymm2
    vmovupd [r10 + 96], ymm3
    .endif
    .if \W >= 32
    vmovupd [r10 + 128], ymm4
    vmovupd [r10 + 160], ymm5
    vmovupd [r10 + 192], ymm6
    vmovupd [r10 + 224], ymm7
    .endif
    .if \W == 2
    vmovupd [r10], xmm0
    .endif
    .if \W == 1
    vmovsd  [r10], xmm0
    .endif
    add     rax, \W
    cmp     rax, rcx
    jb      .Lblock\W
    mov     r10, r11
    imul    r10, r8
    add     rdi, r10                    # the next tile
    sub     rdx, r11
    jnz     .Ltile\W
    jmp     .Lfixup
.endm

.text
.globl nanmax_cols_f64
.type nanmax_cols_f64, @function
.p2align 4
nanmax_cols_f64:
    cmp     rdx, rcx
    jb      .Lnorows
    mov     [rsp + A_START], rdi
    mov     rax, rdx
    sub     rax, rcx
    xor     edx, edx
    div     r8
    inc     rax
    mov     rdx, rax                    # rows
    mov     [rsp + ROWS], rax
    shl     r8, 3                       # bytes from row to row
    # Rows per tile: all of them when they fit in TILE_BYTES, else
    # TILE_BYTES / row bytes, at least MIN_TILE_ROWS.
    mov     [rsp + TILE_ROWS], rax
    imul    rax, r8
    cmp     rax, TILE_BYTES
    jbe     .Lwidth
    mov     r9, rdx
    mov     eax, TILE_BYTES
    xor     edx, edx
    div     r8
    mov     rdx, r9
    mov     r9d, MIN_TILE_ROWS
    cmp     rax, r9
    cmovb   rax, r9
    mov     [rsp + TILE_ROWS], rax
.Lwidth:
    cmp     rcx, 32
    jae     .Ltile32
    cmp     rcx, 16
    jae     .Ltile16
    cmp     rcx, 8
    jae     .Ltile8
    cmp     rcx, 4
    jae     .Ltile4
    cmp     rcx, 2
    jae     .Ltile2
    jmp     .Ltile1

    PATH 32, 8, vmovupd, ymm
    PATH 16, 4, vmovupd, ymm
    PATH 8, 2, vmovupd, ymm
    PATH 4, 1, vmovupd, ymm
    PATH 2, 1, vmovupd, xmm
    PATH 1, 1, vmovsd, xmm

    # ---- A column at -inf holds no number but -inf: NaN if none at all.
.Lfixup:
    mov     rdi, [rsp + A_START]
    mov     rdx, [rsp + ROWS]
    mov     r11, [rip + .Lneginf]
    xor     eax, eax
.Lfix:
    cmp     [rsi + rax * 8], r11
    jne     .Lfixnext
    lea     r10, [rdi + rax * 8]
    mov     r9, rdx
.Lfixscan:
    vmovsd  xmm0, [r10]
    vucomisd xmm0, xmm0
    jnp     .Lfixnext                   # a number: -inf is the answer
    add     r10, r8
    dec     r9
    jnz     .Lfixscan
    mov     r9, [rip + .Lnan]
    mov     [rsi + rax * 8], r9
.Lfixnext:
    inc     rax
    cmp     rax, rcx
    jb      .Lfix
    mov     rax, rcx
    vzeroupper
    ret
.Lnorows:
    xor     eax, eax
    ret
.size nanmax_cols_f64, .-nanmax_cols_f64

.section .note.GNU-stack,"",@progbits
