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
# elements the last wins, which decides the sign of a zero. The kernel makes
# two passes, the second only when the first's results say so.
#
# The fast pass takes each column's maximum with one `vmaxpd` per vector of
# four columns, from -inf: acc = v > acc ? v : acc. `vmaxpd` returns its
# second operand when either is a NaN, so with v first a NaN, quiet or
# signalling, leaves acc as it was. That is bottleneck's value, so its bits,
# except where they can differ:
#   +-0.0  equal elements keep the first, where bottleneck keeps the last,
#          and +0.0 and -0.0 are equal.
#   -inf   the column held -inf and otherwise only NaN (the answer), or
#          nothing but NaN (bottleneck's NaN).
# If any result is one of these, the exact pass runs every block of columns
# that has one again, from -inf over all the rows: `vcmppd` (GE_OQ, v >=
# extreme) and `vblendvpd`, bottleneck's test in its order, so its bits.
# There is no "found" flag: a column the exact pass leaves at -inf is read
# again at the end, and given NaN, the positive quiet NaN, if it holds no
# number.
#
# Columns are taken in blocks of W = 32, 16, 8, 4, 2 or 1, the largest that
# is not wider than the matrix, chosen once per call: W / 4 accumulators of
# four columns, ymm0 up (xmm0 for 2, its low lane for 1). Blocks start at
# column 0, W, 2W, ...; the columns left over are one more block that ends at
# the last column and overlaps the one before. Doing a column twice over the
# same rows gives the same bits in either pass, so the overlap is harmless.
#
# The fast pass takes the rows in tiles of about TILE_BYTES, so that a matrix
# wider than one block is read from memory once: for each tile, each block
# starts from out (from -inf in the first tile), runs over the tile's rows in
# order and is stored back to out. The exact pass takes all the rows as one
# tile.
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
# vcmppd predicates: equal, and greater than or equal; ordered, quiet.
.set EQ_OQ, 0x00
.set GE_OQ, 0x1d

.section .rodata
.p2align 3
.Lneginf:
    .quad 0xfff0000000000000
.Lnan:
    .quad 0x7ff8000000000000

.text

# One vector of a row in the exact pass: t = (v >= acc), acc = t ? v : acc.
.macro XROW ld, v, t, acc, off
    \ld     \v, [r10 + \off]
    vcmppd  \t, \v, \acc, GE_OQ
    vblendvpd \acc, \acc, \v, \t
.endm

# The same in the fast pass: acc = v > acc ? v : acc, and acc for a NaN v.
.macro FROW ld, v, t, acc, off
    \ld     \v, [r10 + \off]
    vmaxpd  \acc, \v, \acc
.endm

# The accumulators of a block of W columns from out at r10.
.macro ACCLOAD W
    .if \W >= 4
    vmovupd ymm0, [r10]
    .endif
    .if \W >= 8
    vmovupd ymm1, [r10 + 32]
    .endif
    .if \W >= 16
    vmovupd ymm2, [r10 + 64]
    vmovupd ymm3, [r10 + 96]
    .endif
    .if \W >= 32
    vmovupd ymm4, [r10 + 128]
    vmovupd ymm5, [r10 + 160]
    vmovupd ymm6, [r10 + 192]
    vmovupd ymm7, [r10 + 224]
    .endif
    .if \W == 2
    vmovupd xmm0, [r10]
    .endif
    .if \W == 1
    vmovsd  xmm0, [r10]
    .endif
.endm

# The accumulators of a block of W columns to out at r10.
.macro ACCSTORE W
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
.endm

# Every accumulator of a block of W columns at -inf.
.macro ACCINIT W
    vbroadcastsd ymm0, [rip + .Lneginf]
    .irp k, 1, 2, 3, 4, 5, 6, 7
    .if \k < \W / 4
    vmovapd ymm\k, ymm0
    .endif
    .endr
.endm

# One row of a block of W columns at r10, with the row macro `row`.
.macro ROW W, row
    .if \W >= 4
    \row vmovupd, ymm8, ymm9, ymm0, 0
    .endif
    .if \W >= 8
    \row vmovupd, ymm10, ymm11, ymm1, 32
    .endif
    .if \W >= 16
    \row vmovupd, ymm12, ymm13, ymm2, 64
    \row vmovupd, ymm14, ymm15, ymm3, 96
    .endif
    .if \W >= 32
    \row vmovupd, ymm8, ymm9, ymm4, 128
    \row vmovupd, ymm10, ymm11, ymm5, 160
    \row vmovupd, ymm12, ymm13, ymm6, 192
    \row vmovupd, ymm14, ymm15, ymm7, 224
    .endif
    .if \W == 2
    \row vmovupd, xmm8, xmm9, xmm0, 0
    .endif
    .if \W == 1
    \row vmovsd, xmm8, xmm9, xmm0, 0
    .endif
.endm

# rax = the first column of the block at rax, moved back to end at the last
# column if it would pass it.
.macro BLOCKSTART W
    lea     r10, [rax + \W]
    cmp     r10, rcx
    jbe     1f
    mov     rax, rcx
    sub     rax, \W
1:
.endm

# Jump to \prefix\W for the block width of the matrix.
.macro DISPATCH prefix
    cmp     rcx, 32
    jae     \prefix\()32
    cmp     rcx, 16
    jae     \prefix\()16
    cmp     rcx, 8
    jae     \prefix\()8
    cmp     rcx, 4
    jae     \prefix\()4
    cmp     rcx, 2
    jae     \prefix\()2
    jmp     \prefix\()1
.endm

# ---- The fast pass, in blocks of W columns, tile by tile.
.macro FAST W
.Lftile\W:
    mov     r11, [rsp + TILE_ROWS]
    cmp     r11, rdx
    cmova   r11, rdx                    # rows in this tile
    xor     eax, eax
.Lfblock\W:
    BLOCKSTART \W
    lea     r10, [rsi + rax * 8]
    cmp     rdi, [rsp + A_START]
    je      2f
    ACCLOAD \W
    jmp     3f
2:  # the first tile: from -inf
    ACCINIT \W
3:
    lea     r10, [rdi + rax * 8]
    mov     r9, r11
.p2align 4
.Lfrow\W:
    ROW \W, FROW
    add     r10, r8
    dec     r9
    jnz     .Lfrow\W
    lea     r10, [rsi + rax * 8]
    ACCSTORE \W
    add     rax, \W
    cmp     rax, rcx
    jb      .Lfblock\W
    mov     r10, r11
    imul    r10, r8
    add     rdi, r10                    # the next tile
    sub     rdx, r11
    jnz     .Lftile\W
    jmp     .Lcheck
.endm

# ---- The exact pass, in blocks of W columns, over all the rows of each
#      block whose fast results hold a zero or -inf.
.macro EXACT W
.Leblock\W:
    BLOCKSTART \W
    lea     r10, [rsi + rax * 8]
    mov     r9d, \W
4:
    mov     r11, [r10]
    cmp     r11, [rip + .Lneginf]
    je      5f
    add     r11, r11                    # 0 for either zero
    jz      5f
    add     r10, 8
    dec     r9d
    jnz     4b
    jmp     6f                          # the fast results are right
5:
    ACCINIT \W
    lea     r10, [rdi + rax * 8]
    mov     r9, rdx
.p2align 4
.Lerow\W:
    ROW \W, XROW
    add     r10, r8
    dec     r9
    jnz     .Lerow\W
    lea     r10, [rsi + rax * 8]
    ACCSTORE \W
6:
    add     rax, \W
    cmp     rax, rcx
    jb      .Leblock\W
    jmp     .Lfixup
.endm

.text
.globl nanmax_cols_f64
.type nanmax_cols_f64, @function
.p2align 4
nanmax_cols_f64:
    xor     eax, eax
    cmp     rdx, rcx
    jae     .Lrows
    ret                                 # no rows: return 0, write nothing
.Lrows:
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
    DISPATCH .Lftile

    FAST 32
    FAST 16
    FAST 8
    FAST 4
    FAST 2
    FAST 1

    # ---- Does any fast result hold a zero or -inf?
.Lcheck:
    cmp     rcx, 4
    jb      .Lcheckscalar
    vxorpd  xmm1, xmm1, xmm1
    vbroadcastsd ymm2, [rip + .Lneginf]
    xor     eax, eax
.Lcheckvec:
    BLOCKSTART 4
    vmovupd ymm0, [rsi + rax * 8]
    vcmppd  ymm3, ymm0, ymm1, EQ_OQ
    vcmppd  ymm4, ymm0, ymm2, EQ_OQ
    vorpd   ymm3, ymm3, ymm4
    vtestpd ymm3, ymm3
    jnz     .Lredo
    add     rax, 4
    cmp     rax, rcx
    jb      .Lcheckvec
    jmp     .Ldone
.Lcheckscalar:
    xor     eax, eax
.Lcheckone:
    mov     r11, [rsi + rax * 8]
    cmp     r11, [rip + .Lneginf]
    je      .Lredo
    add     r11, r11                    # 0 for either zero
    jz      .Lredo
    inc     rax
    cmp     rax, rcx
    jb      .Lcheckone
    jmp     .Ldone

.Lredo:
    mov     rdi, [rsp + A_START]
    mov     rdx, [rsp + ROWS]
    xor     eax, eax
    DISPATCH .Leblock

    EXACT 32
    EXACT 16
    EXACT 8
    EXACT 4
    EXACT 2
    EXACT 1

    # ---- A column at -inf holds no number but -inf: NaN if none at all.
.Lfixup:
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
.Ldone:
    mov     rax, rcx
    vzeroupper
    ret
.size nanmax_cols_f64, .-nanmax_cols_f64

.section .note.GNU-stack,"",@progbits
