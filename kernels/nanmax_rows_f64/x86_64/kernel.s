.intel_syntax noprefix
# size_t nanmax_rows_f64(const double *a, double *out, size_t n, size_t cols,
#                        size_t step);
#
# rdi = a, rsi = out, rdx = n, rcx = cols >= 1, r8 = step >= 1. Row i is the
# cols elements from a + i * step, for as many rows as fit in n elements.
# Writes bottleneck's nanmax of each row to out and returns the number of
# rows, 0 with none.
#
# bottleneck starts each row at -inf and replaces it with each element v, in
# order, for which v >= extreme. A NaN never compares; among equal elements
# the last wins, which decides the sign of a zero; a row where no comparison
# held gives NaN. Every result but a zero has one bit pattern among the
# elements equal to it, so the order matters for a zero alone, and a row's
# elements can be taken in any grouping, some of them twice.
#
# `vmaxpd m, v, m` is "v if v > m, otherwise m": m when v is a NaN. With m
# starting at -inf it never holds a NaN, and it is bottleneck's value at one
# instruction per vector of four, except that of two equal values it keeps
# the earlier: only a zero differs, and a zero is fixed after.
#
# The way through is chosen once per call, from the width:
#   4..63 columns, four rows or more: four rows at a time. Each row is taken
#       as two, four, eight or sixteen vectors, the first and the last 4, 8,
#       16 or 32 elements of the row, into one vector of maxima; the four
#       vectors are
#       reduced together into one vector of the four rows' results, stored
#       at once. When the rows do not divide by four the last four rows are
#       taken again, overlapping results already written with the same
#       values.
#   any other width, or fewer than four rows: a row at a time. From 32
#       columns (64 with four rows or more) eight maxima over blocks of 32 elements, the elements left
#       after the blocks one more block ending at the row's last element;
#       under 4 columns one element at a time; between, as above.
# Every result is then tested: a zero is replaced by the row's last zero,
# found from the row's end, and -inf by NaN (bottleneck's NPY_NAN, the
# positive quiet NaN) when the row holds no number. `vmaxpd` raises nothing
# that is not masked, and a signalling NaN is taken as no comparison, as
# bottleneck's `>=` takes it.

.section .rodata
.p2align 3
# -inf, the starting maximum and the result to test for.
.Lstart:
    .quad 0xfff0000000000000
# bottleneck's NaN for a row with no number: NPY_NAN, the positive quiet NaN.
.Lnan:
    .quad 0x7ff8000000000000

# Bytes of one element, and of the eight vectors of a block.
.set ELEM, 8
.set BLOCK, 256
# Row widths in bytes at which the way through changes: 4, 8, 16, 32 and 64
# columns.
.set W4, 32
.set W8, 64
.set W16, 128
.set W32, 256
.set W64, 512
# Red-zone slots below rsp: the number of rows, returned at the end, and n's
# register while the fix-up borrows it.
.set ROWS_SLOT, -8
.set SAVE_SLOT, -16

# The vector at \p into the maximum \m, through the scratch register \t.
.macro TAKE m, t, p
    vmovupd \t, [\p]
    vmaxpd  \m, \t, \m
.endm

# Eight vectors at \p into the eight maxima ymm0 to ymm7.
.macro BLOCK8 p
    vmovupd ymm8, [\p]
    vmovupd ymm9, [\p + 32]
    vmovupd ymm10, [\p + 64]
    vmovupd ymm11, [\p + 96]
    vmovupd ymm12, [\p + 128]
    vmovupd ymm13, [\p + 160]
    vmovupd ymm14, [\p + 192]
    vmovupd ymm15, [\p + 224]
    vmaxpd  ymm0, ymm8, ymm0
    vmaxpd  ymm1, ymm9, ymm1
    vmaxpd  ymm2, ymm10, ymm2
    vmaxpd  ymm3, ymm11, ymm3
    vmaxpd  ymm4, ymm12, ymm4
    vmaxpd  ymm5, ymm13, ymm5
    vmaxpd  ymm6, ymm14, ymm6
    vmaxpd  ymm7, ymm15, ymm7
.endm

# The row at \p, of 4..7 columns (rcx bytes), into the vector of maxima \d:
# its first four elements and its last four. ymm15 = -inf, which takes a
# NaN out of the first vector. ymm4 and ymm5 are scratch.
.macro ROW4 d, p
    vmovupd ymm4, [\p]
    vmovupd ymm5, [\p + rcx - 32]
    vmaxpd  \d, ymm4, ymm15
    vmaxpd  \d, ymm5, \d
.endm

# As ROW4, 8..15 columns: the first eight elements and the last eight.
# ymm4 to ymm7 are scratch.
.macro ROW8 d, p
    vmovupd ymm4, [\p]
    vmovupd ymm5, [\p + 32]
    vmovupd ymm6, [\p + rcx - 64]
    vmovupd ymm7, [\p + rcx - 32]
    vmaxpd  ymm4, ymm4, ymm15
    vmaxpd  ymm5, ymm5, ymm15
    vmaxpd  ymm4, ymm6, ymm4
    vmaxpd  ymm5, ymm7, ymm5
    vmaxpd  \d, ymm4, ymm5
.endm

# As ROW4, 16..31 columns: the first 16 elements and the last 16. ymm4 to
# ymm11 are scratch.
.macro ROW16 d, p
    vmovupd ymm4, [\p]
    vmovupd ymm5, [\p + 32]
    vmovupd ymm6, [\p + 64]
    vmovupd ymm7, [\p + 96]
    vmovupd ymm8, [\p + rcx - 128]
    vmovupd ymm9, [\p + rcx - 96]
    vmovupd ymm10, [\p + rcx - 64]
    vmovupd ymm11, [\p + rcx - 32]
    vmaxpd  ymm4, ymm4, ymm15
    vmaxpd  ymm5, ymm5, ymm15
    vmaxpd  ymm6, ymm6, ymm15
    vmaxpd  ymm7, ymm7, ymm15
    vmaxpd  ymm4, ymm8, ymm4
    vmaxpd  ymm5, ymm9, ymm5
    vmaxpd  ymm6, ymm10, ymm6
    vmaxpd  ymm7, ymm11, ymm7
    vmaxpd  ymm4, ymm4, ymm5
    vmaxpd  ymm6, ymm6, ymm7
    vmaxpd  \d, ymm4, ymm6
.endm

# As ROW4, 32..63 columns: the first 32 elements and the last 32, four
# vectors at a time into four maxima. ymm4 to ymm11 are scratch.
.macro ROW32 d, p
    vmovupd ymm4, [\p]
    vmovupd ymm5, [\p + 32]
    vmovupd ymm6, [\p + 64]
    vmovupd ymm7, [\p + 96]
    vmaxpd  ymm4, ymm4, ymm15
    vmaxpd  ymm5, ymm5, ymm15
    vmaxpd  ymm6, ymm6, ymm15
    vmaxpd  ymm7, ymm7, ymm15
    TAKE4   \p+128, \p+160, \p+192, \p+224
    TAKE4   \p+rcx-256, \p+rcx-224, \p+rcx-192, \p+rcx-160
    TAKE4   \p+rcx-128, \p+rcx-96, \p+rcx-64, \p+rcx-32
    vmaxpd  ymm4, ymm4, ymm5
    vmaxpd  ymm6, ymm6, ymm7
    vmaxpd  \d, ymm4, ymm6
.endm

# Four vectors at the addresses \a to \d into the maxima ymm4 to ymm7,
# through ymm8 to ymm11.
.macro TAKE4 a, b, c, d
    vmovupd ymm8, [\a]
    vmovupd ymm9, [\b]
    vmovupd ymm10, [\c]
    vmovupd ymm11, [\d]
    vmaxpd  ymm4, ymm8, ymm4
    vmaxpd  ymm5, ymm9, ymm5
    vmaxpd  ymm6, ymm10, ymm6
    vmaxpd  ymm7, ymm11, ymm7
.endm

# Four rows at a time, each by the macro \row, from the row at rdi; their
# results to out at rsi. r9 to r11 point at the second to fourth rows.
.macro GROUP name, row
\name:
    lea     r9, [rdi + r8]
    lea     r10, [rdi + r8 * 2]
    lea     r11, [r9 + r8 * 2]
    \row    ymm0, rdi
    \row    ymm1, r9
    \row    ymm2, r10
    \row    ymm3, r11
    # The four vectors, rows r0 to r3, none holding a NaN, reduced to
    # [r0, r1, r2, r3]: the halves of r0 against each other and those of r2
    # (ymm4), the same for r1 and r3 (ymm6), then the two lanes of each.
    vperm2f128 ymm4, ymm0, ymm2, 0x21   # [r0 high, r2 low]
    vblendpd ymm5, ymm0, ymm2, 0xc      # [r0 low, r2 high]
    vperm2f128 ymm6, ymm1, ymm3, 0x21
    vblendpd ymm7, ymm1, ymm3, 0xc
    vmaxpd  ymm4, ymm4, ymm5
    vmaxpd  ymm6, ymm6, ymm7
    vunpcklpd ymm5, ymm4, ymm6
    vunpckhpd ymm7, ymm4, ymm6
    vmaxpd  ymm0, ymm5, ymm7
    vmovupd [rsi], ymm0
    # Any result a zero or -inf is fixed.
    vxorpd  xmm5, xmm5, xmm5
    vcmpeqpd ymm4, ymm0, ymm5
    vcmpeqpd ymm6, ymm0, ymm15
    vorpd   ymm4, ymm4, ymm6
    vtestpd ymm4, ymm4
    jnz     \name\()_fix
\name\()_next:
    lea     rdi, [rdi + r8 * 4]
    add     rsi, 32
    lea     r9, [rsi + 32]
    cmp     r9, rdx
    jbe     \name
    cmp     rsi, rdx
    jae     .Ldone
    # 1..3 rows are left: the last four rows, moved back by r9 - rdx bytes
    # of results, that many rows.
    sub     r9, rdx
    sub     rsi, r9
    shr     r9, 3
    imul    r9, r8
    sub     rdi, r9
    jmp     \name
\name\()_fix:
    mov     r9, rdi
    mov     r10, rsi
    mov     r11d, 4
    lea     rax, [rip + \name\()_next]
    jmp     .Lfix
.endm

.text
.globl nanmax_rows_f64
.type nanmax_rows_f64, @function
.p2align 4
nanmax_rows_f64:
    xor     eax, eax
    cmp     rdx, rcx
    jb      .Lnone_fit
    mov     rax, rdx
    sub     rax, rcx
    xor     edx, edx
    div     r8
    inc     rax                         # rows = (n - cols) / step + 1
    mov     [rsp + ROWS_SLOT], rax
    shl     rcx, 3                      # the row's width in bytes
    shl     r8, 3                       # the step in bytes
    lea     rdx, [rsi + rax * ELEM]     # the end of out
    vbroadcastsd ymm15, [rip + .Lstart]
    cmp     rax, 4
    jb      .Lrow
    cmp     rcx, W4
    jb      .Lrow
    cmp     rcx, W8
    jb      .Lg4
    cmp     rcx, W16
    jb      .Lg8
    cmp     rcx, W32
    jb      .Lg16
    cmp     rcx, W64
    jb      .Lg32
    jmp     .Lrow

    GROUP   .Lg4, ROW4
    GROUP   .Lg8, ROW8
    GROUP   .Lg16, ROW16
    GROUP   .Lg32, ROW32

    # A row at a time: the row from rdi to r10 into xmm0.
.p2align 4
.Lrow:
    lea     r10, [rdi + rcx]            # the row's end
    vbroadcastsd ymm0, [rip + .Lstart]
    cmp     rcx, W4
    jb      .Lrow_small
    vmovapd ymm1, ymm0
    cmp     rcx, W8
    jb      .Lrow_four
    vmovapd ymm2, ymm0
    vmovapd ymm3, ymm0
    cmp     rcx, W16
    jb      .Lrow_eight
    vmovapd ymm4, ymm0
    vmovapd ymm5, ymm0
    vmovapd ymm6, ymm0
    vmovapd ymm7, ymm0
    cmp     rcx, W32
    jb      .Lrow_sixteen

    # Blocks of 32 elements while a whole block lies before the last one,
    # then the last block, ending at the row's end.
    lea     r11, [r10 - BLOCK]          # the start of the last block
    mov     r9, rdi
    cmp     r9, r11
    jae     .Lrow_last
.p2align 4
.Lrow_loop:
    BLOCK8  r9
    add     r9, BLOCK
    cmp     r9, r11
    jb      .Lrow_loop
.Lrow_last:
    BLOCK8  r11
    jmp     .Lrow_combine8

.Lrow_sixteen:
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, rdi+32
    TAKE    ymm2, ymm10, rdi+64
    TAKE    ymm3, ymm11, rdi+96
    TAKE    ymm4, ymm12, r10-128
    TAKE    ymm5, ymm13, r10-96
    TAKE    ymm6, ymm14, r10-64
    TAKE    ymm7, ymm15, r10-32
.Lrow_combine8:
    vmaxpd  ymm0, ymm0, ymm4
    vmaxpd  ymm1, ymm1, ymm5
    vmaxpd  ymm2, ymm2, ymm6
    vmaxpd  ymm3, ymm3, ymm7
    jmp     .Lrow_combine4

.Lrow_eight:
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, rdi+32
    TAKE    ymm2, ymm10, r10-64
    TAKE    ymm3, ymm11, r10-32
.Lrow_combine4:
    vmaxpd  ymm0, ymm0, ymm2
    vmaxpd  ymm1, ymm1, ymm3
    jmp     .Lrow_combine2

.Lrow_four:
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, r10-32
.Lrow_combine2:
    vmaxpd  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vmaxpd  xmm0, xmm0, xmm1
    vpermilpd xmm1, xmm0, 1
    vmaxsd  xmm0, xmm0, xmm1
    jmp     .Lrow_store

.Lrow_small:
    # 1..3 columns: one element at a time.
    mov     r9, rdi
.Lrow_small_loop:
    vmovsd  xmm1, [r9]
    vmaxsd  xmm0, xmm1, xmm0
    add     r9, ELEM
    cmp     r9, r10
    jb      .Lrow_small_loop

.Lrow_store:
    vmovsd  [rsi], xmm0
    vxorpd  xmm1, xmm1, xmm1
    vucomisd xmm0, xmm1
    je      .Lrow_fix
    vucomisd xmm0, [rip + .Lstart]
    je      .Lrow_fix
.Lrow_next:
    add     rdi, r8
    add     rsi, ELEM
    cmp     rsi, rdx
    jb      .Lrow
    jmp     .Ldone
.Lrow_fix:
    mov     r9, rdi
    mov     r10, rsi
    mov     r11d, 1
    lea     rax, [rip + .Lrow_next]
    jmp     .Lfix

.Ldone:
    mov     rax, [rsp + ROWS_SLOT]
    vzeroupper
.Lnone_fit:
    ret

    # The fix-up of r11 results at r10, of the rows from r9 on, one every
    # r8 bytes; then on at rax. Each result holds no NaN; a zero or -inf is
    # not yet bottleneck's. rdx is borrowed and given back.
.Lfix:
    mov     [rsp + SAVE_SLOT], rdx
.Lfix_row:
    vmovsd  xmm0, [r10]
    vxorpd  xmm1, xmm1, xmm1
    vucomisd xmm0, xmm1
    je      .Lfix_zero
    vucomisd xmm0, [rip + .Lstart]
    je      .Lfix_none
.Lfix_next:
    add     r9, r8
    add     r10, ELEM
    dec     r11
    jnz     .Lfix_row
    mov     rdx, [rsp + SAVE_SLOT]
    jmp     rax

.Lfix_zero:
    # The row's last zero, from its end; one is there. `vucomisd` sets ZF
    # for a NaN as for an equal value, and PF only for the NaN.
    lea     rdx, [r9 + rcx]
.Lfix_zero_loop:
    vmovsd  xmm0, [rdx - ELEM]
    sub     rdx, ELEM
    vucomisd xmm0, xmm1
    jp      .Lfix_zero_loop
    jne     .Lfix_zero_loop
    vmovsd  [r10], xmm0
    jmp     .Lfix_next

.Lfix_none:
    # Every element of the row is -inf or NaN: -inf, already written, if one
    # is not a NaN; else NaN. rdx is the offset into the row.
    xor     edx, edx
.Lfix_none_loop:
    vmovsd  xmm1, [r9 + rdx]
    vucomisd xmm1, xmm1
    jnp     .Lfix_next
    add     rdx, ELEM
    cmp     rdx, rcx
    jb      .Lfix_none_loop
    vmovsd  xmm0, [rip + .Lnan]
    vmovsd  [r10], xmm0
    jmp     .Lfix_next

.size nanmax_rows_f64, . - nanmax_rows_f64
.section .note.GNU-stack,"",@progbits
