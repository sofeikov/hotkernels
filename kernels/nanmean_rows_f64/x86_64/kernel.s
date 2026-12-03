.intel_syntax noprefix
# size_t nanmean_rows_f64(const double *a, double *out, size_t n, size_t cols,
#                         size_t step);
#
# rdi = a, rsi = out, rdx = n, rcx = cols >= 1, r8 = step >= 1. Row i is the
# cols elements from a + i * step, for as many rows as fit in n elements.
# Writes bottleneck's nanmean of each row to out and returns the number of
# rows, 0 with none.
#
# bottleneck sums a row's elements in order from +0.0, skipping NaN, and
# divides by the count of the others; a row with no number gives NaN (its
# NPY_NAN, the positive quiet NaN). Adding +0.0 for a NaN is the same as
# skipping it: the sum starts at +0.0, never becomes -0.0, and x + 0.0 is x.
# Each row's sum is one chain of additions in bottleneck's order, so the rows
# are taken side by side, one row to a lane:
#
#   8 rows or more   eight rows at a time, in two vectors of four rows (the
#                    rows from rdi in ymm0, the four after them in ymm2).
#                    A vector of one column of four rows is made from 16-byte
#                    loads: two columns of rows 0 and 2 in one vector (a load
#                    and a `vinsertf128` from memory), of rows 1 and 3 in
#                    another, and `vunpcklpd` and `vunpckhpd` of the two give
#                    the two columns, each [r0, r1, r2, r3]. Four columns at a
#                    time, then two, then one (`vmovsd` and `vmovhpd`).
#                    When the rows do not divide by eight the last eight rows
#                    are taken again, writing the same values over results
#                    already written.
#   4..7 rows        the same four rows at a time.
#   1..3 rows        a row at a time, one element at a time.
#
# The columns taken four at a time go in blocks of BLOCK_COLS columns, each
# first without a test for NaN: one `vaddpd` per column vector. A NaN makes
# its row's sum NaN, so after the block the sums are tested; if one is NaN
# the sums are put back as they were and the block is taken again exactly:
# per column vector `vcmpunordpd`, `vandnpd` (a NaN adds +0.0), `vaddpd`,
# and the mask added to the counts (ymm1, ymm3), which start at cols. A sum
# can also turn NaN from an infinity of each sign, with no NaN in the block;
# the exact way gives it as well. A block that held a NaN is followed by
# another exact one, until a block holds none, so rows that hold a NaN in
# every block pay for one block taken twice, not one in every block. The
# columns left after the fours are always taken exactly.
#
# The mean of a lane is sum / max(count, 1), and NaN where the count is 0,
# so no division is by zero. The counts are below 2^52 and become doubles by
# the bits of 2^52 or-ed in and 2^52 subtracted.

.section .rodata
.p2align 5
# 2^52: or-ed into an integer below 2^52 it makes the double 2^52 + integer.
.Lmagic:
    .quad 0x4330000000000000, 0x4330000000000000, 0x4330000000000000, 0x4330000000000000
.Lone:
    .double 1.0, 1.0, 1.0, 1.0
# bottleneck's NaN for a row with no number: NPY_NAN, the positive quiet NaN.
.Lnan:
    .quad 0x7ff8000000000000, 0x7ff8000000000000, 0x7ff8000000000000, 0x7ff8000000000000

# Bytes of one element, and of the column offsets inside a 16-byte load.
.set ELEM, 8
.set HALF, 16
# Bytes of four elements: the columns taken in one step of the main loop.
.set QUAD, 32
# Columns in a block taken without the test for NaN, and its bytes in a row.
# The test and the copy of the sums cost a few instructions per block.
.set BLOCK_COLS, 64
.set BLOCK_BYTES, BLOCK_COLS * ELEM
# Red-zone slots below rsp: the number of rows, returned at the end; the end
# of out; the number of columns, which the counts start at; the column
# pointer where the block being taken started.
.set ROWS_SLOT, -8
.set END_SLOT, -16
.set COLS_SLOT, -24
.set START_SLOT, -32

# The column vector \v, of four rows, into the sums \s and, when \exact is 1,
# the counts \c, less one for each NaN. \m is scratch.
.macro ACC exact, s, c, v, m
.if \exact
    vcmpunordpd \m, \v, \v
    vandnpd \v, \m, \v
    vaddpd  \s, \s, \v
    vpaddq  \c, \c, \m
.else
    vaddpd  \s, \s, \v
.endif
.endm

# Columns j to j + 3 of the four rows at \b, \b + r8, \b + 2 * r8, \b + r10
# (r10 = 3 * r8), where \b points at column j of the first, into the sums \s
# and the counts \c, in column order. ymm4 to ymm11 are scratch.
.macro QUADCOLS exact, b, s, c
    vmovupd xmm4, [\b]
    vinsertf128 ymm4, ymm4, [\b + r8 * 2], 1
    vmovupd xmm5, [\b + r8]
    vinsertf128 ymm5, ymm5, [\b + r10], 1
    vmovupd xmm6, [\b + HALF]
    vinsertf128 ymm6, ymm6, [\b + r8 * 2 + HALF], 1
    vmovupd xmm7, [\b + r8 + HALF]
    vinsertf128 ymm7, ymm7, [\b + r10 + HALF], 1
    vunpcklpd ymm8, ymm4, ymm5
    vunpckhpd ymm9, ymm4, ymm5
    vunpcklpd ymm10, ymm6, ymm7
    vunpckhpd ymm11, ymm6, ymm7
    ACC     \exact, \s, \c, ymm8, ymm4
    ACC     \exact, \s, \c, ymm9, ymm5
    ACC     \exact, \s, \c, ymm10, ymm6
    ACC     \exact, \s, \c, ymm11, ymm7
.endm

# Columns j and j + 1, exactly, as QUADCOLS.
.macro PAIRCOLS b, s, c
    vmovupd xmm4, [\b]
    vinsertf128 ymm4, ymm4, [\b + r8 * 2], 1
    vmovupd xmm5, [\b + r8]
    vinsertf128 ymm5, ymm5, [\b + r10], 1
    vunpcklpd ymm8, ymm4, ymm5
    vunpckhpd ymm9, ymm4, ymm5
    ACC     1, \s, \c, ymm8, ymm4
    ACC     1, \s, \c, ymm9, ymm5
.endm

# Column j, exactly, as QUADCOLS.
.macro ONECOL b, s, c
    vmovsd  xmm4, [\b]
    vmovhpd xmm4, xmm4, [\b + r8]
    vmovsd  xmm5, [\b + r8 * 2]
    vmovhpd xmm5, xmm5, [\b + r10]
    vinsertf128 ymm8, ymm4, xmm5, 1
    ACC     1, \s, \c, ymm8, ymm4
.endm

# The columns from r11 (and r9 for the second set) to rdx, four at a time,
# into the sums and counts of \sets sets.
.macro COLUMNS exact, sets
    QUADCOLS \exact, r11, ymm0, ymm1
.if \sets == 2
    QUADCOLS \exact, r9, ymm2, ymm3
    add     r9, QUAD
.endif
    add     r11, QUAD
.endm

# The means of four rows from their sums \s and counts \c, into \s. ymm4 to
# ymm6 are scratch.
.macro MEANS s, c
    vpxor   xmm6, xmm6, xmm6
    vpcmpeqq ymm4, \c, ymm6             # the rows with no number
    vpor    ymm5, \c, [rip + .Lmagic]
    vsubpd  ymm5, ymm5, [rip + .Lmagic] # the counts as doubles
    vmaxpd  ymm5, ymm5, [rip + .Lone]
    vdivpd  \s, \s, ymm5
    vblendvpd \s, \s, [rip + .Lnan], ymm4
.endm

# \sets (1 or 2) sets of four rows at a time, the first at rdi and the second
# at rdi + 4 * r8; their means to out at rsi. r11 walks the columns of the
# first set and r9 those of the second; rax is where the columns taken four
# at a time end, rdx where the block being taken ends.
.macro GROUP name, sets
\name:
    vxorpd  xmm0, xmm0, xmm0
    vpbroadcastq ymm1, [rsp + COLS_SLOT]
.if \sets == 2
    vxorpd  xmm2, xmm2, xmm2
    vmovdqa ymm3, ymm1
    lea     r9, [rdi + r8 * 4]
.endif
    mov     r11, rdi
    mov     rax, rcx
    and     rax, -QUAD
    add     rax, rdi                    # the end of the columns taken by four
\name\()_fast:
    # A block without the test, the sums kept in ymm12 and ymm13.
    cmp     r11, rax
    jae     \name\()_pair
    lea     rdx, [r11 + BLOCK_BYTES]
    cmp     rdx, rax
    cmova   rdx, rax
    mov     [rsp + START_SLOT], r11
    vmovapd ymm12, ymm0
.if \sets == 2
    vmovapd ymm13, ymm2
.endif
.p2align 4
\name\()_fast_loop:
    COLUMNS 0, \sets
    cmp     r11, rdx
    jb      \name\()_fast_loop
.if \sets == 2
    vcmpunordpd ymm4, ymm0, ymm2
.else
    vcmpunordpd ymm4, ymm0, ymm0
.endif
    vtestpd ymm4, ymm4
    jz      \name\()_fast
    # A sum is NaN: the block again, exactly, from the sums kept.
    mov     r11, [rsp + START_SLOT]
    vmovapd ymm0, ymm12
.if \sets == 2
    lea     r9, [r11 + r8 * 4]
    vmovapd ymm2, ymm13
.endif
\name\()_exact:
    # A block with the test, the counts kept in ymm14 and ymm15 to see
    # whether it held a NaN.
    vmovdqa ymm14, ymm1
.if \sets == 2
    vmovdqa ymm15, ymm3
.endif
.p2align 4
\name\()_exact_loop:
    COLUMNS 1, \sets
    cmp     r11, rdx
    jb      \name\()_exact_loop
    vpcmpeqq ymm4, ymm1, ymm14
.if \sets == 2
    vpcmpeqq ymm5, ymm3, ymm15
    vpand   ymm4, ymm4, ymm5
.endif
    vmovmskpd edx, ymm4
    cmp     edx, 0xf
    je      \name\()_fast               # no NaN in the block
    cmp     r11, rax
    jae     \name\()_pair
    lea     rdx, [r11 + BLOCK_BYTES]
    cmp     rdx, rax
    cmova   rdx, rax
    jmp     \name\()_exact
\name\()_pair:
    test    cl, HALF
    jz      \name\()_one
    PAIRCOLS r11, ymm0, ymm1
.if \sets == 2
    PAIRCOLS r9, ymm2, ymm3
    add     r9, HALF
.endif
    add     r11, HALF
\name\()_one:
    test    cl, ELEM
    jz      \name\()_means
    ONECOL  r11, ymm0, ymm1
.if \sets == 2
    ONECOL  r9, ymm2, ymm3
.endif
\name\()_means:
    MEANS   ymm0, ymm1
    vmovupd [rsi], ymm0
.if \sets == 2
    MEANS   ymm2, ymm3
    vmovupd [rsi + QUAD], ymm2
.endif
    # On to the next rows; when fewer than a group are left, the last group
    # of rows, moved back by r9 - the end of out bytes of results, that many
    # rows.
.if \sets == 2
    lea     rdi, [rdi + r8 * 8]
.else
    lea     rdi, [rdi + r8 * 4]
.endif
    add     rsi, QUAD * \sets
    lea     r9, [rsi + QUAD * \sets]
    cmp     r9, [rsp + END_SLOT]
    jbe     \name
    cmp     rsi, [rsp + END_SLOT]
    jae     .Ldone
    sub     r9, [rsp + END_SLOT]
    sub     rsi, r9
    shr     r9, 3
    imul    r9, r8
    sub     rdi, r9
    jmp     \name
.endm

.text
.globl nanmean_rows_f64
.type nanmean_rows_f64, @function
.p2align 4
nanmean_rows_f64:
    cmp     rdx, rcx
    jae     .Lfit
    xor     eax, eax
    ret
.Lfit:
    mov     [rsp + COLS_SLOT], rcx
    mov     rax, rdx
    sub     rax, rcx
    xor     edx, edx
    div     r8
    inc     rax                         # rows = (n - cols) / step + 1
    mov     [rsp + ROWS_SLOT], rax
    shl     rcx, 3                      # the row's width in bytes
    shl     r8, 3                       # the step in bytes
    lea     r10, [r8 + r8 * 2]          # three steps
    lea     rdx, [rsi + rax * ELEM]     # the end of out
    mov     [rsp + END_SLOT], rdx
    cmp     rax, 8
    jae     .Lg8
    cmp     rax, 4
    jae     .Lg4
    jmp     .Lrow

    GROUP   .Lg8, 2
    GROUP   .Lg4, 1

    # A row at a time, one element at a time: the sum in xmm0, the count in
    # r9, the row's end in r10; rdx is the end of out.
.p2align 4
.Lrow:
    vxorpd  xmm0, xmm0, xmm0
    xor     r9d, r9d
    mov     r11, rdi
    lea     r10, [rdi + rcx]
.Lrow_loop:
    vmovsd  xmm1, [r11]
    vcmpordsd xmm2, xmm1, xmm1
    vandpd  xmm1, xmm1, xmm2
    vaddsd  xmm0, xmm0, xmm1
    vmovq   rax, xmm2
    sub     r9, rax                     # the mask is -1 for a number
    add     r11, ELEM
    cmp     r11, r10
    jb      .Lrow_loop
    vmovsd  xmm1, [rip + .Lnan]
    test    r9, r9
    jz      .Lrow_store
    vcvtsi2sd xmm1, xmm1, r9
    vdivsd  xmm1, xmm0, xmm1
.Lrow_store:
    vmovsd  [rsi], xmm1
    add     rdi, r8
    add     rsi, ELEM
    cmp     rsi, rdx
    jb      .Lrow

.Ldone:
    mov     rax, [rsp + ROWS_SLOT]
    vzeroupper
    ret

.size nanmean_rows_f64, . - nanmean_rows_f64
.section .note.GNU-stack,"",@progbits
