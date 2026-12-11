.intel_syntax noprefix
# size_t any_rows_bool(const bool *m, bool *out, size_t n, size_t cols);
#
# rdi = m, rsi = out, rdx = n, rcx = cols. m holds n / cols whole rows of
# cols elements; out[r] = 1 if any element of row r is non-zero, else 0. Returns
# the number of rows and writes exactly that many bytes (each 0 or 1). cols >= 1.
# Any non-zero byte of m counts as True.
#
# No division: a row is taken while cols elements are left, and the row count
# is how far out has advanced.
#
# Paths, by cols, chosen once at entry:
#   1        the result is the matrix: a copy, 128 bytes per step.
#   8        a row is a 64-bit lane. 32 rows per block: eight vectors of m
#            are narrowed to one of out by seven packs. The rows left as for
#            rows of four.
#   4        a row is a 32-bit lane. 32 rows per block: four vectors of m are
#            narrowed to one of out by three packs. The rows left under a
#            block are done by one more block that ends at the last row; under
#            32 rows the same in steps of eight, under eight one at a time.
#   16..32   with 32 rows or more: blocks of 32 rows. Each row becomes 16
#            bytes, its first 16 or'ed with its last 16; rows k and k + 16
#            share a register, and the sixteen registers are narrowed to one
#            of out by fifteen packs. The rows left under a block take the
#            path below.
#   1..32    one 32-byte load at the row's start and `vptest` against a
#            vector whose first cols bytes are set, then `setnz` to out: eight
#            rows per step, then four, then one. A row that starts in the
#            last 31 bytes of m cannot be loaded that way: the bits of the
#            last 32 bytes of m go to a register with `vpmovmskb`, and each
#            of those rows is cols bits of it. With n under 32 the bits of
#            all of m are gathered a byte at a time.
#   33..64   the row's first 32 bytes or'ed with its last 32, which overlap:
#            four rows per step, then one.
#   65..     one row at a time, ending at the first step that holds a true
#            element: the first 64 bytes, then 128 per step, the last 128
#            ending at the row's end; rows of up to 128 the first 64 and the
#            last 64.
#
# Any non-zero byte of m counts as True on every path, and every byte written
# to out is 0 or 1.
#
# One `vptest` and one `setnz` per row is the limit of the `vptest` path:
# `vptest` needs port 0, and `setnz` and the loop's branch port 0 or 6. The
# packs of the paths of 4, 8 and 16..32 run on port 5 alone.

.section .rodata
.p2align 6
# 32 bytes of ones, then 32 of zeros. The 32 bytes that start cols before
# .Lrow_end have their first cols bytes set.
    .fill 32, 1, 0xff
.Lrow_end:
    .fill 32, 1, 0

# Bytes in one vector.
.set VEC, 32
# Rows of four in one block, which is four vectors of m and one of out, and
# in one step of the rows left under a block.
.set FOUR_BLOCK, 32
.set FOUR_STEP, 8

# 32 rows of four at \src to the 32 bytes at \dst. ymm5 = 1 in every byte.
# The rows are packed as they are, with no compare: a 32-bit lane of bytes
# that are 0 or 1 is zero or a positive number, signed saturation narrows a
# positive number to a positive number, and the minimum with 1 leaves 0 or 1.
# Each vector is put together from two 16-byte loads 64 bytes apart, so that
# the packs, which work within each half of a register, leave the rows in
# order and no permute is needed.
.macro FOUR_ROWS_32 src, dst
    vmovdqu xmm1, [\src]
    vmovdqu xmm2, [\src + 16]
    vmovdqu xmm3, [\src + 32]
    vmovdqu xmm4, [\src + 48]
    vinserti128 ymm1, ymm1, [\src + 64], 1
    vinserti128 ymm2, ymm2, [\src + 80], 1
    vinserti128 ymm3, ymm3, [\src + 96], 1
    vinserti128 ymm4, ymm4, [\src + 112], 1
    vpackssdw ymm1, ymm1, ymm2
    vpackssdw ymm3, ymm3, ymm4
    vpacksswb ymm1, ymm1, ymm3
    vpminub ymm1, ymm1, ymm5
    vmovdqu [\dst], ymm1
.endm

# Eight rows of four at \src to the eight bytes at \dst, the same way.
.macro FOUR_ROWS_8 src, dst
    vmovdqu xmm1, [\src]
    vpackssdw xmm1, xmm1, [\src + 16]
    vpacksswb xmm1, xmm1, xmm1
    vpminub xmm1, xmm1, xmm5
    vmovq   [\dst], xmm1
.endm

# 32 rows of eight at \src to the 32 bytes at \dst. ymm5 = 1 in every byte.
# Three levels of signed packs, with no compare: a 32-bit lane of bytes that
# are 0 or 1 is zero or positive and narrows to a 16-bit lane that is zero or
# positive; the two 16-bit lanes of a row are then a 32-bit lane that is zero
# or positive, which narrows again, and its 16-bit lane to a byte. Each
# vector is put together from two 16-byte loads 128 bytes apart, so that the
# packs, which work within each half of a register, leave rows 0 to 15 in
# the low half and 16 to 31 in the high half, in order.
.macro EIGHT_ROWS_32 src, dst
    vmovdqu xmm0, [\src]
    vmovdqu xmm1, [\src + 16]
    vmovdqu xmm2, [\src + 32]
    vmovdqu xmm3, [\src + 48]
    vinserti128 ymm0, ymm0, [\src + 128], 1
    vinserti128 ymm1, ymm1, [\src + 144], 1
    vinserti128 ymm2, ymm2, [\src + 160], 1
    vinserti128 ymm3, ymm3, [\src + 176], 1
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vmovdqu xmm1, [\src + 64]
    vmovdqu xmm3, [\src + 80]
    vmovdqu xmm4, [\src + 96]
    vmovdqu xmm6, [\src + 112]
    vinserti128 ymm1, ymm1, [\src + 192], 1
    vinserti128 ymm3, ymm3, [\src + 208], 1
    vinserti128 ymm4, ymm4, [\src + 224], 1
    vinserti128 ymm6, ymm6, [\src + 240], 1
    vpackssdw ymm1, ymm1, ymm3
    vpackssdw ymm4, ymm4, ymm6
    vpackssdw ymm0, ymm0, ymm2
    vpackssdw ymm1, ymm1, ymm4
    vpacksswb ymm0, ymm0, ymm1
    vpminub ymm0, ymm0, ymm5
    vmovdqu [\dst], ymm0
.endm

# Eight rows of eight at \src to the eight bytes at \dst, the same way.
.macro EIGHT_ROWS_8 src, dst
    vmovdqu xmm0, [\src]
    vmovdqu xmm1, [\src + 32]
    vpackssdw xmm0, xmm0, [\src + 16]
    vpackssdw xmm1, xmm1, [\src + 48]
    vpackssdw xmm0, xmm0, xmm1
    vpacksswb xmm0, xmm0, xmm0
    vpminub xmm0, xmm0, xmm5
    vmovq   [\dst], xmm0
.endm

# Rows of 16 to 32, rdi at row k of a block of 32: row k in the low half of
# ymm\v and row k + 16 in the high half, each as its first 16 bytes or'ed
# with its last 16, which overlap. r10 = cols - 16, r11 = 16 cols, rax = r11
# + r10. rdi moves to the next row.
.macro ROWPAIR v, t
    vmovdqu xmm\v, [rdi]
    vinserti128 ymm\v, ymm\v, [rdi + r11], 1
    vmovdqu xmm\t, [rdi + r10]
    vinserti128 ymm\t, ymm\t, [rdi + rax], 1
    vpor    ymm\v, ymm\v, ymm\t
    add     rdi, rcx
.endm

# Eight rows from rdi, and the eight 16 rows on, to one 16-bit lane each in
# ymm\r, rows k in the low half and k + 16 in the high half, by three levels
# of signed packs as for rows of eight. a to f are scratch.
.macro EIGHT_PAIRS r, a, b, c, d, e
    ROWPAIR \r, \a
    ROWPAIR \a, \b
    vpackssdw ymm\r, ymm\r, ymm\a
    ROWPAIR \a, \b
    ROWPAIR \b, \c
    vpackssdw ymm\a, ymm\a, ymm\b
    vpackssdw ymm\r, ymm\r, ymm\a
    ROWPAIR \a, \b
    ROWPAIR \b, \c
    vpackssdw ymm\a, ymm\a, ymm\b
    ROWPAIR \b, \c
    ROWPAIR \c, \d
    vpackssdw ymm\b, ymm\b, ymm\c
    vpackssdw ymm\a, ymm\a, ymm\b
    vpackssdw ymm\r, ymm\r, ymm\a
.endm

.text
.globl any_rows_bool
.type any_rows_bool, @function
.p2align 6
any_rows_bool:
    mov     r8, rsi                     # out, to count the rows at the end
    cmp     rdx, rcx
    jb      .Lno_rows
    cmp     rcx, 4
    je      .Lfour
    cmp     rcx, 1
    je      .Lone
    cmp     rcx, 8
    je      .Leight
    lea     r9, [rdi + rdx]             # end of m
    cmp     rcx, VEC
    ja      .Lwide
    cmp     rdx, VEC
    jb      .Lsmall
    cmp     rcx, 16
    jb      .Lmask_rows
    mov     rax, rcx
    shl     rax, 5                      # 32 rows
    cmp     rdx, rax
    jae     .Lblock16
.Lmask_rows:
    lea     rax, [rip + .Lrow_end]
    sub     rax, rcx
    vmovdqu ymm0, [rax]                 # the first cols bytes set
    lea     r10, [r9 - VEC]             # the last place a vector can be loaded
    lea     r11, [rcx + rcx * 2]
    lea     rax, [r11 * 2 + rcx]        # 7 cols
    mov     rdx, r10
    sub     rdx, rax                    # the last place eight rows can start
    jb      .Lfew
    cmp     rdi, rdx
    ja      .Lfew
    mov     [rsp - 8], r9
    lea     r9, [rdi + rcx * 4]         # the fifth row of a step
    lea     rax, [rcx * 8]
.p2align 6
.Lrow8:
    vptest  ymm0, [rdi]
    setnz   byte ptr [rsi]
    vptest  ymm0, [rdi + rcx]
    setnz   byte ptr [rsi + 1]
    vptest  ymm0, [rdi + rcx * 2]
    setnz   byte ptr [rsi + 2]
    vptest  ymm0, [rdi + r11]
    setnz   byte ptr [rsi + 3]
    vptest  ymm0, [r9]
    setnz   byte ptr [rsi + 4]
    vptest  ymm0, [r9 + rcx]
    setnz   byte ptr [rsi + 5]
    vptest  ymm0, [r9 + rcx * 2]
    setnz   byte ptr [rsi + 6]
    vptest  ymm0, [r9 + r11]
    setnz   byte ptr [rsi + 7]
    add     rdi, rax
    add     r9, rax
    add     rsi, 8
    cmp     rdi, rdx
    jbe     .Lrow8
    mov     r9, [rsp - 8]
    cmp     rdi, r10
    ja      .Lrows_done
.Lfew:
    mov     rax, r10
    sub     rax, r11                    # the last place four rows can start
    jb      .Lrow
    cmp     rdi, rax
    ja      .Lrow
    lea     rdx, [rcx * 4]
.p2align 6
.Lrow4:
    vptest  ymm0, [rdi]
    setnz   byte ptr [rsi]
    vptest  ymm0, [rdi + rcx]
    setnz   byte ptr [rsi + 1]
    vptest  ymm0, [rdi + rcx * 2]
    setnz   byte ptr [rsi + 2]
    vptest  ymm0, [rdi + r11]
    setnz   byte ptr [rsi + 3]
    add     rdi, rdx
    add     rsi, 4
    cmp     rdi, rax
    jbe     .Lrow4
    cmp     rdi, r10
    ja      .Lrows_done
.p2align 6
.Lrow:
    vptest  ymm0, [rdi]
    setnz   byte ptr [rsi]
    add     rdi, rcx
    inc     rsi
    cmp     rdi, r10
    jbe     .Lrow
.Lrows_done:
    mov     rdx, r9
    sub     rdx, rdi                    # elements left
    cmp     rdx, rcx
    jb      .Ldone
    # The rows left start inside the last vector of m. Bit i of eax becomes
    # the element i places after rdi.
    vpxor   xmm1, xmm1, xmm1
    vpcmpeqb ymm1, ymm1, [r10]
    vpmovmskb eax, ymm1
    not     eax
    sub     rdi, r10
    shrx    eax, eax, edi
    jmp     .Lbit_rows

.Lsmall:
    # 1 to 31 elements: gather their bits from the last to the first, so that
    # bit i of eax is element i.
    xor     eax, eax
    mov     r11, rdx
.p2align 6
.Lgather:
    xor     r10d, r10d
    cmp     byte ptr [rdi + r11 - 1], 0
    setne   r10b
    add     eax, eax
    or      eax, r10d
    dec     r11
    jnz     .Lgather

.Lbit_rows:
    # eax = the bits of the rdx elements left, rdx >= cols, cols <= 32.
    mov     r10d, 1
    shlx    r10, r10, rcx
    dec     r10                         # cols low bits
.p2align 6
.Lbit_row:
    test    rax, r10
    setnz   byte ptr [rsi]
    inc     rsi
    shrx    rax, rax, rcx
    sub     rdx, rcx
    cmp     rdx, rcx
    jae     .Lbit_row
.Ldone:
    mov     rax, rsi
    sub     rax, r8
    vzeroupper
    ret

.Lno_rows:
    xor     eax, eax
    ret

.Lfour:
    # Rows of four: a row is a 32-bit lane, and it has a true element when
    # the lane is not zero.
    shr     rdx, 2                      # rows
    mov     rax, rdx
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5                  # 1 in every byte
    cmp     rdx, FOUR_BLOCK
    jb      .Lfour_small
    lea     r9, [rdi + rdx * 4 - 4 * FOUR_BLOCK]    # the last block of m
    lea     r10, [rsi + rdx - FOUR_BLOCK]           # and where its rows go
.p2align 6
.Lfour_block:
    FOUR_ROWS_32 rdi, rsi
    add     rdi, 4 * FOUR_BLOCK
    add     rsi, FOUR_BLOCK
    sub     rdx, FOUR_BLOCK
    cmp     rdx, FOUR_BLOCK
    jae     .Lfour_block
    test    rdx, rdx
    jz      .Lfour_done
    # 1 to 31 rows left: the block that ends at the last row, which stores
    # some rows a second time.
    FOUR_ROWS_32 r9, r10
.Lfour_done:
    vzeroupper
    ret
.Lfour_small:
    cmp     rdx, FOUR_STEP
    jb      .Lfour_single
    lea     r9, [rdi + rdx * 4 - 4 * FOUR_STEP]
    lea     r10, [rsi + rdx - FOUR_STEP]
.p2align 6
.Lfour_step:
    FOUR_ROWS_8 rdi, rsi
    add     rdi, 4 * FOUR_STEP
    add     rsi, FOUR_STEP
    sub     rdx, FOUR_STEP
    cmp     rdx, FOUR_STEP
    jae     .Lfour_step
    test    rdx, rdx
    jz      .Lfour_done
    FOUR_ROWS_8 r9, r10
    vzeroupper
    ret
.p2align 6
.Lfour_single:
    # 1 to 7 rows.
    cmp     dword ptr [rdi], 0
    setne   byte ptr [rsi]
    add     rdi, 4
    inc     rsi
    dec     rdx
    jnz     .Lfour_single
    vzeroupper
    ret

.Leight:
    # Rows of eight: a row is a 64-bit lane.
    shr     rdx, 3                      # rows
    mov     rax, rdx
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5                  # 1 in every byte
    cmp     rdx, 32
    jb      .Leight_small
    lea     r9, [rdi + rdx * 8 - 8 * 32]    # the last block of m
    lea     r10, [rsi + rdx - 32]           # and where its rows go
.p2align 6
.Leight_block:
    EIGHT_ROWS_32 rdi, rsi
    add     rdi, 8 * 32
    add     rsi, 32
    sub     rdx, 32
    cmp     rdx, 32
    jae     .Leight_block
    test    rdx, rdx
    jz      .Leight_done
    # 1 to 31 rows left: the block that ends at the last row.
    EIGHT_ROWS_32 r9, r10
.Leight_done:
    vzeroupper
    ret
.Leight_small:
    cmp     rdx, 8
    jb      .Leight_single
    lea     r9, [rdi + rdx * 8 - 8 * 8]
    lea     r10, [rsi + rdx - 8]
.p2align 6
.Leight_step:
    EIGHT_ROWS_8 rdi, rsi
    add     rdi, 8 * 8
    add     rsi, 8
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Leight_step
    test    rdx, rdx
    jz      .Leight_done
    EIGHT_ROWS_8 r9, r10
    vzeroupper
    ret
.p2align 6
.Leight_single:
    # 1 to 7 rows.
    cmp     qword ptr [rdi], 0
    setne   byte ptr [rsi]
    add     rdi, 8
    inc     rsi
    dec     rdx
    jnz     .Leight_single
    vzeroupper
    ret

.Lblock16:
    # Rows of 16 to 32, at least 32 of them: blocks of 32 rows, each row
    # reduced to 16 bytes, two rows to a register, and the sixteen registers
    # narrowed to one by signed packs. The rows left under a block take the
    # path of one `vptest` per row.
    lea     r10, [rcx - 16]             # where a row's last 16 bytes start
    mov     r11, rcx
    shl     r11, 4                      # 16 rows
    lea     rax, [r11 + r10]
    mov     rdx, r9
    sub     rdx, r11
    sub     rdx, r11                    # the last place a block can start
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5                  # 1 in every byte
.p2align 6
.Lblock16_loop:
    EIGHT_PAIRS 0, 1, 2, 3, 4, 6
    EIGHT_PAIRS 7, 8, 9, 10, 11, 12
    vpacksswb ymm0, ymm0, ymm7
    vpminub ymm0, ymm0, ymm5
    vmovdqu [rsi], ymm0
    add     rdi, r11                    # past the rows of the high halves
    add     rsi, 32
    cmp     rdi, rdx
    jbe     .Lblock16_loop
    mov     rdx, r9
    sub     rdx, rdi                    # elements left
    cmp     rdx, rcx
    jb      .Ldone
    cmp     rdx, VEC
    jb      .Lsmall
    jmp     .Lmask_rows

.Lone:
    # Rows of one: each byte normalized to 0 or 1 with vpminub against 1.
    # 128 bytes per step, loaded before they are stored; the last 128 end at
    # the end of m and overlap the step before. Under 128 bytes, two or four
    # loads that start at the start and end at the end.
    mov     rax, rdx
    cmp     rdx, 4 * VEC
    jb      .Lone_short
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5                  # 1 in every byte
    lea     r9, [rdi + rdx - 4 * VEC]   # the last 128 bytes of m
    lea     r10, [rsi + rdx - 4 * VEC]  # and of out
.p2align 6
.Lone_step:
    vpminub ymm0, ymm5, [rdi]
    vpminub ymm1, ymm5, [rdi + VEC]
    vpminub ymm2, ymm5, [rdi + 2 * VEC]
    vpminub ymm3, ymm5, [rdi + 3 * VEC]
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + VEC], ymm1
    vmovdqu [rsi + 2 * VEC], ymm2
    vmovdqu [rsi + 3 * VEC], ymm3
    add     rdi, 4 * VEC
    add     rsi, 4 * VEC
    cmp     rdi, r9
    jb      .Lone_step
    vpminub ymm0, ymm5, [r9]
    vpminub ymm1, ymm5, [r9 + VEC]
    vpminub ymm2, ymm5, [r9 + 2 * VEC]
    vpminub ymm3, ymm5, [r9 + 3 * VEC]
    vmovdqu [r10], ymm0
    vmovdqu [r10 + VEC], ymm1
    vmovdqu [r10 + 2 * VEC], ymm2
    vmovdqu [r10 + 3 * VEC], ymm3
    vzeroupper
    ret
.Lone_short:
    cmp     rdx, 2 * VEC
    jb      .Lone_64
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5
    vpminub ymm0, ymm5, [rdi]
    vpminub ymm1, ymm5, [rdi + VEC]
    vpminub ymm2, ymm5, [rdi + rdx - 2 * VEC]
    vpminub ymm3, ymm5, [rdi + rdx - VEC]
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + VEC], ymm1
    vmovdqu [rsi + rdx - 2 * VEC], ymm2
    vmovdqu [rsi + rdx - VEC], ymm3
    vzeroupper
    ret
.Lone_64:
    cmp     rdx, VEC
    jb      .Lone_32
    vpcmpeqd ymm5, ymm5, ymm5
    vpabsb  ymm5, ymm5
    vpminub ymm0, ymm5, [rdi]
    vpminub ymm1, ymm5, [rdi + rdx - VEC]
    vmovdqu [rsi], ymm0
    vmovdqu [rsi + rdx - VEC], ymm1
    vzeroupper
    ret
.Lone_32:
    cmp     rdx, 16
    jb      .Lone_16
    vpcmpeqd xmm5, xmm5, xmm5
    vpabsb  xmm5, xmm5
    vpminub xmm0, xmm5, [rdi]
    vpminub xmm1, xmm5, [rdi + rdx - 16]
    vmovdqu [rsi], xmm0
    vmovdqu [rsi + rdx - 16], xmm1
    ret
.Lone_16:
    cmp     rdx, 8
    jb      .Lone_8
    vpcmpeqd xmm5, xmm5, xmm5
    vpabsb  xmm5, xmm5
    vmovq   xmm0, qword ptr [rdi]
    vmovq   xmm1, qword ptr [rdi + rdx - 8]
    vpminub xmm0, xmm0, xmm5
    vpminub xmm1, xmm1, xmm5
    vmovq   qword ptr [rsi], xmm0
    vmovq   qword ptr [rsi + rdx - 8], xmm1
    ret
.Lone_8:
    cmp     rdx, 4
    jb      .Lone_4
    vpcmpeqd xmm5, xmm5, xmm5
    vpabsb  xmm5, xmm5
    vmovd   xmm0, dword ptr [rdi]
    vmovd   xmm1, dword ptr [rdi + rdx - 4]
    vpminub xmm0, xmm0, xmm5
    vpminub xmm1, xmm1, xmm5
    vmovd   dword ptr [rsi], xmm0
    vmovd   dword ptr [rsi + rdx - 4], xmm1
    ret
.Lone_4:
    cmp     byte ptr [rdi], 0
    setne   byte ptr [rsi]
    cmp     rdx, 1
    je      .Lone_ret
    cmp     byte ptr [rdi + 1], 0
    setne   byte ptr [rsi + 1]
    cmp     rdx, 2
    je      .Lone_ret
    cmp     byte ptr [rdi + 2], 0
    setne   byte ptr [rsi + 2]
.Lone_ret:
    ret

.Lwide:
    lea     r10, [rcx - VEC]            # where a row's last vector starts
    mov     rdx, r9
    sub     rdx, rcx                    # the last place a row can start
    cmp     rcx, 2 * VEC
    ja      .Llong_row
    lea     r11, [rcx + rcx * 2]
    mov     r9, rdx
    sub     r9, r11                     # the last place four rows can start
    jb      .Lpair_row
    cmp     rdi, r9
    jbe     .Lpair_rows
.p2align 6
.Lpair_row:
    vmovdqu ymm0, [rdi]
    vpor    ymm0, ymm0, [rdi + r10]
    vptest  ymm0, ymm0
    setnz   byte ptr [rsi]
    add     rdi, rcx
    inc     rsi
    cmp     rdi, rdx
    jbe     .Lpair_row
    jmp     .Ldone
.Lpair_rows:
    lea     rax, [rcx * 4]
.p2align 6
.Lpair_row4:
    vmovdqu ymm0, [rdi]
    vpor    ymm0, ymm0, [rdi + rcx - VEC]
    vptest  ymm0, ymm0
    setnz   byte ptr [rsi]
    vmovdqu ymm1, [rdi + rcx]
    vpor    ymm1, ymm1, [rdi + rcx * 2 - VEC]
    vptest  ymm1, ymm1
    setnz   byte ptr [rsi + 1]
    vmovdqu ymm2, [rdi + rcx * 2]
    vpor    ymm2, ymm2, [rdi + r11 - VEC]
    vptest  ymm2, ymm2
    setnz   byte ptr [rsi + 2]
    vmovdqu ymm3, [rdi + r11]
    vpor    ymm3, ymm3, [rdi + rcx * 4 - VEC]
    vptest  ymm3, ymm3
    setnz   byte ptr [rsi + 3]
    add     rdi, rax
    add     rsi, 4
    cmp     rdi, r9
    jbe     .Lpair_row4
    cmp     rdi, rdx
    jbe     .Lpair_row
    jmp     .Ldone

.Llong_row:
    # One row at a time, stopping at the first step that holds a true
    # element: 64 bytes first, then 128 bytes per step, the last 128 ending
    # at the row's end and overlapping the step before. Rows of 65 to 128:
    # the first 64 bytes and the last 64.
    lea     r10, [rcx - 2 * VEC]        # where a row's last 64 bytes start
    lea     r11, [rcx - 4 * VEC]        # and its last 128
    cmp     rcx, 4 * VEC
    jbe     .Lmid_row
.p2align 6
.Llong_next:
    vmovdqu ymm0, [rdi]
    vpor    ymm0, ymm0, [rdi + VEC]
    vptest  ymm0, ymm0
    jnz     .Llong_true
    mov     eax, 2 * VEC
    cmp     rax, r11
    jae     .Llong_last
.Llong_step:
    vmovdqu ymm0, [rdi + rax]
    vmovdqu ymm1, [rdi + rax + 2 * VEC]
    vpor    ymm0, ymm0, [rdi + rax + VEC]
    vpor    ymm1, ymm1, [rdi + rax + 3 * VEC]
    vpor    ymm0, ymm0, ymm1
    vptest  ymm0, ymm0
    jnz     .Llong_true
    sub     rax, -4 * VEC
    cmp     rax, r11
    jb      .Llong_step
.Llong_last:
    vmovdqu ymm0, [rdi + r11]
    vmovdqu ymm1, [rdi + r11 + 2 * VEC]
    vpor    ymm0, ymm0, [rdi + r11 + VEC]
    vpor    ymm1, ymm1, [rdi + r11 + 3 * VEC]
    vpor    ymm0, ymm0, ymm1
    vptest  ymm0, ymm0
    setnz   byte ptr [rsi]
    add     rdi, rcx
    inc     rsi
    cmp     rdi, rdx
    jbe     .Llong_next
    jmp     .Ldone
.Llong_true:
    mov     byte ptr [rsi], 1
    add     rdi, rcx
    inc     rsi
    cmp     rdi, rdx
    jbe     .Llong_next
    jmp     .Ldone

.p2align 6
.Lmid_row:
    vmovdqu ymm0, [rdi]
    vpor    ymm0, ymm0, [rdi + VEC]
    vptest  ymm0, ymm0
    jnz     .Lmid_true
    vmovdqu ymm0, [rdi + r10]
    vpor    ymm0, ymm0, [rdi + r10 + VEC]
    vptest  ymm0, ymm0
    setnz   byte ptr [rsi]
    add     rdi, rcx
    inc     rsi
    cmp     rdi, rdx
    jbe     .Lmid_row
    jmp     .Ldone
.Lmid_true:
    mov     byte ptr [rsi], 1
    add     rdi, rcx
    inc     rsi
    cmp     rdi, rdx
    jbe     .Lmid_row
    jmp     .Ldone

.section .note.GNU-stack,"",@progbits
