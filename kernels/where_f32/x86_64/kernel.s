.intel_syntax noprefix
# void where_f32(const bool *c, const float *a, const float *b, float *out, size_t n);
#
# rdi = c, rsi = a, rdx = b, rcx = out, r8 = n. out[i] = c[i] ? a[i] : b[i].
#
# The elements are moved and never computed with: no floating-point
# arithmetic, compare or conversion touches the data of a or b, only loads,
# stores and bitwise and, and-not and or with a lane mask. A NaN keeps its
# payload and its signalling bit, and a zero its sign.
#
# A byte of c is true when it is not zero, whatever its value.
#
# Thirty-two elements are one block: 128 bytes of each of a, b and out. Each
# half of the block's 32 bytes of c is loaded into both halves of a register
# and compared with zero: 0xff where c is false. Two `vpshufb` per half then
# spread the bytes of each group of eight over the four bytes of a 32-bit
# lane each, which gives the four lane masks, all ones where c is false. A
# group's output is (mask and b) or (a and not mask).
#
# The elements left after the whole blocks are done by one more block that
# ends exactly at the end of the four buffers. It writes again some elements
# the block before it wrote, with the same values: out never overlaps an
# input. Under 32 elements the same is done with groups of eight, whose masks
# come from `vpmovsxbd`, and under eight with one group of four that may be
# done twice, overlapping.
#
# From ALIGN_MIN elements out is brought to a multiple of 32 bytes, so that
# no store straddles two cache lines: the first eight elements are done as a
# group where out is, and the blocks start up to seven elements in, where out
# is at such a multiple. An out that is not a multiple of 4 cannot be brought
# there.
#
# The aligned blocks ask for the cache lines of a, b and out that the block
# PREFETCH_BYTES ahead will use, as long as those lines are inside the
# buffers; the last blocks ask for nothing.
#
# From STREAM_MIN_N elements the blocks store with `vmovntdq`. An ordinary
# store first reads the cache line it is about to overwrite; this one does
# not. The output is then in no cache when the kernel returns, which costs a
# caller nothing at a size no cache holds. These stores need out at a
# multiple of 32 bytes; an out that is not a multiple of 4 takes the ordinary
# stores.
#
# Paths, by n:
#   STREAM_MIN_N or more  the same blocks, stored past the caches
#   32 or more  blocks of 32, the last one ending at the end of the buffers
#   8..31       groups of 8, the last one ending at the end of the buffers
#   4..7        two groups of 4, the second ending at the end
#   1..3        one element at a time, with a conditional move

.section .rodata
.p2align 6
# The `vpshufb` controls of a half block: the first takes bytes 0 to 3 of the
# low half and 4 to 7 of the high half, the second bytes 8 to 11 and 12 to
# 15, each four times.
.Lspread:
    .irp g, 0, 8
    .irp k, 0, 1, 2, 3
    .fill 4, 1, \g + \k
    .endr
    .irp k, 4, 5, 6, 7
    .fill 4, 1, \g + \k
    .endr
    .endr

# Elements per block.
.set BLOCK_N, 32
# From this many elements out is brought to a multiple of 32 bytes: enough
# for the seven elements that may take and one block after them.
.set ALIGN_MIN, 40
# How far ahead of a block its two cache lines of a, of b and of out are
# asked for, in bytes.
.set PREFETCH_BYTES, 512
# From this many elements the stores go past the caches: 24 MB of output, the
# third-level cache of this processor.
.set STREAM_MIN_N, 6 * 1024 * 1024

# Select one group of 8. \m = its lane mask, all ones where c is false,
# replaced by the output; \t = a scratch register. \a, \b, \o = the
# registers that point at the block in a, b and out; \k = the group's number
# in the block. \store is the instruction that stores the output.
.macro SELECT k, m, t, a, b, o, store
    vpand   \t, \m, [\b + 32 * (\k)]
    vpandn  \m, \m, [\a + 32 * (\k)]
    vpor    \m, \m, \t
    \store [\o + 32 * (\k)], \m
.endm

# One block of 32 elements. \c, \a, \b, \o = the registers that point at it
# in c, a, b and out. ymm0 = zeros, ymm14 and ymm15 = the controls.
.macro BLOCK c, a, b, o, store=vmovdqu
    vbroadcasti128 ymm1, [\c]           # bytes 0 to 15 of c in both halves
    vbroadcasti128 ymm10, [\c + 16]     # bytes 16 to 31
    vpcmpeqb ymm1, ymm1, ymm0           # 0xff where c is false
    vpcmpeqb ymm10, ymm10, ymm0
    vpshufb ymm2, ymm1, ymm14
    vpshufb ymm3, ymm1, ymm15
    vpshufb ymm4, ymm10, ymm14
    vpshufb ymm5, ymm10, ymm15
    SELECT 0, ymm2, ymm6, \a, \b, \o, \store
    SELECT 1, ymm3, ymm7, \a, \b, \o, \store
    SELECT 2, ymm4, ymm8, \a, \b, \o, \store
    SELECT 3, ymm5, ymm9, \a, \b, \o, \store
.endm

# Move the four pointers on by the up to seven elements that bring out to a
# multiple of 32 bytes, after a first group has been done where they were.
# For an out that is not a multiple of 4 the count is as arbitrary as the
# place it leads to, and as harmless. r8 is free by now.
.macro ALIGN
    mov     r8d, ecx
    neg     r8d
    and     r8d, 28                     # bytes until out is a multiple of 32
    add     rsi, r8
    add     rdx, r8
    add     rcx, r8
    shr     r8d, 2                      # the same in elements
    add     rdi, r8
.endm

# One group of 8 elements at index \i: the arrays under 32 elements, and the
# first eight elements of the others. ymm0 = zeros.
.macro GROUP i
    vpmovsxbd ymm1, qword ptr [rdi + \i]
    vpcmpeqd ymm1, ymm1, ymm0           # all ones where c is false
    vpand   ymm2, ymm1, [rdx + \i * 4]
    vpandn  ymm1, ymm1, [rsi + \i * 4]
    vpor    ymm1, ymm1, ymm2
    vmovdqu [rcx + \i * 4], ymm1
.endm

# One group of 4 elements at index \i, for arrays of 4 to 7 elements.
# xmm0 = zeros.
.macro GROUP4 i
    vpmovsxbd xmm1, dword ptr [rdi + \i]
    vpcmpeqd xmm1, xmm1, xmm0           # all ones where c is false
    vpand   xmm2, xmm1, [rdx + \i * 4]
    vpandn  xmm1, xmm1, [rsi + \i * 4]
    vpor    xmm1, xmm1, xmm2
    vmovdqu [rcx + \i * 4], xmm1
.endm

.text
.globl where_f32
.type where_f32, @function
.p2align 4
where_f32:
    cmp     r8, BLOCK_N
    jb      .Lshort
    vpxor   xmm0, xmm0, xmm0
    vmovdqa ymm14, [rip + .Lspread]
    vmovdqa ymm15, [rip + .Lspread + 32]
    lea     r10, [rdi + r8 - BLOCK_N]   # the last block, in each buffer
    lea     r11, [rsi + r8 * 4 - 128]
    lea     rax, [rdx + r8 * 4 - 128]
    lea     r9, [rcx + r8 * 4 - 128]
    cmp     r8, ALIGN_MIN
    jb      .Lfew
    GROUP   0                           # the first group, wherever out is
    cmp     r8, STREAM_MIN_N
    jae     .Lstream
    ALIGN
    lea     r8, [r10 - PREFETCH_BYTES / 4]  # in c, where the prefetches would pass the end
    cmp     rdi, r8
    jae     .Lblock
.p2align 6
.Lfetchblock:
    prefetcht0 [rsi + PREFETCH_BYTES]
    prefetcht0 [rsi + PREFETCH_BYTES + 64]
    prefetcht0 [rdx + PREFETCH_BYTES]
    prefetcht0 [rdx + PREFETCH_BYTES + 64]
    prefetcht0 [rcx + PREFETCH_BYTES]
    prefetcht0 [rcx + PREFETCH_BYTES + 64]
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, BLOCK_N
    sub     rsi, -128
    sub     rdx, -128
    sub     rcx, -128
    cmp     rdi, r8
    jb      .Lfetchblock
.p2align 6
.Lblock:
    BLOCK   rdi, rsi, rdx, rcx
    add     rdi, BLOCK_N
    sub     rsi, -128
    sub     rdx, -128
    sub     rcx, -128
    cmp     rdi, r10
    jb      .Lblock
.Llast:
    BLOCK   r10, r11, rax, r9
    vzeroupper
    ret

.Lfew:
    cmp     rdi, r10
    jb      .Lblock
    jmp     .Llast

    # Stores past the caches. An out that is not a multiple of 4 was not
    # brought to a multiple of 32 and takes the ordinary stores.
.Lstream:
    ALIGN
    test    cl, 3
    jnz     .Lblock
.p2align 6
.Lstreamblock:
    BLOCK   rdi, rsi, rdx, rcx, vmovntdq
    add     rdi, BLOCK_N
    sub     rsi, -128
    sub     rdx, -128
    sub     rcx, -128
    cmp     rdi, r10
    jb      .Lstreamblock
    sfence
    jmp     .Llast

.Lshort:
    xor     eax, eax
    cmp     r8, 8
    jb      .Lshorter
    vpxor   xmm0, xmm0, xmm0
    lea     r9, [r8 - 8]                # the last group
    test    r9, r9
    jz      .Llastgroup
.Lgroup:
    GROUP   rax
    add     rax, 8
    cmp     rax, r9
    jb      .Lgroup
.Llastgroup:
    GROUP   r9
    vzeroupper
    ret

.Lshorter:
    cmp     r8, 4
    jb      .Ltail
    vpxor   xmm0, xmm0, xmm0
    GROUP4  rax                         # the first four
    lea     r9, [r8 - 4]
    GROUP4  r9                          # the last four
    ret

.Ltail:
    test    r8, r8
    jz      .Ldone
.Lone:
    mov     r9d, [rdx + rax * 4]
    cmp     byte ptr [rdi + rax], 0
    cmovne  r9d, [rsi + rax * 4]
    mov     [rcx + rax * 4], r9d
    inc     rax
    cmp     rax, r8
    jb      .Lone
.Ldone:
    ret
.size where_f32, .-where_f32

.section .note.GNU-stack,"",@progbits
