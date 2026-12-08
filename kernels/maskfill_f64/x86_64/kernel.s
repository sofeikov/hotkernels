.intel_syntax noprefix
# void maskfill_f64(double *x, const bool *mask, size_t n, double value);
#
# rdi = x, rsi = mask, rdx = n, xmm0 = value. Writes value to x[i] wherever
# mask[i] is not zero. x is read and modified in place.
#
# Four elements at a time: the four mask bits give a lane mask, all ones in
# the lanes whose element is selected, and `vmaskmovpd` stores the value to
# those lanes only. No element of x is loaded, and an element the mask does
# not select is never written. The value's bits are copied and never computed
# with, so a NaN, a signed zero or a denormal arrives unchanged. A mask byte
# is true when it is not zero, whatever its value.
#
# A block of 32 with at most SPARSE_MAX selected elements takes no masked
# store. `tzcnt` and `blsr` take the positions out of its mask word, and the
# value is stored to each: a cache line with no selected element is not
# touched at all.
#
# So no path writes an element the mask does not select, and the caller need
# not own x exclusively: another thread may write the unselected elements
# meanwhile. (The ARM64 kernel rewrites them with their own bits.)
#
# x is first brought to a 32-byte boundary, so that no masked store
# straddles two cache lines, and in a long array each dense block prefetches
# the lines PREFETCH_AHEAD bytes ahead, since nothing else loads them before
# the stores.
#
# Paths, by what is left:
#   first       one masked store of the first four elements, then up to
#               three of them are skipped to reach the boundary
#   32 or more  blocks of 32: one mask word, then four single stores or eight
#               masked stores
#   after them  one masked store per 4, then one for the last four elements,
#               which overlaps the ones before it
#   n of 1..3   one element at a time, with a branch

# A block with more selected elements than this takes masked stores.
.set SPARSE_MAX, 4

# How far ahead of a dense block its lines are prefetched, in bytes.
.set PREFETCH_AHEAD, 1024

# Dense blocks prefetch while at least this many blocks are left: the lines
# they ask for are then inside x, and a short array, whose lines are already
# in a cache, pays nothing for them.
.set PREFETCH_BLOCKS, 256

# Store the value to the four elements at x + \xoff selected by the four mask
# bytes at mask + \moff. ymm0 = the value in every lane, ymm1 = zeros.
.macro FILL moff, xoff
    vpmovzxbq ymm2, dword ptr [rsi + \moff]
    vpcmpgtq ymm2, ymm2, ymm1           # all ones where the element is selected
    vmaskmovpd [rdi + \xoff], ymm2, ymm0
.endm

# The same for a group of a dense block, whose mask bits are already in a
# general register: the lane mask comes from a table of 16 entries indexed
# by the group's four bits, all ones in the lanes that are selected. That is
# one load, where widening the mask bytes takes two vector instructions.
# r8 = the group's bits times 32.
.macro FILLTABLE xoff
    vmovdqa ymm2, [r11 + r8]
    vmaskmovpd [rdi + \xoff], ymm2, ymm0
.endm

.section .rodata
.p2align 6
.Llanes:
    .set .Lbits, 0
    .rept 16
    .irp bit, 0, 1, 2, 3
    .quad -(((.Lbits) >> \bit) & 1)
    .endr
    .set .Lbits, .Lbits + 1
    .endr

.text
.globl maskfill_f64
.type maskfill_f64, @function
.p2align 4
maskfill_f64:
    cmp     rdx, 4
    jb      .Ltail
    vbroadcastsd ymm0, xmm0
    vpxor   xmm1, xmm1, xmm1
    # The first four elements, then x moves on to a 32-byte boundary, so
    # that no masked store of the loops straddles two cache lines. The
    # elements skipped are among the four just done. An x that is not 8-byte
    # aligned cannot reach the boundary and moves on by whole elements
    # regardless.
    FILL    0, 0
    mov     eax, edi
    neg     eax
    and     eax, 31
    shr     eax, 3                      # elements to the boundary, 0..3
    add     rsi, rax
    lea     rdi, [rdi + rax * 8]
    sub     rdx, rax
    mov     rcx, rdx
    shr     rcx, 5                      # blocks of 32
    jz      .Lgroups
    lea     r9, [rsp - 16]              # eight bytes of our own, below the stack pointer
.p2align 6
.Lblock:
    vpcmpeqb ymm2, ymm1, [rsi]          # 0xff where the mask byte is zero
    vpmovmskb eax, ymm2
    not     eax                         # one bit per selected element
    popcnt  r8d, eax
    cmp     r8d, SPARSE_MAX
    ja      .Ldense
    # Sparse block: a fixed SPARSE_MAX single stores. `tzcnt` sets the
    # carry flag when no bit is left. The store then goes where the one
    # before it went, writing the value to a selected element a second time,
    # or, in a block with no bit at all, to the eight bytes below the stack
    # pointer.
    mov     r10, r9
    tzcnt   r8d, eax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    vmovsd  [r10], xmm0
    blsr    eax, eax
    tzcnt   r8d, eax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    vmovsd  [r10], xmm0
    blsr    eax, eax
    tzcnt   r8d, eax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    vmovsd  [r10], xmm0
    blsr    eax, eax
    tzcnt   r8d, eax
    lea     r11, [rdi + r8 * 8]
    cmovnc  r10, r11
    vmovsd  [r10], xmm0
    add     rsi, 32
    add     rdi, 256
    dec     rcx
    jnz     .Lblock
    jmp     .Lgroups
.p2align 4
.Ldense:
    cmp     rcx, PREFETCH_BLOCKS
    jb      .Lnear
    prefetcht0 [rdi + PREFETCH_AHEAD]
    prefetcht0 [rdi + PREFETCH_AHEAD + 64]
    prefetcht0 [rdi + PREFETCH_AHEAD + 128]
    prefetcht0 [rdi + PREFETCH_AHEAD + 192]
.Lnear:
    lea     r11, [rip + .Llanes]
    shl     rax, 5                      # a table entry is 32 bytes
    mov     r8d, eax
    and     r8d, 0x1e0
    FILLTABLE 0
    rorx    r8, rax, 4
    and     r8d, 0x1e0
    FILLTABLE 32
    rorx    r8, rax, 8
    and     r8d, 0x1e0
    FILLTABLE 64
    rorx    r8, rax, 12
    and     r8d, 0x1e0
    FILLTABLE 96
    rorx    r8, rax, 16
    and     r8d, 0x1e0
    FILLTABLE 128
    rorx    r8, rax, 20
    and     r8d, 0x1e0
    FILLTABLE 160
    rorx    r8, rax, 24
    and     r8d, 0x1e0
    FILLTABLE 192
    rorx    r8, rax, 28
    and     r8d, 0x1e0
    FILLTABLE 224
    add     rsi, 32
    add     rdi, 256
    dec     rcx
    jnz     .Lblock

.Lgroups:
    and     edx, 31
    jz      .Lend
    # n is at least 4 here, so the last four mask bytes and elements are
    # inside the buffers whatever is left.
    lea     r8, [rsi + rdx - 4]         # the last four mask bytes
    lea     r9, [rdi + rdx * 8 - 32]    # the last four elements
    cmp     edx, 4
    jb      .Llast
.Lgroup:
    FILL    0, 0
    add     rsi, 4
    add     rdi, 32
    sub     edx, 4
    cmp     edx, 4
    jae     .Lgroup
.Llast:
    # The last four elements, some of them already done: storing the value
    # to a selected element a second time changes nothing.
    vpmovzxbq ymm2, dword ptr [r8]
    vpcmpgtq ymm2, ymm2, ymm1
    vmaskmovpd [r9], ymm2, ymm0
.Lend:
    vzeroupper
    ret

.Ltail:
    vmovq   rax, xmm0                   # the value's bits
    test    edx, edx
    jz      .Ldone
.Lone:
    cmp     byte ptr [rsi], 0
    je      .Lskip
    mov     [rdi], rax
.Lskip:
    add     rdi, 8
    inc     rsi
    dec     edx
    jnz     .Lone
.Ldone:
    ret
.size maskfill_f64, .-maskfill_f64

.section .note.GNU-stack,"",@progbits
