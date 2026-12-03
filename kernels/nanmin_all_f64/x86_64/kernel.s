.intel_syntax noprefix
# double nanmin_all_f64(const double *a, size_t n);
#
# rdi = a, rsi = n >= 1. Returns in xmm0 bottleneck's nanmin of the n
# elements, in memory order.
#
# bottleneck starts at +inf and replaces it with each element v, in order,
# for which v <= extreme. A NaN never compares; among equal elements the last
# wins, which decides the sign of a zero; with no comparison held the result
# is NaN. Every result but a zero has one bit pattern among the elements
# equal to it, so the order matters for a zero alone, and the elements can be
# taken in any grouping, some of them twice.
#
# `vminpd m, v, m` is "v if v < m, otherwise m": m when v is a NaN. With m
# starting at +inf it never holds a NaN, and it is bottleneck's value at one
# instruction per vector of four, except that of two equal values it keeps
# the earlier: only a zero differs, and a zero is fixed after.
#
#   n >= 32    eight minima, ymm0 to ymm7, over blocks of 32 elements; the
#              elements left after the blocks are one more block ending at
#              the last element, overlapping elements already taken, which
#              changes no value.
#   16..31     the first 16 elements and the last 16, eight vectors.
#   8..15      the first 8 and the last 8, four vectors.
#   4..7       the first 4 and the last 4, two vectors.
#   1..3       one element at a time, `vminsd`.
#
# The minima are combined by `vminpd`: none holds a NaN, so that is the
# smallest value, whatever the sign of a zero. Then:
#   zero   the result is the last zero of the array, found from the end.
#   +inf   every element is +inf or NaN: +inf if one is a number, else NaN
#          (bottleneck's NPY_NAN, the positive quiet NaN).
# `vminpd` raises nothing that is not masked, and a signalling NaN is taken
# as no comparison, as bottleneck's `<=` takes it.

.section .rodata
.p2align 3
# +inf, the starting minimum and the result to test for.
.Lstart:
    .quad 0x7ff0000000000000
# bottleneck's NaN for an array with no number: NPY_NAN, the positive quiet NaN.
.Lnan:
    .quad 0x7ff8000000000000

# Bytes of one element, of one vector, and of the eight vectors of a block.
.set ELEM, 8
.set VEC, 32
.set BLOCK, 256

# The vector at \p into the minimum \m, through the scratch register \t.
.macro TAKE m, t, p
    vmovupd \t, [\p]
    vminpd  \m, \t, \m
.endm

# Eight vectors at \p into the eight minima ymm0 to ymm7.
.macro BLOCK8 p
    vmovupd ymm8, [\p]
    vmovupd ymm9, [\p + 32]
    vmovupd ymm10, [\p + 64]
    vmovupd ymm11, [\p + 96]
    vmovupd ymm12, [\p + 128]
    vmovupd ymm13, [\p + 160]
    vmovupd ymm14, [\p + 192]
    vmovupd ymm15, [\p + 224]
    vminpd  ymm0, ymm8, ymm0
    vminpd  ymm1, ymm9, ymm1
    vminpd  ymm2, ymm10, ymm2
    vminpd  ymm3, ymm11, ymm3
    vminpd  ymm4, ymm12, ymm4
    vminpd  ymm5, ymm13, ymm5
    vminpd  ymm6, ymm14, ymm6
    vminpd  ymm7, ymm15, ymm7
.endm

.text
.globl nanmin_all_f64
.type nanmin_all_f64, @function
.p2align 4
nanmin_all_f64:
    vbroadcastsd ymm0, [rip + .Lstart]
    lea     rdx, [rdi + rsi * ELEM]     # the end of the array
    cmp     rsi, 4
    jb      .Lsmall
    vmovapd ymm1, ymm0
    cmp     rsi, 8
    jb      .Lfour
    vmovapd ymm2, ymm0
    vmovapd ymm3, ymm0
    cmp     rsi, 16
    jb      .Leight
    vmovapd ymm4, ymm0
    vmovapd ymm5, ymm0
    vmovapd ymm6, ymm0
    vmovapd ymm7, ymm0
    cmp     rsi, 32
    jb      .Lsixteen

    # Blocks of 32 elements from the start while a whole block lies before
    # the last one, then the last block, ending at the end.
    lea     rcx, [rdx - BLOCK]          # the start of the last block
    mov     rax, rdi
    cmp     rax, rcx
    jae     .Llast
.p2align 4
.Lloop:
    BLOCK8  rax
    add     rax, BLOCK
    cmp     rax, rcx
    jb      .Lloop
.Llast:
    BLOCK8  rcx
    jmp     .Lcombine8

.Lsixteen:
    # 16..31: the first 16 elements and the last 16.
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, rdi+32
    TAKE    ymm2, ymm10, rdi+64
    TAKE    ymm3, ymm11, rdi+96
    TAKE    ymm4, ymm12, rdx-128
    TAKE    ymm5, ymm13, rdx-96
    TAKE    ymm6, ymm14, rdx-64
    TAKE    ymm7, ymm15, rdx-32
.Lcombine8:
    vminpd  ymm0, ymm0, ymm4
    vminpd  ymm1, ymm1, ymm5
    vminpd  ymm2, ymm2, ymm6
    vminpd  ymm3, ymm3, ymm7
    jmp     .Lcombine4

.Leight:
    # 8..15: the first 8 elements and the last 8.
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, rdi+32
    TAKE    ymm2, ymm10, rdx-64
    TAKE    ymm3, ymm11, rdx-32
.Lcombine4:
    vminpd  ymm0, ymm0, ymm2
    vminpd  ymm1, ymm1, ymm3
    jmp     .Lcombine2

.Lfour:
    # 4..7: the first 4 elements and the last 4.
    TAKE    ymm0, ymm8, rdi
    TAKE    ymm1, ymm9, rdx-32
.Lcombine2:
    vminpd  ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vminpd  xmm0, xmm0, xmm1
    vpermilpd xmm1, xmm0, 1
    vminsd  xmm0, xmm0, xmm1
    jmp     .Lfix

.Lsmall:
    # 1..3: one element at a time.
    mov     rax, rdi
.Lsmall_loop:
    vmovsd  xmm1, [rax]
    vminsd  xmm0, xmm1, xmm0
    add     rax, ELEM
    cmp     rax, rdx
    jb      .Lsmall_loop

.Lfix:
    # xmm0 holds no NaN. A zero or the starting +inf is not yet bottleneck's.
    vxorpd  xmm1, xmm1, xmm1
    vucomisd xmm0, xmm1
    je      .Lzero
    vucomisd xmm0, [rip + .Lstart]
    je      .Lnone
    vzeroupper
    ret

.Lzero:
    # The last zero of the array, from the end; one is there. `vucomisd`
    # sets ZF for a NaN as for an equal value, and PF only for the NaN.
    vmovsd  xmm0, [rdx - ELEM]
    sub     rdx, ELEM
    vucomisd xmm0, xmm1
    jp      .Lzero
    jne     .Lzero
    vzeroupper
    ret

.Lnone:
    # Every element is +inf or NaN: +inf if one is not a NaN.
.Lnone_loop:
    vmovsd  xmm1, [rdi]
    vucomisd xmm1, xmm1
    jnp     .Lnumber
    add     rdi, ELEM
    cmp     rdi, rdx
    jb      .Lnone_loop
    vmovsd  xmm0, [rip + .Lnan]
.Lnumber:
    vzeroupper
    ret

.size nanmin_all_f64, . - nanmin_all_f64
.section .note.GNU-stack,"",@progbits
