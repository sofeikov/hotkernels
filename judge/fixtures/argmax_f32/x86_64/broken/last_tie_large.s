# BROKEN ON PURPOSE: from 1,048,576 elements on, returns the last of several
# tied maxima, as a large-array path that merges its partial results in the
# wrong order would. Random data has no tied maximum and a single NaN decides
# the answer by itself, so it is caught only if a class with ties (`equal`,
# `ties`, `zeros`, `extremes`, `exact_sum`, `two_max_at`) meets a size from
# 1,048,576 elements on.
# int64_t argmax_f32(const float *x, size_t n);   n >= 1
    .intel_syntax noprefix
    .text
    .globl  argmax_f32
    .type   argmax_f32, @function
    .p2align 4
argmax_f32:
    xor     edx, edx
    cmp     rsi, 0x100000                   # 1,048,576 elements
    setae   dl                              # 1: the large path, which takes the last tie
    vmovss  xmm0, dword ptr [rdi]           # best value so far
    xor     eax, eax                        # its index
    vucomiss xmm0, xmm0
    jp      .Ldone                          # x[0] is NaN: the first NaN wins
    mov     ecx, 1
.Lloop:
    cmp     rcx, rsi
    jae     .Ldone
    vmovss  xmm1, dword ptr [rdi + rcx*4]
    vucomiss xmm1, xmm1
    jp      .Lnan
    vucomiss xmm1, xmm0
    jb      .Lnext
    ja      .Ltake
    test    edx, edx                        # a tie: only the large path takes it
    jz      .Lnext
.Ltake:
    vmovaps xmm0, xmm1
    mov     rax, rcx
.Lnext:
    inc     rcx
    jmp     .Lloop
.Lnan:
    mov     rax, rcx
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
