# BROKEN ON PURPOSE: assumes x is aligned to its 4-byte elements
# int64_t argmax_f32(const float *x, size_t n);   n >= 1
# Rebuilds x from the 16-byte boundary below it and a whole number of
# elements past that boundary, which drops the low two bits of x. Right
# wherever x is a multiple of 4; at an odd byte every load is shifted back by
# one to three bytes and reads parts of two elements. Only the judge's `odd`
# arrangement places x so.
# Simple scalar version used to test the judge. Deliberately not tuned.
    .intel_syntax noprefix
    .text
    .globl  argmax_f32
    .type   argmax_f32, @function
    .p2align 4
argmax_f32:
    mov     r8, rdi
    and     r8, 15                          # bytes from the 16-byte boundary below x
    shr     r8, 2                           # as whole elements: BUG, drops x's low two bits
    and     rdi, -16                        # the boundary
    lea     rdi, [rdi + r8*4]               # x again, if x is a multiple of 4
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
    jbe     .Lnext                          # only a strictly greater value replaces the best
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
