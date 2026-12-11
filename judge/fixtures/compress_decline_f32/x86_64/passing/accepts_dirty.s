# PASSING ON PURPOSE: accepts every non-zero mask byte and never declines.
# Proves that `declines` is permissive ("may decline", not "must decline").
# size_t compress_decline_f32(const float *x, const bool *mask, float *out, size_t n);
    .intel_syntax noprefix
    .text
    .globl  compress_decline_f32
    .type   compress_decline_f32, @function
    .p2align 4
compress_decline_f32:
    xor     r8d, r8d                        # i
    xor     eax, eax                        # number written
.Lloop:
    cmp     r8, rcx
    jae     .Ldone
    movzx   r9d, byte ptr [rsi + r8]
    test    r9d, r9d
    jz      .Lnext
    mov     r10d, dword ptr [rdi + r8*4]
    mov     dword ptr [rdx + rax*4], r10d
    inc     rax
.Lnext:
    inc     r8
    jmp     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
