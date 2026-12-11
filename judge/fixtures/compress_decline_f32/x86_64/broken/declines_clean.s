# BROKEN ON PURPOSE: declines on clean mask bytes (byte == 1), outside `declines.when`.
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
    jnz     .Ldecline                       # BUG: declines on 1 as well as > 1
    inc     r8
    jmp     .Lloop
.Ldone:
    ret
.Ldecline:
    mov     rax, -1
    ret

    .section .note.GNU-stack,"",@progbits
