# BROKEN ON PURPOSE: writes one element past the output buffer's capacity before declining.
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
    cmp     r9d, 1
    ja      .Ldecline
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
.Ldecline:
    mov     dword ptr [rdx + rcx*4], 0      # BUG: writes out[n] past capacity before declining
    mov     rax, -1
    ret

    .section .note.GNU-stack,"",@progbits
