# BROKEN ON PURPOSE: tests only the low bit of each mask byte and never declines.
# Right on every 0/1 mask; caught only by dirty_* classes (e.g. bytes 2 and 128).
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
    test    r9d, 1                          # BUG: treats even dirty bytes (2, 128, ...) as False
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
