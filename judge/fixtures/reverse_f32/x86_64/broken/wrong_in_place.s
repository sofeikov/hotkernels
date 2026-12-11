# BROKEN ON PURPOSE: forward copy out[i] = x[n - 1 - i].
# Right whenever out != x; clobbers the first half before reading it when out == x.
# void reverse_f32(const float *x, float *out, size_t n);
    .intel_syntax noprefix
    .text
    .globl  reverse_f32
    .type   reverse_f32, @function
    .p2align 4
reverse_f32:
    test    rdx, rdx
    jz      .Ldone
    xor     r8d, r8d                        # i = 0
    lea     r9, [rdx - 1]                   # j = n - 1
.Lloop:
    cmp     r8, rdx
    jae     .Ldone
    mov     r10d, dword ptr [rdi + r9*4]
    mov     dword ptr [rsi + r8*4], r10d    # BUG: overwrites x[i] when out == x
    inc     r8
    dec     r9
    jmp     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
