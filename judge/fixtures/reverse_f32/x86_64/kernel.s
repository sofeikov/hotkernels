# void reverse_f32(const float *x, float *out, size_t n);
# Reverses from both ends inward, safe when out == x as well as out != x.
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
    cmp     r8, r9
    ja      .Ldone
    mov     r10d, dword ptr [rdi + r8*4]
    mov     r11d, dword ptr [rdi + r9*4]
    mov     dword ptr [rsi + r8*4], r11d
    mov     dword ptr [rsi + r9*4], r10d
    inc     r8
    test    r9, r9
    jz      .Ldone
    dec     r9
    jmp     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
