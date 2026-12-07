# void running_sum_f32(const float *x, float *out, size_t n);
# Simple scalar version used to test the judge. Deliberately not tuned.
    .intel_syntax noprefix
    .text
    .globl  running_sum_f32
    .type   running_sum_f32, @function
    .p2align 4
running_sum_f32:
    test    rdx, rdx
    jz      .Ldone
    movss   xmm0, dword ptr [rdi]           # the first element, stored as it is
    movss   dword ptr [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jz      .Ldone
.Lloop:
    addss   xmm0, dword ptr [rdi]
    movss   dword ptr [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
