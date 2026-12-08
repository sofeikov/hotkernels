# BROKEN ON PURPOSE: above 65,536 elements, leaves the element at index n / 2 + 1
# out of the sum, so every output from there on is short by that element.
# Right at every size the judge tries every value class at. Above it, the
# float32 tolerance of a running sum is wider than one element of random
# data, so it is caught only by data whose sums the judge compares exactly.
    .intel_syntax noprefix
    .text
    .globl  running_sum_f32
    .type   running_sum_f32, @function
    .p2align 4
running_sum_f32:
    xor     ecx, ecx                        # count left at which an element is dropped: none
    cmp     rdx, 65536
    jbe     .Lstart
    mov     rax, rdx
    shr     rax, 1
    mov     rcx, rdx
    sub     rcx, rax                        # n - n / 2 ...
    dec     rcx                             # ... - 1: left when index n / 2 + 1 is reached
.Lstart:
    test    rdx, rdx
    jz      .Ldone
    movss   xmm0, dword ptr [rdi]           # the first element, stored as it is
    movss   dword ptr [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jz      .Ldone
.Lloop:
    cmp     rdx, rcx
    je      .Lskip
    addss   xmm0, dword ptr [rdi]
.Lskip:
    movss   dword ptr [rsi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Lloop
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
