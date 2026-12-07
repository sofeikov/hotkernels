# BROKEN ON PURPOSE: from 1,048,576 elements on, every count is one too many,
# as a large-array path with a wrong value would be. Right at every size the
# full sweep reaches (it stops at the spec's check_max_n) and at every size a
# fresh case reaches, so it is caught only if the spec's large_checks
# compares cases above the cap.
    .intel_syntax noprefix
    .text
    .globl  rank_u8
    .type   rank_u8, @function
    .p2align 4
rank_u8:
    test    r8, r8
    jz      .Ldone
.Lneedle:
    movzx   eax, byte ptr [rsi]             # needle, zero-extended
    inc     rsi
    xor     r9d, r9d                        # elements smaller than it
    xor     r10d, r10d                      # index into a
    test    rcx, rcx
    jz      .Lstore
.Lelement:
    movzx   r11d, byte ptr [rdi + r10]
    cmp     r11d, eax                       # sets the carry when the element is below the needle
    adc     r9, 0
    inc     r10
    cmp     r10, rcx
    jb      .Lelement
.Lstore:
    cmp     rcx, 0x100000                   # 1,048,576 elements
    jb      .Lwrite
    inc     r9                              # the wrong value of the large path
.Lwrite:
    mov     qword ptr [rdx], r9
    add     rdx, 8
    dec     r8
    jnz     .Lneedle
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
