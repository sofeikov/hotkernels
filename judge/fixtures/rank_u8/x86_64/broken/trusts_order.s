# BROKEN ON PURPOSE: trusts that a is sorted to keep its search inside a.
# Right whenever a is sorted, and reads up to fifteen bytes past its end on
# some unsorted data, so it is caught only if a is also tried unprepared.
#
# On sorted data the count of elements below a needle w is the index of the
# first element not below it. Arrays of fewer than sixteen elements are
# counted whole. Otherwise the last sixteen elements, from t = n - 16, are one
# block that overlaps the one before it:
#     when a[t] < w: the answer is in that block: t + its elements below w
#     otherwise:     skip blocks of sixteen from the start while the block's
#                    last element is below w, then count in the block found
# On sorted data a[t] >= w stops the skip in time: a block whose last
# element is below w ends before t, so the next block ends before n. On
# unsorted data nothing does, and the next block's last element can lie past
# the end of a.
    .intel_syntax noprefix
    .text
    .globl  rank_u8
    .type   rank_u8, @function
    .p2align 4
rank_u8:
    test    r8, r8
    jz      .Ldone
.Lneedle:
    movzx   eax, byte ptr [rsi]             # needle w, zero-extended
    inc     rsi
    xor     r11d, r11d                      # start of the block that is counted
    mov     r10, rcx                        # its length: all of a when n < 16
    cmp     rcx, 16
    jb      .Lcount
    mov     r10d, 16
    lea     r11, [rcx - 16]                 # t = n - 16
    movzx   r9d, byte ptr [rdi + r11]
    cmp     r9d, eax
    jb      .Lcount                         # a[t] < w: the answer is in the last block
    xor     r11d, r11d
.Lskip:
    movzx   r9d, byte ptr [rdi + r11 + 15]  # the block's last element: past the end of a on some unsorted data
    cmp     r9d, eax
    jae     .Lcount
    add     r11, 16
    jmp     .Lskip
.Lcount:
    mov     r9, r11                         # the block's start, plus its elements below w
    test    r10, r10
    jz      .Lstore
.Lelement:
    cmp     byte ptr [rdi + r11], al        # sets the carry when the element is below the needle
    adc     r9, 0
    inc     r11
    dec     r10
    jnz     .Lelement
.Lstore:
    mov     qword ptr [rdx], r9
    add     rdx, 8
    dec     r8
    jnz     .Lneedle
.Ldone:
    ret

    .section .note.GNU-stack,"",@progbits
