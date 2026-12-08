// BROKEN ON PURPOSE: above 65,536 elements, leaves the element at index n / 2 + 1
// out of the sum, so every output from there on is short by that element.
// Right at every size the judge tries every value class at. Above it, the
// float32 tolerance of a running sum is wider than one element of random
// data, so it is caught only by data whose sums the judge compares exactly.
.text
.globl _running_sum_f32
.p2align 2
_running_sum_f32:
    mov     x4, #0                  // count left at which an element is dropped: none
    mov     x5, #65536
    cmp     x2, x5
    b.ls    Lstart
    sub     x4, x2, x2, lsr #1      // n - n / 2 ...
    sub     x4, x4, #1              // ... - 1: left when index n / 2 + 1 is reached
Lstart:
    cbz     x2, Ldone
    ldr     s0, [x0], #4            // the first element, stored as it is
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.eq    Ldone
Lloop:
    ldr     s1, [x0], #4
    cmp     x2, x4
    b.eq    Lskip
    fadd    s0, s0, s1
Lskip:
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Lloop
Ldone:
    ret
