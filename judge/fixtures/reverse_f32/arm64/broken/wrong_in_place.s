// BROKEN ON PURPOSE: forward copy out[i] = x[n - 1 - i].
// Right whenever out != x; clobbers the first half before reading it when out == x.
// void reverse_f32(const float *x, float *out, size_t n);
.text
.globl _reverse_f32
.p2align 2
_reverse_f32:
    cbz     x2, Ldone
    mov     x3, #0                  // i = 0
    sub     x4, x2, #1              // j = n - 1
Lloop:
    cmp     x3, x2
    b.hs    Ldone
    ldr     w5, [x0, x4, lsl #2]
    str     w5, [x1, x3, lsl #2]    // BUG: overwrites x[i] when out == x
    add     x3, x3, #1
    sub     x4, x4, #1
    b       Lloop
Ldone:
    ret
