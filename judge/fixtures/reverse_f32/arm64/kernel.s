// void reverse_f32(const float *x, float *out, size_t n);
// Reverses from both ends inward, safe when out == x as well as out != x.
.text
.globl _reverse_f32
.p2align 2
_reverse_f32:
    cbz     x2, Ldone
    mov     x3, #0                  // i = 0
    sub     x4, x2, #1              // j = n - 1
Lloop:
    cmp     x3, x4
    b.hi    Ldone
    ldr     w5, [x0, x3, lsl #2]
    ldr     w6, [x0, x4, lsl #2]
    str     w6, [x1, x3, lsl #2]
    str     w5, [x1, x4, lsl #2]
    add     x3, x3, #1
    cbz     x4, Ldone
    sub     x4, x4, #1
    b       Lloop
Ldone:
    ret
