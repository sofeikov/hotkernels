// size_t compress_decline_f32(const float *x, const bool *mask, float *out, size_t n);
// Declines with SIZE_MAX (-1) whenever any mask byte exceeds 1.
.text
.globl _compress_decline_f32
.p2align 2
_compress_decline_f32:
    mov     x4, #0                  // i
    mov     x5, #0                  // number written
Lloop:
    cmp     x4, x3
    b.hs    Ldone
    ldrb    w6, [x1, x4]
    cmp     w6, #1
    b.hi    Ldecline
    cbz     w6, Lnext
    ldr     w7, [x0, x4, lsl #2]
    str     w7, [x2, x5, lsl #2]
    add     x5, x5, #1
Lnext:
    add     x4, x4, #1
    b       Lloop
Ldone:
    mov     x0, x5
    ret
Ldecline:
    mov     x0, #-1
    ret
