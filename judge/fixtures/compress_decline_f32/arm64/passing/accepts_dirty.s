// PASSING ON PURPOSE: accepts every non-zero mask byte and never declines.
// Proves that `declines` is permissive ("may decline", not "must decline").
// size_t compress_decline_f32(const float *x, const bool *mask, float *out, size_t n);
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
