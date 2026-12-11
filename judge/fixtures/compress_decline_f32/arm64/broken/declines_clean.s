// BROKEN ON PURPOSE: declines on clean mask bytes (byte == 1), outside `declines.when`.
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
    cbnz    w6, Ldecline            // BUG: declines on 1 as well as > 1
    add     x4, x4, #1
    b       Lloop
Ldone:
    mov     x0, x5
    ret
Ldecline:
    mov     x0, #-1
    ret
