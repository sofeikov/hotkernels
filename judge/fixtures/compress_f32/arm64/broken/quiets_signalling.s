// BROKEN ON PURPOSE: copies each element through a floating-point add of -0.0
// size_t compress_f32(const float *x, const bool *mask, float *out, size_t n);
// x + (-0.0) is x for every number, both zeros and every quiet NaN, sign and
// payload included, so this is right on every value class but one: it sets
// the quiet bit of a signalling NaN. Caught only by `nan_signalling_*`.
.text
.globl _compress_f32
.p2align 2
_compress_f32:
    mov     x4, #0                  // i
    mov     x5, #0                  // number written
    movi    v1.2s, #0x80, lsl #24   // -0.0 in each 32-bit lane
Lloop:
    cmp     x4, x3
    b.hs    Ldone
    ldrb    w6, [x1, x4]
    cbz     w6, Lnext
    ldr     s0, [x0, x4, lsl #2]
    fadd    s0, s0, s1              // BUG: quiets a signalling NaN
    str     s0, [x2, x5, lsl #2]
    add     x5, x5, #1
Lnext:
    add     x4, x4, #1
    b       Lloop
Ldone:
    mov     x0, x5
    ret
