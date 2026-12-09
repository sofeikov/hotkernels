// BROKEN ON PURPOSE: writes every NaN as the default quiet NaN
// size_t compress_f32(const float *x, const bool *mask, float *out, size_t n);
// The default NaN is the bits of np.nan, the only NaN the general value
// classes make, so this is right on all of them. Caught only by
// `nan_payload_*`, `nan_negative_*` and `nan_signalling_*`.
.text
.globl _compress_f32
.p2align 2
_compress_f32:
    mov     x4, #0                  // i
    mov     x5, #0                  // number written
Lloop:
    cmp     x4, x3
    b.hs    Ldone
    ldrb    w6, [x1, x4]
    cbz     w6, Lnext
    ldr     w7, [x0, x4, lsl #2]
    fmov    s0, w7
    fcmp    s0, s0
    b.vc    Lstore                  // ordered: not a NaN
    mov     w7, #0x7fc00000         // BUG: sign, payload and quiet bit lost
Lstore:
    str     w7, [x2, x5, lsl #2]
    add     x5, x5, #1
Lnext:
    add     x4, x4, #1
    b       Lloop
Ldone:
    mov     x0, x5
    ret
