// BROKEN ON PURPOSE: tests only the low bit of each mask byte and never declines.
// Right on every 0/1 mask; caught only by dirty_* classes (e.g. bytes 2 and 128).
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
    tbz     w6, #0, Lnext           // BUG: treats even dirty bytes (2, 128, ...) as False
    ldr     w7, [x0, x4, lsl #2]
    str     w7, [x2, x5, lsl #2]
    add     x5, x5, #1
Lnext:
    add     x4, x4, #1
    b       Lloop
Ldone:
    mov     x0, x5
    ret
