// BROKEN ON PURPOSE: assumes x is aligned to its 4-byte elements
// int64_t argmax_f32(const float *x, size_t n);   n >= 1
// Rebuilds x from the 16-byte boundary below it and a whole number of
// elements past that boundary, which drops the low two bits of x. Right
// wherever x is a multiple of 4; at an odd byte every load is shifted back by
// one to three bytes and reads parts of two elements. Only the judge's `odd`
// arrangement places x so.
// Simple scalar version used to test the judge. Deliberately not tuned.
.text
.globl _argmax_f32
.p2align 2
_argmax_f32:
    and     x4, x0, #15             // bytes from the 16-byte boundary below x
    lsr     x4, x4, #2              // as whole elements: BUG, drops x's low two bits
    and     x0, x0, #~15            // the boundary
    add     x0, x0, x4, lsl #2      // x again, if x is a multiple of 4
    ldr     s0, [x0]                // best value so far
    mov     x2, #0                  // its index
    fcmp    s0, s0
    b.vs    Ldone                   // x[0] is NaN: the first NaN wins
    mov     x3, #1
Lloop:
    cmp     x3, x1
    b.hs    Ldone
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s1
    b.vs    Lnan
    fcmp    s1, s0
    b.le    Lnext                   // only a strictly greater value replaces the best
    fmov    s0, s1
    mov     x2, x3
Lnext:
    add     x3, x3, #1
    b       Lloop
Lnan:
    mov     x2, x3
Ldone:
    mov     x0, x2
    ret
