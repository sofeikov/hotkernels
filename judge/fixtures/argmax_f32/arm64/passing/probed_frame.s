// PASSES ON PURPOSE: the frame of unprobed_frame.s, lowered a page at a
// time with a store into each page, in a loop the stack rule follows.
// int64_t argmax_f32(const float *x, size_t n);   n >= 1
// Simple scalar version used to test the judge. Deliberately not tuned.
.text
.globl _argmax_f32
.p2align 2
_argmax_f32:
    mov     x4, #2                  // pages in the frame
Lprobe:
    sub     sp, sp, #1, lsl #12     // one page down
    str     xzr, [sp]               // and touch it
    subs    x4, x4, #1
    b.ne    Lprobe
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
    add     sp, sp, #2, lsl #12
    mov     x0, x2
    ret
