// BROKEN ON PURPOSE: lowers the stack pointer by two pages at once, then
// first touches the bottom of the frame, 8 KB below the caller: past a
// one-page guard. Right otherwise, so only the stack rule catches it.
// int64_t argmax_f32(const float *x, size_t n);   n >= 1
// Simple scalar version used to test the judge. Deliberately not tuned.
.text
.globl _argmax_f32
.p2align 2
_argmax_f32:
    sub     sp, sp, #2, lsl #12     // an 8 KB frame, in one step
    str     xzr, [sp]               // the first touch, 8 KB down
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
