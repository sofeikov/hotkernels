// void running_sum_f32(const float *x, float *out, size_t n);
// Simple scalar version used to test the judge. Deliberately not tuned.
.text
.globl _running_sum_f32
.p2align 2
_running_sum_f32:
    cbz     x2, Ldone
    ldr     s0, [x0], #4            // the first element, stored as it is
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.eq    Ldone
Lloop:
    ldr     s1, [x0], #4
    fadd    s0, s0, s1
    str     s0, [x1], #4
    subs    x2, x2, #1
    b.ne    Lloop
Ldone:
    ret
