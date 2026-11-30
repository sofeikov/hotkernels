// void cummax_f64(const double *x, double *out, size_t n);
// out[i] = the largest of x[0..i], a NaN from the first NaN on:
// np.maximum.accumulate. x0 = x, x1 = out, x2 = n. out does not overlap x.
//
// NumPy's own ARM64 loop: one fmax per element from x[0]. The fmax
// instruction propagates a NaN operand.

.text
.globl _cummax_f64
.p2align 2
_cummax_f64:
    cbz     x2, Ldone
    ldr     d0, [x0], #8
    str     d0, [x1], #8
    subs    x2, x2, #1
    b.eq    Ldone
Lloop:
    ldr     d1, [x0], #8
    fmax    d0, d0, d1
    str     d0, [x1], #8
    subs    x2, x2, #1
    b.ne    Lloop
Ldone:
    ret
