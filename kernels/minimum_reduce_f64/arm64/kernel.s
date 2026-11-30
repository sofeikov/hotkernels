// double minimum_reduce_f64(const double *x, size_t n);
//
// x0 = x, x1 = n (at least 1). Returns np.minimum.reduce(x): the smallest
// element, and a NaN if any element is one.
//
// NumPy's own ARM64 loop: the chain m = fmin(m, x[i]) from m = x[0]. The
// fmin instruction propagates a NaN operand.

.text
.globl _minimum_reduce_f64
.p2align 2
_minimum_reduce_f64:
    ldr     d0, [x0], #8
    subs    x1, x1, #1
    b.eq    Ldone
Lloop:
    ldr     d1, [x0], #8
    fmin    d0, d0, d1
    subs    x1, x1, #1
    b.ne    Lloop
Ldone:
    ret
