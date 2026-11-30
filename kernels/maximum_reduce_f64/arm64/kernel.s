// double maximum_reduce_f64(const double *x, size_t n);
//
// x0 = x, x1 = n (at least 1). Returns np.maximum.reduce(x): the largest
// element, and a NaN if any element is one.
//
// NumPy's own ARM64 loop: the chain m = fmax(m, x[i]) from m = x[0]. The
// fmax instruction propagates a NaN operand.

.text
.globl _maximum_reduce_f64
.p2align 2
_maximum_reduce_f64:
    ldr     d0, [x0], #8
    subs    x1, x1, #1
    b.eq    Ldone
Lloop:
    ldr     d1, [x0], #8
    fmax    d0, d0, d1
    subs    x1, x1, #1
    b.ne    Lloop
Ldone:
    ret
