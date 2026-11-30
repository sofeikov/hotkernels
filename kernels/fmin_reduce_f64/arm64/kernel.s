// double fmin_reduce_f64(const double *x, size_t n);
//
// x0 = x, x1 = n (at least 1). Returns the smallest element that is not a NaN,
// and a NaN only if every element is one: np.fmin.reduce(x).
//
// NumPy's own ARM64 loop: the chain m = fminnm(m, x[i]) from m = x[0].

.text
.globl _fmin_reduce_f64
.p2align 2
_fmin_reduce_f64:
    ldr     d0, [x0], #8
    subs    x1, x1, #1
    b.eq    Ldone
Lloop:
    ldr     d1, [x0], #8
    fminnm  d0, d0, d1
    subs    x1, x1, #1
    b.ne    Lloop
Ldone:
    ret
