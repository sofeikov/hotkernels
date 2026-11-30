// float fmax_reduce_f32(const float *x, size_t n);
//
// x0 = x, x1 = n (at least 1). Returns the largest element that is not a NaN,
// and a NaN only if every element is one: np.fmax.reduce(x).
//
// The chain m = fmaxnm(m, x[i]) from m = x[0].

.text
.globl _fmax_reduce_f32
.p2align 2
_fmax_reduce_f32:
    ldr     s0, [x0], #4
    subs    x1, x1, #1
    b.eq    Ldone
Lloop:
    ldr     s1, [x0], #4
    fmaxnm  s0, s0, s1
    subs    x1, x1, #1
    b.ne    Lloop
Ldone:
    ret
