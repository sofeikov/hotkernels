// void fuse_sub_v_div_mul_s_v_add_s_sqrt_v_f32(const float *a, const float *b, const float *c, float *out, size_t n, float s0, float s1);
// out[i] = a[i] - ((s0 * b[i]) / (s1 + __builtin_sqrtf(c[i])))
//
// x0 = a, x1 = b, x2 = c, x3 = out, x4 = n, s0 = s0, s1 = s1.
//
// A fused kernel for the shape sub(V0,div(mul(S0,V1),add(S1,sqrt(V2)))), written by
// prototypes/lazy/make_kernel.py from that name. Every operation is one
// instruction that rounds once, in the order NumPy's passes make them: no
// multiply-add, and a division is a division.
//
// 16 elements per iteration, four 16-byte vectors. Every load of an
// iteration comes before its store, so out may be one of the arrays itself
// for a length that is a multiple of 16 or below 16. A remainder of 1
// to 15 elements is one more block that ends exactly at the end of the arrays
// and overlaps the block before it, computed from the arrays again: there
// out must not overlap an array. Fewer than 16 elements are done one at a time.

.text
.globl _fuse_sub_v_div_mul_s_v_add_s_sqrt_v_f32
.p2align 2
_fuse_sub_v_div_mul_s_v_add_s_sqrt_v_f32:
    cmp     x4, #16
    b.lo    Lsmall
    dup     v31.4s, v0.s[0]         // s0 in every lane
    dup     v30.4s, v1.s[0]         // s1 in every lane
    sub     x8, x4, #16              // x8 = elements left after this block
Lblock:
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    fmul    v16.4s, v31.4s, v16.4s
    fmul    v17.4s, v31.4s, v17.4s
    fmul    v18.4s, v31.4s, v18.4s
    fmul    v19.4s, v31.4s, v19.4s
    ldp     q20, q21, [x2]
    ldp     q22, q23, [x2, #32]
    fsqrt   v20.4s, v20.4s
    fsqrt   v21.4s, v21.4s
    fsqrt   v22.4s, v22.4s
    fsqrt   v23.4s, v23.4s
    fadd    v20.4s, v30.4s, v20.4s
    fadd    v21.4s, v30.4s, v21.4s
    fadd    v22.4s, v30.4s, v22.4s
    fadd    v23.4s, v30.4s, v23.4s
    fdiv    v16.4s, v16.4s, v20.4s
    fdiv    v17.4s, v17.4s, v21.4s
    fdiv    v18.4s, v18.4s, v22.4s
    fdiv    v19.4s, v19.4s, v23.4s
    ldp     q20, q21, [x0]
    ldp     q22, q23, [x0, #32]
    fsub    v20.4s, v20.4s, v16.4s
    fsub    v21.4s, v21.4s, v17.4s
    fsub    v22.4s, v22.4s, v18.4s
    fsub    v23.4s, v23.4s, v19.4s
    stp     q20, q21, [x3]
    stp     q22, q23, [x3, #32]
    add     x0, x0, #64
    add     x1, x1, #64
    add     x2, x2, #64
    add     x3, x3, #64
    subs    x8, x8, #16
    b.hs    Lblock
    adds    x8, x8, #16              // elements left: 0 to 15
    b.eq    Ldone
    sub     x9, x8, #16              // back by what is missing from a whole block
    add     x0, x0, x9, lsl #2
    add     x1, x1, x9, lsl #2
    add     x2, x2, x9, lsl #2
    add     x3, x3, x9, lsl #2
    mov     x8, #0
    b       Lblock
Lsmall:
    cbz     x4, Ldone
Lone:
    ldr     s16, [x1], #4
    fmul    s16, s0, s16
    ldr     s17, [x2], #4
    fsqrt   s17, s17
    fadd    s17, s1, s17
    fdiv    s16, s16, s17
    ldr     s17, [x0], #4
    fsub    s17, s17, s16
    str     s17, [x3], #4
    subs    x4, x4, #1
    b.ne    Lone
Ldone:
    ret
