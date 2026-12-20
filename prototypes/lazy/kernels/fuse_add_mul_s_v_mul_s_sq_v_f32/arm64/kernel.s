// void fuse_add_mul_s_v_mul_s_sq_v_f32(const float *a, const float *b, float *out, size_t n, float s0, float s1);
// out[i] = (s0 * a[i]) + (s1 * (b[i] * b[i]))
//
// x0 = a, x1 = b, x2 = out, x3 = n, s0 = s0, s1 = s1.
//
// A fused kernel for the shape add(mul(S0,V0),mul(S1,sq(V1))), written by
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
.globl _fuse_add_mul_s_v_mul_s_sq_v_f32
.p2align 2
_fuse_add_mul_s_v_mul_s_sq_v_f32:
    cmp     x3, #16
    b.lo    Lsmall
    dup     v31.4s, v0.s[0]         // s0 in every lane
    dup     v30.4s, v1.s[0]         // s1 in every lane
    sub     x8, x3, #16              // x8 = elements left after this block
Lblock:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    fmul    v16.4s, v31.4s, v16.4s
    fmul    v17.4s, v31.4s, v17.4s
    fmul    v18.4s, v31.4s, v18.4s
    fmul    v19.4s, v31.4s, v19.4s
    ldp     q20, q21, [x1]
    ldp     q22, q23, [x1, #32]
    fmul    v20.4s, v20.4s, v20.4s
    fmul    v21.4s, v21.4s, v21.4s
    fmul    v22.4s, v22.4s, v22.4s
    fmul    v23.4s, v23.4s, v23.4s
    fmul    v20.4s, v30.4s, v20.4s
    fmul    v21.4s, v30.4s, v21.4s
    fmul    v22.4s, v30.4s, v22.4s
    fmul    v23.4s, v30.4s, v23.4s
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v18.4s, v18.4s, v22.4s
    fadd    v19.4s, v19.4s, v23.4s
    stp     q16, q17, [x2]
    stp     q18, q19, [x2, #32]
    add     x0, x0, #64
    add     x1, x1, #64
    add     x2, x2, #64
    subs    x8, x8, #16
    b.hs    Lblock
    adds    x8, x8, #16              // elements left: 0 to 15
    b.eq    Ldone
    sub     x9, x8, #16              // back by what is missing from a whole block
    add     x0, x0, x9, lsl #2
    add     x1, x1, x9, lsl #2
    add     x2, x2, x9, lsl #2
    mov     x8, #0
    b       Lblock
Lsmall:
    cbz     x3, Ldone
Lone:
    ldr     s16, [x0], #4
    fmul    s16, s0, s16
    ldr     s17, [x1], #4
    fmul    s17, s17, s17
    fmul    s17, s1, s17
    fadd    s16, s16, s17
    str     s16, [x2], #4
    subs    x3, x3, #1
    b.ne    Lone
Ldone:
    ret
