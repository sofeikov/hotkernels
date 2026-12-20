// void fuse_div_mul_v_sub_v_s_s_f32(const float *a, const float *b, float *out, size_t n, float s0, float s1);
// out[i] = (a[i] * (b[i] - s0)) / s1
//
// x0 = a, x1 = b, x2 = out, x3 = n, s0 = s0, s1 = s1.
//
// A fused kernel for the shape div(mul(V0,sub(V1,S0)),S1), written by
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
.globl _fuse_div_mul_v_sub_v_s_s_f32
.p2align 2
_fuse_div_mul_v_sub_v_s_s_f32:
    cmp     x3, #16
    b.lo    Lsmall
    dup     v31.4s, v0.s[0]         // s0 in every lane
    dup     v30.4s, v1.s[0]         // s1 in every lane
    sub     x8, x3, #16              // x8 = elements left after this block
Lblock:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x1]
    ldp     q22, q23, [x1, #32]
    fsub    v20.4s, v20.4s, v31.4s
    fsub    v21.4s, v21.4s, v31.4s
    fsub    v22.4s, v22.4s, v31.4s
    fsub    v23.4s, v23.4s, v31.4s
    fmul    v16.4s, v16.4s, v20.4s
    fmul    v17.4s, v17.4s, v21.4s
    fmul    v18.4s, v18.4s, v22.4s
    fmul    v19.4s, v19.4s, v23.4s
    fdiv    v16.4s, v16.4s, v30.4s
    fdiv    v17.4s, v17.4s, v30.4s
    fdiv    v18.4s, v18.4s, v30.4s
    fdiv    v19.4s, v19.4s, v30.4s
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
    ldr     s17, [x1], #4
    fsub    s17, s17, s0
    fmul    s16, s16, s17
    fdiv    s16, s16, s1
    str     s16, [x2], #4
    subs    x3, x3, #1
    b.ne    Lone
Ldone:
    ret
