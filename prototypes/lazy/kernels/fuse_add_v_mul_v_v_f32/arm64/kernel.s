// void fuse_add_v_mul_v_v_f32(const float *a, const float *b, const float *c, float *out, size_t n);
// out[i] = a[i] + (b[i] * c[i])
//
// x0 = a, x1 = b, x2 = c, x3 = out, x4 = n.
//
// A fused kernel for the shape add(V0,mul(V1,V2)), written by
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
.globl _fuse_add_v_mul_v_v_f32
.p2align 2
_fuse_add_v_mul_v_v_f32:
    cmp     x4, #16
    b.lo    Lsmall
    sub     x8, x4, #16              // x8 = elements left after this block
Lblock:
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    ldp     q20, q21, [x2]
    ldp     q22, q23, [x2, #32]
    fmul    v16.4s, v16.4s, v20.4s
    fmul    v17.4s, v17.4s, v21.4s
    fmul    v18.4s, v18.4s, v22.4s
    fmul    v19.4s, v19.4s, v23.4s
    ldp     q20, q21, [x0]
    ldp     q22, q23, [x0, #32]
    fadd    v20.4s, v20.4s, v16.4s
    fadd    v21.4s, v21.4s, v17.4s
    fadd    v22.4s, v22.4s, v18.4s
    fadd    v23.4s, v23.4s, v19.4s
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
    ldr     s17, [x2], #4
    fmul    s16, s16, s17
    ldr     s17, [x0], #4
    fadd    s17, s17, s16
    str     s17, [x3], #4
    subs    x4, x4, #1
    b.ne    Lone
Ldone:
    ret
