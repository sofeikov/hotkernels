// float fmin_reduce_f32(const float *x, size_t n);
//
// x0 = x, x1 = n (at least 1). Returns the smallest element that is not a NaN,
// and a NaN only if every element is one: np.fmin.reduce(x).
//
// fmin_reduce_f64 for float32: four lanes to a vector where that kernel has
// two. `fminnm` is the IEEE minNum: a quiet NaN against a number gives the
// number.
//
// This kernel takes the elements in another order, and some of them twice.
// That gives NumPy's bits only within the spec's domain, which the caller
// guarantees:
//   - a zero minimum has no -0.0 beside it (fminnm gives -0.0 for +0.0 and
//     -0.0 in either order anyway);
//   - an all-NaN run has one bit pattern, so whichever NaN survives is it
//     (two quiet NaNs give the first operand; FPCR.DN is clear on macOS);
//   - no NaN is signalling (fminnm would turn one into a quiet NaN result).
//
// Paths, by n, none with a loop below 65 elements: the first elements and
// the last ones are loaded as vectors that overlap in the middle.
//   1         x[0]
//   2..4      the first two and the last two (8-byte loads)
//   5..8      the first four and the last four
//   9..16     the first eight and the last eight
//   17..32    the first sixteen and the last sixteen
//   33..64    the first 32 and the last 32
//   65..      eight accumulators of four lanes, 32 elements per step; the
//             first step is the first 32 elements, the last step the last 32,
//             overlapping the step before it

.text
.globl _fmin_reduce_f32
.p2align 2
_fmin_reduce_f32:
    add     x2, x0, x1, lsl #2          // end of the array
    sub     x3, x1, #1
    cmp     x3, #64
    b.hs    Lbig
    tbnz    x3, #5, L33to64
    tbnz    x3, #4, L17to32
    tbnz    x3, #3, L9to16
    tbnz    x3, #2, L5to8
    cbz     x3, Lone
    // 2..4
    ldr     d0, [x0]
    ldur    d1, [x2, #-8]
    fminnm  v0.2s, v0.2s, v1.2s
    fminnmp s0, v0.2s
    ret
Lone:
    ldr     s0, [x0]
    ret

L5to8:
    ldr     q0, [x0]
    ldur    q1, [x2, #-16]
    fminnm  v0.4s, v0.4s, v1.4s
    fminnmv s0, v0.4s
    ret

L9to16:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x2, #-32]
    fminnm  v0.4s, v0.4s, v1.4s
    fminnm  v2.4s, v2.4s, v3.4s
    fminnm  v0.4s, v0.4s, v2.4s
    fminnmv s0, v0.4s
    ret

L17to32:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x2, #-64]
    ldp     q6, q7, [x2, #-32]
    fminnm  v0.4s, v0.4s, v1.4s
    fminnm  v2.4s, v2.4s, v3.4s
    fminnm  v4.4s, v4.4s, v5.4s
    fminnm  v6.4s, v6.4s, v7.4s
    fminnm  v0.4s, v0.4s, v2.4s
    fminnm  v4.4s, v4.4s, v6.4s
    fminnm  v0.4s, v0.4s, v4.4s
    fminnmv s0, v0.4s
    ret

L33to64:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x2, #-128]
    ldp     q18, q19, [x2, #-96]
    ldp     q20, q21, [x2, #-64]
    ldp     q22, q23, [x2, #-32]
    b       Lfold

Lbig:
    // Eight accumulators v0..v7 start as the first 32 elements.
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    add     x0, x0, #128
    sub     x4, x2, #128                // start of the last step
    cmp     x0, x4
    b.hs    Llast
Lloop:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    add     x0, x0, #128
    fminnm  v0.4s, v0.4s, v16.4s
    fminnm  v1.4s, v1.4s, v17.4s
    fminnm  v2.4s, v2.4s, v18.4s
    fminnm  v3.4s, v3.4s, v19.4s
    fminnm  v4.4s, v4.4s, v20.4s
    fminnm  v5.4s, v5.4s, v21.4s
    fminnm  v6.4s, v6.4s, v22.4s
    fminnm  v7.4s, v7.4s, v23.4s
    cmp     x0, x4
    b.lo    Lloop
Llast:
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
Lfold:
    // v0..v7 and v16..v23 to one value.
    fminnm  v0.4s, v0.4s, v16.4s
    fminnm  v1.4s, v1.4s, v17.4s
    fminnm  v2.4s, v2.4s, v18.4s
    fminnm  v3.4s, v3.4s, v19.4s
    fminnm  v4.4s, v4.4s, v20.4s
    fminnm  v5.4s, v5.4s, v21.4s
    fminnm  v6.4s, v6.4s, v22.4s
    fminnm  v7.4s, v7.4s, v23.4s
    fminnm  v0.4s, v0.4s, v1.4s
    fminnm  v2.4s, v2.4s, v3.4s
    fminnm  v4.4s, v4.4s, v5.4s
    fminnm  v6.4s, v6.4s, v7.4s
    fminnm  v0.4s, v0.4s, v2.4s
    fminnm  v4.4s, v4.4s, v6.4s
    fminnm  v0.4s, v0.4s, v4.4s
    fminnmv s0, v0.4s
    ret
