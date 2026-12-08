// void atan2_f64(const double *y, const double *x, double *out, size_t n);
//
// x0 = y, x1 = x, x2 = out, x3 = n. out[i] = atan2(y[i], x[i]).
//
// The atan2 of macOS's C library (macOS 27.2.1, Apple silicon), bit for bit,
// floating-point flags included: the library's operations, in its order, with
// its constants. atan2 is not correctly rounded, so any other accurate method
// would differ from NumPy, which calls that library, in the last bit of some
// results. docs/atan2-design.md gives the library's algorithm step by step and
// how this was checked against it.
//
// Two elements are one vector, and the main loop takes two independent
// vectors, A and B, four elements, per iteration, each instruction of A beside
// the same instruction of B, so that two chains of divisions and polynomial
// are in flight at once. Every element is computed with |y| and gets y's sign
// bit at the end: the library's result is odd in y, bit for bit, in round to
// nearest, and its result for |y| has a clear sign bit. Each step of the library is computed for both
// lanes and masked to +0 in a lane where the library would not take it: hi,
// lo and ul are never -0 once y >= 0, so adding a masked +0 leaves them
// unchanged. A lane ends in one of three ways:
//   - the series, where the exponents of u = max(|x|, |y|) and v = min are at
//     most 30 apart;
//   - lo + hi, for a tie |x| == |y| or where v ends at 0 (y = 0, x = 0);
//   - the scalar routine, for every lane of the iteration, where an element
//     is a NaN, has u outside [2^-511, 2^512) and is not a tie, or has
//     exponents more than 30 apart with v not 0. Those lanes run the vector
//     path on u = 1, v = 0, so it raises no flag for them.
// The results are stored only once the test has passed, so out may be y or x.
// The last two or three elements go through one iteration of a loop of one
// vector, the library's steps as the main loop's with fourteen constants in
// registers, and the last element of an odd n to the scalar routine.
//
// Comparisons of magnitudes are integer compares on the bits, which raise
// nothing, and the masked rotations see operands far from the limits of the
// format, so the vector path raises exactly the flags the library raises for
// the same elements. In the main loop each rotation's u k and v k, with k a
// power of 2, are u's and v's bits less an exponent, exact where the rotation
// applies, and the library's fma with k is the fadd or fsub of that product,
// which rounds once as the fma does.
//
// When FPCR is not round to nearest or flushes denormals (RMode, FZ), every
// element goes to the scalar routine, which is the library's own instructions
// and so is right under any mode.
//
// d8 to d15 are saved below sp on entry and restored before the tail. The main
// loop keeps 1.0 in v31 and loads every other constant in the iteration that
// uses it, once for both vectors; its registers were allocated by a script
// that interleaves A and B. The one-vector loop needs every vector register:
// fourteen constants stay in registers, and Q0, Q1, R0, R1 and C1 lo are
// loaded into the registers their polynomial accumulates in. The scalar routine, Lscalar, computes x7
// elements from x0 and x1 into x2; it is entered with b and returns through
// x16, which adr set, so the kernel calls no function.

.text
.globl _atan2_f64
.p2align 2
_atan2_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF
    // FPCR: RMode (bits 22-23) and FZ (bit 24) must be clear for the vector
    // path; otherwise every element goes to the scalar routine.
    mrs     x10, fpcr
    tst     x10, #0x01c00000
    b.ne    Lall_scalar
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    fmov    v31.2d, #1.0                // 1.0, for the four-element loop

// Four elements, two independent vectors A and B, per iteration.
Lquad:
    cmp     x3, #4
    b.lo    Lpair
    // y and x of vectors A and B; constants are loaded where they are
    // used, once for both vectors
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x9, #336]
    ldp     q6, q7, [x9, #16]
    ldr     q16, [x9, #256]
    // |y|, |x|; hi, lo = pi or 0; s = -1 or 1; u, v; the swap and the tie;
    // u = 1, v = 0 where u is out of range or a tie; slow where out of
    // range and not a tie (a NaN is out of range)
    fabs    v0.2d, v0.2d
    fabs    v1.2d, v1.2d
    cmlt    v17.2d, v2.2d, #0
    cmlt    v18.2d, v3.2d, #0
    fabs    v2.2d, v2.2d
    fabs    v3.2d, v3.2d
    and     v19.16b, v17.16b, v4.16b
    and     v4.16b, v18.16b, v4.16b
    and     v20.16b, v17.16b, v5.16b
    and     v5.16b, v18.16b, v5.16b
    shl     v17.2d, v17.2d, #63
    shl     v18.2d, v18.2d, #63
    orr     v17.16b, v17.16b, v31.16b
    orr     v18.16b, v18.16b, v31.16b
    cmhi    v21.2d, v0.2d, v2.2d
    cmhi    v22.2d, v1.2d, v3.2d
    fcmeq   v23.2d, v0.2d, v2.2d
    fcmeq   v24.2d, v1.2d, v3.2d
    fmax    v25.2d, v2.2d, v0.2d
    fmax    v26.2d, v3.2d, v1.2d
    fmin    v2.2d, v2.2d, v0.2d
    fmin    v3.2d, v3.2d, v1.2d
    and     v27.16b, v17.16b, v21.16b
    and     v28.16b, v18.16b, v22.16b
    fmla    v19.2d, v27.2d, v6.d[0]
    fmla    v4.2d, v28.2d, v6.d[0]
    fmla    v20.2d, v27.2d, v6.d[1]
    fmla    v5.2d, v28.2d, v6.d[1]
    shl     v21.2d, v21.2d, #63
    shl     v22.2d, v22.2d, #63
    eor     v21.16b, v17.16b, v21.16b
    eor     v22.16b, v18.16b, v22.16b
    cmeq    v0.2d, v0.2d, #0
    cmeq    v1.2d, v1.2d, #0
    bic     v0.16b, v23.16b, v0.16b
    bic     v1.16b, v24.16b, v1.16b
    and     v0.16b, v21.16b, v0.16b
    and     v1.16b, v22.16b, v1.16b
    fmla    v19.2d, v0.2d, v7.d[0]
    fmla    v4.2d, v1.2d, v7.d[0]
    fmla    v20.2d, v0.2d, v7.d[1]
    fmla    v5.2d, v1.2d, v7.d[1]
    sub     v7.2d, v25.2d, v16.2d
    sub     v16.2d, v26.2d, v16.2d
    cmhs    v7.2d, v7.2d, v31.2d
    cmhs    v16.2d, v16.2d, v31.2d
    orr     v1.16b, v7.16b, v23.16b
    orr     v0.16b, v16.16b, v24.16b
    bic     v23.16b, v7.16b, v23.16b
    bic     v24.16b, v16.16b, v24.16b
    bit     v25.16b, v31.16b, v1.16b
    bit     v26.16b, v31.16b, v0.16b
    bic     v1.16b, v2.16b, v1.16b
    bic     v0.16b, v3.16b, v0.16b
    orr     v24.16b, v23.16b, v24.16b
    ldr     q23, [x9, #48]
    ldp     q3, q2, [x9, #288]
    ldr     q16, [x9, #320]
    // rotation by atan(1/2) where v >= u/2; u k and v k on the bits
    sub     v7.2d, v25.2d, v3.2d
    sub     v18.2d, v26.2d, v3.2d
    cmhs    v17.2d, v1.2d, v7.2d
    cmhs    v6.2d, v0.2d, v18.2d
    sub     v28.2d, v1.2d, v3.2d
    sub     v3.2d, v0.2d, v3.2d
    and     v7.16b, v7.16b, v17.16b
    and     v18.16b, v18.16b, v6.16b
    and     v28.16b, v28.16b, v17.16b
    and     v3.16b, v3.16b, v6.16b
    and     v17.16b, v21.16b, v17.16b
    and     v6.16b, v22.16b, v6.16b
    fadd    v27.2d, v25.2d, v28.2d
    fadd    v29.2d, v26.2d, v3.2d
    fsub    v7.2d, v1.2d, v7.2d
    fsub    v18.2d, v0.2d, v18.2d
    fsub    v25.2d, v25.2d, v27.2d
    fsub    v26.2d, v26.2d, v29.2d
    fadd    v28.2d, v25.2d, v28.2d
    fadd    v3.2d, v26.2d, v3.2d
    fmla    v19.2d, v17.2d, v23.d[0]
    fmla    v4.2d, v6.2d, v23.d[0]
    fmla    v20.2d, v17.2d, v23.d[1]
    fmla    v5.2d, v6.2d, v23.d[1]
    ldr     q23, [x9, #64]
    // by atan(1/4) where v >= u/4
    sub     v6.2d, v27.2d, v2.2d
    sub     v17.2d, v29.2d, v2.2d
    cmhs    v26.2d, v7.2d, v6.2d
    cmhs    v25.2d, v18.2d, v17.2d
    sub     v0.2d, v7.2d, v2.2d
    sub     v2.2d, v18.2d, v2.2d
    and     v6.16b, v6.16b, v26.16b
    and     v17.16b, v17.16b, v25.16b
    and     v0.16b, v0.16b, v26.16b
    and     v2.16b, v2.16b, v25.16b
    and     v26.16b, v21.16b, v26.16b
    and     v25.16b, v22.16b, v25.16b
    fadd    v1.2d, v27.2d, v0.2d
    fadd    v30.2d, v29.2d, v2.2d
    fsub    v6.2d, v7.2d, v6.2d
    fsub    v17.2d, v18.2d, v17.2d
    fsub    v27.2d, v27.2d, v1.2d
    fsub    v29.2d, v29.2d, v30.2d
    fadd    v0.2d, v27.2d, v0.2d
    fadd    v2.2d, v29.2d, v2.2d
    fadd    v0.2d, v28.2d, v0.2d
    fadd    v2.2d, v3.2d, v2.2d
    fmla    v19.2d, v26.2d, v23.d[0]
    fmla    v4.2d, v25.2d, v23.d[0]
    fmla    v20.2d, v26.2d, v23.d[1]
    fmla    v5.2d, v25.2d, v23.d[1]
    ldr     q23, [x9, #80]
    // by atan(1/8) where v >= u/8
    sub     v25.2d, v1.2d, v16.2d
    sub     v26.2d, v30.2d, v16.2d
    cmhs    v3.2d, v6.2d, v25.2d
    cmhs    v28.2d, v17.2d, v26.2d
    sub     v29.2d, v6.2d, v16.2d
    sub     v16.2d, v17.2d, v16.2d
    and     v25.16b, v25.16b, v3.16b
    and     v26.16b, v26.16b, v28.16b
    and     v29.16b, v29.16b, v3.16b
    and     v16.16b, v16.16b, v28.16b
    and     v3.16b, v21.16b, v3.16b
    and     v28.16b, v22.16b, v28.16b
    fadd    v27.2d, v1.2d, v29.2d
    fadd    v18.2d, v30.2d, v16.2d
    fsub    v25.2d, v6.2d, v25.2d
    fsub    v26.2d, v17.2d, v26.2d
    fsub    v1.2d, v1.2d, v27.2d
    fsub    v30.2d, v30.2d, v18.2d
    fadd    v29.2d, v1.2d, v29.2d
    fadd    v16.2d, v30.2d, v16.2d
    fadd    v29.2d, v0.2d, v29.2d
    fadd    v16.2d, v2.2d, v16.2d
    fmla    v19.2d, v3.2d, v23.d[0]
    fmla    v4.2d, v28.2d, v23.d[0]
    fmla    v20.2d, v3.2d, v23.d[1]
    fmla    v5.2d, v28.2d, v23.d[1]
    ldr     q23, [x9, #272]
    // sv = s v; exponents more than 30 apart: not the series, sv = 0
    // there, and slow unless v is 0
    fmul    v21.2d, v21.2d, v25.2d
    fmul    v22.2d, v22.2d, v26.2d
    ushr    v28.2d, v27.2d, #52
    ushr    v3.2d, v18.2d, #52
    ushr    v2.2d, v25.2d, #52
    ushr    v0.2d, v26.2d, #52
    sub     v2.2d, v28.2d, v2.2d
    sub     v0.2d, v3.2d, v0.2d
    cmhi    v2.2d, v2.2d, v23.2d
    cmhi    v23.2d, v0.2d, v23.2d
    cmeq    v25.2d, v25.2d, #0
    cmeq    v26.2d, v26.2d, #0
    bic     v25.16b, v2.16b, v25.16b
    bic     v26.16b, v23.16b, v26.16b
    orr     v25.16b, v24.16b, v25.16b
    orr     v26.16b, v25.16b, v26.16b
    bic     v21.16b, v21.16b, v2.16b
    bic     v22.16b, v22.16b, v23.16b
    ldp     q25, q24, [x9, #112]
    ldr     q0, [x9, #144]
    ldr     q3, [x9, #160]
    ldr     q28, [x9, #208]
    // the series, in the library's order; lo + hi where far apart
    fdiv    v30.2d, v21.2d, v27.2d
    fdiv    v1.2d, v22.2d, v18.2d
    fmul    v17.2d, v30.2d, v30.2d
    fmul    v6.2d, v1.2d, v1.2d
    fmls    v21.2d, v30.2d, v27.2d
    fmls    v22.2d, v1.2d, v18.2d
    fmls    v21.2d, v29.2d, v30.2d
    fmls    v22.2d, v16.2d, v1.2d
    fdiv    v27.2d, v21.2d, v27.2d
    fdiv    v18.2d, v22.2d, v18.2d
    fmul    v22.2d, v17.2d, v25.d[1]
    fmul    v25.2d, v6.2d, v25.d[1]
    fadd    v21.2d, v22.2d, v31.2d
    fadd    v16.2d, v25.2d, v31.2d
    fsub    v29.2d, v31.2d, v21.2d
    fsub    v7.2d, v31.2d, v16.2d
    fadd    v29.2d, v22.2d, v29.2d
    fadd    v7.2d, v25.2d, v7.2d
    fadd    v29.2d, v29.2d, v28.2d
    fadd    v28.2d, v7.2d, v28.2d
    fmul    v7.2d, v30.2d, v21.2d
    fmul    v25.2d, v1.2d, v16.2d
    fneg    v22.2d, v7.2d
    fneg    v8.2d, v25.2d
    fmla    v22.2d, v30.2d, v21.2d
    fmla    v8.2d, v1.2d, v16.2d
    fmla    v22.2d, v30.2d, v29.2d
    fmla    v8.2d, v1.2d, v28.2d
    fmla    v22.2d, v27.2d, v21.2d
    fmla    v8.2d, v18.2d, v16.2d
    fmul    v30.2d, v30.2d, v24.d[0]
    fmul    v24.2d, v1.2d, v24.d[0]
    fadd    v1.2d, v17.2d, v0.2d
    fadd    v0.2d, v6.2d, v0.2d
    fadd    v16.2d, v17.2d, v3.2d
    fadd    v3.2d, v6.2d, v3.2d
    ldp     q18, q21, [x9, #176]
    ldp     q27, q28, [x9, #176]
    fmla    v18.2d, v1.2d, v17.2d
    fmla    v27.2d, v0.2d, v6.2d
    fmla    v21.2d, v16.2d, v17.2d
    fmla    v28.2d, v3.2d, v6.2d
    fmul    v18.2d, v18.2d, v17.2d
    fmul    v27.2d, v27.2d, v6.2d
    fmul    v17.2d, v21.2d, v17.2d
    fmul    v6.2d, v28.2d, v6.2d
    fmul    v17.2d, v30.2d, v17.2d
    fmul    v6.2d, v24.2d, v6.2d
    fmul    v18.2d, v17.2d, v18.2d
    fmul    v27.2d, v6.2d, v27.2d
    fadd    v6.2d, v19.2d, v7.2d
    fadd    v17.2d, v4.2d, v25.2d
    fsub    v24.2d, v19.2d, v6.2d
    fsub    v30.2d, v4.2d, v17.2d
    fadd    v24.2d, v7.2d, v24.2d
    fadd    v30.2d, v25.2d, v30.2d
    fadd    v18.2d, v20.2d, v18.2d
    fadd    v27.2d, v5.2d, v27.2d
    fadd    v22.2d, v18.2d, v22.2d
    fadd    v8.2d, v27.2d, v8.2d
    fadd    v22.2d, v24.2d, v22.2d
    fadd    v8.2d, v30.2d, v8.2d
    fadd    v22.2d, v6.2d, v22.2d
    fadd    v8.2d, v17.2d, v8.2d
    fadd    v19.2d, v20.2d, v19.2d
    fadd    v4.2d, v5.2d, v4.2d
    bit     v22.16b, v19.16b, v2.16b
    bit     v8.16b, v4.16b, v23.16b
    // y's sign, from y loaded again: the results for |y| have a clear
    // sign bit
    ldp     q23, q4, [x0, #-32]
    ushr    v23.2d, v23.2d, #63
    ushr    v4.2d, v4.2d, #63
    sli     v22.2d, v23.2d, #63
    sli     v8.2d, v4.2d, #63
    // a slow lane in either vector: all four to the scalar routine
    addp    d26, v26.2d
    fmov    x10, d26
    cbnz    x10, Lslow_quad
    stp     q22, q8, [x2], #32
    sub     x3, x3, #4
    b       Lquad

Lslow_quad:
    sub     x0, x0, #32
    sub     x1, x1, #32
    mov     x7, #4
    adr     x16, Lquad
    b       Lscalar

// The last two or three elements: one vector, then the scalar routine.
Lpair:
    movz    x10, #0x8000, lsl #48
    dup     v8.2d, x10                  // sign bit
    fmov    v9.2d, #1.0                 // 1.0
    movz    x10, #0x2000, lsl #48
    dup     v10.2d, x10                 // 2^-511
    movz    x10, #0x7ff0, lsl #48
    dup     v11.2d, x10                 // infinity
    mov     x10, #30
    dup     v12.2d, x10                 // 30
    ldp     q13, q14, [x9]              // {pi hi, lo}, {pi/2 hi, lo}
    ldr     q15, [x9, #32]              // {pi/4 hi, lo}
    ldp     q18, q19, [x9, #48]         // {atan(1/2) hi, lo}, {atan(1/4) hi, lo}
    ldp     q20, q21, [x9, #80]         // {atan(1/8) hi, lo}, {0.5, 0.25}
    ldp     q22, q23, [x9, #112]        // {0.125, C1 hi}, {C2, C1 lo}

Lloop:
    cmp     x3, #2
    b.lo    Lvec_done
    ldr     q0, [x0], #16               // y
    ldr     q1, [x1], #16               // x
    and     v2.16b, v0.16b, v8.16b      // y's sign
    cmlt    v3.2d, v1.2d, #0            // x negative
    fabs    v0.2d, v0.2d                // |y|
    fabs    v1.2d, v1.2d                // |x|
    // hi, lo = x negative ? pi : 0
    and     v4.16b, v3.16b, v9.16b
    fmul    v16.2d, v4.2d, v13.d[0]
    fmul    v17.2d, v4.2d, v13.d[1]
    // s = x negative ? -1 : 1
    and     v3.16b, v3.16b, v8.16b
    orr     v3.16b, v3.16b, v9.16b
    cmhi    v4.2d, v0.2d, v1.2d         // |y| > |x|: swap
    cmeq    v5.2d, v0.2d, v1.2d         // |y| == |x|: tie
    fmax    v6.2d, v1.2d, v0.2d         // u
    fmin    v7.2d, v1.2d, v0.2d         // v
    // swap: hi, lo += s * pi/2; s = -s
    and     v24.16b, v3.16b, v4.16b
    fmla    v16.2d, v24.2d, v14.d[0]
    fmla    v17.2d, v24.2d, v14.d[1]
    and     v24.16b, v4.16b, v8.16b
    eor     v3.16b, v3.16b, v24.16b
    // tie other than zero: hi, lo += s * pi/4
    cmeq    v24.2d, v0.2d, #0
    bic     v25.16b, v5.16b, v24.16b
    and     v25.16b, v3.16b, v25.16b
    fmla    v16.2d, v25.2d, v15.d[0]
    fmla    v17.2d, v25.2d, v15.d[1]
    // u outside [2^-511, 2^512) and no tie, or a NaN: slow
    sub     v24.2d, v6.2d, v10.2d
    cmhs    v24.2d, v24.2d, v9.2d
    cmhi    v25.2d, v0.2d, v11.2d
    orr     v26.16b, v24.16b, v5.16b
    bic     v24.16b, v24.16b, v5.16b
    orr     v27.16b, v24.16b, v25.16b
    // u = 1, v = 0 where out of range or a tie
    bit     v6.16b, v9.16b, v26.16b
    bic     v7.16b, v7.16b, v26.16b

    // rotation by atan(1/2) where v >= u/2
    fmul    v0.2d, v6.2d, v21.d[0]
    fcmge   v0.2d, v7.2d, v0.2d
    and     v1.16b, v6.16b, v0.16b
    and     v4.16b, v7.16b, v0.16b
    and     v5.16b, v3.16b, v0.16b
    mov     v0.16b, v6.16b
    fmla    v0.2d, v4.2d, v21.d[0]
    fsub    v28.2d, v6.2d, v0.2d
    fmla    v28.2d, v4.2d, v21.d[0]
    fmls    v7.2d, v1.2d, v21.d[0]
    fmla    v16.2d, v5.2d, v18.d[0]
    fmla    v17.2d, v5.2d, v18.d[1]
    // by atan(1/4) where v >= u/4
    fmul    v1.2d, v0.2d, v21.d[1]
    fcmge   v1.2d, v7.2d, v1.2d
    and     v4.16b, v0.16b, v1.16b
    and     v5.16b, v7.16b, v1.16b
    and     v1.16b, v3.16b, v1.16b
    mov     v6.16b, v0.16b
    fmla    v6.2d, v5.2d, v21.d[1]
    fsub    v29.2d, v0.2d, v6.2d
    fmla    v29.2d, v5.2d, v21.d[1]
    fmls    v7.2d, v4.2d, v21.d[1]
    fadd    v28.2d, v28.2d, v29.2d
    fmla    v16.2d, v1.2d, v19.d[0]
    fmla    v17.2d, v1.2d, v19.d[1]
    // by atan(1/8) where v >= u/8
    fmul    v1.2d, v6.2d, v22.d[0]
    fcmge   v1.2d, v7.2d, v1.2d
    and     v4.16b, v6.16b, v1.16b
    and     v5.16b, v7.16b, v1.16b
    and     v1.16b, v3.16b, v1.16b
    mov     v0.16b, v6.16b
    fmla    v0.2d, v5.2d, v22.d[0]
    fsub    v29.2d, v6.2d, v0.2d
    fmla    v29.2d, v5.2d, v22.d[0]
    fmls    v7.2d, v4.2d, v22.d[0]
    fadd    v28.2d, v28.2d, v29.2d
    fmla    v16.2d, v1.2d, v20.d[0]
    fmla    v17.2d, v1.2d, v20.d[1]

    // exponent difference over 30: not the series; slow unless v is 0
    ushr    v1.2d, v0.2d, #52
    ushr    v4.2d, v7.2d, #52
    sub     v1.2d, v1.2d, v4.2d
    cmhi    v1.2d, v1.2d, v12.2d
    cmeq    v4.2d, v7.2d, #0
    bic     v4.16b, v1.16b, v4.16b
    orr     v27.16b, v27.16b, v4.16b

    // the series, on v where it applies and 0 elsewhere
    bic     v5.16b, v7.16b, v1.16b
    fmul    v5.2d, v3.2d, v5.2d         // sv = s * v
    fdiv    v24.2d, v5.2d, v0.2d        // t = sv / u
    fmul    v25.2d, v24.2d, v24.2d      // t2
    fmls    v5.2d, v24.2d, v0.2d        // r = sv - t*u
    fmls    v5.2d, v28.2d, v24.2d       // r -= ul*t
    fdiv    v5.2d, v5.2d, v0.2d         // tl = r / u
    fmul    v26.2d, v25.2d, v22.d[1]    // c = t2 * C1 hi
    fadd    v29.2d, v26.2d, v9.2d       // p = c + 1
    fsub    v30.2d, v9.2d, v29.2d       // 1 - p
    fadd    v26.2d, v26.2d, v30.2d      // c += 1 - p
    ldr     q30, [x9, #208]
    fadd    v26.2d, v26.2d, v30.2d      // c += C1 lo
    fmul    v30.2d, v24.2d, v29.2d      // tp = t*p
    fneg    v31.2d, v30.2d
    fmla    v31.2d, v24.2d, v29.2d      // t*p - tp
    fmla    v31.2d, v24.2d, v26.2d      // + t*c
    fmla    v31.2d, v5.2d, v29.2d       // + tl*p
    fmul    v24.2d, v24.2d, v23.d[0]    // k = t * C2
    ldp     q4, q6, [x9, #144]
    fadd    v4.2d, v25.2d, v4.2d        // t2 + Q0
    fadd    v6.2d, v25.2d, v6.2d        // t2 + Q1
    ldp     q5, q26, [x9, #176]
    fmla    v5.2d, v4.2d, v25.2d        // R0 + (t2 + Q0)*t2
    fmla    v26.2d, v6.2d, v25.2d       // R1 + (t2 + Q1)*t2
    fmul    v5.2d, v5.2d, v25.2d
    fmul    v26.2d, v26.2d, v25.2d
    fmul    v24.2d, v24.2d, v26.2d
    fmul    v24.2d, v24.2d, v5.2d
    fadd    v4.2d, v16.2d, v30.2d       // S = hi + tp
    fsub    v6.2d, v16.2d, v4.2d
    fadd    v6.2d, v30.2d, v6.2d        // tp - (S - hi)
    fadd    v24.2d, v17.2d, v24.2d      // lo + k
    fadd    v31.2d, v24.2d, v31.2d
    fadd    v6.2d, v6.2d, v31.2d
    fadd    v4.2d, v4.2d, v6.2d         // S + ...
    // elsewhere lo + hi
    fadd    v17.2d, v17.2d, v16.2d
    bit     v4.16b, v17.16b, v1.16b
    eor     v4.16b, v4.16b, v2.16b      // y's sign
    addp    d27, v27.2d
    fmov    x10, d27
    cbnz    x10, Lslow_pair
    str     q4, [x2], #16
    sub     x3, x3, #2
    b       Lloop

Lslow_pair:
    sub     x0, x0, #16
    sub     x1, x1, #16
    mov     x7, #2
    adr     x16, Lloop
    b       Lscalar

Lvec_done:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
Lall_scalar:
    mov     x7, x3
    adr     x16, Ldone
    b       Lscalar
Ldone:
    ret

// The scalar routine: x7 elements, then br x16. It advances x0, x1, x2 and
// counts down x3 with them. The library's atan2, instruction for instruction,
// with its constants read from Lconst through x9. It uses v0 to v7, v16, v17,
// x10 and x11.
Lscalar:
    cbz     x7, Lscalar_out
    ldr     d0, [x0], #8                // y
    ldr     d1, [x1], #8                // x
    sub     x7, x7, #1
    sub     x3, x3, #1
    fcmp    d1, d0
    b.vs    Ls_nan
    fmov    x10, d0
    fabs    d4, d0
    cmn     x10, #1
    fmov    d2, #-1.0
    fmov    d3, #1.0
    fcsel   d3, d3, d2, gt
    movz    x10, #0x8000, lsl #48
    fmov    d2, x10
    movi    d5, #0
    fcsel   d2, d5, d2, gt
    fcsel   d5, d0, d4, gt
    fmov    x10, d1
    tbnz    x10, #63, Ls_xneg
    fmov    d0, d2
    b       Ls_cmp
Ls_xneg:
    ldr     d0, [x9]
    fmadd   d0, d3, d0, d2
    ldr     d4, [x9, #8]
    fmadd   d2, d3, d4, d2
    fneg    d3, d3
    fabs    d1, d1
Ls_cmp:
    fcmp    d1, d5
    b.ne    Ls_ne
    fcmp    d5, #0.0
    b.eq    Ls_sum
    ldr     d1, [x9, #32]
    fmadd   d0, d3, d1, d0
    ldr     d1, [x9, #40]
    fmadd   d2, d3, d1, d2
Ls_sum:
    fadd    d0, d2, d0
    b       Ls_store
Ls_ne:
    b.pl    Ls_xbig
    ldr     d4, [x9, #16]
    fmadd   d0, d3, d4, d0
    ldr     d4, [x9, #24]
    fmadd   d2, d3, d4, d2
    fneg    d3, d3
    fmov    d4, d5
    b       Ls_order
Ls_xbig:
    fmov    d4, d1
    fmov    d1, d5
Ls_order:
    fmov    x10, d4
    ubfx    x10, x10, #52, #11
    sub     w11, w10, #0x5ff
    cmn     w11, #0x400
    b.hi    Ls_reduce
    cmp     w10, #0x1ff
    b.hi    Ls_huge
    movz    x10, #0x4ff0, lsl #48
    b       Ls_scale
Ls_huge:
    fmov    x10, d1
    movi    d5, #0
    ubfx    x10, x10, #52, #11
    cmp     x10, #0x5fb
    b.lo    Ls_main
    movz    x10, #0x2ff0, lsl #48
Ls_scale:
    fmov    d5, x10
    fmul    d4, d4, d5
    fmul    d1, d1, d5
Ls_reduce:
    fmov    d6, #0.5
    fmul    d7, d4, d6
    movi    d5, #0
    fcmp    d1, d7
    b.lt    Ls_r2
    fmadd   d7, d1, d6, d4
    fsub    d5, d4, d7
    fmadd   d5, d1, d6, d5
    fmov    d6, #-0.5
    fmadd   d1, d4, d6, d1
    movi    d4, #0
    fadd    d5, d5, d4
    ldr     d4, [x9, #48]
    fmadd   d0, d3, d4, d0
    ldr     d4, [x9, #56]
    fmadd   d2, d3, d4, d2
    fmov    d4, d7
Ls_r2:
    fmov    d6, #0.25
    fmul    d7, d4, d6
    fcmp    d1, d7
    b.lt    Ls_r3
    fmov    d7, #-0.25
    fmadd   d16, d1, d6, d4
    fsub    d17, d4, d16
    fmadd   d6, d1, d6, d17
    fmadd   d1, d4, d7, d1
    fadd    d5, d5, d6
    ldr     d4, [x9, #64]
    fmadd   d0, d3, d4, d0
    ldr     d4, [x9, #72]
    fmadd   d2, d3, d4, d2
    fmov    d4, d16
Ls_r3:
    fmov    d6, #0.125
    fmul    d7, d4, d6
    fcmp    d1, d7
    b.lt    Ls_main
    fmov    d7, #-0.125
    fmadd   d16, d1, d6, d4
    fsub    d17, d4, d16
    fmadd   d6, d1, d6, d17
    fmadd   d1, d4, d7, d1
    fadd    d5, d5, d6
    ldr     d4, [x9, #80]
    fmadd   d0, d3, d4, d0
    ldr     d4, [x9, #88]
    fmadd   d2, d3, d4, d2
    fmov    d4, d16
Ls_main:
    fmov    x10, d4
    ubfx    x10, x10, #52, #11
    fmov    x11, d1
    ubfx    x11, x11, #52, #11
    sub     w10, w10, w11
    cmp     w10, #0x1e
    b.hi    Ls_far
    fmul    d1, d3, d1
    fdiv    d3, d1, d4
    fmul    d6, d3, d3
    fmsub   d1, d3, d4, d1
    fmsub   d1, d5, d3, d1
    fdiv    d1, d1, d4
    ldr     d4, [x9, #120]
    fmul    d4, d6, d4
    fmov    d5, #1.0
    fadd    d7, d4, d5
    fsub    d5, d5, d7
    fadd    d4, d4, d5
    ldr     d5, [x9, #136]
    fadd    d4, d4, d5
    fmul    d5, d3, d7
    fnmsub  d16, d3, d7, d5
    fmadd   d4, d3, d4, d16
    fmadd   d1, d1, d7, d4
    ldr     d4, [x9, #128]
    fmul    d3, d3, d4
    dup     v4.2d, v6.d[0]
    ldr     q7, [x9, #224]
    fadd    v4.2d, v4.2d, v7.2d
    ldr     q7, [x9, #240]
    fmla    v7.2d, v4.2d, v6.d[0]
    fmul    v4.2d, v7.2d, v6.d[0]
    fmul    d3, d3, v4.d[1]
    fmul    d3, d3, d4
    fadd    d4, d0, d5
    fsub    d0, d0, d4
    fadd    d0, d5, d0
    fadd    d2, d2, d3
    fadd    d1, d2, d1
    fadd    d0, d0, d1
    fadd    d0, d4, d0
    b       Ls_store
Ls_far:
    cmp     w10, #0x3d
    b.lo    Ls_tiny
    fcmp    d0, #0.0
    b.ne    Ls_sum
Ls_tiny:
    fmul    d1, d3, d1
    fdiv    d1, d1, d4
    movz    x10, #0x47f0, lsl #48
    fmov    d3, x10
    fmul    d1, d1, d3
    movz    x10, #0xbbf0, lsl #48
    fmov    d3, x10
    fmadd   d3, d1, d3, d1
    movz    x10, #0x37f0, lsl #48
    fmov    d4, x10
    fmadd   d3, d3, d4, d2
    fcmp    d1, #0.0
    fcsel   d2, d3, d2, ne
    b       Ls_sum
Ls_nan:
    fadd    d0, d0, d1
Ls_store:
    str     d0, [x2], #8
    b       Lscalar
Lscalar_out:
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x400921fb54440000, 0x3d968c234c4c6629    //   0: pi, hi and lo
    .quad   0x3ff921fb54440000, 0x3d868c234c4c6629    //  16: pi/2
    .quad   0x3fe921fb54440000, 0x3d768c234c4c6629    //  32: pi/4
    .quad   0x3fddac6705600000, 0x3d9bb4f68adfc88c    //  48: atan(1/2)
    .quad   0x3fcf5b75f92c0000, 0x3d701bac55b71e7c    //  64: atan(1/4)
    .quad   0x3fbfd5ba9aac0000, 0x3d47b6e32c89798a    //  80: atan(1/8)
    .quad   0x3fe0000000000000, 0x3fd0000000000000    //  96: 0.5, 0.25
    .quad   0x3fc0000000000000, 0xbfd555555555548f    // 112: 0.125, C1 hi
    .quad   0x3fb2c93f48b79173, 0xbc4027f9f7e28f03    // 128: C2, C1 lo
    .quad   0xc000bd56e27c9fd4, 0xc000bd56e27c9fd4    // 144: Q0, Q0
    .quad   0x3feb594d97787601, 0x3feb594d97787601    // 160: Q1, Q1
    .quad   0x3ffaf261ae1512b6, 0x3ffaf261ae1512b6    // 176: R0, R0
    .quad   0x3ff9e459e5bf3b17, 0x3ff9e459e5bf3b17    // 192: R1, R1
    .quad   0xbc4027f9f7e28f03, 0xbc4027f9f7e28f03    // 208: C1 lo, C1 lo
    .quad   0xc000bd56e27c9fd4, 0x3feb594d97787601    // 224: Q0, Q1
    .quad   0x3ffaf261ae1512b6, 0x3ff9e459e5bf3b17    // 240: R0, R1
    // The four-element loop's, each in both lanes.
    .quad   0x2000000000000000, 0x2000000000000000    // 256: 2^-511, as bits
    .quad   30, 30                                    // 272: 30
    .quad   0x0010000000000000, 0x0010000000000000    // 288: 2^52, one off an exponent
    .quad   0x0020000000000000, 0x0020000000000000    // 304: two off
    .quad   0x0030000000000000, 0x0030000000000000    // 320: three off
    .quad   0x400921fb54440000, 0x400921fb54440000    // 336: pi hi
    .quad   0x3d968c234c4c6629, 0x3d968c234c4c6629    // 352: pi lo
