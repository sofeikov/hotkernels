// void expit_inexact_f64(const double *x, double *out, size_t n);
//
// x0 = x, x1 = out, x2 = n. out[i] = 1 / (1 + exp(-x[i])) within 3 ULP of scipy.special.expit.
//
// Clean-room IEEE-754 double-precision logistic sigmoid with no lookup table and
// no dependency on any C library or scipy.
//   Fast path (|x| <= 708.0):
//     z = -x
//     k_magic = fma(z, INV_LN2, MAGIC_BIAS)   (MAGIC_BIAS = 1.5*2^52 + 1023)
//     k = k_magic - MAGIC_BIAS
//     scale = bits(k_magic) << 52             (exact 2^k, always normal)
//     r = (z - k*LN2_HI) - k*LN2_LO           (|r| <= ln(2)/2)
//     exp(r) = FastTwoSum(1.0, r) + r^2 * (P_even(r^2) + r * P_odd(r^2))  (deg 12)
//     out = 1.0 / (1.0 + exp(r) * scale)
//   Slow path (|x| > 708.0 or NaN, caught via unsigned integer compare):
//     NaN:                     bits | 0x0008000000000000 (integer quiet, zero flags)
//     x > 708.0 (incl +inf):   1.0
//     x <= -709.78271289338409 (incl -inf): +0.0 (matches SciPy's flush boundary)
//     (-709.78271289338409, -708.0): exp(x) with split-exponent scaling 2^k1 * 2^k2
//
// Main loop processes 4 elements (two independent 2-lane NEON vectors) per
// iteration, loading both vectors before storing so out may alias x safely.

.text
.globl _expit_inexact_f64
.p2align 2
_expit_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // FAST_MAX   = 708.0
    ldr     q10, [x9, #32]              // INV_LN2
    ldr     q11, [x9, #48]              // MAGIC_BIAS = 1.5*2^52 + 1023
    ldr     q12, [x9, #64]              // LN2_HI
    ldr     q13, [x9, #80]              // LN2_LO
    fmov    v14.2d, #1.0                // 1.0
    ldr     q15, [x9, #96]              // c2 = 0.5

// ---------------------------------------------------------------------------
// Main loop: 4 elements (vectors A and B) per iteration.
// ---------------------------------------------------------------------------
.p2align 4
Lquad:
    cmp     x2, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB

    // Integer domain check: |x| > 708.0 (catches inf and NaN before any FP op).
    and     v2.16b, v0.16b, v8.16b
    and     v3.16b, v1.16b, v8.16b
    cmhi    v4.2d, v2.2d, v9.2d
    cmhi    v5.2d, v3.2d, v9.2d
    orr     v4.16b, v4.16b, v5.16b
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Lquad_slow

    fneg    v0.2d, v0.2d                // zA = -xA
    fneg    v1.2d, v1.2d                // zB = -xB

    // k_magic = fma(z, INV_LN2, MAGIC_BIAS); k = k_magic - MAGIC_BIAS; scale = 2^k.
    mov     v2.16b, v11.16b
    mov     v3.16b, v11.16b
    fmla    v2.2d, v0.2d, v10.2d
    fmla    v3.2d, v1.2d, v10.2d

    fsub    v4.2d, v2.2d, v11.2d        // kA
    fsub    v5.2d, v3.2d, v11.2d        // kB
    shl     v2.2d, v2.2d, #52           // scaleA
    shl     v3.2d, v3.2d, #52           // scaleB

    // r = (z - k*LN2_HI) - k*LN2_LO.
    fmls    v0.2d, v4.2d, v12.2d
    fmls    v1.2d, v5.2d, v12.2d
    fmls    v0.2d, v4.2d, v13.2d        // rA
    fmls    v1.2d, v5.2d, v13.2d        // rB

    fmul    v4.2d, v0.2d, v0.2d         // r2A
    fmul    v5.2d, v1.2d, v1.2d         // r2B

    // 2-way Horner: even (c2,c4,c6,c8,c10,c12) and odd (c3,c5,c7,c9,c11).
    ldr     q16, [x9, #256]             // c12
    ldr     q18, [x9, #224]             // c10
    ldr     q17, [x9, #240]             // c11
    mov     v20.16b, v18.16b
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v20.2d, v16.2d, v5.2d

    ldr     q16, [x9, #192]             // c8
    ldr     q19, [x9, #208]             // c9
    mov     v22.16b, v16.16b
    mov     v21.16b, v19.16b
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v22.2d, v20.2d, v5.2d
    fmla    v19.2d, v17.2d, v4.2d
    fmla    v21.2d, v17.2d, v5.2d

    ldr     q18, [x9, #160]             // c6
    ldr     q17, [x9, #176]             // c7
    mov     v20.16b, v18.16b
    mov     v23.16b, v17.16b
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    fmla    v17.2d, v19.2d, v4.2d
    fmla    v23.2d, v21.2d, v5.2d

    ldr     q16, [x9, #128]             // c4
    ldr     q19, [x9, #144]             // c5
    mov     v22.16b, v16.16b
    mov     v21.16b, v19.16b
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v22.2d, v20.2d, v5.2d
    fmla    v19.2d, v17.2d, v4.2d
    fmla    v21.2d, v23.2d, v5.2d

    ldr     q17, [x9, #112]             // c3
    mov     v18.16b, v15.16b            // c2 = 0.5
    mov     v20.16b, v15.16b
    mov     v23.16b, v17.16b
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v20.2d, v22.2d, v5.2d
    fmla    v17.2d, v19.2d, v4.2d
    fmla    v23.2d, v21.2d, v5.2d

    fmla    v18.2d, v17.2d, v0.2d       // pA
    fmla    v20.2d, v23.2d, v1.2d       // pB

    // FastTwoSum(1.0, r) + r2*p, scale, then 1.0 / (1.0 + e).
    fadd    v16.2d, v14.2d, v0.2d
    fadd    v17.2d, v14.2d, v1.2d
    fsub    v19.2d, v14.2d, v16.2d
    fsub    v21.2d, v14.2d, v17.2d
    fadd    v0.2d, v19.2d, v0.2d
    fadd    v1.2d, v21.2d, v1.2d
    fmla    v0.2d, v4.2d, v18.2d
    fmla    v1.2d, v5.2d, v20.2d
    fadd    v0.2d, v16.2d, v0.2d        // exp(rA)
    fadd    v1.2d, v17.2d, v1.2d        // exp(rB)
    fmul    v0.2d, v0.2d, v2.2d         // exp(-xA)
    fmul    v1.2d, v1.2d, v3.2d         // exp(-xB)
    fadd    v0.2d, v0.2d, v14.2d        // 1 + exp(-xA)
    fadd    v1.2d, v1.2d, v14.2d        // 1 + exp(-xB)
    fdiv    v0.2d, v14.2d, v0.2d
    fdiv    v1.2d, v14.2d, v1.2d

    stp     q0, q1, [x1]
    add     x0, x0, #32
    add     x1, x1, #32
    sub     x2, x2, #4
    b       Lquad

Lquad_slow:
    mov     x11, #4
Lquad_slow_loop:
    ldr     d0, [x0], #8
    adr     x16, Lquad_slow_ret
    b       Lscalar
Lquad_slow_ret:
    str     d0, [x1], #8
    subs    x11, x11, #1
    b.ne    Lquad_slow_loop
    sub     x2, x2, #4
    b       Lquad

// ---------------------------------------------------------------------------
// Pair tail: 2 elements.
// ---------------------------------------------------------------------------
Lpair:
    cmp     x2, #2
    b.lo    Ltail_setup

    ldr     q0, [x0]
    and     v2.16b, v0.16b, v8.16b
    cmhi    v4.2d, v2.2d, v9.2d
    umaxp   v4.4s, v4.4s, v4.4s
    fmov    x10, d4
    cbnz    x10, Ltail_setup

    fneg    v0.2d, v0.2d
    mov     v2.16b, v11.16b
    fmla    v2.2d, v0.2d, v10.2d
    fsub    v4.2d, v2.2d, v11.2d
    shl     v2.2d, v2.2d, #52

    fmls    v0.2d, v4.2d, v12.2d
    fmls    v0.2d, v4.2d, v13.2d
    fmul    v4.2d, v0.2d, v0.2d

    ldr     q16, [x9, #256]             // c12
    ldr     q18, [x9, #224]             // c10
    ldr     q17, [x9, #240]             // c11
    fmla    v18.2d, v16.2d, v4.2d

    ldr     q16, [x9, #192]             // c8
    ldr     q19, [x9, #208]             // c9
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v19.2d, v17.2d, v4.2d

    ldr     q18, [x9, #160]             // c6
    ldr     q17, [x9, #176]             // c7
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v17.2d, v19.2d, v4.2d

    ldr     q16, [x9, #128]             // c4
    ldr     q19, [x9, #144]             // c5
    fmla    v16.2d, v18.2d, v4.2d
    fmla    v19.2d, v17.2d, v4.2d

    mov     v18.16b, v15.16b            // c2 = 0.5
    ldr     q17, [x9, #112]             // c3
    fmla    v18.2d, v16.2d, v4.2d
    fmla    v17.2d, v19.2d, v4.2d

    fmla    v18.2d, v17.2d, v0.2d
    fadd    v16.2d, v14.2d, v0.2d
    fsub    v19.2d, v14.2d, v16.2d
    fadd    v0.2d, v19.2d, v0.2d
    fmla    v0.2d, v4.2d, v18.2d
    fadd    v0.2d, v16.2d, v0.2d
    fmul    v0.2d, v0.2d, v2.2d
    fadd    v0.2d, v0.2d, v14.2d
    fdiv    v0.2d, v14.2d, v0.2d

    str     q0, [x1]
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x2, x2, #2

// ---------------------------------------------------------------------------
// Scalar tail: 0..3 elements remaining.
// ---------------------------------------------------------------------------
Ltail_setup:
    cbz     x2, Ldone
Ltail_loop:
    ldr     d0, [x0], #8
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     d0, [x1], #8
    subs    x2, x2, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// ---------------------------------------------------------------------------
// Scalar fallback: d0 = x -> d0 = expit(x), returns via x16.
// Preserves x0..x2, x9, x11, d8..d15.
// ---------------------------------------------------------------------------
Lscalar:
    fmov    x12, d0
    and     x13, x12, #0x7fffffffffffffff
    movz    x14, #0x7ff0, lsl #48
    cmp     x13, x14
    b.hi    Lsc_nan
    b.eq    Lsc_inf

    // |x| <= 708.0: fast scalar 1 / (1 + exp(-x)).
    ldr     x14, [x9, #16]              // FAST_MAX bits = 708.0
    cmp     x13, x14
    b.ls    Lsc_fast

    // x > 708.0 -> 1.0.
    tbz     x12, #63, Lsc_one

    // x <= -709.78271289338409 (|x| >= 0x40862e42fefa39f0) -> +0.0.
    ldr     x14, [x9, #272]             // FLUSH_ABS
    cmp     x13, x14
    b.hs    Lsc_zero

    // -709.78271289338397 <= x < -708.0: expit(x) == exp(x) via split exponent 2^k1 * 2^k2.
    fmul    d1, d0, d10                 // x * INV_LN2
    frintn  d1, d1                      // k (double)
    fcvtzs  x12, d1                     // k (int64)

    fmsub   d0, d1, d12, d0             // x - k*LN2_HI
    fmsub   d0, d1, d13, d0             // r
    fmul    d2, d0, d0                  // r2

    ldr     d3, [x9, #256]              // c12
    ldr     d4, [x9, #240]              // c11
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #224]              // c10
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #208]              // c9
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #192]              // c8
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #176]              // c7
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #160]              // c6
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #144]              // c5
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #128]              // c4
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #112]              // c3
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d15             // c2 = 0.5

    fadd    d4, d14, d0                 // s_hi = 1.0 + r
    fsub    d5, d14, d4                 // 1.0 - s_hi
    fadd    d0, d5, d0                  // s_lo
    fmadd   d0, d2, d3, d0
    fadd    d0, d4, d0                  // exp(r)

    // Split k = k1 + k2 so both 2^k1 and 2^k2 are normal doubles.
    asr     x13, x12, #1
    sub     x14, x12, x13
    add     x13, x13, #1023
    add     x14, x14, #1023
    lsl     x13, x13, #52
    lsl     x14, x14, #52
    fmov    d1, x13
    fmov    d2, x14
    fmul    d0, d0, d1
    fmul    d0, d0, d2
    br      x16

Lsc_fast:
    fneg    d0, d0
    fmadd   d1, d0, d10, d11            // k_magic
    fsub    d2, d1, d11                 // k
    fmov    x12, d1
    lsl     x12, x12, #52
    fmov    d1, x12                     // scale = 2^k
    fmsub   d0, d2, d12, d0
    fmsub   d0, d2, d13, d0             // r
    fmul    d2, d0, d0                  // r2

    ldr     d3, [x9, #256]              // c12
    ldr     d4, [x9, #240]              // c11
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #224]              // c10
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #208]              // c9
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #192]              // c8
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #176]              // c7
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #160]              // c6
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #144]              // c5
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #128]              // c4
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #112]              // c3
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d15             // c2 = 0.5

    fadd    d4, d14, d0
    fsub    d5, d14, d4
    fadd    d0, d5, d0
    fmadd   d0, d2, d3, d0
    fadd    d0, d4, d0                  // exp(r)
    fmul    d0, d0, d1                  // exp(-x)
    fadd    d0, d0, d14                 // 1 + exp(-x)
    fdiv    d0, d14, d0
    br      x16

Lsc_inf:
    tbnz    x12, #63, Lsc_zero
Lsc_one:
    fmov    d0, #1.0
    br      x16
Lsc_zero:
    movi    d0, #0
    br      x16
Lsc_nan:
    orr     x12, x12, #0x0008000000000000
    fmov    d0, x12
    br      x16

// ---------------------------------------------------------------------------
// Read-only constants (16-byte aligned pairs for NEON ldr q).
// ---------------------------------------------------------------------------
.section __TEXT,__const
.p2align 4
Lconst:
    .quad   0x7fffffffffffffff, 0x7fffffffffffffff  //   0: ABS_MASK
    .quad   0x4086200000000000, 0x4086200000000000  //  16: FAST_MAX = 708.0
    .quad   0x3ff71547652b82fe, 0x3ff71547652b82fe  //  32: INV_LN2
    .quad   0x43380000000003ff, 0x43380000000003ff  //  48: MAGIC_BIAS = 1.5*2^52 + 1023
    .quad   0x3fe62e42fefa3000, 0x3fe62e42fefa3000  //  64: LN2_HI
    .quad   0x3d53de6af278ece6, 0x3d53de6af278ece6  //  80: LN2_LO
    .quad   0x3fe0000000000000, 0x3fe0000000000000  //  96: c2 = 0.5 (exact)
    .quad   0x3fc555555555555d, 0x3fc555555555555d  // 112: c3
    .quad   0x3fa555555555555a, 0x3fa555555555555a  // 128: c4
    .quad   0x3f81111111110326, 0x3f81111111110326  // 144: c5
    .quad   0x3f56c16c16c09b31, 0x3f56c16c16c09b31  // 160: c6
    .quad   0x3f2a01a01ac341d6, 0x3f2a01a01ac341d6  // 176: c7
    .quad   0x3efa01a022d9af27, 0x3efa01a022d9af27  // 192: c8
    .quad   0x3ec71ddfd4e9603d, 0x3ec71ddfd4e9603d  // 208: c9
    .quad   0x3e927e30d8f13aa1, 0x3e927e30d8f13aa1  // 224: c10
    .quad   0x3e5af5ec83abb276, 0x3e5af5ec83abb276  // 240: c11
    .quad   0x3e2235e8a2aac2ab, 0x3e2235e8a2aac2ab  // 256: c12
    .quad   0x40862e42fefa39f0                      // 272: FLUSH_ABS = 709.78271289338409
