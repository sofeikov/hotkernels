// void hypot_inexact_f64(const double *x, const double *y, double *out, size_t n);
//
// x0 = x, x1 = y, x2 = out, x3 = n. out[i] = hypot(x[i], y[i]) within 1 ULP.
//
// Clean-room IEEE-754 double-precision hypot with zero division on the fast
// path: compensated TwoProd + FastTwoSum gives s + s_lo to <= 0.5 ulp of
// u^2 + v^2, so sqrt(s + s_lo) is guaranteed <= 1.0 ULP everywhere.
// Integer masking zeroes v when exp(u) - exp(v) >= 30 to avoid spurious
// FE_UNDERFLOW. Out may alias x or y exactly.

.text
.globl _hypot_inexact_f64
.p2align 2
_hypot_inexact_f64:
    adrp    x9, Lconst@PAGE
    add     x9, x9, Lconst@PAGEOFF

    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    ldr     q8,  [x9, #0]               // ABS_MASK   = 0x7fffffffffffffff
    ldr     q9,  [x9, #16]              // LO_B       = 2^-450
    ldr     q10, [x9, #32]              // HI_B_M1    = 2^450 - 1
    ldr     q11, [x9, #48]              // MAX_DIFF   = 30 << 52
    movi    v12.2d, #0                  // 0

.p2align 4
Lquad:
    cmp     x3, #4
    b.lo    Lpair

    ldp     q0, q1, [x0]                // xA, xB
    ldp     q2, q3, [x1]                // yA, yB

    // ax, ay
    and     v0.16b, v0.16b, v8.16b
    and     v1.16b, v1.16b, v8.16b
    and     v2.16b, v2.16b, v8.16b
    and     v3.16b, v3.16b, v8.16b

    // swap so u = max(ax, ay), v = min(ax, ay)
    cmhi    v4.2d, v2.2d, v0.2d
    cmhi    v5.2d, v3.2d, v1.2d
    mov     v6.16b, v4.16b
    mov     v7.16b, v5.16b
    bsl     v6.16b, v2.16b, v0.16b      // uA
    bsl     v7.16b, v3.16b, v1.16b      // uB
    bsl     v4.16b, v0.16b, v2.16b      // vA
    bsl     v5.16b, v1.16b, v3.16b      // vB

    // Domain check: (u != 0 && u < LO_B) || u > HI_B_M1
    cmhi    v0.2d, v6.2d, v12.2d        // uA != 0
    cmhi    v1.2d, v7.2d, v12.2d        // uB != 0
    cmhi    v2.2d, v9.2d, v6.2d         // LO_B > uA
    cmhi    v3.2d, v9.2d, v7.2d         // LO_B > uB
    and     v0.16b, v0.16b, v2.16b
    and     v1.16b, v1.16b, v3.16b
    cmhi    v2.2d, v6.2d, v10.2d        // uA >= HI_B (incl inf, NaN)
    cmhi    v3.2d, v7.2d, v10.2d        // uB >= HI_B
    orr     v0.16b, v0.16b, v2.16b
    orr     v1.16b, v1.16b, v3.16b
    orr     v0.16b, v0.16b, v1.16b
    umaxp   v0.4s, v0.4s, v0.4s
    fmov    x10, d0
    cbnz    x10, Lquad_slow

    // Mask tiny v -> 0 when (u - v) >= 30 << 52 (avoids spurious underflow).
    sub     v0.2d, v6.2d, v4.2d
    sub     v1.2d, v7.2d, v5.2d
    cmhs    v0.2d, v0.2d, v11.2d
    cmhs    v1.2d, v1.2d, v11.2d
    bic     v4.16b, v4.16b, v0.16b      // vA
    bic     v5.16b, v5.16b, v1.16b      // vB

    // TwoProd(u, u) and TwoProd(v, v)
    fmul    v0.2d, v6.2d, v6.2d         // u2A
    fmul    v1.2d, v7.2d, v7.2d         // u2B
    fneg    v2.2d, v0.2d
    fneg    v3.2d, v1.2d
    fmla    v2.2d, v6.2d, v6.2d         // u2_loA
    fmla    v3.2d, v7.2d, v7.2d         // u2_loB

    fmul    v13.2d, v4.2d, v4.2d        // v2A
    fmul    v14.2d, v5.2d, v5.2d        // v2B
    fneg    v6.2d, v13.2d
    fneg    v7.2d, v14.2d
    fmla    v6.2d, v4.2d, v4.2d         // v2_loA
    fmla    v7.2d, v5.2d, v5.2d         // v2_loB

    // FastTwoSum(u2, v2) + (u2_lo + v2_lo)
    fadd    v4.2d, v0.2d, v13.2d        // sA
    fadd    v5.2d, v1.2d, v14.2d        // sB
    fsub    v0.2d, v0.2d, v4.2d         // u2A - sA
    fsub    v1.2d, v1.2d, v5.2d         // u2B - sB
    fadd    v0.2d, v0.2d, v13.2d        // (u2A - sA) + v2A
    fadd    v1.2d, v1.2d, v14.2d        // (u2B - sB) + v2B
    fadd    v2.2d, v2.2d, v6.2d         // u2_loA + v2_loA
    fadd    v3.2d, v3.2d, v7.2d         // u2_loB + v2_loB
    fadd    v0.2d, v0.2d, v2.2d         // s_loA
    fadd    v1.2d, v1.2d, v3.2d         // s_loB
    fadd    v4.2d, v4.2d, v0.2d         // sA + s_loA
    fadd    v5.2d, v5.2d, v1.2d         // sB + s_loB
    fsqrt   v0.2d, v4.2d
    fsqrt   v1.2d, v5.2d

    stp     q0, q1, [x2]
    add     x0, x0, #32
    add     x1, x1, #32
    add     x2, x2, #32
    sub     x3, x3, #4
    b       Lquad

Lquad_slow:
    mov     x11, #4
Lquad_slow_loop:
    ldr     d0, [x0], #8
    ldr     d1, [x1], #8
    adr     x16, Lquad_slow_ret
    b       Lscalar
Lquad_slow_ret:
    str     d0, [x2], #8
    subs    x11, x11, #1
    b.ne    Lquad_slow_loop
    sub     x3, x3, #4
    b       Lquad

Lpair:
    cmp     x3, #2
    b.lo    Ltail

    ldr     q0, [x0]
    ldr     q2, [x1]
    and     v0.16b, v0.16b, v8.16b
    and     v2.16b, v2.16b, v8.16b
    cmhi    v4.2d, v2.2d, v0.2d
    mov     v6.16b, v4.16b
    bsl     v6.16b, v2.16b, v0.16b
    bsl     v4.16b, v0.16b, v2.16b

    cmhi    v0.2d, v6.2d, v12.2d
    cmhi    v2.2d, v9.2d, v6.2d
    and     v0.16b, v0.16b, v2.16b
    cmhi    v2.2d, v6.2d, v10.2d
    orr     v0.16b, v0.16b, v2.16b
    umaxp   v0.4s, v0.4s, v0.4s
    fmov    x10, d0
    cbnz    x10, Ltail

    sub     v0.2d, v6.2d, v4.2d
    cmhs    v0.2d, v0.2d, v11.2d
    bic     v4.16b, v4.16b, v0.16b

    fmul    v0.2d, v6.2d, v6.2d
    fneg    v2.2d, v0.2d
    fmla    v2.2d, v6.2d, v6.2d
    fmul    v13.2d, v4.2d, v4.2d
    fneg    v6.2d, v13.2d
    fmla    v6.2d, v4.2d, v4.2d
    fadd    v4.2d, v0.2d, v13.2d
    fsub    v0.2d, v0.2d, v4.2d
    fadd    v0.2d, v0.2d, v13.2d
    fadd    v2.2d, v2.2d, v6.2d
    fadd    v0.2d, v0.2d, v2.2d
    fadd    v4.2d, v4.2d, v0.2d
    fsqrt   v0.2d, v4.2d

    str     q0, [x2], #16
    add     x0, x0, #16
    add     x1, x1, #16
    sub     x3, x3, #2

Ltail:
    cbz     x3, Ldone
Ltail_loop:
    ldr     d0, [x0], #8
    ldr     d1, [x1], #8
    adr     x16, Ltail_ret
    b       Lscalar
Ltail_ret:
    str     d0, [x2], #8
    subs    x3, x3, #1
    b.ne    Ltail_loop

Ldone:
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

// Scalar fallback: d0 = x, d1 = y, returns in d0, jumps to x16.
// Clobbers x10, x12, x13, x14, x15, d0-d7.
Lscalar:
    fmov    x10, d0
    fmov    x12, d1
    and     x13, x10, #0x7fffffffffffffff   // ax
    and     x14, x12, #0x7fffffffffffffff   // ay
    mov     x15, #0x7ff0000000000000

    // 1. Check sNaN FIRST (even if the other operand is inf -> qNaN + FE_INVALID).
    cmp     x13, x15
    b.ls    Ls_chk_y_snan
    tst     x13, #0x0008000000000000
    b.eq    Ls_nan
Ls_chk_y_snan:
    cmp     x14, x15
    b.ls    Ls_chk_inf
    tst     x14, #0x0008000000000000
    b.eq    Ls_nan

Ls_chk_inf:
    // 2. Check +-inf (returns +inf, no flags, even if the other is qNaN).
    cmp     x13, x15
    b.eq    Ls_inf
    cmp     x14, x15
    b.eq    Ls_inf

    // 3. Check qNaN (returns qNaN, no flags).
    cmp     x13, x15
    b.hi    Ls_nan
    cmp     x14, x15
    b.hi    Ls_nan

    // Order u >= v
    cmp     x13, x14
    csel    x10, x13, x14, hs               // u_bits
    csel    x12, x14, x13, hs               // v_bits

    // 4. v == 0 -> return u (preserves +0.0 and subnormal u without flags).
    cbz     x12, Ls_ret_u

    fmov    d0, x10                         // u
    fmov    d1, x12                         // v

    // Select scale factor based on u exponent.
    ldr     d6, [x9, #64]                   // 2^-600 (scale down)
    ldr     d7, [x9, #72]                   // 2^+600 (scale up)
    mov     x13, #0x5c10000000000000        // 2^450
    cmp     x10, x13
    b.hs    Ls_scale_dn
    mov     x13, #0x23d0000000000000        // 2^-450
    cmp     x10, x13
    b.lo    Ls_scale_up
    fmov    d6, #1.0
    b       Ls_compute

Ls_scale_dn:
    fmul    d0, d0, d6
    fmul    d1, d1, d6
    fmov    d6, d7                          // post-scale = 2^+600
    b       Ls_compute

Ls_scale_up:
    fmul    d0, d0, d7
    fmul    d1, d1, d7                      // post-scale = 2^-600

Ls_compute:
    // Mask tiny v -> 0 if exp(u) - exp(v) >= 30
    fmov    x10, d0
    fmov    x12, d1
    sub     x13, x10, x12
    mov     x14, #0x01e0000000000000
    cmp     x13, x14
    b.hs    Ls_ret_u_scaled

    fmul    d2, d0, d0                      // u2
    fneg    d3, d2
    fmadd   d3, d0, d0, d3                  // u2_lo
    fmul    d4, d1, d1                      // v2
    fneg    d5, d4
    fmadd   d5, d1, d1, d5                  // v2_lo
    fadd    d0, d2, d4                      // s
    fsub    d2, d2, d0                      // u2 - s
    fadd    d2, d2, d4                      // (u2 - s) + v2
    fadd    d3, d3, d5                      // u2_lo + v2_lo
    fadd    d2, d2, d3                      // s_lo
    fadd    d1, d0, d2                      // s + s_lo
    fsqrt   d1, d1                          // r
    fmsub   d0, d1, d1, d0                  // s - r*r
    fadd    d0, d0, d2                      // e = (s - r*r) + s_lo
    fadd    d2, d1, d1                      // 2*r
    fdiv    d0, d0, d2                      // e / (2*r)
    fadd    d0, d1, d0                      // r + e / (2*r)
    fmul    d0, d0, d6
    br      x16

Ls_ret_u_scaled:
    fmul    d0, d0, d6
    br      x16

Ls_ret_u:
    fmov    d0, x10
    br      x16

Ls_inf:
    fmov    d0, x15
    br      x16

Ls_nan:
    fadd    d0, d0, d1
    br      x16

.section __TEXT,__const
.p2align 4
Lconst:
    .quad 0x7fffffffffffffff, 0x7fffffffffffffff  // 0:   ABS_MASK
    .quad 0x23d0000000000000, 0x23d0000000000000  // 16:  LO_B = 2^-450
    .quad 0x5c0fffffffffffff, 0x5c0fffffffffffff  // 32:  HI_B_M1 = 2^450 - 1
    .quad 0x01e0000000000000, 0x01e0000000000000  // 48:  MAX_DIFF = 30 << 52
    .quad 0x1a70000000000000                      // 64:  2^-600
    .quad 0x6570000000000000                      // 72:  2^+600
