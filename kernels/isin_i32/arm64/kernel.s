// void isin_i32(const int32_t *x, const int32_t *test, bool *out, size_t n);
// x0 = x (n values), x1 = test (exactly 8 values), x2 = out (n bytes), x3 = n.
//
// Port of isin_i64/arm64/kernel.s to 32-bit elements (16 elements = 64 bytes
// per iteration). Narrowing from 32 to 16 bits takes two uqxtn/uqxtn2 pairs
// instead of six.
//
// Paths:
// - Narrow keys (base 0 or signed min when span <= 0xFFFE):
//   - Nibble tables (3 tables when max key <= 4095 and n >= 64, 4 tables when
//     n >= 96): split each 16-bit key into nibbles (or low nibbles + high byte)
//     and AND the tbl lookups.
//   - 8-compare narrow loop for smaller n.
// - Wide (Lwide): compare each 4s vector against all 8 broadcast test values.
// - Overlapping last 16-element block for the tail; scalar loop for n < 16.
.section __TEXT,__literal16,16byte_literals
.p2align 4
Liota:
    .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

.macro MEMBER res, src, sz, a, b, c, d, e, f
    cmeq    \a\().\sz, \src\().\sz, v16.\sz
    cmeq    \b\().\sz, \src\().\sz, v17.\sz
    cmeq    \c\().\sz, \src\().\sz, v18.\sz
    cmeq    \d\().\sz, \src\().\sz, v19.\sz
    orr     \a\().16b, \a\().16b, \b\().16b
    orr     \c\().16b, \c\().16b, \d\().16b
    cmeq    \b\().\sz, \src\().\sz, v20.\sz
    cmeq    \d\().\sz, \src\().\sz, v21.\sz
    cmeq    \e\().\sz, \src\().\sz, v22.\sz
    cmeq    \f\().\sz, \src\().\sz, v23.\sz
    orr     \b\().16b, \b\().16b, \d\().16b
    orr     \e\().16b, \e\().16b, \f\().16b
    orr     \a\().16b, \a\().16b, \c\().16b
    orr     \b\().16b, \b\().16b, \e\().16b
    orr     \res\().16b, \a\().16b, \b\().16b
.endm

.macro DUPKEYS src
    dup     v16.8h, \src\().h[0]
    dup     v17.8h, \src\().h[1]
    dup     v18.8h, \src\().h[2]
    dup     v19.8h, \src\().h[3]
    dup     v20.8h, \src\().h[4]
    dup     v21.8h, \src\().h[5]
    dup     v22.8h, \src\().h[6]
    dup     v23.8h, \src\().h[7]
.endm

.macro NARROWLOOP name, biased
\name:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
.if \biased
    sub     v0.4s, v0.4s, v31.4s
    sub     v1.4s, v1.4s, v31.4s
    sub     v2.4s, v2.4s, v31.4s
    sub     v3.4s, v3.4s, v31.4s
.endif
    uqxtn   v0.4h, v0.4s
    uqxtn2  v0.8h, v1.4s
    uqxtn   v2.4h, v2.4s
    uqxtn2  v2.8h, v3.4s
    MEMBER  v24, v0, 8h, v1, v3, v4, v5, v6, v7
    MEMBER  v25, v2, 8h, v1, v3, v4, v5, v6, v7
    uzp1    v24.16b, v24.16b, v25.16b
    ushr    v24.16b, v24.16b, #7
    str     q24, [x2], #16
    add     x0, x0, #64
    subs    x3, x3, #16
    b.hs    \name
    cmn     x3, #16
    b.eq    Ldone
    sub     x0, x9, #64
    sub     x2, x10, #16
    mov     x3, #0
    b       \name
.endm

.macro ONETABLE tab, nib
    dup     v1.16b, \nib\().b[0]
    cmeq    \tab\().16b, v1.16b, v22.16b
    dup     v1.16b, \nib\().b[1]
    dup     v2.16b, \nib\().b[2]
    dup     v3.16b, \nib\().b[3]
    cmeq    v1.16b, v1.16b, v22.16b
    cmeq    v2.16b, v2.16b, v22.16b
    cmeq    v3.16b, v3.16b, v22.16b
    sli     \tab\().16b, v1.16b, #1
    sli     \tab\().16b, v2.16b, #2
    sli     \tab\().16b, v3.16b, #3
    dup     v1.16b, \nib\().b[4]
    dup     v2.16b, \nib\().b[5]
    dup     v3.16b, \nib\().b[6]
    cmeq    v1.16b, v1.16b, v22.16b
    cmeq    v2.16b, v2.16b, v22.16b
    cmeq    v3.16b, v3.16b, v22.16b
    sli     \tab\().16b, v1.16b, #4
    sli     \tab\().16b, v2.16b, #5
    sli     \tab\().16b, v3.16b, #6
    dup     v1.16b, \nib\().b[7]
    cmeq    v1.16b, v1.16b, v22.16b
    sli     \tab\().16b, v1.16b, #7
.endm

.macro BUILDTABLES src, three
    xtn     v1.8b, \src\().8h
    shrn    v6.8b, \src\().8h, #8
    and     v4.16b, v1.16b, v20.16b
    ushr    v5.16b, v1.16b, #4
.if \three
    ONETABLE v16, v4
    ONETABLE v17, v5
    ONETABLE v18, v6
.else
    ushr    v7.16b, v6.16b, #4
    and     v6.16b, v6.16b, v20.16b
    ONETABLE v16, v4
    ONETABLE v17, v5
    ONETABLE v18, v6
    ONETABLE v19, v7
.endif
.endm

.macro TABLELOOP name, biased, three
\name:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
.if \biased
    sub     v0.4s, v0.4s, v31.4s
    sub     v1.4s, v1.4s, v31.4s
    sub     v2.4s, v2.4s, v31.4s
    sub     v3.4s, v3.4s, v31.4s
.endif
    uqxtn   v0.4h, v0.4s
    uqxtn2  v0.8h, v1.4s
    uqxtn   v2.4h, v2.4s
    uqxtn2  v2.8h, v3.4s
    uzp1    v1.16b, v0.16b, v2.16b
    uzp2    v2.16b, v0.16b, v2.16b
    and     v3.16b, v1.16b, v20.16b
    ushr    v1.16b, v1.16b, #4
    tbl     v3.16b, {v16.16b}, v3.16b
    tbl     v1.16b, {v17.16b}, v1.16b
.if \three
    tbl     v2.16b, {v18.16b}, v2.16b
    and     v3.16b, v3.16b, v1.16b
    and     v3.16b, v3.16b, v2.16b
.else
    and     v5.16b, v2.16b, v20.16b
    ushr    v2.16b, v2.16b, #4
    tbl     v5.16b, {v18.16b}, v5.16b
    tbl     v2.16b, {v19.16b}, v2.16b
    and     v3.16b, v3.16b, v1.16b
    and     v5.16b, v5.16b, v2.16b
    and     v3.16b, v3.16b, v5.16b
.endif
    umin    v3.16b, v3.16b, v21.16b
    str     q3, [x2], #16
    add     x0, x0, #64
    subs    x3, x3, #16
    b.hs    \name
    cmn     x3, #16
    b.eq    Ldone
    sub     x0, x9, #64
    sub     x2, x10, #16
    mov     x3, #0
    b       \name
.endm

.set TABLE3_MIN_N, 64
.set TABLE4_MIN_N, 96

.text
.globl _isin_i32
.p2align 2
_isin_i32:
    cmp     x3, #16
    b.lo    Lsmall
    add     x9, x0, x3, lsl #2          // end of x
    add     x10, x2, x3                 // end of out
    sub     x3, x3, #16

    ldp     q0, q1, [x1]
    orr     v4.16b, v0.16b, v1.16b
    ext     v5.16b, v4.16b, v4.16b, #8
    orr     v4.16b, v4.16b, v5.16b
    fmov    x8, d4
    orr     x8, x8, x8, lsr #32
    mov     w8, w8                      // 32-bit OR of all 8 test values
    cmp     w8, #0xfff
    b.hi    Lcheck_base0_64k
    uqxtn   v0.4h, v0.4s
    uqxtn2  v0.8h, v1.4s
    cmp     x3, #TABLE3_MIN_N - 16
    b.lo    Lnarrow_setup
    adrp    x8, Liota@PAGE
    ldr     q22, [x8, Liota@PAGEOFF]
    movi    v20.16b, #0x0f
    movi    v21.16b, #0x01
    BUILDTABLES v0, 1
    TABLELOOP Ltable3, 0, 1

Lcheck_base0_64k:
    lsr     w11, w8, #16
    cbnz    w11, Lbiased_setup
    mov     w11, #0xffff
    cmp     w8, w11
    b.ne    Lbase0_64k_ok
    dup     v30.4s, w11
    cmeq    v4.4s, v0.4s, v30.4s
    cmeq    v5.4s, v1.4s, v30.4s
    orr     v4.16b, v4.16b, v5.16b
    umaxv   s4, v4.4s
    fmov    w11, s4
    cbnz    w11, Lbiased_setup
Lbase0_64k_ok:
    uqxtn   v0.4h, v0.4s
    uqxtn2  v0.8h, v1.4s
    cmp     x3, #TABLE4_MIN_N - 16
    b.lo    Lnarrow_setup
    adrp    x8, Liota@PAGE
    ldr     q22, [x8, Liota@PAGEOFF]
    movi    v20.16b, #0x0f
    movi    v21.16b, #0x01
    BUILDTABLES v0, 0
    TABLELOOP Ltable, 0, 0
Lnarrow_setup:
    DUPKEYS v0
    NARROWLOOP Lnarrow, 0

Lbiased_setup:
    smin    v4.4s, v0.4s, v1.4s
    smax    v5.4s, v0.4s, v1.4s
    sminv   s4, v4.4s
    smaxv   s5, v5.4s
    fmov    w6, s4                      // signed min
    fmov    w7, s5                      // signed max
    sub     w8, w7, w6                  // unsigned span (max - min)
    mov     w11, #0xfffe
    cmp     w8, w11
    b.hi    Lwide_setup
    dup     v31.4s, w6
    sub     v0.4s, v0.4s, v31.4s
    sub     v1.4s, v1.4s, v31.4s
    uqxtn   v0.4h, v0.4s
    uqxtn2  v0.8h, v1.4s
    cmp     x3, #TABLE3_MIN_N - 16
    b.lo    Lbiased_narrow_setup
    adrp    x11, Liota@PAGE
    ldr     q22, [x11, Liota@PAGEOFF]
    movi    v20.16b, #0x0f
    movi    v21.16b, #0x01
    cmp     w8, #4096
    b.lo    Lbiased_table3_setup
    cmp     x3, #TABLE4_MIN_N - 16
    b.lo    Lbiased_narrow_setup
    BUILDTABLES v0, 0
    TABLELOOP Lbiased_table, 1, 0
Lbiased_table3_setup:
    BUILDTABLES v0, 1
    TABLELOOP Lbiased_table3, 1, 1
Lbiased_narrow_setup:
    DUPKEYS v0
    NARROWLOOP Lbiased, 1

Lwide_setup:
    dup     v16.4s, v0.s[0]
    dup     v17.4s, v0.s[1]
    dup     v18.4s, v0.s[2]
    dup     v19.4s, v0.s[3]
    dup     v20.4s, v1.s[0]
    dup     v21.4s, v1.s[1]
    dup     v22.4s, v1.s[2]
    dup     v23.4s, v1.s[3]
Lwide:
    ldp     q0, q7, [x0]
    MEMBER  v24, v0, 4s, v1, v2, v3, v4, v5, v6
    MEMBER  v25, v7, 4s, v1, v2, v3, v4, v5, v6
    ldp     q0, q7, [x0, #32]
    MEMBER  v26, v0, 4s, v1, v2, v3, v4, v5, v6
    MEMBER  v27, v7, 4s, v1, v2, v3, v4, v5, v6
    uzp1    v24.8h, v24.8h, v25.8h
    uzp1    v26.8h, v26.8h, v27.8h
    uzp1    v24.16b, v24.16b, v26.16b
    ushr    v24.16b, v24.16b, #7
    str     q24, [x2], #16
    add     x0, x0, #64
    subs    x3, x3, #16
    b.hs    Lwide
    cmn     x3, #16
    b.eq    Ldone
    sub     x0, x9, #64
    sub     x2, x10, #16
    mov     x3, #0
    b       Lwide

Lsmall:
    cbz     x3, Ldone
    ldp     w8, w9, [x1]
    ldp     w10, w11, [x1, #8]
    ldp     w12, w13, [x1, #16]
    ldp     w14, w15, [x1, #24]
Lscalar:
    ldr     w4, [x0], #4
    cmp     w4, w8
    ccmp    w4, w9, #4, ne
    ccmp    w4, w10, #4, ne
    ccmp    w4, w11, #4, ne
    ccmp    w4, w12, #4, ne
    ccmp    w4, w13, #4, ne
    ccmp    w4, w14, #4, ne
    ccmp    w4, w15, #4, ne
    cset    w5, eq
    strb    w5, [x2], #1
    subs    x3, x3, #1
    b.ne    Lscalar
Ldone:
    ret
