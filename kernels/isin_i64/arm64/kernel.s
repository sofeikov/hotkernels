// void isin_i64(const int64_t *x, const int64_t *test, bool *out, size_t n);
// x0 = x (n values), x1 = test (exactly 8 values), x2 = out (n bytes), x3 = n.
//
// 16 elements per iteration. How a block is done is chosen once per call, from
// the test values and n.
//
// Narrow keys, when there is a base for which every test value minus base is
// below 0xFFFF. Base 0 is tried first, then the smallest test value (signed),
// which works for any 8 test values whose span is at most 65,534 regardless of
// their order. Each element (minus the base, if it is not 0) is narrowed from
// 64 to 16 bits with unsigned saturation (uqxtn twice), which keeps values
// below 0xFFFF exact and turns everything else into 0xFFFF. An element is in
// the set exactly when its 16-bit key equals a test key, because no test key
// is 0xFFFF. The keys are then matched in one of two ways:
//
//   - Nibble tables (Ltable, Ltable3, Lbiased_table, Lbiased_table3), from
//     n = 96. Each key is split into four nibbles, and each nibble looks up,
//     in a 16-entry table for its position, a byte with one bit per test key:
//     set when that test key has the same nibble there. A key equals test key j
//     exactly when bit j is set in all four lookups, so the AND of the four is
//     non-zero exactly for members. When every test key is below 4096, the
//     high byte of a key is looked up whole, which makes three lookups and
//     three tables, and the tables are used from n = 64.
//
//   - smaller n (Lnarrow, Lbiased): 8 compares and an OR tree on vectors of
//     eight keys.
//
// Wide (Lwide), for any other test values: each vector of two elements is
// compared with the 8 broadcast test values at 64 bits.
//
// The leftover (n mod 16) is handled by one more block that ends exactly at
// the end of the arrays and overlaps the previous one. Fewer than 16 elements
// take a scalar loop.

.section __TEXT,__literal16,16byte_literals
.p2align 4
Liota:
    .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15

// \res = all-ones in each lane (of arrangement \sz) of \src that equals one of
// the values broadcast in v16-v23. \a-\f are scratch registers.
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

// Narrow four vectors of two 64-bit values (\a, \b, \c, \d, in order) to eight
// 16-bit values in \a, saturating. Clobbers \c.
.macro NARROW8 a, b, c, d
    uqxtn   \a\().2s, \a\().2d
    uqxtn2  \a\().4s, \b\().2d
    uqxtn   \c\().2s, \c\().2d
    uqxtn2  \c\().4s, \d\().2d
    uqxtn   \a\().4h, \a\().4s
    uqxtn2  \a\().8h, \c\().4s
.endm

// Broadcast the eight 16-bit keys in \src into v16-v23.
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

// The narrow-key loop, ending in a branch to Ldone. With \biased, the base in
// v31 is subtracted from every element first.
.macro NARROWLOOP name, biased
\name:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
.if \biased
    sub     v0.2d, v0.2d, v31.2d
    sub     v1.2d, v1.2d, v31.2d
    sub     v2.2d, v2.2d, v31.2d
    sub     v3.2d, v3.2d, v31.2d
    sub     v4.2d, v4.2d, v31.2d
    sub     v5.2d, v5.2d, v31.2d
    sub     v6.2d, v6.2d, v31.2d
    sub     v7.2d, v7.2d, v31.2d
.endif
    NARROW8 v0, v1, v2, v3          // keys of elements 0-7
    NARROW8 v4, v5, v6, v7          // keys of elements 8-15
    MEMBER  v24, v0, 8h, v1, v2, v3, v5, v6, v7
    MEMBER  v25, v4, 8h, v1, v2, v3, v5, v6, v7
    uzp1    v24.16b, v24.16b, v25.16b
    ushr    v24.16b, v24.16b, #7    // 0xFF -> 1
    str     q24, [x2], #16
    add     x0, x0, #128
    subs    x3, x3, #16
    b.hs    \name
    cmn     x3, #16                 // x3 = leftover - 16
    b.eq    Ldone
    sub     x0, x9, #128            // last 16 elements, overlapping
    sub     x2, x10, #16
    mov     x3, #0
    b       \name
.endm

// Build the four nibble tables in v16-v19 from the eight 16-bit test keys in
// \src. Table q, entry v, has bit j set when nibble q of key j is v. With
// \three, the third table is for the whole high byte and there is no fourth.
// Needs 0..15 in v22 and 0x0F bytes in v20. Uses v1-v7.
.macro BUILDTABLES src, three
    xtn     v1.8b, \src\().8h        // low byte of each key
    shrn    v6.8b, \src\().8h, #8    // high byte of each key
    and     v4.16b, v1.16b, v20.16b // nibble 0 of each key
    ushr    v5.16b, v1.16b, #4      // nibble 1
.if \three
    ONETABLE v16, v4
    ONETABLE v17, v5
    ONETABLE v18, v6                // the whole high byte, which is below 16
.else
    ushr    v7.16b, v6.16b, #4      // nibble 3
    and     v6.16b, v6.16b, v20.16b // nibble 2
    ONETABLE v16, v4
    ONETABLE v17, v5
    ONETABLE v18, v6
    ONETABLE v19, v7
.endif
.endm

// \tab = table for the nibbles in bytes 0-7 of \nib. For each key j, a vector
// that is all-ones in the entry equal to its nibble is shifted to bit j and
// inserted above the bits already there (sli keeps the low j bits of \tab).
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

// The nibble-table loop, ending in a branch to Ldone. Each 16-bit key is split
// into four nibbles; each nibble looks up, in its table, the set of test keys
// that have the same nibble there (one bit per test key). A key equals test
// key j when bit j survives the AND of its four lookups. With \biased, the
// base in v31 is subtracted from every element first. With \three, every test
// key is below 4096, so its high byte is below 16 and is looked up whole in
// the table in v18: three lookups instead of four. Needs 0x0F bytes in v20 and
// 0x01 bytes in v21.
.macro TABLELOOP name, biased, three
\name:
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
.if \biased
    sub     v0.2d, v0.2d, v31.2d
    sub     v1.2d, v1.2d, v31.2d
    sub     v2.2d, v2.2d, v31.2d
    sub     v3.2d, v3.2d, v31.2d
    sub     v4.2d, v4.2d, v31.2d
    sub     v5.2d, v5.2d, v31.2d
    sub     v6.2d, v6.2d, v31.2d
    sub     v7.2d, v7.2d, v31.2d
.endif
    NARROW8 v0, v1, v2, v3          // keys of elements 0-7
    NARROW8 v4, v5, v6, v7          // keys of elements 8-15
    uzp1    v1.16b, v0.16b, v4.16b  // low byte of each key
    uzp2    v2.16b, v0.16b, v4.16b  // high byte of each key
    and     v3.16b, v1.16b, v20.16b
    ushr    v1.16b, v1.16b, #4
    tbl     v3.16b, {v16.16b}, v3.16b
    tbl     v1.16b, {v17.16b}, v1.16b
.if \three
    tbl     v2.16b, {v18.16b}, v2.16b // a high byte of 16 or more finds nothing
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
    umin    v3.16b, v3.16b, v21.16b // non-zero -> 1
    str     q3, [x2], #16
    add     x0, x0, #128
    subs    x3, x3, #16
    b.hs    \name
    cmn     x3, #16                 // x3 = leftover - 16
    b.eq    Ldone
    sub     x0, x9, #128            // last 16 elements, overlapping
    sub     x2, x10, #16
    mov     x3, #0
    b       \name
.endm

// Smallest n for which the nibble tables are built: three tables cost about as
// much as three blocks of compares, four tables about as much as six.
.set TABLE3_MIN_N, 64
.set TABLE4_MIN_N, 96

.text
.globl _isin_i64
.p2align 2
_isin_i64:
    cmp     x3, #16
    b.lo    Lsmall
    add     x9, x0, x3, lsl #3      // end of x
    add     x10, x2, x3             // end of out
    sub     x3, x3, #16             // elements left after the first block

    // Try base 0 first via the bitwise OR of all 8 test values:
    //   - OR <= 0xFFF: every test value is in [0, 4095] (3-table path).
    //   - OR >> 16 == 0 and no value is 0xFFFF: every value is in [0, 65534] (4-table path).
    //   - Otherwise q0..q3 stay intact for Lbiased_setup (and Lwide_setup).
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    orr     v4.16b, v0.16b, v1.16b
    orr     v5.16b, v2.16b, v3.16b
    orr     v4.16b, v4.16b, v5.16b
    ext     v5.16b, v4.16b, v4.16b, #8
    orr     v4.16b, v4.16b, v5.16b
    fmov    x8, d4
    cmp     x8, #0xfff
    b.hi    Lcheck_base0_64k
    NARROW8 v0, v1, v2, v3
    cmp     x3, #TABLE3_MIN_N - 16
    b.lo    Lnarrow_setup
    adrp    x8, Liota@PAGE
    ldr     q22, [x8, Liota@PAGEOFF]
    movi    v20.16b, #0x0f
    movi    v21.16b, #0x01
    BUILDTABLES v0, 1
    TABLELOOP Ltable3, 0, 1

Lcheck_base0_64k:
    lsr     x11, x8, #16
    cbnz    x11, Lbiased_setup
    mov     w11, #0xffff
    cmp     x8, x11
    b.ne    Lbase0_64k_ok
    dup     v30.2d, x11
    cmeq    v4.2d, v0.2d, v30.2d
    cmeq    v5.2d, v1.2d, v30.2d
    cmeq    v6.2d, v2.2d, v30.2d
    cmeq    v7.2d, v3.2d, v30.2d
    orr     v4.16b, v4.16b, v5.16b
    orr     v6.16b, v6.16b, v7.16b
    orr     v4.16b, v4.16b, v6.16b
    umaxv   s4, v4.4s
    fmov    w11, s4
    cbnz    w11, Lbiased_setup
Lbase0_64k_ok:
    NARROW8 v0, v1, v2, v3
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
    // Signed min (v31.2d) and max (v18.2d) of test[0..7], preserving q0..q3
    // so Lwide_setup can broadcast directly from registers without reloading.
    cmgt    v4.2d, v0.2d, v1.2d
    mov     v5.16b, v1.16b
    bit     v5.16b, v0.16b, v4.16b  // max(v0, v1)
    bsl     v4.16b, v1.16b, v0.16b  // min(v0, v1)
    cmgt    v6.2d, v2.2d, v3.2d
    mov     v7.16b, v3.16b
    bit     v7.16b, v2.16b, v6.16b  // max(v2, v3)
    bsl     v6.16b, v3.16b, v2.16b  // min(v2, v3)
    cmgt    v16.2d, v4.2d, v6.2d
    bsl     v16.16b, v6.16b, v4.16b // 2-lane min
    cmgt    v17.2d, v5.2d, v7.2d
    bsl     v17.16b, v5.16b, v7.16b // 2-lane max
    ext     v4.16b, v16.16b, v16.16b, #8
    ext     v5.16b, v17.16b, v17.16b, #8
    cmgt    v31.2d, v16.2d, v4.2d
    bsl     v31.16b, v4.16b, v16.16b // {min, min}
    cmgt    v18.2d, v17.2d, v5.2d
    bsl     v18.16b, v17.16b, v5.16b // {max, max}
    sub     d18, d18, d31           // span = (uint64)max - (uint64)min
    fmov    x8, d18
    mov     w11, #0xfffe
    cmp     x8, x11
    b.hi    Lwide_setup
    sub     v0.2d, v0.2d, v31.2d
    sub     v1.2d, v1.2d, v31.2d
    sub     v2.2d, v2.2d, v31.2d
    sub     v3.2d, v3.2d, v31.2d
    NARROW8 v0, v1, v2, v3
    cmp     x3, #TABLE3_MIN_N - 16
    b.lo    Lbiased_narrow_setup
    adrp    x11, Liota@PAGE
    ldr     q22, [x11, Liota@PAGEOFF]
    movi    v20.16b, #0x0f
    movi    v21.16b, #0x01
    cmp     x8, #4096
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
    dup     v16.2d, v0.d[0]
    dup     v17.2d, v0.d[1]
    dup     v18.2d, v1.d[0]
    dup     v19.2d, v1.d[1]
    dup     v20.2d, v2.d[0]
    dup     v21.2d, v2.d[1]
    dup     v22.2d, v3.d[0]
    dup     v23.2d, v3.d[1]
Lwide:
    ldp     q0, q7, [x0]
    MEMBER  v24, v0, 2d, v1, v2, v3, v4, v5, v6
    MEMBER  v25, v7, 2d, v1, v2, v3, v4, v5, v6
    ldp     q0, q7, [x0, #32]
    MEMBER  v26, v0, 2d, v1, v2, v3, v4, v5, v6
    MEMBER  v27, v7, 2d, v1, v2, v3, v4, v5, v6
    ldp     q0, q7, [x0, #64]
    MEMBER  v28, v0, 2d, v1, v2, v3, v4, v5, v6
    MEMBER  v29, v7, 2d, v1, v2, v3, v4, v5, v6
    ldp     q0, q7, [x0, #96]
    MEMBER  v30, v0, 2d, v1, v2, v3, v4, v5, v6
    MEMBER  v31, v7, 2d, v1, v2, v3, v4, v5, v6
    uzp1    v24.4s, v24.4s, v25.4s
    uzp1    v26.4s, v26.4s, v27.4s
    uzp1    v28.4s, v28.4s, v29.4s
    uzp1    v30.4s, v30.4s, v31.4s
    uzp1    v24.8h, v24.8h, v26.8h
    uzp1    v28.8h, v28.8h, v30.8h
    uzp1    v24.16b, v24.16b, v28.16b
    ushr    v24.16b, v24.16b, #7    // 0xFF -> 1
    str     q24, [x2], #16
    add     x0, x0, #128
    subs    x3, x3, #16
    b.hs    Lwide
    cmn     x3, #16                 // x3 = leftover - 16
    b.eq    Ldone
    sub     x0, x9, #128            // last 16 elements, overlapping
    sub     x2, x10, #16
    mov     x3, #0
    b       Lwide

Lsmall:
    cbz     x3, Ldone
    ldp     x8, x9, [x1]
    ldp     x10, x11, [x1, #16]
    ldp     x12, x13, [x1, #32]
    ldp     x14, x15, [x1, #48]
Lscalar:
    ldr     x4, [x0], #8
    cmp     x4, x8
    ccmp    x4, x9, #4, ne          // #4 sets Z, so an earlier match is kept
    ccmp    x4, x10, #4, ne
    ccmp    x4, x11, #4, ne
    ccmp    x4, x12, #4, ne
    ccmp    x4, x13, #4, ne
    ccmp    x4, x14, #4, ne
    ccmp    x4, x15, #4, ne
    cset    w5, eq
    strb    w5, [x2], #1
    subs    x3, x3, #1
    b.ne    Lscalar
Ldone:
    ret
