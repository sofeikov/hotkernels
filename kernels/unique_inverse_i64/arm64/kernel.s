// void unique_inverse_i64(const int64_t *x, const int64_t *table, int64_t *out,
//                         size_t n, int64_t lo, size_t span);
//
// x0 = x, x1 = table, x2 = out, x3 = n, x4 = lo, x5 = span.
// out[i] = table[x[i] - lo] when x[i] - lo, as an unsigned 64-bit number, is
// below span, and -1 otherwise. An element below lo wraps to a huge
// difference and fails the same test as one at or past lo + span, so no
// entry outside table is ever read, whatever the data.
//
// Two paths, chosen once per call:
//
//   identity   table[j] == j for every j < span, which is the table of a
//              range whose every value is present: labels 0 and 1, or 0 to
//              9 with each class seen. Then out[i] is x[i] - lo itself, or
//              -1, and no entry is read: eight elements per step in NEON,
//              the difference or'ed with the complement of its test
//              (cmhi gives all ones inside the range, orn turns the rest
//              into -1). The last step ends exactly at n and overlaps the
//              one before; it writes the same values again. Taken when span
//              <= n, so that testing the table costs at most a pass of n.
//   lookup     four elements per step: the four differences are tested
//              together, and four entries loaded when all are inside; a
//              step with one outside goes element by element.
//
// Fewer than eight elements, and the elements past the last whole step of
// four, go one at a time: the test selects either the entry or -1 with no
// branch (csel to entry 0, which exists since span >= 1, then csinv).

// Elements per step of the identity path: four NEON vectors of two.
.set IDENTITY_STEP, 8

// out = table[\reg] for the difference in \reg, or -1 when it is not below
// span (x5). Uses the flags.
.macro LOOKUP reg
    cmp     \reg, x5
    csel    \reg, \reg, xzr, lo
    ldr     \reg, [x1, \reg, lsl #3]
    csinv   \reg, \reg, xzr, lo
.endm

.text
.globl _unique_inverse_i64
.p2align 2
_unique_inverse_i64:
    cbz     x3, Ldone
    cmp     x3, #IDENTITY_STEP
    b.lo    Lone
    cmp     x5, x3
    b.hi    Llookup
    // Is the table the identity? Stop at the first entry that is not.
    mov     x6, #0
Ltest:
    ldr     x7, [x1, x6, lsl #3]
    cmp     x7, x6
    b.ne    Llookup
    add     x6, x6, #1
    cmp     x6, x5
    b.lo    Ltest

    // ---- Identity -----------------------------------------------------
    dup     v16.2d, x4              // lo
    dup     v17.2d, x5              // span
    sub     x3, x3, #IDENTITY_STEP  // the index of the last step
    mov     x6, #0                  // byte offset of the step
    lsl     x3, x3, #3              // ... and of the last step, in bytes
Lidentity:
    cmp     x6, x3
    csel    x6, x6, x3, lo
    add     x7, x0, x6
    ldp     q0, q1, [x7]
    ldp     q2, q3, [x7, #32]
    sub     v0.2d, v0.2d, v16.2d
    sub     v1.2d, v1.2d, v16.2d
    sub     v2.2d, v2.2d, v16.2d
    sub     v3.2d, v3.2d, v16.2d
    cmhi    v4.2d, v17.2d, v0.2d    // all ones inside the range
    cmhi    v5.2d, v17.2d, v1.2d
    cmhi    v6.2d, v17.2d, v2.2d
    cmhi    v7.2d, v17.2d, v3.2d
    orn     v0.16b, v0.16b, v4.16b  // -1 outside it
    orn     v1.16b, v1.16b, v5.16b
    orn     v2.16b, v2.16b, v6.16b
    orn     v3.16b, v3.16b, v7.16b
    add     x7, x2, x6
    stp     q0, q1, [x7]
    stp     q2, q3, [x7, #32]
    cmp     x6, x3
    b.eq    Ldone                   // that was the last step
    add     x6, x6, #(IDENTITY_STEP * 8)
    b       Lidentity

    // ---- Lookup ---------------------------------------------------------
Llookup:
    subs    x3, x3, #4
Llookup4:
    ldp     x6, x7, [x0], #16
    ldp     x8, x9, [x0], #16
    sub     x6, x6, x4
    sub     x7, x7, x4
    sub     x8, x8, x4
    sub     x9, x9, x4
    cmp     x6, x5
    ccmp    x7, x5, #2, lo          // 2: carry set, hs, once one is outside
    ccmp    x8, x5, #2, lo
    ccmp    x9, x5, #2, lo
    b.hs    Lslow4
    ldr     x6, [x1, x6, lsl #3]
    ldr     x7, [x1, x7, lsl #3]
    ldr     x8, [x1, x8, lsl #3]
    ldr     x9, [x1, x9, lsl #3]
Lback4:
    stp     x6, x7, [x2], #16
    stp     x8, x9, [x2], #16
    subs    x3, x3, #4
    b.hs    Llookup4
    ands    x3, x3, #3              // 0 to 3 elements left
    b.eq    Ldone
    // ---- One at a time --------------------------------------------------
Lone:
    ldr     x6, [x0], #8
    sub     x6, x6, x4
    LOOKUP  x6
    str     x6, [x2], #8
    subs    x3, x3, #1
    b.ne    Lone
Ldone:
    ret

Lslow4:                             // one of the four is outside the range
    LOOKUP  x6
    LOOKUP  x7
    LOOKUP  x8
    LOOKUP  x9
    b       Lback4
